"""FastAPI application for the Scenario Editor.

The editor is a **separate** application from the Scenario Result Viewer.  It is
not mounted on the viewer's app and shares none of its routes, templates or
entry point: integrating the two is a later step, and doing it now would make
every viewer route a place this feature could break.  What the two do share is
the stack -- FastAPI, Jinja partials, htmx, Tailwind -- and a visual language,
so that merging them later is a matter of moving templates rather than porting
an architecture.
"""

from __future__ import annotations

import errno
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ..authoring import registry
from ..authoring._builders_generated import (
    ONCE_ACTIONS,
    OVERRIDING_ACTIONS,
    POST_RUN_CONDITIONS,
)
from ..authoring.hydra_config import run_map_group
from ..authoring.models import NAMED_COLORS, SIGNAL_STATE_NAMES, actor_kind
from ..authoring.persistence import DraftStore, default_draft_dir
from ..serve_bind import DEFAULT_HOST
from ..trajectory.authoring import (
    format_relative_vertices,
    format_route_vertices,
    format_vertices,
    relative_trajectory_summary,
    route_trajectory_summary,
    trajectory_summary,
)
from ..web_guard import HostAllowlist, RequestGuard
from .forms import bool_choice, is_nullable_bool
from .parameter_fields import (
    PARAMETERS_FIELD,
    parameter_rows,
    sweep_fields,
    sweep_rows,
)
from .service import EXPORT_DIR_ENV as _EXPORT_DIR_ENV
from .service import (
    GATE_CONSISTENCY_FIELDS,
    GATE_FIELDS,
    GATE_ITEM_FIELD,
    EditorError,
    EditorService,
    EditorStorageError,
    StaleDraftError,
    condition_actions,
    default_export_dir,
    route_yaml,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # `app` is built on first access -- see __getattr__ below.
    app: FastAPI

__all__ = ["build_service", "create_app", "app"]

#: Environment variable choosing where an exported package's archive is
#: staged.  It lives with :func:`default_export_dir` in editor.service, which
#: EditorService reads too; the name stays importable from here.
EXPORT_DIR_ENV = _EXPORT_DIR_ENV

_EDITOR_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _EDITOR_DIR / "templates"
_STATIC_DIR = _EDITOR_DIR / "static"

#: Environment variable pointing at a self-hosted build of the simple_lanelet2
#: web viewer.  See :data:`DEFAULT_MAP_VIEWER_URL`.
MAP_VIEWER_ENV = "SCENARIO_EDITOR_MAP_VIEWER"

#: The Lanelet2 map viewer the spawn preview mounts: a wasm renderer published
#: by ``simple_lanelet2``, the same project that provides the ``lanelet2``
#: Python API this framework runs on.  It gives the preview real map drawing,
#: pan and zoom, and click-to-pick for free -- none of which is worth
#: reimplementing in an SVG.
#:
#: It is loaded from the project's GitHub Pages build because the wasm module is
#: built, not committed.  Point :data:`MAP_VIEWER_ENV` at ``tools/build_web.sh``
#: output to serve it yourself.
#:
#: It is the only renderer.  A server-rendered SVG used to sit behind it as an
#: offline fallback, but this page loads htmx from a CDN and every control on it
#: is an ``hx-`` attribute, so an editor that cannot reach the network is not
#: usable in the first place -- the fallback bought no offline capability and
#: cost a second drawing of the same map on screen at once.
DEFAULT_MAP_VIEWER_URL = "https://hakuturu583.github.io/simple_lanelet2/viewer.js"


class _RevalidatedStatics(StaticFiles):
    """Static files a browser must check for freshness on every request.

    ``StaticFiles`` sends an ``ETag`` and a ``Last-Modified`` but no
    ``Cache-Control``, which leaves the browser to invent a freshness lifetime
    of its own and serve ``editor.js`` from cache **without asking**.  On a tool
    whose stylesheet and script change while it is being used, that shows up as
    an editor that is missing a feature the server is already serving -- with
    nothing in the page to say so.

    ``no-cache`` does not mean "do not store": the ETag still turns the check
    into a 304 with no body.  The same header is on the map route for the same
    reason.
    """

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        """Return the file with revalidation forced."""
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


#: The viewer layers a click may land on to count as naming a lanelet.
#:
#: A Lanelet2 map draws more than lanelets and the layers overlap: a click on a
#: road usually hits the *direction* arrow, sometimes the fill, and a hair to
#: the side hits a ``bound`` -- which reports the id of a **linestring**, not of
#: the lanelet it borders.  Accepting only the layers whose id is the lanelet's
#: own is what stops a boundary id being saved as a lanelet id.
#:
#: These are the renderer's names, not the scenario vocabulary, so they live
#: here rather than on a :class:`~autoware_carla_scenario.authoring.registry.FieldSpec`:
#: the compiler and the validator have no idea what a viewer layer is.
LANELET_PICK_LAYERS = ("lanelet_fill", "centerline", "direction")


def picker_matches_id(slot_key: str) -> str:
    """Return the DOM id of the match readout for one lanelet field.

    Every lanelet field on the inspector has its picker in the page at once, so
    the readout cannot simply be ``#picker-matches``: the second one would be a
    duplicate id, and htmx would swap the wrong panel.  Derived from the slot
    key in one place so the panel and the button that refreshes it cannot
    disagree about what it is called.
    """
    return "picker-matches-" + slot_key.replace(".", "-")


def map_viewer_url() -> str:
    """Return the URL the spawn preview loads the map viewer from."""
    # Blank is unset, as for the other editor variables: an empty URL would
    # mount no viewer at all.
    return (os.environ.get(MAP_VIEWER_ENV) or "").strip() or DEFAULT_MAP_VIEWER_URL


def build_service(
    draft_dir: str | Path | None = None, export_dir: str | Path | None = None
) -> EditorService:
    """Build the service the app's routes operate through.

    A directory given is expanded and resolved as the defaults read from
    ``SCENARIO_EDITOR_DRAFTS`` and ``SCENARIO_EDITOR_EXPORT_DIR`` are, so
    ``~/drafts`` means the same directory however it reaches the editor -- a
    flag, a variable, or ``create_app()`` -- and never a ``./~`` (#2559).
    """
    store = DraftStore(
        Path(draft_dir).expanduser().resolve() if draft_dir else default_draft_dir()
    )
    return EditorService(
        store,
        Path(export_dir).expanduser().resolve() if export_dir else default_export_dir(),
    )


def create_app(
    draft_dir: str | Path | None = None,
    export_dir: str | Path | None = None,
    *,
    host: str = DEFAULT_HOST,
) -> FastAPI:
    """Create the editor application.

    Args:
        draft_dir: Where drafts are stored.  Defaults to ``./scenario_drafts``.
        export_dir: Where exported archives are staged for download.
        host: The address it is served on (``--host``): the ``Host`` name it
            answers to besides the loopback ones, or any name when it is an
            address of every interface (``0.0.0.0``, ``::``).

    Returns:
        A configured :class:`FastAPI` application.
    """
    application = FastAPI(title="Scenario Editor")
    # Refuses cross-site state changes and foreign Host names (DNS
    # rebinding): binding loopback keeps other machines out, not other
    # sites' pages (#1844, web_guard).  It also forbids framing the app on
    # every response (clickjacking, #2053).
    application.add_middleware(RequestGuard, hosts=HostAllowlist(host))
    application.mount(
        "/static", _RevalidatedStatics(directory=str(_STATIC_DIR)), name="static"
    )

    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    # The templates render primitives from their metadata rather than branching
    # on type, so the registry is the one global they genuinely need.
    templates.env.globals.update(
        map_viewer_url=map_viewer_url,
        picker_matches_id=picker_matches_id,
        action_specs=registry.action_specs,
        acts_as=actor_kind,
        condition_specs=registry.condition_specs,
        # Offered only as a whole fail condition: one judged once the run is
        # over is no trigger, waypoint condition, child or pass condition
        # (#2316).
        post_run_conditions=POST_RUN_CONDITIONS,
        constraint_specs=registry.constraint_specs,
        binding_specs=registry.binding_specs,
        get_action_spec=registry.get_action_spec,
        get_condition_spec=registry.get_condition_spec,
        get_constraint_spec=registry.get_constraint_spec,
        get_binding_spec=registry.get_binding_spec,
        # Which map layers a lanelet pick may land on, for every picker.
        lanelet_pick_layers=",".join(LANELET_PICK_LAYERS),
        # Which actions a condition waits on -- the canvas draws its causal
        # links from these, not from where the cards happen to sit.
        condition_actions=condition_actions,
        # A logical scenario's route search, as the YAML its inspector edits.
        route_yaml=route_yaml,
        # The document's parameters and its sweep, as the tables the
        # scenario inspector edits.
        parameters_field=PARAMETERS_FIELD,
        parameter_rows=parameter_rows,
        sweep_fields=sweep_fields,
        sweep_rows=sweep_rows,
        # A logical scenario's gate, as the fields its inspector edits.
        gate_fields=GATE_FIELDS,
        gate_consistency_fields=GATE_CONSISTENCY_FIELDS,
        gate_item_field=GATE_ITEM_FIELD,
        # The operator glyph comes from the same table the select does.
        rule_symbol=registry.rule_symbol,
        action_phases=registry.ACTION_PHASES,
        # The actions whose card offers to override a running action: those
        # that command an entity's control domains.
        overriding_actions=OVERRIDING_ACTIONS,
        # The actions whose card offers *Fire only once*: those that can fire
        # more than once.
        once_actions=ONCE_ACTIONS,
        phase_help=registry.PHASE_HELP,
        # The colours a phase may set, from the one list the runtime and the
        # validator both hold to.
        signal_state_names=SIGNAL_STATE_NAMES,
        # The colour names an entity's Colour field offers.
        named_colors=sorted(NAMED_COLORS),
        # A trajectory field's rows as the text the inspector edits.
        format_vertices=format_vertices,
        trajectory_summary=trajectory_summary,
        # The `map=` an export of the document runs with: its own group when
        # it names its map by source or directory.
        run_map_group=run_map_group,
        format_relative_vertices=format_relative_vertices,
        relative_trajectory_summary=relative_trajectory_summary,
        format_route_vertices=format_route_vertices,
        route_trajectory_summary=route_trajectory_summary,
        # A bool whose unset value means "keep the run's" is a three-way
        # select, not a checkbox, and these say which and what it shows.
        is_nullable_bool=is_nullable_bool,
        bool_choice=bool_choice,
    )

    application.state.templates = templates
    application.state.service = build_service(draft_dir, export_dir)

    @application.exception_handler(EditorError)
    def _editor_error(request: Request, exc: Exception) -> Response:
        """Render a request for something that is not there as a page, not a 500.

        A stale bookmark to a deleted draft is a normal thing to do, and the
        user needs a way back rather than a traceback.
        """
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context={"heading": "Not found", "message": str(exc), "page": "error"},
            status_code=404,
        )

    @application.exception_handler(StaleDraftError)
    def _stale_draft(request: Request, exc: Exception) -> Response:
        """Refuse a form rendered from an out-of-date draft with a 409 page.

        409 Conflict, as the request is fine and the draft moved on under it.
        ``editor.js`` shows the page's heading and message as a notice, with a
        button that reloads the page (#2345).
        """
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context={
                "heading": "Changed elsewhere",
                "message": str(exc),
                "page": "error",
                "back_url": f"/draft/{getattr(exc, 'draft_id', '')}",
                "back_label": "Open the draft as it is now",
            },
            status_code=409,
        )

    @application.exception_handler(EditorStorageError)
    def _storage_error(request: Request, exc: Exception) -> Response:
        """Render a directory that refused a write as a page, not a 500 traceback.

        The drafts directory, or the export directory staging a wheelhouse
        (#2559); the exception's ``heading`` says which.

        The server's fault, not the request's, so a 5xx: 507 Insufficient
        Storage when the disk is full (what that status means), and 500
        otherwise -- a permission the editor lacks or a read-only file system
        is a misconfiguration, which 507 would misdescribe (#1747).  The page
        names the directory, which is what the person running the editor
        has to fix.
        """
        full = getattr(exc, "errno", None) in (errno.ENOSPC, errno.EDQUOT)
        logger.error("%s", exc)
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context={
                "heading": getattr(exc, "heading", "Cannot save drafts"),
                "message": str(exc),
                "page": "error",
            },
            status_code=507 if full else 500,
        )

    from .routes import router  # noqa: PLC0415 -- avoids an import cycle

    application.include_router(router)
    return application


def __getattr__(name: str) -> Any:
    """Build the module-level ``app`` on first access.

    ``uv run scenario-editor`` goes through :func:`~..editor.main`, which builds
    its own application from its options and the environment; constructing one
    eagerly here meant every start built two and threw the env-blind one away.  ``uvicorn
    autoware_carla_scenario.editor.app:app`` still works, and still gets an
    application built with the defaults.
    """
    if name == "app":
        application = create_app()
        globals()["app"] = application
        return application
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
