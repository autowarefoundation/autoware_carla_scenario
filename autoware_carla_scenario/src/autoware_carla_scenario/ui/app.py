"""FastAPI application and route definitions for the scenario result viewer."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shlex
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    Response,
    StreamingResponse,
)
from fastapi.responses import JSONResponse as _JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.utils import is_body_allowed_for_status_code
from markupsafe import Markup
from starlette.convertors import Convertor, register_url_convertor
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..flyte.prepare import is_flyte_batch
from ..scenario_glob import is_scenario_glob, resolve_scenario_glob
from ..slurm.manifest import BatchLayout
from ..web_guard import HostAllowlist, RequestGuard, refuse_cross_site
from . import cases, recordings, results, runner, scanner, slurm_launch
from .case_paths import (
    INDEX_DIGITS,
    batch_session_url,
    display_text,
    is_index,
    own_file,
    session_order,
)
from .comparison import batch_scenarios
from .models import RunProgress, SessionSummary

# Whether a body is sent as JSON, a session's reference and the ODD attribute a
# query names are ui.request_values's (#2135), re-exported here.
from .request_values import _attribute as _attribute
from .request_values import _is_json_type as _is_json_type
from .request_values import _session_ref as _session_ref
from .request_values import check_extra_overrides, wants_page

logger = logging.getLogger(__name__)

_UI_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _UI_DIR / "templates"
_STATIC_DIR = _UI_DIR / "static"

# Set while the app shuts down (its lifespan's shutdown), when a progress
# stream still open ends. Under uvicorn that shutdown runs only once the
# connections have closed, or been cancelled after timeout_graceful_shutdown:
# what bounds a stream there is that timeout (``ui.main`` sets it) and the
# stream's own client-disconnect check, rarely this flag (#1351).
_shutting_down = False


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """On shutdown, stop the run in progress (and end any progress stream).

    Uvicorn runs this shutdown after the open connections have closed or been
    cancelled (after ``timeout_graceful_shutdown``, which ``ui.main``
    bounds): the run is stopped then, its running job terminated and the jobs
    after it not started. The flag is cleared again on the way out, so the
    app, served again in the same process (a test's next client), streams.
    """
    global _shutting_down  # noqa: PLW0603
    _shutting_down = False
    yield
    _shutting_down = True
    try:
        await asyncio.to_thread(runner.stop_run)
    finally:
        _shutting_down = False


class _IndexConvertor(Convertor[int]):
    """A case index in a URL (``{index:index}``): at most
    :data:`~.case_paths.INDEX_DIGITS` digits, so a longer one matches no
    route (404) rather than reaching a file name longer than NAME_MAX or an
    integer longer than Python converts (#1964)."""

    regex = f"[0-9]{{1,{INDEX_DIGITS}}}"

    def convert(self, value: str) -> int:
        return int(value)

    def to_string(self, value: int) -> str:
        return str(value)


register_url_convertor("index", _IndexConvertor())


#: The ``Host`` names the viewer answers to: the loopback ones and the host it
#: is bound to, which ``ui.main`` sets from ``--host`` (:mod:`..web_guard`).
HOSTS = HostAllowlist()

#: A lone surrogate, which UTF-8 cannot encode.
_SURROGATE = re.compile("[\ud800-\udfff]")


class JSONResponse(_JSONResponse):
    """A JSON response whose lone surrogates are shown as U+FFFD: a name that
    is not UTF-8, or a record holding ``"\\udce9"``, read by any of the
    readers the API answers with (a SLURM batch's records, a recording's
    path), would otherwise make encoding the body fail (#2767)."""

    def render(self, content: Any) -> bytes:
        text = json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            indent=None,
            separators=(",", ":"),
        )
        return _SURROGATE.sub("\ufffd", text).encode("utf-8")


app = FastAPI(
    title="Scenario Result Viewer",
    lifespan=_lifespan,
    default_response_class=JSONResponse,
)
# Refuses cross-site state changes and foreign Host names (DNS rebinding):
# binding loopback keeps other machines out, not other sites' pages (#1844).
# It also forbids framing either app on every response (clickjacking, #2053).
app.add_middleware(RequestGuard, hosts=HOSTS)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))


def _shown(value: Any) -> Any:
    """What a template shows of *value*: a string with its lone surrogates as
    U+FFFD (:func:`~.case_paths.display_text`), which a page could not
    encode, whatever file it came from (a stem, a path, a record, #2767)."""
    if isinstance(value, Markup):
        return Markup(display_text(value))
    if isinstance(value, str):
        return display_text(value)
    return value


templates.env.finalize = _shown


def _wants_page(request: Request) -> bool:
    """Whether an error is answered with a page: a request that accepts HTML
    (a browser's navigation) and is not one of the API's, whose clients read
    its JSON error (``{"detail": ...}``):
    :func:`.request_values.wants_page` (#2354), of the request's path and
    ``Accept`` header."""
    return wants_page(request.url.path, request.headers.get("accept", ""))


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: Exception) -> Response:
    """A missing session or case (or any other HTTP error) as a page with a
    way back to the sessions list, for a browser (#2344); JSON, as FastAPI
    answers it, for ``/api/*`` and for a client that does not accept HTML."""
    if not isinstance(exc, StarletteHTTPException):
        # Never taken: the handler is registered for StarletteHTTPException.
        return await http_exception_handler(request, cast(StarletteHTTPException, exc))
    if not _wants_page(request):
        headers = getattr(exc, "headers", None)
        if not is_body_allowed_for_status_code(exc.status_code):
            return Response(status_code=exc.status_code, headers=headers)
        # FastAPI's handler, with the app's JSONResponse: a detail holding a
        # lone surrogate (a file name that is not UTF-8) is sent with U+FFFD,
        # not lost to an encoding error (#2767).
        return JSONResponse(
            {"detail": exc.detail}, status_code=exc.status_code, headers=headers
        )
    try:
        phrase = HTTPStatus(exc.status_code).phrase
    except ValueError:
        phrase = "Error"
    # A detail of its own, not the status's phrase (starlette's default).
    detail = exc.detail if isinstance(exc.detail, str) and exc.detail != phrase else ""
    if exc.status_code == 404 and not detail:
        # Only a session's page is a session or case: any other path (a
        # mistyped URL, /static/...) is a page that is not there.
        detail = (
            "There is no such session or case here."
            if request.url.path.startswith("/session/")
            else "There is no such page here."
        )
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context={
            "heading": "Not found" if exc.status_code == 404 else phrase,
            "message": detail,
            "status_code": exc.status_code,
            "page": "error",
        },
        status_code=exc.status_code,
        headers=exc.headers,
    )


# Base path for multirun/ and outputs/ directories.
# Resolved at startup; can be overridden via environment variable.
BASE_PATH = Path.cwd()


def _base_path() -> Path:
    """Return the base path for log directories."""
    return BASE_PATH


def _session_dir_or_404(session_type: str, date: str, time: str) -> Path:
    """The session's directory, or 404 when the URL's names do not make one
    under the base (:func:`cases.session_dir`: an unknown type, ``..``, a
    separator, or a path that resolves outside ``multirun/`` / ``outputs/``)
    or there is no such directory: a session that does not exist has no page,
    rather than an empty one. So does a ``single`` or ``batch`` URL whose
    type is not the directory's (:func:`cases.session_type_matches`): the two
    share ``outputs/``, and neither is shown as the other (#2543)."""
    directory = cases.session_dir(_base_path(), session_type, date, time)
    if (
        directory is None
        or not directory.is_dir()
        or not cases.session_type_matches(directory, session_type)
    ):
        raise HTTPException(status_code=404)
    return directory


def _resolve_scenario_names(scenario: str) -> list[str]:
    """Expand a scenario pattern to concrete config names.

    If *scenario* contains glob metacharacters
    (:func:`~autoware_carla_scenario.scenario_glob.is_scenario_glob`, the
    CLI's test) it is matched as the
    ``scenario`` CLI matches it
    (:func:`~autoware_carla_scenario.scenario_glob.resolve_scenario_glob`
    over :func:`scanner.scenario_conf_dirs`): ``*`` within one path
    component, a trailing ``**`` everything below, the names sorted as
    strings, ``[]`` when nothing matches.  Otherwise the name is returned
    as-is, as the CLI runs it.

    Raises:
        ValueError: *scenario* is not a valid pattern (a ``**`` that is not a
            whole path component, a leading or trailing ``/`` or a ``..``
            component);
            :func:`run_scenarios` answers it with an error response.
    """
    if is_scenario_glob(scenario):
        return resolve_scenario_glob(scenario, scanner.scenario_conf_dirs())
    return [scenario]


# ── Request bodies ───────────────────────────────────────────────────────

#: The SLURM option fields that are text (``launcher.<key>``).
_SLURM_TEXT_FIELDS = ("partition", "time", "mem", "gres", "remote_cwd", "python")
#: The SLURM option fields that are numbers (the panel sends them as text).
_SLURM_NUMBER_FIELDS = ("array_parallelism", "cases_per_task", "start_stagger_seconds")


class BodyError(ValueError):
    """A request body that is not what its endpoint reads (answered with 400)."""


def _is_number(value: object) -> bool:
    """An int or a float, not a bool (which JSON keeps apart)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


async def _json_object(request: Request) -> dict[str, Any]:
    """The request's JSON body as an object; ``{}`` when there is none.

    The body must be sent as ``application/json``: any other type -- the
    ``text/plain`` a page on another site can send without a CORS preflight
    above all (#1844) -- is refused with 415, as is a body sent with no type.
    An empty body (with no type, or as ``application/json``) is no body, and
    keeps the defaults; ``/api/run`` refuses it, since it names no scenario
    (:func:`run_scenarios`).  A body that is not JSON -- cut off, garbled, not
    UTF-8 -- is refused, as is one that is JSON but not an object (``[1]``,
    ``"x"``, ``null``): read as no body, a truncated run request would run
    every scenario, and a resubmission drop its flags.

    Raises:
        HTTPException: 415, the body is not sent as ``application/json``.
        BodyError: The body is not JSON, or is JSON but not an object.
    """
    content_type = request.headers.get("content-type")
    raw = await request.body()
    if content_type is None:
        if raw:
            raise HTTPException(
                status_code=415, detail="the request body must be application/json"
            )
        return {}
    if not _is_json_type(content_type):
        raise HTTPException(
            status_code=415, detail="the request body must be application/json"
        )
    if not raw.strip():
        return {}
    try:
        body = json.loads(raw)
    except ValueError as exc:  # json.JSONDecodeError, UnicodeDecodeError
        raise BodyError("the request body is not valid JSON") from exc
    except RecursionError as exc:  # nested deeper than the parser goes
        raise BodyError("the request body is not valid JSON") from exc
    if not isinstance(body, dict):
        raise BodyError("the request body must be a JSON object")
    return body


def _check_slurm_fields(raw: object) -> dict[str, Any]:
    """The ``slurm`` field: an object of the run panel's SLURM options, or
    ``{}`` when absent or null.  Each option is checked for its type only;
    :meth:`slurm_launch.SlurmOptions.from_request` checks its value.

    Raises:
        BodyError: The field, or one of its options, has the wrong type.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise BodyError("slurm must be an object")
    for key in _SLURM_TEXT_FIELDS:
        value = raw.get(key)
        if value is not None and not isinstance(value, str) and not _is_number(value):
            raise BodyError(f"slurm.{key} must be text")
    for key in _SLURM_NUMBER_FIELDS:
        value = raw.get(key)
        if value is not None and not isinstance(value, str) and not _is_number(value):
            raise BodyError(f"slurm.{key} must be a number")
    setup = raw.get("setup")
    if setup is not None and not isinstance(setup, str):
        if not isinstance(setup, list) or not all(isinstance(x, str) for x in setup):
            raise BodyError("slurm.setup must be text or a list of strings")
    env = raw.get("env")
    if env is not None and not isinstance(env, str):
        if not isinstance(env, dict) or not all(
            isinstance(v, str) or _is_number(v) for v in env.values()
        ):
            raise BodyError(
                "slurm.env must be NAME=value lines or an object of text values"
            )
    return raw


@dataclass(frozen=True)
class RunBody:
    """The body of ``/api/run`` and ``/api/run/preview``, its types checked."""

    scenario: str = "*/*"
    extra_overrides: list[str] = field(default_factory=list)
    sweeper: str = ""
    #: ``local`` or ``slurm``.
    launcher: str = "local"
    #: The SLURM options (``launcher == "slurm"``), unchecked values.
    slurm: dict[str, Any] = field(default_factory=dict)


def parse_run_body(body: dict[str, Any]) -> RunBody:
    """Check the fields a run reads, before anything runs or is submitted.

    ``extra_overrides`` must be a list of strings (null or absent: none) --
    a string would otherwise be extended into the command one character at a
    time (#1500) -- and none may start with ``-``, a flag of ``scenario``
    rather than an override (:func:`check_extra_overrides`, #2440);
    ``scenario`` a string that is not blank (the run panel sends a
    whitespace-only field as ``""``, which would run ``scenario=``),
    ``sweeper`` a string or null,
    ``launcher`` ``"local"``, ``"slurm"`` or null, ``slurm`` an object or
    null.  Other fields are ignored.

    Raises:
        BodyError: A field has the wrong type or value.
    """
    scenario = body.get("scenario", "*/*")
    if not isinstance(scenario, str):
        raise BodyError("scenario must be a string")
    if not scenario.strip():
        raise BodyError(
            "scenario must not be blank: name the scenarios to run ('*/*' for all)"
        )
    extra = body.get("extra_overrides")
    if extra is None:
        extra = []
    if not isinstance(extra, list) or not all(isinstance(x, str) for x in extra):
        raise BodyError("extra_overrides must be a list of strings")
    try:
        check_extra_overrides(extra)
    except ValueError as exc:
        raise BodyError(str(exc)) from exc
    sweeper = body.get("sweeper")
    if sweeper is None:
        sweeper = ""
    if not isinstance(sweeper, str):
        raise BodyError("sweeper must be a string or null")
    launcher = body.get("launcher")
    if launcher is None:
        launcher = "local"
    if launcher not in ("local", "slurm"):
        raise BodyError("launcher must be 'local' or 'slurm'")
    return RunBody(
        scenario=scenario,
        extra_overrides=list(extra),
        sweeper=sweeper,
        launcher=launcher,
        slurm=_check_slurm_fields(body.get("slurm")),
    )


async def _run_body(request: Request) -> RunBody:
    """The run body of *request* (:func:`parse_run_body`).

    Raises:
        BodyError: The body is not a JSON object, or a field is wrong.
    """
    return parse_run_body(await _json_object(request))


def _refused(message: str) -> JSONResponse:
    """A run request refused before anything runs or is submitted: 400 with
    ``{"status": "error"}`` and why (#1964)."""
    return JSONResponse(
        status_code=400, content={"status": "error", "message": message}
    )


def _run_body_error(exc: BodyError) -> JSONResponse:
    """The 400 answer to a run body refused (``/api/run``'s error shape)."""
    return _refused(str(exc))


# ── Page routes ──────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Session list page."""
    sessions = scanner.scan_sessions(_base_path())
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "sessions": sessions,
            "page": "index",
        },
    )


@app.get("/session/{session_type}/{date}/{time}", response_class=HTMLResponse)
async def session_detail(
    request: Request, session_type: str, date: str, time: str
) -> HTMLResponse:
    """Session detail page showing all scenarios in the session."""
    directory = _session_dir_or_404(session_type, date, time)
    items = scanner.load_session(_base_path(), session_type, date, time)
    passed_count = sum(1 for it in items if it.passed is True)
    total_count = len(items)
    # The cases without a result to read (a SLURM batch's not collected, a
    # job's missing or unreadable result), counted as the session list
    # counts them (#2285); one without a verdict counts as failed.
    pending_count = sum(1 for it in items if it.pending)
    scheduler = _panel_scheduler(directory) if session_type == "batch" else None
    return templates.TemplateResponse(
        request=request,
        name="session.html",
        context={
            "items": items,
            "session_type": session_type,
            "date": date,
            "time": time,
            "passed_count": passed_count,
            "total_count": total_count,
            "pending_count": pending_count,
            "page": "session",
            "slurm": scheduler is not None,
            # A Flyte batch's panel offers no resubmit or cancel (#3150).
            "flyte": scheduler == "flyte",
        },
    )


@app.get(
    # :index (digits), so /session/.../odd is the ODD view's.
    "/session/{session_type}/{date}/{time}/{index:index}",
    response_class=HTMLResponse,
)
async def scenario_detail(
    request: Request, session_type: str, date: str, time: str, index: int
) -> HTMLResponse:
    """Individual scenario detail page with condition tree.

    404 for a case the session does not have (#2344): a multirun session's
    job that is not there, an index past a batch's cases, any but 0 of a
    single run.  A case that is there but has no result yet (a job still
    running, a batch's pending case) is served, saying so.
    """
    _session_dir_or_404(session_type, date, time)
    # Also load session items for navigation context
    items = scanner.load_session(_base_path(), session_type, date, time)
    # A single run is its directory, listed once it holds a case (with a
    # result or pending, #2667); one that crashed before it wrote any file
    # of its case is still served, its log and overrides.
    if not any(it.index == index for it in items) and not (
        session_type == "single" and index == 0
    ):
        raise HTTPException(status_code=404, detail="This session has no such case.")
    result = scanner.load_scenario(_base_path(), session_type, date, time, index)
    scenario_name = ""
    for it in items:
        if it.index == index:
            scenario_name = it.scenario_name
            break
    return templates.TemplateResponse(
        request=request,
        name="scenario.html",
        context={
            "result": result,
            "scenario_name": scenario_name,
            "session_type": session_type,
            "date": date,
            "time": time,
            "index": index,
            "page": "scenario",
            "recording": _recording_context(session_type, date, time, index),
        },
    )


def _case_path(session_type: str, date: str, time: str, index: int) -> str:
    return f"{session_type}/{date}/{time}/{index}"


def _recording_context(
    session_type: str, date: str, time: str, index: int
) -> dict[str, Any] | None:
    """What the scenario page shows of the case's Rerun recording, or
    ``None`` when the case has no trajectory log."""
    files = cases.case_files(_base_path(), session_type, date, time, index)
    if files is None or not own_file(files.trajectory):
        return None
    made = recordings.recording_path(files.trajectory)
    case = _case_path(session_type, date, time, index)
    converter = recordings.converter_available()
    return {
        "trajectory": str(files.trajectory.resolve()),
        "rrd": str(made.resolve()) if own_file(made) else None,
        "converter": converter,
        # Whether ``rrd_url`` and ``make_url`` can answer with a file: one is
        # made already (and no older than the log, beside it or in the cache),
        # or the converter can make it.  Otherwise both answer 503, so the page
        # offers neither the download link nor the viewer, and says what to
        # install instead.  (``rrd`` is not that test: a recording beside the
        # log may be older than it, and one kept in the cache is not there.)
        "downloadable": converter
        or recordings.existing_recording(files.trajectory) is not None,
        "install_hint": recordings.INSTALL_HINT,
        "make_url": f"/api/recording/{case}",
        "rrd_url": f"/recording/{case}.rrd",
        "viewer": recordings.web_viewer(),
    }


# ── API routes ───────────────────────────────────────────────────────────


@app.post("/api/refresh", response_class=HTMLResponse)
async def refresh(request: Request) -> HTMLResponse:
    """Clear cache and return updated session table partial."""
    scanner.clear_cache()
    sessions = scanner.scan_sessions(_base_path())
    return templates.TemplateResponse(
        request=request,
        name="partials/session_table.html",
        context={"sessions": sessions},
    )


@app.get("/api/scenarios")
async def list_scenarios() -> list[str]:
    """Return available scenario config names from the conf directory."""
    return scanner.list_scenario_configs()


@app.post("/api/run/preview", response_model=None)
async def run_preview(request: Request) -> dict[str, str] | JSONResponse:
    """Return the command that would be executed, for preview.

    Every argument is shell-quoted (:func:`shlex.quote`), so the preview can
    be pasted into a shell as it is.

    A body :func:`parse_run_body` refuses, or a SLURM option value that is
    not valid, is answered with 400 and the reason as the command's comment
    (``{"command": "# ..."}``).
    """
    try:
        body = await _run_body(request)
    except BodyError as exc:
        return JSONResponse(status_code=400, content={"command": f"# {exc}"})

    scenario = body.scenario
    extra_overrides = body.extra_overrides
    sweeper = body.sweeper

    if body.launcher == "slurm":
        try:
            options = slurm_launch.SlurmOptions.from_request(body.slurm)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"command": f"# {exc}"})
        cmd = slurm_launch.build_command(scenario, extra_overrides, sweeper, options)
        return {"command": " ".join(shlex.quote(c) for c in cmd)}

    cmd, note = runner.build_command(scenario, extra_overrides, sweeper)
    # Quoted as the SLURM preview is: the page lets it be selected and pasted
    # into a shell, where an unquoted glob or a space would change it (#1512).
    preview = " ".join(shlex.quote(c) for c in cmd)
    if note:
        preview += f"  # {note}"
    return {"command": preview}


def _resolve_sweeps(
    scenario_names: list[str], extra_overrides: list[str]
) -> tuple[list[list[str]], list[str]]:
    """Every job the sweeps of *scenario_names* expand to, and the errors.

    Blocking (Hydra, the Lanelet2 map, route searches): :func:`run_scenarios`
    runs it on a worker thread.  Hydra's global state is guarded by
    :data:`.sweep_resolver.HYDRA_LOCK` inside :func:`.sweep_resolver.resolve_sweep`.

    A scenario whose sweep expands to no case is an error of its own, as the
    lanelet sweeper and ``scenario-batch`` refuse it (#1407): a run missing a
    scenario it was asked for must not look like a complete one.
    """
    from ..odd.sampler import OddDraws  # noqa: PLC0415
    from ..sweeper.expand import EMPTY_SWEEP_MESSAGE  # noqa: PLC0415
    from .sweep_resolver import SweepResolutionError, resolve_sweep  # noqa: PLC0415

    overrides_list: list[list[str]] = []
    errors: list[str] = []
    # Scenarios on one ODD go on from each other's draws.
    drawn = OddDraws()
    for name in scenario_names:
        try:
            jobs = resolve_sweep(name, extra_overrides, drawn=drawn)
        except SweepResolutionError as exc:
            logger.error("Sweep resolution failed for %s: %s", name, exc)
            errors.append(str(exc))
            continue
        if not jobs:
            logger.error("Sweep resolution failed for %s: no case", name)
            errors.append(f"{name}: {EMPTY_SWEEP_MESSAGE}")
        overrides_list.extend(jobs)
    return overrides_list, errors


#: The answer to a run refused because another is still in progress.
_BUSY = {"status": "busy", "message": "A scenario run is already in progress"}


@app.post("/api/run", response_model=None)
async def run_scenarios(request: Request) -> dict[str, str] | JSONResponse:
    """Start scenario execution in background.

    The request body specifies the scenario pattern and options
    explicitly from the Run Options panel.  A local run is refused with
    409 (``{"status": "busy"}``) while another is in progress.  A body
    :func:`parse_run_body` refuses is answered with 400
    (``{"status": "error"}``) before anything runs or is submitted, and so
    is a request that cannot run: a pattern refused or matching nothing, a
    sweep that fails to expand, a SLURM option value that is not valid
    (#1964).

    The body must name the scenarios (``scenario``): an empty body, or one
    without the field, is refused rather than run as ``*/*`` -- every
    scenario is run only when asked for by name.  The Run panel always sends
    it.
    """
    try:
        raw = await _json_object(request)
        if "scenario" not in raw:
            raise BodyError(
                "scenario is required: name the scenarios to run ('*/*' for all)"
            )
        body = parse_run_body(raw)
    except BodyError as exc:
        return _run_body_error(exc)

    scenario = body.scenario
    extra_overrides = body.extra_overrides
    sweeper = body.sweeper

    if body.launcher == "slurm":
        return _submit_slurm(scenario, extra_overrides, sweeper, body.slurm)

    # A fast path: a sweep's resolution can load (or clone) a map, so a run
    # that would be refused is refused before it.  The claim in
    # runner.start_run stays the one that counts (#1345).
    if runner.is_running():
        return JSONResponse(status_code=409, content=_BUSY)

    try:
        scenario_names = _resolve_scenario_names(scenario)
    except ValueError as exc:
        return _refused(str(exc))
    if not scenario_names:
        return _refused(f"No scenarios match '{scenario}'")
    if is_scenario_glob(scenario):
        # The glob's scenarios that do not fit the map are skipped, with a
        # warning, as a batch of the same glob skips them (#2253).  Composes
        # Hydra and resolves the map: on a worker thread, as a sweep is.
        from ..map_fit import NothingFitsError  # noqa: PLC0415
        from .sweep_resolver import fitting_scenarios  # noqa: PLC0415

        try:
            scenario_names = await asyncio.to_thread(
                fitting_scenarios,
                scenario,
                scenario_names,
                extra_overrides,
                expanding=bool(sweeper),
            )
        except NothingFitsError as exc:
            return _refused(str(exc))

    if sweeper:
        # Expand each scenario's sweep in-process (no CARLA), as
        # scenario-batch does (sweeper.expand.expand_config): constraints,
        # route searches and ODD draws alike.  Each job is then run as a
        # plain single-scenario run.  Resolution composes Hydra, loads the
        # map and searches routes: it runs on a worker thread, so the loop
        # goes on serving other requests (#1345).
        overrides_list, errors = await asyncio.to_thread(
            _resolve_sweeps, scenario_names, extra_overrides
        )

        if errors:
            # Nothing runs: a run missing some of the scenarios asked for
            # would look like a complete one.
            return _refused("Sweep resolution failed: " + "; ".join(errors))
        # A scenario whose sweep expands to no case is one of the errors
        # (_resolve_sweeps refuses it, #1407), so every scenario gave a job.

        # The jobs were resolved with the extra overrides, and run with them
        # too, after each job's own (as /api/run/preview shows, and as
        # scenario-batch orders them).  Group results under one multirun/.
        started = runner.start_run(
            overrides_list,
            base_path=_base_path(),
            extra_overrides=extra_overrides,
            group_as_multirun=True,
        )
    else:
        # No sweeper: expand globs into individual jobs so progress
        # tracking reports each scenario separately (e.g. [2/5]).
        overrides_list = [[f"scenario={name}"] for name in scenario_names]
        started = runner.start_run(
            overrides_list,
            base_path=_base_path(),
            extra_overrides=extra_overrides,
            group_as_multirun=len(scenario_names) > 1,
        )

    if not started:
        return JSONResponse(status_code=409, content=_BUSY)
    return {"status": "started"}


@app.get("/api/run/status")
async def run_status() -> dict[str, Any]:
    """Return current run status without SSE streaming."""
    running, progress = runner.get_status()
    return {
        "running": running,
        "progress": progress.model_dump() if progress else None,
    }


@app.get("/api/run/progress")
async def run_progress(request: Request) -> StreamingResponse:
    """SSE endpoint for run progress updates.

    The stream ends on the run's ``done``, when the client goes away, or when
    the server begins to shut down (#1351).
    """

    async def event_stream() -> Any:
        while not _shutting_down:
            progress = runner.get_progress()
            if progress is None:
                # Not running; send idle event and close
                data = json.dumps(
                    RunProgress(
                        current=0, total=0, scenario_name="", status="idle"
                    ).model_dump()
                )
                yield f"data: {data}\n\n"
                break

            data = json.dumps(progress.model_dump())
            yield f"data: {data}\n\n"

            if progress.status == "done":
                break

            await asyncio.sleep(0.5)
            if await request.is_disconnected():
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── Rerun recordings ─────────────────────────────────────────────────────


def _trajectory_of(session_type: str, date: str, time: str, index: int) -> Path:
    files = cases.case_files(_base_path(), session_type, date, time, index)
    # A symbolic link may name a log outside the viewer's base (own_file()).
    if files is None or not own_file(files.trajectory):
        raise HTTPException(status_code=404, detail="This case has no trajectory log.")
    return files.trajectory


async def _recording_of(trajectory: Path) -> Path:
    """The case's recording, made in a worker thread if need be (the
    converter releases the GIL)."""
    try:
        return await asyncio.to_thread(recordings.ensure_recording, trajectory)
    except recordings.ConverterMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (recordings.RecordingError, OSError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/recording/{session_type}/{date}/{time}/{index:index}")
async def make_recording(
    session_type: str, date: str, time: str, index: int
) -> JSONResponse:
    """Make the case's Rerun recording if there is none yet; where it is.

    404 without a trajectory log, 503 (with the install hint) when a recording
    has to be made and the converter is not installed, 500 when it fails.
    """
    trajectory = _trajectory_of(session_type, date, time, index)
    try:
        path = await _recording_of(trajectory)
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.detail,
                "missing_converter": exc.status_code == 503,
                "install_hint": recordings.INSTALL_HINT,
            },
        )
    return JSONResponse(
        {
            "url": f"/recording/{_case_path(session_type, date, time, index)}.rrd",
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
        }
    )


@app.get("/recording/{session_type}/{date}/{time}/{index:index}.rrd")
async def recording_file(
    request: Request, session_type: str, date: str, time: str, index: int
) -> FileResponse:
    """The case's Rerun recording (made on the way if need be).

    A recording already made is served to any page, as before: a Rerun
    viewer hosted elsewhere may load its URL.  Making one -- converting
    the log and writing the file -- is a request another site may not make,
    so one sent cross-site is refused with 403 when there is none yet (#1850).
    The viewer's own pages make the recording first (``POST /api/recording``),
    so their GET always finds it.
    """
    trajectory = _trajectory_of(session_type, date, time, index)
    if recordings.existing_recording(trajectory) is None:
        refuse_cross_site(request)
    path = await _recording_of(trajectory)
    return FileResponse(
        path,
        media_type="application/octet-stream",
        # Its name beside the log, also when it is kept in the cache instead;
        # one that is not UTF-8 with U+FFFD, which a header can encode (#2767).
        filename=display_text(recordings.recording_path(trajectory).name),
        content_disposition_type="inline",
        # Asked again each time (the ETag keeps that cheap): a recording
        # carries its log's time (#3224), which can be long ago, and a
        # browser would otherwise reuse it on a guess of how fresh it is.
        headers={"Cache-Control": "no-cache"},
    )


#: The types of the web viewer's files.
_WEB_VIEWER_TYPES = {
    ".js": "text/javascript",
    ".wasm": "application/wasm",
    ".json": "application/json",
}

#: The web viewer's files, by the name the page asks for: the file, and its
#: type. They are the files a copy must hold to be served
#: (``recordings._WEB_VIEWER_FILES``, the one list of them), and ``re_viewer``:
#: ``index.js`` imports ``./re_viewer`` with no extension (as a bundler would
#: resolve it), which is ``re_viewer.js``.
_WEB_VIEWER_FILES = {
    name: (name, _WEB_VIEWER_TYPES[Path(name).suffix])
    for name in recordings._WEB_VIEWER_FILES
}
_WEB_VIEWER_FILES["re_viewer"] = _WEB_VIEWER_FILES["re_viewer.js"]


@app.get(recordings.LOCAL_ROUTE + "/{version}/{name}")
async def web_viewer_file(version: str, name: str) -> FileResponse:
    """A file of the web viewer this app serves itself (``recordings.web_viewer``)."""
    viewer = recordings.web_viewer()
    if (
        viewer.source != "local"
        or viewer.directory is None
        or version != viewer.version
        or name not in _WEB_VIEWER_FILES
    ):
        raise HTTPException(status_code=404)
    file_name, media_type = _WEB_VIEWER_FILES[name]
    return FileResponse(
        viewer.directory / file_name,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


# ── ODD results and comparison ───────────────────────────────────────────


def _parse_ref(ref: str) -> tuple[str, str, str] | None:
    parts = ref.strip("/").split("/")
    if len(parts) != 3:
        return None
    session_type, date, time = parts
    directory = cases.session_dir(_base_path(), session_type, date, time)
    # A session that does not exist is no ref, as it has no page
    # (_session_dir_or_404); a single run's URL does not name a batch, nor a
    # batch's a single run (#2543).
    if (
        directory is None
        or not directory.is_dir()
        or not cases.session_type_matches(directory, session_type)
    ):
        return None
    return session_type, date, time


def _family(results_: list[results.CaseResult]) -> set[str]:
    return {r.scenario for r in results_}


def _scenarios(summary: SessionSummary) -> set[str]:
    """The scenarios a session ran, named as :func:`_family` names them: a
    batch's entries name them as its summary does; a multirun or single
    session's are its ``scenario=`` override, which its summary (the result
    file's stem) does not give, so they are read from its overrides
    (:func:`results.session_scenarios`)."""
    if summary.session_type == "batch":
        return batch_scenarios(summary.scenario_name)
    return results.session_scenarios(
        _base_path(), summary.session_type, summary.date, summary.time
    )


def _openodd() -> Any:
    import openodd  # noqa: PLC0415 -- a Rust extension, loaded on first use

    return openodd


@app.get("/session/{session_type}/{date}/{time}/odd", response_class=HTMLResponse)
async def session_odd(
    request: Request, session_type: str, date: str, time: str
) -> HTMLResponse:
    """A session's results on its ODD: openodd's coverage matrix (cells
    coloured by what the runs in them did; a click drills into a cell), its
    plot of the drawn cases, and the cases in the cell drilled into."""
    _session_dir_or_404(session_type, date, time)
    found = await asyncio.to_thread(
        results.load_results, _base_path(), session_type, date, time
    )
    # Only the coverage documents openodd can read; the page names the
    # files it leaves out (#2012).
    documents = results.coverage_documents(found)
    skipped = results.skipped_coverage(found)
    openodd = _openodd()
    conditions = openodd.view.parse_conditions(request.query_params.getlist("at"))
    ref = _session_ref(session_type, date, time)
    link = f"/session/{ref}/odd?{{conditions}}"
    matrix_html = plot_html = ""
    if documents:
        view = openodd.CoverageView(documents)
        dx, dy = results.default_axes(found)
        x = _attribute(request.query_params.get("x"), view.attributes)
        y = _attribute(request.query_params.get("y"), view.attributes)
        if x is None and y is None and not conditions:
            x, y = _attribute(dx, view.attributes), _attribute(dy, view.attributes)
        matrix_html = view.html(
            x=x, y=y, conditions=conditions, id="odd-matrix", link=link
        )
        plot = openodd.CasePlot(documents)
        if plot.cases:
            px = _attribute(x or dx, plot.attributes)
            py = _attribute(y or dy, plot.attributes)
            plot_html = plot.html(
                x=px, y=py, id="odd-cases", link=f"/session/{ref}/odd?{{axes}}"
            )
    in_cell = results.cases_in_cell(found, conditions)
    return templates.TemplateResponse(
        request=request,
        name="odd.html",
        context={
            "page": "odd",
            "session_type": session_type,
            "date": date,
            "time": time,
            "ref": ref,
            "results": found,
            "in_cell": in_cell,
            "varying": results.varying_attributes(found),
            "conditions": conditions,
            "matrix_html": matrix_html,
            "plot_html": plot_html,
            "skipped": skipped,
            "oo_styles": openodd.view.styles(),
            "oo_script": openodd.view.script(),
            "metric_names": results.METRICS,
        },
    )


@app.get("/compare", response_class=HTMLResponse)
async def compare_sessions(request: Request) -> HTMLResponse:
    """Sessions of one scenario family compared: pass rates, each case's
    flip (matched by what it ran, not by position), metric deltas, and the
    pass rate of each ODD cell. ``?s=type/date/time`` per session (two or
    more; ordered oldest first, the first being the baseline)."""
    refs = [r for r in (_parse_ref(v) for v in request.query_params.getlist("s")) if r]
    refs = sorted(dict.fromkeys(refs), key=lambda r: (r[1], *session_order(r[2])))
    loaded = [
        (
            _session_ref(*ref),
            await asyncio.to_thread(results.load_results, _base_path(), *ref),
        )
        for ref in refs
    ]
    family: set[str] = set()
    for _, found in loaded:
        family |= _family(found)
    # The sessions offered: those picked, and those that ran a scenario of the
    # family (all when none is picked yet). Only scanned sessions are offered,
    # so a picked ref is offered only when it names a real session. The scan
    # stays on the event loop, as every other page's does (its cache is not
    # locked); only the reading of the sessions' overrides is threaded.
    selected = {ref for ref, _ in loaded}
    sessions = scanner.scan_sessions(_base_path())

    def offer() -> list[tuple[str, SessionSummary]]:
        out = []
        for summary in sessions:
            ref = _session_ref(summary.session_type, summary.date, summary.time)
            if not family or ref in selected or _scenarios(summary) & family:
                out.append((ref, summary))
        return out

    offered = await asyncio.to_thread(offer)
    comparison = None
    matrices: list[tuple[str, str]] = []
    # The coverage files each session's matrix leaves out, as openodd cannot
    # read them (#2012).
    skipped: list[tuple[str, list[str]]] = []
    if len(loaded) >= 2:
        every = [r for _, found in loaded for r in found]
        dx, dy = results.default_axes(every)
        x = request.query_params.get("x") or dx
        y = request.query_params.get("y") or dy
        comparison = results.compare(loaded, x=x, y=y)
        openodd = _openodd()
        for ref, found in loaded:
            documents = results.coverage_documents(found)
            names = results.skipped_coverage(found)
            if names:
                skipped.append((ref, names))
            if not documents:
                matrices.append((ref, ""))
                continue
            view = openodd.CoverageView(documents)
            matrices.append(
                (
                    ref,
                    view.html(
                        x=_attribute(x, view.attributes),
                        y=_attribute(y, view.attributes),
                        id=f"cmp-{len(matrices)}",
                        link=f"/session/{ref}/odd?{{conditions}}",
                    ),
                )
            )
    attributes = sorted({a for _, found in loaded for r in found for a in r.buckets})
    return templates.TemplateResponse(
        request=request,
        name="compare.html",
        context={
            "page": "compare",
            "selected": [ref for ref, _ in loaded],
            "offered": offered,
            "comparison": comparison,
            # Each session's pending cases, which the pass rates leave out.
            "pending": [results.pending_count(found) for _, found in loaded],
            "matrices": matrices,
            "skipped": skipped,
            "attributes": attributes,
            "metric_names": results.METRICS,
            "oo_styles": _openodd().view.styles() if matrices else "",
            "oo_script": _openodd().view.script() if matrices else "",
        },
    )


@app.get("/compare/runs", response_class=HTMLResponse)
async def compare_runs(request: Request) -> HTMLResponse:
    """The same case's runs side by side, each in a Rerun web viewer:
    ``?run=type/date/time/index`` per run."""
    runs: list[dict[str, Any]] = []
    for value in request.query_params.getlist("run")[:4]:
        ref, _, index = value.strip("/").rpartition("/")
        parsed = _parse_ref(ref)
        # is_index(): ASCII digits ("²".isdigit() is true, and int() refuses
        # it), not too many to be a case (#1964); a ref that is none is
        # skipped, as an unknown session is.
        if parsed is None or not is_index(index):
            continue
        found = await asyncio.to_thread(
            results.load_results, _base_path(), *parsed, metrics=False
        )
        case = next((r for r in found if r.index == int(index)), None)
        runs.append(
            {
                "ref": ref,
                "index": int(index),
                "case": case,
                "recording": _recording_context(*parsed, int(index)),
            }
        )
    return templates.TemplateResponse(
        request=request,
        name="compare_runs.html",
        context={
            "page": "compare_runs",
            "runs": runs,
            "viewer": recordings.web_viewer(),
            "converter": recordings.converter_available(),
            "install_hint": recordings.INSTALL_HINT,
        },
    )


# ── SLURM ────────────────────────────────────────────────────────────────


def _submit_slurm(
    scenario: str, extra_overrides: list[str], sweeper: str, raw: dict[str, Any]
) -> dict[str, str] | JSONResponse:
    """Submit the batch through SLURM (``launcher=slurm --no-wait``); *raw*
    is the ``slurm`` field, its types checked (:func:`parse_run_body`).

    Refused with 400 for an option value that is not valid, 503 where SLURM
    is not available, 409 while another submission is being made, each with
    ``{"status": "error"}`` and why (#1964)."""
    available, reason = slurm_launch.availability()
    if not available:
        # Not here (no sbatch): 503, as the batch actions answer it.
        return JSONResponse(
            status_code=503, content={"status": "error", "message": reason}
        )
    try:
        options = slurm_launch.SlurmOptions.from_request(raw)
    except ValueError as exc:
        return _refused(str(exc))
    command = slurm_launch.build_command(scenario, extra_overrides, sweeper, options)
    try:
        slurm_launch.start_submit(command, _base_path())
    except RuntimeError as exc:
        # Another submission is still being made: 409, as a busy local run.
        return JSONResponse(
            status_code=409, content={"status": "error", "message": str(exc)}
        )
    return {"status": "submitting"}


@app.get("/api/launchers")
async def launchers() -> dict[str, Any]:
    """Which launchers a run can use here: ``local`` always, ``slurm`` where
    sbatch and squeue are (with the partitions sinfo lists), else why not."""
    available, reason = slurm_launch.availability()
    return {
        "local": {"available": True},
        "slurm": {
            "available": available,
            "reason": reason,
            "partitions": await asyncio.to_thread(slurm_launch.partitions)
            if available
            else [],
        },
    }


def _session_of(batch_dir: str | None) -> str | None:
    """``/session/batch/<date>/<time>`` of a batch directory under the base."""
    if not batch_dir:
        return None
    return batch_session_url(batch_dir, _base_path())


@app.get("/api/slurm/submission")
async def slurm_submission() -> dict[str, Any]:
    """The batch this viewer last submitted: ``submitting``, ``submitted``
    (with its session's page) or ``failed`` (with the output)."""
    record = slurm_launch.submission()
    if record is None:
        return {"state": "none"}
    out = record.to_dict()
    out["session_url"] = _session_of(record.batch_dir)
    if record.state != "submitting":
        scanner.clear_cache()
    return out


def _own_manifest(directory: Path) -> bool:
    """Whether batch *directory* has a SLURM manifest of its own: one that is
    a symbolic link, or under a ``slurm`` that is one, is none, as its
    session page counts it (``cases._own_member``, #2543)."""
    return cases._own_member(directory, "slurm", "manifest.json") is not None


def _panel_scheduler(directory: Path) -> str | None:
    """Whether batch *directory*'s page shows the SLURM panel, and for which
    scheduler: ``None`` unless :func:`slurm_status` answers for it -- a
    manifest of its own (:func:`_own_manifest`, as :func:`_slurm_batch`
    asks) that :func:`.slurm_launch.batch_status` can read. A panel shown
    for a batch its own API refuses would poll "Not a SLURM batch" for
    ever. Else ``"flyte"`` for a ``launcher=flyte`` batch (its manifest or
    first submission's record, as ``batch_status`` decides it, #3150), whose
    panel is rendered without the SLURM-only actions, and ``"slurm"``."""
    if not _own_manifest(directory):
        return None
    layout = BatchLayout(directory, own_files=True)
    try:
        manifest = layout.read_manifest()
    except (FileNotFoundError, ValueError, OSError, RecursionError):
        return None
    return "flyte" if manifest.is_flyte() or is_flyte_batch(layout) else "slurm"


def _slurm_batch(date: str, time: str) -> Path:
    """The directory of SLURM batch *date*/*time*, or 404: one without a
    manifest of its own (:func:`_own_manifest`) is no batch; its panel must
    not show what a link names either."""
    directory = cases.session_dir(_base_path(), "batch", date, time)
    if directory is None or not _own_manifest(directory):
        raise HTTPException(status_code=404, detail="Not a SLURM batch")
    return directory


@app.get("/api/slurm/{date}/{time}/status")
async def slurm_status(date: str, time: str) -> dict[str, Any]:
    """A SLURM batch's cases, jobs and tasks (``squeue``)."""
    status = await asyncio.to_thread(
        slurm_launch.batch_status, _slurm_batch(date, time)
    )
    if status is None:
        raise HTTPException(status_code=404, detail="Not a SLURM batch")
    available, reason = slurm_launch.availability()
    status["slurm_available"] = available
    status["slurm_reason"] = reason
    return status


@app.post("/api/slurm/{date}/{time}/{action}")
async def slurm_action(
    request: Request, date: str, time: str, action: str
) -> JSONResponse:
    """``scenario-slurm resubmit|collect|cancel`` on the batch: ``ok`` when it
    did what was asked -- for ``collect``, when it collected the batch, even
    with cases that failed (``code`` 1).

    ``resubmit`` takes ``{"failed": bool, "array_parallelism": n,
    "cases_per_task": n}`` and submits without waiting; a body that is not
    a JSON object, or a field of the wrong type, is refused with 400.
    """
    directory = _slurm_batch(date, time)
    if action not in ("resubmit", "collect", "cancel"):
        raise HTTPException(status_code=404)
    if action != "collect":
        available, reason = slurm_launch.availability()
        if not available:
            return JSONResponse(
                status_code=503, content={"ok": False, "output": reason}
            )
    # Acting on no record reached through a symbolic link, as the panel
    # shows none (#2549).
    args = ["--own-files", action, str(directory)]
    if action == "resubmit":
        try:
            body = await _json_object(request)
        except BodyError as exc:
            return JSONResponse(
                status_code=400, content={"ok": False, "output": str(exc)}
            )
        failed = body.get("failed")
        if failed is not None and not isinstance(failed, bool):
            # "false" would otherwise be true.
            return JSONResponse(
                status_code=400,
                content={"ok": False, "output": "failed must be true or false"},
            )
        if failed:
            args.append("--failed")
        for key in ("array_parallelism", "cases_per_task"):
            value = body.get(key)
            if value is not None and not (isinstance(value, str) or _is_number(value)):
                return JSONResponse(
                    status_code=400,
                    content={
                        "ok": False,
                        "output": f"{key} must be a positive integer",
                    },
                )
            # Stripped, and unset when blank, as the run panel's
            # SlurmOptions.from_request reads it (#2183).
            text = "" if value is None else str(value).strip()
            if text:
                # Read as the run panel reads its counts (#2601): 2, "2" or
                # 2.0, not "+3" or 2.5.
                count = slurm_launch.parse_count(text)
                if count is None or count < 1:
                    return JSONResponse(
                        status_code=400,
                        content={
                            "ok": False,
                            "output": f"{key} must be a positive integer",
                        },
                    )
                args.extend([f"--{key.replace('_', '-')}", str(count)])
        args.append("--no-wait")
    if action == "collect":
        # Exit 1 is "collected, a case failed" only when collect wrote its
        # record; an ``Error:`` or a traceback exits 1 too (#1746).
        ok, code, output = await asyncio.to_thread(slurm_launch.run_collect, directory)
    else:
        code, output = await asyncio.to_thread(slurm_launch.run_cli, args)
        ok = code == 0
    scanner.clear_cache()
    return JSONResponse({"ok": ok, "code": code, "output": output})
