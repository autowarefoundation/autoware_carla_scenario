"""The Lanelet2 map viewer the Scenario Editor mounts, and its lanelet picker.

Where the spawn preview loads the viewer from (:func:`map_viewer_url`), which
of its layers a click may land on to name a lanelet
(:data:`LANELET_PICK_LAYERS`) and the DOM id of a lanelet field's match
readout (:func:`picker_matches_id`).

Kept apart from :mod:`.app` (which imports fastapi and pydantic) so the
library check compiles it; :mod:`.app` re-exports every name.
"""

from __future__ import annotations

import os

__all__ = [
    "DEFAULT_MAP_VIEWER_URL",
    "LANELET_PICK_LAYERS",
    "MAP_VIEWER_ENV",
    "map_viewer_url",
    "picker_matches_id",
]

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
