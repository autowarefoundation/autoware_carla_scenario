"""The Scenario Editor's map viewer and lanelet picker (``editor.map_viewer``).

The ``_OLD_*`` constants and the ``_old_*()`` functions below are
``editor/app.py``'s ``MAP_VIEWER_ENV``, ``DEFAULT_MAP_VIEWER_URL``,
``LANELET_PICK_LAYERS``, ``picker_matches_id()`` and ``map_viewer_url()`` as
they were before they moved into the library check, copied verbatim but for
their names.  What ``editor.map_viewer`` has now must do the same: hold the
same values, and return the same value, of the same type, or raise the same
exception with the same message.
"""

from __future__ import annotations

import os
import random
from typing import Any, Callable

import pytest

from autoware_carla_scenario.editor import app, map_viewer

# -- the oracles: editor/app.py as it was --------------------------------------

_OLD_MAP_VIEWER_ENV = "SCENARIO_EDITOR_MAP_VIEWER"
_OLD_DEFAULT_MAP_VIEWER_URL = "https://hakuturu583.github.io/simple_lanelet2/viewer.js"
_OLD_LANELET_PICK_LAYERS = ("lanelet_fill", "centerline", "direction")


def _old_picker_matches_id(slot_key: str) -> str:
    """Return the DOM id of the match readout for one lanelet field.

    Every lanelet field on the inspector has its picker in the page at once, so
    the readout cannot simply be ``#picker-matches``: the second one would be a
    duplicate id, and htmx would swap the wrong panel.  Derived from the slot
    key in one place so the panel and the button that refreshes it cannot
    disagree about what it is called.
    """
    return "picker-matches-" + slot_key.replace(".", "-")


def _old_map_viewer_url() -> str:
    """Return the URL the spawn preview loads the map viewer from."""
    # Blank is unset, as for the other editor variables: an empty URL would
    # mount no viewer at all.
    return (
        os.environ.get(_OLD_MAP_VIEWER_ENV) or ""
    ).strip() or _OLD_DEFAULT_MAP_VIEWER_URL


# -- examples ------------------------------------------------------------------


def test_app_re_exports_the_checked_names() -> None:
    assert app.map_viewer_url is map_viewer.map_viewer_url
    assert app.picker_matches_id is map_viewer.picker_matches_id
    assert app.LANELET_PICK_LAYERS is map_viewer.LANELET_PICK_LAYERS
    assert app.MAP_VIEWER_ENV is map_viewer.MAP_VIEWER_ENV
    assert app.DEFAULT_MAP_VIEWER_URL is map_viewer.DEFAULT_MAP_VIEWER_URL


def test_the_constants_hold_the_old_values() -> None:
    constants = [
        (map_viewer.MAP_VIEWER_ENV, _OLD_MAP_VIEWER_ENV),
        (map_viewer.DEFAULT_MAP_VIEWER_URL, _OLD_DEFAULT_MAP_VIEWER_URL),
        (map_viewer.LANELET_PICK_LAYERS, _OLD_LANELET_PICK_LAYERS),
    ]
    for new, old in constants:
        assert (type(new), new) == (type(old), old)


@pytest.mark.parametrize(
    ("slot_key", "dom_id"),
    [
        ("", "picker-matches-"),
        ("spawn", "picker-matches-spawn"),
        ("entities.ego.spawn", "picker-matches-entities-ego-spawn"),
        ("a..b.", "picker-matches-a--b-"),
        ("a-b_c", "picker-matches-a-b_c"),
    ],
)
def test_picker_matches_id(slot_key: str, dom_id: str) -> None:
    assert map_viewer.picker_matches_id(slot_key) == dom_id


@pytest.mark.parametrize("value", ["", " ", "\t\n"])
def test_a_blank_variable_is_the_default(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(map_viewer.MAP_VIEWER_ENV, value)
    assert map_viewer.map_viewer_url() == map_viewer.DEFAULT_MAP_VIEWER_URL


def test_the_variable_names_the_viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(map_viewer.MAP_VIEWER_ENV, "  /vendor/viewer.js\n")
    assert map_viewer.map_viewer_url() == "/vendor/viewer.js"
    monkeypatch.delenv(map_viewer.MAP_VIEWER_ENV)
    assert map_viewer.map_viewer_url() == map_viewer.DEFAULT_MAP_VIEWER_URL


# -- the differential check ----------------------------------------------------

_ALPHABET = "ab.-_ /:\t\n"


def _text(rng: random.Random) -> str:
    """A short ASCII text, heavy on dots, dashes and white space."""
    return "".join(rng.choice(_ALPHABET) for _ in range(rng.randrange(0, 12)))


def _outcome(call: Callable[[], Any]) -> tuple[str, Any]:
    try:
        value = call()
    except Exception as exc:  # noqa: BLE001 -- compared, not swallowed
        return ("raise", (type(exc), str(exc)))
    return ("return", (type(value), value))


def test_picker_matches_id_matches_the_old_code() -> None:
    rng = random.Random(20261206)
    for _ in range(5000):
        slot_key = _text(rng)
        assert _outcome(lambda: map_viewer.picker_matches_id(slot_key)) == _outcome(
            lambda: _old_picker_matches_id(slot_key)
        ), slot_key


def test_map_viewer_url_matches_the_old_code(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(1206)
    for _ in range(2000):
        if rng.random() < 0.2:
            monkeypatch.delenv(map_viewer.MAP_VIEWER_ENV, raising=False)
            value = None
        else:
            value = _text(rng)
            monkeypatch.setenv(map_viewer.MAP_VIEWER_ENV, value)
        assert _outcome(map_viewer.map_viewer_url) == _outcome(
            _old_map_viewer_url
        ), value
