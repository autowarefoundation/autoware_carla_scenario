"""An entity's kind, default blueprint and colour, moved out of the pydantic
:mod:`~autoware_carla_scenario.authoring.models` into the checked
:mod:`~autoware_carla_scenario.authoring.entity_kinds`.

The code moved verbatim.  These tests hold it to the code it replaces over
many generated inputs, results and exceptions alike, and check that the
models still hand out the same objects under their old names.
"""

from __future__ import annotations

import random
import string
from typing import Any

import pytest

from autoware_carla_scenario.authoring import entity_kinds, models
from autoware_carla_scenario.authoring.entity_kinds import (
    AUTO_MODEL,
    COLOR_KINDS,
    DEFAULT_MODELS,
    NAMED_COLORS,
    PEDESTRIAN_AUTO_MODELS,
    actor_kind,
    color_attribute,
)

# ---------------------------------------------------------------------------
# The code authoring.models ran before, verbatim but for the names.
# ---------------------------------------------------------------------------

_OLD_ACTS_AS: dict[str, str] = {"motorcycle": "vehicle", "bicycle": "vehicle"}


def _old_actor_kind(kind: str) -> str:
    return _OLD_ACTS_AS.get(kind, kind)


_OLD_NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (10, 10, 10),
    "dark_grey": (50, 50, 50),
    "grey": (128, 128, 128),
    "silver": (192, 192, 192),
    "white": (245, 245, 245),
    "red": (200, 20, 20),
    "dark_red": (100, 10, 10),
    "blue": (20, 40, 200),
    "dark_blue": (10, 20, 80),
    "green": (20, 160, 40),
    "dark_green": (10, 60, 20),
    "yellow": (230, 200, 20),
    "orange": (240, 120, 20),
}


def _old_color_attribute(text: str) -> str:
    raw = str(text).strip()
    name = raw.lower().replace("-", "_").replace(" ", "_").replace("gray", "grey")
    if name in _OLD_NAMED_COLORS:
        return ",".join(str(c) for c in _OLD_NAMED_COLORS[name])
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) == 3 and all(part.isdigit() for part in parts):
        channels = [int(part) for part in parts]
        if all(0 <= c <= 255 for c in channels):
            return ",".join(str(c) for c in channels)
    raise ValueError(
        f"{raw!r} is no colour: write it R,G,B (three whole numbers 0-255, "
        "e.g. 50,50,50) or one of " + ", ".join(sorted(_OLD_NAMED_COLORS)) + "."
    )


def _outcome(function: Any, *args: Any) -> tuple[str, type, Any]:
    try:
        result = function(*args)
    except Exception as exc:  # noqa: BLE001 -- compared, not handled
        return ("raised", type(exc), str(exc))
    return ("returned", type(result), result)


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------


def test_the_models_re_export_the_same_objects() -> None:
    for name in entity_kinds.__all__:
        assert getattr(models, name) is getattr(entity_kinds, name)
        assert name in models.__all__


def test_the_tables_are_unchanged() -> None:
    assert NAMED_COLORS == _OLD_NAMED_COLORS
    assert list(NAMED_COLORS) == list(_OLD_NAMED_COLORS)
    assert DEFAULT_MODELS == {
        "ego": "vehicle.mini.cooper",
        "vehicle": "vehicle.mini.cooper",
        "motorcycle": "auto",
        "bicycle": "auto",
        "pedestrian": "walker.pedestrian.0015",
        # A static obstacle placed and named as an entity.
        "prop": "static.prop.constructioncone",
    }
    assert AUTO_MODEL == "auto"
    assert PEDESTRIAN_AUTO_MODELS == ("auto", "auto:child", "auto:adult")
    assert COLOR_KINDS == frozenset({"ego", "vehicle", "motorcycle", "bicycle"})


def test_the_capability_tables_cover_the_kinds() -> None:
    assert list(entity_kinds.BLUEPRINT_FAMILIES) == list(DEFAULT_MODELS)
    assert entity_kinds.PROP_KINDS == frozenset({"prop"})
    for kind in entity_kinds.PROP_KINDS:
        assert DEFAULT_MODELS[kind].startswith("static.prop.")
    for table in (
        COLOR_KINDS,
        entity_kinds.SPEED_KINDS,
        entity_kinds.SIZED_KINDS,
        entity_kinds.PROP_KINDS,
    ):
        assert table <= set(DEFAULT_MODELS)
    # A prop is the blueprint it names, and nothing drives it.
    assert not entity_kinds.PROP_KINDS & entity_kinds.SIZED_KINDS
    assert not entity_kinds.PROP_KINDS & entity_kinds.SPEED_KINDS
    # Derived from the families: held to what each kind may be given.
    assert entity_kinds.SPEED_KINDS == frozenset(
        {"ego", "vehicle", "motorcycle", "bicycle"}
    )
    assert entity_kinds.SIZED_KINDS == frozenset(
        {"ego", "vehicle", "motorcycle", "bicycle", "pedestrian"}
    )
    # Every kind with no initial speed has the validator's reason why.
    from autoware_carla_scenario.authoring.validator import _NO_SPEED

    assert set(_NO_SPEED) == set(DEFAULT_MODELS) - entity_kinds.SPEED_KINDS


@pytest.mark.parametrize(
    ("kind", "acts_as"),
    [
        ("motorcycle", "vehicle"),
        ("bicycle", "vehicle"),
        ("vehicle", "vehicle"),
        ("pedestrian", "pedestrian"),
        ("ego", "ego"),
    ],
)
def test_actor_kind(kind: str, acts_as: str) -> None:
    assert actor_kind(kind) == acts_as


@pytest.mark.parametrize(
    ("text", "attribute"),
    [
        ("dark_grey", "50,50,50"),
        ("Dark-Gray", "50,50,50"),
        (" dark grey ", "50,50,50"),
        ("1, 2 ,3", "1,2,3"),
        ("007,0,255", "7,0,255"),
    ],
)
def test_color_attribute(text: str, attribute: str) -> None:
    assert color_attribute(text) == attribute


@pytest.mark.parametrize("text", ["", "256,0,0", "1,2", "1,2,3,4", "-1,0,0", "teal"])
def test_color_attribute_refuses(text: str) -> None:
    with pytest.raises(ValueError, match="is no colour"):
        color_attribute(text)


# ---------------------------------------------------------------------------
# The differential check
# ---------------------------------------------------------------------------

_PIECES = ["0", "255", "256", "-1", "01", " 3 ", "\t5", "²", "x", "1.5", "", "+1"]


def _color_text(rng: random.Random) -> str:
    roll = rng.random()
    if roll < 0.3:
        name = rng.choice(list(_OLD_NAMED_COLORS))
        return rng.choice(
            [
                name,
                name.upper(),
                name.replace("_", "-"),
                name.replace("_", " "),
                name.replace("grey", "gray"),
                f" {name} ",
                name + "x",
            ]
        )
    if roll < 0.75:
        separator = rng.choice([",", ", ", " ,", ",,"])
        count = rng.choice([2, 3, 3, 3, 4])
        return separator.join(rng.choice(_PIECES) for _ in range(count))
    alphabet = string.printable + "²　"
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))


def test_color_attribute_matches_the_old_code() -> None:
    rng = random.Random(2026)
    for _ in range(5000):
        text = _color_text(rng)
        assert _outcome(color_attribute, text) == _outcome(
            _old_color_attribute, text
        ), text


def test_actor_kind_matches_the_old_code() -> None:
    rng = random.Random(2026)
    kinds = ["ego", "vehicle", "motorcycle", "bicycle", "pedestrian", "", "Bicycle"]
    for _ in range(2000):
        kind = (
            rng.choice(kinds)
            if rng.random() < 0.7
            else "".join(rng.choice(string.ascii_lowercase) for _ in range(5))
        )
        assert _outcome(actor_kind, kind) == _outcome(_old_actor_kind, kind)
