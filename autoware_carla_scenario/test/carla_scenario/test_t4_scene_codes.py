"""The T4Scene contract's codes the converter writes (``t4_scene.codes``).

The ``_OLD_*`` constants and the ``_old_*()`` functions below are
``t4_scene/convert.py``'s codes, ``_label()``, ``_xyz()`` and ``_nullable()``
as they were before they moved into the library check, copied verbatim but
for their names.  What ``t4_scene.convert`` has now must do the same: hold
the same values, return the same value, of the same type, or raise the same
exception with the same message.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any, Callable, Optional

import pytest

from autoware_carla_scenario.constants import CARLA_BICYCLE_BLUEPRINTS
from autoware_carla_scenario.t4_scene import codes, convert

# -- the oracles: t4_scene/convert.py as it was --------------------------------

_OLD_VEHICLE = 1
_OLD_BICYCLE = 6
_OLD_PEDESTRIAN = 7
_OLD_COLORS = {"red": 1, "yellow": 2, "green": 3}
_OLD_CIRCLE = 1
_OLD_STATUS_UNKNOWN, _OLD_STATUS_OFF, _OLD_STATUS_ON = 0, 1, 2
_OLD_STATUSES = {**dict.fromkeys(_OLD_COLORS, _OLD_STATUS_ON), "off": _OLD_STATUS_OFF}
_OLD_TURN_INDICATORS = {"off": 1, "left": 2, "right": 3, "hazard": 4}


def _old_xyz(values: Sequence[Optional[float]]) -> tuple[float, float, float]:
    """The first three of *values* as floats, null (an unknown value: the
    log writes a non-finite one as null) as NaN."""
    return (
        _old_nullable(values[0]),
        _old_nullable(values[1]),
        _old_nullable(values[2]),
    )


def _old_nullable(value: Optional[float]) -> float:
    """*value* as a float, null as NaN."""
    return float("nan") if value is None else float(value)


def _old_label(type_id: str) -> int:
    """The contract's category of a road user of blueprint *type_id*: a
    walker a pedestrian, one of CARLA's bicycles a bicycle (as WOSAC tells a
    cyclist, ``CARLA_BICYCLE_BLUEPRINTS``), any other vehicle a vehicle."""
    if type_id.startswith("walker."):
        return _OLD_PEDESTRIAN
    if type_id in CARLA_BICYCLE_BLUEPRINTS:
        return _OLD_BICYCLE
    return _OLD_VEHICLE


# -- examples ------------------------------------------------------------------


def test_convert_re_exports_the_checked_codes() -> None:
    assert convert._label is codes.object_label
    assert convert._xyz is codes.nullable_xyz
    assert convert._nullable is codes.nullable_float
    assert convert._COLORS is codes.COLORS
    assert convert._STATUSES is codes.STATUSES
    assert convert._TURN_INDICATORS is codes.TURN_INDICATORS


def test_the_codes_hold_the_old_values() -> None:
    constants = [
        (convert._VEHICLE, _OLD_VEHICLE),
        (convert._BICYCLE, _OLD_BICYCLE),
        (convert._PEDESTRIAN, _OLD_PEDESTRIAN),
        (convert._CIRCLE, _OLD_CIRCLE),
        (convert._STATUS_UNKNOWN, _OLD_STATUS_UNKNOWN),
        (convert._STATUS_OFF, _OLD_STATUS_OFF),
        (convert._STATUS_ON, _OLD_STATUS_ON),
    ]
    for new, old in constants:
        assert (type(new), new) == (type(old), old)
    tables = [
        (convert._COLORS, _OLD_COLORS),
        (convert._STATUSES, _OLD_STATUSES),
        (convert._TURN_INDICATORS, _OLD_TURN_INDICATORS),
    ]
    for new_table, old_table in tables:
        # The same keys, in the same order, with the same values.
        assert list(new_table.items()) == list(old_table.items())


@pytest.mark.parametrize(
    ("type_id", "label"),
    [
        ("walker.pedestrian.0001", 7),
        ("walker.", 7),
        ("vehicle.bh.crossbike", 6),
        ("vehicle.diamondback.century", 6),
        ("vehicle.gazelle.omafiets", 6),
        ("vehicle.yamaha.yzf", 1),
        ("vehicle.bh.crossbike ", 1),
        ("Walker.pedestrian.0001", 1),
        ("", 1),
    ],
)
def test_object_label(type_id: str, label: int) -> None:
    assert codes.object_label(type_id) == label


def test_nullable_reads_null_as_nan() -> None:
    assert codes.nullable_xyz([1, None, 2.5])[0] == 1.0
    assert codes.nullable_xyz([1, None, 2.5])[2] == 2.5
    assert codes.nullable_float(None) != codes.nullable_float(None)  # NaN


# -- the differential check ----------------------------------------------------


def _outcome(call: Callable[[], Any]) -> tuple[Any, ...]:
    try:
        result = call()
    except Exception as error:  # noqa: BLE001 -- compared, not handled
        return ("raised", type(error), str(error))
    return ("returned", repr(result), type(result))


_VALUE_EDGES: list[Any] = [
    None,
    0,
    -1,
    True,
    False,
    2**53 + 1,
    10**308,
    10**309,
    10**400,
    0.0,
    -0.0,
    1.5,
    1e300,
    5e-324,
    float("inf"),
    float("-inf"),
    float("nan"),
    "1.5",
    " 2 ",
    "inf",
    "nan",
    "abc",
    "",
    b"1",
    [],
    {},
    complex(1, 0),
    object(),
]

_ID_PIECES = [
    "walker.",
    "vehicle.",
    "pedestrian",
    "bh.crossbike",
    "diamondback.century",
    "gazelle.omafiets",
    *CARLA_BICYCLE_BLUEPRINTS,
    *"abcxyz019_-. W",
    "\u00e9",
    "\u0661",
    "\n",
]

_STATE_PIECES = [*_OLD_COLORS, *_OLD_STATUSES, *_OLD_TURN_INDICATORS, "Red", "unknown"]


def _random_value(rng: random.Random) -> Any:
    roll = rng.random()
    if roll < 0.3:
        return rng.choice(_VALUE_EDGES)
    if roll < 0.5:
        return rng.randint(-(10**20), 10**20)
    if roll < 0.8:
        return rng.uniform(-1e6, 1e6)
    if roll < 0.9:
        return str(rng.uniform(-100.0, 100.0))
    return rng.choice([10**400, -(10**400), None])


def _random_values(rng: random.Random) -> Any:
    items = [_random_value(rng) for _ in range(rng.randint(0, 5))]
    shape = rng.random()
    if shape < 0.6:
        return items
    if shape < 0.8:
        return tuple(items)
    if shape < 0.9:
        return "".join(rng.choice("0123456789.") for _ in range(rng.randint(0, 5)))
    return rng.choice([None, 3, {}, {0: 1.0, 1: 2.0, 2: 3.0}, range(4)])


def test_the_codes_match_the_old_code_on_random_inputs() -> None:
    rng = random.Random(20261206)
    for _ in range(20_000):
        type_id = "".join(rng.choice(_ID_PIECES) for _ in range(rng.randint(0, 4)))
        assert _outcome(lambda: convert._label(type_id)) == _outcome(
            lambda: _old_label(type_id)
        ), type_id
        value = _random_value(rng)
        assert _outcome(lambda: convert._nullable(value)) == _outcome(
            lambda: _old_nullable(value)
        ), value
        values = _random_values(rng)
        assert _outcome(lambda: convert._xyz(values)) == _outcome(
            lambda: _old_xyz(values)
        ), values
        state = "".join(rng.choice(_STATE_PIECES) for _ in range(rng.randint(0, 2)))
        for new_table, old_table in [
            (convert._COLORS, _OLD_COLORS),
            (convert._STATUSES, _OLD_STATUSES),
            (convert._TURN_INDICATORS, _OLD_TURN_INDICATORS),
        ]:
            assert new_table.get(state, 0) == old_table.get(state, 0), state


def test_the_codes_match_the_old_code_on_every_edge() -> None:
    for value in _VALUE_EDGES:
        assert _outcome(lambda: convert._nullable(value)) == _outcome(
            lambda: _old_nullable(value)
        ), value
        for values in ([value] * 3, (value, 0.0, 1.0), [1.0, 2.0, value], [value]):
            assert _outcome(lambda: convert._xyz(values)) == _outcome(
                lambda: _old_xyz(values)
            ), values
