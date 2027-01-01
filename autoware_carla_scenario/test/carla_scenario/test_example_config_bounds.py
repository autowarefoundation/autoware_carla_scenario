"""The built-in scenario configs refuse a value out of its bounds when they
are built, naming its key as ``scenario.<key>`` (#1815, #1816).

A threshold at 0 or below makes the check that reads it vacuous (#1815), and
the other values here were refused only by a lower-level class once CARLA was
up (#1816).  ``check_batch_configs`` builds the config
(``_check_scenario_config``), so a batch refuses them before anything starts.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from omegaconf import OmegaConf

from autoware_carla_scenario.examples import run
from autoware_carla_scenario.examples.configs import (
    CUT_IN_SIDES,
    GREEN_DEPARTURE_CHECK_SECONDS,
    TURN_DIRECTIONS,
    AdversityConfig,
    CutInConfig,
    IntersectionPassingConfig,
    LaneChangeConfig,
    PedestrianDartOutConfig,
    TemporaryStopConfig,
    TrafficLightComplianceConfig,
)

#: Finite and above 0.
POSITIVE_BAD = [0.0, -1.0, math.nan, math.inf, -math.inf]
#: Finite and at least 0.
NOT_NEGATIVE_BAD = [-0.5, -5.0, math.nan, math.inf, -math.inf]

#: (config class, field) that must be finite and positive.
POSITIVE_FIELDS: list[tuple[type, str]] = [
    (IntersectionPassingConfig, "timeout_seconds"),
    (IntersectionPassingConfig, "min_speed_kmh"),
    (IntersectionPassingConfig, "speed_check_delay_seconds"),
    (IntersectionPassingConfig, "turn_indicator_grace_seconds"),
    (TrafficLightComplianceConfig, "timeout_seconds"),
    (TrafficLightComplianceConfig, "light_switch_delay_seconds"),
    (TrafficLightComplianceConfig, "moving_speed_kmh"),
    (TrafficLightComplianceConfig, "departure_speed_kmh"),
    (TrafficLightComplianceConfig, "standstill_seconds"),
    (TrafficLightComplianceConfig, "stop_line_distance_m"),
    (LaneChangeConfig, "timeout_seconds"),
    (PedestrianDartOutConfig, "pedestrian_ahead_m"),
    (PedestrianDartOutConfig, "trigger_distance_m"),
    (PedestrianDartOutConfig, "walk_speed_ms"),
    (PedestrianDartOutConfig, "timeout_seconds"),
    (CutInConfig, "cut_in_after_seconds"),
    (CutInConfig, "hold_seconds"),
    (CutInConfig, "timeout_seconds"),
    (CutInConfig, "npc_gap_m"),
    (CutInConfig, "lanes_ahead_m"),
    (CutInConfig, "leaving_lane_seconds"),
    (TemporaryStopConfig, "s_margin"),
    (TemporaryStopConfig, "stop_duration"),
    (TemporaryStopConfig, "restart_speed_kmh"),
    (TemporaryStopConfig, "timeout_seconds"),
    (AdversityConfig, "timeout_seconds"),
    (AdversityConfig, "nade_seconds"),
]

#: (config class, field) that must be finite and not negative.
NOT_NEGATIVE_FIELDS: list[tuple[type, str]] = [
    (TrafficLightComplianceConfig, "stop_line_tolerance_m"),
    (TrafficLightComplianceConfig, "standstill_speed_mps"),
    (PedestrianDartOutConfig, "turn_back_within_m"),
    (PedestrianDartOutConfig, "turn_back_ttc_s"),
    (PedestrianDartOutConfig, "turn_back_distance_m"),
    (CutInConfig, "npc_initial_speed_kmh"),
    (TemporaryStopConfig, "speed_threshold"),
    (AdversityConfig, "npc_speed_kmh"),
    (AdversityConfig, "ego_speed_kmh"),
    (AdversityConfig, "nade_cooldown"),
]


#: The other settings a field above is built with, where its bound depends
#: on them: a traffic-light timeout counted from the green leaves
#: ``timeout_seconds`` and the delay free of each other (#2586).
_WITH: dict[tuple[type, str], dict[str, Any]] = {
    (TrafficLightComplianceConfig, "timeout_seconds"): {
        "timeout_after_green_seconds": 1.0
    },
    (TrafficLightComplianceConfig, "light_switch_delay_seconds"): {
        "timeout_after_green_seconds": 1.0
    },
}


def _build(cls: type, key: str, value: Any) -> Any:
    """*cls* with *key* set to *value*, and the settings it is built with."""
    return cls(**{**_WITH.get((cls, key), {}), key: value})


def _message(key: str, rest: str) -> str:
    return rf"^scenario\.{re.escape(key)} must be {rest}"


@pytest.mark.parametrize("value", POSITIVE_BAD)
@pytest.mark.parametrize(
    ("cls", "key"),
    POSITIVE_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k in POSITIVE_FIELDS],
)
def test_a_value_not_positive_is_refused(cls: type, key: str, value: float) -> None:
    with pytest.raises(ValueError, match=_message(key, "finite and positive, not ")):
        cls(**{key: value})


@pytest.mark.parametrize("value", NOT_NEGATIVE_BAD)
@pytest.mark.parametrize(
    ("cls", "key"),
    NOT_NEGATIVE_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k in NOT_NEGATIVE_FIELDS],
)
def test_a_negative_value_is_refused(cls: type, key: str, value: float) -> None:
    with pytest.raises(
        ValueError, match=_message(key, "finite and not negative, not ")
    ):
        cls(**{key: value})


@pytest.mark.parametrize("value", [1e-6, 0.3, 1000.0])
@pytest.mark.parametrize(
    ("cls", "key"),
    POSITIVE_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k in POSITIVE_FIELDS],
)
def test_a_small_positive_value_is_accepted(cls: type, key: str, value: float) -> None:
    assert getattr(_build(cls, key, value), key) == value


@pytest.mark.parametrize("value", [0.0, 1e-6, 25.0])
@pytest.mark.parametrize(
    ("cls", "key"),
    NOT_NEGATIVE_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k in NOT_NEGATIVE_FIELDS],
)
def test_zero_is_accepted_where_not_negative(cls: type, key: str, value: float) -> None:
    assert getattr(cls(**{key: value}), key) == value


@pytest.mark.parametrize(
    ("cls", "key"),
    [
        (IntersectionPassingConfig, "min_speed_kmh"),
        (TrafficLightComplianceConfig, "departure_speed_kmh"),
        (TrafficLightComplianceConfig, "timeout_after_green_seconds"),
        (PedestrianDartOutConfig, "turn_back_ttc_s"),
        (PedestrianDartOutConfig, "turn_back_distance_m"),
        (CutInConfig, "npc_gap_m"),
        (AdversityConfig, "ego_speed_kmh"),
    ],
)
def test_none_still_turns_an_optional_check_off(cls: type, key: str) -> None:
    assert getattr(cls(**{key: None}), key) is None


#: (config class, field) that ``None`` turns off.
OPTIONAL_FIELDS: list[tuple[type, str]] = [
    (IntersectionPassingConfig, "min_speed_kmh"),
    (TrafficLightComplianceConfig, "departure_speed_kmh"),
    (TrafficLightComplianceConfig, "timeout_after_green_seconds"),
    (TrafficLightComplianceConfig, "stop_line_distance_m"),
    (PedestrianDartOutConfig, "turn_back_ttc_s"),
    (PedestrianDartOutConfig, "turn_back_distance_m"),
    (CutInConfig, "npc_gap_m"),
    (AdversityConfig, "ego_speed_kmh"),
]

#: Finite, of either sign: a position along a lanelet, before or after a point.
FINITE_FIELDS: list[tuple[type, str]] = [
    (CutInConfig, "npc_ahead_m"),
    (AdversityConfig, "npc_ahead_m"),
]

#: Finite and not 0, of either sign: a distance to the kerb whose sign is
#: ignored, at 0 on the lane's centre.
NOT_ZERO_FIELDS: list[tuple[type, str]] = [
    (PedestrianDartOutConfig, "pedestrian_offset_m"),
    (AdversityConfig, "npc_offset_m"),
]

#: Every number field above, and the others compared without a bound.
NUMBER_FIELDS: list[tuple[type, str]] = [
    *POSITIVE_FIELDS,
    *NOT_NEGATIVE_FIELDS,
    *FINITE_FIELDS,
    *NOT_ZERO_FIELDS,
    (TrafficLightComplianceConfig, "timeout_after_green_seconds"),
    (TrafficLightComplianceConfig, "stop_zone_min_m"),
    (TrafficLightComplianceConfig, "stop_zone_max_m"),
    (AdversityConfig, "nade_probability"),
    (AdversityConfig, "nade_is_probability"),
    (PedestrianDartOutConfig, "pass_beyond_m"),
]


@pytest.mark.parametrize("value", [0.0, 1.0, 2.99])
def test_a_pass_point_within_the_pass_radius_of_the_crossing_is_refused(
    value: float,
) -> None:
    # The run passes once the ego is within 3 m of the pass point: nearer the
    # crossing, before the ego reaches the pedestrian (#2882).
    with pytest.raises(ValueError, match=_message("pass_beyond_m", "at least 3.0 ")):
        PedestrianDartOutConfig(pass_beyond_m=value)


@pytest.mark.parametrize("value", NOT_NEGATIVE_BAD)
def test_a_pass_point_before_the_crossing_is_refused(value: float) -> None:
    with pytest.raises(
        ValueError, match=_message("pass_beyond_m", "finite and not negative, not ")
    ):
        PedestrianDartOutConfig(pass_beyond_m=value)


@pytest.mark.parametrize("value", [3.0, 10.0])
def test_a_pass_point_the_pass_radius_or_more_past_the_crossing_is_taken(
    value: float,
) -> None:
    assert PedestrianDartOutConfig(pass_beyond_m=value).pass_beyond_m == value


@pytest.mark.parametrize("seed", [-1, 2**31, 1.5, True, "7"], ids=repr)
def test_a_nade_seed_out_of_bounds_is_refused_naming_its_key(seed: Any) -> None:
    # Before anything starts, not once CARLA is up naming `seed` (#2465).
    with pytest.raises(ValueError, match=r"^scenario\.nade_seed must "):
        AdversityConfig(nade_seed=seed)


@pytest.mark.parametrize("seed", [None, 0, 7, 2**31 - 1])
def test_a_nade_seed_in_bounds_is_taken(seed: Any) -> None:
    assert AdversityConfig(nade_seed=seed).nade_seed == seed


#: Not a number (#1818): a bool would pass as 1 or 0, and a string or a list
#: make ``math.isfinite()`` raise a ``TypeError`` naming no key.
NOT_A_NUMBER = [True, False, "10", "nan", [1.0]]


@pytest.mark.parametrize("value", NOT_A_NUMBER, ids=repr)
@pytest.mark.parametrize(
    ("cls", "key"),
    NUMBER_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k in NUMBER_FIELDS],
)
def test_a_value_not_a_number_is_refused(cls: type, key: str, value: Any) -> None:
    with pytest.raises(ValueError, match=_message(key, "a number, got ")):
        cls(**{key: value})


@pytest.mark.parametrize(
    ("cls", "key"),
    [f for f in NUMBER_FIELDS if f not in OPTIONAL_FIELDS],
    ids=[
        f"{c.__name__}.{k}" for c, k in NUMBER_FIELDS if (c, k) not in OPTIONAL_FIELDS
    ],
)
def test_null_is_refused_where_nothing_is_optional(cls: type, key: str) -> None:
    with pytest.raises(ValueError, match=_message(key, "a number, got None$")):
        cls(**{key: None})


@pytest.mark.parametrize(
    ("cls", "key"),
    POSITIVE_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k in POSITIVE_FIELDS],
)
def test_an_int_is_a_number(cls: type, key: str) -> None:
    """Hydra reads ``scenario.<key>=1`` as an int, not a float."""
    assert getattr(_build(cls, key, 1), key) == 1


# ---------------------------------------------------------------------------
# A traffic-light timeout no run can pass before (#2586)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [*POSITIVE_BAD, True, "1"], ids=repr)
def test_a_timeout_after_green_not_positive_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match=_message("timeout_after_green_seconds", "")):
        TrafficLightComplianceConfig(timeout_after_green_seconds=value)


@pytest.mark.parametrize("value", [1e-6, 0.3, GREEN_DEPARTURE_CHECK_SECONDS])
def test_a_timeout_after_green_by_the_departure_check_is_refused(
    value: float,
) -> None:
    """The run passes only once the ego has pulled away 0.5 s after the green."""
    with pytest.raises(
        ValueError,
        match=r"^scenario\.timeout_after_green_seconds \(.*\) must be above 0\.5 s",
    ):
        TrafficLightComplianceConfig(timeout_after_green_seconds=value)


@pytest.mark.parametrize("value", [0.51, 1, 1000.0])
def test_a_timeout_after_green_past_the_departure_check_is_accepted(
    value: float,
) -> None:
    config = TrafficLightComplianceConfig(timeout_after_green_seconds=value)
    assert config.timeout_after_green_seconds == value


@pytest.mark.parametrize(
    ("delay", "timeout"), [(8.0, 8.0), (8.0, 8.5), (3.0, 1.0), (7.5, 8.0)]
)
def test_a_timeout_by_the_departure_check_is_refused(
    delay: float, timeout: float
) -> None:
    """``TrafficLightComplianceConfig(light_switch_delay_seconds=8.0,
    timeout_seconds=8.0)`` times out before it can pass, and so every run fails."""
    with pytest.raises(
        ValueError,
        match=(
            rf"^scenario\.timeout_seconds \({timeout}\) must be above "
            rf"scenario\.light_switch_delay_seconds \({delay}\) plus 0\.5 s"
        ),
    ):
        TrafficLightComplianceConfig(
            light_switch_delay_seconds=delay, timeout_seconds=timeout
        )


def test_a_timeout_past_the_departure_check_is_accepted() -> None:
    config = TrafficLightComplianceConfig(
        light_switch_delay_seconds=8.0, timeout_seconds=8.51
    )
    assert config.timeout_seconds == 8.51


def test_a_timeout_after_green_frees_the_timeout_from_the_delay() -> None:
    """``timeout_seconds`` is ignored then: the shipped 8 s, a drawn 8 s delay."""
    config = TrafficLightComplianceConfig(
        light_switch_delay_seconds=8.0,
        timeout_seconds=8.0,
        timeout_after_green_seconds=5.0,
    )
    assert config.timeout_seconds == 8.0


@pytest.mark.parametrize("value", [True, "3", 2.5], ids=repr)
@pytest.mark.parametrize(
    "key", ["max_steering_reversals", "max_turn_indicator_changes"]
)
def test_a_limit_must_be_a_whole_number(key: str, value: Any) -> None:
    with pytest.raises(ValueError, match=_message(key, "a whole number, got ")):
        IntersectionPassingConfig(**{key: value})


@pytest.mark.parametrize("value", [True, "5", math.nan])
def test_the_turn_indicator_distance_must_be_a_finite_number(value: Any) -> None:
    with pytest.raises(ValueError, match=r"^scenario\.turn_indicator_before_m must be"):
        IntersectionPassingConfig(turn_direction="left", turn_indicator_before_m=value)


@pytest.mark.parametrize("value", POSITIVE_BAD)
def test_the_turn_indicator_distance_must_be_positive(value: float) -> None:
    """At 0 or below ``near_junction`` never latches, and the indicator check
    fails the run on junction entry even while the ego signals (#2253)."""
    with pytest.raises(
        ValueError,
        match=_message("turn_indicator_before_m", "finite and positive, not "),
    ):
        IntersectionPassingConfig(turn_direction="left", turn_indicator_before_m=value)


@pytest.mark.parametrize("value", [1e-6, 5.0, 30.0])
def test_a_positive_turn_indicator_distance_is_accepted(value: float) -> None:
    config = IntersectionPassingConfig(
        turn_direction="right", turn_indicator_before_m=value
    )
    assert config.turn_indicator_before_m == value


@pytest.mark.parametrize("side", ["up", "", "Left", "straight"])
def test_an_unknown_cut_in_side_is_refused(side: str) -> None:
    with pytest.raises(
        ValueError,
        match=rf"^scenario\.side must be one of left, right, not {re.escape(repr(side))}$",
    ):
        CutInConfig(side=side)


@pytest.mark.parametrize("side", CUT_IN_SIDES)
def test_a_cut_in_side_is_accepted(side: str) -> None:
    assert CutInConfig(side=side).side == side


@pytest.mark.parametrize("direction", ["lft", "", "Left", "up"])
def test_an_unknown_turn_direction_is_refused(direction: str) -> None:
    with pytest.raises(
        ValueError,
        match=r"^scenario\.turn_direction must be one of left, right, straight or "
        rf"null, not {re.escape(repr(direction))}$",
    ):
        IntersectionPassingConfig(turn_direction=direction)


@pytest.mark.parametrize("direction", [*TURN_DIRECTIONS, None])
def test_a_turn_direction_is_accepted(direction: str | None) -> None:
    assert IntersectionPassingConfig(turn_direction=direction).turn_direction == (
        direction
    )


def test_the_turn_directions_are_the_setups() -> None:
    """Every turn the config accepts is one the indicator checks know: a turn
    (left, right) has its indicator and the other side's, and straight on has
    none.  No direction steers the ego: its route does (#4617)."""
    from autoware_carla_scenario.examples import (  # noqa: PLC0415
        intersection_passing,
    )

    turns = set(TURN_DIRECTIONS) - {"straight"}
    assert turns == set(intersection_passing._TURN_INDICATOR)
    assert turns == set(intersection_passing._OPPOSITE_INDICATOR)


def test_the_cut_in_sides_are_the_setups() -> None:
    from autoware_carla_scenario.examples import cut_in  # noqa: PLC0415

    assert set(CUT_IN_SIDES) == set(cut_in._CHANGE_TOWARDS_EGO)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    ("cls", "key"),
    [*FINITE_FIELDS, *NOT_ZERO_FIELDS],
    ids=[f"{c.__name__}.{k}" for c, k in [*FINITE_FIELDS, *NOT_ZERO_FIELDS]],
)
def test_a_value_not_finite_is_refused(cls: type, key: str, value: float) -> None:
    with pytest.raises(ValueError, match=_message(key, "finite")):
        cls(**{key: value})


@pytest.mark.parametrize("value", [-5.0, 0.0, 12.5])
@pytest.mark.parametrize(
    ("cls", "key"), FINITE_FIELDS, ids=[f"{c.__name__}.{k}" for c, k in FINITE_FIELDS]
)
def test_a_finite_value_of_either_sign_is_accepted(
    cls: type, key: str, value: float
) -> None:
    assert getattr(cls(**{key: value}), key) == value


@pytest.mark.parametrize(
    ("cls", "key"),
    NOT_ZERO_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k in NOT_ZERO_FIELDS],
)
def test_a_kerb_distance_of_0_is_refused(cls: type, key: str) -> None:
    """At 0 the pedestrian stands on the lane's centre: facing off the road in
    right-hand traffic, it never darts out."""
    with pytest.raises(ValueError, match=_message(key, r"finite and not 0, not 0\.0$")):
        cls(**{key: 0.0})


@pytest.mark.parametrize("value", [-3.0, 0.5, 3.0])
@pytest.mark.parametrize(
    ("cls", "key"),
    NOT_ZERO_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k in NOT_ZERO_FIELDS],
)
def test_a_kerb_distance_of_either_sign_is_accepted(
    cls: type, key: str, value: float
) -> None:
    assert getattr(cls(**{key: value}), key) == value


@pytest.mark.parametrize("ids", [[], [460], [460, 265]], ids=str)
def test_an_empty_route_is_refused_when_the_config_is_built(ids: list[int]) -> None:
    """setup() reads the route's first and last lanelet: an empty one failed
    only once CARLA was up, naming no key."""
    if ids:
        assert IntersectionPassingConfig(expected_route_lanelet_ids=ids)
        return
    with pytest.raises(
        ValueError,
        match=(
            r"^scenario\.expected_route_lanelet_ids must name at least one "
            r"lanelet, not \[\]$"
        ),
    ):
        IntersectionPassingConfig(expected_route_lanelet_ids=ids)


def test_every_default_is_accepted() -> None:
    for cls in (
        IntersectionPassingConfig,
        TrafficLightComplianceConfig,
        LaneChangeConfig,
        PedestrianDartOutConfig,
        CutInConfig,
        TemporaryStopConfig,
        AdversityConfig,
    ):
        cls()


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            {"stop_zone_min_m": 4.0, "stop_zone_max_m": 3.0},
            r"^scenario\.stop_zone_min_m \(4\.0\) is past scenario\.stop_zone_max_m "
            r"\(3\.0\)$",
        ),
        ({"stop_zone_min_m": math.nan}, r"^scenario\.stop_zone_min_m must be finite"),
        ({"stop_zone_max_m": math.inf}, r"^scenario\.stop_zone_max_m must be finite"),
    ],
)
def test_the_stop_zone_must_be_in_order(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TrafficLightComplianceConfig(**config)


@pytest.mark.parametrize(
    "zone", [(0.0, 0.0), (-1.0, 3.0), (2.0, 2.0), (0.0, 30.0)], ids=str
)
def test_a_stop_zone_in_order_is_accepted(zone: tuple[float, float]) -> None:
    low, high = zone
    config = TrafficLightComplianceConfig(stop_zone_min_m=low, stop_zone_max_m=high)
    assert (config.stop_zone_min_m, config.stop_zone_max_m) == zone


# ---------------------------------------------------------------------------
# Switches and lanelet ids (#2672)
# ---------------------------------------------------------------------------

#: (config class, field) read by its truth: a quoted ``'false'`` would turn
#: it on.
BOOL_FIELDS: list[tuple[type, str]] = [
    (IntersectionPassingConfig, "pass_on_last_lanelet"),
    (IntersectionPassingConfig, "opposite_turn_indicator_fails"),
    (CutInConfig, "fail_on_leaving_lane"),
    (CutInConfig, "fail_on_any_collision"),
    (AdversityConfig, "red_light"),
    (AdversityConfig, "nade_challenge_npcs"),
]

#: (config class, field) naming a lanelet: a whole number.
LANELET_ID_FIELDS: list[tuple[type, str]] = [
    (CutInConfig, "npc_lanelet_id"),
    (AdversityConfig, "npc_lanelet_id"),
]


@pytest.mark.parametrize("value", ["false", "true", "", 0, 1, None], ids=repr)
@pytest.mark.parametrize(
    ("cls", "key"), BOOL_FIELDS, ids=[f"{c.__name__}.{k}" for c, k in BOOL_FIELDS]
)
def test_a_switch_that_is_no_boolean_is_refused(
    cls: type, key: str, value: Any
) -> None:
    with pytest.raises(
        ValueError,
        match=_message(key, rf"true or false, got {re.escape(repr(value))}$"),
    ):
        cls(**{key: value})


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize(
    ("cls", "key"),
    [f for f in BOOL_FIELDS if f[1] != "opposite_turn_indicator_fails"],
    ids=[
        f"{c.__name__}.{k}"
        for c, k in BOOL_FIELDS
        if k != "opposite_turn_indicator_fails"
    ],
)
def test_a_boolean_switch_is_accepted(cls: type, key: str, value: bool) -> None:
    assert getattr(cls(**{key: value}), key) is value


@pytest.mark.parametrize("value", [True, False, "19", 19.5, math.nan, None], ids=repr)
@pytest.mark.parametrize(
    ("cls", "key"),
    LANELET_ID_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k in LANELET_ID_FIELDS],
)
def test_a_lanelet_id_that_is_no_whole_number_is_refused(
    cls: type, key: str, value: Any
) -> None:
    with pytest.raises(ValueError, match=_message(key, "")):
        cls(**{key: value})


@pytest.mark.parametrize("value", [19, 19.0, 324])
@pytest.mark.parametrize(
    ("cls", "key"),
    LANELET_ID_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k in LANELET_ID_FIELDS],
)
def test_a_whole_lanelet_id_is_taken_as_an_int(
    cls: type, key: str, value: float
) -> None:
    taken = getattr(cls(**{key: value}), key)
    assert taken == value
    assert type(taken) is int


@pytest.mark.parametrize(
    ("ids", "index"), [([True], 0), ([460, "265"], 1), ([460, 265.5], 1)], ids=str
)
def test_a_route_lanelet_id_that_is_no_whole_number_is_refused(
    ids: list[Any], index: int
) -> None:
    with pytest.raises(
        ValueError,
        match=rf"^scenario\.expected_route_lanelet_ids\[{index}\] must be ",
    ):
        IntersectionPassingConfig(expected_route_lanelet_ids=ids)


def test_a_whole_route_lanelet_id_is_taken_as_an_int() -> None:
    """YAML reads ``4.6e2`` as a float."""
    ids: list[Any] = [460.0, 265]
    config = IntersectionPassingConfig(expected_route_lanelet_ids=ids)
    assert config.expected_route_lanelet_ids == [460, 265]
    assert all(type(i) is int for i in config.expected_route_lanelet_ids)


def test_null_npc_vehicles_is_no_npc() -> None:
    """Null is the default, as an absent key is (#2143, #3881)."""
    assert IntersectionPassingConfig(npc_vehicles=None).npc_vehicles == []  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value",
    [{"spawn_lanelet_id": 3}, "abc", 7, 1.5, True],
    ids=repr,
)
def test_npc_vehicles_that_is_no_list_is_refused_by_its_key(value: Any) -> None:
    """A mapping was iterated over its keys, naming ``npc_vehicles[0]``
    (#3881)."""
    with pytest.raises(
        ValueError,
        match=rf"^scenario\.npc_vehicles must be a list, got {re.escape(repr(value))}$",
    ):
        IntersectionPassingConfig(npc_vehicles=value)


def test_a_null_route_is_refused_by_its_key() -> None:
    """Null names no lanelet, as ``[]`` does; it was a bare ``TypeError``
    (#3881)."""
    with pytest.raises(
        ValueError,
        match=(
            r"^scenario\.expected_route_lanelet_ids must name at least one "
            r"lanelet, not None$"
        ),
    ):
        IntersectionPassingConfig(expected_route_lanelet_ids=None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value",
    [{460: 265}, {"a": 1}, "460", 460, 460.0, True],
    ids=repr,
)
def test_a_route_that_is_no_list_is_refused_by_its_key(value: Any) -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"^scenario\.expected_route_lanelet_ids must be a list, got "
            rf"{re.escape(repr(value))}$"
        ),
    ):
        IntersectionPassingConfig(expected_route_lanelet_ids=value)


def test_a_list_config_is_taken_for_the_list_keys() -> None:
    """OmegaConf's ``ListConfig`` (and a tuple) is a list, its NPC entries
    ``DictConfig`` mappings."""
    config = IntersectionPassingConfig(
        expected_route_lanelet_ids=OmegaConf.create([460, 265]),  # type: ignore[arg-type]
        npc_vehicles=OmegaConf.create([{"spawn_lanelet_id": 3}]),  # type: ignore[arg-type]
    )
    assert config.expected_route_lanelet_ids == [460, 265]
    assert [npc.spawn_lanelet_id for npc in config.npc_vehicles] == [3]
    route: Any = (460, 265)
    assert IntersectionPassingConfig(
        expected_route_lanelet_ids=route
    ).expected_route_lanelet_ids == [460, 265]


# ---------------------------------------------------------------------------
# The batch check refuses them before anything starts
# ---------------------------------------------------------------------------

#: A shipped case of each built-in scenario, with the overrides it needs.
_CASES = {
    "intersection_passing": ("intersection_passing/straight", []),
    "traffic_light_compliance": (
        "traffic_light_compliance/traffic_light_compliance",
        [],
    ),
    "lane_change": ("lane_change/left", []),
    "pedestrian_dart_out": ("pedestrian_dart_out/pedestrian_dart_out", []),
    "cut_in": ("cut_in/left", []),
    "temporary_stop": ("temporary_stop/temporary_stop", []),
    "adversity": ("adversity/brake_check", ["map=town10hd_opt"]),
}


@pytest.mark.parametrize(
    ("scenario", "override"),
    [
        ("intersection_passing", "scenario.min_speed_kmh=0"),
        ("intersection_passing", "scenario.speed_check_delay_seconds=-1"),
        ("intersection_passing", "scenario.timeout_seconds=0"),
        ("traffic_light_compliance", "scenario.departure_speed_kmh=0"),
        ("traffic_light_compliance", "scenario.moving_speed_kmh=-1"),
        ("traffic_light_compliance", "scenario.timeout_after_green_seconds=-1"),
        ("traffic_light_compliance", "scenario.stop_line_tolerance_m=-0.5"),
        ("traffic_light_compliance", "scenario.stop_zone_min_m=6"),
        ("lane_change", "scenario.timeout_seconds=nan"),
        ("pedestrian_dart_out", "scenario.trigger_distance_m=-20"),
        ("pedestrian_dart_out", "scenario.walk_speed_ms=0"),
        ("pedestrian_dart_out", "scenario.pass_beyond_m=-1"),
        ("pedestrian_dart_out", "scenario.turn_back_within_m=nan"),
        ("cut_in", "scenario.npc_initial_speed_kmh=-5"),
        ("cut_in", "scenario.hold_seconds=0"),
        ("cut_in", "scenario.lanes_ahead_m=-1"),
        ("cut_in", "scenario.leaving_lane_seconds=nan"),
        ("cut_in", "scenario.npc_gap_m=0"),
        ("cut_in", "scenario.npc_ahead_m=nan"),
        ("pedestrian_dart_out", "scenario.pedestrian_offset_m=0"),
        ("pedestrian_dart_out", "scenario.pedestrian_ahead_m=nan"),
        ("intersection_passing", "scenario.expected_route_lanelet_ids=[]"),
        ("temporary_stop", "scenario.restart_speed_kmh=0"),
        ("temporary_stop", "scenario.s_margin=0"),
        ("temporary_stop", "scenario.speed_threshold=-0.1"),
        ("temporary_stop", "scenario.stop_duration=inf"),
        ("adversity", "scenario.kind=brake_chek"),
        ("adversity", "scenario.npc_speed_kmh=-5"),
        ("adversity", "scenario.ego_speed_kmh=nan"),
        ("adversity", "scenario.timeout_seconds=0"),
        # A switch given as text, a lanelet id that is no whole number, and
        # a position that is no finite number (#2672).
        ("intersection_passing", "scenario.pass_on_last_lanelet='false'"),
        ("intersection_passing", "scenario.expected_route_lanelet_ids=[true]"),
        ("traffic_light_compliance", "scenario.stop_line_distance_m=nan"),
        ("cut_in", "scenario.fail_on_leaving_lane='false'"),
        ("cut_in", "scenario.fail_on_any_collision='false'"),
        ("cut_in", "scenario.npc_lanelet_id=true"),
        ("adversity", "scenario.red_light='false'"),
        ("adversity", "scenario.nade_challenge_npcs='false'"),
        ("adversity", "scenario.npc_ahead_m=nan"),
        ("adversity", "scenario.npc_ahead_m='15'"),
        ("adversity", "scenario.npc_lanelet_id=true"),
        # Not a number, or not a word the scenario knows (#1818).
        ("intersection_passing", "scenario.timeout_seconds=null"),
        ("intersection_passing", "scenario.timeout_seconds='10'"),
        ("intersection_passing", "scenario.timeout_seconds=true"),
        ("intersection_passing", "scenario.turn_direction=lft"),
        ("intersection_passing", "scenario.speed_check_delay_seconds=false"),
        ("traffic_light_compliance", "scenario.stop_zone_min_m=null"),
        ("lane_change", "scenario.timeout_seconds='10'"),
        ("cut_in", "scenario.side=up"),
        ("cut_in", "scenario.hold_seconds=null"),
        ("cut_in", "scenario.npc_initial_speed_kmh=true"),
        ("adversity", "scenario.nade_probability='0.5'"),
        ("temporary_stop", "scenario.timeout_seconds=null"),
    ],
)
def test_the_batch_check_refuses_an_override(scenario: str, override: str) -> None:
    case, overrides = _CASES[scenario]
    cfg = run._compose_config(case, [*overrides, override])
    key = override.split("=", 1)[0]
    with pytest.raises(run.RunConfigError, match=rf"^{re.escape(key)}\b"):
        run.check_batch_configs([cfg])


@pytest.mark.parametrize("scenario", sorted(_CASES))
def test_the_shipped_case_passes_the_batch_check(scenario: str) -> None:
    case, overrides = _CASES[scenario]
    run.check_batch_configs([run._compose_config(case, overrides)])


@pytest.mark.parametrize("scenario", sorted(_CASES))
@pytest.mark.parametrize("timeout", ["10", "10.5"])
def test_a_number_from_hydra_passes_the_batch_check(
    scenario: str, timeout: str
) -> None:
    """Hydra gives ``=10`` as an int and ``=10.5`` as a float: both pass."""
    case, overrides = _CASES[scenario]
    cfg = run._compose_config(case, [*overrides, f"scenario.timeout_seconds={timeout}"])
    assert cfg.scenario.timeout_seconds == float(timeout)
    run.check_batch_configs([cfg])


#: A key replaced by a mapping: Hydra merges no mapping into a list.
_REPLACED_BY_A_MAPPING = {
    key: [f"~scenario.{key}", f"+scenario.{key}={{{value}}}"]
    for key, value in (
        ("npc_vehicles", "spawn_lanelet_id:3"),
        ("expected_route_lanelet_ids", "a:460"),
    )
}


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            _REPLACED_BY_A_MAPPING["npc_vehicles"],
            "scenario.npc_vehicles must be a list, got {'spawn_lanelet_id': 3}",
        ),
        (["scenario.npc_vehicles=7"], "scenario.npc_vehicles must be a list, got 7"),
        (
            ["scenario.npc_vehicles=abc"],
            "scenario.npc_vehicles must be a list, got 'abc'",
        ),
        (
            ["scenario.expected_route_lanelet_ids=null"],
            "scenario.expected_route_lanelet_ids must name at least one lanelet, "
            "not None",
        ),
        (
            ["scenario.expected_route_lanelet_ids=460"],
            "scenario.expected_route_lanelet_ids must be a list, got 460",
        ),
        (
            _REPLACED_BY_A_MAPPING["expected_route_lanelet_ids"],
            "scenario.expected_route_lanelet_ids must be a list, got {'a': 460}",
        ),
    ],
    ids=str,
)
def test_the_batch_check_refuses_a_list_key_that_is_no_list(
    extra: list[str], message: str
) -> None:
    """The issue's overrides, on a composed example config (#3881)."""
    case, overrides = _CASES["intersection_passing"]
    cfg = run._compose_config(case, [*overrides, *extra])
    with pytest.raises(run.RunConfigError, match=rf"^{re.escape(message)}$"):
        run.check_batch_configs([cfg])


@pytest.mark.parametrize(
    "case", ["intersection_passing/straight", "intersection_passing/straight_3npc"]
)
def test_null_npc_vehicles_passes_the_batch_check(case: str) -> None:
    """Null is no NPCs, the default (#2143, #3881)."""
    cfg = run._compose_config(case, ["scenario.npc_vehicles=null"])
    run.check_batch_configs([cfg])


def test_an_unknown_key_is_left_to_the_build() -> None:
    """Only a key the class does not define is skipped (#1818)."""
    case, overrides = _CASES["cut_in"]
    cfg = run._compose_config(case, [*overrides, "+scenario.not_a_key=1"])
    run._check_scenario_config(cfg)


def test_an_unknown_key_hides_no_other_refusal() -> None:
    case, overrides = _CASES["cut_in"]
    cfg = run._compose_config(
        case, [*overrides, "+scenario.not_a_key=1", "scenario.timeout_seconds=null"]
    )
    with pytest.raises(
        run.RunConfigError,
        match=r"^scenario\.timeout_seconds must be a number, got None$",
    ):
        run.check_batch_configs([cfg])


def test_a_type_error_of_a_package_config_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A config class of a package's own that raises a ``TypeError`` (no key
    named) is refused too, not taken for an unknown key."""

    @dataclass
    class StrictConfig:
        name: str = "strict"
        timeout_seconds: float = 10.0

        def __post_init__(self) -> None:
            math.isfinite(self.timeout_seconds)

    monkeypatch.setattr(
        run, "get_scenario_classes", lambda name: (object, StrictConfig)
    )
    good = OmegaConf.create({"scenario": {"name": "strict", "unknown": 1}})
    run._check_scenario_config(good)
    bad = OmegaConf.create({"scenario": {"name": "strict", "timeout_seconds": None}})
    with pytest.raises(ValueError, match=r"^scenario: StrictConfig refused"):
        run._check_scenario_config(bad)


@pytest.mark.parametrize(
    "pattern",
    [
        "intersection_passing/*",
        "traffic_light_compliance/*",
        "lane_change/*",
        "lane_change_fail/*",
        "pedestrian_dart_out/*",
        "cut_in/*",
        "temporary_stop/*",
    ],
)
def test_every_shipped_case_builds_its_config(pattern: str) -> None:
    cases = run._resolve_scenario_glob(pattern)
    assert cases
    for case in cases:
        run._check_scenario_config(run._compose_config(case, []))


@pytest.mark.parametrize(
    ("override", "value"),
    [
        # The sweep and ODD bounds the shipped cases draw from (controls:).
        ("scenario.trigger_distance_m", 8.0),
        ("scenario.walk_speed_ms", 0.8),
    ],
)
def test_the_shipped_sweep_bounds_are_accepted(override: str, value: float) -> None:
    case, overrides = _CASES["pedestrian_dart_out"]
    run.check_batch_configs(
        [run._compose_config(case, [*overrides, f"{override}={value}"])]
    )


def test_a_still_cut_in_npc_is_accepted() -> None:
    """``cut_in``'s relative-speed control limits the NPC's speed to 0."""
    case, overrides = _CASES["cut_in"]
    run.check_batch_configs(
        [run._compose_config(case, [*overrides, "scenario.npc_initial_speed_kmh=0"])]
    )


# ---------------------------------------------------------------------------
# The scenario package template
# ---------------------------------------------------------------------------

_TEMPLATE_SRC = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "scenario_package_template"
    / "src"
)


def _reach_goal_config() -> type:
    sys.path.insert(0, str(_TEMPLATE_SRC))
    try:
        from my_scenario_package.configs import ReachGoalConfig
    finally:
        sys.path.remove(str(_TEMPLATE_SRC))
    return ReachGoalConfig


@pytest.mark.parametrize("value", POSITIVE_BAD)
def test_the_template_refuses_a_timeout_not_positive(value: float) -> None:
    with pytest.raises(
        ValueError, match=_message("timeout_seconds", "finite and positive, not ")
    ):
        _reach_goal_config()(timeout_seconds=value)


@pytest.mark.parametrize("value", [1e-6, 8.0])
def test_the_template_accepts_a_positive_timeout(value: float) -> None:
    assert _reach_goal_config()(timeout_seconds=value).timeout_seconds == value


def test_the_template_refuses_a_boolean_timeout_showing_its_repr() -> None:
    """True was read as 1 s; the value is shown with repr (#2191)."""
    with pytest.raises(
        ValueError, match=_message("timeout_seconds", "finite and positive, not True$")
    ):
        _reach_goal_config()(timeout_seconds=True)


@pytest.mark.parametrize("goal", [True, "265", 265.5], ids=repr)
def test_the_template_refuses_a_goal_that_is_no_lanelet_id(goal: Any) -> None:
    """``=[true]`` named lanelet 1 (#2672)."""
    with pytest.raises(
        ValueError, match=r"^scenario\.goal_lanelet_ids\[1\] must be a whole number"
    ):
        _reach_goal_config()(goal_lanelet_ids=[460, goal])


def test_the_template_refuses_no_goal_when_the_config_is_built() -> None:
    """Refused by check_batch_configs, which builds the config, rather than by
    the scenario's setup() once CARLA is up (#2191)."""
    with pytest.raises(
        ValueError,
        match=r"^scenario\.goal_lanelet_ids must name at least one lanelet, not \[\]$",
    ):
        _reach_goal_config()(goal_lanelet_ids=[])
    assert _reach_goal_config()(goal_lanelet_ids=[265]).goal_lanelet_ids == [265]


# ---------------------------------------------------------------------------
# Blueprints (#3880)
# ---------------------------------------------------------------------------

#: (config class, field, its default) naming a vehicle's blueprint.
VEHICLE_TYPE_FIELDS: list[tuple[type, str, str]] = [
    (CutInConfig, "npc_vehicle_type", "vehicle.mini.cooper"),
    (AdversityConfig, "npc_vehicle_type", "vehicle.mini.cooper"),
]
#: (config class, field, its default) naming a pedestrian's blueprint.
WALKER_TYPE_FIELDS: list[tuple[type, str, str]] = [
    (PedestrianDartOutConfig, "walker_type", "walker.pedestrian.0015"),
    (AdversityConfig, "walker_type", "walker.pedestrian.0015"),
]
BLUEPRINT_FIELDS = VEHICLE_TYPE_FIELDS + WALKER_TYPE_FIELDS
_BLUEPRINT_IDS = [f"{c.__name__}.{k}" for c, k, _ in BLUEPRINT_FIELDS]

#: Values naming no blueprint at all.
NO_BLUEPRINT = ["", "   ", 5, 1.5, False, True, ["vehicle.mini.cooper"]]


@pytest.mark.parametrize("value", NO_BLUEPRINT, ids=repr)
@pytest.mark.parametrize(
    ("cls", "key", "default"), BLUEPRINT_FIELDS, ids=_BLUEPRINT_IDS
)
def test_a_blueprint_that_is_no_text_is_refused(
    cls: type, key: str, default: str, value: Any
) -> None:
    """Refused only by the spawn, once CARLA and the ego were up (#3880)."""
    match = _message(
        key, rf"a CARLA blueprint id \(non-empty text\), got {re.escape(repr(value))}$"
    )
    with pytest.raises(ValueError, match=match):
        cls(**{key: value})


@pytest.mark.parametrize(
    ("cls", "key", "default"), BLUEPRINT_FIELDS, ids=_BLUEPRINT_IDS
)
def test_a_null_blueprint_is_the_default(cls: type, key: str, default: str) -> None:
    """Absent or null is the default (#2143), not a null handed to CARLA."""
    assert getattr(cls(), key) == default
    assert getattr(cls(**{key: None}), key) == default


@pytest.mark.parametrize(
    "value", ["walker.pedestrian.0015", "static.prop.creasedbox01", "auto", "tesla"]
)
@pytest.mark.parametrize(
    ("cls", "key", "default"),
    VEHICLE_TYPE_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k, _ in VEHICLE_TYPE_FIELDS],
)
def test_a_vehicle_blueprint_naming_no_vehicle_is_refused(
    cls: type, key: str, default: str, value: str
) -> None:
    with pytest.raises(
        ValueError,
        match=_message(
            key, rf"a vehicle\.\* blueprint id, got {re.escape(repr(value))}$"
        ),
    ):
        cls(**{key: value})


@pytest.mark.parametrize(
    "value", ["vehicle.tesla.model3", "vehicle.lincoln.mkz", "vehicle.dodge.charger"]
)
@pytest.mark.parametrize(
    ("cls", "key", "default"),
    VEHICLE_TYPE_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k, _ in VEHICLE_TYPE_FIELDS],
)
def test_a_vehicle_blueprint_is_taken(
    cls: type, key: str, default: str, value: str
) -> None:
    assert getattr(cls(**{key: value}), key) == value


@pytest.mark.parametrize("value", ["vehicle.tesla.model3", "static.prop.box", "Auto"])
@pytest.mark.parametrize(
    ("cls", "key", "default"),
    WALKER_TYPE_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k, _ in WALKER_TYPE_FIELDS],
)
def test_a_walker_blueprint_naming_no_walker_is_refused(
    cls: type, key: str, default: str, value: str
) -> None:
    with pytest.raises(
        ValueError,
        match=_message(
            key,
            rf"a walker\.\* blueprint id or one of .*, got {re.escape(repr(value))}$",
        ),
    ):
        cls(**{key: value})


@pytest.mark.parametrize(
    "value", ["walker.pedestrian.0001", "auto", "auto:child", "auto:adult"]
)
@pytest.mark.parametrize(
    ("cls", "key", "default"),
    WALKER_TYPE_FIELDS,
    ids=[f"{c.__name__}.{k}" for c, k, _ in WALKER_TYPE_FIELDS],
)
def test_a_walker_blueprint_is_taken(
    cls: type, key: str, default: str, value: str
) -> None:
    assert getattr(cls(**{key: value}), key) == value


def test_the_walker_choices_are_the_pedestrians() -> None:
    """The ``auto`` values the configs take are what a pedestrian takes."""
    from autoware_carla_scenario import scenario_config
    from autoware_carla_scenario.entity.pedestrian_entity import (
        ANY_ADULT,
        ANY_CHILD,
        ANY_WALKER,
    )

    assert scenario_config._ANY_WALKER_TYPES == (ANY_WALKER, ANY_CHILD, ANY_ADULT)


@pytest.mark.parametrize("value", [None, 5, "", "walker.pedestrian.0015"], ids=repr)
def test_an_npc_vehicle_blueprint_is_checked_naming_its_entry(value: Any) -> None:
    # Raw mappings, as Hydra hands them to the config.
    npcs: list[Any] = [
        {"spawn_lanelet_id": 1},
        {"spawn_lanelet_id": 100, "vehicle_type": value},
    ]
    if value is None:
        built = IntersectionPassingConfig(npc_vehicles=npcs)
        assert built.npc_vehicles[1].vehicle_type == "vehicle.mini.cooper"
        return
    with pytest.raises(
        ValueError, match=r"^scenario\.npc_vehicles\[1\]\.vehicle_type must be "
    ):
        IntersectionPassingConfig(npc_vehicles=npcs)


@pytest.mark.parametrize(
    ("case", "override", "key"),
    [
        (
            "intersection_passing/straight_3npc",
            "scenario.npc_vehicles.0.vehicle_type=5",
            "scenario.npc_vehicles[0].vehicle_type",
        ),
        (
            "intersection_passing/straight_3npc",
            "scenario.npc_vehicles.0.vehicle_type=''",
            "scenario.npc_vehicles[0].vehicle_type",
        ),
        (
            "intersection_passing/straight_3npc",
            "scenario.npc_vehicles.2.vehicle_type=walker.pedestrian.0015",
            "scenario.npc_vehicles[2].vehicle_type",
        ),
        ("cut_in/left", "scenario.npc_vehicle_type=5", "scenario.npc_vehicle_type"),
        ("cut_in/left", "scenario.npc_vehicle_type=''", "scenario.npc_vehicle_type"),
        (
            "cut_in/left",
            "scenario.npc_vehicle_type=walker.pedestrian.0015",
            "scenario.npc_vehicle_type",
        ),
        (
            "pedestrian_dart_out/pedestrian_dart_out",
            "scenario.walker_type=vehicle.tesla.model3",
            "scenario.walker_type",
        ),
        (
            "pedestrian_dart_out/pedestrian_dart_out",
            "scenario.walker_type=false",
            "scenario.walker_type",
        ),
        (
            "adversity/jaywalking",
            "scenario.walker_type=vehicle.tesla.model3",
            "scenario.walker_type",
        ),
        (
            "adversity/brake_check",
            "scenario.npc_vehicle_type='  '",
            "scenario.npc_vehicle_type",
        ),
    ],
)
def test_the_batch_check_refuses_a_blueprint(
    case: str, override: str, key: str
) -> None:
    """The issue's repro: each was accepted by the pre-run check and refused
    only in ``setup()``, once CARLA and the ego were up (#3880)."""
    overrides = ["map=town10hd_opt"] if case.startswith("adversity/") else []
    cfg = run._compose_config(case, [*overrides, override])
    with pytest.raises(run.RunConfigError, match=rf"^{re.escape(key)} must be "):
        run.check_batch_configs([cfg])


@pytest.mark.parametrize(
    ("case", "override"),
    [
        (
            "intersection_passing/straight_3npc",
            "scenario.npc_vehicles.0.vehicle_type=null",
        ),
        ("cut_in/left", "scenario.npc_vehicle_type=null"),
        ("cut_in/left", "scenario.npc_vehicle_type=vehicle.tesla.model3"),
        ("pedestrian_dart_out/pedestrian_dart_out", "scenario.walker_type=null"),
        ("pedestrian_dart_out/pedestrian_dart_out", "scenario.walker_type=auto:child"),
        ("adversity/jaywalking", "scenario.walker_type=null"),
    ],
)
def test_the_batch_check_takes_a_null_or_a_blueprint(case: str, override: str) -> None:
    overrides = ["map=town10hd_opt"] if case.startswith("adversity/") else []
    run.check_batch_configs([run._compose_config(case, [*overrides, override])])
