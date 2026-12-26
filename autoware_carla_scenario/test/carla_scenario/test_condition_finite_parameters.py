"""Conditions refuse a non-finite threshold, tolerance or size (#1327).

NaN fails every comparison, so ``x < 0`` lets it through and a condition
built with it never fires: a fail condition then never fails the run.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest

from autoware_carla_scenario.conditions import (
    AccelerationCondition,
    AreaGround,
    CollisionCondition,
    ComparisonRule,
    ElapsedTimeCondition,
    EntityDistanceCondition,
    EntityFilter,
    EntityPositionDistanceCondition,
    MapArea,
    MetricCondition,
    OffRoadFractionCondition,
    PersistentCondition,
    PlaceClearCondition,
    RelativeSpeedCondition,
    RouteArrivalTimeCondition,
    RouteProgressCondition,
    ScalarComparisonRule,
    SpeedCondition,
    StandstillCondition,
    TemporaryStopCondition,
    TimeHeadwayCondition,
    TimeToCollisionCondition,
    TimeoutCondition,
    WaypointCondition,
)
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose, OpenDrivePose

NOT_FINITE = [float("nan"), float("inf"), float("-inf")]
_AT = CarlaWorldPose(x=0.0, y=0.0, z=0.0)
_METRIC = "min_distance_to_obstacle_m"


@pytest.mark.parametrize("value", NOT_FINITE)
def test_scalar_rule_refuses_a_value_that_is_not_finite(value: float) -> None:
    with pytest.raises(ValueError, match="value must be finite"):
        ScalarComparisonRule("s", ComparisonRule.GREATER_THAN, value)


@pytest.mark.parametrize("tolerance", [*NOT_FINITE, -1.0])
def test_scalar_rule_refuses_a_bad_tolerance(tolerance: float) -> None:
    with pytest.raises(ValueError, match="tolerance must be non-negative and finite"):
        ScalarComparisonRule("s", ComparisonRule.EQUAL_TO, 1.0, tolerance)


def test_scalar_rule_takes_a_finite_value_and_tolerance() -> None:
    rule = ScalarComparisonRule("s", ComparisonRule.EQUAL_TO, 1.0, 0.0)
    assert rule.satisfied(1.0)


def test_scalar_rule_to_dict_holds_its_tolerance() -> None:
    """An EQUAL_TO rule's band reaches the run's condition statuses."""
    rule = ScalarComparisonRule("s", ComparisonRule.EQUAL_TO, 1.0, 0.25)
    assert rule.to_dict() == {
        "field": "s",
        "rule": "EQUAL_TO",
        "value": 1.0,
        "tolerance": 0.25,
    }
    default = ScalarComparisonRule("s", ComparisonRule.GREATER_THAN, 2.0)
    assert default.to_dict()["tolerance"] == 1e-6


#: Each condition built with ``**kwargs`` for the parameter under test.
_TOLERANCE: dict[str, Callable[..., object]] = {
    "speed": lambda **kw: SpeedCondition(
        "ego", value=5.0, rule=ComparisonRule.LESS_THAN, label="t", **kw
    ),
    "acceleration": lambda **kw: AccelerationCondition("ego", 1.0, label="t", **kw),
    "relative_speed": lambda **kw: RelativeSpeedCondition(
        "ego", "npc", 1.0, label="t", **kw
    ),
    "entity_distance": lambda **kw: EntityDistanceCondition(
        "ego", "npc", 5.0, label="t", **kw
    ),
    "entity_position_distance": lambda **kw: EntityPositionDistanceCondition(
        "ego", _AT, 5.0, label="t", **kw
    ),
    "time_headway": lambda **kw: TimeHeadwayCondition(
        "ego", "npc", 2.0, label="t", **kw
    ),
    "time_to_collision": lambda **kw: TimeToCollisionCondition(
        "ego", "npc", 4.0, label="t", **kw
    ),
    "elapsed_time": lambda **kw: ElapsedTimeCondition(10.0, label="t", **kw),
    "route_progress": lambda **kw: RouteProgressCondition(label="t", **kw),
    "route_arrival_time": lambda **kw: RouteArrivalTimeCondition(label="t", **kw),
    "metric": lambda **kw: MetricCondition(_METRIC, label="t", **kw),
}


@pytest.mark.parametrize("tolerance", NOT_FINITE)
@pytest.mark.parametrize("name", sorted(_TOLERANCE))
def test_refuses_a_tolerance_that_is_not_finite(name: str, tolerance: float) -> None:
    with pytest.raises(ValueError, match="tolerance must be non-negative and finite"):
        _TOLERANCE[name](tolerance=tolerance)


_VALUE: dict[str, Callable[[float], object]] = {
    "speed": lambda v: SpeedCondition(
        "ego", value=v, rule=ComparisonRule.LESS_THAN, label="t"
    ),
    "acceleration": lambda v: AccelerationCondition("ego", v, label="t"),
    "relative_speed": lambda v: RelativeSpeedCondition("ego", "npc", v, label="t"),
    "entity_distance": lambda v: EntityDistanceCondition("ego", "npc", v, label="t"),
    "entity_position_distance": lambda v: EntityPositionDistanceCondition(
        "ego", _AT, v, label="t"
    ),
    "time_headway": lambda v: TimeHeadwayCondition("ego", "npc", v, label="t"),
    "time_to_collision": lambda v: TimeToCollisionCondition("ego", "npc", v, label="t"),
    "route_progress": lambda v: RouteProgressCondition(value=v, label="t"),
    "route_arrival_time": lambda v: RouteArrivalTimeCondition(value=v, label="t"),
    "metric": lambda v: MetricCondition(_METRIC, value=v, label="t"),
}


@pytest.mark.parametrize("value", NOT_FINITE)
@pytest.mark.parametrize("name", sorted(_VALUE))
def test_refuses_a_value_that_is_not_finite(name: str, value: float) -> None:
    with pytest.raises(ValueError, match="value must be finite"):
        _VALUE[name](value)


@pytest.mark.parametrize("seconds", NOT_FINITE)
def test_metric_refuses_max_ng_seconds_that_is_not_finite(seconds: float) -> None:
    """A NaN grace never runs out, so the metric never failed the run."""
    with pytest.raises(ValueError, match="max_ng_seconds must be non-negative and"):
        MetricCondition(
            _METRIC, ComparisonRule.LESS_THAN, 1.0, max_ng_seconds=seconds, label="t"
        )


@pytest.mark.parametrize("threshold", NOT_FINITE)
def test_standstill_refuses_a_speed_threshold_that_is_not_finite(
    threshold: float,
) -> None:
    with pytest.raises(ValueError, match="speed_threshold must be non-negative and"):
        StandstillCondition("ego", 1.0, speed_threshold=threshold, label="t")


@pytest.mark.parametrize("parameter", ["s_margin", "speed_threshold"])
@pytest.mark.parametrize("number", NOT_FINITE)
def test_temporary_stop_refuses_a_parameter_that_is_not_finite(
    parameter: str, number: float
) -> None:
    od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
    # Any: a dict[str, float] would also be spread over reference_point.
    numbers: dict[str, Any] = {parameter: number}
    with pytest.raises(ValueError, match=f"{parameter} must be .* and finite"):
        TemporaryStopCondition("ego", stop_positions=[od], label="t", **numbers)


@pytest.mark.parametrize("distance", NOT_FINITE)
def test_waypoint_refuses_a_distance_that_is_not_finite(distance: float) -> None:
    with pytest.raises(ValueError, match="distance must be positive and finite"):
        WaypointCondition("ego", distance, label="t")


@pytest.mark.parametrize(
    ("parameter", "wording"),
    [
        ("length", "positive"),
        ("width", "positive"),
        ("margin", "non-negative"),
    ],
)
@pytest.mark.parametrize("number", NOT_FINITE)
def test_place_clear_refuses_a_size_that_is_not_finite(
    parameter: str, wording: str, number: float
) -> None:
    kwargs: dict[str, float] = {"length": 4.0, "width": 2.0, "margin": 0.3}
    kwargs[parameter] = number
    with pytest.raises(ValueError, match=f"{parameter} must be {wording} and finite"):
        PlaceClearCondition(_AT, label="t", **kwargs)


@pytest.mark.parametrize(
    "bound",
    [
        "min_distance_m",
        "max_distance_m",
        "min_ahead_m",
        "max_ahead_m",
        "min_left_m",
        "max_left_m",
    ],
)
@pytest.mark.parametrize("number", NOT_FINITE)
def test_entity_filter_refuses_a_bound_that_is_not_finite(
    bound: str, number: float
) -> None:
    """An absent bound is None; NaN slipped past `< 0` and `low > high`.

    A negative infinity distance is refused as negative, which it also is.
    """
    entities = EntityFilter(**{bound: number})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=f"{bound} must (be finite|not be neg)"):
        entities.validate()


@pytest.mark.parametrize("impulse", [*NOT_FINITE, -1.0])
def test_collision_refuses_a_min_impulse_that_is_negative_or_not_finite(
    impulse: float,
) -> None:
    """An infinite or NaN threshold ignored every collision, so a crash passed
    (#1501)."""
    with pytest.raises(ValueError, match="min_impulse must be non-negative and"):
        CollisionCondition(min_impulse=impulse, label="t")


@pytest.mark.parametrize("speed", [*NOT_FINITE, -1.0])
def test_collision_refuses_a_min_relative_speed_that_is_negative_or_not_finite(
    speed: float,
) -> None:
    """An infinite or NaN floor would ignore every collision, as an infinite
    impulse threshold did (#1501)."""
    with pytest.raises(ValueError, match="min_relative_speed_kmh must be non-negative"):
        CollisionCondition(min_relative_speed_kmh=speed, label="t")


@pytest.mark.parametrize("impulse", [0.0, 50.0])
def test_collision_takes_a_non_negative_finite_min_impulse(impulse: float) -> None:
    condition = CollisionCondition(min_impulse=impulse, label="t")
    assert condition.get_details()["min_impulse"] == impulse


# A bool passes `math.isfinite` and a range check as 0 or 1 (#3183).


def test_scalar_rule_refuses_a_bool_value_or_tolerance() -> None:
    with pytest.raises(ValueError, match="must be numbers, not bools"):
        ScalarComparisonRule("s", ComparisonRule.GREATER_THAN, True)
    with pytest.raises(ValueError, match="must be numbers, not bools"):
        ScalarComparisonRule("s", ComparisonRule.EQUAL_TO, 1.0, False)


@pytest.mark.parametrize(
    "make",
    [
        lambda: TimeoutCondition(True, label="t"),
        lambda: ElapsedTimeCondition(True, label="t"),
        lambda: PersistentCondition(ElapsedTimeCondition(1.0, label="c"), True),
        lambda: OffRoadFractionCondition(True, label="t"),
    ],
    ids=["timeout", "elapsed", "persistent", "off_road_fraction"],
)
def test_a_condition_refuses_a_bool_for_a_number(make: Callable[[], Any]) -> None:
    with pytest.raises(ValueError, match="True"):
        make()


@pytest.mark.parametrize(
    "bound", ["min_distance_m", "max_distance_m", "max_ahead_m", "min_left_m"]
)
def test_entity_filter_refuses_a_bool_bound(bound: str) -> None:
    with pytest.raises(ValueError, match=f"{bound} must be a number, not True"):
        fields: dict[str, Any] = {bound: True}
        EntityFilter(**fields).validate()


@pytest.mark.parametrize("name", sorted(_TOLERANCE))
def test_refuses_a_bool_tolerance(name: str) -> None:
    with pytest.raises(ValueError):
        _TOLERANCE[name](tolerance=True)


@pytest.mark.parametrize("name", sorted(_VALUE))
def test_refuses_a_bool_value(name: str) -> None:
    with pytest.raises(ValueError):
        _VALUE[name](True)


_BOOL_NUMBER: dict[str, Callable[[], object]] = {
    "collision min_impulse": lambda: CollisionCondition(min_impulse=True, label="t"),
    "collision min_relative_speed_kmh": lambda: CollisionCondition(
        min_relative_speed_kmh=True, label="t"
    ),
    "metric max_ng_seconds": lambda: MetricCondition(
        _METRIC, ComparisonRule.LESS_THAN, 1.0, max_ng_seconds=True, label="t"
    ),
    "waypoint distance": lambda: WaypointCondition("ego", True, label="t"),
    "place_clear length": lambda: PlaceClearCondition(_AT, True, 2.0, label="t"),
    "place_clear width": lambda: PlaceClearCondition(_AT, 4.0, True, label="t"),
    "place_clear margin": lambda: PlaceClearCondition(
        _AT, 4.0, 2.0, margin=True, label="t"
    ),
    "temporary_stop s_margin": lambda: TemporaryStopCondition(
        "ego",
        stop_positions=[OpenDrivePose(road_id="1", lane_id=-1, s=50.0)],
        s_margin=True,
        label="t",
    ),
    "map_area relief_m": lambda: MapArea(AreaGround.ROAD, relief_m=True).validate(),
}


@pytest.mark.parametrize("name", sorted(_BOOL_NUMBER))
def test_refuses_a_bool_for_a_number(name: str) -> None:
    """True passed `math.isfinite` and a range check as 1 (#3183)."""
    with pytest.raises(ValueError):
        _BOOL_NUMBER[name]()
