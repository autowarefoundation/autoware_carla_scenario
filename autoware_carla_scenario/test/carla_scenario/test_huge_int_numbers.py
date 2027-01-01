"""An action's or a condition's number argument refuses an int too large for a
float (``10**400``) with the ``ValueError`` it gives an infinity (#4572,
#4574): ``math.isfinite`` raised a bare ``OverflowError``, naming no argument.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable

import pytest

from autoware_carla_scenario.actions._speed_profile import SpeedRamp
from autoware_carla_scenario.actions._trajectory_run import TrajectoryRun
from autoware_carla_scenario.actions.arrive_together import ArriveTogetherAction
from autoware_carla_scenario.actions.communication_loss import (
    CommunicationLossAction,
)
from autoware_carla_scenario.actions.construction_zone import ConstructionZoneAction
from autoware_carla_scenario.actions.ecu_send import EcuSendAction
from autoware_carla_scenario.actions.follow_speed import FollowSpeedAction
from autoware_carla_scenario.actions.lane_change import LaneChangeAction
from autoware_carla_scenario.actions.play_motion import PlayMotionAction
from autoware_carla_scenario.actions.replay_traffic import ReplayTrafficAction
from autoware_carla_scenario.actions.routing import RoutingAction
from autoware_carla_scenario.actions.set_speed import SetSpeedAction
from autoware_carla_scenario.actions.spawn import SpawnAction
from autoware_carla_scenario.actions.speed_cap import SpeedCapAction
from autoware_carla_scenario.actions.stalled_object import StalledObjectAction
from autoware_carla_scenario.actions.turn import TurnAction
from autoware_carla_scenario.actions.walk_straight import WalkStraightAction
from autoware_carla_scenario.conditions import (
    CollisionCondition,
    ComparisonRule,
    ElapsedTimeCondition,
    EntityFilter,
    MetricCondition,
    PersistentCondition,
    PlaceClearCondition,
    RelativeHeadingCondition,
    RouteArrivalTimeCondition,
    RouteProgressCondition,
    StandstillCondition,
    TemporaryStopCondition,
    TimeoutCondition,
    WaypointCondition,
)
from autoware_carla_scenario.conditions.comparison import ScalarComparisonRule
from autoware_carla_scenario.conditions.composition.time_to_collision import (
    TimeToCollisionCondition,
)
from autoware_carla_scenario.conditions.ecu_value import EcuValueCondition
from autoware_carla_scenario.conditions.map_area import (
    AreaGround,
    MapArea,
    map_area_from_fields,
)
from autoware_carla_scenario.conditions.off_road_fraction import (
    OffRoadFractionCondition,
)
from autoware_carla_scenario.conditions.trajectory_time import TrajectoryTimeCondition
from autoware_carla_scenario.coordinate.poses import (
    CarlaWorldPose,
    Lanelet2Pose,
    OpenDrivePose,
)
from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig
from autoware_carla_scenario.number_settings import is_finite
from autoware_carla_scenario.traffic.base import LaneChangeDirection, TurnDirection
from autoware_carla_scenario.trajectory.model import Trajectory, TrajectoryVertex
from autoware_carla_scenario.value_text import shown

HUGE = [10**400, -(10**400), 10**5000]
HUGE_IDS = ["huge", "-huge", "unshowable"]

_AT = CarlaWorldPose(x=0.0, y=0.0, z=0.0)
_GOAL = Lanelet2Pose(lanelet_id=1, s=10.0)
_STOP = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
_METRIC = "min_distance_to_obstacle_m"


def _line() -> Trajectory:
    return Trajectory(
        "line",
        [
            TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0, yaw=0.0)),
            TrajectoryVertex(CarlaWorldPose(20.0, 0.0, 0.0, yaw=0.0)),
        ],
    )


#: Each constructor built with the number under test.
_BUILDS: dict[str, Callable[[Any], object]] = {
    # The four #4572 left over.
    "timeout.timeout_seconds": lambda v: TimeoutCondition(v, label="t"),
    "elapsed_time.duration_seconds": lambda v: ElapsedTimeCondition(v, label="t"),
    "lane_change.start_after_m": lambda v: LaneChangeAction(
        "npc1", LaneChangeDirection.LEFT, start_after_m=v
    ),
    "lane_change.lane_change_length_m": lambda v: LaneChangeAction(
        "npc1", LaneChangeDirection.LEFT, lane_change_length_m=v
    ),
    # Actions.
    "speed_ramp.start": lambda v: SpeedRamp(v, 0.0, 1.0, 1.0),
    "speed_ramp.initial": lambda v: SpeedRamp(0.0, v, 1.0, 1.0),
    "trajectory_run.speed": lambda v: TrajectoryRun("npc1", _line(), speed=v),
    "trajectory_run.initial_distance_offset": lambda v: TrajectoryRun(
        "npc1", _line(), initial_distance_offset=v
    ),
    "trajectory_run.initial_speed": lambda v: TrajectoryRun(
        "npc1", _line(), initial_speed=v, acceleration=1.0
    ),
    "trajectory_run.acceleration": lambda v: TrajectoryRun(
        "npc1", _line(), acceleration=v
    ),
    "arrive_together.max_speed_ms": lambda v: ArriveTogetherAction(
        "npc1",
        position=_AT,
        partner_position=_AT,
        max_acceleration_mps2=2.0,
        max_speed_ms=v,
    ),
    "communication_loss.duration": lambda v: CommunicationLossAction(duration=v),
    "construction_zone.start_s": lambda v: ConstructionZoneAction(1, v, 70.0),
    "construction_zone.end_s": lambda v: ConstructionZoneAction(1, 20.0, v),
    "construction_zone.start_time": lambda v: ConstructionZoneAction(
        1, 20.0, 70.0, start_time=v
    ),
    "follow_speed.target_speed_ms": lambda v: FollowSpeedAction("npc1", v, 1.0),
    "follow_speed.rate_mps2": lambda v: FollowSpeedAction("npc1", 1.0, v),
    "replay_traffic.start_time_s": lambda v: ReplayTrafficAction(
        "replay.csv", start_time_s=v
    ),
    "replay_traffic.max_gap_s": lambda v: ReplayTrafficAction(
        "replay.csv", max_gap_s=v
    ),
    "routing.walking_speed": lambda v: RoutingAction(
        "pedestrian1", _GOAL, walking_speed=v
    ),
    "routing.turn_back_ttc_s": lambda v: RoutingAction(
        "pedestrian1", _GOAL, turn_back_ttc_s=v
    ),
    "routing.turn_back_distance_m": lambda v: RoutingAction(
        "pedestrian1", _GOAL, turn_back_distance_m=v
    ),
    "routing.turn_back_within_m": lambda v: RoutingAction(
        "pedestrian1", _GOAL, turn_back_within_m=v
    ),
    "set_speed.target_speed_kmh": lambda v: SetSpeedAction("npc1", v),
    "set_speed.rate_kmh_s": lambda v: SetSpeedAction("npc1", 10.0, v),
    "set_speed.delta_kmh": lambda v: SetSpeedAction(
        "npc1", relative_to="ego", delta_kmh=v
    ),
    "set_speed.factor": lambda v: SetSpeedAction("npc1", relative_to="ego", factor=v),
    "set_speed.max_kmh": lambda v: SetSpeedAction(
        "npc1", relative_to="ego", factor=1.0, max_kmh=v
    ),
    "spawn.speed": lambda v: SpawnAction("npc1", speed=v),
    "spawn.shift_max": lambda v: SpawnAction("npc1", shift_max=v),
    "spawn.length": lambda v: SpawnAction("npc1", length=v),
    "spawn.width": lambda v: SpawnAction("npc1", width=v),
    "speed_cap.delta_kmh": lambda v: SpeedCapAction("npc1", "ego", delta_kmh=v),
    "speed_cap.factor": lambda v: SpeedCapAction("npc1", "ego", factor=v),
    "stalled_object.start_time": lambda v: StalledObjectAction("stalled1", _AT, v),
    "turn.search_distance": lambda v: TurnAction(
        "npc1", TurnDirection.LEFT, search_distance=v
    ),
    "turn.waypoint_step": lambda v: TurnAction(
        "npc1", TurnDirection.LEFT, waypoint_step=v
    ),
    "turn.post_junction_distance": lambda v: TurnAction(
        "npc1", TurnDirection.LEFT, post_junction_distance=v
    ),
    "walk_straight.speed_ms": lambda v: WalkStraightAction("pedestrian1", v),
    "walk_straight.turn_back_ttc_s": lambda v: WalkStraightAction(
        "pedestrian1", 1.4, turn_back_ttc_s=v
    ),
    "walk_straight.turn_back_distance_m": lambda v: WalkStraightAction(
        "pedestrian1", 1.4, turn_back_distance_m=v
    ),
    "walk_straight.turn_back_within_m": lambda v: WalkStraightAction(
        "pedestrian1", 1.4, turn_back_within_m=v
    ),
    # Conditions.
    "collision.min_impulse": lambda v: CollisionCondition(min_impulse=v, label="t"),
    "collision.min_relative_speed_kmh": lambda v: CollisionCondition(
        min_relative_speed_kmh=v, label="t"
    ),
    "ecu_value.tolerance": lambda v: EcuValueCondition(
        "status", "speed", 1.0, tolerance=v, label="t"
    ),
    # The value compared as a float (#4601), and a field sent.
    "ecu_value.value": lambda v: EcuValueCondition("status", "speed", v, label="t"),
    "ecu_send.fields": lambda v: EcuSendAction("VCU", {"gain": v}),
    "entity_filter.min_ahead_m": lambda v: EntityFilter(min_ahead_m=v).validate(),
    "entity_filter.max_ahead_m": lambda v: EntityFilter(max_ahead_m=v).validate(),
    "metric.max_ng_seconds": lambda v: MetricCondition(
        _METRIC, ComparisonRule.LESS_THAN, 1.0, max_ng_seconds=v, label="t"
    ),
    "persistent.duration": lambda v: PersistentCondition(
        ElapsedTimeCondition(1.0, label="c"), v
    ),
    "place_clear.length": lambda v: PlaceClearCondition(_AT, v, 2.0, label="t"),
    "place_clear.width": lambda v: PlaceClearCondition(_AT, 4.0, v, label="t"),
    "place_clear.margin": lambda v: PlaceClearCondition(
        _AT, 4.0, 2.0, margin=v, label="t"
    ),
    "route_arrival_time.tolerance": lambda v: RouteArrivalTimeCondition(
        tolerance=v, label="t"
    ),
    "route_arrival_time.value": lambda v: RouteArrivalTimeCondition(value=v, label="t"),
    "route_arrival_time.seconds": lambda v: RouteArrivalTimeCondition(
        seconds=v, label="t"
    ),
    "route_arrival_time.partner_speed_ms": lambda v: RouteArrivalTimeCondition(
        partner="npc1", partner_speed_ms=v, label="t"
    ),
    "route_arrival_time.acceleration_mps2": lambda v: RouteArrivalTimeCondition(
        acceleration_mps2=v, max_speed_ms=10.0, label="t"
    ),
    "route_arrival_time.max_speed_ms": lambda v: RouteArrivalTimeCondition(
        acceleration_mps2=1.0, max_speed_ms=v, label="t"
    ),
    "route_progress.tolerance": lambda v: RouteProgressCondition(
        tolerance=v, label="t"
    ),
    "route_progress.value": lambda v: RouteProgressCondition(value=v, label="t"),
    "relative_heading.s": lambda v: RelativeHeadingCondition(
        "ego", 0.0, ComparisonRule.LESS_THAN, s=v, label="t"
    ),
    "standstill.duration": lambda v: StandstillCondition("ego", v, label="t"),
    "standstill.speed_threshold": lambda v: StandstillCondition(
        "ego", 1.0, speed_threshold=v, label="t"
    ),
    "temporary_stop.s_margin": lambda v: TemporaryStopCondition(
        "ego", stop_positions=[_STOP], s_margin=v, label="t"
    ),
    "temporary_stop.speed_threshold": lambda v: TemporaryStopCondition(
        "ego", stop_positions=[_STOP], speed_threshold=v, label="t"
    ),
    "temporary_stop.stop_duration": lambda v: TemporaryStopCondition(
        "ego", stop_positions=[_STOP], stop_duration=v, label="t"
    ),
    "waypoint.distance": lambda v: WaypointCondition("ego", v, label="t"),
    # The ones #4574 found: the comparison every scalar condition builds,
    # and the numbers it, or float(), still read unguarded.
    "comparison.value": lambda v: ScalarComparisonRule(
        "speed", ComparisonRule.LESS_THAN, v
    ),
    "comparison.tolerance": lambda v: ScalarComparisonRule(
        "speed", ComparisonRule.EQUAL_TO, 1.0, tolerance=v
    ),
    "elapsed_time.tolerance": lambda v: ElapsedTimeCondition(
        1.0, ComparisonRule.EQUAL_TO, tolerance=v, label="t"
    ),
    "metric.value": lambda v: MetricCondition(
        _METRIC, ComparisonRule.LESS_THAN, v, label="t"
    ),
    "metric.tolerance": lambda v: MetricCondition(
        _METRIC, ComparisonRule.EQUAL_TO, 1.0, v, label="t"
    ),
    "time_to_collision.value": lambda v: TimeToCollisionCondition(
        "ego", "npc1", value=v, label="t"
    ),
    "trajectory_time.time": lambda v: TrajectoryTimeCondition(v),
    "map_area.relief_m": lambda v: MapArea(
        AreaGround.SURFACE_RAISED, relief_m=v
    ).validate(),
    "map_area_from_fields.relief_m": lambda v: map_area_from_fields(
        "SURFACE_RAISED", relief_m=v
    ),
    "off_road_fraction.fraction": lambda v: OffRoadFractionCondition(v, label="t"),
    "stalled_object.end_time": lambda v: StalledObjectAction("stalled1", _AT, 0.0, v),
    # The HILS ego's config.
    "hils.connect_timeout_s": lambda v: HilsEgoConfig(connect_timeout_s=v),
    "hils.ready_timeout_s": lambda v: HilsEgoConfig(ready_timeout_s=v),
    "hils.end_timeout_s": lambda v: HilsEgoConfig(end_timeout_s=v),
    "hils.stale_s": lambda v: HilsEgoConfig(stale_s=v),
}


def _message(build: Callable[[Any], object], value: Any) -> str:
    with pytest.raises(ValueError) as raised:
        build(value)
    return str(raised.value)


def _blanked(message: str, text: str) -> str:
    """*message* with the value's text, *text*, blanked out."""
    return re.sub(rf"(?<![\w-]){re.escape(text)}(?!\w)", "<value>", message)


def _check(build: Callable[[Any], object], key: str, huge: int) -> None:
    infinity = math.inf if huge > 0 else -math.inf
    expected = _blanked(_message(build, infinity), repr(infinity))
    # The argument's own refusal, not another the build hit first.
    assert key.replace("_", " ") in expected.replace("_", " "), expected
    assert _blanked(_message(build, huge), shown(huge)) == expected


@pytest.mark.parametrize("huge", HUGE, ids=HUGE_IDS)
@pytest.mark.parametrize("name", sorted(_BUILDS))
def test_a_huge_int_is_refused_as_infinity_is(name: str, huge: int) -> None:
    _check(_BUILDS[name], name.split(".")[1], huge)


@pytest.mark.parametrize("huge", HUGE, ids=HUGE_IDS)
@pytest.mark.parametrize("key", ["fps", "duration_s"])
def test_a_played_motion_refuses_a_huge_int(
    key: str, huge: int, tmp_path: Path
) -> None:
    from .test_play_motion import RAISED, _write_motion

    motion = _write_motion(tmp_path / "wave.npz", [{}, RAISED])

    def build(value: Any) -> object:
        numbers: dict[str, Any] = {key: value}
        return PlayMotionAction("pedestrian1", motion, **numbers)

    _check(build, key, huge)


#: An int too big for a float as an editor's text field spells it.
HUGE_TEXT = "1" + "0" * 400


@pytest.mark.parametrize(
    "value",
    [HUGE_TEXT, f"-{HUGE_TEXT}", f" {HUGE_TEXT} "],
    ids=["text", "-text", "padded-text"],
)
def test_an_ecu_value_refuses_a_huge_int_as_text(value: str) -> None:
    # int() reads the text, and float() then overflowed on every check (#4601).
    with pytest.raises(ValueError, match="value: expected a finite number"):
        EcuValueCondition("status", "speed", value, label="t")
    with pytest.raises(ValueError, match="fields: gain: expected a finite number"):
        EcuSendAction("VCU", f"gain={value}")
    with pytest.raises(ValueError, match="fields: gain: expected a finite number"):
        EcuSendAction("VCU", {"gain": value})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (2**64, 2**64),
        (-(2**63), -(2**63)),
        (str(2**64), 2**64),
        (1.5, 1.5),
        ("2.5", 2.5),
        (True, True),
        ("On", "On"),
    ],
)
def test_an_ecu_value_a_float_holds_is_taken(value: Any, expected: Any) -> None:
    # A counter as big as 2**64 is finite as a float; a bool and a text are no
    # number.
    condition = EcuValueCondition("status", "speed", value, label="t")
    assert condition.get_details()["value"] == expected
    assert EcuSendAction("VCU", {"gain": value}).fields == {"gain": expected}


@pytest.mark.parametrize("huge", HUGE, ids=HUGE_IDS)
def test_is_finite_reads_a_huge_int_as_not_finite(huge: int) -> None:
    assert not is_finite(huge)


@pytest.mark.parametrize(
    ("value", "finite"),
    [(1, True), (2.5, True), (math.inf, False), (-math.inf, False), (math.nan, False)],
)
def test_is_finite_is_math_isfinite_otherwise(value: float, finite: bool) -> None:
    assert is_finite(value) is finite
