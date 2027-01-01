"""A flag of an action or condition given as text (#3468).

``"false"`` is truthy: ``SetSpeedAction(..., overrides="false")`` overrode
the running holder, ``continuous="true"`` was a one-shot relative change and
``freeze="false"`` froze the lights.  A flag now takes only ``True`` or
``False`` (``enum_settings.bool_setting``, as #3292 made
``EmergencyAction(active=...)``), refused when the action is built, naming it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    AdversityActiveCondition,
    ConstructionZoneAction,
    DistanceCoordinateSystem,
    EntityDistanceCondition,
    EntityPositionDistanceCondition,
    NotCondition,
    SetSpeedAction,
    SpawnAction,
    TimeToCollisionCondition,
    TrafficSignalAction,
)
from autoware_carla_scenario.actions._trajectory_run import TrajectoryRun
from autoware_carla_scenario.actions.adversarial_traffic import AdversarialTrafficAction
from autoware_carla_scenario.actions.background_traffic import LaneletRegion
from autoware_carla_scenario.actions.replay_traffic import ReplayTrafficAction
from autoware_carla_scenario.actions.routing import RoutingAction
from autoware_carla_scenario.adversity.nade import NadeAdversity
from autoware_carla_scenario.adversity.triggers import AdversityKind, AdversityLocation
from autoware_carla_scenario.conditions.always_true import AlwaysTrueCondition
from autoware_carla_scenario.conditions.entity_filter import EntityFilter
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose
from autoware_carla_scenario.trajectory.model import Trajectory, TrajectoryVertex

from . import _route_maps as rm
from .test_construction_zone import SHORT
from .test_replay_traffic import dataset  # noqa: F401  (a fixture)


def _line() -> Trajectory:
    return Trajectory(
        "line",
        [
            TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0, yaw=0.0)),
            TrajectoryVertex(CarlaWorldPose(20.0, 0.0, 0.0, yaw=0.0)),
        ],
    )


_RED = carla.TrafficLightState.Red

#: Each builder, given the flag's value, and the flag's name.
_FLAGS: dict[str, tuple[str, Callable[[Any], object]]] = {
    "base.once": ("once", lambda v: SetSpeedAction("npc1", 10.0, once=v)),
    "base.overrides": (
        "overrides",
        lambda v: SetSpeedAction("npc1", 10.0, overrides=v),
    ),
    "base.reissue": ("reissue", lambda v: SetSpeedAction("npc1", 10.0, reissue=v)),
    "set_speed.continuous": (
        "continuous",
        lambda v: SetSpeedAction(
            "npc1", relative_to="npc2", delta_kmh=1.0, continuous=v
        ),
    ),
    "traffic_signal.freeze": (
        "freeze",
        lambda v: TrafficSignalAction(_RED, [1], freeze=v),
    ),
    "traffic_signal.once": ("once", lambda v: TrafficSignalAction(_RED, [1], once=v)),
    "spawn.on_ground": ("on_ground", lambda v: SpawnAction("npc1", on_ground=v)),
    "routing.stop_at_end": (
        "stop_at_end",
        lambda v: RoutingAction("npc1", trajectory=_line(), stop_at_end=v),
    ),
    "routing.stop_for_walkers": (
        "stop_for_walkers",
        lambda v: RoutingAction("npc1", trajectory=_line(), stop_for_walkers=v),
    ),
    "routing.stop_at_goal": (
        "stop_at_goal",
        lambda v: RoutingAction("npc1", trajectory=_line(), stop_at_goal=v),
    ),
    "construction_zone.close_lane": (
        "close_lane",
        lambda v: ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, SHORT, close_lane=v),
    ),
    "construction_zone.clear_traffic": (
        "clear_traffic",
        lambda v: ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, SHORT, clear_traffic=v),
    ),
    "construction_zone.close_road": (
        "close_road",
        lambda v: ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, SHORT, close_road=v),
    ),
    "adversarial_traffic.drive_background": (
        "drive_background",
        lambda v: AdversarialTrafficAction(
            [NadeAdversity(AdversityKind.BRAKE_CHECK, AdversityLocation.ANY, 0.01)],
            drive_background=v,
        ),
    ),
    "lanelet_region.warn_if_empty": (
        "warn_if_empty",
        lambda v: LaneletRegion([{"type": "is_junction"}], warn_if_empty=v),
    ),
    "entity_filter.include_reference": (
        "include_reference",
        lambda v: EntityFilter(include_reference=v),
    ),
    "not.holds_when_pending": (
        "holds_when_pending",
        lambda v: NotCondition(AlwaysTrueCondition(), holds_when_pending=v),
    ),
    "adversity_active.include_responses": (
        "include_responses",
        lambda v: AdversityActiveCondition(include_responses=v, label="a"),
    ),
    "entity_distance.vertical": (
        "vertical",
        lambda v: EntityDistanceCondition("ego", "npc", 5.0, label="t", vertical=v),
    ),
    "entity_distance.edge_to_edge": (
        "edge_to_edge",
        lambda v: EntityDistanceCondition("ego", "npc", 5.0, label="t", edge_to_edge=v),
    ),
    "entity_distance.signed": (
        "signed",
        lambda v: EntityDistanceCondition(
            "ego",
            "npc",
            5.0,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="t",
            signed=v,
        ),
    ),
    "entity_distance.in_its_lane": (
        "in_its_lane",
        lambda v: EntityDistanceCondition(
            "ego",
            "npc",
            5.0,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="t",
            in_its_lane=v,
        ),
    ),
    "entity_position_distance.vertical": (
        "vertical",
        lambda v: EntityPositionDistanceCondition(
            "ego", CarlaWorldPose(0.0, 0.0, 0.0), 5.0, label="t", vertical=v
        ),
    ),
    "time_to_collision.edge_to_edge": (
        "edge_to_edge",
        lambda v: TimeToCollisionCondition(
            "ego", "npc", 4.0, label="t", edge_to_edge=v
        ),
    ),
}


@pytest.mark.parametrize("case", sorted(_FLAGS))
def test_a_flag_takes_a_bool(case: str) -> None:
    _, build = _FLAGS[case]
    build(True)
    build(False)


@pytest.mark.parametrize("value", ["false", "true", 0, 1])
@pytest.mark.parametrize("case", sorted(_FLAGS))
def test_a_flag_that_is_no_bool_is_refused_when_built(case: str, value: Any) -> None:
    key, build = _FLAGS[case]
    with pytest.raises(ValueError, match=rf"^{key} must be True or False"):
        build(value)


@pytest.mark.parametrize("value", ["false", "true", 0, 1])
def test_hidden_outside_trajectory_must_be_a_bool(value: Any) -> None:
    """Checked before it is read: ``"false"`` would ask for a timed position
    run."""
    TrajectoryRun("npc1", _line(), hidden_outside_trajectory=False)
    with pytest.raises(ValueError, match="^hidden_outside_trajectory must be"):
        TrajectoryRun("npc1", _line(), hidden_outside_trajectory=value)


@pytest.mark.parametrize("value", ["false", "true", 0, 1])
def test_include_pedestrians_must_be_a_bool(
    dataset: Path,  # noqa: F811
    value: Any,
) -> None:
    """``"false"`` replayed the recording's pedestrians too."""
    ReplayTrafficAction(dataset, include_pedestrians=True)
    ReplayTrafficAction(dataset, include_pedestrians=False)
    with pytest.raises(ValueError, match="^include_pedestrians must be True or False"):
        ReplayTrafficAction(dataset, include_pedestrians=value)


def _text(value: str) -> Any:
    """*value* as the Python API might be handed it, past the type hints."""
    return value


def test_reissue_and_continuous_may_be_left_unsaid() -> None:
    SetSpeedAction("npc1", 10.0, reissue=None)
    SetSpeedAction("npc1", relative_to="npc2", delta_kmh=1.0, continuous=None)


def test_a_text_override_no_longer_stops_the_holder() -> None:
    """The issue's reproduction: refused at construction, not obeyed."""
    with pytest.raises(ValueError, match="overrides must be True or False"):
        SetSpeedAction("npc1", 10.0, overrides=_text("false"), rate_kmh_s=1.0)


def test_continuous_text_without_a_reference_names_the_flag() -> None:
    with pytest.raises(ValueError, match="continuous must be True or False"):
        SetSpeedAction("npc1", 10.0, continuous=_text("true"))
