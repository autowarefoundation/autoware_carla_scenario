"""An action still naming an entity that is not in the world -- despawned,
or never spawned -- says so once, not on every tick it executes (#2430),
as ``actions/despawn.py`` promises."""

from __future__ import annotations

import logging
from typing import Callable
from unittest.mock import MagicMock

import pytest

from autoware_carla_scenario import (
    EmergencyAction,
    LaneChangeAction,
    PerceptionFaultInjectionAction,
    SetSpeedAction,
    TurnIndicatorAction,
    TurnIndicatorState,
)
from autoware_carla_scenario.actions._trajectory_run import TrajectoryRun
from autoware_carla_scenario.actions.base import BaseAction
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose
from autoware_carla_scenario.traffic import LaneChangeDirection
from autoware_carla_scenario.trajectory.model import Trajectory, TrajectoryVertex


def _world() -> MagicMock:
    world = MagicMock()
    world.get_actors.return_value = []
    return world


def _not_found(caplog: pytest.LogCaptureFixture) -> int:
    return sum(
        1
        for record in caplog.records
        if record.levelno == logging.WARNING and "not found" in record.getMessage()
    )


_ACTIONS: dict[str, Callable[[], BaseAction]] = {
    # Reissued every tick of its run, which never ends without the vehicle.
    "set_speed": lambda: SetSpeedAction(
        entity_name="gone", target_speed_kmh=30.0, rate_kmh_s=1.0
    ),
    # Instantaneous and repeating: executed on every other tick.
    "turn_indicator": lambda: TurnIndicatorAction(
        "gone", TurnIndicatorState.LEFT, once=False
    ),
    "emergency": lambda: EmergencyAction("gone", once=False),
    # Repeating, on a trigger of its own; its run waits on the vehicle.
    "lane_change": lambda: LaneChangeAction(
        "gone", LaneChangeDirection.LEFT, once=False
    ),
    # Moved every tick of its run, through BaseAction's once-a-run flag
    # rather than one of its own (#2597).
    "trajectory_run": lambda: TrajectoryRun(
        "gone",
        Trajectory(
            "line",
            [
                TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0, yaw=0.0)),
                TrajectoryVertex(CarlaWorldPose(20.0, 0.0, 0.0, yaw=0.0)),
            ],
        ),
    ),
}


@pytest.mark.parametrize("make", list(_ACTIONS.values()), ids=list(_ACTIONS))
def test_said_once_per_run(
    make: Callable[[], BaseAction], caplog: pytest.LogCaptureFixture
) -> None:
    action = make()
    world = _world()
    with caplog.at_level(logging.WARNING):
        for tick in range(40):
            action.tick(world, tick * 0.05)
    assert _not_found(caplog) == 1

    # The next run says it again, once.
    caplog.clear()
    action.close()
    action.reset()
    with caplog.at_level(logging.WARNING):
        for tick in range(40):
            action.tick(world, tick * 0.05)
    assert _not_found(caplog) == 1


def test_each_action_says_it_for_itself(caplog: pytest.LogCaptureFixture) -> None:
    world = _world()
    speed = SetSpeedAction(entity_name="gone", target_speed_kmh=30.0, rate_kmh_s=1.0)
    lane = LaneChangeAction("gone", LaneChangeDirection.LEFT, once=False)
    with caplog.at_level(logging.WARNING):
        for tick in range(10):
            speed.tick(world, tick * 0.05)
            lane.tick(world, tick * 0.05)
    assert _not_found(caplog) == 2


def test_a_perception_fault_on_a_missing_actor_is_said_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    action = PerceptionFaultInjectionAction("gone", once=False)
    world = _world()
    with caplog.at_level(logging.WARNING):
        for _ in range(5):
            action.execute(world)
    assert _not_found(caplog) == 1


def _not_in_the_world(caplog: pytest.LogCaptureFixture) -> int:
    return sum(
        1
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "is not in the world" in record.getMessage()
    )


def test_a_repeating_despawn_of_an_entity_already_gone_says_so_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Instantaneous and repeating, it fires on every tick its trigger holds;
    the entity gone, each firing found it so and said it again (#2719)."""
    from autoware_carla_scenario.actions.despawn import DespawnAction

    action = DespawnAction("gone", once=False)
    world = _world()
    with caplog.at_level(logging.WARNING):
        for tick in range(6):
            action.tick(world, tick * 0.05)
    assert _not_in_the_world(caplog) == 1


def test_a_repeating_despawn_of_a_prop_already_gone_says_so_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """As for an entity: a prop no longer standing is said once (#2719)."""
    from autoware_carla_scenario.actions.despawn import DespawnAction

    action = DespawnAction(name="gone_prop", once=False)
    world = _world()
    with caplog.at_level(logging.WARNING):
        for tick in range(6):
            action.tick(world, tick * 0.05)
    said = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "no prop 'gone_prop' to remove" in record.getMessage()
    ]
    assert len(said) == 1


def test_despawn_entity_still_says_a_missing_entity_by_default(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Its other caller, the fallen-walker cleanup, keeps its warning."""
    from autoware_carla_scenario.actions.despawn import despawn_entity

    with caplog.at_level(logging.WARNING):
        assert despawn_entity(_world(), "gone", "fallen walker") is None
        assert despawn_entity(_world(), "gone", "fallen walker") is None
    assert _not_in_the_world(caplog) == 2


def _warned(caplog: pytest.LogCaptureFixture, needle: str) -> int:
    return sum(
        1
        for record in caplog.records
        if record.levelno == logging.WARNING and needle in record.getMessage()
    )


def _two_runs(
    action: BaseAction, caplog: pytest.LogCaptureFixture, needle: str
) -> tuple[int, int]:
    """How many times *needle* is warned in each of two runs of six ticks."""
    world = _world()
    said: list[int] = []
    for _ in range(2):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            for tick in range(6):
                action.tick(world, tick * 0.05)
        said.append(_warned(caplog, needle))
        action.close()
        action.reset()
    return said[0], said[1]


def test_a_repeating_spawn_of_an_entity_not_in_the_world_says_so_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Instantaneous and repeating, it fires on every tick its trigger holds;
    an entity neither in the world nor declared was said on each (#2430)."""
    from autoware_carla_scenario import SpawnAction

    action = SpawnAction("gone", once=False)
    assert _two_runs(action, caplog, "'gone' is not in the world") == (1, 1)


def test_a_repeating_path_speed_change_of_no_path_says_so_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No routing run holds the entity's speed: said once a run (#2430)."""
    from autoware_carla_scenario import FollowSpeedAction

    action = FollowSpeedAction("gone", 0.0, 4.0, once=False)
    assert _two_runs(action, caplog, "is driven along no path") == (1, 1)


class _Unretimable:
    """A run holding the speed that cannot be retimed, for a reason it says."""

    def __init__(self, *whys: str) -> None:
        self._whys = list(whys)
        self._asked = 0

    def _retime_path(self, *_: object) -> str:
        why = self._whys[min(self._asked // 3, len(self._whys) - 1)]
        self._asked += 1
        return why


def test_a_repeating_path_speed_change_says_each_reason_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The same reason, every tick, is said once; a new one is said too."""
    from unittest.mock import patch

    from autoware_carla_scenario import FollowSpeedAction

    holder = _Unretimable("r1 has no run under way", "r2 is in driver mode")
    with patch(
        "autoware_carla_scenario.actions.follow_speed.control_holding",
        return_value=holder,
    ):
        action = FollowSpeedAction("npc", 0.0, 4.0, once=False)
        world = _world()
        with caplog.at_level(logging.WARNING):
            for tick in range(6):
                action.tick(world, tick * 0.05)
    assert _warned(caplog, "cannot be changed: r1 has no run under way") == 1
    assert _warned(caplog, "cannot be changed: r2 is in driver mode") == 1


_FIND_LIGHTS = (
    "autoware_carla_scenario.actions.traffic_signal."
    "find_traffic_lights_for_lanelet2_id"
)


def test_a_repeating_signal_change_of_ids_with_no_light_says_so_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each id with no light, and that none matched, said once a run (#2430)."""
    from unittest.mock import patch

    from autoware_carla_scenario import TrafficSignalAction

    with patch(_FIND_LIGHTS, return_value=[]):
        action = TrafficSignalAction("Red", [123, 456], once=False)
        assert _two_runs(action, caplog, "no traffic light found for") == (2, 2)
        assert _two_runs(action, caplog, "no matching signals found") == (1, 1)


def test_a_repeating_signal_change_sets_the_lights_found_and_says_the_rest_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from unittest.mock import patch

    from autoware_carla_scenario import TrafficSignalAction

    light = MagicMock()
    light.id = 1

    def found(_world: object, lanelet2_id: int) -> list[MagicMock]:
        return [light] if lanelet2_id == 123 else []

    with patch(_FIND_LIGHTS, side_effect=found):
        action = TrafficSignalAction("Red", [123, 456], once=False)
        assert _two_runs(action, caplog, "ID 456") == (1, 1)
    # Set on every tick all the same.
    assert light.set_state.call_count == 12


@pytest.mark.parametrize(
    ("junction_lights", "needle"),
    [
        (ValueError("this scenario has no route"), "this scenario has no route"),
        (lambda *_: [], "no traffic light on the paths into route"),
    ],
    ids=["no_route", "no_light"],
)
def test_a_repeating_signal_change_of_a_route_junction_says_so_once(
    junction_lights: object, needle: str, caplog: pytest.LogCaptureFixture
) -> None:
    from unittest.mock import patch

    from autoware_carla_scenario import TrafficSignalAction
    from autoware_carla_scenario.actions.traffic_signal import TrafficLightTarget

    with (
        patch(
            "autoware_carla_scenario.route.active.scenario_route_frame",
            return_value=object(),
        ),
        patch(
            "autoware_carla_scenario.route.positions.junction_traffic_lights",
            side_effect=junction_lights,
        ),
    ):
        action = TrafficSignalAction("Red", TrafficLightTarget.ROUTE, once=False)
        assert _two_runs(action, caplog, needle) == (1, 1)
