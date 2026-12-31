"""A ``driver`` route on an entity with no actor yet (#4130).

A lanelet-goal route needs nothing placed in the world, so it used to begin
with no actor whatever the entity: on one declared hidden (``spawn.hidden``,
``pending``) or a pedestrian, whose ``route_to`` cannot route without an
actor, the route was dropped with a warning and the action completed.  Such an
entity is waited for now, as a route in world coordinates waits; a vehicle a
backend drives with no actor (a mesoscopic SUMO vehicle far off) is still
handed its route at once.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from autoware_carla_scenario import Lanelet2Pose, RoutingAction, RoutingMode
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.base import reset_control_slots
from autoware_carla_scenario.conditions import AlwaysTrueCondition
from autoware_carla_scenario.conditions.base import BaseCondition, ScenarioResult
from autoware_carla_scenario.entity import registry

_DT = 0.05
_GOAL = Lanelet2Pose(100, 5.0)
_VIA = Lanelet2Pose(99, 2.0)


class _World:
    def get_snapshot(self) -> Any:
        return SimpleNamespace(timestamp=SimpleNamespace(delta_seconds=_DT))


_WORLD: Any = _World()


class _From(BaseCondition):
    """Holds from scenario time *t* on."""

    def __init__(self, t: float) -> None:
        super().__init__(label="from")
        self._t = t

    def check(self, world: Any, elapsed: float) -> Optional[ScenarioResult]:
        if elapsed >= self._t - 1e-9:
            return ScenarioResult(True, "", elapsed)
        return None


def _actor() -> SimpleNamespace:
    transform = SimpleNamespace(
        location=SimpleNamespace(x=1.0, y=2.0, z=0.0),
        rotation=SimpleNamespace(yaw=0.0, pitch=0.0, roll=0.0),
    )
    # In the world: not taken for a destroyed actor (#4498).
    return SimpleNamespace(id=7, is_alive=True, get_transform=lambda: transform)


class _Vehicle:
    """A backend-driven vehicle that records the routes it is handed."""

    use_autopilot = True

    def __init__(self, *, pending: bool) -> None:
        self.pending = pending
        self.actor: Optional[SimpleNamespace] = None
        self.routes: list[tuple[Lanelet2Pose, tuple[Lanelet2Pose, ...]]] = []
        self.resumed = 0

    def spawn(self) -> None:
        """What a spawn action leaves: an actor, no longer pending."""
        self.actor = _actor()
        self.pending = False

    def route_to(
        self, world, goal, *, initial_pose=None, ground_projection=None, waypoints=()
    ):  # noqa: ANN001, ANN201
        self.routes.append((goal, tuple(waypoints)))

    def resume_traffic(self, world: Any) -> None:
        self.resumed += 1

    def set_desired_speed(self, world: Any, speed_kmh: float) -> None:
        pass

    def end_route(self, world: Any) -> None:
        pass


class _Walker:
    """A pedestrian that records the walks it is asked to plan."""

    def __init__(self) -> None:
        self.pending = True
        self.actor: Optional[SimpleNamespace] = None
        self.routes: list[tuple[Lanelet2Pose, tuple[Lanelet2Pose, ...]]] = []
        self.walking = False
        self.walk_path = None

    def spawn(self) -> None:
        self.actor = _actor()
        self.pending = False

    def set_turn_back(self, *args: Any) -> None:
        pass

    def route_to(
        self,
        world,
        goal,
        *,
        initial_pose=None,
        ground_projection=None,
        waypoints=(),
        walking_speed=1.4,
        cross_factor=None,
    ):  # noqa: ANN001, ANN201
        self.routes.append((goal, tuple(waypoints)))
        self.walking = True

    def walk_along(self, *args: Any) -> None:  # pragma: no cover - not walked
        raise AssertionError("a lanelet goal is routed, not walked along")

    def walk_on(self, speed: Optional[float] = None) -> None:
        pass

    def stop_walk(self) -> None:
        self.walking = False


@pytest.fixture(autouse=True)
def _registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(registry, "_VEHICLES", {})
    monkeypatch.setattr(registry, "_PEDESTRIANS", {})
    reset_control_slots()
    yield
    reset_control_slots()


def _route(**kwargs: Any) -> RoutingAction:
    action = RoutingAction(
        "npc1",
        _GOAL,
        waypoints=[_VIA],
        condition=AlwaysTrueCondition(),
        mode=RoutingMode.DRIVER,
        **kwargs,
    )
    return action


def _waits(action: RoutingAction, ticks: int, start: int = 0) -> None:
    for i in range(start, start + ticks):
        action.tick(_WORLD, _DT * i)
        assert action.state is not ActionState.COMPLETE
        assert not action.finished


def _completes(action: RoutingAction, start: int) -> None:
    """Tick *action* on from tick *start* through its end transition."""
    for i in range(start, start + 2):
        action.tick(_WORLD, _DT * i)
    assert action.state is ActionState.COMPLETE


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "has no actor" in r.getMessage()]


def test_a_pending_pedestrian_is_waited_for_and_routed_once_it_appears(
    caplog: pytest.LogCaptureFixture,
) -> None:
    walker = _Walker()
    registry.register_pedestrian_entity("npc1", walker)  # type: ignore[arg-type]
    action = _route()
    with caplog.at_level(logging.WARNING):
        _waits(action, 2)
        assert walker.routes == []
        assert action.state is ActionState.RUNNING
        walker.spawn()
        action.tick(_WORLD, _DT * 2)
    assert walker.routes == [(_GOAL, (_VIA,))]
    assert len(_warnings(caplog)) == 1
    assert not any("no walk to plan" in r.getMessage() for r in caplog.records)
    assert action.state is ActionState.RUNNING
    walker.walking = False
    _completes(action, 3)


def test_a_pending_vehicle_is_waited_for_and_routed_once_it_appears(
    caplog: pytest.LogCaptureFixture,
) -> None:
    vehicle = _Vehicle(pending=True)
    registry.register_entity("npc1", vehicle)
    action = _route()
    # Registered for the init phase, it is put on the tick loop instead: left
    # in the phase it would never be asked again.
    assert action.needs_tick_loop
    with caplog.at_level(logging.WARNING):
        _waits(action, 2)
        assert vehicle.routes == []
        assert action.state is ActionState.RUNNING
        vehicle.spawn()
        action.tick(_WORLD, _DT * 2)
    assert vehicle.routes == [(_GOAL, (_VIA,))]
    assert vehicle.resumed == 1
    assert len(_warnings(caplog)) == 1
    assert action.finished
    _completes(action, 3)


def test_a_vehicle_its_backend_drives_without_an_actor_is_routed_at_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A mesoscopic SUMO vehicle far off: not pending, no actor, its route
    # kept by its backend until it has one.  Unchanged by #4130.
    vehicle = _Vehicle(pending=False)
    registry.register_entity("npc1", vehicle)
    action = _route()
    assert not action.needs_tick_loop
    with caplog.at_level(logging.WARNING):
        action.tick(_WORLD, 0.0)
    assert vehicle.routes == [(_GOAL, (_VIA,))]
    assert vehicle.resumed == 0
    assert action.finished
    assert _warnings(caplog) == []
    _completes(action, 1)


def test_an_until_still_ends_a_run_waiting_for_its_entity() -> None:
    vehicle = _Vehicle(pending=True)
    registry.register_entity("npc1", vehicle)
    action = _route(until=_From(_DT * 3))
    _waits(action, 3)
    _completes(action, 3)
    assert vehicle.routes == []


def test_a_run_waits_on_for_an_entity_that_never_appears() -> None:
    walker = _Walker()
    registry.register_pedestrian_entity("npc1", walker)  # type: ignore[arg-type]
    action = _route()
    _waits(action, 20)
    assert action.state is ActionState.RUNNING
    assert walker.routes == []


def test_a_despawn_ends_a_run_waiting_for_its_entity() -> None:
    # despawn_entity (a DespawnAction's) stops the runs holding the entity's
    # control, as an override does (#3317): the waiting route ends, unrouted.
    from autoware_carla_scenario.actions.despawn import despawn_entity

    class _Despawnable(_Vehicle):
        def release_from_traffic(self, world: Any) -> None:
            pass

        def destroy(self) -> None:
            pass

    vehicle = _Despawnable(pending=True)
    registry.register_entity("npc1", vehicle)
    action = _route()
    _waits(action, 2)
    assert action.state is ActionState.RUNNING
    despawn_entity(_WORLD, "npc1", "despawn")
    assert registry.find_vehicle_entity("npc1") is None
    action.tick(_WORLD, _DT * 2)
    assert action.state is ActionState.COMPLETE
    assert vehicle.routes == []
