"""A vehicle a RoutingAction stopped at its goal (stop_at_goal) drives again
when asked to: a speed above 0, a lane change, a turn (#3463)."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, List, Tuple

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario.traffic.base import LaneChangeDirection, TurnDirection
from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig

from .test_final_approach import _Approach, _DoneApproach
from .test_traffic_backend import _Actor, _on_autopilot, _road, _stand


def _stopped_at_goal(
    monkeypatch: pytest.MonkeyPatch, *, arrived: bool = True
) -> Tuple[Any, Any, Any, Any]:
    """An NPC on autopilot stopped at its goal by finish_at; with *arrived*,
    asked for no speed there and its route ended, as a RoutingAction that
    arrived does."""
    import autoware_carla_scenario.traffic.traffic_manager as tm_module

    _Approach.made = []
    monkeypatch.setattr(tm_module, "FinalApproach", _DoneApproach)
    _road(monkeypatch, 500.0, dead=False)
    npc = _Actor(5)
    npc.attributes = {"role_name": "npc5"}
    npc.location = carla.Location(0.0, 0.0, 0.0)
    backend, client = _on_autopilot(npc)
    tm: Any = client.tm
    tm.lane_changes = []
    tm.force_lane_change = lambda vehicle, right: tm.lane_changes.append(
        (vehicle.id, right)
    )
    entity: Any = SimpleNamespace(actor=npc, role_name="npc5")
    points = [carla.Location(float(x), 0.0, 0.0) for x in (5, 10, 15)]
    assert backend.finish_at(entity, None, points)
    _stand(backend, 3.0)
    (approach,) = _Approach.made
    assert approach.done  # type: ignore[attr-defined]
    if arrived:
        backend.set_desired_speed(entity, None, 0.0)
        backend.end_route(entity, None)
    return backend, client, npc, entity


def test_a_speed_after_its_stop_drives_it_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The issue's steps: stopped, asked for 0 and its route ended, then
    30 km/h -- back on autopilot, its stop approach dropped and no longer
    stepped."""
    backend, client, npc, entity = _stopped_at_goal(monkeypatch)
    assert npc.autopilot == [(True, 8123), (False, 8123)]
    assert backend._kept[5].held
    backend.set_desired_speed(entity, None, 30.0)
    assert npc.autopilot[-1] == (True, 8123)
    kept = backend._kept[5]
    assert kept.approach is None and not kept.held and not kept.at_goal
    assert client.tm.desired_speeds[5][-1] == pytest.approx(30.0)
    (approach,) = _Approach.made
    steps = approach.steps
    _stand(backend, 9.5, since=3.5)
    assert approach.steps == steps
    assert npc.autopilot[-1] == (True, 8123)


def test_the_routes_own_speeds_on_its_way_leave_the_stop_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Speeds the route paces it with before it is over -- none asked for at
    its goal, nor the route ended -- do not take it off its approach."""
    backend, _client, npc, entity = _stopped_at_goal(monkeypatch, arrived=False)
    backend.set_desired_speed(entity, None, 20.0)
    assert npc.autopilot[-1] == (False, 8123)
    assert backend._kept[5].approach is not None and backend._kept[5].held


def test_a_speed_of_0_at_its_stop_does_not_end_the_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopped, asked for 0 and then a speed, its route not ended: the
    approach may have finished short of where the route counts as arrived,
    so the speed is still the route's own pacing and it stays held."""
    backend, _client, npc, entity = _stopped_at_goal(monkeypatch, arrived=False)
    backend.set_desired_speed(entity, None, 0.0)
    backend.set_desired_speed(entity, None, 20.0)
    assert npc.autopilot[-1] == (False, 8123)
    assert backend._kept[5].approach is not None and backend._kept[5].held


def test_a_speed_of_0_while_still_driven_there_does_not_end_the_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wait the route is paced to on its way (0, then a speed) before its
    stop approach is done leaves the approach driving it."""
    import autoware_carla_scenario.traffic.traffic_manager as tm_module

    _Approach.made = []
    monkeypatch.setattr(tm_module, "FinalApproach", _DoneApproach)
    _road(monkeypatch, 500.0, dead=False)
    npc = _Actor(6)
    backend, _client = _on_autopilot(npc)
    entity: Any = SimpleNamespace(actor=npc, role_name="npc6")
    assert backend.finish_at(entity, None, [carla.Location(5.0, 0.0, 0.0)])
    backend.set_desired_speed(entity, None, 0.0)
    backend.set_desired_speed(entity, None, 20.0)
    assert npc.autopilot[-1] == (False, 8123)
    assert backend._kept[6].approach is not None


def test_a_lane_change_after_its_route_ended_drives_it_on(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Its route ended (end_route), a lane change puts it back on autopilot
    and is forced; the 0 km/h it stopped with is warned of."""
    backend, client, npc, entity = _stopped_at_goal(monkeypatch)
    monkeypatch.setattr(backend, "_aim_lane_change", lambda *args: None)
    with caplog.at_level(logging.INFO):
        backend.change_lane(entity, None, LaneChangeDirection.LEFT)
    assert npc.autopilot[-1] == (True, 8123)
    assert backend._kept[5].approach is None
    assert client.tm.lane_changes == [(5, LaneChangeDirection.LEFT.to_carla_bool())]
    said = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("still the 0 km/h" in message for message in said)


def test_a_route_ended_before_its_stop_approach_is_done_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its route ended without a 0 asked for (the RoutingAction stopped):
    a speed drives it on."""
    backend, _client, npc, entity = _stopped_at_goal(monkeypatch, arrived=False)
    backend.end_route(entity, None)
    backend.set_desired_speed(entity, None, 25.0)
    assert npc.autopilot[-1] == (True, 8123)


def test_a_lane_change_while_driven_to_its_goal_is_warned_of(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    backend, _client, npc, entity = _stopped_at_goal(monkeypatch, arrived=False)
    monkeypatch.setattr(backend, "_aim_lane_change", lambda *args: None)
    with caplog.at_level(logging.WARNING):
        backend.change_lane(entity, None, LaneChangeDirection.RIGHT)
    assert npc.autopilot[-1] == (False, 8123)
    said = [r.getMessage() for r in caplog.records]
    assert any("driven to its route's goal" in message for message in said)


def test_a_turn_after_its_stop_drives_it_on(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import autoware_carla_scenario.traffic.traffic_manager as tm_module

    backend, client, npc, entity = _stopped_at_goal(monkeypatch)
    path = [carla.Location(float(x), 0.0, 0.0) for x in (20, 25, 30)]
    monkeypatch.setattr(tm_module, "compute_turn_route", lambda *a, **k: path)
    with caplog.at_level(logging.WARNING):
        backend.turn_at_junction(entity, None, TurnDirection.RIGHT)
    assert npc.autopilot[-1] == (True, 8123)
    kept = backend._kept[5]
    assert kept.approach is None and not kept.held
    assert client.tm.paths[-1] == (5, path)
    assert any("still the 0 km/h" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# SUMO: a vehicle stopped at its goal is driven in CARLA, no longer by SUMO
# ---------------------------------------------------------------------------


def _sumo_stopped(done: bool) -> Tuple[Any, Any]:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig(scenario_vehicles="sumo"))
    backend._running = True
    backend._started = True
    actor = SimpleNamespace(id=7, attributes={})
    backend._external["v0"] = actor
    backend._approaches["v0"] = SimpleNamespace(done=done)
    return backend, SimpleNamespace(actor=actor, role_name="npc")


def test_sumo_warns_once_of_a_speed_for_a_vehicle_stopped_at_its_goal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend, entity = _sumo_stopped(done=True)
    with caplog.at_level(logging.WARNING):
        backend.set_desired_speed(entity, None, 0.0)
        assert caplog.records == []
        backend.set_desired_speed(entity, None, 30.0)
        backend.set_desired_speed(entity, None, 31.0)
    said: List[str] = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and "stopped at its goal" in said[0]


def test_sumo_paces_a_vehicle_on_its_way_to_its_goal_quietly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend, entity = _sumo_stopped(done=False)
    with caplog.at_level(logging.WARNING):
        backend.set_desired_speed(entity, None, 30.0)
    assert caplog.records == []


def test_sumo_warns_of_a_lane_change_or_turn_for_a_vehicle_at_its_goal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend, entity = _sumo_stopped(done=True)
    with caplog.at_level(logging.WARNING):
        backend.change_lane(entity, None, LaneChangeDirection.LEFT)
    assert "a lane change to the left" in caplog.records[-1].getMessage()
    backend, entity = _sumo_stopped(done=False)
    with caplog.at_level(logging.WARNING):
        backend.turn_at_junction(entity, None, TurnDirection.LEFT)
    assert "is stopping at its goal" in caplog.records[-1].getMessage()


def test_a_vehicle_left_by_sumo_forgets_its_goal_warnings() -> None:
    backend, entity = _sumo_stopped(done=True)
    backend.set_desired_speed(entity, None, 30.0)
    assert backend._goal_warned == {("v0", True)}
    backend._traci = SimpleNamespace(vehicle=SimpleNamespace(remove=lambda i: None))
    entity.actor.is_alive = False
    backend._leave("v0", entity.actor)
    assert backend._goal_warned == set()
