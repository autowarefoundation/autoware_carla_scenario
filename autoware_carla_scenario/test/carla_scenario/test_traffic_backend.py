"""What a traffic backend is, and what the default one does.

The manoeuvres themselves are pinned by ``test_driven``, which drives them
through an entity exactly as an action does.  These tests are about the other
half: the lifecycle the runner calls, the one-authority-per-vehicle rule, and
the promise every backend makes -- that an intent it cannot carry out is a
warning, not an exception thrown into the tick loop.

CARLA is faked.  Every call under test is a single RPC against a handle, so a
live server would only make the test slower.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Iterator, List, Optional, Tuple

import pytest

from autoware_carla_scenario.entity import (
    SpawnPointIndex,
    VehicleEntity,
    VehicleEntityConfig,
)
from autoware_carla_scenario.traffic.driven import BackendDriven
from autoware_carla_scenario.traffic import (
    NullTrafficBackend,
    TrafficBackend,
    TrafficContext,
    build_backend,
)
from autoware_carla_scenario.traffic.base import LaneChangeDirection, TurnDirection
from autoware_carla_scenario.traffic.config import TrafficManagerBackendConfig
from autoware_carla_scenario.traffic.traffic_manager import TrafficManagerBackend


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def _kept_kmh(backend: TrafficManagerBackend, seen: float, actor_id: int) -> float:
    """The speed, km/h, vehicle *actor_id*'s driver keeps in *seen* metres:
    the weather rules' sight_speed at the quantile *backend* gave its driver."""
    from autoware_carla_scenario.visibility import sight_speed_at

    return sight_speed_at(seen, backend._quantiles[actor_id]) * 3.6


class _Actor:
    def __init__(self, actor_id: int, speed_limit: float = 50.0) -> None:
        self.id = actor_id
        self.attributes: dict = {}
        self.autopilot: List[Tuple[bool, int]] = []
        self.speed_limit = speed_limit
        self.is_alive = True
        self.speed = 0.0
        self.location: Any = None
        self.controls: List[Any] = []
        self.destroyed = False

    def get_speed_limit(self) -> float:
        return self.speed_limit

    def set_autopilot(self, enabled: bool, port: int) -> None:
        self.autopilot.append((enabled, port))

    def get_velocity(self) -> Any:
        if self.destroyed:
            raise RuntimeError("destroyed")
        return SimpleNamespace(x=self.speed, y=0.0, z=0.0)

    def get_location(self) -> Any:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        return self.location or carla.Location(0.0, 0.0, 0.0)

    def apply_control(self, control: Any) -> None:
        self.controls.append(control)


class _ActorList:
    def __init__(self, actors: List[_Actor]) -> None:
        self._actors = actors
        self.filters: List[str] = []

    def filter(self, pattern: str) -> List[_Actor]:
        self.filters.append(pattern)
        return list(self._actors)


class _World:
    def __init__(self, actors: Optional[List[_Actor]] = None) -> None:
        self._actors = _ActorList(actors or [])

    def get_actors(self) -> _ActorList:
        return self._actors

    def get_map(self) -> Any:
        """A map no actor stands on: no road ahead to search."""
        return SimpleNamespace(get_waypoint=lambda location: None)


class _TrafficManager:
    """A TrafficManager that keeps a vehicle's speed as LibCarla's
    ``Parameters.cpp`` does: a percentage under the limit or an exact speed,
    either dropping the other, and the global percentage (LibCarla's default
    0) for a vehicle with neither."""

    def __init__(self) -> None:
        self.synchronous: List[bool] = []
        self.seeds: List[int] = []
        self.shut_downs = 0
        #: actor id -> every percentage under the limit it was given.
        self.speed_differences: dict = {}
        #: actor id -> every exact speed (km/h) it was given.
        self.desired_speeds: dict = {}
        #: Every global percentage set.
        self.global_differences: List[float] = []
        self.paths: List[Tuple[int, List[Any]]] = []
        self._percentage: dict = {}
        self._exact: dict = {}
        self._global = 0.0

    def vehicle_percentage_speed_difference(self, actor: Any, percent: float) -> None:
        self.speed_differences.setdefault(actor.id, []).append(percent)
        self._percentage[actor.id] = min(100.0, percent)
        self._exact.pop(actor.id, None)

    def set_desired_speed(self, actor: Any, speed: float) -> None:
        self.desired_speeds.setdefault(actor.id, []).append(speed)
        self._exact[actor.id] = max(0.0, speed)
        self._percentage.pop(actor.id, None)

    def global_percentage_speed_difference(self, percent: float) -> None:
        self.global_differences.append(percent)
        self._global = min(100.0, percent)

    def target_kmh(self, actor: Any) -> float:
        """The speed it drives at (``GetVehicleTargetVelocity``)."""
        if actor.id in self._percentage:
            percent = self._percentage[actor.id]
        elif actor.id in self._exact:
            return float(self._exact[actor.id])
        else:
            percent = self._global
        return float(actor.speed_limit * (1.0 - percent / 100.0))

    def set_path(self, vehicle: Any, path: List[Any]) -> None:
        self.paths.append((vehicle.id, list(path)))

    def set_synchronous_mode(self, enabled: bool) -> None:
        self.synchronous.append(enabled)

    def set_random_device_seed(self, seed: int) -> None:
        self.seeds.append(seed)

    def shut_down(self) -> None:
        self.shut_downs += 1


class _Client:
    def __init__(self, tm: Optional[_TrafficManager] = None) -> None:
        self.tm = tm or _TrafficManager()
        self.ports: List[int] = []

    def get_trafficmanager(self, port: int) -> _TrafficManager:
        self.ports.append(port)
        return self.tm


def _context(client: Any, world: Any = None, seed: int = 7) -> TrafficContext:
    return TrafficContext(client=client, world=world or _World(), random_seed=seed)


# ---------------------------------------------------------------------------
# The contract every backend keeps
# ---------------------------------------------------------------------------


def _backends() -> List[TrafficBackend]:
    """One of each built-in backend, for the tests that hold for all of them."""
    return [NullTrafficBackend(), TrafficManagerBackend(client=_Client())]


@pytest.mark.parametrize("backend", _backends(), ids=lambda b: b.name)
class TestTheContract:
    """Promises the runner relies on, from whichever backend it was given."""

    def test_the_lifecycle_runs_end_to_end(self, backend: TrafficBackend) -> None:
        world = _World([_Actor(1)])
        backend.prepare(_context(_Client(), world))
        backend.start(world)
        backend.tick(world, 0.05)
        backend.close()

    def test_closing_twice_is_closing_once(self, backend: TrafficBackend) -> None:
        """Teardown runs whatever happened during the run, including twice."""
        backend.prepare(_context(_Client()))
        backend.close()
        backend.close()

    def test_closing_without_preparing_is_safe(self, backend: TrafficBackend) -> None:
        """A run that failed before prepare() still reaches the finally block."""
        backend.close()

    def test_an_intent_never_raises(self, backend: TrafficBackend) -> None:
        """A backend that cannot do something warns; it does not end the run.

        A scenario is perfectly valid with a manoeuvre its traffic model has no
        answer for, and an exception here would come out of the tick loop.
        """
        # Not a DrivenEntity: a stand-in with nothing a backend reads.
        entity: Any = object()
        world = _World()
        backend.change_lane(entity, world, LaneChangeDirection.LEFT)
        backend.turn_at_junction(entity, world, TurnDirection.RIGHT)
        backend.follow_route(entity, world, [])
        assert backend.lane_change_finished(entity, world) is False

    def test_it_names_itself_for_the_result_record(
        self, backend: TrafficBackend
    ) -> None:
        assert backend.describe()["backend"] == backend.name


# ---------------------------------------------------------------------------
# The TrafficManager backend
# ---------------------------------------------------------------------------


class TestTrafficManagerPrepare:
    def test_the_manager_is_put_in_step_and_seeded(self) -> None:
        """Both, before anything is spawned: a seed set later decides nothing."""
        client = _Client()
        backend = TrafficManagerBackend()
        backend.prepare(_context(client, seed=42))
        assert client.tm.synchronous == [True]
        assert client.tm.seeds == [42]

    def test_its_default_speed_is_set_not_assumed(self) -> None:
        """LibCarla's own default, 0 % under the limit, whatever the build."""
        from autoware_carla_scenario.traffic.traffic_manager import (
            TM_DEFAULT_SPEED_DIFFERENCE_PCT,
        )

        client = _Client()
        TrafficManagerBackend().prepare(_context(client))
        assert TM_DEFAULT_SPEED_DIFFERENCE_PCT == 0.0
        assert client.tm.global_differences == [0.0]

    def test_the_configured_port_is_the_one_reached(self) -> None:
        client = _Client()
        backend = TrafficManagerBackend(TrafficManagerBackendConfig(port=8123))
        backend.prepare(_context(client))
        assert client.ports == [8123]

    def test_without_a_client_nothing_is_sent_and_nothing_raises(self) -> None:
        TrafficManagerBackend().prepare(TrafficContext())


class TestTrafficManagerStart:
    def test_every_vehicle_is_handed_over(self) -> None:
        actors = [_Actor(1), _Actor(2)]
        world = _World(actors)
        backend = TrafficManagerBackend(
            TrafficManagerBackendConfig(port=8123), client=_Client()
        )
        backend.start(world)
        assert [a.autopilot for a in actors] == [[(True, 8123)], [(True, 8123)]]

    def test_only_vehicles(self) -> None:
        """Walkers and sensors are nobody's to autopilot."""
        world = _World([_Actor(1)])
        TrafficManagerBackend(client=_Client()).start(world)
        assert world.get_actors().filters == ["vehicle.*"]

    def test_a_named_actor_is_left_alone(self) -> None:
        """One authority per vehicle: an ego under external control is skipped.

        Passed as data rather than assumed, so the rule holds for a backend
        that has never heard of an Autoware ego.
        """
        ego, npc = _Actor(1), _Actor(2)
        backend = TrafficManagerBackend(client=_Client())
        backend.start(_World([ego, npc]), skip_actor_ids={ego.id})
        assert ego.autopilot == []
        assert npc.autopilot == [(True, backend.port)]


def _stand_in(actor: Any, role_name: Optional[str] = "npc1") -> Any:
    """An entity as a backend reads it: its actor and role name, nothing else."""
    if role_name is None:
        return SimpleNamespace(actor=actor)
    return SimpleNamespace(actor=actor, role_name=role_name)


class TestTrafficManagerRelease:
    """An action that drives a vehicle itself takes it back from the manager."""

    def test_released_after_start_it_comes_off_autopilot(self) -> None:
        npc = _Actor(2)
        backend = TrafficManagerBackend(
            TrafficManagerBackendConfig(port=8123), client=_Client()
        )
        backend.start(_World([npc]))
        backend.release(_stand_in(npc), _World())
        assert npc.autopilot == [(True, 8123), (False, 8123)]

    def test_released_before_start_it_is_never_handed_over(self) -> None:
        npc, other = _Actor(2), _Actor(3)
        backend = TrafficManagerBackend(client=_Client())
        backend.release(_stand_in(npc), _World())
        backend.start(_World([npc, other]))
        assert npc.autopilot == []
        assert other.autopilot == [(True, backend.port)]

    def test_a_new_run_forgets_what_was_released(self) -> None:
        npc = _Actor(2)
        backend = TrafficManagerBackend(client=_Client())
        backend.release(_stand_in(npc), _World())
        backend.close()
        backend.start(_World([npc]))
        assert npc.autopilot == [(True, backend.port)]


class TestTrafficManagerResume:
    """An action done with a vehicle hands it back to the manager."""

    def test_resumed_after_start_it_goes_back_on_autopilot(self) -> None:
        npc = _Actor(2)
        backend = TrafficManagerBackend(
            TrafficManagerBackendConfig(port=8123), client=_Client()
        )
        backend.start(_World([npc]))
        backend.release(_stand_in(npc), _World())
        backend.resume(_stand_in(npc), _World())
        assert npc.autopilot == [(True, 8123), (False, 8123), (True, 8123)]
        # Saying it twice is harmless.
        backend.resume(_stand_in(npc), _World())
        assert len(npc.autopilot) == 3

    def test_resumed_before_start_it_is_handed_over_at_start(self) -> None:
        npc = _Actor(2)
        backend = TrafficManagerBackend(client=_Client())
        backend.release(_stand_in(npc), _World())
        backend.resume(_stand_in(npc), _World())
        backend.start(_World([npc]))
        assert npc.autopilot == [(True, backend.port)]

    def test_a_vehicle_driven_elsewhere_is_never_put_on_autopilot(self) -> None:
        """An ego skipped at start stays its stack's, released and resumed or not."""
        ego = _Actor(1)
        backend = TrafficManagerBackend(client=_Client())
        backend.start(_World([ego]), skip_actor_ids={ego.id})
        backend.release(_stand_in(ego), _World())
        backend.resume(_stand_in(ego), _World())
        assert ego.autopilot == [(False, backend.port)]

    def test_a_vehicle_never_released_is_left_alone(self) -> None:
        npc = _Actor(2)
        backend = TrafficManagerBackend(client=_Client())
        backend.start(_World([npc]))
        backend.resume(_stand_in(npc), _World())
        assert npc.autopilot == [(True, backend.port)]


class TestTrafficManagerBackgroundVehicles:
    """An adversity takes a background vehicle over by its actor alone (#417)."""

    def test_the_background_vehicles_are_offered_by_role_name(self) -> None:
        live, gone = _Actor(2), _Actor(3)
        live.is_alive, gone.is_alive = True, False  # type: ignore[attr-defined]
        backend = TrafficManagerBackend(client=_Client())
        backend._background = {"background1": live, "background2": gone}  # type: ignore[dict-item]
        # The dead one is no agent of the scene, so never chosen, and is
        # forgotten (#2245).
        assert backend.background_actors(_World()) == {"background1": live}
        assert backend._background == {"background1": live}
        assert NullTrafficBackend().background_actors(_World()) == {}

    def test_a_background_vehicle_comes_off_and_back_on_autopilot(self) -> None:
        npc = _Actor(2)
        npc.attributes = {"role_name": "background1"}
        backend = TrafficManagerBackend(
            TrafficManagerBackendConfig(port=8123), client=_Client()
        )
        backend.start(_World([npc]))
        backend.release_actor(_World(), npc)  # type: ignore[arg-type]
        backend.resume_actor(_World(), npc)  # type: ignore[arg-type]
        assert npc.autopilot == [(True, 8123), (False, 8123), (True, 8123)]
        assert NullTrafficBackend().release_actor(_World(), npc) is None  # type: ignore[arg-type,func-returns-value]


@pytest.mark.parametrize(
    ("intent", "entity_method"),
    [("release", "release_from_traffic"), ("resume", "resume_traffic")],
)
class TestTheHandOverIntents:
    """Release and resume go to the entity's own backend; the base does nothing."""

    def test_the_entity_asks_its_own_backend(
        self, intent: str, entity_method: str
    ) -> None:
        asked: List[Any] = []
        backend = NullTrafficBackend()
        setattr(backend, intent, lambda entity, world: asked.append(entity))
        entity = VehicleEntity(
            VehicleEntityConfig(role_name="npc1", spawn_location=SpawnPointIndex(0))
        )
        entity.set_traffic_backend(backend)
        getattr(entity, entity_method)(_World())
        assert asked == [entity]

    def test_the_base_backend_does_it_quietly(
        self, intent: str, entity_method: str
    ) -> None:
        getattr(NullTrafficBackend(), intent)(
            _stand_in(_Actor(1), role_name=None), _World()
        )


class TestVehicleEntityDestroy:
    def test_it_holds_no_map_past_its_run(self) -> None:
        """A finished run's scenarios stay in the queue, and their entities with
        them: a map kept for a lane change would stay too, one a case."""
        entity = VehicleEntity(
            VehicleEntityConfig(role_name="npc1", spawn_location=SpawnPointIndex(0))
        )
        entity._lane_change_target = (1, 2)
        entity._lane_change_map = object()  # type: ignore[assignment]
        entity.destroy()
        assert entity._lane_change_map is None
        assert entity._lane_change_target is None


class TestTrafficManagerClose:
    def test_the_manager_is_shut_down_once(self) -> None:
        """A fresh manager per run: shutting down resets its map cache."""
        client = _Client()
        backend = TrafficManagerBackend(client=client)
        backend.prepare(_context(client))
        backend.close()
        backend.close()
        assert client.tm.shut_downs == 1

    def test_a_failing_shutdown_does_not_fail_the_run(self) -> None:
        """The result is already decided by the time teardown runs."""

        class _Angry(_TrafficManager):
            def shut_down(self) -> None:
                raise RuntimeError("CARLA said no")

        client = _Client(_Angry())
        backend = TrafficManagerBackend(client=client)
        backend.prepare(_context(client))
        backend.close()

    def test_a_failing_step_still_restores_and_shuts_down(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The next case must not draw this one's overrides, nor reuse its
        manager (#2426)."""

        class _Broken:
            def forget_lane_change(self) -> None:
                raise ValueError("broken entity")

        client = _Client()
        backend = TrafficManagerBackend(client=client)
        backend.prepare(_context(client))
        backend._lane_changed = [_Broken()]  # type: ignore[list-item]
        restored: List[bool] = []
        backend._restore_parameters = lambda: restored.append(True)  # type: ignore[method-assign]

        with caplog.at_level(logging.WARNING):
            backend.close()

        assert restored == [True]
        assert client.tm.shut_downs == 1
        assert backend._lane_changed == []
        assert "forgetting a lane change failed" in caplog.text

    def test_it_reports_what_drove_the_run(self) -> None:
        client = _Client()
        backend = TrafficManagerBackend(TrafficManagerBackendConfig(port=8123))
        backend.prepare(_context(client, seed=11))
        assert backend.describe() == {
            "backend": "traffic_manager",
            "port": 8123,
            "random_seed": 11,
            "follow_visibility": False,
            "visibility_m": None,
        }


class TestTrafficManagerVisibility:
    """The TrafficManager models no sight: it logs the plan and does nothing."""

    @pytest.fixture(autouse=True)
    def _forget(self) -> Iterator[None]:
        from autoware_carla_scenario.visibility import forget_visibility

        forget_visibility()
        yield
        forget_visibility()

    def test_a_visibility_is_logged_once_and_nothing_is_done(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from autoware_carla_scenario.visibility import set_world_visibility

        actor = _Actor(1)
        world = _World([actor])
        world.id = 4  # type: ignore[attr-defined]
        client = _Client()
        backend = TrafficManagerBackend(client=client)
        backend.prepare(_context(client, world))
        backend.start(world)
        calls = (list(actor.autopilot), list(client.ports))

        set_world_visibility(4, 50.0)
        with caplog.at_level(logging.INFO):
            backend.tick(world, 0.05)
            backend.tick(world, 0.10)
        planned = [r for r in caplog.records if "drivers see 50 m" in r.getMessage()]
        assert len(planned) == 1
        # The default car's median of the weather rules' sight_speed in 50 m.
        assert "about 56 km/h" in planned[0].getMessage()
        # Nothing reached CARLA: no autopilot change, no TrafficManager call.
        assert (actor.autopilot, client.ports) == calls

        caplog.clear()
        set_world_visibility(4, 20.0)
        with caplog.at_level(logging.INFO):
            backend.tick(world, 0.15)
        assert any("drivers see 20 m" in r.getMessage() for r in caplog.records)
        backend.close()

    def _following(
        self, *actors: Any, speed_factor: Optional[float] = None
    ) -> Tuple[Any, Any, Any]:
        from autoware_carla_scenario.traffic.parameters import (
            Spread,
            VehicleParameters,
        )

        world = _World(list(actors))
        world.id = 4  # type: ignore[attr-defined]
        client = _Client()
        backend = TrafficManagerBackend(
            client=client,
            vehicles=VehicleParameters(
                follow_visibility=True,
                speed_factor=None if speed_factor is None else Spread(speed_factor),
            ),
        )
        backend.prepare(_context(client, world))
        backend.start(world)
        return backend, world, client.tm

    def test_with_follow_visibility_its_traffic_is_held_to_what_it_sees(
        self,
    ) -> None:
        from autoware_carla_scenario.visibility import (
            set_world_visibility,
        )
        from autoware_carla_scenario.traffic.traffic_manager import (
            SIGHT_UPDATE_S,
            TM_DEFAULT_SPEED_DIFFERENCE_PCT,
        )

        town = _Actor(1, speed_limit=40.0)
        highway = _Actor(2, speed_limit=120.0)
        backend, world, tm = self._following(town, highway)
        backend.tick(world, 0.05)
        assert tm.speed_differences == {}  # nothing set, nothing held

        set_world_visibility(4, 50.0)
        backend.tick(world, 0.10)
        limit = _kept_kmh(backend, 50.0, 2)
        # About 46-62 km/h, each driver's own (the weather rules' sight_speed
        # at its quantile): the town's 40 is under it, kept at the
        # TrafficManager's own percentage; the highway's 120 is held to it.
        assert 1 not in tm.speed_differences
        assert tm.speed_differences[2] == [pytest.approx(100 * (1 - limit / 120.0))]
        assert backend.describe()["follow_visibility"] is True

        # The limit changes along the road: worked out again each update.
        highway.speed_limit = 100.0
        backend.tick(world, 0.15)
        assert len(tm.speed_differences[2]) == 1  # not due yet
        backend.tick(world, 0.10 + SIGHT_UPDATE_S)
        assert tm.speed_differences[2][-1] == pytest.approx(100 * (1 - limit / 100.0))

        # The fog lifts: each held vehicle gets its own back.
        from autoware_carla_scenario.visibility import forget_visibility

        forget_visibility()
        backend.tick(world, 0.2 + SIGHT_UPDATE_S)
        assert tm.speed_differences[2][-1] == TM_DEFAULT_SPEED_DIFFERENCE_PCT
        assert tm.target_kmh(highway) == pytest.approx(100.0)
        assert 1 not in tm.speed_differences
        backend.close()

    def test_a_destroyed_vehicle_is_forgotten(self) -> None:
        from autoware_carla_scenario.visibility import set_world_visibility

        gone = _Actor(2, speed_limit=120.0)
        backend, world, tm = self._following(gone)
        set_world_visibility(4, 50.0)
        backend.tick(world, 0.05)
        assert 2 in backend._held
        gone.is_alive = False
        set_world_visibility(4, 40.0)
        backend.tick(world, 0.10)
        assert backend._autopiloted == {} and backend._held == {}
        backend.close()

    def test_a_vehicle_is_never_held_faster_than_its_own_speed_factor(
        self,
    ) -> None:
        from autoware_carla_scenario.visibility import set_world_visibility

        # 0.3 of the limit: 36 km/h on a 120 road, under what 300 m allows.
        highway = _Actor(2, speed_limit=120.0)
        backend, world, tm = self._following(highway, speed_factor=0.3)
        assert tm.speed_differences[2] == [pytest.approx(70.0)]
        set_world_visibility(4, 300.0)
        backend.tick(world, 0.05)
        assert tm.speed_differences[2] == [pytest.approx(70.0)]
        backend.close()

    def test_turning_follow_visibility_off_gives_the_traffic_its_speed_back(
        self,
    ) -> None:
        from autoware_carla_scenario.traffic.parameters import VehicleParameters
        from autoware_carla_scenario.traffic.traffic_manager import (
            TM_DEFAULT_SPEED_DIFFERENCE_PCT,
        )
        from autoware_carla_scenario.visibility import set_world_visibility

        highway = _Actor(2, speed_limit=120.0)
        backend, world, tm = self._following(highway)
        set_world_visibility(4, 30.0)
        backend.tick(world, 0.05)
        assert tm.speed_differences[2][-1] > TM_DEFAULT_SPEED_DIFFERENCE_PCT
        backend.override_vehicle_parameters(
            world, VehicleParameters(follow_visibility=False)
        )
        backend.tick(world, 0.10)
        assert tm.speed_differences[2][-1] == TM_DEFAULT_SPEED_DIFFERENCE_PCT
        assert tm.target_kmh(highway) == pytest.approx(120.0)
        backend.close()

    def test_an_entity_override_turns_it_on_for_its_vehicle_alone(self) -> None:
        """The run's ``follow_visibility`` unset, one entity's override of it
        holds that vehicle, and only it (#2547)."""
        from autoware_carla_scenario.traffic.parameters import VehicleParameters
        from autoware_carla_scenario.visibility import set_world_visibility

        followed, other = _Actor(2, speed_limit=120.0), _Actor(3, speed_limit=120.0)
        world = _World([followed, other])
        world.id = 4  # type: ignore[attr-defined]
        client = _Client()
        backend = TrafficManagerBackend(client=client)
        backend.prepare(_context(client, world))
        backend.start(world)
        entity: Any = SimpleNamespace(actor=followed, role_name="npc")
        backend.override_entity_parameters(
            world, VehicleParameters(follow_visibility=True), entity
        )
        set_world_visibility(4, 30.0)
        backend.tick(world, 0.05)
        limit = _kept_kmh(backend, 30.0, 2)
        assert client.tm.target_kmh(followed) == pytest.approx(limit)
        assert 3 not in backend._held
        assert 3 not in client.tm.speed_differences
        assert client.tm.target_kmh(other) == pytest.approx(120.0)
        backend.close()

    def test_an_entity_override_turns_it_off_for_its_vehicle_alone(self) -> None:
        """The run's ``follow_visibility: true``, one entity's override of it
        to ``False`` gives that vehicle its own speed back at once, and the
        others stay held (#2547)."""
        from autoware_carla_scenario.traffic.parameters import VehicleParameters
        from autoware_carla_scenario.traffic.traffic_manager import (
            TM_DEFAULT_SPEED_DIFFERENCE_PCT,
        )
        from autoware_carla_scenario.visibility import set_world_visibility

        freed, other = _Actor(2, speed_limit=120.0), _Actor(3, speed_limit=120.0)
        backend, world, tm = self._following(freed, other)
        set_world_visibility(4, 30.0)
        backend.tick(world, 0.05)
        assert 2 in backend._held and 3 in backend._held
        entity: Any = SimpleNamespace(actor=freed, role_name="npc")
        backend.override_entity_parameters(
            world, VehicleParameters(follow_visibility=False), entity
        )
        backend.tick(world, 0.10)  # not due for the others: at once all the same
        assert 2 not in backend._held
        assert tm.speed_differences[2][-1] == TM_DEFAULT_SPEED_DIFFERENCE_PCT
        assert tm.target_kmh(freed) == pytest.approx(120.0)
        assert tm.target_kmh(other) == pytest.approx(_kept_kmh(backend, 30.0, 3))
        # A later update leaves it its own.
        backend.tick(world, 5.0)
        assert 2 not in backend._held
        assert tm.target_kmh(freed) == pytest.approx(120.0)
        backend.close()

    def test_a_sight_speed_just_under_the_limit_holds(self) -> None:
        """About 53 km/h on an 80 road: held, and given the limit back."""
        from autoware_carla_scenario.visibility import (
            forget_visibility,
            set_world_visibility,
        )

        road = _Actor(2, speed_limit=80.0)
        backend, world, tm = self._following(road)
        assert tm.target_kmh(road) == pytest.approx(80.0)
        set_world_visibility(4, 50.0)
        backend.tick(world, 0.05)
        limit = _kept_kmh(backend, 50.0, 2)
        assert tm.target_kmh(road) == pytest.approx(limit)
        forget_visibility()
        backend.tick(world, 0.10)
        assert tm.speed_differences[2][-1] == 0.0
        assert tm.target_kmh(road) == pytest.approx(80.0)
        backend.close()

    def test_a_speed_factor_is_given_back_after_the_hold(self) -> None:
        from autoware_carla_scenario.visibility import (
            forget_visibility,
            set_world_visibility,
        )

        highway = _Actor(2, speed_limit=120.0)
        backend, world, tm = self._following(highway, speed_factor=0.9)
        assert tm.target_kmh(highway) == pytest.approx(108.0)
        set_world_visibility(4, 50.0)
        backend.tick(world, 0.05)
        limit = _kept_kmh(backend, 50.0, 2)
        assert tm.target_kmh(highway) == pytest.approx(limit)
        forget_visibility()
        backend.tick(world, 0.10)
        assert tm.speed_differences[2][-1] == pytest.approx(10.0)
        assert tm.target_kmh(highway) == pytest.approx(108.0)
        backend.close()

    @pytest.mark.parametrize("own_kmh", [40.0, 20.0, 0.0])
    def test_a_speed_of_its_own_is_held_under_and_given_back(
        self, own_kmh: float
    ) -> None:
        """A scenario's ``set_desired_speed`` survives the fog: a stop stays
        a stop, and the speed comes back when the fog lifts."""
        from autoware_carla_scenario.visibility import (
            forget_visibility,
            set_world_visibility,
        )

        car = _Actor(2, speed_limit=50.0)
        backend, world, tm = self._following(car)
        entity: Any = SimpleNamespace(actor=car, role_name="car")
        backend.set_desired_speed(entity, world, own_kmh)
        set_world_visibility(4, 20.0)  # about 29 km/h kept
        backend.tick(world, 0.05)
        limit = _kept_kmh(backend, 20.0, 2)
        assert tm.target_kmh(car) == pytest.approx(min(own_kmh, limit))
        assert 2 not in tm.speed_differences
        assert max(tm.desired_speeds[2]) == own_kmh  # never raised
        forget_visibility()
        backend.tick(world, 0.10)
        assert tm.target_kmh(car) == pytest.approx(own_kmh)
        assert 2 not in tm.speed_differences
        backend.close()

    def test_a_speed_set_while_held_is_held_too(self) -> None:
        from autoware_carla_scenario.visibility import (
            forget_visibility,
            set_world_visibility,
        )

        car = _Actor(2, speed_limit=50.0)
        backend, world, tm = self._following(car)
        entity: Any = SimpleNamespace(actor=car, role_name="car")
        backend.set_desired_speed(entity, world, 40.0)
        set_world_visibility(4, 20.0)
        backend.tick(world, 0.05)
        limit = _kept_kmh(backend, 20.0, 2)
        assert tm.target_kmh(car) == pytest.approx(limit)
        backend.set_desired_speed(entity, world, 0.0)  # a stop: it wins
        assert tm.target_kmh(car) == 0.0
        backend.tick(world, 0.10)
        assert tm.target_kmh(car) == 0.0
        backend.set_desired_speed(entity, world, 60.0)  # held under the sight
        assert tm.target_kmh(car) == pytest.approx(limit)
        forget_visibility()
        backend.tick(world, 0.15)
        assert tm.target_kmh(car) == pytest.approx(60.0)
        backend.close()

    def test_a_vehicle_resumed_in_the_fog_is_held_at_once(self) -> None:
        """A speed set while it was released is held as it is resumed, not
        at the next update."""
        from autoware_carla_scenario.visibility import (
            forget_visibility,
            set_world_visibility,
        )

        car = _Actor(2, speed_limit=50.0)
        backend, world, tm = self._following(car)
        entity: Any = SimpleNamespace(actor=car, role_name="car")
        set_world_visibility(4, 20.0)
        backend.tick(world, 0.05)
        limit = _kept_kmh(backend, 20.0, 2)
        assert tm.target_kmh(car) == pytest.approx(limit)
        backend.release(entity, world)
        backend.set_desired_speed(entity, world, 60.0)  # the scenario's to drive
        assert tm.target_kmh(car) == pytest.approx(60.0)
        backend.resume(entity, world)
        assert tm.target_kmh(car) == pytest.approx(limit)
        forget_visibility()
        backend.tick(world, 0.10)
        assert tm.target_kmh(car) == pytest.approx(60.0)
        backend.close()

    def test_a_speed_factor_drawn_while_held_is_held_at_once(self) -> None:
        """A new draw drops the speed it was given (in the TrafficManager as
        here): held from the draw, and given the draw back."""
        from autoware_carla_scenario.traffic.parameters import (
            Spread,
            VehicleParameters,
        )
        from autoware_carla_scenario.visibility import (
            forget_visibility,
            set_world_visibility,
        )

        car = _Actor(2, speed_limit=50.0)
        backend, world, tm = self._following(car)
        entity: Any = SimpleNamespace(actor=car, role_name="car")
        backend.set_desired_speed(entity, world, 40.0)
        set_world_visibility(4, 20.0)
        backend.tick(world, 0.05)
        limit = _kept_kmh(backend, 20.0, 2)
        backend.override_entity_parameters(
            world, VehicleParameters(speed_factor=Spread(0.9)), entity
        )
        assert tm.target_kmh(car) == pytest.approx(limit)
        forget_visibility()
        backend.tick(world, 0.10)
        assert tm.target_kmh(car) == pytest.approx(45.0)
        backend.close()

    def _drivers(
        self, first_id: int, gap: int, shuffle: int
    ) -> List[Tuple[float, List[float]]]:
        """Run four vehicles, spawned in one order, with ids from *first_id*
        *gap* apart (sensors, a spectator or an ego spawned between them),
        listed by the world in an order *shuffle* scrambles: what each, in
        spawn order, is held to by sight, and every speed difference it was
        given (its draws, its holds, its redraw)."""
        import random

        from autoware_carla_scenario.traffic.parameters import (
            Spread,
            VehicleParameters,
        )
        from autoware_carla_scenario.visibility import set_world_visibility

        spawned = [_Actor(first_id + i * gap, speed_limit=120.0) for i in range(4)]
        listed = list(spawned)
        random.Random(shuffle).shuffle(listed)
        backend, world, tm = self._following(*listed)
        backend.override_vehicle_parameters(
            world, VehicleParameters(speed_factor=Spread(0.8, 0.1))
        )
        set_world_visibility(4, 30.0)
        backend.tick(world, 0.05)
        out = [
            (backend._sight_limit_kmh(a.id), list(tm.speed_differences[a.id]))
            for a in spawned
        ]
        backend.close()
        return out

    def test_a_run_repeats_whatever_the_actor_ids_and_their_order(self) -> None:
        """The same vehicles, spawned in the same order, get the same sight
        speeds and draws on a fresh server and on one that has handed out
        thousands of ids, whatever order LibCarla lists them in (#2384)."""
        fresh = self._drivers(100, 1, shuffle=0)
        assert len({limit for limit, _ in fresh}) == 4  # each driver its own
        assert all(limit > 0.0 for limit, _ in fresh)
        assert self._drivers(5000, 7, shuffle=1) == fresh
        assert self._drivers(100, 3, shuffle=2) == fresh

    def test_a_vehicle_off_autopilot_has_no_sight_speed(self) -> None:
        from autoware_carla_scenario.visibility import set_world_visibility

        car = _Actor(2, speed_limit=120.0)
        backend, world, tm = self._following(car)
        set_world_visibility(4, 30.0)
        backend.tick(world, 0.05)
        assert backend._sight_limit_kmh(2) > 0.0
        assert backend._sight_limit_kmh(3) == -1.0  # never put on autopilot
        backend.close()
        assert backend._quantiles == {}

    def test_a_world_with_no_visibility_logs_nothing(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        world = _World()
        world.id = 4  # type: ignore[attr-defined]
        backend = TrafficManagerBackend(client=_Client())
        with caplog.at_level(logging.INFO):
            backend.tick(world, 0.05)
        assert not any("drivers see" in r.getMessage() for r in caplog.records)


class _Blueprint:
    def has_attribute(self, name: str) -> bool:
        return False


class _BackgroundActor:
    def __init__(self) -> None:
        self.id = 100
        self.destroyed = 0
        self.is_alive = True

    def set_target_velocity(self, velocity: Any) -> None:
        pass

    def get_location(self) -> Any:
        return SimpleNamespace(x=1.0, y=2.0, z=6.8)

    def destroy(self) -> None:
        self.destroyed += 1


class _BackgroundWorld:
    def __init__(self, blueprints: List[_Blueprint]) -> None:
        self.blueprints = blueprints
        self.spawned: List[_BackgroundActor] = []

    def get_blueprint_library(self) -> Any:
        return SimpleNamespace(filter=lambda pattern: list(self.blueprints))

    def try_spawn_actor(self, blueprint: Any, transform: Any) -> _BackgroundActor:
        self.spawned.append(_BackgroundActor())
        return self.spawned[-1]

    def get_map(self) -> Any:
        """A driving lane under every spot (#976 refuses one off the road)."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        return SimpleNamespace(
            get_waypoint=lambda location, **kwargs: SimpleNamespace(
                transform=carla.Transform(location, carla.Rotation())
            )
        )


def _road_transform() -> Any:
    import typesafe_carla.carla as carla  # noqa: PLC0415

    return carla.Transform(carla.Location(1.0, 2.0, 0.0), carla.Rotation())


class TestTrafficManagerBackground:
    """Background vehicles: spawned, listed by handle, removed once."""

    def test_no_blueprint_spawns_nothing(self) -> None:
        world: Any = _BackgroundWorld([])
        backend = TrafficManagerBackend()
        assert (
            backend.spawn_background(world, _road_transform(), speed_kmh=30.0) is None
        )
        assert world.spawned == []

    def test_a_vehicle_is_removed_once_and_an_unknown_handle_is_ignored(
        self,
    ) -> None:
        world: Any = _BackgroundWorld([_Blueprint()])
        backend = TrafficManagerBackend()
        handle = backend.spawn_background(world, _road_transform(), speed_kmh=30.0)
        assert handle is not None
        assert backend.background_vehicles(world) == {handle: (1.0, 2.0, 6.8)}
        backend.remove_background(world, "no-such-handle")
        backend.remove_background(world, handle)
        backend.remove_background(world, handle)
        assert world.spawned[0].destroyed == 1
        assert backend.background_vehicles(world) == {}

    def test_a_vehicle_destroyed_elsewhere_is_no_ghost_at_the_origin(self) -> None:
        """Another handle to a vehicle the TrafficManager or the server
        destroyed raises nothing and reads (0, 0, 0); only ``is_alive`` says
        it is gone.  It is forgotten, not counted at the origin (#2245)."""
        world: Any = _BackgroundWorld([_Blueprint()])
        backend = TrafficManagerBackend()
        handle = backend.spawn_background(world, _road_transform(), speed_kmh=30.0)
        assert handle is not None
        actor = world.spawned[0]
        backend._exact_kmh[actor.id] = 30.0
        backend._held[actor.id] = 20.0
        actor.is_alive = False
        actor.get_location = lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0)
        assert backend.background_vehicles(world) == {}
        assert backend._background == {}
        assert actor.id not in backend._exact_kmh
        assert actor.id not in backend._held
        assert backend.background_actors(world) == {}
        assert actor.destroyed == 0  # gone already: not destroyed again

    def test_a_vehicle_spawned_on_this_frame_is_no_ghost_either(self) -> None:
        """Until the world ticks a client reads a new actor as not alive and
        at the origin: a second source, a sink or an adversity on the same
        phase sees it where it was put, and does not forget it."""
        world: Any = _BackgroundWorld([_Blueprint()])
        world.frame = 7
        world.get_snapshot = lambda: SimpleNamespace(frame=world.frame)
        backend = TrafficManagerBackend()
        handle = backend.spawn_background(world, _road_transform(), speed_kmh=30.0)
        assert handle is not None
        actor = world.spawned[0]
        actor.is_alive = False
        actor.get_location = lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0)
        assert backend.background_vehicles(world) == {handle: (1.0, 2.0, 0.5)}
        assert backend.background_actors(world) == {handle: actor}
        # The world ticked: alive, it is read where it is ...
        world.frame = 8
        actor.is_alive = True
        actor.get_location = lambda: SimpleNamespace(x=3.0, y=4.0, z=0.0)
        assert backend.background_vehicles(world) == {handle: (3.0, 4.0, 0.0)}
        # ... and not alive after a tick, it is gone.
        actor.is_alive = False
        assert backend.background_vehicles(world) == {}
        assert backend._background == {}
        assert backend._unticked == {}

    def test_a_vehicle_that_raises_is_forgotten_as_well(self) -> None:
        world: Any = _BackgroundWorld([_Blueprint()])
        backend = TrafficManagerBackend()
        handle = backend.spawn_background(world, _road_transform(), speed_kmh=30.0)
        assert handle is not None
        actor = world.spawned[0]
        backend._exact_kmh[actor.id] = 30.0

        def raises() -> Any:
            raise RuntimeError("trying to operate on a destroyed actor")

        actor.get_location = raises
        assert backend.background_vehicles(world) == {}
        assert backend._background == {}
        assert actor.id not in backend._exact_kmh


class _CappedActor(_Actor):
    """A background vehicle the fake world spawns on a 50 km/h road."""

    def set_target_velocity(self, velocity: Any) -> None:
        pass

    def destroy(self) -> None:
        self.destroyed = True


class _SpawningWorld(_World):
    """A world background vehicles are spawned into, listed as its vehicles."""

    def __init__(self) -> None:
        super().__init__([])
        self.id = 4

    def get_blueprint_library(self) -> Any:
        return SimpleNamespace(filter=lambda pattern: [_Blueprint()])

    def try_spawn_actor(self, blueprint: Any, transform: Any) -> _CappedActor:
        actor = _CappedActor(100 + len(self._actors._actors), speed_limit=50.0)
        self._actors._actors.append(actor)
        return actor

    def get_map(self) -> Any:
        return _BackgroundWorld([]).get_map()


class TestTrafficManagerBackgroundCaps:
    """A background vehicle's cap is exactly its spawn speed on every
    backend (``TrafficBackend.spawn_background``), whatever ``speed_factor``
    is drawn after it, as SUMO's ``setMaxSpeed`` keeps it (#2547)."""

    @pytest.mark.parametrize("before_start", [True, False])
    def test_a_speed_factor_override_never_lifts_the_cap(
        self, before_start: bool
    ) -> None:
        from autoware_carla_scenario.traffic.parameters import VehicleParameters

        world = _SpawningWorld()
        client = _Client()
        backend = TrafficManagerBackend(client=client)
        backend.prepare(_context(client, world))
        if not before_start:
            backend.start(world)
        handle = backend.spawn_background(world, _road_transform(), speed_kmh=30.0)
        assert handle is not None
        actor = world.get_actors().filter("vehicle.*")[0]
        if before_start:
            # Given before its first draw: the one given last wins, but the
            # cap is no speed of the scenario's to give way.
            backend.override_vehicle_parameters(
                world, VehicleParameters(speed_factor=1.2)
            )
            backend.start(world)
        assert client.tm.target_kmh(actor) == pytest.approx(30.0)
        backend.override_vehicle_parameters(world, VehicleParameters(speed_factor=1.2))
        assert client.tm.target_kmh(actor) == pytest.approx(30.0)
        assert backend._exact_kmh[actor.id] == pytest.approx(30.0)
        assert actor.id not in backend._speed_differences
        backend.close()

    def test_a_scenario_vehicle_still_takes_the_new_draw(self) -> None:
        """Only the background cap stays: a scenario vehicle given a speed
        takes a later draw of its speed factor (the one given last wins)."""
        from autoware_carla_scenario.traffic.parameters import VehicleParameters

        car = _Actor(2, speed_limit=50.0)
        world = _World([car])
        client = _Client()
        backend = TrafficManagerBackend(client=client)
        backend.prepare(_context(client, world))
        backend.start(world)
        entity: Any = SimpleNamespace(actor=car, role_name="car")
        backend.set_desired_speed(entity, world, 30.0)
        backend.override_vehicle_parameters(world, VehicleParameters(speed_factor=1.2))
        assert client.tm.target_kmh(car) == pytest.approx(60.0)
        backend.close()

    def test_a_removed_vehicle_leaves_nothing_behind(self) -> None:
        world = _SpawningWorld()
        client = _Client()
        backend = TrafficManagerBackend(client=client)
        backend.prepare(_context(client, world))
        backend.start(world)
        handle = backend.spawn_background(world, _road_transform(), speed_kmh=30.0)
        assert handle is not None
        actor = world.get_actors().filter("vehicle.*")[0]
        backend.release_actor(world, actor)  # type: ignore[arg-type]
        backend._given[actor.id] = []
        backend._desired_mps[actor.id] = 1.0
        backend._crossing_locked.add(actor.id)
        backend.remove_background(world, handle)
        assert actor.id not in backend._capped
        assert actor.id not in backend._released
        assert actor.id not in backend._given
        assert actor.id not in backend._desired_mps
        assert actor.id not in backend._crossing_locked
        backend.close()


# ---------------------------------------------------------------------------
# What the TrafficManager may not destroy
# ---------------------------------------------------------------------------


class _Waypoint:
    """A lane *left* metres long, ending without a successor when *dead*."""

    road_id, section_id, lane_id = 1, 0, -1

    def __init__(self, left: float, dead: bool) -> None:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        self.left, self.dead = left, dead
        self.s = 1000.0 - left
        # Along x, the lane's end at x = 1000.
        self.transform = carla.Transform(carla.Location(self.s, 0.0, 0.0))

    def next(self, step: float) -> List["_Waypoint"]:
        if step <= self.left:
            return [_Waypoint(self.left - step, self.dead)]
        return [] if self.dead else [_Waypoint(1000.0, False)]

    def next_until_lane_end(self, step: float) -> List["_Waypoint"]:
        return [_Waypoint(0.0, self.dead)]


def _road(monkeypatch: pytest.MonkeyPatch, left: float, dead: bool) -> List[Any]:
    """Every vehicle stands *left* metres before its lane ends; returns the
    locations the road is looked up at."""
    import autoware_carla_scenario.traffic.traffic_manager as tm_module

    looked_up: List[Any] = []

    def get_waypoint(location: Any) -> _Waypoint:
        looked_up.append(location)
        return _Waypoint(left, dead)

    road = SimpleNamespace(get_waypoint=get_waypoint)
    monkeypatch.setattr(tm_module, "run_carla_map", lambda world: road)
    return looked_up


def _on_autopilot(*actors: _Actor) -> Tuple[TrafficManagerBackend, _Client]:
    client = _Client()
    backend = TrafficManagerBackend(
        TrafficManagerBackendConfig(port=8123), client=client
    )
    backend.start(_World(list(actors)))
    return backend, client


def _stand(backend: TrafficManagerBackend, until: float, since: float = 0.0) -> None:
    """Tick *backend* every half second of the run from *since* to *until*."""
    elapsed = since
    while elapsed <= until:
        backend.tick(_World(), elapsed)
        elapsed += 0.5


class TestTheTrafficManagerKeepsScenarioVehicles:
    """The TrafficManager destroys a vehicle standing 90 s or meeting a dead
    end; the scenario's own are kept from it, background vehicles are not."""

    def test_a_standing_vehicle_is_re_registered_before_it_is_destroyed(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from autoware_carla_scenario.traffic.traffic_manager import (
            _TM_BLOCKED_MARGIN_S,
            _TM_BLOCKED_TIME_THRESHOLD_S,
        )

        _road(monkeypatch, 1000.0, dead=False)
        ego = _Actor(1)
        ego.attributes = {"role_name": "Ego"}
        backend, _ = _on_autopilot(ego)
        refresh = _TM_BLOCKED_TIME_THRESHOLD_S - _TM_BLOCKED_MARGIN_S
        _stand(backend, refresh - 1.0)
        assert ego.autopilot == [(True, 8123)]
        with caplog.at_level(logging.INFO):
            _stand(backend, 2 * refresh + 1.0, since=refresh - 0.5)
        assert ego.autopilot == [(True, 8123)] + [(False, 8123), (True, 8123)] * 2
        kept = [
            r for r in caplog.records if "off autopilot and put back" in r.getMessage()
        ]
        assert len(kept) == 1  # Once a vehicle, not each time.
        assert kept[0].getMessage().startswith("Ego: stood 60 s")

    def test_a_moving_vehicle_is_left_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _road(monkeypatch, 1000.0, dead=False)
        npc = _Actor(2)
        npc.speed = 1.0
        backend, _ = _on_autopilot(npc)
        _stand(backend, 200.0)
        assert npc.autopilot == [(True, 8123)]

    def test_the_rest_of_its_path_is_given_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        _road(monkeypatch, 1000.0, dead=False)
        npc = _Actor(2)
        npc.location = carla.Location(11.0, 0.0, 0.0)
        backend, client = _on_autopilot(npc)
        path = [carla.Location(float(x), 0.0, 0.0) for x in (5, 10, 15, 500)]
        backend._remember_path(npc, path)  # type: ignore[arg-type]
        _stand(backend, 61.0)
        assert client.tm.paths == [(2, path[2:])]

    def test_a_background_vehicle_is_left_to_the_traffic_manager(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _road(monkeypatch, 3.0, dead=True)
        car = _Actor(3)
        backend = TrafficManagerBackend(
            TrafficManagerBackendConfig(port=8123), client=_Client()
        )
        backend._background = {"background1": car}  # type: ignore[dict-item]
        backend.start(_World([car]))
        _stand(backend, 200.0)
        assert car.autopilot == [(True, 8123)]
        assert car.controls == []

    def test_a_vehicle_before_a_dead_end_drives_on_to_it(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Taken off autopilot a TrafficManager horizon before its road ends,
        it drives the rest of its lane itself and stops on its end, as
        scenario_simulator_v2 drives one (#4531), rather than stopping there."""
        import autoware_carla_scenario.traffic.traffic_manager as tm_module

        made: List[Any] = []

        def approach(actor: Any, start: Any, points: List[Any], **kwargs: Any) -> Any:
            made.append((points, kwargs))
            return SimpleNamespace(length=20.0, done=False, step=lambda dt, at: None)

        monkeypatch.setattr(tm_module, "FinalApproach", approach)
        _road(monkeypatch, 20.0, dead=True)
        npc = _Actor(2)
        npc.attributes = {"role_name": "npc14"}
        backend, _ = _on_autopilot(npc)
        with caplog.at_level(logging.INFO):
            _stand(backend, 200.0)
        assert npc.autopilot == [(True, 8123), (False, 8123)]
        ((points, kwargs),) = made
        # Every step down its lane, and the lane's own end last.
        assert [p.x for p in points][-1] == 1000.0
        assert kwargs["stop"] is True
        assert backend._kept[2].held
        assert npc.controls == []
        held = [r for r in caplog.records if "its road ends" in r.getMessage()]
        assert len(held) == 1 and held[0].getMessage().startswith("npc14:")
        assert "drives the last" in held[0].getMessage()

    def test_a_vehicle_is_held_before_a_dead_end_with_no_way_to_it(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        import autoware_carla_scenario.traffic.traffic_manager as tm_module

        monkeypatch.setattr(tm_module, "_way_to_dead_end", lambda start, distance: [])
        _road(monkeypatch, 20.0, dead=True)
        npc = _Actor(2)
        npc.attributes = {"role_name": "npc14"}
        backend, _ = _on_autopilot(npc)
        with caplog.at_level(logging.INFO):
            _stand(backend, 200.0)
        assert npc.autopilot == [(True, 8123), (False, 8123)]
        # Braked on every tick it is held, not once.
        assert len(npc.controls) > 1
        assert {(c.throttle, c.brake, c.steer, c.reverse) for c in npc.controls} == {
            (0.0, 1.0, 0.0, False)
        }
        held = [r for r in caplog.records if "its road ends" in r.getMessage()]
        assert len(held) == 1 and held[0].getMessage().startswith("npc14:")

    def test_a_held_vehicle_keeps_braking_over_the_last_control_it_had(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Off autopilot, a vehicle keeps the last control it was given, and
        on the tick it is taken off that may be the TrafficManager's, sent
        after the brake: in reverse, wheel turned over (AXF-LEAD-1).  The next
        tick brakes it again, straight and in forward gear."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        import autoware_carla_scenario.traffic.traffic_manager as tm_module

        monkeypatch.setattr(tm_module, "_way_to_dead_end", lambda start, distance: [])
        _road(monkeypatch, 20.0, dead=True)
        npc = _Actor(2)
        backend, _ = _on_autopilot(npc)
        _stand(backend, 1.0)
        assert backend._kept[2].held
        npc.controls.append(
            carla.VehicleControl(throttle=0.5, steer=-0.8, brake=0.0, reverse=True)
        )
        backend.tick(_World(), 1.5)
        last = npc.controls[-1]
        assert (last.throttle, last.brake, last.steer, last.reverse) == (
            0.0,
            1.0,
            0.0,
            False,
        )

    def test_a_dead_end_beyond_the_horizon_is_no_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _road(monkeypatch, 200.0, dead=True)
        npc = _Actor(2)
        backend, _ = _on_autopilot(npc)
        _stand(backend, 1.0)
        assert npc.autopilot == [(True, 8123)]

    def test_a_held_vehicle_given_a_route_drives_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        import autoware_carla_scenario.traffic.traffic_manager as tm_module

        monkeypatch.setattr(
            tm_module,
            "FinalApproach",
            lambda *a, **k: SimpleNamespace(
                length=20.0, done=False, step=lambda dt, at: None
            ),
        )
        _road(monkeypatch, 20.0, dead=True)
        npc = _Actor(2)
        backend, _ = _on_autopilot(npc)
        _stand(backend, 1.0)
        # On its way to the end of its road.
        assert backend._kept[2].approach is not None
        backend._remember_path(npc, [carla.Location(300.0, 0.0, 0.0)])  # type: ignore[arg-type]
        backend._drive_on(npc)  # type: ignore[arg-type]
        _stand(backend, 3.0, since=1.5)
        # Back on autopilot, its drive to the end dropped, and not held again
        # while far from the route's end.
        assert backend._kept[2].approach is None
        assert npc.autopilot == [(True, 8123), (False, 8123), (True, 8123)]

    def test_a_released_vehicle_is_the_scenarios(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _road(monkeypatch, 20.0, dead=True)
        npc = _Actor(2)
        backend, _ = _on_autopilot(npc)
        backend.release(_stand_in(npc), _World())
        _stand(backend, 200.0)
        assert npc.autopilot == [(True, 8123), (False, 8123)]
        assert npc.controls == []

    def test_a_destroyed_vehicle_is_forgotten(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _road(monkeypatch, 1000.0, dead=False)
        npc = _Actor(2)
        backend, _ = _on_autopilot(npc)
        npc.is_alive = False
        _stand(backend, 1.0)
        assert backend._kept == {}

    def test_a_destroyed_vehicle_is_forgotten_between_its_checks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Held, or not due a check, it is forgotten all the same: read at the
        origin, its path would be followed from there (#2245)."""
        _road(monkeypatch, 1000.0, dead=False)
        npc = _Actor(2)
        backend, _ = _on_autopilot(npc)
        backend._kept[2].held = True
        npc.is_alive = False
        backend.tick(_World(), 0.0)
        assert backend._kept == {}

    def test_a_vehicle_standing_where_the_road_went_on_is_not_walked_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        looked_up = _road(monkeypatch, 1000.0, dead=False)
        backend, _ = _on_autopilot(_Actor(2))
        _stand(backend, 30.0)
        assert len(looked_up) == 1


# ---------------------------------------------------------------------------
# The no-traffic backend
# ---------------------------------------------------------------------------


class TestNullBackend:
    def test_nothing_is_autopiloted(self) -> None:
        """The point of it: only what something else drives moves."""
        actors = [_Actor(1), _Actor(2)]
        NullTrafficBackend().start(_World(actors))
        assert [a.autopilot for a in actors] == [[], []]

    def test_it_says_what_it_is_leaving_standing(self, caplog) -> None:
        """An ego with the default `ego.entity=autopilot` is driven by the
        traffic backend, so under this one it never moves.  Without this the run
        dies on its timeout with nothing in the log saying why.
        """
        with caplog.at_level(logging.WARNING):
            NullTrafficBackend().start(_World([_Actor(1), _Actor(2)]))
        assert "2 vehicle(s) are left standing" in caplog.text

    def test_a_vehicle_driven_elsewhere_is_not_counted(self, caplog) -> None:
        """An Autoware ego is not standing; something else drives it."""
        ego = _Actor(1)
        with caplog.at_level(logging.WARNING):
            NullTrafficBackend().start(_World([ego]), skip_actor_ids={ego.id})
        assert "left standing" not in caplog.text

    def test_it_takes_no_options(self) -> None:
        """A typo in an options block is a refusal, not a silently ignored key."""
        with pytest.raises(ValueError, match="takes no options"):
            build_backend("none", {"port": 8100})


# ---------------------------------------------------------------------------
# What an entity does with a backend
# ---------------------------------------------------------------------------


class _Recording(TrafficBackend):
    """A backend that only remembers what it was asked for."""

    name = "recording"

    def __init__(self) -> None:
        self.calls: List[Tuple[str, Any]] = []

    def change_lane(
        self,
        entity: Any,
        world: Any,
        direction: Any,
        start_after_m: float = 0.0,
        lane_change_length_m: float = 0.0,
    ) -> bool:
        self.calls.append(("change_lane", direction))
        return True

    def lane_change_finished(self, entity: Any, world: Any) -> bool:
        self.calls.append(("lane_change_finished", None))
        return True

    def turn_at_junction(
        self, entity: Any, world: Any, direction: Any, **kwargs: Any
    ) -> None:
        self.calls.append(("turn_at_junction", direction))

    def follow_route(self, entity: Any, world: Any, path: Any) -> None:
        self.calls.append(("follow_route", path))


class _Vehicle(BackendDriven):
    def __init__(self, role_name: str = "npc1") -> None:
        self.actor = _Actor(1)
        #: What `register_entity` files this vehicle under.
        self.role_name = role_name


class _EmptyIsFalsey(TrafficBackend):
    """A backend that reports how many vehicles it is running -- none, yet.

    Not a contrived case: a backend wrapping a traffic simulator has an obvious
    ``__len__``, and it is empty exactly when a run starts.
    """

    name = "falsey"

    def __len__(self) -> int:
        return 0


class TestAnExplicitBackendIsNeverReplaced:
    """Selection tests for ``None``, not for truthiness.

    A backend is a third party's object.  One that was explicitly chosen has to
    drive the run whatever it reports about itself, or its lifecycle is never
    invoked and the TrafficManager silently takes over.
    """

    def test_the_runner_keeps_it(self) -> None:
        from unittest.mock import MagicMock  # noqa: PLC0415

        from autoware_carla_scenario import ScenarioRunner  # noqa: PLC0415

        backend = _EmptyIsFalsey()
        assert ScenarioRunner(MagicMock(), traffic_backend=backend).traffic_backend is (
            backend
        )

    def test_an_entity_keeps_it(self) -> None:
        vehicle, backend = _Vehicle(), _EmptyIsFalsey()
        vehicle.set_traffic_backend(backend)
        vehicle.set_client(_Client(), tm_port=8123)
        assert vehicle._resolve_backend() is backend


class TestWhatAScenarioInjects:
    """`register_entity` hands over one thing, and it is the backend.

    `set_client` names a particular traffic model, which is the one thing on
    `BackendDriven` that does.  Nothing on the live path calls it any more, and
    these tests are what keeps that true: a run that selected a backend must not
    also be quietly handing its NPCs a TrafficManager's ingredients.
    """

    @staticmethod
    def _scenario():
        import typesafe_carla.carla as carla  # noqa: PLC0415

        from autoware_carla_scenario import BaseScenario, EgoConfig  # noqa: PLC0415
        from autoware_carla_scenario.entity import SpawnTransform  # noqa: PLC0415

        class _Scenario(BaseScenario):
            def setup(self) -> None: ...

            def is_done(self) -> bool:
                return True

        return _Scenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
                ),
                vehicle_type="vehicle.mini.cooper",
            )
        )

    def test_a_backend_is_what_an_npc_is_given(self) -> None:
        scenario, backend, npc = self._scenario(), _Recording(), _Vehicle()
        scenario.set_client(_Client())
        scenario.set_traffic_backend(backend)

        scenario.register_entity(npc)

        assert npc._resolve_backend() is backend
        # And no TrafficManager ingredients on the side.
        assert npc._tm_client is None
        assert npc._fallback_backend is None

    def test_a_scenario_with_no_backend_still_drives_its_npc(self) -> None:
        """The path a scenario driven outside a runner takes, unchanged."""
        scenario, npc = self._scenario(), _Vehicle()
        scenario.set_client(_Client(), tm_port=8123)

        scenario.register_entity(npc)

        backend = npc._resolve_backend()
        assert isinstance(backend, TrafficManagerBackend)
        assert backend.port == 8123


def test_an_entity_changing_lanes_again_is_listed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """close() resets each entity once, however many lanes it changed (#2713)."""
    import autoware_carla_scenario.traffic.traffic_manager as tm_module

    no_road = SimpleNamespace(get_waypoint=lambda *args, **kwargs: None)
    monkeypatch.setattr(tm_module, "run_carla_map", lambda world: no_road)
    backend = TrafficManagerBackend()
    entity: Any = SimpleNamespace()
    actor: Any = SimpleNamespace(get_location=lambda: None)

    for direction in (LaneChangeDirection.LEFT, LaneChangeDirection.RIGHT) * 2:
        backend._aim_lane_change(entity, actor, _World(), direction)

    assert backend._lane_changed == [entity]


class TestEntityDelegation:
    def test_every_intent_reaches_the_backend(self) -> None:
        vehicle, backend = _Vehicle(), _Recording()
        vehicle.set_traffic_backend(backend)
        world = _World()

        vehicle.change_lane(world, LaneChangeDirection.LEFT)
        vehicle.turn_at_junction(world, TurnDirection.RIGHT)
        vehicle.follow_route(world, [])
        assert vehicle.lane_change_finished(world) is True
        assert [name for name, _ in backend.calls] == [
            "change_lane",
            "turn_at_junction",
            "follow_route",
            "lane_change_finished",
        ]

    def test_an_injected_backend_wins_over_a_client(self) -> None:
        """A run that selected a traffic model means that model to drive.

        The client is only the fallback's ingredient, and it may arrive after
        the backend does -- ``ScenarioRunner`` injects both.
        """
        vehicle, backend = _Vehicle(), _Recording()
        vehicle.set_traffic_backend(backend)
        vehicle.set_client(_Client(), tm_port=8123)

        vehicle.change_lane(_World(), LaneChangeDirection.RIGHT)
        assert [name for name, _ in backend.calls] == ["change_lane"]

    def test_a_client_alone_still_means_the_traffic_manager(self) -> None:
        """The path an entity built outside a run takes, unchanged."""
        vehicle = _Vehicle()
        vehicle.set_client(_Client(), tm_port=8123)
        backend = vehicle._resolve_backend()
        assert isinstance(backend, TrafficManagerBackend)
        assert backend.port == 8123

    def test_the_backend_is_built_once_per_client_not_once_per_manoeuvre(
        self,
    ) -> None:
        """The client arrives exactly once, so the backend it stands for does too."""
        vehicle = _Vehicle()
        vehicle.set_client(_Client(), tm_port=8123)
        assert vehicle._resolve_backend() is vehicle._resolve_backend()

    def test_neither_is_not_a_crash(self) -> None:
        """An entity with no client still answers what needs no CARLA call.

        Whether a lane change has settled is arithmetic on the entity's own
        state, and that is what such an entity did before the seam existed.
        """
        vehicle = _Vehicle()
        vehicle.change_lane(_World(), LaneChangeDirection.LEFT)
        assert vehicle.lane_change_finished(_World()) is False


class _Branch:
    """A waypoint *s* metres along road *road*, leading to *ahead*; a lane
    ends where *ahead* is empty."""

    section_id, lane_id = 0, -1

    def __init__(self, road: int, s: float, ahead: Tuple[Any, ...] = ()) -> None:
        self.road_id, self.s, self.ahead = road, s, list(ahead)

    def next(self, step: float) -> List[Any]:
        return self.ahead


class TestTheDeadEndLookahead:
    """Every way on from a waypoint is walked as far as the lookahead."""

    @pytest.mark.parametrize("short_first", [True, False])
    def test_branches_meeting_again_are_walked_the_short_way(
        self, short_first: bool
    ) -> None:
        """Two branches meet again 10 m and 20 m on, and the lane ends 15 m
        past where they meet.  The lane end is inside a 30 m lookahead by
        the short way, whichever branch CARLA lists first (#4057)."""
        from autoware_carla_scenario.traffic.traffic_manager import (
            _DEAD_END_STEP_M,
            _dead_end_within,
        )

        assert _DEAD_END_STEP_M == 5.0
        end = _Branch(9, 15.0)
        meet = _Branch(9, 0.0, (_Branch(9, 5.0, (_Branch(9, 10.0, (end,)),)),))
        short = _Branch(1, 0.0, (meet,))
        long = _Branch(2, 0.0, (_Branch(2, 5.0, (_Branch(2, 10.0, (meet,)),)),))
        branches = (short, long) if short_first else (long, short)
        assert _dead_end_within(_Branch(0, 0.0, branches), 30.0)  # type: ignore[arg-type]
        # The lane end is 25 m on: a shorter lookahead stops before it.
        assert not _dead_end_within(_Branch(0, 0.0, branches), 25.0)  # type: ignore[arg-type]


class TestFollowingReach:
    """How far ahead the TrafficManager takes over to follow a slower vehicle
    (``TrafficBackend.following_reach_m``)."""

    def test_the_trafficmanager_answers_its_look_ahead_and_its_waypoints(
        self,
    ) -> None:
        """``2.5 + (0.36 v)**2`` m, and up to three 5 m waypoint spacings beyond."""
        reach = TrafficManagerBackend().following_reach_m(
            SimpleNamespace(actor=None),  # type: ignore[arg-type]
            10.0,
        )

        assert reach == pytest.approx(2.5 + 3.6**2 + 15.0)

    def test_standing_it_answers_its_least_look_ahead(self) -> None:
        reach = TrafficManagerBackend().following_reach_m(
            SimpleNamespace(actor=None),  # type: ignore[arg-type]
            0.0,
        )

        assert reach == pytest.approx(2.5 + 15.0)

    def test_the_base_answers_none(self) -> None:
        """A driver that keeps its own deceleration limits (SUMO's)."""
        assert (
            NullTrafficBackend().following_reach_m(
                SimpleNamespace(actor=None),  # type: ignore[arg-type]
                10.0,
            )
            is None
        )


# ---------------------------------------------------------------------------
# The vehicles' lights (#4462)
# ---------------------------------------------------------------------------


_POSITION = 0x1
_LOW = 0x1 << 1
_BRAKE = 0x1 << 3
_RIGHT = 0x1 << 4
_LEFT = 0x1 << 5


class _LightingTrafficManager(_TrafficManager):
    """A TrafficManager that records each ``update_vehicle_lights``."""

    def __init__(self) -> None:
        super().__init__()
        #: (actor id, on) of every call, in order.
        self.lights: List[Tuple[int, bool]] = []

    def update_vehicle_lights(self, actor: Any, do_update: bool) -> None:
        self.lights.append((actor.id, do_update))


class _LitActor(_Actor):
    """A vehicle with a role name and a light state, as a lighting action
    finds and switches it."""

    def __init__(self, actor_id: int, role_name: str) -> None:
        super().__init__(actor_id)
        self.attributes = {"role_name": role_name}
        self.type_id = "vehicle.tesla.model3"
        self.light_state = 0

    def get_light_state(self) -> int:
        return self.light_state

    def set_light_state(self, state: int) -> None:
        self.light_state = int(state)


class _DrivenStandIn(BackendDriven):
    """A vehicle entity the backend drives: its actor, nothing else."""

    def __init__(self, actor: Any) -> None:
        self.actor = actor


def _lit_backend() -> Tuple[TrafficManagerBackend, _LightingTrafficManager]:
    tm = _LightingTrafficManager()
    client: Any = _Client(tm)
    return TrafficManagerBackend(client=client), tm


def _lit_world(*actors: _Actor) -> Any:
    """A world holding *actors*, as the backend reads it."""
    return _World(list(actors))


class TestTrafficManagerLights:
    """The TrafficManager lights the vehicles it drives, at night, in fog and
    in heavy rain, unless the scenario switches their lights itself."""

    def test_every_vehicle_handed_over_is_lit_by_it(self) -> None:
        backend, tm = _lit_backend()
        backend.start(_lit_world(_Actor(1), _Actor(2)))
        assert tm.lights == [(1, True), (2, True)]

    def test_a_vehicle_driven_elsewhere_is_not(self) -> None:
        backend, tm = _lit_backend()
        backend.start(_lit_world(_Actor(1), _Actor(2)), skip_actor_ids={1})
        assert tm.lights == [(2, True)]

    def test_released_it_is_left_as_it_is_and_resumed_lit_again(self) -> None:
        npc = _LitActor(2, "npc1")
        backend, tm = _lit_backend()
        backend.start(_lit_world(npc))
        backend.release(_stand_in(npc), _lit_world())
        assert tm.lights == [(2, True), (2, False)]
        assert backend._lit == set()
        backend.resume(_stand_in(npc), _lit_world())
        assert tm.lights == [(2, True), (2, False), (2, True)]
        assert backend._lit == {2}

    def test_released_before_start_it_is_never_lit(self) -> None:
        npc = _Actor(2)
        backend, tm = _lit_backend()
        backend.release(_stand_in(npc), _lit_world())
        backend.start(_lit_world(npc))
        assert tm.lights == []

    def test_lights_the_scenario_takes_are_never_lit_by_it_again(self) -> None:
        npc = _LitActor(2, "npc1")
        backend, tm = _lit_backend()
        backend.start(_lit_world(npc))
        backend.take_lights(_stand_in(npc))
        assert tm.lights == [(2, True), (2, False)]
        backend.release(_stand_in(npc), _lit_world())
        backend.resume(_stand_in(npc), _lit_world())
        # Taking them twice says nothing more.
        backend.take_lights(_stand_in(npc))
        assert tm.lights == [(2, True), (2, False)]
        assert npc.autopilot[-1] == (True, backend.port)

    def test_lights_taken_before_start_are_never_lit(self) -> None:
        npc = _Actor(2)
        backend, tm = _lit_backend()
        backend.take_lights(_stand_in(npc))
        backend.start(_lit_world(npc))
        assert tm.lights == []
        assert npc.autopilot == [(True, backend.port)]

    def test_a_new_run_forgets_the_lights_taken(self) -> None:
        npc = _LitActor(2, "npc1")
        backend, tm = _lit_backend()
        backend.start(_lit_world(npc))
        backend.take_lights(_stand_in(npc))
        backend.close()
        assert backend._lit == set()
        assert backend._own_lights == []
        backend.start(_lit_world(npc))
        assert tm.lights[-1] == (2, True)

    def test_a_manager_that_cannot_light_is_asked_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A stand-in with no ``update_vehicle_lights``: driven all the same."""
        actors = [_Actor(1), _Actor(2)]
        client: Any = _Client()
        backend = TrafficManagerBackend(client=client)
        with caplog.at_level(logging.DEBUG):
            backend.start(_lit_world(*actors))
        assert [a.autopilot for a in actors] == [[(True, backend.port)]] * 2
        said = [r for r in caplog.records if "update_vehicle_lights" in r.message]
        assert len(said) == 1
        assert said[0].levelno == logging.DEBUG
        assert backend._lit == set()

    def test_the_ego_is_never_lit_by_it(self) -> None:
        """Its lights are the scenario's or its driver's: its indicators are
        measured (``turn_indicator_changes``) and read (NADE)."""
        ego, npc = _Actor(1), _Actor(2)
        ego.attributes = {"role_name": "hero"}
        backend, tm = _lit_backend()
        backend.start(_lit_world(ego, npc))
        assert ego.autopilot == [(True, backend.port)]
        assert tm.lights == [(2, True)]

    def test_released_its_brake_lights_and_indicators_go_out(self) -> None:
        """Left on by the TrafficManager, nothing would switch them off; its
        headlights stay on."""
        npc = _LitActor(2, "npc1")
        backend, tm = _lit_backend()
        backend.start(_lit_world(npc))
        npc.light_state = _POSITION | _LOW | _BRAKE | _LEFT
        backend.release(_stand_in(npc), _lit_world())
        assert npc.light_state == _POSITION | _LOW

    def test_held_off_autopilot_its_brake_lights_and_indicators_go_out(
        self,
    ) -> None:
        npc: Any = _LitActor(2, "npc1")
        backend, tm = _lit_backend()
        backend.start(_lit_world(npc))
        npc.light_state = _LOW | _BRAKE | _RIGHT
        backend._clear_held_lights(npc)
        assert npc.light_state == _LOW
        # One it does not light is left as it is.
        other: Any = _LitActor(3, "npc2")
        other.light_state = _BRAKE | _RIGHT
        backend._clear_held_lights(other)
        assert other.light_state == _BRAKE | _RIGHT

    def test_taken_its_brake_lights_go_out_but_what_the_scenario_sets(
        self,
    ) -> None:
        npc = _LitActor(2, "npc1")
        backend, tm = _lit_backend()
        backend.start(_lit_world(npc))
        npc.light_state = _LOW | _BRAKE | _LEFT
        backend.take_lights(_stand_in(npc), _LEFT | _RIGHT)
        assert npc.light_state == _LOW | _LEFT

    def test_lights_taken_hold_for_the_entity_respawned(self) -> None:
        """Taken from the entity, not its actor: respawned under a new id,
        it is still the scenario's to light."""
        entity = _stand_in(_Actor(2))
        backend, tm = _lit_backend()
        backend.take_lights(entity)
        entity.actor = _Actor(7)
        backend.start(_lit_world(entity.actor))
        assert tm.lights == []

    def test_the_sumo_backend_hands_them_to_its_trafficmanager(self) -> None:
        """Its scenario vehicles are the TrafficManager's to drive, and to
        light, unless SUMO drives them."""
        from unittest.mock import MagicMock

        from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
        from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig

        entity = _stand_in(_Actor(2))
        backend = SumoTrafficBackend()
        inner = MagicMock()
        backend._tm = inner
        backend.take_lights(entity, _LEFT)
        inner.take_lights.assert_called_once_with(entity, _LEFT)
        sumo = SumoTrafficBackend(SumoBackendConfig(scenario_vehicles="sumo"))
        quiet = MagicMock()
        sumo._tm = quiet
        sumo.take_lights(entity)
        quiet.take_lights.assert_not_called()

    def test_the_base_backend_takes_them_quietly(self) -> None:
        assert NullTrafficBackend().take_lights(_stand_in(_Actor(2))) is None  # type: ignore[func-returns-value]

    def test_the_bits_are_carla_s(self) -> None:
        import typesafe_carla.carla as carla

        assert (_POSITION, _LOW, _BRAKE, _RIGHT, _LEFT) == (
            int(carla.VehicleLightState.Position),
            int(carla.VehicleLightState.LowBeam),
            int(carla.VehicleLightState.Brake),
            int(carla.VehicleLightState.RightBlinker),
            int(carla.VehicleLightState.LeftBlinker),
        )


class TestLightingActionsTakeTheLights:
    """A lighting action keeps what it set: the TrafficManager stops lighting
    the vehicle, but for its siren lights, which it never switches."""

    @pytest.fixture
    def driven(self) -> Iterator[Tuple[_LitActor, _LightingTrafficManager, Any]]:
        from autoware_carla_scenario.actions.base import reset_control_slots
        from autoware_carla_scenario.entity.registry import (
            register_vehicle_entity,
            unregister_entity,
        )

        reset_control_slots()
        actor = _LitActor(2, "npc1")
        backend, tm = _lit_backend()
        entity = _DrivenStandIn(actor)
        entity.set_traffic_backend(backend)
        register_vehicle_entity("npc1", entity)
        backend.start(_lit_world(actor))
        # The world a lighting action looks its vehicle up in.
        world = SimpleNamespace(get_actors=lambda: [actor])
        try:
            yield actor, tm, world
        finally:
            unregister_entity("npc1")
            reset_control_slots()

    def test_the_headlights_switched_are_the_scenario_s(self, driven: Any) -> None:
        from autoware_carla_scenario import VehicleLightsAction

        actor, tm, world = driven
        VehicleLightsAction("npc1", low_beam="off").tick(world, 0.0)
        assert tm.lights == [(2, True), (2, False)]

    def test_so_are_the_indicators(self, driven: Any) -> None:
        from autoware_carla_scenario import TurnIndicatorAction, TurnIndicatorState

        actor, tm, world = driven
        TurnIndicatorAction("npc1", TurnIndicatorState.LEFT).tick(world, 0.0)
        assert tm.lights == [(2, True), (2, False)]

    def test_the_indicator_set_is_kept_and_the_brake_lights_go_out(
        self, driven: Any
    ) -> None:
        """The lights are taken before the action sets its own."""
        from autoware_carla_scenario import TurnIndicatorAction, TurnIndicatorState

        actor, tm, world = driven
        actor.light_state = _LOW | _BRAKE | _RIGHT
        TurnIndicatorAction("npc1", TurnIndicatorState.LEFT).tick(world, 0.0)
        assert actor.light_state == _LOW | _LEFT

    def test_lights_left_unchanged_take_nothing(self, driven: Any) -> None:
        from autoware_carla_scenario import VehicleLightsAction

        actor, tm, world = driven
        VehicleLightsAction("npc1").tick(world, 0.0)
        assert tm.lights == [(2, True)]

    def test_the_siren_lights_take_nothing(self, driven: Any) -> None:
        """The TrafficManager never switches them (``Special1``)."""
        from autoware_carla_scenario import EmergencyAction

        actor, tm, world = driven
        EmergencyAction("npc1").tick(world, 0.0)
        assert tm.lights == [(2, True)]


def test_a_lighting_action_on_an_entity_no_backend_drives_still_lights() -> None:
    """Any object may be registered as an entity: one with no backend has no
    lights to take, and is lit all the same."""
    from autoware_carla_scenario import VehicleLightsAction
    from autoware_carla_scenario.actions.base import reset_control_slots
    from autoware_carla_scenario.entity.registry import (
        register_entity,
        unregister_entity,
    )

    reset_control_slots()
    actor = _LitActor(2, "npc1")
    register_entity("npc1", SimpleNamespace(actor=actor))
    world: Any = SimpleNamespace(get_actors=lambda: [actor])
    try:
        VehicleLightsAction("npc1", low_beam="on").tick(world, 0.0)
    finally:
        unregister_entity("npc1")
        reset_control_slots()
    assert actor.light_state == _LOW
