"""Hidden entities are declared, not spawned, until a Spawn action brings
them in where it places them (#2014).

A hidden entity (``spawn.hidden``) used to be spawned at setup and parked
under the map -- 500 m under its spawn, or under the ego's, stacked deeper
than any other it would overlap -- and brought up by its Spawn card.  A
simulator that kept every actor on its ground (mini-carla then; 0.15 keeps an
actor put under the map there) lifted the parked actors onto the road, in the
ego's way.  Now such an entity is in the
scenario from the start -- registered, so a card or a condition can name it --
but has no place and no actor in CARLA (``pending``) until its Spawn card
spawns it: on its own place, or with none at its declared (snapped) spawn,
through the clearance check, cleared for the box read before the clock
started -- or, with no spawn of its own, is rejected by the validator and
refused at run time.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from typing import Any, Optional
from unittest import mock

import pytest

import typesafe_carla.carla as carla

from autoware_carla_scenario import declarative
from autoware_carla_scenario.actions import _trajectory_run
from autoware_carla_scenario.actions import spawn as spawn_module
from autoware_carla_scenario.actions._trajectory_run import HIDDEN_DEPTH_M
from autoware_carla_scenario.actions.spawn import SpawnAction
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    Assertions,
    ConditionNode,
    Entity,
    ScenarioDocument,
    SpawnSpec,
    SValue,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.conditions.spawn_refused import SpawnRefusedCondition
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose, Lanelet2Pose
from autoware_carla_scenario.entity import fit, pedestrian_entity, vehicle_entity
from autoware_carla_scenario.entity.pedestrian_entity import (
    ANY_WALKER,
    PedestrianEntity,
    PedestrianEntityConfig,
)
from autoware_carla_scenario.entity.vehicle_entity import (
    SpawnTransform,
    VehicleEntity,
    VehicleEntityConfig,
)
from autoware_carla_scenario.trajectory.model import RelativeLanePose

from .test_entity_field_parity import _fake_world


def _document(
    *npcs: Entity, spawns: tuple[ActionNode, ...] = (), route: Any = None
) -> ScenarioDocument:
    raw: dict[str, Any] = {}
    if route is not None:
        raw["route"] = route
    return ScenarioDocument(
        id="s",
        entities=[Entity(id="ego", kind="ego", spawn=SpawnSpec(lanelet_id=1)), *npcs],
        actions=list(spawns),
        assertions=Assertions.model_validate(
            {
                "pass": [
                    ConditionNode(type="elapsed_time", params={"duration_seconds": 5.0})
                ]
            }
        ),
        **raw,
    )


def _hidden(
    entity_id: str, lanelet_id: int = 2, heading: float = 0.0, **fields: Any
) -> Entity:
    return Entity(
        id=entity_id,
        spawn=SpawnSpec(
            lanelet_id=lanelet_id, s=SValue(value=5.0), heading=heading, hidden=True
        ),
        **fields,
    )


def _spawn_card(actor: str, **params: Any) -> ActionNode:
    return ActionNode(id=f"{actor}_enters", type="spawn", actor=actor, params=params)


@pytest.fixture
def maps() -> Iterator[None]:
    """Every map conversion and snap, made visible (``_fake_world``)."""
    with (
        mock.patch(
            "autoware_carla_scenario.coordinate.transform.to_carla_world",
            side_effect=_fake_world,
        ),
        mock.patch(
            "autoware_carla_scenario.coordinate.transform.to_opendrive",
            side_effect=repr,
        ),
        mock.patch.object(
            declarative,
            "snap_to_carla_road",
            side_effect=lambda pose, world, **_: _fake_world(pose),
        ),
        mock.patch.object(
            declarative, "_vehicle_type", return_value="vehicle.mini.cooper"
        ),
    ):
        yield


def _scenario(
    document: ScenarioDocument, *, unplaced: tuple[str, ...] = ()
) -> declarative.DeclarativeScenario:
    """A DeclarativeScenario of *document* that reaches no CARLA; the
    entities *unplaced* on lanelet 0, as a sweep or a logical scenario's
    route leaves them (a fixed one on lanelet 0 does not compile)."""
    scenario = object.__new__(declarative.DeclarativeScenario)
    scenario._document = document
    scenario._compiled = compile_document(document)
    for entity in scenario._compiled.npcs:
        if entity.id in unplaced:
            entity.spawn.lanelet_id = 0
    scenario._ground_projection = None  # type: ignore[assignment]
    scenario._spawn_pose = Lanelet2Pose(1, 0.0)
    scenario._declared = {}
    scenario.ego_config = mock.Mock(  # type: ignore[assignment]
        spawn_retry_max_count=0, spawn_retry_t_step=0.0, spawn_retry_z_step=0.0
    )
    return scenario


def _built(scenario: declarative.DeclarativeScenario) -> dict[str, Any]:
    """The entity built for every NPC of *scenario*, by id (``maps`` on)."""
    built: dict[str, Any] = {}
    for entity in scenario._compiled.npcs:
        if entity.kind == "pedestrian":
            built[entity.id] = scenario._build_pedestrian(entity, object())
        else:
            built[entity.id] = scenario._build_npc(entity, object())
    return built


# ---------------------------------------------------------------------------
# Declared at setup, not spawned
# ---------------------------------------------------------------------------


class _Blueprint:
    def __init__(self, blueprint_id: str) -> None:
        self.id = blueprint_id

    def has_attribute(self, key: str) -> bool:
        return key == "role_name"

    def set_attribute(self, key: str, value: str) -> None:
        pass


class _Library:
    def __init__(self, known: tuple[str, ...]) -> None:
        self.known = known

    def filter(self, pattern: str) -> list[_Blueprint]:
        return [_Blueprint(name) for name in self.known]

    def find(self, blueprint_id: str) -> _Blueprint:
        if blueprint_id not in self.known:
            raise IndexError(blueprint_id)
        return _Blueprint(blueprint_id)


class _Settings:
    synchronous_mode = True


class _CarlaWorld:
    """Spawns whatever it is asked to, a box per blueprint, and counts its
    ticks."""

    id = 2014

    def __init__(self, known: tuple[str, ...] = ("vehicle.mini.cooper",)) -> None:
        self.known = known
        self.spawned: list[tuple[str, Any]] = []
        self.ticks = 0

    def get_blueprint_library(self) -> _Library:
        return _Library(self.known)

    def get_settings(self) -> _Settings:
        return _Settings()

    def tick(self) -> int:
        self.ticks += 1
        return self.ticks

    def try_spawn_actor(self, blueprint: Any, transform: Any) -> Optional[Any]:
        self.spawned.append((blueprint.id, transform))
        actor = mock.Mock(id=len(self.spawned))
        actor.bounding_box.extent = carla.Vector3D(2.25, 0.9, 0.75)
        actor.bounding_box.location = carla.Location(0.0, 0.0, 0.75)
        actor.destroy.return_value = True
        return actor


class TestDeclaredNotSpawned:
    def _set_up(
        self, scenario: declarative.DeclarativeScenario, world: _CarlaWorld
    ) -> dict[str, Any]:
        registered: dict[str, Any] = {}

        def register(entity: Any) -> None:
            registered[entity.role_name] = entity

        scenario.register_entity = register  # type: ignore[method-assign]
        scenario.register_pedestrian = register  # type: ignore[method-assign]
        client = mock.Mock()
        client.get_world.return_value = world
        scenario._client = client
        sizes = {"vehicle.mini.cooper": (4.5, 1.8)}
        with mock.patch.object(
            fit,
            "blueprint_sizes",
            side_effect=lambda w, names: {n: sizes[n] for n in names if n in sizes},
        ) as measured:
            scenario._spawn_npcs()
        registered["__measured__"] = measured
        return registered

    def test_a_hidden_one_is_registered_with_no_actor(self, maps: None) -> None:
        scenario = _scenario(
            _document(
                _hidden("a"),
                _hidden("b"),  # declared at the same spawn: nothing collides
                Entity(id="v", spawn=SpawnSpec(lanelet_id=2, s=SValue(value=9.0))),
            )
        )
        world = _CarlaWorld()
        with mock.patch.object(vehicle_entity, "_warmup_done", False):
            registered = self._set_up(scenario, world)
        a, b, v = (registered[scenario._compiled.role_of(e)] for e in "abv")
        assert a.pending and a.actor is None
        assert b.pending and b.actor is None
        assert not v.pending and v.actor is not None
        # Only the visible one reached CARLA, where it was declared.
        assert [name for name, _ in world.spawned] == ["vehicle.mini.cooper"]
        assert world.spawned[0][1].location.z >= 0.0
        # Their boxes, read at setup for the places they are brought in at.
        registered["__measured__"].assert_called_once_with(
            world, ["vehicle.mini.cooper", "vehicle.mini.cooper"]
        )
        assert a.deferred_size == (4.5, 1.8)

    def test_a_parked_one_is_declared_at_no_place(self, maps: None) -> None:
        # A logical scenario's: no lanelet of its own, so no spawn declared.
        scenario = _scenario(_document(_hidden("p")), unplaced=("p",))
        world = _CarlaWorld()
        registered = self._set_up(scenario, world)
        assert registered[scenario._compiled.role_of("p")].pending
        assert world.spawned == []
        assert scenario._declared[scenario._compiled.role_of("p")] is None


class TestPendingEntity:
    def _vehicle(self) -> VehicleEntity:
        return VehicleEntity(
            VehicleEntityConfig(
                role_name="npc1",
                spawn_location=SpawnTransform(carla.Transform()),
                vehicle_type="vehicle.mini.cooper",
                spawn_retry_max_count=5,
            )
        )

    def test_it_spawns_after_the_warm_up_where_it_is_told(self) -> None:
        entity = self._vehicle()
        world = _CarlaWorld()
        assert entity.defer(world) == "vehicle.mini.cooper"  # type: ignore[arg-type]
        assert entity.pending
        at = carla.Transform(carla.Location(x=10.0, y=20.0, z=1.0))
        with (
            mock.patch.object(vehicle_entity, "_warmup_done", True),
            mock.patch.object(vehicle_entity, "spawn_vehicle_actor") as spawn,
        ):
            spawn.return_value = mock.Mock(id=7)
            actor = entity.spawn_deferred(world, at)  # type: ignore[arg-type]
            # A plain spawn after the warm-up is still refused.
            with pytest.raises(RuntimeError, match="warm-up"):
                entity.spawn(world)  # type: ignore[arg-type]
        assert actor is not None and actor.id == 7
        assert not entity.pending
        _, kwargs = spawn.call_args
        location = spawn.call_args.args[3]
        assert location.value is at
        assert kwargs["spawn_retry_max_count"] == 0

    def test_a_refused_place_leaves_it_pending(self) -> None:
        entity = self._vehicle()
        entity.defer(_CarlaWorld())  # type: ignore[arg-type]
        with (
            mock.patch.object(vehicle_entity, "_warmup_done", True),
            mock.patch.object(
                vehicle_entity, "spawn_vehicle_actor", side_effect=RuntimeError("no")
            ),
        ):
            assert entity.spawn_deferred(object(), carla.Transform()) is None  # type: ignore[arg-type]
        assert entity.pending

    def test_a_pedestrian_spawns_where_it_is_told(self) -> None:
        walker = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="ped1",
                spawn_location=SpawnTransform(carla.Transform()),
                walker_type="walker.pedestrian.0001",
            )
        )
        world = _CarlaWorld(("walker.pedestrian.0001",))
        assert walker.defer(world) == "walker.pedestrian.0001"  # type: ignore[arg-type]
        assert walker.pending
        at = carla.Transform(carla.Location(x=3.0, y=4.0, z=0.5))
        assert walker.spawn_deferred(world, at) is not None  # type: ignore[arg-type]
        assert not walker.pending
        spot = world.spawned[0][1].location
        assert (spot.x, spot.y) == (3.0, 4.0) and spot.z >= 0.5

    # A hidden entity whose blueprint the server lacks is refused when it is
    # declared, with the visible spawn's message, not when its Spawn card
    # fires mid-run (#4297).

    def test_a_vehicle_of_a_blueprint_the_server_lacks_is_refused(self) -> None:
        entity = VehicleEntity(
            VehicleEntityConfig(
                role_name="npc1",
                spawn_location=SpawnTransform(carla.Transform()),
                vehicle_type="vehicle.mini.coper",
            )
        )
        world = _CarlaWorld()
        message = "Vehicle blueprint 'vehicle.mini.coper' is not available"
        with pytest.raises(ValueError, match=message):
            entity.defer(world)  # type: ignore[arg-type]
        assert not entity.pending
        assert entity.vehicle_type == "vehicle.mini.coper"
        # The message a visible one is refused with.
        with (
            mock.patch.object(vehicle_entity, "_warmup_done", False),
            pytest.raises(ValueError, match=message),
        ):
            entity.spawn(world)  # type: ignore[arg-type]
        assert world.spawned == []

    def test_a_pedestrian_of_a_blueprint_the_server_lacks_is_refused(self) -> None:
        walker = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="ped1",
                spawn_location=SpawnTransform(carla.Transform()),
                walker_type="walker.pedestrian.0099",
            )
        )
        world = _CarlaWorld(("walker.pedestrian.0001",))
        message = "pedestrian blueprint 'walker.pedestrian.0099' is not available"
        with pytest.raises(ValueError, match=message):
            walker.defer(world)  # type: ignore[arg-type]
        assert not walker.pending
        with pytest.raises(ValueError, match=message):
            walker.spawn(world)  # type: ignore[arg-type]
        assert world.spawned == []

    def test_one_of_a_blueprint_the_server_has_still_spawns(self) -> None:
        entity = self._vehicle()
        world = _CarlaWorld()
        assert entity.defer(world) == "vehicle.mini.cooper"  # type: ignore[arg-type]
        assert entity.pending and world.spawned == []
        with mock.patch.object(vehicle_entity, "_warmup_done", True):
            actor = entity.spawn_deferred(world, carla.Transform())  # type: ignore[arg-type]
        assert actor is not None and not entity.pending
        assert [name for name, _ in world.spawned] == ["vehicle.mini.cooper"]

    def test_one_of_no_named_blueprint_takes_the_servers(self) -> None:
        bicycle = vehicle_entity.BicycleEntity(
            vehicle_entity.BicycleEntityConfig(
                role_name="bike1",
                spawn_location=SpawnTransform(carla.Transform()),
            )
        )
        world = _CarlaWorld(("vehicle.mini.cooper", "vehicle.bh.crossbike"))
        with mock.patch.object(
            vehicle_entity,
            "bicycle_blueprints",
            return_value=["vehicle.bh.crossbike"],
        ):
            assert bicycle.defer(world) == "vehicle.bh.crossbike"  # type: ignore[arg-type]
        assert bicycle.pending
        walker = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="ped1",
                spawn_location=SpawnTransform(carla.Transform()),
                walker_type=ANY_WALKER,
            )
        )
        walkers = _CarlaWorld(("walker.pedestrian.0001",))
        with mock.patch.object(
            pedestrian_entity,
            "walker_blueprints",
            return_value=["walker.pedestrian.0001"],
        ):
            assert walker.defer(walkers) == "walker.pedestrian.0001"  # type: ignore[arg-type]
        assert walker.pending
        with mock.patch.object(vehicle_entity, "_warmup_done", True):
            assert bicycle.spawn_deferred(world, carla.Transform()) is not None  # type: ignore[arg-type]
        assert walker.spawn_deferred(walkers, carla.Transform()) is not None  # type: ignore[arg-type]
        assert [name for name, _ in world.spawned] == ["vehicle.bh.crossbike"]
        assert [name for name, _ in walkers.spawned] == ["walker.pedestrian.0001"]


class TestBlueprintSizes:
    def test_each_box_is_read_once_with_one_tick(self) -> None:
        world = _CarlaWorld(("vehicle.a", "walker.b"))
        fit._BOXES.pop(world.id, None)
        try:
            sizes = fit.blueprint_sizes(world, ["vehicle.a", "walker.b", "vehicle.x"])  # type: ignore[arg-type]
            assert sorted(sizes) == ["vehicle.a", "walker.b"]
            assert sizes["walker.b"] == pytest.approx((4.5, 1.8))
            assert world.ticks == 1
            assert all(t.location.z < -1000.0 for _, t in world.spawned)
            again = fit.blueprint_sizes(world, ["vehicle.a"])  # type: ignore[arg-type]
            assert again == {"vehicle.a": sizes["vehicle.a"]}
            assert world.ticks == 1 and len(world.spawned) == 2
        finally:
            fit._BOXES.pop(world.id, None)


# ---------------------------------------------------------------------------
# Brought in: on its place, or where it was declared
# ---------------------------------------------------------------------------


class _World:
    id = 2014
    frame = 3

    def get_snapshot(self) -> Any:
        return mock.Mock(frame=self.frame)

    def get_actors(self) -> list[Any]:
        return []


class _Pending:
    """An entity declared but not spawned, recording what it is asked."""

    def __init__(self, role: str, record: dict[str, Any]) -> None:
        self.role = role
        self.record = record
        self.pending = True
        self.deferred_size: Optional[tuple[float, float]] = (4.0, 2.0)
        self.deferred_centre: Optional[tuple[float, float]] = None

    def spawn_deferred(self, world: Any, transform: Any) -> Optional[Any]:
        if self.record["refuse"]:
            return None
        self.record["spawned"][self.role] = transform
        actor = mock.Mock(id=100 + len(self.record["spawned"]))
        actor.role = self.role
        self.record["actors"][self.role] = actor
        self.pending = False
        return actor

    def enter_traffic(self, world: Any) -> None:
        self.record["entered"].append(self.role)


@pytest.fixture
def bring_in(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """Bringing an entity in, recorded: where it was put (``put``) and
    spawned (``spawned``), each place looked at (``looked``, with the half
    box it was cleared for) and claimed (``claimed``).  A role in
    ``pending`` is declared but not spawned; any other has an actor
    (``actors[role]``), waiting under the map as a hand-written scenario
    hides one.  An actor put somewhere stands there from then on, as the
    world shows it from the next tick (``moves``: each put, in order)."""
    record: dict[str, Any] = {
        "put": {},
        "moves": [],
        "looked": [],
        "claimed": [],
        "actors": {},
        "pending": {},
        "spawned": {},
        "entered": [],
        "refuse": False,
    }

    def actor(role: str) -> Any:
        found = record["actors"].get(role)
        if found is None and role not in record["pending"]:
            found = mock.Mock(id=len(record["actors"]) + 1)
            found.bounding_box.extent = carla.Vector3D(2.0, 1.0, 0.8)
            found.get_transform.return_value = carla.Transform(
                carla.Location(x=0.0, y=0.0, z=-HIDDEN_DEPTH_M)
            )
            found.role = role
            record["actors"][role] = found
        return found

    def pending(role: str) -> Any:
        found = record["pending"].get(role)
        return found if found is not None and found.pending else None

    def put(
        world: Any, found: Any, x: float, y: float, z: float, yaw: float, speed: float
    ) -> float:
        record["put"][found.role] = (x, y, z, yaw)
        record["moves"].append((found.role, (x, y, z, yaw)))
        found.get_transform.return_value = carla.Transform(
            carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw)
        )
        return z

    def taken(
        world: Any,
        actor_id: int,
        x: float,
        y: float,
        yaw: float,
        half_length: float,
        half_width: float,
        *a: Any,
        **k: Any,
    ) -> int:
        record["looked"].append((x, y, half_length, half_width))
        return -1

    def hold(world: Any, actor_id: int, x: float, y: float, *a: Any, **k: Any) -> None:
        record["claimed"].append((x, y))

    monkeypatch.setattr(_trajectory_run, "_entity_actor", actor)
    monkeypatch.setattr(_trajectory_run, "_is_walker", lambda found: False)
    monkeypatch.setattr(spawn_module, "_pending_entity", pending)
    monkeypatch.setattr(spawn_module, "_put", put)
    monkeypatch.setattr(spawn_module, "_taken", taken)
    monkeypatch.setattr(spawn_module, "_hold", hold)
    monkeypatch.setattr(spawn_module, "_keep_entry_speed", lambda found, speed: None)
    spawn_module._BROUGHT_IN.clear()
    yield record
    spawn_module._BROUGHT_IN.clear()
    spawn_module._ENTERED.clear()


def _declare(
    scenario: declarative.DeclarativeScenario, record: dict[str, Any]
) -> dict[str, _Pending]:
    """Build *scenario*'s NPCs (``maps`` on) and declare each one pending."""
    _built(scenario)
    declared: dict[str, _Pending] = {}
    for entity in scenario._compiled.npcs:
        role = scenario._compiled.role_of(entity.id)
        declared[entity.id] = record["pending"][role] = _Pending(role, record)
    return declared


def _declared(scenario: declarative.DeclarativeScenario, entity_id: str) -> SpawnAction:
    """A Spawn card with no place for *entity_id*, told its declared spawn as
    the scenario's setup tells it."""
    action = SpawnAction(scenario._compiled.role_of(entity_id), label=entity_id)
    scenario._declare_spawn(action)
    return action


class TestBroughtInWhereDeclared:
    def test_each_of_two_at_one_spawn_is_spawned_at_its_declared_pose(
        self, maps: None, bring_in: dict[str, Any]
    ) -> None:
        scenario = _scenario(_document(_hidden("a"), _hidden("b", heading=0.5)))
        _declare(scenario, bring_in)
        for entity_id in ("a", "b"):
            assert _declared(scenario, entity_id).apply(_World())  # type: ignore[arg-type]
        role_a, role_b = (scenario._compiled.role_of(e) for e in ("a", "b"))
        # _fake_world: x is the lanelet, y its s, z its t, yaw its heading.
        assert bring_in["put"][role_a] == pytest.approx((2.0, 5.0, 0.0, 0.0))
        assert bring_in["put"][role_b] == pytest.approx(
            (2.0, 5.0, 0.0, math.degrees(0.5))
        )
        # Spawned there, just above its place, and handed to its backend.
        spot = bring_in["spawned"][role_b].location
        assert (spot.x, spot.y) == (2.0, 5.0) and spot.z > 0.0
        assert bring_in["entered"] == [role_a, role_b]
        # Through the clearance check, for its box, as a place of its own is.
        assert bring_in["looked"] == [(2.0, 5.0, 2.0, 1.0), (2.0, 5.0, 2.0, 1.0)]
        assert bring_in["claimed"] == [(2.0, 5.0), (2.0, 5.0)]

    def test_one_whose_box_was_not_read_is_cleared_as_a_car(
        self, maps: None, bring_in: dict[str, Any]
    ) -> None:
        scenario = _scenario(_document(_hidden("a")))
        _declare(scenario, bring_in)["a"].deferred_size = None
        assert _declared(scenario, "a").apply(_World())  # type: ignore[arg-type]
        length, width = spawn_module._PENDING_SIZE_M["vehicle"]
        assert bring_in["looked"] == [(2.0, 5.0, length / 2.0, width / 2.0)]

    def test_a_parked_one_is_spawned_at_its_declared_spawn(
        self, maps: None, bring_in: dict[str, Any]
    ) -> None:
        # Parked (a logical scenario's) though it names a lanelet: declared
        # at no place, spawned at its own.
        scenario = _scenario(_document(_hidden("p", lanelet_id=7)))
        with mock.patch.object(
            declarative.DeclarativeScenario, "_parked", return_value=True
        ):
            _declare(scenario, bring_in)
        assert _declared(scenario, "p").apply(_World())  # type: ignore[arg-type]
        put = bring_in["put"][scenario._compiled.role_of("p")]
        assert put == pytest.approx((7.0, 5.0, 0.0, 0.0))

    def test_a_refused_spawn_leaves_it_pending_for_the_next_try(
        self, maps: None, bring_in: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        scenario = _scenario(_document(_hidden("a")))
        declared = _declare(scenario, bring_in)
        action = _declared(scenario, "a")
        bring_in["refuse"] = True
        with caplog.at_level(logging.WARNING, logger=spawn_module.__name__):
            assert not action.apply(_World())  # type: ignore[arg-type]
        assert "CARLA refused to spawn" in caplog.text
        assert declared["a"].pending and bring_in["put"] == {}
        bring_in["refuse"] = False
        assert action.apply(_World())  # type: ignore[arg-type]
        assert not declared["a"].pending

    def test_a_once_only_spawn_refused_leaves_the_run_invalid(
        self, maps: None, bring_in: dict[str, Any]
    ) -> None:
        # The hazard never appears: the run did not set up the scenario, and
        # the invalid condition the runner registers says so (#4520).
        scenario = _scenario(_document(_hidden("a")))
        _declare(scenario, bring_in)
        action = _declared(scenario, "a")
        condition = SpawnRefusedCondition([action], label="spawn_refused")
        bring_in["refuse"] = True
        with mock.patch.object(
            spawn_module.SpawnAction, "_in_scene", return_value=False
        ):
            action.execute(_World())  # type: ignore[arg-type]
        assert (
            action.refused is not None
            and "was not brought into the scene" in action.refused
        )
        result = condition.check(_World(), 0.0)  # type: ignore[arg-type]
        assert result is not None and not result.passed
        assert action.label in result.message
        action.reset()
        assert action.refused is None
        assert condition.check(_World(), 0.0) is None  # type: ignore[arg-type]

    def test_a_spawn_that_brings_it_in_is_not_refused(
        self, maps: None, bring_in: dict[str, Any]
    ) -> None:
        scenario = _scenario(_document(_hidden("a")))
        _declare(scenario, bring_in)
        action = _declared(scenario, "a")
        action.execute(_World())  # type: ignore[arg-type]
        assert action.refused is None

    def test_one_with_no_spawn_of_its_own_is_refused(
        self, maps: None, bring_in: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        scenario = _scenario(_document(_hidden("p")), unplaced=("p",))
        _declare(scenario, bring_in)
        with caplog.at_level(logging.WARNING, logger=spawn_module.__name__):
            assert not _declared(scenario, "p").apply(_World())  # type: ignore[arg-type]
        assert bring_in["put"] == {} and bring_in["spawned"] == {}
        assert "it has no place of its own, and no spawn was declared" in caplog.text

    def test_one_whose_own_place_fails_is_refused_saying_so(
        self, maps: None, bring_in: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        # Its place is against an entity not in the scene, and it has no
        # spawn of its own to fall back to.
        scenario = _scenario(_document(_hidden("p")), unplaced=("p",))
        _declare(scenario, bring_in)
        action = SpawnAction(
            scenario._compiled.role_of("p"),
            position=RelativeLanePose(ds=5.0, entity_ref="npc77"),
        )
        scenario._declare_spawn(action)
        with caplog.at_level(logging.WARNING, logger=spawn_module.__name__):
            assert not action.apply(_World())  # type: ignore[arg-type]
        assert bring_in["put"] == {} and bring_in["spawned"] == {}
        assert "its own place could not be resolved, and no spawn" in caplog.text

    def test_one_whose_lanelet_this_map_lacks_is_refused(
        self, bring_in: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        scenario = _scenario(_document(_hidden("p", lanelet_id=7)))
        with (
            mock.patch.object(
                declarative.DeclarativeScenario, "_parked", return_value=True
            ),
            mock.patch(
                "autoware_carla_scenario.coordinate.transform.to_carla_world",
                side_effect=_fake_world,
            ),
            mock.patch.object(
                declarative, "snap_to_carla_road", side_effect=KeyError(7)
            ),
            mock.patch.object(
                declarative, "_vehicle_type", return_value="vehicle.mini.cooper"
            ),
            caplog.at_level(logging.WARNING),
        ):
            _declare(scenario, bring_in)
            assert not _declared(scenario, "p").apply(_World())  # type: ignore[arg-type]
        assert "is not on this map" in caplog.text
        assert "or one this map does not have" in caplog.text
        assert bring_in["put"] == {} and bring_in["spawned"] == {}

    def test_a_place_of_its_own_is_kept(
        self, maps: None, bring_in: dict[str, Any]
    ) -> None:
        scenario = _scenario(_document(_hidden("a")))
        _declare(scenario, bring_in)
        action = SpawnAction(
            scenario._compiled.role_of("a"),
            position=CarlaWorldPose(40.0, 50.0, 1.0, yaw=10.0),
        )
        scenario._declare_spawn(action)
        assert action.apply(_World())  # type: ignore[arg-type]
        put = bring_in["put"][scenario._compiled.role_of("a")]
        assert put == pytest.approx((40.0, 50.0, 1.0, 10.0))

    @pytest.mark.parametrize("lanelet_id", [0, -3])
    def test_an_entity_on_no_lanelet_still_comes_up_where_it_was_declared(
        self, bring_in: dict[str, Any], lanelet_id: int
    ) -> None:
        # A Lanelet2 pose on lanelet 0 or less, what a card leaves empty, is
        # no place of its own: it comes up at its declared spawn.
        action = SpawnAction("npc1", position=Lanelet2Pose(lanelet_id, 0.0))
        action.declare_spawn(CarlaWorldPose(40.0, 50.0, 1.0, yaw=10.0))
        assert action.apply(_World())  # type: ignore[arg-type]
        assert bring_in["put"]["npc1"] == pytest.approx((40.0, 50.0, 1.0, 10.0))
        assert bring_in["claimed"] == [(40.0, 50.0)]

    def test_with_nothing_declared_it_comes_up_where_it_waits(
        self, bring_in: dict[str, Any]
    ) -> None:
        # A hand-written scenario's, spawned and hidden under its own place.
        assert SpawnAction("npc9").apply(_World())  # type: ignore[arg-type]
        assert bring_in["put"]["npc9"] == pytest.approx((0.0, 0.0, 0.0, 0.0))


def _standing(
    record: dict[str, Any], role: str, x: float, y: float, z: float, yaw: float = 0.0
) -> Any:
    """*role*'s actor, standing at ``(x, y, z)`` facing *yaw*."""
    found = mock.Mock(id=len(record["actors"]) + 1)
    found.bounding_box.extent = carla.Vector3D(2.0, 1.0, 0.8)
    found.get_transform.return_value = carla.Transform(
        carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw)
    )
    found.role = role
    record["actors"][role] = found
    return found


class TestBroughtInWhereItWaits:
    """A hand-written scenario's entity (no place, no declared spawn) is
    brought in right above where it is parked under the map -- and only
    when it is parked there: one in the scene is left where it stands, not
    lifted 500 m to fall back (#3456)."""

    def test_a_parked_one_comes_back_exactly_where_it_was_hidden_from(
        self, bring_in: dict[str, Any]
    ) -> None:
        _standing(bring_in, "npc1", 10.0, 20.0, 3.0 - HIDDEN_DEPTH_M, yaw=30.0)
        assert SpawnAction("npc1").apply(_World())  # type: ignore[arg-type]
        assert bring_in["moves"] == [("npc1", pytest.approx((10.0, 20.0, 3.0, 30.0)))]

    def test_one_in_the_scene_is_left_where_it_stands_said_once(
        self, bring_in: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        # The issue's reproduction: an actor standing at (10, 20, z=3).
        _standing(bring_in, "npc1", 10.0, 20.0, 3.0)
        action = SpawnAction("npc1", once=False)
        with caplog.at_level(logging.WARNING, logger=spawn_module.__name__):
            assert not action.apply(_World())  # type: ignore[arg-type]
            assert not action.apply(_World())  # type: ignore[arg-type]
        assert bring_in["moves"] == [] and action.take_spawns() == []
        said = [r for r in caplog.records if "stands in the scene" in r.message]
        assert len(said) == 1 and "'npc1'" in said[0].message
        # Said again in the next run.
        action.reset()
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=spawn_module.__name__):
            assert not action.apply(_World())  # type: ignore[arg-type]
        assert "stands in the scene" in caplog.text

    def test_a_repeating_spawn_does_not_lift_it_on_its_second_fire(
        self, bring_in: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        # The first fire brings it from under the map to the road; the
        # second used to send it 500 m above the road.
        _standing(bring_in, "npc1", 10.0, 20.0, 3.0 - HIDDEN_DEPTH_M)
        action = SpawnAction("npc1", once=False)
        world = _World()
        assert action.apply(world)  # type: ignore[arg-type]
        with caplog.at_level(logging.DEBUG, logger=spawn_module.__name__):
            world.frame = 4
            assert not action.apply(world)  # type: ignore[arg-type]
            world.frame = 5
            assert not action.apply(world)  # type: ignore[arg-type]
        assert bring_in["moves"] == [("npc1", pytest.approx((10.0, 20.0, 3.0, 0.0)))]
        # The normal case for a repeating spawn: said once, not as a warning.
        said = [r for r in caplog.records if "stands in the scene" in r.message]
        assert [r.levelno for r in said] == [logging.DEBUG]

    def test_one_whose_own_place_fails_is_left_saying_so(
        self, bring_in: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        # Its place is against an entity not in the scene: it had a place,
        # which could not be resolved.
        _standing(bring_in, "npc1", 10.0, 20.0, 3.0)
        action = SpawnAction(
            "npc1", position=RelativeLanePose(ds=5.0, entity_ref="npc77")
        )
        with caplog.at_level(logging.WARNING, logger=spawn_module.__name__):
            assert not action.apply(_World())  # type: ignore[arg-type]
        assert bring_in["moves"] == []
        assert "its own place could not be resolved" in caplog.text
        assert "has no place of its own" not in caplog.text

    def test_one_brought_in_on_this_frame_is_not_lifted_again(
        self, bring_in: dict[str, Any]
    ) -> None:
        # The world shows it parked until the next tick; it is in the scene.
        found = _standing(bring_in, "npc1", 10.0, 20.0, 3.0 - HIDDEN_DEPTH_M)
        world = _World()
        assert SpawnAction("npc1").apply(world)  # type: ignore[arg-type]
        found.get_transform.return_value = carla.Transform(
            carla.Location(x=10.0, y=20.0, z=3.0 - HIDDEN_DEPTH_M)
        )
        assert not SpawnAction("npc1").apply(world)  # type: ignore[arg-type]
        assert len(bring_in["moves"]) == 1

    def test_hidden_again_it_is_brought_in_again(
        self, bring_in: dict[str, Any]
    ) -> None:
        # A repeating spawn of one hidden between its fires (hiding forgets
        # that it was brought in) brings it up each time.
        found = _standing(bring_in, "npc1", 10.0, 20.0, 3.0 - HIDDEN_DEPTH_M)
        action = SpawnAction("npc1", once=False)
        world = _World()
        assert action.apply(world)  # type: ignore[arg-type]
        found.get_transform.return_value = carla.Transform(
            carla.Location(x=12.0, y=20.0, z=2.0 - HIDDEN_DEPTH_M)
        )
        spawn_module.forget_brought_in(world, "npc1")  # type: ignore[arg-type]
        world.frame = 4
        assert action.apply(world)  # type: ignore[arg-type]
        assert [where for _, where in bring_in["moves"]] == [
            pytest.approx((10.0, 20.0, 3.0, 0.0)),
            pytest.approx((12.0, 20.0, 2.0, 0.0)),
        ]

    def test_one_kept_on_its_ground_while_parked_is_not_lifted(
        self, bring_in: dict[str, Any]
    ) -> None:
        # A simulator that keeps a parked actor on the road surface (as
        # mini-carla once did; 0.15 keeps it under the map, where the
        # threshold sees it parked) shows it in the scene: it is left there,
        # not put 500 m above it.
        _standing(bring_in, "npc1", 10.0, 20.0, 0.2)
        assert not SpawnAction("npc1").apply(_World())  # type: ignore[arg-type]
        assert bring_in["moves"] == []

    def test_a_declared_spawn_does_not_snap_one_in_the_scene_back(
        self, bring_in: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        # A repeating spawn with a declared spawn (as a declarative scenario
        # declares for every entity) brings a parked one in there once, then
        # leaves it where it drives on to (#3491).
        found = _standing(bring_in, "npc1", 10.0, 20.0, 3.0 - HIDDEN_DEPTH_M)
        action = SpawnAction("npc1", once=False)
        action.declare_spawn(CarlaWorldPose(0.0, 0.0, 0.5, yaw=0.0))
        world = _World()
        assert action.apply(world)  # type: ignore[arg-type]
        with caplog.at_level(logging.DEBUG, logger=spawn_module.__name__):
            for frame in (4, 5, 6):
                world.frame = frame
                found.get_transform.return_value = carla.Transform(
                    carla.Location(x=10.0 + frame, y=20.0, z=3.0)
                )
                assert not action.apply(world)  # type: ignore[arg-type]
        assert bring_in["moves"] == [("npc1", pytest.approx((0.0, 0.0, 0.5, 0.0)))]
        said = [r for r in caplog.records if "stands in the scene" in r.message]
        assert [r.levelno for r in said] == [logging.DEBUG]

    def test_a_declared_spawn_puts_one_never_hidden_there_once(
        self, bring_in: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        # Its first fire puts one never hidden at its declared spawn
        # (docs/logical_scenarios.md); its later fires leave it (#3491).
        found = _standing(bring_in, "npc1", 10.0, 20.0, 3.0)
        action = SpawnAction("npc1", once=False)
        action.declare_spawn(CarlaWorldPose(0.0, 0.0, 0.5, yaw=0.0))
        world = _World()
        with caplog.at_level(logging.DEBUG, logger=spawn_module.__name__):
            assert action.apply(world)  # type: ignore[arg-type]
            for frame in (4, 5):
                world.frame = frame
                found.get_transform.return_value = carla.Transform(
                    carla.Location(x=10.0 + frame, y=20.0, z=3.0)
                )
                assert not action.apply(world)  # type: ignore[arg-type]
        assert bring_in["moves"] == [("npc1", pytest.approx((0.0, 0.0, 0.5, 0.0)))]
        said = [r for r in caplog.records if "stands in the scene" in r.message]
        assert [r.levelno for r in said] == [logging.DEBUG]
        # A new run's first fire puts it there again.
        action.reset()
        world.frame = 6
        assert action.apply(world)  # type: ignore[arg-type]
        assert len(bring_in["moves"]) == 2

    def test_a_declared_spawn_brings_one_hidden_again_back_there(
        self, bring_in: dict[str, Any]
    ) -> None:
        # Hidden between its fires (a trajectory's _hide, which forgets that
        # it was brought in), a repeating spawn brings it back to its
        # declared spawn.
        found = _standing(bring_in, "npc1", 10.0, 20.0, 3.0 - HIDDEN_DEPTH_M)
        action = SpawnAction("npc1", once=False)
        action.declare_spawn(CarlaWorldPose(0.0, 0.0, 0.5, yaw=0.0))
        world = _World()
        assert action.apply(world)  # type: ignore[arg-type]
        found.get_transform.return_value = carla.Transform(
            carla.Location(x=30.0, y=20.0, z=0.5 - HIDDEN_DEPTH_M)
        )
        spawn_module.forget_brought_in(world, "npc1")  # type: ignore[arg-type]
        world.frame = 4
        assert action.apply(world)  # type: ignore[arg-type]
        assert [where for _, where in bring_in["moves"]] == [
            pytest.approx((0.0, 0.0, 0.5, 0.0)),
            pytest.approx((0.0, 0.0, 0.5, 0.0)),
        ]

    def test_a_place_of_its_own_still_moves_one_in_the_scene(
        self, bring_in: dict[str, Any]
    ) -> None:
        # Only the fallback asks whether it is parked: a place given and
        # resolved is where it goes.
        _standing(bring_in, "npc1", 10.0, 20.0, 3.0)
        action = SpawnAction("npc1", position=CarlaWorldPose(40.0, 50.0, 1.0))
        assert action.apply(_World())  # type: ignore[arg-type]
        assert bring_in["put"]["npc1"] == pytest.approx((40.0, 50.0, 1.0, 0.0))


# ---------------------------------------------------------------------------
# The validator
# ---------------------------------------------------------------------------


def _issues(document: ScenarioDocument, severity: str = "error") -> list[str]:
    report = validate_document(document)
    found = report.errors if severity == "error" else report.warnings
    return [i.message for i in found if "where it was declared" in i.message]


class TestValidator:
    def test_no_place_on_one_with_no_spawn_of_its_own_is_rejected(self) -> None:
        # Once: without a route search, the fixed spawn on lanelet 0 is the
        # entity's error, and the Spawn card adds none of its own (#2281).
        document = _document(_hidden("p", lanelet_id=0), spawns=(_spawn_card("p"),))
        errors = validate_document(document).errors
        assert [(i.path, i.message) for i in errors] == [
            (
                "entities[1].spawn.lanelet_id",
                "A fixed spawn needs a positive lanelet ID.",
            )
        ]
        assert _issues(document) == []

    def test_a_place_of_its_own_is_accepted(self) -> None:
        document = _document(
            _hidden("p", lanelet_id=0),
            spawns=(_spawn_card("p", lanelet_id=3, s=1.0),),
        )
        assert _issues(document) == []

    def test_no_place_on_one_with_a_spawn_is_accepted(self) -> None:
        document = _document(_hidden("p", lanelet_id=4), spawns=(_spawn_card("p"),))
        assert _issues(document) == []
        assert _issues(document, "warning") == []
