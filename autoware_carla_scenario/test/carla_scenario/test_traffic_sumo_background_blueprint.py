"""The SUMO backend resolves a background vehicle's blueprint as the
TrafficManager backend does, and no mirror's blueprint fails a SUMO step
(#4132).

SUMO is faked: a traci that inserts every vehicle it is given on the next
step, at a fixed spot, and a blueprint library whose ``find`` raises for an id
it does not have (as CARLA's does, for a wildcard too) and whose ``filter``
matches with fnmatch.
"""

import fnmatch
import logging
import random
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
from autoware_carla_scenario.traffic.sumo.config import (
    AmbientTrafficConfig,
    BicycleConfig,
    PedestrianConfig,
    SumoBackendConfig,
)

#: The blueprints the fake world has, in its library's order.
_LIBRARY = ("vehicle.lincoln.mkz", "vehicle.tesla.model3", "vehicle.tesla.cybertruck")


class _Blueprint:
    def __init__(self, blueprint_id: str) -> None:
        self.id = blueprint_id
        self.role_name = ""

    def has_attribute(self, name: str) -> bool:
        return name == "role_name"

    def set_attribute(self, name: str, value: str) -> None:
        self.role_name = value


class _Library:
    def __init__(self, ids: tuple[str, ...]) -> None:
        self.ids = ids
        self.finds: list[str] = []

    def find(self, name: str) -> _Blueprint:
        self.finds.append(name)
        if name not in self.ids:
            raise IndexError(f"tsc_blueprint_library_find: no blueprint '{name}'")
        return _Blueprint(name)

    def filter(self, pattern: str) -> list[_Blueprint]:
        return [_Blueprint(i) for i in self.ids if fnmatch.fnmatch(i, pattern)]


class _Actor:
    _next_id = 100

    def __init__(self, blueprint: _Blueprint, transform: Any) -> None:
        _Actor._next_id += 1
        self.id = _Actor._next_id
        self.type_id = blueprint.id
        self.attributes = {"role_name": blueprint.role_name}
        self.transform = transform
        self.bounding_box = SimpleNamespace(
            location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            extent=SimpleNamespace(x=2.0, y=1.0, z=0.8),
        )
        self.destroyed = False

    @property
    def is_alive(self) -> bool:
        return not self.destroyed

    def get_transform(self) -> Any:
        return self.transform

    def set_transform(self, transform: Any) -> None:
        self.transform = transform

    def get_location(self) -> Any:
        return self.transform.location

    def get_velocity(self) -> Any:
        import typesafe_carla.carla as carla

        return carla.Vector3D(0.0, 0.0, 0.0)

    def get_angular_velocity(self) -> Any:
        return self.get_velocity()

    def get_physics_control(self) -> Any:
        raise RuntimeError("no physics in a fake")  # the backend falls back

    def __getattr__(self, name: str) -> Any:
        # set_target_velocity, apply_control, ...: nothing to check here.
        return lambda *args, **kwargs: None

    def destroy(self) -> bool:
        self.destroyed = True
        return True


class _World:
    def __init__(self, ids: tuple[str, ...] = _LIBRARY) -> None:
        self.library = _Library(ids)
        self.spawned: list[_Actor] = []

    def get_blueprint_library(self) -> _Library:
        return self.library

    def get_actors(self) -> Any:
        return SimpleNamespace(filter=lambda pattern: [])

    def get_map(self) -> Any:
        return SimpleNamespace(get_waypoint=lambda location, **kwargs: None)

    def try_spawn_actor(self, blueprint: _Blueprint, transform: Any) -> _Actor:
        actor = _Actor(blueprint, transform)
        self.spawned.append(actor)
        return actor


class _Domain:
    """A traci domain: what a test does not care about answers nothing."""

    def __getattr__(self, name: str) -> Any:
        if name.endswith("IDList"):
            return lambda *args: []
        return lambda *args, **kwargs: None


class _Vehicles(_Domain):
    def __init__(self) -> None:
        self.pending: list[str] = []
        self.on_road: list[str] = []

    def add(self, sumo_id: str, route_id: str, **kwargs: Any) -> None:
        self.pending.append(sumo_id)

    def getIDList(self) -> list[str]:  # noqa: N802 - traci's name
        return list(self.on_road)

    def getLength(self, sumo_id: str) -> float:  # noqa: N802
        return 4.5

    def getWidth(self, sumo_id: str) -> float:  # noqa: N802
        return 1.8

    def getPosition3D(self, sumo_id: str) -> tuple[float, float, float]:  # noqa: N802
        return (10.0 * (1 + self.on_road.index(sumo_id)), 0.0, 0.0)

    def getSignals(self, sumo_id: str) -> int:  # noqa: N802
        return 0

    def getAngle(self, sumo_id: str) -> float:  # noqa: N802
        return 90.0

    def getSpeed(self, sumo_id: str) -> float:  # noqa: N802
        return 5.0

    def getVehicleClass(self, sumo_id: str) -> str:  # noqa: N802
        return "passenger"

    def getTypeID(self, sumo_id: str) -> str:  # noqa: N802
        return "DEFAULT_VEHTYPE"


class _Traci:
    def __init__(self) -> None:
        self.vehicle = _Vehicles()
        self.simulation = _Domain()
        self.route = _Domain()
        self.person = _Domain()
        self.lane = _Domain()
        self.edge = _Domain()
        self.trafficlight = _Domain()
        self.vehicletype = _Domain()

    def simulationStep(self) -> None:  # noqa: N802 - traci's name
        self.vehicle.on_road += self.vehicle.pending
        self.vehicle.pending = []

    def close(self, *args: Any) -> None:
        pass


def _backend(blueprint: Optional[str] = None) -> tuple[SumoTrafficBackend, _Traci]:
    """A running backend on the fake traci, as prepare() leaves one, with
    every background spot on one lane."""
    options: dict[str, Any] = {} if blueprint is None else {"blueprint": blueprint}
    backend = SumoTrafficBackend(
        SumoBackendConfig(
            traffic_light_authority="none",
            warmup_s=0.0,
            vehicle_control="teleport",
            ambient=AmbientTrafficConfig(enabled=False),
            pedestrians=PedestrianConfig(enabled=False),
            bicycles=BicycleConfig(enabled=False),
            **options,
        )
    )
    traci = _Traci()
    backend._traci = traci
    backend._rng = random.Random(1)
    backend._draws = random.Random(2)
    backend._running = True
    # Every spot on one lane, and a route of that lane alone.
    setattr(backend, "_background_place", lambda pose, sumo_id: ("e0", 5.0, 0))
    setattr(backend, "_wander", lambda edge: [edge])
    return backend, traci


def _transform() -> Any:
    import typesafe_carla.carla as carla

    return carla.Transform(carla.Location(1.0, 2.0, 0.0), carla.Rotation(yaw=0.0))


def _run(backend: SumoTrafficBackend, world: _World, ticks: int) -> None:
    for i in range(ticks):
        backend.tick(world, i * 0.05)


def test_a_wildcard_background_blueprint_is_the_first_match_and_mirrored() -> None:
    backend, _traci = _backend()
    world = _World()
    handle = backend.spawn_background(
        world, _transform(), speed_kmh=30.0, blueprint="vehicle.tesla.*"
    )
    assert handle is not None
    # The TrafficManager backend's choice: filter()'s first match, no draw.
    assert backend._blueprints[handle] == "vehicle.tesla.model3"
    _run(backend, world, 25)
    assert backend._running
    assert backend._failures == 0
    assert backend.describe()["gave_up_at_s"] is None
    (mirror,) = world.spawned
    assert mirror.type_id == "vehicle.tesla.model3"
    assert backend._ambient[handle] is mirror
    # Another of the same pattern is the same car, with no second lookup.
    finds = len(world.library.finds)
    second = backend.spawn_background(
        world, _transform(), speed_kmh=30.0, blueprint="vehicle.tesla.*"
    )
    assert second is not None
    assert backend._blueprints[second] == "vehicle.tesla.model3"
    assert world.library.finds[finds:] == []


def test_the_same_world_resolves_a_pattern_to_the_same_blueprint() -> None:
    """Reproducible: the choice depends on the library alone, not on the
    run's random streams, and draws nothing from them."""
    chosen = []
    for seed in (1, 2):
        backend, _traci = _backend()
        backend._rng = random.Random(seed)
        state = backend._rng.getstate(), backend._draws.getstate()
        handle = backend.spawn_background(
            _World(), _transform(), speed_kmh=30.0, blueprint="vehicle.*"
        )
        assert handle is not None
        assert (backend._rng.getstate(), backend._draws.getstate()) == state
        chosen.append(backend._blueprints[handle])
    assert chosen == ["vehicle.lincoln.mkz", "vehicle.lincoln.mkz"]


def test_an_unknown_background_blueprint_is_refused_and_sumo_keeps_going(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend, traci = _backend()
    world = _World()
    with caplog.at_level(logging.WARNING):
        for blueprint in ("vehicle.tesla.*", "vehicle.nosuch.car", "vehicle.typo*"):
            backend.spawn_background(
                world, _transform(), speed_kmh=30.0, blueprint=blueprint
            )
        # Refused again, said once.
        assert (
            backend.spawn_background(
                world, _transform(), speed_kmh=30.0, blueprint="vehicle.nosuch.car"
            )
            is None
        )
        _run(backend, world, 30)
    assert "no vehicle blueprint 'vehicle.nosuch.car'" in caplog.text
    assert caplog.text.count("'vehicle.nosuch.car'") == 1
    assert "no vehicle blueprint 'vehicle.typo*'" in caplog.text
    # Nothing added to SUMO for them, so nothing counts toward max_vehicles.
    assert backend._background == {"bg1"}
    assert traci.vehicle.on_road == ["bg1"]
    assert backend._running
    assert backend._failures == 0
    assert backend.describe()["gave_up_at_s"] is None
    assert "SUMO step failed" not in caplog.text
    assert [a.type_id for a in world.spawned] == ["vehicle.tesla.model3"]


def test_an_unknown_mirror_blueprint_falls_back_to_the_default(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One the world no longer has by the time its mirror spawns (asked for
    as it was before this fix, say) is mirrored as the config's blueprint,
    said once, and no step fails."""
    backend, _traci = _backend("vehicle.lincoln.mkz")
    world = _World()
    handle = backend.spawn_background(world, _transform(), speed_kmh=30.0)
    assert handle is not None
    backend._blueprints[handle] = "vehicle.gone.car"
    with caplog.at_level(logging.WARNING):
        _run(backend, world, 25)
    assert backend._failures == 0 and backend._running
    (mirror,) = world.spawned
    assert mirror.type_id == "vehicle.lincoln.mkz"
    assert backend._blueprints[handle] == "vehicle.lincoln.mkz"
    assert caplog.text.count("'vehicle.gone.car'") == 1


def test_an_unknown_default_blueprint_does_not_fail_the_steps(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend, traci = _backend("vehicle.nosuch.default")
    world = _World()
    with caplog.at_level(logging.WARNING):
        default = backend.spawn_background(world, _transform(), speed_kmh=30.0)
        named = backend.spawn_background(
            world, _transform(), speed_kmh=30.0, blueprint="vehicle.tesla.model3"
        )
        _run(backend, world, 30)
    assert default is not None and named is not None
    assert backend._running
    assert backend._failures == 0
    assert backend.describe()["gave_up_at_s"] is None
    assert "SUMO step failed" not in caplog.text
    # Said once, naming the option; the vehicle drives in SUMO only.
    assert caplog.text.count("'vehicle.nosuch.default'") == 1
    assert "traffic.options.blueprint" in caplog.text
    assert set(traci.vehicle.on_road) == {default, named}
    assert default not in backend._ambient
    # The one with a blueprint of its own is mirrored as before.
    assert [a.type_id for a in world.spawned] == ["vehicle.tesla.model3"]
    # Looked up once, not on every tick.
    assert world.library.finds.count("vehicle.nosuch.default") == 1


def test_a_concrete_background_blueprint_is_mirrored_as_before() -> None:
    backend, traci = _backend()
    world = _World()
    state = backend._rng.getstate(), backend._draws.getstate()
    handle = backend.spawn_background(
        world, _transform(), speed_kmh=30.0, blueprint="vehicle.tesla.cybertruck"
    )
    assert handle == "bg1"
    assert backend._blueprints[handle] == "vehicle.tesla.cybertruck"
    assert (backend._rng.getstate(), backend._draws.getstate()) == state
    _run(backend, world, 5)
    (mirror,) = world.spawned
    assert mirror.type_id == "vehicle.tesla.cybertruck"
    assert mirror.attributes["role_name"] == f"sumo:{handle}"
    assert backend._failures == 0


def test_a_returning_entity_with_an_unknown_blueprint_takes_the_default() -> None:
    """_spawn_actor, which brings a mesoscopic entity back into CARLA, falls
    back to the config's blueprint, and gives ``None`` -- the entity stays
    mesoscopic -- where the world has neither."""
    from autoware_carla_scenario.traffic.sumo.geometry import Pose2D

    backend, _traci = _backend("vehicle.lincoln.mkz")
    world = _World()
    pose = Pose2D(0.0, 0.0, 0.0, 0.0)
    actor = backend._spawn_actor(world, "vehicle.gone.car", "npc", pose)
    assert actor is not None and actor.type_id == "vehicle.lincoln.mkz"
    backend, _traci = _backend("vehicle.nosuch.default")
    assert backend._spawn_actor(world, "vehicle.gone.car", "npc", pose) is None
