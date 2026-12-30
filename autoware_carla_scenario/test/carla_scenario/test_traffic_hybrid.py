"""Tests for ``traffic=hybrid``: the TrafficManager near the ego, a
mesoscopic model -- SUMO's own, or the queue model -- far from it.

CARLA and its TrafficManager are faked; the roads are a real SUMO network (a
grid of two-lane roads 200 m apart, from ``netgenerate``), and with
``engine: sumo`` the mesoscopic model is a real ``sumo --mesosim``.
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario.traffic import (
    SimulationFidelity,
    Spread,
    TrafficContext,
    TrafficParameterError,
    VehicleParameters,
    available_backends,
    build_backend,
)

_HAS_SUMO = all(
    importlib.util.find_spec(m) is not None for m in ("libsumo", "sumolib", "traci")
)
needs_sumo = pytest.mark.skipif(
    not _HAS_SUMO, reason="the `sumo` extra is not installed"
)

STEP = 0.1


# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------


class _TM:
    """A TrafficManager that takes every call and keeps the desired speeds
    and, by actor id, the last value of each per-vehicle setting."""

    def __init__(self) -> None:
        self.desired: dict[int, float] = {}
        self.settings: dict[int, dict[str, Any]] = {}

    def set_desired_speed(self, actor: Any, kmh: float) -> None:
        self.desired[actor.id] = kmh

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def record(*args: Any, **kwargs: Any) -> None:
            if len(args) == 2 and hasattr(args[0], "id"):
                self.settings.setdefault(args[0].id, {})[name] = args[1]

        return record


class _Client:
    def __init__(self) -> None:
        self.tm = _TM()

    def get_trafficmanager(self, port: int) -> _TM:
        return self.tm


class _Actor:
    def __init__(
        self, world: "_World", actor_id: int, type_id: str, transform: Any
    ) -> None:
        self.world = world
        self.id = actor_id
        self.type_id = type_id
        self.attributes: dict[str, str] = {}
        self.transform = transform
        self.velocity = carla.Vector3D(0.0, 0.0, 0.0)
        self.bounding_box = SimpleNamespace(
            extent=carla.Vector3D(2.3, 1.0, 0.8), location=carla.Location(0.0, 0.0, 0.0)
        )
        self.is_alive = True
        self.autopilot = False

    def get_transform(self) -> Any:
        return self.transform

    def get_light_state(self) -> int:
        """Unlit: the TrafficManager lights it, the fake shows nothing."""
        return 0

    def get_location(self) -> Any:
        return self.transform.location

    def get_velocity(self) -> Any:
        return self.velocity

    def set_target_velocity(self, velocity: Any) -> None:
        self.velocity = velocity

    def set_autopilot(self, on: bool, port: int = 0) -> None:
        self.autopilot = on

    def destroy(self) -> bool:
        self.is_alive = False
        self.world.actors.pop(self.id, None)
        return True


class _Blueprint:
    def __init__(self, blueprint_id: str) -> None:
        self.id = blueprint_id
        self.role_name = ""

    def has_attribute(self, name: str) -> bool:
        return name == "role_name"

    def set_attribute(self, name: str, value: str) -> None:
        self.role_name = value


class _World:
    def __init__(self) -> None:
        self.id = 1
        self.actors: dict[int, _Actor] = {}
        self.next_id = 100
        self.blocked = False

    def get_actors(self) -> Any:
        actors = list(self.actors.values())
        return SimpleNamespace(filter=lambda pattern: actors)

    def get_blueprint_library(self) -> Any:
        return SimpleNamespace(filter=lambda pattern: [_Blueprint(pattern)])

    def try_spawn_actor(
        self, blueprint: _Blueprint, transform: Any
    ) -> Optional[_Actor]:
        if self.blocked:
            return None
        self.next_id += 1
        actor = _Actor(self, self.next_id, blueprint.id, transform)
        actor.attributes["role_name"] = blueprint.role_name
        self.actors[actor.id] = actor
        return actor

    def place(
        self, x: float, y: float, yaw: float = 0.0, type_id: str = "vehicle.ego"
    ) -> _Actor:
        """A vehicle that is not background traffic: a focus point."""
        self.next_id += 1
        actor = _Actor(
            self,
            self.next_id,
            type_id,
            carla.Transform(carla.Location(x, y, 0.0), carla.Rotation(yaw=yaw)),
        )
        self.actors[actor.id] = actor
        return actor


def _on_lane(world: Any, transform: Any) -> Any:
    """The faked map's nearest driving lane: right where it is asked."""
    return carla.Transform(
        carla.Location(transform.location.x, transform.location.y, 0.0),
        carla.Rotation(yaw=transform.rotation.yaw),
    )


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def grid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 3 x 3 grid of junctions 200 m apart: edges ``A0B0``, ``B0C0``..."""
    from autoware_carla_scenario.traffic.sumo.network import sumo_home

    net = tmp_path_factory.mktemp("hybrid") / "grid.net.xml"
    subprocess.run(
        [
            str(sumo_home() / "bin" / "netgenerate"),
            "--grid",
            "--grid.number",
            "3",
            "--grid.length",
            "200",
            "--default.lanenumber",
            "2",
            "--tls.guess",
            "true",
            "--tls.guess.threshold",
            "0",
            "-o",
            str(net),
        ],
        check=True,
        capture_output=True,
    )
    return net


@pytest.fixture(params=["sumo", "queue"])
def engine(request: pytest.FixtureRequest) -> str:
    return str(request.param)


class _Run:
    """A hybrid backend on the grid, prepared and started, and its clock."""

    def __init__(self, backend: Any, world: _World, client: _Client) -> None:
        self.backend = backend
        self.world = world
        self.client = client
        self.now = 0.0

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / STEP)):
            self.now = round(self.now + STEP, 6)
            self.backend.tick(self.world, self.now)

    def spawn(self, x: float, y: float, yaw: float, speed_kmh: float = 36.0) -> str:
        handle = self.backend.spawn_background(
            self.world,
            carla.Transform(carla.Location(x, y, 0.0), carla.Rotation(yaw=yaw)),
            speed_kmh=speed_kmh,
            blueprint="vehicle.tesla.model3",
        )
        assert handle is not None
        return str(handle)


@pytest.fixture
def make(grid: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    import autoware_carla_scenario.traffic.traffic_manager as tm_module

    monkeypatch.setattr(tm_module, "_background_lane", _on_lane)
    runs: list[_Run] = []

    def build(vehicles: Optional[VehicleParameters] = None, **mesoscopic: Any) -> _Run:
        world, client = _World(), _Client()
        backend = build_backend(
            "hybrid",
            {
                "net_path": str(grid),
                "mesoscopic": {"update_interval_s": 0.5, **mesoscopic},
            },
            vehicles=vehicles,
        )
        backend.prepare(
            TrafficContext(
                client=client,  # type: ignore[arg-type]
                world=world,  # type: ignore[arg-type]
                fixed_delta_seconds=STEP,
                random_seed=3,
                output_dir=tmp_path,
                file_stem="Hybrid",
            )
        )
        run = _Run(backend, world, client)
        runs.append(run)
        return run

    yield build
    for run in runs:
        run.backend.close()


# The grid in CARLA's frame: SUMO's y turned over (netgenerate puts no
# offset).  Edge A0B0 runs east along SUMO's y = 0, CARLA's y = 0, its
# lanes south of it -- CARLA's y positive -- and
# A0A1 runs north along x = 0, CARLA's y going negative.  Its two lanes are
# 3.2 m wide: the inner one centred at y = 1.6, the rightmost at 4.8.
_EAST = 0.0
_NORTH = -90.0


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------


def test_the_backend_is_registered_and_takes_the_traffic_managers_parameters() -> None:
    assert "hybrid" in available_backends()
    backend = build_backend(
        "hybrid", {}, VehicleParameters.from_mapping({"ignore_lights": {"mean": 0.1}})
    )
    assert backend.name == "hybrid"
    with pytest.raises(TrafficParameterError, match="'hybrid'"):
        build_backend(
            "hybrid",
            {},
            VehicleParameters.from_mapping({"reaction_time_s": {"mean": 1.0}}),
        )


def test_its_options_are_checked() -> None:
    from autoware_carla_scenario.traffic.sumo.hybrid import HybridBackendConfig

    config = HybridBackendConfig.from_mapping({})
    assert config.mesoscopic.enabled and config.mesoscopic.engine == "sumo"
    assert config.port == 8100
    assert not HybridBackendConfig.from_mapping(
        {"mesoscopic": {"enabled": False}}
    ).mesoscopic.enabled
    assert HybridBackendConfig.from_mapping({"port": 8101}).port == 8101
    with pytest.raises(ValueError, match="scenario_vehicles is not supported"):
        HybridBackendConfig.from_mapping({"mesoscopic": {"scenario_vehicles": True}})
    with pytest.raises(ValueError, match="bogus"):
        HybridBackendConfig.from_mapping({"bogus": 1})
    with pytest.raises(ValueError, match="mesoscopic.engine"):
        HybridBackendConfig.from_mapping({"mesoscopic": {"engine": "vissim"}})
    with pytest.raises(ValueError, match="port"):
        HybridBackendConfig.from_mapping({"port": 0})


@pytest.mark.parametrize(
    ("value", "shown"),
    [(False, "False"), (0, "0"), ("", "''"), ([], "[]")],
)
def test_a_mesoscopic_section_that_is_no_mapping_is_refused(
    value: Any, shown: str
) -> None:
    from autoware_carla_scenario.traffic.sumo.hybrid import HybridBackendConfig

    with pytest.raises(ValueError) as refused:
        HybridBackendConfig.from_mapping({"mesoscopic": value})
    assert str(refused.value) == (
        f"traffic.options.mesoscopic must be a mapping, got {shown}"
    )
    # Null is the default, on; handed to the constructor, it is refused.
    assert HybridBackendConfig.from_mapping({"mesoscopic": None}).mesoscopic.enabled
    # A null `enabled` is this backend's default, on, too (#2174).
    assert HybridBackendConfig.from_mapping(
        {"mesoscopic": {"enabled": None}}
    ).mesoscopic.enabled
    with pytest.raises(ValueError, match="mesoscopic must be a mapping, got None"):
        HybridBackendConfig(mesoscopic=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("key", ["net_path", "cache_dir"])
def test_its_text_options_are_checked(key: str, tmp_path: Path) -> None:
    """``net_path: ''`` converted the OpenDRIVE, and ``cache_dir: false``
    was accepted, before #2174."""
    from autoware_carla_scenario.traffic.sumo.hybrid import HybridBackendConfig

    for bad, shown in (("", "''"), (False, "False"), (0, "0")):
        with pytest.raises(ValueError) as refused:
            HybridBackendConfig.from_mapping({key: bad})
        assert str(refused.value) == (
            f"traffic.options.{key} must be non-empty text or null (got {shown})"
        )
    assert getattr(HybridBackendConfig.from_mapping({key: None}), key) is None
    config = HybridBackendConfig(cache_dir=str(tmp_path))
    assert config.resolved_cache_dir() == tmp_path


def test_a_net_path_that_is_no_file_is_refused_by_the_config(tmp_path: Path) -> None:
    """Refused only by prepare(), once per case, after the world was loaded,
    before #3233."""
    from autoware_carla_scenario.traffic.sumo.hybrid import HybridBackendConfig

    for missing in (tmp_path / "none.net.xml", tmp_path):
        with pytest.raises(ValueError) as refused:
            HybridBackendConfig.from_mapping({"net_path": str(missing)})
        assert str(refused.value) == (
            f"traffic.options.net_path must be an existing file (got {str(missing)!r})"
        )
    net = tmp_path / "map.net.xml"
    net.touch()
    assert HybridBackendConfig(net_path=str(net)).net_path == str(net)


def test_sumo_paths_with_a_comma_are_refused_before_carla_starts(
    tmp_path: Path,
) -> None:
    """SUMO splits every file option at a comma (#3366): with SUMO's
    mesoscopic engine, a net_path, or a cache a network is converted into, is
    refused by the config, and an output directory SUMO logs in by
    check_output_dir()."""
    from autoware_carla_scenario.traffic.sumo.hybrid import (
        HybridBackendConfig,
        HybridTrafficBackend,
    )

    comma = tmp_path / "Doe, Jane"
    comma.mkdir()
    net = comma / "map.net.xml"
    net.touch()
    refusal = "SUMO reads its file options as comma-separated lists"
    sumo = {"engine": "sumo"}
    with pytest.raises(ValueError, match=r"traffic\.options\.net_path.*" + refusal):
        HybridBackendConfig.from_mapping({"net_path": str(net), "mesoscopic": sumo})
    with pytest.raises(ValueError, match=r"traffic\.options\.cache_dir.*" + refusal):
        HybridBackendConfig.from_mapping({"cache_dir": str(comma), "mesoscopic": sumo})
    backend = HybridTrafficBackend(HybridBackendConfig(cache_dir=str(tmp_path)))
    with pytest.raises(ValueError, match=r"the run's output directory.*" + refusal):
        backend.check_output_dir(comma)
    backend.check_output_dir(tmp_path)


@pytest.mark.parametrize("mesoscopic", [{"engine": "queue"}, {"enabled": False}])
def test_sumo_paths_with_a_comma_are_taken_where_no_sumo_reads_them(
    mesoscopic: dict[str, Any], tmp_path: Path
) -> None:
    """The queue model reads the network with sumolib, and netconvert builds
    it under relative names; with the mesoscopic model off nothing reads it:
    a comma does no harm, so nothing is refused (#3366)."""
    from autoware_carla_scenario.traffic.sumo.hybrid import (
        HybridBackendConfig,
        HybridTrafficBackend,
    )

    comma = tmp_path / "Doe, Jane"
    comma.mkdir()
    net = comma / "map.net.xml"
    net.touch()
    for options in (
        {"cache_dir": str(comma / "cache")},
        {"net_path": str(net)},
    ):
        config = HybridBackendConfig.from_mapping({**options, "mesoscopic": mesoscopic})
        HybridTrafficBackend(config).check_output_dir(comma)
    # The existing-file check stays.
    with pytest.raises(ValueError, match="must be an existing file"):
        HybridBackendConfig.from_mapping(
            {"net_path": str(comma / "none.net.xml"), "mesoscopic": mesoscopic}
        )


def test_the_hydra_group_builds_it() -> None:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples import conf as conf_package
    from autoware_carla_scenario.traffic import TrafficConfig

    conf_dir = str(Path(conf_package.__file__).parent.resolve())
    with initialize_config_dir(config_dir=conf_dir, version_base=None):
        cfg = compose(config_name="config", overrides=["traffic=hybrid"])
    container = OmegaConf.to_container(cfg.traffic, resolve=True)
    assert isinstance(container, dict)
    traffic = TrafficConfig.from_mapping({str(k): v for k, v in container.items()})
    backend = build_backend(traffic.backend, traffic.options, traffic.vehicles)
    assert backend.name == "hybrid"
    assert backend.describe()["mesoscopic"]["engine"] == "sumo"


@needs_sumo
def test_the_roads_locate_a_vehicle_and_place_it_back(grid: Path) -> None:
    import sumolib

    from autoware_carla_scenario.traffic.sumo.mesosim import MesoRoads

    roads = MesoRoads(sumolib.net.readNet(str(grid)))
    assert "A0B0" in roads.links and roads.links["A0B0"].lanes == 2
    # SUMO's frame: on A0B0, 50 m along, heading east (SUMO's 90 degrees).
    found = roads.locate(50.0, -1.6, 90.0)
    assert found is not None
    edge, offset = found
    assert edge == "A0B0" and offset == pytest.approx(50.0 - 10.0, abs=10.0)
    pose = roads.pose(edge, offset)
    assert pose.heading_deg == pytest.approx(90.0, abs=1.0)
    # Facing west there is the other carriageway, B0A0.
    found = roads.locate(50.0, 1.6, 270.0)
    assert found is not None and found[0] == "B0A0"
    # Against the traffic of both, or far off every road: nowhere.
    assert roads.locate(50.0, -1.6, 0.0) is None
    assert roads.locate(100.0, 100.0, 90.0) is None
    route = roads.route_on(["A0B0"], __import__("random").Random(1), edges=4)
    assert route[0] == "A0B0" and len(route) == 5
    net = sumolib.net.readNet(str(grid))
    for a, b in zip(route, route[1:]):
        assert net.getEdge(b) in net.getEdge(a).getOutgoing()


@needs_sumo
def test_a_vehicle_destroyed_elsewhere_neither_leaves_carla_nor_comes_back(
    make: Any, engine: str
) -> None:
    """A far vehicle the TrafficManager destroyed (another handle raises
    nothing and reads the origin; only ``is_alive`` says so) is forgotten:
    not moved into the mesoscopic model, to come back later as a live
    vehicle, nor counted where it was (#2245)."""
    run = make(engine=engine, micro_radius_m=60.0, meso_radius_m=80.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, 1.6, _EAST)
    backend.start(world, skip_actor_ids={ego.id})
    far = run.spawn(150.0, 1.6, _EAST)
    actor = backend.background_actors(world)[far]
    # Destroyed by the TrafficManager: out of the world, at the origin.
    world.actors.pop(actor.id)
    actor.is_alive = False
    actor.transform = carla.Transform(carla.Location(0.0, 0.0, 0.0), carla.Rotation())
    run.run(1.0)
    assert far not in backend.background_vehicles(world)
    assert far not in backend.background_actors(world)
    assert backend._meso is None or far not in backend._meso
    assert far not in backend._parked
    assert backend._level_changes == [0, 0]


@needs_sumo
def test_a_far_vehicle_leaves_carla_and_comes_back_near(make: Any, engine: str) -> None:
    run = make(engine=engine, micro_radius_m=60.0, meso_radius_m=80.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, 1.6, _EAST)  # at A0, the grid's corner
    backend.start(world, skip_actor_ids={ego.id})
    near = run.spawn(30.0, 1.6, _EAST)
    far = run.spawn(150.0, 1.6, _EAST)
    first = backend.background_actors(world)[far]
    assert first.autopilot
    run.run(1.0)

    # The far one is out of CARLA, still a background vehicle where the model
    # has it; the near one is not.
    assert set(backend.background_actors(world)) == {near}
    assert not first.is_alive and first.id not in world.actors
    where = backend.background_vehicles(world)
    assert set(where) == {near, far}
    x, y, z = where[far]
    # On its road's rightmost lane (the model has no lanes), 1.6 m or 4.8 m
    # south of the centre line.
    assert z is None and x == pytest.approx(150.0, abs=25.0) and 0.0 < y < 6.4
    census = backend.fidelity_census()
    assert census == {
        SimulationFidelity.MICROSCOPIC.value: 1,
        SimulationFidelity.MESOSCOPIC.value: 1,
    }
    assert backend.describe()["mesoscopic"]["to_mesoscopic"] == 1

    # The ego drives up to it: it comes back, as itself, on autopilot, at
    # the speed it was given.
    ego.transform = carla.Transform(
        carla.Location(x - 20.0, 1.6, 0.0), carla.Rotation(yaw=_EAST)
    )
    run.run(1.0)
    back = backend.background_actors(world)
    # (The near one, left behind, has gone the other way.)
    assert far in back and near not in back
    again = back[far]
    assert again is not first and again.is_alive and again.autopilot
    assert again.attributes["role_name"] == far
    assert again.type_id == "vehicle.tesla.model3"
    assert run.client.tm.desired[again.id] == pytest.approx(36.0)
    # Where the model had it, on its road, facing along it.
    assert 0.0 < again.transform.location.y < 6.4
    assert again.transform.rotation.yaw == pytest.approx(_EAST, abs=5.0)
    assert backend.describe()["mesoscopic"]["to_microscopic"] == 1


@needs_sumo
def test_a_released_vehicle_stays_in_carla_and_keeps_its_neighbours_there(
    make: Any,
) -> None:
    """A background vehicle released to an adversity is driven by the
    scenario: never sent out of CARLA (destroyed under the adversity), and a
    focus point that keeps the background traffic near it in CARLA, as the
    ``sumo`` backend's CARLA-driven vehicles are (#2592)."""
    run = make(engine="queue", micro_radius_m=60.0, meso_radius_m=80.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, 1.6, _EAST)
    backend.start(world, skip_actor_ids={ego.id})
    released = run.spawn(150.0, 1.6, _EAST, speed_kmh=5.0)
    neighbour = run.spawn(170.0, 1.6, _EAST, speed_kmh=5.0)
    far = run.spawn(150.0, -400.0, _EAST, speed_kmh=5.0)
    actor = backend.background_actors(world)[released]
    backend.release_actor(world, actor)
    run.run(1.0)
    actors = backend.background_actors(world)
    assert actors[released] is actor and actor.is_alive
    assert neighbour in actors
    # Nothing near the ego or the released vehicle: still out of CARLA.
    assert far not in actors and far in backend._parked
    assert backend._level_changes == [1, 0]


@needs_sumo
def test_out_of_carla_it_drives_on_along_the_roads(make: Any, engine: str) -> None:
    run = make(engine=engine, micro_radius_m=30.0, meso_radius_m=40.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, -400.0, _NORTH)  # by C2 at the far corner
    backend.start(world, skip_actor_ids={ego.id})
    handle = run.spawn(20.0, 1.6, _EAST)
    run.run(1.0)
    assert handle not in backend.background_actors(world)
    start = backend.background_vehicles(world)[handle]
    run.run(15.0)
    later = backend.background_vehicles(world)[handle]
    # Some 10 m/s for 15 s: well along, on whichever road it took.
    assert math.hypot(later[0] - start[0], later[1] - start[1]) > 50.0


@needs_sumo
def test_a_vehicle_with_no_room_in_carla_waits_out_of_it(make: Any) -> None:
    run = make(engine="queue", micro_radius_m=60.0, meso_radius_m=80.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, 1.6, _EAST)
    backend.start(world, skip_actor_ids={ego.id})
    handle = run.spawn(150.0, 1.6, _EAST, speed_kmh=5.0)
    run.run(1.0)
    assert handle not in backend.background_actors(world)
    world.blocked = True
    ego.transform = carla.Transform(carla.Location(130.0, 1.6, 0.0), carla.Rotation())
    run.run(1.0)
    assert handle not in backend.background_actors(world)
    assert handle in backend.background_vehicles(world)
    world.blocked = False
    run.run(1.0)
    assert handle in backend.background_actors(world)


@needs_sumo
def test_removing_a_vehicle_out_of_carla_removes_it(make: Any, engine: str) -> None:
    run = make(engine=engine, micro_radius_m=60.0, meso_radius_m=80.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, 1.6, _EAST)
    backend.start(world, skip_actor_ids={ego.id})
    handle = run.spawn(150.0, 1.6, _EAST)
    run.run(1.0)
    assert handle in backend.background_vehicles(world)
    backend.remove_background(world, handle)
    assert handle not in backend.background_vehicles(world)
    assert backend.fidelity_census()[SimulationFidelity.MESOSCOPIC.value] == 0
    backend.remove_background(world, handle)  # twice is harmless


@needs_sumo
def test_a_budget_keeps_only_the_nearest_in_carla(make: Any) -> None:
    run = make(engine="queue", micro_radius_m=500.0, max_microscopic=1)
    backend, world = run.backend, run.world
    ego = world.place(0.0, 1.6, _EAST)
    backend.start(world, skip_actor_ids={ego.id})
    near = run.spawn(30.0, 1.6, _EAST)
    run.spawn(120.0, 1.6, _EAST)
    run.run(1.0)
    assert set(backend.background_actors(world)) == {near}


@needs_sumo
def test_with_no_other_vehicle_nothing_changes_level(make: Any) -> None:
    run = make(engine="queue", micro_radius_m=30.0)
    backend, world = run.backend, run.world
    backend.start(world)
    handle = run.spawn(150.0, 1.6, _EAST)
    run.run(2.0)
    assert handle in backend.background_actors(world)


@needs_sumo
def test_mesoscopic_off_is_the_traffic_manager_alone(make: Any) -> None:
    run = make(enabled=False, micro_radius_m=30.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, 1.6, _EAST)
    backend.start(world, skip_actor_ids={ego.id})
    handle = run.spawn(150.0, 1.6, _EAST)
    run.run(2.0)
    assert handle in backend.background_actors(world)
    assert "mesoscopic" not in backend.describe()


@needs_sumo
def test_closing_forgets_the_vehicles_out_of_carla_and_stops_sumo(make: Any) -> None:
    run = make(engine="sumo", micro_radius_m=60.0, meso_radius_m=80.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, 1.6, _EAST)
    backend.start(world, skip_actor_ids={ego.id})
    run.spawn(150.0, 1.6, _EAST)
    run.run(1.0)
    process = backend._meso._process
    assert process.poll() is None
    backend.close()
    assert process.poll() is not None
    assert backend.background_vehicles(world) == {}
    backend.close()  # twice is harmless


@needs_sumo
def test_the_routes_draw_from_a_stream_of_their_own(make: Any) -> None:
    """Not Random(seed + 2), which was run seed + 2's TrafficManager draws
    (#2798): a stream of the run's seed (3, as make() prepares it) of its own."""
    import random

    from autoware_carla_scenario.seed import HYBRID_ROUTES_STREAM, derived_seed

    run = make(engine="queue")
    routes = run.backend._route_rng.getstate()
    assert routes == random.Random(derived_seed(3, HYBRID_ROUTES_STREAM)).getstate()
    assert routes != random.Random(3 + 2).getstate()


def test_a_missing_network_is_refused(tmp_path: Path) -> None:
    from autoware_carla_scenario.traffic import TrafficBackendUnavailable

    if not _HAS_SUMO:
        pytest.skip("the `sumo` extra is not installed")
    net = tmp_path / "none.net.xml"
    net.touch()
    backend = build_backend("hybrid", {"net_path": str(net)})
    # Gone since the config was checked.
    net.unlink()
    with pytest.raises(TrafficBackendUnavailable, match="does not exist"):
        backend.prepare(TrafficContext(client=_Client(), fixed_delta_seconds=STEP))  # type: ignore[arg-type]


@needs_sumo
def test_a_vehicle_comes_back_at_its_origin_not_its_box_centre(
    make: Any, engine: str
) -> None:
    """The model has a vehicle's box centre; spawned there, it came back a
    box offset (about a metre) ahead each time it changed level, and
    ``background_vehicles()`` gave its centre while out of CARLA but its
    origin in it (#2221)."""
    run = make(engine=engine, micro_radius_m=60.0, meso_radius_m=80.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, -400.0, _NORTH)  # far from everything
    backend.start(world, skip_actor_ids={ego.id})
    handle = run.spawn(150.0, 4.8, _EAST, speed_kmh=5.0)
    actor = backend.background_actors(world)[handle]
    actor.bounding_box.location = carla.Location(1.2, 0.0, 0.0)
    now = backend._now()
    assert backend._to_mesoscopic(world, handle, now)
    x, y, z = backend.background_vehicles(world)[handle]
    # Its origin, as one in CARLA is reported; the grid has no elevation.
    assert (x, y) == pytest.approx((150.0, 4.8), abs=1e-3)
    assert z is None
    assert backend._to_microscopic(world, handle, now)
    back = backend.background_actors(world)[handle]
    assert back is not actor
    location = back.transform.location
    assert (location.x, location.y) == pytest.approx((150.0, 4.8), abs=1e-3)


@needs_sumo
def test_the_lane_is_looked_up_at_the_height_of_the_road(
    make: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At z = 0, CARLA's lane lookup could pick the wrong level of a stacked
    road (#2221)."""
    import autoware_carla_scenario.traffic.traffic_manager as tm_module
    from autoware_carla_scenario.traffic.sumo.geometry import Pose2D

    run = make(engine="queue", micro_radius_m=60.0, meso_radius_m=80.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, -400.0, _NORTH)
    backend.start(world, skip_actor_ids={ego.id})
    handle = run.spawn(150.0, 4.8, _EAST, speed_kmh=5.0)
    now = backend._now()
    assert backend._to_mesoscopic(world, handle, now)
    roads = backend._roads
    monkeypatch.setattr(roads, "has_elevation", True)
    flat_pose = roads.pose

    def raised(edge: str, offset: float) -> Pose2D:
        pose = flat_pose(edge, offset)
        return Pose2D(pose.x, pose.y, 12.5, pose.heading_deg)

    monkeypatch.setattr(roads, "pose", raised)
    assert backend.background_vehicles(world)[handle][2] == pytest.approx(12.5)
    asked: list[Any] = []

    def on_lane(world: Any, transform: Any) -> Any:
        asked.append(transform)
        return _on_lane(world, transform)

    monkeypatch.setattr(tm_module, "_background_lane", on_lane)
    assert backend._to_microscopic(world, handle, now)
    (transform,) = asked
    assert transform.location.z == pytest.approx(12.5)


# Every per-vehicle draw the TrafficManager supports, spread so that each
# vehicle draws differently.
_DRAWN = VehicleParameters(
    speed_factor=Spread(1.0, 0.1),
    min_gap_m=Spread(3.0, 1.0),
    ignore_lights=Spread(0.2, 0.1),
    ignore_signs=Spread(0.2, 0.1),
    ignore_vehicles=Spread(0.2, 0.1),
    ignore_walkers=Spread(0.2, 0.1),
    random_lane_changes=Spread(0.2, 0.1),
)


def _drivers(
    make: Any,
    round_trip: bool,
    between: Optional[VehicleParameters] = None,
) -> list[tuple[dict[str, Any], float, float]]:
    """Three background vehicles, the first sent out of CARLA and back before
    the second is spawned if *round_trip*, and *between* (a run-wide
    override) given meanwhile: each one's TrafficManager settings, desired
    speed and quantile of the sight speed, as it is in CARLA at the end."""
    run = make(vehicles=_DRAWN, engine="queue", micro_radius_m=60.0, meso_radius_m=80.0)
    backend, world = run.backend, run.world
    ego = world.place(0.0, -400.0, _NORTH)  # far from everything
    backend.start(world, skip_actor_ids={ego.id})
    first = run.spawn(150.0, 4.8, _EAST, speed_kmh=30.0)
    second = run.spawn(250.0, 4.8, _EAST, speed_kmh=40.0)
    now = backend._now()
    if round_trip:
        assert backend._to_mesoscopic(world, first, now)
    if between is not None:
        backend.override_vehicle_parameters(world, between)
    if round_trip:
        assert backend._to_microscopic(world, first, now)
    third = run.spawn(150.0, 204.8, _EAST, speed_kmh=50.0)
    actors = backend.background_actors(world)
    tm = run.client.tm
    out = [
        (
            dict(tm.settings[actors[h].id]),
            tm.desired[actors[h].id],
            backend._quantiles[actors[h].id],
        )
        for h in (first, second, third)
    ]
    backend.close()
    # Closing forgets every draw kept, in CARLA or out of it.
    assert backend._records == {}
    assert backend._returning == {}
    assert backend._parked == {}
    return out


@needs_sumo
def test_a_vehicle_back_in_carla_keeps_its_draws_and_the_later_ones_theirs(
    make: Any,
) -> None:
    """Coming back, it drew anew from the run's stream and took a new quantile,
    so it changed driver and every vehicle after it drew differently (#2823)."""
    stayed = _drivers(make, round_trip=False)
    returned = _drivers(make, round_trip=True)
    assert returned == stayed
    settings, desired, _ = returned[0]
    # The draws are sent again, not left at the TrafficManager's defaults.
    assert {
        "vehicle_percentage_speed_difference",
        "distance_to_leading_vehicle",
        "ignore_lights_percentage",
        "ignore_signs_percentage",
        "ignore_vehicles_percentage",
        "ignore_walkers_percentage",
        "random_left_lanechange_percentage",
        "random_right_lanechange_percentage",
    } <= set(settings)
    assert desired == pytest.approx(30.0)  # its cap set after, as at its spawn
    # Three drivers, three different draws and quantiles.
    assert len({str(driver) for driver in stayed}) == 3


@needs_sumo
def test_an_override_while_out_of_carla_is_drawn_for_it_in_its_turn(
    make: Any,
) -> None:
    """A run-wide override draws for a vehicle out of CARLA too, in the order
    the vehicles were spawned: it comes back with that draw, and the others
    draw what they would have had it never left (#2823)."""
    override = VehicleParameters(min_gap_m=Spread(6.0, 1.0))
    stayed = _drivers(make, round_trip=False, between=override)
    returned = _drivers(make, round_trip=True, between=override)
    assert returned == stayed
    assert stayed != _drivers(make, round_trip=False)


def test_the_queue_engine_needs_no_sumo_binary(
    grid: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``prepare`` looked up SUMO's installation for ``engine: queue``,
    which never starts SUMO (#2221)."""
    from autoware_carla_scenario.traffic import TrafficBackendUnavailable
    from autoware_carla_scenario.traffic.sumo import hybrid as hybrid_module

    asked: list[str] = []

    def no_sumo(name: str) -> str:
        asked.append(name)
        raise TrafficBackendUnavailable("SUMO is not installed")

    monkeypatch.setattr(hybrid_module, "_binary", no_sumo)
    context = TrafficContext(
        client=_Client(),  # type: ignore[arg-type]
        world=_World(),  # type: ignore[arg-type]
        fixed_delta_seconds=STEP,
        random_seed=3,
        output_dir=tmp_path,
        file_stem="Hybrid",
    )
    queue = build_backend(
        "hybrid", {"net_path": str(grid), "mesoscopic": {"engine": "queue"}}
    )
    try:
        queue.prepare(context)
        assert asked == []
    finally:
        queue.close()
    sumo = build_backend(
        "hybrid", {"net_path": str(grid), "mesoscopic": {"engine": "sumo"}}
    )
    try:
        with pytest.raises(TrafficBackendUnavailable, match="not installed"):
            sumo.prepare(context)
        assert asked == ["sumo"]
    finally:
        sumo.close()


def test_a_registered_engine_holds_the_far_traffic(
    grid: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``mesoscopic.engine`` takes any registered engine, not only SUMO's: the
    hybrid backend builds its far traffic with it, and looks SUMO up only for
    an engine that says it runs one."""
    from autoware_carla_scenario.traffic import TrafficBackendUnavailable
    from autoware_carla_scenario.traffic.mesoscopic import MesoscopicTraffic
    from autoware_carla_scenario.traffic.mesoscopic_engines import (
        MesoscopicEngineRequest,
        register_mesoscopic_engine,
        unregister_mesoscopic_engine,
    )
    from autoware_carla_scenario.traffic.sumo import hybrid as hybrid_module

    asked: list[str] = []

    def no_sumo(name: str) -> str:
        asked.append(name)
        raise TrafficBackendUnavailable("SUMO is not installed")

    requests: list[MesoscopicEngineRequest] = []

    def engine(request: MesoscopicEngineRequest) -> MesoscopicTraffic:
        requests.append(request)
        return MesoscopicTraffic(request.links)

    monkeypatch.setattr(hybrid_module, "_binary", no_sumo)
    register_mesoscopic_engine("plugin_queue", engine)
    register_mesoscopic_engine("plugin_sumo", engine, needs_sumo=True)
    context = TrafficContext(
        client=_Client(),  # type: ignore[arg-type]
        world=_World(),  # type: ignore[arg-type]
        fixed_delta_seconds=STEP,
        random_seed=3,
        output_dir=tmp_path,
        file_stem="Hybrid",
    )
    try:
        backend = build_backend(
            "hybrid", {"net_path": str(grid), "mesoscopic": {"engine": "plugin_queue"}}
        )
        try:
            backend.prepare(context)
            assert asked == []
            assert len(requests) == 1 and requests[0].binary == ""
            assert requests[0].config.engine == "plugin_queue"
            assert requests[0].links and requests[0].seed == 3
            assert backend.describe()["mesoscopic"]["engine"] == "plugin_queue"
        finally:
            backend.close()
        backend = build_backend(
            "hybrid", {"net_path": str(grid), "mesoscopic": {"engine": "plugin_sumo"}}
        )
        try:
            with pytest.raises(TrafficBackendUnavailable, match="not installed"):
                backend.prepare(context)
            assert asked == ["sumo"] and len(requests) == 1
        finally:
            backend.close()
    finally:
        unregister_mesoscopic_engine("plugin_queue")
        unregister_mesoscopic_engine("plugin_sumo")


def test_a_sumo_binary_is_found_on_the_path_without_a_sumo_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic import TrafficBackendUnavailable
    from autoware_carla_scenario.traffic.sumo import network

    def no_home() -> Path:
        raise TrafficBackendUnavailable("SUMO is not installed")

    monkeypatch.setattr(network, "sumo_home", no_home)
    monkeypatch.setattr(
        network.shutil, "which", lambda name: str(tmp_path / "bin" / name)
    )
    assert network._binary("sumo") == str(tmp_path / "bin" / "sumo")
    monkeypatch.setattr(network.shutil, "which", lambda name: None)
    with pytest.raises(TrafficBackendUnavailable, match="SUMO's sumo was not found"):
        network._binary("sumo")
    # In SUMO's home first, where it is.
    home = tmp_path / "home"
    (home / "bin").mkdir(parents=True)
    (home / "bin" / "sumo").write_text("")
    monkeypatch.setattr(network, "sumo_home", lambda: home)
    assert network._binary("sumo") == str(home / "bin" / "sumo")
