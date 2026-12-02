"""Background traffic regions on the fixture map: vehicle lanelets only (#975).

A crosswalk, walkway or road shoulder has no vehicle successor, so the default
sink ("no successor") matched every one of them and removed a vehicle as it
drove over a crosswalk; the default source placed vehicles across the road.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Optional

import pytest
import yaml

from autoware_carla_scenario import TrafficSinkAction, TrafficSourceAction
from autoware_carla_scenario.actions.background_traffic import LaneletRegion
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.traffic import TrafficBackend

_ROOT = Path(__file__).resolve().parents[3]
_DATA = _ROOT / "data"
_CONFIG = (
    _ROOT
    / "autoware_carla_scenario"
    / "src"
    / "autoware_carla_scenario"
    / "examples"
    / "conf"
    / "config.yaml"
)
#: Subtypes no vehicle drives on.
_NOT_FOR_VEHICLES = {"crosswalk", "walkway", "road_shoulder", "stairs"}
#: A road lanelet a crosswalk crosses, which has a vehicle successor.
_THROUGH_ROAD = 31
#: A road lanelet with no successor: an end of the map's roads.
_DEAD_END = 124398


def _defaults() -> dict[str, Any]:
    return dict(yaml.safe_load(_CONFIG.read_text())["background_traffic"])


@pytest.fixture(scope="module")
def loaded_map() -> Iterator[MapManager]:
    """Load the fixture map once for this module."""
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(_DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm")
    yield manager
    MapManager._instance = saved


@pytest.fixture(autouse=True)
def _module_map(loaded_map: MapManager) -> None:
    """Keep this module's map in place for each test (conftest restores it)."""
    MapManager._instance = loaded_map


def _subtype(manager: MapManager, lanelet_id: int) -> str:
    attributes = manager.lanelet_map.laneletLayer[lanelet_id].attributes
    return str(attributes["subtype"]) if "subtype" in attributes else ""


class _Backend(TrafficBackend):
    name = "fake"

    def __init__(self) -> None:
        self.vehicles: dict[str, tuple[float, float, Optional[float]]] = {}
        self.removed: list[str] = []

    def spawn_background(
        self,
        world: Any,
        transform: Any,
        *,
        speed_kmh: float,
        blueprint: Optional[str] = None,
    ) -> Optional[str]:
        handle = f"bg{len(self.vehicles) + len(self.removed) + 1}"
        self.vehicles[handle] = (
            transform.location.x,
            transform.location.y,
            transform.location.z,
        )
        return handle

    def background_vehicles(
        self, world: Any
    ) -> dict[str, tuple[float, float, Optional[float]]]:
        return dict(self.vehicles)

    def remove_background(self, world: Any, handle: str) -> None:
        self.vehicles.pop(handle)
        self.removed.append(handle)


def _sink_with(x: float, y: float, z: float) -> tuple[TrafficSinkAction, _Backend]:
    sink = TrafficSinkAction(_defaults()["sink"]["constraints"])
    backend = _Backend()
    backend.vehicles["bg1"] = (x, y, z)
    sink.set_traffic_backend(backend)
    sink.execute(None)  # type: ignore[arg-type]
    return sink, backend


def _at(lanelet_id: int, s: float) -> tuple[float, float, float]:
    from autoware_carla_scenario.coordinate import Lanelet2Pose, to_carla_world

    pose = to_carla_world(Lanelet2Pose(lanelet_id=lanelet_id, s=s))
    return pose.x, pose.y, pose.z


class TestDefaultSink:
    def test_it_holds_no_lanelet_vehicles_do_not_drive_on(
        self, loaded_map: MapManager
    ) -> None:
        ids = LaneletRegion(_defaults()["sink"]["constraints"]).lanelet_ids
        assert ids
        assert {_subtype(loaded_map, i) for i in ids}.isdisjoint(_NOT_FOR_VEHICLES)

    def test_a_vehicle_crossing_a_crosswalk_is_not_removed(self) -> None:
        sink, backend = _sink_with(*_at(_THROUGH_ROAD, 15.0))
        assert backend.removed == []
        assert sink.removed == 0

    def test_a_vehicle_on_a_dead_end_road_is_removed(
        self, loaded_map: MapManager
    ) -> None:
        from autoware_carla_scenario.coordinate import lanelet_length

        assert _subtype(loaded_map, _DEAD_END) == "road"
        lanelet = loaded_map.lanelet_map.laneletLayer[_DEAD_END]
        assert list(loaded_map.routing_graph.following(lanelet)) == []
        sink, backend = _sink_with(*_at(_DEAD_END, lanelet_length(_DEAD_END) / 2))
        assert backend.removed == ["bg1"]
        assert sink.removed == 1


class TestDefaultSource:
    def test_its_region_holds_no_lanelet_vehicles_do_not_drive_on(
        self, loaded_map: MapManager
    ) -> None:
        ids = LaneletRegion(_defaults()["source"]["constraints"]).lanelet_ids
        assert ids
        assert {_subtype(loaded_map, i) for i in ids}.isdisjoint(_NOT_FOR_VEHICLES)

    def test_a_seeded_source_places_none_off_the_road(
        self, loaded_map: MapManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import autoware_carla_scenario.coordinate as coordinate

        picked: list[int] = []
        real = coordinate.to_carla_world

        def recording(pose: Any) -> Any:
            picked.append(int(pose.lanelet_id))
            return real(pose)

        monkeypatch.setattr(coordinate, "to_carla_world", recording)
        source = _defaults()["source"]
        action = TrafficSourceAction(
            source["constraints"], initial_vehicles=40, min_gap_m=1.0, seed=975
        )
        backend = _Backend()
        action.set_traffic_backend(backend)
        action.execute(None)  # type: ignore[arg-type]
        assert len(backend.vehicles) == 40
        assert {_subtype(loaded_map, i) for i in picked}.isdisjoint(_NOT_FOR_VEHICLES)


class TestStackedRegion:
    """A region's lanelet with another lanelet beneath it (#1586): lanelet 132
    runs over 552, about 6.8 m above it."""

    def _region(self) -> LaneletRegion:
        region = LaneletRegion(_defaults()["sink"]["constraints"])
        region._ids = [132]
        return region

    def _over(self, dz: float) -> tuple[float, float, float]:
        from autoware_carla_scenario.coordinate import lanelet_length

        x, y, z = _at(132, lanelet_length(132) / 2)
        return x, y, z + dz

    def test_a_vehicle_on_the_overpass_is_on_it(self, loaded_map: MapManager) -> None:
        assert self._region().contains(*self._over(0.0))

    def test_a_vehicle_beneath_it_is_not(self, loaded_map: MapManager) -> None:
        assert not self._region().contains(*self._over(-6.8))

    def test_without_its_height_it_is(self, loaded_map: MapManager) -> None:
        x, y, _z = self._over(-6.8)
        assert self._region().contains(x, y)

    def test_a_sink_on_the_overpass_leaves_the_road_beneath_alone(
        self, loaded_map: MapManager
    ) -> None:
        sink = TrafficSinkAction(_defaults()["sink"]["constraints"])
        sink._region._ids = [132]
        backend = _Backend()
        backend.vehicles["over"] = self._over(0.0)
        backend.vehicles["under"] = self._over(-6.8)
        sink.set_traffic_backend(backend)
        sink.execute(None)  # type: ignore[arg-type]
        assert backend.removed == ["over"]


def test_a_region_of_hydra_nodes_with_composites_matches_as_plain_dicts() -> None:
    # A run hands the sink its config as Hydra nodes: a composite's children
    # are a ListConfig, which the parser must take as a list (#1951).
    from omegaconf import OmegaConf

    plain = _defaults()["sink"]["constraints"]
    nodes = OmegaConf.create({"constraints": plain}).constraints
    assert any(c.get("type") == "not" for c in plain), "no composite to exercise"
    expected = LaneletRegion(plain).lanelet_ids
    assert expected
    assert LaneletRegion(list(nodes)).lanelet_ids == expected
    sink = TrafficSinkAction(nodes)
    assert sink._region.lanelet_ids == expected


class TestSourceOutsideSink:
    """The run's source places no vehicle where its sink removes one (#2765).

    The default source ("not a junction, at least 20 m") and sink ("no
    successor") both held a long dead-end road lanelet, so a vehicle the source
    placed there was removed on the sink's first tick.
    """

    @staticmethod
    def _registered(seed: int = 0) -> tuple[TrafficSourceAction, TrafficSinkAction]:
        import typesafe_carla.carla as carla
        from hydra import compose, initialize_config_dir

        from autoware_carla_scenario import BaseScenario, EgoConfig, SpawnTransform
        from autoware_carla_scenario.examples.run import add_background_traffic

        class _Scenario(BaseScenario):
            def setup(self) -> None: ...

            def is_done(self) -> bool:
                return True

        scenario = _Scenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0, y=0, z=0))
                ),
                vehicle_type="vehicle.mini.cooper",
            )
        )
        with initialize_config_dir(config_dir=str(_CONFIG.parent), version_base=None):
            cfg = compose(
                config_name="config",
                overrides=[
                    "background_traffic.enabled=true",
                    f"background_traffic.seed={seed}",
                ],
            )
        add_background_traffic(cfg, scenario)
        (source,) = scenario._init_actions
        (sink,) = [
            a for a in scenario._pre_tick_actions if isinstance(a, TrafficSinkAction)
        ]
        assert isinstance(source, TrafficSourceAction)
        return source, sink

    def test_the_default_source_and_sink_do_not_intersect(self) -> None:
        source, sink = self._registered()
        source_ids = set(source._region.lanelet_ids)
        assert source_ids
        assert sink._region.lanelet_ids
        assert source_ids.isdisjoint(sink._region.lanelet_ids)
        # Only the sink's lanelets are left out of the configured source.
        configured = LaneletRegion(_defaults()["source"]["constraints"]).lanelet_ids
        assert source_ids == set(configured) - set(sink._region.lanelet_ids)

    def test_the_sink_removes_none_the_source_placed_on_its_first_tick(
        self,
    ) -> None:
        placed = 0
        for seed in range(30):
            source, sink = self._registered(seed)
            backend = _Backend()
            source.set_traffic_backend(backend)
            source.execute(None)  # type: ignore[arg-type]
            placed += len(backend.vehicles)
            sink.set_traffic_backend(backend)
            sink.execute(None)  # type: ignore[arg-type]
            assert backend.removed == [], f"seed {seed}"
        assert placed

    def test_a_sink_that_does_not_overlap_leaves_the_seeded_draws_alone(
        self,
    ) -> None:
        import math

        from autoware_carla_scenario.coordinate import lanelet_length

        # One dead end as the sink, and as the source the default source's
        # lanelets more than 150 m from it: neither shares an id nor touches.
        sink = [{"type": "equals", "value": _DEAD_END}]
        sx, sy, _ = _at(_DEAD_END, lanelet_length(_DEAD_END) / 2)
        far = [
            lanelet_id
            for lanelet_id in LaneletRegion(
                _defaults()["source"]["constraints"]
            ).lanelet_ids
            if all(
                math.hypot(x - sx, y - sy) > 150.0
                for x, y, _ in (
                    _at(lanelet_id, s) for s in (0.0, lanelet_length(lanelet_id))
                )
            )
        ]
        assert len(far) > 20
        configured = [{"type": "in_set", "values": far}]
        placed = []
        for avoid in (None, sink):
            action = TrafficSourceAction(
                configured, initial_vehicles=20, min_gap_m=20.0, seed=2765, avoid=avoid
            )
            backend = _Backend()
            action.set_traffic_backend(backend)
            action.execute(None)  # type: ignore[arg-type]
            placed.append((action._region.lanelet_ids, backend.vehicles))
        assert placed[0][0] == far
        assert len(placed[0][1]) == 20
        assert placed[0] == placed[1]

    def test_empty_constraints_are_refused_even_with_something_to_avoid(
        self,
    ) -> None:
        # With avoid the region's list is never empty: [] took every road
        # lanelet but the sink's, where the contract refuses it (#2191).
        with pytest.raises(ValueError, match="at least one constraint"):
            TrafficSourceAction([], avoid=_defaults()["sink"]["constraints"])

    def test_an_empty_avoided_region_is_not_warned_about(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A map with no dead ends: the sink says so itself, once.
        nothing = [{"type": "in_set", "values": [-1]}]
        action = TrafficSourceAction(
            _defaults()["source"]["constraints"],
            initial_vehicles=1,
            seed=0,
            avoid=nothing,
            label="bg",
        )
        backend = _Backend()
        action.set_traffic_backend(backend)
        with caplog.at_level("WARNING"):
            action.execute(None)  # type: ignore[arg-type]
        assert len(backend.vehicles) == 1
        assert caplog.records == []

    def test_a_source_wholly_inside_what_it_avoids_places_none_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sink = _defaults()["sink"]["constraints"]
        action = TrafficSourceAction(sink, initial_vehicles=5, seed=0, avoid=sink)
        backend = _Backend()
        action.set_traffic_backend(backend)
        with caplog.at_level("WARNING"):
            action.execute(None)  # type: ignore[arg-type]
        assert backend.vehicles == {}
        assert "TrafficSourceAction 'traffic_source': the constraints match no" in (
            caplog.text
        )

    @pytest.mark.parametrize("avoid", [None, []])
    def test_nothing_to_avoid_leaves_the_source_as_configured(
        self, avoid: Optional[list[Any]]
    ) -> None:
        configured = _defaults()["source"]["constraints"]
        action = TrafficSourceAction(configured, avoid=avoid)
        assert action._avoid is None
        assert action._region.lanelet_ids == LaneletRegion(configured).lanelet_ids
