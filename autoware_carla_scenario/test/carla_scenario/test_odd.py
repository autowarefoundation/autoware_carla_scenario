"""ODDs: the model, the probes, the OpenODD reader, the registry and the CLI."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from openodd import registry as openodd_registry

from autoware_carla_scenario.constants import EGO_ROLE_NAME
from autoware_carla_scenario.coverage import (
    COVERAGE_SCHEMA,
    CoverageCollector,
    merge_coverage,
)
from autoware_carla_scenario.odd import (
    OddAttribute,
    OddDefinition,
    OddModule,
    all_of,
    any_of,
    default_odd,
    module_holds,
    probes,
    register_odd,
    reset_probes,
    resolve_odd,
)
from autoware_carla_scenario.odd import registry as odd_registry
from autoware_carla_scenario.odd.backend import BUILT_IN_PROBES, CARLA_BACKEND
from autoware_carla_scenario.odd.cli import main as odd_main
from autoware_carla_scenario.odd.openodd import (
    OpenOddError,
    load_odd_binding,
    load_openodd,
)
from autoware_carla_scenario.odd.probes import (
    illumination_level,
    intensity_level,
    traffic_density_level,
)
from autoware_carla_scenario.odd.registry import odd_builder
from autoware_carla_scenario.odd.traffic_probes import TRAFFIC_PROBES
from autoware_carla_scenario.odd.traffic_ranges import _PREFIX
from autoware_carla_scenario.odd.units import UnitError, convert

from ._fake_world import ActorsById, FakeActorList


def _attr(name: str = "x", **kw: Any) -> OddAttribute:
    return OddAttribute(name, lambda world: world.values.get(name), **kw)


class _World(SimpleNamespace):
    """A world whose probes (made by :func:`_attr`) read ``values``."""


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


class TestUnits:
    def test_conversions(self) -> None:
        assert convert(36.0, "km/h", "m/s") == pytest.approx(10.0)
        assert convert(10.0, "m/s", "kph") == pytest.approx(36.0)
        assert convert(1.0, "km", "m") == 1000.0
        assert convert(50.0, "ms", "s") == pytest.approx(0.05)

    def test_no_unit_on_either_side_is_no_conversion(self) -> None:
        assert convert(3.0, "", "km/h") == 3.0
        assert convert(3.0, "m/s", "") == 3.0
        assert convert(3.0, "furlong", "furlong") == 3.0

    def test_mismatched_or_unknown_units_are_refused(self) -> None:
        with pytest.raises(UnitError, match="cannot convert"):
            convert(1.0, "m", "s")
        with pytest.raises(UnitError, match="unknown unit"):
            convert(1.0, "furlong", "m")


# ---------------------------------------------------------------------------
# Conditions, modules, the ODD
# ---------------------------------------------------------------------------


class TestConditions:
    def test_intervals_include_and_exclude_their_bounds(self) -> None:
        x = _attr(range=(0, 100), every=10)
        values = lambda v: {"x": v}  # noqa: E731
        assert x.between(10, 20).evaluate(values(10), {}) is True
        assert x.between(10, 20).evaluate(values(20), {}) is True
        assert x.greater_than(10).evaluate(values(10), {}) is False
        assert x.at_least(10).evaluate(values(10), {}) is True
        assert x.less_than(10).evaluate(values(10), {}) is False
        assert x.at_most(10).evaluate(values(10), {}) is True

    def test_is_in_compares_labels(self) -> None:
        location = _attr("loc", values=["urban", "nonurban"])
        assert location.is_in(["urban"]).evaluate({"loc": "urban"}, {}) is True
        assert location.is_in(["urban"]).evaluate({"loc": "nonurban"}, {}) is False
        flag = _attr("flag", values=[False, True])
        assert flag.equals(True).evaluate({"flag": True}, {}) is True

    def test_an_unknown_value_is_unknown_not_false(self) -> None:
        x = _attr(range=(0, 10), every=1)
        assert x.at_least(1).evaluate({"x": None}, {}) is None
        y = _attr("y", values=[1])
        # Unknown and false is false; unknown or true is true.
        both = all_of([x.at_least(1), y.equals(2)])
        assert both.evaluate({"x": None, "y": 1}, {}) is False
        either = any_of([x.at_least(1), y.equals(1)])
        assert either.evaluate({"x": None, "y": 1}, {}) is True


class TestModulesAndOdd:
    def _odd(self, **kw: Any) -> tuple[OddDefinition, dict[str, OddAttribute]]:
        a = {
            "speed": _attr("speed", unit="km/h", buckets=[0, 30, 60, 90]),
            "loc": _attr("loc", values=["urban", "nonurban"]),
            "rain": _attr("rain", values=["none", "light", "heavy"]),
        }
        modules = [
            OddModule(
                "roads",
                include_and=[a["loc"].is_in(["urban"]), a["speed"].less_than(60)],
            ),
            OddModule(
                "weather", exclude_or=[a["rain"].is_in(["heavy"])], labels=["ok"]
            ),
            OddModule("never", include_and=[a["speed"].at_least(1000)], active=False),
        ]
        return OddDefinition("t", list(a.values()), modules, **kw), a

    def test_unreferenced_active_modules_are_the_roots(self) -> None:
        odd, _ = self._odd()
        assert odd.roots == ["roads", "weather", "never"]  # "never" is inactive
        inside = {"speed": 40, "loc": "urban", "rain": "none"}
        assert odd.evaluate(inside).inside is True
        assert odd.evaluate({**inside, "rain": "heavy"}).inside is False
        assert odd.evaluate({**inside, "speed": 70}).inside is False

    def test_a_missing_value_does_not_put_a_situation_outside(self) -> None:
        # OpenODD's missing-value semantics: open world unless required.
        odd, _ = self._odd()
        verdict = odd.evaluate({"speed": 40, "loc": "urban", "rain": None})
        assert verdict.inside is True
        assert verdict.assumed is True
        assert verdict.modules == {"roads": True, "weather": None, "never": "inactive"}
        settled = odd.evaluate({"speed": 70, "loc": "urban", "rain": None})
        assert settled.inside is False and settled.assumed is False

    def test_unknown_makes_a_value_required(self) -> None:
        rain = _attr("rain", values=["none", "heavy"])
        odd = OddDefinition(
            "t", [rain], [OddModule("m", exclude_or=[rain.is_unknown()])]
        )
        assert odd.evaluate({"rain": None}).inside is False
        assert odd.evaluate({"rain": "none"}).inside is True

    def test_a_root_module_decides_and_labels_refer_to_modules(self) -> None:
        odd, a = self._odd()
        root = OddModule(
            "root", include_and=[module_holds("roads"), module_holds("ok")]
        )
        odd = OddDefinition("t", odd.attributes, [*odd.modules, root], roots=["root"])
        assert odd.roots == ["root"]
        inside = {"speed": 40, "loc": "urban", "rain": "none"}
        assert odd.evaluate(inside).inside is True
        assert odd.evaluate({**inside, "rain": "heavy"}).inside is False

    def test_a_reference_counts_a_module_out_of_the_roots(self) -> None:
        odd, a = self._odd()
        root = OddModule("root", exclude_or=[module_holds("ok", False)])
        odd = OddDefinition("t", odd.attributes, [*odd.modules, root])
        # weather is referenced via its label; "never" is inactive, so ignored.
        assert odd.roots == ["roads", "never", "root"]

    def test_a_condition_on_an_inactive_module_is_satisfied(self) -> None:
        odd, a = self._odd()
        for holds in (True, False):
            root = OddModule("root", include_and=[module_holds("never", holds)])
            with_root = OddDefinition(
                "t", odd.attributes, [*odd.modules, root], roots=["root"]
            )
            assert with_root.evaluate({"speed": 5}).inside is True

    def test_without_modules_everything_is_inside(self) -> None:
        odd = OddDefinition("t", [_attr(values=[1])])
        assert odd.evaluate({}).inside is True

    def test_buckets_outside_the_odd(self) -> None:
        odd, a = self._odd()
        assert odd.outside_buckets(a["speed"]) == ["[60, 90]"]
        assert odd.outside_buckets(a["loc"]) == ["nonurban"]
        assert odd.outside_buckets(a["rain"]) == ["heavy"]
        assert [i.name for i in odd.cover_items()] == [
            "odd.speed",
            "odd.loc",
            "odd.rain",
        ]

    def test_a_module_the_odd_excludes_rules_its_leaves_out(self) -> None:
        rain = _attr("rain", values=["none", "light", "heavy"])
        odd = OddDefinition(
            "t",
            [rain],
            [
                OddModule("bad_weather", include_or=[rain.is_in(["heavy"])]),
                OddModule("root", exclude_or=[module_holds("bad_weather")]),
            ],
        )
        assert odd.roots == ["root"]
        assert odd.outside_buckets(rain) == ["heavy"]

    def test_a_bucket_partly_inside_stays_a_target(self) -> None:
        speed = _attr("speed", buckets=[0, 30, 60, 90])
        odd = OddDefinition(
            "t", [speed], [OddModule("m", include_and=[speed.at_most(60)])]
        )
        # [60, 90] holds 60, which is inside.
        assert odd.outside_buckets(speed) == []
        odd = OddDefinition(
            "t",
            [speed],
            [OddModule("m", include_or=[speed.less_than(30), speed.greater_than(60)])],
        )
        assert odd.outside_buckets(speed) == ["[30, 60)"]

    def test_a_condition_across_attributes_rules_out_no_bucket(self) -> None:
        a = _attr("a", values=[1, 2])
        b = _attr("b", values=[1, 2])
        odd = OddDefinition(
            "t",
            [a, b],
            [OddModule("m", include_and=[any_of([a.equals(1), b.equals(1)])])],
        )
        assert odd.outside_buckets(a) == [] and odd.outside_buckets(b) == []

    def test_an_unrequired_module_rules_out_no_bucket(self) -> None:
        odd, a = self._odd(roots=["roads"])
        assert odd.outside_buckets(a["rain"]) == []

    def test_a_module_has_one_include_and_one_exclude_section(self) -> None:
        x = _attr(values=[1])
        with pytest.raises(ValueError, match="one include section"):
            OddModule("m", include_and=[x.equals(1)], include_or=[x.equals(1)])
        with pytest.raises(ValueError, match="one exclude section"):
            OddModule("m", exclude_and=[x.equals(1)], exclude_or=[x.equals(1)])

    @pytest.mark.parametrize(
        ("build", "message"),
        [
            (
                lambda a: [OddModule("m"), OddModule("m")],
                "modules named more than once",
            ),
            (
                lambda a: [OddModule("m", include_and=[module_holds("nope")])],
                "neither a module nor a label",
            ),
            (
                lambda a: [
                    OddModule("p", include_and=[module_holds("q")]),
                    OddModule("q", include_and=[module_holds("p")]),
                ],
                "refer to each other",
            ),
            (
                lambda a: [
                    OddModule("m", include_and=[_attr("other", values=[1]).equals(1)])
                ],
                "not one of the ODD's attributes",
            ),
            (
                lambda a: [OddModule("m", labels=["x"])],
                "also a module's or an attribute's name",
            ),
        ],
    )
    def test_an_ill_formed_odd_is_refused(self, build: Any, message: str) -> None:
        x = _attr(values=[1])
        with pytest.raises(ValueError, match=message):
            OddDefinition("t", [x], build(x))

    def test_a_missing_root_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no root module"):
            OddDefinition("t", [_attr(values=[1])], roots=["nope"])


# ---------------------------------------------------------------------------
# The collector and the report, with an ODD
# ---------------------------------------------------------------------------


def _speed_odd() -> OddDefinition:
    speed = _attr("speed", unit="km/h", buckets=[0, 30, 60, 90])
    hidden = _attr("hidden")  # monitored, no buckets
    return OddDefinition(
        "speed_odd",
        [speed, hidden],
        [
            OddModule("slow", include_and=[speed.less_than(60)]),
            OddModule("visible", exclude_or=[hidden.equals(True)]),
        ],
    )


def _drive(speeds: list[Any], hidden: Any = False) -> dict[str, Any]:
    collector = CoverageCollector([], odd=_speed_odd())
    collector.start(_World(values={}), 0.0)
    for i, speed in enumerate(speeds, start=1):
        collector.tick(_World(values={"speed": speed, "hidden": hidden}), i * 0.5)
    collector.end(_World(values={}), len(speeds) * 0.5)
    return collector.to_dict("S")


class TestCollectorWithOdd:
    def test_each_tick_is_judged_inside_assumed_or_outside(self) -> None:
        doc = _drive([10, 70, 80, 20, None, 75])
        odd = doc["odd"]
        assert odd["name"] == "speed_odd"
        assert odd["roots"] == ["slow", "visible"]
        assert odd["ticks"] == {"inside": 2, "assumed": 1, "outside": 3}
        assert odd["seconds"] == {"inside": 1.0, "assumed": 0.5, "outside": 1.5}
        assert odd["module_ticks"]["slow"] == {"failed_ticks": 3, "missing_ticks": 1}
        assert odd["out_intervals"] == [[0.5, 1.5], [2.5, 3.0]]
        assert odd["unmeasured"] == ["hidden"]

    def test_attributes_without_buckets_are_read_for_the_verdict(self) -> None:
        doc = _drive([10], hidden=True)
        assert doc["odd"]["ticks"]["outside"] == 1
        assert [i["name"] for i in doc["items"]] == ["odd.speed"]

    def test_the_odd_attributes_are_items_with_their_outside_buckets(self) -> None:
        (item,) = _drive([10])["items"]
        assert item["outside_odd"] == ["[60, 90]"]
        assert item["group"] == "odd"
        assert item["attribute"] == "speed" and item["amount"] == "hits"

    def test_each_tick_is_counted_in_its_cell(self) -> None:
        doc = _drive([10, 70, 80, 20, None, 75, 200])
        cells = doc["odd"]["cells"]
        assert cells["attributes"] == ["speed"]  # hidden has no buckets
        # Most ticks first, ties by label; the world has no ego, so no metres.
        assert cells["rows"] == [
            [["[60, 90]"], 3, 1.5, 0.0],
            [["[0, 30)"], 2, 1.0, 0.0],
            [["<above>"], 1, 0.5, 0.0],
            [["<missing>"], 1, 0.5, 0.0],
        ]
        by_cell = {r[0][0]: r[1] for r in cells["rows"]}
        (item,) = doc["items"]
        assert all(by_cell.get(b, 0) == n for b, n in item["hits"].items())
        assert doc["odd"]["samples"]["rows"]  # the samples stay

    def test_a_coverage_file_says_what_wrote_it(self) -> None:
        import openodd

        doc = _drive([10])
        assert doc["generator"]["openodd"] == openodd.__version__
        assert doc["generator"]["framework"].startswith("autoware-carla-scenario==")


class TestReportWithOdd:
    def test_buckets_outside_the_odd_are_not_targets(self) -> None:
        report = merge_coverage([_drive([10, 40]), _drive([70])])
        (entry,) = report.entries
        assert entry.targets == ["[0, 30)", "[30, 60)"]
        assert entry.grade == 1.0
        assert entry.holes == []

    def test_exposure_is_merged_per_odd(self) -> None:
        report = merge_coverage([_drive([10, 70]), _drive([10, None])])
        exposure = report.odds["speed_odd"]
        assert exposure.runs == 2
        assert exposure.runs_outside == 1
        assert exposure.ticks == {"inside": 2, "assumed": 1, "outside": 1}
        markdown = report.to_markdown()
        assert "## ODD: speed_odd" in markdown
        assert "Runs: 2, of which left the ODD: 1" in markdown
        assert "Inside only because values were missing: 0.5 s" in markdown
        assert "(outside ODD, reached)" in markdown
        assert "Monitored but not covered (no buckets): hidden" in markdown
        assert report.to_dict()["odds"]["speed_odd"]["runs_outside"] == 1

    def test_a_cross_cell_with_an_outside_bucket_is_not_a_target(self) -> None:
        from autoware_carla_scenario.coverage import CrossItem

        odd = _speed_odd()
        speed_item = odd.cover_items()[0]
        other = _attr("o", values=[1, 2]).item
        assert other is not None
        collector = CoverageCollector(
            [other], [CrossItem("c", [speed_item, other])], odd=odd
        )
        collector.tick(_World(values={"speed": 10, "o": 1, "hidden": False}), 0.5)
        report = merge_coverage([collector.to_dict("S")])
        cross = next(e for e in report.entries if e.kind == "cross")
        assert len(cross.targets) == 4  # 2 inside speed buckets x 2
        assert cross.covered == ["[0, 30) / 1"]


# ---------------------------------------------------------------------------
# Probes and the default ODD
# ---------------------------------------------------------------------------


class _Vec(SimpleNamespace):
    pass


class _Actor:
    def __init__(
        self,
        actor_id: int,
        type_id: str,
        role: str = "",
        at: tuple[float, float] = (0.0, 0.0),
        speed_mps: float = 0.0,
        speed_limit: float = 0.0,
    ) -> None:
        self.id = actor_id
        self.is_alive = True
        self.type_id = type_id
        self.attributes = {"role_name": role}
        self._at = _Vec(x=at[0], y=at[1], z=0.0)
        self._v = _Vec(x=speed_mps, y=0.0, z=0.0)
        self._limit = speed_limit

    def get_location(self) -> _Vec:
        return self._at

    def get_velocity(self) -> _Vec:
        return self._v

    def get_speed_limit(self) -> float:
        return self._limit

    def get_transform(self) -> Any:
        raise RuntimeError("no Lanelet2 map in this test")


class _Lane:
    def __init__(self, lane_id: int) -> None:
        self.lane_id = lane_id
        self.lane_type = 2  # carla.LaneType.Driving, an int in typesafe_carla
        self.road_id, self.section_id = 1, 0
        self.is_junction = False
        self._left: Any = None
        self._right: Any = None

    def get_left_lane(self) -> Any:
        return self._left

    def get_right_lane(self) -> Any:
        return self._right


class _OddWorld(ActorsById):
    def __init__(self, actors: list[_Actor], waypoint: Any, weather: Any) -> None:
        self._actors = actors
        self._waypoint = waypoint
        self._weather = weather
        self.frame = 1
        self.map_fetches = 0

    def get_snapshot(self) -> Any:
        return SimpleNamespace(frame=self.frame)

    def get_actors(self) -> FakeActorList:
        return FakeActorList(self._actors)

    def get_map(self) -> Any:
        self.map_fetches += 1
        return SimpleNamespace(get_waypoint=lambda loc: self._waypoint)

    def get_weather(self) -> Any:
        if self._weather is None:
            raise RuntimeError("no weather on this server")
        return self._weather


def _odd_world(weather: Any = "default") -> _OddWorld:
    ego = _Actor(1, "vehicle.ego", str(EGO_ROLE_NAME), speed_mps=10.0, speed_limit=50)
    actors = [
        ego,
        _Actor(2, "vehicle.a", at=(10.0, 0.0)),
        _Actor(3, "vehicle.b", at=(500.0, 0.0)),
        _Actor(4, "walker.pedestrian.0001", at=(5.0, 5.0)),
    ]
    # Two lanes in the ego's direction, one the other way.
    own = _Lane(-1)
    own._left = _Lane(1)
    own._right = _Lane(-2)
    if weather == "default":
        weather = SimpleNamespace(
            sun_altitude_angle=45.0,
            sun_azimuth_angle=90.0,
            precipitation=50.0,
            fog_density=0.0,
            cloudiness=75.0,
            wetness=30.0,
            precipitation_deposits=0.0,
        )
    return _OddWorld(actors, own, weather)


@pytest.fixture(autouse=True)
def _fresh_probes() -> Any:
    # No Lanelet2 map: these worlds' probes read the CARLA waypoint.
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    saved = MapManager._instance
    MapManager._instance = None
    reset_probes()
    yield
    reset_probes()
    MapManager._instance = saved


def _hits(world: Any, odd: OddDefinition | None = None) -> dict[str, list[str]]:
    collector = CoverageCollector([], odd=odd or default_odd())
    collector.tick(world, 0.05)
    return {
        i["name"]: [b for b, n in i["hits"].items() if n]
        for i in collector.to_dict("S")["items"]
    }


SE = "odd.scenery_elements.scenery_elements.scenery_element"
EC = "odd.environment_conditions.environment_conditions"


class TestProbes:
    def test_levels(self) -> None:
        assert [
            illumination_level(a) for a in (45, 5, -3, -30)
        ] == probes.ILLUMINATION_LEVELS
        assert [intensity_level(i) for i in (0, 10, 50, 90)] == probes.INTENSITY_LEVELS
        assert [
            traffic_density_level(n) for n in (0, 2, 5, 6)
        ] == probes.TRAFFIC_DENSITY_LEVELS

    def test_the_default_odd_reads_the_world(self) -> None:
        assert _hits(_odd_world()) == {
            # Outside a junction: no junction type to hit.
            "odd.scenery_elements.scenery_elements.scenery_element.drivable_area_geometry.junctions.intersection.junction_type": [],
            "odd.scenery.location": [],
            f"{SE}.road_infrastructure.road_type": [],
            f"{SE}.road_infrastructure.speed_limit": ["[50, 60)"],
            f"{SE}.lane_infrastructure.detailed_lane_structure.through_lanes.lane_count": [
                "2"
            ],
            f"{SE}.zones_and_areas.area.drivable_area_type": [],
            # Off the sun.
            f"{EC}.illumination.time_of_day": ["day"],
            # What the run was set to: this world's run named no condition,
            # whatever CARLA's precipitation.
            f"{EC}.weather.rain.rainfall_rate": [],
            f"{EC}.weather.rain.rain_intensity": [],
            f"{EC}.weather.fog.fog_visibility_range": [],
            f"{EC}.weather.fog.fog_level": [],
            f"{EC}.weather.wind.wind_speed": [],
            f"{EC}.weather.wind.wind_intensity": [],
            # Off CARLA's clouds and the road's water.
            f"{EC}.illumination.cloudiness": ["overcast"],
            f"{SE}.drivable_area_surface.road_surface_condition": ["wet"],
            "odd.ego_vehicle.ego_vehicle.velocity": ["[35, 45)"],
            "odd.dynamic.nearby_vehicle_count": ["[1, 3)"],
            "odd.dynamic.pedestrian_nearby": ["true"],
        }

    def test_a_sidewalk_beside_the_road_is_not_a_lane(self) -> None:
        import typesafe_carla.carla as carla

        world = _odd_world()
        sidewalk = _Lane(-3)
        sidewalk.lane_type = int(carla.LaneType.Sidewalk)
        world._waypoint._right._right = sidewalk
        assert probes.lane_count(world) == 2  # type: ignore[arg-type]

    def test_what_carla_cannot_bring_about_is_declared_and_not_measured(self) -> None:
        names = {a.name: a.source[0] for a in default_odd().attributes}
        ec = EC.removeprefix("odd.")
        for concept in (
            f"{ec}.weather.snow.snowfall_rate",
            f"{ec}.weather.snow.snow_intensity",
            f"{ec}.temperature",
        ):
            assert names[concept] == "missing", concept
        assert f"{EC}.temperature" not in _hits(_odd_world())

    def test_lanelet_tags_come_first_when_a_map_is_loaded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            probes,
            "_lanelet_tags",
            lambda world: {"location": "urban", "subtype": "road", "speed_limit": "40"},
        )
        hits = _hits(_odd_world())
        assert hits["odd.scenery.location"] == ["urban"]
        # A road is a lane; Lanelet2 tells no local road from a primary one.
        assert hits[f"{SE}.zones_and_areas.area.drivable_area_type"] == ["lane"]
        assert hits[f"{SE}.road_infrastructure.road_type"] == []
        assert hits[f"{SE}.road_infrastructure.speed_limit"] == ["[40, 50)"]

    @pytest.mark.parametrize("tag", ["nan", "inf", "0", "-5"])
    def test_a_bad_speed_limit_tag_falls_back_to_carla(
        self, tag: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A tag that is not a finite number above 0 reads as no tag (#1798):
        # CARLA's 50 km/h, never the tag, and no NaN in the output.
        monkeypatch.setattr(probes, "_lanelet_tags", lambda world: {"speed_limit": tag})
        world = _odd_world()
        assert probes.lanelet_speed_limit_kph(world) is None
        assert probes.speed_limit_kph(world) == 50.0
        collector = CoverageCollector([], odd=default_odd())
        collector.tick(world, 0.05)
        out = collector.to_dict("S")
        hits = {i["name"]: [b for b, n in i["hits"].items() if n] for i in out["items"]}
        assert hits[f"{SE}.road_infrastructure.speed_limit"] == ["[50, 60)"]
        json.dumps(out, allow_nan=False)

    @pytest.mark.parametrize(
        ("key", "field", "value", "raw", "item"),
        [
            ("rainfall_rate_mm_h", "precipitation", 0.0, 80.0, "rain.rainfall_rate"),
            ("rainfall_rate_mm_h", "precipitation", 5.0, 0.0, "rain.rain_intensity"),
            (
                "fog_visibility_range_m",
                "fog_density",
                800.0,
                90.0,
                "fog.fog_visibility_range",
            ),
            ("wind_speed_kmh", "wind_intensity", 0.0, 90.0, "wind.wind_speed"),
        ],
    )
    def test_coverage_stops_measuring_a_condition_a_carla_field_renders_anew(
        self, key: str, field: str, value: float, raw: float, item: str
    ) -> None:
        """A run set to a condition, then an action that sets the CARLA
        field rendering it and names none: the ticks after it are counted in
        none of the condition's buckets, not the stale one (#3662)."""
        from unittest.mock import MagicMock

        import typesafe_carla.carla as carla

        from autoware_carla_scenario import EnvironmentAction
        from autoware_carla_scenario.actions.environment import (
            forget_weather_conditions,
        )

        forget_weather_conditions()
        world = _odd_world()
        # The action acts on a world of the same episode as the one measured.
        acted = MagicMock()
        acted.get_weather.return_value = carla.WeatherParameters()
        acted.id = world.id
        name = f"{EC}.weather.{item}"
        try:
            EnvironmentAction(**dict[str, Any]({key: value})).execute(acted)
            collector = CoverageCollector([], odd=default_odd())
            collector.tick(world, 0.05)
            before = {
                i["name"]: dict(i["hits"]) for i in collector.to_dict("S")["items"]
            }
            assert sum(before[name].values()) == 1
            EnvironmentAction(**dict[str, Any]({field: raw})).execute(acted)
            world.frame = 2
            collector.tick(world, 0.1)
            after = {i["name"]: i for i in collector.to_dict("S")["items"]}
            assert after[name]["hits"] == before[name]
            # A condition named with its field is measured again.
            EnvironmentAction(**dict[str, Any]({field: raw, key: value})).execute(acted)
            world.frame = 3
            collector.tick(world, 0.15)
            hits = {i["name"]: i["hits"] for i in collector.to_dict("S")["items"]}
            assert sum(hits[name].values()) == 2
        finally:
            forget_weather_conditions()

    def test_a_server_without_weather_leaves_the_weather_unknown(self) -> None:
        collector = CoverageCollector([], odd=default_odd())
        collector.tick(_odd_world(weather=None), 0.05)
        samples = {i["name"]: i["samples"] for i in collector.to_dict("S")["items"]}
        assert samples[f"{EC}.illumination.time_of_day"] == 0
        assert samples["odd.ego_vehicle.ego_vehicle.velocity"] == 1

    def test_without_an_ego_nothing_is_sampled(self) -> None:
        collector = CoverageCollector([], odd=default_odd())
        collector.tick(_OddWorld([], None, None), 0.05)
        assert all(i["samples"] == 0 for i in collector.to_dict("S")["items"])

    def test_a_read_is_kept_for_the_frame_even_when_it_fails(self) -> None:
        # The weather is asked once per frame, a server without it included:
        # the failed read is kept (as None) until the world moves on.
        world = _odd_world(weather=None)
        asked: list[int] = []

        def get_weather() -> Any:
            asked.append(world.frame)
            raise RuntimeError("no weather on this server")

        world.get_weather = get_weather  # type: ignore[method-assign]
        assert probes.rain(world) is None
        assert probes.fog(world) is None
        assert asked == [1]
        world.frame = 2
        assert probes.illumination(world) is None
        assert asked == [1, 2]

    def test_each_map_decided_probe_reads_a_lanelet_too(self) -> None:
        map_decided: tuple[Any, ...] = (
            probes.in_junction,
            probes.lanelet_speed_limit_kph,
            probes.speed_limit_kph,
            probes.lane_count,
            probes.lanelet_location,
            probes.lanelet_subtype,
        )
        readers = {probe.__name__: probe.on_lanelet.__name__ for probe in map_decided}
        assert readers == {
            "in_junction": "_in_junction_on_lanelet",
            "lanelet_speed_limit_kph": "_lanelet_speed_limit_on_lanelet",
            "speed_limit_kph": "_speed_limit_on_lanelet",
            "lane_count": "_lane_count_on_lanelet",
            "lanelet_location": "_location_on_lanelet",
            "lanelet_subtype": "_subtype_on_lanelet",
        }

    def test_the_carla_map_is_fetched_once_per_run(self) -> None:
        world = _odd_world()
        collector = CoverageCollector([], odd=default_odd())
        for frame in range(3):
            world.frame = frame
            collector.tick(world, 0.05 * frame)
        assert world.map_fetches == 1
        reset_probes()
        collector.tick(world, 1.0)
        assert world.map_fetches == 2


# ---------------------------------------------------------------------------
# OpenODD YAML
# ---------------------------------------------------------------------------

# A taxonomy and modules in the shape of the standard's own examples
# (ASAM OpenODD 1.0, chapter 10: Code 170, 171, 189, 192).
_TAXONOMY = """
TAXONOMY:
    environment_conditions:
        rainfall_rate: float precipitation_rate
        rainfall_level:
            no_rain:
                rainfall_rate: "< 0.1 mm/h"
            light_rain:
                rainfall_rate: "[0.1 .. 2.5] mm/h"
            moderate_rain:
                rainfall_rate: "[2.5 .. 7.6] mm/h"
            heavy_rain:
                rainfall_rate: "> 7.6 mm/h"
        wind_speed: float velocity
        is_dangerous_wind:
            true:
                wind_speed: "> 50 km/h"
            false:
                wind_speed: "<= 50 km/h"
    scenery:
        road_type: [town_local, dead_end, town_expressway, expressway]
        current_road: road_type
        lane_count: integer count
        is_mixed_zone: boolean
        record_of_categoricals:
            surface: [dry, wet]
            marking: [solid, dashed]
    connectivity:
        downlink_latency: float time
        downlink_throughput: float bandwidth
    vehicle: reusable_pose
"""

_MODULES = """
IMPORT:
    - taxonomy.yml
ODD:
    odd1:
        TITLE: The baseline ODD
        INCLUDE_AND:
            low_speed_roads: true
            good_connectivity: true
        EXCLUDE_OR:
            bad_weather: true
MODULES:
    low_speed_roads:
        TITLE: Low speed traffic conditions
        INCLUDE_AND:
            road_type:
                - town_local
                - dead_end
            lane_count: "< 3"
            OR:
                rainfall_rate: "<= 2 mm/h"
                is_mixed_zone: false
    bad_weather_1:
        LABEL: bad_weather
        INCLUDE_OR:
            rainfall_level: ">= heavy_rain"
            is_dangerous_wind: true
    bad_weather_2:
        LABELS: bad_weather
        ACTIVE: "false"
        INCLUDE_AND:
            road_type: expressway
    good_connectivity:
        INCLUDE_AND:
            downlink_latency: "< 10 msec"
            downlink_throughput: "> 1 Mbps"
    required_data:
        EXCLUDE_OR:
            wind_speed: unknown
"""

RAIN = {"value": 0.0}
WIND = {"value": 1.0}


def rain_rate(world: Any) -> float:
    return RAIN["value"]


def wind_mps(world: Any) -> float:
    return WIND["value"]


def _write(tmp_path: Path, bindings: str = "") -> Path:
    (tmp_path / "taxonomy.yml").write_text(_TAXONOMY)
    (tmp_path / "odd.yml").write_text(_MODULES)
    binding = tmp_path / "urban.binding.yaml"
    binding.write_text(
        "openodd: [odd.yml]\n"
        "name: spec_example\n"
        "text: The standard's example\n"
        "probes:\n"
        "  road_type: {probe: lanelet_location}\n"
        f"  rainfall_rate: {{probe: '{__name__}:rain_rate', unit: mm/h}}\n"
        f"  wind_speed: {{probe: '{__name__}:wind_mps', unit: m/s}}\n"
        "  lane_count: {probe: lane_count, values: [1, 2, 3]}\n" + bindings
    )
    return binding


def _items(odd: OddDefinition) -> dict[str, Any]:
    return {i.name: i for i in odd.cover_items()}


def _outside(odd: OddDefinition) -> dict[str, list[str]]:
    return {a.name: odd.outside_buckets(a) for a in odd.attributes}


class TestOpenOdd:
    def test_it_reads_the_standards_shape(self, tmp_path: Path) -> None:
        odd = load_odd_binding(_write(tmp_path))
        assert odd.name == "spec_example"
        assert odd.text == "The standard's example"
        # Modules under ODD are root candidates; one no module refers to is a root.
        assert odd.roots == ["odd1"]
        modules = {m.name: m for m in odd.modules}
        assert modules["bad_weather_2"].active is False
        assert modules["bad_weather_1"].labels == ["bad_weather"]
        assert modules["bad_weather_2"].labels == ["bad_weather"]

    def test_concepts_are_named_by_id_and_units_are_converted(
        self, tmp_path: Path
    ) -> None:
        odd = load_odd_binding(_write(tmp_path))
        roads = next(m for m in odd.modules if m.name == "low_speed_roads")
        assert roads.describe()["include_and"] == [
            "scenery.road_type in [dead_end, town_local]",
            "scenery.lane_count < 3",
            "(environment_conditions.rainfall_rate <= 2 or "
            "scenery.is_mixed_zone == false)",
        ]
        attrs = {a.name: a for a in odd.attributes}
        dangerous = next(m for m in odd.modules if m.name == "bad_weather_1")
        assert "is_dangerous_wind in [true]" in dangerous.describe()["include_or"][1]
        # 50 km/h in the probe's m/s.
        assert attrs["environment_conditions.wind_speed"].item is not None
        assert _items(odd)["odd.environment_conditions.wind_speed"].labels == [
            "[-inf, 13.8888888889)",
            "[13.8888888889, inf]",
        ]

    def test_a_categorical_defined_by_ranges_is_ordered(self, tmp_path: Path) -> None:
        odd = load_odd_binding(_write(tmp_path))
        bad = next(m for m in odd.modules if m.name == "bad_weather_1")
        assert bad.describe()["include_or"][0] == (
            "environment_conditions.rainfall_level in [heavy_rain]"
        )
        level = next(a for a in odd.attributes if a.name.endswith("rainfall_level"))
        for rate, literal in (
            (0.0, "no_rain"),
            (2.5, "light_rain"),
            (9.0, "heavy_rain"),
        ):
            RAIN["value"] = rate
            assert level.probe(None) == literal
        RAIN["value"] = 0.0

    def test_buckets_and_what_the_odd_rules_out(self, tmp_path: Path) -> None:
        odd = load_odd_binding(_write(tmp_path))
        items, outside = _items(odd), _outside(odd)
        assert items["odd.scenery.road_type"].labels == [
            "town_local",
            "dead_end",
            "town_expressway",
            "expressway",
        ]
        assert outside["scenery.road_type"] == ["town_expressway", "expressway"]
        assert outside["scenery.lane_count"] == ["3"]
        # bad_weather (a label, one active module) must not hold.
        assert outside["environment_conditions.rainfall_level"] == ["heavy_rain"]
        assert outside["environment_conditions.is_dangerous_wind"] == ["true"]
        # Thresholds the ODD tests become bucket edges, in the probe's unit.
        assert items["odd.environment_conditions.rainfall_rate"].labels == [
            "[-inf, 0.1)",
            "[0.1, 2)",
            "[2, 2.5)",
            "[2.5, 7.6)",
            "[7.6, inf]",
        ]
        # No probe, no buckets.
        assert "odd.connectivity.downlink_latency" not in items

    def test_the_odd_is_judged_with_missing_value_semantics(
        self, tmp_path: Path
    ) -> None:
        odd = load_odd_binding(_write(tmp_path))
        values = odd.sample(None)
        values.update({"scenery.road_type": "town_local", "scenery.lane_count": 2})
        verdict = odd.evaluate(values)
        # Connectivity is never measured: open world, so inside, but assumed.
        assert verdict.inside is True and verdict.assumed is True
        assert odd.evaluate({**values, "scenery.lane_count": 3}).inside is False
        RAIN["value"] = 9.0
        assert (
            odd.evaluate(odd.sample(None) | {"scenery.road_type": "town_local"}).inside
            is False
        )
        RAIN["value"] = 0.0
        # required_data is a second root: a missing wind speed is outside.
        assert "required_data" not in odd.roots  # odd1 is the only ODD root

    def test_a_document_on_its_own_measures_nothing(self, tmp_path: Path) -> None:
        _write(tmp_path)
        odd = resolve_odd(str(tmp_path / "odd.yml"))
        assert odd.name == "odd"
        assert odd.cover_items() == []
        assert "scenery.road_type" in odd.unmeasured()

    def test_without_an_odd_section_unreferenced_modules_are_roots(self) -> None:
        modules = """
MODULES:
    roads:
        INCLUDE_AND:
            lane_count: "< 3"
    weather:
        LABEL: fair
        EXCLUDE_OR:
            rainfall_level: [heavy_rain]
    main:
        INCLUDE_AND:
            fair: true
"""
        odd = load_openodd(_TAXONOMY + modules, name="n")
        assert odd.roots == ["roads", "main"]

    def test_an_import_cycle_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "a.yml").write_text("IMPORT: [b.yml]\n")
        (tmp_path / "b.yml").write_text("IMPORT: [a.yml]\n")
        with pytest.raises(OpenOddError, match="IMPORT cycle"):
            load_openodd(tmp_path / "a.yml")

    @pytest.mark.parametrize(
        ("modules", "message"),
        [
            ("m: {INCLUDE_AND: {nope: [x]}}", "neither a concept"),
            ("m: {INCLUDE_AND: {lane_count: fast}}", "cannot read"),
            (
                "m: {INCLUDE_AND: {wind_speed: '< 3 m'}}",
                "measures length, not velocity",
            ),
            ("m: {INCLUDE_AND: {road_type: [motorway]}}", "has no literal motorway"),
            (
                "m: {INCLUDE_AND: {road_type: '< dead_end'}}",
                "literals defined by ranges",
            ),
            ("m: {INCLUDE_AND: {lane_count: '< 1.75*ego_width'}}", "unknown unit"),
            ("m: {INCLUDE_AND: {AND: {lane_count: 1}}}", "nests OR, not AND"),
            ("m: {INCLUDE_AND: {OR: {AND: {lane_count: 1}}}}", "nest one level only"),
            (
                "m: {INCLUDE_AND: {lane_count: 1}, INCLUDE_OR: {lane_count: 2}}",
                "at most one INCLUDE",
            ),
            ("m: {TITLE: empty}", "needs an INCLUDE"),
            ("m: {INCLUDE_AND: {lane_count: 1}, COLOR: red}", "unknown keys"),
            (
                "unknown_module: {INCLUDE_AND: {lane_count: 1}}",
                "must not contain 'unknown'",
            ),
            (
                "m: {LABEL: road_type, INCLUDE_AND: {lane_count: 1}}",
                "labels named like",
            ),
            (
                "m: {ACTIVE: maybe, INCLUDE_AND: {lane_count: 1}}",
                "expected true or false",
            ),
        ],
    )
    def test_a_bad_module_is_refused(self, modules: str, message: str) -> None:
        text = _TAXONOMY + "MODULES:\n    " + modules + "\n"
        with pytest.raises(OpenOddError, match=message):
            load_openodd(text, name="n")

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("TAXONOMY:\n  a: complex number\n", "cannot read the type"),
            ("TAXONOMY:\n  a: [x]\nCOVERAGE:\n  a: {probe: rain}\n", "binding file"),
            ("- not a mapping\n", "must be a mapping"),
        ],
    )
    def test_a_bad_document_is_refused(self, text: str, message: str) -> None:
        with pytest.raises(OpenOddError, match=message):
            load_openodd(text)

    @pytest.mark.parametrize(
        ("concept", "probe", "unit", "message"),
        [
            (
                "wind_speed",
                "wind_speed_kmh",
                "mph",
                "returns km/h, not the binding's unit mph",
            ),
            (
                "wind_speed",
                "wind_speed_kmh",
                "m/s",
                "returns km/h, not the binding's unit m/s",
            ),
            (
                "wind_speed",
                "pedestrian_walking_speed_mps_mean",
                "km/h",
                "returns m/s, not the binding's unit km/h",
            ),
            (
                "lane_count",
                "lane_count",
                "m",
                "returns no unit, not the binding's unit m",
            ),
        ],
    )
    def test_a_unit_a_built_in_probe_does_not_return_is_refused(
        self, tmp_path: Path, concept: str, probe: str, unit: str, message: str
    ) -> None:
        """A binding unit other than the built-in probe's would read the
        probe's values in it -- 30 km/h judged as 30 mph -- and have the knob
        write its numbers into a km/h setting (#2826)."""
        binding = _write(tmp_path)
        lines = binding.read_text().splitlines(keepends=True)
        (index,) = [
            i for i, line in enumerate(lines) if line.startswith(f"  {concept}:")
        ]
        lines[index] = f"  {concept}: {{probe: {probe}, unit: {unit}}}\n"
        binding.write_text("".join(lines))
        with pytest.raises(ValueError, match=re.escape(message)):
            load_odd_binding(binding)

    @pytest.mark.parametrize("unit", ["km/h", "kph", None])
    def test_a_built_in_probes_own_unit_is_accepted(
        self, tmp_path: Path, unit: str | None
    ) -> None:
        binding = _write(tmp_path)
        text = binding.read_text()
        old = f"  wind_speed: {{probe: '{__name__}:wind_mps', unit: m/s}}\n"
        spec = "probe: wind_speed_kmh" + (f", unit: {unit}" if unit else "")
        binding.write_text(text.replace(old, f"  wind_speed: {{{spec}}}\n"))
        odd = load_odd_binding(binding)
        (wind,) = [a for a in odd.attributes if a.name.endswith("wind_speed")]
        assert wind.unit == "km/h"

    @pytest.mark.parametrize(
        "probe",
        [
            "autoware_carla_scenario.odd.probes:wind_speed_kmh",
            "autoware_carla_scenario.odd:wind_speed_kmh",
        ],
    )
    @pytest.mark.parametrize("unit", ["mph", "km/h"])
    def test_a_built_in_probe_named_by_module_is_checked_too(
        self, tmp_path: Path, probe: str, unit: str
    ) -> None:
        """A built-in probe spelled ``package.module:function`` has the knob
        of its built-in name, so its unit is checked as that name's (#3424)."""
        binding = _write(tmp_path)
        text = binding.read_text()
        old = f"  wind_speed: {{probe: '{__name__}:wind_mps', unit: m/s}}\n"
        new = f"  wind_speed: {{probe: '{probe}', unit: {unit}}}\n"
        binding.write_text(text.replace(old, new))
        if unit == "mph":
            message = (
                "built-in probe wind_speed_kmh returns km/h, not the binding's unit mph"
            )
            with pytest.raises(ValueError, match=re.escape(message)):
                load_odd_binding(binding)
            return
        odd = load_odd_binding(binding)
        (wind,) = [a for a in odd.attributes if a.name.endswith("wind_speed")]
        assert wind.unit == "km/h"

    def test_a_built_in_probe_named_by_module_with_no_unit_is_accepted(
        self, tmp_path: Path
    ) -> None:
        """With no unit on the binding or the conditions, a built-in probe
        named ``package.module:function`` reads in its own unit (#3424)."""
        binding = _write(tmp_path)
        taxonomy = tmp_path / "taxonomy.yml"
        text = taxonomy.read_text()
        for old, new in (('"> 50 km/h"', '"> 50"'), ('"<= 50 km/h"', '"<= 50"')):
            assert old in text
            text = text.replace(old, new)
        taxonomy.write_text(text)
        old = f"  wind_speed: {{probe: '{__name__}:wind_mps', unit: m/s}}\n"
        new = (
            "  wind_speed: "
            "{probe: 'autoware_carla_scenario.odd.probes:wind_speed_kmh'}\n"
        )
        binding.write_text(binding.read_text().replace(old, new))
        load_odd_binding(binding)

    def test_an_own_probe_named_like_a_built_in_one_is_not_checked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A function of the user's own named like a built-in probe is not
        that probe: its unit is the binding's (#3424)."""
        module = "own_probes_3424"
        (tmp_path / f"{module}.py").write_text(
            "def wind_speed_kmh(world):\n    return 1.0\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, module, raising=False)
        binding = _write(tmp_path)
        old = f"  wind_speed: {{probe: '{__name__}:wind_mps', unit: m/s}}\n"
        new = f"  wind_speed: {{probe: '{module}:wind_speed_kmh', unit: mph}}\n"
        binding.write_text(binding.read_text().replace(old, new))
        odd = load_odd_binding(binding)
        (wind,) = [a for a in odd.attributes if a.name.endswith("wind_speed")]
        assert wind.unit == "mph"

    @pytest.mark.parametrize("unit", ["count", "Count"])
    def test_a_count_is_no_unit_on_a_unitless_probe(
        self, tmp_path: Path, unit: str
    ) -> None:
        binding = _write(tmp_path)
        lines = binding.read_text().splitlines(keepends=True)
        (index,) = [
            i for i, line in enumerate(lines) if line.startswith("  lane_count:")
        ]
        lines[index] = f"  lane_count: {{probe: lane_count, unit: {unit}}}\n"
        binding.write_text("".join(lines))
        load_odd_binding(binding)

    @staticmethod
    def _python_odd(probe: Any, unit: str) -> OddDefinition:
        wind = OddAttribute(
            "environment.wind_speed", probe, unit=unit, buckets=[0, 5, 10, 20, 30]
        )
        return OddDefinition(
            "py",
            [wind],
            [OddModule("calm", include_and=[wind.less_than(10)])],
            roots=["calm"],
        )

    @pytest.mark.parametrize(
        ("probe", "unit", "message"),
        [
            ("wind_speed_kmh", "m/s", "returns km/h, not the attribute's unit m/s"),
            ("wind_speed_kmh", "mph", "returns km/h, not the attribute's unit mph"),
            ("lane_count", "m", "returns no unit, not the attribute's unit m"),
        ],
    )
    def test_a_python_attribute_on_a_built_in_probe_is_checked_too(
        self, probe: str, unit: str, message: str
    ) -> None:
        """An ``OddAttribute`` in Python on a built-in probe has the probe's
        knob, so a unit the probe does not return is refused as a binding's
        is: m/s drawn into the km/h knob, km/h readings judged in m/s
        (#3874)."""
        odd = self._python_odd(getattr(probes, probe), unit)
        with pytest.raises(ValueError, match=re.escape(message)):
            CARLA_BACKEND.check_supported(odd)

    def test_a_python_attribute_on_a_traffic_probe_is_checked_too(self) -> None:
        """A traffic parameter's spread (a ``ParameterProbe``) is a built-in
        probe too, with the parameter's unit (#3874)."""
        probe, unit = TRAFFIC_PROBES["vehicle_min_gap_m_mean"]
        assert unit == "m"
        CARLA_BACKEND.check_supported(self._python_odd(probe, "m"))
        message = (
            "the built-in probe vehicle_min_gap_m_mean returns m, "
            "not the attribute's unit ft"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            CARLA_BACKEND.check_supported(self._python_odd(probe, "ft"))

    @pytest.mark.parametrize("unit", ["count", "Count"])
    def test_a_count_is_no_unit_on_a_unitless_probe_in_python(self, unit: str) -> None:
        CARLA_BACKEND.check_supported(self._python_odd(probes.lane_count, unit))

    @pytest.mark.parametrize("unit", ["km/h", "kph", ""])
    def test_a_python_attribute_in_a_built_in_probes_own_unit_is_accepted(
        self, unit: str
    ) -> None:
        CARLA_BACKEND.check_supported(self._python_odd(probes.wind_speed_kmh, unit))

    def test_a_python_attribute_on_an_own_probe_is_not_checked(self) -> None:
        """An own function, even one named like a built-in probe, is not
        that probe: its unit is the attribute's (#3874)."""

        def wind_speed_kmh(world: Any) -> float:
            return 1.0

        CARLA_BACKEND.check_supported(self._python_odd(wind_speed_kmh, "mph"))

    def test_a_bad_binding_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(OpenOddError, match="unknown probe"):
            load_odd_binding(_write(tmp_path, "  is_mixed_zone: {probe: nope}\n"))
        with pytest.raises(OpenOddError, match="neither a concept"):
            load_odd_binding(_write(tmp_path, "  nope: {probe: rain}\n"))
        bad = tmp_path / "bad.yaml"
        bad.write_text("probes: {}\n")
        with pytest.raises(OpenOddError, match="under 'openodd'"):
            load_odd_binding(bad)

    def test_a_record_of_categoricals_is_not_a_derived_categorical(self) -> None:
        odd = load_openodd(_TAXONOMY, name="n")
        names = {a.name for a in odd.attributes}
        assert {
            "scenery.record_of_categoricals.surface",
            "scenery.record_of_categoricals.marking",
        } <= names
        # A concept typed by a categorical takes its literals; a record type is not followed.
        assert "scenery.current_road" in names
        assert "vehicle" not in names


# ---------------------------------------------------------------------------
# Registry and CLI
# ---------------------------------------------------------------------------


def small_odd() -> OddDefinition:
    return OddDefinition("small", [OddAttribute("a", probes.rain, values=["none"])])


class TestRegistry:
    def test_names_files_and_functions(self, tmp_path: Path) -> None:
        assert resolve_odd(None).name == "default"
        assert resolve_odd("default").name == "default"
        assert resolve_odd(f"{__name__}:small_odd").name == "small"
        path = tmp_path / "x.yaml"
        path.write_text("TAXONOMY:\n  a: [x]\n")
        assert resolve_odd(str(path)).name == "x"
        binding = tmp_path / "b.yaml"
        binding.write_text(
            "openodd: [x.yaml]\nname: bound\nprobes: {a: {probe: rain}}\n"
        )
        assert resolve_odd(str(binding)).name == "bound"
        odd = small_odd()
        assert resolve_odd(odd) is odd

    def test_a_registered_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(openodd_registry, "_REGISTRY", {})
        register_odd("small", small_odd)
        assert resolve_odd("small").name == "small"
        assert odd_builder("small") is small_odd
        assert "small" in odd_registry.odd_names()
        with pytest.raises(ValueError, match="bundled"):
            register_odd("default", small_odd)

    def test_a_python_odd_with_a_built_in_probes_wrong_unit_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A Python ODD that is only resolved -- a single run judges with it,
        never sampling it -- is unit-checked too (#3874)."""
        monkeypatch.setattr(openodd_registry, "_REGISTRY", {})
        unit = {"value": "m/s"}

        def windy_odd() -> OddDefinition:
            wind = OddAttribute(
                "environment.wind_speed",
                probes.wind_speed_kmh,
                unit=unit["value"],
                buckets=[0, 10, 30],
            )
            return OddDefinition(
                "windy",
                [wind],
                [OddModule("calm", include_and=[wind.less_than(10)])],
                roots=["calm"],
            )

        register_odd("windy", windy_odd)
        message = "the built-in probe wind_speed_kmh returns km/h, not the attribute's"
        with pytest.raises(ValueError, match=re.escape(message)):
            resolve_odd("windy")
        with pytest.raises(ValueError, match=re.escape(message)):
            resolve_odd(windy_odd())
        unit["value"] = "km/h"
        assert resolve_odd("windy").name == "windy"

    def test_only_the_unit_check_runs_on_resolving(self) -> None:
        """Resolving checks the units, not what the sampler can set: a
        concept CARLA cannot bring about still judges a run."""
        name = "environment_conditions.environment_conditions.temperature"
        temperature = OddAttribute(name, lambda world: None, unit="C")
        odd = OddDefinition(
            "warm",
            [temperature],
            [OddModule("warm", include_and=[temperature.at_least(10)])],
            roots=["warm"],
        )
        with pytest.raises(ValueError, match="cannot bring about"):
            CARLA_BACKEND.check_supported(odd)
        assert resolve_odd(odd) is odd

    def test_an_unknown_name_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no ODD named"):
            resolve_odd("no_such_odd")

    def test_a_builder_that_returns_something_else_is_refused(self) -> None:
        with pytest.raises(ValueError, match="returned"):
            resolve_odd(f"{__name__}:_not_an_odd")

    def test_builtin_and_yaml_odds_have_no_builder_to_compile(self) -> None:
        assert odd_builder(None) is None
        assert odd_builder("default") is None
        assert odd_builder("x.yaml") is None


def _not_an_odd() -> int:
    return 3


class TestCli:
    def test_check_a_yaml_odd(self, tmp_path: Path, capsys: Any) -> None:
        path = tmp_path / "x.yaml"
        path.write_text("TAXONOMY:\n  a: [x]\n")
        assert odd_main(["check", str(path), "default"]) == 0
        assert "[ok]" in capsys.readouterr().out

    def test_check_a_bad_odd(self, tmp_path: Path, capsys: Any) -> None:
        path = tmp_path / "x.yaml"
        path.write_text("TAXONOMY:\n  a: complex number\n")
        assert odd_main(["check", str(path)]) == 1
        assert "[FAILED]" in capsys.readouterr().out

    def test_a_checker_error_fails_that_odd_only(
        self, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        # Like scenario-check's (#2091): reported, and the next ODD is checked
        # (#2249).
        from autoware_carla_scenario import typecheck  # noqa: PLC0415

        def boom(builder: Any) -> Any:
            raise RuntimeError("boom")

        monkeypatch.setattr(typecheck, "typecheck_odd", boom)
        assert odd_main(["check", f"{__name__}:small_odd", "default"]) == 1
        captured = capsys.readouterr()
        assert (
            f"[FAILED] {__name__}:small_odd: checker error: RuntimeError: boom"
            in captured.out
        )
        assert "[ok] default" in captured.out
        assert "Traceback" not in captured.out
        assert "Traceback" in captured.err

    @pytest.mark.parametrize(
        "reason",
        [
            "no ty: not found",
            "no CARLA API to check: typesafe-carla is not installed",
            "only a module-level function can be checked",
            "the ODD has no source file to check",
        ],
    )
    def test_a_skip_is_never_a_pass(
        self, reason: str, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        # Whatever the reason, a skipped check made no verdict (#2249).
        from autoware_carla_scenario import typecheck  # noqa: PLC0415
        from autoware_carla_scenario.typecheck import TypeCheckResult  # noqa: PLC0415

        def skip(builder: Any) -> TypeCheckResult:
            return TypeCheckResult("small", ok=True, skipped=reason)

        monkeypatch.setattr(typecheck, "typecheck_odd", skip)
        assert odd_main(["check", f"{__name__}:small_odd", "default"]) == 2
        assert "[SKIPPED]" in capsys.readouterr().out

    def test_a_failure_outranks_a_skip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        from autoware_carla_scenario import typecheck  # noqa: PLC0415
        from autoware_carla_scenario.typecheck import TypeCheckResult  # noqa: PLC0415

        def skip(builder: Any) -> TypeCheckResult:
            return TypeCheckResult("small", ok=True, skipped="no ty: x")

        monkeypatch.setattr(typecheck, "typecheck_odd", skip)
        bad = tmp_path / "x.yaml"
        bad.write_text("TAXONOMY:\n  a: complex number\n")
        assert odd_main(["check", f"{__name__}:small_odd", str(bad)]) == 1

    def test_show(self, capsys: Any) -> None:
        assert odd_main(["show", "default"]) == 0
        shown = json.loads(capsys.readouterr().out)
        assert shown["name"] == "default"
        assert any(
            a["name"] == "odd.ego_vehicle.ego_vehicle.velocity"
            for a in shown["attributes"]
        )

    def test_list(self, capsys: Any) -> None:
        assert odd_main(["list"]) == 0
        assert "default" in capsys.readouterr().out.split()

    def test_ctrl_c_prints_one_line_and_exits_130(
        self, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        # Not a KeyboardInterrupt traceback (#2778).
        import autoware_carla_scenario.odd.cli as cli  # noqa: PLC0415

        def interrupted() -> list[str]:
            raise KeyboardInterrupt

        monkeypatch.setattr(cli, "odd_names", interrupted)
        assert odd_main(["list"]) == 130
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == "scenario-odd: interrupted\n"


# ---------------------------------------------------------------------------
# Regressions found in review
# ---------------------------------------------------------------------------


class TestReviewRegressions:
    def test_an_inactive_module_does_not_promote_what_it_refers_to(self) -> None:
        x = _attr("x", buckets=[0, 5, 10])
        hazard = OddModule("hazard", include_and=[x.greater_than(5)])
        main = OddModule("main", exclude_or=[module_holds("hazard")], active=False)
        odd = OddDefinition("t", [x], [hazard, main])
        assert odd.roots == ["main"]
        assert odd.evaluate({"x": 0}).inside is True
        assert odd.outside_buckets(x) == []

    def test_an_inactive_hazard_in_an_exclude_section_is_ignored(self) -> None:
        x = _attr("x", buckets=[0, 5, 10])
        hazard = OddModule("hazard", include_and=[x.greater_than(5)], active=False)
        main = OddModule("main", exclude_or=[module_holds("hazard")])
        odd = OddDefinition("t", [x], [hazard, main])
        assert odd.evaluate({"x": 9}).inside is True
        assert odd.outside_buckets(x) == []

    def test_numbers_in_a_list_compare_as_numbers(self) -> None:
        s = _attr("s", values=[30, 50])
        assert s.is_in([30, 50]).evaluate({"s": 30.0}, {}) is True
        assert s.equals(1).evaluate({"s": True}, {}) is False

    def test_nan_is_missing_and_a_malformed_value_is_not(self) -> None:
        x = _attr("x", buckets=[0, 10])
        odd = OddDefinition("t", [x], [OddModule("m", include_and=[x.at_least(5)])])
        nan = odd.evaluate({"x": float("nan")})
        assert nan.inside is True and nan.assumed is True
        assert odd.evaluate({"x": "abc"}).inside is False

    def test_an_equality_rules_out_buckets_without_its_value(self) -> None:
        s = _attr("s", buckets=[0, 30, 60, 120])
        odd = OddDefinition("t", [s], [OddModule("m", include_and=[s.equals(100)])])
        assert odd.outside_buckets(s) == ["[0, 30)", "[30, 60)"]

    def test_a_non_yaml_path_is_refused(self) -> None:
        from pathlib import Path as _P

        with pytest.raises(ValueError, match="yaml"):
            resolve_odd(_P("odd.json"))

    def test_speed_limit_falls_back_to_the_vehicle(self) -> None:
        world = _odd_world()
        ego = world._actors[0]
        ego._limit = 0.0

        class _Vehicle:
            def get_speed_limit(self) -> float:
                return 40.0

        ego.as_vehicle = lambda: _Vehicle()  # type: ignore[attr-defined]
        assert probes.speed_limit_kph(world) == 40.0


_REVIEW_TAXONOMY = """
TAXONOMY:
    rain_rate: float precipitation_rate
    rain_level:
        dry:
            rain_rate: "< 1 mm/h"
        wet:
            rain_rate: ">= 1 mm/h"
    rainfall: [none, light, heavy]
    wipers: [off, intermittent, continuous]
    country: [DE, NO, SE]
    road_type: [urban, rural]
    ego:
        state:
            road_type: [urban, rural]
    other: rain_level
    s: float velocity
    t: s
    flag: boolean
"""


class TestReaderRegressions:
    def _load(self, modules: str, **kw: Any) -> OddDefinition:
        return load_openodd(_REVIEW_TAXONOMY + "MODULES:\n" + modules, name="n", **kw)

    def test_a_literal_named_none_is_a_literal(self) -> None:
        odd = self._load("    m:\n        INCLUDE_AND:\n            rainfall: none\n")
        assert odd.evaluate({"rainfall": "none"}).inside is True
        assert odd.evaluate({"rainfall": "heavy"}).inside is False

    def test_yaml_1_1_booleans_stay_literals(self) -> None:
        odd = self._load(
            "    m:\n        INCLUDE_AND:\n            wipers: off\n            country: NO\n"
        )
        assert odd.evaluate({"wipers": "off", "country": "NO"}).inside is True

    def test_a_key_written_twice_is_refused(self) -> None:
        with pytest.raises(OpenOddError, match="written twice"):
            self._load(
                "    m:\n        INCLUDE_AND:\n            flag: true\n            flag: false\n"
            )

    def test_a_record_of_categoricals_is_a_record(self) -> None:
        odd = self._load(
            "    m:\n        INCLUDE_AND:\n            state.road_type: [urban]\n"
        )
        assert "ego.state.road_type" in {a.name for a in odd.attributes}

    def test_metadata_in_a_section_is_ignored(self) -> None:
        odd = self._load(
            "    m:\n        INCLUDE_AND:\n            METADATA: {k: v}\n            flag: true\n"
        )
        assert odd.evaluate({"flag": True}).inside is True

    def test_a_reference_keeps_order_and_numbers(self) -> None:
        odd = self._load(
            '    m:\n        INCLUDE_AND:\n            other: "< wet"\n            t: "> 5 km/h"\n'
        )
        module = odd.modules[0].describe()["include_and"]
        assert module == ["other in [dry]", "t > 5"]

    def test_a_list_on_a_number_is_refused(self) -> None:
        with pytest.raises(OpenOddError, match="is a number"):
            self._load("    m:\n        INCLUDE_AND:\n            s: [30, 60]\n")

    def test_a_boolean_takes_true_or_false(self) -> None:
        with pytest.raises(OpenOddError, match="is a boolean"):
            self._load("    m:\n        INCLUDE_AND:\n            flag: maybe\n")

    def test_a_reversed_range_is_refused(self) -> None:
        with pytest.raises(OpenOddError, match="ends before it starts"):
            self._load('    m:\n        INCLUDE_AND:\n            s: "[10 .. 2] m/s"\n')

    def test_a_module_named_like_a_concept_is_refused(self) -> None:
        with pytest.raises(OpenOddError, match="must not be a concept's"):
            self._load("    flag:\n        INCLUDE_AND:\n            s: 1\n")

    def test_units_need_the_probes_unit(self) -> None:
        with pytest.raises(OpenOddError, match="needs the probe's unit"):
            self._load(
                '    m:\n        INCLUDE_AND:\n            s: "> 36 km/h"\n',
                bindings={"s": {"probe": f"{__name__}:wind_mps"}},
            )
        # Without a probe, numbers are read in the first unit written.
        odd = self._load(
            '    m:\n        INCLUDE_AND:\n            s: "> 36 km/h"\n'
            '    n:\n        INCLUDE_AND:\n            s: "< 20 m/s"\n'
        )
        assert odd.modules[1].describe()["include_and"] == ["s < 72"]

    def test_a_derived_categorical_may_come_before_what_it_reads(self) -> None:
        text = """
TAXONOMY:
    surface:
        good:
            rain_level: dry
        bad:
            rain_level: wet
    rain_level:
        dry:
            rain_rate: "< 1 mm/h"
        wet:
            rain_rate: ">= 1 mm/h"
    rain_rate: float precipitation_rate
"""
        odd = load_openodd(
            text,
            name="n",
            bindings={"rain_rate": {"probe": f"{__name__}:rain_rate", "unit": "mm/h"}},
        )
        RAIN["value"] = 3.0
        assert odd.sample(None)["surface"] == "bad"
        RAIN["value"] = 0.0

    def test_a_file_imported_twice_is_read_once(self, tmp_path: Path) -> None:
        (tmp_path / "common.yml").write_text(
            "TAXONOMY:\n  flag: boolean\nMODULES:\n  m:\n    INCLUDE_AND:\n      flag: true\n"
        )
        (tmp_path / "b.yml").write_text("IMPORT: [common.yml]\n")
        (tmp_path / "c.yml").write_text("IMPORT: [common.yml]\n")
        (tmp_path / "a.yml").write_text("IMPORT: [b.yml, c.yml]\n")
        assert [m.name for m in load_openodd(tmp_path / "a.yml").modules] == ["m"]


class TestDefaultCriteria:
    def test_accelerating_through_speeds_does_not_cover_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # From a stop to 50 km/h at 2 m/s^2 (about 7 s), then 50 km/h for 5 s.
        state = {"kph": 0.0, "x": 0.0}
        monkeypatch.setattr(probes, "ego_speed_kph", lambda world: state["kph"])
        monkeypatch.setattr(probes, "ego_position", lambda w: (state["x"], 0.0, 0.0))
        collector = CoverageCollector([], odd=default_odd())
        world = _OddWorld([], None, None)
        collector.start(world, 0.0)
        t, dt = 0.0, 0.1
        while t < 12.0:
            t += dt
            state["kph"] = min(50.0, 2.0 * 3.6 * t)
            state["x"] += state["kph"] / 3.6 * dt
            world.frame += 1
            collector.tick(world, t)
        collector.end(world, t)
        doc = {
            "schema": COVERAGE_SCHEMA,
            "scenario": "s",
            "items": collector.to_dict("s")["items"],
        }
        speed = next(
            e
            for e in merge_coverage([doc]).entries
            if e.name == "odd.ego_vehicle.ego_vehicle.velocity"
        )
        reached = [b for b, n in speed.hits.items() if n]
        assert reached == [
            "[0, 5)",
            "[5, 15)",
            "[15, 25)",
            "[25, 35)",
            "[35, 45)",
            "[45, 55)",
        ]
        assert speed.covered == ["[45, 55)"]

    def test_cruising_at_a_speed_limit_covers_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 60 s at 50 km/h, wavering by 0.1 km/h every tick.
        tick = {"n": 0}
        monkeypatch.setattr(
            probes,
            "ego_speed_kph",
            lambda world: 50.0 + (0.1 if tick["n"] % 2 else -0.1),
        )
        collector = CoverageCollector([], odd=default_odd())
        world = _OddWorld([], None, None)
        collector.start(world, 0.0)
        for n in range(1, 1201):
            tick["n"] = n
            world.frame += 1
            collector.tick(world, n * 0.05)
        doc = {
            "schema": COVERAGE_SCHEMA,
            "scenario": "s",
            "items": collector.to_dict("s")["items"],
        }
        speed = next(
            e
            for e in merge_coverage([doc]).entries
            if e.name == "odd.ego_vehicle.ego_vehicle.velocity"
        )
        assert speed.covered == ["[45, 55)"]


class TestSituations:
    """#31: ODD modules covered as situations."""

    @staticmethod
    def _odd(**situation: Any) -> OddDefinition:
        lanes = OddAttribute("lanes", lambda w: w.lanes, values=[1, 2, 3])
        speed = OddAttribute("speed", lambda w: w.speed, buckets=[0, 50, 100])
        return OddDefinition(
            "o",
            [lanes, speed],
            [
                OddModule("roads", include_and=[lanes.at_most(3)]),
                OddModule(
                    "three_lane_cruise",
                    include_and=[lanes.equals(3), speed.between(55, 65)],
                    situation=True,
                    **situation,
                ),
            ],
        )

    @staticmethod
    def _run(odd: OddDefinition, steps: list[tuple[Any, Any]]) -> dict[str, Any]:
        collector = CoverageCollector([], odd=odd)
        collector.start(SimpleNamespace(lanes=None, speed=None), 0.0)
        for i, (lanes, speed) in enumerate(steps, start=1):
            collector.tick(SimpleNamespace(lanes=lanes, speed=speed), i * 1.0)
        return {
            "schema": COVERAGE_SCHEMA,
            "scenario": "s",
            "items": collector.to_dict("s")["items"],
            "odd": collector.to_dict("s")["odd"],
        }

    def test_a_situation_is_not_a_root(self) -> None:
        odd = self._odd()
        assert odd.roots == ["roads"]
        assert [m.name for m in odd.situations()] == ["three_lane_cruise"]

    def test_it_counts_only_when_every_condition_holds_together(self) -> None:
        # Three lanes at 30 km/h, then 60 km/h on two lanes: never both.
        doc = self._run(self._odd(), [(3, 30.0), (3, 30.0), (2, 60.0), (2, 60.0)])
        report = merge_coverage([doc])
        entry = next(e for e in report.entries if e.group == "situation")
        assert entry.name == "odd.situation.three_lane_cruise"
        assert entry.holes == ["holds"]
        doc = self._run(self._odd(), [(3, 60.0), (3, 61.0)])
        assert next(
            e for e in merge_coverage([doc]).entries if e.group == "situation"
        ).covered == ["holds"]
        assert "## Situation coverage" in merge_coverage([doc]).to_markdown()

    def test_criteria_apply_to_the_stay(self) -> None:
        odd = self._odd(cover_by="seconds", target=3, min_stay=2.0)
        steps = [(3, 60.0), (2, 60.0), (3, 60.0), (3, 60.0), (3, 60.0)]
        item = next(
            i
            for i in self._run(odd, steps)["items"]
            if i["name"] == "odd.situation.three_lane_cruise"
        )
        assert item["entries"] == {"holds": 2}
        assert item["counted"]["seconds"] == {"holds": 3.0}

    def test_a_verdict_on_missing_values_is_counted_apart(self) -> None:
        item = next(
            i
            for i in self._run(self._odd(), [(None, 60.0), (3, 60.0)])["items"]
            if i["name"] == "odd.situation.three_lane_cruise"
        )
        assert item["hits"] == {"holds": 1}
        assert item["out_of_range"] == {"unknown": 1}

    def test_criteria_need_situation(self) -> None:
        with pytest.raises(ValueError, match="need situation=True"):
            OddModule("m", include_and=[], target=2)

    def test_explicit_roots_keep_a_situation(self) -> None:
        lanes = OddAttribute("lanes", lambda w: w, values=[1])
        odd = OddDefinition(
            "o",
            [lanes],
            [OddModule("s", include_and=[lanes.equals(1)], situation=True)],
            roots=["s"],
        )
        assert odd.roots == ["s"]

    def test_a_binding_names_situations(self, tmp_path: Path) -> None:
        (tmp_path / "odd.yml").write_text(
            "TAXONOMY:\n    lanes: integer count\n"
            "MODULES:\n"
            "    roads:\n        INCLUDE_AND:\n            lanes: '<= 4'\n"
            "    three_lanes:\n        INCLUDE_AND:\n            lanes: 3\n"
        )
        binding = tmp_path / "b.yaml"
        binding.write_text(
            "openodd: [odd.yml]\n"
            "situations:\n"
            "  three_lanes: {cover_by: entries, target: 2, min_stay: 1}\n"
        )
        odd = load_odd_binding(binding)
        assert odd.roots == ["roads"]
        (situation,) = odd.situations()
        assert situation.item is not None
        assert (situation.item.cover_by, situation.item.target) == ("entries", 2.0)
        assert odd.describe()["modules"][1]["situation"]["min_stay"] == 1.0
        for bad, message in (
            ("  nope: {}\n", "no module 'nope'"),
            ("  three_lanes: {laps: 1}\n", r"unknown keys \['laps'\]"),
            ("  three_lanes: {target: 0}\n", "whole number"),
        ):
            binding.write_text("openodd: [odd.yml]\nsituations:\n" + bad)
            with pytest.raises(OpenOddError, match=message):
                load_odd_binding(binding)

    def test_a_situation_referring_to_a_bound_keeps_the_bound(self) -> None:
        lanes = OddAttribute("lanes", lambda w: w, values=[1, 2, 3])
        roads = OddModule("roads", include_and=[lanes.at_most(3)])
        cruise = OddModule(
            "cruise",
            include_and=[lanes.equals(3), module_holds("roads")],
            situation=True,
        )
        odd = OddDefinition("o", [lanes], [roads, cruise])
        assert odd.roots == ["roads"]
        assert odd.evaluate({"lanes": 5}).inside is False
        explicit = OddDefinition("o", [lanes], [roads, cruise], roots=["roads"])
        assert explicit.roots == ["roads"]

    def test_an_odd_of_situations_only_is_warned_about(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        lanes = OddAttribute("lanes", lambda w: w, values=[1])
        OddDefinition(
            "o",
            [lanes],
            [OddModule("s", include_and=[lanes.equals(1)], situation=True)],
        )
        assert "every module is a situation" in caplog.text

    def test_a_situation_is_not_a_bound_in_the_module_table(self) -> None:
        doc = self._run(self._odd(), [(2, 30.0)])
        assert set(doc["odd"]["module_ticks"]) == {"roads"}


def test_the_unit_spellings_are_openodds() -> None:
    import openodd

    from autoware_carla_scenario.odd import unit_names

    for alias in [*unit_names._ALIASES, "KPH", " m/s ", "km/h", "furlong", ""]:
        assert unit_names.normalize_unit(alias) == openodd.normalize_unit(alias), alias


_BAD_ODD = """\
from autoware_carla_scenario import OddAttribute, OddDefinition, OddModule
from autoware_carla_scenario.odd import speed_limit_kph


def {name}() -> OddDefinition:
    a = OddAttribute("x.a", speed_limit_kph, buckets=[0, 1])
    return {body}
"""


@pytest.mark.parametrize(
    ("body", "hint"),
    [
        (
            'OddDefinition("t", [a], [OddModule("m", include_and=a.between(0, 1))])',
            "include_and takes a list of conditions",
        ),
        (
            'OddDefinition("t", [a], [OddModule("m", exclude_or=a.between(0, 1))])',
            "exclude_or takes a list of conditions",
        ),
        ('OddDefinition("t", a, [])', "attributes takes a list of attributes"),
        ('OddDefinition("t", [a], OddModule("m"))', "modules takes a list of modules"),
    ],
)
def test_a_python_odd_that_fails_to_build_names_its_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    body: str,
    hint: str,
) -> None:
    name = "builder_" + str(abs(hash(body)))
    module = f"bad_odd_{name}"
    path = tmp_path / f"{module}.py"
    path.write_text(_BAD_ODD.format(name=name, body=body))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert odd_main(["check", f"{module}:{name}"]) == 1
    out = capsys.readouterr().out
    assert f"[FAILED] {module}:{name}: {module}.py:7: " in out
    assert "not iterable" in out
    assert hint in out


def test_a_builder_error_that_is_not_a_list_mistake_has_no_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    (tmp_path / "bad_odd_plain.py").write_text(
        _BAD_ODD.format(name="plain", body='OddDefinition("t", [a], [a.between(0)])')
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert odd_main(["check", "bad_odd_plain:plain"]) == 1
    out = capsys.readouterr().out
    assert "bad_odd_plain.py:7: " in out
    assert "hint" not in out


def test_an_odd_installed_in_site_packages_still_names_its_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    package = tmp_path / "site-packages" / "installed_odd_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "helper.py").write_text("def boom():\n    return {}['k']\n")
    (package / "odd.py").write_text(
        "from . import helper\n\n\ndef build():\n    helper.boom()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / "site-packages"))
    monkeypatch.chdir(tmp_path)
    assert odd_main(["check", "installed_odd_pkg.odd:build"]) == 1
    out = capsys.readouterr().out
    assert "helper.py:2: 'k'" in out


def test_a_library_in_dist_packages_is_not_named_as_the_authors_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    # #2577: Debian's and the system Python's packages are in dist-packages,
    # which only site-packages was skipped for.
    library = tmp_path / "dist-packages" / "thirdparty_lib_2577"
    library.mkdir(parents=True)
    (library / "__init__.py").write_text("def boom():\n    return {}['k']\n")
    (tmp_path / "dist_user_odd_2577.py").write_text(
        "import thirdparty_lib_2577\n\n\ndef build():\n"
        "    thirdparty_lib_2577.boom()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / "dist-packages"))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert odd_main(["check", "dist_user_odd_2577:build"]) == 1
    out = capsys.readouterr().out
    assert "dist_user_odd_2577.py:5: 'k'" in out
    assert "__init__.py" not in out


def test_the_innermost_frame_of_the_authors_files_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    (tmp_path / "bad_helper_mod.py").write_text("def boom():\n    return {}['k']\n")
    (tmp_path / "bad_main_mod.py").write_text(
        "import bad_helper_mod\n\n\ndef build():\n    bad_helper_mod.boom()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert odd_main(["check", "bad_main_mod:build"]) == 1
    assert "bad_helper_mod.py:2: 'k'" in capsys.readouterr().out


def test_a_syntax_error_in_an_odd_module_names_the_authors_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    # The import machinery (importlib, in the standard library) raises it: the
    # location is the SyntaxError's own, not importlib/__init__.py (#1617).
    package = tmp_path / "syntax_odds"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "bad.py").write_text("\n\ndef urban_odd(:\n    pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert odd_main(["check", "syntax_odds.bad:urban_odd"]) == 1
    out = capsys.readouterr().out
    assert f"{os.path.join('syntax_odds', 'bad.py')}:3: " in out
    assert "importlib" not in out


def test_a_runtime_error_while_an_odd_module_imports_names_the_authors_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    package = tmp_path / "runtime_odds"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "bad.py").write_text(
        "TABLE = {}\nLIMIT = TABLE['k']\n\n\ndef urban_odd():\n    pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert odd_main(["check", "runtime_odds.bad:urban_odd"]) == 1
    out = capsys.readouterr().out
    assert f"{os.path.join('runtime_odds', 'bad.py')}:2: 'k'" in out
    assert "importlib" not in out


def test_a_missing_odd_module_is_not_located_in_importlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    assert odd_main(["check", "no_such_odd_module_1617:urban_odd"]) == 1
    out = capsys.readouterr().out
    assert "no_such_odd_module_1617" in out
    assert "importlib" not in out


def test_stdlib_frames_are_library_frames_but_site_packages_are_not() -> None:
    from autoware_carla_scenario.odd.cli import _is_stdlib  # noqa: PLC0415

    assert _is_stdlib(json.__file__ or "")
    assert not _is_stdlib(pytest.__file__ or "")
    assert not _is_stdlib(__file__)


def test_an_error_without_a_traceback_is_reported_as_is() -> None:
    from autoware_carla_scenario.odd.cli import describe_error  # noqa: PLC0415

    assert describe_error(ValueError("boom")) == "boom"
    assert describe_error(ValueError()) == "ValueError"


def test_the_hint_names_only_the_parameter_that_holds_the_non_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    body = (
        'OddDefinition("t", [a], [OddModule("m", include_and=[a.between(0, 1)], '
        "exclude_and=a.between(0, 1))])"
    )
    (tmp_path / "bad_odd_which.py").write_text(_BAD_ODD.format(name="which", body=body))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert odd_main(["check", "bad_odd_which:which"]) == 1
    out = capsys.readouterr().out
    assert "exclude_and takes a list" in out
    assert "include_and takes" not in out


def test_the_hint_is_silent_when_two_parameters_hold_non_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    body = (
        'OddDefinition("t", [a], [OddModule("m", include_and=a.between(0, 1), '
        "exclude_and=a.between(0, 1))])"
    )
    (tmp_path / "bad_odd_both.py").write_text(_BAD_ODD.format(name="both", body=body))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert odd_main(["check", "bad_odd_both:both"]) == 1
    out = capsys.readouterr().out
    assert "bad_odd_both.py:7: " in out
    assert "hint" not in out


class TestWhatCarlaCannotBringAbout:
    _SNOWY = (
        "TAXONOMY:\n"
        "  environment_conditions:\n"
        "    environment_conditions:\n"
        "      temperature: float temperature\n"
        "      weather:\n"
        "        snow:\n"
        "          snowfall_rate: float precipitation_rate\n"
        "          snow_intensity:\n"
        '            no_snow: {snowfall_rate: "< 0.1 mm/h"}\n'
        '            heavy_snow: {snowfall_rate: ">= 0.1 mm/h"}\n'
    )

    def test_an_odd_restricting_snow_is_refused_before_anything_runs(
        self, tmp_path: Any
    ) -> None:
        import openodd

        path = tmp_path / "snowy.yaml"
        path.write_text(
            self._SNOWY
            + "MODULES:\n  no_snow:\n    EXCLUDE_OR:\n"
            + f"      {EC.removeprefix('odd.')}.weather.snow.snow_intensity: heavy_snow\n"
        )
        with pytest.raises(
            openodd.UnsupportedConceptError, match="CARLA renders no snow"
        ):
            load_openodd(path)

    def test_a_taxonomy_declaring_them_alone_reads(self, tmp_path: Any) -> None:
        path = tmp_path / "snowy.yaml"
        path.write_text(self._SNOWY)
        load_openodd(path)


@pytest.mark.parametrize(
    ("cloudiness", "level"),
    [
        (0.0, "clear"),
        (19.9, "clear"),
        (20.0, "partly_cloudy"),
        (69.9, "partly_cloudy"),
        (70.0, "overcast"),
    ],
)
def test_carlas_cloudiness_reads_as_the_taxonomys(
    cloudiness: float, level: str
) -> None:
    assert probes.cloud_cover_level(cloudiness) == level


@pytest.mark.parametrize(
    ("wetness", "deposits", "level"),
    [
        (0.0, 0.0, "dry"),
        (9.9, 9.9, "dry"),
        (10.0, 0.0, "wet"),
        (0.0, 10.0, "wet"),
        (100.0, 49.9, "wet"),
        (0.0, 50.0, "standing_water"),
    ],
)
def test_carlas_water_reads_as_the_road_surface(
    wetness: float, deposits: float, level: str
) -> None:
    assert probes.road_surface_level(wetness, deposits) == level


def _documented_probe(name: str) -> str:
    """How the docs write a built-in probe: as itself, or, for a generated
    traffic probe, as its ``<prefix>_<field>_<statistic>`` pattern."""
    if name not in TRAFFIC_PROBES:
        return name
    statistic = name.rsplit("_", 1)[1]
    prefix = next(p for p in _PREFIX.values() if name.startswith(f"{p}_"))
    return f"{prefix}_<field>_{statistic}"


def test_docs_odd_built_in_probes_table_lists_every_probe() -> None:
    """docs/odd.md's "Built-in probes" table names every built-in probe
    (#1934: it had fallen behind ``BUILT_IN_PROBES``)."""
    text = (Path(__file__).resolve().parents[2] / "docs" / "odd.md").read_text()
    section = text.split("### Built-in probes", 1)[1].split("\n#", 1)[0]
    table = "\n".join(line for line in section.splitlines() if line.startswith("|"))
    missing = sorted(
        {_documented_probe(n) for n in BUILT_IN_PROBES}
        - set(re.findall(r"`([^`]+)`", table))
    )
    assert not missing, f"docs/odd.md's Built-in probes table lacks {missing}"


def test_docs_api_lists_every_built_in_probe() -> None:
    """docs/api.md's ODD section names every built-in probe (#1934)."""
    text = (Path(__file__).resolve().parents[2] / "docs" / "api.md").read_text()
    section = text.split("## ODD (`autoware_carla_scenario.odd`)", 1)[1]
    section = section.split("\n## ", 1)[0]
    row = next(line for line in section.splitlines() if "| Built-in probes." in line)
    named = set(re.findall(r"`([^`]+)`", row))
    # The traffic probes are written `vehicle_<field>_mean`/`_std`.
    named |= {m.replace("_mean", "_std") for m in named if m.endswith("<field>_mean")}
    missing = sorted({_documented_probe(n) for n in BUILT_IN_PROBES} - named)
    assert not missing, f"docs/api.md's ODD section lacks the probes {missing}"
