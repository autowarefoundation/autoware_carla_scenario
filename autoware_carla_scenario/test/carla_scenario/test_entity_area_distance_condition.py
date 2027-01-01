"""Distance from an entity's body to an area of the map chosen by its ground,
and the closest it came (EntityAreaDistanceCondition, MapArea, utils.polygon),
across the levels of stacked roads (#2314), to lines as well as outlines, and
on one side of the body."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import lanelet2
import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    AreaGround,
    ComparisonRule,
    EntityAreaDistanceCondition,
    MapArea,
)
from autoware_carla_scenario.conditions import map_area_from_fields
from autoware_carla_scenario.conditions.composition.entity_area_distance import (
    _Outline,
)
from autoware_carla_scenario.conditions.map_area import (
    area_lanelet_ids,
    area_shapes,
    parse_attributes,
)
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.utils.polygon import (
    bounding_circle,
    edge_value,
    ground_box,
    path_edges,
    point_in_polygon,
    polygon_distance,
    polygon_distance_at,
    polygon_gap,
    polygon_gap_at,
    segments_distance_at,
    side_distance_at,
)

_DATA = Path(__file__).resolve().parents[3] / "data"

#: A crosswalk of the fixture map.
_CROSSWALK = 587


@pytest.fixture(scope="module")
def loaded_map() -> Iterator[MapManager]:
    """Load the fixture map once: an area is resolved on it."""
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(_DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm")
    yield manager
    MapManager._instance = saved


@pytest.fixture
def run_map(loaded_map: MapManager) -> Iterator[MapManager]:
    saved = MapManager._instance
    MapManager._instance = loaded_map
    yield loaded_map
    MapManager._instance = saved


# ---------------------------------------------------------------------------
# Polygons on the ground
# ---------------------------------------------------------------------------

#: An L, not convex: its notch, round (1.5, 1.5), is outside it.
_L = [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0)]


class TestPolygons:
    def test_a_point_in_the_notch_of_a_polygon_that_is_not_convex_is_outside(
        self,
    ) -> None:
        assert point_in_polygon((0.5, 2.5), _L)
        assert point_in_polygon((2.5, 0.5), _L)
        assert not point_in_polygon((2.0, 2.0), _L)

    def test_a_point_on_an_edge_is_inside(self) -> None:
        assert point_in_polygon((2.0, 1.0), _L)
        assert point_in_polygon((0.0, 0.0), _L)

    def test_the_corner_order_does_not_matter(self) -> None:
        assert not point_in_polygon((2.0, 2.0), list(reversed(_L)))
        assert point_in_polygon((0.5, 2.5), list(reversed(_L)))

    def test_a_box_in_the_notch_is_as_far_as_its_nearest_edge(self) -> None:
        box = [(1.5, 1.5), (2.5, 1.5), (2.5, 2.5), (1.5, 2.5)]
        assert polygon_distance(box, _L) == pytest.approx(0.5)

    def test_touching_overlapping_and_holding_are_all_zero(self) -> None:
        touching = [(3.0, 0.0), (4.0, 0.0), (4.0, 1.0), (3.0, 1.0)]
        overlapping = [(2.5, 0.5), (4.0, 0.5), (4.0, 2.0), (2.5, 2.0)]
        held = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
        assert polygon_distance(touching, _L) == 0.0
        assert polygon_distance(overlapping, _L) == 0.0
        assert polygon_distance(held, _L) == 0.0
        assert polygon_distance(_L, held) == 0.0

    def test_a_diagonal_gap_is_corner_to_corner(self) -> None:
        box = [(4.0, 2.0), (5.0, 2.0), (5.0, 3.0), (4.0, 3.0)]
        assert polygon_distance(box, _L) == pytest.approx(math.hypot(1.0, 1.0))

    def test_the_bounding_circle_holds_every_corner(self) -> None:
        x, y, radius = bounding_circle(_L)
        for px, py in _L:
            assert math.hypot(px - x, py - y) <= radius + 1e-12


class TestWhereTheDistanceIs:
    """Where on an area's outline the distance is read: an edge (from that
    corner to the next) and how far along it, so a height kept per corner can
    be read there (#2314)."""

    def test_a_corner_of_the_box_to_an_edge_of_the_area(self) -> None:
        # East of the L's foot (x 3, y 0..1), abreast of y 0.25.
        box = [(4.0, 0.25), (5.0, 0.25), (5.0, -0.75), (4.0, -0.75)]
        distance, edge, along = polygon_gap_at(box, _L)
        assert distance == pytest.approx(1.0)
        # Edge 1 runs (3, 0) -> (3, 1).
        assert (edge, along) == (1, pytest.approx(0.25))

    def test_a_corner_of_the_area_to_an_edge_of_the_box(self) -> None:
        # Above the L's top-right corner (1, 3), wider than the L.
        box = [(-2.0, 4.0), (4.0, 4.0), (4.0, 5.0), (-2.0, 5.0)]
        distance, edge, along = polygon_gap_at(box, _L)
        assert distance == pytest.approx(1.0)
        # Corner 4, (1, 3), or corner 5, (0, 3): both a metre off; the first
        # found is kept, at the corner itself.
        assert edge in (3, 4, 5)
        assert edge_value([0.0, 0.0, 0.0, 0.0, 7.0, 7.0], edge, along) == 7.0

    def test_the_gap_and_the_distance_are_the_located_ones(self) -> None:
        for box in (
            [(4.0, 2.0), (5.0, 2.0), (5.0, 3.0), (4.0, 3.0)],
            [(1.5, 1.5), (2.5, 1.5), (2.5, 2.5), (1.5, 2.5)],
        ):
            assert polygon_gap_at(box, _L)[0] == polygon_gap(box, _L)
            assert polygon_distance_at(box, _L, (0.0, 0.0))[0] == (
                polygon_distance(box, _L)
            )

    def test_over_the_area_it_is_read_nearest_the_middle(self) -> None:
        held = [(0.1, 2.0), (0.7, 2.0), (0.7, 2.6), (0.1, 2.6)]
        distance, edge, along = polygon_distance_at(held, _L, (0.4, 2.3))
        assert distance == 0.0
        # Nearest (0.4, 2.3): the left edge, (0, 3) -> (0, 0), 0.4 off; the
        # one at x 1, 0.6, and the top one, 0.7.
        assert edge == 5
        assert along == pytest.approx(0.7 / 3.0)

    def test_a_value_is_interpolated_along_the_edge_and_wraps(self) -> None:
        square = [1.0, 2.0, 3.0, 5.0]
        assert edge_value(square, 0, 0.5) == pytest.approx(1.5)
        assert edge_value(square, 3, 0.25) == pytest.approx(4.0)
        assert edge_value(square, 2, 0.0) == 3.0

    def test_nothing_to_measure_to_is_infinitely_far(self) -> None:
        assert polygon_gap_at([], _L) == (math.inf, -1, 0.0)
        assert polygon_distance_at(_L, [], (0.0, 0.0)) == (math.inf, -1, 0.0)


# ---------------------------------------------------------------------------
# MapArea: which ground
# ---------------------------------------------------------------------------


class TestMapArea:
    def test_attributes_are_key_value_pairs_and_a_bare_key_asks_for_any_value(
        self,
    ) -> None:
        assert parse_attributes("turn_direction=left, participant:pedestrian") == (
            ("turn_direction", "left"),
            ("participant:pedestrian", ""),
        )
        assert parse_attributes("") == ()

    @pytest.mark.parametrize("text", ["=left", "turn_direction="])
    def test_a_half_written_attribute_is_refused(self, text: str) -> None:
        with pytest.raises(ValueError, match="attribute"):
            parse_attributes(text)

    def test_from_fields_takes_the_ground_by_name(self) -> None:
        area = map_area_from_fields("junction", [12], "turn_direction=left")
        assert area == MapArea(
            AreaGround.JUNCTION, (12,), (("turn_direction", "left"),)
        )

    def test_a_bare_lanelet_id_is_the_one_lanelet(self) -> None:
        # The loop of int() failed on a bare id with a TypeError (#3765).
        assert map_area_from_fields("crosswalk", 587).lanelet_ids == (587,)
        assert MapArea(lanelet_ids=587).lanelet_ids == (587,)  # type: ignore[arg-type]
        assert MapArea(lanelet_ids=[1, 2.0]).lanelet_ids == (1, 2)  # type: ignore[arg-type]
        assert map_area_from_fields("crosswalk", None).lanelet_ids == ()

    @pytest.mark.parametrize("ids", [[587.5], [True], True, ["12"], "12", [None]])
    def test_a_lanelet_id_that_is_no_whole_number_is_refused(self, ids: Any) -> None:
        # int() read 587.5 as 587 and True as 1 (#3765), as EntityFilter
        # refuses them.
        with pytest.raises(ValueError, match="lanelet_ids"):
            map_area_from_fields("crosswalk", ids)
        with pytest.raises(ValueError, match="MapArea: lanelet_ids"):
            MapArea(lanelet_ids=ids)

    def test_an_unknown_ground_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unknown ground"):
            map_area_from_fields("PAVEMENT")

    @pytest.mark.parametrize("name", ["CROSSWALK", "crosswalk", " Crosswalk "])
    def test_a_ground_given_by_its_name_is_its_member(self, name: str) -> None:
        # Kept as text, it failed later on .on_surface or in describe() (#3796).
        area = MapArea(ground=name)  # type: ignore[arg-type]
        assert area.ground is AreaGround.CROSSWALK
        area.validate()
        assert area.describe() == "crosswalks"

    @pytest.mark.parametrize("ground", ["bogus", "", None, 1, "crosswalks"])
    def test_a_ground_that_is_no_member_is_refused(self, ground: Any) -> None:
        with pytest.raises(ValueError, match="MapArea: ground") as caught:
            MapArea(ground=ground)
        assert "SURFACE_RELIEF" in str(caught.value)

    def test_polygons_are_not_narrowed_by_picked_lanelets(self) -> None:
        with pytest.raises(ValueError, match="polygons, not lanelets"):
            MapArea(AreaGround.INTERSECTION_AREA, lanelet_ids=(12,)).validate()

    def test_it_describes_itself(self) -> None:
        area = MapArea(AreaGround.CROSSWALK, (587, 612), (("location", "urban"),))
        assert area.describe() == "crosswalks (lanelets 587, 612) where location=urban"


class TestMatching:
    def test_a_ground_of_lanelets_is_every_lanelet_of_its_subtype(
        self, run_map: MapManager
    ) -> None:
        lanelet_map = run_map.lanelet_map
        assert len(area_lanelet_ids(lanelet_map, MapArea(AreaGround.CROSSWALK))) == 84
        assert len(area_lanelet_ids(lanelet_map, MapArea(AreaGround.WALKWAY))) == 8

    def test_a_junction_is_its_turning_lanelets_narrowed_by_attributes(
        self, run_map: MapManager
    ) -> None:
        lefts = MapArea(AreaGround.JUNCTION, attributes=(("turn_direction", "left"),))
        # 103 lanelets are tagged left; 4 of them are turn pockets before a
        # junction, beside an untagged lane, and no junction lanelets (#3083).
        assert len(area_lanelet_ids(run_map.lanelet_map, lefts)) == 99

    def test_a_ground_of_polygons_reads_the_polygon_layer(
        self, run_map: MapManager
    ) -> None:
        shapes = area_shapes(run_map.lanelet_map, MapArea(AreaGround.DETECTION_AREA))
        assert [s.layer for s in shapes] == ["polygon", "polygon"]
        assert (
            area_lanelet_ids(run_map.lanelet_map, MapArea(AreaGround.DETECTION_AREA))
            == []
        )

    def test_every_point_of_an_outline_has_its_height(
        self, run_map: MapManager
    ) -> None:
        lanelet_map = run_map.lanelet_map
        for area in (MapArea(AreaGround.CROSSWALK), MapArea(AreaGround.DETECTION_AREA)):
            for shape in area_shapes(lanelet_map, area):
                assert len(shape.heights) == len(shape.points)
        (shape,) = area_shapes(
            lanelet_map, MapArea(AreaGround.CROSSWALK, lanelet_ids=(_CROSSWALK,))
        )
        corners = lanelet_map.laneletLayer[_CROSSWALK].polygon3d()
        assert shape.heights == [float(p.z) for p in corners]
        assert shape.points == [(float(p.x), float(p.y)) for p in corners]

    def test_picked_lanelets_narrow_it(self, run_map: MapManager) -> None:
        area = MapArea(AreaGround.CROSSWALK, lanelet_ids=(_CROSSWALK,))
        assert area_lanelet_ids(run_map.lanelet_map, area) == [_CROSSWALK]

    def test_a_picked_lanelet_of_another_ground_is_a_mistake_said(
        self, run_map: MapManager
    ) -> None:
        road = area_lanelet_ids(run_map.lanelet_map, MapArea(AreaGround.ROAD))[0]
        with pytest.raises(ValueError, match="not one of the crosswalks"):
            area_shapes(
                run_map.lanelet_map, MapArea(AreaGround.CROSSWALK, lanelet_ids=(road,))
            )

    def test_a_picked_lanelet_the_map_lacks_is_a_mistake_said(
        self, run_map: MapManager
    ) -> None:
        with pytest.raises(ValueError, match="not on the map"):
            area_shapes(
                run_map.lanelet_map,
                MapArea(AreaGround.CROSSWALK, lanelet_ids=(99999999,)),
            )


# ---------------------------------------------------------------------------
# The condition
# ---------------------------------------------------------------------------


def _ego(x: float, y: float, yaw: float = 0.0, z: float = 0.0) -> MagicMock:
    """A 4 m by 2 m vehicle, 1.6 m tall, whose box is centred on its origin in
    plan and stands on it: the origin is where its wheels meet the road at
    height *z*, as a CARLA vehicle's is."""
    actor = MagicMock()
    actor.attributes = {"role_name": "Ego"}
    transform = carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=yaw))
    actor.get_transform.return_value = transform
    actor.get_location.return_value = transform.location
    actor.bounding_box = carla.BoundingBox(
        carla.Location(0.0, 0.0, 0.8), carla.Vector3D(2.0, 1.0, 0.8)
    )
    return actor


def _world(*actors: MagicMock) -> MagicMock:
    world = MagicMock()
    world.get_actors.return_value = list(actors)
    return world


def _east_of_crosswalk(manager: MapManager, gap: float, lift: float = 0.0) -> MagicMock:
    """The ego, facing +x, its rear *gap* m east of the crosswalk's easternmost
    corner and abreast of it: no point of the crosswalk is east of that
    corner, so the gap is the distance.  It stands on the road at the
    corner's height in CARLA's frame, or *lift* m above it -- on a bridge."""
    offset_x, offset_y = manager.mgrs_offset
    shape = area_shapes(
        manager.lanelet_map, MapArea(AreaGround.CROSSWALK, lanelet_ids=(_CROSSWALK,))
    )[0]
    corner = max(
        (x - offset_x, -(y - offset_y), z - manager.z_offset)
        for (x, y), z in zip(shape.points, shape.heights)
    )
    return _ego(corner[0] + 2.0 + gap, corner[1], z=corner[2] + lift)


def _near_crosswalk(value: float = 0.5) -> EntityAreaDistanceCondition:
    return EntityAreaDistanceCondition(
        entity_name="Ego",
        area=MapArea(AreaGround.CROSSWALK, lanelet_ids=(_CROSSWALK,)),
        value=value,
        rule=ComparisonRule.LESS_THAN,
        label="near the crosswalk",
    )


class TestCondition:
    def test_it_measures_from_the_body_not_the_origin(
        self, run_map: MapManager
    ) -> None:
        condition = _near_crosswalk(value=3.5)
        result = condition.check(_world(_east_of_crosswalk(run_map, 3.0)), 1.0)
        assert result is not None
        # The origin is 5 m away; the body's rear, 3 m.
        assert (
            "3.00 m from crosswalks (lanelet 587), which is less than 3.50 m"
            in result.message
        )

    def test_it_keeps_the_closest_it_came_whether_or_not_it_fires(
        self, run_map: MapManager
    ) -> None:
        condition = _near_crosswalk()
        assert condition.closest_m is None
        for t, gap in ((1.0, 6.0), (2.0, 1.8), (3.0, 4.0)):
            assert condition.check(_world(_east_of_crosswalk(run_map, gap)), t) is None
        assert condition.closest_m == pytest.approx(1.8, abs=1e-3)
        assert condition.closest_at_s == 2.0
        details = condition.get_details()
        assert details["closest_m"] == pytest.approx(1.8, abs=1e-3)
        assert details["closest_at_s"] == 2.0
        assert details["closest_lanelet"] == _CROSSWALK
        assert details["area"] == "crosswalks (lanelet 587)"

    def test_over_the_area_is_zero(self, run_map: MapManager) -> None:
        condition = _near_crosswalk(value=0.1)
        result = condition.check(_world(_east_of_crosswalk(run_map, -1.0)), 1.0)
        assert result is not None
        assert condition.closest_m == 0.0

    def test_reset_forgets_the_closest(self, run_map: MapManager) -> None:
        condition = _near_crosswalk()
        condition.check(_world(_east_of_crosswalk(run_map, 2.0)), 1.0)
        condition.reset()
        assert condition.closest_m is None
        assert "closest_m" not in condition.get_details()

    def test_an_absent_entity_measures_nothing(self, run_map: MapManager) -> None:
        condition = _near_crosswalk()
        assert condition.check(_world(), 1.0) is None
        assert condition.closest_m is None

    def test_the_nearest_of_many_answers(self, run_map: MapManager) -> None:
        every = EntityAreaDistanceCondition(
            entity_name="Ego",
            area=MapArea(AreaGround.CROSSWALK),
            value=1000.0,
            label="any crosswalk",
        )
        picked = _near_crosswalk(value=1000.0)
        world = _world(_east_of_crosswalk(run_map, 1.0))
        every.check(world, 1.0)
        picked.check(world, 1.0)
        assert every.closest_m is not None and picked.closest_m is not None
        assert every.closest_m <= picked.closest_m

    def test_an_area_the_map_does_not_have_is_said_and_never_holds(
        self, run_map: MapManager, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Only the map can tell, so it is said, not refused: the validator
        accepts the card, and what it accepts builds (#1111)."""
        condition = EntityAreaDistanceCondition(
            entity_name="Ego",
            area=MapArea(AreaGround.PARKING_LOT),
            value=1000.0,
            label="parking",
        )
        assert condition.problem == "no parking lots on the map"
        assert "never holds" in caplog.text
        assert condition.check(_world(_east_of_crosswalk(run_map, 1.0)), 1.0) is None
        assert condition.get_details()["problem"] == "no parking lots on the map"
        assert condition.closest_m is None

    def test_a_picked_lanelet_of_another_ground_is_said_and_never_holds(
        self, run_map: MapManager
    ) -> None:
        road = area_lanelet_ids(run_map.lanelet_map, MapArea(AreaGround.ROAD))[0]
        condition = EntityAreaDistanceCondition(
            entity_name="Ego",
            area=MapArea(AreaGround.CROSSWALK, lanelet_ids=(road,)),
            value=1000.0,
            label="crosswalk",
        )
        assert "not one of the crosswalks" in condition.problem
        assert condition.check(_world(_east_of_crosswalk(run_map, 1.0)), 1.0) is None

    def test_an_area_no_map_could_hold_is_refused(self) -> None:
        with pytest.raises(ValueError, match="polygons, not lanelets"):
            EntityAreaDistanceCondition(
                entity_name="Ego",
                area=MapArea(AreaGround.PARKING_LOT, lanelet_ids=(1,)),
                value=1.0,
                label="parking",
            )

    def test_levels_must_be_one_of_three(self, run_map: MapManager) -> None:
        with pytest.raises(ValueError, match="levels must be one of"):
            EntityAreaDistanceCondition(
                entity_name="Ego",
                area=MapArea(AreaGround.CROSSWALK),
                value=1.0,
                label="crosswalk",
                levels="above",
            )
        assert _near_crosswalk().levels == "measure"


# ---------------------------------------------------------------------------
# Levels of road (#2314)
# ---------------------------------------------------------------------------


def _levels_condition(levels: str, area: MapArea) -> EntityAreaDistanceCondition:
    return EntityAreaDistanceCondition(
        entity_name="Ego",
        area=area,
        value=0.5,
        label="at a crosswalk",
        levels=levels,
    )


class TestOneLevel:
    """On the fixture map, which has no stacked roads, the three ways of
    counting levels agree with each other -- and so with the plan the
    condition measured in before levels counted."""

    def test_the_closest_is_the_same_however_levels_count(
        self, run_map: MapManager
    ) -> None:
        offset_x, offset_y = run_map.mgrs_offset
        shapes = area_shapes(run_map.lanelet_map, MapArea(AreaGround.CROSSWALK))
        egos: list[MagicMock] = []
        # Over, beside and some way off a spread of the map's crosswalks,
        # standing on the road at the crosswalk's height there.
        for shape in shapes[::7]:
            x0, y0 = shape.points[0]
            z0 = shape.heights[0] - run_map.z_offset
            for dx, dy in ((0.0, 0.0), (3.0, 0.0), (0.0, -8.0), (20.0, 20.0)):
                egos.append(_ego(x0 - offset_x + dx, -(y0 - offset_y) + dy, z=z0))
        assert len(egos) >= 40
        area = MapArea(AreaGround.CROSSWALK)
        by_levels = {
            levels: _levels_condition(levels, area)
            for levels in ("measure", "ignore", "plan")
        }
        for index, ego in enumerate(egos):
            world = _world(ego)
            answers = []
            for condition in by_levels.values():
                condition.reset()
                condition.check(world, float(index))
                answers.append(
                    (condition.closest_m, condition.get_details().get("closest"))
                )
            assert answers[0] == answers[1] == answers[2], index

    def test_a_crosswalk_the_ego_stands_by_is_as_near_as_before(
        self, run_map: MapManager
    ) -> None:
        for levels in ("measure", "ignore", "plan"):
            condition = _levels_condition(
                levels, MapArea(AreaGround.CROSSWALK, lanelet_ids=(_CROSSWALK,))
            )
            condition.check(_world(_east_of_crosswalk(run_map, 1.8)), 1.0)
            assert condition.closest_m == pytest.approx(1.8, abs=1e-3)

    def test_a_crosswalk_a_level_below_is_that_far(self, run_map: MapManager) -> None:
        """The issue's example: the ego on a road 6 m over the crosswalk."""
        area = MapArea(AreaGround.CROSSWALK, lanelet_ids=(_CROSSWALK,))
        over = _world(_east_of_crosswalk(run_map, -1.0, lift=6.0))
        measured = _levels_condition("measure", area)
        assert measured.check(over, 1.0) is None
        assert measured.closest_m == pytest.approx(6.0, abs=0.1)
        plan = _levels_condition("plan", area)
        assert plan.check(over, 1.0) is not None
        assert plan.closest_m == 0.0
        ignored = _levels_condition("ignore", area)
        assert ignored.check(over, 1.0) is None
        assert ignored.closest_m is None


#: The two levels of the synthetic map: a street, and a bridge over it.
_STREET_Z = 0.0
_BRIDGE_Z = 6.5


def _crosswalk(x0: float, x1: float, z0: float, z1: float) -> "lanelet2.core.Lanelet":
    """A crosswalk lanelet from x *x0* to *x1*, y -3..3, rising from *z0* at
    its west end to *z1* at its east end, in the Lanelet2 map's frame."""
    core = lanelet2.core
    left = core.LineString3d(
        core.getId(),
        [
            core.Point3d(core.getId(), x0, 3.0, z0),
            core.Point3d(core.getId(), x1, 3.0, z1),
        ],
    )
    right = core.LineString3d(
        core.getId(),
        [
            core.Point3d(core.getId(), x0, -3.0, z0),
            core.Point3d(core.getId(), x1, -3.0, z1),
        ],
    )
    lanelet = core.Lanelet(core.getId(), left, right)
    lanelet.attributes["subtype"] = "crosswalk"
    return lanelet


@pytest.fixture
def stacked_map() -> Iterator[dict[str, int]]:
    """A map of two crosswalks, one over the other in plan: one on the street
    (x 0..10), one on a bridge over it (x 2..12), and a third climbing a ramp
    from the street to the bridge (x 30..60) -- built here rather than read,
    with the Lanelet2 map's frame CARLA's but for the flipped y."""
    street = _crosswalk(0.0, 10.0, _STREET_Z, _STREET_Z)
    bridge = _crosswalk(2.0, 12.0, _BRIDGE_Z, _BRIDGE_Z)
    ramp = _crosswalk(30.0, 60.0, _STREET_Z, _BRIDGE_Z)
    lanelet_map = lanelet2.core.LaneletMap()
    for lanelet in (street, bridge, ramp):
        lanelet_map.add(lanelet)
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager._lanelet_map = lanelet_map
    manager._mgrs_offset = (0.0, 0.0)
    manager._z_offset = 0.0
    yield {"street": street.id, "bridge": bridge.id, "ramp": ramp.id}
    MapManager._instance = saved


class TestStacked:
    def test_over_both_the_one_on_the_ego_s_level_is_under_it(
        self, stacked_map: dict[str, int]
    ) -> None:
        area = MapArea(AreaGround.CROSSWALK)
        for z, level in ((_STREET_Z, "street"), (_BRIDGE_Z, "bridge")):
            for levels in ("measure", "ignore"):
                condition = _levels_condition(levels, area)
                assert condition.check(_world(_ego(6.0, 0.0, z=z)), 1.0) is not None
                assert condition.closest_m == 0.0
                assert condition.get_details()["closest_lanelet"] == stacked_map[level]

    def test_beside_both_the_other_level_is_measured_through_the_height(
        self, stacked_map: dict[str, int]
    ) -> None:
        """East of both, 2 m clear of the bridge's crosswalk and 4 m of the
        street's: on the street, the street's is 4 m away and the bridge's,
        4.9 m over the ego's roof, further."""
        area = MapArea(AreaGround.CROSSWALK)
        street = stacked_map["street"]
        condition = _levels_condition("measure", area)
        condition.check(_world(_ego(16.0, 0.0, z=_STREET_Z)), 1.0)
        assert condition.closest_m == pytest.approx(4.0)
        assert condition.get_details()["closest_lanelet"] == street
        plan = _levels_condition("plan", area)
        plan.check(_world(_ego(16.0, 0.0, z=_STREET_Z)), 1.0)
        assert plan.closest_m == pytest.approx(2.0)
        assert plan.get_details()["closest_lanelet"] == stacked_map["bridge"]

    def test_only_the_other_level_is_its_distance_through_the_height(
        self, stacked_map: dict[str, int]
    ) -> None:
        """Picked alone, the bridge's crosswalk from the street under it: its
        deck is 4.9 m over the ego's 1.6 m roof."""
        area = MapArea(AreaGround.CROSSWALK, lanelet_ids=(stacked_map["bridge"],))
        under = _world(_ego(6.0, 0.0, z=_STREET_Z))
        measured = _levels_condition("measure", area)
        assert measured.check(under, 1.0) is None
        assert measured.closest_m == pytest.approx(_BRIDGE_Z - 1.6)
        ignored = _levels_condition("ignore", area)
        assert ignored.check(under, 1.0) is None
        assert ignored.closest_m is None
        plan = _levels_condition("plan", area)
        assert plan.check(under, 1.0) is not None
        assert plan.closest_m == 0.0

    def test_on_a_ramp_the_height_is_read_where_the_ego_is(
        self, stacked_map: dict[str, int]
    ) -> None:
        """A ramp spans both levels; it is near the ego that stands on it
        wherever on it that is, which one height span per outline would not
        tell from an ego beside it on the other level."""
        area = MapArea(AreaGround.CROSSWALK, lanelet_ids=(stacked_map["ramp"],))
        for x in (31.0, 45.0, 59.0):
            z = _BRIDGE_Z * (x - 30.0) / 30.0
            condition = _levels_condition("measure", area)
            assert condition.check(_world(_ego(x, 0.0, z=z)), 1.0) is not None
            assert condition.closest_m == 0.0
        # Beside its foot, but on the bridge's level: 2 m in plan, 6.5 m up.
        beside = _levels_condition("measure", area)
        beside.check(_world(_ego(26.0, 0.0, z=_BRIDGE_Z)), 1.0)
        assert beside.closest_m == pytest.approx(math.hypot(2.0, _BRIDGE_Z))

    def test_the_skip_by_level_finds_what_measuring_every_outline_finds(
        self, stacked_map: dict[str, int]
    ) -> None:
        area = MapArea(AreaGround.CROSSWALK)
        condition = _levels_condition("measure", area)
        outlines = condition._outlines
        for x in (-8.0, 1.0, 6.0, 11.0, 14.0, 20.0, 29.0, 40.0, 63.0):
            for y in (-9.0, 0.0, 4.5):
                for z in (_STREET_Z, 2.0, _BRIDGE_Z, 9.0):
                    ego = _ego(x, y, yaw=30.0, z=z)
                    measured = condition._measure(_world(ego))
                    assert measured is not None
                    box = ground_box(ego, ego.get_transform())
                    body = (z, z + 1.6)
                    every = [
                        condition._outline_distance(outline, box, body, False)
                        for outline in outlines
                    ]
                    assert measured[0] == pytest.approx(min(every)), (x, y, z)

    def test_inside_a_wide_area_on_a_hill_it_is_on_the_ego_s_level(
        self, stacked_map: dict[str, int]
    ) -> None:
        """An intersection's area, 40 m by 100 m, falling 9 % eastward: the
        ego in it, 12 m from its east edge, stands 1.08 m above that edge --
        clear of it by more than a metre, but no more than the road falls
        over the 12 m, so the edge is on its level and the ego is in the
        area, not 1.08 m from it."""
        condition = _levels_condition("measure", MapArea(AreaGround.CROSSWALK))
        corners = [(0.0, -50.0), (40.0, -50.0), (40.0, 50.0), (0.0, 50.0)]
        condition._outlines = [
            _Outline(corners, [-0.09 * x for x, _y in corners], "polygon", 1)
        ]
        inside = _world(_ego(28.0, 0.0, z=-0.09 * 28.0))
        assert condition.check(inside, 1.0) is not None
        assert condition.closest_m == 0.0
        # 6 m below the road there, in a tunnel under it: another level, its
        # east edge (3.6 m down) 3.32 m over the ego's 1.6 m roof.
        under = _levels_condition("measure", MapArea(AreaGround.CROSSWALK))
        under._outlines = condition._outlines
        assert under.check(_world(_ego(28.0, 0.0, z=-0.09 * 28.0 - 6.0)), 1.0) is None
        assert under.closest_m == pytest.approx(-3.6 - (-0.09 * 28.0 - 6.0 + 1.6))

    def test_further_down_a_hill_is_the_same_level(
        self, stacked_map: dict[str, int]
    ) -> None:
        """From 40 m east of the ramp's top, 3.5 m below it: its deck is clear
        of the ego's roof by 1.9 m, but within a road's grade (10 %) of the
        plan, so it is a road climbing to it, not another level: the plan
        distance.  3.5 m further down, it would be the next level."""
        area = MapArea(AreaGround.CROSSWALK, lanelet_ids=(stacked_map["ramp"],))
        condition = _levels_condition("measure", area)
        condition.check(_world(_ego(102.0, 0.0, z=_BRIDGE_Z - 3.5)), 1.0)
        assert condition.closest_m == pytest.approx(40.0)
        lower = _levels_condition("measure", area)
        lower.check(_world(_ego(102.0, 0.0, z=_BRIDGE_Z - 7.0)), 1.0)
        assert lower.closest_m == pytest.approx(math.hypot(40.0, 7.0 - 1.6))


# ---------------------------------------------------------------------------
# Lines: the linestring layer, and one side of the body
# ---------------------------------------------------------------------------


def _line(
    points: list[tuple[float, float]], kind: str = "road_border", z: float = 0.0
) -> "lanelet2.core.LineString3d":
    """A linestring of type *kind* through *points*, ``(x, y)`` in CARLA's
    frame -- the Lanelet2 map's here but for the flipped y -- at height *z*."""
    core = lanelet2.core
    line = core.LineString3d(
        core.getId(), [core.Point3d(core.getId(), x, -y, z) for x, y in points]
    )
    line.attributes["type"] = kind
    return line


def _lined_map(*lines: "lanelet2.core.LineString3d") -> MapManager:
    """A run map holding only *lines* (and whatever is added to it later)."""
    lanelet_map = lanelet2.core.LaneletMap()
    for line in lines:
        lanelet_map.add(line)
    MapManager.reset()
    manager = MapManager.get_instance()
    manager._lanelet_map = lanelet_map
    manager._mgrs_offset = (0.0, 0.0)
    manager._z_offset = 0.0
    return manager


@pytest.fixture
def saved_map() -> Iterator[None]:
    saved = MapManager._instance
    yield
    MapManager._instance = saved


_BORDERS = MapArea(AreaGround.LINESTRING, attributes=(("type", "road_border"),))


def _to_borders(
    side: Any = None, levels: str = "measure", area: MapArea = _BORDERS
) -> EntityAreaDistanceCondition:
    return EntityAreaDistanceCondition(
        entity_name="Ego",
        area=area,
        value=0.5,
        rule=ComparisonRule.LESS_THAN_OR_EQUAL,
        label="off the road border",
        levels=levels,
        side=side,
    )


def _closest(condition: EntityAreaDistanceCondition, ego: MagicMock) -> Any:
    condition.reset()
    condition.check(_world(ego), 1.0)
    return condition.closest_m


class TestLineGeometry:
    def test_an_open_path_does_not_join_its_last_point_to_its_first(self) -> None:
        assert list(path_edges(4, closed=False)) == [0, 1, 2]
        assert list(path_edges(4, closed=True)) == [0, 1, 2, 3]
        assert list(path_edges(1, closed=False)) == [0]
        assert list(path_edges(0, closed=False)) == []

    def test_a_box_inside_a_u_of_line_is_as_far_as_the_nearest_segment(
        self,
    ) -> None:
        u = [(-10.0, -3.0), (10.0, -3.0), (10.0, 3.0), (-10.0, 3.0)]
        box = [(2.0, -1.0), (2.0, 1.0), (-2.0, 1.0), (-2.0, -1.0)]
        distance, edge, _along = segments_distance_at(
            box, u, path_edges(4, False), (0.0, 0.0)
        )
        assert distance == pytest.approx(2.0)
        assert edge in (0, 2)
        # The same points as an outline hold the box.
        assert polygon_distance(box, u) == 0.0

    def test_touching_or_crossing_is_zero_read_nearest_the_middle(self) -> None:
        box = [(2.0, -1.0), (2.0, 1.0), (-2.0, 1.0), (-2.0, -1.0)]
        crossing = [(1.0, -5.0), (1.0, 5.0)]
        distance, edge, along = segments_distance_at(
            box, crossing, path_edges(2, False), (0.0, 0.0)
        )
        assert (distance, edge, along) == (0.0, 0, pytest.approx(0.5))
        touching = [(-5.0, 1.0), (5.0, 1.0)]
        assert segments_distance_at(box, touching, [0], (0.0, 0.0))[0] == 0.0

    def test_a_segment_counts_for_the_side_of_the_box_it_is_nearer(self) -> None:
        # Facing +x in CARLA's frame, whose +y is to the right: front left
        # (2, -1), front right (2, 1), rear right, rear left.
        box = [(2.0, -1.0), (2.0, 1.0), (-2.0, 1.0), (-2.0, -1.0)]
        on_left = [(-5.0, -3.0), (5.0, -3.0)]
        distance, edge, along = side_distance_at(box, on_left, [0], left=True)
        # Along the side, as near from front to rear: read abreast of one of
        # its ends, x 2 or -2.
        assert (distance, edge) == (pytest.approx(2.0), 0)
        assert along in (pytest.approx(0.3), pytest.approx(0.7))
        assert side_distance_at(box, on_left, [0], left=False)[0] == math.inf
        on_right = [(-5.0, 4.0), (5.0, 4.0)]
        assert side_distance_at(box, on_right, [0], left=False)[0] == (
            pytest.approx(3.0)
        )
        assert side_distance_at(box, on_right, [0], left=True)[0] == math.inf

    def test_across_the_whole_box_is_zero_from_both_sides(self) -> None:
        box = [(2.0, -1.0), (2.0, 1.0), (-2.0, 1.0), (-2.0, -1.0)]
        across = [(1.0, -5.0), (1.0, 5.0)]
        for left in (True, False):
            assert side_distance_at(box, across, [0], left=left)[0] == 0.0

    def test_through_the_front_face_alone_is_zero_from_neither_side(self) -> None:
        """Poking into the box through its front face on its middle: 1 m
        from both long sides, so it counts for the right one, at 1 m -- and
        the whole box touches it."""
        box = [(2.0, -1.0), (2.0, 1.0), (-2.0, 1.0), (-2.0, -1.0)]
        poking = [(1.0, 0.0), (3.0, 0.0)]
        assert side_distance_at(box, poking, [0], left=True)[0] == math.inf
        assert side_distance_at(box, poking, [0], left=False)[0] == (pytest.approx(1.0))
        assert segments_distance_at(box, poking, [0], (0.0, 0.0))[0] == 0.0
        # Off to the left of the middle, nearer the left side.
        off_left = [(1.0, -0.5), (3.0, -0.5)]
        assert side_distance_at(box, off_left, [0], left=True)[0] == (
            pytest.approx(0.5)
        )
        assert side_distance_at(box, off_left, [0], left=False)[0] == math.inf

    def test_touching_one_side_leaves_the_other_alone(self) -> None:
        box = [(2.0, -1.0), (2.0, 1.0), (-2.0, 1.0), (-2.0, -1.0)]
        # From inside the box out through its left side.
        through_left = [(0.0, 0.5), (0.0, -3.0)]
        assert side_distance_at(box, through_left, [0], left=True)[0] == 0.0
        assert side_distance_at(box, through_left, [0], left=False)[0] == math.inf


class TestLinestringGround:
    def test_it_reads_the_linestring_layer_as_open_lines(self, saved_map: None) -> None:
        border = _line([(-20.0, -3.0), (20.0, -3.0)])
        curb = _line([(-20.0, 3.0), (20.0, 3.0)], kind="curbstone")
        manager = _lined_map(border, curb)
        shapes = area_shapes(manager.lanelet_map, _BORDERS)
        assert [(s.layer, s.element_id, s.closed) for s in shapes] == [
            ("linestring", border.id, False)
        ]
        assert shapes[0].points == [(-20.0, 3.0), (20.0, 3.0)]
        assert shapes[0].heights == [0.0, 0.0]
        every = area_shapes(manager.lanelet_map, MapArea(AreaGround.LINESTRING))
        assert {s.element_id for s in every} == {border.id, curb.id}
        assert area_lanelet_ids(manager.lanelet_map, _BORDERS) == []

    def test_the_fixture_map_has_road_borders(self, run_map: MapManager) -> None:
        shapes = area_shapes(run_map.lanelet_map, _BORDERS)
        assert shapes
        assert all(not s.closed and s.layer == "linestring" for s in shapes)

    def test_it_is_narrowed_by_attributes_not_by_picked_lanelets(self) -> None:
        with pytest.raises(ValueError, match="lines, not lanelets"):
            MapArea(AreaGround.LINESTRING, lanelet_ids=(12,)).validate()
        area = map_area_from_fields("linestring", None, "type=road_border")
        assert area == _BORDERS
        assert area.describe() == "linestrings where type=road_border"
        assert AreaGround.LINESTRING.on_linestrings
        assert not AreaGround.LINESTRING.on_lanelets
        assert not AreaGround.LINESTRING.on_surface
        assert not AreaGround.POLYGON.on_linestrings

    def test_a_body_along_a_line_is_as_far_as_it_never_inside(
        self, saved_map: None
    ) -> None:
        """A border drawn round three sides of the ego, and back along the
        fourth: as a line it holds nothing, so the ego is 2 m from it, not
        over it."""
        _lined_map(_line([(-10.0, -3.0), (10.0, -3.0), (10.0, 3.0), (-10.0, 3.0)]))
        condition = _to_borders()
        assert condition.check(_world(_ego(0.0, 0.0)), 1.0) is None
        assert condition.closest_m == pytest.approx(2.0)
        assert condition.get_details()["closest_linestring"] > 0

    def test_touching_or_crossing_a_line_is_zero(self, saved_map: None) -> None:
        _lined_map(_line([(-20.0, -3.0), (20.0, -3.0)]))
        condition = _to_borders()
        # Its left side on the border, then over it.
        for y in (-2.0, -2.5):
            assert condition.check(_world(_ego(0.0, y)), 1.0) is not None
            assert condition.closest_m == 0.0
        # Turned across it, its nose over it.
        assert _closest(condition, _ego(0.0, -1.5, yaw=90.0)) == 0.0
        assert _closest(condition, _ego(0.0, 0.0, yaw=90.0)) == pytest.approx(1.0)

    def test_a_curbstone_is_left_out_when_asking_for_road_borders(
        self, saved_map: None
    ) -> None:
        _lined_map(
            _line([(-20.0, -3.0), (20.0, -3.0)]),
            _line([(-20.0, -1.5), (20.0, -1.5)], kind="curbstone"),
        )
        assert _closest(_to_borders(), _ego(0.0, 0.0)) == pytest.approx(2.0)
        every = _to_borders(area=MapArea(AreaGround.LINESTRING))
        assert _closest(every, _ego(0.0, 0.0)) == pytest.approx(0.5)


class TestSide:
    """The ego facing +x, a border 2 m off its left side (CARLA's -y) and
    another 4 m off its right."""

    @pytest.fixture
    def lanes(self, saved_map: None) -> dict[str, int]:
        left = _line([(-20.0, -3.0), (20.0, -3.0)])
        right = _line([(-20.0, 5.0), (20.0, 5.0)])
        _lined_map(left, right)
        return {"left": left.id, "right": right.id}

    def test_each_side_is_its_own_border(self, lanes: dict[str, int]) -> None:
        ego = _ego(0.0, 0.0)
        for side, expected in (("left", 2.0), ("right", 4.0), (None, 2.0)):
            condition = _to_borders(side)
            assert _closest(condition, ego) == pytest.approx(expected), side
        right = _to_borders("right")
        right.check(_world(ego), 1.0)
        details = right.get_details()
        assert details["closest_linestring"] == lanes["right"]
        assert details["side"] == "right"
        assert "side" not in _to_borders().get_details()

    def test_the_sides_turn_with_the_ego(self, lanes: dict[str, int]) -> None:
        facing_back = _ego(0.0, 0.0, yaw=180.0)
        assert _closest(_to_borders("left"), facing_back) == pytest.approx(4.0)
        assert _closest(_to_borders("right"), facing_back) == pytest.approx(2.0)
        # Turned a little to the left, toward the left border: its front left
        # corner nears it.
        turned = _ego(0.0, 0.0, yaw=-10.0)
        yaw = math.radians(10.0)
        front_left = math.sin(yaw) * 2.0 + math.cos(yaw) * 1.0
        assert _closest(_to_borders("left"), turned) == pytest.approx(3.0 - front_left)

    def test_a_side_with_no_line_measures_nothing(self, saved_map: None) -> None:
        _lined_map(_line([(-20.0, -3.0), (20.0, -3.0)]))
        condition = _to_borders("right")
        assert condition.check(_world(_ego(0.0, 0.0)), 1.0) is None
        assert condition.closest_m is None

    def test_a_line_across_the_body_is_on_both_sides(self, saved_map: None) -> None:
        _lined_map(_line([(1.0, -10.0), (1.0, 10.0)]))
        for side in ("left", "right"):
            assert _closest(_to_borders(side), _ego(0.0, 0.0)) == 0.0

    def test_a_line_through_the_nose_alone_touches_neither_side(
        self, saved_map: None
    ) -> None:
        """A border ending inside the ego's nose, on its middle: the body
        touches it, but neither side does -- it is 1 m from both, so it
        counts for the right."""
        _lined_map(_line([(1.0, 0.0), (8.0, 0.0)]))
        ego = _ego(0.0, 0.0)
        assert _closest(_to_borders(), ego) == 0.0
        assert _closest(_to_borders("left"), ego) is None
        assert _closest(_to_borders("right"), ego) == pytest.approx(1.0)

    def test_one_line_is_split_between_the_sides(self, saved_map: None) -> None:
        """A border that runs along the left, turns across the road ahead
        and back along the right: its far segment ahead counts for neither
        side more than the side ones do."""
        _lined_map(_line([(-20.0, -3.0), (10.0, -3.0), (10.0, 5.0), (-20.0, 5.0)]))
        assert _closest(_to_borders("left"), _ego(0.0, 0.0)) == pytest.approx(2.0)
        assert _closest(_to_borders("right"), _ego(0.0, 0.0)) == pytest.approx(4.0)

    def test_a_side_of_an_outline_is_its_edges_on_that_side(
        self, saved_map: None
    ) -> None:
        """A side reads an outline's edges as segments: the ego inside an
        area is as far from its left edge as that is, not over the area."""
        manager = _lined_map()
        core = lanelet2.core
        polygon = core.Polygon3d(
            core.getId(),
            [
                core.Point3d(core.getId(), x, -y, 0.0)
                for x, y in ((-10.0, -3.0), (10.0, -3.0), (10.0, 5.0), (-10.0, 5.0))
            ],
        )
        polygon.attributes["type"] = "intersection_area"
        manager.lanelet_map.add(polygon)
        area = MapArea(AreaGround.INTERSECTION_AREA)
        assert _closest(_to_borders(area=area), _ego(0.0, 0.0)) == 0.0
        assert _closest(_to_borders("left", area=area), _ego(0.0, 0.0)) == (
            pytest.approx(2.0)
        )
        assert _closest(_to_borders("right", area=area), _ego(0.0, 0.0)) == (
            pytest.approx(4.0)
        )

    def test_a_side_must_be_left_or_right(self, lanes: dict[str, int]) -> None:
        with pytest.raises(ValueError, match="side must be one of"):
            _to_borders("both")


class TestLineLevels:
    """A border on the street 2 m off the ego's left, and one on a bridge
    overhead 1 m off it."""

    @pytest.fixture
    def stacked(self, saved_map: None) -> dict[str, int]:
        street = _line([(-20.0, -3.0), (20.0, -3.0)], z=_STREET_Z)
        bridge = _line([(-20.0, -2.0), (20.0, -2.0)], z=_BRIDGE_Z)
        _lined_map(street, bridge)
        return {"street": street.id, "bridge": bridge.id}

    def test_another_level_counts_as_levels_says(self, stacked: dict[str, int]) -> None:
        ego = _ego(0.0, 0.0, z=_STREET_Z)
        ignored = _to_borders("left", levels="ignore")
        assert _closest(ignored, ego) == pytest.approx(2.0)
        assert ignored.get_details()["closest_linestring"] == stacked["street"]
        plan = _to_borders("left", levels="plan")
        assert _closest(plan, ego) == pytest.approx(1.0)
        assert plan.get_details()["closest_linestring"] == stacked["bridge"]
        assert _closest(_to_borders("left"), ego) == pytest.approx(2.0)

    def test_only_the_other_level_is_through_the_height(self, saved_map: None) -> None:
        _lined_map(_line([(-20.0, -2.0), (20.0, -2.0)], z=_BRIDGE_Z))
        ego = _ego(0.0, 0.0, z=_STREET_Z)
        assert _closest(_to_borders("left"), ego) == pytest.approx(
            math.hypot(1.0, _BRIDGE_Z - 1.6)
        )
        assert _closest(_to_borders("left", levels="ignore"), ego) is None
        # Under it, crossing it in plan.
        assert _closest(_to_borders(levels="plan"), _ego(0.0, -2.0)) == 0.0
        assert _closest(_to_borders(levels="ignore"), _ego(0.0, -2.0)) is None

    def test_the_skip_by_level_finds_what_measuring_every_line_finds(
        self, stacked: dict[str, int]
    ) -> None:
        for side in (None, "left", "right"):
            condition = _to_borders(side)
            for x, y, z, yaw in (
                (0.0, 0.0, _STREET_Z, 0.0),
                (3.0, -6.0, _BRIDGE_Z, 30.0),
                (30.0, 2.0, 3.0, 120.0),
                (-25.0, -2.5, _STREET_Z, 200.0),
            ):
                ego = _ego(x, y, yaw=yaw, z=z)
                box = ground_box(ego, ego.get_transform())
                every = [
                    condition._outline_distance(outline, box, (z, z + 1.6), False)
                    for outline in condition._outlines
                ]
                measured = condition._measure(_world(ego))
                if min(every) == math.inf:
                    assert measured is None
                else:
                    assert measured is not None
                    assert measured[0] == pytest.approx(min(every)), (side, x, y)
