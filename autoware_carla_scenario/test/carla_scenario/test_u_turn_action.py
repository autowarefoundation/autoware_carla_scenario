"""The U-Turn card: a vehicle turned round mid-block into the opposite lane (#3608).

The vehicle is the trajectory tests' fake with a light state (the Reverse
card's); the map is a synthetic one of four straight roads along the map's
x axis (CARLA's, y flipped), each three 20 m lanelets long:

* a **two-way** road: an eastbound lane ``E0 E1 E2`` (centreline y = 0) and
  a westbound one ``W2 W1 W0`` (y = 3.5) sharing the bound between them;
* a **one-way** road at y = -50, eastbound only;
* a road whose two directions a 2 m **median** parts, no lanelet across it
  (y = -100 and -94.5);
* a road whose two directions share a **kerb** (y = -150 and -146.5);
* a road whose two directions a 2 m gap with a **fence** down it parts
  (y = -250 and -244.5);
* two-way **aisles** mapped as two lanelets over one another, one each way,
  as the fixture map's car parks and driveways are: at y = -300 the
  westbound one 0.5 m off the eastbound, at y = -350 right over it;
* a **junction** lanelet, tagged ``turn_direction`` (y = -200);
* a two-way road whose **median tapers** open 0.5 m ahead of x = 30: the
  westbound lane runs 4 m further north from x = 32 on (y = -400);
* a road whose two directions touch, each with its own bound there, the
  westbound one a **kerb** (y = -450);
* a **crosswalk** (y = -500);
* a two-way road whose lanes both **narrow** 0.55 m for 0.6 m at x = 30.5,
  leaving a hole in the middle (y = -550);
* two two-way roads with a short **fence** on the middle line at
  x = 30.2-30.8, one on the road (y = -600), one 5 m above it (y = -650).

A lanelet's left bound is on its left as it goes: the westbound lane's is
the middle line.

With ``mirror`` the map is reflected across its x axis, so the opposite lane
is on the right, as in left-hand traffic.  No CARLA server.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

# autoware_lanelet2_extension_python must be imported before lanelet2.
import autoware_lanelet2_extension_python.projection  # noqa: F401
import lanelet2.routing
import lanelet2.traffic_rules
import typesafe_carla.carla as carla

from autoware_carla_scenario import TurnIndicatorAction, UTurnAction
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.u_turn import (
    ARC_STEP_M,
    MIN_RADIUS_M,
    u_turn_path,
)
from autoware_carla_scenario.authoring import registry
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import ScenarioDocument, read_document
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.conditions import ElapsedTimeCondition
from autoware_carla_scenario.actions.base import reset_control_slots
from autoware_carla_scenario.control_domain import ControlDomain
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.stacked import height_at
from autoware_carla_scenario.entity.registry import (
    register_entity,
    register_pedestrian_entity,
    unregister_entity,
)

from .test_reverse_action import _LitActor, _LitEntity
from autoware_carla_scenario.utils.turn_indicator import TurnIndicatorState
from autoware_carla_scenario.trajectory.relative_lane import (
    _centreline,
    _heading_at,
    _length,
    _point_at,
)

from .test_routing_trajectory_action import _run

_DATA = Path(__file__).resolve().parents[3] / "data"

E0, E1, E2, W0, W1, W2 = 201, 202, 203, 211, 212, 213
ONE_WAY, MEDIAN_E, MEDIAN_W, KERB_E, KERB_W = 301, 401, 402, 501, 502
JUNCTION, FENCE_E, FENCE_W, AISLE_E, AISLE_W = 601, 701, 702, 801, 802
AISLE2_E, AISLE2_W = 803, 804
TAPER_E, TAPER_W1, TAPER_W2, TAPER_W3 = 901, 902, 903, 904
KERB2_E, KERB2_W, CROSSWALK = 951, 952, 991
HOLE_E, HOLE_W = (1101, 1102, 1103), (1111, 1112, 1113)
FENCED_E, FENCED_W, HIGH_FENCE_E, HIGH_FENCE_W = 1201, 1202, 1251, 1252

_LANE = {"type": "lanelet", "subtype": "road", "location": "urban", "one_way": "yes"}
_LEFT = int(carla.VehicleLightState.LeftBlinker)
_RIGHT = int(carla.VehicleLightState.RightBlinker)
_LOW_BEAM = int(carla.VehicleLightState.LowBeam)


def _map(mirror: bool) -> Any:
    """The four roads of the module docstring, reflected with *mirror*."""
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    next_id = iter(range(1000, 100000))
    flip = -1.0 if mirror else 1.0

    def through(points: list[Any], kind: str = "line_thin") -> Any:
        return LineString3d(
            next(next_id), points, AttributeMap({"type": kind, "subtype": "solid"})
        )

    def point(x: float, y: float) -> Any:
        return Point3d(next(next_id), x, flip * y, 0.0)

    def line(y: float, xs: list[float], kind: str = "line_thin") -> Any:
        return LineString3d(
            next(next_id),
            [Point3d(next(next_id), x, flip * y, 0.0) for x in xs],
            AttributeMap({"type": kind, "subtype": "solid"}),
        )

    def pieces(whole: Any) -> list[Any]:
        return [
            LineString3d(next(next_id), [whole[i], whole[i + 1]], whole.attributes)
            for i in range(len(whole) - 1)
        ]

    def lane(lanelet_id: int, left: Any, right: Any, **tags: str) -> Any:
        # Mirrored, the lane's left and right change places.
        if mirror:
            left, right = right, left
        return Lanelet(lanelet_id, left, right, AttributeMap({**_LANE, **tags}))

    lanelet_map = LaneletMap()
    thirds = [0.0, 20.0, 40.0, 60.0]
    # The two-way road: eastbound south of the middle line, westbound north.
    middle = pieces(line(1.75, thirds))
    south = pieces(line(-1.75, thirds, "road_border"))
    north = pieces(line(5.25, thirds, "road_border"))
    for i, (east, west) in enumerate(zip((E0, E1, E2), (W0, W1, W2))):
        lanelet_map.add(lane(east, middle[i], south[i]))
        lanelet_map.add(lane(west, middle[i].invert(), north[i].invert()))
    whole = [0.0, 60.0]
    # One way.
    lanelet_map.add(
        lane(ONE_WAY, line(-48.25, whole), line(-51.75, whole, "road_border"))
    )
    # A 2 m median between the two directions, no lanelet across it.
    lanelet_map.add(
        lane(MEDIAN_E, line(-98.25, whole), line(-101.75, whole, "road_border"))
    )
    lanelet_map.add(
        lane(
            MEDIAN_W,
            line(-96.25, whole).invert(),
            line(-92.75, whole, "road_border").invert(),
        )
    )
    # A kerb the two directions share.
    kerb = line(-148.25, whole, "curbstone")
    lanelet_map.add(lane(KERB_E, kerb, line(-151.75, whole, "road_border")))
    lanelet_map.add(
        lane(KERB_W, kerb.invert(), line(-144.75, whole, "road_border").invert())
    )
    # A junction lanelet.
    lanelet_map.add(
        lane(
            JUNCTION,
            line(-198.25, whole),
            line(-201.75, whole),
            turn_direction="straight",
        )
    )
    # A 2 m gap with a fence down it.
    lanelet_map.add(
        lane(FENCE_E, line(-248.25, whole), line(-251.75, whole, "road_border"))
    )
    lanelet_map.add(
        lane(
            FENCE_W,
            line(-246.25, whole).invert(),
            line(-242.75, whole, "road_border").invert(),
        )
    )
    lanelet_map.add(line(-247.25, whole, "fence"))
    # Aisles, a lanelet each way over the same ground, each with bounds of
    # its own (as the fixture map's are): one half a metre off the other's,
    # and one right over it.
    for east, west, y, shift in (
        (AISLE_E, AISLE_W, -300.0, 0.5),
        (
            AISLE2_E,
            AISLE2_W,
            -350.0,
            0.0,
        ),
    ):
        lanelet_map.add(lane(east, line(y + 1.75, whole), line(y - 1.75, whole)))
        lanelet_map.add(
            lane(
                west,
                line(y - 1.75 + shift, whole[::-1]),
                line(y + 1.75 + shift, whole[::-1]),
            )
        )
    # A median that tapers open ahead of x = 30: the westbound lane from
    # x = 32 on runs 4 m further north, joined to the rest by a 2 m taper.
    base = -400.0
    lanelet_map.add(
        lane(TAPER_E, line(base + 1.75, whole), line(base - 1.75, whole, "road_border"))
    )
    south = [point(60.0, base + 5.75), point(32.0, base + 5.75)]
    south += [point(30.0, base + 1.75), point(0.0, base + 1.75)]
    north = [point(60.0, base + 9.25), point(32.0, base + 9.25)]
    north += [point(30.0, base + 5.25), point(0.0, base + 5.25)]
    for lanelet_id, i in ((TAPER_W3, 0), (TAPER_W2, 1), (TAPER_W1, 2)):
        lanelet_map.add(
            lane(
                lanelet_id,
                through(south[i : i + 2]),
                through(north[i : i + 2], "road_border"),
            )
        )
    # Touching, a bound each, the westbound one a kerb.
    lanelet_map.add(
        lane(KERB2_E, line(-448.25, whole), line(-451.75, whole, "road_border"))
    )
    lanelet_map.add(
        lane(
            KERB2_W,
            line(-448.25, whole[::-1], "curbstone"),
            line(-444.75, whole[::-1], "road_border"),
        )
    )
    # A hole in the middle: both lanes narrow 0.55 m at x = 30.2-30.8.
    m, s_, n = -550.0 + 1.75, -550.0 - 1.75, -550.0 + 5.25
    mid = {x: point(x, m) for x in (0.0, 30.0, 31.0, 60.0)}
    south_at = {x: point(x, s_) for x in (0.0, 30.0, 31.0, 60.0)}
    north_at = {x: point(x, n) for x in (0.0, 30.0, 31.0, 60.0)}
    spans = ((0.0, 30.0), (30.0, 31.0), (31.0, 60.0))
    for index, (a, b) in enumerate(spans):
        notch = index == 1
        east_left = [mid[a]]
        west_right = [mid[b]]
        if notch:
            east_left += [point(30.2, m - 0.55), point(30.8, m - 0.55)]
            west_right += [point(30.8, m + 0.55), point(30.2, m + 0.55)]
        east_left.append(mid[b])
        west_right.append(mid[a])
        lanelet_map.add(
            lane(
                HOLE_E[index],
                through(east_left),
                through([south_at[a], south_at[b]], "road_border"),
            )
        )
        lanelet_map.add(
            lane(
                HOLE_W[2 - index],
                through([north_at[b], north_at[a]], "road_border"),
                through(west_right),
            )
        )
    # A short fence on the middle line, on the road and 5 m above it.
    for east, west, y, z in (
        (FENCED_E, FENCED_W, -600.0, 0.0),
        (HIGH_FENCE_E, HIGH_FENCE_W, -650.0, 5.0),
    ):
        shared = line(y + 1.75, whole)
        lanelet_map.add(lane(east, shared, line(y - 1.75, whole, "road_border")))
        lanelet_map.add(
            lane(west, line(y + 5.25, whole, "road_border").invert(), shared.invert())
        )
        lanelet_map.add(
            through(
                [
                    Point3d(next(next_id), 30.2, flip * (y + 1.75), z),
                    Point3d(next(next_id), 30.8, flip * (y + 1.75), z),
                ],
                "fence",
            )
        )
    # A crosswalk.
    lanelet_map.add(
        lane(
            CROSSWALK,
            line(-498.25, whole),
            line(-501.75, whole),
            subtype="crosswalk",
        )
    )
    return lanelet_map


def _loaded(mirror: bool) -> Iterator[None]:
    lanelet_map = _map(mirror)
    rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager._lanelet_map = lanelet_map
    manager._routing_graph = lanelet2.routing.RoutingGraph(lanelet_map, rules)
    manager._mgrs_offset = (0.0, 0.0)
    manager._z_offset = 0.0
    yield
    MapManager._instance = saved


@pytest.fixture
def loaded() -> Iterator[None]:
    """The map, as right-hand traffic drives it."""
    yield from _loaded(False)


@pytest.fixture
def mirrored() -> Iterator[None]:
    """The map reflected: the opposite lane on the right."""
    yield from _loaded(True)


def _vehicle(x: float, map_y: float, yaw: float = 0.0) -> Iterator[_LitEntity]:
    """A vehicle at map ``(x, map_y)`` (CARLA y is its negative)."""
    registered = _LitEntity(_LitActor(x=x, y=-map_y, yaw=yaw))
    register_entity("npc1", registered)
    yield registered
    unregister_entity("npc1")


@pytest.fixture
def car(loaded: None) -> Iterator[_LitEntity]:
    """A vehicle 30 m along the eastbound lane, on its centreline."""
    yield from _vehicle(30.0, 0.0)


def _radius_of(points: list[tuple[float, float, float]]) -> float:
    """The tightest radius (m) the points turn at: segment length over the
    heading change across it."""
    tightest = math.inf
    for (x0, y0, a), (x1, y1, b) in zip(points, points[1:]):
        turn = abs(math.remainder(b - a, 2.0 * math.pi))
        if turn > 1e-9:
            tightest = min(tightest, math.hypot(x1 - x0, y1 - y0) / turn)
    return tightest


# ---------------------------------------------------------------------------
# The geometry
# ---------------------------------------------------------------------------


class TestPath:
    def test_the_largest_radius_is_a_half_circle_between_the_centrelines(
        self,
    ) -> None:
        path = u_turn_path((0.0, 0.0, 0.0), (0.0, 3.5, math.pi))
        assert path.radius == pytest.approx(1.75, abs=1e-3)
        assert path.lateral == pytest.approx(3.5)
        assert path.straight == pytest.approx(0.0, abs=1e-2)
        assert path.length == pytest.approx(math.pi * 1.75, abs=1e-2)
        # Starts at the start, facing its way; ends at the end, facing back.
        assert path.points[0] == (0.0, 0.0, 0.0)
        x, y, yaw = path.points[-1]
        assert (x, y) == (0.0, 3.5)
        assert math.cos(yaw) == pytest.approx(-1.0)

    def test_it_never_jumps_and_never_turns_tighter_than_its_radius(self) -> None:
        path = u_turn_path((0.0, 0.0, 0.0), (0.0, 7.0, math.pi), radius=2.0)
        gaps = [
            math.hypot(x1 - x0, y1 - y0)
            for (x0, y0, _a), (x1, y1, _b) in zip(path.points, path.points[1:])
        ]
        # A vertex every ARC_STEP_M at most, along the arcs and the straight
        # leg alike (what the road is checked at).
        assert path.straight == pytest.approx(3.0)
        assert max(gaps) <= ARC_STEP_M + 1e-6
        straight = [
            (x, y) for x, y, yaw in path.points if yaw == pytest.approx(math.pi / 2)
        ]
        assert len(straight) >= 3.0 / ARC_STEP_M
        # Measured along chords, a hair under the arcs' radius.
        assert _radius_of(path.points) >= 2.0 * 0.99
        # The heading only ever turns left, a half turn in all.
        turns = [
            math.remainder(b - a, 2.0 * math.pi)
            for (_x, _y, a), (_u, _v, b) in zip(path.points, path.points[1:])
        ]
        assert all(turn >= -1e-9 for turn in turns)
        assert sum(turns) == pytest.approx(math.pi)

    def test_a_right_turn_mirrors_it(self) -> None:
        path = u_turn_path((0.0, 0.0, 0.0), (0.0, -3.5, math.pi), side="right")
        assert path.radius == pytest.approx(1.75, abs=1e-3)
        _x, y_mid, _yaw = path.points[len(path.points) // 2]
        assert y_mid < 0.0
        assert all(y <= 1e-9 for _x, y, _a in path.points)

    def test_a_radius_too_wide_for_the_road_is_refused(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"radius_m=5\.000 does not fit: the opposite lane's centreline "
            r"is 3\.500 m from the vehicle.*largest that fits here is 1\.750 m"
            r".*three-point",
        ):
            u_turn_path((0.0, 0.0, 0.0), (0.0, 3.5, math.pi), radius=5.0)

    @pytest.mark.parametrize("radius", [0.0, -1.0, 0.9, math.nan, math.inf])
    def test_a_radius_under_the_least_is_refused(self, radius: float) -> None:
        with pytest.raises(ValueError, match="finite and at least 1 m"):
            u_turn_path((0.0, 0.0, 0.0), (0.0, 3.5, math.pi), radius=radius)

    def test_a_radius_a_hair_over_the_largest_is_taken_as_it(self) -> None:
        largest = u_turn_path((0.0, 0.0, 0.0), (0.0, 3.5, math.pi)).radius
        path = u_turn_path(
            (0.0, 0.0, 0.0), (0.0, 3.5, math.pi), radius=largest * (1.0 + 5e-7)
        )
        assert path.radius == largest

    def test_a_road_with_no_room_for_the_least_radius_is_refused(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"no room to turn round here \(the opposite lane's centreline "
            r"is 1\.500 m from the vehicle, needs >= 2\.000 m\); a three-point turn",
        ):
            u_turn_path((0.0, 0.0, 0.0), (0.0, 1.5, math.pi))

    def test_an_end_on_the_other_side_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not to the left"):
            u_turn_path((0.0, 0.0, 0.0), (0.0, -3.5, math.pi))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_a_radius_under_the_least_is_refused(self) -> None:
        with pytest.raises(ValueError, match="radius must be at least 1 m"):
            UTurnAction("npc1", 2.0, radius=0.5)

    @pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, True])
    @pytest.mark.parametrize("name", ["speed", "radius"])
    def test_a_speed_or_radius_not_positive_is_refused(
        self, name: str, value: Any
    ) -> None:
        kwargs: dict[str, Any] = {"speed": 2.0, name: value}
        with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
            UTurnAction("npc1", **kwargs)

    @pytest.mark.parametrize("value", [-1.0, math.nan, True])
    def test_a_negative_distance_after_is_refused(self, value: Any) -> None:
        with pytest.raises(ValueError, match="distance_after must be finite"):
            UTurnAction("npc1", 2.0, distance_after=value)

    @pytest.mark.parametrize("name", ["Ego", "ego", "hero"])
    def test_the_ego_is_refused(self, name: str) -> None:
        with pytest.raises(ValueError, match="is the ego"):
            UTurnAction(name, 2.0)

    def test_it_holds_the_movement_and_the_indicators(self) -> None:
        action = UTurnAction("npc1", 2.0)
        assert (action.speed, action.radius, action.distance_after) == (
            2.0,
            None,
            10.0,
        )
        claims = action._control_claims()
        assert ("npc1", ControlDomain.LONGITUDINAL) in claims
        assert ("npc1", ControlDomain.LATERAL) in claims
        assert ("npc1", ControlDomain.LIGHTING) in claims
        # The blinker bits, as a Turn Indicator card holds them: another
        # indicator card conflicts, the headlights do not.
        assert action._control_bits(ControlDomain.LIGHTING) == _LEFT | _RIGHT


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


class TestRun:
    def test_it_starts_where_the_vehicle_stands_with_its_indicator_on(
        self, car: _LitEntity
    ) -> None:
        actor = car.actor
        action = UTurnAction("npc1", 2.0)
        _run(action, actor, 0.1)
        assert action.state is ActionState.RUNNING
        assert action.opposite is not None and action.opposite.lanelet_id == W1
        assert action.opposite.side == "left"
        path = action.path
        assert path is not None
        assert path.points[0] == pytest.approx((30.0, 0.0, 0.0))
        assert path.radius == pytest.approx(1.75, abs=1e-3)
        # Two ticks at 2 m/s (the fake world moves it by its velocity after
        # each placing): 0.2 m on, no jump; turning left (CARLA's yaw is
        # clockwise, so it falls).
        assert math.hypot(actor.x - 30.0, actor.y) == pytest.approx(0.2, abs=1e-3)
        assert actor.yaw < 0.0
        assert actor.speed == pytest.approx(2.0)
        assert actor.lights == _LOW_BEAM | _LEFT
        assert car.released == 1

    def test_it_is_placed_at_its_speed_along_the_turn(self, car: _LitEntity) -> None:
        actor = car.actor
        action = UTurnAction("npc1", 2.0)
        half = math.pi * 1.75 / 2.0
        _run(action, actor, round(half / 2.0 / 0.05) * 0.05)
        # About half way round, on the half circle about map (30, 1.75): the
        # world moved it on a tick's 0.1 m from where it was placed, facing
        # the way the path did there.
        assert action._distance == pytest.approx(half, abs=0.06)
        angle = action._distance / 1.75
        assert actor.x == pytest.approx(30.0 + 1.75 * math.sin(angle), abs=5e-3)
        assert -actor.y == pytest.approx(1.75 * (1.0 - math.cos(angle)), abs=5e-3)
        placed = (action._distance - 0.1) / 1.75
        assert actor.yaw == pytest.approx(-math.degrees(placed), abs=0.5)
        assert actor.speed == pytest.approx(2.0)

    def test_it_ends_on_the_opposite_lane_facing_back_and_stops(
        self, car: _LitEntity
    ) -> None:
        actor = car.actor
        action = UTurnAction("npc1", 2.0, distance_after=10.0)
        _run(action, actor, 10.0)
        assert action.finished
        assert action.state is ActionState.COMPLETE
        # The turn ends on the westbound centreline (map y 3.5), abreast of
        # where it started, and 10 m on along it, into W0.
        assert action._resolved is not None
        assert action._resolved.length == pytest.approx(math.pi * 1.75 + 10.0, abs=0.02)
        assert (actor.x, actor.y) == (pytest.approx(20.0), pytest.approx(-3.5))
        assert abs(actor.yaw) == pytest.approx(180.0, abs=1e-3)
        # Stood there on the brake, the indicators as they were.
        assert actor.speed == 0.0
        assert actor.control.brake == 1.0
        assert actor.lights == _LOW_BEAM

    def test_the_turn_ends_on_the_opposite_centreline(self, car: _LitEntity) -> None:
        action = UTurnAction("npc1", 2.0, distance_after=0.0)
        _run(action, car.actor, 4.0)
        assert action.state is ActionState.COMPLETE
        assert (car.actor.x, car.actor.y) == (
            pytest.approx(30.0, abs=1e-3),
            pytest.approx(-3.5, abs=1e-3),
        )
        assert abs(car.actor.yaw) == pytest.approx(180.0, abs=1e-3)

    def test_a_smaller_radius_adds_a_straight_leg_across(self, car: _LitEntity) -> None:
        action = UTurnAction("npc1", 2.0, radius=1.0, distance_after=0.0)
        _run(action, car.actor, 4.0)
        assert action.path is not None
        assert action.path.straight == pytest.approx(1.5, abs=1e-6)
        assert _radius_of(action.path.points) >= 0.99
        assert (car.actor.x, car.actor.y) == (
            pytest.approx(30.0, abs=1e-3),
            pytest.approx(-3.5, abs=1e-3),
        )

    def test_it_waits_for_its_trigger(self, car: _LitEntity) -> None:
        actor = car.actor
        action = UTurnAction("npc1", 2.0, ElapsedTimeCondition(1.0, label="t1"))
        _run(action, actor, 1.0)
        assert action.state is ActionState.STANDBY
        assert (actor.x, actor.y) == (30.0, 0.0) and actor.lights == _LOW_BEAM
        _run(action, actor, 0.5, start=1.0)
        assert action.state is ActionState.RUNNING
        assert actor.lights == _LOW_BEAM | _LEFT

    def test_until_ends_it_sooner_with_the_indicator_off(self, car: _LitEntity) -> None:
        actor = car.actor
        action = UTurnAction("npc1", 2.0, until=ElapsedTimeCondition(1.0, label="t1"))
        _run(action, actor, 2.0)
        assert not action.finished
        assert action.state is ActionState.COMPLETE
        assert actor.control.brake == 1.0
        assert actor.lights == _LOW_BEAM

    def test_an_overriding_indicator_card_ends_the_whole_turn(
        self, car: _LitEntity
    ) -> None:
        actor = car.actor
        action = UTurnAction("npc1", 2.0)
        indicator = TurnIndicatorAction(
            "npc1",
            TurnIndicatorState.HAZARD,
            ElapsedTimeCondition(0.5, label="t"),
            overrides=True,
        )
        world = SimpleNamespace(
            get_map=lambda: SimpleNamespace(get_waypoint=lambda *a, **k: None),
            get_snapshot=lambda: SimpleNamespace(
                timestamp=SimpleNamespace(delta_seconds=0.05)
            ),
            get_actors=lambda: [actor],
        )
        elapsed = 0.0
        for _tick in range(20):
            action.tick(world, elapsed)
            indicator.tick(world, elapsed)
            actor.step(0.05, driven=False)
            elapsed += 0.05
        # Taken over half way round: stopped there, handed back, not arrived.
        assert action.state is ActionState.COMPLETE
        assert not action.finished
        assert actor.control.brake == 1.0
        assert actor.lights == _LOW_BEAM | _LEFT | _RIGHT

    def test_an_indicator_already_on_is_put_back(self, car: _LitEntity) -> None:
        actor = car.actor
        actor.lights = _LOW_BEAM | _RIGHT
        action = UTurnAction("npc1", 2.0, distance_after=0.0)
        _run(action, actor, 0.5)
        assert actor.lights == _LOW_BEAM | _LEFT
        _run(action, actor, 4.0, start=0.5)
        assert action.state is ActionState.COMPLETE
        assert actor.lights == _LOW_BEAM | _RIGHT

    def test_it_turns_round_from_the_westbound_lane(self, loaded: None) -> None:
        # Facing west (CARLA yaw 180) on W1: the eastbound lane is on its left.
        for entity in _vehicle(30.0, 3.5, yaw=180.0):
            actor = entity.actor
            action = UTurnAction("npc1", 2.0, distance_after=0.0)
            _run(action, actor, 0.5)
            assert action.opposite is not None
            assert (action.opposite.lanelet_id, action.opposite.side) == (
                E1,
                "left",
            )
            assert action.opposite.across == pytest.approx(3.5)
            assert actor.lights == _LOW_BEAM | _LEFT
            _run(action, actor, 4.0, start=0.5)
            assert action.state is ActionState.COMPLETE
            assert (actor.x, actor.y) == (
                pytest.approx(30.0, abs=1e-3),
                pytest.approx(0.0, abs=1e-3),
            )
            assert actor.yaw == pytest.approx(0.0, abs=1e-3)

    def test_a_repeating_card_turns_it_back(self, car: _LitEntity) -> None:
        actor = car.actor
        action = UTurnAction("npc1", 2.0, distance_after=0.0, once=False)
        seen: list[tuple[int, float]] = []
        elapsed = 0.0
        for _tick in range(160):
            elapsed = _run(action, actor, 0.05, start=elapsed)
            if action.opposite is not None and (
                not seen or seen[-1][0] != action.opposite.lanelet_id
            ):
                seen.append((action.opposite.lanelet_id, actor.x))
        # Across to the westbound lane, then back to the eastbound one,
        # each run laid from where the last left it.
        assert [lanelet for lanelet, _x in seen[:2]] == [W1, E1]
        assert abs(actor.y) < 3.5 + 1e-3

    def test_in_left_hand_traffic_it_turns_right(self, mirrored: None) -> None:
        # Mirrored, the westbound lane is at map y -3.5 (CARLA +3.5).
        for entity in _vehicle(30.0, 0.0):
            actor = entity.actor
            action = UTurnAction("npc1", 2.0, distance_after=0.0)
            _run(action, actor, 0.5)
            assert action.opposite is not None
            assert action.opposite.side == "right"
            assert actor.yaw > 0.0
            assert actor.lights == _LOW_BEAM | _RIGHT
            _run(action, actor, 4.0, start=0.5)
            assert action.state is ActionState.COMPLETE
            assert (actor.x, actor.y) == (
                pytest.approx(30.0, abs=1e-3),
                pytest.approx(3.5, abs=1e-3),
            )


# ---------------------------------------------------------------------------
# Refusals when it fires
# ---------------------------------------------------------------------------


class TestRefusals:
    @pytest.mark.parametrize(
        "map_y, match",
        [
            (-50.0, r"no lane running the other way.*one-way"),
            (
                -100.0,
                r"by a median: a gap of 2\.00 m between their bounds, more than 0\.5 m",
            ),
            (-150.0, r"a barrier .* parts lanelet 501"),
            (-250.0, r"a barrier .* parts lanelet 701"),
            (-200.0, r"lanelet 601 .* is in a junction.*mid-block"),
            (
                -300.0,
                r"no room to turn round here: the opposite lane, lanelet 802, "
                r"overlaps lanelet 801",
            ),
            (
                -350.0,
                r"no room to turn round here: the opposite lane, lanelet 804, "
                r"overlaps lanelet 803",
            ),
            (-450.0, r"a barrier .* parts lanelet 951"),
            (-500.0, r"lanelet 991 .* is no road \(a crosswalk\)"),
        ],
    )
    def test_a_road_it_cannot_turn_round_on_is_refused(
        self,
        loaded: None,
        map_y: float,
        match: str,
    ) -> None:
        for entity in _vehicle(30.0, map_y):
            action = UTurnAction("npc1", 2.0)
            with pytest.raises(ValueError, match=match):
                _run(action, entity.actor, 0.05)
            assert entity.actor.teleports == 0

    @pytest.mark.parametrize(
        "x, map_y, match",
        [
            # 0.5 m short of where the road ends: the turn reaches 1.75 m on.
            (59.5, 0.0, r"would leave the road \(1\.\d+ m off at 1\.\d+ m ahead"),
            # Abreast the two directions touch; 0.5 m on the median opens.
            (29.5, -400.0, r"would leave the road \(0\.\d+ m off at 1\.\d+ m ahead"),
        ],
    )
    def test_a_turn_off_the_road_ahead_is_refused(
        self, loaded: None, x: float, map_y: float, match: str
    ) -> None:
        for entity in _vehicle(x, map_y):
            action = UTurnAction("npc1", 2.0, distance_after=0.0)
            with pytest.raises(ValueError, match=match):
                _run(action, entity.actor, 0.05)
            assert entity.actor.teleports == 0

    @pytest.mark.parametrize(
        "map_y, match",
        [
            # The straight leg alone, 1 m ahead, runs through the hole: the
            # arcs keep to the road.
            (-550.0, r"would leave the road \(0\.\d+ m off at 1\.000 m ahead"),
            (-600.0, r"would cross a barrier at \(30\.50, -598\.25\), 1\.000 m ahead"),
        ],
    )
    def test_a_straight_leg_off_the_road_is_refused(
        self, loaded: None, map_y: float, match: str
    ) -> None:
        for entity in _vehicle(29.5, map_y):
            tight = UTurnAction("npc1", 2.0, radius=1.0, distance_after=0.0)
            with pytest.raises(ValueError, match=match):
                _run(tight, entity.actor, 0.05)
        # The default half circle crosses the middle line 1.75 m ahead, clear
        # of both.  (A refused run ends the scenario: its slot is not given
        # back, so the test clears them.)
        reset_control_slots()
        for entity in _vehicle(29.5, map_y):
            wide = UTurnAction("npc1", 2.0, distance_after=0.0)
            _run(wide, entity.actor, 4.0)
            assert wide.state is ActionState.COMPLETE

    def test_a_barrier_on_a_road_above_is_not_in_the_way(self, loaded: None) -> None:
        for entity in _vehicle(29.5, -650.0):
            action = UTurnAction("npc1", 2.0, radius=1.0, distance_after=0.0)
            _run(action, entity.actor, 4.0)
            assert action.state is ActionState.COMPLETE

    def test_before_the_taper_it_turns_round(self, loaded: None) -> None:
        for entity in _vehicle(20.0, -400.0):
            action = UTurnAction("npc1", 2.0, distance_after=0.0)
            _run(action, entity.actor, 4.0)
            assert action.state is ActionState.COMPLETE
            assert action.opposite is not None
            assert action.opposite.lanelet_id == TAPER_W1

    def test_a_radius_too_wide_is_refused_when_it_fires(self, car: _LitEntity) -> None:
        action = UTurnAction("npc1", 2.0, radius=5.0)
        with pytest.raises(ValueError, match=r"radius_m=5\.000 does not fit"):
            _run(action, car.actor, 0.05)

    def test_an_opposite_lane_that_ends_too_soon_is_refused(
        self, car: _LitEntity
    ) -> None:
        # From x 30 the westbound lane runs on for 30 m, to its end at x 0.
        action = UTurnAction("npc1", 2.0, distance_after=35.0)
        with pytest.raises(ValueError, match=r"ends less than 31 m after the turn"):
            _run(action, car.actor, 0.05)

    @pytest.mark.parametrize(
        "map_y, yaw, off",
        [
            # Across the road, either way.
            (0.0, 90.0, 90),
            (0.0, -90.0, 90),
            # On the westbound lane facing east: the wrong way round.
            (3.5, 0.0, 180),
        ],
    )
    def test_a_vehicle_not_running_along_its_lane_is_refused(
        self,
        loaded: None,
        map_y: float,
        yaw: float,
        off: int,
    ) -> None:
        for entity in _vehicle(30.0, map_y, yaw=yaw):
            action = UTurnAction("npc1", 2.0)
            with pytest.raises(
                ValueError, match=rf"not running along its lane.*\({off} degrees off"
            ):
                _run(action, entity.actor, 0.05)

    def test_a_road_narrower_than_the_vehicle_is_refused(
        self,
        loaded: None,
    ) -> None:
        # A 4 m wide vehicle needs the centrelines 4 m apart; they are 3.5.
        for entity in _vehicle(30.0, 0.0):
            entity.actor.bounding_box.extent.y = 2.0
            action = UTurnAction("npc1", 2.0)
            with pytest.raises(
                ValueError,
                match=r"no room to turn round here \(the opposite lane's "
                r"centreline is 3\.500 m from the vehicle, needs >= 4\.000 m\)",
            ):
                _run(action, entity.actor, 0.05)

    def test_a_pedestrian_is_refused(
        self, loaded: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        walker = _LitEntity(_LitActor(x=30.0, type_id="walker.pedestrian.0001"))
        register_pedestrian_entity("npc1", walker)  # type: ignore[arg-type]
        try:
            action = UTurnAction("npc1", 2.0)
            with caplog.at_level(logging.WARNING):
                _run(action, walker.actor, 1.0)
        finally:
            unregister_entity("npc1")
        assert action.state is ActionState.COMPLETE
        assert walker.actor.teleports == 0 and walker.released == 0
        warned = [r for r in caplog.records if "not a vehicle" in r.getMessage()]
        assert len(warned) == 1


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------


def _document(params: dict[str, Any], actor: str = "car") -> ScenarioDocument:
    return read_document(
        {
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
                {"id": "car", "kind": "vehicle", "spawn": {"lanelet_id": 243}},
                {"id": "ped", "kind": "pedestrian", "spawn": {"lanelet_id": 243}},
            ],
            "actions": [
                {
                    "id": "car_turns_round",
                    "type": "u_turn",
                    "actor": actor,
                    "params": params,
                    "trigger": {
                        "type": "entity_distance",
                        "params": {"source": "car", "target": "ego", "distance": 30.0},
                    },
                }
            ],
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 5}}],
                "fail": [{"type": "timeout", "params": {"timeout_seconds": 30}}],
            },
        }
    )


def _errors(document: ScenarioDocument) -> list[str]:
    return [f"{i.path}: {i.message}" for i in validate_document(document).errors]


def _built(document: ScenarioDocument) -> UTurnAction:
    action = instantiate_action(
        compile_document(document).actions[0], BuildContext(scenario=None)
    )
    assert isinstance(action, UTurnAction)
    return action


class TestDocument:
    def test_the_card_builds_the_action(self) -> None:
        document = _document({"speed_ms": 3.0})
        assert _errors(document) == []
        action = _built(document)
        assert (action.speed, action.radius, action.distance_after) == (
            3.0,
            None,
            10.0,
        )
        assert action.label.endswith("car_turns_round")

    def test_every_field_builds(self) -> None:
        document = _document(
            {"speed_ms": 2.5, "radius_m": 1.5, "distance_after_m": 0.0}
        )
        assert _errors(document) == []
        action = _built(document)
        assert (action.speed, action.radius, action.distance_after) == (
            2.5,
            1.5,
            0.0,
        )

    @pytest.mark.parametrize(
        "params, where",
        [
            ({"speed_ms": 0.0}, "speed_ms"),
            ({"speed_ms": -1.0}, "speed_ms"),
            ({"speed_ms": 2.0, "radius_m": 0.0}, "radius_m"),
            ({"speed_ms": 2.0, "radius_m": 0.5}, "radius_m"),
            ({"speed_ms": 2.0, "distance_after_m": -1.0}, "distance_after_m"),
        ],
    )
    def test_bad_input_is_a_document_error(
        self, params: dict[str, Any], where: str
    ) -> None:
        errors = _errors(_document(params))
        assert any(where in error for error in errors), errors

    @pytest.mark.parametrize("actor", ["ego", "ped"])
    def test_only_another_vehicle_may_turn_round(self, actor: str) -> None:
        errors = _errors(_document({"speed_ms": 2.0}, actor=actor))
        assert any("actor" in error for error in errors), errors

    def test_the_editor_schema_has_the_card(self) -> None:
        from autoware_carla_scenario.authoring.editor_schema import (  # noqa: PLC0415
            editor_schema,
        )

        spec = registry.get_action_spec("u_turn")
        assert spec is not None and spec.category == "Vehicle / Motion"
        assert spec.actor_kinds == ("vehicle",)
        cards = {card["type_id"]: card for card in editor_schema()["actions"]}
        assert cards["u_turn"]["actor_kinds"] == ["vehicle"]
        fields = {field["name"]: field for field in cards["u_turn"]["fields"]}
        assert fields["speed_ms"]["exclusive_minimum"] == 0.0
        assert fields["radius_m"]["minimum"] == 1.0
        assert fields["radius_m"]["required"] is False
        assert fields["distance_after_m"]["minimum"] == 0.0


# ---------------------------------------------------------------------------
# On the fixture map
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def nishishinjuku() -> Iterator[MapManager]:
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(_DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm")
    yield manager
    MapManager._instance = saved


def _in_the_middle_of(
    manager: MapManager, lanelet_id: int, fraction: float = 0.5
) -> Any:
    """A fake vehicle *fraction* of the way along *lanelet_id* (half way by
    default), facing along it."""
    lanelet = manager.lanelet_map.laneletLayer[lanelet_id]
    points = _centreline(lanelet)
    s = _length(lanelet) * fraction
    x, y = _point_at(points, s)
    z = height_at([(float(p.x), float(p.y), float(p.z)) for p in lanelet.centerline], s)
    offset_x, offset_y = manager.mgrs_offset
    transform = carla.Transform(
        carla.Location(x=x - offset_x, y=-(y - offset_y), z=z - manager.z_offset),
        carla.Rotation(yaw=-math.degrees(_heading_at(points, s))),
    )
    return SimpleNamespace(
        get_transform=lambda: transform,
        bounding_box=SimpleNamespace(extent=SimpleNamespace(x=2.4, y=1.0, z=0.9)),
    )


class TestOnTheFixtureMap:
    @pytest.mark.parametrize(
        "lanelet_id, opposite", [(124377, 124314), (1, 2), (124358, 124321)]
    )
    def test_an_aisle_mapped_a_lanelet_each_way_is_refused(
        self, nishishinjuku: MapManager, lanelet_id: int, opposite: int
    ) -> None:
        MapManager._instance = nishishinjuku
        action = UTurnAction("npc1", 2.0, distance_after=0.0)
        with pytest.raises(
            ValueError,
            match=rf"no room to turn round here: the opposite lane, lanelet "
            rf"{opposite}, overlaps lanelet {lanelet_id}",
        ):
            action._run_trajectory(_in_the_middle_of(nishishinjuku, lanelet_id))

    def test_a_two_way_street_turns_round_at_a_radius_a_vehicle_keeps_to(
        self, nishishinjuku: MapManager
    ) -> None:
        MapManager._instance = nishishinjuku
        action = UTurnAction("npc1", 2.0, distance_after=0.0)
        # The narrowest two-way street of the map the card accepts.
        action._run_trajectory(_in_the_middle_of(nishishinjuku, 256))
        assert action.opposite is not None and action.opposite.lanelet_id == 249
        assert action.path is not None
        assert action.path.radius >= MIN_RADIUS_M
        assert action.opposite.across >= 2.0

    @pytest.mark.parametrize("lanelet_id, opposite", [(247, 238), (556, 3002156)])
    def test_a_two_way_street_whose_bounds_cross_by_a_sliver_turns_round(
        self, nishishinjuku: MapManager, lanelet_id: int, opposite: int
    ) -> None:
        # Their polygons overlap by under half a square metre somewhere
        # along them, which overlaps2d reads as overlapping.
        MapManager._instance = nishishinjuku
        action = UTurnAction("npc1", 2.0, distance_after=0.0)
        action._run_trajectory(_in_the_middle_of(nishishinjuku, lanelet_id))
        assert action.opposite is not None
        assert action.opposite.lanelet_id == opposite
        assert action.path is not None and action.path.radius >= MIN_RADIUS_M

    def test_a_turn_off_the_end_of_the_road_is_refused(
        self, nishishinjuku: MapManager
    ) -> None:
        MapManager._instance = nishishinjuku
        action = UTurnAction("npc1", 2.0, distance_after=0.0)
        with pytest.raises(ValueError, match="would leave the road"):
            action._run_trajectory(_in_the_middle_of(nishishinjuku, 47, 0.95))

    @pytest.mark.parametrize("fraction", [0.65, 0.75, 0.95])
    def test_a_tight_turn_whose_straight_leg_leaves_the_road_is_refused(
        self, nishishinjuku: MapManager, fraction: float
    ) -> None:
        # Lanelet 209's road narrows ahead: at radius 1 the arcs keep to it,
        # the 7.5 m straight leg between them does not.
        MapManager._instance = nishishinjuku
        action = UTurnAction("npc1", 2.0, distance_after=0.0, radius=1.0)
        with pytest.raises(ValueError, match="would leave the road"):
            action._run_trajectory(_in_the_middle_of(nishishinjuku, 209, fraction))

    @pytest.mark.parametrize("lanelet_id", [83, 84])
    def test_a_lane_forking_beside_the_road_counts_as_road(
        self, nishishinjuku: MapManager, lanelet_id: int
    ) -> None:
        # The turn crosses lanelet 85, which forks from 82 before them.
        MapManager._instance = nishishinjuku
        action = UTurnAction("npc1", 2.0, distance_after=0.0)
        action._run_trajectory(_in_the_middle_of(nishishinjuku, lanelet_id, 0.15))
        assert action.path is not None
