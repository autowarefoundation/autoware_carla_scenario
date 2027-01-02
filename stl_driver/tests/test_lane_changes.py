# SPDX-License-Identifier: Apache-2.0
"""The route's own lane changes, read off the map's lanes
(``LanePaths.lane_change_offsets``) and given to the core as
``lane_change_offsets_m``: an ego whose route moves onto the lane beside
signals and waits as for a lane change it measures, where one whose lane
merely bends as far does not."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from carla_driver_interface.driver import DriveContext, SessionState, TurnIndicator
from carla_driver_interface.geometry import Pose, Trajectory
from carla_driver_interface.protocol import DynamicState, Vec3

from stl_driver.lane_paths import LanePaths
from stl_driver.lanelet2_osm import read_osm
from stl_driver.policy import EgoPolicy, _route_lanes

TIME_NOW_US = 1_700_000_000_000_000
LANE_WIDTH_M = 3.5


def _moved_across(x: float, from_x: float = 10.0, to_x: float = 40.0) -> float:
    """How far left of the right-hand lane's centre a route moving onto the
    lane to its left between ``from_x`` and ``to_x`` is at ``x``."""
    w = min(max((x - from_x) / (to_x - from_x), 0.0), 1.0)
    return LANE_WIDTH_M * w * w * (3.0 - 2.0 * w)


def _write(path: Path, bounds: dict[int, list[tuple[float, float]]], lanelets: dict) -> Path:
    """An OSM file of ``bounds`` (way id -> its points) and ``lanelets``
    (relation id -> its left and right way ids)."""
    xml = ['<?xml version="1.0"?>', '<osm version="0.6">']
    ids: dict[tuple[float, float], int] = {}
    ways = []
    for way, points in bounds.items():
        refs = []
        for p in points:
            key = (round(p[0], 6), round(p[1], 6))
            if key not in ids:
                ids[key] = len(ids) + 1
                xml.append(
                    f'<node id="{ids[key]}" lat="0" lon="0">'
                    f'<tag k="local_x" v="{key[0]}"/><tag k="local_y" v="{key[1]}"/></node>'
                )
            refs.append(ids[key])
        ways.append(f'<way id="{way}">' + "".join(f'<nd ref="{r}"/>' for r in refs) + "</way>")
    xml.extend(ways)
    for rel, (left, right) in lanelets.items():
        xml.append(
            f'<relation id="{rel}"><member type="way" ref="{left}" role="left"/>'
            f'<member type="way" ref="{right}" role="right"/>'
            '<tag k="type" v="lanelet"/><tag k="subtype" v="road"/></relation>'
        )
    xml.append("</osm>")
    path.write_text("\n".join(xml))
    return path


def _side_by_side(path: Path) -> Path:
    """Two lanes side by side along +x, 3.5 m wide, each two lanelets (x -20
    to 60 and 60 to 140): the right-hand one about y = 0, the left-hand one
    about y = 3.5, sharing the bound between them."""
    h = LANE_WIDTH_M / 2.0

    def line(y: float, x0: float, x1: float) -> list[tuple[float, float]]:
        return [(x0, y), (x1, y)]

    bounds = {
        100: line(-h, -20.0, 60.0),
        101: line(h, -20.0, 60.0),
        102: line(3 * h, -20.0, 60.0),
        110: line(-h, 60.0, 140.0),
        111: line(h, 60.0, 140.0),
        112: line(3 * h, 60.0, 140.0),
    }
    # Right lane: 1 then 2; left lane: 3 then 4.
    lanelets = {1: (101, 100), 2: (111, 110), 3: (102, 101), 4: (112, 111)}
    return _write(path, bounds, lanelets)


def _bending(path: Path) -> Path:
    """One lane, 3.5 m wide, that bends 3.5 m to the left between x = 10 and
    x = 40 -- as far across, and where, as the route moves in
    :func:`_side_by_side` -- then runs on straight."""
    h = LANE_WIDTH_M / 2.0
    xs = [-20.0 + 2.0 * i for i in range(41)]  # to x = 60
    bounds = {
        200: [(x, _moved_across(x) - h) for x in xs],
        201: [(x, _moved_across(x) + h) for x in xs],
        210: [(60.0, LANE_WIDTH_M - h), (140.0, LANE_WIDTH_M - h)],
        211: [(60.0, LANE_WIDTH_M + h), (140.0, LANE_WIDTH_M + h)],
    }
    return _write(path, bounds, {5: (201, 200), 6: (211, 210)})


def _route(from_x: float = -4.0) -> np.ndarray:
    """The route from ``from_x``, 1 m apart, moving onto the left-hand lane."""
    xs = np.arange(from_x, from_x + 120.0, 1.0)
    return np.array([[x, _moved_across(x), 0.0] for x in xs])


def _lanes(path: Path) -> LanePaths:
    return LanePaths(read_osm(str(path)))


def _split(path: Path, cuts: list[float], to_x: float = 160.0) -> Path:
    """Two lanes side by side along +x, 3.5 m wide, from x = -40 to ``to_x``,
    each cut into lanelets at ``cuts``."""
    h = LANE_WIDTH_M / 2.0
    xs = [-40.0, *cuts, to_x]
    bounds: dict[int, list[tuple[float, float]]] = {}
    lanelets: dict[int, tuple[int, int]] = {}
    for n, (a, b) in enumerate(zip(xs[:-1], xs[1:], strict=True)):
        way, rel = 100 + 10 * n, 1 + 2 * n
        bounds[way] = [(a, -h), (b, -h)]
        bounds[way + 1] = [(a, h), (b, h)]
        bounds[way + 2] = [(a, 3 * h), (b, 3 * h)]
        lanelets[rel] = (way + 1, way)
        lanelets[rel + 1] = (way + 2, way + 1)
    return _write(path, bounds, lanelets)


def test_a_route_onto_the_lane_beside_is_a_lane_change(tmp_path):
    lanes = _lanes(_side_by_side(tmp_path / "beside.osm"))
    route = _route()
    found = lanes.route_lanes(route[:, :2])
    assert found is not None
    assert len(found.offsets_m) == len(route)
    # Off the right-hand lane's centre as far as the route has moved, on
    # past that lanelet's end; one lane change, where it crosses the bound.
    assert found.offsets_m == pytest.approx(list(route[:, 1]), abs=1e-6)
    (at,) = found.changes_at
    assert route[at - 1, 1] < LANE_WIDTH_M / 2.0 <= route[at, 1]
    # Back the other way: onto the lane to the right, negative.
    back = route.copy()
    back[:, 1] = LANE_WIDTH_M - route[:, 1]
    other = lanes.route_lanes(back[:, :2])
    assert other is not None
    assert other.offsets_m[0] == pytest.approx(0.0, abs=1e-6)
    assert min(other.offsets_m) == pytest.approx(-LANE_WIDTH_M, abs=1e-6)
    assert len(other.changes_at) == 1


@pytest.mark.parametrize("cuts", [[25.0], [55.0], [15.0, 30.0], [5.0, 20.0, 35.0]])
def test_a_lane_change_is_measured_on_across_lanelets_however_cut(tmp_path, cuts):
    """The lanes cut into lanelets where the route crosses over, or every
    15 m: the offset still runs on from the lane it set out on."""
    lanes = _lanes(_split(tmp_path / "split.osm", cuts))
    route = _route()
    found = lanes.route_lanes(route[:, :2])
    assert found is not None
    # A point on a lanelet's edge, in none, is read between its neighbours.
    assert found.offsets_m == pytest.approx(list(route[:, 1]), abs=0.01)
    assert len(found.changes_at) == 1
    # From part way across, the route level with the ego past the bound:
    # measured off the lane it is on now, no lane change on it.
    later = _route(from_x=30.0)
    rest = lanes.route_lanes(later[:, :2])
    assert rest is not None
    assert rest.changes_at == []
    assert rest.offsets_m == pytest.approx(list(later[:, 1] - LANE_WIDTH_M), abs=0.01)


def test_a_route_left_and_back_right_is_two_lane_changes(tmp_path):
    lanes = _lanes(_split(tmp_path / "long.osm", [], to_x=260.0))
    xs = np.arange(-4.0, 160.0, 1.0)
    ys = [_moved_across(x, 40.0, 70.0) - _moved_across(x, 95.0, 125.0) for x in xs]
    found = lanes.route_lanes(np.c_[xs, ys])
    assert found is not None
    assert found.offsets_m == pytest.approx(ys, abs=1e-6)
    assert len(found.changes_at) == 2


def test_a_lane_that_bends_as_far_is_no_lane_change(tmp_path):
    lanes = _lanes(_bending(tmp_path / "bend.osm"))
    found = lanes.route_lanes(_route()[:, :2])
    assert found is not None
    assert found.changes_at == []
    # Nor is a route straight along one of two lanes side by side.
    beside = _lanes(_side_by_side(tmp_path / "beside.osm"))
    straight = np.array([[x, 0.0] for x in range(-4, 116)], dtype=np.float64)
    along = beside.route_lanes(straight)
    assert along is not None
    assert along.changes_at == []
    assert along.offsets_m == pytest.approx([0.0] * len(straight), abs=1e-9)
    # Off every lane: nothing to say.
    assert beside.route_lanes(straight + np.array([0.0, 50.0])) is None


def test_a_route_read_again_is_not_read_twice(tmp_path, monkeypatch):
    lanes = _lanes(_side_by_side(tmp_path / "beside.osm"))
    route = _route()[:, :2]
    first = lanes.route_lanes(route)
    monkeypatch.setattr(lanes, "_read_route_lanes", lambda route: pytest.fail("read again"))
    assert lanes.route_lanes(route.copy()) == first


class _LaneletMap:
    """A map set as ``ctx.map`` is: its Lanelet2 file, and a road 5 m
    either side of every point."""

    format = "lanelet2"

    def __init__(self, path: Path) -> None:
        self.path = path

    def drivable_extent(self, points, headings, reach_m=20.0):
        n = len(headings)
        return np.full(n, 5.0), np.full(n, 5.0)


def _context(route: np.ndarray, path: Path | None, uuid: str) -> DriveContext:
    session = SessionState(uuid=uuid, seed=0, scene_id="t", cameras={})
    session.route_waypoints_in_rig = route
    session.ego_trajectory = Trajectory([TIME_NOW_US], [Pose.identity()])
    session.dynamic_states = [
        DynamicState(linear_velocity=Vec3(x=8.0, y=0.0, z=0.0), linear_acceleration=Vec3())
    ]
    ctx = DriveContext(
        session=session,
        time_now_us=TIME_NOW_US,
        time_query_us=TIME_NOW_US + 100_000,
        renderer_data=None,
    )
    return ctx if path is None else dataclasses.replace(ctx, map=_LaneletMap(path))


def test_the_policy_sends_the_route_s_lanes(tmp_path):
    path = _side_by_side(tmp_path / "beside.osm")
    route = _route()
    found = _route_lanes(_context(route, path, "a"), route, Pose.identity())
    assert found is not None
    assert found.offsets_m == pytest.approx(list(route[:, 1]), abs=1e-6)
    # No map, or one that is not Lanelet2: none.
    assert _route_lanes(_context(route, None, "b"), route, Pose.identity()) is None
    other = _context(route, path, "c")
    other.map.format = "opendrive"
    assert _route_lanes(other, route, Pose.identity()) is None


def test_the_ego_signals_the_route_s_lane_change_and_waits(tmp_path):
    route = _route()
    beside = EgoPolicy().drive(_context(route, _side_by_side(tmp_path / "beside.osm"), "lc"))
    assert beside.turn_indicator == TurnIndicator.ENABLE_LEFT
    assert beside.debug_scalars["lane_change_held"] == 1.0
    assert beside.debug_scalars["route_lane_change_m"] == pytest.approx(LANE_WIDTH_M, abs=1e-3)
    # Held to its lane: its plan keeps off the lane the route moves onto.
    last = beside.trajectory_in_rig.poses[-1].position
    assert abs(last[1]) < 0.3, last
    # The lane bends as far: driven as it bends, not signalled.
    bend = EgoPolicy().drive(_context(route, _bending(tmp_path / "bend.osm"), "bend"))
    assert bend.turn_indicator in (TurnIndicator.NO_COMMAND, TurnIndicator.DISABLE)
    assert "lane_change_held" not in bend.debug_scalars
    assert "route_lane_change_m" not in bend.debug_scalars
    assert not math.isclose(bend.trajectory_in_rig.poses[-1].position[1], last[1], abs_tol=0.5)


def _drive_through(
    path: Path,
    ry,
    behind_m: float,
    uuid: str,
    until_x: float = 90.0,
    *,
    ry_at=None,
    xs_of=None,
    start_y: float = 0.0,
):
    """Drive an ego along ``ry`` (y at x) closed loop: 8 m/s, a step every
    0.1 s, on its route unless held; the route 1 m apart, from ``behind_m``
    behind it (or at ``xs_of(x)``), and ``ry_at(q, x)`` the route sent with
    the ego at ``x`` when it changes on the way. Each step's ``(x, y,
    indicator lit, held, command sent)``."""
    at = ry_at or (lambda q, _x: ry(q))
    policy = EgoPolicy()
    x, y, t = 0.0, start_y, TIME_NOW_US
    lit = TurnIndicator.DISABLE
    log = []
    while x < until_x:
        xs = xs_of(x) if xs_of else np.arange(x - behind_m, x - behind_m + 116.0, 1.0)
        world = np.array([[q, at(q, x), 0.0] for q in xs])
        pose = Pose.from_xyz_yaw(x, y, 0.0, 0.0)
        ctx = _context(pose.inverse().transform_points(world), path, uuid)
        ctx.session.ego_trajectory = Trajectory([t], [pose])
        ctx = dataclasses.replace(ctx, time_now_us=t, time_query_us=t + 100_000)
        out = policy.drive(ctx)
        if out.turn_indicator != TurnIndicator.NO_COMMAND:
            lit = out.turn_indicator
        held = out.debug_scalars.get("lane_change_held") == 1.0
        log.append((x, y, lit, held, out.turn_indicator))
        x += 0.8
        t += 100_000
        if not held:
            y = at(x, x)
    return log


def _lit_once_across(log, side: TurnIndicator, from_y: float, to_y: float) -> None:
    """Lit once, before the ego leaves its lane (at ``from_y``), out once it
    has settled on the new one (at ``to_y``), and held only on its own lane."""
    sent = [(x, y, c) for x, y, _, _, c in log if c != TurnIndicator.NO_COMMAND]
    assert [c for _, _, c in sent] == [side, TurnIndicator.DISABLE], sent
    assert abs(sent[0][1] - from_y) < 0.05, sent
    assert abs(sent[1][1] - to_y) < 0.6, sent
    held = [(x, y) for x, y, _, h, _ in log if h]
    assert held, "never held"
    assert all(abs(y - from_y) < 0.05 for _, y in held), held


@pytest.mark.parametrize(
    "cuts,behind_m",
    [([100.0], 4.0), ([100.0], 0.0), ([55.0], 4.0), ([55.0], 0.0), ([35.0, 50.0, 65.0], 0.0)],
)
def test_closed_loop_the_indicator_is_on_from_before_the_move_until_across(
    tmp_path, cuts, behind_m
):
    """Lit before the ego leaves its lane, held until it has been lit for
    3 s, on all the way across -- however the lanes are cut, the route
    level with the ego or from behind it -- and out once it has settled."""
    path = _split(tmp_path / "split.osm", cuts)
    log = _drive_through(path, lambda q: _moved_across(q, 40.0, 70.0), behind_m, "loop")
    first_lit = next(i for i, e in enumerate(log) if e[2] == TurnIndicator.ENABLE_LEFT)
    assert abs(log[first_lit][1]) < 0.05
    assert any(e[3] for e in log), "never held"
    for x, y, lit, *_ in log:
        if 0.1 < y < LANE_WIDTH_M - 0.6:
            assert lit == TurnIndicator.ENABLE_LEFT, (x, y, lit)
    assert log[-1][2] == TurnIndicator.DISABLE
    assert log[-1][1] == pytest.approx(LANE_WIDTH_M, abs=0.05)


def test_left_then_back_right_signals_each_side_in_turn(tmp_path):
    path = _split(tmp_path / "long.osm", [], to_x=300.0)

    def ry(q: float) -> float:
        return _moved_across(q, 40.0, 70.0) - _moved_across(q, 95.0, 125.0)

    log = _drive_through(path, ry, 0.0, "lr", until_x=150.0)
    for x, y, lit, *_ in log:
        if x < 75.0 and 0.1 < y < LANE_WIDTH_M - 0.6:
            assert lit == TurnIndicator.ENABLE_LEFT, (x, y, lit)
        if x > 90.0 and 0.6 < y < LANE_WIDTH_M - 0.1:
            assert lit == TurnIndicator.ENABLE_RIGHT, (x, y, lit)
    assert log[-1][2] == TurnIndicator.DISABLE
    assert log[-1][1] == pytest.approx(0.0, abs=0.05)


@pytest.mark.parametrize("wobble_m", [0.001, 0.02])
def test_a_route_s_wobble_neither_flickers_the_indicator_nor_holds_the_move(tmp_path, wobble_m):
    """A route drawn off the map wobbles a little about the lanes' centres:
    the lane change is read on the centres, so the indicator goes on once
    and out once, and the move is held only before it sets out."""
    path = _split(tmp_path / "wobble.osm", [100.0])

    def ry(q: float) -> float:
        return _moved_across(q, 40.0, 70.0) + wobble_m * math.sin(2.0 * q)

    log = _drive_through(path, ry, 4.0, "wobble", until_x=95.0)
    _lit_once_across(log, TurnIndicator.ENABLE_LEFT, 0.0, LANE_WIDTH_M)


def test_a_waypoint_sent_twice_inside_the_move_changes_nothing(tmp_path):
    path = _split(tmp_path / "twice.osm", [100.0])

    def xs_of(x: float) -> np.ndarray:
        xs = list(np.arange(x - 4.0, x + 112.0, 1.0))
        k = int(np.argmin([abs(v - 52.0) for v in xs]))
        xs.insert(k, xs[k])
        return np.array(xs)

    log = _drive_through(
        path, lambda q: _moved_across(q, 40.0, 70.0), 4.0, "twice", 95.0, xs_of=xs_of
    )
    _lit_once_across(log, TurnIndicator.ENABLE_LEFT, 0.0, LANE_WIDTH_M)


def test_a_lane_change_the_route_gives_up_part_way_is_signalled_back(tmp_path):
    path = _split(tmp_path / "reroute.osm", [100.0])

    def ry_at(q: float, x: float) -> float:
        if x < 55.0 or q < 56.0:
            return _moved_across(q, 40.0, 70.0)
        return _moved_across(56.0, 40.0, 70.0) * (1.0 - min(max((q - 56.0) / 24.0, 0.0), 1.0))

    log = _drive_through(path, None, 4.0, "reroute", 110.0, ry_at=ry_at)
    sides = [c for *_, c in log if c != TurnIndicator.NO_COMMAND]
    assert sides == [TurnIndicator.ENABLE_LEFT, TurnIndicator.ENABLE_RIGHT, TurnIndicator.DISABLE]
    assert abs(log[-1][1]) < 0.05


def _junction(path: Path, turn_id: int, straight_id: int, radius_m: float = 15.0) -> Path:
    """Two lanes side by side along +x to a junction at x = 0: on through it
    straight from each (x 0 to 40), a left turn off the left-hand lane
    overlapping its straight way, then two lanes on to x = 200."""
    h = LANE_WIDTH_M / 2.0

    def arc(r: float) -> list[tuple[float, float]]:
        return [
            (r * math.sin(a), LANE_WIDTH_M + radius_m - r * math.cos(a))
            for a in np.linspace(0.0, math.pi / 2.0, 20)
        ]

    bounds = {
        1: [(-60.0, -h), (0.0, -h)],
        2: [(-60.0, h), (0.0, h)],
        3: [(-60.0, 3 * h), (0.0, 3 * h)],
        10: arc(radius_m - h),
        11: arc(radius_m + h),
        20: [(0.0, -h), (40.0, -h)],
        21: [(0.0, h), (40.0, h)],
        22: [(0.0, 3 * h), (40.0, 3 * h)],
        30: [(40.0, -h), (200.0, -h)],
        31: [(40.0, h), (200.0, h)],
        32: [(40.0, 3 * h), (200.0, 3 * h)],
    }
    lanelets = {
        turn_id: (10, 11),
        1: (2, 1),
        2: (3, 2),
        11: (21, 20),
        straight_id: (22, 21),
        21: (31, 30),
        22: (32, 31),
    }
    return _write(path, bounds, lanelets)


@pytest.mark.parametrize("turn_id,straight_id", [(5, 912), (50, 12)])
def test_straight_through_a_junction_a_turn_overlaps_keeps_its_lane(tmp_path, turn_id, straight_id):
    """Through a junction a left turn leaves from the same edge as the
    straight way, overlapping it: the route straight on is read along the
    straight way, whichever lanelet's id comes first, and a lane change to
    the right after it sets out from the centre of its lane, held until
    signalled."""
    path = _junction(tmp_path / "junction.osm", turn_id, straight_id)
    xs = np.arange(-20.0, 100.0, 1.0)
    route = np.array([[x, LANE_WIDTH_M - _moved_across(x, 60.0, 90.0)] for x in xs])
    found = _lanes(path).route_lanes(route)
    assert found is not None
    assert len(found.changes_at) == 1
    before = [o for x, o in zip(xs, found.offsets_m, strict=True) if x < 55.0]
    assert max(abs(o) for o in before) < 0.1, before
    assert found.centres_m[found.changes_at[0] - 1] == pytest.approx(0.0, abs=1e-6)
    log = _drive_through(
        path,
        lambda q: LANE_WIDTH_M - _moved_across(q, 60.0, 90.0),
        4.0,
        f"j{turn_id}",
        110.0,
        start_y=LANE_WIDTH_M,
    )
    _lit_once_across(log, TurnIndicator.ENABLE_RIGHT, LANE_WIDTH_M, 0.0)


def test_a_route_off_its_lane_s_centre_is_signalled_from_where_it_moves(tmp_path):
    """A route 0.15 m off its lane's centre all the way -- more than it
    takes for a move across to have begun -- is lit from the lead before
    where it starts to move, not from as far as the route reaches."""
    path = _split(tmp_path / "off.osm", [200.0], to_x=300.0)
    log = _drive_through(path, lambda q: 0.15 + _moved_across(q, 100.0, 130.0), 4.0, "off", 150.0)
    first = next(x for x, _, _, _, c in log if c == TurnIndicator.ENABLE_LEFT)
    assert 55.0 < first < 100.0, first
    _lit_once_across(log, TurnIndicator.ENABLE_LEFT, 0.15, LANE_WIDTH_M)


def test_a_lane_tapering_to_a_merge_is_signalled_from_where_the_route_moves(tmp_path):
    """The right-hand lane narrows to its end, its right bound coming in
    across 60 m (drawn with many points, its left bound with two, so
    Lanelet2's centreline runs straight on past where it tapers). A route
    down its middle, moving onto the lane to its left from x = 45, is lit
    from the lead before it moves, not while the lane only narrows."""
    h = LANE_WIDTH_M / 2.0
    xs = np.linspace(-40.0, 80.0, 61)
    right = [(x, -h + (0.0 if x < 20.0 else (x - 20.0) / 60.0 * (LANE_WIDTH_M - 0.3))) for x in xs]
    bounds = {
        1: right,
        2: [(-40.0, h), (80.0, h)],
        3: [(-40.0, 3 * h), (80.0, 3 * h)],
        12: [(80.0, h), (300.0, h)],
        13: [(80.0, 3 * h), (300.0, 3 * h)],
    }
    path = _write(tmp_path / "merge.osm", bounds, {1: (2, 1), 2: (3, 2), 4: (13, 12)})

    def ry(q: float) -> float:
        middle = (h + right_y(q)) / 2.0
        w = min(max((q - 45.0) / 30.0, 0.0), 1.0)
        s = w * w * (3.0 - 2.0 * w)
        return (1.0 - s) * middle + s * LANE_WIDTH_M

    def right_y(q: float) -> float:
        return -h + (0.0 if q < 20.0 else (min(q, 80.0) - 20.0) / 60.0 * (LANE_WIDTH_M - 0.3))

    # Down the middle of the narrowing lane: on it, not moving across.
    found = _lanes(path).route_lanes(np.array([[q, ry(q)] for q in np.arange(-4.0, 44.0)]))
    assert found is not None
    assert max(abs(o) for o in found.offsets_m) < 0.02
    log = _drive_through(path, ry, 4.0, "merge", 100.0)
    first = next(x for x, _, _, _, c in log if c == TurnIndicator.ENABLE_LEFT)
    assert first > 5.0, first
    _lit_once_across(log, TurnIndicator.ENABLE_LEFT, 0.0, LANE_WIDTH_M)


def test_a_lane_change_back_at_once_is_signalled_after_the_first(tmp_path):
    path = _split(tmp_path / "back.osm", [], to_x=300.0)

    def ry(q: float) -> float:
        return _moved_across(q, 40.0, 70.0) - _moved_across(q, 72.0, 102.0)

    log = _drive_through(path, ry, 4.0, "back", 130.0)
    sent = [(x, y, c) for x, y, _, _, c in log if c != TurnIndicator.NO_COMMAND]
    assert [c for *_, c in sent] == [
        TurnIndicator.ENABLE_LEFT,
        TurnIndicator.ENABLE_RIGHT,
        TurnIndicator.DISABLE,
    ], sent
    # The right one not before the ego is across to the left.
    assert sent[1][1] > LANE_WIDTH_M - 0.5, sent
    assert abs(log[-1][1]) < 0.05


def _two_way(path: Path) -> Path:
    """A lane along +x about y = 0 (lanelet 1) and, sharing the bound to its
    left, a lane about y = 3.5 running the other way (lanelet 3: its outer
    bound drawn along -x, so Lanelet2 turns the shared one round for it)."""
    h = LANE_WIDTH_M / 2.0
    bounds = {
        100: [(-20.0, -h), (140.0, -h)],
        101: [(-20.0, h), (140.0, h)],
        103: [(140.0, 3 * h), (-20.0, 3 * h)],
    }
    return _write(path, bounds, {1: (101, 100), 3: (101, 103)})


def test_the_lanes_beside_the_route_say_which_way_they_run(tmp_path):
    """Each route point's lanes beside, left and right: one sharing the
    bound the same way round runs the route's way, one sharing it turned
    round the other way, and a lanelet that may be driven either way counts
    as the other way. None where there is no lanelet beside."""
    straight = np.array([[x, 0.0] for x in np.arange(-4.0, 116.0, 1.0)])
    beside = _lanes(_side_by_side(tmp_path / "beside.osm"))
    right_lane = beside.route_lanes(straight)
    assert right_lane is not None
    assert set(right_lane.beside) == {("same", None)}
    assert len(right_lane.beside) == len(straight)
    left_lane = beside.route_lanes(straight + np.array([0.0, LANE_WIDTH_M]))
    assert left_lane is not None
    assert set(left_lane.beside) == {(None, "same")}
    two_way = _lanes(_two_way(tmp_path / "two_way.osm")).route_lanes(straight)
    assert two_way is not None
    assert set(two_way.beside) == {("opposite", None)}
    # Driven back along the other lane, the lane to its left (the first)
    # runs the other way.
    back = _lanes(_two_way(tmp_path / "back.osm")).route_lanes(
        straight[::-1] + np.array([0.0, LANE_WIDTH_M])
    )
    assert back is not None
    assert set(back.beside) == {("opposite", None)}
    # The lane beside running the route's way, but open both ways: the
    # other way too.
    both = _side_by_side(tmp_path / "both.osm")
    text = both.read_text().replace(
        '<relation id="3">', '<relation id="3"><tag k="one_way" v="no"/>'
    )
    both.write_text(text)
    either = _lanes(both).route_lanes(straight)
    assert either is not None
    assert either.beside[10] == ("opposite", None)
    # Past lanelet 3, onto lanelet 4 (one way), the same way again.
    assert either.beside[-1] == ("same", None)
    # A lane on its own: nothing beside.
    alone = _lanes(_bending(tmp_path / "bend.osm")).route_lanes(
        np.array([[x, _moved_across(x)] for x in np.arange(-4.0, 116.0, 1.0)])
    )
    assert alone is not None
    assert set(alone.beside) == {(None, None)}


def test_the_policy_sends_which_way_the_lanes_beside_run(tmp_path, monkeypatch):
    """The core is told which way the lanes beside run (``lanes_beside``,
    one ``[left, right]`` per route waypoint) where the map says of any;
    where it says of none, nothing is sent."""
    import json

    policy = EgoPolicy()
    seen: list[dict] = []
    real = policy._memory

    class Recording:
        def __init__(self, driver):
            self._driver = driver

        def __getattr__(self, name):
            return getattr(self._driver, name)

        def step(self, text, road=None):
            seen.append(json.loads(text))
            return self._driver.step(text, road)

    monkeypatch.setattr(policy, "_memory", lambda *args: Recording(real(*args)))
    route = np.array([[x, 0.0, 0.0] for x in np.arange(-4.0, 116.0, 1.0)])
    policy.drive(_context(route, _side_by_side(tmp_path / "beside.osm"), "same"))
    assert seen[-1]["lanes_beside"] == [["same", None]] * len(route)
    policy.drive(_context(route, _two_way(tmp_path / "two_way.osm"), "opposite"))
    assert seen[-1]["lanes_beside"] == [["opposite", None]] * len(route)
    policy.drive(_context(route, _bending(tmp_path / "bend.osm"), "alone"))
    assert "lanes_beside" not in seen[-1]
    policy.drive(_context(route, None, "no map"))
    assert "lanes_beside" not in seen[-1]
