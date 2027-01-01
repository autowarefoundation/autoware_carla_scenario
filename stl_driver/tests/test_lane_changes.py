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
from stl_driver.policy import EgoPolicy, _lane_change_offsets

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


def test_a_route_onto_the_lane_beside_is_a_lane_change(tmp_path):
    lanes = _lanes(_side_by_side(tmp_path / "beside.osm"))
    route = _route()
    offsets = lanes.lane_change_offsets(route[:, :2], (0.0, 0.0))
    assert offsets is not None
    assert len(offsets) == len(route)
    # Off the right-hand lane's centre as far as the route has moved, held
    # past that lane's end.
    assert offsets == pytest.approx(list(route[:, 1]), abs=1e-6)
    # Back the other way: onto the lane to the right, negative.
    back = route.copy()
    back[:, 1] = LANE_WIDTH_M - route[:, 1]
    found = lanes.lane_change_offsets(back[:, :2], (0.0, LANE_WIDTH_M))
    assert found is not None
    assert min(found) == pytest.approx(-LANE_WIDTH_M, abs=1e-6)
    assert found[0] == pytest.approx(0.0, abs=1e-6)


def test_a_lane_that_bends_as_far_is_no_lane_change(tmp_path):
    lanes = _lanes(_bending(tmp_path / "bend.osm"))
    assert lanes.lane_change_offsets(_route()[:, :2], (0.0, 0.0)) is None
    # Nor is a route straight along one of two lanes side by side.
    beside = _lanes(_side_by_side(tmp_path / "beside.osm"))
    straight = np.array([[x, 0.0] for x in range(-4, 116)], dtype=np.float64)
    assert beside.lane_change_offsets(straight, (0.0, 0.0)) is None


def test_a_lane_change_the_ego_is_past_the_lane_of_is_not_read(tmp_path):
    lanes = _lanes(_side_by_side(tmp_path / "beside.osm"))
    # The route from behind the ego, which is on the left-hand lane past the
    # end of the lanelet it set out from.
    assert lanes.lane_change_offsets(_route()[:, :2], (70.0, LANE_WIDTH_M)) is None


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


def test_the_policy_sends_the_route_s_lane_change(tmp_path):
    path = _side_by_side(tmp_path / "beside.osm")
    route = _route()
    offsets = _lane_change_offsets(_context(route, path, "a"), route, Pose.identity())
    assert offsets == pytest.approx(list(route[:, 1]), abs=1e-6)
    # No map, or one that is not Lanelet2: none.
    assert _lane_change_offsets(_context(route, None, "b"), route, Pose.identity()) is None
    other = _context(route, path, "c")
    other.map.format = "opendrive"
    assert _lane_change_offsets(other, route, Pose.identity()) is None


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
