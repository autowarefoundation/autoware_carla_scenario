# SPDX-License-Identifier: Apache-2.0
"""A requested lateral offset kept on the road (`stl_driver.road`)."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pytest
from carla_driver_interface.driver import DriveContext, SessionState
from carla_driver_interface.geometry import Pose

from stl_driver.frenet import shift_route
from stl_driver.road import offsets_on_road
from tests.fake_world import FakeWorld
from tests.test_closed_loop import shared_policy


class _Road:
    """A road reaching ``left`` and ``right`` of every point; records what it was asked."""

    def __init__(self, left: float, right: float) -> None:
        self.left, self.right = left, right
        self.points: np.ndarray | None = None
        self.headings: np.ndarray | None = None

    def drivable_extent(self, points, headings, reach_m=20.0):
        self.points, self.headings = np.asarray(points), np.asarray(headings)
        n = len(self.headings)
        return np.full(n, self.left), np.full(n, self.right)


def _straight_rig(n: int = 10) -> np.ndarray:
    xs = np.arange(n, dtype=np.float64) * 2.0
    return np.stack([xs, np.zeros(n), np.zeros(n)], axis=1)


def _kept(offset: float, road: _Road, anchor: Pose | None = None) -> np.ndarray:
    return offsets_on_road(
        _straight_rig(),
        anchor or Pose.identity(),
        offset,
        road,
        half_width_m=1.0,
        margin_m=0.15,
    )


def test_an_offset_towards_the_edge_stops_short_of_it():
    # The lane's centre 1.75 m from the right edge: the side keeps 0.15 m in.
    road = _Road(left=5.25, right=1.75)
    np.testing.assert_allclose(_kept(-3.5, road), -0.6)


def test_an_offset_with_room_is_driven_as_asked():
    np.testing.assert_allclose(_kept(3.5, _Road(left=5.25, right=1.75)), 3.5)


def test_no_offset_asks_nothing_of_the_map():
    road = _Road(left=5.25, right=1.75)
    np.testing.assert_allclose(_kept(0.0, road), 0.0)
    assert road.points is None


def test_a_lane_narrower_than_the_car_keeps_the_route():
    np.testing.assert_allclose(_kept(-1.0, _Road(left=0.9, right=0.9)), 0.0)
    np.testing.assert_allclose(_kept(1.0, _Road(left=0.9, right=0.9)), 0.0)


def test_a_route_on_no_road_the_map_knows_drives_the_offset_as_asked():
    np.testing.assert_allclose(_kept(-3.5, _Road(left=0.0, right=0.0)), -3.5)


def test_the_road_is_asked_in_the_maps_frame():
    road = _Road(left=5.25, right=1.75)
    anchor = Pose.from_xyz_yaw(100.0, 50.0, 0.0, math.pi / 2)
    _kept(-1.0, road, anchor)
    assert road.points is not None and road.headings is not None
    # The rig's +x is the local +y here.
    np.testing.assert_allclose(road.points[:, 0], 100.0, atol=1e-9)
    np.testing.assert_allclose(road.points[:, 1], 50.0 + _straight_rig()[:, 0], atol=1e-9)
    np.testing.assert_allclose(road.headings, math.pi / 2)


class _Unreadable:
    """A map that cannot say where the road is (an xodr-only map set, say)."""

    def __init__(self) -> None:
        self.asked = 0

    def drivable_extent(self, points, headings, reach_m=20.0):
        self.asked += 1
        raise ValueError("no Lanelet2 map")


def _offsets(policy, uuid: str, offset: float, road) -> np.ndarray:
    """What the policy drives for ``offset`` this step of session ``uuid``, on ``road``."""
    ctx = DriveContext(
        session=SessionState(uuid=uuid, seed=0, scene_id="t", cameras={}),
        time_now_us=0,
        time_query_us=0,
        renderer_data=None,
        map=road,
    )
    return policy._offsets_on_road(
        _straight_rig(), Pose.identity(), offset, ctx, policy._memory(uuid)
    )


def test_an_unreadable_map_is_forgotten_with_its_session(caplog):
    # One policy serves every session of a run: a map that could not say where
    # the road is must not switch clamping off for the sessions after it.
    policy = shared_policy()
    limits = policy.config.limits
    edge = 1.75 - limits.ego_width_m / 2.0 - limits.road_edge_margin_m
    unreadable = _Unreadable()
    try:
        with caplog.at_level(logging.WARNING, logger="stl_driver.policy"):
            for _ in range(3):
                np.testing.assert_allclose(_offsets(policy, "unreadable", 3.5, unreadable), 3.5)
        # Reported once, and not asked again, for the rest of that session.
        assert unreadable.asked == 1
        assert len([r for r in caplog.records if "cannot say" in r.getMessage()]) == 1
        # The next session's map can say: the offset is clamped again.
        road = _Road(left=1.75, right=1.75)
        np.testing.assert_allclose(_offsets(policy, "readable", 3.5, road), edge)
    finally:
        for uuid in ("unreadable", "readable"):
            policy.on_session_close(SessionState(uuid=uuid, seed=0, scene_id="t", cameras={}))


def test_a_route_shifts_by_an_offset_per_waypoint():
    route = _straight_rig(3)
    shifted = shift_route(route, np.array([0.0, -0.5, -1.0]))
    np.testing.assert_allclose(shifted[:, 1], [0.0, -0.5, -1.0])
    np.testing.assert_allclose(shifted[:, 0], route[:, 0])


# -- closed loop, with a map ---------------------------------------------------

_MAP_ID = "Strip-000000000000"


def _write_map_set(map_dir: Path) -> None:
    """A Lanelet2 map set: the ego's lane (y -1.75..1.75) and an oncoming one left of it."""
    directory = map_dir / _MAP_ID
    directory.mkdir(parents=True)
    xs = np.linspace(-50.0, 1600.0, 34)
    strips = {1: (-1.75, 1.75, "road"), 2: (1.75, 5.25, "road"), 3: (-4.75, -1.75, "bicycle_lane")}
    nodes, ways, relations = [], [], []
    for k, (y0, y1, subtype) in strips.items():
        left = [k * 1000 + j for j in range(len(xs))]
        right = [k * 1000 + 500 + j for j in range(len(xs))]
        for j, x in enumerate(xs):
            nodes.append((left[j], x, y1))
            nodes.append((right[j], x, y0))
        ways += [(k * 10, left), (k * 10 + 1, right)]
        relations.append(
            f'<relation id="{k * 100}"><member type="way" ref="{k * 10}" role="left"/>'
            f'<member type="way" ref="{k * 10 + 1}" role="right"/>'
            f'<tag k="type" v="lanelet"/><tag k="subtype" v="{subtype}"/></relation>'
        )
    osm = ["<osm>"]
    osm += [
        f'<node id="{i}" lat="0" lon="0"><tag k="local_x" v="{x}"/>'
        f'<tag k="local_y" v="{y}"/></node>'
        for i, x, y in nodes
    ]
    osm += [
        f'<way id="{i}">' + "".join(f'<nd ref="{n}"/>' for n in refs) + "</way>" for i, refs in ways
    ]
    osm += relations + ["</osm>"]
    (directory / "lanelet2_map.osm").write_text("".join(osm))
    files = {
        "manifest.json": {
            "map_id": _MAP_ID,
            "map_name": "Strip",
            "source": "map.xodr",
            "ir": "map.ir.json",
            "read_trace": "read.trace.json",
            "formats": {
                "lanelet2": {
                    "path": "lanelet2_map.osm",
                    "trace": "lanelet2.trace.json",
                    "provided": True,
                }
            },
        },
        "map.ir.json": {},
        "read.trace.json": {"links": []},
        "lanelet2.trace.json": {"links": []},
    }
    for name, content in files.items():
        (directory / name).write_text(json.dumps(content))
    (directory / "map.xodr").write_text("<OpenDRIVE/>")


class _Drifting(FakeWorld):
    """Asks for a lateral offset, on a world whose map the policy can open."""

    def __init__(self, *args, offset: float, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.offset = offset

    def environment(self, pose, now_us):
        data = super().environment(pose, now_us)
        data.velocity_limit_mps = 10.0
        data.lateral_offset_m = self.offset
        data.map_id = _MAP_ID
        return data


@pytest.mark.slow
def test_it_drifts_to_the_road_edge_and_no_further(tmp_path: Path):
    _write_map_set(tmp_path)
    xs = np.arange(0.0, 1500.0, 2.0)
    route = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
    policy = shared_policy()
    policy.map_dir = str(tmp_path)
    try:
        # To the right, towards the bicycle lane: the side stops 0.15 m inside
        # the road, 1.75 - 1.0 - 0.15 = 0.6 m off the route.
        right = _Drifting(route, speed_limit_mps=8.33, horizon_m=200.0, offset=-3.5).run(
            policy, 120
        )
        # To the left, onto the oncoming lane: the road is there.
        left = _Drifting(route, speed_limit_mps=8.33, horizon_m=200.0, offset=3.5).run(policy, 120)
    finally:
        policy.map_dir = None
    assert np.asarray(right.route_errors_m[-20:]) == pytest.approx(0.6, abs=0.1)
    assert np.asarray(left.route_errors_m[-20:]) == pytest.approx(3.5, abs=0.1)
