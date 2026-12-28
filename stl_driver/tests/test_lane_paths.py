# SPDX-License-Identifier: Apache-2.0
"""A road user's ways along the map's lanes (``stl_driver.lane_paths``), the
ways the oncoming-traffic rule reads (``core/src/oncoming.rs``)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from stl_driver.lane_paths import LanePaths
from stl_driver.lanelet2_osm import read_osm


def _osm(path: Path) -> Path:
    """Lanes 4 m wide along +x: a road to x = 25, a junction lanelet straight
    on to x = 55 and one turning left off the same edge up to y = 30, then a
    road on from x = 55 to x = 85 and another to x = 115."""
    nodes = {
        1: (0.0, 2.0),
        2: (0.0, -2.0),
        3: (25.0, 2.0),
        4: (25.0, -2.0),
        5: (55.0, 2.0),
        6: (55.0, -2.0),
        7: (85.0, 2.0),
        8: (85.0, -2.0),
        9: (115.0, 2.0),
        10: (115.0, -2.0),
        11: (36.0, 30.0),
        12: (40.0, 30.0),
    }
    ways = {
        20: (1, 3),
        21: (2, 4),
        22: (3, 5),
        23: (4, 6),
        24: (5, 7),
        25: (6, 8),
        26: (7, 9),
        27: (8, 10),
        28: (3, 11),
        29: (4, 12),
    }
    lanelets = {
        30: (20, 21, None),
        31: (22, 23, "straight"),
        32: (24, 25, None),
        33: (26, 27, None),
        34: (28, 29, "left"),
    }
    xml = ['<?xml version="1.0"?>', '<osm version="0.6">']
    for i, (x, y) in nodes.items():
        xml.append(
            f'<node id="{i}" lat="0" lon="0">'
            f'<tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/></node>'
        )
    for w, (a, b) in ways.items():
        xml.append(f'<way id="{w}"><nd ref="{a}"/><nd ref="{b}"/></way>')
    for rel, (left, right, turn) in lanelets.items():
        tag = "" if turn is None else f'<tag k="turn_direction" v="{turn}"/>'
        xml.append(
            f'<relation id="{rel}"><member type="way" ref="{left}" role="left"/>'
            f'<member type="way" ref="{right}" role="right"/>'
            f'<tag k="type" v="lanelet"/><tag k="subtype" v="road"/>{tag}</relation>'
        )
    xml.append("</osm>")
    path.write_text("\n".join(xml))
    return path


@pytest.fixture
def lanes(tmp_path: Path) -> LanePaths:
    return LanePaths(read_osm(str(_osm(tmp_path / "lanes.osm"))))


def test_a_way_goes_through_the_first_junction_along_every_branch(lanes):
    ways = lanes.ways((10.0, 0.0), 0.0, 500.0)
    ends = sorted(tuple(round(v, 6) for v in way[-1]) for way in ways)
    # Straight on, out of the junction at x = 55 and no further; and the left turn.
    assert ends == [(38.0, 30.0), (55.0, 0.0)]
    for way in ways:
        assert way[0] == [10.0, 0.0]


def test_a_way_follows_its_lane_s_bend_not_its_heading(lanes):
    # On the left turn, heading up it.
    heading = math.atan2(30.0, 13.0)
    (way,) = lanes.ways((30.0, 11.5), heading, 500.0)
    assert way[-1] == pytest.approx([38.0, 30.0])


def test_a_way_is_cut_at_the_length_asked(lanes):
    ways = lanes.ways((60.0, 0.0), 0.0, 30.0)
    assert len(ways) == 1
    assert ways[0][-1] == pytest.approx([90.0, 0.0])


def test_none_against_the_lane_nor_off_it(lanes):
    assert lanes.ways((10.0, 0.0), math.pi, 500.0) == []
    assert lanes.ways((10.0, 50.0), 0.0, 500.0) == []
    # Across the lane, beyond the tolerance a lane is read along.
    assert lanes.ways((10.0, 0.0), math.radians(60.0), 500.0) == []


class _Map:
    format = "lanelet2"

    def __init__(self, path: Path) -> None:
        self.path = path


class _Ctx:
    def __init__(self, path: Path) -> None:
        self.map = _Map(path)


def _actor(x: float, y: float, yaw: float, **flags: bool) -> dict:
    return {
        "pose": {
            "position": [x, y, 0.0],
            "quat_xyzw": [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)],
        },
        "velocity_mps": [0.0, 0.0, 0.0],
        "size_m": [4.5, 1.9],
        "heading_unknown": False,
        **flags,
    }


def test_the_policy_sends_each_actor_s_ways_in_order(tmp_path):
    import numpy as np
    from carla_driver_interface.geometry import Pose

    from stl_driver.policy import _actor_lanes

    ctx = _Ctx(_osm(tmp_path / "lanes.osm"))
    route = np.array([[float(x), 0.0, 0.0] for x in range(0, 30)])
    anchor = Pose(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
    actors = [
        _actor(10.0, 0.0, 0.0),
        _actor(60.0, 0.0, 0.0, pedestrian=True),
        _actor(60.0, 0.0, 0.0, pedestrian=True, two_wheeler=True),
        _actor(10.0, 50.0, 0.0),
    ]
    found = _actor_lanes(ctx, route, anchor, actors)
    assert [len(ways) for ways in found] == [2, 0, 1, 0]
    # Read out to as far as the route reaches from it (60 m off, and 29 m of
    # route), or to where its lanes end, at x = 115.
    (way,) = found[2]
    assert way[-1] == pytest.approx([115.0, 0.0])
    # From an ego at x = 55: 5 m off, out to x = 60 + 5 + 29.
    there = Pose(np.array([55.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]))
    near = _actor_lanes(ctx, route, there, [_actor(60.0, 0.0, 0.0)])
    assert near[0][0][-1] == pytest.approx([94.0, 0.0])
    # None on any lane: nothing sent.
    assert _actor_lanes(ctx, route, anchor, actors[1:2] + actors[3:]) == []
