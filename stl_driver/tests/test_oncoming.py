# SPDX-License-Identifier: Apache-2.0
"""Giving way to oncoming traffic only on the turn across it, by the side
traffic keeps to (``driving_side``; ``core/src/oncoming.rs``), on the
nishishinjuku fixture map (``data/nishishinjuku.osm``, keep-left): a step of
the policy as a run drives it, its map set the Lanelet2 map, whose two-way
roads say which side traffic keeps to.

The ego is 15 m before the junction at 4 m/s, along its lanelets' centrelines;
an oncoming car 10 m before the end of its lane at 10 m/s (#4413).
"""

from __future__ import annotations

import dataclasses
import logging
import math
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from carla_driver_interface.driver import DriveContext, SessionState
from carla_driver_interface.geometry import Pose, Trajectory
from carla_driver_interface.protocol import (
    AABB,
    CarlaActorState,
    CarlaRendererData,
    DynamicState,
    TrafficLightState,
    Vec3,
)
from carla_driver_interface.protocol import Pose as PoseProto
from carla_driver_interface.protocol import Quat as QuatProto

from stl_driver.config import config_from_mapping
from stl_driver.lanelet2_osm import driving_side, read_osm
from stl_driver.policy import EgoPolicy, _driving_side_of, _map_driving_side
from stl_driver.stop_lines import _Graph, _Map

DATA = Path(__file__).resolve().parents[2] / "data"
OSM = DATA / "nishishinjuku.osm"
TIME_NOW_US = 1_700_000_000_000_000


class _MapSet:
    """A map set's Lanelet2 map (``MapFiles``), that cannot say where the
    road is."""

    format = "lanelet2"

    def __init__(self, path: Path = OSM) -> None:
        self.path = path

    def drivable_extent(self, *_: object) -> None:
        raise ValueError("this map set does not say where the road is")


@lru_cache(maxsize=1)
def _graph() -> _Graph:
    return _Graph(_Map(read_osm(str(OSM))).lanelets)


def _centreline(lanelets: int | tuple[int, ...]) -> np.ndarray:
    """The centreline along ``lanelets``, one after the other."""
    graph = _graph()
    lines = [
        np.asarray(graph.vertices[graph._index[(k, False)]].centreline(), dtype=np.float64)
        for k in ((lanelets,) if isinstance(lanelets, int) else lanelets)
    ]
    return np.vstack([lines[0], *(line[1:] for line in lines[1:])]).reshape(-1, 2)


def _back(line: np.ndarray, distance_m: float) -> tuple[np.ndarray, float]:
    """The point ``distance_m`` before the end of ``line``, and the heading there."""
    for a, b in zip(line[-2::-1], line[:0:-1], strict=True):
        step = float(np.hypot(*(b - a)))
        if step >= distance_m:
            return b + (a - b) * (distance_m / step), math.atan2(*(b - a)[::-1])
        distance_m -= step
    raise AssertionError("the lanelet is too short")


def _quat(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)])


def _turn_step(
    lanelets: tuple[int, int, int],
    oncoming: int | tuple[int, ...],
    policy: EgoPolicy,
    map_says: bool = True,
) -> dict[str, float]:
    """The debug scalars of one step: the ego 15 m before turning from
    ``lanelets[0]`` through ``lanelets[1]`` onto ``lanelets[2]``, a car on
    ``oncoming`` 10 m before its end at 10 m/s. Unless ``map_says``, the map
    does not say which side traffic keeps to."""
    before, turn, after = (_centreline(k) for k in lanelets)
    route_local = np.vstack([before, turn[1:], after[1:]])
    ego, yaw = _back(before, 15.0)
    ahead = route_local[(route_local - ego) @ np.array([math.cos(yaw), math.sin(yaw)]) > 0.0]
    anchor = Pose(np.array([*ego, 0.0]), _quat(yaw))
    route = anchor.inverse().transform_points(np.column_stack([ahead, np.zeros(len(ahead))]))
    car, heading = _back(_centreline(oncoming), 10.0)
    data = CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_NONE,
        ego_traffic_light_distance_m=-1.0,
        actors=[
            CarlaActorState(
                track_id="oncoming",
                type_id="vehicle.tesla.model3",
                pose_local_to_aabb=PoseProto(
                    vec=Vec3(x=float(car[0]), y=float(car[1]), z=0.0),
                    quat=QuatProto(
                        w=math.cos(heading / 2.0), x=0.0, y=0.0, z=math.sin(heading / 2.0)
                    ),
                ),
                aabb=AABB(size_x=4.5, size_y=1.9, size_z=1.5),
                dynamic_state=DynamicState(
                    linear_velocity=Vec3(
                        x=10.0 * math.cos(heading), y=10.0 * math.sin(heading), z=0.0
                    )
                ),
            )
        ],
    )
    session = SessionState(uuid="turn", seed=0, scene_id="t", cameras={})
    session.route_waypoints_in_rig = route
    session.ego_trajectory = Trajectory([TIME_NOW_US], [anchor])
    session.dynamic_states = [DynamicState(linear_velocity=Vec3(x=4.0, y=0.0, z=0.0))]
    policy.on_session_start(session)
    ctx = DriveContext(
        session=session,
        time_now_us=TIME_NOW_US,
        time_query_us=TIME_NOW_US + 100_000,
        renderer_data=data,
    )
    ctx = dataclasses.replace(ctx, map=_MapSet())
    if map_says:
        return policy.drive(ctx).debug_scalars
    with patch("stl_driver.policy._map_driving_side", return_value=None):
        return policy.drive(ctx).debug_scalars


def _yields(scalars: dict[str, float]) -> bool:
    return scalars.get("oncoming_yielding_to", 0.0) > 0.0


#: The issue's left turn, 3001041 -> 302 -> 285, and an oncoming car on 131,
#: which goes on straight (304) or turns right (305) into 285.
KERB_SIDE_LEFT = ((3001041, 302, 285), 131)
#: Its mirror: the right turn 131 -> 305 -> 285, across a car on 3001041.
ACROSS_RIGHT = ((131, 305, 285), 3001041)
#: A right turn at an offset junction, across a car on 3001276 (short: from
#: 564 before it) that turns left into its exit with right of way (art. 37):
#: an earlier, geometric fix for #4413 let it be cut off.
OFFSET_RIGHT = ((3002012, 346, 143), (564, 3001276))


@pytest.fixture(scope="module")
def by_the_map() -> EgoPolicy:
    return EgoPolicy()


def test_the_fixture_map_keeps_left_by_its_two_way_roads():
    assert _driving_side_of(str(OSM)) == "left"
    assert _map_driving_side(_MapSet()) == "left"
    # No map, or a map that is no Lanelet2 map: nothing says.
    assert _map_driving_side(None) is None
    other = _MapSet()
    other.format = "opendrive"
    assert _map_driving_side(other) is None


def test_a_kerb_side_left_turn_gives_way_to_no_oncoming_car(by_the_map):
    """#4413: keeping left, an oncoming car that may turn right into the
    exit of the ego's left turn turns across it and gives way to it."""
    assert not _yields(_turn_step(*KERB_SIDE_LEFT, by_the_map))
    # Keeping left by the setting, the map not saying.
    keep_left = EgoPolicy(config=config_from_mapping({"driving_side": "left"}))
    assert not _yields(_turn_step(*KERB_SIDE_LEFT, keep_left, map_says=False))


@pytest.mark.parametrize("turn", [ACROSS_RIGHT, OFFSET_RIGHT])
def test_a_right_turn_across_oncoming_traffic_still_gives_way(by_the_map, turn):
    scalars = _turn_step(*turn, by_the_map)
    assert scalars["oncoming_yielding_to"] == 1.0
    assert scalars["crosswalk_active"] == 1.0
    keep_left = EgoPolicy(config=config_from_mapping({"driving_side": "left"}))
    assert _yields(_turn_step(*turn, keep_left, map_says=False))


def test_traffic_keeps_right_where_nothing_says_otherwise_and_the_rule_mirrors():
    """Without a map to say, traffic keeps right (CARLA's towns): the left
    turn is the one across, and the right turn the kerb-side one. The setting
    wins over the map."""
    for policy, map_says in [
        (EgoPolicy(), False),
        (EgoPolicy(config=config_from_mapping({"driving_side": "right"})), True),
    ]:
        assert _yields(_turn_step(*KERB_SIDE_LEFT, policy, map_says))
        assert not _yields(_turn_step(*ACROSS_RIGHT, policy, map_says))


def _osm(tmp_path: Path, name: str, lanelets: list[tuple[str, str, str]]) -> str:
    """A Lanelet2 file of *lanelets*, each ``(subtype, left way, right way)``,
    over ways ``a``..``d``: four parallel lines of two nodes each."""
    nodes = "".join(f'<node id="{k}" lat="0" lon="0"/>' for k in range(1, 9))
    ways = "".join(
        f'<way id="{w}"><nd ref="{2 * k + 1}"/><nd ref="{2 * k + 2}"/></way>'
        for k, w in enumerate("1234")
    )
    relations = "".join(
        f'<relation id="{100 + k}"><member type="way" ref="{left}" role="left"/>'
        f'<member type="way" ref="{right}" role="right"/>'
        f'<tag k="type" v="lanelet"/><tag k="subtype" v="{subtype}"/></relation>'
        for k, (subtype, left, right) in enumerate(lanelets)
    )
    path = tmp_path / name
    path.write_text(f'<?xml version="1.0"?><osm>{nodes}{ways}{relations}</osm>')
    return str(path)


def test_the_side_of_a_lanelet2_map_is_that_of_its_shared_bounds(tmp_path, caplog):
    # Two lanes sharing way 2 as both their lefts: traffic keeps right.
    keep_right = _osm(tmp_path, "rht.osm", [("road", "2", "1"), ("road", "2", "3")])
    assert driving_side(read_osm(keep_right)) == "right"
    # As both their rights: it keeps left.
    keep_left = _osm(tmp_path, "lht.osm", [("road", "1", "2"), ("road", "3", "2")])
    assert driving_side(read_osm(keep_left)) == "left"
    # Lanes one way only (a left bound one's right): nothing says.
    one_way = _osm(tmp_path, "one.osm", [("road", "2", "1"), ("road", "3", "2")])
    assert driving_side(read_osm(one_way)) is None
    # Nor do two crosswalks, which are no road's lanes.
    walks = _osm(tmp_path, "walk.osm", [("crosswalk", "1", "2"), ("crosswalk", "3", "2")])
    assert driving_side(read_osm(walks)) is None
    # As many bounds each way: nothing says.
    even = _osm(
        tmp_path,
        "even.osm",
        [("road", "2", "1"), ("road", "2", "3"), ("road", "1", "4"), ("road", "3", "4")],
    )
    assert driving_side(read_osm(even)) is None
    # One that cannot be read says nothing, and is warned of once.
    missing = _MapSet(tmp_path / "missing.osm")
    with caplog.at_level(logging.WARNING, logger="stl_driver.policy"):
        assert _map_driving_side(missing) is None
        assert _map_driving_side(missing) is None
    assert sum("driving side" in r.getMessage() for r in caplog.records) == 1
