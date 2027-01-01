"""Which road users the ego's sensors see (``driver.actor_sensors``).

The geometry is tested on its own, then through the ground-truth payload a
policy reads: with sensors set, an actor within ``actor_horizon_m`` is reported
only when one of them sees it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Optional

import pytest

from autoware_carla_scenario.driver.actor_visibility import (
    ActorFootprint,
    ActorSensorConfig,
    SensorView,
    StaticBackground,
    _Occluder,
    reported_range_m,
    visible_actors,
)
from autoware_carla_scenario.driver.base import DriverClientConfig
from autoware_carla_scenario.driver.geometry import Pose
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.driver import renderer
from autoware_carla_scenario.driver.renderer import RendererDataBuilder
from autoware_carla_scenario.perception_fault import (
    PerceivedCategory,
    PerceptionFault,
    reset_perception_faults,
    set_perception_fault,
)
from autoware_carla_scenario.t4_scene.convert import log_to_scene

from .test_driver_renderer import (
    _build,
    _ego,
    _place,
    _velocity,
    _vehicle,
    _walker,
    _world,
)
from .test_t4_live import _ActorSnapshot, _numeric, _with_a_car


def _car(x: float, y: float = 0.0, yaw: float = 0.0) -> ActorFootprint:
    return ActorFootprint(x=x, y=y, yaw=yaw, length=4.8, width=2.0)


def _front(fov: float = 90.0, range_m: float = 100.0) -> SensorView:
    return ActorSensorConfig(horizontal_fov_deg=fov, range_m=range_m).view(
        Pose.identity()
    )


# ---------------------------------------------------------------------------
# The one range a policy is told (#3721)
# ---------------------------------------------------------------------------


def test_a_sensor_sees_forward_when_its_view_takes_in_straight_ahead() -> None:
    assert ActorSensorConfig().sees_forward
    assert ActorSensorConfig(horizontal_fov_deg=120.0).sees_forward
    assert ActorSensorConfig(yaw=-50.0, horizontal_fov_deg=120.0).sees_forward
    assert not ActorSensorConfig(yaw=70.0, horizontal_fov_deg=120.0).sees_forward
    assert not ActorSensorConfig(yaw=180.0, horizontal_fov_deg=90.0).sees_forward
    assert ActorSensorConfig(yaw=540.0, horizontal_fov_deg=360.0).sees_forward
    assert ActorSensorConfig(yaw=-360.0, horizontal_fov_deg=10.0).sees_forward


def test_the_reported_range_is_the_longest_forward_sensors_capped_by_the_horizon() -> (
    None
):
    """Without sensors, the horizon; with them, the longest range of one
    that sees forward, no farther than the horizon; 0 when none does."""
    front = ActorSensorConfig(
        logical_id="front", horizontal_fov_deg=120.0, range_m=120.0
    )
    long_rear = ActorSensorConfig(
        logical_id="rear", yaw=180.0, horizontal_fov_deg=90.0, range_m=300.0
    )
    roof = ActorSensorConfig(logical_id="roof", range_m=200.0)
    assert reported_range_m(250.0) == 250.0
    assert reported_range_m(math.inf) == math.inf
    assert reported_range_m(250.0, (front, long_rear)) == 120.0
    assert reported_range_m(250.0, (front, roof)) == 200.0
    assert reported_range_m(150.0, (front, roof)) == 150.0
    assert reported_range_m(250.0, (long_rear,)) == 0.0
    unbounded = ActorSensorConfig(logical_id="far", range_m=math.inf)
    assert reported_range_m(250.0, (unbounded,)) == 250.0


def test_the_configs_actor_range_follows_what_the_policy_is_sent() -> None:
    """``DriverClientConfig.actor_range_m``: the reduction above, 0 without
    the road users in the report, and none without a report."""
    assert DriverClientConfig().actor_horizon_m == 300.0
    assert DriverClientConfig().actor_range_m == 300.0
    sensors = (ActorSensorConfig(horizontal_fov_deg=120.0, range_m=120.0),)
    assert DriverClientConfig(actor_sensors=sensors).actor_range_m == 120.0
    assert DriverClientConfig(send_actor_ground_truth=False).actor_range_m == 0.0
    assert DriverClientConfig(send_renderer_data=False).actor_range_m is None


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def test_a_front_sensor_sees_ahead_and_not_behind() -> None:
    seen = visible_actors([_front()], [_car(20.0), _car(-20.0)], occlusion=False)
    assert seen == [True, False]


def test_the_field_of_view_is_its_full_width() -> None:
    # 90 degrees: 45 to either side.  At (20, 19) the box's near corner is
    # inside 45 degrees; at (20, 30) none of it is.
    seen = visible_actors(
        [_front(90.0)], [_car(20.0, 19.0), _car(20.0, 30.0)], occlusion=False
    )
    assert seen == [True, False]


def test_part_of_the_box_in_range_is_enough() -> None:
    # The box reaches from 98.6 m to 103.4 m: its near side is in range.
    seen = visible_actors(
        [_front(range_m=100.0)], [_car(101.0), _car(110.0)], occlusion=False
    )
    assert seen == [True, False]


def test_the_mount_and_yaw_follow_the_ego_in_carlas_convention() -> None:
    # CARLA's yaw 90 turns right; right is -y in the local frame.
    right = ActorSensorConfig(yaw=90.0, horizontal_fov_deg=60.0).view(Pose.identity())
    seen = visible_actors([right], [_car(0.0, -20.0), _car(0.0, 20.0)], occlusion=False)
    assert seen == [True, False]
    # A rear sensor mounted 2 m behind an ego that faces +y (local yaw +90 deg).
    ego = Pose.from_xyz_yaw(10.0, 5.0, 0.0, math.pi / 2)
    rear = ActorSensorConfig(position_x=-2.0, yaw=180.0, horizontal_fov_deg=60.0)
    view = rear.view(ego)
    assert (view.x, view.y) == pytest.approx((10.0, 3.0))
    seen = visible_actors(
        [view], [_car(10.0, -20.0), _car(10.0, 30.0)], occlusion=False
    )
    assert seen == [True, False]


def test_an_all_round_sensor_sees_every_side() -> None:
    cars = [_car(20.0), _car(-20.0), _car(0.0, 20.0), _car(0.0, -20.0)]
    assert visible_actors([_front(360.0)], cars, occlusion=False) == [True] * 4


def test_any_sensor_seeing_it_is_enough() -> None:
    back = ActorSensorConfig(yaw=180.0, horizontal_fov_deg=90.0).view(Pose.identity())
    seen = visible_actors([_front(), back], [_car(20.0), _car(-20.0)], occlusion=False)
    assert seen == [True, True]


def test_a_car_wholly_behind_another_is_hidden() -> None:
    seen = visible_actors([_front()], [_car(10.0), _car(25.0)], occlusion=True)
    assert seen == [True, False]
    # Not without occlusion.
    seen = visible_actors([_front()], [_car(10.0), _car(25.0)], occlusion=False)
    assert seen == [True, True]


def test_a_car_half_behind_another_is_still_seen() -> None:
    seen = visible_actors([_front()], [_car(10.0), _car(25.0, 2.5)], occlusion=True)
    assert seen == [True, True]


def test_a_pedestrian_behind_a_parked_truck_is_hidden_until_it_steps_out() -> None:
    truck = ActorFootprint(x=10.0, y=3.0, yaw=0.0, length=10.0, width=2.5)
    walker = ActorFootprint(x=14.0, y=6.0, yaw=0.0, length=0.5, width=0.5)
    stepped_out = ActorFootprint(x=14.0, y=1.0, yaw=0.0, length=0.5, width=0.5)
    sensor = [_front(180.0)]
    assert visible_actors(sensor, [truck, walker], occlusion=True) == [True, False]
    assert visible_actors(sensor, [truck, stepped_out], occlusion=True) == [True, True]


def test_a_sight_line_through_two_opposite_corners_is_blocked() -> None:
    # A box turned 45 degrees right in front: the line along +x passes through
    # two of its corners, crossing no side strictly.
    diamond = ActorFootprint(x=10.0, y=0.0, yaw=math.pi / 4, length=2.0, width=2.0)
    dot = ActorFootprint(x=20.0, y=0.0, yaw=0.0, length=0.01, width=0.01)
    assert visible_actors([_front()], [diamond, dot], occlusion=True) == [True, False]


def test_a_line_through_opposite_corners_of_a_box_near_the_target_is_blocked() -> None:
    # Issue #4084: the sight lines to three of the pedestrian's points run
    # along the box's diagonal, and the box is nearer the pedestrian than the
    # sensor, so the middle of each line is outside the box.
    sensor = SensorView(x=0.0, y=0.0, heading=0.0, half_fov=math.pi, range_m=100.0)
    box = ActorFootprint(x=8.0, y=8.0, yaw=0.0, length=4.0, width=4.0)
    walker = ActorFootprint(x=10.5, y=10.5, yaw=0.0, length=0.5, width=0.5)
    assert visible_actors([sensor], [box, walker], occlusion=True) == [True, False]


def _square() -> _Occluder:
    # The square from (6, 6) to (10, 10).
    box = ActorFootprint(x=8.0, y=8.0, yaw=0.0, length=4.0, width=4.0)
    return _Occluder(
        corners=box.corners(), centre=(box.x, box.y), radius=math.hypot(4.0, 4.0) / 2
    )


@pytest.mark.parametrize(
    ("start", "end"),
    [
        # Through two opposite corners, the box anywhere along the line.
        ((0.0, 0.0), (10.5, 10.5)),
        ((0.0, 0.0), (30.0, 30.0)),
        ((0.0, 16.0), (16.0, 0.0)),
        # From outside to the far corner, and from a corner to outside.
        ((0.0, 0.0), (10.0, 10.0)),
        ((6.0, 6.0), (12.0, 12.0)),
        # Corner to corner, the diagonal itself.
        ((6.0, 6.0), (10.0, 10.0)),
        # In through one corner, out across a side.
        ((0.0, 4.0), (12.0, 8.0)),
        # In through one corner, ending on the far side.
        ((2.0, 4.0), (10.0, 8.0)),
    ],
)
def test_a_line_through_the_interior_is_hidden(
    start: tuple[float, float], end: tuple[float, float]
) -> None:
    assert _square().hides(start, end)
    assert _square().hides(end, start)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        # Along a side, its whole length and part of it.
        ((0.0, 6.0), (12.0, 6.0)),
        ((7.0, 10.0), (12.0, 10.0)),
        ((10.0, 0.0), (10.0, 20.0)),
        # Touching only at a corner, through it and ending on it.
        ((0.0, 12.0), (12.0, 0.0)),
        ((12.0, 4.0), (10.0, 6.0)),
        ((0.0, 0.0), (6.0, 6.0)),
        ((12.0, 12.0), (10.0, 10.0)),
        # Nowhere near.
        ((0.0, 0.0), (20.0, 0.0)),
    ],
)
def test_a_line_that_does_not_enter_the_interior_is_not_hidden(
    start: tuple[float, float], end: tuple[float, float]
) -> None:
    assert not _square().hides(start, end)
    assert not _square().hides(end, start)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"horizontal_fov_deg": 0.0}, "more than 0 and at most 360"),
        ({"horizontal_fov_deg": 361.0}, "more than 0 and at most 360"),
        ({"range_m": 0.0}, "range_m must be positive"),
        ({"range_m": math.nan}, "range_m must be positive"),
        ({"yaw": math.inf}, "yaw must be finite"),
        ({"position_x": True}, "position_x"),
        ({"logical_id": ""}, "logical_id must be a non-empty string"),
    ],
)
def test_a_sensor_out_of_its_domain_is_refused(settings: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ActorSensorConfig(**settings)


def test_an_infinite_range_is_allowed() -> None:
    assert ActorSensorConfig(range_m=math.inf).range_m == math.inf


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_actor_sensors_are_read_from_the_driver_block() -> None:
    config = DriverClientConfig.from_mapping(
        {
            "actor_sensors": [
                {"logical_id": "front", "horizontal_fov_deg": 120.0, "range_m": 80.0},
                {"logical_id": "rear", "yaw": 180.0, "position_x": None},
            ],
            "actor_occlusion": "true",
        }
    )
    assert [s.logical_id for s in config.actor_sensors] == ["front", "rear"]
    assert config.actor_sensors[0].range_m == 80.0
    assert config.actor_sensors[1].position_x == 0.0
    assert config.actor_occlusion is True
    assert DriverClientConfig().actor_sensors == ()


def test_a_bad_actor_sensor_names_its_entry() -> None:
    with pytest.raises(
        ValueError, match=r"^driver\.actor_sensors\[1\] \('rear'\): range_m"
    ):
        DriverClientConfig.from_mapping(
            {"actor_sensors": [{}, {"logical_id": "rear", "range_m": -1.0}]}
        )
    with pytest.raises(ValueError, match="not a field|unknown|rang"):
        DriverClientConfig.from_mapping({"actor_sensors": [{"rang": 1.0}]})


def test_actor_sensor_ids_are_unique() -> None:
    with pytest.raises(ValueError, match="logical ids must be unique"):
        DriverClientConfig.from_mapping({"actor_sensors": [{}, {}]})


def test_occlusion_needs_a_sensor() -> None:
    with pytest.raises(ValueError, match="actor_occlusion"):
        DriverClientConfig(actor_occlusion=True)


# ---------------------------------------------------------------------------
# The payload
# ---------------------------------------------------------------------------


def test_without_sensors_every_actor_in_the_horizon_is_reported() -> None:
    actors = [_vehicle(2, x=20.0), _vehicle(3, x=-20.0)]
    message = _build(_world(actors=actors), _ego())
    assert sorted(a.track_id for a in message.actors) == ["2", "3"]


def test_only_what_a_sensor_sees_is_reported() -> None:
    front = ActorSensorConfig(logical_id="front", horizontal_fov_deg=90.0)
    actors = [
        _vehicle(2, x=20.0),
        _vehicle(3, x=-20.0),
        # CARLA's y is right: (0, 20) is to the right of the ego.
        _walker(4, x=0.0, y=20.0),
    ]
    message = _build(_world(actors=actors), _ego(), actor_sensors=(front,))
    assert [a.track_id for a in message.actors] == ["2"]


def test_the_sensor_rides_on_the_egos_carla_transform() -> None:
    # An ego turned to face CARLA's +y (yaw 90, right of +x): its front sensor
    # sees the car at CARLA (0, 20), not the one at (20, 0).
    ego = _ego()
    ego.get_transform.return_value.rotation.yaw = 90.0
    front = ActorSensorConfig(horizontal_fov_deg=90.0)
    actors = [_vehicle(2, x=20.0), _vehicle(3, x=0.0, y=20.0)]
    message = _build(_world(actors=actors), ego, actor_sensors=(front,))
    assert [a.track_id for a in message.actors] == ["3"]


def test_occlusion_hides_a_car_behind_another() -> None:
    sensor = ActorSensorConfig(position_x=2.0)
    actors = [_vehicle(2, x=10.0), _vehicle(3, x=25.0)]
    message = _build(
        _world(actors=actors), _ego(), actor_sensors=(sensor,), actor_occlusion=True
    )
    assert [a.track_id for a in message.actors] == ["2"]
    message = _build(_world(actors=actors), _ego(), actor_sensors=(sensor,))
    assert sorted(a.track_id for a in message.actors) == ["2", "3"]


def test_the_horizon_still_applies_with_sensors() -> None:
    sensor = ActorSensorConfig(range_m=math.inf)
    actors = [_vehicle(2, x=40.0), _vehicle(3, x=400.0)]
    message = _build(
        _world(actors=actors), _ego(), actor_sensors=(sensor,), actor_horizon_m=150.0
    )
    assert [a.track_id for a in message.actors] == ["2"]


# ---------------------------------------------------------------------------
# The live T4Scene (#3534)
# ---------------------------------------------------------------------------


def _unseen(
    actors: list, reach_m: Optional[float] = 100.0, **overrides: Any
) -> frozenset[int]:
    config = DriverClientConfig(**overrides)
    builder = RendererDataBuilder(_world(actors=actors), _ego(), config)
    return builder.unseen_actor_ids(Pose.identity(), reach_m)


def test_the_unseen_road_users_are_the_ones_the_payload_leaves_out() -> None:
    sensor = ActorSensorConfig(position_x=2.0, horizontal_fov_deg=180.0)
    actors = [
        _vehicle(2, x=10.0),
        _walker(3, x=25.0),  # behind the car
        _vehicle(4, x=-20.0),  # behind the ego
        _vehicle(5, x=400.0),  # beyond the horizon: no candidate at all
    ]
    overrides: dict[str, Any] = {"actor_sensors": (sensor,), "actor_occlusion": True}
    message = _build(_world(actors=actors), _ego(), **overrides)
    assert [a.track_id for a in message.actors] == ["2"]
    assert _unseen(actors, **overrides) == {3, 4}


def test_road_users_beyond_the_horizon_are_judged_out_to_the_scenes_reach() -> None:
    """The scene reaches further than ``actor_horizon_m``: a road user out
    there no sensor sees is unseen too (#3534)."""
    sensor = ActorSensorConfig(position_x=2.0, horizontal_fov_deg=90.0)
    actors = [
        _vehicle(2, x=-60.0),  # behind the ego, beyond the horizon
        _vehicle(3, x=50.0),  # ahead, beyond the horizon: seen
        _vehicle(4, x=70.0),  # ... and behind that one
        _vehicle(5, x=-10.0),  # behind the ego, within the horizon
    ]
    overrides: dict[str, Any] = {
        "actor_sensors": (sensor,),
        "actor_occlusion": True,
        "actor_horizon_m": 30.0,
    }
    message = _build(_world(actors=actors), _ego(), **overrides)
    assert [a.track_id for a in message.actors] == []
    assert _unseen(actors, reach_m=100.0, **overrides) == {2, 4, 5}
    assert _unseen(actors, reach_m=None, **overrides) == {2, 4, 5}
    # A scene that reaches no further than the horizon: the payload's.
    assert _unseen(actors, reach_m=20.0, **overrides) == {5}


def test_working_out_the_unseen_leaves_walkers_velocities_alone() -> None:
    sensor = ActorSensorConfig()
    walker = _walker(2, x=10.0, y=1.0, yaw=-90.0)
    config = DriverClientConfig(actor_sensors=(sensor,))
    builder = RendererDataBuilder(_world(actors=[walker]), _ego(), config)
    builder.build(1_000_000, Pose.identity())
    _place(walker, x=10.03, y=0.93)
    assert builder.unseen_actor_ids(Pose.identity()) == frozenset()
    _place(walker, x=10.07, y=0.86)
    # Measured from where it stood at the last build, not at the check.
    velocity = _velocity(builder.build(1_100_000, Pose.identity()))
    assert velocity == pytest.approx((0.7, 1.4, 0.0))


def test_a_carla_failure_leaves_no_road_user_out_and_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    world = _world(actors=[_vehicle(2, x=-20.0)])
    world.get_actors.side_effect = RuntimeError("time-out")
    config = DriverClientConfig(
        actor_sensors=(ActorSensorConfig(horizontal_fov_deg=90.0),)
    )
    builder = RendererDataBuilder(world, _ego(), config)
    with caplog.at_level("WARNING"):
        assert builder.unseen_actor_ids(Pose.identity()) == frozenset()
        assert builder.unseen_actor_ids(Pose.identity()) == frozenset()
    warnings = [r for r in caplog.records if "actor_sensors" in r.getMessage()]
    assert len(warnings) == 1
    assert "may be told" in warnings[0].getMessage()


def test_a_carla_failure_reading_the_egos_transform_is_caught_too() -> None:
    ego = _ego()
    world = _world(actors=[_vehicle(2, x=-20.0)])
    config = DriverClientConfig(
        actor_sensors=(ActorSensorConfig(horizontal_fov_deg=90.0),)
    )
    builder = RendererDataBuilder(world, ego, config)
    ego.get_transform.side_effect = RuntimeError("time-out")
    assert builder.unseen_actor_ids(Pose.identity()) == frozenset()


@pytest.mark.parametrize("yaw", [math.nan, math.inf])
def test_a_road_user_with_a_heading_not_finite_is_no_candidate(yaw: float) -> None:
    """#4584: ``unseen_actor_ids`` leaves it out, as :meth:`build` does,
    rather than raising for the quaternion it cannot build; the others are
    judged as usual."""
    sensor = ActorSensorConfig(position_x=2.0, horizontal_fov_deg=180.0)
    actors = [
        _vehicle(2, x=10.0),
        _walker(3, x=25.0),  # behind the car
        _vehicle(4, x=-20.0),  # behind the ego
        _vehicle(6, x=5.0, y=-3.0, yaw=yaw),  # in sight, no pose
        _walker(7, x=-15.0, yaw=yaw),  # out of sight, no pose
    ]
    overrides: dict[str, Any] = {"actor_sensors": (sensor,), "actor_occlusion": True}
    assert _unseen(actors, **overrides) == {3, 4}
    assert _unseen(actors, reach_m=500.0, **overrides) == {3, 4}
    message = _build(_world(actors=actors), _ego(), **overrides)
    assert [a.track_id for a in message.actors] == ["2"]


def test_a_road_user_with_a_location_not_finite_is_no_candidate() -> None:
    """#4586: ``unseen_actor_ids`` leaves it out, as :meth:`build` does --
    neither seen nor unseen -- rather than raising or judging a NaN
    position; the others are judged as usual."""
    sensor = ActorSensorConfig(position_x=2.0, horizontal_fov_deg=180.0)
    actors = [
        _vehicle(2, x=10.0),
        _walker(3, x=25.0),  # behind the car
        _vehicle(4, x=-20.0),  # behind the ego
        _vehicle(6, x=math.nan, y=-3.0),
        _vehicle(7, x=5.0, y=3.0, z=math.nan),
        _walker(8, x=math.inf),
        _vehicle(9, x=-15.0, y=-math.inf),
    ]
    overrides: dict[str, Any] = {"actor_sensors": (sensor,), "actor_occlusion": True}
    assert _unseen(actors, **overrides) == {3, 4}
    assert _unseen(actors, reach_m=None, **overrides) == {3, 4}
    message = _build(_world(actors=actors), _ego(), **overrides)
    assert [a.track_id for a in message.actors] == ["2"]


def test_without_sensors_no_road_user_is_unseen() -> None:
    assert _unseen([_vehicle(2, x=10.0), _vehicle(3, x=-20.0)]) == frozenset()


def _scene_boxes(
    unseen_from: int, unseen: frozenset[int], fault_from: Optional[int] = None
):
    """A run with a second car (id 2) that the sensors stop seeing on tick
    *unseen_from*: the live scene's boxes, and the offline converter's."""
    world, live, grid = _with_a_car(history_rows=3)
    for tick in range(11):  # rows on the 0.1 s grid: 106, 108, 110
        if tick == fault_from:
            fault = PerceptionFault(category=PerceivedCategory.PEDESTRIAN)
            set_perception_fault(2, fault)
        world.frame = 100 + tick
        world.snapshot = [
            _ActorSnapshot(1, 0.5 * tick, 10.0),
            _ActorSnapshot(2, 20.0 + 0.25 * tick, 5.0),
        ]
        live.record(world, 0.05 * tick, unseen=unseen if tick >= unseen_from else ())
    scene = live.scene("run")
    assert scene is not None
    frames = live.frames()
    return scene, log_to_scene(grid, frames, len(frames) - 1, "run", None)


def test_a_scene_leaves_a_road_user_the_sensors_miss_out_of_its_rows() -> None:
    scene, _ = _scene_boxes(unseen_from=7, unseen=frozenset({2}))
    # Rows 106 (before the sensors lost it), 108 and 110: only the first has it.
    assert list(_numeric(scene.frame_indices)) == [106, 108, 110]
    assert list(_numeric(scene.annotations.box_offsets)) == [0, 1, 1, 1]
    assert list(_numeric(scene.annotations.available)) == [True, True, True]
    # The ego is never left out, even were its id among the unseen.
    scene, _ = _scene_boxes(unseen_from=0, unseen=frozenset({1}))
    assert list(_numeric(scene.annotations.box_offsets)) == [0, 1, 2, 3]
    assert len(_numeric(scene.ego.poses_3d)) == 3


def test_the_recorded_log_keeps_the_road_users_the_sensors_miss() -> None:
    """The trajectory log -- what the T4 dataset and the offline T4Scene are
    made of -- is ground truth: the sensors filter only what the policy is
    told."""
    _, converted = _scene_boxes(unseen_from=0, unseen=frozenset({2}))
    boxes = converted.annotations.values.boxes
    assert [v.value for v in boxes.track_ids.values] == ["2", "2", "2"]


def test_a_fault_and_the_sensors_each_take_their_rows() -> None:
    try:
        scene, _ = _scene_boxes(unseen_from=9, unseen=frozenset({2}), fault_from=7)
    finally:
        reset_perception_faults()
    annotations = scene.annotations
    # 106 as it is, 108 with the fault, 110 missed by the sensors.
    assert list(_numeric(annotations.box_offsets)) == [0, 1, 2, 2]
    assert list(_numeric(annotations.values.boxes.labels)) == [1, 7]


# ---------------------------------------------------------------------------
# The static background: a content pack's point cloud map
# ---------------------------------------------------------------------------


class _Wall:
    """A background with a wall across x = *x* from y = *y_from* up, up to
    *top* m high, in its own frame; records the sight lines it was asked."""

    def __init__(self, x: float, top: float = 3.0, y_from: float = -math.inf) -> None:
        self.x = x
        self.top = top
        self.y_from = y_from
        self.eyes: list[tuple[float, float, float]] = []

    def ground_at(self, x: float, y: float) -> Optional[float]:
        return 0.0

    def __len__(self) -> int:
        return 1

    def visible(
        self,
        eye: tuple[float, float, float],
        targets: Sequence[tuple[float, float, float]],
    ) -> list[bool]:
        self.eyes.append(eye)
        flags = []
        for target in targets:
            if (eye[0] - self.x) * (target[0] - self.x) >= 0.0:
                flags.append(True)
                continue
            t = (self.x - eye[0]) / (target[0] - eye[0])
            y = eye[1] + t * (target[1] - eye[1])
            z = eye[2] + t * (target[2] - eye[2])
            flags.append(not (y >= self.y_from and z <= self.top))
        return flags


def test_the_background_hides_what_is_behind_it() -> None:
    background = StaticBackground(_Wall(15.0))
    cars = [_car(10.0), _car(25.0)]
    seen = visible_actors([_front()], cars, occlusion=True, background=background)
    assert seen == [True, False]


def test_the_background_needs_occlusion() -> None:
    background = StaticBackground(_Wall(15.0))
    cars = [_car(10.0), _car(25.0)]
    assert visible_actors([_front()], cars, occlusion=False, background=background) == [
        True,
        True,
    ]


def test_a_car_half_behind_the_background_is_still_seen() -> None:
    # The wall covers y >= 0 only: the car's right half is in sight.
    background = StaticBackground(_Wall(15.0, y_from=0.0))
    seen = visible_actors(
        [_front()], [_car(25.0)], occlusion=True, background=background
    )
    assert seen == [True]


def test_the_sensor_looks_over_a_low_wall_from_its_height() -> None:
    wall = _Wall(15.0, top=1.0)
    car = ActorFootprint(x=25.0, y=0.0, yaw=0.0, length=4.8, width=2.0, z=0.8)
    background = StaticBackground(wall)
    high = ActorSensorConfig(position_z=1.6).view(Pose.identity())
    low = ActorSensorConfig(position_z=0.5).view(Pose.identity())
    assert visible_actors([high], [car], occlusion=True, background=background) == [
        True
    ]
    assert wall.eyes[-1] == pytest.approx((0.0, 0.0, 1.6))
    assert visible_actors([low], [car], occlusion=True, background=background) == [
        False
    ]


def test_the_background_is_placed_by_its_offset() -> None:
    # The wall is at x = 1015 in the map frame: x = 15 in the local one.
    background = StaticBackground(_Wall(1015.0), offset=(1000.0, 0.0, 0.0))
    seen = visible_actors(
        [_front()], [_car(10.0), _car(25.0)], occlusion=True, background=background
    )
    assert seen == [True, False]


def test_a_sight_line_a_road_user_cuts_is_not_asked_of_the_background() -> None:
    wall = _Wall(100.0)
    sensor = ActorSensorConfig(position_x=2.0).view(Pose.identity())
    visible_actors(
        [sensor],
        [_car(10.0), _car(25.0)],
        occlusion=True,
        background=StaticBackground(wall),
    )
    # The car at 25 is wholly behind the one at 10: one call, the near car's.
    assert len(wall.eyes) == 1


def test_mini_carlas_static_background_hides_a_road_user() -> None:
    occlusion = pytest.importorskip("mini_carla.occlusion")
    # Flat ground, and a 3 m wall 4 m long across x = 15.
    ground = [(x, y, 0.0) for x in range(-10, 40, 2) for y in range(-10, 11, 2)]
    wall = [(15.0, -2.0 + 0.25 * j, 0.25 * k) for j in range(17) for k in range(13)]
    background = StaticBackground(occlusion.Occlusion.from_points(ground + wall))
    car = ActorFootprint(x=25.0, y=0.0, yaw=0.0, length=4.8, width=2.0, z=0.8)
    aside = ActorFootprint(x=25.0, y=8.0, yaw=0.0, length=4.8, width=2.0, z=0.8)
    seen = visible_actors(
        [_front(fov=120.0)], [car, aside], occlusion=True, background=background
    )
    assert seen == [False, True]


def test_the_payload_leaves_out_what_the_background_hides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        renderer, "static_background", lambda: StaticBackground(_Wall(15.0))
    )
    sensor = ActorSensorConfig(position_x=2.0, horizontal_fov_deg=180.0)
    actors = [_vehicle(2, x=10.0), _walker(3, x=25.0, y=6.0)]
    overrides: dict[str, Any] = {"actor_sensors": (sensor,), "actor_occlusion": True}
    message = _build(_world(actors=actors), _ego(), **overrides)
    assert [a.track_id for a in message.actors] == ["2"]
    assert _unseen(actors, **overrides) == {3}


def test_without_occlusion_the_background_is_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse() -> None:
        raise AssertionError("read without driver.actor_occlusion")

    monkeypatch.setattr(renderer, "static_background", refuse)
    sensor = ActorSensorConfig(position_x=2.0, horizontal_fov_deg=180.0)
    actors = [_vehicle(2, x=10.0), _walker(3, x=25.0, y=6.0)]
    message = _build(_world(actors=actors), _ego(), actor_sensors=(sensor,))
    assert sorted(a.track_id for a in message.actors) == ["2", "3"]


def test_a_map_not_loaded_has_no_background(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MapManager, "_instance", None)
    assert renderer.static_background() is None


# ---------------------------------------------------------------------------
# The Hydra schema
# ---------------------------------------------------------------------------


def test_the_hydra_schema_takes_every_field_of_a_sensor() -> None:
    # `driver.actor_sensors.0.position_z=2.0` was refused by struct mode: the
    # schema had no position_z, though the static background reads it.
    import dataclasses

    from omegaconf import OmegaConf

    from autoware_carla_scenario.scenario_config import (
        DriverActorSensorSpec,
        DriverConfig,
    )

    def defaults(cls: Any) -> dict[str, Any]:
        return {f.name: f.default for f in dataclasses.fields(cls)}

    assert defaults(DriverActorSensorSpec) == defaults(ActorSensorConfig)
    merged = OmegaConf.merge(
        OmegaConf.structured(DriverConfig),
        {"actor_sensors": [{"logical_id": "roof", "position_z": 2.0}]},
    )
    assert merged.actor_sensors[0].position_z == 2.0
