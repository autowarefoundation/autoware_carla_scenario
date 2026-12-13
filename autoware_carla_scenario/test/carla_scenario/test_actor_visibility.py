"""Which road users the ego's sensors see (``driver.actor_sensors``).

The geometry is tested on its own, then through the ground-truth payload a
policy reads: with sensors set, an actor within ``actor_horizon_m`` is reported
only when one of them sees it.
"""

from __future__ import annotations

import math

import pytest

from autoware_carla_scenario.driver.actor_visibility import (
    ActorFootprint,
    ActorSensorConfig,
    SensorView,
    visible_actors,
)
from autoware_carla_scenario.driver.base import DriverClientConfig
from autoware_carla_scenario.driver.geometry import Pose

from .test_driver_renderer import _build, _ego, _vehicle, _walker, _world


def _car(x: float, y: float = 0.0, yaw: float = 0.0) -> ActorFootprint:
    return ActorFootprint(x=x, y=y, yaw=yaw, length=4.8, width=2.0)


def _front(fov: float = 90.0, range_m: float = 100.0) -> SensorView:
    return ActorSensorConfig(horizontal_fov_deg=fov, range_m=range_m).view(
        Pose.identity()
    )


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
