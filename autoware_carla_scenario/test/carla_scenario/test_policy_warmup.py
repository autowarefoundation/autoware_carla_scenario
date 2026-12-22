"""Unit tests for the policy warm-up's run-ups."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario.entity._policy_warmup import (
    PolicyWarmup,
    _CarriedVehicle,
    _CarriedWalker,
    _LanePath,
)
from autoware_carla_scenario.utils.powertrain import _WHEEL_FRICTION_CHANGES


def _walker(yaw: float) -> MagicMock:
    actor = MagicMock()
    actor.get_transform.return_value = carla.Transform(
        carla.Location(x=10.0, y=20.0, z=1.0), carla.Rotation(yaw=yaw)
    )
    return actor


@pytest.mark.parametrize("yaw", [0.0, 30.0, 90.0, -135.0])
def test_a_walker_is_moved_back_along_its_heading(yaw: float) -> None:
    """At tick t it stands (ticks - t) steps of its velocity behind its pose."""
    actor = _walker(yaw)
    walker = _CarriedWalker(actor, 1.5, ticks=10, step_s=0.05)
    heading = math.radians(yaw)
    for tick in (0, 4, 10):
        walker.place(tick)
        placed = actor.set_transform.call_args.args[0]
        back_s = (10 - tick) * 0.05
        assert placed.location.x == pytest.approx(
            10.0 - 1.5 * math.cos(heading) * back_s
        )
        assert placed.location.y == pytest.approx(
            20.0 - 1.5 * math.sin(heading) * back_s
        )
        assert placed.location.z == pytest.approx(1.0)
        assert placed.rotation.yaw == pytest.approx(yaw)


_STEP_S = 0.05
_TICKS = 20
_SPEED = 10.0  # a 10 m run-up over the 20 ticks


class _Waypoint:
    """A waypoint on a straight lane along +x that starts at ``-lane_back_m``."""

    def __init__(self, x: float, lane_back_m: float) -> None:
        self.x = x
        self.lane_back_m = lane_back_m
        self.transform = carla.Transform(carla.Location(x=x), carla.Rotation())

    def previous(self, distance: float) -> list:
        x = self.x - distance
        return [_Waypoint(x, self.lane_back_m)] if x >= -self.lane_back_m - 1e-9 else []


class _Map:
    def __init__(self, lane_back_m: float) -> None:
        self.lane_back_m = lane_back_m

    def get_waypoint(self, location: carla.Location, project_to_road: bool = True):
        return _Waypoint(location.x, self.lane_back_m)


def _vehicle(lane_back_m: float, speed: float = _SPEED) -> _CarriedVehicle:
    """The ego, carried at ``speed`` along a lane ``lane_back_m`` long behind it."""
    actor = MagicMock()
    start = carla.Transform(carla.Location(), carla.Rotation())
    actor.get_transform.return_value = start
    actor.get_velocity.return_value = carla.Vector3D()
    actor.get_angular_velocity.return_value = carla.Vector3D()
    actor.get_control.return_value.gear = 1
    vehicle = _CarriedVehicle.__new__(_CarriedVehicle)
    vehicle.actor = actor
    vehicle.speed = speed
    vehicle._ticks = _TICKS
    vehicle._step_s = _STEP_S
    vehicle.start = start
    vehicle.path = _LanePath(
        _Map(lane_back_m), start, speed * _TICKS * _STEP_S, "vehicle.test"
    )
    vehicle._powertrain = MagicMock()
    vehicle._powertrain.pedals.return_value = (0.3, 0.0)
    # Read after the last wheel friction change: kept, not read again off the
    # actor (utils.powertrain.follow_wheel_grip).
    vehicle._powertrain.wheel_friction_changes = _WHEEL_FRICTION_CHANGES[0]
    return vehicle


def _warmup(vehicle: _CarriedVehicle) -> PolicyWarmup:
    warmup = PolicyWarmup.__new__(PolicyWarmup)
    warmup._ticks = _TICKS
    warmup._tick = 0
    warmup._step_s = _STEP_S
    warmup._ego = vehicle
    warmup._vehicles = [vehicle]
    warmup._walkers = []
    warmup._frozen = []
    return warmup


@pytest.mark.parametrize("lane_back_m", [5.0, 50.0])
def test_the_ego_is_released_at_its_initial_speed(lane_back_m: float) -> None:
    """Arrival commands the initial speed."""
    vehicle = _vehicle(lane_back_m)
    warmup = _warmup(vehicle)
    warmup._tick = _TICKS - 1
    warmup.advance()
    assert warmup.done
    commanded = vehicle.actor.set_target_velocity.call_args.args[0]
    assert (commanded.x, commanded.y) == pytest.approx((_SPEED, 0.0))
