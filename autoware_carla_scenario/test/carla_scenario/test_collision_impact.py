"""The collision condition's record of the collision it latches: Euro
NCAP's impact measurements (:mod:`autoware_carla_scenario.impact`) in its
details, and the relative-speed floor below which it ignores an impact.

The sensor is faked by calling the listener directly, as
``test_collision_target.py`` does; the actors are ``test_metrics``' fakes.
The ego is a car 4.6 m by 2 m at the origin heading +x (its right is +y).
"""

from __future__ import annotations

import math
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import CollisionCondition

from .test_metrics import _Actor, _v


def _event(
    ego: Optional[_Actor], other: Optional[_Actor], impulse: float = 100.0
) -> MagicMock:
    event = MagicMock()
    event.actor = ego
    event.other_actor = other
    event.normal_impulse = carla.Vector3D(impulse, 0.0, 0.0)
    return event


def _verdict(condition: CollisionCondition) -> Any:
    world = MagicMock()
    world.get_actors.return_value.filter.return_value = []
    return condition.check(world, 2.5)


def _ego(speed: float) -> _Actor:
    ego = _Actor(1, "vehicle.ego", (0.0, 0.0), role="ego")
    ego.velocity = _v(speed, 0.0)
    return ego


def _target(at: tuple[float, float], speed: float = 0.0) -> _Actor:
    other = _Actor(2, "vehicle.npc", at, role="target")
    other.velocity = _v(speed, 0.0)
    return other


class TestCollisionRecord:
    def test_the_latched_collision_is_measured(self) -> None:
        condition = CollisionCondition(label="any")
        condition._on_collision(_event(_ego(50 / 3.6), _target((4.5, 1.0), 20 / 3.6)))
        assert _verdict(condition) is not None
        details = condition.get_details()
        assert details["ego_speed_kmh"] == pytest.approx(50.0)
        assert details["ego_speed_mps"] == pytest.approx(50 / 3.6)
        assert details["other_speed_kmh"] == pytest.approx(20.0)
        assert details["relative_speed_kmh"] == pytest.approx(30.0)
        assert details["impact_face"] == "front"
        assert details["impact_location_pct"] == pytest.approx(25.0)
        assert details["impact_lateral_pct"] == pytest.approx(25.0)
        assert details["impact_longitudinal_pct"] == pytest.approx(100.0)
        assert details["collision_elapsed_seconds"] == 2.5

    def test_nothing_is_recorded_before_a_collision(self) -> None:
        details = CollisionCondition(label="any").get_details()
        assert "ego_speed_kmh" not in details
        assert "impact_face" not in details

    def test_map_geometry_has_speeds_and_no_location(self) -> None:
        condition = CollisionCondition(label="any")
        condition._on_collision(_event(_ego(10.0), None))
        _verdict(condition)
        details = condition.get_details()
        assert details["ego_speed_kmh"] == pytest.approx(36.0)
        assert details["relative_speed_kmh"] == pytest.approx(36.0)
        assert details["other_speed_kmh"] == 0.0
        assert details["impact_face"] is None
        assert details["impact_location_pct"] is None

    def test_an_event_that_cannot_be_measured_still_latches(self) -> None:
        # No ego on the event: nothing to measure.
        condition = CollisionCondition(label="any")
        condition._on_collision(_event(None, _target((4.5, 0.0))))
        assert _verdict(condition) is not None
        assert "ego_speed_kmh" not in condition.get_details()

    def test_a_slow_impact_is_ignored_and_does_not_consume_the_latch(self) -> None:
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        assert condition.get_details()["min_relative_speed_kmh"] == 10.0
        # A 5 km/h nudge into a car going its way.
        condition._on_collision(_event(_ego(25 / 3.6), _target((4.5, 0.0), 20 / 3.6)))
        assert _verdict(condition) is None
        # Then a 30 km/h impact.
        condition._on_collision(_event(_ego(50 / 3.6), _target((4.5, 0.0), 20 / 3.6)))
        assert _verdict(condition) is not None
        assert condition.get_details()["relative_speed_kmh"] == pytest.approx(30.0)

    def test_an_unmeasured_impact_counts_against_a_speed_floor(self) -> None:
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        condition._on_collision(_event(None, _target((4.5, 0.0))))
        assert _verdict(condition) is not None

    def test_the_speed_floor_is_checked(self) -> None:
        for bad in (-1.0, math.inf, math.nan):
            with pytest.raises(ValueError, match="min_relative_speed_kmh"):
                CollisionCondition(min_relative_speed_kmh=bad, label="x")
        assert (
            "min_relative_speed_kmh" not in CollisionCondition(label="x").get_details()
        )

    def test_reset_forgets_the_record(self) -> None:
        condition = CollisionCondition(label="any")
        condition._on_collision(_event(_ego(10.0), _target((4.5, 0.0))))
        _verdict(condition)
        condition.reset()
        assert "ego_speed_kmh" not in condition.get_details()
