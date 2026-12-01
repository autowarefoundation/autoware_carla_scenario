"""The collision condition's record of the collision it latches: Euro
NCAP's impact measurements (:mod:`autoware_carla_scenario.impact`) in its
details, and the relative-speed floor below which it ignores an impact.

The sensor is faked by calling the listener directly, as
``test_collision_target.py`` does; the actors are ``test_metrics``' fakes.
Without ticks kept before the event the actors are measured as they are; a
hand-ticked world (:class:`_TickWorld`) reproduces a CARLA run, where the
tick the collision is reported in is after the physics applied it.
The ego is a car 4.6 m by 2 m at the origin heading +x (its right is +y).
"""

from __future__ import annotations

import math
from types import SimpleNamespace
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


# ---------------------------------------------------------------------------
# Measured from the tick before the contact, not the tick it is reported in
# ---------------------------------------------------------------------------

#: A Euro NCAP target car's half length and half width (4.4 m by 1.8 m).
_GVT = (2.2, 0.9)


class _TickWorld:
    """A world ticked by hand: its frame, its simulated time and its actors,
    which the tests move between ticks."""

    def __init__(self, *actors: _Actor) -> None:
        self.actors = list(actors)
        self.frame = 0
        self.time_s = 0.0

    def get_snapshot(self) -> Any:
        return SimpleNamespace(
            frame=self.frame, timestamp=SimpleNamespace(elapsed_seconds=self.time_s)
        )

    def get_actors(self) -> "_Actors":
        return _Actors(self.actors)


class _Actors(list):  # type: ignore[type-arg]
    """``world.get_actors()``: the sensor finds no ego to attach to by
    ``filter()`` (the tests hand the condition its ego)."""

    def filter(self, pattern: str) -> list[_Actor]:
        return []


def _hit_event(ego: _Actor, other: Optional[_Actor], world: _TickWorld) -> Any:
    return SimpleNamespace(
        actor=ego,
        other_actor=other,
        normal_impulse=carla.Vector3D(1000.0, 0.0, 0.0),
        frame=world.frame,
        timestamp=world.time_s,
    )


class _Ccrs:
    """CCRs at 19.8 km/h into a target car standing at Euro NCAP's impact
    location *cell*, ticked at 20 Hz: the ego's bumper 5 cm short of it on
    tick 3, the boxes meeting on tick 4, where CARLA has already applied the
    impact (the ego down to 7.5 km/h, the target pushed on at 9 km/h, as a
    CARLA run recorded)."""

    DT = 0.05
    SPEED = 19.8 / 3.6

    def __init__(self, condition: CollisionCondition, cell: float = 50.0) -> None:
        self.condition = condition
        self.ego = _ego(self.SPEED)
        y = 1.0 - cell / 100.0 * 2.0
        self.rear = 2.3 + 3 * self.SPEED * self.DT + 0.05
        self.target = _Actor(
            2, "vehicle.npc", (self.rear + _GVT[0], y), extent=_GVT, role="target"
        )
        self.world = _TickWorld(self.ego, self.target)
        # The sensor is on this ego (_try_attach_sensor).
        condition._ego = self.ego

    def tick(self) -> None:
        """The next tick: the ego on at its speed, or, on tick 4, the impact
        applied."""
        world = self.world
        world.frame += 1
        world.time_s += self.DT
        if world.frame < 4:
            self.ego._at = _v(world.frame * self.SPEED * self.DT, 0.0)
            return
        self.ego._at = _v(3 * self.SPEED * self.DT + 0.12, 0.0)
        self.ego.velocity = _v(7.5 / 3.6, 0.0)
        self.target._at = _v(self.target._at.x + 0.02, self.target._at.y)
        self.target.velocity = _v(9.0 / 3.6, 0.0)

    def check(self) -> Any:
        return self.condition.check(self.world, self.world.time_s)  # type: ignore[arg-type]

    def run_to_contact(self, late: bool = False) -> Any:
        """Tick to the contact and report it -- on its tick, or *late*, after
        the condition read that tick -- and the verdict."""
        assert self.check() is None
        for _ in range(4):
            self.tick()
            if self.world.frame < 4:
                assert self.check() is None
        event = _hit_event(self.ego, self.target, self.world)
        if late:
            assert self.check() is None
            self.condition._on_collision(event)
            self.tick_after()
            return self.check()
        self.condition._on_collision(event)
        return self.check()

    def tick_after(self) -> None:
        self.world.frame += 1
        self.world.time_s += self.DT


class TestMeasuredBeforeTheImpact:
    def test_the_speeds_are_the_tick_s_before_the_contact(self) -> None:
        # Read on the contact tick they were 7.5 km/h and -1.6 km/h relative.
        condition = CollisionCondition(target="target", label="hit")
        assert _Ccrs(condition).run_to_contact() is not None
        details = condition.get_details()
        assert details["ego_speed_kmh"] == pytest.approx(19.8)
        assert details["other_speed_kmh"] == pytest.approx(0.0)
        assert details["relative_speed_kmh"] == pytest.approx(19.8)
        assert details["impact_face"] == "front"
        assert details["impact_location_pct"] == pytest.approx(50.0)

    def test_an_event_reported_a_tick_late_still_reads_the_tick_before(self) -> None:
        condition = CollisionCondition(target="target", label="hit")
        assert _Ccrs(condition).run_to_contact(late=True) is not None
        assert condition.get_details()["ego_speed_kmh"] == pytest.approx(19.8)

    def test_a_speed_floor_is_judged_on_the_speed_before_the_impact(self) -> None:
        # The contact tick's relative speed (-1.6 km/h) is under the floor.
        condition = CollisionCondition(
            target="target", min_relative_speed_kmh=10.0, label="fast"
        )
        assert _Ccrs(condition).run_to_contact() is not None
        assert condition.get_details()["relative_speed_kmh"] == pytest.approx(19.8)

    @pytest.mark.parametrize(
        ("cell", "overlap"), [(-25.0, 10.0), (0.0, 22.5), (75.0, 65.0)]
    )
    def test_the_location_is_the_overlap_at_first_touch(
        self, cell: float, overlap: float
    ) -> None:
        condition = CollisionCondition(target="target", label="hit")
        assert _Ccrs(condition, cell).run_to_contact() is not None
        assert condition.get_details()["impact_location_pct"] == pytest.approx(overlap)

    def test_map_geometry_reads_the_ego_s_speed_before_the_contact(self) -> None:
        condition = CollisionCondition(label="any")
        run = _Ccrs(condition)
        assert run.check() is None
        for _ in range(4):
            run.tick()
            if run.world.frame < 4:
                assert run.check() is None
        condition._on_collision(_hit_event(run.ego, None, run.world))
        assert run.check() is not None
        details = condition.get_details()
        assert details["ego_speed_kmh"] == pytest.approx(19.8)
        assert details["impact_face"] is None

    def test_only_what_the_condition_is_about_is_kept(self) -> None:
        condition = CollisionCondition(target="target", label="hit")
        run = _Ccrs(condition)
        bystander = _Actor(3, "vehicle.npc", (0.0, 4.0), role="other")
        far = _Actor(4, "vehicle.npc", (100.0, 0.0), role="target2")
        run.world.actors += [bystander, far]
        run.check()
        assert set(condition._history[-1].others) == {2}

    def test_reset_forgets_the_ticks_kept(self) -> None:
        condition = CollisionCondition(target="target", label="hit")
        run = _Ccrs(condition)
        run.check()
        assert condition._history
        condition.reset()
        assert condition._history == [] and condition._ego is None
