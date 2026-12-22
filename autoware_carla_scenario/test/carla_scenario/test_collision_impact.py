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
from autoware_carla_scenario.impact import measure_impact
from autoware_carla_scenario.utils.polygon import oriented_box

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
    which the tests move between ticks.  Its snapshot iterates its actors'
    snapshots, as CARLA's ``WorldSnapshot`` does, unless *iterable* is off;
    ``listings`` counts the calls to ``get_actors()``."""

    def __init__(self, *actors: _Actor, iterable: bool = True) -> None:
        self.actors = list(actors)
        self.frame = 0
        self.time_s = 0.0
        self.iterable = iterable
        self.listings = 0

    def get_snapshot(self) -> Any:
        timestamp = SimpleNamespace(elapsed_seconds=self.time_s)
        if not self.iterable:
            return SimpleNamespace(frame=self.frame, timestamp=timestamp)
        return _Snapshot(self.frame, timestamp, self.actors)

    def get_actors(self) -> "_Actors":
        self.listings += 1
        return _Actors(self.actors)


class _Snapshot(list):  # type: ignore[type-arg]
    """``world.get_snapshot()``: its frame, its timestamp, and the actors'
    snapshots (their ids) it iterates."""

    def __init__(self, frame: int, timestamp: Any, actors: list[_Actor]) -> None:
        super().__init__(SimpleNamespace(id=a.id) for a in actors)
        self.frame = frame
        self.timestamp = timestamp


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

    @pytest.mark.parametrize("late_ticks", [2, 4])
    def test_an_event_reported_ticks_after_the_boxes_met_reads_the_tick_before(
        self, late_ticks: int
    ) -> None:
        # Euro NCAP CCCscp farside: the sensor reports the contact 2-4 ticks
        # after the boxes meet, the ego already slowed by the impact; the
        # tick before the boxes overlap is the one measured.
        condition = CollisionCondition(target="target", label="hit")
        run = _Ccrs(condition)
        assert run.check() is None
        for _ in range(4):
            run.tick()
            assert run.check() is None
        for _ in range(late_ticks):
            run.tick_after()
            run.ego.velocity = _v(5.0 / 3.6, 0.0)
            run.ego._at = _v(run.ego._at.x + 0.05, 0.0)
            assert run.check() is None
        condition._on_collision(_hit_event(run.ego, run.target, run.world))
        assert run.check() is not None
        details = condition.get_details()
        assert details["ego_speed_kmh"] == pytest.approx(19.8)
        assert details["impact_location_pct"] == pytest.approx(50.0)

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


class TestAnActorSpawnedDuringTheRun:
    """An actor spawned after the neighbours were listed is listed again on
    the first tick it is in, so its collision is measured from the tick
    before the contact (#3994); the 1 s re-listing is kept for a snapshot
    whose actors cannot be read."""

    @staticmethod
    def _spawned_at(condition: CollisionCondition, frame: int) -> Any:
        """The CCRs run with the target spawned into the world at *frame*,
        after the condition's first listing at t=0; the verdict."""
        run = _Ccrs(condition)
        run.world.actors = [run.ego]
        assert run.check() is None
        for _ in range(4):
            run.tick()
            if run.world.frame == frame:
                run.world.actors.append(run.target)
            if run.world.frame < 4:
                assert run.check() is None
        condition._on_collision(_hit_event(run.ego, run.target, run.world))
        return run.check()

    @pytest.mark.parametrize("frame", [1, 3])
    def test_a_target_spawned_before_the_tick_before_is_measured_before_the_impact(
        self, frame: int
    ) -> None:
        # Spawned 0.15 s (frame 1) or 0.05 s (frame 3) before the contact on
        # tick 4: on master it was in no tick kept, measured after the impact
        # (-1.5 km/h relative) and ignored by the floor.
        condition = CollisionCondition(
            target="target", min_relative_speed_kmh=10.0, label="fast"
        )
        assert self._spawned_at(condition, frame) is not None
        details = condition.get_details()
        assert details["ego_speed_kmh"] == pytest.approx(19.8)
        assert details["relative_speed_kmh"] == pytest.approx(19.8)
        assert details["impact_face"] == "front"
        assert details["impact_location_pct"] == pytest.approx(50.0)

    def test_a_target_spawned_the_tick_before_is_measured_as_it_is(self) -> None:
        # In the world first on the contact tick: no tick kept has it, so it
        # is measured from the actors as they are, after the impact.
        condition = CollisionCondition(target="target", label="hit")
        assert self._spawned_at(condition, 4) is not None
        assert condition.get_details()["ego_speed_kmh"] == pytest.approx(7.5)
        floored = CollisionCondition(
            target="target", min_relative_speed_kmh=10.0, label="fast"
        )
        assert self._spawned_at(floored, 4) is None

    def test_the_actors_are_not_listed_each_tick_while_none_spawns(self) -> None:
        condition = CollisionCondition(target="target", label="hit")
        run = _Ccrs(condition)
        # Attached: the ego search's own get_actors() is not counted.
        condition._sensor = MagicMock()
        bystander = _Actor(3, "vehicle.npc", (0.0, 4.0), role="other")
        run.world.actors.append(bystander)
        world = run.world
        assert run.check() is None
        assert world.listings == 1
        for _ in range(5):
            run.tick_after()
            assert run.check() is None
        assert world.listings == 1
        # An actor destroyed lists nothing again.
        world.actors.remove(bystander)
        run.tick_after()
        run.check()
        assert world.listings == 1
        # One spawned does, once.
        world.actors.append(_Actor(5, "vehicle.npc", (0.0, -4.0), role="other"))
        for _ in range(5):
            run.tick_after()
            run.check()
        assert world.listings == 2
        # The 1 s interval still lists them (t = 0.55 s to 1.6 s).
        for _ in range(21):
            run.tick_after()
            run.check()
        assert world.listings == 3

    def test_without_the_snapshot_s_actors_the_interval_lists_them(self) -> None:
        condition = CollisionCondition(target="target", label="hit")
        run = _Ccrs(condition)
        condition._sensor = MagicMock()
        world = run.world
        world.iterable = False
        world.actors = [run.ego]
        assert run.check() is None
        world.actors.append(run.target)
        for _ in range(15):
            run.tick_after()
            run.check()
        assert world.listings == 1
        assert 2 not in condition._history[-1].others
        for _ in range(10):
            run.tick_after()
            run.check()
        assert world.listings == 2
        assert 2 in condition._history[-1].others


class TestSweptNoFurtherThanTheEvent:
    def _hit(self, other: _Actor, to: tuple[float, float], ego: _Actor) -> Any:
        """The tick with *other* where it is, then the next, *other* moved
        *to*, the contact reported on it; the verdict."""
        condition = CollisionCondition(target="target", label="hit")
        world = _TickWorld(ego, other)
        condition._ego = ego
        assert condition.check(world, world.time_s) is None  # type: ignore[arg-type]
        world.frame += 1
        world.time_s += 0.05
        other._at = _v(*to)
        condition._on_collision(_hit_event(ego, other, world))
        assert condition.check(world, world.time_s) is not None  # type: ignore[arg-type]
        return condition.get_details()

    def test_a_road_user_that_swerved_in_is_not_swept_seconds_on(self) -> None:
        # The ego standing; a car behind it on its left, 0.3 m apart across
        # and drifting in at 0.1 m/s as it passes at 2 m/s, swerves into its
        # rear left quarter by the next tick.  Its old straight line meets
        # the ego only 3 s on, at the front (#3436): the tick before is
        # measured as it is instead, the car beside the ego's left side.
        other = _Actor(2, "vehicle.npc", (-3.0, -2.3), role="target")
        other.velocity = _v(2.0, 0.1)
        details = self._hit(other, (-2.9, -1.95), _ego(0.0))
        kept = measure_impact(
            oriented_box(0.0, 0.0, 0.0, 2.3, 1.0),
            0.0,
            (0.0, 0.0),
            oriented_box(-3.0, -2.3, 0.0, 2.3, 1.0),
            (2.0, 0.1),
        )
        assert details["impact_face"] == "left" == kept.face
        assert details["impact_location_pct"] == pytest.approx(kept.location_pct)
        assert details["relative_speed_kmh"] == pytest.approx(-7.2)

    def test_a_contact_within_the_tick_is_still_swept_to(self) -> None:
        # 36 km/h into a standing car at half overlap, 0.3 m short of it on
        # the tick before: first touch 0.03 s on, at 25 %.
        other = _target((2.3 + 0.3 + 2.3, 1.0))
        details = self._hit(other, (2.3 + 0.3 + 2.3 + 0.05, 1.6), _ego(10.0))
        assert details["impact_face"] == "front"
        assert details["ego_speed_kmh"] == pytest.approx(36.0)
        assert details["impact_location_pct"] == pytest.approx(25.0)


# ---------------------------------------------------------------------------
# A road user CARLA moves by placing it reports 0: its motion says otherwise
# ---------------------------------------------------------------------------


class _Closing:
    """The ego at *ego_kmh* along +x closing on a road user ahead going its
    way at *other_kmh*, centred *y* to the ego's right, ticked at 20 Hz: the
    ego's bumper 5 cm short of it on tick 3, the boxes meeting on tick 4,
    where CARLA has applied the impact (the ego slowed, the road user thrown
    on).  The road user reports *reported_kmh* along +x on every tick before
    the impact: 0 for one CARLA moves by placing it (a walker on its
    controller, an actor ``set_transform`` puts on its trajectory)."""

    DT = 0.05

    def __init__(
        self,
        condition: CollisionCondition,
        other: _Actor,
        ego_kmh: float,
        other_kmh: float,
        reported_kmh: float,
    ) -> None:
        self.condition = condition
        self.v = ego_kmh / 3.6
        self.u = other_kmh / 3.6
        self.reported = reported_kmh / 3.6
        self.ego = _ego(self.v)
        self.other = other
        half = float(other.bounding_box.extent.x)
        self.x0 = 2.3 + half + 3 * (self.v - self.u) * self.DT + 0.05
        self.y = float(other._at.y)
        other._at = _v(self.x0, self.y)
        other.velocity = _v(self.reported, 0.0)
        self.world = _TickWorld(self.ego, other)
        condition._ego = self.ego

    def run(self) -> Any:
        """Tick to the contact, report it on its tick, and the verdict."""
        world = self.world
        assert self.condition.check(world, world.time_s) is None  # type: ignore[arg-type]
        for k in range(1, 5):
            world.frame += 1
            world.time_s += self.DT
            self.ego._at = _v(k * self.v * self.DT, 0.0)
            if k < 4:
                self.other._at = _v(self.x0 + k * self.u * self.DT, self.y)
                assert self.condition.check(world, world.time_s) is None  # type: ignore[arg-type]
                continue
            self.ego.velocity = _v(0.8 * self.v, 0.0)
            self.other._at = _v(self.x0 + 3 * self.u * self.DT + 0.3, self.y)
            self.other.velocity = _v(8.0, 0.0)
        self.condition._on_collision(_hit_event(self.ego, self.other, world))
        return self.condition.check(world, world.time_s)  # type: ignore[arg-type]


class TestSpeedsFromTheMotion:
    def test_a_walker_reporting_0_walks_at_its_motion_s_speed(self) -> None:
        # Euro NCAP CPLA: 70 km/h into a pedestrian walking away at 5 km/h
        # at 25 %, on CARLA's walker controller, which reports 0.
        condition = CollisionCondition(target="target", label="hit")
        walker = _Actor(
            2, "walker.pedestrian.0001", (0.0, 0.5), extent=(0.25, 0.25), role="target"
        )
        assert _Closing(condition, walker, 70.0, 5.0, 0.0).run() is not None
        details = condition.get_details()
        assert details["ego_speed_kmh"] == pytest.approx(70.0)
        assert details["other_speed_kmh"] == pytest.approx(5.0)
        assert details["relative_speed_kmh"] == pytest.approx(65.0)
        assert details["impact_face"] == "front"
        assert details["impact_location_pct"] == pytest.approx(25.0)

    def test_a_teleported_vehicle_drives_at_its_motion_s_speed(self) -> None:
        # A target car put on its trajectory each tick (``position`` mode).
        condition = CollisionCondition(target="target", label="hit")
        car = _Actor(2, "vehicle.npc", (0.0, 0.0), extent=_GVT, role="target")
        assert _Closing(condition, car, 50.0, 20.0, 0.0).run() is not None
        details = condition.get_details()
        assert details["other_speed_kmh"] == pytest.approx(20.0)
        assert details["relative_speed_kmh"] == pytest.approx(30.0)
        assert details["impact_location_pct"] == pytest.approx(50.0)

    @pytest.mark.parametrize("reported_kmh", [20.0, 19.0])
    def test_a_physics_actor_keeps_what_carla_reports(
        self, reported_kmh: float
    ) -> None:
        # Its velocity at the tick, which the poses average over the tick
        # before: braking, it reads a little under them, and is kept.
        condition = CollisionCondition(target="target", label="hit")
        car = _Actor(2, "vehicle.npc", (0.0, 0.0), extent=_GVT, role="target")
        assert _Closing(condition, car, 50.0, 20.0, reported_kmh).run() is not None
        details = condition.get_details()
        assert details["other_speed_kmh"] == pytest.approx(reported_kmh)
        assert details["relative_speed_kmh"] == pytest.approx(50.0 - reported_kmh)

    def test_the_first_tick_kept_has_only_what_carla_reports(self) -> None:
        condition = CollisionCondition(target="target", label="hit")
        car = _Actor(2, "vehicle.npc", (0.0, 0.0), extent=_GVT, role="target")
        run = _Closing(condition, car, 50.0, 20.0, 0.0)
        run.condition.check(run.world, 0.0)  # type: ignore[arg-type]
        assert condition._history[-1].others[2].velocity == (0.0, 0.0)


# ---------------------------------------------------------------------------
# The speed floor judges the whole relative velocity (#3077)
# ---------------------------------------------------------------------------


def _side_target(at: tuple[float, float], vx: float, vy: float) -> _Actor:
    other = _Actor(2, "vehicle.npc", at, extent=_GVT, role="target")
    other.velocity = _v(vx, vy)
    return other


class _SideHit:
    """A car *lateral_kmh* across the ego (``+y`` towards its right, ``-y``
    from its right towards its left) into its right side, centred *x*
    ahead of the ego's centre, the ego going *ego_kmh* along ``+x``; ticked
    at 20 Hz, its side 5 cm short of the ego's on tick 3, the boxes meeting
    on tick 4, where CARLA has applied the impact (both thrown sideways)."""

    DT = 0.05

    def __init__(
        self,
        condition: CollisionCondition,
        lateral_kmh: float,
        ego_kmh: float = 0.0,
        x: float = 0.0,
    ) -> None:
        self.condition = condition
        self.v = ego_kmh / 3.6
        self.u = lateral_kmh / 3.6
        self.ego = _ego(self.v)
        # The car's long side towards the ego: turned 90 degrees, its half
        # length across the ego's x and its half width along its y.
        self.y0 = 1.0 + _GVT[1] + 3 * self.u * self.DT + 0.05
        self.x = x
        self.other = _Actor(
            2, "vehicle.npc", (x, self.y0), yaw=90.0, extent=_GVT, role="target"
        )
        self.other.velocity = _v(0.0, -self.u)
        self.world = _TickWorld(self.ego, self.other)
        condition._ego = self.ego

    def run(self) -> Any:
        world = self.world
        assert self.condition.check(world, world.time_s) is None  # type: ignore[arg-type]
        for k in range(1, 5):
            world.frame += 1
            world.time_s += self.DT
            self.ego._at = _v(k * self.v * self.DT, 0.0)
            if k < 4:
                self.other._at = _v(self.x, self.y0 - k * self.u * self.DT)
                assert self.condition.check(world, world.time_s) is None  # type: ignore[arg-type]
                continue
            self.other._at = _v(self.x, self.y0 - 3 * self.u * self.DT - 0.1)
            self.ego.velocity = _v(self.v, -0.5 * self.u)
            self.other.velocity = _v(0.0, -0.3 * self.u)
        self.condition._on_collision(_hit_event(self.ego, self.other, world))
        return self.condition.check(world, world.time_s)  # type: ignore[arg-type]


class TestSpeedFloorOnTheWholeRelativeVelocity:
    def test_a_stopped_ego_hit_on_its_side_at_50_kmh_latches(self) -> None:
        # Its Vrel_impact (along its own axis) is 0: the impact is at
        # 50 km/h across its side.
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        assert _SideHit(condition, 50.0).run() is not None
        details = condition.get_details()
        assert details["impact_face"] == "right"
        assert details["relative_speed_kmh"] == pytest.approx(0.0)
        assert details["relative_speed_magnitude_kmh"] == pytest.approx(50.0)
        assert details["relative_speed_magnitude_mps"] == pytest.approx(50.0 / 3.6)

    def test_a_corner_hit_from_the_side_latches(self) -> None:
        # A stopped ego hit square from the side at its front right corner:
        # the face read is the front, along which it closes at 0.
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        assert _SideHit(condition, 50.0, x=2.3 + _GVT[1] - 0.2).run() is not None
        details = condition.get_details()
        assert details["impact_face"] == "front"
        assert details["relative_speed_kmh"] == pytest.approx(0.0)
        assert details["relative_speed_magnitude_kmh"] == pytest.approx(50.0)

    def test_a_fast_sideswipe_latches_as_it_did(self) -> None:
        # Driving at 30 km/h past a car edging 3 km/h into its side: its
        # Vrel_impact alone is over the floor.
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        assert _SideHit(condition, 3.0, ego_kmh=30.0, x=0.5).run() is not None
        details = condition.get_details()
        assert details["relative_speed_kmh"] == pytest.approx(30.0)
        assert details["relative_speed_magnitude_kmh"] == pytest.approx(
            math.hypot(30.0, 3.0)
        )

    def test_a_slow_side_brush_is_ignored(self) -> None:
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        assert _SideHit(condition, 3.0).run() is None
        assert "ego_speed_kmh" not in condition.get_details()

    def test_a_frontal_impact_is_judged_as_before(self) -> None:
        condition = CollisionCondition(
            target="target", min_relative_speed_kmh=10.0, label="fast"
        )
        assert _Ccrs(condition).run_to_contact() is not None
        details = condition.get_details()
        assert details["relative_speed_magnitude_kmh"] == pytest.approx(19.8)
        assert details["relative_speed_kmh"] == pytest.approx(19.8)

    # Without a tick kept before the event: the actors as they are now.

    def test_unticked_a_stopped_ego_hit_on_its_side_latches(self) -> None:
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        other = _side_target((0.0, 1.0 + _GVT[1] - 0.05), 0.0, -50 / 3.6)
        condition._on_collision(_event(_ego(0.0), other))
        assert _verdict(condition) is not None
        details = condition.get_details()
        assert details["impact_face"] == "right"
        assert details["relative_speed_kmh"] == pytest.approx(0.0)
        assert details["relative_speed_magnitude_kmh"] == pytest.approx(50.0)

    @pytest.mark.parametrize("overlap", [0.6, 0.7, 0.8])
    def test_unticked_a_deep_side_hit_read_as_the_front_latches(
        self, overlap: float
    ) -> None:
        # Measured as the boxes stand, a tick (0.69 m at 50 km/h, 20 Hz)
        # into the ego past its front right corner: the face read is the
        # front, the contact well inside it, its Vrel_impact 0.
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        other = _side_target((2.3, 1.0 + _GVT[1] - overlap), 0.0, -50 / 3.6)
        condition._on_collision(_event(_ego(0.0), other))
        assert _verdict(condition) is not None
        details = condition.get_details()
        assert details["impact_face"] == "front"
        assert details["relative_speed_kmh"] == pytest.approx(0.0)
        assert details["relative_speed_magnitude_kmh"] == pytest.approx(50.0)

    def test_unticked_a_fast_sideswipe_latches_as_it_did(self) -> None:
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        other = _side_target((0.0, 1.0 + _GVT[1] - 0.05), 0.0, -3 / 3.6)
        condition._on_collision(_event(_ego(30 / 3.6), other))
        assert _verdict(condition) is not None

    def test_unticked_a_slow_contact_is_ignored(self) -> None:
        # Side by side at nearly the same velocity: 2 km/h along, 3 across.
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        other = _side_target((0.0, 1.0 + _GVT[1] - 0.05), 28 / 3.6, -3 / 3.6)
        condition._on_collision(_event(_ego(30 / 3.6), other))
        assert _verdict(condition) is None

    def test_unticked_a_frontal_impact_is_judged_as_before(self) -> None:
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        condition._on_collision(_event(_ego(25 / 3.6), _target((4.5, 0.0), 20 / 3.6)))
        assert _verdict(condition) is None
        condition._on_collision(_event(_ego(50 / 3.6), _target((4.5, 0.0), 20 / 3.6)))
        assert _verdict(condition) is not None
        details = condition.get_details()
        assert details["relative_speed_magnitude_kmh"] == pytest.approx(30.0)

    def test_map_geometry_is_judged_on_the_ego_s_whole_speed(self) -> None:
        # Sliding sideways into a wall: nothing along its axis.
        condition = CollisionCondition(min_relative_speed_kmh=10.0, label="fast")
        ego = _ego(0.0)
        ego.velocity = _v(0.0, 20 / 3.6)
        condition._on_collision(_event(ego, None))
        assert _verdict(condition) is not None
        details = condition.get_details()
        assert details["relative_speed_kmh"] == pytest.approx(0.0)
        assert details["relative_speed_magnitude_kmh"] == pytest.approx(20.0)
