"""Arrive Together: an entity timed to reach its point when its partner
reaches its own (``ArriveTogetherAction``).

The plan on its own (:func:`plan_arrival`) and the geometry of crossing paths
(:mod:`._path_crossing`); then closed loops: a ``RoutingAction`` in
``position`` mode (placed on its profile exactly) or ``follow`` mode (the
simulated MKZ of ``test_routing_trajectory_action``) drives the entity, and a
fake partner drives up at a constant speed, at one that changes before the
steady state, or brakes after it; then the card, its builder and the
validator.
"""

from __future__ import annotations

import itertools
import logging
import math
import random
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Optional

import pytest

from autoware_carla_scenario import (
    ArrivalStart,
    ArriveTogetherAction,
    CarlaWorldPose,
    MeetingPoint,
    RoutingAction,
    RoutingMode,
    Trajectory,
    TrajectoryTimeCondition,
    TrajectoryTiming,
    TrajectoryVertex,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions._arrival_plan import (
    latest_ramp_delay,
    plan_arrival,
    trim_rate,
    trimmed_steady_speed,
)
from autoware_carla_scenario.actions.arrive_together import (
    ARRIVAL_DEAD_BAND_TICKS,
    STEADY_TRIM_FRACTION,
    STEADY_TRIM_SETTLE_S,
)
from autoware_carla_scenario.actions._speed_profile import SpeedRamp
from autoware_carla_scenario.actions._path_crossing import (
    body_point,
    find_crossing,
    find_reference_meeting,
    meeting_offset,
    point_along,
)
from autoware_carla_scenario.authoring import registry
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    Assertions,
    ConditionNode,
    Entity,
    ScenarioDocument,
    SpawnSpec,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity
from autoware_carla_scenario.route.active import clear_scenario_route

from .test_route_positions import loaded, road, straight  # noqa: F401 -- fixtures
from .test_routing_trajectory_action import _DT, _Actor, _Entity, _World

#: World ids, so the role-name cache of one test's world is not another's.
_WORLD_IDS = itertools.count(10_000)


class _Scene(_World):
    """A world that lists its actors, as a role-name lookup asks."""

    def __init__(self, actors: list[_Actor]) -> None:
        self.id = next(_WORLD_IDS)
        self.actors = actors

    def get_actors(self) -> list[_Actor]:
        return list(self.actors)

    def get_actor(self, actor_id: int) -> Optional[_Actor]:
        for actor in self.actors:
            if actor.id == actor_id:
                return actor
        return None


def _line(length: float = 400.0, start: float = 0.0) -> Trajectory:
    """A straight untimed path along CARLA +x from x = *start*."""
    return Trajectory(
        "line",
        [
            TrajectoryVertex(CarlaWorldPose(start, 0.0, 0.0, yaw=0.0)),
            TrajectoryVertex(CarlaWorldPose(start + length, 0.0, 0.0, yaw=0.0)),
        ],
    )


#: The entity's point, 100 m along its path; the partner's, 150 m ahead of
#: it, crossing the entity's path there.
_POINT = CarlaWorldPose(100.0, 0.0, 0.0)


@pytest.fixture(autouse=True)
def _no_route() -> Iterator[None]:
    clear_scenario_route()
    yield
    clear_scenario_route()


@pytest.fixture
def car() -> Iterator[_Entity]:
    registered = _Entity(_Actor())
    register_entity("npc1", registered)
    yield registered
    unregister_entity("npc1")


def _partner(speed: float = 10.0, start: float = -150.0) -> _Actor:
    """The ego, driving up CARLA +y towards (100, 0) from *start*."""
    ego = _Actor(x=100.0, y=start, yaw=90.0, speed=speed)
    ego.attributes = {"role_name": "ego"}
    return ego


class _Run:
    """What a closed loop recorded: when each reached its point, the
    entity's pace every tick."""

    def __init__(self) -> None:
        self.entity_at: Optional[float] = None
        self.partner_at: Optional[float] = None
        self.paces: list[tuple[float, float]] = []


def _loop(
    route: RoutingAction,
    sync: ArriveTogetherAction,
    car: _Actor,
    partner: _Actor,
    seconds: float,
    speed: Callable[[float], float] = lambda t: 10.0,
    *,
    driven: bool = False,
    point: float = 100.0,
) -> _Run:
    """Tick the entity's run, the card and the world for *seconds*: the
    partner drives up +y at ``speed(t)``.  Each reaches its point (the
    entity *point* m along its path, the partner y = 0) at the first time
    recorded past it."""
    world = _Scene([car, partner])
    run = _Run()
    elapsed = 0.0
    for _ in range(int(round(seconds / _DT))):
        route.tick(world, elapsed)
        sync.tick(world, elapsed)
        car.step(_DT, driven=driven)
        v = speed(elapsed)
        partner.vy = v
        partner.y += v * _DT
        elapsed += _DT
        along = route._distance if not driven else car.x
        run.paces.append((elapsed, route._pace()))
        if run.entity_at is None and along >= point - 1e-9:
            run.entity_at = elapsed
        if run.partner_at is None and partner.y >= -1e-9:
            run.partner_at = elapsed
    return run


def _arrive(**kwargs: Any) -> ArriveTogetherAction:
    kwargs.setdefault("position", _POINT)
    kwargs.setdefault("partner_position", _POINT)
    kwargs.setdefault("max_acceleration_mps2", 2.0)
    return ArriveTogetherAction("npc1", **kwargs)


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


class TestPlanArrival:
    def test_one_gentle_ramp_to_the_final_speed(self) -> None:
        # 0 -> 8 m/s, 60 m in 10 s: a ramp of t s covers 8 * 10 - 8 t / 2.
        plan = plan_arrival(0.0, 60.0, 10.0, 8.0, 2.0, 6.0, 30.0)
        took = 2.0 * (60.0 - 80.0) / (0.0 - 8.0)
        assert plan.target == 8.0 and plan.reachable
        assert plan.rate == pytest.approx(8.0 / took)

    def test_ramps_at_the_limits_about_a_cruise(self) -> None:
        # At 8 already, 60 m in 10 s, arriving at 8: slow down and back up.
        plan = plan_arrival(8.0, 60.0, 10.0, 8.0, 2.0, 2.0, 30.0)
        assert plan.reachable and plan.target < 8.0
        assert plan.rate == 2.0
        vc = plan.cruise
        # vc T + (8 - vc)^2 / 2a (down) + (8 - vc)^2 / 2a (back up)
        assert vc * 10.0 + (8.0 - vc) ** 2 / 2.0 == pytest.approx(60.0)

    def test_without_a_final_speed_the_least_change_that_arrives(self) -> None:
        plan = plan_arrival(0.0, 100.0, 15.0, None, 2.0, 6.0, 30.0)
        vc = plan.cruise
        assert plan.reachable and plan.rate == 2.0
        assert vc * 15.0 - vc * vc / 4.0 == pytest.approx(100.0)

    def test_on_pace_it_holds(self) -> None:
        plan = plan_arrival(10.0, 100.0, 10.0, None, 2.0, 6.0, 30.0)
        assert plan.target == pytest.approx(10.0) and plan.reachable

    def test_too_far_is_flown_at_the_max_speed(self) -> None:
        plan = plan_arrival(5.0, 500.0, 10.0, None, 2.0, 6.0, 20.0)
        assert plan.target == pytest.approx(20.0)
        assert not plan.reachable and plan.error > 0.0

    def test_too_near_waits_at_a_standstill(self) -> None:
        # 10 m/s, 5 m from the point with 30 s to go, no stopping in time
        # at 1 m/s².
        plan = plan_arrival(10.0, 5.0, 30.0, None, 1.0, 1.0, 30.0)
        assert plan.target == pytest.approx(0.0)
        assert not plan.reachable and plan.error < 0.0

    def test_a_final_speed_the_time_cannot_ramp_to(self) -> None:
        plan = plan_arrival(0.0, 5.0, 1.0, 20.0, 2.0, 6.0, 30.0)
        assert plan.target == 20.0 and plan.rate == 2.0
        assert not plan.reachable

    def test_a_final_speed_missed_on_time_is_not_reachable(self) -> None:
        # From rest, 9 m in 3 s, to 10 m/s at 2 m/s²: the ramp at the limit
        # covers the 9 m on time, but is at 6 m/s then, 4 short (#4510).
        plan = plan_arrival(0.0, 9.0, 3.0, 10.0, 2.0, 4.0, 15.0, 0.05)
        assert plan.target == 10.0 and plan.rate == 2.0
        assert plan.error == pytest.approx(0.0)
        assert plan.final_missed == pytest.approx(4.0)
        assert not plan.reachable

    def test_a_final_speed_met_within_a_tick_is_reachable(self) -> None:
        # The last tick: 0.02 s and 0.12 m left, at 5.97 of 6 m/s -- the
        # ramp ends 0.015 s late, inside a tick (and one, beyond it, not).
        plan = plan_arrival(5.95, 0.12, 0.02, 6.0, 2.0, 4.0, 15.0, 0.05)
        assert plan.final_missed == 0.0 and plan.reachable
        late = plan_arrival(5.8, 0.12, 0.02, 6.0, 2.0, 4.0, 15.0, 0.05)
        assert late.final_missed == pytest.approx(0.16)
        assert not late.reachable

    def test_a_final_speed_missed_by_a_hair_is_not_flagged(self) -> None:
        # At 0.5 m/s², 0.1 s left at 5.9 of 6 m/s: the ramp ends 0.1 s late,
        # beyond a tick, but only 0.05 m/s short (FINAL_SPEED_SLACK_MPS).
        plan = plan_arrival(5.9, 0.595, 0.1, 6.0, 0.5, 4.0, 15.0, 0.05)
        assert plan.target == 6.0 and plan.rate == 0.5
        assert plan.final_missed == 0.0 and plan.reachable

    def test_a_cruise_ramps_at_the_limit_from_the_latest_moment(
        self,
    ) -> None:
        # At 4 m/s, ramping to 8 at 2 m/s² takes 2 s (12 m); 0.03 s of
        # cruise left before it.
        distance = 4.0 * 0.03 + 12.0
        started = plan_arrival(4.0, distance, 2.03, 8.0, 2.0, 6.0, 30.0, 0.05)
        assert started.target == 8.0 and started.rate == 2.0
        assert started.delay == pytest.approx(0.03)
        assert started.reachable and started.error == 0.0
        # Further off, the same: held, the ramp started then.
        later = plan_arrival(4.0, 4.0 * 1.5 + 12.0, 3.5, 8.0, 2.0, 6.0, 30.0, 0.05)
        assert later.target == 8.0 and later.delay == pytest.approx(1.5)

    def test_the_latest_ramp_in_closed_form(self) -> None:
        # From rest to 8 m/s at 2 m/s² (4 s, 16 m), then 8 m/s held: 40 m
        # in 10 s is 3 s at rest, the ramp, 3 s at 8 m/s.
        assert latest_ramp_delay(0.0, 40.0, 10.0, 8.0, 2.0) == pytest.approx(3.0)
        # Down from 10 to 4 m/s at 3 m/s²: held w, the ramp (2 s, 14 m),
        # then 4 m/s: 10 w + 14 + 4 (8 - w - 2) = 50 -> w = 2.
        assert latest_ramp_delay(10.0, 50.0, 8.0, 4.0, 3.0) == pytest.approx(2.0)
        # Too late for the ramp at the limit, no ramp to make, no time for it.
        assert latest_ramp_delay(0.0, 5.0, 10.0, 8.0, 2.0) is None
        assert latest_ramp_delay(8.0, 80.0, 10.0, 8.0, 2.0) is None
        assert latest_ramp_delay(0.0, 30.0, 3.0, 8.0, 2.0) is None

    def test_hold_keeps_the_speed_then_ramps_at_the_limit(self) -> None:
        # 60 m in 10 s from rest to 8 m/s: gently at once, or held 1.5 s
        # and launched at the limit.
        gentle = plan_arrival(0.0, 60.0, 10.0, 8.0, 2.0, 6.0, 30.0)
        assert gentle.delay == 0.0 and gentle.rate < 2.0
        held = plan_arrival(0.0, 60.0, 10.0, 8.0, 2.0, 6.0, 30.0, 0.05, hold=True)
        assert held.target == 8.0 and held.rate == 2.0
        assert held.delay == pytest.approx(10.0 - 60.0 / 8.0 - 2.0)
        # Too far to wait: as without hold.
        rushed = plan_arrival(0.0, 70.0, 10.0, 8.0, 2.0, 6.0, 30.0, hold=True)
        assert rushed.delay == 0.0
        assert rushed.target == pytest.approx(
            plan_arrival(0.0, 70.0, 10.0, 8.0, 2.0, 6.0, 30.0).target
        )


class TestLeastSpeed:
    """``min_speed``: no cruise below it -- early, it is held and the entity
    arrives early; late, the plan speeds up as without it."""

    def test_early_it_holds_the_least_speed(self) -> None:
        # As test_too_near_waits_at_a_standstill, but not below 4 m/s.
        plan = plan_arrival(10.0, 5.0, 30.0, None, 1.0, 1.0, 30.0, min_speed=4.0)
        assert plan.target == pytest.approx(4.0) and plan.cruise == pytest.approx(4.0)
        assert plan.floored and not plan.reachable and plan.error < 0.0
        # With a final speed it may equal: 14 m/s held, 60 m with 20 s to go.
        held = plan_arrival(14.0, 60.0, 20.0, 14.0, 3.0, 6.0, 15.0, min_speed=14.0)
        assert held.target == pytest.approx(14.0) and held.floored

    def test_above_it_the_plan_is_as_without_it(self) -> None:
        for args in [
            (8.0, 60.0, 10.0, 8.0, 2.0, 2.0, 30.0),
            (0.0, 100.0, 15.0, None, 2.0, 6.0, 30.0),
            (0.0, 60.0, 10.0, 8.0, 2.0, 6.0, 30.0),
        ]:
            plain = plan_arrival(*args)
            least = plan_arrival(*args, min_speed=min(plain.cruise, 4.0) * 0.9)
            assert least.target == pytest.approx(plain.target)
            assert least.rate == pytest.approx(plain.rate)
            assert not least.floored

    def test_late_it_still_speeds_up(self) -> None:
        plan = plan_arrival(5.0, 500.0, 10.0, None, 2.0, 6.0, 20.0, min_speed=5.0)
        assert plan.target == pytest.approx(20.0) and not plan.floored

    def test_below_it_the_plan_only_rises(self) -> None:
        # From rest, early: up to the least speed, not left standing.
        plan = plan_arrival(0.0, 5.0, 30.0, None, 2.0, 6.0, 30.0, min_speed=4.0)
        assert plan.target == pytest.approx(4.0) and plan.floored
        # Gently to a final speed above it, as without it.
        gentle = plan_arrival(0.0, 60.0, 10.0, 8.0, 2.0, 6.0, 30.0, min_speed=4.0)
        assert gentle.target == 8.0 and gentle.reachable

    def test_a_final_speed_below_it_is_raised(self) -> None:
        plan = plan_arrival(6.0, 5.0, 30.0, 2.0, 2.0, 6.0, 30.0, min_speed=6.0)
        assert plan.target == pytest.approx(6.0) and plan.floored

    def test_the_steady_trim_stays_above_it(self) -> None:
        vf = 10.0
        assert trimmed_steady_speed(
            vf, 30.0, 4.0, vf, 2.0, 6.0, 0.01, min_speed=vf
        ) == pytest.approx(vf)

    def test_early_it_still_ramps_to_the_final_speed_by_its_point(self) -> None:
        # Early at 8 m/s with 14 m/s to arrive at (#4238): 8 m/s held, then
        # the ramp to 14 m/s at the full 2 m/s^2 -- 33 m -- placed against
        # the 100 m left, not against the 15 s it is given.
        plan = plan_arrival(8.0, 100.0, 15.0, 14.0, 2.0, 6.0, 20.0, min_speed=8.0)
        assert plan.target == pytest.approx(14.0) and plan.rate == pytest.approx(2.0)
        assert plan.delay == pytest.approx(67.0 / 8.0)
        assert plan.floored and plan.error < 0.0
        # Arrives 8.375 + 3 s in, 15 - 11.375 s early at 14 m/s.
        assert plan.error == pytest.approx(-14.0 * (15.0 - 11.375))
        # Faster than the least speed: down to it at the full rate first.
        down = plan_arrival(12.0, 100.0, 15.0, 14.0, 2.0, 6.0, 20.0, min_speed=8.0)
        assert down.target == pytest.approx(8.0) and down.rate == pytest.approx(6.0)
        assert down.floored
        # Due within the tick: the ramp starts within it, as a floored plan.
        due = plan_arrival(8.0, 33.2, 15.0, 14.0, 2.0, 6.0, 20.0, 0.05, min_speed=8.0)
        assert due.target == pytest.approx(14.0) and due.floored
        assert due.delay == pytest.approx(0.2 / 8.0)

    def test_partway_up_its_last_ramp_early_it_is_not_braked(self) -> None:
        # 12 m/s, 13 m from its point -- just the ramp to 14 m/s at 2 m/s^2
        # -- with 3 s to go: early by the distance (there in 1 s) though
        # the time left is too short for a cruise at 8 m/s, so it keeps
        # ramping rather than brake at 6 m/s^2 to wait.
        plan = plan_arrival(12.0, 13.0, 3.0, 14.0, 2.0, 6.0, 20.0, 0.05, min_speed=8.0)
        assert plan.target == pytest.approx(14.0) and plan.rate == pytest.approx(2.0)
        assert plan.delay == pytest.approx(0.0) and plan.floored
        # There in 1 s, then 2 s at 14 m/s: 28 m past it when due.
        assert plan.error == pytest.approx(-28.0)
        # Too near even for that ramp: made now, its error measured alike.
        near = plan_arrival(12.0, 10.0, 3.0, 14.0, 2.0, 6.0, 20.0, 0.05, min_speed=8.0)
        assert near.target == pytest.approx(14.0) and near.floored
        assert near.error == pytest.approx(10.0 - (13.0 + 28.0))


class TestSteadyTrim:
    """The steady state's speed: the final speed trimmed so the arrival the
    plan's dead band left early or late is exact."""

    @pytest.mark.parametrize("late_ticks", [-ARRIVAL_DEAD_BAND_TICKS, -0.2, 0.0, 0.3])
    def test_a_dead_band_error_is_absorbed(self, late_ticks: float) -> None:
        # At the final speed, 4 s from the point by the partner's reading,
        # the entity is late_ticks of a 0.05 s tick off: the speed it holds
        # covers the distance in exactly the time.
        vf, eta, dt = 40.0 / 3.6, 4.0, 0.05
        left = vf * (eta + late_ticks * dt)
        for settle in (0.0, 0.5):
            held = trimmed_steady_speed(vf, left, eta, vf, 2.0, 6.0, 0.01, settle)
            assert abs(held / vf - 1.0) <= 0.01
            # Changed to it over *settle* (at the limit for none), then held.
            ramp = SpeedRamp(0.0, vf, held, trim_rate(vf, held, 2.0, 6.0, settle))
            assert ramp.distance_between(0.0, eta) == pytest.approx(left, abs=1e-9)

    def test_beyond_the_trim_it_is_clamped(self) -> None:
        vf = 10.0
        # Further than the trim covers: its top; nearer: its bottom.
        assert trimmed_steady_speed(vf, 50.0, 4.0, vf, 2.0, 6.0, 0.01) == pytest.approx(
            10.1
        )
        assert trimmed_steady_speed(vf, 30.0, 4.0, vf, 2.0, 6.0, 0.01) == pytest.approx(
            9.9
        )
        # No trim, no time or standing: the final speed.
        assert trimmed_steady_speed(vf, 50.0, 4.0, vf, 2.0, 6.0, 0.0) == vf
        assert trimmed_steady_speed(vf, 50.0, 0.0, vf, 2.0, 6.0, 0.01) == vf
        assert trimmed_steady_speed(0.0, 1.0, 4.0, 0.0, 2.0, 6.0, 0.01) == 0.0


#: Euro NCAP crossing cases (VUT, target km/h): the target at rest exactly its
#: run-up (2 m/s²) and a 4 s steady phase before its point.
_LAUNCHES = [(20.0, 20.0), (50.0, 40.0), (70.0, 30.0)]


class TestLaunchFromRest:
    """A target held at rest and launched at its run-up acceleration by the
    plan arrives on time (euro_ncap_scenarios' verification, Known problems:
    the next tick braked it back at the 6 m/s² default and it arrived 0.037 s
    late)."""

    @pytest.mark.parametrize(("vut_kmh", "target_kmh"), _LAUNCHES)
    def test_the_plan_alone_launches_on_time(
        self, vut_kmh: float, target_kmh: float
    ) -> None:
        v_ego, vf, a, steady, dt = vut_kmh / 3.6, target_kmh / 3.6, 2.0, 4.0, 0.05
        start = vf * vf / (2.0 * a) + vf * steady
        ego_left = v_ego * (steady + vf / a + 2.0)
        ramp = SpeedRamp(0.0, 0.0, 0.0, a)
        t = 0.0
        pos = 0.0
        while ego_left / v_ego > steady:
            eta = ego_left / v_ego
            left = start - pos
            plan = plan_arrival(
                ramp.speed_at(t), left - vf * steady, eta - steady, vf, a, 6.0, 30.0, dt
            )
            ramp = SpeedRamp(t + plan.delay, ramp.speed_at(t), plan.target, plan.rate)
            pos += ramp.distance_between(t, t + dt)
            ego_left -= v_ego * dt
            t += dt
        late = ((start - pos) - vf * ego_left / v_ego) / vf
        assert abs(late) < 1e-6
        assert ramp.rate == pytest.approx(a)  # launched at the run-up acceleration

    @pytest.mark.parametrize("start", [ArrivalStart.GENTLE, ArrivalStart.HOLD])
    @pytest.mark.parametrize("noise", [0.002, 0.01])
    @pytest.mark.parametrize(("vut_kmh", "target_kmh"), _LAUNCHES)
    def test_a_noisy_partner_speed_leaves_it_within_a_tick(
        self,
        car: _Entity,
        vut_kmh: float,
        target_kmh: float,
        noise: float,
        start: ArrivalStart,
    ) -> None:
        # The ego drives up at a constant speed; its velocity reads up to
        # *noise* off on every tick, as CARLA's does.  The card at the
        # default 6 m/s² deceleration.
        v_ego, vf, a, steady = vut_kmh / 3.6, target_kmh / 3.6, 2.0, 4.0
        run_up = vf * vf / (2.0 * a) + vf * steady
        route = RoutingAction(
            "npc1", trajectory=_line(start=100.0 - run_up), mode=RoutingMode.POSITION
        )
        sync = _arrive(
            final_speed_ms=vf,
            steady_state_time_s=steady,
            max_acceleration_mps2=a,
            start=start,
        )
        partner = _partner(speed=v_ego, start=-v_ego * (steady + vf / a + 2.0))
        world = _Scene([car.actor, partner])
        randoms = random.Random(int(vut_kmh * 100 + target_kmh))
        elapsed = 0.0
        entity_at: Optional[float] = None
        partner_at: Optional[float] = None
        paces: list[float] = []
        while elapsed < 20.0 and (entity_at is None or partner_at is None):
            before = route._distance
            partner_before = partner.y
            partner.vy = v_ego * (1.0 + randoms.uniform(-noise, noise))
            route.tick(world, elapsed)
            sync.tick(world, elapsed)
            partner.y += v_ego * _DT
            after = route._distance
            paces.append(route._pace())
            if entity_at is None and after >= run_up - 1e-9 and before < run_up:
                entity_at = elapsed + _DT * (run_up - before) / (after - before)
            if partner_at is None and partner.y >= 0.0 > partner_before:
                partner_at = elapsed + _DT * -partner_before / (v_ego * _DT)
            elapsed += _DT
        assert entity_at is not None and partner_at is not None
        # Sub-tick: the partner's speed read from its progress, the steady
        # state's speed trimmed to the arrival the plan's dead band left.
        assert abs(entity_at - partner_at) <= 1e-3
        # Never pulled back: from the launch on the pace only rises, but for
        # the steady state's trim (gentle, within STEADY_TRIM_FRACTION).
        drops = [
            (k, b - c) for k, (b, c) in enumerate(zip(paces, paces[1:])) if c < b - 1e-9
        ]
        assert sum(drop for _k, drop in drops) <= STEADY_TRIM_FRACTION * vf + 1e-9
        gentle = STEADY_TRIM_FRACTION * vf * _DT / STEADY_TRIM_SETTLE_S
        assert all(drop <= gentle + 1e-9 for _k, drop in drops), drops
        assert max(paces) <= vf * (1.0 + STEADY_TRIM_FRACTION) + 1e-9


# ---------------------------------------------------------------------------
# Crossing paths
# ---------------------------------------------------------------------------


def _ray(x: float, y: float, heading_deg: float, length: float = 200.0):
    angle = math.radians(heading_deg)
    return [
        (x + d * math.cos(angle), y + d * math.sin(angle))
        for d in (0.0, length / 2.0, length)
    ]


def _arc(cx: float, cy: float, radius: float, start: float, end: float):
    """An arc about (cx, cy) from heading-angle *start* to *end* (deg)."""
    steps = 60
    return [
        (
            cx + radius * math.cos(math.radians(start + (end - start) * k / steps)),
            cy + radius * math.sin(math.radians(start + (end - start) * k / steps)),
        )
        for k in range(steps + 1)
    ]


class TestPathCrossing:
    @pytest.mark.parametrize("angle", [90.0, 60.0, 30.0, -45.0, 135.0])
    def test_straight_paths_cross_where_they_meet(self, angle: float) -> None:
        # The partner along +x through the origin; the entity heading
        # *angle* from it, through (50, 0).
        angle_rad = math.radians(angle)
        start = (50.0 - 40.0 * math.cos(angle_rad), -40.0 * math.sin(angle_rad))
        crossing = find_crossing(_ray(*start, angle), _ray(-20.0, 0.0, 0.0))
        assert crossing.crosses
        assert (crossing.x, crossing.y) == pytest.approx((50.0, 0.0), abs=1e-6)
        assert crossing.along == pytest.approx(40.0)
        assert crossing.partner_along == pytest.approx(70.0)
        # The partner's left is CARLA -y: an entity heading there is +sin.
        assert crossing.sine == pytest.approx(-math.sin(angle_rad))

    @pytest.mark.parametrize("angle", [90.0, 60.0, 30.0, -60.0])
    def test_a_point_across_the_partner_lies_that_far_to_its_left(
        self, angle: float
    ) -> None:
        angle_rad = math.radians(angle)
        start = (50.0 - 40.0 * math.cos(angle_rad), -40.0 * math.sin(angle_rad))
        path = _ray(*start, angle)
        crossing = find_crossing(path, _ray(-20.0, 0.0, 0.0))
        u = meeting_offset(crossing, 1.5)
        x, y, _hx, _hy = point_along(path, crossing.along + u)
        # 1.5 m to the left of a partner heading +x is y = -1.5.
        assert y == pytest.approx(-1.5, abs=1e-6)
        assert u == pytest.approx(1.5 / -math.sin(angle_rad))

    def test_a_curved_partner_path_crosses_a_straight_one(self) -> None:
        # The ego turning left through a junction: a quarter circle of
        # radius 20 m about (0, -20) from heading +x towards -y (CARLA's
        # left); the entity straight along +y... the other way, along -y,
        # at x = 14.
        partner = [(-30.0, 0.0)] + _arc(0.0, -20.0, 20.0, 90.0, 0.0)
        entity = _ray(14.0, 30.0, -90.0, 100.0)
        crossing = find_crossing(entity, partner)
        assert crossing.crosses
        # On the arc where x = 14: y = -20 + sqrt(400 - 196).
        assert crossing.x == pytest.approx(14.0, abs=1e-6)
        assert crossing.y == pytest.approx(-20.0 + math.sqrt(204.0), abs=0.05)
        # The arc's heading there is square to its radius.
        rx, ry = 14.0, crossing.y + 20.0
        heading = (ry / 20.0, -rx / 20.0)
        assert (crossing.partner_heading_x, crossing.partner_heading_y) == (
            pytest.approx(heading, abs=0.03)
        )
        u = meeting_offset(crossing, 1.0)
        x, y, _hx, _hy = point_along(entity, crossing.along + u)
        left = (heading[1], -heading[0])
        assert (x - crossing.x) * left[0] + (y - crossing.y) * left[1] == (
            pytest.approx(1.0, abs=0.05)
        )

    def test_paths_that_never_cross_meet_where_closest(self) -> None:
        crossing = find_crossing(_ray(0.0, 5.0, 0.0, 50.0), _ray(60.0, 0.0, 0.0, 50.0))
        assert not crossing.crosses
        assert crossing.gap == pytest.approx(math.hypot(10.0, 5.0), abs=1e-6)
        # The entity's end, (50, 5), and the partner's start, (60, 0).
        assert (crossing.x, crossing.y) == pytest.approx((50.0, 5.0), abs=1e-6)
        assert crossing.along == pytest.approx(50.0)
        assert crossing.partner_along == pytest.approx(0.0)

    def test_paths_that_never_cross_meet_at_the_partners_end(self) -> None:
        # The partner stops 1 m short of a sparse entity path (#4511): they
        # are closest where the partner's end projects onto the entity's
        # segment, not at either of the entity's vertices.
        entity = [(0.0, -10.0), (0.0, 10.0)]
        partner = [(-50.0, 0.0), (-1.0, 0.0)]
        crossing = find_crossing(entity, partner)
        assert not crossing.crosses
        assert (crossing.x, crossing.y) == pytest.approx((0.0, 0.0), abs=1e-9)
        assert crossing.along == pytest.approx(10.0)
        assert crossing.partner_along == pytest.approx(49.0)
        assert crossing.gap == pytest.approx(1.0)
        # Mid-segment on both paths: the segments' own headings.
        assert (crossing.heading_x, crossing.heading_y) == pytest.approx((0.0, 1.0))
        assert (crossing.partner_heading_x, crossing.partner_heading_y) == (
            pytest.approx((1.0, 0.0))
        )
        assert crossing.sine == pytest.approx(-1.0)
        # The same gap with the roles swapped.
        swapped = find_crossing(partner, entity)
        assert swapped.gap == pytest.approx(1.0)
        assert (swapped.x, swapped.y) == pytest.approx((-1.0, 0.0))

    def test_paths_side_by_side_meet_where_they_first_come_alongside(
        self,
    ) -> None:
        # The partner runs 0.3 m beside a straight two-vertex entity path
        # from x = 50 to 80 (#4511): every point of that stretch is as
        # close; the first along the partner's path is taken.
        entity = [(0.0, 0.0), (100.0, 0.0)]
        partner = [(50.0, 0.3), (65.0, 0.3), (80.0, 0.3)]
        crossing = find_crossing(entity, partner)
        assert not crossing.crosses
        assert crossing.gap == pytest.approx(0.3)
        assert (crossing.x, crossing.y) == pytest.approx((50.0, 0.0))
        assert crossing.along == pytest.approx(50.0)
        assert crossing.partner_along == pytest.approx(0.0)
        # The partner heading the other way, from x = 80: it first comes
        # alongside there.
        reverse = find_crossing(entity, partner[::-1])
        assert reverse.gap == pytest.approx(0.3)
        assert reverse.along == pytest.approx(80.0)
        assert reverse.partner_along == pytest.approx(0.0)

    def test_a_vertex_heads_along_the_segment_arriving_at_it(self) -> None:
        # The partner's path turns back at (0, 0).  Crossed there, the
        # crossing takes the segment arriving at the vertex; passed 5 m off,
        # the closest approach must take the same one, not the segment
        # leaving it, which would flip the sine.
        partner = [(-10.0, -5.0), (0.0, 0.0), (-10.0, 5.0)]
        arriving = (10.0 / math.hypot(10.0, 5.0), 5.0 / math.hypot(10.0, 5.0))
        crossed = find_crossing([(0.0, -10.0), (0.0, 10.0)], partner)
        passed = find_crossing([(5.0, -10.0), (5.0, 10.0)], partner)
        assert crossed.crosses
        assert not passed.crosses
        assert passed.gap == pytest.approx(5.0)
        for crossing in (crossed, passed):
            assert crossing.partner_along == pytest.approx(math.hypot(10.0, 5.0))
            assert (crossing.partner_heading_x, crossing.partner_heading_y) == (
                pytest.approx(arriving)
            )
            assert crossing.sine == pytest.approx(-arriving[0])
        # At an entity's vertex too: its path turns at (0, 0), 1 m past the
        # partner's end; the segment arriving there heads +y.
        entity = [(0.0, -10.0), (0.0, 0.0), (10.0, 10.0)]
        crossing = find_crossing(entity, [(-50.0, 0.0), (-1.0, 0.0)])
        assert crossing.along == pytest.approx(10.0)
        assert (crossing.heading_x, crossing.heading_y) == pytest.approx((0.0, 1.0))

    def test_a_segment_of_no_length_lends_no_heading(self) -> None:
        # The partner's path ends on a repeated point, 1 m short of the
        # entity's: its heading is the segment before, +y -- not the +x of
        # a segment with no direction, which reads as no crossing angle.
        crossing = find_crossing(
            [(-10.0, 0.0), (10.0, 0.0)], [(0.0, -50.0), (0.0, -1.0), (0.0, -1.0)]
        )
        assert crossing.gap == pytest.approx(1.0)
        assert (crossing.partner_heading_x, crossing.partner_heading_y) == (
            pytest.approx((0.0, 1.0))
        )
        assert abs(crossing.sine) == pytest.approx(1.0)
        # A repeated point on the entity's path, where it comes closest or
        # is crossed.
        entity = [(0.0, -10.0), (0.0, 0.0), (0.0, 0.0), (0.0, 10.0)]
        for partner_end in (-1.0, 1.0):
            crossing = find_crossing(entity, [(-50.0, 0.0), (partner_end, 0.0)])
            assert crossing.along == pytest.approx(10.0)
            assert (crossing.heading_x, crossing.heading_y) == (
                pytest.approx((0.0, 1.0))
            )
            assert crossing.sine == pytest.approx(-1.0)

    def test_the_first_crossing_along_the_partners_path(self) -> None:
        # The entity's path zig-zags across the partner's line twice.
        entity = [(0.0, -10.0), (10.0, 10.0), (20.0, -10.0)]
        crossing = find_crossing(entity, _ray(-5.0, 0.0, 0.0, 50.0))
        assert crossing.x == pytest.approx(5.0)

    def test_a_shallow_crossing_is_taken_at_the_least_angle(self) -> None:
        crossing = find_crossing(_ray(0.0, 1.0, -2.0), _ray(0.0, 0.0, 0.0))
        assert meeting_offset(crossing, 1.0) == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_both_points_are_needed_at_given_positions(self) -> None:
        with pytest.raises(ValueError, match="partner_position"):
            ArriveTogetherAction("npc1", position=_POINT)

    def test_points_where_paths_cross_need_none(self) -> None:
        action = ArriveTogetherAction("npc1", meet=MeetingPoint.PATHS_CROSS)
        assert action.partner == "Ego"
        assert action._control_claims() == []
        assert action.needs_tick_loop

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"final_speed_ms": 5.0, "final_speed_factor": 1.0}, "one final speed"),
            (
                {
                    "final_speed_ms": 5.0,
                    "steady_state_time_s": 1.0,
                    "steady_state_distance_m": 5.0,
                },
                "not both",
            ),
            ({"steady_state_time_s": 3.5}, "give one"),
            ({"final_speed_ms": 40.0}, "above max_speed_ms"),
            ({"final_speed_ms": -1.0}, "final_speed_ms"),
            ({"final_speed_factor": -0.5}, "final_speed_factor"),
            ({"final_speed_ms": 5.0, "steady_state_time_s": 0.0}, "steady_state"),
            ({"tolerance_m": -1.0}, "tolerance_m"),
            ({"max_acceleration_mps2": 0.0}, "max_acceleration"),
            ({"max_speed_ms": math.nan}, "max_speed_ms"),
            ({"final_speed_ms": True}, "final_speed_ms"),
            ({"partner_reference": (1.0, math.inf)}, "partner_reference y"),
            ({"actor_reference": (1.0, 2.0, 3.0)}, "actor_reference"),
            ({"min_speed_ms": -1.0}, "min_speed_ms"),
            ({"min_speed_ms": 31.0}, "min_speed_ms 31.0 is above max_speed_ms"),
            (
                {"min_speed_ms": 6.0, "final_speed_ms": 5.0},
                "min_speed_ms 6.0 is above final_speed_ms",
            ),
            ({"lead_time_s": math.nan}, "lead_time_s"),
            ({"lead_time_s": True}, "lead_time_s"),
        ],
    )
    def test_inconsistent_or_out_of_range_is_refused(
        self, kwargs: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            _arrive(**kwargs)


class TestClosedLoop:
    @pytest.mark.parametrize("mode", [RoutingMode.POSITION, RoutingMode.FOLLOW])
    def test_it_arrives_when_a_steady_partner_does(
        self, car: _Entity, mode: RoutingMode
    ) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=mode, speed=0.0)
        sync = _arrive()
        run = _loop(
            route, sync, car.actor, _partner(), 20.0, driven=mode is RoutingMode.FOLLOW
        )
        assert run.partner_at == pytest.approx(15.0, abs=_DT)
        assert run.entity_at is not None
        assert run.entity_at == pytest.approx(run.partner_at, abs=1.5 * _DT)
        assert sync.state is ActionState.COMPLETE
        # The run goes on, at the pace it was left at.
        assert route.state is ActionState.RUNNING
        assert run.paces[-1][1] == pytest.approx(run.paces[-40][1])

    @pytest.mark.parametrize("lead", [2.0, 0.0, -2.0])
    def test_it_arrives_a_lead_time_before_a_steady_partner(
        self, car: _Entity, lead: float
    ) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(lead_time_s=lead)
        run = _loop(route, sync, car.actor, _partner(), 20.0)
        assert run.partner_at == pytest.approx(15.0, abs=_DT)
        assert run.entity_at is not None
        assert run.entity_at == pytest.approx(15.0 - lead, abs=1.5 * _DT)
        assert sync.state is ActionState.COMPLETE

    @pytest.mark.parametrize("lead", [2.0, -2.0])
    def test_a_lead_time_follows_a_partner_that_slows(
        self, car: _Entity, lead: float
    ) -> None:
        # The lead is kept in time, not in distance: the partner, slowed
        # from 10 to 7 m/s, arrives later, and the entity that much later.
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(lead_time_s=lead)
        run = _loop(
            route,
            sync,
            car.actor,
            _partner(),
            25.0,
            lambda t: 10.0 if t < 4.0 else 7.0,
        )
        partner_at = 4.0 + 110.0 / 7.0
        assert run.partner_at == pytest.approx(partner_at, abs=_DT)
        assert run.entity_at is not None
        assert run.entity_at == pytest.approx(partner_at - lead, abs=2.5 * _DT)
        assert sync.state is ActionState.COMPLETE

    def test_a_lead_time_with_a_steady_state(self, car: _Entity) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(final_speed_ms=8.0, steady_state_time_s=3.5, lead_time_s=2.0)
        run = _loop(route, sync, car.actor, _partner(), 16.0)
        assert run.entity_at == pytest.approx(13.0, abs=_DT)
        steady = [pace for t, pace in run.paces if 13.0 - 3.4 <= t <= 13.0]
        assert steady and all(pace == pytest.approx(8.0, rel=0.02) for pace in steady)

    def test_a_lead_longer_than_the_partner_needs_is_flown_at_the_limits(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(lead_time_s=20.0, max_speed_ms=12.0)
        with caplog.at_level(logging.WARNING):
            run = _loop(route, sync, car.actor, _partner(), 15.0)
        assert caplog.text.count("as soon as its limits allow") == 1
        # Due already is due now, never a negative time.
        assert "in the -" not in caplog.text
        # 2 m/s^2 up to 12 m/s: 36 m in 6 s, the last 64 m in 5.33 s.
        assert run.entity_at == pytest.approx(6.0 + 64.0 / 12.0, abs=2 * _DT)
        assert sync.state is ActionState.COMPLETE

    def test_a_negative_lead_missed_ends_once_the_entity_is_due(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Due 2 s after the partner (at 15 s), too slow to make it: over at
        # 17 s, not as the partner arrives.
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(lead_time_s=-2.0, max_speed_ms=4.0)
        with caplog.at_level(logging.WARNING):
            run = _loop(route, sync, car.actor, _partner(), 17.5)
        assert run.entity_at is None
        assert sync.state is ActionState.COMPLETE
        assert "did not arrive together" in caplog.text
        assert "reached its point at t=15.00 s" in caplog.text
        assert "2.00 s later" in caplog.text

    @pytest.mark.parametrize("mode", [RoutingMode.POSITION, RoutingMode.FOLLOW])
    def test_a_partner_that_slows_before_the_steady_state_is_followed(
        self, car: _Entity, mode: RoutingMode
    ) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=mode, speed=0.0)
        sync = _arrive(final_speed_ms=8.0, steady_state_time_s=3.5)
        run = _loop(
            route,
            sync,
            car.actor,
            _partner(),
            25.0,
            lambda t: 10.0 if t < 4.0 else 7.0,
            driven=mode is RoutingMode.FOLLOW,
        )
        assert run.partner_at == pytest.approx(4.0 + 110.0 / 7.0, abs=_DT)
        assert run.entity_at is not None
        assert run.entity_at == pytest.approx(run.partner_at, abs=2.5 * _DT)

    def test_the_final_speed_is_held_through_the_steady_state(
        self, car: _Entity
    ) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(final_speed_ms=8.0, steady_state_time_s=3.5)
        run = _loop(route, sync, car.actor, _partner(), 16.0)
        assert run.entity_at == pytest.approx(15.0, abs=_DT)
        steady = [pace for t, pace in run.paces if 15.0 - 3.4 <= t <= 15.0]
        assert steady and all(pace == pytest.approx(8.0) for pace in steady)
        assert sync.state is ActionState.COMPLETE

    def test_a_partner_braking_in_the_steady_state_does_not_slow_it(
        self, car: _Entity
    ) -> None:
        # The ego brakes hard 1 s into the steady state (Euro NCAP: the
        # target goes on "assuming no system reaction").
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(final_speed_ms=8.0, steady_state_time_s=3.5)

        def braking(t: float) -> float:
            return 10.0 if t < 12.5 else max(0.0, 10.0 - 8.0 * (t - 12.5))

        run = _loop(route, sync, car.actor, _partner(), 18.0, braking)
        assert sync.in_steady_state
        # Arrives when the partner would have, at its final speed.
        assert run.entity_at == pytest.approx(15.0, abs=_DT)
        assert run.partner_at is None  # stopped short
        late = [pace for t, pace in run.paces if 12.0 <= t <= 15.0]
        assert all(pace == pytest.approx(8.0) for pace in late)

    def test_a_steady_state_by_distance(self, car: _Entity) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(final_speed_ms=5.0, steady_state_distance_m=20.0)
        run = _loop(route, sync, car.actor, _partner(), 16.0)
        assert run.entity_at == pytest.approx(15.0, abs=_DT)
        steady = [pace for t, pace in run.paces if 15.0 - 3.9 <= t <= 15.0]
        assert all(pace == pytest.approx(5.0) for pace in steady)

    def test_a_final_speed_relative_to_the_partner(self, car: _Entity) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(final_speed_factor=0.6, steady_state_time_s=2.0)
        run = _loop(route, sync, car.actor, _partner(), 16.0)
        assert run.entity_at == pytest.approx(15.0, abs=_DT)
        assert sync._kept_final == pytest.approx(6.0)
        delta = _arrive(final_speed_delta_ms=-3.0)
        assert delta._final(10.0) == pytest.approx(7.0)
        assert delta._final(1.0) == 0.0

    @pytest.mark.parametrize("least", [None, 10.0])
    def test_a_least_speed_does_not_wait_for_a_slow_partner(
        self, car: _Entity, least: Optional[float], caplog: pytest.LogCaptureFixture
    ) -> None:
        # The partner, due with the entity at 10 m/s, crawls from 2 s on
        # (an ego yielding): without a least speed the entity slows to wait
        # for it; with one it holds 10 m/s and arrives early, said.
        car.actor.vx = car.actor.speed = 10.0
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(
            final_speed_ms=10.0, steady_state_distance_m=30.0, min_speed_ms=least
        )
        with caplog.at_level(logging.INFO):
            run = _loop(
                route,
                sync,
                car.actor,
                _partner(),
                14.0,
                lambda t: 10.0 if t < 2.0 else 0.5,
            )
        slowest = min(pace for _t, pace in run.paces)
        if least is None:
            assert slowest < 5.0
            assert run.entity_at is None or run.entity_at > 12.0
            return
        assert slowest == pytest.approx(10.0)
        assert run.entity_at == pytest.approx(10.0, abs=1.5 * _DT)
        assert "holds min_speed_ms 10 m/s" in caplog.text
        assert "cannot reach its point" not in caplog.text
        assert sync.state is ActionState.COMPLETE

    @pytest.mark.parametrize(
        ("steady", "arrives"),
        [
            # 8 m/s held for 67 m, then 33 m ramping to 14 m/s at 2 m/s^2.
            ({}, 67.0 / 8.0 + 3.0),
            # The ramp ends where 14 m/s held for 2 s (28 m) begins.
            ({"steady_state_time_s": 2.0}, 39.0 / 8.0 + 3.0 + 2.0),
            ({"steady_state_distance_m": 20.0}, 47.0 / 8.0 + 3.0 + 20.0 / 14.0),
        ],
    )
    def test_early_at_a_least_speed_it_arrives_at_its_final_speed(
        self, car: _Entity, steady: dict[str, float], arrives: float
    ) -> None:
        # #4238: at 8 m/s, its least speed, with 14 m/s to arrive at, and a
        # partner that crawls from 2 s on: it holds 8 m/s, then ramps at the
        # full rate to reach 14 m/s at its point (or as its steady state
        # begins), and arrives early -- not at 8 m/s.
        car.actor.vx = car.actor.speed = 8.0
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(
            final_speed_ms=14.0, max_speed_ms=20.0, min_speed_ms=8.0, **steady
        )
        run = _loop(
            route,
            sync,
            car.actor,
            _partner(),
            14.0,
            lambda t: 10.0 if t < 2.0 else 3.0,
        )
        assert run.entity_at is not None
        assert run.entity_at == pytest.approx(arrives, abs=1.5 * _DT)
        # Early: the partner is due at 2 + 130 / 3 s.
        assert run.partner_at is None
        assert sync.state is ActionState.COMPLETE
        # At its final speed, to within the ramp's last tick (2 m/s^2 for
        # under 0.05 s), not at 8 m/s.
        arrival = [pace for t, pace in run.paces if t == run.entity_at]
        assert arrival == [pytest.approx(14.0, abs=0.1)]
        assert min(pace for _t, pace in run.paces) == pytest.approx(8.0)
        assert sync.in_steady_state is bool(steady)
        if steady:
            # Its steady state holds the final speed itself, not trimmed.
            assert sync._kept_final == pytest.approx(14.0)
            held = [pace for t, pace in run.paces if run.entity_at - 1.4 <= t]
            assert all(pace == pytest.approx(14.0, rel=1e-3) for pace in held)

    @pytest.mark.parametrize(
        "steady",
        [{}, {"steady_state_time_s": 2.0}, {"steady_state_distance_m": 20.0}],
    )
    @pytest.mark.parametrize("crawl", [10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    def test_at_a_least_speed_its_pace_never_falls_once_it_rises(
        self,
        car: _Entity,
        steady: dict[str, float],
        crawl: float,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The #4238 setup, the partner going on at *crawl* from 2 s: early or
        # not, the entity is never braked partway up its ramp to 14 m/s, and
        # never planned past where its steady state begins.
        distances: list[float] = []

        def spied(*args: Any, **kwargs: Any) -> Any:
            distances.append(args[1])
            return plan_arrival(*args, **kwargs)

        monkeypatch.setattr(
            "autoware_carla_scenario.actions.arrive_together.plan_arrival", spied
        )
        car.actor.vx = car.actor.speed = 8.0
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(
            final_speed_ms=14.0, max_speed_ms=20.0, min_speed_ms=8.0, **steady
        )
        run = _loop(
            route,
            sync,
            car.actor,
            _partner(),
            16.0,
            lambda t: 10.0 if t < 2.0 else crawl,
        )
        assert run.entity_at is not None and run.partner_at is not None
        paces = [pace for t, pace in run.paces if t <= run.entity_at]
        assert min(paces) == pytest.approx(8.0)
        fastest = paces[0]
        for pace in paces:
            assert pace >= fastest - 1e-6
            fastest = max(fastest, pace)
        assert distances and min(distances) > 0.0
        arrival = [pace for t, pace in run.paces if t == run.entity_at]
        assert arrival == [pytest.approx(14.0, abs=0.1)]
        assert sync.in_steady_state is bool(steady)
        if run.entity_at < run.partner_at - 1.5 * _DT:
            return
        # Not early (crawling at 14 m/s or more, with no steady state): on
        # time, as on master.
        assert not steady and crawl >= 14.0
        assert run.entity_at == pytest.approx(run.partner_at, abs=1.5 * _DT)

    def test_without_a_least_speed_it_waits_and_arrives_on_time(
        self, car: _Entity
    ) -> None:
        # The same run without min_speed_ms (unchanged by #4238): it slows
        # to wait for the partner and arrives with it at its final speed.
        car.actor.vx = car.actor.speed = 8.0
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(final_speed_ms=14.0, max_speed_ms=20.0)
        run = _loop(
            route,
            sync,
            car.actor,
            _partner(),
            47.0,
            lambda t: 10.0 if t < 2.0 else 3.0,
        )
        assert run.partner_at == pytest.approx(2.0 + 130.0 / 3.0, abs=_DT)
        assert run.entity_at is not None
        assert run.entity_at == pytest.approx(run.partner_at, abs=1.5 * _DT)
        arrival = [pace for t, pace in run.paces if t == run.entity_at]
        assert arrival == [pytest.approx(14.0, rel=1e-2)]
        assert min(pace for _t, pace in run.paces) < 8.0

    def test_a_tolerance_ends_it_short_of_the_point(self, car: _Entity) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(tolerance_m=10.0)
        run = _loop(route, sync, car.actor, _partner(), 14.5)
        assert sync.state is ActionState.COMPLETE
        assert 89.0 < route._distance < 100.0
        assert run.entity_at is None

    def test_too_far_for_its_limits_is_flown_at_them(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(max_speed_ms=4.0)
        with caplog.at_level(logging.WARNING):
            run = _loop(route, sync, car.actor, _partner(), 16.0)
        assert "cannot reach its point" in caplog.text
        assert run.paces[-1][1] == pytest.approx(4.0)
        # The partner arrived first: over, said.
        assert sync.state is ActionState.COMPLETE
        assert "did not arrive together" in caplog.text

    @pytest.mark.parametrize("final", [10.0, 6.0])
    def test_a_final_speed_the_limits_cannot_ramp_to_is_warned_about(
        self, car: _Entity, final: float, caplog: pytest.LogCaptureFixture
    ) -> None:
        # From rest, 9 m to go in 3 s at 2 m/s²: the ramp at the limit is on
        # time at 6 m/s, so a final speed of 10 is missed (warned, #4510);
        # one of 6 is met, on the last tick too.
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(
            position=CarlaWorldPose(9.0, 0.0, 0.0),
            final_speed_ms=final,
            max_deceleration_mps2=4.0,
            max_speed_ms=15.0,
        )
        with caplog.at_level(logging.WARNING):
            run = _loop(route, sync, car.actor, _partner(start=-30.0), 3.5, point=9.0)
        assert run.entity_at == pytest.approx(3.0, abs=1.5 * _DT)
        arrival = [pace for t, pace in run.paces if t == run.entity_at]
        assert arrival == [pytest.approx(6.0, abs=0.15)]
        assert sync.state is ActionState.COMPLETE
        assert "cannot reach its point" not in caplog.text
        if final == 10.0:
            assert caplog.text.count("cannot reach its final speed 10.0 m/s") == 1
            assert "it arrives at about 6." in caplog.text
        else:
            assert "cannot reach its final speed" not in caplog.text

    @pytest.mark.parametrize(
        ("steady", "point", "start", "missed"),
        [
            # The ramp ends 1 s into a 2 s (16 m) steady state: met by the
            # point, said nothing about.
            ({"steady_state_time_s": 2.0}, 25.0, -50.0, None),
            ({"steady_state_distance_m": 16.0}, 25.0, -50.0, None),
            # 3 s at the limit from rest (9 m) to 6 m/s, then a steady
            # state of 1 s at 10 m/s (10 m), ramping on through it: late,
            # at v^2 = 6^2 + 2 x 2 x 10, 8.7 m/s at the point, short of 10.
            ({"steady_state_time_s": 1.0}, 19.0, -40.0, 8.7),
            # Or one of 7 m: v^2 = 6^2 + 2 x 2 x 7, 8 m/s at the point.
            ({"steady_state_distance_m": 7.0}, 16.0, -37.0, 8.0),
        ],
    )
    def test_a_final_speed_is_judged_at_the_point_after_a_steady_state(
        self,
        car: _Entity,
        steady: dict[str, float],
        point: float,
        start: float,
        missed: Optional[float],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        final = 8.0 if missed is None else 10.0
        sync = _arrive(
            position=CarlaWorldPose(point, 0.0, 0.0),
            final_speed_ms=final,
            max_deceleration_mps2=4.0,
            max_speed_ms=15.0,
            **steady,
        )
        with caplog.at_level(logging.WARNING):
            run = _loop(route, sync, car.actor, _partner(start=start), 6.0, point=point)
        assert run.entity_at is not None
        arrival = [pace for t, pace in run.paces if t == run.entity_at]
        if missed is None:
            assert arrival == [pytest.approx(final, rel=0.02)]
            assert "cannot reach its final speed" not in caplog.text
        else:
            assert arrival == [pytest.approx(missed, abs=0.15)]
            assert caplog.text.count("cannot reach its final speed 10.0 m/s") == 1
            assert f"it arrives at about {missed:.1f} m/s" in caplog.text

    @pytest.mark.parametrize(
        ("pace", "point", "eta", "card", "warned"),
        [
            # Off the plan's time (its error -0.43 m, in the slack): judged
            # at the point, where it is at about 1.7 m/s, not at the 1.1 the
            # plan has at its time.
            (
                3.713,
                2.735,
                1.325,
                {"final_speed_ms": 0.0, "max_deceleration_mps2": 2.0},
                True,
            ),
            # The plan 2.5 m late, its ramp down on through a steady state
            # of 4.84 m: 6.06 at the point, met.
            (
                11.927,
                53.33,
                5.64,
                {
                    "final_speed_ms": 6.056,
                    "max_acceleration_mps2": 3.0,
                    "max_deceleration_mps2": 1.0,
                    "steady_state_distance_m": 4.84,
                },
                False,
            ),
            # Held at min_speed_ms, then up through a steady state of
            # 0.336 s: 8.4 at the point, met.
            (
                3.715,
                29.0,
                4.395,
                {
                    "final_speed_ms": 8.386,
                    "max_acceleration_mps2": 1.0,
                    "max_deceleration_mps2": 2.0,
                    "min_speed_ms": 6.4985,
                    "steady_state_time_s": 0.336,
                },
                False,
            ),
            # #4510 with a steady state that begins at once: from rest,
            # 9 m at 2 m/s² is 6 m/s at the point, short of 10.
            (
                0.0,
                9.0,
                3.0,
                {
                    "final_speed_ms": 10.0,
                    "max_deceleration_mps2": 4.0,
                    "steady_state_distance_m": 20.0,
                },
                True,
            ),
        ],
    )
    def test_a_final_speed_is_judged_by_the_distance_left(
        self,
        car: _Entity,
        pace: float,
        point: float,
        eta: float,
        card: dict[str, float],
        warned: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        route = RoutingAction(
            "npc1", trajectory=_line(), mode=RoutingMode.POSITION, speed=pace
        )
        card.setdefault("max_acceleration_mps2", 2.0)
        sync = _arrive(
            position=CarlaWorldPose(point, 0.0, 0.0), max_speed_ms=15.0, **card
        )
        with caplog.at_level(logging.WARNING):
            run = _loop(
                route,
                sync,
                car.actor,
                _partner(start=-10.0 * eta),
                eta + 1.5,
                point=point,
            )
        assert run.entity_at is not None
        arrival = [pace for t, pace in run.paces if t == run.entity_at][0]
        said = [
            float(found)
            for found in re.findall(
                r"cannot reach its final speed .* arrives at about ([0-9.]+) m/s",
                caplog.text,
            )
        ]
        if warned:
            assert len(said) == 1 and said[0] == pytest.approx(arrival, abs=0.15)
            assert abs(arrival - card["final_speed_ms"]) > 1.0
        else:
            assert said == []
            assert arrival == pytest.approx(card["final_speed_ms"], rel=0.02)

    @pytest.mark.parametrize(
        ("pace", "point", "eta", "card", "final", "arrival", "held"),
        [
            # A ramp to a stop that fits, its plan 0.40 m past the point at
            # the time (within the arrival slack): it passes the point at
            # 1.26 m/s instead of stopping there (#4513).
            (
                10.0,
                24.6,
                6.0,
                {"final_speed_ms": 0.0, "max_deceleration_mps2": 2.0},
                0.0,
                1.26,
                False,
            ),
            (
                14.037,
                31.127,
                5.146,
                {"final_speed_ms": 0.0, "max_deceleration_mps2": 3.13},
                0.0,
                1.48,
                False,
            ),
            # The same through a steady state of 2.447 s, a run shorter than
            # the second a plan is short for before it is warned about.
            (
                7.316,
                6.998,
                5.21,
                {
                    "final_speed_ms": 0.0,
                    "max_deceleration_mps2": 3.658,
                    "steady_state_time_s": 2.447,
                },
                0.0,
                1.53,
                False,
            ),
            # Held at min_speed_ms, about 3.5 s early and down at the limit
            # from 14.4 m/s over 21 m: 10.81 at the point, not 5.12.
            (
                14.387,
                20.985,
                5.171,
                {
                    "final_speed_ms": 5.123,
                    "min_speed_ms": 4.036,
                    "max_deceleration_mps2": 2.148,
                },
                5.1,
                10.81,
                True,
            ),
        ],
    )
    def test_a_final_speed_missed_at_the_point_is_warned_about(
        self,
        car: _Entity,
        pace: float,
        point: float,
        eta: float,
        card: dict[str, float],
        final: float,
        arrival: float,
        held: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        route = RoutingAction(
            "npc1", trajectory=_line(), mode=RoutingMode.POSITION, speed=pace
        )
        sync = _arrive(
            position=CarlaWorldPose(point, 0.0, 0.0), max_speed_ms=15.0, **card
        )
        with caplog.at_level(logging.WARNING):
            run = _loop(
                route, sync, car.actor, _partner(start=-10.0 * eta), eta, point=point
            )
        assert run.entity_at is not None and sync.state is ActionState.COMPLETE
        said = re.findall(
            r"did not reach its final speed ([0-9.]+) m/s by its point: it "
            r"arrives at about ([0-9.]+) m/s",
            caplog.text,
        )
        assert len(said) == 1
        assert float(said[0][0]) == pytest.approx(final)
        assert float(said[0][1]) == pytest.approx(arrival, abs=0.06)
        assert ("held at min_speed_ms" in caplog.text) is held
        assert "cannot reach its final speed" not in caplog.text

    def test_a_final_speed_is_judged_at_the_point_once_the_partner_is_there(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Due in 1.85 s, 45 m on at 13.6 m/s: the partner gets there first,
        # with the entity still 21.9 m short, braking at the limit through
        # its 20.6 m steady state -- on at that pace, it passes its point at
        # 7.8 m/s, not stopped.
        route = RoutingAction(
            "npc1", trajectory=_line(), mode=RoutingMode.POSITION, speed=13.567
        )
        sync = _arrive(
            position=CarlaWorldPose(45.153, 0.0, 0.0),
            final_speed_ms=0.0,
            max_acceleration_mps2=1.858,
            max_deceleration_mps2=1.369,
            max_speed_ms=15.0,
            steady_state_distance_m=20.603,
        )
        with caplog.at_level(logging.WARNING):
            _loop(route, sync, car.actor, _partner(start=-18.54), 2.5, point=45.153)
        assert "did not arrive together" in caplog.text
        assert caplog.text.count("did not reach its final speed 0.0 m/s") == 1
        assert "it arrives at about 7.8 m/s" in caplog.text

    @pytest.mark.parametrize(
        ("pace", "point", "eta", "partner_speed", "card", "arrival", "target"),
        [
            # Arrived within tolerance_m (1.94 m), early and braking: the
            # ramp the run is left on aims at 0.3 m/s, not at the final
            # speed of 11.1, and it passes its point at 4.0.
            (
                12.65,
                17.41,
                8.06,
                11.45,
                {
                    "final_speed_ms": 11.08,
                    "max_acceleration_mps2": 2.117,
                    "max_deceleration_mps2": 4.129,
                    "tolerance_m": 1.94,
                },
                4.0,
                0.3,
            ),
            # The partner there first (within its 40 m), the entity 61 m
            # short on its way up to 14.9 m/s: on at that pace, it passes its
            # point at 14.9, above its final speed of 7.9.
            (
                0.0,
                77.5,
                7.27,
                10.0,
                {
                    "final_speed_ms": 7.9,
                    "max_acceleration_mps2": 3.0,
                    "max_deceleration_mps2": 3.0,
                    "partner_tolerance_m": 40.0,
                },
                14.9,
                14.9,
            ),
        ],
    )
    def test_a_final_speed_missed_off_its_ramp_names_the_ramp_it_was_left_on(
        self,
        car: _Entity,
        pace: float,
        point: float,
        eta: float,
        partner_speed: float,
        card: dict[str, float],
        arrival: float,
        target: float,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        route = RoutingAction(
            "npc1", trajectory=_line(), mode=RoutingMode.POSITION, speed=pace
        )
        sync = _arrive(
            position=CarlaWorldPose(point, 0.0, 0.0), max_speed_ms=15.0, **card
        )
        with caplog.at_level(logging.WARNING):
            _loop(
                route,
                sync,
                car.actor,
                _partner(speed=partner_speed, start=-partner_speed * eta),
                eta,
                lambda t: partner_speed,
                point=point,
            )
        assert sync.state is ActionState.COMPLETE
        final = card["final_speed_ms"]
        assert caplog.text.count(f"did not reach its final speed {final:.1f} m/s") == 1
        assert f"it arrives at about {arrival:.1f} m/s" in caplog.text
        assert f"left its run ramping to {target:.1f} m/s as it ended" in caplog.text
        assert "not over yet" not in caplog.text

    def test_an_entity_due_with_its_partner_there_first_is_not_said_early(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Floored at min_speed_ms and early at first, but its partner is
        # within its tolerance with the entity still 33.9 m short and due:
        # on at 5.7 m/s it passes its point late, so is not said early.
        route = RoutingAction(
            "npc1", trajectory=_line(), mode=RoutingMode.POSITION, speed=12.228
        )
        sync = _arrive(
            position=CarlaWorldPose(38.474, 0.0, 0.0),
            final_speed_ms=10.284,
            min_speed_ms=5.748,
            max_acceleration_mps2=2.5,
            max_deceleration_mps2=3.695,
            max_speed_ms=15.0,
            partner_tolerance_m=25.352,
            lead_time_s=1.064,
        )
        with caplog.at_level(logging.WARNING):
            _loop(
                route,
                sync,
                car.actor,
                _partner(speed=4.41, start=-4.41 * 6.143),
                1.0,
                lambda t: 4.41,
                point=38.474,
            )
        assert "did not arrive together" in caplog.text
        assert caplog.text.count("did not reach its final speed 10.3 m/s") == 1
        assert "it arrives at about 5.7 m/s" in caplog.text
        assert "arrives early" not in caplog.text

    def test_an_entity_left_stopping_short_of_its_point_is_said_to(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Its partner there first (within 32.3 m), the entity 13.2 m short
        # and braking to a stop: it stops 12.8 m short of its point, which it
        # never reaches, so does not arrive at 0 m/s.
        route = RoutingAction(
            "npc1", trajectory=_line(), mode=RoutingMode.POSITION, speed=6.373
        )
        sync = _arrive(
            position=CarlaWorldPose(23.505, 0.0, 0.0),
            final_speed_delta_ms=3.289,
            max_acceleration_mps2=2.088,
            max_deceleration_mps2=1.897,
            max_speed_ms=15.0,
            partner_tolerance_m=32.338,
            start=ArrivalStart.HOLD,
        )
        with caplog.at_level(logging.WARNING):
            run = _loop(
                route,
                sync,
                car.actor,
                _partner(speed=5.932, start=-5.932 * 8.201),
                8.0,
                lambda t: 5.932,
                point=23.505,
            )
        assert run.entity_at is None
        assert route._distance == pytest.approx(23.505 - 12.8, abs=0.05)
        assert "did not arrive together" in caplog.text
        assert caplog.text.count("did not reach its final speed 9.2 m/s") == 1
        assert "it stops about 12.8 m short of it" in caplog.text
        assert "arrives at about" not in caplog.text

    @pytest.mark.parametrize(
        ("pace", "point", "eta", "card"),
        [
            # Stopped at its point: met exactly.
            (
                10.441,
                48.456,
                6.781,
                {
                    "final_speed_ms": 0.0,
                    "max_acceleration_mps2": 3.278,
                    "max_deceleration_mps2": 4.627,
                },
            ),
            # Launched at the latest moment, its ramp up ending within a
            # tick after the point: 0.16 m/s short, inside the 0.19 its
            # 3.71 m/s² gains in a tick.
            (
                10.313,
                26.091,
                3.316,
                {
                    "final_speed_ms": 10.905,
                    "max_acceleration_mps2": 3.713,
                    "max_deceleration_mps2": 2.736,
                    "start": ArrivalStart.HOLD,
                },
            ),
            # A steady state's trim: 0.11 m/s (1 %) above its final speed.
            (
                8.913,
                27.459,
                1.118,
                {
                    "final_speed_ms": 11.111,
                    "max_acceleration_mps2": 3.25,
                    "max_deceleration_mps2": 3.491,
                    "steady_state_time_s": 0.356,
                },
            ),
            # Held at min_speed_ms and early, but at its final speed by the
            # point.
            (
                12.0,
                60.0,
                8.0,
                {
                    "final_speed_ms": 8.0,
                    "min_speed_ms": 8.0,
                    "max_deceleration_mps2": 2.0,
                },
            ),
        ],
    )
    def test_a_final_speed_met_at_the_point_is_not_warned_about(
        self,
        car: _Entity,
        pace: float,
        point: float,
        eta: float,
        card: dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        route = RoutingAction(
            "npc1", trajectory=_line(), mode=RoutingMode.POSITION, speed=pace
        )
        sync = _arrive(
            position=CarlaWorldPose(point, 0.0, 0.0), max_speed_ms=15.0, **card
        )
        with caplog.at_level(logging.WARNING):
            run = _loop(
                route,
                sync,
                car.actor,
                _partner(start=-10.0 * eta),
                eta + 2.0,
                point=point,
            )
        assert run.entity_at is not None and sync.state is ActionState.COMPLETE
        assert "final speed" not in caplog.text

    def test_a_partner_past_its_point_ends_it(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive()
        with caplog.at_level(logging.WARNING):
            _loop(route, sync, car.actor, _partner(start=5.0), 0.2)
        assert sync.state is ActionState.COMPLETE
        assert "did not arrive together" in caplog.text

    def test_a_repeating_card_times_each_run_afresh(self, car: _Entity) -> None:
        # The first run ends at once: the partner starts past its point.
        # Once the partner is back 150 m short of it, the card fires again
        # and times the entity anew, from the points it places then (#2870).
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive(once=False)
        partner = _partner(start=5.0)
        world = _Scene([car.actor, partner])
        elapsed = 0.0
        for _ in range(3):
            route.tick(world, elapsed)
            sync.tick(world, elapsed)
            elapsed += _DT
        assert sync._outcome.done
        first_pace = route._pace()
        partner.y = -150.0
        partner.vy = 10.0
        paces = []
        for _ in range(int(round(2.0 / _DT))):
            route.tick(world, elapsed)
            sync.tick(world, elapsed)
            partner.y += 10.0 * _DT
            elapsed += _DT
            paces.append(route._pace())
        assert sync.state is ActionState.RUNNING
        assert not sync._outcome.done
        assert sync._partner_y == pytest.approx(0.0)
        assert any(pace != pytest.approx(first_pace) for pace in paces)

    def test_a_standing_partner_leaves_the_pace_as_it_is(self, car: _Entity) -> None:
        car.actor.vx = car.actor.speed = 5.0
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        sync = _arrive()
        run = _loop(route, sync, car.actor, _partner(speed=0.0), 2.0, lambda t: 0.0)
        assert all(pace == pytest.approx(5.0) for _t, pace in run.paces)
        assert sync.state is ActionState.RUNNING

    def test_without_a_path_run_it_waits_saying_so(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        sync = _arrive()
        world = _Scene([car.actor, _partner()])
        with caplog.at_level(logging.WARNING):
            for k in range(5):
                sync.tick(world, k * _DT)
        assert sync.state is ActionState.RUNNING
        assert caplog.text.count("driven along no path") == 1

    def test_a_driver_run_is_not_one_to_time(self, car: _Entity) -> None:
        route = RoutingAction("npc1", trajectory=_line(), speed=5.0)
        assert route._path_position(0.0, 0.0, 0.0) is None
        assert route._path_ahead(0.0) == []

    def test_a_partner_on_the_scenario_route_is_measured_along_it(
        self, car: _Entity, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A route along CARLA +y through x = 100: route s is y + 150.
        import autoware_carla_scenario.conditions.route_progress as progress
        import autoware_carla_scenario.route.active as active

        monkeypatch.setattr(active, "scenario_route", lambda: object())
        monkeypatch.setattr(
            progress,
            "route_s_of_carla_point",
            lambda x, y, near=None: (y + 150.0, abs(x - 100.0)),
        )
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        # The partner's point given off the route, abreast of y = 0.
        sync = _arrive(partner_position=CarlaWorldPose(103.0, 0.0, 0.0))
        run = _loop(route, sync, car.actor, _partner(), 20.0)
        assert run.entity_at == pytest.approx(15.0, abs=1.5 * _DT)
        assert sync._partner_target_s == pytest.approx(150.0)

    def test_a_partner_on_a_timed_placed_run_is_measured_along_it(
        self, car: _Entity
    ) -> None:
        # The partner (npc2) replayed up CARLA +y at 10 m/s by a timed run
        # in POSITION mode: 150 m short of its point, as the ego of the other
        # closed loops, measured along the path it is placed on (#43).
        partner = _Actor(x=100.0, y=-150.0, yaw=90.0)
        partner.attributes = {"role_name": "npc2"}
        register_entity("npc2", _Entity(partner))
        try:
            replay = RoutingAction(
                "npc2",
                trajectory=Trajectory(
                    "replay",
                    [
                        TrajectoryVertex(
                            CarlaWorldPose(100.0, -150.0, 0.0, yaw=90.0),
                            TrajectoryTimeCondition(0.0),
                        ),
                        TrajectoryVertex(
                            CarlaWorldPose(100.0, 50.0, 0.0, yaw=90.0),
                            TrajectoryTimeCondition(20.0),
                        ),
                    ],
                ),
                time_reference=TrajectoryTiming(),
                mode=RoutingMode.POSITION,
            )
            route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
            sync = _arrive(partner="npc2")
            world = _Scene([car.actor, partner])
            elapsed = 0.0
            lefts: list[float] = []
            entity_at: Optional[float] = None
            for _ in range(int(round(20.0 / _DT))):
                for action in (replay, route, sync):
                    action.tick(world, elapsed)
                progress = sync._partner_progress(world, elapsed)
                assert progress is not None
                lefts.append(progress[0])
                car.actor.step(_DT, driven=False)
                partner.step(_DT, driven=False)
                elapsed += _DT
                if entity_at is None and route._distance >= 100.0 - 1e-9:
                    entity_at = elapsed
            # Its distance left shrinks as it is placed on: 50 m on at 5 s.
            assert lefts[0] == pytest.approx(150.0)
            assert lefts[100] == pytest.approx(100.0)
            assert entity_at == pytest.approx(15.0, abs=1.5 * _DT)
            assert sync.state is ActionState.COMPLETE
        finally:
            unregister_entity("npc2")


class _ClockedScene(_Scene):
    """A scene whose snapshot says the simulated time, as a walker's measured
    velocity reads it (kinematics/walker_motion.py)."""

    def __init__(self, actors: list[_Actor]) -> None:
        super().__init__(actors)
        self.seconds = 0.0

    def get_snapshot(self) -> Any:
        snapshot = super().get_snapshot()
        snapshot.timestamp.elapsed_seconds = self.seconds
        return snapshot


class _Walker(_Actor):
    """A pedestrian, at (100, -21) facing CARLA +y, its role *role*."""

    def __init__(self, role: str = "ped1") -> None:
        super().__init__(
            x=100.0, y=-21.0, yaw=90.0, speed=0.0, type_id="walker.pedestrian.0001"
        )
        self.attributes = {"role_name": role}

    def get_location(self) -> Any:
        return self.get_transform().location


class TestAWalkerPartner:
    """A pedestrian partner: one walked by CARLA's controller is placed, so
    reports standing; its speed is measured from where it moved."""

    @pytest.mark.parametrize("reported", [True, False], ids=["reported", "ai"])
    def test_it_arrives_when_a_walking_partner_does(
        self, car: _Entity, reported: bool
    ) -> None:
        route = RoutingAction(
            "npc1", trajectory=_line(), mode=RoutingMode.POSITION, speed=0.0
        )
        sync = _arrive(partner="ped1")
        walker = _Walker()
        world = _ClockedScene([car.actor, walker])
        elapsed = 0.0
        entity_at = partner_at = None
        for _ in range(int(round(20.0 / _DT))):
            world.seconds = elapsed
            route.tick(world, elapsed)
            sync.tick(world, elapsed)
            walker.y += 1.4 * _DT
            # On CARLA's controller (driver mode, entity/_walker_ai.py) it
            # reports standing while it walks.
            walker.vy = 1.4 if reported else 0.0
            elapsed += _DT
            if entity_at is None and route._distance >= 100.0 - 1e-9:
                entity_at = elapsed
            if partner_at is None and walker.y >= -1e-9:
                partner_at = elapsed
        assert partner_at == pytest.approx(15.0, abs=_DT)
        assert entity_at is not None
        assert entity_at == pytest.approx(partner_at, abs=1.5 * _DT)
        assert sync.state is ActionState.COMPLETE

    def test_a_vehicle_partner_reads_what_carla_reports(self, car: _Entity) -> None:
        sync = _arrive()
        partner = _partner(speed=7.0)
        world = _ClockedScene([car.actor, partner])
        progress = sync._partner_progress(world, 0.0)
        assert progress is not None
        assert progress[1] == pytest.approx(7.0)

    def test_a_walker_reads_standing_until_it_has_moved(self, car: _Entity) -> None:
        sync = _arrive(partner="ped1")
        walker = _Walker()
        world = _ClockedScene([car.actor, walker])
        first = sync._partner_progress(world, 0.0)
        assert first is not None and first[1] == 0.0
        walker.y += 1.4 * _DT
        world.seconds = _DT
        moved = sync._partner_progress(world, _DT)
        assert moved is not None
        assert moved[1] == pytest.approx(1.4, abs=1e-3)
        # A new run measures afresh.
        sync.reset()
        assert sync._velocities._placed == {}


class TestWherePathsCross:
    def test_it_meets_a_partner_on_a_curved_path(self) -> None:
        # The partner (npc2) turns along a quarter circle in POSITION mode at
        # 10 m/s; the entity crosses it straight along -y at x = 14, its
        # front 2 m ahead of its origin, its point 1 m to the partner's left;
        # the partner's front 2.4 m ahead of its origin.
        arc = [(-130.0, 0.0)] + _arc(0.0, -20.0, 20.0, 90.0, 0.0) + [(20.0, -120.0)]
        partner_path = Trajectory(
            "turn", [TrajectoryVertex(CarlaWorldPose(x, y, 0.0)) for x, y in arc]
        )
        crossing_path = Trajectory(
            "crossing",
            [
                TrajectoryVertex(CarlaWorldPose(14.0, 120.0, 0.0)),
                TrajectoryVertex(CarlaWorldPose(14.0, -200.0, 0.0)),
            ],
        )
        car = _Actor(x=14.0, y=120.0, yaw=-90.0)
        other = _Actor(x=-130.0, y=0.0, speed=10.0)
        other.attributes = {"role_name": "npc2"}
        register_entity("npc1", _Entity(car))
        register_entity("npc2", _Entity(other))
        try:
            mine = RoutingAction(
                "npc1", trajectory=crossing_path, mode=RoutingMode.POSITION
            )
            theirs = RoutingAction(
                "npc2", trajectory=partner_path, mode=RoutingMode.POSITION
            )
            sync = ArriveTogetherAction(
                "npc1",
                partner="npc2",
                meet=MeetingPoint.PATHS_CROSS,
                final_speed_ms=6.0,
                steady_state_time_s=2.0,
                partner_reference_ahead_m=2.4,
                across_partner_m=1.0,
                actor_reference_ahead_m=2.0,
            )
            world = _Scene([car, other])
            elapsed = 0.0
            partner_left: Optional[float] = None
            for _ in range(int(round(20.0 / _DT))):
                for action in (theirs, mine, sync):
                    action.tick(world, elapsed)
                if partner_left is None and sync._outcome.done:
                    found = theirs._path_position(
                        sync._partner_x, sync._partner_y, elapsed
                    )
                    assert found is not None
                    partner_left = found[0]
                car.step(_DT, driven=False)
                other.step(_DT, driven=False)
                elapsed += _DT
            # The crossing, on the arc at x = 14, and the partner's heading
            # there (square to the radius, turning towards -y).
            cy = -20.0 + math.sqrt(204.0)
            hx = (cy + 20.0) / 20.0
            # The entity heads (0, -1): sin θ = hx; its point 1 / sin θ on
            # along -y, then its front's 2 m back.
            u = 1.0 / hx
            assert sync._x == pytest.approx(14.0, abs=1e-6)
            assert sync._y == pytest.approx(cy - u + 2.0, abs=0.05)
            # 1 m to the partner's left, (hy, -hx), of the crossing.
            assert (sync._y - 2.0 - cy) * -hx == pytest.approx(1.0, abs=0.05)
            # The partner's point: 2.4 m back along the arc (towards 90°).
            angle = math.atan2(cy + 20.0, 14.0) + 2.4 / 20.0
            assert sync._partner_x == pytest.approx(20.0 * math.cos(angle), abs=0.05)
            assert sync._partner_y == pytest.approx(
                -20.0 + 20.0 * math.sin(angle), abs=0.05
            )
            # Together: as the entity reaches its point, so does the partner.
            assert partner_left is not None
            assert abs(partner_left) <= 1.5 * 10.0 * _DT
        finally:
            unregister_entity("npc1")
            unregister_entity("npc2")


# ---------------------------------------------------------------------------
# Meeting by body reference points
# ---------------------------------------------------------------------------

#: The VUT (the partner): its box, and its turn -- 130 m along +x to the
#: origin, then a quarter circle of 20 m about (0, -20) to heading -y.
_VUT_LENGTH = 4.6
_VUT_WIDTH = 1.9
_ARC_STEPS = 60
_TURN = [(-130.0, 0.0)] + _arc(0.0, -20.0, 20.0, 90.0, 0.0) + [(20.0, -120.0)]
#: The target crosses straight along -y at x = 14 (CARLA: heading -90°).
_CROSS = [(14.0, 120.0), (14.0, -200.0)]


def _turn_pose(s: float) -> tuple[float, float, float, float]:
    """The VUT's true pose *s* m along :data:`_TURN`: on the line, then on
    the circle with the circle's own tangent (not the polyline's)."""
    if s <= 130.0:
        return (-130.0 + s, 0.0, 1.0, 0.0)
    step = math.radians(90.0 / _ARC_STEPS)
    chord = 2.0 * 20.0 * math.sin(step / 2.0)
    theta = math.radians(90.0) - (s - 130.0) / chord * step
    return (
        20.0 * math.cos(theta),
        -20.0 + 20.0 * math.sin(theta),
        math.sin(theta),
        -math.cos(theta),
    )


def _cross_pose(s: float) -> tuple[float, float, float, float]:
    return (14.0, 120.0 - s, 0.0, -1.0)


def _impact(pct: float) -> tuple[float, float]:
    """A point on the VUT's front at *pct* % of its width from its right."""
    return (_VUT_LENGTH / 2.0, (pct / 100.0 - 0.5) * _VUT_WIDTH)


#: (the VUT's reference, the target's): a pedestrian's hip (0.1 m ahead of
#: its origin) on the front at 50, 10 and 90 %; a car's front-left corner on
#: the front centre; a car's front on the VUT's right side at 75 % of its
#: length from its front.
_REFERENCE_CASES = [
    (_impact(50.0), (0.1, 0.0)),
    (_impact(10.0), (0.1, 0.0)),
    (_impact(90.0), (0.1, 0.0)),
    (_impact(50.0), (2.3, 0.9)),
    ((_VUT_LENGTH / 2.0 - 0.75 * _VUT_LENGTH, -_VUT_WIDTH / 2.0), (2.3, 0.0)),
]


class TestSlipAngle:
    """A driven car whose origin follows a curve heads short of its tangent
    by its slip angle (its rear axle runs inside): the card poses a driven
    turning partner so, and a placed one (POSITION mode) on the tangent."""

    def test_a_driven_body_heads_short_of_the_tangent_by_its_slip(self) -> None:
        from autoware_carla_scenario.actions._path_crossing import _SmoothPath

        # A quarter circle of 8 m radius, left (from +x towards +y).
        radius, rear = 8.0, 1.6
        points = [
            (radius * math.sin(a), radius * (1.0 - math.cos(a)))
            for a in [k * (math.pi / 2) / 40 for k in range(41)]
        ]
        driven = _SmoothPath(points, rear)
        placed = _SmoothPath(points)
        s = driven.length / 2
        _x, _y, hx, hy = driven.body_pose(s)
        _x, _y, tx, ty = placed.body_pose(s)
        lag = math.atan2(tx * hy - ty * hx, tx * hx + ty * hy)
        assert lag == pytest.approx(-math.atan(rear / radius), abs=0.01)

    def test_the_meeting_moves_by_the_partner_s_slip(self) -> None:
        tangent = find_reference_meeting(_CROSS, _TURN, (0.0, 0.0), (2.3, 0.0))
        driven = find_reference_meeting(
            _CROSS, _TURN, (0.0, 0.0), (2.3, 0.0), partner_rear_axle_m=1.6
        )
        assert tangent.meets and driven.meets
        assert tangent.gap == pytest.approx(0.0, abs=1e-3)
        assert driven.gap == pytest.approx(0.0, abs=1e-3)
        # The front point of a car heading short of a right turn's tangent
        # lies outside (left of) the tangent-headed one's.
        assert driven.partner_along != pytest.approx(tangent.partner_along, abs=0.05)

    def test_only_a_placed_run_places_its_entity(self) -> None:
        path = Trajectory(
            "line", [TrajectoryVertex(CarlaWorldPose(x, 0.0, 0.0)) for x in (0.0, 50.0)]
        )
        placed = RoutingAction("npc1", trajectory=path, mode=RoutingMode.POSITION)
        driven = RoutingAction("npc1", trajectory=path, mode=RoutingMode.FOLLOW)
        assert placed._places_its_entity()
        assert not driven._places_its_entity()


class TestReferencePoints:
    @pytest.mark.parametrize(("partner_ref", "actor_ref"), _REFERENCE_CASES)
    def test_the_points_meet_on_a_turning_partner(
        self, partner_ref: tuple[float, float], actor_ref: tuple[float, float]
    ) -> None:
        meeting = find_reference_meeting(_CROSS, _TURN, actor_ref, partner_ref)
        assert meeting.meets
        theirs = body_point(_turn_pose(meeting.partner_along), partner_ref)
        mine = body_point(_cross_pose(meeting.along), actor_ref)
        assert math.dist(theirs, mine) <= 0.01
        assert (meeting.x, meeting.y) == pytest.approx(mine, abs=1e-6)

    def test_a_body_point_is_forward_and_left(self) -> None:
        # CARLA is left-handed (y to the right seen from above): heading +y
        # has its left at +x, heading +x its left at -y.
        assert body_point((0.0, 0.0, 0.0, 1.0), (2.0, 1.0)) == (1.0, 2.0)
        assert body_point((0.0, 0.0, 1.0, 0.0), (2.0, 1.0)) == (2.0, -1.0)

    @pytest.mark.parametrize(
        ("angle", "across"), [(90.0, 0.6), (90.0, -0.9), (60.0, 0.0), (-45.0, 0.0)]
    )
    def test_straight_paths_meet_as_where_the_paths_cross(
        self, angle: float, across: float
    ) -> None:
        # Square crossings with an across offset, oblique ones without: the
        # offsets of meet=paths_cross are then exact, and the two agree.
        angle_rad = math.radians(angle)
        start = (50.0 - 40.0 * math.cos(angle_rad), -40.0 * math.sin(angle_rad))
        path = _ray(*start, angle)
        partner_path = _ray(-20.0, 0.0, 0.0)
        crossing = find_crossing(path, partner_path)
        old_along = crossing.along + meeting_offset(crossing, across) - 2.0
        old_partner = crossing.partner_along - 2.4
        meeting = find_reference_meeting(path, partner_path, (2.0, 0.0), (2.4, across))
        assert meeting.along == pytest.approx(old_along, abs=1e-6)
        assert meeting.partner_along == pytest.approx(old_partner, abs=1e-6)

    def test_an_oblique_crossing_off_centre_is_the_protocols(self) -> None:
        # At 60° with the impact 0.6 m left: paths_cross put the partner
        # u cos θ off (u = 0.6 / sin θ; here the target comes from the
        # VUT's left, so the VUT's point is reached that much earlier).
        path = _ray(50.0 - 20.0, -40.0 * math.sin(math.radians(60.0)), 60.0)
        partner_path = _ray(-20.0, 0.0, 0.0)
        meeting = find_reference_meeting(path, partner_path, (2.0, 0.0), (2.4, 0.6))
        crossing = find_crossing(path, partner_path)
        u = 0.6 / math.sin(math.radians(60.0))
        assert meeting.partner_along == pytest.approx(
            crossing.partner_along - 2.4 - u * 0.5, abs=1e-6
        )

    def test_points_that_never_meet_meet_where_closest(self) -> None:
        meeting = find_reference_meeting(
            _ray(0.0, 10.0, 0.0), _ray(0.0, 0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
        )
        assert not meeting.meets and meeting.gap == pytest.approx(10.0)

    @pytest.mark.parametrize(("partner_ref", "actor_ref"), _REFERENCE_CASES)
    def test_together_on_a_turning_partner_at_a_constant_speed(
        self, partner_ref: tuple[float, float], actor_ref: tuple[float, float]
    ) -> None:
        # The VUT (npc2) turns at 10 m/s in POSITION mode; the target crosses
        # at x = 14, timed by the card.  As the target reaches its point, the
        # two reference points coincide.
        partner_path = Trajectory(
            "turn", [TrajectoryVertex(CarlaWorldPose(x, y, 0.0)) for x, y in _TURN]
        )
        crossing_path = Trajectory(
            "crossing",
            [TrajectoryVertex(CarlaWorldPose(x, y, 0.0)) for x, y in _CROSS],
        )
        car = _Actor(x=14.0, y=120.0, yaw=-90.0)
        other = _Actor(x=-130.0, y=0.0, speed=10.0)
        other.attributes = {"role_name": "npc2"}
        register_entity("npc1", _Entity(car))
        register_entity("npc2", _Entity(other))
        try:
            mine = RoutingAction(
                "npc1", trajectory=crossing_path, mode=RoutingMode.POSITION
            )
            theirs = RoutingAction(
                "npc2", trajectory=partner_path, mode=RoutingMode.POSITION
            )
            sync = ArriveTogetherAction(
                "npc1",
                partner="npc2",
                meet=MeetingPoint.REFERENCE_POINTS,
                final_speed_ms=4.0,
                steady_state_time_s=2.0,
                start=ArrivalStart.HOLD,
                max_acceleration_mps2=2.0,
                partner_reference=partner_ref,
                actor_reference=actor_ref,
            )
            world = _Scene([car, other])
            elapsed = 0.0
            target: Optional[float] = None
            arrived: Optional[tuple[float, float]] = None
            for _ in range(int(round(20.0 / _DT))):
                before = (mine._distance, theirs._distance)
                for action in (theirs, mine, sync):
                    action.tick(world, elapsed)
                if target is None and sync._placed:
                    found = mine._path_position(sync._x, sync._y, elapsed)
                    assert found is not None
                    target = before[0] + found[0]
                after = (mine._distance, theirs._distance)
                if (
                    arrived is None
                    and target is not None
                    and before[0] < target <= after[0]
                ):
                    f = (target - before[0]) / (after[0] - before[0])
                    arrived = (target, before[1] + f * (after[1] - before[1]))
                car.step(_DT, driven=False)
                other.step(_DT, driven=False)
                elapsed += _DT
            assert arrived is not None
            along, partner_along = arrived
            theirs_point = body_point(_turn_pose(partner_along), partner_ref)
            mine_point = body_point(_cross_pose(along), actor_ref)
            assert math.dist(theirs_point, mine_point) <= 0.01
        finally:
            unregister_entity("npc1")
            unregister_entity("npc2")


# ---------------------------------------------------------------------------
# The document: spec, builder, validator
# ---------------------------------------------------------------------------

_ROWS = [[100.0, 200.0, None], [110.0, 200.0, None], [400.0, 200.0, None]]


def _document(card: dict[str, Any], routing: Optional[dict[str, Any]] = None):
    params = {
        "path_source": "vertices",
        "vertices": _ROWS,
        "time_domain": "none",
        "mode": "position",
    }
    params.update(routing or {})
    return ScenarioDocument(
        id="s",
        # As long as the timeout card, which would otherwise end the run
        # before the document's own timeout (a warning, #3834).
        timeout_seconds=20.0,
        entities=[
            Entity(id="ego", kind="ego", spawn=SpawnSpec(lanelet_id=1)),
            Entity(id="cross", kind="vehicle", spawn=SpawnSpec(lanelet_id=2)),
        ],
        actions=[
            ActionNode(
                id="cross_drive",
                type="routing",
                actor="cross",
                phase="pre_tick",
                params=params,
            ),
            ActionNode(
                id="cross_sync",
                type="arrive_together",
                actor="cross",
                params=card,
            ),
        ],
        assertions=Assertions.model_validate(
            {
                "pass": [
                    ConditionNode(type="elapsed_time", params={"duration_seconds": 9.0})
                ],
                "fail": [
                    ConditionNode(type="timeout", params={"timeout_seconds": 20.0})
                ],
            }
        ),
    )


def _issues(document: ScenarioDocument) -> tuple[list[str], list[str]]:
    report = validate_document(document)
    return (
        [f"{i.path}: {i.message}" for i in report.errors],
        [f"{i.path}: {i.message}" for i in report.warnings],
    )


def _built(document: ScenarioDocument) -> Any:
    compiled = compile_document(document)
    (card,) = [a for a in compiled.actions if a.node.id == "cross_sync"]
    return instantiate_action(card, BuildContext(scenario=None))


_CROSSING = {"meet": "paths_cross"}


class TestSpec:
    def test_the_card_is_registered(self) -> None:
        spec = registry.get_action_spec("arrive_together")
        assert spec is not None
        assert spec.title == "Arrive Together"
        assert spec.actor_kinds == ("vehicle", "pedestrian")
        names = [f.name for f in spec.fields]
        for name in (
            "partner",
            "meet",
            "position",
            "partner_position",
            "final_speed_ms",
            "steady_state_time_s",
            "steady_state_distance_m",
            "lead_time_s",
            "tolerance_m",
            "partner_tolerance_m",
            "max_acceleration_mps2",
            "min_speed_ms",
            "across_partner_m",
        ):
            assert name in names
        assert {o.value for o in spec.fields[1].options} == {
            m.value for m in MeetingPoint
        }

    def test_a_lead_time_builds_and_takes_an_expression(self) -> None:
        built = _built(_document({**_CROSSING, "lead_time_s": -1.5}))
        assert built._lead_time == -1.5
        assert _built(_document(_CROSSING))._lead_time == 0.0
        errors, _warnings = _issues(
            _document({**_CROSSING, "lead_time_s": "${0.5 * 2}"})
        )
        assert not [e for e in errors if "lead_time_s" in e]
        errors, _warnings = _issues(_document({**_CROSSING, "lead_time_s": "soon"}))
        assert [e for e in errors if "lead_time_s" in e]

    def test_it_builds_where_the_paths_cross(self) -> None:
        document = _document(
            {
                **_CROSSING,
                "final_speed_ms": 8.33,
                "steady_state_time_s": 3.5,
                "max_acceleration_mps2": 2.0,
                "across_partner_m": 0.45,
                "partner_reference_ahead_m": 2.4,
            }
        )
        errors, warnings = _issues(document)
        assert errors == [] and warnings == [
            "actions[1].meet: Where the paths cross (or reference points "
            "meet), the ego's path is the scenario route; without a route "
            "search it is taken as straight ahead of the ego."
        ]
        action = _built(document)
        assert isinstance(action, ArriveTogetherAction)
        assert action.partner == "Ego"
        assert action._meet is MeetingPoint.PATHS_CROSS
        assert action._at is None and action._partner_at is None
        assert action._final_speed == 8.33 and action._steady_time == 3.5
        assert action._across == 0.45 and action._partner_ahead == 2.4

    def test_it_builds_where_reference_points_meet(self) -> None:
        document = _document(
            {
                "meet": "reference_points",
                "partner_reference": {"x": 2.3, "y": -0.38},
                "actor_reference": {"x": 0.1},
                "final_speed_ms": 1.39,
                "start": "hold",
            }
        )
        errors, _ = _issues(document)
        assert errors == []
        action = _built(document)
        assert action._meet is MeetingPoint.REFERENCE_POINTS
        assert action._partner_reference == (2.3, -0.38)
        assert action._actor_reference == (0.1, 0.0)
        assert action._start is ArrivalStart.HOLD
        unset = _built(_document({"meet": "reference_points"}))
        assert unset._partner_reference == (0.0, 0.0)

    def test_a_least_speed_builds(self) -> None:
        document = _document(
            {**_CROSSING, "final_speed_ms": 14.0, "min_speed_ms": 14.0}
        )
        errors, _ = _issues(document)
        assert errors == []
        assert _built(document)._min_speed == 14.0
        assert _built(_document(_CROSSING))._min_speed == 0.0

    def test_it_builds_at_lanelet_positions(self) -> None:
        document = _document(
            {
                "lanelet_id": 2,
                "s": 10.0,
                "partner_lanelet_id": 1,
                "partner_s": 30.0,
                "final_speed_factor": 0.5,
                "steady_state_distance_m": 10.0,
            }
        )
        errors, _ = _issues(document)
        assert errors == []
        action = _built(document)
        assert action._at is not None and action._partner_at is not None
        assert action._final_factor == 0.5 and action._steady_distance == 10.0


class TestValidator:
    def test_positions_are_needed_unless_found(self) -> None:
        errors, _ = _issues(_document({}))
        assert any("actions[1].position" in e and "its point" in e for e in errors)
        assert any("actions[1].partner_position" in e for e in errors)

    @pytest.mark.parametrize(
        ("card", "match"),
        [
            ({"final_speed_ms": 5.0, "final_speed_factor": 1.0}, "one final speed"),
            (
                {
                    "final_speed_ms": 5.0,
                    "steady_state_time_s": 1.0,
                    "steady_state_distance_m": 5.0,
                },
                "not both",
            ),
            ({"steady_state_time_s": 3.5}, "give a final speed"),
            ({"final_speed_ms": 40.0}, "above the max speed"),
            ({"min_speed_ms": 31.0}, "min speed 31 m/s is above the max speed"),
            (
                {"final_speed_ms": 5.0, "min_speed_ms": 6.0},
                "min speed 6 m/s is above the final speed",
            ),
            ({"partner": "cross"}, "with itself"),
            ({"partner": "nobody"}, "unknown entity"),
        ],
    )
    def test_inconsistent_fields_are_errors(
        self, card: dict[str, Any], match: str
    ) -> None:
        errors, _ = _issues(_document({**_CROSSING, **card}))
        assert any(match in e for e in errors), errors

    def test_a_route_pose_needs_a_route_search(self) -> None:
        errors, _ = _issues(
            _document(
                {
                    "position": "lane anchor=junction:0:entry ds=-5",
                    "partner_position": "lane anchor=junction:0:entry",
                }
            )
        )
        assert any(
            e.startswith("actions[1].position") and "no route search" in e
            for e in errors
        )

    def test_an_entity_no_paced_path_drives_is_a_warning(self) -> None:
        _, warnings = _issues(_document(_CROSSING, {"mode": "driver"}))
        assert any(
            w.startswith("actions[1].actor") and "Arrive Together" in w
            for w in warnings
        )

    def test_reference_points_are_read_only_where_they_meet(self) -> None:
        reference = {"partner_reference": {"x": 2.3, "y": 0.5}}
        _, warnings = _issues(_document({**_CROSSING, **reference}))
        assert any("actions[1].partner_reference" in w for w in warnings)
        errors, warnings = _issues(
            _document(
                {
                    "meet": "reference_points",
                    "across_partner_m": 0.5,
                    **reference,
                }
            )
        )
        assert errors == []
        assert any("actions[1].across_partner_m" in w for w in warnings)
        assert not any("partner_reference" in w for w in warnings)

    def test_a_reference_point_is_a_record_of_numbers(self) -> None:
        errors, _ = _issues(
            _document({"meet": "reference_points", "partner_reference": [1, 2]})
        )
        assert any("must be a record" in e for e in errors)
        errors, warnings = _issues(
            _document(
                {
                    "meet": "reference_points",
                    "actor_reference": {"x": "front", "z": 1.0},
                }
            )
        )
        assert any("actions[1].actor_reference.x" in e for e in errors)
        assert any("actions[1].actor_reference" in w and "z" in w for w in warnings)

    def test_unread_fields_are_warnings(self) -> None:
        _, warnings = _issues(
            _document(
                {
                    "lanelet_id": 2,
                    "partner_lanelet_id": 1,
                    "across_partner_m": 1.0,
                }
            )
        )
        assert any("actions[1].across_partner_m" in w for w in warnings)
        _, warnings = _issues(_document({**_CROSSING, "lanelet_id": 2}))
        assert any("actions[1].position" in w and "not read" in w for w in warnings)


@pytest.mark.parametrize("scenario_id", ["cccscp_like", "cpna_like", "cpta_like"])
def test_the_documented_scenarios_are_valid_documents(scenario_id: str) -> None:
    """docs/logical_scenarios.md's Arrive Together examples validate and
    compile, without a warning."""
    import yaml

    docs = Path(__file__).resolve().parents[2] / "docs" / "logical_scenarios.md"
    blocks = docs.read_text(encoding="utf-8").split("```yaml\n")[1:]
    (block,) = [b.split("```", 1)[0] for b in blocks if f"id: {scenario_id}\n" in b]
    document = ScenarioDocument.model_validate(yaml.safe_load(block))
    report = validate_document(document)
    assert report.ok, report.errors
    assert not report.warnings, report.warnings
    compile_document(document)


class TestOnTheScenarioRoute:
    """On the synthetic crossroads of ``test_route_positions``: the ego on
    the route straight through the junction (CARLA y = 1.75, heading +x),
    a car crossing from its right along the S road's northbound lane (CARLA
    x = 1.75, heading -y), the paths crossing at (1.75, 1.75), route s
    71.75."""

    @pytest.mark.usefixtures("loaded")
    def test_the_ego_route_crosses_a_crossing_path(self) -> None:
        from autoware_carla_scenario import RouteCrossingPose

        crossing = Trajectory(
            "crossing",
            [
                TrajectoryVertex(
                    RouteCrossingPose(approach="right", turn="straight", distance=d)
                )
                for d in (-40.0, 40.0)
            ],
        )
        car = _Actor(x=1.75, y=50.0, yaw=-90.0)
        ego = _Actor(x=-70.0, y=1.75, yaw=0.0, speed=8.0)
        ego.attributes = {"role_name": "ego"}
        register_entity("npc1", _Entity(car))
        try:
            route = RoutingAction(
                "npc1", trajectory=crossing, mode=RoutingMode.POSITION
            )
            sync = ArriveTogetherAction(
                "npc1",
                meet=MeetingPoint.PATHS_CROSS,
                final_speed_ms=8.0,
                steady_state_time_s=2.0,
                partner_reference_ahead_m=2.4,
                across_partner_m=0.5,
                actor_reference_ahead_m=2.0,
            )
            world = _Scene([car, ego])
            elapsed = 0.0
            ego_left: Optional[float] = None
            for _ in range(int(round(12.0 / _DT))):
                route.tick(world, elapsed)
                sync.tick(world, elapsed)
                if ego_left is None and sync._outcome.done:
                    ego_left = sync._partner_x - ego.x
                car.step(_DT, driven=False)
                ego.x += 8.0 * _DT
                elapsed += _DT
        finally:
            unregister_entity("npc1")
        # The ego's front reaches the crossing: its origin 2.4 m short.
        assert (sync._partner_x, sync._partner_y) == pytest.approx(
            (1.75 - 2.4, 1.75), abs=0.05
        )
        assert sync._partner_target_s == pytest.approx(71.75 - 2.4, abs=0.05)
        # The car's point 0.5 m to the ego's left (CARLA -y), its front 2 m
        # ahead of its origin.
        assert (sync._x, sync._y) == pytest.approx((1.75, 1.75 - 0.5 + 2.0), abs=0.05)
        assert ego_left is not None
        assert abs(ego_left) <= 1.5 * 8.0 * _DT
