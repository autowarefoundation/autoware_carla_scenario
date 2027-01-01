# SPDX-License-Identifier: Apache-2.0
"""The policy's contract with the driver service.

Mostly about the shape of what it returns.  The service silently discards
plan waypoints at or before ``time_now_us`` and the controller coasts on a
plan shorter than two points, so a policy can be doing excellent planning and
still drive badly by getting the envelope wrong -- and nothing else in the
suite would notice.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from carla_driver_interface.driver import DriveContext, SessionState, TurnIndicator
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

from stl_driver.config import Limits, STLDriverConfig, config_from_mapping
from stl_driver.policy import FALLBACK_ACTOR_SIZE_M, EgoPolicy, road_user_kind
from tests.conftest import curved_route, made_up_ego, straight_route

TIME_NOW_US = 1_700_000_000_000_000
CONFIG = STLDriverConfig()


@pytest.fixture(scope="module")
def policy() -> EgoPolicy:
    driver = EgoPolicy()
    driver.on_session_start(SessionState(uuid="s", seed=0, scene_id="t", cameras={}))
    return driver


def context(
    *,
    route: np.ndarray | None = None,
    speed_mps: float = 6.0,
    accel_mps2: float = 0.0,
    renderer_data: CarlaRendererData | None = None,
    time_now_us: int = TIME_NOW_US,
    uuid: str = "s",
) -> DriveContext:
    session = SessionState(uuid=uuid, seed=0, scene_id="t", cameras={})
    if route is not None:
        session.route_waypoints_in_rig = np.asarray(route, dtype=np.float64)
    session.ego_trajectory = Trajectory([time_now_us], [Pose.identity()])
    session.dynamic_states = [
        DynamicState(
            linear_velocity=Vec3(x=speed_mps, y=0.0, z=0.0),
            linear_acceleration=Vec3(x=accel_mps2, y=0.0, z=0.0),
        )
    ]
    return DriveContext(
        session=session,
        time_now_us=time_now_us,
        time_query_us=time_now_us + 100_000,
        renderer_data=renderer_data,
    )


def memory(policy: EgoPolicy, uuid: str) -> dict[str, Any]:
    """What session ``uuid`` carries between steps, as the core holds it."""
    return json.loads(policy._memory(uuid).memory())


def anchored(policy: EgoPolicy, uuid: str, reading: float, time_now_us: int) -> float:
    """The acceleration session ``uuid``'s next plan is anchored at, given
    ``reading``: a step with no route yet, which anchors and plans nothing."""
    policy.drive(context(route=None, accel_mps2=reading, time_now_us=time_now_us, uuid=uuid))
    return memory(policy, uuid)["anchor_accel_mps2"]


def fresh(policy: EgoPolicy, uuid: str) -> str:
    """``uuid`` started afresh, as a runtime starts a session."""
    policy.on_session_start(SessionState(uuid=uuid, seed=0, scene_id="t", cameras={}))
    return uuid


# ---------------------------------------------------------------------------
# The plan envelope the service requires
# ---------------------------------------------------------------------------


def test_the_plan_has_enough_points_for_the_controller(policy):
    """Below two points the runtime's tracker coasts with the brake on."""
    result = policy.drive(context(route=straight_route()))
    assert len(result.trajectory_in_rig) >= 2


def test_every_plan_timestamp_is_strictly_after_now(policy):
    """The service drops anything at or before `time_now_us`, silently."""
    result = policy.drive(context(route=straight_route()))
    assert all(ts > TIME_NOW_US for ts in result.trajectory_in_rig.timestamps_us)


def test_plan_timestamps_strictly_increase(policy):
    """`Trajectory.append` rejects a non-increasing stamp outright."""
    stamps = policy.drive(context(route=straight_route())).trajectory_in_rig.timestamps_us
    assert all(later > earlier for earlier, later in zip(stamps, stamps[1:], strict=False))


def test_the_plan_spans_the_configured_horizon(policy):
    result = policy.drive(context(route=straight_route()))
    stamps = result.trajectory_in_rig.timestamps_us
    span_s = (stamps[-1] - TIME_NOW_US) / 1e6
    assert span_s == pytest.approx(policy.config.horizon.duration_s, abs=0.05)


def test_the_plan_is_long_enough_for_the_pure_pursuit_lookahead(policy):
    """The tracker looks 4-20 m ahead; a shorter plan clamps to its own end."""
    result = policy.drive(context(route=straight_route(), speed_mps=8.0))
    positions = result.trajectory_in_rig.positions
    length = float(np.sum(np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1)))
    assert length > 20.0


def test_the_plan_starts_near_the_vehicle_not_at_the_route_origin(policy):
    """The plan is in the rig frame, anchored on where we are."""
    result = policy.drive(context(route=straight_route(), speed_mps=6.0))
    first = result.trajectory_in_rig.positions[0]
    assert np.linalg.norm(first[:2]) < 2.0


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def test_every_rule_is_reported_as_a_debug_scalar(policy):
    """The channel that makes the behaviour explainable after the fact."""
    result = policy.drive(context(route=straight_route()))
    for name in policy.rules.names:
        assert f"stl_rule_{name}" in result.debug_scalars
    assert "stl_robustness" in result.debug_scalars


@pytest.mark.parametrize("posted_mps", [5.0, 30.0])
def test_the_target_speed_scalar_is_the_target_not_the_plan_s_mean(policy, posted_mps):
    """`target_speed_mps` is what the rules aim for: min(cruise, posted limit).

    It used to report the chosen plan's mean speed under that name, which from
    6 m/s under a 5 m/s limit read as a target above the limit. The mean is
    still reported, as `plan_mean_speed_mps`.
    """
    data = CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_NONE,
        ego_traffic_light_distance_m=-1.0,
        speed_limit_mps=posted_mps,
    )
    result = policy.drive(context(route=straight_route(), speed_mps=6.0, renderer_data=data))
    scalars = result.debug_scalars
    expected = min(policy.config.cruise_speed_mps, posted_mps)
    assert scalars["target_speed_mps"] == pytest.approx(expected)
    assert scalars["target_speed_mps"] == pytest.approx(policy.config.target_speed_mps(posted_mps))
    assert np.isfinite(scalars["plan_mean_speed_mps"])


def plan_speeds(result) -> np.ndarray:
    """The plan's speed between successive points, m/s."""
    plan = result.trajectory_in_rig
    steps = np.linalg.norm(np.diff(plan.positions[:, :2], axis=0), axis=1)
    return steps / (np.diff(np.asarray(plan.timestamps_us, dtype=np.float64)) / 1e6)


@pytest.mark.parametrize(
    ("posted_mps", "velocity_limit_mps"),
    [(5.0, None), (20.0, 2.0), (20.0, 0.0)],
    ids=["posted_limit", "velocity_limit", "stop_request"],
)
def test_a_target_below_the_current_speed_is_planned_down_to(posted_mps, velocity_limit_mps):
    """At 12 m/s under a lower target the plan slows down (#3625).

    `speed_limit` used to be judged from t = 0, whose speed no plan can
    change, and saturated like any soft rule: the plan held 12 m/s throughout.
    """
    driver = EgoPolicy()
    driver.on_session_start(session("over"))
    data = CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_NONE,
        ego_traffic_light_distance_m=-1.0,
        speed_limit_mps=posted_mps,
    )
    if velocity_limit_mps is not None:
        data.velocity_limit_mps = velocity_limit_mps
    result = driver.drive(
        context(route=straight_route(), speed_mps=12.0, renderer_data=data, uuid="over")
    )
    speeds = plan_speeds(result)
    assert result.debug_scalars["stl_fallback"] == 0.0
    assert speeds.max() < 12.0 + 0.1
    assert speeds[-1] < 8.0


def test_alternatives_are_reported_for_inspection(policy):
    result = policy.drive(context(route=straight_route()))
    assert len(result.sampled_trajectories_in_rig) == (
        policy.config.optimizer.n_reported_candidates
    )
    assert all(len(t) >= 2 for t in result.sampled_trajectories_in_rig)


# ---------------------------------------------------------------------------
# Degenerate inputs
# ---------------------------------------------------------------------------


def test_no_route_yields_a_hold_plan_rather_than_an_error(policy):
    """The route has simply not arrived yet; this is not a failure."""
    result = policy.drive(context(route=None))
    assert result.debug_scalars["stl_no_route"] == 1.0
    assert len(result.trajectory_in_rig) >= 2


def test_a_degenerate_route_does_not_fail_the_rollout(policy):
    """An exception from `drive` fails the whole rollout upstream."""
    result = policy.drive(context(route=np.zeros((6, 3))))
    assert result.debug_scalars["stl_bad_route"] == 1.0
    assert len(result.trajectory_in_rig) >= 2


def test_no_renderer_data_is_handled(policy):
    """`renderer_data` is absent under an upstream alpasim runtime."""
    result = policy.drive(context(route=straight_route(), renderer_data=None))
    assert "stl_robustness" in result.debug_scalars


def test_a_curved_route_is_planned_on(policy):
    result = policy.drive(context(route=curved_route(radius_m=40.0), speed_mps=6.0))
    positions = result.trajectory_in_rig.positions
    assert np.abs(positions[:, 1]).max() > 0.5  # it actually turns


# ---------------------------------------------------------------------------
# Sensor noise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("measured", [-40.0, 40.0, float("nan"), float("inf")])
def test_an_implausible_measured_acceleration_is_confined(policy, measured):
    """CARLA finite-differences velocity, so this reading is noisy.

    The plan's profile is anchored on it, which makes the opening jerk the
    difference between the first knot and this number. Left unbounded, a
    sensor transient puts `comfort` out of reach of every candidate and the
    policy brakes for no reason.
    """
    result = policy.drive(context(route=straight_route(), accel_mps2=measured))
    assert np.isfinite(result.debug_scalars["stl_robustness"])
    assert result.debug_scalars["stl_rule_comfort"] > -5.0


def test_the_acceleration_clamp_keeps_ordinary_readings_intact(policy):
    # Each as at the start of a session: nothing to rate-limit it from.
    for reading in (1.2, -3.0):
        assert anchored(policy, fresh(policy, "clamp"), reading, TIME_NOW_US) == pytest.approx(
            reading
        )
    # A reading that is no number anchors that step at 0 and is not kept.
    assert anchored(policy, fresh(policy, "clamp"), float("nan"), TIME_NOW_US) is None


def test_the_anchor_moves_no_faster_than_the_vehicle_could(policy):
    """What the ride feels is the change, and nothing else was bounding it.

    Each plan is jerk-limited inside itself, so nothing within one is harsh.
    What the vehicle gets is the first step of a new plan every 100 ms, and
    consecutive plans agree only as well as their anchors do. CARLA's
    acceleration is a finite difference of velocity: measured over a drive it
    moved by up to 5.9 m/s^2 between steps -- 59 m/s^3 against a comfort bound
    of 4 -- and the commanded acceleration followed it at a correlation of
    0.99, exceeding the bound on 42% of steps while every rule read as
    satisfied.
    """
    limits = CONFIG.limits
    step = limits.plan_jerk_limit() * CONFIG.horizon.step_s
    period_us = int(round(CONFIG.horizon.step_s * 1e6))
    clock = iter(range(TIME_NOW_US, TIME_NOW_US + 1000 * period_us, period_us))

    uuid = fresh(policy, "ramp")
    settled = anchored(policy, uuid, 0.0, next(clock))
    assert settled == pytest.approx(0.0)

    # A reading that jumps the whole envelope in one step is not acceleration.
    jumped = anchored(policy, uuid, -3.9, next(clock))
    assert jumped == pytest.approx(-step, abs=1e-6)

    # But a real change is followed, at the rate a real vehicle would make it.
    for _ in range(40):
        following = anchored(policy, uuid, -3.9, next(clock))
    assert following == pytest.approx(-3.9, abs=0.05)

    # And the ramp never exceeds what the plan itself may command.
    uuid = fresh(policy, "ramp")
    previous = anchored(policy, uuid, 0.0, next(clock))
    for reading in (3.0, -3.0, 3.0, -3.0):
        for _ in range(3):
            current = anchored(policy, uuid, reading, next(clock))
            assert abs(current - previous) <= step + 1e-6
            previous = current


@pytest.mark.parametrize("period_s", [0.05, 0.1, 0.2, 0.5])
def test_the_anchor_rate_limit_covers_the_time_since_the_last_step(policy, period_s):
    """`driver.policy_timestep_s` is any multiple of 0.05 s, not always 0.1 s.

    Scaling the jerk limit by the horizon step instead let the anchor lag at
    half the limit at a 0.2 s period and allowed twice the jerk at 0.05 s.
    """
    jerk = CONFIG.limits.plan_jerk_limit()
    period_us = int(round(period_s * 1e6))
    uuid = fresh(policy, "period")
    assert anchored(policy, uuid, 0.0, TIME_NOW_US) == pytest.approx(0.0)
    assert anchored(policy, uuid, -3.9, TIME_NOW_US + period_us) == pytest.approx(
        -jerk * period_s, abs=1e-6
    )
    assert memory(policy, uuid)["anchor_time_us"] == TIME_NOW_US + period_us


@pytest.mark.parametrize(
    "elapsed_us, interval_s",
    [
        (0, CONFIG.horizon.step_s),  # the same step again
        (-100_000, CONFIG.horizon.step_s),  # time ran backwards
        (5_000_000, 1.0),  # a long pause is capped
    ],
)
def test_an_implausible_interval_falls_back_or_is_capped(policy, elapsed_us, interval_s):
    jerk = CONFIG.limits.plan_jerk_limit()
    uuid = fresh(policy, "interval")
    anchored(policy, uuid, 0.0, TIME_NOW_US)
    assert anchored(policy, uuid, -3.9, TIME_NOW_US + elapsed_us) == pytest.approx(
        max(-3.9, -jerk * interval_s), abs=1e-6
    )


def test_without_a_previous_time_the_anchor_moves_one_horizon_step(policy):
    """A memory restored without a time (`set_memory`) rate-limits over one
    horizon step, the nominal policy period."""
    jerk = CONFIG.limits.plan_jerk_limit()
    uuid = fresh(policy, "untimed")
    anchored(policy, uuid, 0.0, TIME_NOW_US)
    carried = memory(policy, uuid)
    carried["anchor_time_us"] = None
    policy._memory(uuid).set_memory(json.dumps(carried))
    assert anchored(policy, uuid, -3.9, TIME_NOW_US + 500_000) == pytest.approx(
        -jerk * CONFIG.horizon.step_s, abs=1e-6
    )


def test_drive_rate_limits_over_the_step_time_and_a_new_session_forgets_it():
    driver = EgoPolicy()
    jerk = driver.config.limits.plan_jerk_limit()
    driver.on_session_start(session("timed"))
    driver.drive(context(accel_mps2=0.0, uuid="timed"))  # no route: still anchors
    assert memory(driver, "timed")["anchor_time_us"] == TIME_NOW_US

    driver.drive(context(accel_mps2=-3.9, time_now_us=TIME_NOW_US + 200_000, uuid="timed"))
    assert memory(driver, "timed")["anchor_accel_mps2"] == pytest.approx(-jerk * 0.2, abs=1e-6)

    # A new episode on the same uuid starts with no anchor and no time.
    driver.on_session_start(session("timed"))
    carried = memory(driver, "timed")
    assert carried["anchor_time_us"] is None and carried["anchor_accel_mps2"] is None


# ---------------------------------------------------------------------------
# Traffic lights, end to end through the policy
# ---------------------------------------------------------------------------


def red_light(distance_m: float) -> CarlaRendererData:
    return CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_RED,
        ego_traffic_light_distance_m=distance_m,
        speed_limit_mps=13.9,
    )


def test_a_red_light_just_ahead_does_not_deadlock_the_policy(policy):
    """The failure seen against real CARLA, at the level it surfaced.

    Stopped a metre short of the line, every plan that moves violates
    `stop_on_red`; if the required stop station sits behind the vehicle then
    even standing still does, the fallback latches, and the vehicle never
    moves again.
    """
    result = policy.drive(
        context(route=straight_route(), speed_mps=0.0, renderer_data=red_light(1.0))
    )
    assert result.debug_scalars["stl_rule_stop_on_red"] >= 0.0
    assert result.debug_scalars["stl_fallback"] == 0.0


def test_a_line_already_crossed_lets_the_policy_move_on(policy):
    """With the fixed runtime the distance goes negative once past the line."""
    result = policy.drive(
        context(route=straight_route(), speed_mps=2.0, renderer_data=red_light(-1.5))
    )
    assert result.debug_scalars["light_active"] == 0.0
    assert result.debug_scalars["stl_fallback"] == 0.0


def test_a_distant_red_light_still_governs(policy):
    result = policy.drive(
        context(route=straight_route(), speed_mps=6.0, renderer_data=red_light(40.0))
    )
    assert result.debug_scalars["light_active"] == 1.0


# ---------------------------------------------------------------------------
# A route that starts ahead of the ego (#1141)
# ---------------------------------------------------------------------------

#: How far ahead of the rig a route walked from the actor's centre starts.
LEAD_M = 1.4


def route_ahead_of_the_ego() -> np.ndarray:
    route = straight_route()
    route[:, 0] += LEAD_M
    return route


def test_the_red_light_stop_is_measured_from_the_ego_not_the_route_start(policy):
    """The light is 10 m ahead of the rig: the rule must hold the rear axle
    ``ego_front_m`` short of it (its front at the line), not 1.4 m further on. From rest, the
    plan goes no further than that."""
    result = policy.drive(
        context(route=route_ahead_of_the_ego(), speed_mps=0.0, renderer_data=red_light(10.0))
    )
    stop = 10.0 - CONFIG.limits.ego_front_m()
    assert result.trajectory_in_rig.positions[:, 0].max() <= stop + 0.05
    assert result.debug_scalars["stl_rule_stop_on_red"] >= 0.0


def test_a_plan_at_rest_starts_at_the_ego(policy):
    result = policy.drive(
        context(route=route_ahead_of_the_ego(), speed_mps=0.0, renderer_data=red_light(10.0))
    )
    assert np.linalg.norm(result.trajectory_in_rig.positions[0, :2]) < 0.3


def stopped_car_ahead(x_m: float) -> CarlaRendererData:
    return CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_NONE,
        ego_traffic_light_distance_m=-1.0,
        speed_limit_mps=13.9,
        actors=[
            CarlaActorState(
                track_id="a",
                type_id="vehicle.tesla.model3",
                pose_local_to_aabb=PoseProto(
                    vec=Vec3(x=x_m, y=0.0, z=0.0),
                    quat=QuatProto(w=1.0, x=0.0, y=0.0, z=0.0),
                ),
                aabb=AABB(size_x=4.5, size_y=2.0, size_z=1.6),
                dynamic_state=DynamicState(linear_velocity=Vec3(x=0.0, y=0.0, z=0.0)),
            )
        ],
    )


@pytest.mark.parametrize("speed_mps", [2.0, 3.0])
def test_an_emergency_stop_starts_at_the_ego(policy, speed_mps):
    """A car stopped 5 m ahead leaves no plan that keeps clear, so the policy
    brakes. With the route starting 1.4 m ahead of the rig, the table reaches
    back behind the ego; the stop is laid out from the ego's station, not
    from the table's first point, which would put every pose behind it."""
    result = policy.drive(
        context(
            route=route_ahead_of_the_ego(),
            speed_mps=speed_mps,
            renderer_data=stopped_car_ahead(5.0),
        )
    )
    assert result.debug_scalars["stl_fallback"] == 1.0
    # And which hard rule summoned it.
    assert result.debug_scalars["stl_fallback_rule_collision_free"] == 1.0
    positions = result.trajectory_in_rig.positions
    dt = CONFIG.horizon.step_s
    first_step = speed_mps * dt - 0.5 * CONFIG.limits.emergency_decel_mps2 * dt**2
    assert positions[0, 0] == pytest.approx(first_step, abs=1e-6)
    assert np.all(np.diff(positions[:, 0]) >= 0.0)
    assert positions[-1, 0] == pytest.approx(
        speed_mps**2 / (2.0 * CONFIG.limits.emergency_decel_mps2), abs=speed_mps * dt
    )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_it_is_constructible_with_a_cruise_speed_or_without():
    """`--policy-arg cruise_speed_mps=...` upstream, or nothing."""
    assert EgoPolicy().config.cruise_speed_mps == STLDriverConfig().cruise_speed_mps
    assert EgoPolicy(cruise_speed_mps=5.0).config.cruise_speed_mps == 5.0


@pytest.mark.parametrize("speed", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
def test_a_cruise_speed_that_is_not_finite_and_positive_is_refused(speed):
    """NaN and inf pass a bare `<= 0` check, and every drive then fails in
    `frenet.build_route_table` instead of at construction."""
    with pytest.raises(ValueError, match="cruise_speed_mps must be positive"):
        STLDriverConfig(cruise_speed_mps=speed)
    with pytest.raises(ValueError, match="cruise_speed_mps must be positive"):
        EgoPolicy(cruise_speed_mps=speed)


@pytest.mark.parametrize("magnitude", [float("nan"), float("inf")])
def test_a_gate_magnitude_that_is_not_finite_is_refused(magnitude):
    """NaN compares false against `ego_front_m` and would slip through."""
    with pytest.raises(ValueError, match="gate_magnitude_m must be finite"):
        Limits(gate_magnitude_m=magnitude)


def test_an_explicit_config_is_respected():
    config = STLDriverConfig(cruise_speed_mps=11.0)
    assert EgoPolicy(config=config).config.cruise_speed_mps == 11.0
    # And an explicit speed still wins over the config's.
    assert EgoPolicy(cruise_speed_mps=4.0, config=config).config.cruise_speed_mps == 4.0


def test_it_loads_by_the_spec_a_scenario_names():
    """`driver.policy=stl_driver.policy:warmed_up_policy` in autoware_carla_scenario
    (and `carla-driver-interface serve --policy` upstream) loads it this way."""
    from carla_driver_interface.policies import load_policy

    policy = load_policy("stl_driver.policy:warmed_up_policy", cruise_speed_mps=5.0)
    assert isinstance(policy, EgoPolicy)
    assert policy.config.cruise_speed_mps == 5.0
    for spec in ("stl_driver.policy:EgoPolicy", "stl_driver.policy:warmed_up_policy"):
        loaded = load_policy(spec)
        assert len(loaded.drive(context(route=straight_route())).trajectory_in_rig) >= 2


def test_a_new_session_clears_the_warm_start(policy):
    policy.drive(context(route=straight_route()))
    assert memory(policy, "s")["warm_start"] is not None
    policy.on_session_start(SessionState(uuid="s", seed=1, scene_id="t", cameras={}))
    assert memory(policy, "s")["warm_start"] is None


# ---------------------------------------------------------------------------
# Concurrent sessions on one policy (#1158)
#
# The driver service serves every session on one policy, `stl-driver serve`
# with eight workers. Step-to-step state is the rollout's, not the policy's.
# ---------------------------------------------------------------------------


def session(uuid: str) -> SessionState:
    return SessionState(uuid=uuid, seed=0, scene_id="t", cameras={})


def test_interleaved_sessions_keep_their_own_acceleration_anchor(policy):
    """A cruising rollout must not be anchored at another one's braking."""
    policy.on_session_start(session("anchor-a"))
    policy.on_session_start(session("anchor-b"))
    for step in range(20):
        braking = anchored(policy, "anchor-a", -2.5, TIME_NOW_US + step * 100_000)
    assert braking == pytest.approx(-2.5)

    # B's first reading is its own, within the envelope: nothing to rate-limit
    # it from, as at the start of any session.
    assert anchored(policy, "anchor-b", 1.0, TIME_NOW_US) == pytest.approx(1.0)
    # And A carries on from where it was, not from B.
    assert anchored(policy, "anchor-a", -2.5, TIME_NOW_US + 2_100_000) == pytest.approx(-2.5)


def test_interleaved_drives_keep_their_own_warm_start_and_light(policy):
    policy.on_session_start(session("drive-a"))
    policy.on_session_start(session("drive-b"))

    policy.drive(
        context(
            route=straight_route(), speed_mps=6.0, renderer_data=red_light(40.0), uuid="drive-a"
        )
    )
    held = memory(policy, "drive-a")
    assert held["light"] is not None and held["light"]["active"]
    assert held["warm_start"] is not None
    # B has not driven: it starts as a fresh session does, A's state unseen.
    blank = memory(policy, "drive-b")
    assert blank["warm_start"] is None
    assert blank["light"] is None
    assert blank["anchor_accel_mps2"] is None

    policy.drive(context(route=straight_route(), speed_mps=3.0, uuid="drive-b"))
    other = memory(policy, "drive-b")
    assert other["light"] is not None and not other["light"]["active"]
    assert other["warm_start"] is not None
    # B's step changed nothing of A's.
    assert memory(policy, "drive-a") == held


def test_closing_or_starting_one_session_leaves_the_other_alone(policy):
    policy.on_session_start(session("keep"))
    policy.drive(
        context(
            route=straight_route(),
            speed_mps=6.0,
            accel_mps2=-1.0,
            renderer_data=red_light(40.0),
            uuid="keep",
        )
    )
    kept = policy._memory("keep")
    before = memory(policy, "keep")
    assert all(before[key] is not None for key in ("warm_start", "anchor_accel_mps2", "light"))

    policy.on_session_start(session("other"))
    policy.drive(context(route=straight_route(), accel_mps2=1.0, uuid="other"))
    policy.on_session_close(session("other"))
    assert "other" not in policy._rollouts

    assert policy._memory("keep") is kept
    assert memory(policy, "keep") == before


def test_closing_a_session_forgets_it_and_the_memory_is_bounded():
    driver = EgoPolicy()
    driver.max_remembered_rollouts = 3
    for index in range(5):
        driver.on_session_start(session(f"never-closed-{index}"))
    # The least recently driven go first.
    assert list(driver._rollouts) == [f"never-closed-{index}" for index in (2, 3, 4)]
    driver._memory("never-closed-2")  # driving one makes it the most recent
    driver.on_session_start(session("newest"))
    assert list(driver._rollouts) == ["never-closed-4", "never-closed-2", "newest"]

    driver.on_session_close(session("newest"))
    driver.on_session_close(session("unknown"))  # closing twice is harmless
    assert list(driver._rollouts) == ["never-closed-4", "never-closed-2"]


def test_sessions_on_concurrent_threads_follow_their_own_readings(policy):
    """The service drives sessions from concurrent gRPC handler threads."""
    import threading

    readings = {f"thread-{index}": value for index, value in enumerate((-3.0, -1.0, 0.5, 1.5))}
    for uuid in readings:
        policy.on_session_start(session(uuid))
    barrier = threading.Barrier(len(readings))
    failures: list[str] = []

    def run(uuid: str, reading: float) -> None:
        barrier.wait()
        previous = None
        for step in range(200):
            now = anchored(policy, uuid, reading, TIME_NOW_US + step * 100_000)
            if previous is None:
                if now != pytest.approx(reading):
                    failures.append(f"{uuid}: first anchor {now} != {reading}")
            elif abs(now - previous) > 1e-9:
                failures.append(f"{uuid}: anchor moved {previous} -> {now}")
            previous = now
            # And planned steps in between, which hold the driver longest.
            if step % 20 == 0:
                policy.drive(
                    context(
                        route=straight_route(),
                        accel_mps2=reading,
                        time_now_us=TIME_NOW_US + step * 100_000 + 1,
                        uuid=uuid,
                    )
                )
                previous = memory(policy, uuid)["anchor_accel_mps2"]

    threads = [threading.Thread(target=run, args=item) for item in readings.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures, failures[:5]


# Through the public interface only: what a runtime sees of another session's
# rollout is the plan it is sent back. The default config has no time budget,
# so a step's plan is a function of its inputs and of its own session's memory
# alone -- the same steps on a fresh policy must give the same plans.


def assert_same_plan(actual, expected) -> None:
    np.testing.assert_allclose(
        actual.trajectory_in_rig.positions,
        expected.trajectory_in_rig.positions,
        rtol=0.0,
        atol=1e-9,
    )
    assert actual.debug_scalars["light_active"] == expected.debug_scalars["light_active"]


def braking_at_a_red_light(uuid: str, accel_mps2: float = -2.5) -> DriveContext:
    return context(
        route=straight_route(),
        speed_mps=6.0,
        accel_mps2=accel_mps2,
        renderer_data=red_light(40.0),
        uuid=uuid,
    )


def cruising(uuid: str, accel_mps2: float = 1.0) -> DriveContext:
    return context(route=straight_route(), speed_mps=6.0, accel_mps2=accel_mps2, uuid=uuid)


def test_a_session_plans_its_first_step_as_if_it_were_alone():
    """A cruising ego is not planned from another ego's braking (#1158)."""
    alone = EgoPolicy()
    alone.on_session_start(session("b"))
    expected = alone.drive(cruising("b"))

    shared = EgoPolicy()
    shared.on_session_start(session("a"))
    shared.on_session_start(session("b"))
    for _ in range(10):
        shared.drive(braking_at_a_red_light("a"))
    assert_same_plan(shared.drive(cruising("b")), expected)


def test_another_session_starting_and_closing_does_not_reset_a_rollout():
    """A rollout's next plan is the one it would have made alone (#1158)."""
    # The second reading jumps the envelope: alone, the anchor follows it at
    # the rate a vehicle could, from the first step's anchor.
    alone = EgoPolicy()
    alone.on_session_start(session("a"))
    alone.drive(braking_at_a_red_light("a", accel_mps2=0.0))
    expected = alone.drive(braking_at_a_red_light("a", accel_mps2=-3.9))

    shared = EgoPolicy()
    shared.on_session_start(session("a"))
    shared.drive(braking_at_a_red_light("a", accel_mps2=0.0))
    shared.on_session_start(session("b"))
    shared.drive(cruising("b", accel_mps2=1.5))
    shared.on_session_close(session("b"))
    assert_same_plan(shared.drive(braking_at_a_red_light("a", accel_mps2=-3.9)), expected)


def test_a_restarted_session_plans_as_a_new_one():
    """Closing and starting a session again forgets everything it carried."""
    fresh = EgoPolicy()
    fresh.on_session_start(session("s"))
    expected = fresh.drive(cruising("s", accel_mps2=-3.0))

    restarted = EgoPolicy()
    restarted.on_session_start(session("s"))
    for _ in range(5):
        restarted.drive(braking_at_a_red_light("s", accel_mps2=1.5))
    restarted.on_session_close(session("s"))
    restarted.on_session_start(session("s"))
    assert_same_plan(restarted.drive(cruising("s", accel_mps2=-3.0)), expected)


def test_actors_reach_the_policy(policy):
    """A sanity check that the perception path is wired into the step."""
    data = CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_NONE,
        ego_traffic_light_distance_m=-1.0,
        speed_limit_mps=13.9,
        actors=[
            CarlaActorState(
                track_id="a",
                type_id="vehicle.tesla.model3",
                pose_local_to_aabb=PoseProto(
                    vec=Vec3(x=25.0, y=0.0, z=0.0),
                    quat=QuatProto(w=1.0, x=0.0, y=0.0, z=0.0),
                ),
                aabb=AABB(size_x=4.5, size_y=2.0, size_z=1.6),
                dynamic_state=DynamicState(linear_velocity=Vec3(x=0.0, y=0.0, z=0.0)),
            )
        ],
    )
    result = policy.drive(context(route=straight_route(), renderer_data=data))
    assert result.debug_scalars["n_actor_discs"] >= 2.0
    assert result.debug_scalars["min_clearance_m"] < 50.0


@pytest.mark.road_users_checked
def test_a_road_user_of_a_kind_with_no_bounds_refuses_the_step():
    """RSS keeps the ego safe from what another road user may do within the
    scenario's bounds, which the driver has none of its own of: a car in
    view with none given for vehicles refuses the step, naming the setting;
    given them, it is driven."""
    data = CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_NONE,
        ego_traffic_light_distance_m=-1.0,
        speed_limit_mps=13.9,
        actors=[
            CarlaActorState(
                track_id="a",
                type_id="vehicle.tesla.model3",
                pose_local_to_aabb=PoseProto(
                    vec=Vec3(x=25.0, y=0.0, z=0.0),
                    quat=QuatProto(w=1.0, x=0.0, y=0.0, z=0.0),
                ),
                aabb=AABB(size_x=4.5, size_y=2.0, size_z=1.6),
                dynamic_state=DynamicState(linear_velocity=Vec3(x=0.0, y=0.0, z=0.0)),
            )
        ],
    )
    with pytest.raises(ValueError, match="vehicle_lateral_speed_max_mps"):
        EgoPolicy().drive(context(route=straight_route(), renderer_data=data))
    bounded = EgoPolicy(
        config={"road_users": {"vehicle_lateral_speed_max_mps": 1.8, "vehicle_decel_max_mps2": 6.0}}
    )
    result = bounded.drive(context(route=straight_route(), renderer_data=data))
    assert result.debug_scalars["n_actor_discs"] >= 2.0


@pytest.mark.road_users_checked
def test_a_prop_in_view_needs_no_bounds():
    """A prop (`static.prop.*`) does not move: the step is driven with no
    bounds given for any road user, and it is still an obstacle in the way."""
    data = CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_NONE,
        ego_traffic_light_distance_m=-1.0,
        speed_limit_mps=13.9,
        actors=[
            CarlaActorState(
                track_id="cone",
                type_id="static.prop.constructioncone",
                pose_local_to_aabb=PoseProto(
                    vec=Vec3(x=25.0, y=0.0, z=0.0),
                    quat=QuatProto(w=1.0, x=0.0, y=0.0, z=0.0),
                ),
                aabb=AABB(size_x=0.4, size_y=0.4, size_z=0.7),
                dynamic_state=DynamicState(linear_velocity=Vec3(x=0.0, y=0.0, z=0.0)),
            )
        ],
    )
    result = EgoPolicy().drive(context(route=straight_route(), renderer_data=data))
    assert result.debug_scalars["n_actor_discs"] >= 1.0
    assert road_user_kind({"static_object": True}) == "static"


def test_a_failed_warm_up_is_logged_not_swallowed(caplog):
    """It must not stop a session starting, but it used to vanish without a
    trace -- and whatever broke it breaks the first step too."""
    driver = EgoPolicy(config=made_up_ego(STLDriverConfig()))

    def broken():
        raise RuntimeError("warm-up broke (simulated)")

    driver._new_driver = broken  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger="stl_driver.policy"):
        driver.warm_up()
    assert "warm-up failed" in caplog.text
    assert "warm-up broke (simulated)" in caplog.text


def test_a_policy_with_no_vehicle_has_nothing_to_warm_up(caplog):
    """Its config gives no ego's turning -- a session lends it -- and a driver
    drives only an ego whose turning is given (the core refuses one that is
    not), so the warm-up is skipped, and says why."""
    driver = EgoPolicy()
    with caplog.at_level(logging.INFO, logger="stl_driver.policy"):
        driver.warm_up()
    assert "no warm-up" in caplog.text
    assert "steering is not given" in caplog.text
    assert "warm-up failed" not in caplog.text


def test_a_route_published_short_ends_where_it_ends(policy):
    """A route published shorter than `Limits.route_ends_within_m` is one that
    stops: the plan stops before its end (`stop_at_route_end`)."""
    result = policy.drive(context(route=straight_route(length_m=20.0), speed_mps=6.0))
    assert result.trajectory_in_rig.positions[:, 0].max() <= 20.0 + 1e-6
    assert result.debug_scalars["stl_rule_stop_at_route_end"] >= 0.0


def test_custom_rules_are_driven_by():
    """The README's promise: `EgoPolicy(rules=RuleSet(my_build_rules(config)))`."""
    from stl_driver.rules import RuleSet, build_rules
    from stl_driver.stl import Always, Col, Rule, column

    def my_build_rules(config: STLDriverConfig) -> tuple[Rule, ...]:
        crawl = Rule(
            "crawl",
            Always(column("speed", Col.SPEED) < 2.0),
            weight=50.0,
            margin=0.5,
            description="Never above 2 m/s.",
        )
        return (*build_rules(config), crawl)

    custom = EgoPolicy(rules=RuleSet(my_build_rules(CONFIG)))
    result = custom.drive(context(route=straight_route(), speed_mps=1.0))
    assert "stl_rule_crawl" in result.debug_scalars
    assert result.debug_scalars["plan_mean_speed_mps"] < 2.5


def test_a_rule_that_does_not_fit_the_horizon_is_refused_at_construction():
    from stl_driver.rules import RuleSet
    from stl_driver.stl import Always, Col, Rule, column

    late = Rule("late", Always(column("speed", Col.SPEED) > 0.0, interval=[0, 400]), 1.0, 1.0)
    with pytest.raises(ValueError, match="late"):
        EgoPolicy(rules=RuleSet([late]))


# ---------------------------------------------------------------------------
# Non-finite inputs (#3626)
# ---------------------------------------------------------------------------


def _set_actor_reading(actor: CarlaActorState, field: str, value: float) -> None:
    if field == "position":
        actor.pose_local_to_aabb.vec.x = value
    elif field == "quat_xyzw":
        actor.pose_local_to_aabb.quat.w = value
    elif field == "velocity_mps":
        actor.dynamic_state.linear_velocity.y = value
    else:
        actor.aabb.size_y = value


def scene_with_a_broken_actor(field: str, value: float) -> CarlaRendererData:
    """A stopped car 30 m ahead, and a second actor with one reading broken."""
    data = stopped_car_ahead(30.0)
    broken = CarlaActorState()
    broken.CopyFrom(data.actors[0])
    broken.track_id = "broken"
    broken.pose_local_to_aabb.vec.x = 12.0
    _set_actor_reading(broken, field, value)
    data.actors.append(broken)
    return data


#: 1e39 is finite as a float64 but beyond float32's range: the protocol's
#: fields are float32, so it reads back infinite.
NON_FINITE = [float("nan"), float("inf"), float("-inf"), 1e39]


@pytest.mark.parametrize("value", NON_FINITE)
def test_an_actor_with_a_non_finite_position_is_dropped(policy, caplog, value):
    """It used to be written as a bare NaN/Infinity token the core refused,
    failing the whole step; the rest of the scene is planned as without it."""
    expected = policy.drive(
        context(
            route=straight_route(), renderer_data=stopped_car_ahead(30.0), uuid=fresh(policy, "f")
        )
    )
    with caplog.at_level(logging.WARNING, logger="stl_driver.policy"):
        policy._actor_readings = type(policy._actor_readings)()
        actual = policy.drive(
            context(
                route=straight_route(),
                renderer_data=scene_with_a_broken_actor("position", value),
                uuid=fresh(policy, "f"),
            )
        )
    assert_same_plan(actual, expected)
    assert actual.debug_scalars["n_actor_discs"] == expected.debug_scalars["n_actor_discs"]
    assert "'broken' (vehicle.tesla.model3) dropped: position" in caplog.text


@pytest.mark.parametrize(
    ("field", "substitute", "logged"),
    [
        # The broken actor is a copy of the stopped car: zero velocity.
        ("velocity_mps", 0.0, "read as zero"),
        # `_set_actor_reading` breaks the width, size_y.
        ("size_m", FALLBACK_ACTOR_SIZE_M[1], "read as [4.5, 2.2]"),
    ],
)
@pytest.mark.parametrize("value", NON_FINITE)
def test_an_actor_with_a_non_finite_velocity_or_size_is_kept(
    policy, caplog, field, substitute, logged, value
):
    """Its position is known, so it stays an obstacle: a parked car with a
    broken velocity reading must not vanish from in front of the ego."""
    expected = policy.drive(
        context(
            route=straight_route(),
            renderer_data=scene_with_a_broken_actor(field, substitute),
            uuid=fresh(policy, "kept"),
        )
    )
    without = policy.drive(
        context(
            route=straight_route(),
            renderer_data=stopped_car_ahead(30.0),
            uuid=fresh(policy, "kept"),
        )
    )
    with caplog.at_level(logging.WARNING, logger="stl_driver.policy"):
        policy._actor_readings = type(policy._actor_readings)()
        actual = policy.drive(
            context(
                route=straight_route(),
                renderer_data=scene_with_a_broken_actor(field, value),
                uuid=fresh(policy, "kept"),
            )
        )
    assert_same_plan(actual, expected)
    assert actual.debug_scalars["n_actor_discs"] > without.debug_scalars["n_actor_discs"]
    assert f"'broken' (vehicle.tesla.model3) {field}" in caplog.text
    assert logged in caplog.text


def test_a_non_finite_velocity_is_read_as_zero_and_a_size_component_as_the_fallback():
    from stl_driver.policy import _actor

    data = scene_with_a_broken_actor("velocity_mps", float("nan"))
    broken = data.actors[1]
    broken.dynamic_state.linear_velocity.x = 3.0
    broken.aabb.size_x = float("inf")
    notes: list[str] = []
    converted = _actor(broken, notes)
    assert converted is not None
    # One bad component leaves the direction unknown: the whole vector is zero.
    assert converted["velocity_mps"] == [0.0, 0.0, 0.0]
    # A finite component is kept as reported.
    assert converted["size_m"] == [FALLBACK_ACTOR_SIZE_M[0], 2.0]
    assert len(notes) == 2


@pytest.mark.parametrize("value", NON_FINITE)
def test_an_actor_with_a_non_finite_quaternion_is_kept_with_any_heading(policy, caplog, value):
    """Its position is known, so it stays an obstacle, as a square the
    diagonal of its size wide: it covers the actor whatever way it faces."""
    without = policy.drive(
        context(
            route=straight_route(), renderer_data=stopped_car_ahead(30.0), uuid=fresh(policy, "q")
        )
    )
    intact = policy.drive(
        context(
            route=straight_route(),
            renderer_data=scene_with_a_broken_actor("quat_xyzw", 1.0),
            uuid=fresh(policy, "q"),
        )
    )
    with caplog.at_level(logging.WARNING, logger="stl_driver.policy"):
        policy._actor_readings = type(policy._actor_readings)()
        actual = policy.drive(
            context(
                route=straight_route(),
                renderer_data=scene_with_a_broken_actor("quat_xyzw", value),
                uuid=fresh(policy, "q"),
            )
        )
    assert actual.debug_scalars["n_actor_discs"] > without.debug_scalars["n_actor_discs"]
    # The square is larger than the box it stands in for: at least as many discs.
    assert actual.debug_scalars["n_actor_discs"] >= intact.debug_scalars["n_actor_discs"]
    assert "'broken' (vehicle.tesla.model3) quat_xyzw" in caplog.text
    assert "read as the identity" in caplog.text


@pytest.mark.parametrize("size_y", [2.0, float("nan")])
def test_the_square_for_an_unknown_heading_covers_the_box_at_any_heading(size_y):
    from stl_driver.policy import _actor

    data = scene_with_a_broken_actor("quat_xyzw", float("nan"))
    broken = data.actors[1]
    broken.aabb.size_y = size_y
    notes: list[str] = []
    converted = _actor(broken, notes)
    assert converted is not None
    assert converted["pose"]["quat_xyzw"] == [0.0, 0.0, 0.0, 1.0]
    # Any size fallback comes first: the square is built from the size used.
    length = 4.5
    width = 2.0 if size_y == 2.0 else FALLBACK_ACTOR_SIZE_M[1]
    side = converted["size_m"][0]
    assert converted["size_m"] == [side, side]
    assert side == pytest.approx(np.hypot(length, width))
    corners = np.array([[sx * length / 2, sy * width / 2] for sx in (-1, 1) for sy in (-1, 1)])
    for yaw in np.linspace(0.0, 2.0 * np.pi, 73):
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        assert np.all(np.abs(corners @ rotation.T) <= side / 2 + 1e-9)
    assert len(notes) == (1 if size_y == 2.0 else 2)


def _parked_car(map_yaw_deg: float, quat_w: float) -> tuple[Pose, CarlaRendererData]:
    """The ego facing ``map_yaw_deg`` in the local frame, and a car stopped
    just ahead, off the centre of the lane and along it, with ``quat_w`` as
    its quaternion's ``w`` (1 is the identity, along the map's x-axis)."""
    yaw = math.radians(map_yaw_deg)
    ego = Pose(np.zeros(3), np.array([0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]))
    data = stopped_car_ahead(0.0)
    car = data.actors[0]
    ahead, left = CONFIG.limits.ego_front_m() + 4.0 + 2.25, 0.9
    car.pose_local_to_aabb.vec.x = ahead * math.cos(yaw) - left * math.sin(yaw)
    car.pose_local_to_aabb.vec.y = ahead * math.sin(yaw) + left * math.cos(yaw)
    car.pose_local_to_aabb.quat.w = quat_w
    return ego, data


def _passing_after_the_wait(policy: EgoPolicy, map_yaw_deg: float, quat_w: float) -> float:
    ego, data = _parked_car(map_yaw_deg, quat_w)
    uuid = fresh(policy, f"parked-{map_yaw_deg}-{quat_w}")
    for step in range(round((CONFIG.passing.wait_s + 0.5) / 0.1) + 1):
        now_us = TIME_NOW_US + step * 100_000
        ctx = context(
            route=straight_route(),
            speed_mps=0.0,
            renderer_data=data,
            time_now_us=now_us,
            uuid=uuid,
        )
        ctx.session.ego_trajectory = Trajectory([now_us], [ego])
        result = policy.drive(ctx)
    return result.debug_scalars["passing"]


@pytest.mark.parametrize("map_yaw_deg", [0.0, 90.0])
def test_an_actor_with_an_unknown_heading_is_never_passed_as_parked(policy, map_yaw_deg):
    """Its heading is a stand-in, so it may be stopped across the lane or
    queued in it: the ego waits behind it, however the map lies (#3630)."""
    assert _passing_after_the_wait(policy, map_yaw_deg, float("nan")) == 0.0


def test_the_same_car_with_its_heading_known_is_passed(policy):
    """The scene above is a parked car: known to lie along the lane, it is
    gone round after the wait."""
    assert _passing_after_the_wait(policy, 0.0, 1.0) == 1.0


def test_an_unknown_heading_is_flagged_to_the_core():
    from stl_driver.policy import _actor

    intact = _actor(scene_with_a_broken_actor("quat_xyzw", 1.0).actors[1])
    broken = _actor(scene_with_a_broken_actor("quat_xyzw", float("nan")).actors[1])
    assert intact is not None and broken is not None
    assert intact["heading_unknown"] is False
    assert broken["heading_unknown"] is True


def test_a_float32_reading_just_inside_its_range_is_kept():
    """Only what is not finite is dropped, not what is merely large."""
    from stl_driver.policy import _actor

    data = scene_with_a_broken_actor("velocity_mps", 3.0e38)
    notes: list[str] = []
    converted = _actor(data.actors[1], notes)
    assert converted is not None
    assert converted["velocity_mps"][1] == pytest.approx(3.0e38, rel=1e-6)
    assert notes == []


def test_non_finite_actor_readings_are_warned_of_at_a_limited_rate(policy, caplog, monkeypatch):
    """A broken actor arrives every step; the log says so once in a while,
    with how many were dropped in between."""
    from stl_driver import policy as policy_module

    clock = [1000.0]
    monkeypatch.setattr(policy_module.time, "monotonic", lambda: clock[0])
    policy._actor_readings = type(policy._actor_readings)()
    uuid = fresh(policy, "rate")
    data = scene_with_a_broken_actor("position", float("nan"))
    with caplog.at_level(logging.WARNING, logger="stl_driver.policy"):
        for _ in range(5):
            policy.drive(context(route=straight_route(), renderer_data=data, uuid=uuid))
            clock[0] += 0.1
        assert len([r for r in caplog.records if "non-finite" in r.getMessage()]) == 1
        clock[0] += policy_module.ACTOR_READING_WARNING_INTERVAL_S
        policy.drive(context(route=straight_route(), renderer_data=data, uuid=uuid))
    warnings = [r.getMessage() for r in caplog.records if "non-finite" in r.getMessage()]
    assert len(warnings) == 2
    assert warnings[0].startswith("1 non-finite actor reading(s)")
    assert warnings[1].startswith("5 non-finite actor reading(s)")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_route_waypoint_is_refused_by_name(policy, value):
    """Dropping or moving it would change the route without saying so."""
    route = straight_route()
    route[5, 1] = value
    with pytest.raises(ValueError, match=r"route waypoint 5 of \d+ is not finite"):
        policy.drive(context(route=route, uuid=fresh(policy, "route")))


@pytest.mark.parametrize("field", ["position", "quat_xyzw"])
def test_a_non_finite_anchor_is_refused_by_name(policy, field):
    ctx = context(route=straight_route(), uuid=fresh(policy, "anchor"))
    pose = Pose.identity()
    # Set after construction: `Pose` itself refuses a quaternion it cannot
    # normalise, but nothing stops a runtime's pose from holding a NaN.
    getattr(pose, field)[0] = float("nan")
    ctx.session.ego_trajectory = Trajectory([TIME_NOW_US], [pose])
    with pytest.raises(ValueError, match=rf"anchor .* {field} is not finite"):
        policy.drive(ctx)


def test_any_non_finite_number_left_fails_readably(policy, monkeypatch):
    """Should a reading slip past the checks, it is not written as a token
    the core cannot parse."""
    from stl_driver import policy as policy_module

    real = policy_module._step_input

    def leaky(*args, **kwargs):
        step = real(*args, **kwargs)
        step["speed_mps"] = float("nan")
        return step

    monkeypatch.setattr(policy_module, "_step_input", leaky)
    with pytest.raises(ValueError, match="JSON compliant"):
        policy.drive(context(route=straight_route(), uuid=fresh(policy, "leak")))


def _step_inputs(policy: EgoPolicy, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The step inputs *policy*'s core is given from here on, as JSON reads them."""
    seen: list[dict[str, Any]] = []
    real = policy._memory

    class Recording:
        def __init__(self, driver: Any) -> None:
            self._driver = driver

        def __getattr__(self, name: str) -> Any:
            return getattr(self._driver, name)

        def step(self, text: str, road: Any = None) -> str:
            seen.append(json.loads(text))
            return self._driver.step(text, road)

    monkeypatch.setattr(policy, "_memory", lambda *args: Recording(real(*args)))
    return seen


def test_the_lent_actor_range_is_given_to_the_core(monkeypatch):
    """How far the runtime reports road users (`EgoPolicy.lend_actor_range`)
    is each step's ``actor_range_m``, while it reports them (#3721): a
    session lent none, or an infinite range, gives none, and the range
    goes with the session."""
    policy = EgoPolicy()
    seen = _step_inputs(policy, monkeypatch)
    sessions = {
        uuid: SessionState(uuid=uuid, seed=0, scene_id="t", cameras={})
        for uuid in ("ranged", "unranged", "unbounded")
    }
    policy.lend_actor_range("ranged", 250.0)
    policy.lend_actor_range("unbounded", math.inf)
    for session in sessions.values():
        policy.on_session_start(session)
    report = CarlaRendererData()
    for uuid in sessions:
        policy.drive(context(route=straight_route(), renderer_data=report, uuid=uuid))
    assert [step.get("actor_range_m") for step in seen] == [250.0, None, None]
    assert policy.lent_actor_range("ranged") == 250.0
    # Without a report of the road users, there is no range to give.
    policy.drive(context(route=straight_route(), uuid="ranged"))
    assert "actor_range_m" not in seen[-1]
    policy.on_session_close(sessions["ranged"])
    assert policy.lent_actor_range("ranged") is None
    for bad in (-1.0, math.nan):
        with pytest.raises(ValueError, match="actor range must not be negative"):
            policy.lend_actor_range("ranged", bad)
    assert policy.lent_actor_range("ranged") is None


# ---------------------------------------------------------------------------
# Signalling at the usual traffic-law timings
# ---------------------------------------------------------------------------


def _across_a_junction() -> np.ndarray:
    """45 m straight, then a right turn on a 12 m radius: across a wide
    junction whose lanes run straight for 20 m before they bend."""
    straight = [[float(x), 0.0, 0.0] for x in range(0, 45, 2)]
    arc = [
        [45.0 + 12.0 * math.sin(a), -12.0 + 12.0 * math.cos(a), 0.0]
        for a in np.linspace(0.0, math.pi / 2, 20)
    ]
    out = [[57.0, -12.0 - float(d), 0.0] for d in range(2, 40, 2)]
    return np.array(straight + arc + out)


class _JunctionMap:
    """A Lanelet2 map set as ``ctx.map`` is: its file, one junction lanelet
    from x = 25 m (the junction's entry) on, round the corner."""

    format = "lanelet2"

    def __init__(self, path: Path) -> None:
        self.path = path

    def drivable_extent(self, points, headings, reach_m=20.0):
        n = len(headings)
        return np.full(n, 5.0), np.full(n, 5.0)


def _junction_osm(path: Path) -> Path:
    nodes = {1: (25.0, 2.0), 2: (60.0, 2.0), 3: (60.0, -50.0), 4: (25.0, -2.0), 5: (54.0, -50.0)}
    xml = ['<?xml version="1.0"?>', '<osm version="0.6">']
    for i, (x, y) in nodes.items():
        xml.append(
            f'<node id="{i}" lat="0" lon="0">'
            f'<tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/></node>'
        )
    xml.append('<way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/></way>')
    xml.append('<way id="11"><nd ref="4"/><nd ref="5"/></way>')
    xml.append(
        '<relation id="20"><member type="way" ref="10" role="left"/>'
        '<member type="way" ref="11" role="right"/>'
        '<tag k="type" v="lanelet"/><tag k="subtype" v="road"/>'
        '<tag k="turn_direction" v="right"/></relation>'
    )
    xml.append("</osm>")
    path.write_text("\n".join(xml))
    return path


def test_a_turn_across_a_wide_junction_is_signalled_from_30_m_before_its_entry(tmp_path):
    route = _across_a_junction()
    # Without a map the start of the bend, 45 m on, is all there is to go by.
    blind = EgoPolicy()
    assert (
        blind.drive(context(route=route, uuid="blind")).turn_indicator == TurnIndicator.NO_COMMAND
    )
    seeing = EgoPolicy()
    ctx = dataclasses.replace(
        context(route=route, uuid="seeing"), map=_JunctionMap(_junction_osm(tmp_path / "map.osm"))
    )
    assert seeing.drive(ctx).turn_indicator == TurnIndicator.ENABLE_RIGHT


def test_the_junction_entry_is_read_off_the_map_along_the_route(tmp_path):
    from stl_driver.policy import _junctions_of

    junctions = _junctions_of(str(_junction_osm(tmp_path / "map.osm")))
    route = _across_a_junction()[:, :2]
    assert junctions.span_ahead(route).entry_m == pytest.approx(24.0)
    assert junctions.span_ahead(route[13:]).entry_m == 0.0
    assert junctions.span_ahead(np.array([[0.0, 10.0], [20.0, 10.0]])) is None


def test_the_junction_exit_is_read_off_the_map_along_the_route(tmp_path):
    from stl_driver.policy import _junctions_of

    junctions = _junctions_of(str(_junction_osm(tmp_path / "map.osm")))
    route = _across_a_junction()[:, :2]
    assert junctions.span_ahead(route).exit_m > 90.0
    straight = np.array([[30.0, 0.0], [40.0, 0.0], [70.0, 0.0], [80.0, 0.0]])
    assert junctions.span_ahead(straight).exit_m == pytest.approx(40.0)


def test_a_turn_through_a_junction_is_capped_only_when_asked(tmp_path):
    road = _JunctionMap(_junction_osm(tmp_path / "map.osm"))
    route = _across_a_junction()
    ctx = dataclasses.replace(context(route=route, uuid="free"), map=road)
    free = EgoPolicy().drive(ctx)
    assert "zone_speed_limit_mps" not in free.debug_scalars
    # Braking gently, from 24 m before the entry.
    capped_policy = EgoPolicy(
        config=config_from_mapping(
            {"turning": {"speed_mps": 2.5}, "limits": {"pace_decel_mps2": 0.5}}
        )
    )
    ctx = dataclasses.replace(context(route=route, uuid="capped"), map=road)
    capped = capped_policy.drive(ctx)
    # The braking curve down to the cap is under the cruise speed here.
    assert capped.debug_scalars["zone_speed_limit_mps"] < capped.debug_scalars["target_speed_mps"]
    assert capped.debug_scalars["stl_rule_speed_limit"] < free.debug_scalars["stl_rule_speed_limit"]


def _bearing_off_osm(path: Path, turn: str) -> Path:
    """A junction 60 m long from x = 25 m: a lane straight on to x = 55 m, then
    one tagged ``turn`` bearing off 3 m to the right over 30 m (a few degrees,
    as Odaiba's lanes to the lane beside are), and a left turn branching off
    the same edge."""
    nodes = {
        1: (25.0, 2.0),
        2: (55.0, 2.0),
        3: (25.0, -2.0),
        4: (55.0, -2.0),
        5: (85.0, -1.0),
        6: (85.0, -5.0),
        7: (60.0, 30.0),
        8: (56.0, 30.0),
    }
    xml = ['<?xml version="1.0"?>', '<osm version="0.6">']
    for i, (x, y) in nodes.items():
        xml.append(
            f'<node id="{i}" lat="0" lon="0">'
            f'<tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/></node>'
        )
    ways = {10: (1, 2), 11: (3, 4), 12: (2, 5), 13: (4, 6), 14: (2, 8), 15: (4, 7)}
    for w, (a, b) in ways.items():
        xml.append(f'<way id="{w}"><nd ref="{a}"/><nd ref="{b}"/></way>')
    for rel, (left, right, tag) in {
        20: (10, 11, "straight"),
        21: (12, 13, turn),
        22: (14, 15, "left"),
    }.items():
        xml.append(
            f'<relation id="{rel}"><member type="way" ref="{left}" role="left"/>'
            f'<member type="way" ref="{right}" role="right"/>'
            '<tag k="type" v="lanelet"/><tag k="subtype" v="road"/>'
            f'<tag k="turn_direction" v="{tag}"/></relation>'
        )
    xml.append("</osm>")
    path.write_text("\n".join(xml))
    return path


def _bearing_off_route() -> np.ndarray:
    """Along the lanes of :func:`_bearing_off_osm`, on to x = 120 m."""
    points = [[float(x), 0.0, 0.0] for x in range(0, 56, 1)]
    points += [[55.0 + d, -3.0 * d / 30.0, 0.0] for d in range(1, 31)]
    points += [[85.0 + d, -3.0, 0.0] for d in range(1, 36)]
    return np.array(points)


def test_the_turn_through_a_junction_is_read_off_the_maps_tags(tmp_path):
    from stl_driver.policy import _junctions_of

    route = _bearing_off_route()[:, :2]
    right = _junctions_of(str(_bearing_off_osm(tmp_path / "right.osm", "right")))
    assert right.span_ahead(route).turn == "right"
    # From inside, too; the left turn off the same edge is not the route's.
    assert right.span_ahead(route[40:]).turn == "right"
    assert right.span_ahead(route[60:]).turn == "right"
    straight = _junctions_of(str(_bearing_off_osm(tmp_path / "straight.osm", "straight")))
    assert straight.span_ahead(route).turn == "straight"
    # A route that ends in the junction does not say how it leaves.
    assert right.span_ahead(route[:50]).turn is None


def test_a_turn_the_map_tags_is_signalled_and_capped_however_little_it_swings(tmp_path):
    route = _bearing_off_route()[10:]
    config = config_from_mapping({"turning": {"speed_mps": 2.5}})
    right = _JunctionMap(_bearing_off_osm(tmp_path / "right.osm", "right"))
    drive = EgoPolicy(config=config).drive(
        dataclasses.replace(context(route=route, uuid="right"), map=right)
    )
    assert drive.turn_indicator == TurnIndicator.ENABLE_RIGHT
    assert "zone_speed_limit_mps" in drive.debug_scalars
    straight = _JunctionMap(_bearing_off_osm(tmp_path / "straight.osm", "straight"))
    drive = EgoPolicy(config=config).drive(
        dataclasses.replace(context(route=route, uuid="straight"), map=straight)
    )
    assert drive.turn_indicator == TurnIndicator.NO_COMMAND
    assert "zone_speed_limit_mps" not in drive.debug_scalars


def test_an_ego_beside_its_route_signals_before_it_moves_across(policy):
    # The route one lane to the left: signal, and keep to the lane meanwhile.
    beside = straight_route() + np.array([0.0, 3.5, 0.0])
    uuid = fresh(policy, "beside")
    first = policy.drive(context(route=beside, uuid=uuid))
    assert first.turn_indicator == TurnIndicator.ENABLE_LEFT
    assert first.debug_scalars["lane_change_held"] == 1.0
    assert abs(first.trajectory_in_rig.poses[-1].position[1]) < 0.3
    later = policy.drive(context(route=beside, uuid=uuid, time_now_us=TIME_NOW_US + 3_100_000))
    assert "lane_change_held" not in later.debug_scalars
    assert later.trajectory_in_rig.poses[-1].position[1] > 1.5


# ---------------------------------------------------------------------------
# Stop lines no traffic light governs, read off the map set
# ---------------------------------------------------------------------------


class _LaneletMap:
    """A map set as ``ctx.map`` is, as far as its Lanelet2 map goes."""

    format = "lanelet2"

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / "lanelet2_map.osm"

    def drivable_extent(self, points, headings, reach_m=20.0):
        n = len(headings)
        return np.full(n, 5.0), np.full(n, 5.0)


#: The ego's lane (+x, y -1.75..1.75) and the oncoming one left of it.
_EGO_LANE = {"id": 1, "y": (-1.75, 1.75), "heading_rad": 0.0}
_ONCOMING_LANE = {"id": 2, "y": (1.75, 5.25), "heading_rad": math.pi}


def _line(x: float, *lanes: dict[str, Any], kind: str = "stop_sign", y=None) -> dict[str, Any]:
    """A line at ``x``, of an element of ``kind`` the ``lanes`` (the ego's
    by default) name, from ``y`` (the lanes' extent by default)."""
    lanes = lanes or (_EGO_LANE,)
    lo = min(lane["y"][0] for lane in lanes) if y is None else y[0]
    hi = max(lane["y"][1] for lane in lanes) if y is None else y[1]
    return {"kind": kind, "points": [[x, lo], [x, hi]], "lanes": [lane["id"] for lane in lanes]}


def _stop_line_map(directory: Path, lines: list[dict[str, Any]]) -> _LaneletMap:
    """A Lanelet2 map (``local_x``/``local_y``) of the lanes ``lines`` lie
    across, from x -50 to 500 each the way its heading runs, and of
    ``lines``: a stop line each, of a stop sign, a road marking, a detection
    area or a traffic light (``kind``) its lanes name."""
    nodes: list[str] = []
    ways: list[str] = []
    elements: dict[int, list[int]] = {}
    relations: list[str] = []
    ids = iter(range(100_000, 200_000))

    def way(points, **tags: str) -> int:
        refs = []
        for x, y in points:
            node = next(ids)
            nodes.append(
                f'<node id="{node}" lat="0" lon="0"><tag k="local_x" v="{x}"/>'
                f'<tag k="local_y" v="{y}"/></node>'
            )
            refs.append(f'<nd ref="{node}"/>')
        way_id = next(ids)
        body = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
        ways.append(f'<way id="{way_id}">{"".join(refs)}{body}</way>')
        return way_id

    def relation(members: list[tuple[str, int, str]], **tags: str) -> int:
        rid = next(ids)
        body = "".join(f'<member type="{t}" ref="{r}" role="{role}"/>' for t, r, role in members)
        body += "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
        relations.append(f'<relation id="{rid}">{body}</relation>')
        return rid

    lanes: dict[int, dict[str, Any]] = {}
    for entry in lines:
        line = way(entry["points"], type="stop_line")
        x, y = entry["points"][0]
        # What the element refers to: a sign, a lamp, an area's outline.
        subtype = "stop_sign" if entry["kind"] == "stop_sign" else entry["kind"]
        mark = way([[x + 1.0, y - 1.0], [x + 1.0, y - 0.5]], subtype=subtype)
        if entry["kind"] == "road_marking":
            members = [("way", line, "refers")]
        else:
            members = [("way", mark, "refers"), ("way", line, "ref_line")]
        subtype = "traffic_sign" if entry["kind"] == "stop_sign" else entry["kind"]
        element = relation(members, type="regulatory_element", subtype=subtype)
        for lane in entry["lanes"]:
            elements.setdefault(lane, []).append(element)
        for lane in (_EGO_LANE, _ONCOMING_LANE, _BACKWARD_LANE):
            if lane["id"] in entry["lanes"]:
                lanes[lane["id"]] = lane
    for key, lane in sorted(lanes.items()):
        lo, hi = lane["y"]
        if lane["heading_rad"] == 0.0:
            left, right = [[-50.0, hi], [500.0, hi]], [[-50.0, lo], [500.0, lo]]
        else:
            left, right = [[500.0, lo], [-50.0, lo]], [[500.0, hi], [-50.0, hi]]
        members = [("way", way(left), "left"), ("way", way(right), "right")]
        members += [("relation", e, "regulatory_element") for e in elements.get(key, [])]
        body = "".join(f'<member type="{t}" ref="{r}" role="{role}"/>' for t, r, role in members)
        relations.append(
            f'<relation id="{key}">{body}<tag k="type" v="lanelet"/>'
            '<tag k="subtype" v="road"/></relation>'
        )
    (directory / "lanelet2_map.osm").write_text(
        "<osm>" + "".join(nodes + ways + relations) + "</osm>", encoding="utf-8"
    )
    return _LaneletMap(directory)


#: A lane where the ego's is, running the other way.
_BACKWARD_LANE = {"id": 3, "y": (-1.75, 1.75), "heading_rad": math.pi}


def _crossings(ctx, route=None):
    from stl_driver.policy import _stop_lines_ahead

    route = straight_route() if route is None else route
    return _stop_lines_ahead(ctx, route, Pose.identity())


def test_the_stop_lines_the_route_crosses_are_read_off_the_lanelet2_map(tmp_path):
    road = _stop_line_map(tmp_path, [_line(30.0)])
    ctx = dataclasses.replace(context(route=straight_route()), map=road)
    (found,) = _crossings(ctx)
    assert found["route_m"] == pytest.approx(30.0)
    assert found["position"] == pytest.approx([30.0, 0.0])
    assert found["kind"] == "stop_sign"
    # The route given from 10 m behind the ego: 40 m from the route's first
    # point; which line is ahead of the ego is the core's to say.
    behind = straight_route() - np.array([10.0, 0.0, 0.0])
    assert _crossings(ctx, behind)[0]["route_m"] == pytest.approx(40.0)


def test_every_reader_of_the_map_shares_one_parse_of_it(tmp_path, monkeypatch):
    """The junctions, barriers, crosswalks and stop lines are read off one
    parse of the file (``lanelet2_osm.read_osm``), not one parse each."""
    from stl_driver import lanelet2_osm, policy

    road = _stop_line_map(tmp_path, [_line(30.0)])
    parsed: list[str] = []
    real = lanelet2_osm.ET.iterparse

    def counted(source, *args, **kwargs):
        parsed.append(str(source))
        return real(source, *args, **kwargs)

    monkeypatch.setattr(lanelet2_osm.ET, "iterparse", counted)
    path = str(road.path)
    policy._junctions_of(path)
    policy._barriers_of(path)
    policy._crosswalks_of(path)
    policy._stop_lines_of(path)
    assert parsed == [path]


def test_only_a_line_on_a_lanelet_the_route_runs_along_is_crossed(tmp_path):
    lines = [
        _line(50.0, kind="road_marking"),
        # The oncoming lane's, crossed where it lies across that lane only.
        _line(20.0, _ONCOMING_LANE, y=(-1.75, 5.25)),
        # Across the ego's lane, but on a lanelet running the other way.
        _line(25.0, _BACKWARD_LANE),
        # Beside the route: not crossed.
        _line(27.0, _ONCOMING_LANE),
        _line(30.0),
    ]
    ctx = dataclasses.replace(context(route=straight_route()), map=_stop_line_map(tmp_path, lines))
    found = _crossings(ctx)
    assert [(c["route_m"], c["kind"]) for c in found] == [
        (pytest.approx(30.0), "stop_sign"),
        (pytest.approx(50.0), "road_marking"),
    ]


def test_without_a_lanelet2_map_that_can_be_read_there_is_none(tmp_path, caplog):
    assert _crossings(context(route=straight_route())) == []
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "lanelet2_map.osm").write_text("<osm><node", encoding="utf-8")
    ctx = dataclasses.replace(context(route=straight_route()), map=_LaneletMap(broken))
    with caplog.at_level(logging.WARNING):
        assert _crossings(ctx) == []
        assert _crossings(ctx) == []
    assert caplog.text.count("cannot read the stop lines") == 1
    other = dataclasses.replace(ctx, map=_LaneletMap(tmp_path))
    other.map.format = "opendrive"
    assert _crossings(other) == []


def test_a_stop_line_ahead_is_stopped_at(tmp_path):
    road = _stop_line_map(tmp_path, [_line(30.0)])
    policy = EgoPolicy()
    ctx = dataclasses.replace(context(route=straight_route(), uuid="sign"), map=road)
    scalars = policy.drive(ctx).debug_scalars
    assert scalars["stop_line_active"] == 1.0
    assert scalars["stl_rule_stop_at_stop_line"] >= 0.0
    # The same road without the line: nothing to stop at.
    plain = EgoPolicy().drive(context(route=straight_route(), uuid="plain")).debug_scalars
    assert plain["stop_line_active"] == 0.0
    assert plain["plan_mean_speed_mps"] > scalars["plan_mean_speed_mps"]


@pytest.mark.parametrize("kind", ["detection_area", "traffic_light"])
def test_a_line_of_a_kind_not_stopped_at_is_none(tmp_path, kind):
    """A detection area's, which Autoware stops at only for an obstacle in
    the area (#3776), or a light's, which the wire governs."""
    road = _stop_line_map(tmp_path, [_line(30.0, kind=kind)])
    ctx = dataclasses.replace(context(route=straight_route(), uuid=kind), map=road)
    assert _crossings(ctx) == []
    assert EgoPolicy().drive(ctx).debug_scalars["stop_line_active"] == 0.0


# -- crosswalks ---------------------------------------------------------------


def _lanelet_map(
    directory: Path,
    crosswalks: list[dict[str, Any]],
    roads: list[dict[str, Any]] = (),  # type: ignore[assignment]
) -> _LaneletMap:
    """A Lanelet2 map (``local_x``/``local_y``) of ``crosswalks`` and
    ``roads``, each ``{"id", "left", "right"}`` and, for a road, any
    ``"tags"``: a road's subtype is ``road`` unless its tags say."""
    nodes: list[str] = []
    ways: list[str] = []
    relations: list[str] = []
    ids = iter(range(100_000, 200_000))

    def way(points: list[list[float]]) -> int:
        refs = []
        for x, y in points:
            node = next(ids)
            nodes.append(
                f'<node id="{node}" lat="0" lon="0"><tag k="local_x" v="{x}"/>'
                f'<tag k="local_y" v="{y}"/></node>'
            )
            refs.append(f'<nd ref="{node}"/>')
        way_id = next(ids)
        ways.append(f'<way id="{way_id}">{"".join(refs)}</way>')
        return way_id

    def relation(entry: dict[str, Any], tags: dict[str, str]) -> None:
        left, right = way(entry["left"]), way(entry["right"])
        body = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
        relations.append(
            f'<relation id="{entry["id"]}"><member type="way" ref="{left}" role="left"/>'
            f'<member type="way" ref="{right}" role="right"/>{body}</relation>'
        )

    for entry in crosswalks:
        relation(entry, {"type": "lanelet", "subtype": "crosswalk"})
    for entry in roads:
        relation(entry, {"type": "lanelet", "subtype": "road", **entry.get("tags", {})})
    (directory / "lanelet2_map.osm").write_text(
        "<osm>" + "".join(nodes + ways + relations) + "</osm>", encoding="utf-8"
    )
    return _LaneletMap(directory)


def _crosswalk(x: float, *, id: int = 1, width: float = 4.0, half: float = 8.0) -> dict[str, Any]:
    """A crosswalk from ``x`` to ``x + width`` across the road, walked from
    ``y = -half`` to ``y = +half``."""
    return {
        "id": id,
        "left": [[x, -half], [x, half]],
        "right": [[x + width, -half], [x + width, half]],
    }


def _road(lo: float, hi: float, *, id: int = 50, **tags: str) -> dict[str, Any]:
    """A road lanelet along x, from y ``lo`` to ``hi``."""
    return {
        "id": id,
        "left": [[-50.0, hi], [500.0, hi]],
        "right": [[-50.0, lo], [500.0, lo]],
        "tags": tags,
    }


def _walker(x: float, y: float, vy: float = 0.0, type_id: str = "walker.pedestrian.0001"):
    return CarlaActorState(
        track_id="p",
        type_id=type_id,
        pose_local_to_aabb=PoseProto(
            vec=Vec3(x=x, y=y, z=0.0), quat=QuatProto(w=1.0, x=0.0, y=0.0, z=0.0)
        ),
        aabb=AABB(size_x=0.5, size_y=0.5, size_z=1.8),
        dynamic_state=DynamicState(linear_velocity=Vec3(x=0.0, y=vy, z=0.0)),
    )


def _with_actors(*actors: CarlaActorState) -> CarlaRendererData:
    return CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_GREEN,
        ego_traffic_light_distance_m=40.0,
        speed_limit_mps=13.9,
        actors=list(actors),
    )


def _crosswalks(ctx, route=None):
    from stl_driver.policy import _crosswalks_ahead

    route = straight_route() if route is None else route
    return _crosswalks_ahead(ctx, route, Pose.identity())


def _yields(road, steps, uuid: str) -> list[dict[str, float]]:
    """Each step's debug scalars, ``steps`` walkers half a second apart."""
    policy = EgoPolicy()
    seen = []
    for k, walker in enumerate(steps):
        ctx = context(
            route=straight_route(),
            uuid=uuid,
            renderer_data=_with_actors(walker),
            time_now_us=TIME_NOW_US + 500_000 * k,
        )
        seen.append(policy.drive(dataclasses.replace(ctx, map=road)).debug_scalars)
    return seen


def test_the_crosswalks_the_route_crosses_are_read_off_the_lanelet2_map(tmp_path):
    road = _lanelet_map(tmp_path, [_crosswalk(60.0, id=2), _crosswalk(30.0)])
    ctx = dataclasses.replace(context(route=straight_route()), map=road)
    first, second = _crosswalks(ctx)
    assert (first["id"], second["id"]) == (1, 2)
    assert first["route_m"] == pytest.approx(30.0)
    assert first["position"] == pytest.approx([30.0, 0.0])
    assert first["ends"] == [[[30.0, -8.0], [34.0, -8.0]], [[30.0, 8.0], [34.0, 8.0]]]
    assert len(first["outline"]) == 4
    # Over no road lanelet: all of it is road.
    assert "road_ends" not in first
    assert second["route_m"] == pytest.approx(60.0)
    # Beside the route: not crossed.
    beside = tmp_path / "beside"
    beside.mkdir()
    aside = {"id": 3, "left": [[30, 5], [30, 9]], "right": [[34, 5], [34, 9]]}
    assert _crosswalks(dataclasses.replace(ctx, map=_lanelet_map(beside, [aside]))) == []


def test_a_crosswalk_crossed_askew_is_reached_where_the_front_corner_touches_it(tmp_path):
    """The SXF-WAIT-1 run on Odaiba: the far-side crosswalk of a junction
    lay 22 degrees askew of the route, and the ego, stopped with its front's
    middle short of it, stood with one front corner over it. Its near edge
    here runs from (30, -8) to (34, 8): the route enters it at x = 32, a
    front 2 m wide first touches it at y = -1, x = 31.75."""
    askew = {"id": 1, "left": [[30.0, -8.0], [34.0, 8.0]], "right": [[34.0, -8.0], [38.0, 8.0]]}
    road = _lanelet_map(tmp_path, [askew])
    ctx = dataclasses.replace(context(route=straight_route()), map=road)
    from stl_driver.policy import _crosswalks_ahead

    (centre,) = _crosswalks(ctx)
    assert centre["route_m"] == pytest.approx(32.0)
    (wide,) = _crosswalks_ahead(ctx, straight_route(), Pose.identity(), 1.0)
    assert wide["route_m"] == pytest.approx(31.75)
    assert wide["position"] == pytest.approx([32.0, 0.0])
    # Square to the route, the front reaches it where the route does.
    square = tmp_path / "square"
    square.mkdir()
    ctx = dataclasses.replace(ctx, map=_lanelet_map(square, [_crosswalk(30.0)]))
    (found,) = _crosswalks_ahead(ctx, straight_route(), Pose.identity(), 1.0)
    assert found["route_m"] == pytest.approx(30.0)


def test_without_a_readable_lanelet2_map_there_is_none(tmp_path, caplog):
    ctx = context(route=straight_route())
    assert _crosswalks(ctx) == []
    road = _lanelet_map(tmp_path, [_crosswalk(30.0)])
    road.format = "opendrive"
    assert _crosswalks(dataclasses.replace(ctx, map=road)) == []
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "lanelet2_map.osm").write_text("<osm><node", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert _crosswalks(dataclasses.replace(ctx, map=_LaneletMap(broken))) == []
    assert "cannot read the crosswalks" in caplog.text


def test_a_walker_is_read_as_a_pedestrian():
    from stl_driver.policy import _actor

    assert _actor(_walker(10.0, 0.0))["pedestrian"] is True
    assert "pedestrian" not in _actor(_walker(10.0, 0.0, type_id="vehicle.tesla.model3"))


def test_a_cyclist_or_a_motorcyclist_is_read_as_a_two_wheeler():
    """What a hook gives way to (#4325): a motorcyclist too, whom the
    crosswalk does not; a walker or a car is not one."""
    from stl_driver.policy import (
        CARLA_BICYCLE_BLUEPRINTS,
        CARLA_MOTORCYCLE_BLUEPRINTS,
        _actor,
    )

    for type_id in sorted(CARLA_BICYCLE_BLUEPRINTS | CARLA_MOTORCYCLE_BLUEPRINTS):
        assert _actor(_walker(10.0, 0.0, type_id=type_id))["two_wheeler"] is True
    for type_id in sorted(CARLA_MOTORCYCLE_BLUEPRINTS):
        assert "pedestrian" not in _actor(_walker(10.0, 0.0, type_id=type_id))
    assert "two_wheeler" not in _actor(_walker(10.0, 0.0))
    assert "two_wheeler" not in _actor(_walker(10.0, 0.0, type_id="vehicle.tesla.model3"))


def test_a_cyclist_is_given_way_to_at_a_crosswalk_as_a_pedestrian_is(tmp_path):
    """The Japanese road law puts a bicycle with pedestrians at a crosswalk
    (Road Traffic Act art. 38): one waiting at its end is waited for."""
    from stl_driver.policy import CARLA_BICYCLE_BLUEPRINTS, _actor

    for type_id in sorted(CARLA_BICYCLE_BLUEPRINTS):
        assert _actor(_walker(10.0, 0.0, type_id=type_id))["pedestrian"] is True
    assert "pedestrian" not in _actor(_walker(10.0, 0.0, type_id="vehicle.yamaha.yzf"))
    road = _lanelet_map(tmp_path, [_crosswalk(30.0)])
    ctx = context(
        route=straight_route(),
        uuid="cyclist",
        renderer_data=_with_actors(_walker(32.0, -9.0, type_id="vehicle.bh.crossbike")),
    )
    waiting = EgoPolicy().drive(dataclasses.replace(ctx, map=road)).debug_scalars
    assert waiting["crosswalk_active"] == 1.0
    assert waiting["crosswalk_pedestrians_standing"] == 1.0


def test_a_pedestrian_waiting_at_a_crosswalk_is_yielded_to(tmp_path):
    road = _lanelet_map(tmp_path, [_crosswalk(30.0)])

    def scalars(uuid: str, *actors: CarlaActorState) -> dict[str, float]:
        ctx = context(route=straight_route(), uuid=uuid, renderer_data=_with_actors(*actors))
        return EgoPolicy().drive(dataclasses.replace(ctx, map=road)).debug_scalars

    waiting = scalars("waiting", _walker(32.0, -9.0))
    assert waiting["crosswalk_active"] == 1.0
    assert waiting["crosswalk_pedestrians_standing"] == 1.0
    assert waiting["stl_rule_yield_at_crosswalk"] >= 0.0
    # Nobody there, or a vehicle on it: nothing to yield to.
    assert scalars("nobody")["crosswalk_active"] == 0.0
    car = _walker(32.0, 5.0, type_id="vehicle.tesla.model3")
    assert scalars("car", car)["crosswalk_active"] == 0.0
    # Walking away from it, beyond its end.
    assert scalars("away", _walker(32.0, -9.0, vy=-1.4))["crosswalk_active"] == 0.0
    assert (
        scalars("plain", _walker(32.0, -20.0))["plan_mean_speed_mps"]
        > (waiting["plan_mean_speed_mps"])
    )


def test_a_pedestrian_is_waited_for_until_off_the_crosswalk(tmp_path):
    """Waiting at the kerb end, then crossing, then standing beyond the far
    end: yielded to, still yielded to past the ego's own lane, then not."""
    road = _lanelet_map(tmp_path, [_crosswalk(30.0)])
    steps = [(32.0, -9.0, 0.0), (32.0, -4.0, 1.4), (32.0, 4.0, 1.4), (32.0, 7.9, 1.4)]
    steps += [(32.0, 9.0, 0.0), (32.0, 9.0, 0.0)]
    seen = _yields(road, [_walker(*s) for s in steps], "crossing")
    assert [s["crosswalk_active"] for s in seen] == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]


def test_a_crosswalk_s_road_is_its_stretch_over_road_lanelets(tmp_path):
    """Drawn 1.5 m onto the pavement past each edge of a road from y -8 to
    +8: the crosswalk is the stretch over the road."""
    road = _lanelet_map(tmp_path, [_crosswalk(30.0, half=9.5)], [_road(-8.0, 8.0)])
    ctx = dataclasses.replace(context(route=straight_route()), map=road)
    (found,) = _crosswalks(ctx)
    (e0, e1) = np.asarray(found["road_ends"])
    assert e0 == pytest.approx(np.array([[30.0, -8.0], [34.0, -8.0]]), abs=0.2)
    assert e1 == pytest.approx(np.array([[30.0, 8.0], [34.0, 8.0]]), abs=0.2)
    assert found["ends"] == [[[30.0, -9.5], [34.0, -9.5]], [[30.0, 9.5], [34.0, 9.5]]]
    # A walkway or a bicycle lane is no road.
    other = tmp_path / "other"
    other.mkdir()
    lanes = [_road(-8.0, 8.0), _road(8.0, 9.5, id=51, subtype="bicycle_lane")]
    lanes.append(_road(-9.5, -8.0, id=52, subtype="walkway"))
    road = _lanelet_map(other, [_crosswalk(30.0, half=9.5)], lanes)
    (found,) = _crosswalks(dataclasses.replace(ctx, map=road))
    assert np.asarray(found["road_ends"])[:, :, 1] == pytest.approx(
        np.array([[-8.0, -8.0], [8.0, 8.0]]), abs=0.2
    )


def test_a_pedestrian_who_crossed_onto_the_pavement_part_of_a_crosswalk_is_not_waited_for(
    tmp_path,
):
    """The deadlock a run on Odaiba found: the crosswalk's outline reaches
    onto the pavement, and the pedestrian stops there, 0.5 m past the road's
    edge, still in it. Waiting there before crossing, they are yielded to;
    having crossed, they are not."""
    road = _lanelet_map(tmp_path, [_crosswalk(30.0, half=9.5)], [_road(-8.0, 8.0)])
    steps = [(32.0, -8.5, 0.0), (32.0, -4.0, 1.4), (32.0, 4.0, 1.4), (32.0, 7.7, 1.4)]
    steps += [(32.0, 8.5, 0.0), (32.0, 8.5, 0.0)]
    seen = _yields(road, [_walker(*s) for s in steps], "pavement")
    assert [s["crosswalk_active"] for s in seen] == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert seen[0]["crosswalk_pedestrians_standing"] == 1.0


def test_a_pedestrian_on_the_far_carriageway_is_still_waited_for(tmp_path):
    """A divided road under the crosswalk: the ego's carriageway (y
    -1.75..1.75), a median, and the far one (y 4..7.5), a junction's
    right-turn lanelet the route never takes. A pedestrian crossing the
    median and the far lanes is still crossing the road, and is waited for
    until off it; standing on the pavement part beyond, they are not."""
    lanes = [
        _road(-1.75, 1.75),
        {
            "id": 51,
            "left": [[500.0, 4.0], [-50.0, 4.0]],
            "right": [[500.0, 7.5], [-50.0, 7.5]],
            "tags": {"turn_direction": "right"},
        },
    ]
    road = _lanelet_map(
        tmp_path,
        [
            {
                **_crosswalk(30.0),
                "left": [[30.0, -4.0], [30.0, 10.0]],
                "right": [[34.0, -4.0], [34.0, 10.0]],
            }
        ],
        lanes,
    )
    ctx = dataclasses.replace(context(route=straight_route()), map=road)
    (found,) = _crosswalks(ctx)
    assert np.asarray(found["road_ends"])[:, :, 1] == pytest.approx(
        np.array([[-1.75, -1.75], [7.5, 7.5]]), abs=0.2
    )
    steps = [(32.0, -3.0, 0.0), (32.0, 0.0, 1.4), (32.0, 3.0, 1.4), (32.0, 6.0, 1.4)]
    steps += [(32.0, 7.3, 1.4), (32.0, 8.5, 0.0)]
    seen = _yields(road, [_walker(*s) for s in steps], "far-carriageway")
    assert [s["crosswalk_active"] for s in seen] == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert [s["crosswalk_pedestrians_on"] for s in seen[1:5]] == [1.0, 1.0, 1.0, 1.0]


def _declared(uuid: str, length: float, width: float, centre_ahead: float) -> SessionState:
    """A session whose runtime declares the ego's box, as alpasim's
    ``VehicleDefinition`` does: its size, and its centre in the rig."""
    declared = session(uuid)
    declared.bounding_box = AABB(size_x=length, size_y=width, size_z=1.5)
    declared.rig_to_bounding_box = Pose.from_xyz_yaw(centre_ahead, 0.0, 0.75, 0.0)
    return declared


def test_a_session_drives_the_vehicle_it_declares():
    """A vehicle.mini.cooper: 3.8 m by 1.97 m, its centre 1.58 m ahead of the
    rear axle, so its front is 3.48 m ahead of the rig rather than the
    nominal car's."""
    policy = EgoPolicy()
    built: list[Any] = []
    new_driver = policy._new_driver
    policy._new_driver = lambda config=None: built.append(config) or new_driver(config)  # type: ignore[method-assign]

    policy.on_session_start(_declared("mini", 3.8, 1.97, 1.58))
    policy.on_session_start(session("nominal"))

    mini, nominal = built
    assert (mini.limits.ego_length_m, mini.limits.ego_width_m) == (
        pytest.approx(3.8),
        pytest.approx(1.97),
    )
    assert mini.limits.ego_rear_axle_to_centre_m == pytest.approx(1.58)
    assert mini.limits.ego_front_m() == pytest.approx(3.48)
    # The rest of the config is the policy's (with the made-up ego's turning
    # the tests' sessions are given, `tests.conftest.made_up_ego`).
    base = made_up_ego(policy.config)
    assert dataclasses.replace(mini, limits=base.limits) == base
    # A session that declares no vehicle keeps the config's.
    assert nominal == base
    policy.drive(context(route=straight_route(), uuid="mini"))


def test_a_session_declaring_no_box_is_refused():
    with pytest.raises(ValueError, match="ego_length_m"):
        EgoPolicy().on_session_start(_declared("flat", 0.0, 1.97, 1.58))


def test_a_bus_stops_for_a_crosswalk_with_its_front_short_of_it(tmp_path):
    """The PTFTR-VRU-1 run on Odaiba: a vehicle.fuso.mitsubishi (8.18 m by
    3.16 m, its centre 1.71 m ahead of the rear axle, so its front 5.80 m
    ahead of it) yielding to a cyclist at a crosswalk stopped its rear axle
    a fixed 4 m short of the near edge, and stood 1.8 m over it. The stop is
    the ego's own front short of the near edge."""
    road = _lanelet_map(tmp_path, [_crosswalk(10.0)])
    declared = _declared("bus", 8.184, 3.16, 1.711)
    policy = EgoPolicy()
    policy.on_session_start(declared)
    front = policy.session_config(declared).limits.ego_front_m()
    assert front == pytest.approx(5.803)
    ctx = context(
        route=straight_route(),
        uuid="bus",
        speed_mps=0.0,
        renderer_data=_with_actors(_walker(12.0, -9.0, type_id="vehicle.bh.crossbike")),
    )
    ctx.session.bounding_box = declared.bounding_box
    ctx.session.rig_to_bounding_box = declared.rig_to_bounding_box
    result = policy.drive(dataclasses.replace(ctx, map=road))
    assert result.debug_scalars["crosswalk_active"] == 1.0
    assert result.debug_scalars["stl_rule_yield_at_crosswalk"] >= 0.0
    reach = float(result.trajectory_in_rig.positions[:, 0].max())
    assert reach + front <= 10.0 + 1e-6


def _posted_osm(path: Path, shift_m: float = 0.0) -> Path:
    """Two lanes in a row along y = 0, 4 m wide: x = 0..40 m posted 40 km/h,
    then x = 40..80 m posted ``10`` km/h; over the second, a lane the other
    way posted 60 km/h, and one across it posted 30 km/h (a junction's).
    Everything ``shift_m`` along x."""
    nodes = {
        1: (0.0, 2.0), 2: (40.0, 2.0), 3: (80.0, 2.0),
        4: (0.0, -2.0), 5: (40.0, -2.0), 6: (80.0, -2.0),
        7: (60.0, -20.0), 8: (60.0, 20.0), 9: (64.0, -20.0), 10: (64.0, 20.0),
    }  # fmt: skip
    xml = ['<?xml version="1.0"?>', '<osm version="0.6">']
    for i, (x, y) in nodes.items():
        xml.append(
            f'<node id="{i}" lat="0" lon="0">'
            f'<tag k="local_x" v="{x + shift_m}"/><tag k="local_y" v="{y}"/></node>'
        )
    for way, refs in {
        11: (1, 2),
        12: (4, 5),
        13: (2, 3),
        14: (5, 6),
        15: (6, 5),
        16: (3, 2),
        17: (7, 8),
        18: (9, 10),
    }.items():
        xml.append(f'<way id="{way}">' + "".join(f'<nd ref="{r}"/>' for r in refs) + "</way>")
    for rel, (left, right, limit) in {
        21: (11, 12, "40"),
        22: (13, 14, "10km/h"),
        23: (15, 16, "60"),  # the other way: its left bound is y = -2 running -x
        24: (17, 18, "30"),  # across, running +y: its left bound is x = 60
    }.items():
        xml.append(
            f'<relation id="{rel}"><member type="way" ref="{left}" role="left"/>'
            f'<member type="way" ref="{right}" role="right"/>'
            '<tag k="type" v="lanelet"/><tag k="subtype" v="road"/>'
            f'<tag k="speed_limit" v="{limit}"/></relation>'
        )
    xml.append("</osm>")
    path.write_text("\n".join(xml))
    return path


@pytest.mark.parametrize(
    ("text", "mps"),
    [("36", 10.0), ("36km/h", 10.0), ("36 kmh", 10.0), ("10mph", 4.4704), ("0", None), ("x", None)],
)
def test_a_posted_speed_is_read_in_km_h_unless_it_says(text, mps):
    from stl_driver.policy import _speed_limit_mps

    assert _speed_limit_mps(text) == (None if mps is None else pytest.approx(mps))


def test_the_posted_speeds_are_read_off_the_lanes_the_route_runs_along(tmp_path):
    from stl_driver.policy import _speed_limits_of

    limits = _speed_limits_of(str(_posted_osm(tmp_path / "map.osm")))
    route = np.column_stack([np.arange(0.0, 101.0, 2.0), np.zeros(51)])
    spans = limits.spans(route)
    # Neither the lane the other way nor the one across counts; past x = 80
    # no lane says.
    assert [s["speed_mps"] for s in spans] == pytest.approx([40 / 3.6, 10 / 3.6])
    # A change between two route points (2 m apart) falls halfway.
    assert spans[0]["from_m"] == 0.0
    assert spans[0]["to_m"] == pytest.approx(40.0, abs=1.0)
    assert spans[1]["from_m"] == spans[0]["to_m"]
    assert spans[1]["to_m"] == pytest.approx(80.0, abs=1.0)
    # From the route's first point: the ego's, wherever it is.
    ahead = limits.spans(route[25:])
    assert ahead[0]["from_m"] == 0.0
    assert ahead[0]["speed_mps"] == pytest.approx(10 / 3.6)
    assert ahead[0]["to_m"] == pytest.approx(30.0, abs=1.0)


@pytest.mark.parametrize("velocity_limit_mps", [None, 11.0], ids=["posted", "velocity_limit"])
def test_a_lower_posted_speed_ahead_is_slowed_for(tmp_path, velocity_limit_mps):
    """Under the runtime's limit or a velocity limit it sets, a lane posted
    lower ahead caps the plan, braked into at the pace."""
    # The ego at x = 30 m: 10 m short of the lane posted 10 km/h.
    road = _JunctionMap(_posted_osm(tmp_path / "map.osm", shift_m=-30.0))
    data = CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_NONE,
        ego_traffic_light_distance_m=-1.0,
        speed_limit_mps=20.0,
    )
    if velocity_limit_mps is not None:
        data.velocity_limit_mps = velocity_limit_mps
    ctx = dataclasses.replace(
        context(route=straight_route(), speed_mps=9.0, renderer_data=data, uuid="posted"), map=road
    )
    drive = EgoPolicy().drive(ctx)
    assert drive.debug_scalars["zone_speed_limit_mps"] < drive.debug_scalars["target_speed_mps"]
    assert plan_speeds(drive)[-1] < 9.0


def test_a_lane_drawn_against_the_traffic_posts_its_speed_the_way_it_is_driven(tmp_path):
    """Both bounds drawn from x = 40 m back to 0, the left one at y = +2: the
    lane is driven +x, as Lanelet2 reads it, with its left bound on the left."""
    from stl_driver.policy import _speed_limits_of

    nodes = {1: (40.0, 2.0), 2: (0.0, 2.0), 3: (40.0, -2.0), 4: (0.0, -2.0)}
    xml = ['<?xml version="1.0"?>', '<osm version="0.6">']
    for i, (x, y) in nodes.items():
        xml.append(
            f'<node id="{i}" lat="0" lon="0">'
            f'<tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/></node>'
        )
    xml.append('<way id="11"><nd ref="1"/><nd ref="2"/></way>')
    xml.append('<way id="12"><nd ref="3"/><nd ref="4"/></way>')
    xml.append(
        '<relation id="21"><member type="way" ref="11" role="left"/>'
        '<member type="way" ref="12" role="right"/>'
        '<tag k="type" v="lanelet"/><tag k="subtype" v="road"/>'
        '<tag k="speed_limit" v="36"/></relation></osm>'
    )
    path = tmp_path / "map.osm"
    path.write_text("\n".join(xml))
    limits = _speed_limits_of(str(path))
    forwards = np.column_stack([np.arange(1.0, 40.0, 2.0), np.zeros(20)])
    assert [s["speed_mps"] for s in limits.spans(forwards)] == pytest.approx([10.0])
    assert limits.spans(forwards[::-1]) == []
