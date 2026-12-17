# SPDX-License-Identifier: Apache-2.0
"""Does the search actually produce good driving?

These are the tests that would catch a specification that is individually
correct rule by rule but collectively describes a car that never moves, or one
that drives through things.  They assert on behaviour -- speed profiles, where
the plan stops -- rather than on robustness numbers.
"""

from __future__ import annotations

import logging
import math
import sys

import pytest
import torch
from carla_driver_interface.protocol import CarlaRendererData, TrafficLightState

from stl_driver.config import STLDriverConfig
from stl_driver.optimizer import (
    BRAKE_ROW,
    HOLD_ROW,
    WARM_START_ROW,
    RobustnessOptimizer,
    _accel_params,
)
from stl_driver.perception import read_traffic_light
from stl_driver.rollout import N_PARAMS, rollout
from stl_driver.rules import RuleSet, build_rules
from stl_driver.signals import Col, signal_from_columns
from tests.conftest import curved_route, make_inputs, stationary_actor, straight_route

CONFIG = STLDriverConfig()


@pytest.fixture(scope="module")
def optimizer() -> RobustnessOptimizer:
    search = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    # Pay torch's lazy initialisation before any test measures anything, which
    # takes more than one solve: the first in a process runs at a third of the
    # steady-state rate, which would blow the 100 ms control period. That is
    # why `EgoPolicy` warms up in `on_session_start` rather than on the first
    # step the runtime waits for.
    for _ in range(3):
        search.solve(make_inputs(CONFIG, speed0_mps=5.0))
    return search


def constant(value: float) -> torch.Tensor:
    return torch.full((CONFIG.horizon.n_steps,), float(value))


def speeds(solution) -> torch.Tensor:
    return solution.signal[:, Col.SPEED]


def stations(solution, inputs) -> torch.Tensor:
    return solution.signal[:, Col.PROGRESS_SLACK] + inputs.progress_target_m + inputs.station0_m


# ---------------------------------------------------------------------------
# The anti-parking property
# ---------------------------------------------------------------------------


def test_on_an_empty_road_it_drives(optimizer):
    """The regression test for the whole liveness argument.

    Standing still satisfies every safety rule. If the liveness rules or the
    objective's saturation were wrong, this is what would fail -- and it would
    fail as a car that sits at the start line forever.
    """
    inputs = make_inputs(CONFIG, speed0_mps=0.0)
    solution = optimizer.solve(inputs)

    assert solution.robustness > 0.0
    assert not solution.needs_fallback
    # Four seconds from rest under a 2 m/s^2 bound cannot reach cruise, so the
    # test is that it accelerates hard rather than that it arrives.
    #
    # The final speed is deliberately a loose sanity bound rather than a tight
    # one. On an empty road the binding rule is `no_reverse` -- pinned near
    # zero by the standing start -- so nothing in the specification pushes on
    # the *final* speed, and the number it lands on tracks how many refinement
    # steps happened to fit the budget. The two assertions below are the ones
    # that carry the meaning: it accelerates near the limit, and it covers more
    # ground than `makes_progress` asked for.
    assert speeds(solution)[-1].item() > 3.0
    assert solution.signal[:, Col.ACCEL].max().item() > CONFIG.limits.max_accel_mps2 * 0.7
    # And covers more ground than `makes_progress` demanded.
    travelled = speeds(solution).sum().item() * CONFIG.horizon.step_s
    assert travelled > inputs.progress_target_m


def test_from_a_standstill_it_pulls_away_smoothly(optimizer):
    inputs = make_inputs(CONFIG, speed0_mps=0.0)
    solution = optimizer.solve(inputs)
    speed = speeds(solution)
    assert torch.all(torch.diff(speed) > -0.5)  # no lurching backwards
    assert solution.signal[:, Col.ACCEL].max().item() <= CONFIG.limits.max_accel_mps2 + 0.3


def test_at_cruise_it_holds_a_steady_speed(optimizer):
    inputs = make_inputs(CONFIG, speed0_mps=8.0)
    solution = optimizer.solve(inputs)
    speed = speeds(solution)
    assert speed.mean().item() == pytest.approx(8.0, abs=1.5)
    assert speed.std().item() < 1.5


def test_it_does_not_exceed_the_posted_limit(optimizer):
    inputs = make_inputs(CONFIG, speed0_mps=5.0, speed_limit_mps=6.0)
    solution = optimizer.solve(inputs)
    tolerance = CONFIG.limits.speed_tolerance_mps
    assert speeds(solution).max().item() < 6.0 + tolerance + 0.2
    assert float(solution.per_rule["speed_limit"]) > -0.1


# ---------------------------------------------------------------------------
# Reacting to the world
# ---------------------------------------------------------------------------


def test_it_stops_short_of_a_stationary_obstacle(optimizer):
    """The plan must not pass through the obstacle, and must slow for it."""
    centres, radii = stationary_actor(CONFIG, ahead_m=22.0)
    inputs = make_inputs(CONFIG, speed0_mps=7.0, actor_centres=centres, actor_radii=radii)
    solution = optimizer.solve(inputs)

    assert solution.signal[:, Col.CLEARANCE].min().item() > 0.0
    assert speeds(solution)[-1].item() < speeds(solution)[0].item()
    assert float(solution.per_rule["collision_free"]) > 0.0


def test_it_slows_for_a_slower_vehicle_ahead(optimizer):
    centres, radii = stationary_actor(CONFIG, ahead_m=30.0)
    inputs = make_inputs(
        CONFIG,
        speed0_mps=9.0,
        actor_centres=centres,
        actor_radii=radii,
        lead_station_m=28.0,
    )
    solution = optimizer.solve(inputs)
    assert speeds(solution)[-1].item() < 6.0
    assert float(solution.per_rule["safe_headway"]) > -0.5


def test_it_stops_before_a_red_light(optimizer):
    stop_station = 25.0
    inputs = make_inputs(CONFIG, speed0_mps=7.0, stop_station_m=stop_station, light_active=True)
    solution = optimizer.solve(inputs)

    final_station = stations(solution, inputs)[-1].item()
    assert final_station < stop_station
    assert float(solution.per_rule["stop_on_red"]) > 0.0
    # It need not be stationary by the end of this horizon -- the plan is
    # replanned at 10 Hz and only has to keep the line ahead of it -- but it
    # must clearly be slowing for the light.
    assert speeds(solution)[-1].item() < speeds(solution)[0].item() * 0.75


@pytest.mark.parametrize("speed", [4.0, 6.5, 8.0])
def test_a_light_turning_red_inside_the_margin_still_leaves_a_plan(optimizer, speed):
    """Perception and the search together, where the full margin is out of reach.

    A metre more than the room to stop, from a cruise: the line can be stopped
    short of, just not a whole margin short of it. The stop station
    `read_traffic_light` sets has to be one some candidate satisfies, or the
    emergency fallback takes a perfectly stoppable approach (#1147). Halving
    the distance, as the margin used to, left every candidate violating it:
    at these speeds that kept 3.1 to 4 m of margin where 1 m was all there
    was.
    """
    distance = CONFIG.limits.stop_room_m(speed) + 1.0
    light = read_traffic_light(
        CarlaRendererData(
            ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_RED,
            ego_traffic_light_distance_m=distance,
        ),
        0.0,
        CONFIG,
        speed,
    )
    inputs = make_inputs(
        CONFIG, speed0_mps=speed, stop_station_m=light.stop_station_m, light_active=True
    )
    solution = optimizer.solve(inputs)

    assert not solution.needs_fallback
    assert float(solution.per_rule["stop_on_red"]) >= 0.0


def test_it_drives_through_a_green_light(optimizer):
    """The same geometry with the light inactive must not cause a stop."""
    inputs = make_inputs(CONFIG, speed0_mps=7.0, stop_station_m=25.0, light_active=False)
    solution = optimizer.solve(inputs)
    assert speeds(solution).mean().item() > 5.0
    assert stations(solution, inputs)[-1].item() > 25.0


def test_it_slows_before_the_end_of_the_route(optimizer):
    inputs = make_inputs(
        CONFIG, route=straight_route(length_m=200.0), speed0_mps=8.0, published_length_m=18.0
    )
    solution = optimizer.solve(inputs)
    assert stations(solution, inputs)[-1].item() < 18.0 + 1.0
    assert speeds(solution)[-1].item() < speeds(solution)[0].item()


def test_it_stops_at_the_end_of_a_route_that_ends(optimizer):
    """A route that ends (a stop it was sent to) is stopped at, like a red
    light's line: the plan keeps room to stop before its end."""
    end = 25.0
    inputs = make_inputs(
        CONFIG,
        route=straight_route(length_m=200.0),
        speed0_mps=7.0,
        published_length_m=end,
        route_end_station_m=end,
    )
    solution = optimizer.solve(inputs)
    assert stations(solution, inputs)[-1].item() < end
    assert float(solution.per_rule["stop_at_route_end"]) > 0.0
    assert speeds(solution)[-1].item() < speeds(solution)[0].item() * 0.75


def test_at_rest_at_the_end_of_a_route_it_stays(optimizer):
    """Stopped at the end of a route that ends, the vehicle is asked for no
    more progress (`makes_progress` runs up to the end) and stays."""
    inputs = make_inputs(
        CONFIG,
        route=straight_route(length_m=200.0),
        speed0_mps=0.0,
        published_length_m=0.5,
        route_end_station_m=0.5,
    )
    solution = optimizer.solve(inputs)
    assert speeds(solution).max().item() < 0.5
    assert float(solution.per_rule["makes_progress"]) >= 0.0


def test_at_rest_short_of_the_end_of_a_route_it_moves_up(optimizer):
    """At rest 10 m short of the end of a route that ends, the vehicle moves
    up to it rather than waiting there."""
    inputs = make_inputs(
        CONFIG,
        route=straight_route(length_m=200.0),
        speed0_mps=0.0,
        published_length_m=10.0,
        route_end_station_m=10.0,
    )
    solution = optimizer.solve(inputs)
    assert speeds(solution).max().item() > 0.3
    assert float(solution.per_rule["stop_at_route_end"]) > 0.0


def test_it_stays_in_lane_on_a_curve(optimizer):
    inputs = make_inputs(CONFIG, route=curved_route(radius_m=45.0), speed0_mps=7.0)
    solution = optimizer.solve(inputs)
    offset = solution.signal[:, Col.LATERAL_OFFSET]
    assert offset.abs().max().item() < CONFIG.limits.lane_half_width_m
    assert float(solution.per_rule["lane_keeping"]) > 0.0


def test_it_respects_the_lateral_acceleration_bound_on_a_tight_curve(optimizer):
    inputs = make_inputs(CONFIG, route=curved_route(radius_m=25.0), speed0_mps=9.0)
    solution = optimizer.solve(inputs)
    # Slowing is the only way to hold the bound at this radius.
    assert speeds(solution)[-1].item() < 9.0


def test_it_recentres_from_a_lateral_offset(optimizer):
    inputs = make_inputs(CONFIG, speed0_mps=6.0, offset0_m=0.9)
    solution = optimizer.solve(inputs)
    offset = solution.signal[:, Col.LATERAL_OFFSET]
    assert offset[0].item() == pytest.approx(0.9, abs=0.1)  # starts where we are
    assert abs(offset[-1].item()) < 0.6  # and heads back


# ---------------------------------------------------------------------------
# When the specification cannot be met
# ---------------------------------------------------------------------------


def test_an_unavoidable_obstacle_triggers_the_fallback(optimizer):
    """Two metres ahead at 10 m/s: nothing satisfies `collision_free`."""
    centres, radii = stationary_actor(CONFIG, ahead_m=2.0)
    inputs = make_inputs(CONFIG, speed0_mps=10.0, actor_centres=centres, actor_radii=radii)
    solution = optimizer.solve(inputs)

    assert solution.robustness < 0.0
    assert solution.needs_fallback
    assert solution.worst_rule == "collision_free"


def test_even_when_failing_it_prefers_slowing_down(optimizer):
    """A hopeless situation must still produce the least-bad plan.

    The fallback overrides the trajectory, but the solution's own speed
    profile is what says the search understood the situation rather than
    giving up arbitrarily.
    """
    centres, radii = stationary_actor(CONFIG, ahead_m=6.0)
    inputs = make_inputs(CONFIG, speed0_mps=11.0, actor_centres=centres, actor_radii=radii)
    solution = optimizer.solve(inputs)
    assert speeds(solution)[-1].item() < speeds(solution)[0].item()


def test_a_soft_violation_alone_does_not_trigger_the_fallback(optimizer):
    """Being slightly out of lane is not a reason to slam on the brakes."""
    inputs = make_inputs(CONFIG, speed0_mps=6.0, offset0_m=1.6)
    solution = optimizer.solve(inputs)
    assert not solution.needs_fallback


# ---------------------------------------------------------------------------
# Search behaviour
# ---------------------------------------------------------------------------


def test_the_same_inputs_give_the_same_plan(optimizer):
    """Determinism: the runtime's rollouts are seeded and must stay repeatable.

    This holds by construction now rather than by luck. While the search
    stopped at a wall-clock bound, two solves of the same situation could
    complete different numbers of refinement steps and return different plans
    -- so this test was one busy machine away from failing, and the closed
    loop was worse than that: the same build on the same route came back
    96.0%, 91.0% and 93.0% satisfied over 340, 238 and 236 metres.
    """
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    first = optimizer.solve(inputs)
    second = optimizer.solve(inputs)
    assert torch.equal(first.params, second.params)
    assert first.robustness == second.robustness


def test_refinement_is_held_to_the_continuity_bar_only_when_the_carried_plan_was_chosen():
    """The bar keeps refinement from drifting off the carried plan. A carried
    plan that lost -- here a hard stop on an empty road -- leaves nothing to
    keep, and a refined plan better than the sampled best by less than the
    margin was thrown away for it."""
    from stl_driver.optimizer import _lexicographic_pick, _tier

    search = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    braking = search._candidates(None, float(inputs.accel0_mps2))[BRAKE_ROW].clone()

    # The sampling stage as `solve` will see it, to know what it will pick.
    candidates = search._candidates(braking, float(inputs.accel0_mps2))
    signals, _, merit, robustness, _ = search._score_batch(candidates, inputs)
    keeps = search._keeps_hard_rules_if_needed(signals, robustness)
    pick = _lexicographic_pick(merit, robustness, keeps)
    tier = _tier(pick, robustness, keeps)
    best = float(merit[pick])
    margin = CONFIG.optimizer.continuity_margin
    carried = len(candidates) + WARM_START_ROW
    assert float(merit[carried]) < best - margin  # the carried plan loses

    refined = torch.full((N_PARAMS,), 0.123)

    def slightly_better(*_args, **_kwargs):
        return refined, signals[pick], best + 0.5 * margin, tier, 1

    search._refine = slightly_better  # type: ignore[method-assign]
    solution = search.solve(inputs, warm_start=braking)
    assert torch.equal(solution.params, refined)


def test_refinement_improves_on_the_best_sample(optimizer):
    """Otherwise the gradient stage is costing latency for nothing.

    Measured on the objective, because that is what selects the plan that gets
    driven -- see `RobustnessOptimizer.solve` for why a minimum over rules is
    the wrong thing to maximise once a rule can be gated off by an obstruction.
    """
    inputs = make_inputs(CONFIG, speed0_mps=4.0)
    rules = RuleSet(build_rules(CONFIG))

    candidates = optimizer._candidates(None, 0.0)
    with torch.no_grad():
        sampled = [float(rules.objective(rollout(p, inputs, CONFIG))) for p in candidates]
    solution = optimizer.solve(inputs)

    assert solution.n_refine_steps > 0
    with torch.no_grad():
        chosen = float(rules.objective(solution.signal))
    assert chosen >= max(sampled) - 1e-6


def test_the_search_never_returns_a_worse_plan_than_its_seed(optimizer):
    """Refinement keeps the best iterate, so it cannot make things worse."""
    for speed in (0.0, 3.0, 7.0, 12.0):
        inputs = make_inputs(CONFIG, speed0_mps=speed)
        solution = optimizer.solve(inputs)
        braking = rollout(optimizer._candidates(None, 0.0)[BRAKE_ROW], inputs, CONFIG)
        rules = RuleSet(build_rules(CONFIG))
        assert solution.robustness >= float(rules.spec_robustness(braking)) - 1e-6


def test_a_warm_start_is_accepted_and_helps(optimizer):
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    rules = RuleSet(build_rules(CONFIG))
    cold = optimizer.solve(inputs, warm_start=None)
    warm = optimizer.solve(inputs, warm_start=cold.params)
    with torch.no_grad():
        assert float(rules.objective(warm.signal)) >= float(rules.objective(cold.signal)) - 1e-6


def test_the_objective_never_prefers_dawdling(optimizer):
    """A speed limit is a constraint, and it was being paid as a preference.

    `speed_limit` earned more the further under the limit a plan stayed, while
    `makes_progress` saturates -- so on an empty road the two crossed well
    below the limit and every plan that approached it scored worse. Swept at an
    8 m/s limit, the objective's happiest cruise was 6.5 m/s, and the road
    showed decelerations with nothing within 50 m to explain them.
    """
    limit = 8.0

    def signal_at(speed: float):
        inputs = make_inputs(CONFIG, speed0_mps=speed, speed_limit_mps=limit)
        with torch.no_grad():
            return rollout(torch.zeros(N_PARAMS), inputs, CONFIG)

    def score(speed: float) -> float:
        with torch.no_grad():
            return float(optimizer.rules.objective(signal_at(speed)))

    # The sharp statement of it: well under the limit, this rule must have no
    # opinion at all. Anything else and it is bidding against the liveness
    # rules for speed the limit does not care about.
    rule = next(r for r in optimizer.rules.rules if r.name == "speed_limit")
    with torch.no_grad():
        dawdling = float(rule.formula.robustness(signal_at(4.0)))
        cruising = float(rule.formula.robustness(signal_at(6.0)))
    # Unsaturated these differed by the whole 2 m/s. What is left is the tail
    # of the saturation, which is what keeps a gradient here at all.
    assert abs(dawdling - cruising) < 0.02

    # So the objective rises with speed until the limit is close enough to
    # matter, rather than peaking at some comfortable dawdle and declining.
    climbing = [score(speed) for speed in (4.0, 5.0, 6.0, 7.0)]
    assert climbing == sorted(climbing), f"objective falls with speed: {climbing}"

    # And the limit is still a limit: past it, the score must fall away.
    assert score(limit + 2.0) < max(climbing) - 1.0


def test_the_continuity_rule_finds_last_step_s_plan(optimizer):
    """It read the wrong row for a while, and nothing failed.

    `solve` located the warm start by counting from the end of the candidate
    batch. When the fixed plans were reordered -- so that a test could name the
    braking seed as `[-1]` -- it went on counting and began asking whether
    *braking* was worth continuing instead. A hard stop is never within the
    continuity margin of the best plan, so nothing lurched; what happened
    instead was that the continuity rule stopped firing at all, and continuity
    is the only thing keeping the commanded speed from jittering at 10 Hz.

    So the rows are named, and this asserts the names are right rather than
    that some index is.
    """
    warm = _accel_params(1.234, CONFIG.limits, 0.0, CONFIG.horizon)
    candidates = optimizer._candidates(warm, 0.0)
    assert torch.allclose(candidates[WARM_START_ROW], warm)
    assert not torch.allclose(candidates[BRAKE_ROW], warm)

    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    with torch.no_grad():
        braking = rollout(candidates[BRAKE_ROW], inputs, CONFIG)[:, Col.SPEED]
        holding = rollout(candidates[HOLD_ROW], inputs, CONFIG)[:, Col.SPEED]
    assert braking[-1] < holding[-1] - 2.0  # the rows are not merely distinct


def test_the_hold_speed_candidate_holds_speed(optimizer):
    """It did not, and it failed where it was needed most.

    The parameters describe jerk-bounded changes from the vehicle's *measured*
    acceleration, and `_candidates` built the fixed plans as though that were
    always zero. From 6 m/s with a measured -2 m/s^2, the plan offered to the
    search as "hold speed" brought the vehicle to a standstill inside the
    horizon; at +1.5 it ran to 12 m/s against an 8 m/s limit. So on exactly
    the steps where the vehicle was already slowing -- the steps where
    something has to offer the alternative of not slowing -- no candidate did.
    """
    for accel0 in (-2.0, -1.0, 0.0, 1.5):
        inputs = make_inputs(CONFIG, speed0_mps=6.0, accel0_mps2=accel0)
        # The three fixed plans are the last three rows: the warm start's slot,
        # then hold, then the braking seed.
        hold = optimizer._candidates(None, accel0)[HOLD_ROW]
        with torch.no_grad():
            speed = rollout(hold, inputs, CONFIG)[:, Col.SPEED]
        # It cannot hold 6.0 exactly -- walking the acceleration back to zero
        # takes a knot interval, and that is honest. It must not run away with
        # the measured value, which is what leaving `accel0` at zero did.
        assert abs(float(speed[-1]) - 6.0) < 1.6, f"from {accel0} m/s^2"


def test_the_sampled_plans_are_lane_shaped(optimizer):
    """What the sampling stage spends its sixty-four plans on.

    Drawn as a box in logit space, the two lateral parameters gave 53% of
    plans ending against the corridor edge -- `tanh` saturates, so a uniform
    logit is not a uniform lane position -- and 47% whose Bezier control point
    lay the opposite side of the centreline from their end offset, which is an
    S through a 1.2 m corridor.
    """
    half = CONFIG.limits.lane_half_width_m
    control = half * torch.tanh(optimizer._seeds[:, 4])
    end = half * torch.tanh(optimizer._seeds[:, 5])

    # Centred by default: that is the lane position a vehicle holds unless it
    # has a reason not to.
    assert (end.abs() < 0.3).float().mean() > 0.4
    assert (end.abs() > 0.9 * half).float().mean() < 0.15

    # No sampled path swings away from where it is going, or past it.
    assert torch.all(control * end >= -1e-6)
    assert torch.all(control.abs() <= end.abs() + 1e-6)

    # The edge of the corridor is still reachable, or nothing could ever be
    # sampled that moves aside.
    assert end.abs().max() > 0.8 * half


def test_nothing_the_search_can_try_breaks_the_comfort_bounds(optimizer):
    """The guard against the two envelopes drifting apart again.

    A plan is held to `Limits.plan_accel_envelope`, which is inset from the
    comfort bounds the specification asserts. Anything that reaches for those
    bounds directly to build or anchor a plan re-opens the gap, and the gap
    arrives in the opening jerk multiplied by ten -- it made `comfort`
    unsatisfiable by every candidate after a hard stop. This asks the question
    end to end instead: over the whole range of states the vehicle can report,
    is there anything at all the search might try that the rule would reject?
    """
    limits = CONFIG.limits
    lowest, highest = limits.plan_accel_envelope()
    for accel0 in (lowest, 0.0, highest):
        inputs = make_inputs(CONFIG, speed0_mps=5.0, accel0_mps2=accel0)
        candidates = optimizer._candidates(torch.zeros(N_PARAMS), accel0)
        with torch.no_grad():
            for params in candidates:
                signal = rollout(params, inputs, CONFIG)
                accel = signal[:, Col.ACCEL]
                jerk = signal[:, Col.JERK]
                assert accel.max().item() <= limits.max_accel_mps2
                assert accel.min().item() >= -limits.max_decel_mps2
                assert jerk.abs().max().item() <= limits.max_jerk_mps3


def test_the_candidate_batch_is_the_same_width_with_or_without_a_warm_start(optimizer):
    """A width that varies is a graph that gets recompiled mid-drive.

    Costed at 3.4 s on the second step of a compiled session -- the first step
    with a previous plan to reuse -- against a 0.064 s median and a 0.100 s
    policy timestep.
    """
    cold = optimizer._candidates(None, 0.0)
    warm = optimizer._candidates(torch.zeros(N_PARAMS), 0.0)
    assert cold.shape == warm.shape == (CONFIG.optimizer.n_samples + 3, N_PARAMS)
    # The braking plan stays last either way: it is the seed that rescues a
    # step where every sampled plan is unsafe, and tests reach for it by index.
    assert torch.allclose(cold[-1], warm[-1])


@pytest.mark.parametrize("warm", [False, True])
def test_the_fixed_rows_join_a_warm_start_on_the_search_device(optimizer, monkeypatch, warm):
    """The hold and brake rows are built on the CPU; the warm start is not.

    The warm start is last step's solution, which lives on the search's
    device. Stacking it with the CPU-built fixed rows before moving them raised
    a device mismatch on a CUDA session's second step. No GPU is needed to see
    it: ``meta`` is a device other than the CPU that every torch build has, so
    it stands in for CUDA here.
    """
    monkeypatch.setattr(optimizer, "device", "meta")
    monkeypatch.setattr(optimizer, "_seeds", optimizer._seeds.to("meta"))
    warm_start = torch.zeros(N_PARAMS, device="meta") if warm else None

    candidates = optimizer._candidates(warm_start, 0.0)

    assert candidates.device.type == "meta"
    assert candidates.shape == (CONFIG.optimizer.n_samples + 3, N_PARAMS)


def test_alternatives_are_reported_for_inspection(optimizer):
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    solution = optimizer.solve(inputs)
    assert len(solution.alternatives) == CONFIG.optimizer.n_reported_candidates
    assert all(a.shape == solution.params.shape for a in solution.alternatives)


def test_the_driven_sample_is_not_among_the_alternatives(optimizer, monkeypatch):
    """The alternatives are the runners-up to the sample driven, which need
    not be the best by smoothed objective (#2211): here, the second best."""
    import stl_driver.optimizer as optimizer_module

    seen = {}
    score_batch = optimizer._score_batch

    def recording_score_batch(candidates, inputs):
        result = score_batch(candidates, inputs)
        seen["candidates"], seen["scores"] = candidates, result[1]
        return result

    pick = optimizer_module._lexicographic_pick

    def second_best(merit, robustness, keeps_hard=None):
        # The sampling stage's pick only; refinement picks among its own.
        if "picked" in seen:
            return pick(merit, robustness, keeps_hard)
        seen["picked"] = int(torch.argsort(seen["scores"], descending=True)[1])
        return seen["picked"]

    monkeypatch.setattr(optimizer, "_score_batch", recording_score_batch)
    monkeypatch.setattr(optimizer_module, "_lexicographic_pick", second_best)
    solution = optimizer.solve(make_inputs(CONFIG, speed0_mps=6.0))

    driven = seen["candidates"][seen["picked"]]
    assert sum(torch.equal(row, driven) for row in seen["candidates"]) == 1
    assert len(solution.alternatives) == CONFIG.optimizer.n_reported_candidates
    assert not any(torch.equal(a, driven) for a in solution.alternatives)
    best = seen["candidates"][int(torch.argmax(seen["scores"]))]
    assert any(torch.equal(a, best) for a in solution.alternatives)


def test_every_rule_is_reported(optimizer):
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    solution = optimizer.solve(inputs)
    rules = RuleSet(build_rules(CONFIG))
    assert set(solution.per_rule) == set(rules.names)
    assert all(math.isfinite(v) for v in solution.per_rule.values())


def test_the_reported_robustness_is_the_minimum_over_rules(optimizer):
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    solution = optimizer.solve(inputs)
    assert solution.robustness == pytest.approx(min(solution.per_rule.values()), abs=1e-4)


def test_the_search_is_a_fixed_amount_of_work_by_default(optimizer):
    """No wall-clock bound unless one is asked for, and this is why.

    Under a bound, how many steps the search completes depends on how busy the
    machine is, and once the ego acts differently at all the whole scenario
    diverges from there -- the same build on the same route came back 96.0%,
    91.0% and 93.0% satisfied over 340, 238 and 236 metres. A fixed amount of
    work makes the same situation give the same plan.
    """
    assert CONFIG.optimizer.time_budget_s is None
    solution = optimizer.solve(make_inputs(CONFIG, speed0_mps=6.0))
    assert solution.n_refine_steps == CONFIG.optimizer.n_refine_steps


# A refinement step's cost on the fake clock below. A power of two, so every
# sum of steps is exact and "a budget of exactly k steps" means exactly that.
STEP_COST_S = 1.0 / 64.0


def _solve_on_a_fake_clock(monkeypatch, budget_s: float, sampling_cost_s: float = 0.0):
    """Solve under ``budget_s`` with a clock that only the search moves.

    Wall-clock timing cannot test the cutoff: the unbudgeted search fits
    inside any budget generous enough to be reliable, so the cutoff never
    fires. Here `time.perf_counter` in `stl_driver.optimizer` reads a counter
    that advances by `STEP_COST_S` per refinement forward pass (and by
    ``sampling_cost_s`` for the sampling stage) and by nothing else, so how
    many steps fit is a matter of arithmetic, not of how busy the machine is.

    Nothing is compiled: `solve` never compiles (only `prepare` does), and the
    forward pass handed to the loop is the eager one wrapped to tick the clock.
    """
    from dataclasses import replace
    from types import SimpleNamespace

    import stl_driver.optimizer as optimizer_module

    config = replace(CONFIG, optimizer=replace(CONFIG.optimizer, time_budget_s=budget_s))
    search = RobustnessOptimizer(RuleSet(build_rules(config)), config)
    now = [0.0]
    monkeypatch.setattr(optimizer_module, "time", SimpleNamespace(perf_counter=lambda: now[0]))

    score_batch = search._score_batch

    def timed_score_batch(*args, **kwargs):
        now[0] += sampling_cost_s
        return score_batch(*args, **kwargs)

    def timed_refine(params, inputs, temperature):
        now[0] += STEP_COST_S
        return search._refine_losses(params, inputs, temperature)

    search._score_batch = timed_score_batch  # type: ignore[method-assign]
    search._compiled_refine = timed_refine
    return config, search.solve(make_inputs(config, speed0_mps=6.0))


@pytest.mark.parametrize("fits", [1, 2, 3])
def test_the_time_budget_stops_after_exactly_the_steps_that_fit(monkeypatch, fits):
    """A budget of exactly k steps takes k steps: not fewer, not all of them."""
    config, solution = _solve_on_a_fake_clock(monkeypatch, fits * STEP_COST_S)
    assert 0 < fits < config.optimizer.n_refine_steps
    assert solution.n_refine_steps == fits
    assert solution.solve_seconds == fits * STEP_COST_S


@pytest.mark.parametrize("started", [2, 3])
def test_the_time_budget_predicts_the_step_it_is_about_to_allow(monkeypatch, started):
    """A step that would overrun is not started, even though time remains.

    Half a step short of ``started`` steps, the budget has not yet been spent
    when step ``started`` would begin -- only a cutoff that adds the cost of
    the step it is about to allow sees that it will not fit. One that checks
    the time already spent lets it run and misses the deadline by half a step.
    """
    budget = (started - 0.5) * STEP_COST_S
    _, solution = _solve_on_a_fake_clock(monkeypatch, budget)
    assert solution.n_refine_steps == started - 1
    assert solution.solve_seconds <= budget


def test_a_budget_below_one_step_overruns_by_at_most_the_first_step(monkeypatch):
    """A known limit of the bound, pinned so that it stays only this large.

    Before any step there is no measured cost to predict with, so the first
    step runs whenever the budget is not already spent -- here it overruns a
    budget of half a step by half a step (`OptimizerConfig.time_budget_s`
    says so). What must hold is that the overrun stops there: the first
    step's measured cost says the second cannot fit. A cutoff that learns to
    predict the first step too (from the warm-up, say) should change this
    test to expect no step at all.
    """
    budget = STEP_COST_S / 2
    _, solution = _solve_on_a_fake_clock(monkeypatch, budget)
    assert solution.n_refine_steps == 1
    assert solution.solve_seconds <= budget + STEP_COST_S


def test_a_budget_spent_by_sampling_takes_no_refinement_step(monkeypatch):
    """Time already gone before refinement starts leaves room for no step."""
    _, solution = _solve_on_a_fake_clock(monkeypatch, STEP_COST_S / 2, sampling_cost_s=STEP_COST_S)
    assert solution.n_refine_steps == 0


def test_a_tiny_budget_degrades_to_fewer_steps_rather_than_failing():
    """A slow machine must drop refinement, not miss the deadline."""
    from dataclasses import replace

    config = replace(CONFIG, optimizer=replace(CONFIG.optimizer, time_budget_s=1e-9))
    optimizer = RobustnessOptimizer(RuleSet(build_rules(config)), config)
    solution = optimizer.solve(make_inputs(config, speed0_mps=6.0))
    assert solution.n_refine_steps == 0
    assert solution.signal is not None  # still a usable plan


def test_the_warm_up_takes_every_refinement_step_even_under_a_budget(monkeypatch):
    """Otherwise the first step of a budgeted session compiles the rest.

    The warm-up solve is where compilation happens, so its first refinement
    step looks expensive enough for a budget to stop there. The later steps'
    path then compiled inside the session's first real step: about 6 s,
    measured, against a 60 ms budget.

    Compiling for real takes far too long for a unit test, so `torch.compile`
    hands back the eager function: `prepare` still goes down its compiling
    path the first time and its per-session path the second.
    """
    from dataclasses import replace

    monkeypatch.setattr(torch, "compile", lambda fn, **_: fn)
    config = replace(CONFIG, optimizer=replace(CONFIG.optimizer, time_budget_s=1e-9))
    optimizer = RobustnessOptimizer(RuleSet(build_rules(config)), config)
    taken: list[int] = []
    refine = optimizer._refine

    def counting_refine(*args, **kwargs):
        result = refine(*args, **kwargs)
        taken.append(result[-1])
        return result

    optimizer._refine = counting_refine  # type: ignore[method-assign]
    optimizer.prepare(make_inputs(config, speed0_mps=5.0))
    optimizer.prepare(make_inputs(config, speed0_mps=5.0))  # the per-session path
    assert taken == [config.optimizer.n_refine_steps] * 2
    # The budget itself is untouched: a real step still honours it.
    assert optimizer.solve(make_inputs(config, speed0_mps=5.0)).n_refine_steps == 0


def test_the_batched_path_is_the_one_in_use(optimizer):
    """If this ever flips, the loop fallback is live and latency will show it."""
    solution = optimizer.solve(make_inputs(CONFIG, speed0_mps=6.0))
    assert solution.used_vmap


#: Every method of the optimizer that calls `torch.vmap` itself.
_BATCHED_STAGES = (
    "_score_batch_eager",
    "_refine_losses",
    "_batched_scores_eager",
    "_batched_rollout_eager",
)


def _vmap_failing_in(monkeypatch, stages) -> list[str]:
    """Make `torch.vmap` raise when one of *stages* calls it, as a torch that
    broke batching would; the stages that failed are listed in the result."""
    real = torch.vmap
    failed: list[str] = []

    def vmap(*args, **kwargs):
        caller = sys._getframe(1).f_code.co_name
        if caller in stages:
            failed.append(caller)
            raise RuntimeError(f"vmap: no batching rule in {caller} (simulated)")
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "vmap", vmap)
    return failed


def _loop_path_solution(inputs, warm_start=None):
    looped = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    looped._vmap_ok = False
    return looped.solve(inputs, warm_start)


def test_a_vmap_that_always_fails_gives_exactly_the_loop_path(monkeypatch):
    """#2342: `_score_batch` fell back, but refinement called `vmap` regardless
    and crashed `solve`. Every batched stage honours the fallback now."""
    centres, radii = stationary_actor(CONFIG, ahead_m=25.0)
    inputs = make_inputs(CONFIG, speed0_mps=6.0, actor_centres=centres, actor_radii=radii)
    expected = _loop_path_solution(inputs)

    failed = _vmap_failing_in(monkeypatch, _BATCHED_STAGES)
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    solution = optimizer.solve(inputs)
    # Once: the first failure switches every later stage off `vmap`.
    assert failed == ["_score_batch_eager"]
    assert not solution.used_vmap
    assert torch.equal(solution.params, expected.params)
    assert torch.equal(solution.signal, expected.signal)
    assert solution.robustness == expected.robustness
    assert solution.per_rule == expected.per_rule
    assert solution.n_refine_steps == expected.n_refine_steps
    # And the next step goes straight to the loop path.
    assert optimizer.solve(inputs, solution.params).used_vmap is False
    assert failed == ["_score_batch_eager"]


@pytest.mark.parametrize("stage", _BATCHED_STAGES)
def test_a_vmap_failure_in_any_stage_degrades_the_step_rather_than_crashing_it(monkeypatch, stage):
    """A `vmap` that breaks only in refinement or the final scoring -- after
    sampling batched -- falls back there too, and the step finishes on the loop
    path with the loop path's answer."""
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    expected = _loop_path_solution(inputs)
    assert CONFIG.optimizer.n_refine_seeds > 1, "a batch of one never calls vmap"

    failed = _vmap_failing_in(monkeypatch, (stage,))
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    solution = optimizer.solve(inputs)
    assert failed == [stage]
    assert not optimizer._vmap_ok
    assert not solution.used_vmap
    # The stages that ran batched before the failure reassociate the same
    # float32 arithmetic (`test_vmap_matches_a_python_loop`); the plan is the
    # loop path's.
    assert torch.allclose(solution.params, expected.params, atol=1e-4)
    assert torch.allclose(solution.signal, expected.signal, atol=1e-3)
    assert solution.robustness == pytest.approx(expected.robustness, abs=1e-3)


@pytest.mark.parametrize("stage", ["_compiled_batch", "_compiled_refine", "_compiled_scores"])
def test_a_compiled_stage_that_fails_falls_back_to_eager_vmap_not_the_loop(stage):
    """`torch.compile` compiles on the first call, and its errors are
    `RuntimeError`s: one must drop compilation, as `prepare` does, not switch
    the session to the loop path."""
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    expected = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG).solve(inputs)
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    calls: list[str] = []

    def failing_compile(*args, **kwargs):
        calls.append(stage)
        raise RuntimeError("BackendCompilerFailed (simulated)")

    setattr(optimizer, stage, failing_compile)
    solution = optimizer.solve(inputs)
    assert calls == [stage]
    assert optimizer._vmap_ok
    assert solution.used_vmap
    assert optimizer._compiled_batch is None
    assert optimizer._compiled_refine is None
    assert optimizer._compiled_scores is None
    assert torch.equal(solution.params, expected.params)
    assert solution.robustness == expected.robustness


def test_the_loop_helpers_compute_what_the_batched_ones_do():
    """Each fallback against its batched stage, on the same batch."""
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    params = torch.randn(5, N_PARAMS, generator=torch.Generator().manual_seed(1))

    batched = optimizer._batched_rollout_eager(params, inputs)
    looped = optimizer._looped_rollout(params, inputs)
    assert torch.allclose(batched, looped, atol=1e-4, rtol=1e-4)
    for a, b in zip(
        optimizer._batched_scores_eager(looped), optimizer._looped_scores(looped), strict=True
    ):
        assert torch.allclose(a, b, atol=1e-4)
    for a, b in zip(
        optimizer._refine_losses(params, inputs, 2.0),
        optimizer._refine_losses_looped(params, inputs, 2.0),
        strict=True,
    ):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)
    for a, b in zip(
        optimizer._score_batch_eager(params, inputs, 2.0),
        optimizer._score_batch_looped(params, inputs, 2.0),
        strict=True,
    ):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)


def test_the_looped_refinement_reaches_every_seed_s_gradient():
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    seeds = torch.randn(3, N_PARAMS, generator=torch.Generator().manual_seed(2))
    batched = seeds.clone().requires_grad_(True)
    looped = seeds.clone().requires_grad_(True)
    optimizer._refine_losses(batched, inputs, 2.0)[0].sum().backward()
    optimizer._refine_losses_looped(looped, inputs, 2.0)[0].sum().backward()
    assert looped.grad is not None and batched.grad is not None
    assert torch.allclose(looped.grad, batched.grad, atol=1e-3, rtol=1e-3)


def test_a_distant_predicted_conflict_does_not_trigger_an_emergency_stop(optimizer):
    """Emergency braking is for what we cannot avoid, not for a forecast.

    Constant-velocity prediction of crossing traffic routinely says we will
    meet something three seconds out. That deserves slowing down -- which the
    optimizer does -- not seven metres per second squared of braking, which at
    10 Hz would then be re-decided a tenth of a second later.
    """
    centres, radii = stationary_actor(CONFIG, ahead_m=34.0)
    inputs = make_inputs(CONFIG, speed0_mps=9.0, actor_centres=centres, actor_radii=radii)
    solution = optimizer.solve(inputs)

    assert not solution.needs_fallback
    assert solution.imminent_rule is None
    # But it is unmistakably slowing for it.
    assert speeds(solution)[-1].item() < speeds(solution)[0].item()


def test_an_imminent_conflict_still_triggers_the_emergency_stop(optimizer):
    """The distinction has to cut both ways or the fallback is useless."""
    centres, radii = stationary_actor(CONFIG, ahead_m=2.0)
    inputs = make_inputs(CONFIG, speed0_mps=10.0, actor_centres=centres, actor_radii=radii)
    solution = optimizer.solve(inputs)

    assert solution.needs_fallback
    assert solution.imminent_rule == "collision_free"


def test_the_fallback_window_is_measured_in_the_opening_of_the_horizon(optimizer):
    """`imminent_hard_violation` judges only the first stretch of the plan."""
    from stl_driver.signals import signal_from_columns

    late = torch.full((CONFIG.horizon.n_steps,), 8.0)
    late[-5:] = -3.0  # a violation right at the end
    signal = signal_from_columns(clearance=late)
    assert optimizer.rules.imminent_hard_violation(signal, 12) is None
    per_rule = optimizer.rules.per_rule(signal)
    assert float(per_rule["collision_free"]) < 0.0

    early = torch.full((CONFIG.horizon.n_steps,), 8.0)
    early[3] = -3.0
    assert (
        optimizer.rules.imminent_hard_violation(signal_from_columns(clearance=early), 12)
        == "collision_free"
    )


def test_a_stationary_ego_does_not_emergency_brake_at_an_approaching_vehicle():
    """Braking is not a remedy for something our speed never caused.

    A vehicle moving towards a stopped ego violates `collision_free` exactly
    as badly under maximum braking. Standing on the brakes buys no safety and
    costs everything else -- no progress, and a vehicle stopped dead in
    traffic that did not expect it, which is how a stall becomes a rear-end.
    """
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    optimizer.solve(make_inputs(CONFIG, speed0_mps=5.0))

    centres, radii = stationary_actor(CONFIG, ahead_m=3.0)
    stopped = make_inputs(CONFIG, speed0_mps=0.0, actor_centres=centres, actor_radii=radii)
    solution = optimizer.solve(stopped)

    # The violation is still reported...
    assert float(solution.per_rule["collision_free"]) < 0.0
    # ...but the emergency plan is not pretended to be a remedy for it.
    assert not solution.needs_fallback


def test_a_moving_ego_still_emergency_brakes_for_the_same_obstacle():
    """The distinction is about our speed, not about the obstacle."""
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    optimizer.solve(make_inputs(CONFIG, speed0_mps=5.0))

    centres, radii = stationary_actor(CONFIG, ahead_m=3.0)
    moving = make_inputs(CONFIG, speed0_mps=9.0, actor_centres=centres, actor_radii=radii)
    solution = optimizer.solve(moving)

    assert solution.needs_fallback
    assert solution.imminent_rule == "collision_free"


# ---------------------------------------------------------------------------
# Which plan gets driven
# ---------------------------------------------------------------------------


def test_a_satisfying_plan_beats_a_higher_scoring_one_that_violates():
    """Satisfying the specification comes first; the objective only ranks."""
    from stl_driver.optimizer import _lexicographic_pick

    merit = torch.tensor([10.0, 1.0])
    robustness = torch.tensor([-0.5, 0.2])
    assert _lexicographic_pick(merit, robustness) == 1


def test_among_satisfying_plans_the_best_objective_wins():
    from stl_driver.optimizer import _lexicographic_pick

    merit = torch.tensor([1.0, 5.0, 3.0])
    robustness = torch.tensor([0.1, 0.2, 2.0])
    assert _lexicographic_pick(merit, robustness) == 1


def test_when_nothing_satisfies_the_objective_decides():
    """A third of city driving admits no satisfying plan at all."""
    from stl_driver.optimizer import _lexicographic_pick

    merit = torch.tensor([1.0, 7.0, 3.0])
    robustness = torch.tensor([-0.1, -2.0, -0.5])
    assert _lexicographic_pick(merit, robustness) == 1


def test_when_nothing_satisfies_a_plan_keeping_the_hard_rules_comes_first():
    from stl_driver.optimizer import _lexicographic_pick

    merit = torch.tensor([10.0, 1.0, 3.0])
    robustness = torch.tensor([-0.2, -0.5, -0.1])
    keeps_hard = torch.tensor([False, True, False])
    assert _lexicographic_pick(merit, robustness, keeps_hard) == 1


def test_the_hard_rule_tier_does_not_override_a_satisfying_plan():
    from stl_driver.optimizer import _lexicographic_pick

    merit = torch.tensor([10.0, 1.0, 3.0])
    robustness = torch.tensor([-0.2, -0.5, 0.1])
    keeps_hard = torch.tensor([True, True, False])
    assert _lexicographic_pick(merit, robustness, keeps_hard) == 2
    # Nor does it change anything when no plan, or every plan, keeps them.
    robustness = torch.tensor([-0.2, -0.5, -0.1])
    for keeps in (torch.zeros(3, dtype=torch.bool), torch.ones(3, dtype=torch.bool), None):
        assert _lexicographic_pick(merit, robustness, keeps) == 0


def _solve_on_signals(monkeypatch, signals, merit, speed0_mps=8.0):
    """Solve with the sampling stage scoring ``signals`` and no refinement.

    Row ``i`` of ``signals`` stands in for candidate ``i``'s rollout; the
    rest of the batch repeats the last row, at merit -100.
    """
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    inputs = make_inputs(CONFIG, speed0_mps=speed0_mps)

    def scored(candidates, _inputs):
        n = candidates.shape[0]
        batch = torch.cat([signals, signals[-1:].expand(n - len(signals), -1, -1)])
        merits = torch.cat([merit, torch.full((n - len(merit),), -100.0)])
        robustness = torch.stack([optimizer.rules.spec_robustness(s) for s in batch])
        return batch, merits.clone(), merits, robustness, True

    def no_refinement(seeds, _inputs, _started, _budget):
        return seeds[0], torch.zeros(()), -math.inf, -1, 0

    monkeypatch.setattr(optimizer, "_score_batch", scored)
    monkeypatch.setattr(optimizer, "_refine", no_refinement)
    return optimizer.solve(inputs)


def _clearance_signal(dip_at: int | None) -> torch.Tensor:
    """A plan whose clearance dips to -0.2 m at row ``dip_at``, and whose
    speed headroom violates the soft `speed_limit` so nothing satisfies."""
    clearance = constant(8.0)
    if dip_at is not None:
        clearance[dip_at] = -0.2
    return signal_from_columns(clearance=clearance, speed_headroom=constant(-2.0))


def test_the_fallback_is_not_summoned_while_some_plan_keeps_the_hard_rules(monkeypatch):
    """#2491: the merit-best plan breaches a hard rule in the opening second,
    another keeps every hard rule -- drive the other, no emergency stop."""
    imminent = _clearance_signal(dip_at=3)
    keeps = _clearance_signal(dip_at=None)
    solution = _solve_on_signals(
        monkeypatch, torch.stack([imminent, keeps]), torch.tensor([51.9, 46.6])
    )
    assert torch.equal(solution.signal, keeps)
    assert solution.robustness < 0.0  # nothing satisfied everything
    assert not solution.needs_fallback
    assert solution.imminent_rule is None


def test_the_fallback_is_still_summoned_when_every_plan_breaches_a_hard_rule(monkeypatch):
    early, later = _clearance_signal(dip_at=3), _clearance_signal(dip_at=6)
    solution = _solve_on_signals(
        monkeypatch, torch.stack([early, later]), torch.tensor([51.9, 46.6])
    )
    assert torch.equal(solution.signal, early)  # the objective decides, as before
    assert solution.needs_fallback
    assert solution.imminent_rule == "collision_free"


def test_a_satisfying_plan_is_picked_as_before(monkeypatch):
    satisfying = signal_from_columns(clearance=constant(8.0))
    keeps = _clearance_signal(dip_at=None)
    solution = _solve_on_signals(
        monkeypatch, torch.stack([keeps, satisfying]), torch.tensor([51.9, 46.6])
    )
    assert torch.equal(solution.signal, satisfying)
    assert solution.robustness >= 0.0
    assert not solution.needs_fallback


def test_the_hard_rule_check_matches_the_one_the_fallback_uses(optimizer):
    """`_keeps_hard_rules` is `imminent_hard_violation` over a batch."""
    signals = torch.stack(
        [_clearance_signal(dip_at=None), _clearance_signal(dip_at=3), _clearance_signal(dip_at=30)]
    )
    keeps = optimizer._keeps_hard_rules(signals)
    rows = optimizer._fallback_rows()
    expected = [optimizer.rules.imminent_hard_violation(s, rows) is None for s in signals]
    assert keeps.tolist() == expected == [True, False, True]
    assert optimizer._hard_window_looped(signals, rows).ge(0.0).tolist() == expected


def test_selection_does_not_reward_simply_stopping(optimizer):
    """The failure mode that ranking by robustness alone produces.

    Robustness is a minimum over rules, and a rule gated off by an obstruction
    contributes nothing to a minimum -- so where the liveness rules are
    excused, a halt violates nothing and outscores everything. Ranking on it
    makes stopping the answer to every hard question.
    """
    from stl_driver.optimizer import _lexicographic_pick

    # A halt that satisfies everything, and a plan that also satisfies
    # everything while actually going somewhere.
    stopped = signal_from_columns(speed=constant(0.0), clearance=constant(0.5))
    driving = signal_from_columns(speed=constant(7.0))
    with torch.no_grad():
        merit = torch.tensor(
            [float(optimizer.rules.objective(stopped)), float(optimizer.rules.objective(driving))]
        )
        robustness = torch.tensor(
            [
                float(optimizer.rules.spec_robustness(stopped)),
                float(optimizer.rules.spec_robustness(driving)),
            ]
        )
    assert _lexicographic_pick(merit, robustness) == 1


def test_the_compiled_paths_are_actually_used_when_present():
    """Compiling a function and then not calling it buys nothing.

    That is exactly what happened: `prepare` built a compiled `_refine_losses`
    and the refinement loop went on calling the eager one, so enabling
    `compile_search` sped up only the sampling stage -- which the profile says
    is the cheaper half. Refining a single seed costs more per step than
    scoring all sixty-six sampled candidates.

    Compilation itself takes about a minute, far too long for a unit test, so
    this substitutes a sentinel for the compiled artefact and checks it is
    reached.
    """
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    inputs = make_inputs(CONFIG, speed0_mps=6.0)
    calls: list[str] = []

    def spy_refine(params, inp, temperature):
        calls.append("refine")
        return optimizer._refine_losses(params, inp, temperature)

    def spy_scores(signals):
        calls.append("scores")
        return optimizer._batched_scores_eager(signals)

    optimizer._compiled_refine = spy_refine
    optimizer._compiled_scores = spy_scores
    optimizer.solve(inputs)

    assert "refine" in calls, "the refinement loop ignored the compiled forward pass"
    assert "scores" in calls, "candidate scoring ignored the compiled path"


def test_the_batch_of_one_shortcut_computes_the_same_thing():
    """Bypassing `vmap` at a batch of one must be invisible in the answer.

    It is there because `vmap` at a batch of one is pure dispatch overhead --
    15.06 ms against 10.64 for the same arithmetic called directly -- and the
    refinement runs a single seed by default. A shortcut that changed the
    numbers would be a different search wearing the same name.
    """
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    inputs = make_inputs(CONFIG, speed0_mps=7.0)
    params = torch.tensor([[0.4, -0.9, 0.2, 0.1, 0.6, -0.3]])

    shortcut_signals = optimizer._batched_rollout(params, inputs)
    batched_signals = torch.vmap(lambda p: rollout(p, inputs, CONFIG))(params)
    assert torch.allclose(shortcut_signals, batched_signals, atol=1e-5)

    shortcut_merit, shortcut_rob = optimizer._batched_scores_eager(shortcut_signals)
    batched = torch.vmap(optimizer.rules.merit_and_robustness)(batched_signals)
    assert torch.allclose(shortcut_merit, batched[0], atol=1e-4)
    assert torch.allclose(shortcut_rob, batched[1], atol=1e-4)

    losses, signals = optimizer._refine_losses(params.requires_grad_(True), inputs, 4.0)
    assert losses.shape == (1,)
    assert signals.shape[0] == 1
    assert torch.allclose(signals.detach(), batched_signals, atol=1e-5)


def test_a_failed_compile_is_not_retried_every_session(monkeypatch):
    """Each session calls `prepare`; a compile that failed once must not cost a
    minute inside every later `start_session` and its deadline."""
    calls = []

    def failing_compile(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("no compiler")

    monkeypatch.setattr(torch, "compile", failing_compile)
    optimizer = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    optimizer.prepare(make_inputs(CONFIG))
    optimizer.prepare(make_inputs(CONFIG))

    assert len(calls) == 1
    assert optimizer._compiled_batch is None


def test_a_warm_up_solve_that_fails_eagerly_too_is_raised_not_blamed_on_compile(
    monkeypatch, caplog
):
    """Only a solve that fails compiled and succeeds eagerly is a compile
    failure. Anything else is the search failing: it used to be logged as
    "torch.compile failed" and compilation turned off for it."""
    monkeypatch.setattr(torch, "compile", lambda fn, **_: fn)
    search = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)

    def broken(*_args, **_kwargs):
        raise ValueError("the search itself is broken")

    search.solve = broken  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING), pytest.raises(ValueError, match="itself is broken"):
        search.prepare(make_inputs(CONFIG))
    assert "torch.compile failed" not in caplog.text
    assert search._compiled_batch is not None
    assert search._compiled_refine is not None
    assert search._compiled_scores is not None


def test_a_warm_up_solve_that_fails_only_compiled_continues_eagerly(monkeypatch, caplog):
    """A compiled backward is built on the first `backward()`, out of
    `_vmapped`'s reach; the eager retry is what tells it apart."""
    monkeypatch.setattr(torch, "compile", lambda fn, **_: fn)
    search = RobustnessOptimizer(RuleSet(build_rules(CONFIG)), CONFIG)
    solve = search.solve
    calls: list[bool] = []

    def compiled_backward_fails(*args, **kwargs):
        compiled = search._compiled_refine is not None
        calls.append(compiled)
        if compiled:
            raise RuntimeError("compiled backward failed (simulated)")
        return solve(*args, **kwargs)

    search.solve = compiled_backward_fails  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        search.prepare(make_inputs(CONFIG))
    assert calls == [True, False]
    assert "the compiled search failed" in caplog.text
    assert search._compiled_batch is None
    assert search._compiled_refine is None
    assert search._compiled_scores is None
