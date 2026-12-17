# SPDX-License-Identifier: Apache-2.0
"""The specification, tested clause by clause.

Under exact min/max semantics a rule's robustness is a determinate number, not
merely a sign, so every test here asserts the value.  A sign-only test would
pass just as happily on a rule that reads the wrong column or applies the
wrong bound.

Each test builds a signal that satisfies everything comfortably and then
disturbs exactly one column, so a failure names its own cause.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from stl_driver.config import STLDriverConfig
from stl_driver.rules import RuleSet, build_rules
from stl_driver.signals import N_COLUMNS, signal_from_columns

CONFIG = STLDriverConfig()
T = CONFIG.horizon.n_steps
LIMITS = CONFIG.limits


@pytest.fixture(scope="module")
def rules() -> RuleSet:
    return RuleSet(build_rules(CONFIG))


def constant(value: float) -> torch.Tensor:
    return torch.full((T,), float(value))


def spike(baseline: float, value: float, at: int) -> torch.Tensor:
    values = constant(baseline)
    values[at] = value
    return values


def robustness(rules: RuleSet, name: str, signal: torch.Tensor) -> float:
    return float(rules.per_rule(signal)[name])


# ---------------------------------------------------------------------------
# Legality
# ---------------------------------------------------------------------------


def test_speed_limit_reports_the_tightest_headroom(rules):
    signal = signal_from_columns(speed_headroom=spike(4.0, 1.5, at=11))
    # Bound is `headroom > -tolerance`, so robustness is headroom + tolerance.
    expected = 1.5 + LIMITS.speed_tolerance_mps
    assert robustness(rules, "speed_limit", signal) == pytest.approx(expected)


def test_speed_limit_is_violated_by_exceeding_the_tolerance(rules):
    signal = signal_from_columns(speed_headroom=spike(4.0, -2.0, at=6))
    assert robustness(rules, "speed_limit", signal) == pytest.approx(
        -2.0 + LIMITS.speed_tolerance_mps
    )
    assert robustness(rules, "speed_limit", signal) < 0.0


def test_no_reverse_catches_a_single_negative_speed(rules):
    signal = signal_from_columns(speed=spike(6.0, -0.4, at=23))
    assert robustness(rules, "no_reverse", signal) == pytest.approx(-0.4 + 0.05)


def test_stop_on_red_is_vacuous_when_no_light_governs_us(rules):
    """An inactive light reads at least the gate magnitude, whatever the stop
    slack.

    This is the property that keeps an inapplicable rule from either dominating
    the objective or dragging the reported robustness around. Whenever no
    light governs us, perception sets the stop station to ``+inf`` and the
    stop slack sits at its cap, `saturation_m`, so that is what the rule reads
    then -- 100, not the gate's 20 (#2491).
    """
    signal = signal_from_columns(
        light_gate=constant(-LIMITS.gate_magnitude_m),
        stop_slack=constant(-30.0),  # deep violation, but no light applies
    )
    assert robustness(rules, "stop_on_red", signal) == pytest.approx(LIMITS.gate_magnitude_m)

    no_light = signal_from_columns(
        light_gate=constant(-LIMITS.gate_magnitude_m),
        stop_slack=constant(LIMITS.saturation_m),
    )
    assert robustness(rules, "stop_on_red", no_light) == pytest.approx(LIMITS.saturation_m)


def test_stop_on_red_reports_the_stop_line_overshoot_when_active(rules):
    signal = signal_from_columns(
        light_gate=constant(LIMITS.gate_magnitude_m),
        stop_slack=spike(15.0, -2.5, at=30),
    )
    assert robustness(rules, "stop_on_red", signal) == pytest.approx(-2.5)


def test_stop_on_red_is_satisfied_when_the_plan_stops_short(rules):
    signal = signal_from_columns(
        light_gate=constant(LIMITS.gate_magnitude_m),
        stop_slack=constant(3.0),
    )
    assert robustness(rules, "stop_on_red", signal) == pytest.approx(3.0)


def test_the_gate_is_large_enough_for_a_realistic_overshoot(rules):
    """Guards the sizing argument in `Limits.gate_magnitude_m`.

    Anything a driver would recognise as running a light must be reported
    faithfully rather than clipped at the gate.
    """
    overshoot = 8.0
    signal = signal_from_columns(
        light_gate=constant(LIMITS.gate_magnitude_m),
        stop_slack=constant(-overshoot),
    )
    assert robustness(rules, "stop_on_red", signal) == pytest.approx(-overshoot)


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------


def test_collision_free_reports_the_closest_approach(rules):
    signal = signal_from_columns(clearance=spike(20.0, 0.3, at=15))
    assert robustness(rules, "collision_free", signal) == pytest.approx(0.3)


def test_collision_free_is_violated_by_any_overlap(rules):
    signal = signal_from_columns(clearance=spike(20.0, -0.7, at=15))
    assert robustness(rules, "collision_free", signal) == pytest.approx(-0.7)


def test_safe_headway_reports_the_tightest_following_slack(rules):
    signal = signal_from_columns(headway_slack=spike(30.0, -1.25, at=9))
    assert robustness(rules, "safe_headway", signal) == pytest.approx(-1.25)


def test_stay_on_route_reports_the_remaining_distance(rules):
    signal = signal_from_columns(route_slack=spike(40.0, 2.0, at=T - 1))
    assert robustness(rules, "stay_on_route", signal) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Lane keeping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_lane_keeping_is_symmetric_and_zero_at_the_boundary(rules, sign):
    signal = signal_from_columns(lateral_offset=constant(sign * LIMITS.lane_half_width_m))
    assert robustness(rules, "lane_keeping", signal) == pytest.approx(0.0, abs=1e-6)


def test_lane_keeping_reports_the_worst_excursion(rules):
    signal = signal_from_columns(lateral_offset=spike(0.0, -1.0, at=20))
    assert robustness(rules, "lane_keeping", signal) == pytest.approx(
        LIMITS.lane_half_width_m - 1.0
    )


def test_lane_keeping_opens_at_half_a_second_not_one_step_later(rules):
    """Row ``k`` is the state at ``(k + 1) * step_s``, so 0.5 s is row 4.

    The window used to start at row 5 -- 0.6 s -- because `Horizon.index_at`
    read ``round(seconds / step_s)`` as the row for a time.
    """
    half_second = round(0.5 / CONFIG.horizon.step_s) - 1
    at_half_second = signal_from_columns(lateral_offset=spike(0.0, 3.0, at=half_second))
    assert robustness(rules, "lane_keeping", at_half_second) == pytest.approx(
        LIMITS.lane_half_width_m - 3.0
    )
    # The step before is the opening moment the rule deliberately ignores.
    just_before = signal_from_columns(lateral_offset=spike(0.0, 3.0, at=half_second - 1))
    assert robustness(rules, "lane_keeping", just_before) == pytest.approx(LIMITS.lane_half_width_m)


# ---------------------------------------------------------------------------
# Comfort
# ---------------------------------------------------------------------------


def test_comfort_reports_the_tightest_of_its_six_bounds(rules):
    """A jerk spike must be the binding term even with accel slack to spare."""
    signal = signal_from_columns(
        accel=constant(0.5),
        jerk=spike(0.0, 3.6, at=17),
        lateral_accel=constant(0.2),
    )
    assert robustness(rules, "comfort", signal) == pytest.approx(LIMITS.max_jerk_mps3 - 3.6)


def test_comfort_catches_harsh_braking(rules):
    signal = signal_from_columns(accel=spike(0.0, -5.0, at=4))
    assert robustness(rules, "comfort", signal) == pytest.approx(LIMITS.max_decel_mps2 - 5.0)


def test_comfort_catches_a_sharp_lateral_swerve(rules):
    signal = signal_from_columns(lateral_accel=spike(0.0, 3.0, at=8))
    assert robustness(rules, "comfort", signal) == pytest.approx(LIMITS.max_lat_accel_mps2 - 3.0)


# ---------------------------------------------------------------------------
# Liveness
# ---------------------------------------------------------------------------


def test_makes_progress_takes_the_best_moment_in_the_horizon(rules):
    """`Eventually` is a max over time -- reaching the target once suffices."""
    signal = signal_from_columns(progress_slack=spike(-5.0, 2.0, at=T - 1))
    assert robustness(rules, "makes_progress", signal) == pytest.approx(2.0)


def test_makes_progress_fails_when_the_plan_never_covers_the_distance(rules):
    signal = signal_from_columns(progress_slack=constant(-7.5))
    assert robustness(rules, "makes_progress", signal) == pytest.approx(-7.5)


# ---------------------------------------------------------------------------
# The specification as a whole
# ---------------------------------------------------------------------------


def test_spec_robustness_is_the_minimum_over_the_rules(rules):
    """What makes the per-rule breakdown a decomposition rather than an aside."""
    signal = signal_from_columns(
        clearance=spike(20.0, 0.4, at=3),
        headway_slack=spike(30.0, 1.1, at=7),
        lateral_offset=spike(0.0, 0.9, at=12),
    )
    per_rule = rules.per_rule(signal)
    assert float(rules.spec_robustness(signal)) == pytest.approx(
        min(float(value) for value in per_rule.values())
    )


def test_an_all_satisfying_signal_has_positive_robustness(rules):
    signal = signal_from_columns(speed=constant(6.0))
    assert float(rules.spec_robustness(signal)) > 0.0


def test_hard_violations_are_detected_for_the_fallback(rules):
    signal = signal_from_columns(clearance=spike(20.0, -1.0, at=15))
    per_rule = rules.per_rule(signal)
    assert any(float(per_rule[name]) < 0.0 for name in rules.hard_rules)
    assert rules.worst_violated(per_rule) == "collision_free"


def test_a_soft_violation_does_not_trigger_the_fallback(rules):
    signal = signal_from_columns(lateral_offset=spike(0.0, 1.4, at=15))
    per_rule = rules.per_rule(signal)
    assert not any(float(per_rule[name]) < 0.0 for name in rules.hard_rules)
    assert rules.worst_violated(per_rule) == "lane_keeping"


# ---------------------------------------------------------------------------
# The objective
# ---------------------------------------------------------------------------


def test_the_objective_shows_diminishing_returns_past_the_margin(rules):
    """Slack beyond the margin must all but stop earning reward.

    This is what lets the liveness rules win once safety is comfortably met --
    without it the search buys clearance it does not need instead of driving.
    The saturation is a ``tanh`` rather than a clamp, so the reward decays
    asymptotically instead of stopping dead; what matters is that the marginal
    value collapses.
    """

    def objective_at(clearance: float) -> float:
        return float(rules.objective(signal_from_columns(clearance=constant(clearance))))

    # Equal-width windows, so this compares marginal rates rather than spans.
    gain_below_margin = objective_at(1.8) - objective_at(0.2)
    gain_far_beyond = objective_at(6.6) - objective_at(5.0)
    assert gain_below_margin > 0.0
    assert gain_far_beyond < 0.05 * gain_below_margin  # over an order of magnitude


def test_the_objective_still_rewards_slack_below_the_margin(rules):
    tight = signal_from_columns(clearance=constant(0.2))
    comfortable = signal_from_columns(clearance=constant(1.8))
    assert float(rules.objective(comfortable)) > float(rules.objective(tight))


def test_a_deep_hard_violation_is_penalised_without_limit(rules):
    """Hard rules saturate only above; severity always registers.

    A soft rule would flatten out, but "twice as far into an obstacle" has to
    keep scoring worse or the optimizer has no reason to climb back out.

    Measured on a rule set holding `collision_free` alone. Clearance appears
    in two rules now -- it also tells the liveness rules whether something is
    obstructing us -- so varying it moves more than one term of the full
    objective, and the isolation is what makes the arithmetic checkable.
    """
    from stl_driver.ruleset import RuleSet

    collision_free = RuleSet(tuple(rule for rule in rules.rules if rule.name == "collision_free"))

    def objective_at(clearance: float) -> float:
        return float(collision_free.objective(signal_from_columns(clearance=constant(clearance))))

    assert objective_at(-1.0) - objective_at(-6.0) == pytest.approx(50.0, rel=1e-3)
    assert objective_at(-6.0) - objective_at(-11.0) == pytest.approx(50.0, rel=1e-3)


def test_a_deep_soft_violation_is_bounded_in_influence(rules):
    """And the converse: a preference cannot escalate without limit."""

    def objective_at(offset: float) -> float:
        return float(rules.objective(signal_from_columns(lateral_offset=constant(offset))))

    near = objective_at(2.0) - objective_at(4.0)
    far = objective_at(8.0) - objective_at(10.0)
    assert far < 0.05 * near


def test_the_objective_prefers_progress_once_safety_is_satisfied(rules):
    """The anti-parking property, stated at the objective level."""
    parked = signal_from_columns(speed=constant(0.0), progress_slack=constant(-16.0))
    driving = signal_from_columns(speed=constant(8.0), progress_slack=constant(0.5))
    assert float(rules.objective(driving)) > float(rules.objective(parked))


def test_the_objective_prefers_safety_over_progress_when_they_conflict(rules):
    """And the reverse: progress must never buy its way through a collision."""
    unsafe_but_moving = signal_from_columns(
        speed=constant(10.0), progress_slack=constant(4.0), clearance=constant(-1.0)
    )
    safe_but_stopped = signal_from_columns(
        speed=constant(0.0), progress_slack=constant(-16.0), clearance=constant(3.0)
    )
    assert float(rules.objective(safe_but_stopped)) > float(rules.objective(unsafe_but_moving))


def test_every_rule_has_a_description(rules):
    """`stl-driver explain` renders these; an empty one is a silent gap."""
    assert all(rule.description for rule in rules.rules)


def test_the_rule_set_covers_the_four_declared_families(rules):
    expected = {
        "speed_limit",
        "no_reverse",
        "stop_on_red",
        "stop_at_route_end",
        "collision_free",
        "safe_headway",
        "stay_on_route",
        "lane_keeping",
        "comfort",
        "makes_progress",
    }
    assert set(rules.names) == expected


def test_rule_windows_follow_the_horizon_rather_than_hardcoded_indices():
    """A rule's window must mean seconds whatever the step size is.

    Intervals are indices, so a rule that hardcoded 10 would silently become a
    half-second window if `step_s` were halved.
    """
    from stl_driver.config import Horizon

    fine = STLDriverConfig(horizon=Horizon(n_steps=80, step_s=0.05))
    assert fine.horizon.index_at(1.0) == 19  # row k is (k + 1) * step_s
    assert fine.horizon.rows_within(1.0) == 20
    build_rules(fine)  # must construct without tripping the interval guard

    tiny = STLDriverConfig(horizon=Horizon(n_steps=4, step_s=0.1))
    build_rules(tiny)  # windows clamp into the horizon rather than overflowing


@pytest.mark.parametrize("step_s", [0.1, 0.05, 0.2])
def test_index_at_names_the_row_sampled_at_that_time(step_s):
    """The rollout samples row ``k`` at ``(k + 1) * step_s``; `index_at` inverts that."""
    from stl_driver.config import Horizon

    horizon = Horizon(n_steps=int(round(4.0 / step_s)), step_s=step_s)
    times = (torch.arange(horizon.n_steps, dtype=torch.float64) + 1.0) * step_s
    for row in range(horizon.n_steps):
        seconds = float(times[row])
        assert horizon.index_at(seconds) == row
        # A count of the rows up to and including that one.
        assert horizon.rows_within(seconds) == row + 1


def test_index_at_and_rows_within_clamp_into_the_horizon():
    from stl_driver.config import Horizon

    horizon = Horizon(n_steps=40, step_s=0.1)
    assert horizon.index_at(0.0) == 0  # now is not a row; the first one is
    assert horizon.index_at(0.5) == 4
    assert horizon.index_at(99.0) == horizon.n_steps - 1
    assert horizon.rows_within(0.0) == 0
    assert horizon.rows_within(1.2) == 12
    assert horizon.rows_within(99.0) == horizon.n_steps


def test_a_rule_whose_interval_overflows_the_horizon_is_rejected():
    """The guard that stops an overflowing window reading as -1e9."""
    from stl_driver.ruleset import Rule, validate_rules
    from stl_driver.signals import Col, column
    from stl_driver.stl_backend import Always

    bad = Rule(
        "overflowing",
        Always(column("speed", Col.SPEED) > 0.0, interval=[0, T + 3]),
        weight=1.0,
        margin=1.0,
        description="deliberately malformed",
    )
    with pytest.raises(ValueError, match="does not fit"):
        validate_rules((bad,), T)


def _bounded_hard_rule():
    from stl_driver.ruleset import Rule
    from stl_driver.signals import Col, column
    from stl_driver.stl_backend import Always

    return Rule(
        "bounded_and_hard",
        Always(column("speed", Col.SPEED) > 0.0, interval=[0, T - 1]),
        weight=1.0,
        margin=1.0,
        hard=True,
    )


def test_a_hard_rule_with_a_bounded_interval_is_rejected():
    """The emergency-stop check cuts the signal to its opening rows, where a
    bounded window is padded with -1e9: such a rule passed validation and
    then summoned the fallback on every step."""
    from stl_driver.ruleset import validate_rules

    rule = _bounded_hard_rule()
    # What it would have done: a plan satisfying it everywhere reads -1e9.
    window = CONFIG.horizon.rows_within(CONFIG.optimizer.fallback_window_s)
    satisfying = signal_from_columns(speed=constant(8.0))
    assert RuleSet((rule,)).imminent_hard_violation(satisfying, window) == "bounded_and_hard"
    with pytest.raises(ValueError, match="hard rules must be unbounded"):
        validate_rules((rule,), T)


def test_a_supplied_specification_is_validated_too():
    from stl_driver.policy import EgoPolicy

    with pytest.raises(ValueError, match="hard rules must be unbounded"):
        EgoPolicy(rules=RuleSet((_bounded_hard_rule(),)))


@pytest.mark.parametrize("cruise", [4.0, 8.0, 20.0])
def test_the_shipped_specification_passes_validation(cruise):
    """`build_rules` validates what it builds; every hard rule it ships is
    unbounded."""
    from stl_driver.ruleset import validate_rules

    config = STLDriverConfig(cruise_speed_mps=cruise)
    rules = build_rules(config)
    validate_rules(rules, config.horizon.n_steps)
    assert any(rule.hard for rule in rules)


def _rule(weight: float, margin: float):
    from stl_driver.ruleset import Rule
    from stl_driver.signals import Col, column

    return Rule("probe", column("speed", Col.SPEED) > 0.0, weight=weight, margin=margin)


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), 0.0])
def test_a_weight_that_is_not_finite_and_positive_is_rejected(weight):
    from stl_driver.ruleset import validate_rules

    with pytest.raises(ValueError, match="non-positive weight"):
        validate_rules((_rule(weight, 1.0),), T)


@pytest.mark.parametrize("margin", [float("nan"), 0.0])
def test_a_margin_that_is_nan_or_not_positive_is_rejected(margin):
    from stl_driver.ruleset import validate_rules

    with pytest.raises(ValueError, match="non-positive margin"):
        validate_rules((_rule(1.0, margin),), T)


def test_an_infinite_margin_is_accepted_as_unsaturated():
    """`RuleSet._saturate` reads an infinite margin as "do not saturate"."""
    from stl_driver.ruleset import validate_rules

    validate_rules((_rule(1.0, math.inf),), T)

    # The probe rule's robustness is the speed; unsaturated, the objective is
    # that robustness itself -- not `inf * tanh(rho / inf)`, which is NaN, nor
    # anything a finite margin would have levelled off.
    unsaturated = RuleSet((_rule(1.0, math.inf),))
    for speed in (0.5, 50.0, 5000.0):
        signal = signal_from_columns(speed=constant(speed))
        assert float(unsaturated.objective(signal)) == pytest.approx(speed)
        merit, _ = unsaturated.merit_and_robustness(signal)
        assert float(merit) == pytest.approx(speed)


@pytest.mark.parametrize("temperature", [float("nan"), float("inf"), 0.0])
def test_a_smoothing_temperature_that_is_not_finite_and_positive_is_rejected(temperature):
    from stl_driver.stl_backend import smooth

    with pytest.raises(ValueError, match="temperature must be positive"):
        smooth(temperature)


def test_margins_and_weights_are_positive_and_finite(rules):
    assert all(rule.weight > 0.0 for rule in rules.rules)
    assert all(rule.margin > 0.0 for rule in rules.rules)
    # Finiteness is the safety property: see `RuleSet.objective`.
    assert all(math.isfinite(rule.margin) for rule in rules.rules)


# ---------------------------------------------------------------------------
# Swapping the specification out
# ---------------------------------------------------------------------------


def test_a_different_specification_can_be_supplied_without_editing_anything():
    """`rules.py` is meant to be replaceable, so this is the contract for it.

    A caller hands `EgoPolicy` its own rule set; nothing in the package needs
    editing or monkey-patching for the vehicle to drive by different rules.
    """
    from stl_driver.policy import EgoPolicy
    from stl_driver.ruleset import Rule, RuleSet
    from stl_driver.signals import Col, column
    from stl_driver.stl_backend import Always

    crawl = RuleSet(
        (
            Rule(
                "never_exceed_walking_pace",
                Always(column("speed", Col.SPEED) < 1.4),
                weight=1.0,
                margin=1.0,
                hard=True,
                description="A deliberately different specification.",
            ),
        )
    )
    policy = EgoPolicy(rules=crawl)
    assert policy.rules.names == ("never_exceed_walking_pace",)

    signal = signal_from_columns(speed=constant(9.0))
    assert float(policy.rules.spec_robustness(signal)) < 0.0
    assert float(policy.rules.spec_robustness(signal_from_columns(speed=constant(0.5)))) > 0.0


def test_the_machinery_does_not_depend_on_this_particular_specification():
    """`ruleset` must stay generic, or swapping the spec means editing it too.

    Checked structurally rather than by grepping prose: what matters is that
    the machinery imports nothing that knows about driving, and defines no
    rules of its own.
    """
    import ast
    import pathlib as _pathlib

    from stl_driver import ruleset

    tree = ast.parse(_pathlib.Path(ruleset.__file__).read_text())
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    domain = {"stl_driver.signals", "stl_driver.config", "stl_driver.rules"}
    assert not (imported & domain), f"machinery imports {imported & domain}"

    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "build_rules" not in defined


def test_the_liveness_gate_excuses_an_obstruction_that_is_not_a_lead_vehicle(rules):
    """Crossing traffic and vehicles alongside stop a car too.

    Gating only on the lead vehicle missed most of what actually holds a car
    up in a city: measured over 500 steps, 90 of 165 reported `makes_progress`
    violations had no lead vehicle at all but something within two metres.
    """
    blocked = signal_from_columns(
        speed=constant(0.0), progress_slack=constant(-12.0), clearance=constant(0.5)
    )
    assert robustness(rules, "makes_progress", blocked) > 0.0


def test_the_progress_gate_looks_at_the_whole_horizon_not_just_now(rules):
    """A road clear now and blocked in two seconds is not one to accelerate down.

    `makes_progress` is about distance covered *over* the horizon, so asking
    only about this instant is the wrong question -- and demanding progress
    there demands a plan the safety rules forbid.
    """
    clear_then_blocked = torch.full((T,), 40.0)
    clear_then_blocked[20:] = 0.5
    signal = signal_from_columns(
        speed=constant(0.0), progress_slack=constant(-12.0), clearance=clear_then_blocked
    )
    assert robustness(rules, "makes_progress", signal) > 0.0


def test_a_genuinely_clear_road_still_demands_progress(rules):
    """The gate must not become an excuse for never moving."""
    idle = signal_from_columns(speed=constant(0.0), progress_slack=constant(-12.0))
    assert robustness(rules, "makes_progress", idle) < 0.0


def test_the_combined_score_equals_the_two_it_replaces(rules):
    """`merit_and_robustness` is an optimisation, so it must change nothing.

    It evaluates each rule once and reduces the results two ways, where
    `objective` and `spec_robustness` each evaluated the whole set separately.
    That is only sound because the specification's conjunction *is* the minimum
    over the rules -- the same property that makes the per-rule breakdown in
    `debug_scalars` a decomposition rather than a parallel calculation.
    """
    generator = torch.Generator().manual_seed(0)
    for _ in range(8):
        signal = torch.randn(T, N_COLUMNS, generator=generator) * 4.0
        merit, robustness = rules.merit_and_robustness(signal)
        assert float(merit) == pytest.approx(float(rules.objective(signal)), abs=1e-3)
        assert float(robustness) == pytest.approx(float(rules.spec_robustness(signal)), abs=1e-3)


def test_the_reported_robustness_is_still_the_conjunction(rules):
    """`spec_robustness` takes the minimum rather than evaluating the tree.

    The two agree by definition -- a conjunction *is* the minimum over its
    parts -- and this keeps them honest, because `self.spec` remains the
    written specification even though the hot path no longer evaluates it.
    """
    generator = torch.Generator().manual_seed(7)
    for _ in range(8):
        signal = torch.randn(T, N_COLUMNS, generator=generator) * 4.0
        assert float(rules.spec_robustness(signal)) == pytest.approx(
            float(rules.spec.robustness(signal, approx_method="true")), abs=1e-3
        )


def test_readme_states_the_comfort_bounds() -> None:
    """The README's comfort line names the strict bounds the rule applies."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    line = next(row for row in readme.splitlines() if row.startswith("comfort "))
    bounds = f"-{LIMITS.max_decel_mps2:g} < accel < {LIMITS.max_accel_mps2:g}"
    assert bounds in line
    assert f"|jerk| < {LIMITS.max_jerk_mps3:g}" in line
    assert f"|lat_accel| < {LIMITS.max_lat_accel_mps2:g}" in line


@pytest.mark.parametrize(
    "fields",
    [{"n_steps": 0}, {"n_steps": -1}, {"step_s": 0.0}, {"step_s": -0.1}, {"step_s": float("nan")}],
)
def test_a_horizon_that_is_empty_or_runs_backwards_is_rejected(fields):
    from stl_driver.config import Horizon

    with pytest.raises(ValueError, match="must be positive"):
        Horizon(**fields)
