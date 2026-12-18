//! Finding the plan that best satisfies the specification (`optimizer.py`).
//!
//! **Sample first**: a quasi-random sweep of the six-dimensional parameter
//! box plus three fixed plans (last step's, hold speed, brake), scored
//! exactly -- robust to a landscape that is flat wherever a plan already
//! passes through an obstacle. **Then descend**: a few Adam steps from the
//! best samples against a smoothed objective whose gradient comes from one
//! [`Dual`]`<6>` evaluation per seed, exact to rounding -- what turns "brake
//! somewhat" into "brake exactly hard enough to stop at the line".
//!
//! Throughout, the *scoring* function is the weighted objective while the
//! *acceptance* test is the plain specification (see [`crate::ruleset`]).

use crate::config::{Horizon, Limits, StlDriverConfig};
use crate::real::Dual;
use crate::rollout::{
    kinematics, knot_step_limit, knot_times_s, rollout, Params, RolloutInputs, N_PARAMS,
};
use crate::ruleset::RuleSet;
use crate::signals::{col, Signal};
use crate::sobol;
use crate::stl::Eval;

/// Where each of the three fixed plans sits in the candidate batch, counted
/// from its end: the quasi-random sweep occupies everything before them.
pub const WARM_START_ROW: usize = 3;
pub const HOLD_ROW: usize = 2;
pub const BRAKE_ROW: usize = 1;

/// How much more a plan may exceed a hard speed zone than the plan that
/// exceeds it least, at its worst over the horizon, m/s, and still count as
/// keeping it: room for the rounding of an integration, not a tolerance.
pub const ZONE_SLACK_MPS: f64 = 0.1;

/// A source of elapsed time, for the optional refinement budget and for
/// reporting how long a solve took. The decision path reads no clock of its
/// own: without one, the budget is not applied and the solve reports 0 s.
pub trait Clock {
    /// Seconds since some fixed origin.
    fn now_s(&mut self) -> f64;
}

/// The chosen plan, and enough about the search to explain it
/// (`PlanSolution`).
#[derive(Clone, Debug, PartialEq)]
pub struct PlanSolution {
    pub params: Params,
    pub signal: Signal<f64>,
    pub robustness: f64,
    /// Each rule's exact robustness, in rule order.
    pub per_rule: Vec<(String, f64)>,
    /// Best candidates from the sampling stage, for the sampled trajectories.
    pub alternatives: Vec<Params>,
    pub n_refine_steps: usize,
    pub solve_seconds: f64,
    /// Set when the chosen plan violates a hard rule within the fallback
    /// window and braking can still help.
    pub needs_fallback: bool,
    /// Which hard rule that was, if any.
    pub imminent_rule: Option<String>,
    /// The worst-violated rule, or `None` when all are satisfied.
    pub worst_rule: Option<String>,
}

/// Searches plan space for the highest-robustness trajectory
/// (`RobustnessOptimizer`).
#[derive(Clone, Debug)]
pub struct Optimizer {
    pub config: StlDriverConfig,
    pub rules: RuleSet,
    seeds: Vec<Params>,
}

/// One candidate's exact scores.
struct Scored {
    signal: Signal<f64>,
    merit: f64,
    robustness: f64,
    /// How far over the hard speed zones the plan goes at worst over the
    /// horizon, m/s ([`zone_excess`]).
    zone_excess: f64,
}

impl Optimizer {
    pub fn new(rules: RuleSet, config: StlDriverConfig) -> Optimizer {
        let seeds = build_seeds(&config);
        Optimizer {
            config,
            rules,
            seeds,
        }
    }

    /// An optimizer whose sampling sweep is `seeds` rather than the Sobol
    /// draw: for reproducing another implementation's search.
    pub fn with_seeds(rules: RuleSet, config: StlDriverConfig, seeds: Vec<Params>) -> Optimizer {
        Optimizer {
            config,
            rules,
            seeds,
        }
    }

    /// The quasi-random parameter seeds, drawn once and reused every step.
    pub fn seeds(&self) -> &[Params] {
        &self.seeds
    }

    /// The sampling stage's batch: the sweep, then the warm start (hold
    /// speed when there is none), hold speed and a comfortable stop.
    pub fn candidates(&self, warm_start: Option<&Params>, accel0_mps2: f64) -> Vec<Params> {
        let limits = &self.config.limits;
        let horizon = &self.config.horizon;
        let hold = accel_params(0.0, limits, accel0_mps2, horizon);
        let brake = accel_params(-limits.max_decel_mps2 * 0.9, limits, accel0_mps2, horizon);
        let mut out = self.seeds.clone();
        out.push(*warm_start.unwrap_or(&hold));
        out.push(hold);
        out.push(brake);
        out
    }

    fn fallback_rows(&self) -> usize {
        self.config
            .horizon
            .rows_within(self.config.optimizer.fallback_window_s)
            .max(2)
    }

    fn score(&self, params: &Params, inputs: &RolloutInputs, slowing: &[f64]) -> Scored {
        let signal = rollout(params, inputs, &self.config);
        self.scored(signal, inputs, slowing)
    }

    fn scored(&self, signal: Signal<f64>, inputs: &RolloutInputs, slowing: &[f64]) -> Scored {
        let (merit, robustness) = self.rules.merit_and_robustness(&signal);
        Scored {
            zone_excess: zone_excess(&signal, inputs, slowing, &self.config),
            signal,
            merit,
            robustness,
        }
    }

    /// Where each of `scored` ranks before its objective is compared
    /// (`_tier`), the sum of: [`SATISFIES`] for a plan satisfying the whole
    /// specification; [`KEEPS_ZONE`] for one exceeding the hard speed zones
    /// by no more than `zone_bar` ([`zone_excess`]); and, when no plan
    /// satisfies the specification, [`KEEPS_HARD`] for one keeping every
    /// hard rule over the fallback window (all do when there is none).
    fn tiers(&self, scored: &[Scored], zone_bar: f64) -> Vec<i32> {
        let keeps_zone: Vec<bool> = scored.iter().map(|s| s.zone_excess <= zone_bar).collect();
        let keeps_hard = if scored.iter().any(|s| s.robustness >= 0.0) {
            // Some plan satisfies the specification: this tier cannot
            // change the pick.
            None
        } else {
            let rows = self.fallback_rows();
            Some(
                scored
                    .iter()
                    .map(
                        |s| match self.rules.hard_window_robustness(&s.signal, rows) {
                            Ok(r) => r >= 0.0,
                            // No hard rule: every plan keeps them all.
                            Err(_) => true,
                        },
                    )
                    .collect::<Vec<_>>(),
            )
        };
        tiers(scored, &keeps_zone, keeps_hard.as_deref())
    }

    /// The plan that settles at the hard speed zones' limit a knot interval
    /// ahead -- a seed the sweep is unlikely to hold: few of its plans keep
    /// to a speed exactly; `None` where no hard zone binds.
    fn zone_params(&self, inputs: &RolloutInputs) -> Option<Params> {
        let limits = &self.config.limits;
        let horizon = &self.config.horizon;
        let spacing = knot_times_s(horizon)[1];
        let ahead = inputs.station0_m + inputs.speed0_mps.max(0.0) * spacing;
        let target = inputs
            .speed_zones
            .iter()
            .filter(|z| z.hard)
            .map(|z| z.limit_m(ahead, limits.speed_tolerance_mps))
            .fold(inputs.speed_limit_mps, f64::min);
        if !target.is_finite() || target >= inputs.speed_limit_mps {
            return None;
        }
        // A linear ramp to `a` over the first interval and back to 0 over
        // the second changes the speed by `a0 / 2 + a`.
        let accel = (target - inputs.speed0_mps - 0.5 * inputs.accel0_mps2)
            .clamp(-limits.pace_accel_mps2, limits.pace_accel_mps2);
        Some(knot_params(
            [accel, 0.0, 0.0, 0.0],
            limits,
            inputs.accel0_mps2,
            horizon,
        ))
    }

    /// The speeds of the plan that slows down at `pace_accel_mps2`, which
    /// [`zone_excess`] holds a plan to while the ego is over a hard speed
    /// zone already; none without one.
    fn slowing_speeds(&self, inputs: &RolloutInputs) -> Vec<f64> {
        if !inputs.speed_zones.iter().any(|z| z.hard) {
            return Vec::new();
        }
        let limits = &self.config.limits;
        let params = accel_params(
            -limits.pace_accel_mps2,
            limits,
            inputs.accel0_mps2,
            &self.config.horizon,
        );
        kinematics(&params, inputs, &self.config).speed
    }

    /// Whether stopping harder can change anything: only while moving.
    fn braking_can_help(&self, inputs: &RolloutInputs) -> bool {
        inputs.speed0_mps > self.config.limits.creep_speed_mps
    }

    /// Search for the plan that best satisfies the specification (`solve`).
    ///
    /// `clock`, when given, times the solve and lets
    /// `OptimizerConfig::time_budget_s` cut refinement short; without one
    /// every refinement step is taken.
    pub fn solve(
        &self,
        inputs: &RolloutInputs,
        warm_start: Option<&Params>,
        mut clock: Option<&mut dyn Clock>,
    ) -> PlanSolution {
        let started = clock.as_mut().map(|c| c.now_s());
        let settings = &self.config.optimizer;

        let mut candidates = self.candidates(warm_start, inputs.accel0_mps2);
        if let Some(params) = self.zone_params(inputs) {
            // Among the sweep: the fixed plans keep their places at the end.
            candidates.insert(candidates.len() - WARM_START_ROW, params);
        }
        let slowing = self.slowing_speeds(inputs);
        let smoothed = Eval::Softmax(settings.temperature_start);
        let mut scores = Vec::with_capacity(candidates.len());
        let mut scored = Vec::with_capacity(candidates.len());
        for params in &candidates {
            let s = self.score(params, inputs, &slowing);
            scores.push(self.rules.objective(&s.signal, smoothed));
            scored.push(s);
        }
        let order = argsort_descending(&scores);
        let n_seeds = settings.n_refine_seeds.min(candidates.len()).max(1);
        let mut seeds: Vec<Params> = order[..n_seeds].iter().map(|i| candidates[*i]).collect();

        // The plan driven is the best *exact* objective among the best tier
        // (satisfying, else keeping the hard rules over the fallback window).
        // A hard speed zone is kept as nearly as the plan keeping it best
        // keeps it -- the comfortable stop is among them -- whatever else
        // that costs: no other rule buys a faster pass through it.
        let zone_bar = scored
            .iter()
            .map(|s| s.zone_excess)
            .fold(f64::INFINITY, f64::min)
            + ZONE_SLACK_MPS;
        let tiers = self.tiers(&scored, zone_bar);
        let mut best_sample = lexicographic_pick(&scored, &tiers);
        let mut best_tier = tiers[best_sample];
        let mut best_merit = scored[best_sample].merit;

        // Carry on from last step's plan unless something is meaningfully
        // better: continuity is what stops the commanded speed jittering.
        let margin = settings.continuity_margin;
        let mut carried_chosen = false;
        if warm_start.is_some() && margin > 0.0 {
            let carried = candidates.len() - WARM_START_ROW;
            let carried_tier = tiers[carried];
            if carried_tier >= best_tier && scored[carried].merit >= best_merit - margin {
                best_sample = carried;
                best_tier = carried_tier;
                best_merit = scored[carried].merit;
                carried_chosen = true;
                seeds.pop();
                seeds.insert(0, candidates[carried]);
            }
        }
        let mut best_params = candidates[best_sample];
        let mut best_signal = scored[best_sample].signal.clone();

        let alternatives: Vec<Params> = order
            .iter()
            .filter(|i| **i != best_sample)
            .take(settings.n_reported_candidates)
            .map(|i| candidates[*i])
            .collect();

        let budget = match (&started, settings.time_budget_s) {
            (Some(s), Some(b)) => Some((*s, b)),
            _ => None,
        };
        let refined = self.refine(
            &seeds,
            inputs,
            (&slowing, zone_bar),
            clock.as_mut().map(|c| &mut **c as &mut dyn Clock),
            budget,
        );
        // Refinement clears the continuity margin too when the carried plan
        // was preferred, or it would drift a little every step.
        let bar = if carried_chosen { margin } else { 0.0 };
        if let Some(r) = refined.best {
            if (r.tier, r.merit) > (best_tier, best_merit + bar) {
                best_params = r.params;
                best_signal = r.signal;
            }
        }

        let per_rule: Vec<(String, f64)> = self.rules.per_rule(&best_signal, Eval::Exact);
        let robustness = self.rules.spec_robustness(&best_signal);
        let mut imminent = self
            .rules
            .imminent_hard_violation(&best_signal, self.fallback_rows());
        if imminent.is_some() && !self.braking_can_help(inputs) {
            // Braking changes nothing for a conflict our speed never caused;
            // the violation is still reported.
            imminent = None;
        }
        let solve_seconds = match (started, clock) {
            (Some(s), Some(c)) => c.now_s() - s,
            _ => 0.0,
        };
        let worst_rule = RuleSet::worst_violated(&per_rule);
        PlanSolution {
            params: best_params,
            signal: best_signal,
            robustness,
            per_rule,
            alternatives,
            n_refine_steps: refined.completed,
            solve_seconds,
            needs_fallback: imminent.is_some(),
            imminent_rule: imminent,
            worst_rule,
        }
    }

    /// Gradient-ascend the smoothed objective from every seed at once
    /// (`_refine`): Adam on `-objective`, the temperature sharpening from
    /// `temperature_start` to `temperature_end`, every iterate after the
    /// seeds themselves scored exactly and the best kept.
    fn refine(
        &self,
        seeds: &[Params],
        inputs: &RolloutInputs,
        (slowing, zone_bar): (&[f64], f64),
        mut clock: Option<&mut dyn Clock>,
        budget: Option<(f64, f64)>,
    ) -> Refined {
        let settings = &self.config.optimizer;
        let mut params: Vec<Params> = seeds.to_vec();
        let mut adam = Adam::new(params.len(), settings.learning_rate);
        let mut best: Option<RefinedBest> = None;
        let mut best_key = (-1i32, f64::NEG_INFINITY);
        let mut completed = 0;
        let mut step_cost = 0.0f64;
        let consider = |scored: &[Scored],
                        params: &[Params],
                        best: &mut Option<RefinedBest>,
                        best_key: &mut (i32, f64)| {
            let tiers = self.tiers(scored, zone_bar);
            let pick = lexicographic_pick(scored, &tiers);
            let t = tiers[pick];
            if (t, scored[pick].merit) > *best_key {
                *best_key = (t, scored[pick].merit);
                *best = Some(RefinedBest {
                    params: params[pick],
                    signal: scored[pick].signal.clone(),
                    merit: scored[pick].merit,
                    tier: t,
                });
            }
        };
        for step in 0..settings.n_refine_steps {
            let step_started = clock.as_mut().map(|c| c.now_s());
            if let (Some((started, limit)), Some(now)) = (budget, step_started) {
                // Degrade by taking fewer steps rather than by missing the
                // deadline: predict the step about to be allowed.
                if (now - started) + step_cost > limit {
                    break;
                }
            }
            let denominator = settings.n_refine_steps.saturating_sub(1).max(1) as f64;
            let temperature = settings.temperature_start
                + (settings.temperature_end - settings.temperature_start)
                    * (step as f64 / denominator);
            let eval = Eval::Softmax(temperature);

            let mut gradients = Vec::with_capacity(params.len());
            let mut iterates = Vec::with_capacity(params.len());
            for p in &params {
                let dual: [Dual<N_PARAMS>; N_PARAMS] = std::array::from_fn(|i| Dual::var(p[i], i));
                let signal = rollout(&dual, inputs, &self.config);
                let objective = self.rules.objective(&signal, eval);
                // The loss is `-objective`.
                gradients.push(objective.d.map(|g| -g));
                if step > 0 {
                    iterates.push(self.scored(signal.values(), inputs, slowing));
                }
            }
            // Score the iterates just rolled out, before stepping away from
            // them -- except the seeds, which are the sampling stage's.
            if step > 0 {
                consider(&iterates, &params, &mut best, &mut best_key);
            }
            adam.step(&mut params, &gradients);
            completed += 1;
            if let (Some(start), Some(c)) = (step_started, clock.as_mut()) {
                step_cost = step_cost.max(c.now_s() - start);
            }
        }
        // The final step moved the parameters somewhere never scored.
        if completed > 0 {
            let finals: Vec<Scored> = params
                .iter()
                .map(|p| self.score(p, inputs, slowing))
                .collect();
            consider(&finals, &params, &mut best, &mut best_key);
        }
        Refined { best, completed }
    }
}

struct RefinedBest {
    params: Params,
    signal: Signal<f64>,
    merit: f64,
    tier: i32,
}

struct Refined {
    best: Option<RefinedBest>,
    completed: usize,
}

/// torch's Adam (no weight decay, no AMSGrad), one moment pair per seed.
struct Adam {
    lr: f64,
    t: i32,
    m: Vec<Params>,
    v: Vec<Params>,
}

impl Adam {
    const BETA1: f64 = 0.9;
    const BETA2: f64 = 0.999;
    const EPS: f64 = 1e-8;

    fn new(n: usize, lr: f64) -> Adam {
        Adam {
            lr,
            t: 0,
            m: vec![[0.0; N_PARAMS]; n],
            v: vec![[0.0; N_PARAMS]; n],
        }
    }

    fn step(&mut self, params: &mut [Params], gradients: &[Params]) {
        self.t += 1;
        let bc1 = 1.0 - Self::BETA1.powi(self.t);
        let bc2 = 1.0 - Self::BETA2.powi(self.t);
        let step_size = self.lr / bc1;
        let bc2_sqrt = bc2.sqrt();
        for (k, (p, g)) in params.iter_mut().zip(gradients).enumerate() {
            for i in 0..N_PARAMS {
                let m = &mut self.m[k][i];
                let v = &mut self.v[k][i];
                *m = Self::BETA1 * *m + (1.0 - Self::BETA1) * g[i];
                *v = Self::BETA2 * *v + (1.0 - Self::BETA2) * g[i] * g[i];
                let denom = v.sqrt() / bc2_sqrt + Self::EPS;
                p[i] -= step_size * *m / denom;
            }
        }
    }
}

/// Indices by descending value; equal values keep their order.
fn argsort_descending(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|a, b| values[*b].total_cmp(&values[*a]));
    order
}

/// A plan's rank (see [`Optimizer::tiers`]): satisfying the specification
/// comes first, keeping to the hard speed zones next -- nothing else buys a
/// faster pass through one -- then keeping the hard rules over the fallback
/// window.
pub const SATISFIES: i32 = 4;
pub const KEEPS_ZONE: i32 = 2;
pub const KEEPS_HARD: i32 = 1;

/// Each plan's rank ([`Optimizer::tiers`]), from whether it keeps to the
/// hard speed zones and, where that was asked, the hard rules over the
/// fallback window.
fn tiers(scored: &[Scored], keeps_zone: &[bool], keeps_hard: Option<&[bool]>) -> Vec<i32> {
    scored
        .iter()
        .enumerate()
        .map(|(i, s)| {
            SATISFIES * i32::from(s.robustness >= 0.0)
                + KEEPS_ZONE * i32::from(keeps_zone[i])
                + KEEPS_HARD * i32::from(keeps_hard.is_some_and(|k| k[i]))
        })
        .collect()
}

/// The plan to drive: the best objective among the best-ranked
/// (`_lexicographic_pick`); the first of equals.
fn lexicographic_pick(scored: &[Scored], tiers: &[i32]) -> usize {
    let mut best = 0;
    for i in 1..scored.len() {
        if (tiers[i], scored[i].merit) > (tiers[best], scored[best].merit) {
            best = i;
        }
    }
    best
}

/// How far a plan goes over the hard speed zones at worst over the
/// horizon, m/s; 0 without a hard zone. Over the zones' limits as
/// `speed_limit` holds a plan to them (under their speed by the rule's
/// tolerance, which is the tracking's, not the plan's), with the braking
/// curve into them, at the stations the plan's speeds integrate to
/// (as the rollout integrates them) -- or, while the ego is over that
/// already, over `slowing`: the speeds of the plan that slows down at
/// `pace_accel_mps2` ([`Optimizer::slowing_speeds`]).
pub fn zone_excess(
    signal: &Signal<f64>,
    inputs: &RolloutInputs,
    slowing: &[f64],
    config: &StlDriverConfig,
) -> f64 {
    if !inputs.speed_zones.iter().any(|z| z.hard) {
        return 0.0;
    }
    let (step_s, tolerance) = (config.horizon.step_s, config.limits.speed_tolerance_mps);
    let mut station = inputs.station0_m;
    let mut worst = 0.0f64;
    for (speed, slowing) in signal.column(col::SPEED).into_iter().zip(slowing) {
        station += speed * step_s;
        let cap = inputs
            .speed_zones
            .iter()
            .filter(|z| z.hard)
            .map(|z| z.limit_m(station, tolerance))
            .fold(f64::INFINITY, f64::min);
        worst = worst.max(speed - cap.max(*slowing));
    }
    worst
}

/// `atanh`, kept off the asymptote where it is infinite.
fn atanh_clamped(fraction: f64) -> f64 {
    fraction.clamp(-0.999, 0.999).atanh()
}

/// The quasi-random seeds (`_build_seeds`): the knots uniform over a
/// `+-3` logit box, and the lateral pair drawn as a lane position --
/// weighted towards the centre, the control point on the way there -- so
/// every sampled path is a smooth approach to somewhere in the lane.
pub fn build_seeds(config: &StlDriverConfig) -> Vec<Params> {
    let optimizer = &config.optimizer;
    sobol::draw(optimizer.n_samples, optimizer.seed)
        .into_iter()
        .map(|u| {
            let mut logits: Params = std::array::from_fn(|i| (u[i] * 2.0 - 1.0) * 3.0);
            let signed = u[5] * 2.0 - 1.0;
            let target = signed * signed.abs();
            let control = target * (0.5 + 0.5 * u[4]);
            logits[4] = atanh_clamped(control);
            logits[5] = atanh_clamped(target);
            logits
        })
        .collect()
}

/// Parameters whose acceleration knots walk towards `knots`, each as far
/// as one jerk-bounded step from the last allows: the inverse of the knot
/// mapping in the rollout, from the measured acceleration.
pub fn knot_params(
    knots: [f64; 4],
    limits: &Limits,
    accel0_mps2: f64,
    horizon: &Horizon,
) -> Params {
    let step = knot_step_limit(limits, horizon);
    let (lowest, highest) = limits.plan_accel_envelope();
    let mut current = accel0_mps2.clamp(lowest, highest);
    let mut logits = [0.0; N_PARAMS];
    for (logit, knot) in logits.iter_mut().zip(knots) {
        let delta = (knot.clamp(lowest, highest) - current).clamp(-step, step);
        current += delta;
        *logit = atanh_clamped(delta / step);
    }
    logits
}

/// Parameters that walk the acceleration profile to a requested value
/// (`_accel_params`): the inverse of the knot mapping in the rollout, from
/// the measured acceleration, one jerk-bounded step per knot.
pub fn accel_params(
    accel_mps2: f64,
    limits: &Limits,
    accel0_mps2: f64,
    horizon: &Horizon,
) -> Params {
    let step = knot_step_limit(limits, horizon);
    let (lowest, highest) = limits.plan_accel_envelope();
    let mut current = accel0_mps2.clamp(lowest, highest);
    let target = accel_mps2.clamp(lowest, highest);
    let mut logits = [0.0; N_PARAMS];
    for logit in logits.iter_mut().take(4) {
        let delta = (target - current).clamp(-step, step);
        current += delta;
        let fraction = (delta / step).clamp(-0.999, 0.999);
        *logit = 0.5 * ((1.0 + fraction) / (1.0 - fraction)).ln();
    }
    logits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signals::col;

    fn scored(merit: &[f64], robustness: &[f64]) -> Vec<Scored> {
        merit
            .iter()
            .zip(robustness)
            .map(|(m, r)| Scored {
                signal: Signal::filled(0, col::N_COLUMNS, 0.0),
                merit: *m,
                robustness: *r,
                zone_excess: 0.0,
            })
            .collect()
    }

    /// [`lexicographic_pick`] with every plan keeping the zones.
    fn pick(scored: &[Scored], keeps_hard: Option<&[bool]>) -> usize {
        lexicographic_pick(scored, &ranks(scored, keeps_hard))
    }

    fn ranks(scored: &[Scored], keeps_hard: Option<&[bool]>) -> Vec<i32> {
        tiers(scored, &vec![true; scored.len()], keeps_hard)
    }

    // test_optimizer.py, "Which plan gets driven".

    #[test]
    fn a_satisfying_plan_beats_a_higher_scoring_one_that_violates() {
        assert_eq!(pick(&scored(&[10.0, 1.0], &[-0.5, 0.2]), None), 1);
    }

    #[test]
    fn among_satisfying_plans_the_best_objective_wins() {
        assert_eq!(pick(&scored(&[1.0, 5.0, 3.0], &[0.1, 0.2, 2.0]), None), 1);
    }

    #[test]
    fn when_nothing_satisfies_the_objective_decides() {
        assert_eq!(
            pick(&scored(&[1.0, 7.0, 3.0], &[-0.1, -2.0, -0.5]), None),
            1
        );
    }

    #[test]
    fn when_nothing_satisfies_a_plan_keeping_the_hard_rules_comes_first() {
        let s = scored(&[10.0, 1.0, 3.0], &[-0.2, -0.5, -0.1]);
        let keeps = Some(&[false, true, false][..]);
        assert_eq!(pick(&s, keeps), 1);
        let r = ranks(&s, keeps);
        assert!(r[1] > r[0] && r[0] == r[2]);
    }

    #[test]
    fn the_hard_rule_tier_does_not_override_a_satisfying_plan() {
        let s = scored(&[10.0, 1.0, 3.0], &[-0.2, -0.5, 0.1]);
        assert_eq!(pick(&s, Some(&[true, true, false])), 2);
        let s = scored(&[10.0, 1.0, 3.0], &[-0.2, -0.5, -0.1]);
        for keeps in [
            Some(&[false, false, false][..]),
            Some(&[true, true, true][..]),
            None,
        ] {
            assert_eq!(pick(&s, keeps), 0);
        }
    }

    #[test]
    fn keeping_to_a_hard_speed_zone_outranks_all_but_satisfying_the_rules() {
        // Satisfying beats keeping to the zone...
        let s = scored(&[1.0, 10.0], &[0.1, -0.1]);
        let r = tiers(&s, &[false, true], Some(&[true, true]));
        assert_eq!(lexicographic_pick(&s, &r), 0);
        // ...which, among plans that both satisfy or both do not, beats the
        // objective and the hard rules over the fallback window.
        for robustness in [[0.1, 0.2], [-0.1, -0.2]] {
            let s = scored(&[1.0, 10.0], &robustness);
            let r = tiers(&s, &[true, false], Some(&[false, true]));
            assert_eq!(lexicographic_pick(&s, &r), 0);
        }
    }

    #[test]
    fn seeds_lie_in_the_box_and_the_lane() {
        let config = StlDriverConfig::default();
        let seeds = build_seeds(&config);
        assert_eq!(seeds.len(), config.optimizer.n_samples);
        for s in &seeds {
            assert!(s[..4].iter().all(|x| x.abs() <= 3.0));
            // The control point lies between the centre and the target.
            let (control, target) = (s[4].tanh(), s[5].tanh());
            assert!(control * target >= 0.0);
            assert!(control.abs() <= target.abs() + 1e-12);
        }
        assert_eq!(seeds, build_seeds(&config));
    }

    #[test]
    fn fixed_plans_close_the_batch() {
        let config = StlDriverConfig::default();
        let rules = RuleSet::new(
            crate::rules::build_rules(&config).unwrap(),
            &crate::signals::DRIVING_COLUMNS,
        )
        .unwrap();
        let optimizer = Optimizer::new(rules, config.clone());
        let warm = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let batch = optimizer.candidates(Some(&warm), 0.5);
        let n = batch.len();
        assert_eq!(n, config.optimizer.n_samples + 3);
        assert_eq!(batch[n - WARM_START_ROW], warm);
        assert_eq!(
            batch[n - HOLD_ROW],
            accel_params(0.0, &config.limits, 0.5, &config.horizon)
        );
        let brake = -config.limits.max_decel_mps2 * 0.9;
        assert_eq!(
            batch[n - BRAKE_ROW],
            accel_params(brake, &config.limits, 0.5, &config.horizon)
        );
        // Without a warm start, holding speed stands in for it.
        let batch = optimizer.candidates(None, 0.5);
        assert_eq!(batch[n - WARM_START_ROW], batch[n - HOLD_ROW]);
    }

    #[test]
    fn adam_matches_torch_first_step() {
        // On the first step Adam moves each parameter by `lr` against the
        // sign of its gradient (up to eps).
        let mut adam = Adam::new(1, 0.3);
        let mut p = vec![[0.0; N_PARAMS]];
        adam.step(&mut p, &[[1.0, -2.0, 0.5, 0.0, 3.0, -0.1]]);
        let expected = [-0.3, 0.3, -0.3, 0.0, -0.3, 0.3];
        for (a, b) in p[0].iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }
}
