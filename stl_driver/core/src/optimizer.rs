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
    atanh_clamped, knot_params, knot_times_s, rollout, Params, RolloutInputs, N_PARAMS,
};
use crate::ruleset::{RuleSet, Scores};
use crate::signals::Signal;
use crate::sobol;
use crate::stl::Eval;

/// Where each of the three fixed plans sits in the candidate batch, counted
/// from its end: the quasi-random sweep occupies everything before them.
pub const WARM_START_ROW: usize = 3;
pub const HOLD_ROW: usize = 2;
pub const BRAKE_ROW: usize = 1;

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
    scores: Scores,
}

/// Where a plan ranks before its objective is compared (`_tier`), lowest
/// first: satisfying the whole specification; then, priority by priority,
/// keeping the rules with one ([`crate::ruleset::Rule::priority`]) or
/// breaking them least; then, when no plan satisfies the specification,
/// keeping every hard rule over the fallback window.
#[derive(Clone, Debug, PartialEq, PartialOrd)]
struct Rank {
    satisfies: bool,
    priorities: Vec<f64>,
    keeps_hard: bool,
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

    fn score(&self, params: &Params, inputs: &RolloutInputs) -> Scored {
        self.scored(rollout(params, inputs, &self.config))
    }

    fn scored(&self, signal: Signal<f64>) -> Scored {
        Scored {
            scores: self.rules.scores(&signal),
            signal,
        }
    }

    /// Each of `scored`'s [`Rank`].
    fn ranks(&self, scored: &[Scored]) -> Vec<Rank> {
        let keeps_hard = if scored.iter().any(|s| s.scores.robustness >= 0.0) {
            // Some plan satisfies the specification: this cannot change the
            // pick.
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
        ranks(scored, keeps_hard.as_deref())
    }

    /// The plan that settles at the hard speed zones' limit a knot interval
    /// ahead -- a seed the sweep is unlikely to hold: few of its plans keep
    /// to a speed exactly; `None` where no hard zone binds.
    fn zone_params(&self, inputs: &RolloutInputs) -> Option<Params> {
        let limits = &self.config.limits;
        let horizon = &self.config.horizon;
        let spacing = knot_times_s(horizon)[1];
        let ahead = inputs.station0_m + inputs.speed0_mps.max(0.0) * spacing;
        let target: f64 = inputs.hard_limit_at(ahead, limits.speed_tolerance_mps)?;
        if target >= inputs.speed_limit_mps {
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
        let smoothed = Eval::Softmax(settings.temperature_start);
        let mut scores = Vec::with_capacity(candidates.len());
        let mut scored = Vec::with_capacity(candidates.len());
        for params in &candidates {
            let s = self.score(params, inputs);
            scores.push(self.rules.objective(&s.signal, smoothed));
            scored.push(s);
        }
        let order = argsort_descending(&scores);
        let n_seeds = settings.n_refine_seeds.min(candidates.len()).max(1);
        let mut seeds: Vec<Params> = order[..n_seeds].iter().map(|i| candidates[*i]).collect();

        // The plan driven is the best *exact* objective among the best
        // ranked ([`Rank`]).
        let ranks = self.ranks(&scored);
        let mut best_sample = lexicographic_pick(&scored, &ranks);
        let mut best_rank = ranks[best_sample].clone();
        let mut best_merit = scored[best_sample].scores.merit;

        // Carry on from last step's plan unless something is meaningfully
        // better: continuity is what stops the commanded speed jittering.
        let margin = settings.continuity_margin;
        let mut carried_chosen = false;
        if warm_start.is_some() && margin > 0.0 {
            let carried = candidates.len() - WARM_START_ROW;
            let merit = scored[carried].scores.merit;
            if ranks[carried] >= best_rank && merit >= best_merit - margin {
                best_sample = carried;
                best_rank = ranks[carried].clone();
                best_merit = merit;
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
            clock.as_mut().map(|c| &mut **c as &mut dyn Clock),
            budget,
        );
        // Refinement clears the continuity margin too when the carried plan
        // was preferred, or it would drift a little every step.
        let bar = if carried_chosen { margin } else { 0.0 };
        if let Some(r) = refined.best {
            if (r.rank, r.merit) > (best_rank, best_merit + bar) {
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
        mut clock: Option<&mut dyn Clock>,
        budget: Option<(f64, f64)>,
    ) -> Refined {
        let settings = &self.config.optimizer;
        let mut params: Vec<Params> = seeds.to_vec();
        let mut adam = Adam::new(params.len(), settings.learning_rate);
        let mut best: Option<RefinedBest> = None;
        let mut best_key: Option<(Rank, f64)> = None;
        let mut completed = 0;
        let mut step_cost = 0.0f64;
        let consider = |scored: &[Scored],
                        params: &[Params],
                        best: &mut Option<RefinedBest>,
                        best_key: &mut Option<(Rank, f64)>| {
            let mut ranks = self.ranks(scored);
            let pick = lexicographic_pick(scored, &ranks);
            let key = (ranks.swap_remove(pick), scored[pick].scores.merit);
            if best_key.as_ref().is_none_or(|best| key > *best) {
                *best = Some(RefinedBest {
                    params: params[pick],
                    signal: scored[pick].signal.clone(),
                    merit: key.1,
                    rank: key.0.clone(),
                });
                *best_key = Some(key);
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
                    iterates.push(self.scored(signal.values()));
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
            let finals: Vec<Scored> = params.iter().map(|p| self.score(p, inputs)).collect();
            consider(&finals, &params, &mut best, &mut best_key);
        }
        Refined { best, completed }
    }
}

struct RefinedBest {
    params: Params,
    signal: Signal<f64>,
    merit: f64,
    rank: Rank,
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

/// Each plan's [`Rank`], with whether it keeps the hard rules over the
/// fallback window where that was asked.
fn ranks(scored: &[Scored], keeps_hard: Option<&[bool]>) -> Vec<Rank> {
    scored
        .iter()
        .enumerate()
        .map(|(i, s)| Rank {
            satisfies: s.scores.robustness >= 0.0,
            priorities: s.scores.priorities.clone(),
            keeps_hard: keeps_hard.is_some_and(|k| k[i]),
        })
        .collect()
}

/// The plan to drive: the best objective among the best-ranked
/// (`_lexicographic_pick`); the first of equals.
fn lexicographic_pick(scored: &[Scored], ranks: &[Rank]) -> usize {
    let mut best = 0;
    for i in 1..scored.len() {
        if (&ranks[i], scored[i].scores.merit) > (&ranks[best], scored[best].scores.merit) {
            best = i;
        }
    }
    best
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

/// Parameters that walk the acceleration profile to a requested value
/// (`_accel_params`), one jerk-bounded step per knot.
pub fn accel_params(
    accel_mps2: f64,
    limits: &Limits,
    accel0_mps2: f64,
    horizon: &Horizon,
) -> Params {
    knot_params([accel_mps2; 4], limits, accel0_mps2, horizon)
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
                scores: Scores {
                    merit: *m,
                    robustness: *r,
                    priorities: Vec::new(),
                },
            })
            .collect()
    }

    fn pick(scored: &[Scored], keeps_hard: Option<&[bool]>) -> usize {
        lexicographic_pick(scored, &ranks(scored, keeps_hard))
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
    fn a_rule_with_a_priority_outranks_all_but_satisfying_the_rules() {
        let with = |merit: &[f64], robustness: &[f64], priority: &[f64]| {
            let mut s = scored(merit, robustness);
            for (s, p) in s.iter_mut().zip(priority) {
                s.scores.priorities = vec![*p];
            }
            s
        };
        // Satisfying beats keeping the rule...
        let s = with(&[1.0, 10.0], &[0.1, -0.1], &[0.0, 0.0]);
        assert_eq!(pick(&s, None), 0);
        // ...which beats the objective and the hard rules over the fallback
        // window; and where no plan keeps it, breaking it least does.
        for priority in [[0.0, -0.1], [-0.2, -0.3]] {
            let s = with(&[1.0, 10.0], &[-0.5, -0.4], &priority);
            assert_eq!(pick(&s, Some(&[false, true])), 0);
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
