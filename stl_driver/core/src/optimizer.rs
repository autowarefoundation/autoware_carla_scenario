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
//!
//! **Then, if need be, brake harder.** Plans keep to the comfort envelope
//! ([`Envelope::Comfort`]). When none of them keeps the hard rules over the
//! horizon and the vehicle is moving, the same search runs again over plans
//! that may brake down to `emergency_decel_mps2`, reached within a plan step
//! ([`Envelope::Emergency`]), and one of those is driven if it keeps the
//! hard rules longer: `comfort` is a soft rule, and breaking it is the right
//! price for keeping one that is hard.

use crate::config::StlDriverConfig;
use crate::real::Dual;
use crate::rollout::{
    atanh_clamped, knot_params, offset_params, turnable_rollout, Envelope, EnvelopeBounds, Params,
    Plan, RolloutInputs, N_PARAMS,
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
    /// [`Envelope::Emergency`] when no comfortable plan kept the hard rules
    /// as long as this one does.
    pub plan: Plan,
    pub signal: Signal<f64>,
    pub robustness: f64,
    /// Each rule's exact robustness, in rule order.
    pub per_rule: Vec<(String, f64)>,
    /// Best candidates from the sampling stage, for the sampled trajectories.
    pub alternatives: Vec<Plan>,
    pub n_refine_steps: usize,
    pub solve_seconds: f64,
    /// Set when the chosen plan violates a hard rule within the fallback
    /// window ([`Optimizer::fallback_rows`]), the vehicle is moving, and the
    /// emergency stop keeps the hard rules at least as long.
    pub needs_fallback: bool,
    /// Which hard rule that was, if any.
    pub imminent_rule: Option<String>,
    /// The worst-violated rule, or `None` when all are satisfied.
    pub worst_rule: Option<String>,
}

/// What [`PlanSolution::imminent_rule`] names when the ego stops because no
/// plan is one it can drive ([`Rank`]'s filter): no rule, a physical limit.
pub const UNTURNABLE: &str = "unturnable";

/// Searches plan space for the highest-robustness trajectory
/// (`RobustnessOptimizer`).
#[derive(Clone, Debug)]
pub struct Optimizer {
    pub config: StlDriverConfig,
    pub rules: RuleSet,
    seeds: Vec<Params>,
    comfort: EnvelopeBounds,
    emergency: EnvelopeBounds,
}

/// One candidate's exact scores.
struct Scored {
    signal: Signal<f64>,
    scores: Scores,
    /// Whether its path is one the ego can drive
    /// ([`crate::rollout::Kinematics::turnable`]).
    turnable: bool,
}

/// Where a plan ranks before its objective is compared (`_tier`), lowest
/// first: satisfying the whole specification; then, when no plan does,
/// keeping every hard rule for longest ([`RuleSet::hard_kept_rows`]); then,
/// priority by priority, keeping the rules with one
/// ([`crate::ruleset::Rule::priority`]) or breaking them least.
///
/// Keeping the hard rules longest is what a plan that must break one is
/// judged by before its objective: the objective prefers the plan that breaks
/// it least deeply *as forecast*, which, for a road user about to cross, is
/// the one racing past it. The plan that puts the violation off longest --
/// shedding speed before the conflict -- is the one the next replan, with a
/// fresh forecast, can still turn into one that keeps the rule, and the one
/// that arrives at the conflict slowest. It comes before the priorities
/// because a hard rule outranks any soft one, a soft one with a priority
/// included.
///
/// Before all of it, the search's filter: a plan whose path turns tighter
/// than the ego may at its speed (`StlDriverConfig::max_curvature_at`), or
/// bends faster than its wheels turn, is one it cannot drive
/// ([`crate::rollout::Kinematics::turnable`]), and ranks below every plan
/// it can -- a physical limit, not a rule: it is in no rule's robustness.
/// With none it can drive, a moving ego stops ([`PlanSolution::needs_fallback`]).
#[derive(Clone, Debug, PartialEq, PartialOrd)]
struct Rank {
    turnable: bool,
    satisfies: bool,
    hard_rows: usize,
    priorities: Vec<f64>,
}

/// One search's answer, in one envelope.
struct Searched {
    plan: Plan,
    signal: Signal<f64>,
    rank: Rank,
    alternatives: Vec<Plan>,
    completed: usize,
    /// The emergency stop's rank in the sampling batch, in the emergency
    /// envelope.
    stop: Option<Rank>,
    /// How long the sampling stage took, with a clock.
    sampling_s: Option<f64>,
}

impl Optimizer {
    pub fn new(rules: RuleSet, config: StlDriverConfig) -> Optimizer {
        let seeds = build_seeds(&config);
        Optimizer::with_seeds(rules, config, seeds)
    }

    /// An optimizer whose sampling sweep is `seeds` rather than the Sobol
    /// draw: for reproducing another implementation's search.
    pub fn with_seeds(rules: RuleSet, config: StlDriverConfig, seeds: Vec<Params>) -> Optimizer {
        Optimizer {
            comfort: Envelope::Comfort.bounds(&config),
            emergency: Envelope::Emergency.bounds(&config),
            config,
            rules,
            seeds,
        }
    }

    /// The quasi-random parameter seeds, drawn once and reused every step.
    pub fn seeds(&self) -> &[Params] {
        &self.seeds
    }

    /// `envelope` made concrete for this optimizer's config.
    pub fn bounds(&self, envelope: Envelope) -> &EnvelopeBounds {
        match envelope {
            Envelope::Comfort => &self.comfort,
            Envelope::Emergency => &self.emergency,
        }
    }

    /// The sampling stage's batch in `envelope`: the sweep, then the warm
    /// start (hold speed when there is none), hold speed and a stop.
    ///
    /// In comfort, the stop is a comfortable one, and the plan settling at a
    /// hard speed zone's limit joins the sweep. Beyond comfort, the stop is
    /// the emergency stop ([`Optimizer::emergency_stop_params`]), and
    /// braking at [`Optimizer::brake_levels`] joins the sweep: what the
    /// search there is for is how hard.
    pub fn candidates(
        &self,
        envelope: Envelope,
        warm_start: Option<&Params>,
        inputs: &RolloutInputs,
    ) -> Vec<Params> {
        let bounds = self.bounds(envelope);
        let accel0 = inputs.accel0_mps2;
        let hold = accel_params(0.0, bounds, accel0);
        let mut out = self.seeds.clone();
        let stop = match envelope {
            Envelope::Comfort => {
                out.extend(self.zone_params(inputs));
                out.extend(self.headway_params(inputs));
                accel_params(-self.config.limits.max_decel_mps2 * 0.9, bounds, accel0)
            }
            Envelope::Emergency => {
                out.extend(
                    self.brake_levels()
                        .map(|level| accel_params(level, bounds, accel0)),
                );
                self.emergency_stop_params(inputs)
            }
        };
        out.push(*warm_start.unwrap_or(&hold));
        out.push(hold);
        out.push(stop);
        out
    }

    /// The braking rates between comfort's hardest and the emergency rate
    /// that the search beyond comfort starts from.
    pub fn brake_levels(&self) -> [f64; 3] {
        let (comfortable, hardest) = (self.comfort.lowest, self.emergency.lowest);
        std::array::from_fn(|k| comfortable + (hardest - comfortable) * (k + 1) as f64 / 4.0)
    }

    /// How many opening rows a hard-rule violation must fall within to
    /// count as imminent -- to summon the emergency plan, and the search
    /// beyond comfort before it: those of `fallback_window_s`, or of the
    /// stop a comfortable plan can make from the current speed
    /// (`Limits::stopping_time_s`), whichever is longer. Within that time
    /// comfortable braking cannot be relied on to prevent the violation,
    /// however early it is seen; beyond it, later replans can.
    pub fn fallback_rows(&self, inputs: &RolloutInputs) -> usize {
        let stopping_s = self.config.limits.stopping_time_s(inputs.speed0_mps);
        self.config
            .horizon
            .rows_within(self.config.optimizer.fallback_window_s.max(stopping_s))
            .max(2)
    }

    fn score(&self, params: &Params, inputs: &RolloutInputs, bounds: &EnvelopeBounds) -> Scored {
        let (signal, turnable) = turnable_rollout(params, inputs, &self.config, bounds);
        self.scored(signal, turnable)
    }

    fn scored(&self, signal: Signal<f64>, turnable: bool) -> Scored {
        Scored {
            scores: self.rules.scores(&signal),
            signal,
            turnable,
        }
    }

    /// Each of `scored`'s [`Rank`].
    fn ranks(&self, scored: &[Scored]) -> Vec<Rank> {
        let hard_rows = if scored
            .iter()
            .any(|s| s.turnable && s.scores.robustness >= 0.0)
        {
            // Some plan the ego can drive satisfies the specification: this
            // cannot change the pick.
            None
        } else {
            Some(
                scored
                    .iter()
                    // No hard rule: every plan keeps them all.
                    .map(|s| {
                        self.rules
                            .hard_kept_rows(&s.signal)
                            .unwrap_or(s.signal.rows())
                    })
                    .collect::<Vec<_>>(),
            )
        };
        ranks(scored, hard_rows.as_deref())
    }

    /// How many opening rows a plan of `rank` keeps the hard rules over.
    fn kept_rows(&self, rank: &Rank) -> usize {
        if !rank.turnable {
            // No plan it can drive: none it can keep any rule by.
            0
        } else if rank.satisfies {
            self.config.horizon.n_steps
        } else {
            rank.hard_rows
        }
    }

    /// The plan that settles at the hard speed zones' limit a knot interval
    /// ahead -- a seed the sweep is unlikely to hold: few of its plans keep
    /// to a speed exactly; `None` where no hard zone binds.
    fn zone_params(&self, inputs: &RolloutInputs) -> Option<Params> {
        let limits = &self.config.limits;
        let spacing = self.comfort.times[1];
        let ahead = inputs.station0_m + inputs.speed0_mps.max(0.0) * spacing;
        let target: f64 = inputs.hard_limit_at(ahead, limits.speed_tolerance_mps)?;
        if target >= inputs.speed_limit_mps {
            return None;
        }
        // A linear ramp to `a` over the first interval and back to 0 over
        // the second changes the speed by `a0 / 2 + a`.
        let accel = (target - inputs.speed0_mps - 0.5 * inputs.accel0_mps2)
            .clamp(-limits.pace_decel_mps2, limits.pace_accel_mps2);
        Some(knot_params(
            [accel, 0.0, 0.0, 0.0],
            &self.comfort,
            inputs.accel0_mps2,
        ))
    }

    /// The plan braking as hard as the comfort envelope allows, ramped in
    /// at the plan's jerk bound -- every knot a whole step down from the
    /// last, the profile clamped at the envelope's floor -- while a time headway to
    /// keep is out of reach: the plan `time_headway` measures a plan
    /// against ([`crate::rollout::time_headway_allowance_m`]). The sweep's
    /// knots, and [`knot_params`]'s, stop at the floor, so none of them
    /// ramps in that fast. Holds the route's centre; `None` where the
    /// headway is in reach or not asked for.
    fn headway_params(&self, inputs: &RolloutInputs) -> Option<Params> {
        let headway = self.config.limits.time_headway_s?;
        let short = crate::rollout::time_headway_allowance_m(inputs, &self.config, headway)
            .iter()
            .any(|a| *a < 0.0);
        short.then(|| {
            let mut params = [0.0; N_PARAMS];
            params[..4].fill(atanh_clamped(-1.0));
            params
        })
    }

    /// Whether braking harder could change anything: only while moving.
    fn moving(&self, inputs: &RolloutInputs) -> bool {
        inputs.speed0_mps > self.config.limits.creep_speed_mps
    }

    /// The emergency stop as a plan beyond comfort: braking at
    /// `emergency_decel_mps2` from the first step, holding the measured
    /// lateral offset ([`crate::fallback::emergency_brake_plan`]).
    pub fn emergency_stop_params(&self, inputs: &RolloutInputs) -> Params {
        let bounds = &self.emergency;
        let mut params = accel_params(bounds.lowest, bounds, inputs.accel0_mps2);
        params[4..].copy_from_slice(&offset_params(inputs.offset0_m, bounds));
        params
    }

    /// Search for the plan that best satisfies the specification (`solve`),
    /// from last step's plan.
    ///
    /// `clock`, when given, times the solve and lets
    /// `OptimizerConfig::time_budget_s` cut refinement short, and the search
    /// beyond comfort with it; without one every refinement step is taken.
    pub fn solve(
        &self,
        inputs: &RolloutInputs,
        warm_start: Option<&Plan>,
        mut clock: Option<&mut dyn Clock>,
    ) -> PlanSolution {
        let started = clock.as_mut().map(|c| c.now_s());
        let budget = match (&started, self.config.optimizer.time_budget_s) {
            (Some(s), Some(b)) => Some((*s, b)),
            _ => None,
        };
        let warm_in = |envelope: Envelope| {
            warm_start
                .filter(|w| w.envelope == envelope)
                .map(|w| &w.params)
        };
        let rows = self.fallback_rows(inputs);

        let mut best = self.search(
            Envelope::Comfort,
            inputs,
            warm_in(Envelope::Comfort),
            clock.as_mut().map(|c| &mut **c as &mut dyn Clock),
            (started, budget),
        );
        let mut stop = None;
        if self.kept_rows(&best.rank) < rows && self.moving(inputs) {
            // No comfortable plan keeps the hard rules for as long as a
            // comfortable stop takes: brake harder, if that keeps them
            // longer -- time allowing.
            let now = clock.as_mut().map(|c| c.now_s());
            if self.has_time_for(&best, budget, now) {
                let escalated = self.search(
                    Envelope::Emergency,
                    inputs,
                    warm_in(Envelope::Emergency),
                    clock.as_mut().map(|c| &mut **c as &mut dyn Clock),
                    (now, budget),
                );
                stop = escalated.stop.clone();
                if escalated.rank > best.rank {
                    best = escalated;
                }
            }
        }

        let per_rule: Vec<(String, f64)> = self.rules.per_rule(&best.signal, Eval::Exact);
        let robustness = self.rules.spec_robustness(&best.signal);
        let kept = self.kept_rows(&best.rank);
        // Stopping can help only while moving, and only if the emergency
        // stop keeps the hard rules at least as long: as a candidate beyond
        // comfort it was ranked with the rest (unless the time budget left
        // no room for that search).
        let braking_helps =
            self.moving(inputs) && stop.as_ref().is_none_or(|s| self.kept_rows(s) >= kept);
        let imminent = if !best.rank.turnable && self.moving(inputs) {
            // Not even the stop is a path it can drive: stop as hard as it
            // can, the way it is pointing.
            Some(UNTURNABLE.to_string())
        } else {
            (kept < rows && braking_helps)
                .then(|| self.rules.imminent_hard_violation(&best.signal, rows))
                .flatten()
        };
        let solve_seconds = match (started, clock) {
            (Some(s), Some(c)) => c.now_s() - s,
            _ => 0.0,
        };
        let worst_rule = RuleSet::worst_violated(&per_rule);
        PlanSolution {
            plan: best.plan,
            signal: best.signal,
            robustness,
            per_rule,
            alternatives: best.alternatives,
            n_refine_steps: best.completed,
            solve_seconds,
            needs_fallback: imminent.is_some(),
            imminent_rule: imminent,
            worst_rule,
        }
    }

    /// Whether the time budget, if any, leaves room at `now` for a second
    /// search: at least as long as `first`'s sampling stage took.
    fn has_time_for(&self, first: &Searched, budget: Option<(f64, f64)>, now: Option<f64>) -> bool {
        match (budget, first.sampling_s, now) {
            (Some((started, limit)), Some(sampling), Some(now)) => {
                limit - (now - started) >= sampling
            }
            _ => true,
        }
    }

    /// Sample, then descend, over plans in `envelope`; `started` is when
    /// the search began, by `clock`.
    fn search(
        &self,
        envelope: Envelope,
        inputs: &RolloutInputs,
        warm_start: Option<&Params>,
        clock: Option<&mut dyn Clock>,
        (started, budget): (Option<f64>, Option<(f64, f64)>),
    ) -> Searched {
        let settings = &self.config.optimizer;
        let bounds = self.bounds(envelope);
        let plan = |params: Params| Plan { params, envelope };

        let candidates = self.candidates(envelope, warm_start, inputs);
        let smoothed = Eval::Softmax(settings.temperature_start);
        let mut scores = Vec::with_capacity(candidates.len());
        let mut scored = Vec::with_capacity(candidates.len());
        for params in &candidates {
            let s = self.score(params, inputs, bounds);
            scores.push(self.rules.objective(&s.signal, smoothed));
            scored.push(s);
        }
        let order = argsort_descending(&scores);
        let n_seeds = settings.n_refine_seeds.min(candidates.len()).max(1);
        let mut seeds: Vec<Params> = order[..n_seeds].iter().map(|i| candidates[*i]).collect();

        // The plan driven is the best *exact* objective among the best
        // ranked ([`Rank`]).
        let ranks = self.ranks(&scored);
        let stop =
            (envelope == Envelope::Emergency).then(|| ranks[candidates.len() - BRAKE_ROW].clone());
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

        let alternatives: Vec<Plan> = order
            .iter()
            .filter(|i| **i != best_sample)
            .take(settings.n_reported_candidates)
            .map(|i| plan(candidates[*i]))
            .collect();
        let refined = self.refine(bounds, &seeds, inputs, clock, budget);
        // Sampling ends where refinement first reads the clock.
        let sampling_s = match (started, refined.started) {
            (Some(s), Some(r)) => Some(r - s),
            _ => None,
        };
        // Refinement clears the continuity margin too when the carried plan
        // was preferred, or it would drift a little every step.
        let bar = if carried_chosen { margin } else { 0.0 };
        if let Some(r) = refined.best {
            if (&r.rank, r.merit) > (&best_rank, best_merit + bar) {
                best_params = r.params;
                best_signal = r.signal;
                best_rank = r.rank;
            }
        }
        Searched {
            plan: plan(best_params),
            signal: best_signal,
            rank: best_rank,
            alternatives,
            completed: refined.completed,
            stop,
            sampling_s,
        }
    }

    /// Gradient-ascend the smoothed objective from every seed at once
    /// (`_refine`): Adam on `-objective`, the temperature sharpening from
    /// `temperature_start` to `temperature_end`, every iterate after the
    /// seeds themselves scored exactly and the best kept.
    fn refine(
        &self,
        bounds: &EnvelopeBounds,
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
        let mut refine_started = None;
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
            refine_started = refine_started.or(step_started);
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
                let (signal, turnable) = turnable_rollout(&dual, inputs, &self.config, bounds);
                let objective = self.rules.objective(&signal, eval);
                // The loss is `-objective`.
                gradients.push(objective.d.map(|g| -g));
                if step > 0 {
                    iterates.push(self.scored(signal.values(), turnable));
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
                .map(|p| self.score(p, inputs, bounds))
                .collect();
            consider(&finals, &params, &mut best, &mut best_key);
        }
        Refined {
            best,
            completed,
            started: refine_started,
        }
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
    /// When the first step began, by the clock.
    started: Option<f64>,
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

/// Each plan's [`Rank`], with how many opening rows it keeps the hard
/// rules over where that was asked.
fn ranks(scored: &[Scored], hard_rows: Option<&[usize]>) -> Vec<Rank> {
    scored
        .iter()
        .enumerate()
        .map(|(i, s)| Rank {
            turnable: s.turnable,
            satisfies: s.scores.robustness >= 0.0,
            priorities: s.scores.priorities.clone(),
            hard_rows: hard_rows.map_or(0, |k| k[i]),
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
pub fn accel_params(accel_mps2: f64, bounds: &EnvelopeBounds, accel0_mps2: f64) -> Params {
    knot_params([accel_mps2; 4], bounds, accel0_mps2)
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
                turnable: true,
            })
            .collect()
    }

    fn pick(scored: &[Scored], hard_rows: Option<&[usize]>) -> usize {
        lexicographic_pick(scored, &ranks(scored, hard_rows))
    }

    /// A plan whose path the ego cannot drive is filtered out before any
    /// rule: the best-scoring, satisfying plan loses to one breaking a hard
    /// rule early, if that one the ego can drive.
    #[test]
    fn a_plan_the_ego_cannot_turn_loses_to_any_it_can() {
        let mut s = scored(&[10.0, 1.0], &[0.5, -0.5]);
        s[0].turnable = false;
        assert_eq!(pick(&s, Some(&[40, 2][..])), 1);
        assert_eq!(pick(&s, None), 1);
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
        let kept = Some(&[12, 40, 12][..]);
        assert_eq!(pick(&s, kept), 1);
        let r = ranks(&s, kept);
        assert!(r[1] > r[0] && r[0] == r[2]);
    }

    #[test]
    fn when_every_plan_breaks_a_hard_rule_the_one_breaking_it_latest_comes_first() {
        // The highest objective breaks it soonest: racing past what it
        // conflicts with.
        let s = scored(&[10.0, 1.0, 3.0], &[-0.2, -0.5, -0.4]);
        assert_eq!(pick(&s, Some(&[20, 31, 25])), 1);
        // Breaking it in the same row, the objective decides.
        assert_eq!(pick(&s, Some(&[20, 20, 20])), 0);
    }

    #[test]
    fn the_hard_rule_tier_does_not_override_a_satisfying_plan() {
        let s = scored(&[10.0, 1.0, 3.0], &[-0.2, -0.5, 0.1]);
        assert_eq!(pick(&s, Some(&[40, 40, 0])), 2);
        let s = scored(&[10.0, 1.0, 3.0], &[-0.2, -0.5, -0.1]);
        for kept in [Some(&[0, 0, 0][..]), Some(&[40, 40, 40][..]), None] {
            assert_eq!(pick(&s, kept), 0);
        }
    }

    #[test]
    fn a_rule_with_a_priority_outranks_the_objective_but_not_the_hard_rules() {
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
        // ...which beats the objective; and where no plan keeps it, breaking
        // it least does...
        for priority in [[0.0, -0.1], [-0.2, -0.3]] {
            let s = with(&[1.0, 10.0], &[-0.5, -0.4], &priority);
            assert_eq!(pick(&s, Some(&[25, 25])), 0);
        }
        // ...but not keeping the hard rules longer: a hard rule outranks
        // any soft one.
        let s = with(&[1.0, 10.0], &[-0.5, -0.4], &[0.0, -0.1]);
        assert_eq!(pick(&s, Some(&[25, 40])), 1);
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
