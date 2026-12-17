//! Finding the plan that best satisfies the specification
//! (`stl_driver/src/stl_driver/optimizer.py`).
//!
//! The sampling stage is upstream's: a quasi-random sweep of the parameter
//! box plus three plans worth having regardless (last step's answer, hold
//! the speed, brake to a stop), every one scored exactly. The descent stage
//! is not Adam on a smoothed robustness -- there is no autograd here -- but a
//! coordinate search from the best few samples, ranked by the same exact
//! `(tier, objective)` the samples are. See `README.md`.

use super::config::StlConfig;
use super::rollout::{knot_step_limit, rollout, Params, RolloutInputs, Signal, N_PARAMS};
use super::rules::RuleSet;
use super::sobol;

/// The chosen plan, and enough about the search to explain it.
#[derive(Clone, Debug)]
pub struct PlanSolution {
    pub params: Params,
    pub signal: Signal,
    pub robustness: f64,
    pub per_rule: Vec<(&'static str, f64)>,
    pub needs_fallback: bool,
    pub imminent_rule: Option<&'static str>,
    pub worst_rule: Option<&'static str>,
    pub n_evaluations: usize,
}

/// One scored candidate.
#[derive(Clone, Debug)]
struct Scored {
    params: Params,
    signal: Signal,
    merit: f64,
    tier: u8,
}

pub struct RobustnessOptimizer {
    pub config: StlConfig,
    pub rules: RuleSet,
    seeds: Vec<Params>,
}

fn atanh_clamped(x: f64) -> f64 {
    x.clamp(-0.999, 0.999).atanh()
}

/// Parameters that walk the acceleration profile to `accel_mps2` from the
/// measured `accel0_mps2` (`_accel_params`).
pub fn accel_params(accel_mps2: f64, accel0_mps2: f64, config: &StlConfig) -> Params {
    let step = knot_step_limit(config);
    let (lowest, highest) = config.limits.plan_accel_envelope();
    let mut current = accel0_mps2.clamp(lowest, highest);
    let target = accel_mps2.clamp(lowest, highest);
    let mut out = [0.0; N_PARAMS];
    for p in out.iter_mut().take(4) {
        let delta = (target - current).clamp(-step, step);
        current += delta;
        let fraction = (delta / step).clamp(-0.999, 0.999);
        *p = 0.5 * ((1.0 + fraction) / (1.0 - fraction)).ln();
    }
    out
}

impl RobustnessOptimizer {
    pub fn new(config: &StlConfig) -> RobustnessOptimizer {
        let o = &config.optimizer;
        let seeds = sobol::draw(o.n_samples, o.seed)
            .into_iter()
            .map(|u| {
                let mut logits = [0.0; N_PARAMS];
                for (l, x) in logits.iter_mut().zip(u.iter()) {
                    *l = (x * 2.0 - 1.0) * 3.0;
                }
                // The lateral pair is drawn as a lane position, weighted to
                // the centre, with the control point on the way there.
                let signed = u[5] * 2.0 - 1.0;
                let target = signed * signed.abs();
                let control = target * (0.5 + 0.5 * u[4]);
                logits[4] = atanh_clamped(control);
                logits[5] = atanh_clamped(target);
                logits
            })
            .collect();
        RobustnessOptimizer {
            config: config.clone(),
            rules: RuleSet::new(config),
            seeds,
        }
    }

    fn fallback_rows(&self) -> usize {
        self.config
            .horizon
            .rows_within(self.config.optimizer.fallback_window_s)
            .max(2)
    }

    fn score(&self, params: Params, inputs: &RolloutInputs) -> Scored {
        let signal = rollout(&params, inputs, &self.config);
        let (merit, robustness) = self.rules.merit_and_robustness(&signal);
        // The rank `_lexicographic_pick` gives: 2 satisfies the
        // specification, 1 keeps the hard rules over the fallback window, 0
        // neither. Computed for every plan rather than only where no plan
        // satisfies: the order it induces is the same.
        let tier = if robustness >= 0.0 {
            2
        } else if self
            .rules
            .hard_window_robustness(&signal, self.fallback_rows())
            >= 0.0
        {
            1
        } else {
            0
        };
        Scored {
            params,
            signal,
            merit,
            tier,
        }
    }

    fn better(a: &Scored, b: &Scored) -> bool {
        (a.tier, a.merit) > (b.tier, b.merit)
    }

    /// Search for the plan that best satisfies the specification.
    pub fn solve(&self, inputs: &RolloutInputs, warm_start: Option<Params>) -> PlanSolution {
        let o = &self.config.optimizer;
        let l = &self.config.limits;
        let hold = accel_params(0.0, inputs.accel0_mps2, &self.config);
        let brake = accel_params(-l.max_decel_mps2 * 0.9, inputs.accel0_mps2, &self.config);
        let mut candidates: Vec<Params> = self.seeds.clone();
        let carried_row = candidates.len();
        candidates.push(warm_start.unwrap_or(hold));
        candidates.push(hold);
        candidates.push(brake);
        let scored: Vec<Scored> = candidates.iter().map(|p| self.score(*p, inputs)).collect();
        let mut evaluations = scored.len();

        let mut best = 0;
        for i in 1..scored.len() {
            if Self::better(&scored[i], &scored[best]) {
                best = i;
            }
        }
        let mut carried_chosen = false;
        if warm_start.is_some() && o.continuity_margin > 0.0 {
            let c = &scored[carried_row];
            let b = &scored[best];
            if c.tier >= b.tier && c.merit >= b.merit - o.continuity_margin {
                best = carried_row;
                carried_chosen = true;
            }
        }
        let mut chosen = scored[best].clone();

        // Refinement seeds: the best few samples by the objective, the
        // carried plan first when it was kept.
        let mut order: Vec<usize> = (0..scored.len()).collect();
        order.sort_by(|a, b| scored[*b].merit.total_cmp(&scored[*a].merit).then(a.cmp(b)));
        let mut seeds: Vec<usize> = order.into_iter().take(o.n_refine_seeds.max(1)).collect();
        if carried_chosen && !seeds.contains(&carried_row) {
            seeds.pop();
            seeds.insert(0, carried_row);
        }
        let mut refined: Option<Scored> = None;
        for &seed in &seeds {
            let mut current = scored[seed].clone();
            for round in 0..o.n_refine_steps {
                let step = o.refine_step * 0.5f64.powi(round as i32);
                for i in 0..N_PARAMS {
                    for sign in [1.0, -1.0] {
                        let mut p = current.params;
                        p[i] += sign * step;
                        let s = self.score(p, inputs);
                        evaluations += 1;
                        if Self::better(&s, &current) {
                            current = s;
                            break;
                        }
                    }
                }
                // Every iterate is judged exactly; the seeds themselves are
                // not (the sampling stage already holds the best of them).
                if current.params != scored[seed].params
                    && refined.as_ref().is_none_or(|r| Self::better(&current, r))
                {
                    refined = Some(current.clone());
                }
            }
        }
        let bar = if carried_chosen {
            o.continuity_margin
        } else {
            0.0
        };
        if let Some(r) = refined {
            if (r.tier, r.merit) > (chosen.tier, chosen.merit + bar) {
                chosen = r;
            }
        }

        let per_rule = self.rules.per_rule(&chosen.signal);
        let robustness = per_rule.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let mut imminent = self
            .rules
            .imminent_hard_violation(&chosen.signal, self.fallback_rows());
        // Braking harder helps only while we are moving.
        if imminent.is_some() && inputs.speed0_mps <= l.creep_speed_mps {
            imminent = None;
        }
        PlanSolution {
            params: chosen.params,
            signal: chosen.signal,
            robustness,
            worst_rule: RuleSet::worst_violated(&per_rule),
            per_rule,
            needs_fallback: imminent.is_some(),
            imminent_rule: imminent,
            n_evaluations: evaluations,
        }
    }
}
