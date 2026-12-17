//! The driving specification (`stl_driver/src/stl_driver/rules.py`) and how
//! a set of rules is scored (`ruleset.py`).
//!
//! Each rule is written out as its exact quantitative STL semantics at
//! `t = 0`: `Always` is the minimum over its window, `Eventually` the
//! maximum, `And` a minimum, `Implies(a, b)` is `max(-a, b)`, and the
//! predicates `x > c` and `x < c` read `x - c` and `c - x`.

use super::config::{Horizon, Limits, StlConfig};
use super::rollout::{col, Signal};

/// One named clause of the specification (`Rule`).
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    pub name: &'static str,
    pub weight: f64,
    pub margin: f64,
    pub hard: bool,
    pub description: &'static str,
    eval: fn(&Signal, &Ctx) -> f64,
}

/// The constants a rule reads that are not in the signal.
#[derive(Clone, Debug)]
pub struct Ctx {
    pub limits: Limits,
    pub horizon: Horizon,
}

fn always(signal: &Signal, rows: std::ops::Range<usize>, f: impl Fn(&[f64]) -> f64) -> f64 {
    signal[rows]
        .iter()
        .map(|r| f(r))
        .fold(f64::INFINITY, f64::min)
}

fn whole(signal: &Signal) -> std::ops::Range<usize> {
    0..signal.len()
}

fn speed_limit(s: &Signal, c: &Ctx) -> f64 {
    let tol = c.limits.speed_tolerance_mps;
    always(s, whole(s), |r| r[col::SPEED_HEADROOM] + tol)
}

fn no_reverse(s: &Signal, _: &Ctx) -> f64 {
    always(s, whole(s), |r| r[col::SPEED] + 0.05)
}

fn stop_on_red(s: &Signal, _: &Ctx) -> f64 {
    always(s, whole(s), |r| {
        (-r[col::LIGHT_GATE]).max(r[col::STOP_SLACK])
    })
}

fn stop_at_route_end(s: &Signal, _: &Ctx) -> f64 {
    always(s, whole(s), |r| r[col::ROUTE_END_SLACK])
}

fn collision_free(s: &Signal, _: &Ctx) -> f64 {
    always(s, whole(s), |r| r[col::CLEARANCE])
}

fn safe_headway(s: &Signal, _: &Ctx) -> f64 {
    always(s, whole(s), |r| r[col::HEADWAY_SLACK])
}

fn stay_on_route(s: &Signal, _: &Ctx) -> f64 {
    always(s, whole(s), |r| r[col::ROUTE_SLACK])
}

fn lane_keeping(s: &Signal, c: &Ctx) -> f64 {
    let half = c.limits.lane_half_width_m;
    let start = c.horizon.index_at(0.5).min(s.len().saturating_sub(1));
    let end = (c.horizon.n_steps - 1).min(s.len().saturating_sub(1));
    always(s, start..end + 1, |r| {
        (half - r[col::LATERAL_OFFSET]).min(r[col::LATERAL_OFFSET] + half)
    })
}

fn comfort(s: &Signal, c: &Ctx) -> f64 {
    let l = &c.limits;
    always(s, whole(s), |r| {
        let a = r[col::ACCEL];
        let j = r[col::JERK];
        let y = r[col::LATERAL_ACCEL];
        (l.max_accel_mps2 - a)
            .min(a + l.max_decel_mps2)
            .min(l.max_jerk_mps3 - j)
            .min(j + l.max_jerk_mps3)
            .min(l.max_lat_accel_mps2 - y)
            .min(y + l.max_lat_accel_mps2)
    })
}

fn makes_progress(s: &Signal, c: &Ctx) -> f64 {
    let l = &c.limits;
    let unobstructed = always(s, whole(s), |r| {
        (r[col::HEADWAY_SLACK] - l.standstill_gap_m)
            .min(r[col::OBSTRUCTION] - l.liveness_clearance_m)
    });
    let last = (c.horizon.n_steps - 1).min(s.len().saturating_sub(1));
    let progress = s[..last + 1]
        .iter()
        .map(|r| r[col::PROGRESS_SLACK])
        .fold(f64::NEG_INFINITY, f64::max);
    (-unobstructed).max(progress)
}

/// The specification, in `rules.py`'s order.
pub fn build_rules() -> Vec<Rule> {
    vec![
        Rule {
            name: "speed_limit",
            weight: 2.0,
            margin: 1.0,
            hard: false,
            description: "Never exceed the target speed by more than the tolerance.",
            eval: speed_limit,
        },
        Rule {
            name: "no_reverse",
            weight: 4.0,
            margin: 0.5,
            hard: true,
            description: "Never plan to travel backwards along the route.",
            eval: no_reverse,
        },
        Rule {
            name: "stop_on_red",
            weight: 6.0,
            margin: 0.5,
            hard: true,
            description: "While a red or amber light governs us, never cross its stop line.",
            eval: stop_on_red,
        },
        Rule {
            name: "stop_at_route_end",
            weight: 6.0,
            margin: 0.5,
            hard: true,
            description: "Where the route ends, stop before its end.",
            eval: stop_at_route_end,
        },
        Rule {
            name: "collision_free",
            weight: 10.0,
            margin: 0.5,
            hard: true,
            description: "Keep clearance from every predicted actor at all times.",
            eval: collision_free,
        },
        Rule {
            name: "safe_headway",
            weight: 5.0,
            margin: 3.0,
            hard: false,
            description: "Keep the RSS safe distance, bumper to bumper, behind the vehicle ahead.",
            eval: safe_headway,
        },
        Rule {
            name: "stay_on_route",
            weight: 4.0,
            margin: 5.0,
            hard: true,
            description: "Never plan past the end of the published route.",
            eval: stay_on_route,
        },
        Rule {
            name: "lane_keeping",
            weight: 3.0,
            margin: 1.2 * 0.85,
            hard: false,
            description: "Stay within the corridor around the route centreline.",
            eval: lane_keeping,
        },
        Rule {
            name: "comfort",
            weight: 1.0,
            margin: 0.5,
            hard: false,
            description: "Keep acceleration, jerk and lateral acceleration within comfort bounds.",
            eval: comfort,
        },
        Rule {
            name: "makes_progress",
            weight: 2.0,
            margin: 5.0,
            hard: false,
            description: "Cover a reasonable distance over the planning horizon.",
            eval: makes_progress,
        },
    ]
}

/// The specification plus its two evaluations (`RuleSet`).
#[derive(Clone, Debug)]
pub struct RuleSet {
    pub rules: Vec<Rule>,
    pub ctx: Ctx,
}

impl RuleSet {
    pub fn new(config: &StlConfig) -> RuleSet {
        let mut rules = build_rules();
        for r in rules.iter_mut() {
            if r.name == "lane_keeping" {
                r.margin = config.limits.lane_half_width_m * 0.85;
            }
            if r.name == "makes_progress" {
                r.margin = config.limits.progress_margin_m;
            }
        }
        RuleSet {
            rules,
            ctx: Ctx {
                limits: config.limits.clone(),
                horizon: config.horizon,
            },
        }
    }

    pub fn robustness(&self, rule: &Rule, signal: &Signal) -> f64 {
        (rule.eval)(signal, &self.ctx)
    }

    /// Each rule's exact robustness.
    pub fn per_rule(&self, signal: &Signal) -> Vec<(&'static str, f64)> {
        self.rules
            .iter()
            .map(|r| (r.name, self.robustness(r, signal)))
            .collect()
    }

    fn saturate(rule: &Rule, robustness: f64) -> f64 {
        let s = rule.margin * (robustness / rule.margin).tanh();
        if rule.hard {
            s.min(robustness)
        } else {
            s
        }
    }

    /// The weighted, saturated objective and the specification's exact
    /// robustness (the minimum over the rules), from one evaluation.
    pub fn merit_and_robustness(&self, signal: &Signal) -> (f64, f64) {
        let mut total = 0.0;
        let mut worst = f64::INFINITY;
        for r in &self.rules {
            let rho = self.robustness(r, signal);
            worst = worst.min(rho);
            total += r.weight * Self::saturate(r, rho);
        }
        (total, worst)
    }

    /// The worst hard rule over the opening `n_steps` rows.
    pub fn hard_window_robustness(&self, signal: &Signal, n_steps: usize) -> f64 {
        let rows = n_steps.min(signal.len()).max(2.min(signal.len()));
        let window: Signal = signal[..rows].to_vec();
        self.rules
            .iter()
            .filter(|r| r.hard)
            .map(|r| self.robustness(r, &window))
            .fold(f64::INFINITY, f64::min)
    }

    /// The first hard rule violated within the opening `n_steps` rows.
    pub fn imminent_hard_violation(&self, signal: &Signal, n_steps: usize) -> Option<&'static str> {
        let rows = n_steps.min(signal.len()).max(2.min(signal.len()));
        let window: Signal = signal[..rows].to_vec();
        self.rules
            .iter()
            .filter(|r| r.hard)
            .find(|r| self.robustness(r, &window) < 0.0)
            .map(|r| r.name)
    }

    /// The most violated rule, if any.
    pub fn worst_violated(per_rule: &[(&'static str, f64)]) -> Option<&'static str> {
        per_rule
            .iter()
            .filter(|(_, v)| *v < 0.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(n, _)| *n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row() -> [f64; col::N_COLUMNS] {
        let mut r = [100.0; col::N_COLUMNS];
        r[col::SPEED] = 5.0;
        r[col::ACCEL] = 0.0;
        r[col::JERK] = 0.0;
        r[col::LATERAL_OFFSET] = 0.0;
        r[col::LATERAL_ACCEL] = 0.0;
        r[col::LIGHT_GATE] = -20.0;
        r[col::SPEED_HEADROOM] = 0.5;
        r
    }

    #[test]
    fn spec_robustness_is_the_minimum_over_the_rules() {
        let rs = RuleSet::new(&StlConfig::default());
        let mut s: Signal = vec![row(); 40];
        s[10][col::CLEARANCE] = -0.3;
        let per = rs.per_rule(&s);
        let (_, worst) = rs.merit_and_robustness(&s);
        let min = per.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        assert_eq!(worst, min);
        assert_eq!(RuleSet::worst_violated(&per), Some("collision_free"));
        assert!((per.iter().find(|p| p.0 == "collision_free").unwrap().1 + 0.3).abs() < 1e-12);
        assert_eq!(rs.imminent_hard_violation(&s, 12), Some("collision_free"));
        assert_eq!(rs.imminent_hard_violation(&s, 5), None);
    }

    #[test]
    fn an_inactive_light_is_vacuous() {
        let rs = RuleSet::new(&StlConfig::default());
        let mut s: Signal = vec![row(); 40];
        for r in s.iter_mut() {
            r[col::STOP_SLACK] = -5.0;
        }
        let per = rs.per_rule(&s);
        assert_eq!(per.iter().find(|p| p.0 == "stop_on_red").unwrap().1, 20.0);
        for r in s.iter_mut() {
            r[col::LIGHT_GATE] = 20.0;
        }
        let per = rs.per_rule(&s);
        assert_eq!(per.iter().find(|p| p.0 == "stop_on_red").unwrap().1, -5.0);
    }

    #[test]
    fn lane_keeping_ignores_the_first_half_second() {
        let rs = RuleSet::new(&StlConfig::default());
        let mut s: Signal = vec![row(); 40];
        for r in s.iter_mut().take(4) {
            r[col::LATERAL_OFFSET] = 2.0;
        }
        let per = rs.per_rule(&s);
        assert!((per.iter().find(|p| p.0 == "lane_keeping").unwrap().1 - 1.2).abs() < 1e-12);
    }
}
