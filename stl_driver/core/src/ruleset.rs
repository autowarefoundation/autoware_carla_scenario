//! What a rule *is*, and how a set of them is evaluated (`ruleset.py`).
//!
//! Two evaluations, deliberately different. [`RuleSet::spec_robustness`] is
//! the exact conjunction of every rule: the specification, what is reported
//! and what decides whether a plan is acceptable. [`RuleSet::objective`] is a
//! weighted, saturated sum: what the optimizer ascends. A min of mins is flat
//! in every rule but the worst, so a gradient step would improve one rule at a
//! time; keeping the scoring separate from the specification is what makes the
//! search tractable without weakening what "satisfied" means.

use serde::{Deserialize, Serialize};

use crate::real::Real;
use crate::signals::Signal;
use crate::stl::{assert_interval_fits, conjoin, Eval, Formula, Interval};
use crate::Error;

/// One named clause of the specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub name: String,
    pub formula: Formula,
    /// Its pull in the objective the optimizer ascends.
    #[serde(with = "crate::jsonf::num")]
    pub weight: f64,
    /// How much slack is enough: the objective saturates each rule's
    /// contribution around it. Infinite leaves the rule unsaturated (JSON:
    /// `"inf"`).
    #[serde(with = "crate::jsonf::num")]
    pub margin: f64,
    /// Whether a violation may summon the emergency plan, and how the
    /// objective treats a violation (see [`RuleSet::objective`]).
    #[serde(default)]
    pub hard: bool,
    /// Where the optimizer ranks the rule ahead of the objective, highest
    /// first: among plans that do not satisfy the whole specification, one
    /// keeping the rules of a priority comes before one that does not, and
    /// between two that do not, the one breaking them least
    /// ([`RuleSet::scores`]). 0, the default, is the objective's alone.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub priority: u8,
    /// One line, surfaced by `stl-driver explain`.
    #[serde(default)]
    pub description: String,
    /// Score a violation as a hard rule's is -- linearly, without limit --
    /// without making the rule hard (see [`RuleSet::objective`]).
    #[serde(default)]
    pub unbounded_penalty: bool,
}

impl Rule {
    pub fn new(
        name: &str,
        formula: Formula,
        weight: f64,
        margin: f64,
        hard: bool,
        description: String,
    ) -> Rule {
        Rule {
            name: name.to_string(),
            formula,
            weight,
            margin,
            hard,
            priority: 0,
            description,
            unbounded_penalty: false,
        }
    }

    /// The same rule, its violation scored linearly and without limit.
    pub fn with_unbounded_penalty(self) -> Rule {
        Rule {
            unbounded_penalty: true,
            ..self
        }
    }

    /// The rule at `priority` ([`Rule::priority`]).
    pub fn with_priority(self, priority: u8) -> Rule {
        Rule { priority, ..self }
    }
}

fn is_zero(priority: &u8) -> bool {
    *priority == 0
}

/// Catch the mistakes that would otherwise surface as strange behaviour
/// (`validate_rules`).
pub fn validate_rules(rules: &[Rule], n_steps: usize) -> Result<(), Error> {
    let mut duplicates: Vec<&str> = rules
        .iter()
        .filter(|r| rules.iter().filter(|o| o.name == r.name).count() > 1)
        .map(|r| r.name.as_str())
        .collect();
    duplicates.sort();
    duplicates.dedup();
    if !duplicates.is_empty() {
        return Err(Error::new(format!("duplicate rule names: {duplicates:?}")));
    }
    for rule in rules {
        for interval in rule.formula.intervals() {
            assert_interval_fits(Some(interval), n_steps, &format!("rule {:?}", rule.name))?;
            if rule.hard {
                if let Some(upper) = interval.1 {
                    // The emergency-stop check judges hard rules on the
                    // opening rows alone, where a bounded window runs off the
                    // end and is padded with -1e9.
                    return Err(Error::new(format!(
                        "rule {:?} is hard and has the bounded interval [{}, {}]; hard rules \
                         must be unbounded, because the emergency-stop check evaluates them on \
                         a truncated signal, where a bounded window reads as -1e9. Make it \
                         soft, or drop the interval",
                        rule.name, interval.0, upper
                    )));
                }
            }
        }
        if !rule.weight.is_finite() || rule.weight <= 0.0 {
            return Err(Error::new(format!(
                "rule {:?} has non-positive weight {}",
                rule.name, rule.weight
            )));
        }
        // An infinite margin is allowed on purpose: it leaves the rule
        // unsaturated. Only NaN is refused.
        if rule.margin.is_nan() || rule.margin <= 0.0 {
            return Err(Error::new(format!(
                "rule {:?} has non-positive margin {}",
                rule.name, rule.margin
            )));
        }
    }
    Ok(())
}

/// The specification, plus the two ways of evaluating it.
#[derive(Clone, Debug, PartialEq)]
pub struct RuleSet {
    rules: Vec<Rule>,
    schema: Vec<String>,
    /// The rules' priorities above 0, highest first.
    priorities: Vec<u8>,
    /// When every hard rule is `Always` from the start over a pointwise
    /// formula, those formulas: a prefix of the signal keeps the rule exactly
    /// while their trace stays non-negative over it
    /// ([`RuleSet::hard_kept_rows`]). Empty without a hard rule; `None` when
    /// some hard rule has another shape.
    pointwise_hard: Option<Vec<Formula>>,
}

/// A plan's exact scores ([`RuleSet::scores`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Scores {
    /// The objective.
    pub merit: f64,
    /// The specification's robustness.
    pub robustness: f64,
    /// For each of [`Rule::priority`]'s levels above 0, highest first, the
    /// least robustness of its rules, or 0 where they all hold.
    pub priorities: Vec<f64>,
}

impl RuleSet {
    /// A rule set over signals whose columns `schema` names, with every
    /// column a formula names resolved against it. Not validated against a
    /// horizon: [`validate_rules`] does that, as in Python.
    pub fn new(rules: Vec<Rule>, schema: &[&str]) -> Result<RuleSet, Error> {
        if rules.is_empty() {
            return Err(Error::new("cannot conjoin an empty set of formulas"));
        }
        let resolved = rules
            .into_iter()
            .map(|r| {
                let formula = r
                    .formula
                    .resolved(schema)
                    .map_err(|e| Error::new(format!("rule {:?}: {e}", r.name)))?;
                Ok(Rule { formula, ..r })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let mut priorities: Vec<u8> = resolved
            .iter()
            .map(|r| r.priority)
            .filter(|p| *p > 0)
            .collect();
        priorities.sort_unstable_by(|a, b| b.cmp(a));
        priorities.dedup();
        let pointwise_hard = resolved
            .iter()
            .filter(|r| r.hard)
            .map(|r| match &r.formula {
                Formula::Always {
                    arg,
                    interval: None | Some(Interval(0, None)),
                } if arg.is_pointwise() => Some((**arg).clone()),
                _ => None,
            })
            .collect();
        Ok(RuleSet {
            pointwise_hard,
            rules: resolved,
            schema: schema.iter().map(|s| s.to_string()).collect(),
            priorities,
        })
    }

    pub fn rules(&self) -> &[Rule] {
        &self.rules
    }

    pub fn len(&self) -> usize {
        self.rules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub fn names(&self) -> Vec<&str> {
        self.rules.iter().map(|r| r.name.as_str()).collect()
    }

    pub fn hard_rules(&self) -> Vec<&str> {
        self.rules
            .iter()
            .filter(|r| r.hard)
            .map(|r| r.name.as_str())
            .collect()
    }

    /// The column names the formulas read.
    pub fn schema(&self) -> Vec<&str> {
        self.schema.iter().map(|s| s.as_str()).collect()
    }

    /// The whole specification as one conjunction.
    pub fn spec(&self) -> Formula {
        conjoin(self.rules.iter().map(|r| r.formula.clone()).collect())
            .expect("a rule set is never empty")
    }

    /// The specification's robustness: exact, and the number reported. The
    /// minimum over the rules, which is the conjunction's value.
    pub fn spec_robustness<R: Real>(&self, signal: &Signal<R>) -> R {
        let mut worst: Option<R> = None;
        for rule in &self.rules {
            let r = rule.formula.robustness(signal, Eval::Exact);
            worst = Some(match worst {
                Some(w) if w.v() <= r.v() => w,
                _ => r,
            });
        }
        worst.expect("a rule set is never empty")
    }

    /// Each rule's robustness separately, in rule order.
    pub fn per_rule<R: Real>(&self, signal: &Signal<R>, eval: Eval) -> Vec<(String, R)> {
        self.rules
            .iter()
            .map(|r| (r.name.clone(), r.formula.robustness(signal, eval)))
            .collect()
    }

    /// What the optimizer ascends: a weighted, saturated sum.
    ///
    /// `margin * tanh(rho / margin)` per rule. A **soft** rule saturates in
    /// both directions: its influence is bounded either way, and so is its
    /// gradient -- a violation more than a couple of margins deep reads as
    /// flat, and the rule stops pulling the plan back. A **hard** rule, and a
    /// soft one with `unbounded_penalty`, saturates only above (the minimum of
    /// `rho` and its saturation): rewards for surplus level off, but the
    /// penalty for a violation grows without limit and its gradient never
    /// dies, so a collision always dominates however much progress is on
    /// offer, and a speed far over the limit is pulled down however far over
    /// it is.
    pub fn objective<R: Real>(&self, signal: &Signal<R>, eval: Eval) -> R {
        let mut total = R::cst(0.0);
        for rule in &self.rules {
            let r = rule.formula.robustness(signal, eval);
            total += saturated(r, rule) * rule.weight;
        }
        total
    }

    /// Both exact scores -- the objective and the robustness -- from one
    /// evaluation of the rules (`merit_and_robustness`).
    pub fn merit_and_robustness(&self, signal: &Signal<f64>) -> (f64, f64) {
        let s = self.scores(signal);
        (s.merit, s.robustness)
    }

    /// Every exact score the optimizer ranks plans by, from one evaluation
    /// of the rules.
    pub fn scores(&self, signal: &Signal<f64>) -> Scores {
        let mut scores = Scores {
            merit: 0.0,
            robustness: f64::INFINITY,
            priorities: vec![0.0; self.priorities.len()],
        };
        for rule in &self.rules {
            let r = rule.formula.robustness(signal, Eval::Exact);
            scores.robustness = scores.robustness.min(r);
            scores.merit += saturated(r, rule) * rule.weight;
            if let Some(level) = self.priorities.iter().position(|p| *p == rule.priority) {
                scores.priorities[level] = scores.priorities[level].min(r);
            }
        }
        scores
    }

    /// Name of the most-violated rule, or `None` if all are satisfied. Ties
    /// go to the first in `per_rule`'s order, as Python's `min` does.
    pub fn worst_violated(per_rule: &[(String, f64)]) -> Option<String> {
        let mut worst: Option<(&str, f64)> = None;
        for (name, value) in per_rule {
            if *value < 0.0 && worst.is_none_or(|(_, w)| *value < w) {
                worst = Some((name, *value));
            }
        }
        worst.map(|(n, _)| n.to_string())
    }

    /// The opening `n_steps` rows of `signal`, at least two -- the fewest a
    /// hard rule is judged over -- and at most all of them.
    fn hard_window(signal: &Signal<f64>, n_steps: usize) -> Signal<f64> {
        signal.truncated(n_steps.min(signal.rows()).max(2))
    }

    /// The worst hard rule's robustness over the opening `n_steps` rows.
    pub fn hard_window_robustness(
        &self,
        signal: &Signal<f64>,
        n_steps: usize,
    ) -> Result<f64, Error> {
        let window = Self::hard_window(signal, n_steps);
        let mut worst: Option<f64> = None;
        for rule in self.rules.iter().filter(|r| r.hard) {
            let r = rule.formula.robustness(&window, Eval::Exact);
            worst = Some(worst.map_or(r, |w: f64| w.min(r)));
        }
        worst.ok_or_else(|| Error::new("the specification has no hard rule"))
    }

    /// How many opening rows of `signal` keep every hard rule: all of them
    /// for a plan that keeps the hard rules throughout, fewer the sooner one
    /// is broken, 0 when one is broken within the first two rows (the fewest
    /// [`RuleSet::hard_window_robustness`] judges); `None` without a hard
    /// rule.
    ///
    /// For the usual hard rule, `Always` from the start over a formula of one
    /// row at a time, that is the first row its trace goes negative at, read
    /// off one trace of the whole signal. Otherwise it is found by bisection:
    /// hard rules are unbounded ([`validate_rules`]), so keeping them over a
    /// prefix of the signal keeps them over every shorter one.
    pub fn hard_kept_rows(&self, signal: &Signal<f64>) -> Option<usize> {
        let rows = signal.rows();
        match &self.pointwise_hard {
            Some(formulas) if formulas.is_empty() => None,
            Some(formulas) => {
                let first_broken = formulas
                    .iter()
                    .filter_map(|f| f.trace(signal, Eval::Exact).iter().position(|r| *r < 0.0))
                    .min()
                    .unwrap_or(rows);
                Some(if first_broken < 2 { 0 } else { first_broken })
            }
            None => self.hard_kept_rows_by_bisection(signal),
        }
    }

    /// [`RuleSet::hard_kept_rows`] for hard rules of any shape: the most
    /// opening rows that keep them, kept over `lo` and broken within `hi`
    /// throughout (a window of one row is judged as one of two).
    fn hard_kept_rows_by_bisection(&self, signal: &Signal<f64>) -> Option<usize> {
        if !self.rules.iter().any(|r| r.hard) {
            return None;
        }
        let keeps = |n: usize| self.hard_window_robustness(signal, n).map(|r| r >= 0.0);
        let (mut lo, mut hi) = (0, signal.rows() + 1);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if keeps(mid).ok()? {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }

    /// The first hard rule violated within the opening `n_steps`, if any:
    /// what summons the emergency plan.
    pub fn imminent_hard_violation(&self, signal: &Signal<f64>, n_steps: usize) -> Option<String> {
        let window = Self::hard_window(signal, n_steps);
        self.rules
            .iter()
            .filter(|r| r.hard)
            .find(|r| r.formula.robustness(&window, Eval::Exact) < 0.0)
            .map(|r| r.name.clone())
    }
}

/// One rule's contribution to the objective (`RuleSet._saturate`).
#[inline]
fn saturated<R: Real>(robustness: R, rule: &Rule) -> R {
    if !rule.margin.is_finite() {
        return robustness;
    }
    let s = (robustness / rule.margin).tanh() * rule.margin;
    if (rule.hard || rule.unbounded_penalty) && robustness.v() < s.v() {
        // Keep violations linear and unbounded; saturate rewards.
        robustness
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::StlDriverConfig;
    use crate::rules::build_rules;
    use crate::signals::{signal_from_columns, DRIVING_COLUMNS};

    #[test]
    fn the_pointwise_hard_rule_shortcut_agrees_with_the_bisection() {
        let config = StlDriverConfig::default();
        let rules = RuleSet::new(build_rules(&config).unwrap(), &DRIVING_COLUMNS).unwrap();
        // The default hard rules all take the shortcut.
        assert!(rules.pointwise_hard.as_ref().is_some_and(|f| !f.is_empty()));
        let n = config.horizon.n_steps;
        let dip = |at: usize, depth: f64| -> Vec<f64> {
            (0..n).map(|t| if t >= at { depth } else { 5.0 }).collect()
        };
        let mut signals = vec![signal_from_columns(&[("clearance", vec![5.0; n])])];
        for at in [0, 1, 2, 3, 17, n - 1] {
            signals.push(signal_from_columns(&[("clearance", dip(at, -0.5))]));
            signals.push(signal_from_columns(&[("speed", dip(at, -0.3))]));
            signals.push(signal_from_columns(&[
                ("clearance", dip(at + 5, -1.0)),
                ("speed", dip(at, -0.3)),
            ]));
        }
        let kept: Vec<Option<usize>> = signals.iter().map(|s| rules.hard_kept_rows(s)).collect();
        for (signal, kept) in signals.iter().zip(&kept) {
            assert_eq!(*kept, rules.hard_kept_rows_by_bisection(signal));
        }
        for expected in [0, 3, 17, n - 1, n] {
            assert!(kept.contains(&Some(expected)), "{kept:?}");
        }
        // Without a hard rule there is nothing to keep.
        let soft: Vec<Rule> = build_rules(&config)
            .unwrap()
            .into_iter()
            .filter(|r| !r.hard)
            .collect();
        let soft = RuleSet::new(soft, &DRIVING_COLUMNS).unwrap();
        assert_eq!(soft.hard_kept_rows(&signals[1]), None);
        assert_eq!(soft.hard_kept_rows_by_bisection(&signals[1]), None);
    }
}
