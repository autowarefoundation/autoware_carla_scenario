//! Signal Temporal Logic: formulas as data, and their robustness.
//!
//! This replaces STLCG++ and `stl_backend.py`. A formula is a plain tree that
//! serializes to JSON, so a specification built in Python (or anywhere) is
//! sent over and evaluated here. The semantics are STLCG++'s at the pinned
//! commit *as `stl_backend.py` evaluates it*, including its fast paths, which
//! are not always bit-for-bit upstream's general path:
//!
//! * **Intervals are timestep indices**, `[a, b]` meaning `[t+a, t+b]`;
//!   `[a, inf)` is `Interval(a, None)`, and a missing interval is `[0, inf)`.
//! * **A bounded window past the horizon is padded with `-1e9`** (upstream's
//!   `padding=None`), so `Always` over it reads `-1e9`;
//!   [`assert_interval_fits`] refuses such a rule at construction.
//! * **`And` and `Or` are n-ary and flattened** through nested `And` (or
//!   `Or`) nodes, as upstream's `separate_and` does, so a smooth reduction is
//!   over every operand at once rather than over nested pairs.
//! * **Two evaluation modes**: exact min/max (`approx_method="true"`) and
//!   `softmax` with an *inverse* temperature (larger is sharper). `logsumexp`
//!   is not offered: its `-log(N)/temperature` bias swamps a robustness
//!   measured in metres, which is why `stl_backend.smooth` never asked for
//!   it.
//! * **A rule's robustness is its trace at `t = 0`**, reached the way
//!   `scalar_robustness` reaches it: connectives pointwise on their
//!   children's values at `t = 0`, and a temporal operator whose window is a
//!   suffix of the horizon (`[a, inf)` or `[a, T-1]`) reduced straight to its
//!   value with one (soft) min or max over `signal[a..]`.
//! * **A temporal operator's whole trace**, where a parent needs it (a
//!   temporal operator nested in another, or inside a connective whose trace
//!   is asked for), is `_suffix_trace` for suffix windows: one reversed scan
//!   with one global softmax shift, falling back to the exact scan where the
//!   weights of a suffix underflow below `1e-30` (where the soft value has
//!   converged on the hard one anyway). Other windows are upstream's general
//!   path: each window reduced on its own, entries past the horizon `-1e9`.

use serde::{Deserialize, Serialize};

use crate::real::Real;
use crate::signals::Signal;
use crate::Error;

/// What upstream pads past the horizon with, and masks with.
pub const LARGE_NUMBER: f64 = 1e9;

/// Below this a suffix's softmax weights have underflowed (`_UNDERFLOW`).
const UNDERFLOW: f64 = 1e-30;

/// Which column a predicate reads: by index, or by the name a signal's
/// schema gives it (resolved when a [`crate::ruleset::RuleSet`] is built).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Column {
    Index(usize),
    Name(String),
}

/// A comparison against a constant. `<=` and `>=` are `<` and `>`, as
/// upstream's `Predicate.__le__` and `__ge__` are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cmp {
    #[serde(rename = ">")]
    Gt,
    #[serde(rename = ">=")]
    Ge,
    #[serde(rename = "<")]
    Lt,
    #[serde(rename = "<=")]
    Le,
    #[serde(rename = "==")]
    Eq,
}

/// A temporal window in timestep indices: `[lower, upper]`, `upper = None`
/// for unbounded. JSON: `[2, 39]`, `[0, null]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Interval(pub usize, pub Option<usize>);

/// An STL formula over the columns of a `[T, D]` signal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Formula {
    /// `column cmp value`: `x - c` for `>`, `c - x` for `<`, `-|x - c|` for
    /// `==`.
    Predicate {
        column: Column,
        cmp: Cmp,
        value: f64,
    },
    Not {
        arg: Box<Formula>,
    },
    And {
        args: Vec<Formula>,
    },
    Or {
        args: Vec<Formula>,
    },
    /// `max(-lhs, rhs)`.
    Implies {
        lhs: Box<Formula>,
        rhs: Box<Formula>,
    },
    Always {
        arg: Box<Formula>,
        #[serde(default)]
        interval: Option<Interval>,
    },
    Eventually {
        arg: Box<Formula>,
        #[serde(default)]
        interval: Option<Interval>,
    },
}

/// How robustness is evaluated (`EXACT` and `smooth(temperature)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Eval {
    /// Exact min/max: what a robustness value means by definition, and what
    /// decides and reports.
    Exact,
    /// Softmax-weighted min/max at this inverse temperature: a convex
    /// combination of the signal's own values, so its error is bounded by
    /// their spread. What the gradient stage ascends.
    Softmax(f64),
}

/// `smooth(temperature)`: the only approved way to ask for a differentiable
/// evaluation. `temperature` is an inverse temperature and must be finite
/// and positive.
pub fn smooth(temperature: f64) -> Result<Eval, Error> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(Error::new(format!(
            "temperature must be positive, got {}",
            crate::config::py_float(temperature)
        )));
    }
    Ok(Eval::Softmax(temperature))
}

// -- constructors, so a specification reads like `rules.py` ------------------

/// `column > value`.
pub fn gt(column: usize, value: f64) -> Formula {
    Formula::Predicate {
        column: Column::Index(column),
        cmp: Cmp::Gt,
        value,
    }
}

/// `column < value`.
pub fn lt(column: usize, value: f64) -> Formula {
    Formula::Predicate {
        column: Column::Index(column),
        cmp: Cmp::Lt,
        value,
    }
}

pub fn not(arg: Formula) -> Formula {
    Formula::Not { arg: Box::new(arg) }
}

pub fn and(args: Vec<Formula>) -> Formula {
    Formula::And { args }
}

pub fn or(args: Vec<Formula>) -> Formula {
    Formula::Or { args }
}

pub fn implies(lhs: Formula, rhs: Formula) -> Formula {
    Formula::Implies {
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

/// `Always(arg)` over `[0, inf)`, or over `interval`.
pub fn always(arg: Formula, interval: Option<Interval>) -> Formula {
    Formula::Always {
        arg: Box::new(arg),
        interval,
    }
}

pub fn eventually(arg: Formula, interval: Option<Interval>) -> Formula {
    Formula::Eventually {
        arg: Box::new(arg),
        interval,
    }
}

/// Fold formulas into one conjunction (`conjoin`).
pub fn conjoin(formulas: Vec<Formula>) -> Result<Formula, Error> {
    if formulas.is_empty() {
        return Err(Error::new("cannot conjoin an empty set of formulas"));
    }
    Ok(and(formulas))
}

impl Formula {
    /// Every explicit interval in the tree (`ruleset._intervals`).
    pub fn intervals(&self) -> Vec<Interval> {
        let mut out = Vec::new();
        self.walk(&mut |f| {
            if let Formula::Always {
                interval: Some(i), ..
            }
            | Formula::Eventually {
                interval: Some(i), ..
            } = f
            {
                out.push(*i);
            }
        });
        out
    }

    /// Whether the formula reads each row on its own: it holds no temporal
    /// operator, so its trace at a row depends on that row alone.
    pub fn is_pointwise(&self) -> bool {
        let mut pointwise = true;
        self.walk(&mut |f| {
            if matches!(f, Formula::Always { .. } | Formula::Eventually { .. }) {
                pointwise = false;
            }
        });
        pointwise
    }

    fn walk(&self, visit: &mut dyn FnMut(&Formula)) {
        visit(self);
        match self {
            Formula::Predicate { .. } => {}
            Formula::Not { arg }
            | Formula::Always { arg, .. }
            | Formula::Eventually { arg, .. } => arg.walk(visit),
            Formula::And { args } | Formula::Or { args } => {
                for a in args {
                    a.walk(visit);
                }
            }
            Formula::Implies { lhs, rhs } => {
                lhs.walk(visit);
                rhs.walk(visit);
            }
        }
    }

    /// The formula with every named column replaced by its index in
    /// `schema`, and every index checked against it.
    pub fn resolved(&self, schema: &[&str]) -> Result<Formula, Error> {
        let boxed =
            |f: &Formula| -> Result<Box<Formula>, Error> { Ok(Box::new(f.resolved(schema)?)) };
        Ok(match self {
            Formula::Predicate { column, cmp, value } => {
                let index = match column {
                    Column::Index(i) => *i,
                    Column::Name(name) => {
                        schema.iter().position(|c| c == name).ok_or_else(|| {
                            Error::new(format!("no column {name:?}; one of {schema:?}"))
                        })?
                    }
                };
                if index >= schema.len() {
                    return Err(Error::new(format!(
                        "column {index} is out of range for a {}-column signal",
                        schema.len()
                    )));
                }
                Formula::Predicate {
                    column: Column::Index(index),
                    cmp: *cmp,
                    value: *value,
                }
            }
            Formula::Not { arg } => Formula::Not { arg: boxed(arg)? },
            Formula::And { args } => {
                if args.is_empty() {
                    return Err(Error::new("an And needs at least one operand"));
                }
                Formula::And {
                    args: args
                        .iter()
                        .map(|a| a.resolved(schema))
                        .collect::<Result<_, _>>()?,
                }
            }
            Formula::Or { args } => {
                if args.is_empty() {
                    return Err(Error::new("an Or needs at least one operand"));
                }
                Formula::Or {
                    args: args
                        .iter()
                        .map(|a| a.resolved(schema))
                        .collect::<Result<_, _>>()?,
                }
            }
            Formula::Implies { lhs, rhs } => Formula::Implies {
                lhs: boxed(lhs)?,
                rhs: boxed(rhs)?,
            },
            Formula::Always { arg, interval } => Formula::Always {
                arg: boxed(arg)?,
                interval: non_empty(*interval)?,
            },
            Formula::Eventually { arg, interval } => Formula::Eventually {
                arg: boxed(arg)?,
                interval: non_empty(*interval)?,
            },
        })
    }

    /// The formula as `stl-driver explain` prints it, with column names from
    /// `schema`.
    pub fn display(&self, schema: &[&str]) -> String {
        let interval = |i: &Option<Interval>| match i {
            None => "[0, inf]".to_string(),
            Some(Interval(a, None)) => format!("[{a}, inf]"),
            Some(Interval(a, Some(b))) => format!("[{a}, {b}]"),
        };
        match self {
            Formula::Predicate { column, cmp, value } => {
                let name = match column {
                    Column::Index(i) => schema.get(*i).map_or(format!("#{i}"), |s| s.to_string()),
                    Column::Name(n) => n.clone(),
                };
                let op = match cmp {
                    Cmp::Gt | Cmp::Ge => ">",
                    Cmp::Lt | Cmp::Le => "<",
                    Cmp::Eq => "==",
                };
                format!("{name} {op} {value:?}")
            }
            Formula::Not { arg } => format!("¬({})", arg.display(schema)),
            Formula::And { args } => args
                .iter()
                .map(|a| format!("({})", a.display(schema)))
                .collect::<Vec<_>>()
                .join(" ∧ "),
            Formula::Or { args } => args
                .iter()
                .map(|a| format!("({})", a.display(schema)))
                .collect::<Vec<_>>()
                .join(" ∨ "),
            Formula::Implies { lhs, rhs } => {
                format!("({}) ⇒ ({})", lhs.display(schema), rhs.display(schema))
            }
            Formula::Always { arg, interval: i } => {
                format!("◻ {}( {} )", interval(i), arg.display(schema))
            }
            Formula::Eventually { arg, interval: i } => {
                format!("♢ {}( {} )", interval(i), arg.display(schema))
            }
        }
    }
}

/// `interval`, unless it is empty: evaluating `[a, b]` with `a > b` would
/// reduce over no values at all.
fn non_empty(interval: Option<Interval>) -> Result<Option<Interval>, Error> {
    if let Some(Interval(lower, Some(upper))) = interval {
        if lower > upper {
            return Err(Error::new(format!("interval [{lower}, {upper}] is empty")));
        }
    }
    Ok(interval)
}

// -- reductions -----------------------------------------------------------------

/// Soft or exact maximum of `values` (`_maxish`).
fn maxish<R: Real>(values: &[R], eval: Eval) -> R {
    let mut best = values[0];
    for &x in &values[1..] {
        if x.v() > best.v() {
            best = x;
        }
    }
    match eval {
        Eval::Exact => best,
        Eval::Softmax(temperature) => {
            // Shifted by the maximum, as softmax shifts internally; the shift
            // cancels in the ratio, so it carries no derivative.
            let shift = best.v();
            let mut total = R::cst(0.0);
            let mut weighted = R::cst(0.0);
            for &x in values {
                let w = ((x - shift) * temperature).exp();
                total += w;
                weighted += w * x;
            }
            weighted / total
        }
    }
}

fn minish<R: Real>(values: &[R], eval: Eval) -> R {
    let negated: Vec<R> = values.iter().map(|&x| -x).collect();
    -maxish(&negated, eval)
}

fn reduce<R: Real>(values: &[R], minimum: bool, eval: Eval) -> R {
    if minimum {
        minish(values, eval)
    } else {
        maxish(values, eval)
    }
}

/// `result[t]` is `values[t..]` reduced, in one pass (`_suffix_reduce`).
fn suffix_reduce<R: Real>(values: &[R], minimum: bool, eval: Eval) -> Vec<R> {
    let sign = if minimum { -1.0 } else { 1.0 };
    let x: Vec<R> = values.iter().map(|&v| v * sign).collect();
    let n = x.len();
    let mut exact = x.clone();
    for t in (0..n.saturating_sub(1)).rev() {
        if exact[t + 1].v() > exact[t].v() {
            exact[t] = exact[t + 1];
        }
    }
    let Eval::Softmax(temperature) = eval else {
        return exact.into_iter().map(|e| e * sign).collect();
    };
    // One shift for the whole signal; where a suffix sits far enough below
    // it, its weights underflow and the exact scan -- the limit the soft one
    // approaches -- stands in.
    let shift = x.iter().fold(f64::NEG_INFINITY, |m, v| m.max(v.v()));
    let mut out = vec![R::cst(0.0); n];
    let mut total = R::cst(0.0);
    let mut weighted = R::cst(0.0);
    for t in (0..n).rev() {
        let w = ((x[t] - shift) * temperature).exp();
        total += w;
        weighted += w * x[t];
        out[t] = if total.v() > UNDERFLOW {
            weighted / total.clamp_min(UNDERFLOW)
        } else {
            exact[t]
        } * sign;
    }
    out
}

/// Whether a window ends at the horizon: `[a, inf)` or `[a, T-1]`.
fn is_suffix(upper: Option<usize>, n_steps: usize) -> bool {
    match upper {
        None => true,
        Some(b) => b + 1 == n_steps,
    }
}

/// A temporal operator's trace (`Always`/`Eventually.robustness_trace`).
fn temporal_trace<R: Real>(
    values: &[R],
    interval: Option<Interval>,
    minimum: bool,
    eval: Eval,
) -> Vec<R> {
    let n = values.len();
    let Interval(lower, upper) = interval.unwrap_or(Interval(0, None));
    if is_suffix(upper, n) {
        // `_suffix_trace`.
        let scan = suffix_reduce(values, minimum, eval);
        return (0..n)
            .map(|t| {
                let start = t + lower;
                let mut reachable = start < n;
                if let (Some(b), true) = (upper, minimum) {
                    // A bounded `Always` pads past the horizon with -1e9: only
                    // the windows that end inside it survive.
                    reachable = reachable && t + b < n;
                }
                if reachable {
                    scan[start.min(n - 1)]
                } else {
                    R::cst(-LARGE_NUMBER)
                }
            })
            .collect();
    }
    // Upstream's general path: each window on its own, padded past the
    // horizon with -1e9.
    let upper = upper.expect("a non-suffix window is bounded");
    (0..n)
        .map(|t| {
            let window: Vec<R> = (t + lower..=t + upper)
                .map(|i| {
                    if i < n {
                        values[i]
                    } else {
                        R::cst(-LARGE_NUMBER)
                    }
                })
                .collect();
            reduce(&window, minimum, eval)
        })
        .collect()
}

fn flatten<'a>(args: &'a [Formula], conjunction: bool, out: &mut Vec<&'a Formula>) {
    for a in args {
        match (a, conjunction) {
            (Formula::And { args }, true) | (Formula::Or { args }, false) => {
                flatten(args, conjunction, out)
            }
            _ => out.push(a),
        }
    }
}

impl Formula {
    /// The robustness trace, `[T]` (`robustness_trace`).
    pub fn trace<R: Real>(&self, signal: &Signal<R>, eval: Eval) -> Vec<R> {
        let n = signal.rows();
        match self {
            Formula::Predicate { column, cmp, value } => {
                let Column::Index(c) = column else {
                    panic!("evaluate a resolved formula (Formula::resolved)");
                };
                (0..n)
                    .map(|t| compare(signal.get(t, *c), *cmp, *value))
                    .collect()
            }
            Formula::Not { arg } => arg.trace(signal, eval).into_iter().map(|x| -x).collect(),
            Formula::And { args } | Formula::Or { args } => {
                let conjunction = matches!(self, Formula::And { .. });
                let mut parts = Vec::new();
                flatten(args, conjunction, &mut parts);
                let traces: Vec<Vec<R>> = parts.iter().map(|p| p.trace(signal, eval)).collect();
                (0..n)
                    .map(|t| {
                        let column: Vec<R> = traces.iter().map(|tr| tr[t]).collect();
                        reduce(&column, conjunction, eval)
                    })
                    .collect()
            }
            Formula::Implies { lhs, rhs } => {
                let a = lhs.trace(signal, eval);
                let b = rhs.trace(signal, eval);
                (0..n).map(|t| maxish(&[-a[t], b[t]], eval)).collect()
            }
            Formula::Always { arg, interval } => {
                temporal_trace(&arg.trace(signal, eval), *interval, true, eval)
            }
            Formula::Eventually { arg, interval } => {
                temporal_trace(&arg.trace(signal, eval), *interval, false, eval)
            }
        }
    }

    /// The robustness: the trace at `t = 0`, reached without materialising
    /// traces it does not need (`scalar_robustness`).
    pub fn robustness<R: Real>(&self, signal: &Signal<R>, eval: Eval) -> R {
        match self {
            Formula::And { args } | Formula::Or { args } => {
                let conjunction = matches!(self, Formula::And { .. });
                let mut parts = Vec::new();
                flatten(args, conjunction, &mut parts);
                let values: Vec<R> = parts.iter().map(|p| p.robustness(signal, eval)).collect();
                reduce(&values, conjunction, eval)
            }
            Formula::Not { arg } => -arg.robustness(signal, eval),
            Formula::Implies { lhs, rhs } => {
                let a = lhs.robustness(signal, eval);
                let b = rhs.robustness(signal, eval);
                maxish(&[-a, b], eval)
            }
            Formula::Always { arg, interval } | Formula::Eventually { arg, interval } => {
                let minimum = matches!(self, Formula::Always { .. });
                let values = arg.trace(signal, eval);
                let n = values.len();
                let Interval(lower, upper) = interval.unwrap_or(Interval(0, None));
                if lower < n && is_suffix(upper, n) {
                    // `_suffix_scalar`: one reduction over the window.
                    return reduce(&values[lower..], minimum, eval);
                }
                temporal_trace(&values, *interval, minimum, eval)[0]
            }
            Formula::Predicate { .. } => self.trace(signal, eval)[0],
        }
    }
}

#[inline]
fn compare<R: Real>(x: R, cmp: Cmp, value: f64) -> R {
    match cmp {
        Cmp::Gt | Cmp::Ge => x - value,
        Cmp::Lt | Cmp::Le => -(x - value),
        Cmp::Eq => -(x - value).abs(),
    }
}

/// Raise unless a bounded interval lies inside a `horizon`-step signal
/// (`assert_interval_fits`): out of range, upstream quietly pads the trace
/// with `-1e9` and the specification reads as catastrophically violated.
pub fn assert_interval_fits(
    interval: Option<Interval>,
    horizon: usize,
    what: &str,
) -> Result<(), Error> {
    let Some(Interval(lower, upper)) = interval else {
        return Ok(());
    };
    let Some(upper) = upper else {
        return Ok(());
    };
    if upper + 1 > horizon {
        return Err(Error::new(format!(
            "{what}: interval upper bound {upper} does not fit in a {horizon}-step horizon \
             (max {}); the robustness trace would be padded with -1e9",
            horizon as i64 - 1
        )));
    }
    if lower > upper {
        return Err(Error::new(format!(
            "{what}: interval [{lower}, {upper}] is empty"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(values: &[f64]) -> Signal<f64> {
        Signal::new(1, values.to_vec())
    }

    #[test]
    fn json_round_trips() {
        let f = implies(
            always(
                and(vec![gt(0, 1.0), lt(1, 2.0)]),
                Some(Interval(0, Some(3))),
            ),
            eventually(gt(2, 0.0), None),
        );
        let text = serde_json::to_string(&f).unwrap();
        let back: Formula = serde_json::from_str(&text).unwrap();
        assert_eq!(f, back);
        let named: Formula = serde_json::from_str(
            r#"{"op":"always","arg":{"op":"predicate","column":"speed","cmp":">","value":-0.05},"interval":[0,null]}"#,
        )
        .unwrap();
        let resolved = named.resolved(&["speed"]).unwrap();
        assert_eq!(resolved, always(gt(0, -0.05), Some(Interval(0, None))));
    }

    #[test]
    fn an_empty_interval_is_refused_when_resolved() {
        for f in [
            always(gt(0, 0.0), Some(Interval(3, Some(1)))),
            not(eventually(gt(0, 0.0), Some(Interval(3, Some(1))))),
        ] {
            let error = f.resolved(&["x"]).unwrap_err();
            assert!(
                error.to_string().contains("interval [3, 1] is empty"),
                "{error}"
            );
        }
        for interval in [
            Interval(2, Some(2)),
            Interval(0, Some(2)),
            Interval(4, None),
        ] {
            assert!(always(gt(0, 0.0), Some(interval)).resolved(&["x"]).is_ok());
        }
    }

    #[test]
    fn suffix_trace_falls_back_to_exact_where_weights_underflow() {
        // A spread of 1000 at a temperature of 8: the tail's weights are 0.
        let s = signal(&[1000.0, 0.0, 1.0, 2.0]);
        let tr = eventually(gt(0, 0.0), None).trace(&s, Eval::Softmax(8.0));
        assert!(tr.iter().all(|x| x.is_finite()));
        assert_eq!(tr[1], 2.0);
    }
}
