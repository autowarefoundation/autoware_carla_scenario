//! `tests/test_stlcgpp_contract.py`, ported: the STLCG++ semantics the
//! specification is built on, pinned against the Rust evaluator. (The tests
//! about upstream's packaging, `vmap`, operation counts and the logsumexp
//! method have no counterpart; see the README.)

use stl_driver_core::real::{Dual, Real};
use stl_driver_core::signals::Signal;
use stl_driver_core::stl::{
    always, and, assert_interval_fits, conjoin, eventually, gt, implies, lt, Eval, Formula,
    Interval,
};

const T: usize = 12;

fn signal_from(columns: &[Vec<f64>]) -> Signal<f64> {
    let n = columns[0].len();
    let data = (0..n)
        .flat_map(|t| columns.iter().map(move |c| c[t]))
        .collect();
    Signal::new(columns.len(), data)
}

fn approx(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 1e-6 * expected.abs().max(1.0),
        "{got} vs {expected}"
    );
}

const VALUES: [f64; T] = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0, 5.0, 8.0];

#[test]
fn always_is_the_minimum_over_the_signal() {
    approx(
        always(gt(0, 0.0), None).robustness(&signal_from(&[VALUES.to_vec()]), Eval::Exact),
        1.0,
    );
}

#[test]
fn eventually_is_the_maximum_over_the_signal() {
    let values: Vec<f64> = VALUES.iter().map(|v| -v).collect();
    approx(
        eventually(gt(0, 0.0), None).robustness(&signal_from(&[values]), Eval::Exact),
        -1.0,
    );
}

#[test]
fn robustness_is_the_first_element_of_the_trace() {
    let s = signal_from(&[(0..T).map(|i| i as f64).collect()]);
    let phi = always(gt(0, 0.0), None);
    approx(
        phi.robustness(&s, Eval::Exact),
        phi.trace(&s, Eval::Exact)[0],
    );
}

#[test]
fn intervals_are_timestep_indices_not_seconds() {
    let phi = always(gt(0, 0.0), Some(Interval(6, Some(11))));
    let mut outside = vec![5.0; T];
    outside[3] = -1.0;
    let mut inside = vec![5.0; T];
    inside[8] = -1.0;
    approx(phi.robustness(&signal_from(&[outside]), Eval::Exact), 5.0);
    approx(phi.robustness(&signal_from(&[inside]), Eval::Exact), -1.0);
}

fn gated() -> Formula {
    always(implies(gt(0, 0.0), gt(1, 0.0)), None)
}

#[test]
fn implication_is_max_of_negated_antecedent_and_consequent() {
    approx(
        gated().robustness(&signal_from(&[vec![-20.0; T], vec![-50.0; T]]), Eval::Exact),
        20.0,
    );
    let mut values = vec![4.0; T];
    values[5] = -2.0;
    approx(
        gated().robustness(&signal_from(&[vec![20.0; T], values]), Eval::Exact),
        -2.0,
    );
}

/// `sum |d robustness / d consequent|` under smoothing.
fn consequent_pull(gate: f64, consequent: &[f64]) -> f64 {
    let data: Vec<Dual<T>> = (0..T)
        .flat_map(|t| [Dual::cst(gate), Dual::var(consequent[t], t)])
        .collect();
    let s = Signal::new(2, data);
    gated()
        .robustness(&s, Eval::Softmax(2.0))
        .d
        .iter()
        .map(|g| g.abs())
        .sum()
}

#[test]
fn an_active_implication_clips_violations_deeper_than_the_gate() {
    let overshoot = vec![-5.0; T];
    approx(
        gated().robustness(
            &signal_from(&[vec![20.0; T], overshoot.clone()]),
            Eval::Exact,
        ),
        -5.0,
    );
    approx(
        gated().robustness(
            &signal_from(&[vec![1.0; T], overshoot.clone()]),
            Eval::Exact,
        ),
        -1.0,
    );
    let live = consequent_pull(20.0, &overshoot);
    let clipped = consequent_pull(1.0, &overshoot);
    assert!(live > 0.5);
    assert!(live / clipped > 100.0, "{clipped} vs {live}"); // two orders of magnitude
    approx(
        gated().robustness(&signal_from(&[vec![20.0; T], vec![-50.0; T]]), Eval::Exact),
        -20.0,
    );
}

#[test]
fn an_interval_past_the_horizon_poisons_the_trace() {
    let phi = always(gt(0, 0.0), Some(Interval(0, Some(T + 5))));
    assert!(phi.robustness(&signal_from(&[vec![5.0; T]]), Eval::Exact) < -1e8);
    assert!(assert_interval_fits(Some(Interval(0, Some(T + 5))), T, "test rule").is_err());
    assert_interval_fits(Some(Interval(0, Some(T - 1))), T, "test rule").unwrap();
    assert_interval_fits(None, T, "test rule").unwrap();
    assert_interval_fits(Some(Interval(2, None)), T, "test rule").unwrap();
}

#[test]
fn conjunction_is_the_minimum_over_rules() {
    let s = signal_from(&[vec![2.0; T], vec![-1.0; T], vec![7.0; T]]);
    let parts: Vec<Formula> = (0..3).map(|i| always(gt(i, 0.0), None)).collect();
    let lowest = parts
        .iter()
        .map(|p| p.robustness(&s, Eval::Exact))
        .fold(f64::INFINITY, f64::min);
    approx(conjoin(parts).unwrap().robustness(&s, Eval::Exact), lowest);
}

#[test]
fn softmax_robustness_stays_within_the_signal_range() {
    let s = signal_from(&[VALUES.to_vec()]);
    let phi = always(gt(0, 0.0), None);
    let soft = phi.robustness(&s, Eval::Softmax(2.0));
    assert!((1.0..=9.0).contains(&soft));
    let sharper = phi.robustness(&s, Eval::Softmax(50.0));
    assert!((sharper - 1.0).abs() < (soft - 1.0).abs());
}

#[test]
fn gradients_flow_through_robustness() {
    let data: Vec<Dual<T>> = (0..T).map(|t| Dual::var(VALUES[t], t)).collect();
    let rho = always(gt(0, 0.0), None).robustness(&Signal::new(1, data), Eval::Softmax(2.0));
    assert_eq!(rho.d.iter().filter(|g| **g != 0.0).count(), T);
}

#[test]
fn and_of_comparisons_on_one_column_is_the_pointwise_minimum() {
    let s = signal_from(&[vec![
        0.5, -0.5, 0.9, -0.9, 0.1, 0.0, 0.3, -0.2, 0.7, -0.7, 0.4, -0.4,
    ]]);
    let phi = always(and(vec![lt(0, 1.0), gt(0, -1.0)]), None);
    approx(phi.robustness(&s, Eval::Exact), 0.1);
}

#[test]
fn a_wide_signal_does_not_produce_nan_under_smoothing() {
    let n = 20;
    let data: Vec<Dual<1>> = (0..n)
        .map(|t| Dual::var(if t == 0 { 60.0 } else { -60.0 }, 0))
        .collect();
    let s = Signal::new(1, data);
    let phi = always(gt(0, 0.0), None);
    assert!(phi
        .trace(&s, Eval::Softmax(8.0))
        .iter()
        .all(|x| x.v.is_finite()));
    let rho = phi.robustness(&s, Eval::Softmax(8.0));
    assert!(rho.v.is_finite() && rho.d[0].is_finite());
}

#[test]
fn reducing_straight_to_the_value_matches_the_trace() {
    // `robustness` takes fast paths that skip the trace; they must agree
    // with it, bounded or not, exact or smoothed, from any lower bound.
    let n = 20;
    let mut state = 1u64;
    for lower in [0, 1, 5, 12] {
        for bounded in [false, true] {
            let values: Vec<f64> = (0..n)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 6.0
                })
                .collect();
            let s = signal_from(&[values]);
            let interval = Interval(lower, if bounded { Some(n - 1) } else { None });
            for eval in [Eval::Exact, Eval::Softmax(2.0)] {
                for phi in [
                    always(gt(0, 0.0), Some(interval)),
                    eventually(gt(0, 0.0), Some(interval)),
                ] {
                    let fast = phi.robustness(&s, eval);
                    let slow = phi.trace(&s, eval)[0];
                    assert!(
                        (fast - slow).abs() <= 1e-9,
                        "{phi:?} {eval:?}: {fast} vs {slow}"
                    );
                }
            }
        }
    }
}
