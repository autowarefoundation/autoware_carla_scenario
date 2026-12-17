//! The turn indicators, decided by STL like everything else (`signalling.py`).
//!
//! When to signal is written in [`crate::rules::build_signalling_rules`]; this
//! module builds the signal those formulas read -- the route ahead, sampled
//! every `sample_m` metres from the ego -- and picks the indicator that
//! satisfies them best. Each of `Disable`, `EnableLeft` and `EnableRight` is
//! evaluated, and the one with the greatest robustness is shown; a tie keeps
//! what is lit. The answer sent is a change, not a state: `NoCommand` when
//! the choice is what is already lit.

use serde::{Deserialize, Serialize};

use crate::ruleset::RuleSet;
use crate::signals::Signal;
use crate::Error;

/// The constants the signalling rules are written with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Signalling {
    /// How far along the route, from the ego, a turn is looked for, m: the
    /// 30 m the law asks for, plus about half a junction turn's arc.
    #[serde(with = "crate::jsonf::num")]
    pub lookahead_m: f64,
    /// Spacing of the route-ahead signal, m.
    #[serde(with = "crate::jsonf::num")]
    pub sample_m: f64,
    /// A swing ahead of at least this much is a turn to signal, degrees.
    #[serde(with = "crate::jsonf::num")]
    pub on_deg: f64,
    /// A lit indicator stays lit while at least this much swing is left
    /// ahead, degrees; below it the turn is done.
    #[serde(with = "crate::jsonf::num")]
    pub off_deg: f64,
    /// Magnitude of the indicator columns, degrees: large enough that a gate
    /// decides an implication outright rather than trading against a swing.
    #[serde(with = "crate::jsonf::num")]
    pub gate_deg: f64,
}

impl Default for Signalling {
    fn default() -> Self {
        Signalling {
            lookahead_m: 45.0,
            sample_m: 1.0,
            on_deg: 40.0,
            off_deg: 12.0,
            gate_deg: 90.0,
        }
    }
}

impl Signalling {
    /// Samples in the route-ahead signal: the ego's point and the lookahead.
    pub fn n_samples(&self) -> usize {
        crate::config::round_half_even(self.lookahead_m / self.sample_m) as usize + 1
    }

    /// Index of the last sample.
    pub fn last(&self) -> usize {
        self.n_samples() - 1
    }

    pub fn validate(&self) -> Result<(), Error> {
        for (name, value) in [
            ("lookahead_m", self.lookahead_m),
            ("sample_m", self.sample_m),
            ("gate_deg", self.gate_deg),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::new(format!(
                    "{name} must be positive, got {}",
                    crate::config::py_float(value)
                )));
            }
        }
        if !(0.0 < self.off_deg && self.off_deg < self.on_deg && self.on_deg < 180.0) {
            return Err(Error::new(format!(
                "need 0 < off_deg < on_deg < 180, got off_deg={}, on_deg={}",
                self.off_deg, self.on_deg
            )));
        }
        Ok(())
    }
}

/// Column index of each quantity in the signalling signal (`SCol`).
pub mod scol {
    pub const LEFT_SWING: usize = 0;
    pub const RIGHT_SWING: usize = 1;
    pub const INDICATE_LEFT: usize = 2;
    pub const INDICATE_RIGHT: usize = 3;
    pub const LIT_LEFT: usize = 4;
    pub const LIT_RIGHT: usize = 5;
    pub const N_COLUMNS: usize = 6;
}

/// The signalling signal's column names.
pub const SIGNALLING_COLUMNS: [&str; scol::N_COLUMNS] = [
    "left_swing",
    "right_swing",
    "indicate_left",
    "indicate_right",
    "lit_left",
    "lit_right",
];

/// What a policy asks of the turn indicators (`TurnIndicator`), with the
/// wire's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TurnIndicator {
    /// Say nothing: the runtime leaves the indicators as they are.
    NoCommand = 0,
    #[default]
    Disable = 1,
    EnableLeft = 2,
    EnableRight = 3,
}

impl TurnIndicator {
    /// The name `stl_signal_<name>` reports it under.
    pub fn lower_name(self) -> &'static str {
        match self {
            TurnIndicator::NoCommand => "no_command",
            TurnIndicator::Disable => "disable",
            TurnIndicator::EnableLeft => "enable_left",
            TurnIndicator::EnableRight => "enable_right",
        }
    }
}

/// What the policy may show, in the order a tie is broken after "keep what
/// is lit".
pub const CANDIDATES: [TurnIndicator; 3] = [
    TurnIndicator::Disable,
    TurnIndicator::EnableLeft,
    TurnIndicator::EnableRight,
];

/// The route's heading at each sample ahead, less the ego's, degrees
/// (`swing_ahead_deg`): positive to the left, from the route point nearest
/// the ego; past the route's end the last heading is held.
pub fn swing_ahead_deg(route_xy: &[[f64; 2]], signalling: &Signalling) -> Vec<f64> {
    let n_samples = signalling.n_samples();
    let mut out = vec![0.0; n_samples];
    if route_xy.len() < 2 {
        return out;
    }
    let mut nearest = 0;
    let mut best = f64::INFINITY;
    for (i, p) in route_xy.iter().enumerate() {
        let d = p[0] * p[0] + p[1] * p[1];
        if d < best {
            best = d;
            nearest = i;
        }
    }
    let mut segments = Vec::new();
    let mut lengths = Vec::new();
    for w in route_xy[nearest..].windows(2) {
        let s = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
        let l = s[0].hypot(s[1]);
        if l > 1e-6 {
            segments.push(s);
            lengths.push(l);
        }
    }
    if segments.is_empty() {
        return out;
    }
    let mut heading: Vec<f64> = segments.iter().map(|s| s[1].atan2(s[0])).collect();
    crate::frenet::unwrap(&mut heading);
    let first = segments[0][1].atan2(segments[0][0]);
    let h0 = heading[0];
    for h in heading.iter_mut() {
        *h = *h - h0 + first;
    }
    // numpy's `cumsum(length) - length`, which rounds a little differently
    // from a running sum of the starts.
    let mut starts = Vec::with_capacity(lengths.len());
    let mut cumulative = 0.0;
    for l in &lengths {
        cumulative += l;
        starts.push(cumulative - l);
    }
    for (k, value) in out.iter_mut().enumerate() {
        let station = k as f64 * signalling.sample_m;
        // searchsorted(starts, station, side="right") - 1, clipped.
        let count = starts.partition_point(|s| *s <= station);
        let index = (count as i64 - 1).clamp(0, heading.len() as i64 - 1) as usize;
        *value = heading[index].to_degrees();
    }
    out
}

/// The `[n_samples, 6]` signal for one candidate (`signalling_signal`).
pub fn signalling_signal(
    swing_deg: &[f64],
    candidate: TurnIndicator,
    lit: TurnIndicator,
    signalling: &Signalling,
) -> Signal<f64> {
    let gate = signalling.gate_deg;
    let flag = |on: bool| if on { gate } else { -gate };
    let mut signal = Signal::<f64>::filled(swing_deg.len(), scol::N_COLUMNS, 0.0);
    for (t, swing) in swing_deg.iter().enumerate() {
        signal.set(t, scol::LEFT_SWING, *swing);
        signal.set(t, scol::RIGHT_SWING, -*swing);
        signal.set(
            t,
            scol::INDICATE_LEFT,
            flag(candidate == TurnIndicator::EnableLeft),
        );
        signal.set(
            t,
            scol::INDICATE_RIGHT,
            flag(candidate == TurnIndicator::EnableRight),
        );
        signal.set(t, scol::LIT_LEFT, flag(lit == TurnIndicator::EnableLeft));
        signal.set(t, scol::LIT_RIGHT, flag(lit == TurnIndicator::EnableRight));
    }
    signal
}

/// The candidate the signalling rules are most robustly satisfied by, and
/// every candidate's robustness, in [`CANDIDATES`] order
/// (`choose_indicator`).
pub fn choose_indicator(
    rules: &RuleSet,
    route_xy: &[[f64; 2]],
    lit: TurnIndicator,
    signalling: &Signalling,
) -> (TurnIndicator, Vec<(TurnIndicator, f64)>) {
    let swing = swing_ahead_deg(route_xy, signalling);
    let scores: Vec<(TurnIndicator, f64)> = CANDIDATES
        .iter()
        .map(|&c| {
            let signal = signalling_signal(&swing, c, lit, signalling);
            (c, rules.spec_robustness(&signal))
        })
        .collect();
    let best = scores.iter().fold(f64::NEG_INFINITY, |m, (_, s)| m.max(*s));
    if let Some((_, s)) = scores.iter().find(|(c, _)| *c == lit) {
        if *s >= best {
            return (lit, scores);
        }
    }
    let choice = scores
        .iter()
        .find(|(_, s)| *s >= best)
        .map(|(c, _)| *c)
        .expect("one candidate is the best");
    (choice, scores)
}

/// What to send for `wanted` when `lit` is showing: the change, or
/// `NoCommand` when there is none.
pub fn indicator_command(wanted: TurnIndicator, lit: TurnIndicator) -> TurnIndicator {
    if wanted == lit {
        TurnIndicator::NoCommand
    } else {
        wanted
    }
}
