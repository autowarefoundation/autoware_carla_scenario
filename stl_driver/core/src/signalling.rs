//! The turn indicators, decided by STL like everything else (`signalling.py`).
//!
//! When to signal is written in [`crate::rules::build_signalling_rules`]; this
//! module builds the signal those formulas read -- the route ahead, sampled
//! every `sample_m` metres from the ego, with how far ahead a turn starts and
//! how far across the ego has to move -- and picks the indicator that
//! satisfies them best. Each of `Disable`, `EnableLeft` and `EnableRight` is
//! evaluated, and the one with the greatest robustness is shown; a tie keeps
//! what is lit. The answer sent is a change, not a state: `NoCommand` when
//! the choice is what is already lit.

use serde::{Deserialize, Serialize};

use crate::ruleset::RuleSet;
use crate::signals::Signal;
use crate::turning::JunctionTurn;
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
    /// How far before the start of a turn its indicator is lit, m: the usual
    /// traffic-law 30 m.
    #[serde(with = "crate::jsonf::num")]
    pub turn_lead_m: f64,
    /// A turn starts where the route has swung this much towards it from its
    /// heading at the ego, degrees: at a junction, about its entry.
    #[serde(with = "crate::jsonf::num")]
    pub turn_start_deg: f64,
    /// How long the indicator of a lane change is lit before the ego starts
    /// to move across, s: the usual traffic-law 3 s.
    #[serde(with = "crate::jsonf::num")]
    pub lane_change_lead_s: f64,
    /// A move across of at least this much, to where the ego is asked to
    /// drive, is a lane change to signal, m.
    #[serde(with = "crate::jsonf::num")]
    pub lane_change_min_m: f64,
    /// A lane change is done once the ego is within this of where it is
    /// asked to drive, m; its indicator stays lit until then.
    #[serde(with = "crate::jsonf::num")]
    pub lane_change_settled_m: f64,
}

impl Default for Signalling {
    fn default() -> Self {
        Signalling {
            lookahead_m: 45.0,
            sample_m: 1.0,
            on_deg: 40.0,
            off_deg: 12.0,
            gate_deg: 90.0,
            turn_lead_m: 30.0,
            turn_start_deg: 3.0,
            lane_change_lead_s: 3.0,
            lane_change_min_m: 1.5,
            lane_change_settled_m: 0.5,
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

    /// Samples of route a turn is looked for over: its start up to
    /// `turn_lead_m` ahead, and its swing up to `lookahead_m` past that.
    pub fn n_turn_samples(&self) -> usize {
        crate::config::round_half_even((self.turn_lead_m + self.lookahead_m) / self.sample_m)
            as usize
            + 1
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
        for (name, value) in [
            ("turn_lead_m", self.turn_lead_m),
            ("lane_change_lead_s", self.lane_change_lead_s),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(Error::new(format!(
                    "{name} must not be negative, got {}",
                    crate::config::py_float(value)
                )));
            }
        }
        if !(0.0 < self.turn_start_deg && self.turn_start_deg < self.on_deg) {
            return Err(Error::new(format!(
                "need 0 < turn_start_deg < on_deg, got turn_start_deg={}, on_deg={}",
                self.turn_start_deg, self.on_deg
            )));
        }
        if !(0.0 < self.lane_change_settled_m
            && self.lane_change_settled_m < self.lane_change_min_m
            && self.lane_change_min_m.is_finite())
        {
            return Err(Error::new(format!(
                "need 0 < lane_change_settled_m < lane_change_min_m, got \
                 lane_change_settled_m={}, lane_change_min_m={}",
                self.lane_change_settled_m, self.lane_change_min_m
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
    pub const LEFT_TURN_LEAD: usize = 6;
    pub const RIGHT_TURN_LEAD: usize = 7;
    pub const LEFT_LANE_CHANGE: usize = 8;
    pub const RIGHT_LANE_CHANGE: usize = 9;
    pub const LEFT_ACROSS: usize = 10;
    pub const RIGHT_ACROSS: usize = 11;
    pub const N_COLUMNS: usize = 12;
}

/// The signalling signal's column names.
pub const SIGNALLING_COLUMNS: [&str; scol::N_COLUMNS] = [
    "left_swing",
    "right_swing",
    "indicate_left",
    "indicate_right",
    "lit_left",
    "lit_right",
    "left_turn_lead",
    "right_turn_lead",
    "left_lane_change",
    "right_lane_change",
    "left_across",
    "right_across",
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
    swing_over(route_xy, signalling.n_samples(), signalling.sample_m)
}

/// [`swing_ahead_deg`] over `n_samples` samples `sample_m` apart.
fn swing_over(route_xy: &[[f64; 2]], n_samples: usize, sample_m: f64) -> Vec<f64> {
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
        let station = k as f64 * sample_m;
        // searchsorted(starts, station, side="right") - 1, clipped.
        let count = starts.partition_point(|s| *s <= station);
        let index = (count as i64 - 1).clamp(0, heading.len() as i64 - 1) as usize;
        *value = heading[index].to_degrees();
    }
    out
}

/// How far ahead the first turn to the left (`side` +1) or to the right
/// (`side` -1) starts, m (`turn_start_ahead_m`); `None` when there is none
/// within `turn_lead_m`.
///
/// A turn is a swing of `on_deg` or more from the ego's heading, reached
/// within `lookahead_m` of where it starts. It starts at the entry of the
/// junction it is made in, `junction_entry_m` ahead along the route, when one
/// is known and the swing comes after it; otherwise at the last sample before
/// the swing where the route was still within `turn_start_deg` of its heading
/// at the ego, where the turning lane begins to bend.
pub fn turn_start_ahead_m(
    route_xy: &[[f64; 2]],
    side: f64,
    junction_entry_m: Option<f64>,
    signalling: &Signalling,
) -> Option<f64> {
    let swing = swing_over(route_xy, signalling.n_turn_samples(), signalling.sample_m);
    turn_start_in(&swing, side, junction_entry_m, 0.0, signalling)
}

fn turn_start_in(
    swing_deg: &[f64],
    side: f64,
    junction_entry_m: Option<f64>,
    front_m: f64,
    signalling: &Signalling,
) -> Option<f64> {
    let toward: Vec<f64> = swing_deg.iter().map(|s| side * s).collect();
    let first = *toward.first()?;
    let turned = toward.iter().position(|s| *s >= signalling.on_deg)?;
    let mut start = toward[..turned]
        .iter()
        .rposition(|s| *s <= first + signalling.turn_start_deg)
        .unwrap_or(0);
    let within = crate::config::round_half_even(signalling.lookahead_m / signalling.sample_m);
    if let Some(entry_m) = junction_entry_m.filter(|m| m.is_finite() && *m >= 0.0) {
        let entry = crate::config::round_half_even(entry_m / signalling.sample_m) as usize;
        if entry < start && (turned - entry) as f64 <= within {
            start = entry;
        }
    }
    let start_m = start as f64 * signalling.sample_m;
    let span_m = (turned - start) as f64 * signalling.sample_m;
    (start_m - front_m <= signalling.turn_lead_m && span_m <= signalling.lookahead_m)
        .then_some(start_m)
}

/// How far the route swings between `from_m` and `to_m` along it from the
/// ego, degrees, positive to the left: the heading at `to_m` less that at
/// `from_m`, read off the route as [`swing_over`] reads it.
pub(crate) fn swing_between(route_xy: &[[f64; 2]], from_m: f64, to_m: f64, sample_m: f64) -> f64 {
    let from = crate::config::round_half_even(from_m.max(0.0) / sample_m) as usize;
    let to = crate::config::round_half_even(to_m.max(0.0) / sample_m) as usize;
    if to <= from {
        return 0.0;
    }
    let heading = swing_over(route_xy, to + 1, sample_m);
    heading[to] - heading[from]
}

/// Where a turn made in the junction ahead starts, for `side` (+1 left, -1
/// right): its entry, `junction.0` ahead (0 inside it), when the route swings
/// `on_deg` or more that way between there and its exit `junction.1`, or the
/// map tags the route's way through it a turn that way (`turn`), and the
/// entry is within `turn_lead_m`; `None` otherwise.
///
/// [`turn_start_in`] only sees a swing within `lookahead_m` of the ego: across
/// a junction longer than that (one running straight for most of its length
/// before it bends) the turn is not seen until the ego is well inside, too
/// late to signal from `turn_lead_m` before the junction. The junction's
/// span says where the turn is made whatever its length.
fn junction_turn_start(
    route_xy: &[[f64; 2]],
    side: f64,
    junction: Option<(f64, f64)>,
    turn: Option<JunctionTurn>,
    front_m: f64,
    signalling: &Signalling,
) -> Option<f64> {
    let (entry_m, exit_m) = junction.filter(|(entry, exit)| {
        entry.is_finite() && exit.is_finite() && *entry >= 0.0 && exit > entry
    })?;
    if entry_m - front_m > signalling.turn_lead_m {
        return None;
    }
    if turn.and_then(JunctionTurn::side) == Some(side) {
        return Some(entry_m);
    }
    let swing = swing_between(route_xy, entry_m, exit_m, signalling.sample_m);
    (side * swing >= signalling.on_deg).then_some(entry_m)
}

/// What the signalling rules read besides the swing and the candidates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Situation {
    /// How far ahead the next left and right turn start, m, when one does
    /// within `turn_lead_m` ([`turn_start_ahead_m`]).
    pub turn_start_m: [Option<f64>; 2],
    /// How far the ego's front is ahead of the point the distances are
    /// measured from, m: `turn_lead_m` is reached when the front is that far
    /// from the turn's start ([`Situation::lead_m`]).
    pub front_m: f64,
    /// How far the ego has to move across to where it is asked to drive, m,
    /// positive to the left: from its place on the route to the route, or to
    /// the offset off it the runtime asks for.
    pub lane_change_m: f64,
}

impl Situation {
    /// The situation on `route_xy`, with `lane_change_m` to move across and
    /// the next junction's entry `junction_entry_m` ahead, when known.
    pub fn read(
        route_xy: &[[f64; 2]],
        lane_change_m: f64,
        junction_entry_m: Option<f64>,
        signalling: &Signalling,
    ) -> Situation {
        Situation::read_in(route_xy, lane_change_m, junction_entry_m, None, signalling)
    }

    /// [`Situation::read`] with the junction ahead's span `(entry, exit)`,
    /// m ahead, when the map says where it starts and ends: a turn made in it
    /// starts at its entry however long it is ([`junction_turn_start`]).
    pub fn read_in(
        route_xy: &[[f64; 2]],
        lane_change_m: f64,
        junction_entry_m: Option<f64>,
        junction: Option<(f64, f64)>,
        signalling: &Signalling,
    ) -> Situation {
        Situation::read_tagged(
            route_xy,
            lane_change_m,
            junction_entry_m,
            junction,
            None,
            signalling,
        )
    }

    /// How far the front of the ego is from a turn starting `start_m` ahead
    /// of the point the distances are measured from.
    pub fn lead_m(&self, start_m: f64) -> f64 {
        start_m - self.front_m
    }

    /// [`Situation::read_in`] with the turn the map tags the route's way
    /// through that junction (`turn`, [`JunctionTurn`]), when it says one: a
    /// left or right turn starts at its entry however little the route
    /// swings there.
    pub fn read_tagged(
        route_xy: &[[f64; 2]],
        lane_change_m: f64,
        junction_entry_m: Option<f64>,
        junction: Option<(f64, f64)>,
        turn: Option<JunctionTurn>,
        signalling: &Signalling,
    ) -> Situation {
        Situation::read_from(
            route_xy,
            lane_change_m,
            junction_entry_m,
            junction,
            turn,
            0.0,
            signalling,
        )
    }

    /// [`Situation::read_tagged`] with the distances measured from a point
    /// `front_m` behind the ego's front (the policy's rig origin, at the rear
    /// axle): `turn_lead_m` is counted from the front, which reaches that far
    /// before the turn first (Road Traffic Act Enforcement Order, art. 21:
    /// from when the vehicle reaches the point 30 m before it).
    pub fn read_from(
        route_xy: &[[f64; 2]],
        lane_change_m: f64,
        junction_entry_m: Option<f64>,
        junction: Option<(f64, f64)>,
        turn: Option<JunctionTurn>,
        front_m: f64,
        signalling: &Signalling,
    ) -> Situation {
        let front_m = if front_m.is_finite() {
            front_m.max(0.0)
        } else {
            0.0
        };
        let samples = crate::config::round_half_even(
            (signalling.turn_lead_m + front_m + signalling.lookahead_m) / signalling.sample_m,
        ) as usize
            + 1;
        let swing = swing_over(route_xy, samples, signalling.sample_m);
        let start = |side: f64| {
            turn_start_in(&swing, side, junction_entry_m, front_m, signalling).or_else(|| {
                junction_turn_start(route_xy, side, junction, turn, front_m, signalling)
            })
        };
        Situation {
            turn_start_m: [start(1.0), start(-1.0)],
            front_m,
            lane_change_m: if lane_change_m.is_finite() {
                lane_change_m
            } else {
                0.0
            },
        }
    }
}

/// The `[n_samples, 12]` signal for one candidate (`signalling_signal`).
///
/// The turn-lead columns are `turn_lead_m` less the distance to the turn's
/// start, `-gate_deg` with no turn starting within it; the lane-change columns
/// `+gate_deg` while the ego has to move `lane_change_min_m` or more towards
/// that side, `-gate_deg` otherwise; the across columns `+gate_deg` while it
/// is still more than `lane_change_settled_m` from where it is asked to drive,
/// on that side. They are the same at every sample: the rules read them at
/// the ego.
pub fn signalling_signal(
    swing_deg: &[f64],
    candidate: TurnIndicator,
    lit: TurnIndicator,
    situation: &Situation,
    signalling: &Signalling,
) -> Signal<f64> {
    let gate = signalling.gate_deg;
    let flag = |on: bool| if on { gate } else { -gate };
    let lead =
        |start: Option<f64>| start.map_or(-gate, |m| signalling.turn_lead_m - situation.lead_m(m));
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
        signal.set(t, scol::LEFT_TURN_LEAD, lead(situation.turn_start_m[0]));
        signal.set(t, scol::RIGHT_TURN_LEAD, lead(situation.turn_start_m[1]));
        signal.set(
            t,
            scol::LEFT_LANE_CHANGE,
            flag(situation.lane_change_m >= signalling.lane_change_min_m),
        );
        signal.set(
            t,
            scol::RIGHT_LANE_CHANGE,
            flag(-situation.lane_change_m >= signalling.lane_change_min_m),
        );
        signal.set(
            t,
            scol::LEFT_ACROSS,
            flag(situation.lane_change_m > signalling.lane_change_settled_m),
        );
        signal.set(
            t,
            scol::RIGHT_ACROSS,
            flag(-situation.lane_change_m > signalling.lane_change_settled_m),
        );
    }
    signal
}

/// The candidate the signalling rules are most robustly satisfied by, and
/// every candidate's robustness, in [`CANDIDATES`] order
/// (`choose_indicator`). `lane_change_m` is how far the ego has to move
/// across, positive to the left ([`Situation::lane_change_m`]);
/// `junction_entry_m` how far ahead along the route the next junction starts,
/// when known.
pub fn choose_indicator(
    rules: &RuleSet,
    route_xy: &[[f64; 2]],
    lit: TurnIndicator,
    lane_change_m: f64,
    junction_entry_m: Option<f64>,
    signalling: &Signalling,
) -> (TurnIndicator, Vec<(TurnIndicator, f64)>) {
    let situation = Situation::read(route_xy, lane_change_m, junction_entry_m, signalling);
    choose_indicator_in(rules, route_xy, lit, &situation, signalling)
}

/// [`choose_indicator`] in a `situation` read already.
pub fn choose_indicator_in(
    rules: &RuleSet,
    route_xy: &[[f64; 2]],
    lit: TurnIndicator,
    situation: &Situation,
    signalling: &Signalling,
) -> (TurnIndicator, Vec<(TurnIndicator, f64)>) {
    let swing = swing_ahead_deg(route_xy, signalling);
    let scores: Vec<(TurnIndicator, f64)> = CANDIDATES
        .iter()
        .map(|&c| {
            let signal = signalling_signal(&swing, c, lit, situation, signalling);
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
