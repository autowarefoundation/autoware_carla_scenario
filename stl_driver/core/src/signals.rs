//! The signal the specification reads: one `[T, D]` array, one column each
//! (`signals.py`).
//!
//! Every column is a *slack* -- a difference that should stay positive --
//! so every formula compares against the constant `0` and the formula tree is
//! built once rather than at 10 Hz. Read `CLEARANCE > 0` as "there is
//! clearance to spare".

use crate::real::Real;

/// A `[T, D]` signal, row-major: row `t` is the state at `(t + 1) * step_s`.
#[derive(Clone, Debug, PartialEq)]
pub struct Signal<R> {
    pub n_cols: usize,
    pub data: Vec<R>,
}

impl<R: Real> Signal<R> {
    pub fn new(n_cols: usize, data: Vec<R>) -> Self {
        assert!(
            n_cols > 0 && data.len().is_multiple_of(n_cols),
            "a [T, D] signal"
        );
        Signal { n_cols, data }
    }

    /// `n_rows` rows of `value`.
    pub fn filled(n_rows: usize, n_cols: usize, value: f64) -> Self {
        Signal {
            n_cols,
            data: vec![R::cst(value); n_rows * n_cols],
        }
    }

    pub fn rows(&self) -> usize {
        self.data.len() / self.n_cols
    }

    #[inline]
    pub fn get(&self, row: usize, col: usize) -> R {
        self.data[row * self.n_cols + col]
    }

    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: R) {
        self.data[row * self.n_cols + col] = value;
    }

    pub fn row(&self, row: usize) -> &[R] {
        &self.data[row * self.n_cols..(row + 1) * self.n_cols]
    }

    /// One column, as values.
    pub fn column(&self, col: usize) -> Vec<R> {
        (0..self.rows()).map(|t| self.get(t, col)).collect()
    }

    /// The opening `rows` rows.
    pub fn truncated(&self, rows: usize) -> Signal<R> {
        let rows = rows.min(self.rows());
        Signal {
            n_cols: self.n_cols,
            data: self.data[..rows * self.n_cols].to_vec(),
        }
    }

    /// The values alone, without derivatives.
    pub fn values(&self) -> Signal<f64> {
        Signal {
            n_cols: self.n_cols,
            data: self.data.iter().map(|x| x.v()).collect(),
        }
    }

    /// Rows as nested vectors (`signal.tolist()`), for JSON.
    pub fn to_rows(&self) -> Vec<Vec<f64>> {
        (0..self.rows())
            .map(|t| self.row(t).iter().map(|x| x.v()).collect())
            .collect()
    }
}

impl Signal<f64> {
    /// A signal from rows, as `torch.tensor(rows)` would build it.
    pub fn from_rows(rows: &[Vec<f64>]) -> Signal<f64> {
        let n_cols = rows.first().map_or(1, |r| r.len());
        Signal::new(n_cols, rows.iter().flatten().copied().collect())
    }
}

/// Column index of each quantity in the driving signal (`signals.Col`).
pub mod col {
    /// Speed along the plan, m/s; never negative (the rollout floors it).
    pub const SPEED: usize = 0;
    /// Longitudinal acceleration as commanded, m/s^2.
    pub const ACCEL: usize = 1;
    /// Longitudinal jerk, m/s^3.
    pub const JERK: usize = 2;
    /// Signed offset from the route centreline, positive left, m; while a
    /// pass is under way, past the lane's half width, as `lane_keeping`
    /// reads it against the road the pass was granted
    /// ([`crate::rollout::lane_offset`]).
    pub const LATERAL_OFFSET: usize = 3;
    /// Lateral acceleration implied by the planned path, m/s^2.
    pub const LATERAL_ACCEL: usize = 4;
    /// Clearance to the nearest predicted actor, less the collision margin, m.
    pub const CLEARANCE: usize = 5;
    /// Bumper-to-bumper gap to the lead less the RSS safe distance, m.
    pub const HEADWAY_SLACK: usize = 6;
    /// Room left to stop at the stop line, m. Cap when no light applies.
    pub const STOP_SLACK: usize = 7;
    /// `+gate_magnitude` when a red or amber light governs us, `-gate` else.
    pub const LIGHT_GATE: usize = 8;
    /// Distance from the plan to the end of the published route, m.
    pub const ROUTE_SLACK: usize = 9;
    /// Distance covered so far, less what `makes_progress` asks for, m.
    pub const PROGRESS_SLACK: usize = 10;
    /// Target speed less the planned speed, saturated below the limit, m/s.
    pub const SPEED_HEADROOM: usize = 11;
    /// `CLEARANCE` to the actors that can obstruct us, m.
    pub const OBSTRUCTION: usize = 12;
    /// Room left to stop at the end of a route that ends, m.
    pub const ROUTE_END_SLACK: usize = 13;
    /// The hard speed zones' limit less the planned speed, saturated below
    /// it like `SPEED_HEADROOM`; the saturation where none applies, m/s.
    pub const ZONE_HEADROOM: usize = 14;
    /// Room left to stop at a stop line no light governs, m. Cap when none
    /// applies.
    pub const SIGN_SLACK: usize = 15;
    /// `+gate_magnitude` while such a line is still to be stopped at, `-gate`
    /// else.
    pub const SIGN_GATE: usize = 16;
    /// Room left to stop before a crosswalk a pedestrian is at, m. Cap when
    /// none.
    pub const CROSSWALK_SLACK: usize = 17;
    /// `+gate_magnitude` while a pedestrian is at that crosswalk, `-gate`
    /// else.
    pub const CROSSWALK_GATE: usize = 18;
    /// Bumper-to-bumper gap to the lead less the RSS safe distance at the
    /// lead's own speed -- the distance following it takes -- m; what
    /// `makes_progress` is gated on. The plan's own speed is no part of it: a
    /// plan heading at a vehicle fast enough to eat into `HEADWAY_SLACK`
    /// made itself obstructed, and the rule asked it for nothing.
    pub const LEAD_ROOM: usize = 19;
    /// Centre-to-centre gap to the lead along the route less
    /// `limits.time_headway_s` times the planned speed, m -- or, where the
    /// plan braking as hard as the comfort envelope allows is short of that
    /// too, less that plan's shortfall (`time_headway`, `docs/RULES.md`); the
    /// saturation with no lead or no such requirement.
    pub const TIME_HEADWAY_SLACK: usize = 20;
    pub const N_COLUMNS: usize = 21;
}

/// The driving signal's column names, in column order: what a predicate in
/// a rule sent as JSON names (`column("speed", Col.SPEED)` in Python).
pub const DRIVING_COLUMNS: [&str; col::N_COLUMNS] = [
    "speed",
    "accel",
    "jerk",
    "lateral_offset",
    "lateral_accel",
    "clearance",
    "headway_slack",
    "stop_slack",
    "light_gate",
    "route_slack",
    "progress_slack",
    "speed_headroom",
    "obstruction",
    "route_end_slack",
    "zone_headroom",
    "sign_slack",
    "sign_gate",
    "crosswalk_slack",
    "crosswalk_gate",
    "lead_room",
    "time_headway_slack",
];

/// Squash a distance-like quantity into `(-cap, cap)`, smoothly: within a
/// fraction of a percent of the identity near zero, where every rule's
/// threshold sits, with a live gradient near the cap.
#[inline]
pub fn saturate<R: Real>(value: R, cap: f64) -> R {
    (value / cap).tanh() * cap
}

/// A driving signal from named columns, for tests (`signal_from_columns`).
///
/// Missing columns are filled with values that satisfy every rule
/// comfortably; `obstruction` follows `clearance` unless it is given.
pub fn signal_from_columns(columns: &[(&str, Vec<f64>)]) -> Signal<f64> {
    let n_steps = columns.first().map_or(0, |(_, v)| v.len());
    assert!(
        columns.iter().all(|(_, v)| v.len() == n_steps),
        "columns disagree on length"
    );
    let defaults = [
        8.0, 0.0, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0, -20.0, 50.0, 10.0, 5.0, 50.0, 50.0, 5.0, 50.0,
        -20.0, 50.0, -20.0, 50.0, 50.0,
    ];
    let mut signal = Signal::<f64>::filled(n_steps, col::N_COLUMNS, 0.0);
    for t in 0..n_steps {
        for (c, value) in defaults.iter().enumerate() {
            signal.set(t, c, *value);
        }
    }
    let index = |name: &str| {
        DRIVING_COLUMNS
            .iter()
            .position(|c| *c == name)
            .unwrap_or_else(|| panic!("no column {name}"))
    };
    for (name, values) in columns {
        let c = index(name);
        for (t, value) in values.iter().enumerate() {
            signal.set(t, c, *value);
        }
    }
    if columns.iter().any(|(n, _)| *n == "clearance")
        && !columns.iter().any(|(n, _)| *n == "obstruction")
    {
        for t in 0..n_steps {
            let value = signal.get(t, col::CLEARANCE);
            signal.set(t, col::OBSTRUCTION, value);
        }
    }
    signal
}
