//! **The driving specification** (`rules.py`): twelve formulas (one more with
//! the turn speed cap, one more with a time headway to keep) that say what
//! the vehicle may and may not do, ten that say when it signals a turn or a
//! lane change, and three that say when it goes
//! round a stopped vehicle. Built
//! from the config, in Python's order, with Python's weights, margins, hard
//! flags and descriptions; `docs/RULES.md` explains why each is phrased as it is.
//!
//! A different specification is a different `Vec<Rule>` -- built here, or
//! sent as JSON (a [`Rule`]'s formula is data) -- handed to
//! [`crate::policy::StlDriver::with_rules`].

use crate::config::StlDriverConfig;
use crate::passing::pcol;
use crate::ruleset::{validate_rules, Rule};
use crate::signalling::scol;
use crate::signals::col;
use crate::stl::{always, and, eventually, gt, implies, lt, or, Interval};
use crate::Error;

/// Python's `f"{x:g}"`: six significant digits, no trailing zeros.
pub(crate) fn fmt_g(x: f64) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    let exponent = x.abs().log10().floor() as i32;
    if !(-4..6).contains(&exponent) {
        let s = format!("{:.5e}", x);
        let (mantissa, exp) = s.split_once('e').expect("an exponent");
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        let exp: i32 = exp.parse().expect("an integer");
        let sign = if exp < 0 { '-' } else { '+' };
        return format!("{mantissa}e{sign}{:02}", exp.abs());
    }
    let decimals = (5 - exponent).max(0) as usize;
    let s = format!("{:.*}", decimals, x);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// The weight of the rules that stop the vehicle short of a line,
/// `stop_on_red`, `stop_at_stop_line` and `yield_at_crosswalk`: one stop is
/// worth what another is.
const STOP_WEIGHT: f64 = 6.0;
/// Their margin: small, or the rule pays the vehicle to stay away from the
/// line. `time_headway`'s too, for the same reason.
const STOP_MARGIN: f64 = 0.5;

/// The driving specification (`build_rules`).
pub fn build_rules(config: &StlDriverConfig) -> Result<Vec<Rule>, Error> {
    let limits = &config.limits;
    let horizon = &config.horizon;
    let last = horizon.n_steps - 1;

    // "Nothing is stopping us": what the liveness rules are gated on, so that
    // waiting for a legitimate reason is not reported as a failure to make
    // progress. Clearance to what can obstruct us, not to everything: a
    // stopped vehicle being gone round is passed close by on purpose.
    // The lead obstructs a plan nearer it than following it takes, at the
    // lead's speed, not the plan's (`LEAD_ROOM`): read at the plan's own
    // speed, a plan from rest that waited 1.2 s and then sped at a parked
    // truck 22 m ahead was obstructed by its own speed, kept the rule without
    // moving, and the next replan waited again -- for good.
    let unobstructed_now = and(vec![
        gt(col::LEAD_ROOM, limits.standstill_gap_m),
        gt(col::OBSTRUCTION, limits.liveness_clearance_m),
    ]);

    let mut rules = vec![
        // -- legality --------------------------------------------------------
        // Against a limit no lower than the speed reference
        // (`rollout::speed_reference`), a comfortable slow-down to it: the
        // speed not yet shed is not blamed. Its violation is scored without
        // limit, so a speed far over a limit that just dropped is still
        // pulled down.
        Rule::new(
            "speed_limit",
            always(gt(col::SPEED_HEADROOM, -limits.speed_tolerance_mps), None),
            2.0,
            1.0,
            false,
            format!(
                "Never exceed the target speed -- min(cruise speed, posted limit or the {} m/s \
                 fallback) -- by more than the tolerance.",
                fmt_g(limits.default_speed_limit_mps)
            ),
        )
        .with_unbounded_penalty(),
        // Guaranteed by the model today (the rollout floors the speed); kept
        // because it states the requirement.
        Rule::new(
            "no_reverse",
            always(gt(col::SPEED, -0.05), None),
            4.0,
            0.5,
            true,
            "Never plan to travel backwards along the route.".into(),
        ),
        // The gate is a signed constant, so an inactive light makes this
        // vacuously true at exactly +gate_magnitude. The margin is small: at
        // 2.0 the rule paid the vehicle to stay away from the line.
        Rule::new(
            "stop_on_red",
            always(
                implies(gt(col::LIGHT_GATE, 0.0), gt(col::STOP_SLACK, 0.0)),
                None,
            ),
            STOP_WEIGHT,
            STOP_MARGIN,
            true,
            "While a red or amber light governs us, never cross its stop line.".into(),
        ),
        // A stop line no light governs, until the ego has stood at it for
        // `stop_sign.dwell_s`: phrased, weighted and gated as `stop_on_red`.
        Rule::new(
            "stop_at_stop_line",
            always(
                implies(gt(col::SIGN_GATE, 0.0), gt(col::SIGN_SLACK, 0.0)),
                None,
            ),
            STOP_WEIGHT,
            STOP_MARGIN,
            true,
            "At a stop line no light governs, stop before it and stand there before going on."
                .into(),
        ),
        // A crosswalk a pedestrian is on, or waits at the end of, until no
        // pedestrian is at it: phrased, weighted and gated as `stop_on_red`.
        Rule::new(
            "yield_at_crosswalk",
            always(
                implies(gt(col::CROSSWALK_GATE, 0.0), gt(col::CROSSWALK_SLACK, 0.0)),
                None,
            ),
            STOP_WEIGHT,
            STOP_MARGIN,
            true,
            "While a pedestrian is on a crosswalk ahead, or waits at its end to cross, stop \
             before it."
                .into(),
        ),
        Rule::new(
            "stop_at_route_end",
            always(gt(col::ROUTE_END_SLACK, 0.0), None),
            6.0,
            0.5,
            true,
            "Where the route ends, stop before its end.".into(),
        ),
        // -- safety ----------------------------------------------------------
        // The margin is small because this rule outweighs every other: at 2.0
        // backing off from passing traffic scored five times getting on.
        Rule::new(
            "collision_free",
            always(gt(col::CLEARANCE, 0.0), None),
            10.0,
            0.5,
            true,
            "Keep clearance from every predicted actor at all times.".into(),
        ),
        Rule::new(
            "safe_headway",
            always(gt(col::HEADWAY_SLACK, 0.0), None),
            5.0,
            3.0,
            false,
            "Keep the RSS safe distance, bumper to bumper, behind the vehicle ahead.".into(),
        ),
        Rule::new(
            "stay_on_route",
            always(gt(col::ROUTE_SLACK, 0.0), None),
            4.0,
            5.0,
            true,
            "Never plan past the end of the published route.".into(),
        ),
        // -- lane keeping ----------------------------------------------------
        // Judged from half a second in: the plan starts at the measured
        // offset, which no parameter can change, so from t = 0 the rule's
        // gradient to the lateral parameters would be identically zero. The
        // margin is nearly the half-width, which is what makes it *centre*.
        Rule::new(
            "lane_keeping",
            always(
                and(vec![
                    lt(col::LATERAL_OFFSET, limits.lane_half_width_m),
                    gt(col::LATERAL_OFFSET, -limits.lane_half_width_m),
                ]),
                Some(Interval(horizon.index_at(0.5), Some(last))),
            ),
            3.0,
            limits.lane_half_width_m * 0.85,
            false,
            "Stay within the corridor around the route centreline.".into(),
        ),
        // -- comfort ---------------------------------------------------------
        Rule::new(
            "comfort",
            always(
                and(vec![
                    lt(col::ACCEL, limits.max_accel_mps2),
                    gt(col::ACCEL, -limits.max_decel_mps2),
                    lt(col::JERK, limits.max_jerk_mps3),
                    gt(col::JERK, -limits.max_jerk_mps3),
                    lt(col::LATERAL_ACCEL, limits.max_lat_accel_mps2),
                    gt(col::LATERAL_ACCEL, -limits.max_lat_accel_mps2),
                ]),
                None,
            ),
            1.0,
            0.5,
            false,
            "Keep acceleration, jerk and lateral acceleration within comfort bounds.".into(),
        ),
        // -- liveness --------------------------------------------------------
        // Gated so that queueing behind a stopped vehicle is not a failure to
        // make progress; the antecedent is wrapped in `Always`, so it reads
        // "if nothing obstructs us at any point in the horizon". Progress is
        // monotone, so `Eventually` reduces to its value at the horizon's end.
        Rule::new(
            "makes_progress",
            implies(
                always(unobstructed_now, None),
                eventually(gt(col::PROGRESS_SLACK, 0.0), Some(Interval(0, Some(last)))),
            ),
            2.0,
            limits.progress_margin_m,
            false,
            "Cover a reasonable distance over the planning horizon.".into(),
        ),
    ];
    // -- a law's cap, kept to whatever else it costs ------------------------
    // Only with one to keep to: the turn speed cap is off by default. Its
    // priority, not its weight, keeps the plan to it; the small margin keeps
    // the objective from paying to stay further under it.
    if config.turning.speed_mps.is_some() {
        rules.push(
            Rule::new(
                "speed_zone",
                always(gt(col::ZONE_HEADROOM, 0.0), None),
                1.0,
                0.05,
                false,
                "Keep under a hard speed zone's limit (a turn through a junction under \
                 turning.speed_mps), or slow towards it at limits.pace_decel_mps2."
                    .into(),
            )
            .with_priority(1),
        );
    }
    // -- a requirement's time headway, kept to whatever else it costs -----
    // Only with one to keep to: none by default. Its own priority level,
    // above `speed_zone`'s: its robustness is in metres, not m/s, and the two
    // only ever ask for less speed. Where the headway is out of reach (a
    // cut-in), the column excuses the shortfall the plan braking as hard as
    // the comfort envelope allows still has, so braking that hard keeps to
    // it. Weighted as `speed_zone`, the other rule its priority keeps; its
    // margin the stop rules' (`STOP_MARGIN`), for their reason: a distance
    // to keep, where a larger margin pays the vehicle to hang back further.
    if let Some(headway) = limits.time_headway_s {
        rules.push(
            Rule::new(
                "time_headway",
                always(gt(col::TIME_HEADWAY_SLACK, 0.0), None),
                1.0,
                STOP_MARGIN,
                false,
                format!(
                    "Keep at least {} s of time headway, centre to centre, behind the vehicle \
                     ahead, or brake towards it as hard as the comfort bounds allow.",
                    fmt_g(headway)
                ),
            )
            .with_priority(2),
        );
    }
    validate_rules(&rules, horizon.n_steps)?;
    Ok(rules)
}

/// When to show the turn indicators (`build_signalling_rules`). They read
/// the route ahead, sampled every `Signalling::sample_m` metres from the ego,
/// so a window counts metres of route, not steps of plan; the turn-lead and
/// lane-change columns are read at the ego.
pub fn build_signalling_rules(config: &StlDriverConfig) -> Result<Vec<Rule>, Error> {
    let s = &config.signalling;
    let ahead = Some(Interval(0, Some(s.last())));
    // (side, swing, indicate, lit, turn lead, lane change, across)
    let sides = [
        (
            "left",
            scol::LEFT_SWING,
            scol::INDICATE_LEFT,
            scol::LIT_LEFT,
            scol::LEFT_TURN_LEAD,
            scol::LEFT_LANE_CHANGE,
            scol::LEFT_ACROSS,
        ),
        (
            "right",
            scol::RIGHT_SWING,
            scol::INDICATE_RIGHT,
            scol::LIT_RIGHT,
            scol::RIGHT_TURN_LEAD,
            scol::RIGHT_LANE_CHANGE,
            scol::RIGHT_ACROSS,
        ),
    ];
    let still_across = |lit: usize, across: usize| and(vec![gt(lit, 0.0), gt(across, 0.0)]);
    let turn = |swing: usize, degrees: f64| eventually(gt(swing, degrees), ahead);
    let rule = |name: String, formula, description: String| {
        Rule::new(&name, formula, 1.0, 1.0, false, description)
    };
    let mut rules = Vec::new();
    // -- signal before turning: from `turn_lead_m` before the turn starts,
    // and whenever the route swings `on_deg` within `lookahead_m`.
    for (side, swing, indicate, _, lead, _, _) in sides {
        rules.push(rule(
            format!("signal_{side}_turn"),
            implies(
                or(vec![turn(swing, s.on_deg), gt(lead, 0.0)]),
                gt(indicate, 0.0),
            ),
            format!(
                "If a {side} turn starts within {} m, or the route swings {} deg or more to the \
                 {side} within {} m, show the {side} indicator.",
                fmt_g(s.turn_lead_m),
                fmt_g(s.on_deg),
                fmt_g(s.lookahead_m)
            ),
        ));
    }
    // -- keep it on round the corner: without these the indicator would go
    // out about halfway round a right-angle turn, and flicker.
    for (side, swing, indicate, lit, _, _, _) in sides {
        rules.push(rule(
            format!("keep_{side}_lit"),
            implies(
                and(vec![gt(lit, 0.0), turn(swing, s.off_deg)]),
                gt(indicate, 0.0),
            ),
            format!(
                "Once the {side} indicator is lit, keep it lit while the route still swings {} \
                 deg or more to the {side} ahead.",
                fmt_g(s.off_deg)
            ),
        ));
    }
    // -- and not otherwise
    for (side, swing, indicate, lit, lead, change, across) in sides {
        rules.push(rule(
            format!("no_needless_{side}"),
            implies(
                gt(indicate, 0.0),
                or(vec![
                    turn(swing, s.off_deg),
                    gt(lead, 0.0),
                    gt(change, 0.0),
                    still_across(lit, across),
                ]),
            ),
            format!("Show the {side} indicator only while a {side} turn or lane change is ahead."),
        ));
    }
    // -- signal a lane change, and keep it on until the ego is across --
    // unless a turn the other way starts within `turn_lead_m`: that turn's
    // indicator is the one the law asks for then, and the two cannot both
    // be lit. Each side goes with the other's name and turn lead.
    let across_from = sides.iter().zip(sides.iter().rev());
    for ((side, _, indicate, _, _, change, _), (other, _, _, _, other_lead, _, _)) in
        across_from.clone()
    {
        rules.push(rule(
            format!("signal_{side}_lane_change"),
            implies(
                and(vec![gt(*change, 0.0), lt(*other_lead, 0.0)]),
                gt(*indicate, 0.0),
            ),
            format!(
                "If the ego has to move {} m or more to the {side} to where it is asked to \
                 drive, and no {other} turn starts within {} m, show the {side} indicator.",
                fmt_g(s.lane_change_min_m),
                fmt_g(s.turn_lead_m)
            ),
        ));
    }
    for ((side, _, indicate, lit, _, _, across), (other, _, _, _, other_lead, _, _)) in across_from
    {
        rules.push(rule(
            format!("keep_{side}_lit_across"),
            implies(
                and(vec![still_across(*lit, *across), lt(*other_lead, 0.0)]),
                gt(*indicate, 0.0),
            ),
            format!(
                "Once the {side} indicator is lit, keep it lit until the ego is within {} m of \
                 where it is asked to drive, unless a {other} turn starts within {} m.",
                fmt_g(s.lane_change_settled_m),
                fmt_g(s.turn_lead_m)
            ),
        ));
    }
    validate_rules(&rules, s.n_samples())?;
    Ok(rules)
}

/// When to go round a stopped vehicle in our lane (`build_passing_rules`).
/// They read the ego's recent past, index 0 being now, so `□[0, last]` reads
/// "for the whole of the last `Passing::wait_s`".
pub fn build_passing_rules(config: &StlDriverConfig) -> Result<Vec<Rule>, Error> {
    let p = &config.passing;
    let waited = Some(Interval(0, Some(p.last())));
    let rules = vec![
        Rule::new(
            "pass_a_parked_vehicle",
            implies(
                always(
                    and(vec![
                        and(vec![gt(pcol::BLOCKED, 0.0), gt(pcol::PARKED, 0.0)]),
                        lt(pcol::RED, 0.0),
                    ]),
                    waited,
                ),
                gt(pcol::PASS, 0.0),
            ),
            1.0,
            1.0,
            false,
            format!(
                "If a parked vehicle -- off the lane's centre, along the lane, passable -- has \
                 blocked us for {} s with no red light, go round it.",
                fmt_g(p.wait_s)
            ),
        ),
        Rule::new(
            "finish_the_pass",
            implies(
                and(vec![gt(pcol::PASSING, 0.0), gt(pcol::BLOCKED, 0.0)]),
                gt(pcol::PASS, 0.0),
            ),
            1.0,
            1.0,
            false,
            "Once going round a vehicle, keep going round it until it is behind us.".into(),
        ),
        Rule::new(
            "pass_only_what_blocks",
            implies(gt(pcol::PASS, 0.0), gt(pcol::BLOCKED, 0.0)),
            1.0,
            1.0,
            false,
            "Leave the lane only while a stopped vehicle blocks it.".into(),
        ),
    ];
    validate_rules(&rules, p.n_samples())?;
    Ok(rules)
}

#[cfg(test)]
mod tests {
    use super::fmt_g;

    #[test]
    fn g_formatting_is_pythons() {
        assert_eq!(fmt_g(13.9), "13.9");
        assert_eq!(fmt_g(40.0), "40");
        assert_eq!(fmt_g(3.0), "3");
        assert_eq!(fmt_g(0.25), "0.25");
        assert_eq!(fmt_g(1234567.0), "1.23457e+06");
    }
}
