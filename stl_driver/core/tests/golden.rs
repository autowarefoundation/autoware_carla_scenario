//! The Rust core against the Python implementation, module by module.
//!
//! The fixtures in `tests/fixtures/` are written by `tests/gen_golden.py`
//! from the Python package (`cd stl_driver && uv run python
//! core/tests/gen_golden.py`).
//!
//! Except the expectations of the rollout fixtures (`rollout_*.json`), of
//! the optimizer's search cases (`optimizer.json`'s `cases`), of the
//! policy's steps and of the passing obstacles, which the Rust core writes
//! itself ([`rewrite_the_rollout_and_search_fixtures`]): the
//! torch package is no longer in the repository, and the rollout's
//! integration has moved on from it (#4269). Those hold the core to itself,
//! as a regression check; their inputs, parameters and seeds are still
//! Python's. Tolerances, `|rust - python| <= atol + rtol *
//! |python|`:
//!
//! * float64 references (STL robustness, rollout signals, plans, per-rule
//!   robustness, objective, merit; frenet tables; perception forecasts;
//!   fallback plans; road offsets): `rtol = atol = 1e-8` -- rounding only
//!   (sums over a horizon of a few hundred terms reach `1e-9` relative).
//! * gradients of the smoothed objective (torch autograd in float64 against
//!   `Dual<6>`): `1e-7`.
//! * the optimizer's chosen plan after four Adam steps: `1e-6` on the
//!   parameters, `1e-6` on the scores; everything discrete (fallback, the
//!   imminent rule, the worst rule, the step count) exactly.
//! * anything the Python code computes in float32 (the signalling and
//!   passing signals, and every policy step, which runs as deployed): `rtol =
//!   1e-5`, `atol = 1e-4`.

mod common;

use serde_json::Value;

use common::comfort::{accel_params, plan_xy, rollout};
use stl_driver_core::config::config_from_value;
use stl_driver_core::fallback::{emergency_brake_plan, hold_plan, PlanPoint};
use stl_driver_core::frenet::{distance_behind_start, shift_route, RouteTable};
use stl_driver_core::geometry::Pose;
use stl_driver_core::optimizer::{build_seeds, Optimizer};
use stl_driver_core::passing::{
    choose_pass, find_stopped_obstacle, is_parked, pass_offsets, pass_shift, Obstacle,
    PassGeometry, PassingHistory, VehicleBox,
};
use stl_driver_core::perception::{
    footprint_discs, forecast_actors, light_requires_stop, pad_actor_discs, read_traffic_light,
    standing_aside, Actor, LightObservation, TrafficLight,
};
use stl_driver_core::policy::StepInput;
use stl_driver_core::real::Dual;
use stl_driver_core::road::{offsets_on_road, PrecomputedExtents};
use stl_driver_core::rollout::{Envelope, Params, Plan, RolloutInputs, N_PARAMS};
use stl_driver_core::rules::{build_passing_rules, build_rules, build_signalling_rules};
use stl_driver_core::ruleset::{Rule, RuleSet};
use stl_driver_core::signalling::{
    choose_indicator, indicator_command, swing_ahead_deg, TurnIndicator, SIGNALLING_COLUMNS,
};
use stl_driver_core::signals::{col, Signal, DRIVING_COLUMNS};
use stl_driver_core::sobol;
use stl_driver_core::stl::{Eval, Formula};
use stl_driver_core::{StlDriver, StlDriverConfig};

// -- reading fixtures -----------------------------------------------------------

/// The config the fixtures were recorded under: the defaults of then, when
/// `collision_free` kept a fixed 0.6 m (`collision_margin_m`) from every
/// actor and a pass 0.6 m (`side_margin_m`) beside what it passed. The
/// clearance is now the vehicle's measured tracking error
/// (`ego_tracking_error_m`), which a requirement's gap floors; 0.6 m as that
/// floor is the clearance the fixtures were recorded with, so they still say
/// what the core computes from it. An offset was kept 0.15 m inside the
/// road's edge then (`road_edge_margin_m`); that is the tracking error now,
/// and 0.15 m of it leaves the clearance the 0.6 m floor.
fn recorded() -> StlDriverConfig {
    let mut config = StlDriverConfig::default();
    config.limits.collision_margin_m = 0.6;
    config.limits.ego_tracking_error_m = Some(0.15);
    // The plans kept 0.054 m/s² inside the comfort bounds then.
    config.limits.accel_tracking_error_mps2 = Some(0.054);
    config.limits.rss_response_s = Some(0.5);
    config.passing.side_margin_m = 0.6;
    // The ego turned no tighter than 0.25 /m then; a driver now drives only
    // with its steering given, and the made-up ego's is the one taken.
    config.limits.max_curvature_per_m = Some(0.25);
    config.steering = common::made_up_steering();
    // Every lead braked at most at 8 m/s² then (`rss_lead_brake_mps2`).
    let u = &mut config.road_users;
    u.vehicle_decel_max_mps2 = Some(RECORDED_LEAD_BRAKE_MPS2);
    u.bicycle_decel_max_mps2 = Some(RECORDED_LEAD_BRAKE_MPS2);
    u.motorcycle_decel_max_mps2 = Some(RECORDED_LEAD_BRAKE_MPS2);
    u.pedestrian_decel_max_mps2 = Some(RECORDED_LEAD_BRAKE_MPS2);
    config
}

/// The hardest a lead could brake when the fixtures were recorded, m/s².
const RECORDED_LEAD_BRAKE_MPS2: f64 = 8.0;

/// A fixture's rollout inputs, recorded before a lead's braking bound was
/// an input of its own: the bound every lead had then.
fn recorded_inputs(v: &Value) -> RolloutInputs {
    let mut inputs: RolloutInputs = de(v);
    inputs
        .lead_brake_mps2
        .get_or_insert(RECORDED_LEAD_BRAKE_MPS2);
    inputs
}

fn load(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap()
}

fn num(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap(),
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        Value::String(s) if s == "nan" => f64::NAN,
        Value::Bool(b) => f64::from(u8::from(*b)),
        other => panic!("not a number: {other}"),
    }
}

fn vecf(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(num).collect()
}

fn mat(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().unwrap().iter().map(vecf).collect()
}

fn p2s(v: &Value) -> Vec<[f64; 2]> {
    mat(v).into_iter().map(|r| [r[0], r[1]]).collect()
}

fn p3s(v: &Value) -> Vec<[f64; 3]> {
    mat(v).into_iter().map(|r| [r[0], r[1], r[2]]).collect()
}

fn params(v: &Value) -> Params {
    let x = vecf(v);
    std::array::from_fn(|i| x[i])
}

fn de<T: serde::de::DeserializeOwned>(v: &Value) -> T {
    serde_json::from_value(v.clone()).unwrap_or_else(|e| panic!("{e}: {v}"))
}

// -- comparing ------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Tol {
    rtol: f64,
    atol: f64,
}

const F64: Tol = Tol {
    rtol: 1e-8,
    atol: 1e-8,
};
const GRAD: Tol = Tol {
    rtol: 1e-7,
    atol: 1e-7,
};
const SOLVE: Tol = Tol {
    rtol: 1e-6,
    atol: 1e-6,
};
const F32: Tol = Tol {
    rtol: 1e-5,
    atol: 1e-4,
};

fn close(rust: f64, python: f64, tol: Tol, what: &str) {
    if rust.is_nan() && python.is_nan() {
        return;
    }
    if rust.is_infinite() || python.is_infinite() {
        assert_eq!(rust, python, "{what}");
        return;
    }
    assert!(
        (rust - python).abs() <= tol.atol + tol.rtol * python.abs(),
        "{what}: rust {rust} python {python} (diff {:e})",
        (rust - python).abs()
    );
}

fn close_all(rust: &[f64], python: &[f64], tol: Tol, what: &str) {
    assert_eq!(rust.len(), python.len(), "{what}: lengths");
    for (i, (r, p)) in rust.iter().zip(python).enumerate() {
        close(*r, *p, tol, &format!("{what}[{i}]"));
    }
}

fn close_rows(rust: &[Vec<f64>], python: &[Vec<f64>], tol: Tol, what: &str) {
    assert_eq!(rust.len(), python.len(), "{what}: rows");
    for (i, (r, p)) in rust.iter().zip(python).enumerate() {
        close_all(r, p, tol, &format!("{what}[{i}]"));
    }
}

fn close_p2(rust: &[[f64; 2]], python: &[[f64; 2]], tol: Tol, what: &str) {
    let r: Vec<Vec<f64>> = rust.iter().map(|p| p.to_vec()).collect();
    let p: Vec<Vec<f64>> = python.iter().map(|p| p.to_vec()).collect();
    close_rows(&r, &p, tol, what);
}

/// JSON values equal, numbers to within `tol`.
fn same_value(rust: &Value, python: &Value, tol: Tol, path: &str) {
    match (rust, python) {
        (Value::Object(a), Value::Object(b)) => {
            let mut ka: Vec<&String> = a.keys().collect();
            let mut kb: Vec<&String> = b.keys().collect();
            ka.sort();
            kb.sort();
            assert_eq!(ka, kb, "{path}: keys");
            for k in kb {
                same_value(&a[k], &b[k], tol, &format!("{path}.{k}"));
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: length");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                same_value(x, y, tol, &format!("{path}[{i}]"));
            }
        }
        (Value::Number(_), _) | (_, Value::Number(_)) if !matches!(rust, Value::Bool(_)) => {
            close(num(rust), num(python), tol, path)
        }
        _ => assert_eq!(rust, python, "{path}"),
    }
}

fn plan_rows(plan: &[PlanPoint]) -> Vec<Vec<f64>> {
    plan.iter()
        .map(|p| vec![p.timestamp_us as f64, p.x, p.y, p.yaw])
        .collect()
}

/// The driving signal's rows, less the columns the fixtures predate, from
/// `zone_headroom` on (no plan of theirs has a hard speed zone, a stop line
/// no light governs or a crosswalk).
fn signal_rows(s: &Signal<f64>) -> Vec<Vec<f64>> {
    s.to_rows()
        .into_iter()
        .map(|mut row| {
            if row.len() == col::N_COLUMNS {
                row.truncate(col::ZONE_HEADROOM);
            }
            row
        })
        .collect()
}

/// The rules the fixtures predate, left out of what is compared with them:
/// none of their situations has a stop line no light governs, or a
/// crosswalk, where the rule is vacuous.
const NEWER_RULES: [&str; 2] = ["stop_at_stop_line", "yield_at_crosswalk"];

/// The driving rules the fixtures know ([`NEWER_RULES`] left out).
fn fixture_rules(config: &StlDriverConfig) -> Vec<Rule> {
    let mut rules = build_rules(config).unwrap();
    rules.retain(|r| !NEWER_RULES.contains(&r.name.as_str()));
    rules
}

fn driving(config: &StlDriverConfig) -> RuleSet {
    RuleSet::new(fixture_rules(config), &DRIVING_COLUMNS).unwrap()
}

fn table_from(v: &Value) -> RouteTable {
    de(v)
}

// -- config, rules, STL -----------------------------------------------------------

#[test]
fn config_defaults_are_pythons() {
    let fixture = load("config");
    let rust = serde_json::to_value(StlDriverConfig::default()).unwrap();
    same_value(&rust, &fixture["defaults"], F64, "config");
}

#[test]
fn config_errors_are_worded_as_pythons() {
    let fixture = load("config");
    for case in fixture["errors"].as_array().unwrap() {
        let error =
            config_from_value(&case["mapping"], None).expect_err(&case["mapping"].to_string());
        assert_eq!(
            error.message(),
            case["message"].as_str().unwrap(),
            "{}",
            case["mapping"]
        );
    }
}

#[test]
fn config_merges_as_python_does() {
    let fixture = load("config");
    for case in fixture["merged"].as_array().unwrap() {
        let config = config_from_value(&case["mapping"], None).unwrap();
        let rust = serde_json::to_value(config).unwrap();
        same_value(&rust, &case["config"], F64, &case["mapping"].to_string());
    }
}

/// A formula's JSON with the forms that mean the same thing made one.
fn normal(v: &Value) -> Value {
    let mut v = v.clone();
    normalise(&mut v);
    v
}

fn normalise(v: &mut Value) {
    let Value::Object(map) = v else { return };
    let op = map["op"].as_str().unwrap().to_string();
    match op.as_str() {
        "predicate" => {
            let cmp = map["cmp"].as_str().unwrap();
            let cmp = match cmp {
                ">=" => ">",
                "<=" => "<",
                other => other,
            };
            map.insert("cmp".into(), Value::from(cmp));
            let value = num(&map["value"]);
            map.insert("value".into(), Value::from(value));
        }
        "and" | "or" => {
            let mut flat = Vec::new();
            for mut arg in map["args"].as_array().unwrap().clone() {
                normalise(&mut arg);
                if arg["op"] == op.as_str() {
                    flat.extend(arg["args"].as_array().unwrap().clone());
                } else {
                    flat.push(arg);
                }
            }
            map.insert("args".into(), Value::Array(flat));
        }
        "not" | "always" | "eventually" => {
            let mut arg = map["arg"].clone();
            normalise(&mut arg);
            map.insert("arg".into(), arg);
            if op != "not" && map.get("interval").is_none_or(Value::is_null) {
                map.insert("interval".into(), serde_json::json!([0, null]));
            }
        }
        "implies" => {
            for side in ["lhs", "rhs"] {
                let mut arg = map[side].clone();
                normalise(&mut arg);
                map.insert(side.into(), arg);
            }
        }
        other => panic!("unknown op {other}"),
    }
}

fn same_rules(rust: &[Rule], python: &Value, what: &str) {
    let python = python.as_array().unwrap();
    assert_eq!(rust.len(), python.len(), "{what}: count");
    for (r, p) in rust.iter().zip(python) {
        let name = p["name"].as_str().unwrap();
        assert_eq!(r.name, name, "{what}: order");
        close(r.weight, num(&p["weight"]), F64, &format!("{name}.weight"));
        close(r.margin, num(&p["margin"]), F64, &format!("{name}.margin"));
        assert_eq!(r.hard, p["hard"].as_bool().unwrap(), "{name}.hard");
        assert_eq!(
            r.unbounded_penalty,
            p["unbounded_penalty"].as_bool().unwrap(),
            "{name}.unbounded_penalty"
        );
        assert_eq!(
            r.description,
            p["description"].as_str().unwrap(),
            "{name}.description"
        );
        let formula = serde_json::to_value(&r.formula).unwrap();
        assert_eq!(normal(&formula), normal(&p["formula"]), "{name}.formula");
    }
}

#[test]
fn rules_are_pythons() {
    let fixture = load("rules");
    let config = recorded();
    same_rules(
        &fixture_rules(&config),
        &fixture["default"]["driving"],
        "driving",
    );
    same_rules(
        &build_signalling_rules(&config).unwrap(),
        &fixture["default"]["signalling"],
        "signalling",
    );
    same_rules(
        &build_passing_rules(&config).unwrap(),
        &fixture["default"]["passing"],
        "passing",
    );
    let other = config_from_value(&fixture["other"]["mapping"], None).unwrap();
    same_rules(
        &fixture_rules(&other),
        &fixture["other"]["driving"],
        "other",
    );
}

#[test]
fn stl_robustness_is_stlcgpps() {
    let fixture = load("stl");
    let signals: Vec<Signal<f64>> = fixture["signals"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| Signal::from_rows(&mat(s)))
        .collect();
    let temperatures = vecf(&fixture["temperatures"]);
    for case in fixture["cases"].as_array().unwrap() {
        let formula: Formula = de(&case["formula"]);
        let what = case["formula"].to_string();
        for (signal, result) in signals.iter().zip(case["results"].as_array().unwrap()) {
            close(
                formula.robustness(signal, Eval::Exact),
                num(&result["exact"]),
                F64,
                &format!("{what} exact"),
            );
            for (t, expected) in temperatures.iter().zip(vecf(&result["smooth"])) {
                close(
                    formula.robustness(signal, Eval::Softmax(*t)),
                    expected,
                    F64,
                    &format!("{what} smooth {t}"),
                );
            }
            close_all(
                &formula.trace(signal, Eval::Exact),
                &vecf(&result["trace"]),
                F64,
                &format!("{what} trace"),
            );
            close_all(
                &formula.trace(signal, Eval::Softmax(2.0)),
                &vecf(&result["trace_smooth"]),
                F64,
                &format!("{what} smooth trace"),
            );
        }
    }
}

// -- rollout ----------------------------------------------------------------------

fn check_rollout_case(name: &str) {
    let fixture = load(&format!("rollout_{name}"));
    let config = recorded();
    let rules = driving(&config);
    let inputs = recorded_inputs(&fixture["inputs"]);
    let temperatures = vecf(&fixture["temperatures"]);
    let gradient_temperatures = vecf(&fixture["gradient_temperatures"]);
    for (k, result) in fixture["results"].as_array().unwrap().iter().enumerate() {
        let what = format!("{name}[{k}]");
        let p = params(&result["params"]);
        let signal = rollout(&p, &inputs, &config);
        close_rows(
            &signal_rows(&signal),
            &mat(&result["signal"]),
            F64,
            &format!("{what} signal"),
        );
        let (positions, headings) = plan_xy(&p, &inputs, &config);
        close_p2(
            &positions,
            &p2s(&result["positions"]),
            F64,
            &format!("{what} positions"),
        );
        close_all(
            &headings,
            &vecf(&result["headings"]),
            F64,
            &format!("{what} headings"),
        );

        for (rule, value) in rules.per_rule(&signal, Eval::Exact) {
            close(
                value,
                num(&result["per_rule"][&rule]),
                F64,
                &format!("{what} {rule}"),
            );
        }
        for (t, expected) in temperatures
            .iter()
            .zip(result["per_rule_smooth"].as_array().unwrap())
        {
            for (rule, value) in rules.per_rule(&signal, Eval::Softmax(*t)) {
                close(
                    value,
                    num(&expected[&rule]),
                    F64,
                    &format!("{what} {rule} at {t}"),
                );
            }
        }
        close(
            rules.objective(&signal, Eval::Exact),
            num(&result["objective_exact"]),
            F64,
            &format!("{what} objective"),
        );
        for (t, expected) in temperatures.iter().zip(vecf(&result["objective_smooth"])) {
            close(
                rules.objective(&signal, Eval::Softmax(*t)),
                expected,
                F64,
                &format!("{what} objective at {t}"),
            );
        }
        let (merit, robustness) = rules.merit_and_robustness(&signal);
        close(merit, num(&result["merit"]), F64, &format!("{what} merit"));
        close(
            robustness,
            num(&result["robustness"]),
            F64,
            &format!("{what} robustness"),
        );
        close(
            rules.spec_robustness(&signal),
            num(&result["spec_robustness"]),
            F64,
            &format!("{what} spec"),
        );
        close(
            rules.hard_window_robustness(&signal, 12).unwrap(),
            num(&result["hard_window"]),
            F64,
            &format!("{what} hard window"),
        );
        assert_eq!(
            rules.imminent_hard_violation(&signal, 12).as_deref(),
            result["imminent"].as_str(),
            "{what}"
        );
        let per_rule = rules.per_rule(&signal, Eval::Exact);
        assert_eq!(
            RuleSet::worst_violated(&per_rule).as_deref(),
            result["worst"].as_str(),
            "{what}"
        );

        for (t, expected) in gradient_temperatures
            .iter()
            .zip(result["gradients"].as_array().unwrap())
        {
            let dual: [Dual<N_PARAMS>; N_PARAMS] = std::array::from_fn(|i| Dual::var(p[i], i));
            let objective = rules.objective(&rollout(&dual, &inputs, &config), Eval::Softmax(*t));
            close(
                objective.v,
                rules.objective(&signal, Eval::Softmax(*t)),
                F64,
                &format!("{what} dual value"),
            );
            close_all(
                &objective.d,
                &vecf(expected),
                GRAD,
                &format!("{what} gradient at {t}"),
            );
        }
    }
}

#[test]
fn rollout_straight() {
    check_rollout_case("straight");
}

#[test]
fn rollout_curve_with_actors() {
    check_rollout_case("curve_actors");
}

#[test]
fn rollout_red_light() {
    check_rollout_case("red_light");
}

#[test]
fn rollout_lead() {
    check_rollout_case("lead");
}

#[test]
fn rollout_route_end() {
    check_rollout_case("route_end");
}

#[test]
fn rollout_excused_and_padded() {
    check_rollout_case("excused_padded");
}

#[test]
fn rollout_all_excused() {
    check_rollout_case("all_excused");
}

#[test]
fn rollout_from_rest() {
    check_rollout_case("from_rest");
}

// -- optimizer --------------------------------------------------------------------

#[test]
fn seeds_are_the_documented_sequence() {
    let fixture = load("optimizer");
    let config = recorded();
    let seeds = build_seeds(&config);
    let expected = mat(&fixture["seeds"]);
    let got: Vec<Vec<f64>> = seeds.iter().map(|s| s.to_vec()).collect();
    close_rows(
        &got,
        &expected,
        Tol {
            rtol: 1e-12,
            atol: 1e-12,
        },
        "seeds",
    );
    let draw: Vec<Vec<f64>> = sobol::draw(16, 0).iter().map(|p| p.to_vec()).collect();
    // The Python transcription divides by 2^30 as Python floats do; the last
    // bit can differ.
    close_rows(
        &draw,
        &mat(&fixture["sobol"]),
        Tol {
            rtol: 0.0,
            atol: 1e-15,
        },
        "sobol",
    );
    for case in fixture["accel_params"].as_array().unwrap() {
        let got = accel_params(num(&case["accel"]), &config, num(&case["accel0"]));
        close_all(&got, &vecf(&case["params"]), F64, "accel_params");
    }
}

#[test]
fn the_search_is_pythons_given_the_same_seeds() {
    let fixture = load("optimizer");
    let config = recorded();
    let seeds: Vec<Params> = fixture["seeds"]
        .as_array()
        .unwrap()
        .iter()
        .map(params)
        .collect();
    let optimizer = Optimizer::with_seeds(driving(&config), config.clone(), seeds);
    for case in fixture["cases"].as_array().unwrap() {
        let what = format!("{} warm={}", case["case"], !case["warm_start"].is_null());
        let inputs = recorded_inputs(&case["inputs"]);
        let warm = (!case["warm_start"].is_null()).then(|| Plan {
            params: params(&case["warm_start"]),
            envelope: Envelope::Comfort,
        });
        let solution = optimizer.solve(&inputs, warm.as_ref(), None);
        let expected = &case["solution"];
        assert_eq!(
            solution.n_refine_steps as u64,
            expected["n_refine_steps"].as_u64().unwrap(),
            "{what}"
        );
        assert_eq!(
            solution.needs_fallback,
            expected["needs_fallback"].as_bool().unwrap(),
            "{what}"
        );
        assert_eq!(
            solution.imminent_rule.as_deref(),
            expected["imminent_rule"].as_str(),
            "{what}"
        );
        assert_eq!(
            solution.worst_rule.as_deref(),
            expected["worst_rule"].as_str(),
            "{what}"
        );
        close_all(
            &solution.plan.params,
            &vecf(&expected["params"]),
            SOLVE,
            &format!("{what} params"),
        );
        close(
            solution.robustness,
            num(&expected["robustness"]),
            SOLVE,
            &format!("{what} robustness"),
        );
        for (rule, value) in &solution.per_rule {
            close(
                *value,
                num(&expected["per_rule"][rule]),
                SOLVE,
                &format!("{what} {rule}"),
            );
        }
        close_rows(
            &signal_rows(&solution.signal),
            &mat(&expected["signal"]),
            SOLVE,
            &format!("{what} signal"),
        );
        let alternatives: Vec<Vec<f64>> = solution
            .alternatives
            .iter()
            .map(|a| a.params.to_vec())
            .collect();
        close_rows(
            &alternatives,
            &mat(&expected["alternatives"]),
            F64,
            &format!("{what} alternatives"),
        );
    }
}

// -- fixtures the Rust core writes -------------------------------------------------

/// A number as the fixtures write one: infinities and NaN as strings.
fn jnum(x: f64) -> Value {
    if x.is_nan() {
        Value::from("nan")
    } else if x == f64::INFINITY {
        Value::from("inf")
    } else if x == f64::NEG_INFINITY {
        Value::from("-inf")
    } else {
        Value::from(x)
    }
}

fn jvec(xs: &[f64]) -> Value {
    Value::Array(xs.iter().map(|x| jnum(*x)).collect())
}

fn jrows(rows: &[Vec<f64>]) -> Value {
    Value::Array(rows.iter().map(|r| jvec(r)).collect())
}

fn jrules(per_rule: &[(String, f64)]) -> Value {
    Value::Object(
        per_rule
            .iter()
            .map(|(rule, value)| (rule.clone(), jnum(*value)))
            .collect(),
    )
}

fn write(name: &str, fixture: &Value) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    std::fs::write(&path, serde_json::to_string(fixture).unwrap() + "\n").unwrap();
}

/// Rewrite the expectations of the rollout fixtures, of the optimizer's
/// search cases and acceleration parameters, of the policy's steps, of
/// the traffic lights' stops and of the passing obstacles from
/// the Rust core, their inputs, parameters and seeds kept
/// as `gen_golden.py` wrote them. Run by hand, after a change to the rollout
/// those fixtures hold the core to:
///
/// ```sh
/// cargo test --release --test golden -- --ignored rewrite
/// ```
///
/// They no longer hold the core to the Python implementation: its torch
/// package is no longer in the repository, and the rollout's integration
/// has moved on from it -- a step covered at the mean of its speeds, and the
/// acceleration profile clamped between the knots rather than at them
/// (autowarefoundation/autoware_carla_scenario#4269), and a plan's
/// acceleration envelope from a fraction of the comfort bounds to the vehicle's
/// tracking error inside them (#4293). The traffic lights' stops of the
/// perception fixture too: a stop is the ego's front short of its line, no
/// longer a fixed 4 m margin. And the passing fixture's obstacles, shifts
/// and offsets: `collision_free` measures the ego's box to the actors'
/// boxes, no longer the discs round them, and the shift is sized on the
/// same boxes. Every other fixture is still Python's.
#[test]
#[ignore]
fn rewrite_the_rollout_and_search_fixtures() {
    let config = recorded();
    let rules = driving(&config);
    for name in [
        "straight",
        "curve_actors",
        "red_light",
        "lead",
        "route_end",
        "excused_padded",
        "all_excused",
        "from_rest",
    ] {
        let file = format!("rollout_{name}");
        let mut fixture = load(&file);
        let inputs = recorded_inputs(&fixture["inputs"]);
        let temperatures = vecf(&fixture["temperatures"]);
        let gradient_temperatures = vecf(&fixture["gradient_temperatures"]);
        for result in fixture["results"].as_array_mut().unwrap() {
            let p = params(&result["params"]);
            let signal = rollout(&p, &inputs, &config);
            let (positions, headings) = plan_xy(&p, &inputs, &config);
            let per_rule = rules.per_rule(&signal, Eval::Exact);
            let (merit, robustness) = rules.merit_and_robustness(&signal);
            let r = result.as_object_mut().unwrap();
            r.insert("signal".into(), jrows(&signal_rows(&signal)));
            let positions: Vec<Vec<f64>> = positions.iter().map(|p| p.to_vec()).collect();
            r.insert("positions".into(), jrows(&positions));
            r.insert("headings".into(), jvec(&headings));
            r.insert("per_rule".into(), jrules(&per_rule));
            r.insert(
                "per_rule_smooth".into(),
                Value::Array(
                    temperatures
                        .iter()
                        .map(|t| jrules(&rules.per_rule(&signal, Eval::Softmax(*t))))
                        .collect(),
                ),
            );
            r.insert(
                "objective_exact".into(),
                jnum(rules.objective(&signal, Eval::Exact)),
            );
            let smooth: Vec<f64> = temperatures
                .iter()
                .map(|t| rules.objective(&signal, Eval::Softmax(*t)))
                .collect();
            r.insert("objective_smooth".into(), jvec(&smooth));
            r.insert("merit".into(), jnum(merit));
            r.insert("robustness".into(), jnum(robustness));
            r.insert(
                "spec_robustness".into(),
                jnum(rules.spec_robustness(&signal)),
            );
            r.insert(
                "hard_window".into(),
                jnum(rules.hard_window_robustness(&signal, 12).unwrap()),
            );
            r.insert(
                "imminent".into(),
                rules
                    .imminent_hard_violation(&signal, 12)
                    .map_or(Value::Null, Value::from),
            );
            r.insert(
                "worst".into(),
                RuleSet::worst_violated(&per_rule).map_or(Value::Null, Value::from),
            );
            let gradients: Vec<Value> = gradient_temperatures
                .iter()
                .map(|t| {
                    let dual: [Dual<N_PARAMS>; N_PARAMS] =
                        std::array::from_fn(|i| Dual::var(p[i], i));
                    let objective =
                        rules.objective(&rollout(&dual, &inputs, &config), Eval::Softmax(*t));
                    jvec(&objective.d)
                })
                .collect();
            r.insert("gradients".into(), Value::Array(gradients));
        }
        write(&file, &fixture);
    }

    let mut fixture = load("optimizer");
    let seeds: Vec<Params> = fixture["seeds"]
        .as_array()
        .unwrap()
        .iter()
        .map(params)
        .collect();
    let optimizer = Optimizer::with_seeds(driving(&config), config.clone(), seeds);
    for case in fixture["cases"].as_array_mut().unwrap() {
        let inputs = recorded_inputs(&case["inputs"]);
        let warm = (!case["warm_start"].is_null()).then(|| Plan {
            params: params(&case["warm_start"]),
            envelope: Envelope::Comfort,
        });
        let solution = optimizer.solve(&inputs, warm.as_ref(), None);
        let alternatives: Vec<Vec<f64>> = solution
            .alternatives
            .iter()
            .map(|a| a.params.to_vec())
            .collect();
        let per_rule: Vec<(String, f64)> = solution
            .per_rule
            .iter()
            .map(|(rule, value)| (rule.clone(), *value))
            .collect();
        let s = case["solution"].as_object_mut().unwrap();
        s.insert("params".into(), jvec(&solution.plan.params));
        s.insert("signal".into(), jrows(&signal_rows(&solution.signal)));
        s.insert("robustness".into(), jnum(solution.robustness));
        s.insert("per_rule".into(), jrules(&per_rule));
        s.insert("alternatives".into(), jrows(&alternatives));
        s.insert(
            "n_refine_steps".into(),
            Value::from(solution.n_refine_steps as u64),
        );
        s.insert(
            "needs_fallback".into(),
            Value::from(solution.needs_fallback),
        );
        s.insert(
            "imminent_rule".into(),
            solution
                .imminent_rule
                .clone()
                .map_or(Value::Null, Value::from),
        );
        s.insert(
            "worst_rule".into(),
            solution.worst_rule.clone().map_or(Value::Null, Value::from),
        );
    }
    for case in fixture["accel_params"].as_array_mut().unwrap() {
        let got = accel_params(num(&case["accel"]), &config, num(&case["accel0"]));
        case.as_object_mut()
            .unwrap()
            .insert("params".into(), jvec(&got));
    }
    write("optimizer", &fixture);

    // The policy's steps: what each reports and the inputs it solved for.
    let mut fixture = load("policy");
    for sequence in fixture["sequences"].as_array_mut().unwrap() {
        let rules = fixture_rules(&config);
        let mut driver = StlDriver::with_rules(config.clone(), Some(rules), None, None).unwrap();
        for step in sequence["steps"].as_array_mut().unwrap() {
            let input: StepInput = de(&step["input"]);
            let trace = driver.step_traced(&input);
            // The indicator a step commands: a pass whose shift is no lane
            // change (`lane_change_min_m`) commands none.
            step.as_object_mut().unwrap().insert(
                "turn_indicator".into(),
                serde_json::to_value(trace.output.turn_indicator).unwrap(),
            );
            // Only what has moved past the tolerance: the rest stays Python's.
            let scalars = step["scalars"].as_object_mut().unwrap();
            for (key, value) in scalars.iter_mut() {
                let got = jnum(trace.output.scalar(key).unwrap());
                if !within(&got, value, F32) {
                    *value = got;
                }
            }
            if let (Some(inputs), Some(expected)) = (&trace.inputs, step.get_mut("inputs")) {
                let map = fixture_inputs(inputs, expected);
                for (key, value) in expected.as_object_mut().unwrap().iter_mut() {
                    if !within(&map[key], value, F32) {
                        *value = map[key].clone();
                    }
                }
            }
        }
    }
    write("policy", &fixture);

    // The traffic lights' stops: only what has moved past the tolerance.
    let mut fixture = load("perception");
    let station0 = num(&fixture["station0_m"]);
    let mut previous: Option<TrafficLight> = None;
    for case in fixture["lights"].as_array_mut().unwrap() {
        let observation: LightObservation =
            de(&serde_json::json!({"state": case["state"], "distance_m": case["distance_m"]}));
        let anchor: Option<Pose> = (!case["anchor"].is_null()).then(|| de(&case["anchor"]));
        let light = read_traffic_light(
            Some(&observation),
            station0,
            &config,
            num(&case["speed_mps"]),
            num(&case["accel_mps2"]),
            anchor.as_ref(),
            previous.as_ref(),
            None,
        );
        let expected = case["light"].as_object_mut().unwrap();
        for (key, got) in [
            ("stop_station_m", jnum(light.stop_station_m)),
            ("margin_m", jnum(light.margin_m)),
        ] {
            if !within(&got, &expected[key], F32) {
                expected.insert(key.into(), got);
            }
        }
        previous = Some(light);
    }
    write("perception", &fixture);

    // The obstacles' shifts and offsets: sized on the boxes
    // `collision_free` measures, no longer on the discs round them.
    let mut fixture = load("passing");
    let passing = &config.passing;
    let geometry = PassGeometry::new(&config);
    for case in fixture["obstacles"].as_array_mut().unwrap() {
        let Some(obstacle) = passing_case_obstacle(case, &geometry, passing) else {
            continue;
        };
        let shift = pass_shift(&obstacle, &geometry, 0.0, passing);
        let offsets = pass_offsets(
            &vecf(&case["waypoint_stations"]),
            -2.0,
            0.0,
            &obstacle,
            &geometry,
            0.0,
            passing,
        );
        let c = case.as_object_mut().unwrap();
        c.insert("obstacle".into(), serde_json::to_value(&obstacle).unwrap());
        c.insert("shift".into(), jnum(shift));
        c.insert("offsets".into(), jvec(&offsets));
    }
    write("passing", &fixture);
}

// -- frenet, signalling, passing, fallback, road ----------------------------------

#[test]
fn route_tables_and_projections_are_pythons() {
    let fixture = load("frenet");
    for case in fixture["routes"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let route = p3s(&case["route"]);
        let xy: Vec<[f64; 2]> = route.iter().map(|p| [p[0], p[1]]).collect();
        let behind = distance_behind_start(&xy, [0.0, 0.0]);
        close(
            behind,
            num(&case["behind_m"]),
            F64,
            &format!("{name} behind"),
        );
        let table = RouteTable::build(&xy, 1.0, 60.0, behind).unwrap();
        let expected = table_from(&case["table"]);
        close_p2(&table.xy, &expected.xy, F64, &format!("{name} xy"));
        close_p2(
            &table.tangent,
            &expected.tangent,
            F64,
            &format!("{name} tangent"),
        );
        close_all(
            &table.curvature,
            &expected.curvature,
            F64,
            &format!("{name} curvature"),
        );
        close(
            table.published_length_m,
            expected.published_length_m,
            F64,
            &format!("{name} published"),
        );
        close(
            table.route_start_m,
            expected.route_start_m,
            F64,
            &format!("{name} start"),
        );
        let stations = vecf(&case["stations"]);
        let offsets = vecf(&case["offsets"]);
        for (i, p) in p2s(&case["points"]).iter().enumerate() {
            let (s, d) = table.project(*p);
            close(s, stations[i], F64, &format!("{name} station {i}"));
            close(d, offsets[i], F64, &format!("{name} offset {i}"));
        }
        let qs = vecf(&case["query_s"]);
        let qd = vecf(&case["query_d"]);
        let qxy = p2s(&case["query_xy"]);
        let qt = p2s(&case["query_tangent"]);
        for i in 0..qs.len() {
            let (p, t) = table.frenet_to_xy(qs[i], qd[i]);
            close_p2(
                &[p, t],
                &[qxy[i], qt[i]],
                F64,
                &format!("{name} frenet_to_xy {i}"),
            );
        }
        let scalar = shift_route(&route, &vec![1.25; route.len()]);
        close_rows(
            &scalar.iter().map(|p| p.to_vec()).collect::<Vec<_>>(),
            &mat(&case["shift_scalar"]),
            F64,
            &format!("{name} shift"),
        );
        let shifted = shift_route(&route, &vecf(&case["shift_offsets"]));
        close_rows(
            &shifted.iter().map(|p| p.to_vec()).collect::<Vec<_>>(),
            &mat(&case["shift_array"]),
            F64,
            &format!("{name} shift array"),
        );
    }
}

fn indicator(name: &str) -> TurnIndicator {
    de(&Value::from(name))
}

#[test]
fn indicators_are_pythons() {
    let fixture = load("signalling");
    let config = recorded();
    let rules = RuleSet::new(
        build_signalling_rules(&config).unwrap(),
        &SIGNALLING_COLUMNS,
    )
    .unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let route: Vec<[f64; 2]> = p3s(&case["route"]).iter().map(|p| [p[0], p[1]]).collect();
        close_all(
            &swing_ahead_deg(&route, &config.signalling),
            &vecf(&case["swing_deg"]),
            F64,
            &format!("{name} swing"),
        );
        let lit = indicator(case["lit"].as_str().unwrap());
        let (wanted, scores) = choose_indicator(&rules, &route, lit, 0.0, None, &config.signalling);
        assert_eq!(
            wanted,
            indicator(case["wanted"].as_str().unwrap()),
            "{name} lit {lit:?}"
        );
        assert_eq!(
            indicator_command(wanted, lit),
            indicator(case["command"].as_str().unwrap()),
            "{name}"
        );
        for (candidate, score) in scores {
            let key = serde_json::to_value(candidate).unwrap();
            close(
                score,
                num(&case["scores"][key.as_str().unwrap()]),
                F32,
                &format!("{name} {candidate:?}"),
            );
        }
    }
}

/// The obstacle [`find_stopped_obstacle`] finds in one of the passing
/// fixture's cases.
fn passing_case_obstacle(
    case: &Value,
    geometry: &PassGeometry,
    passing: &stl_driver_core::passing::Passing,
) -> Option<Obstacle> {
    let route: Vec<[f64; 2]> = p3s(&case["route"]).iter().map(|p| [p[0], p[1]]).collect();
    let table = RouteTable::build(&route, 1.0, 60.0, 0.0).unwrap();
    let actors: Vec<VehicleBox> = case["actors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            let c = vecf(&a["centre"]);
            let h = vecf(&a["heading"]);
            VehicleBox {
                centre: [c[0], c[1]],
                heading: [h[0], h[1]],
                speed_mps: num(&a["speed_mps"]),
                length_m: num(&a["length_m"]),
                width_m: num(&a["width_m"]),
                heading_unknown: false,
                kind: stl_driver_core::road_users::RoadUserKind::Vehicle,
            }
        })
        .collect();
    let station0 = num(&case["station0_m"]);
    find_stopped_obstacle(&actors, &table, station0, 0.0, false, geometry, passing)
}

#[test]
fn passing_is_pythons() {
    let fixture = load("passing");
    let config = recorded();
    let passing = &config.passing;
    let geometry = PassGeometry::new(&config);
    for case in fixture["obstacles"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let obstacle = passing_case_obstacle(case, &geometry, passing);
        if case["obstacle"].is_null() {
            assert!(obstacle.is_none(), "{name}: {obstacle:?}");
            continue;
        }
        let obstacle = obstacle.unwrap_or_else(|| panic!("{name}: no obstacle"));
        let expected: Obstacle = de(&case["obstacle"]);
        same_value(
            &serde_json::to_value(&obstacle).unwrap(),
            &serde_json::to_value(expected).unwrap(),
            F64,
            name,
        );
        assert_eq!(
            is_parked(&obstacle, &geometry, passing),
            case["parked"].as_bool().unwrap(),
            "{name}"
        );
        close(
            pass_shift(&obstacle, &geometry, 0.0, passing),
            num(&case["shift"]),
            F64,
            &format!("{name} shift"),
        );
        let offsets = pass_offsets(
            &vecf(&case["waypoint_stations"]),
            -2.0,
            0.0,
            &obstacle,
            &geometry,
            0.0,
            passing,
        );
        close_all(
            &offsets,
            &vecf(&case["offsets"]),
            F64,
            &format!("{name} offsets"),
        );
    }
    let rules = RuleSet::new(
        build_passing_rules(&config).unwrap(),
        &stl_driver_core::passing::PASSING_COLUMNS,
    )
    .unwrap();
    for case in fixture["histories"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let passing_now = case["passing_now"].as_bool().unwrap();
        let mut history = PassingHistory::default();
        for (k, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let now = num(&step["now"]);
            let e = step["entry"].as_array().unwrap();
            history.record(
                now,
                e[0].as_bool().unwrap(),
                e[1].as_bool().unwrap(),
                e[2].as_bool().unwrap(),
                passing.wait_s,
            );
            let (go, (stay_score, go_score)) =
                choose_pass(&rules, &history, now, passing_now, passing);
            let what = format!("{name} passing={passing_now} step {k}");
            assert_eq!(go, step["go"].as_bool().unwrap(), "{what}");
            close(
                stay_score,
                num(&step["stay_score"]),
                F32,
                &format!("{what} stay"),
            );
            close(go_score, num(&step["go_score"]), F32, &format!("{what} go"));
        }
    }
}

#[test]
fn fallback_plans_are_pythons() {
    let fixture = load("fallback");
    let config = recorded();
    for case in fixture["hold"].as_array().unwrap() {
        let plan = hold_plan(1_000_000, num(&case["speed"]), &config);
        close_rows(&plan_rows(&plan), &mat(&case["plan"]), F64, "hold");
    }
    for case in fixture["brake_straight"].as_array().unwrap() {
        let plan = emergency_brake_plan(5, num(&case["speed"]), &config, None, 0.0, 0.0);
        close_rows(
            &plan_rows(&plan),
            &mat(&case["plan"]),
            F64,
            "brake straight",
        );
    }
    let table = table_from(&fixture["table"]);
    for case in fixture["brake_route"].as_array().unwrap() {
        let plan = emergency_brake_plan(
            5,
            num(&case["speed"]),
            &config,
            Some(&table),
            num(&case["station0"]),
            num(&case["offset0"]),
        );
        close_rows(
            &plan_rows(&plan),
            &mat(&case["plan"]),
            F64,
            "brake along the route",
        );
    }
}

#[test]
fn road_offsets_are_pythons() {
    let fixture = load("road");
    for (k, case) in fixture["cases"].as_array().unwrap().iter().enumerate() {
        let route = p3s(&case["route"]);
        let anchor: Pose = de(&case["anchor"]);
        let left = vecf(&case["left"]);
        let right = vecf(&case["right"]);
        let mut road = PrecomputedExtents {
            left: &left,
            right: &right,
        };
        let offsets = offsets_on_road(
            &route,
            &anchor,
            &vecf(&case["asked"]),
            &mut road,
            1.0,
            0.15,
            20.0,
            2.5,
        )
        .unwrap();
        close_all(&offsets, &vecf(&case["offsets"]), F64, &format!("road {k}"));
    }
}

// -- perception -------------------------------------------------------------------

#[test]
fn forecasts_are_pythons() {
    let fixture = load("perception");
    let config = recorded();
    for (k, case) in fixture["cases"].as_array().unwrap().iter().enumerate() {
        let anchor: Pose = de(&case["anchor"]);
        let route: Vec<[f64; 2]> = p3s(&case["route"]).iter().map(|p| [p[0], p[1]]).collect();
        let velocity_limit =
            (!case["velocity_limit_mps"].is_null()).then(|| num(&case["velocity_limit_mps"]));
        let table = RouteTable::build(
            &route,
            config.route_table_ds_m,
            config.route_table_length_m(velocity_limit),
            distance_behind_start(&route, [0.0, 0.0]),
        )
        .unwrap();
        let (station0, offset0) = table.project([0.0, 0.0]);
        close(station0, num(&case["station0_m"]), F64, "station0");
        close(offset0, num(&case["offset0_m"]), F64, "offset0");
        let actors: Vec<Actor> = de(&case["actors"]);
        let forecast = forecast_actors(&actors, &anchor, &table, station0, &config, velocity_limit);
        let expected = &case["forecast"];
        let what = format!("case {k}");
        assert_eq!(
            forecast.n_actors as u64,
            expected["n_actors"].as_u64().unwrap(),
            "{what}"
        );
        close_all(
            &forecast.radii,
            &vecf(&expected["radii"]),
            F64,
            &format!("{what} radii"),
        );
        for (t, row) in expected["centres"].as_array().unwrap().iter().enumerate() {
            close_p2(
                &forecast.centres[t],
                &p2s(row),
                F64,
                &format!("{what} centres at {t}"),
            );
        }
        close_all(
            &forecast.lead_station_m,
            &vecf(&expected["lead_station_m"]),
            F64,
            &format!("{what} lead"),
        );
        close_all(
            &forecast.lead_speed_mps,
            &vecf(&expected["lead_speed_mps"]),
            F64,
            &format!("{what} lead speed"),
        );
        let (centres, radii) = pad_actor_discs(&forecast.centres, &forecast.radii, 8);
        close_all(
            &radii,
            &vecf(&case["padded_radii"]),
            F64,
            &format!("{what} padded radii"),
        );
        for (t, row) in case["padded_centres"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            close_p2(
                &centres[t],
                &p2s(row),
                F64,
                &format!("{what} padded at {t}"),
            );
        }
        let aside = standing_aside(&centres, &radii, &table, station0, &config.limits);
        close_all(
            &aside,
            &vecf(&case["standing_aside"]),
            F64,
            &format!("{what} standing aside"),
        );
    }
    for case in fixture["footprints"].as_array().unwrap() {
        let (offsets, radius) = footprint_discs(
            num(&case["length"]),
            num(&case["width"]),
            num(&case["inflation"]),
        );
        close_all(&offsets, &vecf(&case["offsets"]), F64, "footprint offsets");
        close(radius, num(&case["radius"]), F64, "footprint radius");
    }
    let station0 = num(&fixture["station0_m"]);
    let mut previous: Option<TrafficLight> = None;
    for (k, case) in fixture["lights"].as_array().unwrap().iter().enumerate() {
        let observation: LightObservation =
            de(&serde_json::json!({"state": case["state"], "distance_m": case["distance_m"]}));
        let anchor: Option<Pose> = (!case["anchor"].is_null()).then(|| de(&case["anchor"]));
        assert_eq!(
            light_requires_stop(
                Some(&observation),
                &config.limits,
                num(&case["speed_mps"]),
                num(&case["accel_mps2"]),
                None,
            ),
            case["requires_stop"].as_bool().unwrap(),
            "light {k}"
        );
        let light = read_traffic_light(
            Some(&observation),
            station0,
            &config,
            num(&case["speed_mps"]),
            num(&case["accel_mps2"]),
            anchor.as_ref(),
            previous.as_ref(),
            None,
        );
        let expected = &case["light"];
        // Python keeps a held line's station as the float32 it was read at.
        close(
            light.stop_station_m,
            num(&expected["stop_station_m"]),
            F32,
            &format!("light {k} station"),
        );
        assert_eq!(
            light.active,
            expected["active"].as_bool().unwrap(),
            "light {k}"
        );
        close(
            light.margin_m,
            num(&expected["margin_m"]),
            F32,
            &format!("light {k} margin"),
        );
        match (light.line_xy, expected["line_xy"].is_null()) {
            (None, true) => {}
            (Some(xy), false) => close_all(
                &xy,
                &vecf(&expected["line_xy"]),
                F32,
                &format!("light {k} line"),
            ),
            other => panic!("light {k}: {other:?}"),
        }
        previous = Some(light);
    }
}

// -- the policy step --------------------------------------------------------------

/// Fields of `RolloutInputs`, as the fixture spells them, for comparison.
fn compare_inputs(rust: &RolloutInputs, python: &Value, what: &str) {
    let map = fixture_inputs(rust, python);
    for (key, expected) in python.as_object().unwrap() {
        same_value(&map[key], expected, F32, &format!("{what}.{key}"));
    }
}

/// Whether JSON values are equal, numbers to within `tol` (as `same_value`
/// asserts).
fn within(rust: &Value, python: &Value, tol: Tol) -> bool {
    match (rust, python) {
        _ if rust == python => true,
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && b.iter()
                    .all(|(k, y)| a.get(k).is_some_and(|x| within(x, y, tol)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| within(x, y, tol))
        }
        (Value::Number(_), Value::Number(_)) => {
            let (x, y) = (num(rust), num(python));
            (x - y).abs() <= tol.atol + tol.rtol * y.abs()
        }
        _ => rust == python,
    }
}

/// *rust* as a policy fixture holds a step's inputs (*python*).
fn fixture_inputs(rust: &RolloutInputs, python: &Value) -> serde_json::Map<String, Value> {
    let mut rust = serde_json::to_value(rust).unwrap();
    let n = python["n_forecast_discs"].as_u64().unwrap() as usize;
    // The fixture keeps the discs that are real, not the padding.
    let map = rust.as_object_mut().unwrap();
    let centres: Vec<Value> = map["actor_centres"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Value::Array(row.as_array().unwrap()[..n].to_vec()))
        .collect();
    map.insert("actor_centres".into(), Value::Array(centres));
    let radii = map["actor_radii"].as_array().unwrap()[..n].to_vec();
    map.insert("actor_radii".into(), Value::Array(radii));
    // The fixture predates the roles: `actor_excused` is 1 for a disc aside.
    let roles = map.remove("actor_role").unwrap_or_default();
    let excused = (0..n)
        .map(|k| Value::from(f64::from(u8::from(roles.get(k) == Some(&"aside".into())))))
        .collect();
    map.insert("actor_excused".into(), Value::Array(excused));
    map.clone()
}

#[test]
fn policy_steps_are_pythons() {
    let fixture = load("policy");
    for sequence in fixture["sequences"].as_array().unwrap() {
        let name = sequence["name"].as_str().unwrap();
        let config = recorded();
        let rules = fixture_rules(&config);
        let mut driver = StlDriver::with_rules(config, Some(rules), None, None).unwrap();
        for (k, step) in sequence["steps"].as_array().unwrap().iter().enumerate() {
            let what = format!("{name} step {k}");
            let input: StepInput = de(&step["input"]);
            let trace = driver.step_traced(&input);
            let output = &trace.output;
            for (key, expected) in step["scalars"].as_object().unwrap() {
                let got = output
                    .scalar(key)
                    .unwrap_or_else(|| panic!("{what}: no {key}"));
                close(got, num(expected), F32, &format!("{what} {key}"));
            }
            let names: Vec<&str> = output
                .debug_scalars
                .iter()
                .map(|(n, _)| n.as_str())
                .collect();
            let mut expected_names: Vec<&str> = step["scalar_names"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_str().unwrap())
                .collect();
            let mut sorted = names.clone();
            sorted.sort();
            expected_names.sort();
            // Which rule summoned the fallback, and whether the plan brakes
            // beyond comfort instead, is plan-dependent; the rest is not.
            // `stop_line_active` and `crosswalk_active` the fixtures
            // predate, as they do the rules.
            let plan_dependent = |n: &&str| {
                n.starts_with("stl_fallback_rule_")
                    || *n == "stl_beyond_comfort"
                    || *n == "stop_line_active"
                    || *n == "crosswalk_active"
            };
            sorted.retain(|n| !plan_dependent(n));
            expected_names.retain(|n| !plan_dependent(n));
            assert_eq!(sorted, expected_names, "{what}: scalar names");
            assert_eq!(
                output.turn_indicator,
                indicator(step["turn_indicator"].as_str().unwrap()),
                "{what}"
            );
            assert_eq!(
                trace.inputs.is_some(),
                step["solved"].as_bool().unwrap(),
                "{what}"
            );
            if let (Some(inputs), Some(expected)) = (&trace.inputs, step.get("inputs")) {
                compare_inputs(inputs, expected, &what);
            }
        }
    }
}
