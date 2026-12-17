//! The preview mirrors three things of the framework's; these fail when one
//! of them moves without the preview (README.md, "Keeping in step").

use acs_preview::scenario::primitives::{
    SUPPORTED_ACTIONS, SUPPORTED_CONDITIONS, UNSUPPORTED_ACTIONS, UNSUPPORTED_CONDITIONS,
};
use acs_preview::stl::config::StlConfig;
use acs_preview::stl::rollout::{col, Signal};
use acs_preview::stl::rules::RuleSet;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

const CRATE: &str = env!("CARGO_MANIFEST_DIR");

fn repo(path: &str) -> String {
    format!("{CRATE}/../../{path}")
}

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// mini-carla: the library the preview runs is the release the framework
/// pins. Compared once the preview depends on a release (a `tag` in
/// Cargo.toml, `?tag=` in Cargo.lock): until upstream releases the library
/// the preview builds on a commit (`rev`) and the versions are only reported.
#[test]
fn the_mini_carla_library_is_the_pinned_release() {
    let pyproject = read(&repo("autoware_carla_scenario/pyproject.toml"));
    let pinned = pyproject
        .lines()
        .find_map(|l| {
            let rest = l.trim().strip_prefix("\"mini-carla==")?;
            Some(
                rest.split(|c: char| !(c.is_ascii_digit() || c == '.'))
                    .next()?
                    .to_string(),
            )
        })
        .expect("no mini-carla pin in autoware_carla_scenario/pyproject.toml");
    let lock = read(&format!("{CRATE}/Cargo.lock"));
    let entry = lock
        .split("[[package]]")
        .find(|p| p.contains("name = \"mini-carla\""))
        .expect("no mini-carla in web_editor/preview/Cargo.lock");
    let field = |key: &str| {
        entry
            .lines()
            .find_map(|l| {
                l.trim()
                    .strip_prefix(key)?
                    .trim()
                    .strip_prefix("= \"")?
                    .strip_suffix('"')
            })
            .unwrap_or_default()
            .to_string()
    };
    let (version, source) = (field("version"), field("source"));
    if !source.contains("?tag=") {
        eprintln!(
            "mini-carla {version} from an unreleased commit ({source}); the framework pins {pinned}. \
             Not compared until the preview depends on a release."
        );
        return;
    }
    assert_eq!(
        pinned, version,
        "the framework pins mini-carla {pinned} but the preview runs {version}: \
         move the `mini-carla` dependency in web_editor/preview/Cargo.toml to the tag of {pinned}"
    );
}

/// STL driver: the sources the port follows are the ones it was checked against.
#[test]
fn the_stl_driver_sources_are_the_ones_ported() {
    let recorded: Value = serde_json::from_str(&read(&format!(
        "{CRATE}/tests/fixtures/stl_source_hash.json"
    )))
    .unwrap();
    for (path, hash) in recorded.as_object().unwrap() {
        let digest = Sha256::digest(std::fs::read(repo(path)).unwrap());
        let now: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hash.as_str().unwrap(),
            now,
            "{path}: stl_driver changed: re-check the port and regenerate the golden \
             (web_editor/preview/tests/gen_stl_golden.py)"
        );
    }
}

/// STL driver: the port's rules give the Python rules' robustness.
#[test]
fn the_rules_match_the_python_driver() {
    let golden: Value =
        serde_json::from_str(&read(&format!("{CRATE}/tests/fixtures/stl_golden.json"))).unwrap();
    let columns = golden["columns"].as_object().unwrap();
    let ours = [
        ("SPEED", col::SPEED),
        ("ACCEL", col::ACCEL),
        ("JERK", col::JERK),
        ("LATERAL_OFFSET", col::LATERAL_OFFSET),
        ("LATERAL_ACCEL", col::LATERAL_ACCEL),
        ("CLEARANCE", col::CLEARANCE),
        ("HEADWAY_SLACK", col::HEADWAY_SLACK),
        ("STOP_SLACK", col::STOP_SLACK),
        ("LIGHT_GATE", col::LIGHT_GATE),
        ("ROUTE_SLACK", col::ROUTE_SLACK),
        ("PROGRESS_SLACK", col::PROGRESS_SLACK),
        ("SPEED_HEADROOM", col::SPEED_HEADROOM),
        ("OBSTRUCTION", col::OBSTRUCTION),
        ("ROUTE_END_SLACK", col::ROUTE_END_SLACK),
    ];
    assert_eq!(columns.len(), ours.len(), "the signal's columns changed");
    for (name, index) in ours {
        assert_eq!(columns[name].as_u64(), Some(index as u64), "column {name}");
    }
    let rules = RuleSet::new(&StlConfig::default());
    let expected = golden["rules"].as_array().unwrap();
    assert_eq!(
        rules.rules.len(),
        expected.len(),
        "the number of rules changed"
    );
    for (r, e) in rules.rules.iter().zip(expected) {
        assert_eq!(r.name, e["name"].as_str().unwrap());
        assert!(
            (r.weight - e["weight"].as_f64().unwrap()).abs() < 1e-9,
            "{} weight",
            r.name
        );
        assert!(
            (r.margin - e["margin"].as_f64().unwrap()).abs() < 1e-9,
            "{} margin",
            r.name
        );
        assert_eq!(r.hard, e["hard"].as_bool().unwrap(), "{} hard", r.name);
    }
    let window = golden["hard_window_steps"].as_u64().unwrap() as usize;
    let config = StlConfig::default();
    assert_eq!(
        config
            .horizon
            .rows_within(config.optimizer.fallback_window_s),
        window
    );
    for (k, case) in golden["cases"].as_array().unwrap().iter().enumerate() {
        let signal: Signal = case["signal"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let mut r = [0.0; col::N_COLUMNS];
                for (i, v) in row.as_array().unwrap().iter().enumerate() {
                    r[i] = v.as_f64().unwrap();
                }
                r
            })
            .collect();
        for (name, value) in rules.per_rule(&signal) {
            let want = case["per_rule"][name].as_f64().unwrap();
            assert!(
                (value - want).abs() < 1e-4,
                "case {k}, {name}: port {value}, python {want}"
            );
        }
        let hw = rules.hard_window_robustness(&signal, window);
        let want = case["hard_window_robustness"].as_f64().unwrap();
        assert!(
            (hw - want).abs() < 1e-4,
            "case {k}, hard window: port {hw}, python {want}"
        );
    }
}

/// The framework's action and condition types: the editor schema's, and the
/// registry's own (read with a scan for `ActionSpec(type_id="...")`).
fn framework_types() -> (BTreeSet<String>, BTreeSet<String>) {
    let (mut actions, mut conditions) = (BTreeSet::new(), BTreeSet::new());
    let registry = read(&repo(
        "autoware_carla_scenario/src/autoware_carla_scenario/authoring/registry.py",
    ));
    for (marker, into) in [
        ("ActionSpec(", &mut actions),
        ("ConditionSpec(", &mut conditions),
    ] {
        for part in registry.split(marker).skip(1) {
            let head = part.trim_start();
            if let Some(rest) = head.strip_prefix("type_id=\"") {
                into.insert(rest.split('"').next().unwrap().to_string());
            }
        }
    }
    if let Ok(text) =
        std::fs::read_to_string(repo("web_editor/app/src/generated/editor_schema.json"))
    {
        let schema: Value = serde_json::from_str(&text).unwrap();
        for (key, into) in [("actions", &mut actions), ("conditions", &mut conditions)] {
            for spec in schema[key].as_array().unwrap() {
                into.insert(spec["type_id"].as_str().unwrap().to_string());
            }
        }
    }
    (actions, conditions)
}

/// Primitives: every type is simulated or knowingly not.
#[test]
fn every_primitive_is_classified() {
    let (actions, conditions) = framework_types();
    assert!(
        actions.len() > 20 && conditions.len() > 20,
        "found too few types: the scan is broken"
    );
    for (kind, found, supported, unsupported) in [
        ("action", &actions, SUPPORTED_ACTIONS, UNSUPPORTED_ACTIONS),
        (
            "condition",
            &conditions,
            SUPPORTED_CONDITIONS,
            UNSUPPORTED_CONDITIONS,
        ),
    ] {
        for t in found {
            let s = supported.contains(&t.as_str());
            let u = unsupported.contains(&t.as_str());
            assert!(
                s || u,
                "{kind} '{t}' is new in the framework: simulate it in src/scenario/ or add it to \
                 UNSUPPORTED_{}S in src/scenario/primitives.rs",
                kind.to_uppercase()
            );
            assert!(!(s && u), "{kind} '{t}' is both supported and unsupported");
        }
        for t in supported.iter().chain(unsupported) {
            assert!(
                found.contains(*t),
                "{kind} '{t}' is no longer in the framework: drop it"
            );
        }
    }
}
