//! The whole preview on the real map: the nishishinjuku OpenDRIVE, the
//! lanelets of the ego's route (tests/fixtures/nishishinjuku_route.json)
//! and the editor's starter scenario (a cut-in).

use acs_preview::Preview;
use serde_json::{json, Value};

fn xodr() -> String {
    std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/nishishinjuku_carla.xodr"
    ))
    .unwrap()
}

fn fixture(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn input(document: Value) -> String {
    let lanelets = fixture("nishishinjuku_route.json")["lanelets"].clone();
    json!({"document": document, "lanelets": lanelets, "dt": 0.05, "seed": 0}).to_string()
}

fn run_to_end(preview: &mut Preview) -> Vec<Value> {
    let mut frames = vec![];
    for _ in 0..2000 {
        let f = serde_json::to_value(preview.step_frame(1).unwrap()).unwrap();
        let done = !f["verdict"].is_null();
        frames.push(f);
        if done {
            break;
        }
    }
    frames
}

fn actor<'a>(frame: &'a Value, id: &str) -> &'a Value {
    frame["actors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["id"] == id)
        .unwrap()
}

/// Every key of DESIGN.md's Frame, with its type.
fn assert_frame_shape(f: &Value) {
    assert!(f["t"].is_f64() && f["tick"].is_u64());
    for a in f["actors"].as_array().unwrap() {
        for k in ["x", "y", "z", "yaw", "speed", "length", "width"] {
            assert!(a[k].is_number(), "actor {k}: {a}");
        }
        assert!(a["id"].is_string() && a["kind"].is_string() && a["spawned"].is_boolean());
    }
    assert!(!f["lights"].as_array().unwrap().is_empty());
    for l in f["lights"].as_array().unwrap() {
        assert!(l["id"].is_u64() && l["x"].is_number() && l["y"].is_number());
        assert!(
            ["Red", "Yellow", "Green", "Off", "Unknown"].contains(&l["state"].as_str().unwrap())
        );
    }
    for v in f["actions"].as_object().unwrap().values() {
        assert!(["waiting", "running", "done", "skipped"].contains(&v.as_str().unwrap()));
    }
    assert!(f["conditions"]
        .as_object()
        .unwrap()
        .values()
        .all(Value::is_boolean));
    let v = &f["verdict"];
    assert!(
        v.is_null()
            || (["pass", "fail"].contains(&v["result"].as_str().unwrap())
                && v["reason"].is_string()
                && v["t"].is_number())
    );
    assert!(f["ego_plan"]
        .as_array()
        .unwrap()
        .iter()
        .all(|p| p.as_array().unwrap().len() == 2));
    assert!(f["stl"].as_object().unwrap().values().all(Value::is_number));
    assert!(f["unsupported"].is_array() && f["warnings"].is_array());
}

#[test]
fn the_starter_scenario_runs_on_nishishinjuku() {
    let mut preview = Preview::from_xodr(&xodr()).unwrap();
    let geometry: Value = serde_json::from_str(&preview.map_geometry()).unwrap();
    assert!(geometry["lanes"].as_array().unwrap().len() > 100);
    let doc = fixture("starter.json");
    preview.load_input(&input(doc)).unwrap();
    let first = serde_json::to_value(preview.current_frame().unwrap()).unwrap();
    let frames = run_to_end(&mut preview);
    let last = frames.last().unwrap();
    for f in frames.iter().step_by(37) {
        assert_frame_shape(f);
    }
    assert_frame_shape(last);
    eprintln!(
        "sample frame (t = 2.5 s): {}",
        serde_json::to_string(&frames[49]).unwrap()
    );
    eprintln!(
        "last frame: verdict {} at t = {}",
        last["verdict"], last["t"]
    );
    eprintln!(
        "warnings {} unsupported {}",
        last["warnings"], last["unsupported"]
    );

    // The ego drives its route towards the goal (lanelet 141).
    let start = actor(&first, "ego");
    let end = actor(last, "ego");
    let goal = [-134.928, -276.879];
    let dist =
        |a: &Value| (a["x"].as_f64().unwrap() - goal[0]).hypot(a["y"].as_f64().unwrap() - goal[1]);
    eprintln!("ego to goal: {:.1} m -> {:.1} m", dist(start), dist(end));
    assert!(dist(end) < dist(start) - 50.0, "the ego did not progress");
    assert!(frames
        .iter()
        .any(|f| actor(f, "ego")["speed"].as_f64().unwrap() > 3.0));

    // The NPC moves along the road: it stays on the drivable lanes.
    let n0 = actor(&first, "npc1");
    let n1 = actor(last, "npc1");
    let moved = (n1["x"].as_f64().unwrap() - n0["x"].as_f64().unwrap())
        .hypot(n1["y"].as_f64().unwrap() - n0["y"].as_f64().unwrap());
    assert!(moved > 30.0, "npc1 moved {moved} m");
    for f in &frames {
        for a in f["actors"].as_array().unwrap() {
            assert!(a["z"].as_f64().unwrap() > -20.0 && a["z"].as_f64().unwrap() < 10.0);
        }
    }

    // NPC1 holds at the red of its light (lanelet 188 ends at y = -227.76;
    // its group turns it green only after a minute) rather than running it.
    for f in &frames {
        let y = actor(f, "npc1")["y"].as_f64().unwrap();
        assert!(
            y > -227.0,
            "npc1 ran its red light at t = {}: y = {y}",
            f["t"]
        );
    }
    assert!(actor(last, "npc1")["speed"].as_f64().unwrap() < 0.1);

    // The verdict and the cut-in.  The ego closes on the waiting NPC1, so the
    // trigger fires -- but on lanelet 188, which has no left neighbour in the
    // routing graph: the lane change is refused with a warning, and the run
    // ends on its timeout (the starter's design, not the preview's).
    assert!(frames.iter().any(|f| f["actions"]["a_18a7a0d3"] == "done"));
    assert!(frames
        .iter()
        .any(|f| f["warnings"].as_array().unwrap().iter().any(|w| w
            .as_str()
            .unwrap()
            .contains("lanelet 188 has no lane on that side"))));
    assert_eq!(last["verdict"]["result"], "fail");
    assert!(!last["verdict"].is_null());
    assert!(last["conditions"].get("p_199c018b").is_some());
    assert!(last["actions"].get("a_18a7a0d3").is_some());
}

#[test]
fn the_same_input_gives_the_same_frames() {
    let mut preview = Preview::from_xodr(&xodr()).unwrap();
    let doc = fixture("starter.json");
    preview.load_input(&input(doc.clone())).unwrap();
    let a = run_to_end(&mut preview);
    preview.reset_sim();
    let b = run_to_end(&mut preview);
    preview.load_input(&input(doc)).unwrap();
    let c = run_to_end(&mut preview);
    assert_eq!(a, b);
    assert_eq!(a, c);
}

#[test]
fn a_bad_map_and_a_bad_input_are_errors() {
    assert!(Preview::from_xodr("<not a map").is_err());
    let mut preview = Preview::from_xodr(&xodr()).unwrap();
    assert!(preview.load_input("{}").is_err());
    assert!(preview.step_frame(1).is_err());
}

fn entity(id: &str, kind: &str, lanelet: i64, s: f64, kmh: f64) -> Value {
    json!({"id": id, "kind": kind, "initial_speed_kmh": kmh, "enabled": true,
           "spawn": {"mode": "fixed", "lanelet_id": lanelet, "s": {"mode": "fixed", "value": s}, "t": 0.0, "heading": 0.0, "hidden": false},
           "goal": if kind == "ego" { json!({"mode": "fixed", "lanelet_id": 141, "s": 20.0}) } else { Value::Null }})
}

#[test]
fn a_lane_change_and_a_set_speed_pass_the_run() {
    let doc = json!({
        "timeout_seconds": 20.0,
        "entities": [entity("ego", "ego", 183, 30.0, 20.0), entity("npc1", "vehicle", 184, 5.0, 30.0)],
        "actions": [
            {"id": "go", "type": "set_speed", "actor": "npc1", "params": {"target_speed_kmh": 40.0, "rate_kmh_s": 10.0},
             "trigger": null, "once": true, "enabled": true},
            {"id": "cut", "type": "lane_change", "actor": "npc1", "params": {"direction": "left", "start_after_m": 0.0, "lane_change_length_m": 20.0},
             "trigger": {"id": "t1", "type": "entity_distance", "params": {"source": "npc1", "target": "ego", "rule": "less_than",
                          "distance": -8.0, "distance_type": "LONGITUDINAL", "signed": true}, "children": []},
             "once": true, "enabled": true},
            {"id": "warp", "type": "teleport", "actor": "npc1", "params": {}, "trigger": null, "once": true, "enabled": true}
        ],
        "assertions": {
            "pass": [{"id": "done", "type": "action_state", "params": {"action": "cut", "state": "completeState"}}],
            "fail": [{"id": "crash", "type": "collision", "params": {}}]
        }
    });
    let mut preview = Preview::from_xodr(&xodr()).unwrap();
    preview.load_input(&input(doc)).unwrap();
    let frames = run_to_end(&mut preview);
    let last = frames.last().unwrap();
    eprintln!("verdict {} warnings {}", last["verdict"], last["warnings"]);
    assert_eq!(last["verdict"]["result"], "pass", "{}", last["verdict"]);
    assert_eq!(last["verdict"]["reason"], "done");
    assert_eq!(last["actions"]["cut"], "done");
    assert_eq!(last["actions"]["warp"], "skipped");
    assert_eq!(last["unsupported"], json!(["teleport"]));
    // npc1 ends in the ego's lane (lanelet 183's line, x about 3 m west of 184's).
    assert!(frames
        .iter()
        .any(|f| actor(f, "npc1")["speed"].as_f64().unwrap() > 10.0));
    let n = actor(last, "npc1");
    let (x, y) = (n["x"].as_f64().unwrap(), n["y"].as_f64().unwrap());
    let e = actor(last, "ego");
    assert!(y < e["y"].as_f64().unwrap(), "npc1 is ahead of the ego");
    // Lanelet 183's centre line runs from (-105.15, -115.17) to (-120.32, -197.46).
    let u = (y + 115.17) / (-197.46 + 115.17);
    let x183 = -105.15 + u * (-120.32 + 105.15);
    assert!(
        (x - x183).abs() < 0.8,
        "npc1 is {:.2} m off lanelet 183",
        x - x183
    );
}

#[test]
fn the_ego_stops_at_a_red_light() {
    let doc = json!({
        "timeout_seconds": 35.0,
        "entities": [entity("ego", "ego", 183, 20.0, 25.0)],
        "actions": [{"id": "red", "type": "traffic_signal", "params": {"state": "Red", "target": "ids", "lanelet2_traffic_light_ids": [1415], "freeze": true},
                     "trigger": null, "once": true, "enabled": true}],
        "assertions": {"pass": [{"id": "stopped", "type": "standstill", "params": {"entity": "ego", "duration": 3.0, "speed_threshold": 0.1}}], "fail": []}
    });
    let mut preview = Preview::from_xodr(&xodr()).unwrap();
    preview.load_input(&input(doc)).unwrap();
    let frames = run_to_end(&mut preview);
    let last = frames.last().unwrap();
    assert_eq!(last["verdict"]["result"], "pass", "{}", last["verdict"]);
    // Stopped before the stop line (lanelet 187 ends at y = -227.25).
    let y = actor(last, "ego")["y"].as_f64().unwrap();
    assert!(
        y > -227.25 + 2.0 && y < -215.0,
        "the ego stopped at y = {y}"
    );
}
