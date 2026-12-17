//! Prints a scenario's run, a line a second: `cargo run --release --example
//! trace -- <document.json>` (the starter scenario by default).
use acs_preview::Preview;
use serde_json::{json, Value};

fn main() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let xodr =
        std::fs::read_to_string(format!("{dir}/../../data/nishishinjuku_carla.xodr")).unwrap();
    let doc_path = std::env::args()
        .nth(1)
        .unwrap_or(format!("{dir}/tests/fixtures/starter.json"));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(doc_path).unwrap()).unwrap();
    let fixture: Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{dir}/tests/fixtures/nishishinjuku_route.json")).unwrap(),
    )
    .unwrap();
    let mut p = Preview::from_xodr(&xodr).unwrap();
    p.load_input(&json!({"document": doc, "lanelets": fixture["lanelets"]}).to_string())
        .unwrap();
    loop {
        let f = serde_json::to_value(p.step_frame(20).unwrap()).unwrap();
        let actors: Vec<String> = f["actors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| {
                format!(
                    "{} ({:.1}, {:.1}) {:.1} m/s",
                    a["id"],
                    a["x"].as_f64().unwrap(),
                    a["y"].as_f64().unwrap(),
                    a["speed"].as_f64().unwrap()
                )
            })
            .collect();
        println!(
            "t={:>5.2} {} actions={} stl_emergency={}",
            f["t"].as_f64().unwrap(),
            actors.join(" | "),
            f["actions"],
            f["stl"].get("emergency").is_some()
        );
        for w in f["warnings"].as_array().into_iter().flatten() {
            println!("warning: {}", w.as_str().unwrap_or_default());
        }
        if !f["verdict"].is_null() {
            println!("verdict {}", f["verdict"]);
            break;
        }
    }
}
