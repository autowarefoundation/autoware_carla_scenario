//! Times the preview natively: the map load, and ticks of a scenario with
//! ten vehicles (the ego and nine NPCs): `cargo run --release --example perf_probe`.
use acs_preview::Preview;
use serde_json::{json, Value};
use std::time::Instant;

fn main() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let xodr =
        std::fs::read_to_string(format!("{dir}/../../data/nishishinjuku_carla.xodr")).unwrap();
    let fixture: Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{dir}/tests/fixtures/nishishinjuku_route.json")).unwrap(),
    )
    .unwrap();
    let t = Instant::now();
    let mut p = Preview::from_xodr(&xodr).unwrap();
    println!("map load {:?}", t.elapsed());
    let t = Instant::now();
    let geometry = p.map_geometry();
    println!("map_geometry {:?}, {} bytes", t.elapsed(), geometry.len());
    let spawn = |id: &str, kind: &str, lanelet: i64, s: f64| {
        json!({"id": id, "kind": kind, "initial_speed_kmh": 30.0,
               "spawn": {"lanelet_id": lanelet, "s": {"value": s}},
               "goal": if kind == "ego" { json!({"lanelet_id": 141, "s": 20.0}) } else { Value::Null }})
    };
    let ego_kind = if std::env::args().any(|a| a == "--no-ego") {
        "vehicle"
    } else {
        "ego"
    };
    let mut entities = vec![spawn("ego", ego_kind, 183, 5.0)];
    for k in 0..9 {
        let lanelet = [182, 183, 184][k % 3];
        entities.push(spawn(
            &format!("npc{k}"),
            "vehicle",
            lanelet,
            20.0 + 12.0 * (k / 3) as f64 + 3.0 * (k % 3) as f64,
        ));
    }
    let doc =
        json!({"timeout_seconds": 30.0, "entities": entities, "actions": [], "assertions": {}});
    p.load_input(&json!({"document": doc, "lanelets": fixture["lanelets"]}).to_string())
        .unwrap();
    let (mut worst, mut total, mut n) = (0.0f64, 0.0f64, 0);
    for _ in 0..600 {
        let t = Instant::now();
        p.step_frame(1).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        worst = worst.max(ms);
        total += ms;
        n += 1;
    }
    let frame = serde_json::to_value(p.current_frame().unwrap()).unwrap();
    println!(
        "{n} ticks of 10 vehicles: mean {:.3} ms, worst {:.3} ms (the worst includes an STL plan); spawned {}",
        total / n as f64,
        worst,
        frame["actors"].as_array().unwrap().iter().filter(|a| a["spawned"] == true).count()
    );
    println!("warnings {}", frame["warnings"]);
}
