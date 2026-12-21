//! `cargo test --release -- --ignored bench`: the median policy step on a
//! straight road with a light and a lead vehicle.

mod common;

use std::time::Instant;

use common::World;
use stl_driver_core::{StlDriver, StlDriverConfig};

#[test]
#[ignore]
fn bench_step() {
    let mut driver = StlDriver::new(StlDriverConfig::default()).unwrap();
    let mut world = World::new();
    let mut times = Vec::new();
    for _ in 0..200 {
        let input = world.input();
        let started = Instant::now();
        let output = driver.step(&input);
        times.push(started.elapsed().as_secs_f64());
        world.advance(&output);
    }
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    let p95 = times[times.len() * 95 / 100];
    println!(
        "policy step: median {:.2} ms, p95 {:.2} ms over {} steps",
        median * 1e3,
        p95 * 1e3,
        times.len()
    );
}
