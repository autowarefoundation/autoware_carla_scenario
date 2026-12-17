# acs-preview

The Scenario Editor's in-browser preview (`web_editor/DESIGN.md`): a
`ScenarioDocument` run on mini-carla's world, compiled to WebAssembly and
bound with wasm-bindgen. The editor gets one class:

```ts
export class Preview {
  constructor(xodr_text: string);   // throws on a bad map
  map_geometry(): string;           // JSON MapGeometry
  load(input_json: string): void;   // JSON PreviewInput; throws; t = 0
  step(n: number): string;          // the last Frame, JSON; stops at a verdict
  reset(): void;                    // t = 0, same input
}
```

The shapes of MapGeometry, PreviewInput and Frame are in DESIGN.md.

## Layout

- `src/lib.rs` -- the `Preview` class, MapGeometry.
- `src/scenario/` -- the interpreter: `doc.rs` (the input, `${...}`
  expressions over the document's parameters in `expr.rs`), `lanes.rs` (the
  Lanelet2 lanelets, routing, paths), `conditions.rs`, `sim.rs` (spawning,
  control, actions, the verdict), `frame.rs`, `primitives.rs` (what is and
  is not simulated).
- `src/stl/` -- the STL driver, ported; its README says what differs.
- mini-carla's world is the `mini-carla` library of
  [typesafe_carla](https://github.com/hakuturu583/typesafe_carla)
  (`simulator/`, MIT), built with its default features off.
- `tests/` -- `scenario_integration.rs` (the real nishishinjuku map),
  `stl_closed_loop.rs` (the driver on synthetic roads), `keeping_in_step.rs`
  (below); `fixtures/` and the scripts that write them.

## What is simulated

- **The world**: mini-carla's kinematic vehicles and walkers, collisions,
  its traffic lights and their cycles, on the OpenDRIVE map.
- **Entities** spawn at their `spawn` (lanelet, s -- a derived s at its
  stored value --, t, heading), at `initial_speed_kmh`; `enabled: false`
  ones and `hidden` spawns are left out until a `spawn` action. Pedestrians
  are walkers. An unknown `vehicle_type` stands in as the kind's default
  model; `size` sets the bounding box.
- **The ego** is the STL driver (whatever `driven_by` says), on the lanelet
  route from its spawn to its `goal`.
- **NPCs** follow their lane, first successor onward, by pure pursuit at
  their target speed, slowing for what is ahead on it, for red lights and
  for the end of the lanelets they were given. Above the comfortable braking
  curve they command the speed that makes mini-carla's speed loop brake as
  hard as the room left needs, so they stop before a red line rather than
  overshooting it.
- **Traffic lights** keep mini-carla's default cycle (10 s green, 3 s
  yellow, 2 s red per phase of a group): a light in a group of many phases
  can stay red for most of a minute. The starter's ego waits at light 67
  (green from 45 s) and its NPC at light 68 (green from 60 s); a
  `traffic_signal` action sets them otherwise.
- **Actions**, with the framework's lifecycle (standby, start transition,
  running, end transition, complete; `once`): `set_speed`, `follow_speed`,
  `set_relative_speed` (continuous too), `lane_change`, `spawn` (of an
  entity), `despawn`, `walk_straight`, `traffic_signal` (`all`, `ids` through
  the lanelets' `traffic_light_ids`, `route` as every light on the ego's
  route), `adversarial_brake` (a stop at 6 m/s^2).
- **Conditions**: every type in `SUPPORTED` of `conditions.rs`, with the
  framework's three-valued results and composites.
- **The verdict** as `scenario_runner.py` decides it: the first pass
  condition to fire passes, else the first fail condition to fire fails, else
  `timeout_seconds` fails.

## What is not

- Every action and condition in `UNSUPPORTED_*` of `primitives.rs`: an
  action is skipped and a condition never holds, and the Frame lists them
  under `unsupported`.
- Props (`spawn`/`despawn` without an actor), route poses, the document's
  `route`, `advance_conditions`, walkers turning back, the lane change of the
  ego, `route_progress` anchors other than `start`/`end`. Each is reported
  in `unsupported` or `warnings`.
- Autoware, the TrafficManager's own behaviour, sensors, weather.

## Build and test

```sh
cargo test                                   # native: unit, closed-loop, integration
cargo clippy --all-targets -- -D warnings
cargo fmt --check
./build.sh                                   # -> ../app/src/wasm/ (git-ignored)
```

`build.sh` needs `rustup target add wasm32-unknown-unknown` and the
wasm-bindgen CLI of the pinned version
(`cargo install wasm-bindgen-cli --version 0.2.130 --locked`); it runs
`wasm-opt` when installed. `cargo run --release --example perf_probe` times
the map load and a tick of ten vehicles; `cargo run --release --example
trace [document.json]` prints a run, a line a second.

## Keeping in step

The preview mirrors three things of the framework's. `tests/keeping_in_step.rs`
fails when one moves without it:

1. **mini-carla.** The preview runs the `mini-carla` library from
   typesafe_carla (Cargo.toml). Once that dependency is a release tag, the
   test asserts that the version in `Cargo.lock` is the one
   `autoware_carla_scenario/pyproject.toml` pins (`mini-carla==X`). Until
   upstream releases the library the dependency is a commit, and the test
   only reports the two versions: move the dependency to the tag when it
   exists.
2. **The STL driver's rules.** `tests/gen_stl_golden.py` evaluates the
   Python rules on fixed signal traces (`fixtures/stl_golden.json`) and
   records the SHA-256 of `stl_driver/src/stl_driver/rules.py` and
   `config.py` (`fixtures/stl_source_hash.json`). The test asserts the
   port's per-rule robustness matches within 1e-4, the rule list (names,
   weights, margins, hard) and the signal columns, and fails with "stl_driver
   changed: re-check the port and regenerate the golden" when either source
   changes. Regenerate with
   `cd stl_driver && uv sync && uv run python ../web_editor/preview/tests/gen_stl_golden.py`.
3. **Primitives.** Every action and condition type of the framework (read
   from `web_editor/app/src/generated/editor_schema.json` and from the
   registry, `authoring/registry.py`) must be in `SUPPORTED_*` or
   `UNSUPPORTED_*` (`src/scenario/primitives.rs`), and every name there must
   still exist; a new primitive fails until it is classified.

The integration fixture `fixtures/nishishinjuku_route.json` (the lanelets
within 90 m of the route 183 -> 187 -> 348 -> 141) is written by
`tests/gen_route_fixture.py` (`uv run python
web_editor/preview/tests/gen_route_fixture.py` from the repository root).
