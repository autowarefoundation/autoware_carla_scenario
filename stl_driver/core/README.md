# stl-driver-core

The STL driver's decision path in pure Rust: the policy step of
`stl_driver.policy.EgoPolicy`, from what the runtime reports to the planned
trajectory, without torch, STLCG++ or numpy. Phase 1 of moving the driver to
Rust wrote it next to the torch implementation; since phase 2 it *is* the
driver: the Python package calls it through the PyO3 binding in
[`../python`](../python) (`stl_driver._core`), and the torch modules are gone.

- Dependencies: `serde` and `serde_json` only. Stable Rust, edition 2021.
- No threads, no filesystem, no wall clock in the decision path: the time
  budget reads an injected [`Clock`](src/optimizer.rs), so the crate builds
  for `wasm32-unknown-unknown` as it is.
- The fixtures in `tests/fixtures/` were written by the torch implementation,
  which was the reference until phase 2. The signalling rules have changed
  since (turn lead and lane changes, #3613): their part of `rules.json` and
  `config.json` is what `rules.py` and `config.py` now build, and the
  signalling scores of the policy sequences that changed with them are the
  core's. The same goes for `speed_limit` (judged against no less than a
  comfortable slow-down's speed, with an unbounded penalty) and the
  progress targets (no more than the limit allows) since #3625: `rules.json`
  follows them, and the driving scores and policy inputs that moved with
  them are the core's. `tests/gen_golden.py` needs that
  package to run again: check out commit `1c11d55` (the last one with it) to
  regenerate them. The "What differs from Python" section below compares
  against that implementation.

```bash
cd stl_driver
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release                          # unit, golden, behavioural, closed loop
cargo test --release -- --ignored bench       # median policy step time
cargo build --target wasm32-unknown-unknown --release
# at commit 1c11d55, with the torch package:
uv run python core/tests/gen_golden.py        # rewrite every fixture (~4 min)
uv run python core/tests/gen_golden.py policy # or only the ones named
```

## Module map

| Rust module | Python module | What it holds |
|---|---|---|
| `real` | (torch tensors) | The `Real` trait, implemented by `f64` and the forward-mode dual `Dual<N>` |
| `config` | `config.py` | `StlDriverConfig` and its parts, `config_from_value` (JSON overrides, Python-worded errors) |
| `stl` | `stl_backend.py`, STLCG++ | Formula AST (serde), exact and softmax robustness, traces, `assert_interval_fits` |
| `signals` | `signals.py` | `Signal<R>` (`[T, D]`, row-major), the driving columns, `saturate`, `signal_from_columns` |
| `ruleset` | `ruleset.py` | `Rule`, `RuleSet`, `validate_rules`, objective, merit, hard-window checks |
| `rules` | `rules.py` | The shipped driving, signalling and passing specifications |
| `rollout` | `rollout.py` | `RolloutInputs`, the differentiable kinematic model, `plan_xy` |
| `frenet` | `frenet.py` | `RouteTable`, projection, `distance_behind_start`, `shift_route` |
| `geometry` | `carla_driver_interface.geometry.Pose` | Rigid transforms |
| `perception` | `perception.py` | Actor forecast (discs, lead, Frenet prediction), traffic light, padding, `standing_aside` |
| `signalling` | `signalling.py` | Turn indicator signal and choice |
| `passing` | `passing.py` | Stopped-obstacle detection, passing signal, pass offsets |
| `turning` | | The turn speed cap, a speed zone over a turn through a junction (`docs/RULES.md`) |
| `road` | `road.py` | `offsets_on_road` behind a `RoadMap` trait |
| `fallback` | `fallback.py` | Hold and emergency-brake plans |
| `sobol` | `torch.quasirandom.SobolEngine` | Scrambled Sobol points (see "What differs") |
| `optimizer` | `optimizer.py` | Sampling, lexicographic pick, Adam refinement, fallback decision |
| `policy` | `policy.py` | `StlDriver`: one step, its memory, its debug scalars |
| `jsonf` | | serde helpers: non-finite floats as `"inf"`, `"-inf"`, `"nan"` |
| `lane_geometry` | `lane_paths.py`, `policy.py` (`_SpeedLimits`, `_Junctions`) | The per-point map lookups of the Python side (lanelets holding a point, where it is along and across one, posted speeds), numpy's arithmetic in the same order; not on the decision path |

## Why `Real` and `Dual<N>` replace torch and STLCG++

The Python driver uses torch for two things: batching (`vmap`, `compile`)
and the gradient of the smoothed objective with respect to the six plan
parameters. Neither needs a tensor library here:

- A plan has six parameters, so forward-mode differentiation carries six
  partials alongside every value (`Dual<6>`, a fixed-size array: no tape, no
  allocation). Reverse mode would pay for a tape to save five passes it does
  not need.
- The model (`rollout`), the STL evaluation and the objective are written
  once, generic over `R: Real`. Scoring candidates runs them on `f64`;
  refinement runs the same code on `Dual<6>` and reads the gradient off the
  result. There is no second implementation to keep in step.
- STLCG++'s operators are reimplemented over `Real` with the same semantics
  (below), including the linear-time suffix fast paths of `stl_backend.py`.
- Every non-smooth function follows torch's derivative convention, because
  that is what the golden gradients were computed with: `abs'(0) = 0`;
  `min`/`max` pass the gradient to the first extreme; `clamp`, `clamp_min`
  and `clamp_max` pass none on their boundary (measured on the pinned
  torch: `x.clamp(0, 1)` at 0 and at 1 has gradient 0). The last one matters:
  a station exactly on a route-table grid point clamps a weight of 0.
- Batches become loops. At ~4 ms a step there is nothing to batch for.

STL semantics kept exactly: `x > c` is `x - c`, `x < c` is `c - x`, `x == c`
is `-|x - c|`; `And`/`Or` flatten and take min/max; `Implies` is
`max(-a, b)`; `Always`/`Eventually` over `[a, b]` timestep indices (`None`
for unbounded) report `trace[0]`; softmax smoothing is `sum softmax(T v) v`;
an interval past the horizon pads with `-1e9` as upstream does (and
`validate_rules` refuses it, as Python's does).

## Public API

For the PyO3 binding, everything goes through
`StlDriver` and two serde types.

```rust
use stl_driver_core::{config_from_value, StlDriver, StepInput, StepOutput};

let config = config_from_value(&serde_json::json!({"cruise_speed_mps": 9.0}))?; // or StlDriverConfig::default()
let mut driver = StlDriver::new(config)?;      // one per session
let output: StepOutput = driver.step(&input);  // input: StepInput
driver.reset();                                // a new session
```

- `StlDriver::with_rules(config, rules, signalling_rules, passing_rules)`
  replaces any of the three specifications (`Option<Vec<Rule>>`; `Rule` and
  `Formula` deserialize from JSON, columns by name or index), validated
  against the horizons as Python's `EgoPolicy` does.
- `step_traced` also returns the `RolloutInputs` and `PlanSolution` of the
  step; `step_with_road(input, Some(&mut map))` asks a `RoadMap` where the
  road is when the input asks for a lateral offset.
- `set_clock(Some(Box<dyn Clock + Send>))` times the solve: it fills
  `stl_solve_seconds` and lets `optimizer.time_budget_s` cut refinement
  short. Without a clock every refinement step is taken, which is what the
  Python default (`time_budget_s = None`) does too.
- `memory()` / `memory_mut()` expose what is carried between steps (serde:
  it can be saved and restored).
- Lower-level entry points are public too (`rollout`, `Optimizer::solve`,
  `forecast_actors`, `read_traffic_light`, `RuleSet`, ...), as the tests use
  them.

### `StepInput` (JSON)

All frames as in the Python runtime: `route` and the output trajectory in
the rig frame, `anchor` rig-to-local, actors in the local frame.

```json
{
  "time_now_us": 1700000000000000,
  "route": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
  "anchor": {"position": [10.0, 4.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.149, 0.989]},
  "speed_mps": 6.0,
  "accel_mps2": 0.0,
  "actors": [
    {"pose": {"position": [30.0, 4.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
     "velocity_mps": [3.0, 0.0, 0.0], "size_m": [4.5, 2.0]}
  ],
  "traffic_light": {"state": "RED", "distance_m": 25.0},
  "speed_limit_mps": 8.33,
  "velocity_limit_mps": null,
  "lateral_offset_m": 0.0,
  "road_extents": {"left_m": [1.75, 1.75], "right_m": [1.75, 1.75]},
  "junction_ahead_m": 24.0,
  "junction_exit_m": 52.0,
  "junction_turn": "right",
  "actor_range_m": 300.0
}
```

Only `time_now_us` is required; unknown keys are refused. `anchor: null` is
"no pose yet", `accel_mps2: null` is "no dynamic state" (read as 0), and
`"nan"`, `"inf"`, `"-inf"` are accepted wherever a float is. Light states:
`UNKNOWN`, `NONE`, `RED`, `YELLOW`, `GREEN`, `OFF`; `distance_m < 0` means
no stop line applies. `road_extents` (one entry per route waypoint, what
`MapFiles.drivable_extent` would say) stands in for the map; without it a
lateral offset is driven as asked. `junction_ahead_m` is how far along the
route the next junction starts (0 inside one), as the policy reads it off a
Lanelet2 map; without it a turn starts at a governing light's stop line, or
where the route starts to swing. `junction_exit_m` is where it ends, for the
turn speed cap (`turning.speed_mps`; `docs/RULES.md`). `junction_turn`
(`left`, `right` or `straight`) is the turn the map tags the route's way
through it, when it says one: a left or right turn is signalled and capped
however little the route swings. `actor_lanes` holds, for each of `actors`
in their order, its ways along the map's lanes (polylines in the local
frame, from where it is, along the lanelet it is on and every lanelet that
follows, through the first junction they go through: `stl_driver.lane_paths`);
the oncoming-traffic rule reads a road user's way along them
(`docs/RULES.md`, `yield_at_crosswalk`). Without it, that rule reads none.
`driving_side` (`left` or `right`) is the side traffic keeps to on the map,
when it says (the policy reads its OpenDRIVE's road `rule`): it picks which
turn gives way to oncoming traffic, the one across it, unless the config's
`driving_side` says; without either, traffic keeps right.
`actor_range_m` is how far from the ego the runtime reports road users
(its `actor_horizon_m`, or its forward sensors' range when that is
shorter): the road beyond is unseen, and a pass waits while the way round
needs to see farther (`docs/RULES.md`, passing; #3721). Without it, or
infinite or `"nan"`, road no reported actor covers counts as empty; a
negative one reads as 0.
`lanes_beside` (one `[left, right]` per `route` waypoint) says which way
the lane beside the lane each waypoint is on runs, as the policy's Lanelet2
map relates them (`stl_driver.lane_paths`): `same` for a lanelet sharing
the bound the same way round, `opposite` for one sharing it turned round or
one that may be driven either way, `null` for neither or a waypoint on no
lane. A pass into a lane that is `same` all along the way round reckons
unseen traffic coming up behind in it, not coming the other way
(`docs/RULES.md`, passing). Without it, or of another length than `route`,
every lane beside is read as one that may hold oncoming traffic.
`lane_change_offsets_m` (one per `route` waypoint) is how the route runs
along the map's lanes: how far off the lane its first waypoint is on it is
at each waypoint, positive left, measured on along the lanes it goes through
however they are cut into lanelets; `lane_centres_m` (one per waypoint)
where the centre of the lane each waypoint is on is, in the same terms;
`lane_changes_at` holds the waypoints where it moves onto the lane beside, as the policy's Lanelet2 map relates
the lanes (`stl_driver.lane_paths`, `LanePaths.route_lanes`). The ego
tracking such a route never finds itself off it; with these, the route's
first lane change ahead -- from the centre of the lane it leaves to that of
the lane it moves onto, not on to a second, and not on the route's wobble
about them -- is signalled and held as a lane change the ego measures, and read
on until the ego has settled on the new lane, where the route, starting
level with the ego, no longer crosses over (`docs/RULES.md`). A change of
less than `lane_change_min_m` is none. Offsets of another length than
`route`, or not finite, are not read.

A bare `NaN`/`Infinity` token is not JSON and is refused. The Python policy
(`stl_driver.policy`) never writes one: it leaves out an actor with a
non-finite position, reads a non-finite velocity as zero, a non-finite size
component as a large car's, and a non-finite quaternion as the identity with
a square footprint the size's diagonal wide, which covers the actor at any
heading (all with a rate-limited warning), and refuses a non-finite route waypoint or anchor with a `ValueError` naming
it.

### `StepOutput` (JSON)

```json
{
  "trajectory": [{"timestamp_us": 1700000000100000, "x": 0.6, "y": 0.0, "yaw": 0.0}],
  "sampled_trajectories": [[{"timestamp_us": 1700000000100000, "x": 0.5, "y": 0.0, "yaw": 0.0}]],
  "turn_indicator": "NO_COMMAND",
  "debug_scalars": {"stl_robustness": 0.42, "stl_fallback": 0.0, "...": 0.0}
}
```

`turn_indicator` is `NO_COMMAND`, `DISABLE`, `ENABLE_LEFT` or
`ENABLE_RIGHT` (the integer values of Python's `TurnIndicator`, 0 to 3, are
what the `turn_indicator` debug scalar holds). `debug_scalars` keeps the
Python names and order: `stl_robustness`, `stl_fallback`,
`stl_solve_seconds`, `stl_refine_steps`, `stl_vmap`, `current_speed_mps`,
`route_length_m`, `n_actor_discs`, `n_actor_discs_dropped`, `n_actors`,
`light_active`, `stl_rule_<rule>` for every rule, `target_speed_mps`,
`zone_speed_limit_mps` (while a speed zone is ahead: the limit at the ego),
`plan_mean_speed_mps`, `min_clearance_m`, `min_headway_slack_m`,
`turn_indicator`, `stl_signal_<candidate>`, `passing`, `stl_pass_stay`,
`stl_pass_go`, and where they apply `stl_no_route`, `stl_bad_route`,
`stl_fallback_rule_<rule>`, `stl_beyond_comfort` (the plan brakes harder
than `comfort` allows: no comfortable plan kept the hard rules as long),
`lane_change_unsignalled` (a pass's way out or back, not held for a signal
a turn's indicator takes the place of),
`pass_shift_m`, `pass_shift_on_road_m` (the widest of it the road leaves,
when the road cuts it back), `pass_widen_m` (how far a stalled pass has
widened its shift), `pass_way_blocked` (a pass the passing rules call for waits for
traffic in the way round), with it `pass_horizon_s` and `pass_back_m` (how
long and how far ahead the way round was looked over) and, with an
`actor_range_m`, `pass_sight_needed_m` and `pass_sight_range_m` (how far
the way round has to be seen -- ahead, or, into a lane that runs the
route's way, behind as well -- and how far road users are reported),
`lane_change_m`
(the move across still to make, when 0.5 m or more), `lane_change_held`,
`route_lane_change_m` and `route_lane_change_ahead_m` (what the route's own
lane change still moves across ahead of the ego, and how far ahead it sets
out, while it counts),
`junction_ahead_m` and `junction_exit_m` -- each set exactly when the Python
policy sets it.

## What matches Python, and how it is checked

`tests/gen_golden.py` writes `tests/fixtures/*.json` from the Python package;
`tests/golden.rs` compares, module by module. Tolerances are
`|rust - python| <= atol + rtol * |python|`:

| Fixture | Reference | Tolerance |
|---|---|---|
| config (defaults, merges, every error message) | Python | exact |
| stl, rules, rollout signals, objective, merit, per-rule robustness, frenet, perception forecasts, fallback, road | float64 | `1e-8` (rounding of sums over the horizon) |
| gradient of the smoothed objective | torch autograd, float64 | `1e-7` |
| optimizer: chosen plan after the full search, given the same seeds | float64 | `1e-6`; discrete outcomes (fallback, imminent rule, worst rule, step count) exact |
| signalling, passing, light reading, every policy step (rollout inputs, plan-independent debug scalars, scalar names, indicator, whether a plan was solved) | float32, as deployed | `rtol 1e-5`, `atol 1e-4` |

The search itself matches Python exactly in structure (64 Sobol samples
plus the warm-start, hold and brake rows; smoothed ranking at
`temperature_start`; exact merit and robustness; satisfying, then keeping
the hard rules over the fallback window, then the best objective; the
continuity margin; torch's Adam on `-objective` with the temperature
sharpening over the refinement steps; every iterate scored and the best
kept; the imminent hard violation excused when braking cannot help). The
optimizer fixture feeds the same Sobol seeds, in float64, to the Python
optimizer, so the two searches are compared step for step.

Behavioural tests from the Python suite are ported as Rust integration
tests (`tests/behaviour_*.rs`): they assert on driving -- speed profiles,
where a plan stops, which indicator lights -- on the same Sobol points as torch's. `tests/closed_loop.rs` drives a straight
road with a red light turning green and a lead vehicle (no collision, stops
before the line, progresses after green). `tests/bench.rs` times the step.

Benchmark (this machine, release): **median 3.9 ms, p95 4.2 ms per policy
step** over 200 closed-loop steps, against 73 ms for the torch policy it
replaced and the 100 ms control period. Through the Python binding a whole
`EgoPolicy.drive` takes a median 6.8 ms (`tests/test_latency.py`).

## What differs from Python

- **Sobol sequence.** None: `sobol::draw` is torch's
  `SobolEngine(6, scramble=True, seed=...)` bit for bit -- torch's scramble
  (shift, then a lower-triangular matrix per dimension) from torch's
  generator (MT19937 on the seed's low 32 bits, `randint(2)` as `% 2`),
  checked against torch's points (`tests/data/torch_sobol.json`). It was a
  different, equally well stratified sequence once, and the policy cruised
  an empty 8 m/s road at 5.47 m/s instead of 6.48 (#3569): which 64 plans
  the sampling stage proposes decides whether one beats the carried plan by
  the continuity margin. torch's policy drew them in float32, this core in
  float64.
- **Precision.** Everything runs in `f64`; the deployed Python policy runs
  the rollout and search in float32. Hence the float32 tolerance on policy
  steps.
- **No torch machinery.** `compile_search`, `torch_threads` and `device` are
  accepted in the config (so Python configs load) and ignored. There is no
  `vmap` path and no warm-up/`prepare`: `stl_vmap` is always reported as
  1.0.
- **Time.** `stl_solve_seconds` is 0 unless a `Clock` is set; the budget
  applies only with a clock. The cutoff is Python's (predict the step about
  to be allowed from the largest step so far).
- **Inputs.** `StepInput` carries what `EgoPolicy.drive` reads off a
  `DriveContext` and `CarlaRendererData`, flattened: actors without track or
  type ids, the light as state and distance, the map as a `RoadMap` trait or
  precomputed `road_extents`. Sessions are `StlDriver` instances (Python
  keys memory by session uuid); `reset()` is `on_session_close`.
- **No logging.** Python logs warnings (an unreadable map, a bad route); the
  Rust core reports the same conditions only through debug scalars and
  memory (`Memory::road_unreadable`).
- **`plan_xy` is `f64` only.** Python differentiates the heading of
  `plan_xy`; nothing in the search uses that gradient, so the Rust version
  computes positions and headings on plain floats.

## Python tests not ported

Ported (as Rust tests, or covered by the goldens): the behavioural tests of
`test_rollout`, `test_optimizer`, `test_rules`, `test_stlcgpp_contract`,
`test_frenet`, `test_perception`, `test_signalling`, `test_passing`,
`test_fallback` and `test_road`. Left out, by reason:

- **torch- or STLCG++-specific, nothing to port**: `vmap`/compile/loop-path
  tests (`test_vmap_*`, `test_the_batched_path_is_the_one_in_use`,
  `test_a_vmap_*`, `test_a_compiled_stage_*`, `test_the_loop_helpers_*`,
  `test_the_looped_refinement_*`, `test_the_compiled_paths_*`,
  `test_the_batch_of_one_shortcut_*`, `test_a_failed_compile_*`,
  `test_a_warm_up_solve_*`, `test_the_warm_up_takes_every_refinement_step_*`,
  `test_the_fixed_rows_join_a_warm_start_on_the_search_device`), upstream
  packaging and dispatch counts (`test_the_namespace_package_imports`,
  `test_temporal_operators_reject_tuple_inputs`,
  `test_the_fast_path_is_actually_being_taken`,
  `test_the_shortcut_cuts_the_operation_count`,
  `test_scalar_evaluation_*`, `test_linear_time_temporal_operators_match_upstream`
  -- the Rust fast paths are checked against the trace instead),
  `test_logsumexp_bias_is_real` (no logsumexp method), and the gradcheck's
  float64 casting helper.
- **Tests that monkeypatch optimizer internals** (`test_refinement_is_held_to_the_continuity_bar_*`,
  `test_the_driven_sample_is_not_among_the_alternatives`,
  `test_the_fallback_is_*_summoned_*`, `test_a_satisfying_plan_is_picked_as_before`,
  `test_the_hard_rule_check_matches_*`): the selection rules they pin are
  unit-tested on `lexicographic_pick`/`tier` in `optimizer.rs` and compared
  end to end by the optimizer golden fixture.
- **Exact seconds under the fake clock**: the budget tests are ported on a
  fake `Clock` and assert the step counts, not the `solve_seconds` the fake
  clock reports.
- **Source-text checks**: `test_readme_states_the_comfort_bounds` (the
  Python README) and
  `test_the_machinery_does_not_depend_on_this_particular_specification`
  (the Python AST of `ruleset.py`).
- **Python-only plumbing**: `test_no_measurable_state_can_force_a_jerk_violation`
  is ported over the plan envelope rather than through
  `EgoPolicy._plausible_acceleration`; `test_it_drifts_to_the_road_edge_and_no_further`
  (writes a Lanelet2 map set and runs the fake world; the offset clipping it
  exercises is tested through `offsets_on_road` and `road_extents`);
  perception tests about `CarlaRendererData` being `None` are ported as an
  empty actor list and a missing light.
- **Remaining perception and rollout edge cases** not yet ported one by one
  (forecast reach and drops, Frenet prediction on bends and past the table,
  overtaking, the stop-margin hold sequence beyond the first case, the
  stopping-distance helpers): the perception and rollout golden fixtures
  cover the same functions on those situations, against Python's numbers.
