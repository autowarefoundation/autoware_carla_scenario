# stl_driver

[![Watch the video](https://img.youtube.com/vi/ji5ljVm3pwk/hqdefault.jpg)](https://youtu.be/ji5ljVm3pwk)

An autonomous-driving policy whose behaviour is **written down as Signal
Temporal Logic** and driven by maximising the robustness of that
specification.

In this repository it is the simulated ego for tuning scenarios: a stand-in
for Autoware that drives a scenario by rules you can read, so a scenario can be
shaped -- spawn points, NPC timing, lights -- before the real stack is run
against it. [Running it in a scenario](#running-it-in-a-scenario) shows how.

The point is that the driving rules are not spread through a planner as
heuristics and thresholds.  They are twelve formulas in
[`src/stl_driver/rules.py`](src/stl_driver/rules.py), which you can read,
test, and change:

```
speed_limit      □ (speed_headroom > -0.5)
no_reverse       □ (speed > -0.05)
stop_on_red      □ ((light_gate > 0) ⇒ (stop_slack > 0))
stop_at_stop_line □ ((sign_gate > 0) ⇒ (sign_slack > 0))
yield_at_crosswalk □ ((crosswalk_gate > 0) ⇒ (crosswalk_slack > 0))
stop_at_route_end □ (route_end_slack > 0)
collision_free   □ (clearance > 0)
safe_headway     □ (headway_slack > 0)
stay_on_route    □ (route_slack > 0)
lane_keeping     □[0.5s,4s] (|lateral_offset| < 1.2)
comfort          □ (-4 < accel < 2 ∧ |jerk| < 4 ∧ |lat_accel| < 2.5)
makes_progress   (□ clear) ⇒ ◇[0,4s] (progress_slack > 0)
```

With the turn speed cap set (`turning.speed_mps`), a thirteenth,
`speed_zone □ (zone_headroom > 0)`, keeps to it; with a requirement's time
headway (`limits.time_headway_s`), one more,
`time_headway □ (time_headway_slack > 0)`.

`uv run stl-driver explain` prints the live specification with its bounds.
[`docs/RULES.md`](docs/RULES.md) explains why each rule is phrased the way it
is.

That file is *only* the specification -- what a formula and a rule are lives
in `stl.py`, a small pure-Python DSL that knows nothing about driving. To drive
by different rules, replace `build_rules` and hand the result over; nothing
else needs editing:

```python
EgoPolicy(rules=RuleSet(my_build_rules(config)))
```

The policy itself runs in Rust ([`core/`](core/README.md), called through the
PyO3 binding in [`python/`](python), `stl_driver._core`). The DSL only builds
formulas: each becomes a small JSON tree the core evaluates, so a custom rule
costs nothing extra at run time, and `formula.robustness(signal)` evaluates one
on a signal of your own. The Rust core also carries the same twelve rules as
built-ins (`core/src/rules.rs`), for callers without Python such as its Rust
tests. `rules.py` stays the specification the Python policy drives
by, and `tests/test_binding.py` checks it builds exactly the core's built-ins
for several configs, so a change to one that is not mirrored in the other
fails there.

**It aims at the rules; it does not guarantee them.** The search maximises
robustness with a fixed amount of work rather than solving a constraint
system, some situations admit no satisfying plan, and the rules are checked
against a *forecast* of the other traffic. What the design gives is that the
shortfall is reported rather than hidden: over 500 steps with 30 vehicles
every rule held on 65.8% of steps, and `spec_robustness` said so on the rest.
[`docs/RULES.md`](docs/RULES.md) has the breakdown.

Built on:

- [`carla_driver_interface`](https://github.com/autowarefoundation/carla_driver_interface)
  — the policy half of the alpasim-compatible egodriver contract; the CARLA
  half is `autoware_carla_scenario`, next door
- [`stlcg++`](https://github.com/UW-CTRL/stlcg-plus-plus) — the STL robustness
  semantics; the Rust core reimplements them (it is no longer a dependency)
- [PyO3](https://pyo3.rs) and [maturin](https://www.maturin.rs) — the binding

## How a step works

```
route + ego state + CARLA ground truth
            │
            ▼   (Rust core, once per step)
      RolloutInputs ──────────────────────────┐
            │                                 │
   plan parameters (6-D) ──► differentiable ──► signal [40 × 12]
            ▲                  rollout              │
            │                                       ▼
            │                              STL specification
            │                                       │
            │                    ┌──────────────────┴──────────────────┐
            └── Adam ascends ─── objective                    spec robustness
                                (weighted, smooth)          (exact; decides)
```

The search has two stages, and the split is not incidental:

**Sample first.** 64 quasi-random plans plus three fixed ones (hold speed,
brake, last step's answer), rolled out and scored in a single batch. This is
what makes the search robust to the shape of the landscape: once a plan
already passes through an obstacle, its clearance barely depends on the speed
profile — the plan goes through at any speed — so the gradient there is nearly
flat and descent alone would never escape.

**Then descend.** Four Adam steps from each of the eight most promising
plans, in one batch, against a smoothed robustness with a sharpening
temperature. This is what turns "brake somewhat" into "brake exactly hard
enough to stop at the line".

Plans are ranked in tiers: one that satisfies every rule first; then, when
none does, the one that keeps every `hard` rule for longest -- over the whole
horizon if it can; then, rule priority by rule priority, the one keeping the
rules with a `priority` or breaking them least; and within a tier, the best
objective. Keeping the
`hard` rules longest is what a plan that must break one is judged by before
its objective: the objective prefers the plan that breaks it least deeply *as
forecast*, which, for a cyclist setting off across the lane, is the one racing
past in front of it, while the plan that puts the violation off -- shedding
speed before the conflict -- is the one the next replan can still turn into
one that keeps it.

**Then, if need be, brake harder.** Plans keep to the comfort bounds
(`max_decel_mps2`, reached at the jerk limit). When no plan the search found
keeps the `hard` rules over the fallback window (below) and the vehicle is
moving, the search runs again over plans that may brake down to
`emergency_decel_mps2`, reached within a plan step, and one of those is driven
if it keeps them for longer (`stl_beyond_comfort` is then 1): `comfort` is a
soft rule, and breaking it is the right price for keeping one that is hard.
Under a `time_budget_s`, that second search runs only if what is left of the
budget covers the first search's sampling stage.

The plan chosen is checked against the rules marked `hard` over the fallback
window: `fallback_window_s` (1.2 s), or the time a comfortable stop from the
current speed takes, jerk-limited ramp included, whichever is longer -- within it, comfortable braking
cannot be relied on to prevent the violation, however early it is seen. If
one is violated there, the vehicle is moving faster than `creep_speed_mps`,
and an emergency stop would keep the `hard` rules at least as long, the policy
emits an emergency stop instead of that plan: driving a plan that violates a
rule you said you would never violate is what makes `hard` meaningless.
Because the search has already tried braking beyond comfort, that happens only
when no plan keeps the `hard` rules over the window. A violation later in the
horizon, or one braking cannot help, is reported and the plan is driven; the
next replan gets another say.

Median step: **6.8 ms** (p95 7.5 ms) through `EgoPolicy.drive` against the
runtime's 100 ms control period, measured by `tests/test_latency.py`: 3.8 ms
of search in the Rust core, about 2.6 ms building the `DriveResult`'s poses,
and 0.2 ms of JSON. The torch implementation it replaced took 73 ms. The core
releases the GIL while it steps, so sessions on other threads run alongside. By default nothing cuts the search short: it does
the same work every step, so the same input gives the same plan, and the step
count is chosen to fit the period rather than enforced against it. A
deployment that must hold a deadline sets `OptimizerConfig.time_budget_s`;
only then is the search bounded, by predicting whether the next refinement
step fits, so a slow machine takes fewer steps rather than missing the
deadline.

## Why the behaviour is explainable

Every step reports each rule's robustness separately in
`DriveResult.debug_scalars`. When the vehicle does something surprising, the
answer is in the numbers, in the same language the behaviour was specified in:

```
[  0] v= 0.23 rob=  0.293 fb=0 light=0 | comfort=0.29
[  20] v= 0.55 rob= -0.894 fb=1 light=1 | stop_on_red=-0.89 no_reverse=0.05
[  60] v= 0.00 rob=  0.000 fb=0 light=1 | stop_on_red=0.00 lane_keeping=1.16
[ 160] v= 3.49 rob=  0.304 fb=0 light=0 | comfort=0.30
```

That is a real trace from CARLA: approaching a red light, braking hard enough
to trip the fallback, holding exactly at the stop line for ten seconds, then
pulling away when it turns green.

The video at the top is 70 s of Town10HD with 30 background vehicles, filmed
from a chase camera with those numbers drawn on every frame, under the
carla_driver_interface 0.x runtime this policy was developed against.

Watching it is what surfaced three bugs that no unit test would have caught,
because each one produced plausible-looking driving:

- **The footprint was inflated into the next lane.** Approximating a car with
  two discs turns a 2.0 m body into a 3.0 m one, leaving 0.29 m to a vehicle
  one lane over -- so an ordinary lane offset read as an imminent collision.
  Discs are now chosen from a stated inflation tolerance instead.
- **Vehicles behind counted as collisions.** A car queuing up behind us at a
  red light sat inside the collision margin, and since the plan only ever
  moves forward, that is a collision we cannot cause.
- **A forecast three seconds out triggered emergency braking.** Constant
  velocity says crossing traffic will meet us; that deserves slowing down, not
  7 m/s^2, and certainly not re-deciding it 100 ms later. The emergency plan
  now answers a narrower question -- is there something we can no longer plan
  our way out of? -- over the opening 1.2 s.

Together those took emergency stops from 25.5% of steps to 4.5%, lane
invasions from 15 to 0, and route tracking error from 0.55 m to 0.21 m.

What remained was a vehicle that still stopped, at nothing, for seconds at a
time. Two further changes, each measured on its own over repeated runs against
a fresh simulator:

- **Other vehicles are predicted along the road, not in a straight line.**
  Their velocity is resolved into the route's frame and advanced there. A
  straight line ignores the road: on a bend it carries the car we are
  following out of our lane, and carries oncoming traffic into it.
- **The emergency plan is only summoned when braking could help.** It always
  can when we are moving. It cannot when we are stopped and something is
  moving towards us -- our speed was never the cause -- and braking there
  merely guarantees we are stationary when it arrives.

Measured over two runs each, 500 steps on Town10HD with 30 vehicles:

| | distance | collisions | stopped at nothing | emergency stops |
|---|---|---|---|---|
| neither | 128.5 m | 0 | 26.9% | 2.0% |
| prediction only | 130.7 m | 0 | 26.2% | 3.0% |
| braking test only | 125.0 m | 0 | 24.9% | 1.1% |
| **both** | **135.0 m** | **0** | **22.0%** | **1.1%** |

An earlier attempt at the same symptom is worth recording as a warning: two
plausible fixes, adopted on a single measurement, turned 0 collisions into
470. They were reverted. Nothing here is kept without repeated runs against a
freshly restarted simulator, because a single rollout in this environment says
almost nothing.

## Setup

stl_driver is a member of the repository's uv workspace: one lock (the root
`uv.lock`) and one environment with the framework. It is built by maturin
from Rust, so `uv sync` compiles the core and needs a Rust toolchain (stable,
via [rustup](https://rustup.rs)). The framework does not depend on it, so
installing `autoware-carla-scenario` needs none. Python 3.10 to 3.14, as the
framework; the binding is one abi3 wheel per platform for all of them.

```bash
uv sync                      # from anywhere in the repository: builds the Rust core too
cd stl_driver && uv run pytest
```

A change to the Rust sources is rebuilt by the next `uv sync` or `uv run`
(`[tool.uv] cache-keys`).

It is published to PyPI as `stl-driver`, with the framework and under its
version (`.github/workflows/release.yml` bumps and releases both): abi3 wheels
for Linux x86_64 and aarch64 (manylinux_2_28), and an sdist that builds
anywhere with a Rust toolchain. So a scenario's environment -- an exported
package's, or a release of the framework other than this checkout's -- gets
the policy without the repository:

```bash
uv pip install stl-driver               # or: stl-driver==<framework version>
```

### In Pyodide

The binding also builds for Pyodide (314.0.8, CPython 3.14), as an abi3 wheel
of about 450 KB:

```bash
stl_driver/pyodide/build.sh            # -> stl_driver/pyodide/dist/*.whl
cd stl_driver/pyodide && npm ci && node smoke.mjs
```

`build.sh` fetches what it lacks (pyodide-build, the cross-build environment
and its Emscripten, the Rust toolchain Pyodide names). `smoke.mjs` loads the
wheel under Node and steps `stl_driver._core` through the golden fixtures,
checking every step against them: a step takes a median 5.2 ms there, against
3.8 ms natively. `stl_driver._core`, the config and the rules DSL load as they
are. `stl_driver.policy` does not yet: carla_driver_interface's `driver` and
`protocol` modules import `grpc`, and grpcio has no Pyodide build.

## Running it in a scenario

What the scenario asks of the ego reaches the policy as requests, not
commands: a `set_speed` card is its velocity limit, which it drives to, and a
`lane_change` card a lateral offset, by which it shifts the route it follows
(`CarlaRendererData.velocity_limit_mps` / `lateral_offset_m`). A run whose
speed needs more than 80 m of road ahead (four seconds at 20 m/s) wants a
longer `driver.route_horizon_m`.

The shift stays on the road when the policy has the map, as Autoware's side
shift stays in its drivable area. The run writes the map by default (into the
user's cache, or the directory `driver.map_dir` names): the run's own
Lanelet2 map, or another one `driver.lanelet2_path` names. The policy then cuts the offset back,
waypoint by waypoint, to what keeps its side inside the road by the
vehicle's measured tracking error (`limits.ego_tracking_error_m`: how far
its box strays outside the box its plan put it in), so the box as driven
stays on the road. The road here is every lanelet a vehicle drives on, whichever
way it runs (`MapFiles.drivable_extent`, carla_driver_interface 2.8). A drift
onto the oncoming lane is driven as asked. A drift towards a road edge, a
bicycle lane or a walkway stops short of it. Lanes side by side with an
unmapped painted area between them -- where a painted median widens towards
a junction, or a turn pocket splits off -- are one road across an area up to
`road_bridge_m` (2.5 m) wide: where the road as read cuts the offset back, the
policy asks the map again past its edge, and crosses only where no
`road_border`, `curbstone`, `fence`, `guard_rail` or `wall` line of the
Lanelet2 map lies across the area (a map that is not Lanelet2 is never
crossed). An unmapped bicycle lane or walkway that narrow, with no such line,
is crossed too: the map is asked only where vehicles drive, and hatched
markings are not read. `debug_scalars` carries
`lateral_offset_asked_m` and `lateral_offset_on_road_m`. Without a map, the
offset is driven as asked (`driver.map_dir=false` runs without one). A policy
loaded into the run's own process gets the run's map directory unless it names
its own. `stl-driver serve --map-dir`
gives one served elsewhere its copy.

The map set also tells the policy where to stop with no light to say so. The
policy reads the stop lines of the set's Lanelet2 map that are a stop sign's or
a road marking's itself, once per map, each with its kind and the lanelets it
lies across (`stl_driver.stop_lines`, the framework's stop-line index ported).
It stops before the first line its route crosses on a lanelet the line lies
across, stands there for a second (`stop_sign.dwell_s`), and goes on
(`stop_at_stop_line`, `docs/RULES.md`). A detection area's line is none:
Autoware stops there only for an obstacle in the area. Without a map it stops
at none.

It reads where the road users around it go along the map's lanes, too
(`stl_driver.lane_paths`): the lanelet each is on and the lanelets that
follow, through the first junction they go through. At a turn across
oncoming traffic, it gives way to a road user whose way along its lanes
meets the turn before the ego could be through (`yield_at_crosswalk`,
`docs/RULES.md`). Without a map it reads no one's. Which turn is across
oncoming traffic depends on the side traffic keeps to, which the map set
says too: the road `rule` (`LHT` or `RHT`) of the OpenDRIVE it was converted
from. On a map that keeps left, such as the nishishinjuku fixture map, it is
the right turn; on one that keeps right, or with nothing to say -- as on
CARLA's towns -- the left. The kerb-side turn gives way to no oncoming road
user (`driving_side`, below).

autoware_carla_scenario loads the policy into its own process
(`driver.transport=direct`, [docs/driver_interface.md](../autoware_carla_scenario/docs/driver_interface.md)),
and the workspace's environment has it, so name it as the driver policy. From
the repository root:

```bash
uv run scenario scenario=cut_in/left map=town10hd_opt \
  ego.spawn_lanelet_id=324 scenario.npc_lanelet_id=446 \
  ego.entity=carla_driver driver.policy=stl_driver.policy:warmed_up_policy \
  driver.transport=direct driver.control.longitudinal_controller=time_indexed
```

Track the plan with the `time_indexed` longitudinal controller, which reads
the plan on its own clock. The default `pid` is Autoware's: its target speed
is a forward moving average over the next eight plan points, plus a 0.17 s
delay compensation, so it aims about half a second ahead of the plan. Against a
planner that re-plans from the measured speed every step, as this one does,
that lead is added on every step: pulling out of a turn with plans inside
0.78 m/s^2, `pid` drove the vehicle to 1.05 m/s^2, where `time_indexed` kept it
within 0.86 m/s^2. Stops at a stop line or at a route's end held either way.

`warmed_up_policy` runs one step while the policy loads, so a broken
installation shows up before the run starts. There is nothing to compile any
more, so `stl_driver.policy:EgoPolicy` works as well; the first step takes a
few milliseconds either way.

To run the policy in a process of its own, serve it and point the scenario at
it (`driver.address`, no `driver.policy`):

```bash
cd stl_driver && uv run stl-driver serve --port 50051
```

### Profiling

`STL_DRIVER_PROFILE` times each step's phases (`stl_driver/profile.py`). Set it
in the environment of the process the policy runs in, before the policy is made:

- `1` (or `true`, `on`, `log`): each session's summary is logged at INFO when
  the session closes;
- a file path: a JSON line is appended for every step (`"kind": "step"`, the
  seconds of each phase) and for every session's summary (`"kind": "summary"`),
  besides the log. `{pid}` in the path is replaced with the process id, so the
  workers of a batch can each write their own file.

Unset, empty or `0`, nothing is timed, and a step pays one empty call for each
phase. The phases run in this order, each timed from where the last ended:

- `snapshot`: the session state, read under its lock;
- `observation`: the step input;
- `junction`, `stop_lines`, `speed_limits`, `crosswalks`, `route_lanes`,
  `actor_lanes`, `driving_side`: the map lookups along the route. A map's
  indexes are built on the first step that needs them, which is why that
  step's `max` is high;
- `encode`: the step input written as JSON;
- `core`: the Rust step;
- `decode`: its output read back.

The core times its own phases, which are inside `core`: `core.parse`,
`core.route` (the ego on its route, going round something, the indicator),
`core.inputs` (the rollout's inputs), `core.search` (the optimizer),
`core.output` (the trajectories and debug scalars) and `core.serialize`.
`core.map_queries` is the time the core spent asking the runtime's map where
the road is. It is already counted in those phases. The timing reads a clock
of its own, so a profiled step plans the same as one that is not. To sum up
the files:

```bash
STL_DRIVER_PROFILE=/tmp/prof/steps-{pid}.jsonl uv run scenario ...
uv run stl-driver profile /tmp/prof/steps-*.jsonl          # a table
uv run stl-driver profile --json /tmp/prof/steps-*.jsonl   # the same, as JSON
```

### Settings

Every tunable is a field of `STLDriverConfig` (`stl_driver/config.py`): the
cruise speed, and the `limits`, `horizon`, `optimizer`, `signalling`,
`passing` and `turning` it nests. A settings file changes the fields it names
and keeps the rest -- the comfort bounds of a vehicle with passengers
standing, say:

```json
{"config": {"cruise_speed_mps": 11.1,
            "limits": {"max_accel_mps2": 1.0, "max_decel_mps2": 2.5}}}
```

It holds the policy's keyword arguments, so the same file serves both ways: as
`driver.policy_settings=<file>` to a run that loads the policy itself, and as
`stl-driver serve --settings <file>` (JSON) to one served elsewhere
(`--cruise-speed`, given too, wins). In Python, `EgoPolicy(config=...)` takes
the mapping, and `config_from_mapping` builds the config from it. A key that is
no setting, a value of the wrong kind (a field that defaults to `null`, such as
`optimizer.time_budget_s`, takes a number or `null`; a string field such as
`optimizer.device` only a string), a number that does not convert (`inf` for
an integer), or one out of its range (an `n_samples` below 1, a negative
`n_reported_candidates`, a NaN) is refused by name. The torch implementation's
`optimizer.torch_threads`, `compile_search` and `device` are still read, and
checked, so that an old settings file loads, but nothing uses them.

`{"config": {"turning": {"speed_mps": 2.78}}}` caps a turn through a junction
at 10 km/h (off by default; needs the map; [docs/RULES.md](docs/RULES.md),
`speed_limit`).

`{"config": {"limits": {"time_headway_s": 2.0}}}` keeps at least 2 s of
time headway, centre to centre, behind the vehicle ahead, as a scenario's
`time_headway` condition measures it, and brakes towards it as hard as the
comfort bounds allow where a cut-in leaves it short (off by default;
[docs/RULES.md](docs/RULES.md), `time_headway`).

`{"config": {"driving_side": "left"}}` drives as traffic keeping left: a right
turn gives way to oncoming traffic, and a left turn, on the kerb side, to
none; `"right"` the mirror. Unset (`null`, the default) it is the side the
map says, and the right where nothing says -- no map, or an OpenDRIVE whose
roads say no `rule` (the standard's default is right-hand traffic). Set it
where the map set's OpenDRIVE does not tell the map's side
([docs/RULES.md](docs/RULES.md), `yield_at_crosswalk`).

Without a simulator, against carla_driver_interface's fake straight road:

```bash
uv run stl-driver demo --steps 200
```

## Tests

```bash
uv run pytest -m "not slow"   # binding, rules, policy, road  (~20 s)
uv run pytest                 # plus closed-loop rollouts and latency  (~70 s)
uv run pytest -m latency      # the step-time budgets alone; on a quiet machine
```

The tests worth knowing about:

- `test_binding.py` checks the Python side against the core: the config's
  fields and defaults, `rules.py` against the core's built-in rules, the DSL's
  robustness semantics, golden policy steps, and that a step releases the GIL.
- The rules, the rollout and its gradient, the search and the STL semantics
  are tested in Rust (`cargo test --release`, [`core/README.md`](core/README.md)),
  against fixtures the torch implementation wrote. That includes the
  anti-parking regression: standing still satisfies every safety rule, so if
  the liveness argument breaks, a test fails rather than a policy that parks.
- `test_closed_loop.py` drives the whole loop over real gRPC against
  `tests/fake_world.py`, with subclasses that inject a red light and a parked
  vehicle — the stock fake world reports neither, so those rules would
  otherwise never fire.

## A note on the dependency

Verifying against real CARLA surfaced two bugs in the CARLA runtime that
`carla_driver_interface` 0.x carried (that runtime now lives in
autoware_carla_scenario). Both were fixed in
[PR #3](https://github.com/autowarefoundation/carla_driver_interface/pull/3) — before
it, the policy deadlocks at the first red light it stops for:

1. **The traffic-light distance was an unsigned Euclidean distance**, so it
   started growing again once the ego crossed the line. A policy could not
   tell "1 m to go" from "1 m past" — and because a stopped vehicle never
   leaves the light's trigger volume, one that correctly stopped just past the
   line was told forever that a line lay ahead, and never moved again.
   Measured at +1.06 m when the line was 1.06 m behind.

2. **Teardown destroyed the background vehicles before standing the traffic
   manager down**, leaving it driving actors that no longer existed. The
   resulting C++ exception is thrown on the traffic manager's own thread,
   where no Python handler can reach it, so the process aborted with SIGABRT
   after a rollout that had already succeeded.

`stl_driver` also defends itself against the first independently: a stop line
inside the margin holds the vehicle where it stands rather than behind it, so
the rule stays satisfiable (`docs/RULES.md`, `stop_on_red`), and CARLA's
finite-differenced acceleration is confined to the envelope a plan may command
(`Limits.plan_accel_envelope`, inside the comfort bounds) before it anchors the
plan, and moves from the previous step's anchor no faster than the plan's jerk
limit over the time since that step (whatever `driver.policy_timestep_s` is; at
most 1 s, and one 0.1 s horizon step when either step carries no time or the
time does not move forward). A session's first step has no previous anchor, so
only the envelope applies to it.
