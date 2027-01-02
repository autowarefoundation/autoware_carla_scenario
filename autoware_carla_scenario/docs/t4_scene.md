# T4 Scene

A run's [trajectory log](trajectory_log.md) can be written as a **T4Scene**:
the Protobuf exchange contract of [tier4/T4Scene](https://github.com/tier4/T4Scene)
([`v1.1.0`](https://pypi.org/project/t4scene/1.1.0/)),
which its `t4scene` package decodes into a `T4Scene` -- the scene a planner,
a training pipeline or an evaluation tool
works on. It
is not the [T4 dataset](t4_dataset.md), the nuScenes-style directory of
sensor data `t4.enabled` writes during a run: a T4Scene is written from the
run's log alone, and needs neither CARLA nor any extra. It holds no sensor data
unless asked for: the LiDAR sweeps and camera images then come from the run's
T4 dataset ([Sensor data](#sensor-data)).

## As each run ends

With `t4scene.enabled=true` the runner writes each run's scene itself, right
after it closes the run's trajectory log, beside it in the run's output
directory -- a batch's cases and a SLURM task's alike:

```bash
uv run scenario scenario=cut_in/left t4scene.enabled=true
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `t4scene.enabled` | bool | `false` | Write each run as `{ScenarioName}.t4scene.pb` and `{ScenarioName}.t4scene.map.pb` |
| `t4scene.step_s` | float | `0.1` | The scenes' time step, a positive multiple of the simulation tick (default 0.05 s) (`--step`); another value, a bool (`true`, which would otherwise read as 1 s) or a string is refused before anything runs; `null` is the default |
| `t4scene.max_distance_m` | float or null | `100.0` | The road users within this distance of the ego are a scene's objects: a positive, finite distance, another value is refused before anything runs; `null` takes all of them (`--max-distance`, `--all-objects`; `--all-objects` ignores `--max-distance`, which is then not checked) |
| `t4scene.lidar` | bool | `false` | Put the run's LiDAR sweeps in its scene (`--lidar`; [Sensor data](#sensor-data)); needs `t4.enabled` and `driver.lidars` |
| `t4scene.cameras` | bool | `false` | Put the run's camera images in its scene, uncompressed RGB (`--cameras`); needs `t4.enabled` and `driver.cameras` |
| `t4scene.sensor_step_s` | float or null | `null` | The time between two rows with sensor data, a multiple of `t4scene.step_s` counted from the current row (`--sensor-step`); `null` is every row |

A batch takes the first case's settings, as it does `t4`'s -- a SLURM batch
too, whichever task runs a case ([SLURM](slurm.md)); it checks those alone,
and warns that a later case's `t4scene.enabled` is ignored when the first
case does not set it. The conversion
runs on the runner's thread once CARLA is done with the case (the map is read
once however many cases ran on it). Like the log itself it is best effort: a
log that cannot be converted is logged as a warning and the run's verdict
stands.

## To a driver policy, every step

With `driver.t4_scene=true` (`ego.entity=carla_driver`), every drive also
carries the run so far as a T4Scene, in `CarlaRendererData.t4_scene`
(carla-driver-interface 2.6.0 or later, the `t4scene` package installed beside
the policy), for a policy that plans from scenes --
`carla_driver_interface`'s `T4SceneDriver`, which decodes it with the
`t4scene` package and hands it to a T4 driver (tier4/e2e-devkit's
`t4_e2e_devkit.driver.T4Driver`):

```bash
uv run scenario scenario=cut_in/left ego.entity=carla_driver \
    driver.t4_scene=true
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `driver.t4_scene` | bool | `false` | Send each drive's scene; needs a map (`driver.map_dir` not `false`) and `driver.send_renderer_data` |
| `driver.t4_scene_history_s` | float | `3.0` | How far back a scene reaches, the current row aside: a multiple of 0.1 s, the time between two rows (3.0 s is 31 rows); a value between two rows is refused as the config is read |
| `driver.t4_scene_wheel_base_m` | float or null | `null` | The ego's wheel base in the scenes' ego shape; `null` leaves it out |
| `driver.t4_scene_goal` | `scenario` or `road_ahead` | `scenario` | The scenes' goal (`goal_poses_3d`): where the scenario routes the ego (`route_to`; none without one), at its lanelet's elevation there, or the far end of the road ahead the policy is sent -- where a policy reading the egodriver observations has its goal -- at the ego's elevation (the road ahead is planar) |
| `driver.t4_scene_map` | `run` or `map_set` | `run` | The scenes' map: the run's Lanelet2 map, or the map set's (`map_dir`: `driver.lanelet2_path`, else the run's own Lanelet2 map, else roadgen's from the world's OpenDRIVE), the one a policy reading the egodriver observations is given. The route and the lights are placed on it |
| `driver.t4_scene_cameras` | bool | `false` | Also put the `driver.cameras` images on the current row, as `[H, W, 3]` RGB `uint8`; needs `driver.t4_scene` and a camera |

Each scene is what the log converts to (below), built as the run goes from the
same records (`t4_scene.live`): history only, the current row last -- the
drive's own tick -- and the rows before it 0.1 s apart, counted back from it,
its states unrounded (the log keeps millimetres). The rows are anchored on the
drive, not on the run's first tick, so a `driver.policy_timestep_s` that is not
a multiple of 0.1 s (0.05, 0.15 s, ...) still shows the policy its own tick,
with the current sweep on it at its true time.

The RPC determines which clock the scene uses.

- **Legacy egodriver** follows the scenario clock. The export starts at zero.
  During the run-up the live scene counts from its first tick. When the scenario
  starts, those history rows acquire negative timestamps.
- **drive_carla** uses the driver session clock for observations, plans and
  commands. The clock advances through warm-up and brake release so a controller
  can track the same plan across the start of the scenario. The exported scene
  keeps these timestamps. Its first row can therefore start after zero.

A drive a
whole number of 0.1 s after the run's first frame has the rows the log
converts to, but for that frame itself: the runner records it before it steps
the world and tells the ego of the next tick first, so a live scene never
holds it, and a young run's scene lacks the export's first row. For the same
reason the policy is first asked a tick after it, so with a step that is a
multiple of 0.1 s (the default) the drives usually fall a tick off the
exported scene's grid: their rows are the log's ticks between the export's,
0.1 s apart, at the log's times, and two scenes' rows need not fall on the
same times. A run younger than `t4_scene_history_s` sends the rows it has.
On top of what the log holds, a scene carries what the policy is told and
a log does not: the ego's velocity and acceleration as the egodriver
observations carry them (of `base_link`, the acceleration an estimate), the
angular velocity (on a row the policy was not told, the log's) -- each turned
from the rig's axes into the scene's by the row's yaw alone, into
`velocities_3d`, `accelerations_3d` and `angular_velocities_3d`: the
observations' rig sits level on the ground, its yaw the ego's and no pitch or
roll, so on a grade or a banked road the `poses_3d` rotation would turn in a
tilt the vectors never had (#2864); the acceleration is planar, its vertical 0
-- front tyres' angle and the odometry, acceleration and steering observation
times (each masked where its measurement is unavailable); the first LiDAR's
current sweep on the current row (`[N, 5]` in the ego's `base_link` frame --
the LiDAR is fixed to the vehicle, so the frame pitches and rolls with it, the
row's `poses_3d` -- intensity on the 0-255 scale, the fifth column zero); the route on every row -- the road ahead
the policy is sent (`driver.route_horizon_m`) walked along the map's lanelets
as OnePlanner's egodriver policy walked it (drivable lanelets' centrelines,
within 2.5 m and heading the same way; successors and lane changes from a
vehicle routing graph, junction bound ends within 0.3 m welded; the points and
the ego's pose in single precision, as the egodriver observations carry them),
after the few the ego has just passed -- and the goal (`t4_scene_goal`). A policy
reading scenes is thus shown what one reading the egodriver observations is. Its map is written once into the map set as the `t4`
format (`<map_dir>/<map_id>/t4_map.pb`, a `MapResource`), which the scene
references. Every other observation is sent as before: a policy that does not
read scenes is unchanged. The scenes are built by a trajectory recorder of
their own: if it fails (logged), the history stops there, and the policy is
sent no scene from then on -- as before the first tick -- rather than the
frozen history as now; that is logged once, and the run goes on.

With `driver.t4_scene_cameras=true` the current row also holds the images new
on this drive -- those the egodriver observations carry as JPEG, here the
pixels as rendered -- each with its true time, its camera's intrinsics and
distortion, and its optical axes' pose in `base_link`. A camera is named after
its `logical_id`, in upper case, as in the T4 dataset. One without a new image
is on the row with its calibration alone, and a drive on which no camera has
one has no cameras. An image is three bytes a pixel (6.2 MB for 1920x1080), and
a drive over gRPC is at most 64 MiB: cameras whose images need more than 48 MiB
together are refused as the config is read, unless `driver.transport=direct`.

A scene's boxes are the road users the policy is told of, row by row: one a
[perception fault](driver_interface.md#perception-faults) makes invisible, or
that `driver.actor_sensors` do not see
([Reporting only what the sensors see](driver_interface.md#reporting-only-what-the-sensors-see)),
is left out of the rows of the ticks it was not reported on, as it is left out
of `renderer_data.actors` -- each row keeps what was reported on it. The ego is
never left out. The log a finished run converts (below), and the T4 dataset,
keep every road user: they are ground truth.

## After a run

```bash
# Every log under a run's output directory, written beside each log
uv run scenario-t4scene outputs/2026-10-29/10-00-00
# One log, somewhere else, at 20 Hz, with every road user however far
uv run scenario-t4scene outputs/.../CutInScenario.trajectory.jsonl -o scenes/ --step 0.05 --all-objects
```

```bash
# With the sensor data of the run's T4 dataset, on a row every 0.5 s
uv run scenario-t4scene outputs/.../CutInScenario.trajectory.jsonl --lidar --cameras --sensor-step 0.5
```

A path that does not exist, or a directory with no log under it, is a usage
error (exit 2) before anything is written, and so is a `--lanelet2` or
`--xodr` that is not a file (unless `--no-map`, which reads neither). Ctrl-C prints
`scenario-t4scene: interrupted` and exits 130.

Under a directory, only regular files (or links to them) are logs: a
`*.trajectory.jsonl` that is a FIFO, a socket, a directory or a dangling
link is left out with a warning naming it, rather than blocking the command
until something writes to it (#3604). A log named on the command line that
is no regular file fails, naming it, without being opened.

A log whose last line is cut off -- a run killed while it wrote its last
tick -- is converted without that line, with a warning; a line that is not
JSON before the last, or a record that cannot be used, fails the log with
its file and line number ([what a reader has to handle](trajectory_log.md#what-a-reader-has-to-handle)).

```python
from autoware_carla_scenario.t4_scene import trajectory_log_to_t4_scene, write_t4_scene

export = trajectory_log_to_t4_scene("CutInScenario.trajectory.jsonl")
export.scene          # t4_scene_pb2.T4Scene
export.map_resource   # t4_scene_pb2.MapResource, or None without a map
write_t4_scene("CutInScenario.trajectory.jsonl")  # -> the two paths
```

## A recorded scene as a scenario

`scenario-document import-t4scene` writes a T4Scene as a scenario: the stack
under test in the recorded ego's place, everyone else replayed.

```bash
# One scene, its map beside it or in the dataset holding it (else --map FILE)
uv run scenario-document import-t4scene drive.t4scene.pb -o scenarios/drive

# A scene of a dataset
uv run scenario-document import-t4scene dataset/index.json --scene-id drive/0 -o scenarios/drive

# Every closed-loop case of a t4_range_list.v1 list, a directory each,
# the ego turning as the recorded vehicle's Autoware description says
uv run scenario-document import-t4scene dataset/lists/cases.json -o scenarios \
  --vehicle-info vehicle_info.param.yaml
```

It writes `document.yaml`, a copy of the scene (`recording.t4scene.pb`), the
scene's map as Lanelet2 (`map/`) and `source.json`, which names the scene, its
recording and the rows the scenario drives. The document names the other files
by absolute path: import the scene again to move them. Run it as any document,
e.g. without a simulator:

```bash
uv run python -m autoware_carla_scenario.authoring.preview scenarios/drive/document.yaml -o out
```

| In the scene | In the scenario |
| --- | --- |
| The `episode_start_ns:` and `episode_end_ns:` tags, or the list's `start_row` and `num_rows` | Where the recording is joined, and how long the run is; without either, the whole scene |
| The ego's first pose and speed | Its spawn (lanelet, `s`, `t`, heading) and initial speed. The scene's pose is the rear axle's, the spawn the vehicle's middle |
| The ego's shape | `specified_vehicle`. The vehicle it *runs* as is `--vehicle-type` |
| `--vehicle-info` (not the scene) | `specified_vehicle`'s `wheel_tread_m` and `minimum_turning_radius_m`, [below](#how-tight-the-ego-turns) |
| The goal, else the end of the route, else the last pose | The ego's goal |
| The other road users | A [replay](trajectory.md) of them, pedestrians included. They do not react to the ego. They keep to the recording's clock, or, for a `reproducer` case, [to the ego's place](#by-the-clock-or-by-the-egos-place) |
| The traffic lights | One signal controller, `recorded_signals`, with a phase at each recorded change. A light unseen for a while keeps its state; one never seen is off |
| The map | The run's map. Its OpenDRIVE is [generated](maps.md#a-map-with-only-a-lanelet2-file) from it |

Some of it is not carried over, and the command says so where it applies:

* **The verdict.** A T4Scene says what happened, not what was right. The
  document passes when the recording is over and fails on a collision. Judge
  tags (`label:`, `difficulty:`, `ignored_track_id:`, ...) are kept in
  `source.json`. To have the run judged by them, [take it
  back](#a-run-back-beside-its-recording).
* **Lamps.** A CARLA light shows one colour. A green arrow is green to the
  lanes that go its way.
* **How tight the ego turns**, which a T4Scene does not say and the STL driver
  (a preview's) asks for: [give it](#how-tight-the-ego-turns).

What the other road users may do, which the STL driver plans against, is the
published figures the Scenario Editor's starter uses, and for a pedestrian the
fastest the scene has one walk. Change the document's parameters to change them.

#### By the clock or by the ego's place

A case of a list may name a `perception_mode`, as a T4 devkit's closed loop does:

* `replayer`, or none: the recording plays by the clock. The run is over after
  the recorded time, and times out after twice it.
* `reproducer`: the recording plays by [how far along the recorded
  drive](trajectory.md#by-the-egos-place) the ego has come, lights included. The
  run is over when the recording is, and times out after three times the
  recorded time, as the devkit's does.

The `reproducer` differs from the devkit's once the ego stands still where the
recorded one drove on. The devkit puts the ego back on the recording after 100
ticks. Here the ego is never moved: after 5 s the recording runs on by the clock
until the ego moves (the replay's `standstill_s`).

#### How tight the ego turns

A T4Scene gives the ego's length, width and wheelbase, not how tight it
turns, which the STL driver takes from `specified_vehicle.minimum_turning_radius_m`
and has no default for. The command takes it from, in this order, and says
which it used (#4644):

1. `--minimum-turning-radius METRES`, as given.
2. `--vehicle-info FILE`, the recorded vehicle's Autoware
   `vehicle_info.param.yaml`. Its `max_steer_angle` is the bicycle model's:
   at full lock the rear axle's centre is on a circle of
   `wheel_base / tan(max_steer_angle)`, and the radius is the outer front
   wheel's centre's, half the `wheel_tread` further out and a wheelbase
   ahead, so that a preview turns as tight as Autoware's vehicle model. Its
   `wheel_tread` is the track (`wheel_tread_m`) either way. The wheelbase is
   the scene's, where it has one: the document describes one vehicle, the
   recorded one steering as the `vehicle_info` says. Where the two
   wheelbases differ by more than a centimetre, the command says so.
3. Neither: the document has no radius, is still valid, and a preview refuses
   it until one is given.

One `--vehicle-info` serves every case of a list, so a list of one vehicle's
drives imports in one command. Nothing stands in for a missing one: a default
per kind of vehicle would hide that the number is a guess, and the tightest
turn a recording takes is not the tightest the vehicle can. The CARLA blueprint
the ego runs as (`--vehicle-type`) is not read either: the framework has no
blueprint's wheelbase or steering angle without a simulator to ask.

### A run back beside its recording

`scenario-document export-t4scene-runs` writes runs of imported scenes as
*executed* Scenes, a dataset (`t4_scene_dataset.v6`) that a T4 devkit's
closed-loop evaluators judge against the recorded one:

```bash
uv run scenario-document export-t4scene-runs --recorded dataset/index.json \
  --run scenarios/drive_0 out/drive_0 --run scenarios/drive_1 out/drive_1 \
  -o executed

# In the devkit's environment
t4e2e evaluate-executed-scenes --recorded dataset/index.json \
  --execution mine=executed/index.json --evaluators evaluators.yaml --output-dir results
```

Each `--run` is a directory `import-t4scene` wrote and its run's output
directory, which needs the trajectory log (`trajectory_log.enabled`, on by
default). An executed Scene has the recorded one's identity, map, frame, ego
shape and rows. Up to the row the scenario starts on, its rows are the
recording's: the history before the episode, and the state the run was put in.
The others are the run's:

* the ego, its middle where the run's vehicle had it: that vehicle may be
  another size than the recorded one;
* the replayed road users, where the simulator had them, with their recorded
  track ids, sizes and labels. Any other is `actor-<id>`.

It has no traffic lights and no route. The run's own verdict is the tag
`simulator_result:` `passed`, `failure` or, for an invalid run, `error`. A run
that ended early covers fewer rows. One that took longer than the recording, as a
`reproducer` case may, is cut at the recording's last row: `rows_left_out` in
`report.json` says by how many, and its `simulator_result:` is still of the whole
run. `report.json` says what became of each run.

A run is refused when it is not of these rows of this Scene (its ego starts over
0.5 m off, or its replayed road users are as far from the recorded ones, which is
not asked of a `reproducer` case), when it
started after the Scene's episode, or when the dataset has a run of the Scene
already.

## Sensor data

A trajectory log holds no sensor data; the run's [T4 dataset](t4_dataset.md)
does. With `t4scene.lidar` or `t4scene.cameras` (`--lidar`, `--cameras`,
`trajectory_log_to_t4_scene(..., lidar=True, cameras=True)`) a scene takes it
from `{stem}.t4/`, beside the log:

```bash
pip install 'autoware-carla-scenario[t4]'
uv run scenario scenario=cut_in/left ego.entity=carla_driver \
    t4.enabled=true t4scene.enabled=true t4scene.lidar=true t4scene.cameras=true \
    'driver.lidars=[{logical_id: lidar_top, position_z: 2.2}]' \
    'driver.cameras=[{logical_id: camera_front, image_width: 960, image_height: 540}]'
```

| T4Scene | From the dataset |
|---|---|
| `lidar` | The sweep (`LIDAR_CONCAT`, all the LiDARs as one cloud) as `float32` `[N, 5]`: x, y, z in `base_link`, intensity on the 0-255 scale, and the dataset's fifth column (-1: CARLA has no ring) |
| `cameras` | Every camera, in one order on every row: `name` (its channel), `image` (`uint8` `[H, W, 3]`, RGB, uncompressed), `camera2ego_rotation` (from the optical axes: x right, y down, z forward) and `camera2ego_translation`, `intrinsics` at the image's resolution, `distortion` (OpenCV's) |

- **A row has the newest data taken since the row before it**, its own tick
  included, and never data from after it. `timestamp_ns` of the sweep and of
  each image is the time it was taken, on the scene's clock, which may be
  before the row's. The policy's steps usually fall a tick off the scene's
  rows, and so does their data. With `t4scene.sensor_step_s`, "the row before
  it" is the row with sensor data before it: a sensor row has the newest data
  taken since the sensor row before it, however far back in that window it
  falls; the first looks back one `sensor_step_s`, as the others do.
- **A row nothing was taken for** has no sweep, or no cameras. A camera with no
  image on a row where another has one is there with its calibration alone.
- **The images are the dataset's**, decoded from JPEG
  (`driver.image_quality`): raise the quality for fewer artefacts. The images
  of a live scene (`driver.t4_scene_cameras`) are the pixels as rendered.
- **The frames come from `{stem}.t4.frames.json`**, which a run writes beside
  its dataset: a dataset stamps an image with its sample's time, not with the
  one it was rendered at. A dataset recorded before that file existed cannot be
  used, and neither can one whose `base_link` is not the scene's (another
  `--rear-axle-offset`).
- **A scene is one Protobuf message, under 2 GiB**, and images are stored
  uncompressed: about 320 images of 1920x1080. More is refused before any is
  read, saying how much further apart `t4scene.sensor_step_s` has to put them.

As a run ends, a scene whose sensor data is missing or does not fit is written
without it, with a warning; `scenario-t4scene` fails that log instead.

## Files

| File | What it holds |
|---|---|
| `{stem}.t4scene.pb` | One serialised `T4Scene` message: the whole run |
| `{stem}.t4scene.map.pb` | One serialised `MapResource`: the Lanelet2 map the run was on, which the scene's `map` names by SHA-256 |

The contract carries no map bytes in a scene, so the map is a file of its
own; a scene without one (`--no-map`, or a log whose map is not on this
machine any more) has no `map` and no `traffic_lights`, and writing it
removes the `{stem}.t4scene.map.pb` an earlier export left, which it does not
name.

Each file is written in one rename (a scratch file beside it, renamed over
it), so a run killed while it writes leaves no truncated message -- one that
would often still parse, as a shorter scene. The scene goes last, after its
map, and an earlier export's scene is removed first: a `.t4scene.pb` on disk
always has the map it names beside it.

## What goes where

| T4Scene | From the log |
|---|---|
| `scene_metadata` | `scene_id`: the live session ID when recorded, otherwise the log's stem; `recording_id`: the world's `episode`; `tags` (each `key:value`, as T4Scene requires): `source:autoware_carla_scenario`, `map:{name}`, and `result:invalid` (an invalid condition ended the run, which so did not test its scenario: the result's `verdict` is `invalid`, or, in a log written before the result had a `verdict`, the run did not pass and a condition of the role `invalid` is satisfied), `result:passed` (else, the result's `passed` is JSON `true`) or `result:failed` (anything else) when the run reached a verdict; `object_annotation_source`: `SIMULATOR`, the objects being the simulator's world state |
| `timestamps_ns`, `frame_indices` | One row every `--step` seconds (default 0.1 s, a multiple of the simulation tick). Each row has a timestamp in nanoseconds on the clock described above and a CARLA frame number |
| `current_index` | `--current-index` (default 0: the whole run is the recorded future) |
| `ego` | The actor whose role is `ego` or `hero` (a log has exactly one: one with none or more than one is refused), its motion in the contract's 3D fields, all in the scene's axes: `poses_3d` at its `base_link`, `velocities_3d` of its `base_link` (below), `angular_velocities_3d` (rad/s, from the ticks' `angular_velocity`); a reader derives the planar pose, velocity and longitudinal speed from them (the contract has no planar ego fields). Then `available`, `turn_indicators` (the log's `turn_indicators` records: disabled 1, left 2, right 3, hazard 4; unknown before the first), and its `shape` |
| `annotations` | Every other vehicle and walker within `--max-distance` (default 100 m) of the ego, as a box (the `boxes` group): its box's centre, size `(width, length, height)`, heading and quaternion, velocity, `labels` (`vehicle` 1, `bicycle` 6 for CARLA's bicycle blueprints, `pedestrian` 7) and `track_ids` (the CARLA actor id) |
| `traffic_lights` | One group per traffic light regulatory element of the map, its first element the round lamp of the CARLA light it shows: colour (red 1, yellow 2, green 3, else unknown 0), shape circle, status on (off for CARLA's `Off`, else unknown), confidence 1. Each arrow lamp the runtime lit green beside it (the log's `light_arrows`) follows as another element: green, shape left, right or up arrow, on. A consumer derives each lanelet's state from the map, as for any source |
| `map` | The `MapResource`'s SHA-256, `scope` full, with elevation, `map_id` `lanelet2-sha256:{the .osm file's SHA-256}` |
| `routes` | With a map, use the latest live route at or before each row, including route changes and explicit clears. Each segment names its sole lane as preferred. Older logs use `route` events, falling back to the path driven only for logs without route information. Omitted with `--no-route`. |

What the log does not hold is left out, never made up:

- **A row the log has no tick for** -- a tick without road users is not
  logged -- has its ego, objects and lights unavailable; rows are never
  interpolated.
- **The ego** has steering, acceleration, wheel base and goal only where supplied by the live driver observations. It has no angular velocity without `angular_velocity` and no turn indicators without `turn_indicators` records.
- **Other road users' turn indicators** are in the log but not in the scene:
  the contract has them for the ego only.
- **A vehicle's class** is `vehicle`: the log has its blueprint, not the
  `base_type` that says car, truck or bus.  CARLA's bicycles are the
  exception: their blueprints are known (`constants.CARLA_BICYCLE_BLUEPRINTS`,
  as WOSAC tells a cyclist), so they are `bicycle` (6).
- **A light's bulbs** beyond its round lamp and the arrows lit green: CARLA's
  light has one state, and the runtime keeps only the lit arrows.
- **An entity spawned hidden** is on the scene from its `spawn` record to its
  `despawn` record, both ticks included where they show it (a pre-tick spawn
  moved it before its tick, a post-tick despawn destroyed it after), not
  while it is parked out of sight.

### Unknown values

The log writes a value that is not finite (NaN or infinity, as CARLA may
report one) as `null`, which a reader takes for an unknown value
([trajectory log](trajectory_log.md)): any element of a tick's actor state,
of its `angular_velocity`, and of an actor's `extent` and `center`.  The
scene never writes one as available, and a null does not fail the log:

- **The ego's pose** (a position or rotation element) unknown on a tick makes
  that row one the ego is not on: `available` false, its pose and velocity
  masked, and its objects unavailable unless `--all-objects`.
- **The ego's velocity**: an unknown component is masked in
  `velocities_3d`, the others kept.
- **The ego's angular velocity**: an unknown component is masked in
  `angular_velocities_3d`, and the row's velocity gets no lever arm -- it
  is the origin's, as in a log without angular velocities.
- **The ego's box**: an unknown `extent` leaves the `shape` lengths it gives
  out, and without a `rear_axle` record (or `--rear-axle-offset`) its
  `base_link` is its origin, with a warning.
- **Another road user** whose position or rotation is unknown on a tick is
  left out of that row, as one whose height is unknown is off the scene;
  one whose `extent` or `center` is unknown has no box and is left out of
  every row; an unknown velocity component is masked in `boxes.velocities`.

## Frames

- The scene's axes are Autoware's `map` frame, the Lanelet2 map's, converted
  from CARLA's as the [trajectory log](trajectory_log.md#frames-units-and-time)
  says, with the `mgrs_offset` and `z_offset` of its `map` record. Both the
  scene and the map are registered at the identity (the scene's
  `global_origin_3d`, the map reference's `global_origin` and
  `global_origin_3d`), so a reader draws and scores one against the other.
- The ego's `base_link` is its **rear axle**, as in T4 data: where the run
  took it to be, which the log's `rear_axle` record says (where the ego put
  it: the driver policy's rig origin, the ROS 2 ego's odometry or the
  Autoware ego's `base_link`; else from the wheels, else the box), or `--rear-axle-offset` metres along its
  x axis; in a log without that record, half its box's half-length
  (`-0.5 * extent.x`, a quarter of its length) behind its origin, where
  the run takes it on CARLA UE5 (no wheel positions).
  `shape.base_link_to_front` is from there to its box's front, and
  `base_link_to_rear_axle` is 0. The offset may be any finite number
  (negative behind the origin, positive ahead of it); a `--rear-axle-offset`
  (or `rear_axle_offset_m`) of `nan` or `inf` is refused before anything is
  written, and so is a log whose `rear_axle` record holds one; so is a
  `rear_axle_offset_m` or record that is not a number (a boolean, a string
  such as `"1.5"`, `null` in a record), the error naming the setting.
- The ego's velocity is its `base_link`'s too. The log records its actor
  origin's, so the rigid-body lever arm is added: `v = v_origin + w x r`,
  `w` the tick's `angular_velocity` and `r` the rotated
  `(rear_axle_offset, 0, 0)`, in the map frame -- as the driver observations
  do (`ego_observation`). The forward speed is the same either way; a turning
  ego's sideways velocity is not (`yaw_rate * rear_axle_offset` of slip at
  the origin). A log written before ticks carried `angular_velocity` keeps
  the origin's velocity.
- A light shows a traffic-light regulatory element when it switches an
  OpenDRIVE signal (its `opendrive_id`) the element shows by roadgen's trace,
  where roadgen wrote one map from the other, or of the controller named after
  the element (`Controller_TL_{id}`, the Lanelet2-to-OpenDRIVE convention), as
  `TrafficSignalAction` maps them (`utils.light_binding`); else, for an
  element neither binds (every element of carla-ue5-maps' maps), when a
  point where the light stops its lanes is on a lanelet the element governs
  or within 50 m of lanelets before one -- the first such light, in the log's
  order. Those points are where its OpenDRIVE signal's `<validity>` lanes are
  stopped, just before the signal's `s`, as CARLA builds the trigger boxes
  (`utils.light_lanes.signal_stops`); only for a light whose signal names no
  lane, or a run without an OpenDRIVE file, its stop-line waypoints. That is
  how `carla_driver_interface.hdmap` finds a light on a Lanelet2 map: CARLA
  puts its stop waypoints where its own junction starts, often metres before
  the map's stop line. This lane match leaves out the lights the trace gives
  to other elements, or whose signals another element's controller controls:
  those show that element, not this one (#4346).

`scenario-t4scene` reads a map once however many of its logs ran on it.

## The map

The map is the run's own `.osm` (its path is in the log's `map` record;
`--lanelet2` and `--xodr` point at it when it has moved; an `--xodr` for a
log that names no Lanelet2 map, and is given no `--lanelet2`, is unused, with
a warning), read with the
projection the run read it with, and written in the contract's one profile,
`LANELET2_OSM` in `LOCAL_METERS`: OSM XML whose nodes carry their exact map
coordinates as `local_x`/`local_y`/`ele`, with auxiliary `lat`/`lon` that are
not a geolocation. Its SHA-256 is over the encoding, the projection and those
bytes. The SDK's `MapResourceStore.export_map` produces the resource and
`MapResourceStore.register` verifies it when reading.

## Reading it with T4Scene

The ACS environment already includes the SDK and Lanelet2. In a separate
environment install the [matching SDK](https://pypi.org/project/t4scene/1.1.0/)
with its `maps` extra.

```bash
pip install "t4scene[maps]==1.1.0"
```

```python
# Register Autoware map rules such as road_marking before loading Lanelet2.
import autoware_lanelet2_extension_python.regulatory_elements
from t4scene.protobuf import MapResourceStore, from_proto, t4_scene_pb2

store = MapResourceStore()
store.register(t4_scene_pb2.MapResource.FromString(open("Run.t4scene.map.pb", "rb").read()))
scene = from_proto(
    t4_scene_pb2.T4Scene.FromString(open("Run.t4scene.pb", "rb").read()),
    map_resources=store,
)
frame = scene.current_frame  # the row at current_index
```

`scene.frame_at(i)` reads any other row.

## The contract

ACS imports the Scene and map messages from `t4scene.protobuf`. The same SDK
encodes numeric arrays for live observations and log exports and decodes the
individual `PlanningOutput` and `ControlOutput` messages received over
`CarlaVehicleService.drive_carla`. The SDK checks field presence, shapes, masks
and finite targets. ACS checks the Scene timestamp and applies the simulator's
time units and steering convention.

### Driver decisions

With `t4scene.enabled=true`, a `drive_carla` policy using live T4Scenes records each new decision
once. The exporter writes `{stem}.t4scene.planning.pb` (PlanningOutputs) and,
only for a driver returning control targets, `{stem}.t4scene.control.pb`
(ControlOutputs). Each nonempty batch references the exported Scene through
`meta.scene_id`. The control targets precede conversion to vehicle actuators.

Join by simulation timestamp. The exporter checks the control target's actor
against the ego and its timestamp against the live observation for that tick.
A command already held on the first recorded tick keeps its pre-roll timestamp.
Decisions between exported Scene rows also keep their original timestamps.
The recording represents the executed episode and does not reproduce every
overlapping sensor history passed to the driver. Old logs without driver
observations cannot recover those decisions.
