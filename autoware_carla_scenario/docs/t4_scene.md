# T4 Scene

A run's [trajectory log](trajectory_log.md) can be written as a **T4Scene**:
the Protobuf exchange contract of [tier4/T4Scene](https://github.com/tier4/T4Scene)
(`t4_scene.proto`, release
[`v1.1.0`](https://github.com/tier4/T4Scene/tree/v1.1.0)), which its `t4scene` package decodes into
a `T4Scene` -- the scene a planner, a training pipeline or an evaluation tool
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
| `t4scene.step_s` | float | `0.1` | The scenes' time step, a positive multiple of the 0.05 s tick (`--step`); another value, a bool (`true`, which would otherwise read as 1 s) or a string is refused before anything runs; `null` is the default |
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
| `driver.t4_scene_map` | `run` or `map_set` | `run` | The scenes' map: the run's Lanelet2 map, or the map set's (`map_dir`: roadgen's from the world's OpenDRIVE, or `lanelet2_path`), the one a policy reading the egodriver observations is given. The route and the lights are placed on it |
| `driver.t4_scene_cameras` | bool | `false` | Also put the `driver.cameras` images on the current row, as `[H, W, 3]` RGB `uint8`; needs `driver.t4_scene` and a camera |

Each scene is what the log converts to (below), built as the run goes from the
same records (`t4_scene.live`): history only, the current row last -- the
drive's own tick -- and the rows before it 0.1 s apart, counted back from it,
its states unrounded (the log keeps millimetres). The rows are anchored on the
drive, not on the run's first tick, so a `driver.policy_timestep_s` that is not
a multiple of 0.1 s (0.05, 0.15 s, ...) still shows the policy its own tick,
with the current sweep on it at its true time. Every row's time is the run's
clock on its frame: nanoseconds since the run's first frame -- the frame the
trajectory log's `t` = 0 is on, the exported scene's first row (below) -- so a
frame has the same time in a live scene as in the log and its export. A
run-up's rows (`driver.warmup_s`), before that frame, are negative. While the
run-up lasts, before the run's clock starts, the scenes' times count from
their first tick instead; they move to the run's clock once, on its first
tick, and stay there. That is not the policy's own clock, which stamps the
egodriver observations' sensor data and reads 0 on the frame its session
started ([A stack serving the policy's world](driver_interface.md#a-stack-serving-the-policys-world-driverbridge)):
the two differ by the run-up and the runner's brake-release ticks. A drive a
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
-- front tyres' angle and odometry times; the first LiDAR's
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
  rows, and so does their data.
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
| `scene_metadata` | `scene_id`: the log's stem; `recording_id`: the world's `episode`; `tags` (each `key:value`, as T4Scene requires): `source:autoware_carla_scenario`, `map:{name}`, and `result:passed` (the result's `passed` is JSON `true`) or `result:failed` (anything else) when the run reached a verdict; `object_annotation_source`: `SIMULATOR`, the objects being the simulator's world state |
| `timestamps_ns`, `frame_indices` | One row every `--step` seconds (default 0.1 s, a multiple of the 0.05 s tick) from the first tick to the last: nanoseconds since the first tick, and the CARLA frame of each row |
| `current_index` | `--current-index` (default 0: the whole run is the recorded future) |
| `ego` | The actor whose role is `ego` or `hero` (a log has exactly one: one with none or more than one is refused), its motion in the contract's 3D fields, all in the scene's axes: `poses_3d` at its `base_link`, `velocities_3d` of its `base_link` (below), `angular_velocities_3d` (rad/s, from the ticks' `angular_velocity`); a reader derives the planar pose, velocity and longitudinal speed from them (the contract has no planar ego fields). Then `available`, `turn_indicators` (the log's `turn_indicators` records: disabled 1, left 2, right 3, hazard 4; unknown before the first), and its `shape` |
| `annotations` | Every other vehicle and walker within `--max-distance` (default 100 m) of the ego, as a box (the `boxes` group): its box's centre, size `(width, length, height)`, heading and quaternion, velocity, `labels` (`vehicle` 1, `bicycle` 6 for CARLA's bicycle blueprints, `pedestrian` 7) and `track_ids` (the CARLA actor id) |
| `traffic_lights` | One group per traffic light regulatory element of the map, its one element the round lamp of the CARLA light it shows: colour (red 1, yellow 2, green 3, else unknown 0), shape circle, status on (off for CARLA's `Off`, else unknown), confidence 1. A consumer derives each lanelet's state from the map, as for any source |
| `map` | The `MapResource`'s SHA-256, `scope` full, with elevation, `map_id` `lanelet2-sha256:{the .osm file's SHA-256}` |
| `routes` | With the map, the route the ego was driving to its goal at the decision anchor, as the log recorded it (a `route` record: the lanelets a driver policy's road ahead ran along, [Trajectory Log](trajectory_log.md)); in a log with none, the lanelets the ego drove along, in order. One route (no `preferred_lane_ids`, no `timestamp_ns`) that every row's `indices` entry points at: its `base_link` on the rows it is on, a point a metre, walked along the map's lane graph as a live scene's road ahead is (`RouteGraph.match`: straight on, through a junction's branch, across a lane change). None when the ego hardly moved or drove on no lanelet, or with `--no-route` |

What the log does not hold is left out, never made up:

- **A row the log has no tick for** -- a tick without road users is not
  logged -- has its ego, objects and lights unavailable; rows are never
  interpolated.
- **The ego** has no accelerations or steering, and its
  `shape` no `wheel_base`; nor angular velocity in a log without the ticks'
  `angular_velocity` (one written before it was recorded); nor turn indicators in a log without
  `turn_indicators` records (one written before they were recorded).
- **Other road users' turn indicators** are in the log but not in the scene:
  the contract has them for the ego only.
- **A vehicle's class** is `vehicle`: the log has its blueprint, not the
  `base_type` that says car, truck or bus.  CARLA's bicycles are the
  exception: their blueprints are known (`constants.CARLA_BICYCLE_BLUEPRINTS`,
  as WOSAC tells a cyclist), so they are `bicycle` (6).
- **A light's bulbs** beyond its one round lamp: CARLA's light has one state.
- **The route the ego was given** -- the scenario's waypoints, or the one
  Autoware planned -- is not in the log: the scene's route is the one it
  drove, without the lanelets beside it that a planned route also holds.
- **No goal.**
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
  OpenDRIVE signal (its `opendrive_id`) of the controller named after the
  element (`Controller_TL_{id}`, the Lanelet2-to-OpenDRIVE convention, as
  `TrafficSignalAction` maps them); else, for a map without such controllers
  (roadgen's, carla-ue5-maps'), when one of its stop-line waypoints is on a
  lanelet the element governs or within 50 m of lanelets before one -- the
  first such light, in the log's order. That is how
  `carla_driver_interface.hdmap` finds a light on a Lanelet2 map: CARLA puts
  its stop waypoints where its own junction starts, often metres before the
  map's stop line.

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
bytes. This is T4Scene's own encoding (`t4scene.protobuf._lanelet.osm_bytes`),
reimplemented on Lanelet2 so that writing a scene needs no `t4scene` install;
its `MapResourceStore.register` verifies it.

## Reading it with T4Scene

The `t4scene` package (with its `maps` extra for the map) reads both files.
It is not on PyPI; install it from the release the contract was copied from
(`pip install "t4scene[maps] @ git+https://github.com/tier4/T4Scene.git@v1.1.0"`):

```python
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

`proto/t4scene/` holds tier4/T4Scene's
`t4scene/proto/t4_scene/protobuf/t4_scene.proto` and the files it imports,
`common.proto` and `objects.proto`, at its release `v1.1.0`, copied byte for byte (Apache-2.0, its `LICENSE` beside them); their Python
modules are generated into
`t4_scene/_proto/` by `scripts/compile_protos.py` ([proto/README.md](https://github.com/autowarefoundation/autoware_carla_scenario/blob/master/autoware_carla_scenario/proto/README.md)).
Their descriptors keep T4Scene's names (`t4_scene/protobuf/t4_scene.proto`, ...)
and package, `t4scene.protobuf`, so the bindings of the `t4scene` package 1.0.0
or later and these load into one process; an earlier `t4scene` names the files
otherwise, and protobuf refuses the second of the two
([Migrating](migration.md#the-vendored-t4scene-contract-follows-t4scene-v110)).
The outputs T4Scene defines beside the scene (`PlanningOutputs`,
`PerceptionOutputs`, `ControlOutputs`) are not written, so not vendored. When T4Scene changes its contract, copy the files again from
that revision and regenerate.
