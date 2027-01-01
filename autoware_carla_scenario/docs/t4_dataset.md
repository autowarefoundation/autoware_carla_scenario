# T4 Dataset

With `t4.enabled=true` each run is also written as a **T4 dataset**, TIER IV's
nuScenes-style format, which [t4-devkit](https://github.com/tier4/t4-devkit)
reads (`t4_devkit.T4Devkit`) and checks (`t4sanity`). Its sensors are the
driver policy's -- the LiDARs and cameras `driver.lidars` and `driver.cameras`
list ([External Driver Interface](driver_interface.md)) -- and a key frame is
a policy step (`driver.policy_timestep_s`): the ego's pose, the LiDARs' sweeps
as one `LIDAR_CONCAT` cloud in the ego's frame, a frame of every camera, and
the box of every vehicle and pedestrian near the ego, which CARLA knows
exactly.

```bash
pip install 'autoware-carla-scenario[t4]'
uv run scenario scenario=cut_in/left ego.entity=carla_driver t4.enabled=true \
  'driver.lidars=[{logical_id: lidar_top, position_z: 2.2}]'
```

With `driver=hyperion` the sensors are NVIDIA DRIVE Hyperion 8's seven cameras and
its top LiDAR, whichever entity drives the ego: the dataset's channels are then
`CAMERA_FRONT_WIDE_120FOV`, `CAMERA_CROSS_LEFT_120FOV`, ... and `LIDAR_CONCAT`
([The Hyperion rig](driver_interface.md#the-hyperion-rig)):

```bash
uv run scenario scenario=cut_in/left driver=hyperion t4.enabled=true
```

Where the data comes from:

- **An ego driven by a driver policy** (`ego.entity=carla_driver`) feeds the
  dataset what it sends the policy: the sweeps, already in the rig frame, and
  the camera frames, already JPEG (`driver.image_quality`). The dataset renders
  and encodes nothing of its own. A sweep the policy gets can be from a tick
  before its step (a LiDAR sweeps once a policy step); the key frame is then
  that tick's, with its ego pose and boxes, as with the recorder's own LiDARs.
  A sweep from before the recording started, or older than the ticks the
  recorder keeps, is dropped (logged at debug level); one taken on the tick
  the recording starts on is kept, as Rerun's sensor recording keeps it. A
  camera frame carries the tick it was rendered on too (#951). Without a
  LiDAR, the oldest camera frame's tick is the key frame. With one, a camera frame rendered on another
  tick than the sweep (a camera faster than the LiDAR, or on the other ticks
  of its interval) still goes on the step's key frame, at most a policy step
  off: the dataset stamps a sample's data with the sample's time, and such a
  camera's frames would otherwise never be written. A camera frame is
  written once: a camera slower than the policy hands it the same frame on
  its next step, which is dropped even when it is after the key frame written
  last (a sweep older than the step, or another camera, put that key frame
  before it), so it neither shows twice nor pulls the step's key frame back
  onto its tick (#2352). Without a LiDAR the samples can still be uneven
  when a slow camera's new frames are older than the other cameras': each
  such frame puts its step's key frame back onto its own tick (a camera
  rendering on each step beside one rendering every other step, a tick
  before it, gives samples 150 and 50 ms apart), since the writer stamps
  every camera's data with the sample's time. A step whose every fed
  item is dropped -- a camera slower than the policy hands it the frame
  written already -- is no key frame: every sample has sensor data. The entity attaches its
  LiDARs only for the policy's `renderer_data`, so `driver.lidars` with
  `driver.send_renderer_data: false` is refused before the run starts: the
  dataset would have no point cloud (#2208).
- **Any other ego** (Autoware, the autopilot, ROS 2) gets the same sensors put
  on it by the recorder, at the same rate; the recorder's writer encodes their
  frames. A tick waits (up to a second) for each sensor's data due on it, as
  CARLA delivers it on a thread of its own. Without a LiDAR, every key tick
  of the first camera's that came is written, oldest first -- an image that
  arrives late, with the next one, too -- once every camera's image of that
  tick is in, or when the next key tick is due (with those that came); the
  images still pending when the run ends are written before the dataset is
  finished (#3461).

The dataset is written by `autoware-carla-scenario-t4`, a Rust writer with a
PyO3 binding ([autoware_carla_scenario_t4](https://github.com/hakuturu583/autoware_carla_scenario_t4)), installed
with the `t4` extra. A run asking for a dataset without it is refused before
anything starts (exit code 2), saying how to install it. Recording is best
effort, like the [trajectory log](trajectory_log.md): an error is logged and
the dataset stops, it never fails the scenario. A key frame that fails
leaves no sample without sensor data behind (#2802): the writer cannot drop a
frame once begun, so what the frame reads from the world (the new road users,
the boxes, the ego's controls) and what the writer would refuse that can be
told beforehand (a box with a NaN position, or with a position or velocity
that is not finite under `t4.max_distance_m: null`; a fed camera frame that
is not a JPEG) are gathered before it begins the frame, and a failure there
writes no sample. Within the frame the sensor data goes in first, so a box the
writer still refuses (a velocity that is not finite, within
`t4.max_distance_m`) stops the dataset on a sample that has its sensor data.

Beside the dataset the run writes `{ScenarioName}.t4.frames.json`: for each
sample its timestamp, the CARLA frame it is of and the frame each camera's image
was rendered on, and where `base_link` is from the ego's origin. It is not part
of the T4 format; [T4 Scene](t4_scene.md#sensor-data) places the sensor data on
a scene's rows with it.

## Settings

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `t4.enabled` | bool | `false` | Write each run as `{ScenarioName}.t4/` |
| `t4.max_distance_m` | float or null | `100.0` | Annotate the vehicles and pedestrians within this distance of the ego, a positive, finite distance (another value is refused); `null` annotates all of them. An actor parked out of the world (a hidden spawn, a trajectory entity before its start) is never annotated; revealed, it is annotated from the frame it appears |
| `t4.mcap` | bool | `false` | Also write the key frames as a ROS 2 bag in MCAP, in the dataset's `input_bag/` ([MCAP](#mcap)); `true` or `false`, or one of their spellings as [the run's switches](usage.md#the-switches) take (`"false"`, `"off"`, `"no"`, `0` are false); anything else (`ture`, `2`) is refused, naming `t4.mcap`, even with `t4.enabled=false`; `null` is the default |
| `t4.workers` | int | `4` | Threads writing the files, counting the boxes' points and encoding the recorder's own camera frames; a positive integer (`true` or `2.5`, even `2.0`, is refused rather than read as a count) |
| `driver.lidars`, `driver.cameras` | list | | The sensors and their mounts |
| `driver.policy_timestep_s` | float | `0.1` | Seconds from one key frame to the next |
| `driver.image_quality` | int | `90` | The JPEG quality of the camera frames |
| `driver.rear_axle_offset_m` | float or null | `null` | Where the ego's `base_link` is (null: from the vehicle's wheels, else its box), unless the ego puts it elsewhere: a ROS 2 ego's `rear_axle_offset_m`, an Autoware ego's `base_link_offset_m`. The run's [trajectory log](trajectory_log.md) (its `rear_axle` record, so its T4Scenes) takes the same offset, by the same rule, so the two put `base_link` in one place |

A dataset needs at least one LiDAR or camera; without a LiDAR the first
camera's frames are the key frames. A batch takes the first case's settings,
as it does its traffic backend and its ODD -- a SLURM batch too, whichever
task runs a case ([SLURM](slurm.md)). It checks those alone (and asks for
the `t4` extra only for them), and warns that a later case's `t4.enabled` is
ignored when the first case does not set it.

## Performance

The dataset is written on every key frame of every run, so the run's own
thread does as little as it can:

- the CARLA states -- the ego's and every road user's -- go to the writer as
  one array, and the writer turns them into poses and boxes in the map frame;
- a sweep is copied once, into a buffer the writer reuses from frame to
  frame; nothing of it is touched on the run's thread;
- the writer's threads write the sweeps, count each box's points (on a grid
  over the boxes, so a point is tested against the few boxes around it),
  write the JPEG frames and encode the recorder's own camera frames, while the
  run goes on; at most a bounded number of files wait for them.

A key frame with two 60,000-point sweeps, a JPEG frame and 50 road users
costs the run's thread about 0.3 ms.

## Layout

```text
{ScenarioName}.t4/            the dataset (its id is the directory's name)
  0/                          its one version
    annotation/*.json         the tables
    data/LIDAR_CONCAT/00000.pcd.bin
    data/CAMERA_FRONT_WIDE_120FOV/00000.jpg
    map/lanelet2_map.osm      the Lanelet2 map the run was on, when it had one
    map/map_projector_info.yaml
    input_bag/                with t4.mcap: the ROS 2 bag (see MCAP)
      {ScenarioName}_0.mcap
      metadata.yaml
    status.json
```

| Table | What it holds |
|---|---|
| `scene`, `log` | One: the run's file stem, the scenario class, the ego's blueprint, the map |
| `sample` | One per key frame, linked frame to frame |
| `ego_pose` | The ego's pose at each key frame, with its `twist` and `acceleration` in its own frame |
| `sensor`, `calibrated_sensor` | `LIDAR_CONCAT` at the ego's origin, and each camera (its logical id upper-cased) with its mount and pinhole (or its lens, see [Frames](#frames)) |
| `sample_data` | Each sweep (`.pcd.bin`) and camera frame (`.jpg`) |
| `instance`, `sample_annotation` | Each road user, and its box at each key frame, with its velocity and `num_lidar_pts` |
| `category` | `car`, `truck`, `bus`, `motorcycle`, `bicycle`, `pedestrian` (from the blueprint's `base_type`), with a null `index` |
| `visibility` | One level, `unavailable`: the boxes are ground truth, their occlusion is not measured |
| `vehicle_state` | The ego's pedals and steering (in %), its gear and speed, at each key frame (the control and the speed both read on the key frame's tick) |
| `attribute`, `map` | No attributes; the map record names `map/lanelet2_map.osm` |

A sweep is T4's default layout: `float32` `(x, y, z, intensity, ring = -1)`
per point, every LiDAR's points of the key frame together, in the ego's frame.
The intensity is on T4's 0-255 scale, as Autoware's point clouds and the
[T4Scenes](t4_scene.md)' sweeps: CARLA's `[0, 1]` times 255
(`t4.INTENSITY_SCALE`), applied once as the sweep is written, whether the
recorder's own LiDAR took it or a driver policy's ego fed it.
Timestamps are Unix microseconds: the wall-clock time the run's clock
started, plus the simulated time since, so a key frame is stamped with its
tick's time, and key frames are normally one policy step apart: a slow
camera's older frame can pull a key frame back onto its own tick (samples
150 and 50 ms apart, see above), and a step is no key frame when nothing it took can be written (every fed item
dropped, or the recorder's own sweep not delivered in time).

## Frames

- The **map** frame is Autoware's: the Lanelet2 map's (CARLA's world frame
  with `y` flipped, plus the map's MGRS and elevation offsets; see
  [Trajectory Log](trajectory_log.md#frames-units-and-time)). Without a
  Lanelet2 map loaded it is CARLA's with `y` flipped.
- The **ego** frame (`base_link`) is at its rear axle, x forward, y left,
  z up: the driver policy's rig frame. `LIDAR_CONCAT`'s points are in it.
- A **camera**'s frame is the optical one (x right, y down, z forward); its
  intrinsics are the pinhole of its `fov` and resolution, with no distortion.
  Pixel coordinates are OpenCV's, as T4's: the centre of the top-left pixel
  is (0, 0), so a `W` x `H` camera's principal point is `((W-1)/2, (H-1)/2)`
  and its field of view's edges project to -0.5 and `W-0.5`.
  A camera with a `lens` of its own ([F-theta](driver_interface.md#a-camera-with-a-lens-of-its-own-drivercameraslens))
  is written as OpenCV's rational model fitted to the lens: its focal lengths
  and principal point, and `camera_distortion`
  `[k1, k2, p1, p2, k3, k4, k5, k6]`, T4 having no F-theta model. The fit is
  logged; for Cosmos3's front wide camera it is within 0.05 px out to the
  image's corners. t4-devkit v0.8.0's own projection (`view_points`) applies
  the distortion before dividing by depth, so project with OpenCV
  (`cv2.projectPoints`). A lens OpenCV cannot hold -- one skewed in its rows
  (`linear_cde`'s `e` != 0), or one no rational model fits -- is refused
  before the run starts, as a config error naming the camera
  (`t4: the lens of camera '<logical_id>' cannot be written to a T4
  dataset: ...`), rather than leaving every run without a dataset.
- A **camera**'s channel is its logical id upper-cased, so a camera the
  writer cannot declare is refused the same way, before the run starts
  (`t4: camera '<logical_id>' cannot be written to a T4 dataset: ...`): two
  cameras whose ids upper-case alike (`front` and `FRONT`), a camera whose
  channel is `LIDAR_CONCAT` while the rig has a LiDAR, and a channel the
  writer refuses -- empty, starting with `.`, or holding `/`, `\` or a NUL.
  Nothing is checked with `t4.enabled=false`.
- A **box** is its centre and orientation in the map frame, and its size
  `(width, length, height)`; velocities are in the map frame too. A
  pedestrian's velocity is measured from where it stood at the key frame
  before (one walking on CARLA's walker controller reports 0); every other
  road user's is the one CARLA reports.

## Reading it

```python
from t4_devkit import T4Devkit
from t4_devkit.dataclass import LidarPointCloud

t4 = T4Devkit("outputs/2026-10-22/10-00-00/CutInScenario.t4")
sample = t4.sample[0]
path, boxes, _ = t4.get_sample_data(sample.data["LIDAR_CONCAT"])  # boxes in base_link
points = LidarPointCloud.from_file(path).points                    # (4, N): x, y, z, intensity
```

`t4sanity` passes every check of severity ERROR. It warns of two things a
simulated run does not have: the ROS bag (`input_bag/`, STR005; with
`t4.mcap: true` the dataset has one, and only STR009 is left) and the point
cloud map (`map/pointcloud_map.pcd`, STR009). The tests read every dataset they
write back with t4-devkit v0.8.0, its latest release, and run its sanity
checker on it (`test_t4_dataset.py`). t4-devkit supports Python 3.10-3.12, and
its sanity checker needs `colorama`, which it does not declare.

## MCAP

With `t4.mcap=true` the dataset also holds its key frames as a ROS 2 bag, in
[MCAP](https://mcap.dev), where a T4 dataset keeps the bag it was made from:
`input_bag/{ScenarioName}_0.mcap` (the `ros2` profile, CDR messages, zstd
chunks) beside rosbag2's `metadata.yaml` (version 5, Humble's, which every
later rosbag2 reads). `ros2 bag info`/`ros2 bag play` (with
`rosbag2_storage_mcap`), Foxglove and the `mcap` CLI read it; it needs no ROS 2
install to write.

```bash
uv run scenario scenario=cut_in/left ego.entity=carla_driver t4.enabled=true t4.mcap=true \
  'driver.lidars=[{logical_id: lidar_top, position_z: 2.2}]'
ros2 bag info outputs/.../CutInScenario.t4/0/input_bag
```

It is written from the finished dataset, its tables and files, once the run
ends: it holds the dataset's samples, no more and no differently, and nothing
of it runs while the scenario does. Every message of a sample is stamped
(header and log time) with the sample's timestamp, in nanoseconds.

Of `sample_data`, only the key frames are written: the rows whose
`is_key_frame` is not `false` (a missing one counts as `true`; the
framework's own rows are all key frames, so its datasets give the same bag).
A recorded dataset's sweeps and camera frames between key frames carry their
sample's token too, but are left out, and the sample's `ego_pose` is a
key-frame row's.

| Topic | Type | What it holds |
|---|---|---|
| `/tf_static` | `tf2_msgs/msg/TFMessage` | `base_link` to each camera's optical frame (`<logical_id>/camera_optical_link`, the channel lower-cased), its `calibrated_sensor`; once, on the first sample, transient local (latched) |
| `/tf` | `tf2_msgs/msg/TFMessage` | `map` to `base_link`: the sample's `ego_pose` |
| `/localization/kinematic_state` | `nav_msgs/msg/Odometry` | The same pose, and the twist of `base_link` in its own frame (`ego_pose`'s `twist`, whose angular part is `yaw_rate, pitch_rate, roll_rate`: its `angular` is `x` the roll rate, `y` the pitch rate, `z` the yaw rate) |
| `/sensing/lidar/concatenated/pointcloud` | `sensor_msgs/msg/PointCloud2` | `LIDAR_CONCAT`'s sweep in `base_link`, its `.pcd.bin` as it is: `x, y, z, intensity` float32 fields (intensity on the 0-255 scale), the ring after them padding (a run with a LiDAR) |
| `/sensing/camera/<logical_id>/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | The camera's `.jpg`, byte for byte |
| `/sensing/camera/<logical_id>/camera_info` | `sensor_msgs/msg/CameraInfo` | Beside each frame: its size, and the dataset's intrinsics and distortion (`plumb_bob`, or `rational_polynomial` for a camera with a lens) |
| `/perception/object_recognition/ground_truth/objects` | `autoware_perception_msgs/msg/TrackedObjects` | The sample's annotations in `map`, as Autoware's tracker reports objects: `object_id` the instance token's 16 bytes, the class from the category (probability 1; see below), the box's pose (`orientation_availability` AVAILABLE) and its velocity turned into its own frame, a `BOUNDING_BOX` of `(length, width, height)`; no covariance, acceleration or angular velocity |

An object's class (`ObjectClassification`'s label) is its category's: the
framework's names, and T4's other exact ones, as they are -- `car` CAR (1),
`truck` TRUCK (2), `bus` BUS (3), `trailer` TRAILER (4), `motorcycle`
MOTORCYCLE (5), `bicycle` BICYCLE (6), `pedestrian` PEDESTRIAN (7), `animal`
ANIMAL (8). Any other name is read by its words, as the
[replay](trajectory.md#replaying-a-recordings-road-users-replaytrafficaction)
reads it (`replay.t4_dataset.kind_of_category`): a name with the word
`trailer` or `animal` is a TRAILER or an ANIMAL, else
the replay's kind gives the class (`vehicle.car` and
`vehicle.emergency (ambulance & police)` CAR, `vehicle.bus (bendy & rigid)`
BUS, `vehicle.bicycle` BICYCLE, `pedestrian.adult` PEDESTRIAN), and a name
that names no road user (`movable_object.barrier`) is UNKNOWN (0).

The message definitions are ROS 2 Humble's and `autoware_perception_msgs`'
(autowarefoundation/autoware_msgs 1.13.0, whose `TrackedObjects` is unchanged
on the wire since its 2024 releases), embedded in the package
(`_ros2_msgdefs.py`), and each type's definition is in the file as its schema,
so a reader decodes it without either installed. The bag is best effort as the
dataset is: a failure is logged, and the dataset stays. The bag and its
`metadata.yaml` are written to scratch files and renamed into place only once
both are whole, so a failed write -- or one from a dataset with no sample --
leaves an earlier bag and its `metadata.yaml` as they were, and a first one
leaves no `input_bag/`. It
uses the `t4` extra's `mcap` and `mcap-ros2-support`; a run asking for a bag
without them is refused before anything starts. Any finished T4 dataset can be
given its bag the same way: `autoware_carla_scenario.t4_bag.write_bag(
"Run.t4/0", "Run")`.

```python
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

with open("CutInScenario.t4/0/input_bag/CutInScenario_0.mcap", "rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    for _, channel, message, msg in reader.iter_decoded_messages(
        topics=["/localization/kinematic_state"]
    ):
        print(message.log_time, msg.pose.pose.position)
```

## The writer

`autoware_carla_scenario_t4.T4Writer` writes any scene, not only a CARLA run's:

```python
import numpy as np
from autoware_carla_scenario_t4 import T4Writer

w = T4Writer("MyScene.t4/0", scene_name="MyScene")
w.add_sensor("LIDAR_CONCAT", "lidar", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
w.begin_frame(1_700_000_000_000_000, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
w.add_annotation(7, "car", (10.0, 0.0, 0.75), (1.8, 4.0, 1.5), (1.0, 0.0, 0.0, 0.0))
w.add_lidar("LIDAR_CONCAT", np.zeros((100, 4), dtype=np.float32))
w.end_frame()
print(w.finish())
```

Poses are right-handed and quaternions `(w, x, y, z)`; `begin_frame_carla`,
`register_actor` and `add_carla_boxes` take CARLA's states instead. Tokens are
derived from `token_seed` (the scene name by default), so the same frames
written twice are the same dataset. Its sources, its own tests and its
releases are [hakuturu583/autoware_carla_scenario_t4](https://github.com/hakuturu583/autoware_carla_scenario_t4).
