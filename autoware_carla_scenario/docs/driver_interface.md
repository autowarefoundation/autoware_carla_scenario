# External Driver Interface

The ego vehicle in a scenario is normally driven by CARLA's TrafficManager. This page
describes the alternative: handing the ego to an **external driving policy** that plans
over gRPC, so a scenario becomes a test of that policy rather than of TrafficManager.

The wire contract is alpasim's `egodriver.EgodriverService`. Its policy side is
[**`carla-driver-interface`**](https://github.com/hakuturu583/carla_driver_interface)
(2.x), a light package (grpcio, protobuf, numpy, Pillow; Python 3.10+) a policy
depends on without pulling in the scenario framework. It is versioned on its own: the
framework requires `carla-driver-interface>=2.7.0,<3`, so a policy and a scenario
package can share an environment when the policy accepts 2.7.0 or a later 2.x.

A policy run as a separate process may be on another major. Each side declares the
**contract revision** it speaks (carla-driver-interface's major) in gRPC metadata, and
the framework declares its cameras in the policy's revision:

| Policy on | `rig_to_camera` the framework declares |
| --- | --- |
| carla-driver-interface 2.x (revision 2) | the camera's optical frame in the rig (x right, y down, z along the optical axis), as alpasim declares it |
| carla-driver-interface 1.x (declares no revision) | the camera body in the rig (x along the optical axis, y left, z up), as 1.x reads it |

Either way the pose is in the rig, whose origin is the rear axle (see
[Coordinate frames](#coordinate-frames) below), while a camera's `position_*` mount
is relative to the CARLA actor origin, the vehicle's centre, where CARLA attaches
it: the declared pose is the mount moved by the rear-axle offset, as the LiDAR's
sweeps and a [T4 dataset](t4_dataset.md)'s camera calibration are. The default
camera at `position_x: 1.5` on a car whose rear axle is 1.4 m behind its centre is
declared at x = 2.9 in the rig.

A 2.x policy is handed the optical frame either way, also by autoware_carla_scenario 4.x,
whose cameras its server translates. A revision the framework does not know fails
`start_session` with `ContractError`, before the scenario starts.

## Architecture

The scenario framework plays the **runtime** role: it owns the world, ticks the
simulation, renders observations, and asks the policy what to do. The policy is a
separate process serving `egodriver.EgodriverService`.

```mermaid
flowchart LR
    subgraph scenario["Scenario process (Python 3.10-3.14)"]
        SR["ScenarioRunner<br/>owns the world and the tick loop"]
        CDE["CarlaDriverEntity"]
        CAM["CarlaCameraSensor(s)"]
        TF["TrajectoryFollower<br/>pure pursuit + yaw-rate trim<br/>Autoware's PID longitudinal controller<br/>through the powertrain model"]
        SR -->|on_tick| CDE
        CAM -->|frames| CDE
        CDE --> TF
        TF -->|VehicleControl| SR
    end

    subgraph policy["Policy process"]
        P["egodriver.EgodriverService<br/>e.g. carla-driver-interface serve"]
    end

    CDE -->|"observations + drive()"| P
    P -->|"planned trajectory"| CDE
```

Each simulation tick, `CarlaDriverEntity` tracks the most recent plan and applies a
control. Every `driver.policy_timestep_s` it also submits fresh observations — camera
frames, the ego's pose and dynamic state at every tick since the previous step (the
egomotion history the upstream runtime sends), and a route window rolled forward from
the ego's current position (its rear axle) — and asks the policy to re-plan. Between policy steps the cached
plan keeps being tracked, which is how a policy slower than the simulation stays usable.

## Running a scenario against a policy

The scenario can serve the policy itself, in its own process, so one command runs
everything. Name the policy in `driver.policy` (a reference policy, or
`package.module:Class` for your own `BaseDriver`):

```bash
uv run scenario ego.entity=carla_driver driver.policy=route_follower
```

The policy is built once per run and served on a free local port; `driver.address`
is not used. Every scenario of a batch opens its own session on it, so a model is
loaded once. Over the wire nothing changes: by default the scenario still dials it
over gRPC, exactly as it dials a policy in another process, and with
`driver.transport=direct` it exchanges the same messages without a socket (below).

To run the policy as a process of its own (another environment, a GPU host, an
alpasim driver), leave `driver.policy` unset and start the policy first. It is a
server, and the scenario is the client:

```bash
# In the policy's own environment
uv run carla-driver-interface serve --policy route_follower --port 50051
```

Then run any scenario with the `carla_driver` ego entity:

```bash
uv run scenario ego.entity=carla_driver driver.address=localhost:50051
```

### How the run reaches the policy: `driver.transport`

| `driver.transport` | `driver.policy` set (the run serves it) | `driver.policy` unset (another process) |
| --- | --- | --- |
| `tcp` (default) | served on a free local port and dialled there | dials `driver.address` (`host:port`) |
| `unix` | served on a Unix socket in a directory of the run's own (`0700`, under `$TMPDIR`, or `/tmp`) | dials `driver.address`, which must name a socket (`unix:///run/policy.sock`) |
| `direct` | no socket: the run calls the policy's servicer through `carla_driver_interface.inprocess` | refused: a policy in another process has to be dialled |

```bash
uv run scenario ego.entity=carla_driver driver.policy=route_follower driver.transport=direct
# a policy in its own process, on a socket
uv run carla-driver-interface serve --policy route_follower --host unix:///run/policy.sock
uv run scenario ego.entity=carla_driver driver.transport=unix driver.address=unix:///run/policy.sock
```

Whichever it is, the policy sees the same alpasim `egodriver` messages: `direct`
still serializes every request and response to the bytes the wire would carry and
parses them on the other side, and its servicer is the one a server runs, with a
context that behaves as gRPC's (an abort is a `grpc.RpcError` with the same code and
details, the contract revision is negotiated through the same metadata). A policy
that is an alpasim driver therefore drives the same whether it is dialled over TCP
or called in-process; only the transport's cost goes (a sweep's megabytes are not
copied through the loopback twice per step). The one difference is a deadline
(`driver.timeout_s`): the policy runs on the run's own thread, so an overrun is
reported when its call returns rather than cut short.

Under the SLURM launcher every task serves its own policy, so neither `unix` nor
`direct` uses a port of its slot ([slurm.md](slurm.md)).

`ScenarioRunner` logs `Autopilot skipped for ego (id=…) — external control expected`
when the policy has taken over. Pass and fail conditions, recording, the trajectory log,
and sweeps all behave exactly as they do for a TrafficManager-driven ego.

## Configuration

The `driver` config group (`conf/driver/default.yaml`) holds the settings:

```yaml
driver:
  address: localhost:50051
  policy: null               # e.g. route_follower: served by the run itself
  transport: tcp             # tcp | unix | direct; see "How the run reaches the policy"
  output_mode: trajectory    # trajectory | control
  timeout_s: 60.0
  policy_timestep_s: 0.1     # a positive multiple of the 0.05 s tick; others are refused
  image_quality: 90          # JPEG quality, a whole number in 1-100
  warmup_s: 0.0              # run-up onto the spawn pose; see "Warming up a policy"
  route_horizon_m: 80.0
  route_resolution_m: 2.0
  rear_axle_offset_m: null   # null: from the wheels, else the box
  send_ground_truth: false
  send_renderer_data: true       # CARLA ground truth: lights, traffic, speed limit
  send_actor_ground_truth: true
  traffic_light_sight_distance_m: 60.0
  actor_horizon_m: 150.0
  actor_sensors: []          # see "Reporting only what the sensors see"
  actor_occlusion: false
  random_seed: null           # null: the run's seed (`seed`); else a whole number in 0..2**31 - 1
  cameras:
    - logical_id: camera_front_wide_120fov
      image_width: 960
      image_height: 604
      fov: 120.0
      position_x: 1.5
      position_z: 1.6
  control:
    lookahead_gain_s: 0.6
    wheelbase_m: 2.8
    max_steer_angle_deg: null   # null: the server's, 53 deg on CARLA 1.0, 56 on 0.10
    max_steer_angle_rad: null   # ... or the same in radians; set one of the two
    steer_exponent: null        # null: the server's, 1 (53 deg * steer) on CARLA 1.0, 2 (56 deg * steer**2) on 0.10
    yaw_rate_ki: 3.0            # integral trim on the measured yaw rate
    longitudinal_controller: pid  # Autoware's autoware_pid_longitudinal_controller
    delay_compensation_time: 0.17 # ... and any of its parameters, by name
    throttle_deadband: 0.3      # vehicle interface: least throttle to pull away
```

Every number in `driver` must be a number: an int or a float, never a boolean
or a string. Hydra reads `driver.policy_timestep_s=true` as a boolean, which
would otherwise be taken as 1 (a 1 s policy step), and a quoted `"0.1"` as a
string; both are refused as the config is read, naming the key. This holds for
the seconds and metres (`timeout_s`, `policy_timestep_s`, `warmup_s`,
`route_horizon_m`, `route_resolution_m`, `rear_axle_offset_m`,
`traffic_light_sight_distance_m`, `actor_horizon_m`, `t4_scene_history_s`,
`t4_scene_wheel_base_m`), for every number of a camera, its lens and a LiDAR,
and for `image_quality`, a whole number (see below) in 1-100: `90`, or `90.0`
kept as `90`.
Each is refused out of its domain too, naming the key
(`driver.route_horizon_m must be positive, got 0.0`): `warmup_s`,
`traffic_light_sight_distance_m` and `actor_horizon_m` must not be negative
(0 is no run-up, CARLA's own light trigger, and no road user reported),
and `warmup_s` must count in 0.05 s ticks without overflowing (no more than
about 9e306);
`route_horizon_m`, `route_resolution_m` and `t4_scene_wheel_base_m` (when not
`null`) must be positive; `timeout_s`, `policy_timestep_s` positive as well,
and `t4_scene_history_s` not negative.

The switches `send_ground_truth`, `send_renderer_data`,
`send_actor_ground_truth` and `t4_scene` are each `true` or `false`, or one of
their spellings as text in any case (`"false"`, `"no"`, `"off"`, `"0"`, and
`"true"`, `"yes"`, `"on"`, `"1"`), or the integer `0` or `1`, as the run's
other switches are ([The switches](usage.md#the-switches)). So a quoted
`driver.t4_scene='false'` is false, not true; anything else (`ture`, `2`,
null) is refused as the config is read, naming the key
(`driver.send_ground_truth must be true or false, got 'ture'`).
`driver.address` must be a non-empty string (`host:port`, or
`unix:///path/policy.sock`): `null` is refused too, naming the key, rather
than dialled as `None`; leave it out for the default `localhost:50051`.
`driver.policy` and `driver.map_dir` are each a non-empty string or `null`
(no policy served, no map written): an empty or blank string, `false` or a
number is refused as the config is read, naming the key
(`driver.policy must be a non-empty string, or null, got ''`).
`driver.map_formats` is a list of format names (`[lanelet2, opendrive]`),
each one of those [the map set](#the-map-as-files) is written in: a bare
string (`driver.map_formats=lanelet2`, which would be read as its letters)
and an unknown name are refused as the config is read, naming the key
(`driver.map_formats[0] must be one of [...], got 'lanelet3'`), and so is
`t4` without `driver.t4_scene`, which alone writes that format.

The same holds for `driver.control` (and `ros2.control`): each gain and limit
is a finite int or float (an int is read as a float), each `enable_*` switch a
boolean and `velocity_smoothing_window` a whole number, and a `*_deg` angle
must be a number too. A `null` setting is its default, as an absent one.
Each angle is set in degrees (`max_steer_angle_deg`,
`yaw_rate_trim_limit_deg`) or in radians (`max_steer_angle_rad`,
`yaw_rate_trim_limit_rad`), not both: setting both is refused, naming the two
keys (`driver.control.max_steer_angle_deg and max_steer_angle_rad set the same
angle, ...; set one of them to null`), since neither may silently win. `conf/driver/default.yaml` leaves both
of the full lock's null, so `driver.control.max_steer_angle_rad=0.6` and
`driver.control.max_steer_angle_deg=35` each work as an override.
What the controller divides by -- `wheelbase_m`,
`max_steer_angle_deg` (or `_rad`), `steer_exponent`, `min_lookahead_m` and
`velocity_lookahead_time` -- must be positive, and `max_lookahead_m` at least
`min_lookahead_m`. So must `max_steer_rate` (a steering rate limit of 0 would
not steer at all; a large one barely limits). The pedal values `stop_brake` and
`throttle_deadband` (0: no floor) and the low-pass gains `lpf_vel_error_gain`,
`lpf_acc_error_gain` and `accel_lowpass_gain` are in [0, 1], and
`lookahead_gain_s` is not negative. A value out of these bounds is refused
before the run starts, naming its key (`driver.control.steer_exponent must be positive, got
0.0`), not once the ego first steers.

Each `driver.cameras` entry needs its own `logical_id`, a non-empty string;
two cameras under one id are refused. Its `image_width` and `image_height` must be positive whole
numbers, its `fps` positive and finite, its `fov` in (0, 180) degrees -- CARLA
renders the pinhole of the horizontal `fov` -- and its mount (`position_x/y/z`,
`roll`, `pitch`, `yaw`) finite. A camera out of these bounds is refused as the
config is read, not when it attaches after the ego spawned.
The pinhole sent to the driver is in OpenCV's pixel coordinates (the centre
of the top-left pixel is (0, 0)): focal length `W / (2 tan(fov / 2))` for both
axes, principal point `((W-1)/2, (H-1)/2)`.

A camera renders at most once a 0.05 s tick, on a tick, so its frame period is
rounded to whole ticks: an `fps` above 20 delivers 20 frames a second, and an
`fps` whose `1 / fps` is not a whole number of ticks alternates between the two
around it (`fps: 15` sends a frame after 1, then 2 ticks: 15 on average, with
50 or 100 ms between frames). Neither is refused; the run warns once as the
config is read, naming the rate the camera delivers, and the camera's
`CarlaCameraSensor attached` log line gives that rate (#2499). `fps` 20, 10,
5, ... are whole numbers of ticks.

A `null` setting of a `driver.cameras` or `driver.lidars` entry is its default,
as an absent one, the way a ROS 2 camera's is: `logical_id: null` is
`camera_front_wide_120fov` (a LiDAR's `lidar_top`), `fov: null` 120 degrees,
`range_m: null` 100 m; `lens: null` is CARLA's pinhole and a LiDAR's
`noise_seed: null` the run's seed, as by default. An entry refused names
itself by its place in the list and its logical id
(`driver.lidars[1] ('lidar_rear'): LiDAR channels must be positive`), and
`driver.cameras` and `driver.lidars` must each be a list of mappings.

A whole number is an integral value: `960`, or `960.0` (or `9.6e2`), which is
kept as the int `960`, so the policy's `CameraSpec` resolution (an integer
protobuf field, which refuses any float) is given `960` and CARLA
`image_size_x="960"`. `960.5`, NaN, infinity, a boolean and a string are
refused, naming the field, as the config is read. Every whole-number setting
of a camera, a LiDAR or the ROS 2 ego follows this rule, as a seed does
(`noise_seed`, `driver.random_seed`).

### A camera with a lens of its own: `driver.cameras[].lens`

A camera's frames are CARLA's pinhole of its `fov` unless it says otherwise. A
[carla_canvas](usage.md#rendering-sensors-with-carla_canvas) renderer may draw
a camera through another lens: the Cosmos3 world model
([cosmos3-canvas](https://github.com/hakuturu583/cosmos3-canvas)) draws only its
Hyperion 8 cameras, each through its F-theta fisheye lens. Such a camera carries
its `lens`, so the policy and a [T4 dataset](t4_dataset.md) are told what the
frames are:

```yaml
driver:
  cameras:
    # python -m cosmos3_canvas.camera camera_front_wide_120fov
    - logical_id: camera_front_wide_120fov
      image_width: 832
      image_height: 480
      fov: 120.0
      lens:
        model: ftheta
        principal_point: [412.641208, 242.790324]
        pixeldist_to_angle_poly: [0.0, 0.00243165382, -4.05625414e-08, 6.10818843e-10, -9.93181484e-13, 8.73787714e-16]
        angle_to_pixeldist_poly: [0.0, 411.286296, 2.40299018, -16.2530848, 10.3586782, -3.39986006]
        max_angle: 1.226783919
        linear_cde: [1.00234926, 0.0, 0.0]
```

| Field | Meaning |
|---|---|
| `model` | `ftheta`, NVIDIA's F-theta model: the only one |
| `principal_point` | `[x, y]` in pixels (the centre of the top-left pixel is (0, 0)) |
| `pixeldist_to_angle_poly` | Radius from the principal point (pixels) to the angle from the optical axis (radians); coefficients from the constant term up |
| `angle_to_pixeldist_poly` | Its inverse, the angle to the radius; its linear coefficient, the focal length (pixels per radian at the centre), must be positive |
| `max_angle` | The largest angle the lens sees (radians) |
| `linear_cde` | `[c, d, e]`: `[[c, d], [e, 1]]` maps the radial offset to pixels; `c` must be positive |
| `reference_poly` | Which polynomial defines the lens: `pixeldist_to_angle` (default) or `angle_to_pixeldist` |

The policy is sent the lens as alpasim's `FthetaCameraParam`, in place of the
pinhole. The CARLA camera is still made with `image_width`, `image_height` and
`fov`: what the renderer reads to know which of its cameras it is.

### Driving with T4Scene outputs

`driver.carla_protocol=true` selects `CarlaVehicleService.drive_carla`, an
RPC that returns planning and control outputs, turn indicators and the
termination flag in one reply. Both sides need a version of
`carla-driver-interface` with this RPC. The default trajectory mode uses
alpasim's legacy trajectory API unless the CARLA protocol is selected.

With `driver.output_mode=trajectory` and the CARLA protocol selected, enable
`driver.t4_scene=true`. The policy serializes a T4Scene `PlanningOutput` into
`DriveResult.planning_output`. ACS takes candidate zero and places the future
poses relative to the observed ego pose at the Scene anchor. By default, the built-in Python
trajectory follower then tracks them. It accepts plans with or without the
optional velocity, acceleration and front wheel angle arrays and uses only
the poses and their timing. In control mode the policy can use those arrays
when computing its command.

`driver.output_mode=control` selects the CARLA protocol automatically. The
policy serializes its T4Scene `ControlOutput` into `DriveResult.control_output`;
it can also include the reference plan for logging. The command contains its
Scene timestamp, target tyre angle in radians (positive left) and signed
longitudinal speed in m/s (positive forward). When live T4Scenes are enabled,
the output must match the Scene anchor. ACS converts the positive-left target to the server's
Ackermann convention. UE CARLA takes positive-right steering. The pinned
mini-carla 0.15.1 takes positive-left steering. ACS holds the target
between policy steps. CARLA's Ackermann controller applies
the targets directly.

Both backends track speed internally. UE CARLA takes the absolute steering
rate and acceleration as limits. Mini-carla 0.15.1 uses the acceleration
magnitude to cap positive acceleration and applies its own steering dynamics.
Neither backend tracks signed acceleration or jerk directly. The trajectory
log retains the original fields in a separate `control` record for every
new target, including when control and planning use the same period.

For independent rates in control mode, set `driver.planning_timestep_s` for the plan and
`driver.policy_timestep_s` for control. Both run from the first live observation.
ACS calls the same RPC when either is due and sets
`CarlaRendererData.decisions.plan` and `.control` to request the corresponding
outputs. A policy should run only those decisions. It holds the latest validated command and
plan between their updates. The trajectory log writes one `control` record
per new target and one `plan` record per published plan. For 100 ms plans
and 30 ms controls, use `server.fixed_delta_seconds=0.01`. Both periods must
be whole multiples of the physics tick. A custom tick is currently supported
in control mode or with a local trajectory controller. Disable cameras, LiDARs
and T4 dataset sensors when using a custom tick.

During `driver.warmup_s`, ACS carries the ego while the policy receives its
observations. Set a warm-up long enough for the policy's required history if it
cannot return a command from the first row. A controller receiving live T4Scenes
continues to receive requests while ACS releases the brakes, without applying
its commands. The single-rate loop asks for a fresh command on the first
active tick. Independent rates keep their scheduled ticks through warm-up
and brake release. A missing, stale, or invalid command on an active control
decision ends the case.

### Tracking trajectories with a local controller

Use a fixed controller in ACS to compare planning policies. The policy only
supplies plans. ACS owns one controller instance per scenario attempt. For
example, with ROS 2 and the Lockstep test tools in the ACS Python
environment and a live T4Scene map configured, add these Hydra overrides.
Replace the example wheelbase with the actual value for the simulated vehicle.
If a launcher clears the Python search path, source the ROS workspace inside
the ACS process launcher before running `scenario`.

```text
driver.output_mode=trajectory
driver.carla_protocol=true
driver.t4_scene=true
driver.t4_scene_wheel_base_m=3.02455322265625
driver.trajectory_controller=autoware_carla_scenario.driver.lockstep:trajectory_controller
driver.trajectory_controller_config=/absolute/path/to/controller.yaml
driver.planning_timestep_s=0.1
driver.policy_timestep_s=0.03
server.fixed_delta_seconds=0.01
driver.cameras=[]
driver.lidars=[]
```

ACS requests a plan every 100 ms with `decisions.plan=true` and
`decisions.control=false`. The client decodes the plan once. The follower
receives the full `PlanningOutput`, including any velocity, acceleration
and front wheel angle arrays. Plan markers use only candidate zero's poses
and times. Every 30 ms the follower uses the latest live T4Scene and its
last plan. Control-only ticks make no policy calls. When both clocks are
due, the follower accepts the new plan before calculating the command.
The warm-up and brake release rules above apply to both modes.

Both modes use the same `AckermannActuator`. It checks the timestamp and
CARLA numeric range, holds a copy of the latest target between decisions
and applies the simulator's steering convention. A new control decision
invalidates the old target. Neither mode constructs the pedal follower.

In trajectory mode, `LockstepFollower` keeps the plan, its original pose and
the ROS node together for one scenario attempt. ROS timers first fire after
one period. If control starts at zero, the adapter offsets the ROS clock,
feedback and plan stamps by one period for that session, then maps commands
back to the original Scene clock. This adds no simulation tick or input delay.

The follower runs the Autoware trajectory follower component using
[autoware_testing](https://github.com/autowarefoundation/autoware_core/pull/1594).
Build and source a ROS 2 workspace containing that package,
`autoware_trajectory_follower_node` and `t4scene_ros`. The ACS interpreter must
match the workspace Python ABI. Only one active ROS context per process is
supported. The example above reads this controller file.

```yaml
params_dir: ./vehicle
controller_files:
  - nearest_search.param.yaml
  - trajectory_follower_node.param.yaml
  - pid.param.yaml
  - mpc.param.yaml
  - vehicle_info.param.yaml
control_period_s: 0.03
```

Resolve the parameter directory relative to the controller file. Supply
ROS parameter files for the vehicle being simulated. ACS checks the wheel
base and control period. This adapter supports forward trajectories and uses
the first candidate. Supply a new plan before the previous horizon expires.

The trusted `module:factory` setting executes Python code in the ACS process.
The factory takes the configuration path and returns an object with
`period_ns`, `step(scene, plan, *, control)` and `close()`. Its period must
match `driver.policy_timestep_s`. The in-process interface takes the live
`t4_scene_pb2.T4Scene` and an SDK `PlanningOutput` (or `None`). It returns an
SDK `ControlOutput` directly. Only CDI needs serialized messages. Return `None` on
plan-only ticks and until a plan is available. ACS closes the controller at
session teardown. Leave both controller settings unset to keep the built-in
follower without installing a ROS runtime.

To check the installed node, set `ACS_LOCKSTEP_CONFIG` to the controller
file and run `test_lockstep_controller.py` in the ACS ROS environment.

### How the pedal follower tracks a plan

Without either controller, `PedalTracking` handles the original CARLA
`VehicleControl` path. Other users of the Python follower can continue to
run without ROS.

`TrajectoryFollower` (`driver/control.py`) does what Autoware's control stack does
behind an end-to-end planner:

- **Speeds on the plan.** A plan is poses and times. The speeds Autoware's controller
  reads off a trajectory are put on it as `autoware_tensorrt_e2e` puts them on its own
  (`autoware_diffusion_planner`'s `get_trajectory_from_poses`): each point's speed is
  its distance from the previous point -- the first point's from where the ego was as
  the plan arrived -- over the plan's time step; then a forward moving average over
  `velocity_smoothing_window` (8) points, the tail keeping the last average. While the
  ego moves, the first average to fall below `stopping_threshold` (0.3 m/s) stops the
  plan there. Each point's acceleration is the change of speed to the next.
- **Longitudinal.** A port of `autoware_pid_longitudinal_controller` with the defaults
  of its `param.yaml`, under its parameter names. The plan is read spatially: the
  stop distance is the arc length from the ego to the plan's first zero-speed point
  (or its end). STOPPED departs once that is over `drive_state_stop_dist` (0.5 m),
  DRIVE stops through STOPPING (smooth stop) once it is under
  `stopping_state_stop_dist`, STOPPED holds `stopped_acc`, and an overshoot of
  `emergency_state_overshoot_stop_dist` brakes at `emergency_acc` (EMERGENCY). DRIVE
  follows the speed at the point the ego will be at after `delay_compensation_time`,
  with Autoware's velocity lookahead feedback (or, with
  `enable_velocity_lookahead_feedback: false`, its PID and feedforward), within the
  acceleration and jerk limits.
- **Lateral.** Pure pursuit on the plan's points, with an integral trim on the
  measured yaw rate -- or, with `driver.lateral.controller: mpc`, Autoware's TSO and
  MPC (below).
- **Vehicle interface.** The asked acceleration becomes pedals through the ego's
  powertrain model, read from its CARLA physics control, as Autoware's
  `raw_vehicle_cmd_converter` does with its accel and brake maps. The model lets a
  standing car move at any throttle while CARLA 0.10's MKZ stays put below 0.25.
  A plan pulling away at a crawl asks a standing car for a throttle near 0.23, so
  `throttle_deadband` (0.3) floors the throttle of a standing car asked to speed up:
  it moves as a real car would creep.

What differs from Autoware, because CARLA or the plan has no counterpart:

- The plan carries no pitch, so there is no slope compensation; CARLA's towns are
  flat where the scenarios drive.
- The follower has no steering angle feedback: the steering counts as converged, so
  `enable_keep_stopped_until_steer_convergence` holds only the first tick of a
  departure, as Autoware's first check does.
- The ego is always under Autoware's control (AUTONOMOUS), and always in drive:
  the manual-driving transitions and reverse gear are left out.
- The ego's acceleration is estimated from its speed with
  `autoware_twist2accel`'s low-pass gain (`accel_lowpass_gain`, 0.9).
- The filters run per control step, at the simulation's 20 Hz rather than
  Autoware's 33 Hz.
- A plan's times come from its timestamps rather than the node's fixed 0.1 s, and
  the smoothing window is capped at one less than the plan's points; a 0.1 s plan
  gets Autoware's numbers. carla-driver-interface leads each plan with the ego's
  pose at the planning time; that anchor is the base the first speed is measured
  from (the node's ego position), not a point of the tracked trajectory. A plan
  without one is measured from where the ego is as it arrives. Either is latched
  with the plan.
- A plan of fewer than two points is ignored and the last one tracked on, as
  Autoware's `setTrajectory` does.
- So is a plan that is not all finite (a NaN or an infinity in a pose, or in a
  ROS 2 trajectory's speeds or accelerations), with a warning, the first time and
  then once in a hundred; with no plan before it, the ego is held. A non-finite yaw
  rate is not fed back, and a non-finite speed or ego pose, or a command that comes out
  non-finite gives no throttle and the stop brake, the steering held. No
  controller state is updated with a non-finite value, so one bad inference
  cannot latch in it. A policy's NaN or infinite orientation, which the plan's
  poses cannot carry, arrives as a NaN position at that pose, refused the same
  way, and the gRPC client warns of it, the first time and then once in a hundred.
- So is a plan whose timestamps do not strictly increase (a point stamped at or
  before the one before it, the anchor included), with a warning the first time
  and then once in a hundred, where its times make its speeds: always for
  `time_indexed`, and for `pid` unless the plan carries its own speeds and
  accelerations (a ROS 2 trajectory, Autoware's lateral chain's). Its speeds are
  distances over the times between points, which such a stamp would read as
  about 1e6 m/s.
- A follower taken over on a moving ego (the warm-up's hand-off, a spawn at
  speed, a new ROS 2 command source) starts in DRIVE rather than STOPPED, which
  would brake for a tick.
- The smooth stop fits the speed history of the delay's control steps: 3 at
  0.05 s, where Autoware keeps 5.

A ROS 2 `autoware_planning_msgs/Trajectory` is tracked on its own
`longitudinal_velocity_mps` and `acceleration_mps2`, every point kept (a stop
included) even when its `time_from_start` is not set.

A plan that dwells on the ego's spot -- the first eight speeds averaging to zero --
stops at its first point, and the ego stays STOPPED until a plan's stop point is
more than 0.5 m away, as Autoware's would. `longitudinal_controller: time_indexed`
selects the tracker this framework had before: the plan read on its own clock, a PI
on the speed it has the ego at *now* and a pull towards where it has it (`speed_kp`,
`speed_ki`, `integral_limit`, `position_gain`, `max_position_correction_mps`,
`speed_preview_s`, `stop_distance_m`); `RoutingAction` in `follow` mode drives timed
trajectories with it. Those keys are ignored, with a warning, for `pid`.

### Autoware's lateral chain: `driver.lateral`

`driver.lateral.controller: mpc` steers the plan the way the X2 does behind an
end-to-end planner, and the way tier4/OnePlanner's closed-loop replay emulates it
(`projects/resworld/closed_loop_control_chain`): `driver/autoware_lateral.py` ports
that chain's software half, so a policy sees the same controller in CARLA as in the
replay.

```text
the policy's plan (an ego point at its stamp first, as the e2e node publishes it)
  -> TrajectoryTimeSequenceRawOptimizer (trajectory_optimizer: tso): the plan
     re-solved as an OCP from the ego's measured speed, tire angle and
     acceleration at the stamp; warm start, temporal consistency, the previous
     trajectory on a failed solve, the steer hold of a stopped ego
  -> published publish_delay_s (0.078 s) after its stamp
  -> autoware_mpc_lateral_controller, temporal mode, every ctrl_period_s (0.03 s),
     with the node's stop handling, on a localization localization_lag_s (0.03 s)
     behind the ego, and the ego's measured tire angle (CARLA's front wheels)
  -> the tire angle, through `control`'s steering map to CARLA's steer
```

| Key | Default | Meaning |
|---|---|---|
| `controller` | `pure_pursuit` | `pure_pursuit`: `control`'s pure pursuit, the rest unread. `mpc`: this chain |
| `trajectory_optimizer` | `tso` | `tso` or `none` (the plan published as the node publishes it) |
| `mpc_param_file` | `""` | The MPC's ROS parameter file; empty: the bundled X2 file (`driver/params/mpc.param.yaml`) |
| `tso_param_file` | `""` | The TSO's; empty: the bundled X2 file (`driver/params/tso.param.yaml`) |
| `wheelbase_m` | `2.75` | The wheelbase the MPC and the TSO model (JPNTAXI's vehicle_info) |
| `publish_delay_s` | `0.078` | Stamp to `/planning/trajectory` (`PLANT_PUB_S`) |
| `localization_lag_s` | `0.03` | The EKF pose behind the vehicle (`PLANT_EKF_LAG_S`) |
| `ctrl_period_s` | `0.03` | The MPC's period |
| `mpc_companion` | `true` | `MPC_COMPANION=1`: no steer hold on stop, no confidence slew limit |
| `tso_v0_from_ego` | `true` | `TSO_V0=ego` |
| `tso_upstream_semantics` | `true` | `TSO_SEMANTICS=upstream` |
| `tso_bounds` | `true` | `TSO_BOUNDS=1` |
| `tso_t0_point` | `true` | `OPT_T0=1` |

The defaults are the replay README's command line. The longitudinal controller is
still `control`'s `autoware_pid_longitudinal_controller` port; it follows the
published trajectory -- the TSO's, on the TSO's own speeds and accelerations -- as
Autoware's does. Where the chain differs from the replay:

- The steering actuator and the yaw response are CARLA's vehicle physics, not the
  replay's identified X2 plant (`PLANT_SCHED`, `PLANT_CENTRE`, `PLANT_FRICTION`,
  `PLANT_YAW`); the MPC's command reaches CARLA through `control`'s steering map
  (`max_steer_angle_deg`, `steer_exponent`).
- The MPC ticks on its own 0.03 s clock, but CARLA steps every 0.05 s: a step runs
  the ticks that fell due within it, all on the pose at the step.
- The localization lag delays only what the controller reads; the policy is told
  the ego's own pose.
- The TSO's goal steer-zero mode is left out: the chain is not given the route goal.
- Until the first plan is published (the third tick at the defaults), a moving ego
  (a spawn at speed) tracks the policy's own plan, with `control`'s steering,
  rather than braking for want of a trajectory; an ego at rest is held.
- A plan with a non-finite position or orientation is refused: the chain keeps the
  previous plan and warns once a run. So is a plan whose timestamps do not
  strictly increase (the anchor included), with a warning of its own once a run.
  A TSO solution that is not finite is taken as a failed solve: as on any failed
  solve, the TSO's previous good trajectory is published if there is one, else
  the plan unoptimized (led by its own ego point, not a second one at the same
  stamp). A non-finite MPC command is not used either: the chain holds the
  previous command and resets the MPC's state to it, warning once a run, and the
  entity logs, once a run, when it steers by pure pursuit because the chain's
  angle was not finite.

### Warming up a policy

A policy that reads a history -- past LiDAR maps, the ego's past poses -- has
none at the first step and plans as if the ego had stood still: an ego spawned
moving brakes on those first plans. `driver.warmup_s` gives it a run-up instead:
the `warmup_s` before the scenario's first frame are played by rule, so that
everything arrives at its first-frame pose at its initial speed.

- Every vehicle with an initial speed, the ego among them, is put back along its
  lane by its initial speed times `warmup_s`, keeping its offset from the lane
  centre and its heading relative to the lane, and driven onto its pose. One with
  no initial speed stands on its pose. One whose lane ends sooner than that
  waits at the lane's end until it is due to leave; the ego reports a speed of
  zero to the policy while it waits, and its initial speed once it moves.
- Every pedestrian with an initial speed is moved in a straight line along its
  heading; one with none stands where it starts.
- The traffic lights are frozen, so the run-up spends none of their phases, and
  thawed on arrival. A light the scenario (a `TrafficSignalAction` in
  `register_init`, say) or a signal controller already froze stays frozen and is
  not thawed on arrival: a controller that starts with the run shows its first
  phase, frozen, from the init phase, so the run-up sees the junction the run
  starts from. One offset by a delay is CARLA's until its delay is over, and is
  frozen and thawed like any other light.

The policy gets every observation and plans all the way, but does not drive; the
scenario's clock starts, and the policy takes over, on arrival. Set `warmup_s` to
the history the policy reads (3 s for ResWorld's ego past).

`ego.entity` selects the entity and accepts four values:

| Value | Behaviour |
| --- | --- |
| `autopilot` (default) | CARLA's TrafficManager drives the ego. |
| `autoware` | Nothing drives the ego; the actor is left for an external stack. |
| `carla_driver` | An external policy drives the ego over the contract described here. |
| `ros2` | ROS 2 nodes drive the ego over DDS ([ROS 2 over DDS](ros2.md)). |

A policy is usually built for one rig, so a preset can choose the vehicle and cameras
along with the rest of the group. `driver=vision_pilot` is
[VisionPilot](https://github.com/autowarefoundation/vision_pilot)'s: a Lincoln MKZ with
one 1920×1280, 50° front camera at 10 Hz (its own CARLA rig), and it hands the ego to the
policy (`ego.entity: carla_driver`):

```bash
uv run vision-pilot-driver --model-dir <weights> --port 50051   # in vision_pilot
uv run scenario driver=vision_pilot
```

A preset extends `driver/default` (`defaults: [default, _self_]`) and may set `ego.*`,
since the `driver` group is composed after `ego`.

`logical_id` is the name the policy looks a camera up by, so it must match what the
policy expects. `carla-driver-interface`'s reference policies use
`camera_front_wide_120fov`.

### A stack serving the policy's world (`driver.bridge`)

A policy can drive in a world something else serves it -- splatsim rendering what
its cameras see, say -- that has to come up before the policy can drive, and has to
know where the run goes. `driver.bridge` gives the ego the same
[`AutowareBridge`](autoware.md) handshake an `ego.entity=autoware` run uses: the
framework hosts the bridge, the stack's interface node dials it, pulls the
scenario's mission (initial pose, goal, waypoints, at its `base_link`) and reports
when it is ready.

```yaml
driver:
  bridge:
    address: 0.0.0.0:50052     # AutowareBridgeConfig's fields
    ready_timeout_ticks: 1200
```

With a bridge the scenario needs a goal (`ego.goal_lanelet_id`, or one the scenario
derives), handed over when the scenario starts. Until the stack reports ready the
policy is not queried and the scenario's clock does not start; the policy then
starts -- its warm-up first, when `warmup_s` is set -- on the tick the stack turns
ready. A stack that is not ready within `ready_timeout_ticks`, or exits, ends the
run. The cameras and LiDARs keep rendering while the stack is awaited, but what
they rendered before that tick is never sent: it would carry a time before the
policy's clock started, so a camera or LiDAR with nothing newer sends nothing on
the first step, as one that has rendered nothing yet does (#2477). `null` (the
default) runs the policy alone, from the first tick.

The policy's clock reads 0 on the frame its session started (the tick the stack
turned ready, or the scenario's start without a bridge) and follows the world's
frames from there, ticks it was not told of included: the runner's brake-release
ticks before the first scenario tick count, so without a bridge or warm-up the
policy's time reads the runner's elapsed time plus those ticks (0.1 s) (#3414).

From Python the same is `CarlaDriverEntity(config, bridge=..., bridge_config=...,
launcher=...)`; a `launcher` starts and stops the stack per scenario, as it does for
Autoware.

## Using it from Python

Scenarios that build their ego themselves can attach the entity directly:

```python
from autoware_carla_scenario import CarlaDriverEntity, DriverClientConfig

scenario.ego_entity = CarlaDriverEntity(
    DriverClientConfig(address="localhost:50051", policy_timestep_s=0.1)
)
```

`ScenarioRunner` calls `BaseScenario.create_ego()`, which returns `ego_entity` when one
is set and otherwise instantiates `ego_type`. Assigning `ego_entity` is the supported
way to supply an entity that needs constructor arguments.

To test against a fake policy, pass a `BaseEgoDriverClient` implementation:

```python
CarlaDriverEntity(config, client=MyFakeDriverClient(config))
```

## CARLA ground truth

A driver ego is not steered by the scenario's cards, but two of them reach its
policy as requests in the payload below: a
`set_speed` card on the ego sets `velocity_limit_mps`, and a `lane_change` card
moves `lateral_offset_m`. The policy decides what to make of them -- stl_driver
drives to the limit and follows the route shifted by the offset, still keeping
clear of other road users -- and a policy that reads neither drives as before.
`lane_change_finished` is the offset ramped all the way in, not the ego
following it.

The alpasim contract has no field for a traffic light and none for other road users.
Both ride inside `DriveRequest.renderer_data`, an upstream-sanctioned `bytes` extension
point, as a serialized `carla_driver.v0.CarlaRendererData`:

| Field | Contents |
| --- | --- |
| `ego_traffic_light` | State of the light governing the ego lane |
| `ego_traffic_light_distance_m` | Distance to its stop line on the ego's own lane, **along the ego's heading**; negative once crossed or when no line applies |
| `speed_limit_mps` | Posted limit for the ego lane, 0 when unknown |
| `velocity_limit_mps` | The speed the scenario sets the ego (a `set_speed` card on it), as Autoware is given a velocity limit; unset until one does, 0 asks it to stand still. A policy keeps under it, in place of `speed_limit_mps` |
| `lateral_offset_m` | How far off the published route the scenario asks the ego to drive, positive left (a `lane_change` card on it: one lane width, ramped over `lane_change_length_m` of driving, as Autoware takes a side shift); 0 for none |
| `actors[]` | Other vehicles, pedestrians and props (`vehicle.*`, `walker.*`, `static.prop.*`, told apart by `type_id`): pose, bounding box, and velocity, all in the local frame |
| `weather`, `map_name`, `frame_id` | Scene context |
| `lidar[]` | One sweep per `driver.lidars` entry, packed `[N, 4]` float32 (x, y, z, intensity) in the rig frame |
| `map_id`, `traffic_lights[]` | With `driver.map_dir`: which map file set describes the world, and every light with its state and stop points |

On a step where collecting the ground truth failed, the payload still carries the
sweeps, the T4Scene and the scenario's requests, but no ground truth (no actors,
lights or map; `frame_id` 0): for everything but those, the same as a missing payload.

!!! warning "Turning this off is not a no-op"
    A policy reads the payload defensively — a missing one means "no light applies" and
    "no other road users" rather than an error. So `send_renderer_data: false` does not
    fail loudly. It silently disables every rule that depends on the world outside the
    ego. For a specification-driven policy such as
    [stl_driver](https://github.com/autowarefoundation/autoware_carla_scenario/tree/master/stl_driver) (in this repository), that is `stop_on_red`,
    `collision_free` and `safe_headway` — the car keeps driving and the rules simply
    stop applying.

### Finding the light that governs us

CARLA's `is_at_traffic_light()` answers a different question: whether the ego is inside
the light's *trigger volume*, which is about a metre thick along the road. A policy
asking CARLA therefore learns of a red light at the moment it arrives at it, when
stopping from any ordinary speed is already impossible.

So the lane graph is walked forward instead — up to `traffic_light_sight_distance_m` —
and any light whose stop line lies on one of those lanes governs us. Inside a junction
nothing governs us: having crossed the line, the thing to do is clear the box.

The point reported is not the stop waypoint itself but the **mouth of the junction it
governs**, reached by walking forward from the waypoint. Upstream measured stop
waypoints a median of 5.5 m short of their junction on `Town10HD_Opt`; a policy told to
stop there hesitates most of a car-and-a-half before the line a driver aims at.

A light governs every lane of its approach, each with a stop waypoint of its own, and
at a skewed junction a neighbouring lane's mouth can be metres nearer than the ego's.
So the distance is measured to the stop lines on the lanes the walk went down -- the
ego's own -- and to all of the light's only when none of them is on those lanes, or
no walk ran (a zero sight distance) (#2477).

The walk ends at a junction, or at `traffic_light_sight_distance_m`. A road that
never reaches a junction ends it too: a closed loop when the walk comes back to
where it has been, and any road after 10 000 steps of `route_resolution_m` (at
least a metre each). So `traffic_light_sight_distance_m: .inf` -- every lane up
to the next junction -- cannot freeze the run on a ring road.

This logic is ported from `carla_driver_interface`'s reference runtime
(`runtime/carla_world.py` at `af1dcd3`) so that a policy tuned against that runtime sees
the same numbers here.

### Reporting only what the sensors see

By default every road user within `actor_horizon_m` -- a circle around the ego -- is
reported in `renderer_data.actors`, whichever way it lies and whatever stands in
between. `driver.actor_sensors` narrows that to what the ego's sensors would see:

```yaml
driver:
  actor_horizon_m: 150.0
  actor_sensors:
    - {logical_id: front, position_x: 2.0, horizontal_fov_deg: 120.0, range_m: 120.0}
    - {logical_id: rear, position_x: -1.0, yaw: 180.0, horizontal_fov_deg: 90.0, range_m: 40.0}
  actor_occlusion: true
```

Each sensor is mounted on the ego in CARLA's convention, relative to the vehicle's
origin (`position_x` forward, `position_y` right, `yaw` in degrees, positive turning
right, 180 looking backwards), and sees the ground-plane sector of `horizontal_fov_deg`
(more than 0, at most 360, the default: all round) out to `range_m` (positive, or
`.inf`). It renders nothing: it only decides what the policy is told. An actor within
`actor_horizon_m` is reported when at least one sensor sees part of it: one of nine
points of its bounding box seen from above -- the centre, the four corners, the middles
of the four sides -- within that sensor's range and field of view.

With `actor_occlusion: true` a point also counts only when the straight line from the
sensor to it crosses no other road user's or prop's footprint. So a pedestrian behind a
parked truck is not reported until it steps out, and a car half behind another still
is. `actor_occlusion` needs `actor_sensors`; logical ids must be unique.

The check is planar and knows only the road users and props: there is no vertical
field of view, and buildings, terrain and the ego's own body hide nothing -- neither
CARLA's actor list nor mini-carla gives their geometry. An actor hides another by its
true box, whatever a [perception fault](#perception-faults) has the policy told of it;
a fault then applies to what is seen as before. `actor_sensors: []`, the default,
keeps the circle.

### LiDAR

The contract has no LiDAR submission RPC, so sweeps ride in `renderer_data` too. Each
`driver.lidars` entry mounts a `sensor.lidar.ray_cast` (mount in CARLA's convention, like
a camera) that sweeps once per policy step (`policy_timestep_s`), and each policy step
sends that sweep, already converted into the rig frame. The LiDAR turns once a tick
(20 Hz), so a sweep is one revolution, taken within its tick, and casts
`channels × round(points_per_second × 0.05 / channels)` points (CARLA rounds each
laser's count half away from zero) -- 60032 at the default 64 channels and 1200000 --
however long the policy step: copying a 10 Hz sensor's `points_per_second` gives half
its points a revolution, so double it to keep its angular density. The LiDAR's
`CarlaLidarSensor attached` log line gives the points a sweep, with that rounding
(#2499). The sweep may come from an
earlier simulation tick of the step than the one the step is sent on; it is stamped
with the tick it was taken on, not the tick it is sent on. A sweep that does not arrive
within a second is left out rather than replaced by an older one. CARLA first sweeps
a whole interval after the LiDAR is attached (its `sensor_tick` counts from the spawn),
so the first read waits only for a sweep that can have been taken by then, as a
camera's first read does: with a sweep every tick, that tick's; with a longer
`policy_timestep_s`, none (the first step may then send no sweep, and no warning is
logged for it) (#2228).

A policy does not see that transport: the servicer records each sweep before `drive` as
a `LidarFrame` in `session.frame_history`, beside the camera frames, and announces it
through `on_frame` -- the one path every sensor takes. `frame_history_length` applies to
both, and `session.latest_frame("lidar_top").as_array()` unpacks the `[N, 4]` points as
`latest_frame("camera_front").as_array()` decodes an image.

```yaml
driver:
  lidars:
    - {logical_id: lidar_top, channels: 64, range_m: 100.0, position_z: 2.0}
```

LiDAR logical ids must be unique non-empty strings, and every number a LiDAR takes must be finite:
`channels` and `points_per_second` positive whole numbers (`64`, or `64.0`
and `1.2e6`, which YAML reads as floats, kept as the ints `64` and `1200000`
for CARLA; not `64.5`), with at least half a point per laser per tick:
CARLA casts `round(points_per_second × 0.05 / channels)` points per laser each
tick and none when that rounds to 0, so `points_per_second` must be at least
`10 × channels` (640 for 64 channels; the error names both keys and that
minimum), `range_m` positive, `lower_fov_deg` below `upper_fov_deg`, both from
-90 to 90 degrees, `dropoff_general_rate` (the fraction of points CARLA drops at
random) from 0 to 1, `weather_noise` not negative, `noise_seed` a whole number
(`3` or `3.0`; not `1.9`, a boolean or a string) from 0 to 2147483647,
`fog_density_scale` positive.

CARLA's ray-cast LiDAR ignores the weather, so the sweep sent has the world's rain
(`precipitation`) and fog (`fog_density`, beyond `fog_distance`) put on it, read when the
sweep is first read (the frame it is first sent on, at most one sweep interval after
the frame it was taken on: weather changed between the two is put on it) -- what the weather rules render a run's rainfall rate and fog
visibility as, `environment.precipitation` and `environment.fog_density`, and
an `EnvironmentAction` mid-run set it alike
(`sensor/lidar_weather.py`):

* **attenuation**: a return at range `r` keeps `exp(-2 alpha r)` of its intensity and
  survives with that probability, so far returns thin out first;
* **range noise**: a normal error along the ray, growing with the distance travelled
  through the weather;
* **early returns**: a few beams come back off a drop or the fog a few metres out, at
  low intensity.

Each grows with its intensity (0-100). Clear weather leaves a sweep as CARLA cast it.

| Field | Default | |
|---|---|---|
| `weather_noise` | `1.0` | Scale of the weather noise: 0 off, 1 as tuned, more exaggerates it |
| `noise_seed` | `null` | Seed of the noise; with the sweep's frame counted from the LiDAR's first read (not the server's frame, which a reused server keeps counting across runs), it repeats a run's sweeps. Null takes the run's `seed`, mixed with the LiDAR's `logical_id`, so that LiDARs alike draw different noise on the same frame and each the same in every run of a seed; a seed given is used as it is, so two LiDARs given the same one draw the same noise |
| `fog_density_scale` | `server.fog_density_scale`, else `0.001` | The server's `carla.Weather.FogDensityScale`; normally left to `server` |

How thick a `fog_density` looks is the server's `carla.Weather.FogDensityScale`, and the
LiDAR's fog follows it so that it matches the cameras': the model is tuned at `0.01`, the
scale that draws fog a camera sees, and CARLA's default `0.001` gives a tenth of its fog.
`server.fog_density_scale` (a finite number above 0, as a LiDAR's own must be, or
`null`; anything else is refused before the run starts, LiDARs or none) sets both: a
server the run starts is started with
`-ExecCmds="carla.Weather.FogDensityScale <scale>"`, and every LiDAR that sets no scale of
its own takes it. A server already running keeps the scale it was started with (the run
warns), so start it with the same one. Built without the runner, pass
`fog_density_scale_args(scale)` (`autoware_carla_scenario.server`) as the server's
`extra_args` and the same scale to each LiDAR.

```yaml
driver:
  lidars:
    - {logical_id: lidar_top, weather_noise: 1.5}
environment:
  precipitation: 80   # heavy rain: sparser, noisier sweeps
server:
  fog_density_scale: 0.01   # fog the cameras and the LiDARs both see
```

### The map, as files

alpasim's services read a scene's map from its artifact, never off the wire; this is the
CARLA counterpart. With `driver.map_dir` set (and the `map` extra installed), the world's
OpenDRIVE is converted by [roadgen](https://pypi.org/project/roadgen/) at scenario start
and written to `<map_dir>/<map_id>/`, in the formats `driver.map_formats` names
(Lanelet2 by default; `lanelet2`, `opendrive`, `osm`, `clipgt` and `commonroad`, a
CommonRoad 2020a scenario), beside the OpenDRIVE source, roadgen's IR and its traces. `map_id`
is `<map name>-<first 12 hex digits of the OpenDRIVE's SHA-256>` (with the SHA-256 of
each file given rather than converted in it too: see below), so a set is written
once per map and a changed map gets a new id. The id does not depend on the formats:
a run asking for a format the set lacks writes it again with the formats it already
holds and the new ones, under the same id, so a set only grows -- except by a format
this version or its roadgen cannot write, which is dropped with a warning. A set whose
manifest records a `roadgen_version` other than the installed roadgen's (or none), or a
`sanitized_sha256` -- the SHA-256 of the OpenDRIVE as the framework's sanitizer gave it
to roadgen (`map.roadgen.xodr`) -- other than that of what the installed sanitizer gives
now (or none, as in a set written before it was recorded), has its converted formats
converted again, under the same id, when a run next asks for it; the formats given rather
than converted are kept as they are. The new set
is built beside the old one and renamed into its place whole. An old set a run could
neither replace nor put back (another run's set took its place meanwhile, or the run was
killed) stays in `<map_dir>/.<map_id>.*/old`: later runs read its formats into the set
they write, and never delete it.

Each step then carries only what changes: every light's state, named by its OpenDRIVE
signal id, with its stop points on OpenDRIVE lanes. A policy that sets `map_dir` (its
own copy of the directory) gets the set opened as `ctx.map`, and `ctx.stop_lines()`
resolves the lights through roadgen's traces into its format's own elements -- for
Lanelet2, the approach lanelet, the traffic-light regulatory element and the light's
line strings:

```python
class MyPolicy(BaseDriver):
    map_dir = "/shared/maps"   # the runtime's driver.map_dir, as this process sees it

    def drive(self, ctx):
        for stop in ctx.stop_lines():
            stop.state, stop.lane_ids, stop.position_local
```

A policy the run serves itself (`driver.policy`) shares the run's file system, so
the run gives it `driver.map_dir` when it names none of its own: set `map_dir` on
the run, and the policy gets `ctx.map`.

To hand the policy a Lanelet2 map of your own instead of roadgen's conversion, name it
with `driver.lanelet2_path`:

```yaml
driver:
  map_dir: /shared/maps
  lanelet2_path: /path/to/lanelet2_map.osm
```

The file is copied into the set as `lanelet2_map.osm`, as it is (with the
`map_projector_info.yaml` beside it, if any), and its content is part
of `map_id`, as is the projector's, so another file -- or the same file with
another projector, say another MGRS grid -- gets another set. A file with no
projector beside it keeps the id it had before projectors were part of it. roadgen is not needed unless
`driver.map_formats` names other formats too. The file carries no roadgen trace (the
manifest marks the format `"provided": true`, its trace empty), so `ctx.stop_lines()`
finds each light on the map instead (carla-driver-interface 2.3 and later):

- `lane_ids` are the lanelets the stop point lies on;
- `rule_ids` are the traffic-light regulatory elements of the first lanelets on or ahead
  of it that carry one, up to 50 m past its own lanelet, so a map may hang its lights
  off the approach or off the junction lanes past the line;
- `light_ids` are the line strings those elements refer to.

The map's `local_x` / `local_y` must be the `local` frame (CARLA's world with y
mirrored, as carla-ue5-maps' are). Nothing checks that the file and the world's
OpenDRIVE describe the same roads in the same frame.

roadgen validates the OpenDRIVE before it writes any format and has no option to skip
that: a map it refuses (`ValueError: the map failed validation (N issues): ...`) ends
the run at scenario start, before the driver session opens. The nishishinjuku fixture
map (`data/nishishinjuku_carla.xodr`) passes since its conversion with
autoware_lanelet2_to_opendrive v2.63.3 (#2065, [metrics.md](metrics.md)). On a map it
refuses, hand the policy its Lanelet2 map with `driver.lanelet2_path`: with the default
`driver.map_formats: [lanelet2]` nothing is left for roadgen to convert, so it is not
run at all (the set's IR and read trace are left empty). Any other format in
`driver.map_formats` still goes through roadgen, and fails the same way.

### Diagnostics coming back

`DriveResponse.debug_info.unstructured_debug_info` is decoded as
`carla_driver.v0.CarlaDriveDebugInfo` when it parses as one, surfacing the policy's name,
its inference time, and whatever scalars it chose to publish. They are logged every ten
policy steps. Anything that does not parse is left as raw bytes — the field is
deliberately unstructured, and a policy is free to use its own encoding.

## Turn indicators

A policy sets `DriveResult.turn_indicator`. The CARLA protocol returns the
indicator in `drive_carla` alongside any plan and control target. Legacy
egodriver clients fetch it with `get_vehicle_command` after each `drive`.
Servers without that endpoint leave the indicators unchanged.

The entity preserves all other lights. `NO_COMMAND` keeps the current
indicators, `DISABLE` turns both off, and `ENABLE_LEFT` or `ENABLE_RIGHT`
selects one side. These values match Autoware's `TurnIndicatorsCommand`.
T4Scene's `HAZARD` (4) lights both sides. The entity logs and ignores
unknown values.

Because the indicators are the CARLA vehicle's own lights, a scenario checks them with
`TurnIndicatorCondition` -- the policy signals left before it turns, say -- and sets
another vehicle's with `TurnIndicatorAction` (a car ahead signalling that it pulls
out). An action aimed at the policy's ego holds only until the policy's next command,
as one aimed at an Autoware (`ego.entity=autoware`) or ROS 2 (`ego.entity=ros2`) ego
holds only until the stack commands other indicators.

```python
from autoware_carla_scenario import (
    EntityRole,
    TurnIndicatorAction,
    TurnIndicatorCondition,
    TurnIndicatorState,
)

signals_left = TurnIndicatorCondition(
    EntityRole.ego(), TurnIndicatorState.LEFT, label="ego_signals_left"
)
npc_signals_right = TurnIndicatorAction(EntityRole.npc(1), TurnIndicatorState.RIGHT)
```

## Perception faults

A perception stack gets road users wrong: it calls a pedestrian a car, it
draws the box too small, it misses one. `PerceptionFaultInjectionAction` has
the policy told so of one road user, from the tick the action fires on, while
every other road user is reported as it is:

```python
from autoware_carla_scenario import (
    EGO_ROLE_NAME,
    EntityDistanceCondition,
    PerceivedCategory,
    PerceptionFaultInjectionAction,
)

# The pedestrian is reported as a car of a car's size once the ego is 30 m off.
self.register_pre_tick(
    PerceptionFaultInjectionAction(
        "pedestrian1",
        PerceivedCategory.CAR,
        length_m=4.5,
        width_m=1.8,
        condition=EntityDistanceCondition(
            EGO_ROLE_NAME, "pedestrian1", 30.0, label="ego_near_pedestrian"
        ),
    )
)
```

| Argument | Reports | Default: as it is |
|---|---|---|
| `category` | the category: a T4Scene `ObjectCategory` (`CAR`, `PEDESTRIAN`, `BICYCLE`, ...) | `PerceivedCategory.ACTUAL` |
| `length_m`, `width_m`, `height_m` | the box's size, each on its own, m | 0 |
| `visible` | `False`: nothing at all of it | `True` |

Where the policy is told of the road users, each takes the fault:

* **`renderer_data`'s `actors`.** A road user not seen is left out; the box's
  size is the fault's, about the same centre; the category is reported in
  `type_id`, under the prefix a policy tells road users apart by:
  `walker.perception_fault.pedestrian`, `vehicle.perception_fault.car`, and
  `static.prop.perception_fault.<category>` for `UNKNOWN`, `ANIMAL`,
  `HAZARD`, `OVER_DRIVABLE` and `UNDER_DRIVABLE`.
* **The live T4Scene's boxes** (`driver.t4_scene`). The category is the
  box's label, and each row keeps what was reported on it, as a perception
  stack's history would: the rows before the fault show the road user as it
  was.

It stays so until another `PerceptionFaultInjectionAction` sets that road
user again -- one with every argument at its default reports it as it is --
or the run ends; each run starts with no fault. A scenario vehicle a traffic
backend takes out of the world and brings back as a new actor
(`traffic.mesoscopic` with `scenario_vehicles`) keeps its fault: the new actor
takes it over. An action that fires while the vehicle is out of the world
finds no actor to fault: it warns and sets nothing. The ego cannot be faulted
(a `ValueError`): it is not reported to its own policy.

Nothing else changes. The world is not touched, and the trajectory log, the
T4 dataset, the metrics and the conditions keep CARLA's ground truth: a
collision with a road user the policy was told is not there is a collision.

An ego driven by a stack that perceives the road users itself -- Autoware
(`ego.entity=autoware`), a ROS 2 stack, a HILS ECU -- is not told of them by
the framework, so there is no report to alter. The action raises
`NotImplementedError` as it fires: it is not implemented yet for those egos.

## Coordinate frames

Two conversions sit between CARLA and the contract, both handled in
`autoware_carla_scenario.driver.observation`:

* **Handedness.** CARLA's world is left-handed (x=East, y=South, z=Up, yaw clockwise);
  the contract is right-handed (x forward, y left, z up). Positions flip `y`, yaw is
  negated, and angular velocity — a pseudovector — picks up an extra sign flip.
* **Rig origin.** alpasim puts the rig origin at the rear-axle centre projected to the
  ground, while a CARLA actor's origin is at the vehicle centre. The offset is derived
  from the vehicle's wheels, else its bounding box, and logged at session start.
  Sensor mounts (`driver.cameras`, `driver.lidars`) are relative to the actor origin; the cameras'
  `rig_to_camera` and the LiDAR sweeps are moved by the offset into the rig.

!!! warning "Rear-axle offset on CARLA 0.9.x, 0.10 and 1.0"
    The offset is derived from the rear wheels' reported positions, whose unit
    depends on the server: CARLA 1.0 reports them in world coordinates and metres,
    CARLA 0.9.x and mini_carla in world coordinates and centimetres. They are read
    in metres first, then in centimetres, and a unit is taken only when every rear
    wheel lands where a wheel can be in the actor's frame: within 5 m ahead or
    behind, within twice the box's half width (`extent.y`) to either side, and
    within 3 m above or below. Checking each wheel's whole position, not only the
    axle's forward offset, keeps centimetres from passing as metres where the car
    is about 1.5 m from the world origin along its heading (#3043). CARLA 0.10
    leaves the positions at zero. When no unit fits, or the wheels say nothing, the
    value falls back to half the bounding box's half-length (`-0.5 * extent.x`, a
    quarter of the box's length) behind the origin, with a warning when the wheels
    were implausible. A box CARLA reports with a NaN or infinite length places the
    rear axle at the origin (`0.0`), again with a warning. Set
    `driver.rear_axle_offset_m` (e.g. `-1.4`) to pin it explicitly. The SUMO
    backend reads its vehicles' wheelbase and rear axle the same way.

Observations are submitted with the ego pose in the **local** frame and velocities in
the **rig** frame; the route is submitted in the rig frame. The plan comes back in the
local frame and is converted to the rig frame before the controller tracks it.

The route starts **level with the rig**: its first waypoint is the rear axle's
projection onto the ego's lane, at rig `x` of about zero, not the actor origin's,
which is `rear_axle_offset_m` further ahead. From there the waypoints follow the lane
`route_resolution_m` apart, for `route_horizon_m`; where a lane splits between the
rig and the actor origin, the route keeps to the lane the actor is on. At the very
start of the road network, where no lane leads in, it starts at the actor origin's
waypoint instead, so a policy should project the rig onto the route rather than assume
it sits on the first point.

When the scenario routes the ego to a goal (`route_to`), the route is the lanes of
that route instead, fixed as a mission route is: the centre line of its lanelets,
from the rig's projection onto it for `route_horizon_m`, however far off it the ego
runs -- through a junction, where the lanes straight on and to either side overlap,
or wide of or inside a turn, the lane the ego is nearest does not move it. Past the
route's end the road ahead is a rolling window: the lane is walked on from the
route's end to level with the rig -- at a fork, the branch nearest the rig -- and on
from there for `route_horizon_m`, as above. It is made again only when the goal is
routed to again, from the ego's pose then; without a route the map can draw, the
route follows the ego's lane, taking the route's way at a fork.

## Early termination

A policy can set `terminate_session` on its response. The entity records it, and
`ScenarioRunner` ends the tick loop — but only after evaluating the scenario's own pass
and fail conditions, so a condition firing on the same tick still decides the outcome.
On its own, an early stop is reported as a failure with the message
`Ego entity requested session termination: The driver policy requested session
termination`, because the scenario never satisfied its pass condition.

## Writing a policy

A policy subclasses `BaseDriver` and returns a plan in the rig frame (x forward, y left,
origin on the ground below the rear axle); the servicer handles sessions, frame
retention, ego history and the rig/local conversion:

```python
from carla_driver_interface.driver import BaseDriver, DriveContext, DriveResult
from carla_driver_interface.server import run_server


class MyPolicy(BaseDriver):
    name = "my_policy"

    def drive(self, ctx: DriveContext) -> DriveResult:
        ...


run_server(MyPolicy(), port=50051)
```

Without CARLA, `carla_driver_interface.testing.FakeLoop` drives a policy server over
real gRPC on a straight road, rendering each declared pinhole camera, which is what a
policy's CI runs (`carla-driver-interface demo --driver localhost:50051` from the
command line). The scenario framework is then the CARLA-backed runtime for the same
server.

## Protobuf definitions

The alpasim `egodriver` contract and its CARLA extension payloads (`carla_driver.v0`)
are not compiled here: carla-driver-interface vendors their `.proto` files, generates
the Python modules and checks them, and the framework imports them from
`carla_driver_interface.protocol`. Its own documentation gives their provenance.

`autoware_carla_scenario/scripts/compile_protos.py` compiles only the contracts this
repository owns or vendors, including `AutowareBridge`, `PedestrianMotion` and WOSAC.
The T4Scene SDK supplies the [Scene and decision codecs](t4_scene.md#the-contract).
For the locally generated protocols, `test_proto_generated.py` fails if the modules
drift from the `.proto` files (`compile_protos.py --check` runs the same check). See
`autoware_carla_scenario/proto/README.md`.

## Limitations

* Only RGB cameras and ray-cast LiDARs are streamed.
* CARLA has no recorded drive, so with `send_ground_truth: true` the reference sent
  through `submit_recording_ground_truth` is the route itself: its waypoints, headed
  along the path and spaced `policy_timestep_s` apart. This is the *recorded*
  trajectory channel, unrelated to the CARLA ground truth in `renderer_data`.
* The route is a lane-following walk of CARLA's road graph. At a fork it follows the
  scenario's route when there is one (a `RoutingAction`, or
  `CarlaDriverEntity.route_to`), so the turn the scenario asserts is the one the policy
  is shown; without a route, or where no lane route reaches the goal, it takes the
  first continuation. It is a rolling window, re-sent on every policy step so the
  horizon stays ahead of the vehicle, not the whole route to the goal.
* Actor reporting covers vehicles, pedestrians and props (`vehicle.*`, `walker.*`,
  `static.prop.*`) within `actor_horizon_m` of the ego, the ego itself excluded. Walker
  AI controllers, sensors, the spectator, traffic lights and signs are not reported, and
  neither is an actor parked under the map (hidden): one whose CARLA `z` is below the
  hidden threshold every other consumer of the world shares is excluded explicitly,
  whatever `actor_horizon_m` is. A vehicle's and a prop's velocity is the one CARLA
  reports, a prop's zero unless its physics has it moving. A walker's is measured from
  where it stood at the previous policy step, over the simulated time since (its average
  velocity over the step), as the [trajectory log](trajectory_log.md#frames-units-and-time)
  measures it: CARLA reports 0 for a walker walking on its controller. At the first step,
  and right after a walker is teleported (brought in from under the map, put where its
  walk starts), there is nothing to measure from and it is the one CARLA reports.
* With `actor_sensors` set, an actor within `actor_horizon_m` is reported only when
  one of those sensors sees it, and with `actor_occlusion` only when another road user
  does not hide it: see [Reporting only what the sensors see](#reporting-only-what-the-sensors-see).
* Actor `dynamic_state` carries linear velocity; angular velocity and acceleration are
  left zero, matching the reference runtime.
