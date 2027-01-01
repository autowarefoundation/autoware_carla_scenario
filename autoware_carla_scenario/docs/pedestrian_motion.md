# Pedestrian Motions (SOMA, ARDY)

Two actions take over a pedestrian's skeleton:

- `PlayMotionAction` plays a motion file. It makes a pedestrian wave, beckon,
  or do anything else the file holds, using a
  [SOMA-X](https://github.com/NVlabs/SOMA-X) motion on the walker's skeleton.
- `SmartPedestrianControllerAction` has a model generate the motion while the
  run plays. The model is [ARDY](https://github.com/nv-tlabs/ardy), and it
  moves the whole body and where it goes, following text, waypoints and
  keyframes ([below](#smartpedestriancontrolleraction-ardy)).

Both share the core in `autoware_carla_scenario.pedestrian`:

- `skeleton` holds the walker's bones and how bone directions pose them.
- `soma` reads a SOMA file.
- `poser` takes a walker over, poses it, places it, and hands it back to its
  animation.

```python
from autoware_carla_scenario import (
    ElapsedTimeCondition,
    PlayMotionAction,
    WalkStraightAction,
)

# Stop the pedestrian at the kerb, then wave at the ego for three seconds.
scenario.register_pre_tick(
    WalkStraightAction(
        "walker1",
        speed_ms=0.0,
        condition=ElapsedTimeCondition(4.0, label="after_4s"),
    )
)
scenario.register_pre_tick(
    PlayMotionAction(
        "walker1",
        "motions/wave.npz",
        condition=ElapsedTimeCondition(5.0, label="after_5s"),
        loop=True,
        duration_s=3.0,
    )
)
```

In the Scenario Editor it is the *Play Motion* card, under *Pedestrian*.

## The motion file

SOMA-X moves one skeleton, the SOMA rig, whatever identity model (MHR, SOMA,
Anny, SMPL) shapes the body, so a motion is the same file for every one of
them. The action reads the `.npz` that `soma.io.save_soma_npz` writes, which
SOMA-X's converters produce too:

```bash
# An AMASS clip as a SOMA motion
python -m tools.convert_amass_to_soma --input wave_amass.npz \
    --output-npz motions/wave.npz --no-render
```

| Key | What the action reads |
|---|---|
| `poses` | Each joint's rotation relative to its parent: `(N, J, 3)` axis-angle or `(N, J, 3, 3)` matrices |
| `joint_names` | The joints' names, in the order of `poses` (the SOMA rig's order if absent) |
| `absolute_pose`, `joint_orient` | Poses relative to the T-pose need its `joint_orient`; absolute poses need nothing more, and a `joint_orient` beside them is ignored |
| `fps` | The frame rate, if the file stores one (`save_soma_npz` does not; give `fps=`, or 30 is assumed) |

`transl`, the identity coefficients and the units are not read: the walker
stays where CARLA puts it. A hand motion (`hand_type`) is refused. The file is
read when the action is built, so a missing or malformed file fails the
scenario before it runs. SOMA-X itself is not a dependency: the file is read
with numpy.

## How it is shown

A CARLA walker's mesh is its blueprint's and cannot be swapped from a client,
so the motion is **retargeted** onto the walker's skeleton (its `crl_*` bones)
rather than replayed joint for joint:

- Each SOMA joint's frame has its local X axis along the bone to its child,
  which gives the bone's direction in every frame without the rig's bone
  lengths. The first frame's facing is turned to the walker's.
- Each driven CARLA bone is swung, parents first, from where the walker's
  animation holds it onto that direction (the shortest rotation, so its twist
  stays the animation's), and the result is sent with `Walker.set_bones()` and
  shown with `blend_pose(1.0)`, one frame per tick at the motion's rate in
  simulated time.
- The driven bones are the spine, the neck and the arms (with
  `upper_body_only=False`, the legs too). The hips never are: where the walker
  stands and faces stays CARLA's.
- The body is kept on the ground. The pose's lowest point is worked out from
  the walker's own bones, the directions it was given and the flesh around
  each bone (`CarlaBone.radius`), never from where a motion places its
  joints. The hips are then lowered so that point stays where the soles stood
  (`WalkerRetarget.lift`). A crouch, a sit or a fall lies on the ground
  instead of hanging from the hips.
- Only the mesh is lowered. The walker actor, its capsule and its physics
  stay where CARLA has them, so it moves, reports its velocity and collides
  as before. A vehicle that hits a pedestrian lying in its lane is seen by a
  collision sensor, and the Traffic Manager's vehicles stop for it. Its
  bounding box stays a standing one.

When the motion ends (with `loop`, when `duration_s` is up) the walker is
handed back to its animation (`blend_pose(0.0)`).

!!! warning "A walker plays a motion standing"
    CARLA's custom pose is the whole skeleton: the bones the motion does not
    drive hold the animation frame the motion began on, so a walking
    pedestrian would glide with frozen legs. The action therefore fires only
    while the pedestrian stands (no faster than `STANDING_SPEED_MS`, 0.1 m/s)
    *and* its trigger holds: stop it first (`WalkStraightAction` at speed 0).
    A walking pedestrian's motion waits until it stands. The speed is
    measured from where the walker stood a tick before, because CARLA reports
    a walker on its controller as standing even while it walks. So the motion
    does not start on the first tick the pedestrian is read, or on the tick
    it is brought in from under the map, when there is nothing to measure
    from yet. It never starts while the pedestrian is parked under the map.

## Who controls the pedestrian

The motion takes the pedestrian's **animation**
[control domain](architecture.md): a second motion on it while one plays ends
the run in error, unless that one is built with `overrides=True` (*Override a
running action* on its card), which stops the first.

Driving the whole body (`upper_body_only=False`), the motion takes the
pedestrian's **movement** (longitudinal and lateral) too, since its legs are
the motion's: a `WalkStraightAction` or a route on it while it plays is an
error. With `upper_body_only=True` the movement stays free; a walk started
under the motion would glide the pedestrian with its legs frozen.

A bone the walker's skeleton lacks is left to the animation, with a warning
naming it; the bone names are those of CARLA's walkers (`crl_arm__L`,
`crl_foreArm__L`, ...).

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `entity_name` | | The pedestrian |
| `motion_path` | | The `.npz`; a relative path is taken from the working directory |
| `fps` | the file's, else 30 | Frames per second; finite, positive and at most 10000 (`MAX_MOTION_FPS`), given or the file's |
| `loop` | `False` | Play the motion over again when it ends |
| `duration_s` | `None` | Stop after this long (finite and positive); `None`: when the motion ends, or, looping, at the scenario's end |
| `upper_body_only` | `True` | Drive the spine, neck and arms only (animation domain); `False`: the whole body (animation and movement) |
| `overrides` | `False` | Take over a domain another action holds, stopping it |

## Postures

A pedestrian can lie on the road, sit or crouch for the whole run, as a
static test object ("a person lying in the ego lane"), with no motion file
and no motion model. The postures are data: a joint-angle table bundled with
the package (`autoware_carla_scenario/pedestrian/postures.yaml`) names each
one and gives some of the walker's bones a direction.

| Posture | What it is |
|---|---|
| `standing` | The default: the walker's own animation. Nothing is held. |
| `lying_supine` | On its back, face up, its feet towards the way it faced, its arms along its sides |
| `lying_prone` | On its front, face down, its head towards the way it faced |
| `lying_side` | On its right side, across the way it faced, in a recovery position: resting on its right shoulder and hip, its head to its right, its arms ahead, its left leg bent forward |
| `sitting` | Sitting on the ground, upright, its legs stretched out ahead, its forearms held out over its thighs |
| `crouching` | Squatting deep, its hips low over its heels, leaning forward, its arms over its knees |

In a scenario document it is the pedestrian's `posture`, which a parameter
may choose for each case as it chooses a `vehicle_type`
([A pedestrian's posture in each case](logical_scenarios.md#a-pedestrians-posture-in-each-case)):

```yaml
parameters:
  - {name: walker_age, default: 0, min: 0, max: 1, description: "0 adult, 1 child"}
  - {name: walker_posture, default: 0, min: 0, max: 1, description: "0 standing, 1 lying"}
sweep:
  constraints:
    walker_age: [{type: values, values: [0, 1]}]
    walker_posture: [{type: values, values: [0, 1]}]

entities:
  - id: pedestrian_1
    kind: pedestrian
    vehicle_type: {by: "${walker_age}", choices: ["auto:adult", "auto:child"]}
    posture: {by: "${walker_posture}", choices: [standing, lying_supine]}
    spawn: {lanelet_id: 244}
```

In Python it is `PedestrianEntityConfig(posture="lying_supine")`:
`register_pedestrian` then registers a `HoldPostureAction` for it. The action
can also be registered by hand, with a trigger and a `duration_s`:

```python
from autoware_carla_scenario import HoldPostureAction

scenario.register_pre_tick(HoldPostureAction("walker1", "crouching"))
```

### The table

Each posture gives bones of the walker (`crl_*`, the bones above) a
direction as two angles in degrees, `[pitch, yaw]`, in the walker's own
frame: `pitch` above the horizontal (90 straight up, -90 straight down),
`yaw` from the way the walker faces towards its right (90 to its right, -90
to its left, 180 behind it). A bone points from its head to its child's (the
thigh from the hip to the knee).

```yaml
version: 1
postures:
  lying_supine:
    description: Lying on its back, face up ...
    bones:
      crl_spine__C: [-15, 180] # the spine lies back, pitched down onto the ground
      crl_thigh__L: [0, 0]     # the legs forward
      crl_thigh__R: [0, 0]
```

A bone the table leaves out keeps its place relative to its parent, which
carries it: the neck and the arms of a body laid on its back follow its
spine, and its feet its legs.

The hips are never turned (as for any motion, [How it is shown](#how-it-is-shown)):
the pelvis stays upright, as the walker stands, even when the body lies down.
The spine swings back, forward or sideways from it, and the two legs leave
it side by side from where the walker's hips hold them. A posture lying on
its side therefore gives its legs directions of their own (a recovery
position) rather than one line through the pelvis, and the lying ones
pitch the spine down a little from it, so the back rests on the ground
rather than on the hips alone; a table of your own should do the same. `read_postures(path)` reads a table of the same
form, refusing an unknown bone, an angle out of range or a name that is not
lower_snake_case.

### How it is held

A posture is a motion of one frame, and `HoldPostureAction` is a
`PlayMotionAction` on it ([How it is shown](#how-it-is-shown)) with
`upper_body_only=False` and `loop=True`:

- The bones are swung onto the table's directions, and the hips are lowered
  so the body's lowest point, its flesh included, rests where its soles
  stood: a lying walker lies on the ground, a crouching one squats on its
  heels.
- Unlike a motion, it fires on its trigger alone -- on the first tick, with
  none, as a pedestrian entity's posture is -- and takes the pedestrian's
  animation and movement from then
  ([Who controls the pedestrian](#who-controls-the-pedestrian)).
- It shows the posture once the pedestrian stands (measured over two ticks,
  so on the second tick of the run at the earliest), and a hidden
  pedestrian once it is brought in. It holds it to the end of the run.

!!! warning "Nothing else may walk or animate a pedestrian that holds a posture"
    A card on the same pedestrian that walks or animates it -- Walk
    Straight, Play Motion, Smart Pedestrian, a route, Jaywalk, ... -- ends
    the run in error (a control conflict) on the tick it fires, whether it
    fires before the posture shows or after, and on the first tick alike:
    the posture holds the pedestrian from the first tick. Unless that card
    overrides (*Override a running action*): then the walker gets up (or
    never lies down), handed back to its animation, and does what the card
    says. The validator does not catch this: which control domains a card
    takes is known only to the runtime action, not to the card's spec, so it
    is reported when the run reaches it. In a Python scenario the order the
    actions are registered in still counts: an overriding walk registered
    before the pedestrian ticks first on the first tick, and conflicts.

    A card that sets the pedestrian walking and hands its control back before
    the first tick -- an init-phase Walk Straight, or a spawn that brings it
    in at a speed -- does not conflict: the posture takes the pedestrian on
    the first tick and waits for it to stand, which a walker left walking
    never does, so the posture never shows (and no warning is given). Bring a
    pedestrian that holds a posture in standing.

!!! warning "Its bounding box stays a standing one"
    Only the mesh is posed: the walker actor, its capsule and its bounding
    box stay standing where CARLA has them. Collision sensors and the Traffic
    Manager see it as before; a distance condition, a collision check and
    ground-truth perception measure a standing pedestrian's box, not the
    long, low body lying on the road.

## SmartPedestrianControllerAction (ARDY)

`SmartPedestrianControllerAction` moves a pedestrian as
[ARDY](https://github.com/nv-tlabs/ardy) generates it. ARDY is NVIDIA's
autoregressive diffusion model of human motion. You tell it what the pedestrian
does in any of three ways:

- **Text.** The whole motion has a `prompt`. Each `TimedPrompt` takes over from
  its time into the motion.
- **Waypoints.** These are CARLA world points (`WalkWaypoint`) that the
  pedestrian passes in order, walking at `speed_ms` from where it stands.
- **Keyframes.** A JSON file of full-body poses that the motion passes through
  ([format](#keyframes)).

```python
from autoware_carla_scenario import (
    ElapsedTimeCondition,
    SmartPedestrianControllerAction,
    TimedPrompt,
    WalkWaypoint,
)

scenario.register_pre_tick(
    SmartPedestrianControllerAction(
        "walker1",
        "a man walks to the kerb and looks left and right",
        condition=ElapsedTimeCondition(2.0, label="after_2s"),
        prompts=[TimedPrompt(4.0, "he crosses the road in a hurry")],
        waypoints=[WalkWaypoint(104.0, -12.5), WalkWaypoint(104.0, -4.0)],
        speed_ms=1.4,
        seed=3,
    )
)
```

In the Scenario Editor it is the *Smart Pedestrian* card, under *Pedestrian*.

### How it runs

ARDY runs in its own container,
[`ghcr.io/hakuturu583/carla_ardy_backend`](https://github.com/hakuturu583/carla_ardy_backend),
on a GPU of the host that runs the scenario. The action declares that it needs
it (`@need_prepare(ArdyBackend)`). The queue then starts the container before
the run, after checking that the host has room for it, and stops it when the
batch ends. A host without room fails the run before it starts
([Backends a Run Starts](backends.md)).

When the action fires:

1. It opens a session on the generator with the pedestrian's pose and every
   condition.
2. It asks the generator for the next couple of seconds of motion.
3. Every tick, it places the walker at the motion's root and poses all of its
   bones, on the ground as above. The walker is told to walk only the way it
   faces, at the motion's speed that way: CARLA turns a walker towards where
   it is told to go, and a motion's root drifts and steps aside. A step
   sideways or back therefore reads as standing in the walker's
   `get_velocity()`, though the walker goes where the motion takes it. What
   the framework reads a walker's velocity for -- the T4 dataset, the
   trajectory log, the speed, acceleration and time-to-collision conditions,
   the pedestrian measures -- measures it from where the walker stands
   instead (`WalkerVelocities`), so it sees the step. Only what reads CARLA's own
   velocity directly, such as the TrafficManager, does not
   ([#957](https://github.com/autowarefoundation/autoware_carla_scenario/issues/957)).
   A condition measures a walker only from the tick before: one it did not
   read for more than one and a half ticks -- absent, hidden under the map,
   or its guards not holding -- is measured afresh, rather than read as its
   move over the gap. A walker CARLA reports standing (one on its AI
   controller) is then not known yet on its first tick back (its
   acceleration on its first two)
   ([#4359](https://github.com/autowarefoundation/autoware_carla_scenario/issues/4359)).
   So do the actions that read a walker on some ticks only: `SetSpeedAction`
   and `SpeedCapAction` relative to one (absent, hidden, or not the
   selector's pick meanwhile), `PlayMotionAction`'s wait for its pedestrian
   to stand (not checked while a repeating one plays), and a vehicle looking
   at a walker in its way. The two speed actions forget the walker on a tick
   they do not read it. Each vehicle (and each routed walker looking ahead of
   itself) measures with a reader of its own, which starts over after a step
   longer than one and a half of its own shortest step between reads -- or
   of the world's tick, before it has taken one -- so a vehicle that has just
   begun to look at a walker CARLA reports standing does not know its speed
   until a later look (its third, if it looks only every other tick). A
   relative speed not known yet commands nothing, and a speed cap sends
   nothing and leaves what it sent last
   ([#4600](https://github.com/autowarefoundation/autoware_carla_scenario/issues/4600)).
4. Each time the motion it holds is about to run out, it asks for more,
   generated from the motion shown so far.

CARLA runs synchronously, so the simulation waits for each answer, and the same
`seed` replays the same motion. Without a `seed` the action takes the run's, so
a sweep over the run's seed varies the motion too.

The action takes the pedestrian's **movement and animation**
[control domains](architecture.md) for as long as it moves the walker. It runs
for `duration_s`. Without that, it runs until its last waypoint's or
keyframe's time, whichever is later (both counted from when the action starts),
and with neither, until the scenario ends. When it ends -- however it ends, an
overriding action included -- the walker is stopped and handed back to its
animation: it stands until another action moves it, rather than walking on at
the motion's last speed.

The generator and the action talk over
`proto/pedestrian_motion/v0/pedestrian_motion.proto`, which uses a right-handed,
z-up frame (CARLA's world with y negated). The generator receives joint
positions, and the action turns them into bone directions
(`pedestrian.skeleton.directions_from_joints`).

What the generator answers is checked as it arrives
([#4092](https://github.com/autowarefoundation/autoware_carla_scenario/issues/4092)):

- Negotiate's frame rate must be finite, positive and at most 10000 fps
  (`pedestrian.contract.MAX_MOTION_FPS`, the same bound a SOMA file's rate
  has): every frame number is a time times the rate, and a larger one
  overflows mid-run. A rate outside it fails the action with a `RuntimeError`
  when it starts; the walker is handed back first.
- A frame's heading is taken modulo a turn, into `[-pi, pi]`: a generator
  may wind it on past a turn.
- A frame whose heading, root or a joint is NaN or infinite is refused: the
  action logs a warning, ends its motion and hands the walker back, and the
  run goes on.

### Keyframes

A keyframes file lists full-body poses:

```json
{
  "keyframes": [
    {
      "time_s": 3.0,
      "x": 104.0, "y": -12.5, "yaw_deg": 90.0,
      "joints": {"Hips": [0.0, 0.0, 0.95], "Head": [0.05, 0.0, 1.62], "...": [0, 0, 0]}
    }
  ]
}
```

- `time_s` is the time into the motion: finite and not negative.
- `x`, `y` and `yaw_deg` place the pose in CARLA's world; each is finite.
  `x` and `y` go together: an entry with only one of them is refused. Without
  them, the pose is placed where the motion began; without `yaw_deg`, it faces
  the way the motion did then.
- `joints` gives each joint the generator places (the `joint_names` it answers
  with; ARDY's SOMA model has 30) in metres. The axes are forward, left and up
  from the root's ground point, as the body faces. Every component is finite.
  JSON's `NaN` and `Infinity` are refused when the action is built, as is a
  `true`, `false` or a string where a number goes.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `entity_name` | | The pedestrian |
| `prompt` | `""` | What it does, in words, from the start |
| `prompts` | `()` | `TimedPrompt(time_s, text)`: texts that take over later (`time_s` a finite number, not negative; not a boolean) |
| `waypoints` | `()` | `WalkWaypoint(x, y)`: CARLA world points it passes (`x` and `y` finite numbers; not booleans or strings) |
| `speed_ms` | `1.3` | Walking speed along the waypoints, m/s; finite and positive |
| `keyframes` | `None` | A keyframes file (relative paths are taken from the working directory) |
| `duration_s` | `None` | Stop after this long (finite and positive); `None`: at the last waypoint or keyframe, whichever is later, or, with neither, at the scenario's end |
| `seed` | `None` | The generator's draws; `None` follows the run's seed (`autoware_carla_scenario.seed`), a number keeps its own: a whole number from 0 to 2147483647, `2**31 - 1` (`2.5`, `true`, `-1` or `2**31` is refused) |
| `overrides` | `False` | Take over a domain another action holds, stopping it |

Each waypoint, prompt and keyframe lands on a frame of the generator's: its
time (a waypoint's, the walk to it from the walker at `speed_ms`) times the
generator's frame rate. That frame must be finite and no more than
`2**63 - 1`, the largest the contract carries. A walk too slow or too long, or
a time too late, fails the action with a `ValueError` when it starts, once the
generator's rate is known; the walker is handed back first.

The backend's own settings, including its image, GPU memory and Hugging Face
cache, are `backends.ardy` of the config ([Backends a Run Starts](backends.md)).
