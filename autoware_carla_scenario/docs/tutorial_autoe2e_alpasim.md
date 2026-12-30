# Tutorial: Running an ACS Policy in AlpaSim (AutoE2E)

A policy written for this framework speaks
[AlpaSim](https://github.com/NVlabs/alpasim)'s own driver contract,
`egodriver.EgodriverService`, so AlpaSim can drive it too.
[`carla-driver-interface`](https://github.com/autowarefoundation/carla_driver_interface), the
package that serves the policy, has a mode for it, `serve --mode alpasim`, and a command
that runs the policy in AlpaSim: `alpasim run`.

This tutorial takes [AutoE2E](https://github.com/autowarefoundation/auto_e2e)'s
`AutoE2EPolicy`, the class that drives CARLA in
[the CARLA tutorial](tutorial_autoe2e.md), and runs it unchanged in AlpaSim, on scenes
reconstructed from real drives. One command does it:

```bash
carla-driver-interface alpasim run <the policy's driver file>
```

CARLA and this framework do not run here: AlpaSim is the simulator.

## How the pieces fit

```mermaid
flowchart LR
    W["alpasim_wizard"] -->|starts| R
    W -->|starts| D
    subgraph alpasim["AlpaSim's containers"]
        R["runtime, NuRec renderer,<br/>physics, controller"]
    end
    subgraph image["the policy's image"]
        D["carla-driver-interface serve<br/>--mode alpasim<br/>AutoE2EPolicy"]
    end
    R -->|"six cameras, ego poses, route"| D
    D -->|"trajectory, 6.4 s"| R
```

What differs from the CARLA run is around the policy, not in it:

| | CARLA (this framework) | AlpaSim |
| --- | --- | --- |
| Served with | `--mode carla` (default) | `--mode alpasim` |
| Who starts the policy | you | the wizard, as a container |
| Rig | `nuplan` | `nuplan_nurec`: the same cameras under the ids NuRec scenes use |
| HD map and route mask | from `map_dir` | none: the model runs on its cameras alone |

## Requirements

- Linux x86_64 with an NVIDIA GPU of 10 GB or more, and driver 570 or later.
- Docker that runs without `sudo`, with the compose and buildx plugins, and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- About 60 GB of free disk where Docker keeps its images. The first run took 51 GB: the
  renderer image (14 GB compressed), AlpaSim's image, the policy's, and the scene.
- [uv](https://docs.astral.sh/uv/) 0.9.17 or later, Rust's `cargo` and `git`.
- carla-driver-interface 2.13.0 or later, the first with `alpasim run`. `uvx` below
  fetches it.
- A Hugging Face token of an account that has been granted access to the gated dataset
  [`nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec),
  which holds the scenes.

The released checkpoints are for **non-commercial use**
([CC BY-NC-SA 4.0](https://huggingface.co/AutowareFoundation/auto_e2e#license)).

## Step 1 — Get AutoE2E

```bash
git clone https://github.com/autowarefoundation/auto_e2e.git
cd auto_e2e/Model/plugins/carla_driver
export HF_TOKEN=<your token>
```

`autoe2e_nuplan_alpasim.yaml` there is AutoE2E's driver file: what goes into the policy's
image, the checkpoint to download, and the cameras to render.

## Step 2 — Check the wiring with a mock

The mock loads no model and plans straight ahead. If this run finishes, the image, the
cameras and the connection work, and what is left is the model.

```bash
uvx carla-driver-interface alpasim run autoe2e_nuplan_alpasim.yaml \
  --policy-arg checkpoint_path=MOCK
```

`uvx` runs the command in an environment of its own; where carla-driver-interface is
installed (this framework installs it), `carla-driver-interface alpasim run` alone will
do.

The first run sets up everything and takes long, 30 minutes on an RTX 3090 with most of
it spent pulling and building images: it clones AlpaSim at the commit
carla-driver-interface tests with, downloads the nuPlan checkpoint (335 MB), builds the
policy's image and AlpaSim's, pulls the renderer and downloads the scene, about 2 GB. Later runs reuse
all of it, from `~/.cache/carla-driver-interface/alpasim` and from Docker: a second mock
run took 9 minutes.

It ends by printing the run's directory, `outputs/alpasim/autoe2e_nuplan_alpasim/<time>`.
The policy's log is in `driver/` there. It should say
`policy 'auto_e2e' serving on 0.0.0.0:<port> (alpasim mode)`, then `start_session` with the
six cameras.

## Step 3 — Drive with the checkpoint

```bash
uvx carla-driver-interface alpasim run autoe2e_nuplan_alpasim.yaml
```

AlpaSim waits for every plan, so a slow model makes the run longer, not different. The
scene runs for 20 s, of which the model drives the last 13 s with a plan every 0.1 s, 129
plans. On an RTX 3090 a plan took 8.5 s, and the run 27 minutes.

### What to expect

The released nuPlan checkpoint does not stay on the road in closed loop. Its first plan,
made while the ego is still on the recording, follows the recorded drive; after that the
plans bend right, and the ego leaves the road about 4 s after the model takes over, then
circles. The model extrapolates its own yaw history, so a small turn grows with every plan
([auto_e2e#221](https://github.com/autowarefoundation/auto_e2e/issues/221)). AutoE2E's own
AlpaSim plugin, with the HD map, does the same on this scene
([results](https://github.com/autowarefoundation/auto_e2e/blob/main/experiment/closed-loop/RESULTS.md)).
The mock, which plans straight ahead, stays on the road: what differs is the model, not
the wiring.

| Option | What it does |
| --- | --- |
| `--scene ID` | runs that scene instead, repeatable. AutoE2E keeps [a short list](https://github.com/autowarefoundation/auto_e2e/blob/main/experiment/closed-loop/scenes.txt) |
| `--policy-arg KEY=VALUE` | sets an argument of the policy, over the file's |
| `-o DIR` | writes the run to `DIR` |
| `--alpasim-root DIR` | uses your own AlpaSim checkout, as it is |
| `key=value` | goes to AlpaSim's wizard. `wizard.run_method=NONE` writes the run's configs, `docker-compose.yaml` among them, without starting it |

## Step 4 — Read the result

| In the log directory | What it is |
| --- | --- |
| `aggregate/metrics_results.txt` | AlpaSim's metrics: collisions, off-road, distance to the recorded drive |
| `aggregate/videos/all/` | a video of each rollout |
| `aggregate/videos/violations/` | the same videos, sorted by what went wrong |
| `rollouts/<scene>/<rollout>/rollout.asl` | every message of the rollout |
| `driver/` | the policy's log, with one line per plan |

The scene is a reconstruction of a recorded drive, so its images are only reliable near
the recorded path. Read what the model does after it has left that path with care.

## What the command does

1. **Prepares AlpaSim.** It is a checkout, not a dependency: AlpaSim is not on PyPI, and
   its wizard mounts its own source tree into the containers it starts.
2. **Builds the policy's image**, `alpasim-driver-<driver file's name>:latest`, with
   `carla-driver-interface` and the driver file's `install`. The image serves the policy
   with `serve --mode alpasim`.
3. **Writes a driver config** for the wizard: that image, its mounts, and the driver file's
   `runtime` settings. It is in the run's `driver-config-group/`.
4. **Starts the wizard**, which starts all the containers.

Steps 2 and 3 are also commands of their own, `carla-driver-interface alpasim build-image`
and `wizard-config`, for an AlpaSim you set up yourself
([carla-driver-interface's README](https://github.com/autowarefoundation/carla_driver_interface#running-a-policy-in-alpasim)).

## Running with the HD map

In AlpaSim mode `ctx.map` is always `None`, so this path has no map input. AutoE2E also
has a plugin that runs inside AlpaSim's own driver, reads the scene's map, and needs a
small patch to AlpaSim. Use it for the model's best inputs:
[`experiment/closed-loop`](https://github.com/autowarefoundation/auto_e2e/tree/main/experiment/closed-loop).

## Your own policy

Any `BaseDriver` that runs here takes the same path. For one that is a pip package, this is
a whole driver file; local paths are relative to it:

```yaml
policy: my_policy.driver:MyPolicy
install: [./my_policy]
```

| Key | What it is |
| --- | --- |
| `policy` | `package.module:Class` (required) |
| `policy_args` | its keyword arguments |
| `install` | pip requirements of the image: names, or local projects and wheels starting with `.` or `/` |
| `apt`, `base_image` | Debian packages of the image, and what it is built on (default `python:3.12-slim`) |
| `mounts` | `HOST:CONTAINER[:ro]`, for code that is not a pip package |
| `environment` | environment variables of the policy |
| `files` | downloads such as weights, by their path in the container, each with `url` and `sha256` |
| `runtime` | AlpaSim's own `runtime` settings: `simulation_config.cameras`, `extra_cameras`, `simulation_config.force_gt_duration_us`, ... Without them the policy gets AlpaSim's two default cameras |
| `scenes` | the scenes to run |

The policy must not depend on what only this framework sends: `ctx.renderer_data`,
`ctx.map` and LiDAR are absent in AlpaSim.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `invalid choice: 'run'` from `uvx` | An older release of carla-driver-interface is cached. Add `--refresh`. |
| `GatedRepoError` from the wizard | The token's account has no access to the NuRec dataset yet. |
| `docker does not answer` | The daemon is not running, or you are not in the `docker` group. |
| Every plan logs `history not ready` | `runtime.simulation_config.force_gt_duration_us` was overridden. Leave it at the driver file's 7 s. |
