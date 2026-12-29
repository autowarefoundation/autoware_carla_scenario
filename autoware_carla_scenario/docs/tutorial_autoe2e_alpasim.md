# Tutorial: Running an ACS Policy in AlpaSim (AutoE2E)

A policy written for this framework speaks
[AlpaSim](https://github.com/NVlabs/alpasim)'s own driver contract,
`egodriver.EgodriverService`, so AlpaSim can drive it too. `carla-driver-interface`,
the package that serves the policy, has a mode for it: `serve --mode alpasim`.

This tutorial takes [AutoE2E](https://github.com/autowarefoundation/auto_e2e)'s
`AutoE2EPolicy`, the class that drives CARLA in
[the CARLA tutorial](tutorial_autoe2e.md), and runs it unchanged in AlpaSim, on scenes
reconstructed from real drives. One command does it:

```bash
make alpasim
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
    subgraph image["autoe2e-driver image"]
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
- About 100 GB of free disk. The renderer image alone is 14 GB compressed.
- [uv](https://docs.astral.sh/uv/) 0.9.17 or later, Rust's `cargo`, `git`, `make` and `curl`.
- A Hugging Face token of an account that has been granted access to the gated dataset
  [`nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec),
  which holds the scenes.

The released checkpoints are for **non-commercial use**
([CC BY-NC-SA 4.0](https://huggingface.co/AutowareFoundation/auto_e2e#license)).

## Step 1 — Get AutoE2E

```bash
git clone https://github.com/autowarefoundation/auto_e2e.git
cd auto_e2e
export HF_TOKEN=<your token>
```

## Step 2 — Check the wiring with a mock

The mock loads no model and plans straight ahead. If this run finishes, the image, the
cameras and the connection work, and what is left is the model.

```bash
make alpasim MOCK=1
```

The first run sets up everything and takes long: it clones AlpaSim to `~/alpasim` at the
commit AutoE2E tests with, builds the policy's image and AlpaSim's, pulls the renderer and
downloads the scene, about 2 GB. Later runs reuse all of it.

It ends with `Log directory: ~/closed-loop-runs/<time>-policy-mock`. The policy's log is in
`driver/` there. It should say `policy 'auto_e2e' serving on 0.0.0.0:<port> (alpasim mode)`,
then `start_session` with the six cameras.

## Step 3 — Drive with the checkpoint

```bash
make alpasim
```

This also downloads the nuPlan checkpoint (335 MB) the first time. AlpaSim waits for every
plan, so a slow model makes the run longer, not different. The scene runs for 20 s, of which
the model drives the last 13 s with a plan every 0.1 s. At the 10.5 s per plan AutoE2E
reports for a Tesla V100, that is about 24 minutes.

To run other scenes, name them, separated by commas. AutoE2E keeps
[a short list](https://github.com/autowarefoundation/auto_e2e/blob/main/experiment/closed-loop/scenes.txt):

```bash
SCENES=clipgt-026d6a39-bd8f-4175-bc61-fe50ed0403a3 make alpasim
```

`ARGS` passes anything else to AlpaSim's wizard. `make alpasim ARGS=wizard.run_method=NONE`
writes the run's configs, `docker-compose.yaml` among them, without starting it.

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

It runs
[`experiment/closed-loop/run_policy.sh`](https://github.com/autowarefoundation/auto_e2e/blob/main/experiment/closed-loop/run_policy.sh).
Setup aside, three steps take the policy to AlpaSim:

1. **Build an image.** `carla-driver-interface alpasim build-image` makes a Docker image
   with the interface and what the model imports. AutoE2E's code is not a pip package, so
   it is mounted when the container starts.
2. **Write a driver config.** AutoE2E's `driver_preset.py alpasim nuplan_nurec` writes a
   `driver=<name>` for the wizard. It names the image and the `serve --mode alpasim`
   command, mounts the code and the checkpoint, has the renderer render the six nuPlan
   cameras, and lets the ego follow the recording for the first 7 s: the model reads 6.4 s
   of ego motion before it can plan.
3. **Start the wizard.** `alpasim_wizard driver=<name>` finds that config through
   `hydra.searchpath` and starts all the containers.

AlpaSim is a checkout, not a dependency to install: it is not on PyPI, and its wizard
mounts its own source tree into the containers it starts.

## Running with the HD map

In AlpaSim mode `ctx.map` is always `None`, so this path has no map input. AutoE2E also
has a plugin that runs inside AlpaSim's own driver, reads the scene's map, and needs a
small patch to AlpaSim. Use it for the model's best inputs:
[`experiment/closed-loop`](https://github.com/autowarefoundation/auto_e2e/tree/main/experiment/closed-loop).

## Your own policy

Any `BaseDriver` that runs here takes the same path. If it is a pip package, two commands
do it, with no preset script:

```bash
uvx carla-driver-interface alpasim build-image --tag my-policy:0.1 \
  --install ./my_policy --policy my_policy.driver:MyPolicy
uvx carla-driver-interface alpasim wizard-config --image my-policy:0.1 --out ./conf
```

Then run the wizard with `driver=carla_driver_interface`. The policy must not depend on
what only this framework sends: `ctx.renderer_data`, `ctx.map` and LiDAR are absent in
AlpaSim. See
[Running a policy in alpasim](https://github.com/hakuturu583/carla_driver_interface#running-a-policy-in-alpasim)
for the camera options.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `GatedRepoError` from the wizard | `HF_TOKEN` is unset, or its account has no access to the NuRec dataset yet. |
| `No module named 'acs_autoe2e'` in the driver's log | The config was written by an older AutoE2E, or by `driver_preset.py` without `--model-root`. |
| `needs the camera CAM_F0` at session start | The policy was given the CARLA rig `nuplan` instead of `nuplan_nurec`. |
| `AutoE2E checkpoint ... not found` | It is not at `~/alpasim/data/drivers/autoe2e/checkpoint.pt`, where the command puts it. |
| Every plan logs `history not ready` | `runtime.simulation_config.force_gt_duration_us` was overridden. Leave it at 7 s. |
