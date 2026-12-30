# Tutorial: Driving with an AlpaSim-Compatible Model (AutoE2E)

The framework can hand the ego to a driving model over the gRPC contract
[AlpaSim](https://github.com/NVlabs/alpasim) uses for its drivers,
`egodriver.EgodriverService`. This tutorial runs a real end-to-end model that way:
[AutoE2E](https://github.com/autowarefoundation/auto_e2e), which plans 6.4 s ahead
from six cameras. You will

1. serve AutoE2E as a policy, in an environment of its own;
2. check the wiring with a mock that needs no weights;
3. drive a cut-in scenario in CARLA with the released checkpoint;
4. give the model the HD map and the route;
5. read the result.

There is no separate "AlpaSim mode" to switch on. `ego.entity=carla_driver` selects
the contract, and the AutoE2E preset used below sets it.
[External Driver Interface](driver_interface.md) is the reference for everything the
contract carries.

## How the pieces fit

```mermaid
flowchart LR
    subgraph acs["Scenario environment"]
        S["scenario<br/>driver=autoe2e_nuplan"]
        C["CARLA"]
        S <--> C
    end
    subgraph e2e["AutoE2E environment"]
        P["carla-driver-interface serve<br/>AutoE2EPolicy"]
    end
    S -->|"six cameras, ego poses, route"| P
    P -->|"trajectory, 6.4 s"| S
```

The policy is the server and the scenario is its client. Keeping them in two
environments leaves the model's PyTorch pins out of the scenario's.

| Piece | Where it comes from |
| --- | --- |
| `AutoE2EPolicy`, the model behind the contract | `Model/plugins/carla_driver` in the AutoE2E repository |
| `driver=autoe2e_nuplan`: a Lincoln MKZ with the six nuPlan cameras, a 7 s warm-up | `experiment/closed-loop-carla` in the AutoE2E repository, a package that adds presets to the `scenario` command |
| `carla-driver-interface`, the policy side of the contract | PyPI |

## Requirements

- Linux x86_64 with an NVIDIA GPU that runs CARLA 1.0, and about 30 GB of free disk.
- GPU memory for the model on top of CARLA's: AutoE2E's driver peaks at about 3.2 GiB.
  The policy may run on another GPU or another machine.
- [uv](https://docs.astral.sh/uv/), `git` and `curl`.

The released checkpoints are for **non-commercial use**
([CC BY-NC-SA 4.0](https://huggingface.co/AutowareFoundation/auto_e2e#license)).

## Step 1 — Set up AutoE2E

```bash
git clone https://github.com/autowarefoundation/auto_e2e.git
cd auto_e2e

# AutoE2E pins a PyTorch with no wheels for Python 3.13 and later
uv venv --python 3.12
source .venv/bin/activate
# The strategy keeps uv from taking old dependencies off the PyTorch index
UV_INDEX_STRATEGY=unsafe-best-match make setup PIP="uv pip" TORCH_CHANNEL=cu128
uv pip install carla-driver-interface 'simple-lanelet2>=1.4'
```

Choose the `TORCH_CHANNEL` your NVIDIA driver supports (`cu118`, `cu126`, `cu128`, ...).

Download the nuPlan checkpoint (335 MB). It is the one trained on the cameras the
preset renders:

```bash
mkdir -p checkpoints
curl -L -o checkpoints/nuplan-epoch-5.pt \
  https://huggingface.co/AutowareFoundation/auto_e2e/resolve/main/models/nuplan-epoch-5/checkpoint.pt
```

## Step 2 — Set up the scenario side

In a second terminal, from the same clone:

```bash
cd auto_e2e/experiment/closed-loop-carla
uv sync
uv run scenario-setup     # downloads CARLA 1.0, about 14 GB, once
```

`uv sync` installs this framework at the version AutoE2E's lock file pins, with the
AutoE2E presets. Check that the preset is found, without starting CARLA:

```bash
uv run scenario scenario=cut_in/left map=town10hd_opt driver=autoe2e_nuplan --cfg job
```

The printed config should list six cameras, `CAM_F0` to `CAM_R2`, under
`driver.cameras`.

## Step 3 — Check the wiring with a mock

`checkpoint_path=MOCK` loads no model and plans straight ahead. If this run works,
CARLA, the cameras and the connection do too, and what is left is the model.

**Terminal 1**, in `auto_e2e` with its environment active:

```bash
PYTHONPATH=Model/plugins/carla_driver carla-driver-interface serve \
  --policy acs_autoe2e.policy:AutoE2EPolicy \
  --policy-arg checkpoint_path=MOCK --port 50051
```

Wait for `policy 'auto_e2e' serving on 0.0.0.0:50051 (carla mode)`. Leave `--mode` at
its default, `carla`; `--mode alpasim` is for a policy that AlpaSim itself drives
([Running an ACS Policy in AlpaSim](tutorial_autoe2e_alpasim.md)).

**Terminal 2**, in `auto_e2e/experiment/closed-loop-carla`:

```bash
uv run scenario scenario=cut_in/left map=town10hd_opt \
  ego.spawn_lanelet_id=324 scenario.npc_lanelet_id=446 \
  driver=autoe2e_nuplan driver.address=localhost:50051
```

The run launches CARLA, fetches the map the first time, and prints `PASSED` or
`FAILED` with the path of the result. The two lanelet ids place the scenario on
Town10HD_Opt: its defaults name lanelets of another map.

## Step 4 — Drive with the checkpoint

Stop the mock with Ctrl-C and serve the checkpoint instead:

```bash
PYTHONPATH=Model/plugins/carla_driver carla-driver-interface serve \
  --policy acs_autoe2e.policy:AutoE2EPolicy \
  --policy-arg checkpoint_path=checkpoints/nuplan-epoch-5.pt --port 50051
```

Then run the command of Step 3 in terminal 2 again. The policy logs

- `history not ready` during the warm-up. The model reads 6.4 s of ego motion and 3.5 s
  of camera frames, so the preset's `driver.warmup_s: 7.0` drives the ego onto its start
  pose by rule first ([Warming up a policy](driver_interface.md#warming-up-a-policy)).
  The policy's plans are not followed until the warm-up ends.
- a line per plan after that, with the speed, where the plan is at 3 s and 6.4 s, and
  the inference time.

The simulation waits for every plan, so a slow model makes the run longer, not
different. It plans ten times per simulated second: at the 10.5 s per plan AutoE2E
reports for a Tesla V100, 6 simulated seconds take over 10 minutes.

!!! warning "Expect this scenario to fail for now"
    AutoE2E's own notes report that, running on cameras alone, this checkpoint steers
    out of its lane within 2 s of taking over in `cut_in/left`. A `FAILED` for leaving
    the lane is that known behaviour of the model, not a broken setup: the mock run of
    Step 3 is what checks the setup. See the
    [Status section](https://github.com/autowarefoundation/auto_e2e/blob/main/Model/plugins/carla_driver/README.md#status)
    of its plugin.

## Step 5 — Give the model the map and the route

AutoE2E can also use an HD map and the route. The framework writes the map to a
directory (`driver.map_dir`) and sends only its id, so a policy in another process has
to be told where that directory is, through its `map_dir` attribute
([The map, as files](driver_interface.md#the-map-as-files)). `AutoE2EPolicy` sets none:
served as in Step 4, it runs on cameras alone.

Set it in a subclass. Save this as `autoe2e_with_map.py` in the `auto_e2e` directory:

```python
import os

from acs_autoe2e.policy import AutoE2EPolicy


class AutoE2EWithMap(AutoE2EPolicy):
    map_dir = os.environ["ACS_MAP_DIR"]
```

Serve it, and name the same directory on both sides:

```bash
# Terminal 1
ACS_MAP_DIR=/tmp/acs_maps PYTHONPATH=.:Model/plugins/carla_driver \
  carla-driver-interface serve \
  --policy autoe2e_with_map:AutoE2EWithMap \
  --policy-arg checkpoint_path=checkpoints/nuplan-epoch-5.pt --port 50051

# Terminal 2
uv run scenario scenario=cut_in/left map=town10hd_opt \
  ego.spawn_lanelet_id=324 scenario.npc_lanelet_id=446 \
  driver=autoe2e_nuplan driver.address=localhost:50051 \
  driver.map_dir=/tmp/acs_maps
```

`AutoE2E policy: HD map from /tmp/acs_maps/...` in the policy's log says the model has
the map. With the policy on another machine, the directory has to be shared or copied
there.

## Step 6 — Read the result

The run writes to `outputs/YYYY-MM-DD/HH-MM-SS/`:

- `CutInScenario_result.json`: the verdict, and the state of every condition;
- `CutInScenario.trajectory.jsonl`: the run tick by tick, with the model's plans. Turn it
  into a Rerun recording to watch it ([Seeing a run](usage.md#seeing-a-run)).

To see what the model saw, start the policy with `AUTOE2E_ACS_DEBUG_DIR=<dir>`. Every
tenth plan then writes its camera tiles, the raw frames, the ego motion and the plan
there.

## Next: more cases, and your own model

List every place on the map where the cut-in fits, each as the overrides for one run:

```bash
uv run scenario-expand scenario=cut_in/left map=town10hd_opt
```

- [Example Scenarios](scenarios/index.md) lists the other scenarios. The policy keeps
  running between runs; only the scenario's command changes.
- [Metrics](metrics.md) has AlpaSim's metrics under AlpaSim's names, to compare a run
  here with one there.
- To connect a model of your own, implement `BaseDriver`
  ([Writing a policy](driver_interface.md#writing-a-policy)) and declare its cameras in a
  `driver` preset. AutoE2E's
  [`closed-loop-carla`](https://github.com/autowarefoundation/auto_e2e/tree/main/experiment/closed-loop-carla)
  is a small package to copy.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `Could not find 'driver/autoe2e_nuplan'` | The preset's package is not in this environment. Run `scenario` from `experiment/closed-loop-carla`, after `uv sync`. |
| The run cannot reach the policy | It is not serving yet, or on another port or host. Wait for its `serving on` line and check `driver.address`. |
| A plan exceeds its deadline (`DEADLINE_EXCEEDED`) | Inference takes longer than `driver.timeout_s`, 60 s by default, as it does on a CPU. Check that the policy logged `device cuda`, or raise the timeout. |
| `history not ready` after the warm-up | The preset's `driver.warmup_s: 7.0` was overridden. Leave it at 7 s or more. |
| The policy never logs `HD map from` | `map_dir` is unset or is not the run's `driver.map_dir`: see Step 5. |
