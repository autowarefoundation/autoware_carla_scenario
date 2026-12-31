# Running a Batch on Flyte

A batch (`scenario 'scenario=<glob>'`, and with `--multirun` every case of each
scenario's sweep) can run its cases as the tasks of a
[Flyte](https://flyte.org/) workflow -- each task a pod with a CARLA of its own
and a GPU, many at once, in a `map_task` -- as it runs them as the tasks of a
SLURM array with `launcher=slurm` ([SLURM](slurm.md)).

```bash
uv run scenario --multirun 'scenario=cut_in/*' +sweep.odd_sample.count=24 \
  launcher=flyte hydra.sweep.dir=/mnt/acs/run-1
```

**It is off unless a run selects it**, as `launcher=slurm` is: a run that does
not name a launcher runs here, and `launcher=slurm` runs under SLURM exactly as
before. The two share the batch's preparation, its records, the task that runs
a chunk of its cases and the collector; only who runs the tasks differs.

| | `launcher=slurm` | `launcher=flyte` |
|---|---|---|
| Prepares the batch (expands, labels, builds, checks it, writes `slurm/manifest.json`) | `scenario ... launcher=slurm` | `scenario ... launcher=flyte` |
| Starts the tasks | `sbatch --array` | nothing: the workflow's `map_task`, over `scenario-flyte tasks` |
| Runs a task's cases, each task on a CARLA of its own | the job script, `slurm.worker` | `scenario-flyte run-task`, the same `slurm.worker` |
| Follows, cancels | `scenario-slurm wait`, `cancel` | the Flyte console |
| Collects (`batch_results.json`, the summary) | `scenario-slurm collect` | `scenario-flyte collect`, the same collector |
| Runs cases again | `scenario-slurm resubmit` | `scenario-flyte resubmit`, then the workflow's tasks over its new submission |

To run several cases at once on one machine, no Flyte is needed: that is
[`launcher=local launcher.jobs=N`](usage.md#several-cases-at-once).

flytekit is not a dependency of this package: the workflow belongs to the
platform that runs it, and calls the commands below.

## How it works

1. **Prepare.** `scenario ... launcher=flyte` expands, labels, builds and
   statically checks the batch exactly as a SLURM batch is prepared, and
   refuses what it refuses, before anything is written. It then writes the
   batch's manifest (`slurm/manifest.json`, naming `"scheduler": "flyte"`) and
   its first submission (`slurm/submissions/0.json`), which splits the cases
   into tasks of `launcher.cases_per_task`, and exits 0. Nothing is submitted.
2. **Map.** `scenario-flyte tasks <dir>` prints, as one line of JSON, what to
   map over:

   ```json
   {"batch_dir": "/mnt/acs/run-1", "submission": 0, "cases": 24, "tasks": [0, 1, 2, ...]}
   ```

   and each task runs `scenario-flyte run-task <dir> <task> --submission <k>`,
   with the `submission` the plan names: it changes to the directory the batch
   was prepared from (the manifest's `cwd`), as the SLURM job script does,
   takes a slot of ports, composes its cases' configs from the manifest (refusing one that
   no longer resolves to the config it was prepared with), starts a CARLA,
   runs its cases one after another and records each one's outcome
   (`slurm/results/<case>.json`) and its own progress
   (`slurm/tasks/<submission>-<task>.json`), as a SLURM task does. On SIGTERM
   (a pod deleted, the task's timeout) it stops the case it is running and
   its CARLA.
3. **Collect.** Once every task has ended, `scenario-flyte collect <dir>`
   prints the summary and writes `batch_results.json`, as a local batch
   does, and exits 0 when every case passed. A case with no outcome is
   reported as `ERROR`, saying which task of which submission was to run it
   and what that task's status says.

A task's exit status is non-zero when the task itself failed (it could not
take ports, start CARLA, or was signalled); a case that runs and fails its
scenario is a result, not a failed task. Flyte's `retries` run a failed task
again, and a task run again runs its whole chunk: every case of it, those
the failed attempt had finished among them, runs again and replaces its
earlier outcome and outputs, so a finished case's verdict can change.

## The workflow

Every pod of the workflow mounts the batch's directory **at the same path**
(an EFS or FSx for Lustre volume through a PVC, say): the manifest records the
batch's absolute path, and the tasks write their outputs and records into it,
as SLURM's nodes do on shared storage.

Every task's pod must also see **the directory `prepare` ran `scenario`
from**, at the same path: the manifest records it (`cwd`), and `run-task`
changes to it before anything else, as the SLURM job script does, so that a
case's relative paths (`map.lanelet2_path=data/x.osm`, a scenario package's
files) resolve as they did when the batch was prepared and checked. Run
`prepare` from a directory every task's image has at the same path (the
image's working directory, when both run one image built on the same base),
or from the shared volume. Where it does not exist, `run-task` runs nothing:
it prints `Error: cannot change to the batch's working directory ...`,
records the task as `failed` with that error (which `collect` reports for
its cases) and exits 1, a failed task.

```python
import functools
import json
import os
import subprocess
from typing import NamedTuple

from flytekit import Resources, map_task, task, workflow

BATCH_ROOT = "/mnt/acs"  # the shared volume, mounted here in every pod


class Plan(NamedTuple):
    submission: int
    tasks: list[int]


@task(requests=Resources(cpu="2", mem="4Gi"), pod_template=shared_volume)
def prepare(name: str, overrides: list[str]) -> Plan:
    batch_dir = f"{BATCH_ROOT}/{name}"
    subprocess.run(
        ["scenario", "--multirun", *overrides, "launcher=flyte",
         f"hydra.sweep.dir={batch_dir}"],
        check=True,
    )
    plan = subprocess.run(
        ["scenario-flyte", "tasks", batch_dir],
        check=True, capture_output=True, text=True,
    )
    tasks = json.loads(plan.stdout)
    return Plan(submission=tasks["submission"], tasks=tasks["tasks"])


@task(
    requests=Resources(cpu="8", mem="24Gi", gpu="1"),
    pod_template=carla_gpu_pool,  # amd64 node selector, GPU toleration, the volume
    retries=2,
)
def run_task(name: str, submission: int, task_index: int) -> int:
    subprocess.run(
        ["scenario-flyte", "run-task", f"{BATCH_ROOT}/{name}", str(task_index),
         "--submission", str(submission)],
        check=True,
    )
    return task_index


@task(requests=Resources(cpu="2", mem="4Gi"), pod_template=shared_volume)
def collect(name: str) -> bool:
    """Whether every case passed; a batch that cannot be collected fails."""
    batch_dir = f"{BATCH_ROOT}/{name}"
    done = subprocess.run(["scenario-flyte", "collect", batch_dir], check=False)
    if not os.path.exists(f"{batch_dir}/batch_results.json"):
        raise RuntimeError(f"{batch_dir} could not be collected")
    return done.returncode == 0


@workflow
def scenario_batch(name: str, overrides: list[str]) -> bool:
    plan = prepare(name=name, overrides=overrides)
    done = map_task(
        functools.partial(run_task, name=name, submission=plan.submission),
        concurrency=16,
        min_success_ratio=0.01,
    )(task_index=plan.tasks)
    passed = collect(name=name)
    done >> passed
    return passed
```

`pyflyte run workflow.py scenario_batch --name run-1 --overrides '[...]'` runs it
(locally, without the `pod_template`s, as well as on a cluster). It returns
whether every case passed, so a batch whose scenarios fail is a result, not a
failed workflow; `collect` fails only when the batch cannot be collected.

- `run_task` returns its index rather than nothing: a `map_task` tolerates a
  failed task only when the task has an output.
- `run_task` passes the plan's `submission`: without `--submission`,
  `run-task` runs the latest submission as the task starts, which is another
  one if the batch was resubmitted after the plan was printed.
- `min_success_ratio=0.01` lets the batch be collected when some tasks failed
  (at least one must succeed): their cases are reported as `ERROR`, and
  `scenario-flyte resubmit` runs them again. flytekit's local execution reads
  a ratio of `0.0` as "every task must succeed".
- `collect` takes no output of the map: `done >> passed` runs it after the
  map ends.

### Pods and nodes

- **One image, CARLA inside.** The task's worker starts CARLA itself
  (`CARLA_EXECUTABLE`), restarts it when it crashes and stops it however the
  task ends, as under SLURM; so the server runs in the task's own container,
  not in a sidecar. The image [`pack-scenario-image`](docker.md) builds holds
  the client only: build the task's image on it with a CARLA server added,
  for `linux/amd64` (CARLA runs on x86_64 alone). `prepare` and `collect`
  start no CARLA and run on any node, arm64 among them.
- **A GPU node pool.** An x86_64 GPU node group (or Karpenter NodePool),
  labelled and tainted for these tasks, and the NVIDIA device plugin (or the
  GPU Operator). The task's pod template selects it
  (`kubernetes.io/arch: amd64`, the pool's label) and tolerates its taint;
  `Resources(gpu="1")` gives the task its GPU. CARLA renders off-screen through
  Vulkan: the image needs the Vulkan loader and the pod
  `NVIDIA_DRIVER_CAPABILITIES=all`. To run several tasks on one GPU (SLURM's
  `gres=shard:1`), use the GPU Operator's time-slicing or MIG.
- **The environment** is the pod's: the image's, and what the pod template
  and the workflow set (`CARLA_EXECUTABLE`, a driver policy's variables,
  secrets). Nothing of the preparing pod's environment is recorded, unlike a
  SLURM batch's `env_passthrough`. The CARLA client is the one exception:
  `run-task` selects the one its cases' `server.backend` needs before it
  imports typesafe_carla -- mini-carla's ue58-dev
  (`TYPESAFE_CARLA_CARLA_REF`, [The client](mini_carla.md#the-client)), as
  `scenario` does -- whatever the image sets.
- **Backends run as docker containers** (`backends.*`, `autoware.launcher.type:
  docker`) need a docker daemon, which a pod does not have: a batch that uses
  them runs under SLURM or locally.
- **Ports on the host's network.** A pod on the host's network
  (`hostNetwork: true`) shares the node's ports with every other such pod, so
  each task takes a slot of ports, as a SLURM task does (`port_base`,
  `port_slots`, `port_lock_dir`). The slot it tries first is made of its
  batch's directory, its submission and its task index, so the tasks of one
  `map_task` start on consecutive slots (wrapping round after `port_slots`
  tasks, as SLURM's do). The slot locks -- and the ROS domains, which share
  them -- coordinate the tasks on a node only when `port_lock_dir` is a
  directory every such pod on the node shares: a `hostPath` volume mounted at
  the same path in each pod. The default, under `/dev/shm`, is the pod's own:
  in a pod whose PID 1 is its own (the usual case) it is taken, so two tasks
  that start on one slot (two batches, say) may both take it, and co-located
  pods that ask for one ROS domain all get it. A pod on its own network needs
  none of this, unless it has `hostPID: true`.
- **`hostPID: true`.** Every task takes its slot and ROS domains, whatever its
  pod's network. In a pod with `hostPID: true`, PID 1 is the node's, so the
  default lock directory -- the pod's own `/dev/shm`, or its `/tmp` -- is
  refused and the task stops, asking for `port_lock_dir`: set it to a
  directory the pod can write (on the host's network, the shared `hostPath`).

## `scenario-flyte`

`scenario-flyte` takes the batch's directory:

```bash
scenario-flyte tasks    /mnt/acs/run-1         # the tasks of the latest submission, as JSON
scenario-flyte run-task /mnt/acs/run-1 3       # task 3 of the latest submission
scenario-flyte collect  /mnt/acs/run-1         # summary, batch_results.json
scenario-flyte resubmit /mnt/acs/run-1         # a new submission: the cases with no result
```

| Command | Option | |
|---|---|---|
| `tasks`, `run-task` | `--submission K` | the submission, by its index (`slurm/submissions/<K>.json`; `0` is the first); default: the latest when the command starts. A workflow passes `run-task` the `submission` that `tasks` (or `resubmit`) printed |
| `resubmit` | `--failed` | also the cases that ran and failed (not the invalid ones) |
| `resubmit` | `--cases a,b` | these cases instead, by label (`name`, or `name#k` for a scenario with several cases) or by the case's position in the batch, counted from 0 (labels count per scenario, from 1); a case named twice runs once |
| `resubmit` | `--cases-per-task N` | cases a task runs (at least 1); default: the batch's `launcher.cases_per_task` |
| `resubmit` | `--force` | record it even while a task of the latest submission has not ended |
| `resubmit` | `--dry-run` | print the cases it would run again, recording nothing; it still exits 1 where `resubmit` would refuse |

`resubmit` records a new submission of the cases with no outcome, no verdict
or a stale one, and those that raised on every attempt (`--failed` adds those
that ran and failed, not the invalid ones: an invalid condition ended those, so
they neither passed nor failed; name them with `--cases`, #4446), and prints its tasks as `tasks` does; run the workflow's
`map_task` over them (`run-task --submission K`), then `collect`. With nothing
to run again it says so and exits 0. Ctrl-C, in any command, prints
`scenario-flyte: interrupted` and exits 130.

`resubmit` refuses (`Error: ...`, exit 1), as `scenario-slurm resubmit`
refuses a batch with a job queued or running, while a task of the latest
submission has not ended: one with no record yet (not started, a `map_task`
still starting it) or whose record (`slurm/tasks/<K>-<task>.json`) is in no
final state (`done`, `failed`, `cancelled`). A task started after the new
submission was recorded would otherwise, without `--submission`, run the new
one's chunk, or none. Wait for the workflow to end, or stop it; a task whose
pod never started, or was killed outright (its record still says `running`),
keeps it refusing, so once nothing of the workflow runs or will start, pass
`--force`. A failed task Flyte is about to retry looks ended until its retry
starts: resubmit once the workflow has ended.

Each command refuses a SLURM batch, and `scenario-slurm` refuses a Flyte
batch but for `collect`: a Flyte batch has no SLURM job to follow, resubmit or
cancel. A batch directory that cannot be read is one `Error: ...` line, exit 1.

## Configuration

`launcher=flyte` selects `conf/launcher/flyte.yaml`; every key can be set on the
command line (`launcher.cases_per_task=4`). How many tasks run at once, their
resources, retries and timeout are the workflow's.

| Key | Default | |
|---|---|---|
| `cases_per_task` | `null` | cases a task runs on its CARLA; `null`: one case a task, in no more than `max_tasks` tasks |
| `max_tasks` | `5000` | without `cases_per_task`, the cases spread over no more tasks than this: set it to your Flyte deployment's limit on a `map_task`'s size |
| `headless` | `true` | unset `DISPLAY` in the task, so CARLA renders off-screen |
| `start_stagger_seconds` | `0` | no task of the batch starts sooner than this after another did (a lock in the batch's directory) |
| `port_base`, `port_slots`, `port_lock_dir` | `20000`, `1000`, `null` | each task's ports, as [SLURM's](slurm.md#ports): they matter only to pods on the host's network, which want `port_lock_dir` on a `hostPath` the node's pods share, and to pods with `hostPID: true`, where `port_lock_dir` must name a directory the pod can write ([Pods and nodes](#pods-and-nodes)) |

Each value is checked as the SLURM launcher checks it, before anything is
built, and an unknown key is refused, naming it. `--no-wait` and
`--resume-into` are refused with `launcher=flyte`.

`cases_per_task` trades a task's start -- CARLA takes about 50 s to start, and
a driver policy about as long to load -- against how evenly the cases spread
and how many a lost task takes with it.
