# Backends a Run Starts

Some parts of a scenario run on more than CARLA. One example is a pedestrian
whose motion a model generates (`SmartPedestrianControllerAction`, which uses
the ARDY container). Another is a renderer served by a process of its own. Such
a part declares on its class the backends it needs, with `@need_prepare`:

```python
from autoware_carla_scenario.prepare.declare import need_prepare
from autoware_carla_scenario.pedestrian.ardy import ArdyBackend


@need_prepare(ArdyBackend)
class SmartPedestrianControllerAction(BaseAction): ...
```

The scenario queue then starts what its scenarios need before they run, and
stops it when the queue stops.

## When a backend starts

The queue has a preparer, `prepare.pool.BackendPool`, which `scenario`
builds from `backends`. The preparer looks at each scenario before it runs:

- **When the queue starts**, before the CARLA server, it starts what the queue's
  scenarios declare.
  - The scenario class's own `@need_prepare` counts.
  - So do the declarations on the classes that a declarative (YAML) scenario's
    actions build. These are read from the compiled document without CARLA.
  - On SLURM, the worker does the same for its task's cases once its CARLA is
    up.
- **After each scenario's `setup()`, before its run ticks**, it starts whatever
  the registered actions need that is not running yet. This covers a Python
  scenario whose actions only exist once `setup()` has built them.

Each backend starts at most once per queue. The next scenario that needs it
finds it running. An action reaches the backend it needs with
`prepare.pool.running_backend(ArdyBackend)`.

An action that runs without a queue starts its backend itself the first time it
fires, with that backend's defaults, and stops it when the process exits.

## Resources

Before starting anything, the preparer adds up what the backends it is about to
start take, as each one declares in `prepare.Resources`:

- GPU memory on each GPU it runs on, in MiB;
- host memory, in MiB.

It then compares that with what the host has free:

- the free memory of each GPU this process may use, from `nvidia-smi`, limited
  by `CUDA_VISIBLE_DEVICES` (SLURM sets it for a job's GPUs);
- `MemAvailable`, the host's own, since a container runs outside the job that
  starts it.

If anything falls short, the run fails with `InsufficientResourcesError` before
any backend starts. The message names what each backend needs and what is
free:

```text
InsufficientResourcesError: the host cannot run the backends this run needs --
ardy: 24000 MiB of GPU memory needed, 9120 MiB free on the roomiest GPU (0)
(needed: ardy (24000 MiB GPU, 16000 MiB host)). Free the memory, or lower what
a backend is said to take (backends.<name>.gpu_memory_mb / memory_mb).
```

The GPU memory is checked on the GPUs `docker run` gives the container:

- `gpus: auto`: the GPU the preparer places it on, and it is started with
  `--gpus device=<that GPU>` (by UUID under `CUDA_VISIBLE_DEVICES`). Each of
  these, the largest first, is placed on the GPU with the most room left.
  When that leaves one without room, the other ways to place them are tried,
  and the run is refused only when none fits them all; the message then names
  the ones the first placement left out;
- `gpus: device=N`: GPU `N`;
- `gpus: '"device=N,M"'` (quoted, as `docker run --gpus` takes a list): each
  GPU listed. Without the quotes (`gpus: device=N,M`) it is refused before
  anything starts: docker reads the comma as the end of an option, takes
  `device=N` and a count `M`, and refuses the two together;
- a count, `gpus: N`: GPUs `0` to `N-1`, the ones `docker run --gpus N`
  gives;
- `gpus: all`: every GPU this process may use.

A container on GPUs it is set to (every case but `auto`) needs its
`gpu_memory_mb` free on each of them, and is placed before the `auto` ones. One
with `gpus: none` needs no GPU at all. A `gpus` that does not say which GPUs
docker gives (a GPU's UUID, other `--gpus` options) is refused for a backend
that takes GPU memory, naming `backends.<name>.gpus` and
`backends.<name>.gpu_memory_mb`: set `gpus` to one of the above, or
`gpu_memory_mb: 0` to skip the check.

The check is a snapshot of what is free when the backends start. It cannot see
what others are about to take:

- CARLA, when the queue starts it, starts after the backends. Its GPU memory
  must be left free, beyond what the backends take.
- Another run on the same host that has started a backend that is still
  loading has not taken its GPU memory yet. Two runs that prepare at the same
  time can both pass the check and run out of GPU memory when they load.
- `CUDA_VISIBLE_DEVICES` is read as `nvidia-smi`'s indices or UUIDs, and a
  GPU index -- the one `auto` is placed on, `device=N`, `"device=N,M"`, a
  count's `0` to `N-1` -- is `nvidia-smi`'s as this process sees it. Inside a
  SLURM job whose cgroup renumbers its GPUs from 0, that is the job's own
  numbering (host GPU 3 seen as 0: `gpus: device=0`, not `device=3`), while
  the docker daemon runs outside the job and counts the host's. So with
  `CUDA_VISIBLE_DEVICES` set, every GPU named by index reaches docker by the
  UUID `nvidia-smi` gives it (`--gpus device=GPU-...`, or
  `--gpus '"device=GPU-a,GPU-b"'` for several) -- the GPU the memory was
  checked on (#2669). Without `CUDA_VISIBLE_DEVICES` the indices are the
  host's and are passed on as they are (`--gpus device=N`, `--gpus N`), as
  they are when `nvidia-smi` does not list one.
- With `CUDA_VISIBLE_DEVICES` set, `gpus: all` (and `auto` with
  `gpu_memory_mb: 0`) gives the container the visible GPUs alone, by the
  UUIDs `nvidia-smi` gives them (`--gpus device=GPU-...`, or
  `--gpus '"device=GPU-a,GPU-b"'` for several), not `--gpus all`, so a SLURM
  job's container stays within the job's GPUs (#2584) even where the job
  renumbers them. A MIG instance (`MIG-...`) is passed on as given; an entry
  that names no GPU (`-1`, `NoDevFiles`) is left out, and with none visible
  the container gets no GPU. Without `CUDA_VISIBLE_DEVICES`, they pass
  `--gpus all`. A GPU that `device=` or a count names and that is not visible
  is refused.

## Containers

`prepare.docker.DockerBackend` runs a backend as a container on this host. It:

- checks that docker is usable, and warns when it has no nvidia runtime;
- pulls the image if the host lacks it (`pull: missing`, the default; also
  `always` or `never`). `docker run` itself never pulls (`--pull never`), so
  with `pull: never` an image the host lacks fails the start at once;
- runs the container on its GPU, with its port published on `127.0.0.1` at a
  free port;
- follows the container's log into the run's output directory
  (`backend_<name>.log`; `backend_<name>-<array job id>_<task>.log` in a
  SLURM array task, each task starting its own, and
  `backend_<name>-local-<submission>_<job>.log` in a job of a batch run here
  in several, `launcher.jobs`);
- waits until the service answers, for up to `startup_timeout_s`.

A container that exits while starting is kept until its logs are read into the
error, and then removed; every container is removed when its run ends. So is
one `docker run` created but failed to start (a port taken in the meantime, a
GPU error, a timeout, Ctrl-C), and one whose `docker stop` timed out
(`docker rm --force`).

It labels each container with the host and process that started it. A container
left behind by a killed run is removed the next time a backend of its name
starts. Only that one is removed: two runs on one host, such as two SLURM jobs,
each keep their own.

## Settings

Each backend reads its own block under `backends` of the config, and every key
is optional:

```yaml
backends:
  ardy:
    image: ghcr.io/hakuturu583/carla_ardy_backend:0.1.0
    model: soma             # the ARDY checkpoint
    acceleration: none      # none, compile, trt
    gpus: auto              # the GPU the preparer chose; or all, device=N
    hf_home: ~/.cache/huggingface
    gpu_memory_mb: 24000
    memory_mb: 16000
    startup_timeout_s: 1800 # a first start downloads ~20 GB of weights
    timeout_s: 120          # one generation step
    pull: missing
    docker_args: []
```

```bash
scenario scenario=... backends.ardy.image=ghcr.io/hakuturu583/carla_ardy_backend:0.2.0
```

A batch starts its backends from its first case's `backends`, so its cases
must share them. A batch whose cases differ in any `backends` key is refused
before anything runs, naming the key and the cases (#3575); set it on the
command line, or run the cases as separate batches.

The settings are checked when the backend is built, before any image is
pulled or container started. A key that is absent or null takes its default.
The settings every container backend shares:

- `image` is a non-empty image name, and `gpus` `auto`, `all`, `none` or what
  `docker run --gpus` takes (`device=N`, a count of 1 to 1024: `gpus: 0` is
  refused, use `none`). `auto` is the GPU the preparer placed the backend on,
  and it places one only when it asks for GPU memory: with `gpu_memory_mb: 0`
  there is no placement, and `auto` passes `--gpus all`, every GPU, as `all`
  does -- every visible one, under `CUDA_VISIBLE_DEVICES`
  ([Resources](#resources)) -- (`none` gives it none). With `gpu_memory_mb` above 0, `gpus` must say
  which GPUs docker gives the container ([Resources](#resources));
- `pull` is `missing`, `always` or `never`;
- `startup_timeout_s` (and ARDY's `timeout_s`) is a finite number of seconds
  above 0;
- `gpu_memory_mb` and `memory_mb` are whole numbers, not negative;
- `docker_args` is a list (`[--shm-size=8g]`), never a string; its items are
  text or numbers, not null (a bare `-`), a boolean, a list or a mapping.

A mount's host path (ARDY's `hf_home`) has `~` expanded and a relative one
taken from the working directory, so `hf_home: hf_cache` mounts
`$PWD/hf_cache`, not a docker named volume called `hf_cache` (#2669). A
host path that holds a colon once resolved (`/data/run:2024/hf`) is bound
with `--mount`, since `--volume` splits on colons, and made first when
missing, as `--volume` would (#3260).

ARDY's own settings: `model` and `hf_home` are non-empty text, and
`acceleration` is `none`, `compile` or `trt`. A `false`, a number or `''` is
refused rather than handed to the container as its text.

A value refused is an error naming its key, such as
`backends.ardy.startup_timeout_s must be finite and above 0, got -1`, and so
is a key the backend does not take, with the closest one it does
(`backends.ardy.startup_timeout is no backends.ardy setting, got 60 (did you
mean backends.ardy.startup_timeout_s?): the settings are ...`, #3882): a
misspelled key used to be ignored and its default used. A
run refuses the settings of a backend this package ships (`backends.ardy`)
before anything starts, along with the rest of its config. A backend of
another package has its settings checked when its scenario is prepared.

The ARDY text encoder is Llama-3-8B, which is gated on Hugging Face. The
container gets the host's Hugging Face cache, where the token and the weights
are, at `hf_home`. It also gets `HF_TOKEN` when this process has one.

## Adding a backend

A backend class has two parts:

- a `backend_name`, which is its settings' key under `backends`;
- a `from_settings(settings)` class method that builds it.

What it builds implements `prepare.Backend`: `name`, `resources()`,
`start(log_dir, gpu)`, `address()` and `close()`. For a container, subclass
`prepare.docker.DockerBackend`, build its `DockerSettings` with
`prepare.docker.read_docker_settings(name, settings, ...)`, which reads and
checks the shared keys above (check your own keys with its helpers, such as
`positive_seconds`; refuse a key you do not read with
`refuse_unknown_settings(name, settings, DOCKER_SETTING_KEYS | your_keys)`,
as ARDY does), and implement
`ready(timeout_s)` to say when the service answers. Then put
`@need_prepare(YourBackend)` on the action, scenario or renderer that needs it.
