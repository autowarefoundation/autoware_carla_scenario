# mini-carla as the Simulator

A run can start [mini-carla](https://pypi.org/project/mini-carla/) instead of
CARLA UE5: a CARLA-compatible traffic simulator without rendering, written in
Rust and released with typesafe_carla (its `simulator/`). Actors are bounding
boxes that move kinematically on the OpenDRIVE road surface, so a scenario
that needs no camera or LiDAR runs in seconds, on any Linux x86_64 or aarch64
machine, without a GPU or a CARLA installation.

## Selecting it

mini-carla is a dependency of the framework: installing
`autoware-carla-scenario` (on Linux x86_64 or aarch64, the platforms its
wheels are built for) installs it too, whether with uv, pip or rosdep's
`python3-autoware-carla-scenario-pip` key, which requests no extras. Pick the
backend in the config:

```bash
uv run scenario scenario=cut_in/left map=nishishinjuku server=mini_carla
```

`server=mini_carla` is the local server settings (`server/localhost.yaml`)
with `server.backend: mini_carla`; `server.backend=mini_carla` on the command
line, or in a scenario's YAML, does the same:

```yaml
server:
  backend: mini_carla       # carla (default) | mini_carla | in_process
  mini_carla_maps_dir: null # more <Name>.xodr maps it offers
```

Like a CARLA server, a simulator that already answers at
`server.host`:`server.port` is reused; otherwise the run starts mini-carla
there and stops it when it ends (a batch keeps one for all its cases).
The `.xodr` maps a run serves (see [Maps](#maps)) are given only to a
mini-carla the run starts: a reused one is asked for its maps, and one that
does not offer the run's own `.xodr` map is refused with a `RuntimeError`
naming it -- stop the running simulator, or choose another `server.port`.
The maps of `server.mini_carla_maps_dir` are only offered, not needed, so one
the reused simulator lacks is warned about and the simulator is reused, as
is one that does not answer the question.

The mini-carla a run starts writes its output to a temporary directory, which
is removed when it is stopped. One that exits on its own, before it becomes
reachable or after (a panic, an abort, the OOM killer), has its exit code and
the last 20 lines of that output quoted, in the startup error or in a warning
when it is stopped -- as a batch does before it restarts the server.

## Versions

mini-carla is released with typesafe-carla under the same version and tested
against that client only. The framework pins both to one release (two
dependencies of its own), and a run refuses a mini-carla whose
version differs from the installed typesafe-carla's. Bump them together.

`MINI_CARLA_BIN` names another executable (a source build, `cargo build
--release` in typesafe_carla's `simulator/`); the version is then not
checked.

## The client

mini-carla speaks LibCarla **ue58-dev**'s RPC, and lays out its world
snapshot as the CARLA release its `--carla-ref` names (default
`$TYPESAFE_CARLA_CARLA_REF`, else ue58-dev since mini-carla 1.3.0) -- the
client has to be of the same one: a CARLA 1.0 client times out waiting for a
ue58-dev snapshot, and a ue58-dev client on a 1.0 one (a mini-carla started
with `--carla-ref 1.0` or `TYPESAFE_CARLA_CARLA_REF=1.0`) fails silently -- it connects and ticks with no error but misreads
the world (no actors, or actors at the origin), which a reused mini-carla is
checked for (below). `scenario`
reads `server.backend` before it starts anything and, for mini-carla, starts
itself again with `TYPESAFE_CARLA_CARLA_REF=ue58-dev` (the client is loaded
when typesafe_carla is first imported), which the mini-carla it starts
inherits; one already running at `server.host`:`server.port` has to follow
ue58-dev too (its default). With a sweep on the command line
(`seed=1,2`, `'seed=range(0,32)'`) it reads the setting from the config
composed without the sweep, so a backend a scenario's YAML or a server group
of its own selects is still found; a sweep over what selects the backend
(`scenario=a,b`, `server=...`, `server.backend=...`) is composed once per
value, and when the cases' backends differ only a literal
`server.backend=`/`server=` on the command line is read. A glob
(`scenario=cut_in/*`) is decided by its first match, as without a sweep. A
program that drives the framework itself, or a pytest suite, sets the variable
before anything imports typesafe_carla:

```bash
TYPESAFE_CARLA_CARLA_REF=ue58-dev uv run pytest ...
```

and the server manager refuses another client with that advice.

A run on the default backend (`server.backend=carla`) that finds a mini-carla
running at `server.host`:`server.port` -- told by its default version string,
`1.0.0-mini-carla` (`--server-version` overrides it, and one that does not
say mini-carla is taken for a CARLA) -- checks it as a mini-carla too, with
the client selected: its version is the same whatever its `--carla-ref`, so
its snapshot tells. A matched pairing (the default CARLA 1.0 client and a
mini-carla started with `--carla-ref 1.0` or `TYPESAFE_CARLA_CARLA_REF=1.0`,
or `TYPESAFE_CARLA_CARLA_REF=ue58-dev` and one of the default ref) is reused
and checked for its served maps too. One whose world the client cannot read
(the 1.0 client times out on a ue58-dev snapshot, the ue58-dev client sees no
spectator in a 1.0 one, or no snapshot comes within a few seconds) is refused
with a `RuntimeError` saying that the server there is mini-carla and its
snapshot layout does not match the client -- run with `server=mini_carla`
(which selects the ue58-dev client), start mini-carla with the client's
`--carla-ref`, or stop that server or choose another `server.port`.

A task of a [SLURM](slurm.md) or [Flyte](flyte.md) batch selects the client
itself, as `scenario` does, before anything imports typesafe_carla: the one
its cases' `server.backend` needs, when they agree, whatever the node's or the
pod's environment selects (a job with `launcher.remote_cwd` and a Flyte pod
have none of the submitting shell's environment). Only a `launcher.env` that
sets `TYPESAFE_CARLA_CARLA_REF` wins over it.

The snapshot mini-carla sends follows its own `--carla-ref` (default
`$TYPESAFE_CARLA_CARLA_REF`, else ue58-dev), which its version string does
not tell. A mini-carla the run starts inherits the variable; one started by
hand follows ue58-dev unless told another ref, and a ue58-dev client reads
a 1.0 snapshot without an error but without its actors (none, or
all at the origin). A reused mini-carla is checked for it: one whose snapshot
lacks the world's spectator has a snapshot layout that does not match the
ue58-dev client, and is refused with a `RuntimeError` saying to start the
simulator with `--carla-ref ue58-dev` or let the run start its own. A
simulator that sends no snapshot within a few seconds, whose world keeps
changing (another client loading maps) or that does not answer cannot tell,
and is reused with a warning.

## Maps

mini-carla runs a map's OpenDRIVE, so a map config written for CARLA runs on
it unchanged:

- a **CARLA town** (`map.name: Town10HD_Opt`, ...): mini-carla downloads the
  town's OpenDRIVE from CARLA's content repository the first time it loads it,
  checks it against its SHA-256 and caches it (`~/.cache/mini-carla`,
  `MINI_CARLA_CACHE_DIR`). Fetch the towns ahead of time, e.g. for an offline
  machine, with `mini-carla --fetch-carla-maps Town10HD_Opt` and run with
  `MINI_CARLA_OFFLINE=1`;
- a **content pack** (`map.pack`, [content_packs.md](content_packs.md)): the
  pack is fetched, verified and deployed as for CARLA, and mini-carla mounts it
  through the same content pack API (`mount_content_pack`), then loads the
  map's OpenDRIVE that the pack's `carla-pack.json` names. A pack map without
  one cannot be loaded;
- a map given as an **`.xodr`** -- `map.xodr_path`, or the one a
  `map.directory` or a `map.source` repository ships: served under `map.name`,
  so `load_world(map.name)` loads it as on CARLA, whether or not
  `map.overwrite_xodr` is set (nothing is installed into a CARLA
  installation). An `xodr_path` that is not an existing file is refused before
  mini-carla starts, with a `FileNotFoundError` naming the key and the resolved
  path -- a relative one is resolved against the current directory;
- a map with **only a Lanelet2 file**, with `map.generate_xodr=true`: roadgen
  converts it to OpenDRIVE, which is served the same way
  ([maps.md](maps.md#a-map-with-only-a-lanelet2-file));
- `map.name: GridTown`, mini-carla's built-in town (3x3 junctions, traffic
  lights, sidewalks, hills).

From Python, `ScenarioQueue(server=CarlaServerManager(backend="mini_carla"),
xodr_path=..., map_name=...)` serves the map the same way: the queue goes by
the server's backend (a `server_backend` naming another one is refused with a
`ValueError`). A manager already started -- `with CarlaServerManager(...) as
server:` -- is given the map at once, since mini-carla reads its maps
directory each time it lists or loads a map; `serve_map` links it there.

`server.mini_carla_maps_dir` offers more `<Name>.xodr` maps by name (a map
the run serves wins over one of the directory of the same name). It is
checked on the machine that runs mini-carla: one that is not an existing
directory there is refused before mini-carla starts, with a `ValueError`
naming the key and the resolved path -- up front for a run or a local batch,
on the node for a SLURM or Flyte batch's tasks (a mini-carla already running
at another `server.host` is not checked). See
mini-carla's own
[Maps](https://github.com/hakuturu583/typesafe_carla/blob/main/simulator/README.md#maps)
for the details.

## What it does not do

- Cameras, LiDARs, radars, depth and semantic images: refused at spawn time.
  A driver policy with sensors, `t4.enabled` and carla_canvas need CARLA.
- No replayer: the recorder writes CARLA's recorder file (the run's replay
  log), which `show_recorder_file_info` reads, but mini-carla cannot replay it.
- Its blueprint library is CARLA 1.0's vehicles, pedestrians and props
  (every `static.prop.*`, 83, each with the box CARLA reports for its
  mesh), so `vehicle.mini.cooper`, the framework's default ego, is there;
  CARLA 0.9's names (`vehicle.mini.cooper_s`, ...) are only with
  mini-carla's `--legacy-blueprints`.
- No physics engine: vehicles follow a kinematic bicycle model, so dynamics
  (tire grip, collisions' impulses) are approximate. Use it to iterate on a
  scenario's logic and sweeps, and CARLA for the verdicts that depend on
  vehicle dynamics or perception.

- Its vehicles steer by their wheels' `max_steer_angle` (70 degrees) times
  the `steering_curve` at the speed, linear in the steer, not as CARLA 1.0's
  MKZ (53 degrees, linear). The trajectory follower steers them by that
  response when `driver.control` (or `ros2.control`) leaves the steering map
  at its default ([driver_interface.md](driver_interface.md), #3522).

The Traffic Manager runs in the client, so `traffic=traffic_manager` (the
default) works as on CARLA.

A prop `SpawnAction` and a construction zone place their objects as on
CARLA: a prop stays where it is put, stops a vehicle or pedestrian that runs
into it, which the collision sensor reports, and is seen by
`sensor.other.obstacle`.

## Static background

mini-carla has no buildings, except for a content pack built for Autoware:
its map's point cloud map
([logical_scenarios.md](logical_scenarios.md#sight-distances) says which) is
the map's static background, and `sensor.other.obstacle` does not see an
actor behind it, as CARLA's does not see through the meshes. A route search's
sight distances and `driver.actor_occlusion`
([driver_interface.md](driver_interface.md#reporting-only-what-the-sensors-see))
read the same model, `mini_carla.occlusion` (in its wheel on Linux x86_64 and
aarch64). Any other map has no background. The model:

* The ground is the lowest point of each **4 m** cell. Every point between
  **0.5 m** and **3 m** above it occupies its **0.5 m** voxel.
* Voxels are grouped by the cells they stand on, touching cells (sides or
  corners) in one group, and a group whose box is under **2 m** on its longer
  side is dropped: poles, posts, hydrants, sign boxes and tree trunks
  hide nothing; buildings, walls, hedges and low tree crowns do.

## In this interpreter (`in_process`)

`server.backend: in_process` runs mini-carla inside the Python interpreter
itself, for the Scenario Editor's in-browser preview, where the framework
runs under Pyodide and can neither launch a process nor serve on a socket
(#3570). Nothing is launched: the simulator comes from the package that
provides it, registered in the entry point group
`autoware_carla_scenario.in_process_simulator` -- typesafe_carla's Pyodide
build -- and `carla.Client` reaches it on its usual connection path, at
`server.host`:`server.port` as ever.

The entry point names an object with two methods, or a zero-argument factory
(a class, a function) returning one
(`autoware_carla_scenario.in_process.InProcessSimulator`):

```python
class InProcessSimulator(Protocol):
    def serve_map(self, name: str, xodr_path: str) -> None: ...  # load/replace the map
    def close(self) -> None: ...                                  # idempotent
```

The run gives it its maps (see [Maps](#maps); of
`server.mini_carla_maps_dir`, only the one it loads, below) with
`serve_map(name, xodr_path)`, the path being one on the
interpreter's file system (Pyodide's virtual one), and calls `close()` when
it ends (a batch keeps it for all its cases). None registered, or more than
one, is an error naming the group. typesafe_carla registers its simulator
(`mini_carla`) in every build, but only the Pyodide build can make one:
natively, `in_process` is an error that says so. The client is the typesafe_carla build
loaded in the interpreter, so the run does not switch it
([The client](#the-client)); otherwise it runs as on mini-carla, with what
mini-carla does not do.

`server.mini_carla_maps_dir` works as for a local mini-carla, whatever
`server.host`: one that is not an existing directory is refused, and a
`map.name` of it is loaded from it. Only that map is served, though, when
the run is to load it: the in-process simulator reads, builds and loads
every map it is given, where mini-carla reads one only when it is loaded, so
the directory's other maps are never read (a broken one among them does not
matter) and `get_available_maps()` does not list them. A client of its own
loads one of them with `CarlaServerManager.serve_from_maps_dir(name)` first.

## Difftests

Being deterministic -- a case run twice logs the same ticks -- mini-carla is
what `scenario-difftest` compares two versions of a scenario package on:
[Difftests of Scenario Packages](difftest.md).
