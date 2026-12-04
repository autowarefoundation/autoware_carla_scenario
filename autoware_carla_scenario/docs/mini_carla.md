# mini-carla as the Simulator

A run can start [mini-carla](https://pypi.org/project/mini-carla/) instead of
CARLA UE5: a CARLA-compatible traffic simulator without rendering, written in
Rust and released with typesafe_carla (its `simulator/`). Actors are bounding
boxes that move kinematically on the OpenDRIVE road surface, so a scenario
that needs no camera or LiDAR runs in seconds, on any Linux x86_64 or aarch64
machine, without a GPU or a CARLA installation.

## Selecting it

Install the `mini-carla` extra, then pick the backend in the config:

```bash
uv pip install "autoware-carla-scenario[mini-carla]"
```

```bash
uv run scenario scenario=cut_in/left map=nishishinjuku server=mini_carla
```

`server=mini_carla` is the local server settings (`server/localhost.yaml`)
with `server.backend: mini_carla`; `server.backend=mini_carla` on the command
line, or in a scenario's YAML, does the same:

```yaml
server:
  backend: mini_carla       # carla (default) | mini_carla
  mini_carla_maps_dir: null # more <Name>.xodr maps it offers
```

Like a CARLA server, a simulator that already answers at
`server.host`:`server.port` is reused; otherwise the run starts mini-carla
there and stops it when it ends (a batch keeps one for all its cases).

## Versions

mini-carla is released with typesafe-carla under the same version and tested
against that client only. The framework pins both to one release (the
dependency and the `mini-carla` extra), and a run refuses a mini-carla whose
version differs from the installed typesafe-carla's. Bump them together.

`MINI_CARLA_BIN` names another executable (a source build, `cargo build
--release` in typesafe_carla's `simulator/`); the version is then not
checked.

## The client

mini-carla speaks LibCarla **ue58-dev**'s RPC, whose world snapshot the CARLA
1.0 client (the framework's default) cannot read. `scenario` reads
`server.backend` before it starts anything and, for mini-carla, starts itself
again with `TYPESAFE_CARLA_CARLA_REF=ue58-dev` (the client is loaded when
typesafe_carla is first imported). A program that drives the framework itself,
or a pytest suite, sets the variable before anything imports typesafe_carla:

```bash
TYPESAFE_CARLA_CARLA_REF=ue58-dev uv run pytest ...
```

and the server manager refuses another client with that advice.

## Maps

mini-carla runs the map's OpenDRIVE. The run serves it under `map.name`, so
`load_world(map.name)` loads it as on CARLA:

- the OpenDRIVE a content pack carries (`map.pack`,
  [content_packs.md](content_packs.md)): the one its CARLA map was cooked
  from. The pack is fetched and verified as for CARLA, and its Lanelet2 map
  read, but it is not mounted anywhere: mini-carla runs the OpenDRIVE alone;
- the `.xodr` a `map.directory` or a `map.source` repository ships;
- `map.xodr_path`, which wins over the others, whether or not
  `map.overwrite_xodr` is set: nothing is installed into a CARLA
  installation;
- for a CARLA town without one, the OpenDRIVE read from a CARLA server once
  and cached (`maps.md`): run the map on CARLA once, or give its `.xodr`;
- `map.name: GridTown`, mini-carla's built-in town (3x3 junctions, traffic
  lights, sidewalks, hills).

So a map config written for CARLA runs on mini-carla unchanged. One with no
OpenDRIVE anywhere (a pack that carries none, a CARLA town never read) is
refused before anything starts.

## What it does not do

- Cameras, LiDARs, radars, depth and semantic images: refused at spawn time.
  A driver policy with sensors, `t4.enabled` and carla_canvas need CARLA.
- The recorder: the run logs that there is no replay log and goes on.
- Its blueprint library is CARLA 0.9/0.10's: `vehicle.mini.cooper`, the
  framework's default ego, is missing (`vehicle.mini.cooper_s` and
  `vehicle.lincoln.mkz` are there), so set `ego.vehicle_type` and the
  scenario's NPC types to one it has.
- No physics engine: vehicles follow a kinematic bicycle model, so dynamics
  (tire grip, collisions' impulses) are approximate. Use it to iterate on a
  scenario's logic and sweeps, and CARLA for the verdicts that depend on
  vehicle dynamics or perception.

The Traffic Manager runs in the client, so `traffic.backend=traffic_manager`
works as on CARLA.
