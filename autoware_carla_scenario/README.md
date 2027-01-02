# Autoware CARLA Scenario

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/autowarefoundation/autoware_carla_scenario/master/autoware_carla_scenario/docs/assets/logo/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/autowarefoundation/autoware_carla_scenario/master/autoware_carla_scenario/docs/assets/logo/logo-light.svg" alt="Autoware CARLA Scenario" width="480">
  </picture>
</p>

A CARLA scenario testing framework for [Autoware](https://www.autoware.org/). Drives an Autoware ego vehicle through configurable scenarios in the [CARLA simulator](https://carla.org/), evaluates pass/fail conditions tick-by-tick, and produces JSON results plus a trajectory log of the run.

It is typically run against OpenDRIVE maps produced by the `convert` CLI of [`autoware_lanelet2_to_opendrive`](https://github.com/hakuturu583/autoware_lanelet2_to_opendrive), but does not depend on it: the Lanelet2 and OpenDRIVE maps are loaded as two independent coordinate systems, related only through CARLA world coordinates.

## Features

- Automated scenario execution against CARLA 1.0 (Unreal Engine 5.8; its nightly and `0.10.0` with `TYPESAFE_CARLA_CARLA_REF`), through the statically typed [typesafe_carla](https://github.com/hakuturu583/typesafe_carla) client.
- [Hydra](https://hydra.cc/)-composed configurations for map, server, ego, entities, and scenario.
- Glob-pattern batch execution of multiple scenarios in a single CARLA session.
- Condition system: timing, collisions, traffic signals, speed/standstill, lane/area position, waypoint crossing, plus logical (`And`/`Or`/`Not`), latching (`Sticky`), and persistent combinators.
- Action system: turns, lane changes, traffic-light state, speed and routing, spawning and despawning, adversarial NPCs and pedestrians.
- Pluggable traffic backends: CARLA's TrafficManager by default, `traffic=sumo` (SUMO co-simulation), `traffic=hybrid` (the TrafficManager near the ego, a mesoscopic model far from it), `traffic=none` for an empty road, or a traffic simulator of your own through an entry point ([docs](docs/traffic_backends.md)).
- Coordinate transforms between Lanelet2, OpenDRIVE, and CARLA world frames.
- Hydra `lanelet_constraint` sweeper plugin for parametric map-driven sweeps (resolvable without CARLA).
- A static web Scenario Editor for authoring scenarios, and `scenario-document` to validate them and export them as reproducible packages.
- A trajectory log of every run (actors, lights, map, the ego's plan, conditions, verdict; JSON Schema in the package), which the `rerun` extra turns into a Rerun recording as the run ends (`rerun.enabled=true`), to see the run, beside CARLA's native recording.
- `scenario-setup` downloads CARLA 1.0 (`--nightly`: the nightly build; `--auto`: the build typesafe-carla's client matches), which the runner then launches by itself.
- CARLA maps cooked as content packs: `map.pack=OWNER/REPO/PACK@VERSION` downloads the pack through [carla-pack-registry](https://github.com/autowarefoundation/carla_content_pack_registry) (the `pack` extra; access by GitHub repository permissions, or `hf:OWNER/REPO/PACK` from a public Hugging Face repository), reads its Lanelet2 map and OpenDRIVE, and mounts it on the server before the map loads ([docs](docs/content_packs.md)).
- pytest integration via `CarlaScenarioFixture` (auto-skips when there is no CARLA to launch).

## Installation

Python 3.10 to 3.14 (`>=3.10,<3.15`, the interpreters CI tests), Linux x86_64 or aarch64 (CARLA's server itself is x86_64 only; see [installation](docs/installation.md#operating-system)). Install via the workspace root:

```bash
# From the repository root
uv sync --dev
```

The CARLA client is [typesafe_carla](https://github.com/hakuturu583/typesafe_carla) (`typesafe-carla` on PyPI), a plain dependency — no extra to request — imported as `import typesafe_carla.carla as carla`. Its PyPI wheel carries the CPython package prebuilt, so the sync above compiles nothing ([installation](docs/installation.md) has the cases that build it instead). The official `carla` wheels, and CARLA 0.9.16 (UE4), are no longer supported. CARLA's simulator binary itself is downloaded by `uv run scenario-setup` (the CARLA 1.0 release by default, `--nightly` for the nightly build, into `~/.autoware_carla_scenario/bin/carla`); see the [quick start](docs/quickstart.md).

## Quick usage

The main CLI entry points (every command the package installs is in [CLI Commands Overview](docs/usage.md#cli-commands-overview)):

| Command | Framework | Purpose |
|---------|-----------|---------|
| `scenario` | Hydra | Run autonomous-driving scenario tests in CARLA |
| `scenario-setup` | argparse | Download CARLA (1.0; `--nightly [DATE\|COMMIT]` for a nightly build, `--auto` for the one the client was built from) for `scenario` to launch |
| `detect-no-3d-model` | argparse | Detect lanelets without a matching 3D ground model in CARLA |
| `scenario-document` | argparse | Validate, compile or export a Scenario IR document (the web Scenario Editor's YAML) |

### Run a scenario

Uses a CARLA server already listening on the configured host/port, or launches one: `CARLA_EXECUTABLE`, else the one `scenario-setup` installed.

```bash
# Single scenario
uv run scenario scenario=intersection_passing/straight

# Batch run via glob pattern (sequential, single CARLA session)
uv run scenario scenario='intersection_passing/*'

# Other built-in scenarios
uv run scenario scenario=lane_change/left
uv run scenario scenario=temporary_stop/temporary_stop
uv run scenario scenario=traffic_light_compliance/traffic_light_compliance
```

Results (JSON and the trajectory log) are written under the configured output directory; judge a set of runs with `scenario-gate` and merge their coverage with `scenario-coverage`.

### Detect missing 3D models

For diagnosing lanelets that do not project onto a CARLA ground mesh, pass a
map config (run from the repository root, with CARLA running); the detected IDs
are written to its `no_3d_model_lanelet_ids`:

```bash
uv run detect-no-3d-model \
  autoware_carla_scenario/src/autoware_carla_scenario/examples/conf/map/nishishinjuku.yaml
```

## Documentation

Full guides live under [`docs/`](docs/) and are served by MkDocs:

- [`docs/installation.md`](docs/installation.md) — system requirements, CARLA setup, `uv` install steps.
- [`docs/usage.md`](docs/usage.md) — every CLI command, configuration overrides, glob batch execution, scenario documents.
- [`docs/architecture.md`](docs/architecture.md) — module layout, scenario lifecycle, condition/action system.
- [`docs/api.md`](docs/api.md) — API reference (hand-maintained).
- [`docs/development.md`](docs/development.md) — contributing, testing, pre-commit, release flow.
