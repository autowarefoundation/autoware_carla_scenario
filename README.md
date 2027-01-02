# Autoware CARLA Scenario

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="autoware_carla_scenario/docs/assets/logo/logo-dark.svg">
    <img src="autoware_carla_scenario/docs/assets/logo/logo-light.svg" alt="Autoware CARLA Scenario" width="480">
  </picture>
</p>

A scenario-testing framework for validating [Autoware](https://www.autoware.org/)
on the [CARLA](https://carla.org/) simulator. A Hydra-driven scenario runner
loads an OpenDRIVE map into CARLA, drives an Autoware ego vehicle, evaluates
pass/fail conditions, and records JSON results and a trajectory log of every
run (seen in the Rerun viewer: with the `rerun` extra and `rerun.enabled=true`,
each run's log becomes a `.rrd` recording as the run ends). Scenarios can be
authored in a static web editor, served with the documentation, and checked and
exported as reproducible packages with `scenario-document`.

The maps are typically produced by
[`autoware_lanelet2_to_opendrive`](https://github.com/hakuturu583/autoware_lanelet2_to_opendrive),
which converts Lanelet2 `.osm` maps to OpenDRIVE. This framework used to live in
that repository as a second workspace member, but it does not depend on the
converter: a Lanelet2 map and an OpenDRIVE map are loaded side by side as two
independent coordinate systems, related only through CARLA world coordinates.
Any OpenDRIVE file that describes the same place as the Lanelet2 map will do.

## Repository layout

```
.
├── autoware_carla_scenario/          # The framework package (uv workspace member)
├── data/                             # nishishinjuku fixture map used by the tests and examples
├── examples/scenario_package_template/  # A standalone scenario package to copy
├── stl_driver/                       # The STL policy, a simulated ego for tuning scenarios (uv workspace member, Rust core)
├── commonroad_metrics/               # The CommonRoad worker behind the CommonRoad metrics (own uv.lock)
├── .github/actions/                  # Composite actions (incl. scenario image packing)
├── pyproject.toml                    # uv workspace root
└── uv.lock
```

## Quick start

To test a driving policy in a project of your own -- no ROS 2, no Autoware, one
command once CARLA is downloaded:

```bash
uv add autoware-carla-scenario
uv run scenario-setup     # downloads CARLA 1.0 into ~/.autoware_carla_scenario/bin
uv run scenario scenario=cut_in/left map=town10hd_opt \
  ego.spawn_lanelet_id=324 scenario.npc_lanelet_id=446 \
  ego.entity=carla_driver driver.policy=route_follower
```

The last command launches CARLA, serves the policy in its own process and runs the
scenario. [`docs/quickstart.md`](autoware_carla_scenario/docs/quickstart.md) walks
through it, your own policy included.

Without CARLA (no GPU, no download): `server=mini_carla` runs the scenario on
[mini-carla](https://pypi.org/project/mini-carla/), the rendering-free traffic
simulator released with typesafe_carla, on the map's OpenDRIVE. The
`uv add autoware-carla-scenario` above installs it with the framework
([`docs/mini_carla.md`](autoware_carla_scenario/docs/mini_carla.md)):

```bash
uv run scenario scenario=cut_in/left map=nishishinjuku server=mini_carla
```

### Working on this repository

Python 3.10 to 3.14. Every dependency installs from a wheel or from git — no apt
packages, no C++ toolchain, no container. `git` has to be on `PATH`: pre-commit
fetches its hooks with it, the map-cache tests and the git map sources run it,
and on Python 3.10 to 3.12 uv also clones
[t4-devkit](https://github.com/tier4/t4-devkit), the dev dependency the T4
dataset tests read their datasets back with (it supports only Python 3.10 to
3.12, so 3.13 and 3.14 skip it). The workspace's `stl_driver` member is built
by maturin from Rust, so the sync also needs a Rust toolchain (stable `cargo`,
via [rustup](https://rustup.rs)); installing `autoware-carla-scenario` from
PyPI does not.

```bash
uv sync --dev
```

The CARLA client is [typesafe_carla](https://github.com/hakuturu583/typesafe_carla)
(CARLA 1.0 by default, also its nightly and 0.10; Linux x86_64 and aarch64), imported as
`import typesafe_carla.carla as carla`. Its PyPI wheel carries the CPython
package prebuilt, so the sync above is the whole install; see
[installation](autoware_carla_scenario/docs/installation.md) for the cases that
build it instead. The official `carla` wheels, and CARLA 0.9.16 (UE4), are no
longer used.

Run a scenario against the bundled nishishinjuku map. Its OpenDRIVE file,
`data/nishishinjuku_carla.xodr`, is committed next to the Lanelet2 one; it was
generated with the `convert` CLI of
[autoware_lanelet2_to_opendrive](https://github.com/autowarefoundation/autoware_lanelet2_to_opendrive)
v2.63.10 (`map=nishishinjuku target=carla`), which this repository does not
install:

```bash
uv run scenario scenario=intersection_passing/straight map=nishishinjuku
```

Before it runs, every scenario is type-checked with [ty](https://github.com/astral-sh/ty)
against the framework's annotations and typesafe_carla's CARLA API, and one that does
not type-check is refused before CARLA starts. `uv run scenario-check` makes the same check without
running anything; see
[`docs/typecheck.md`](autoware_carla_scenario/docs/typecheck.md).

See [`autoware_carla_scenario/README.md`](autoware_carla_scenario/README.md) and
the documentation under [`autoware_carla_scenario/docs/`](autoware_carla_scenario/docs/)
for the full guide.

## Development

```bash
uv run pytest -n auto -o addopts= -m "not slow"   # what CI's fast job runs
uv run pre-commit run --all-files                 # what CI's lint job runs
```

## Releases

Releases are cut by `.github/workflows/release.yml` when a pull request is
merged into `master` with exactly one version bump label (`bump patch`,
`bump minor` or `bump major`). The workflow bumps `version` in
`autoware_carla_scenario/pyproject.toml`, re-locks, tags `v<version>`, creates
the GitHub Release with the documentation attached, and deploys the docs to
GitHub Pages. It then builds the wheel and sdist, installs the wheel on every
supported Python (3.10 to 3.14), and publishes both to
[PyPI](https://pypi.org/project/autoware-carla-scenario/) as
`autoware-carla-scenario`. A merge without a label releases nothing.

GitHub Pages keeps the docs of `dev` and the newest 20 releases only
(`.github/scripts/publish-docs.sh`); a site over 1 GB fails to deploy. Every
release keeps its full documentation as the `.zip` and `.pdf` assets of its
GitHub Release. An older release outside the newest 20 is therefore not
deployed to Pages at all: a docs workflow run dispatched for it fails up front
with an error pointing at those assets, and a release run finishing it skips
the Pages deploy with a warning.

PyPI uploads use Trusted Publishing, so no API token is stored. Before the
first release, add a (pending) trusted publisher on PyPI with owner
`autowarefoundation`, repository `autoware_carla_scenario`, workflow
`release.yml` and environment `pypi`, and create the `pypi` environment in
this repository's settings.

If a labelled merge bumped the version but a later step failed, run the
workflow by hand (Actions → Release → Run workflow) with that version, e.g.
`2.63.0`. A manual run does not bump: it builds from the version's tag, or else
from its `chore: bump version to X` commit on `master`, so merges that landed
since do not leak in, and it reuses any tag, Release or asset the failed run
already created and uploads to PyPI only the files that are not there yet. Do
not re-run the failed push run: it would bump a second time from the old merge
commit.

The version line continues from `autoware_lanelet2_to_opendrive`, where this
package started: it was split out at 2.62.0, so the first release here is
2.62.1. The workflow pushes with the `GH_PAT` repository secret when there is
one, and with `GITHUB_TOKEN` otherwise.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
