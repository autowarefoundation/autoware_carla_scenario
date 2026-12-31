# Installation

This guide will help you install the `autoware-carla-scenario` package.

## System Requirements

### Operating System

- **Linux x86_64 or aarch64** (Ubuntu 22.04 is the reference; CI runs on
  `ubuntu-24.04` and `ubuntu-24.04-arm`). Every runtime dependency resolves
  to a wheel on both, the CARLA client's CPython package included (see
  [CARLA client](#carla-client)), so nothing is compiled on install.
- On aarch64 the framework, its CARLA client and the static check all run,
  but CARLA itself does not: its server is built for x86_64 only. Run the
  server on an x86_64 host and point the runner at it with
  `server.host=<address>` (the server already listening there is used; the
  runner launches CARLA only for a local host, see
  [CARLA Simulator](#carla-simulator)); `scenario-setup` refuses to download
  CARLA's own packages there.

### Python Version

- **Python 3.10 – 3.14** — `pyproject.toml` declares
  `requires-python = ">=3.10,<3.15"`: the interpreters CI tests. No
  dependency caps it any more; it is raised together with CI's interpreter
  matrix. Check your version with `python --version`.
- **`scenario-setup` needs Python 3.10.12, 3.11.4 or 3.12+** — it unpacks
  CARLA with `tarfile`'s extraction filters, which earlier patch releases
  lack (Ubuntu 22.04 released with 3.10.4; its updates bring 3.10.12, so an
  updated 22.04 is fine); there it stops with a message rather than unpacking
  without them. Upgrade Python, or install CARLA another way and set
  `CARLA_EXECUTABLE`. The filters only keep a crafted archive from writing
  outside the install from 3.10.18, 3.11.13, 3.12.11 and 3.13.4 on (3.14 is
  fine): earlier releases have known bypasses (CVE-2024-12718,
  CVE-2025-4138, CVE-2025-4330, CVE-2025-4517). There `scenario-setup` still
  installs, so that Pythons still shipped (Ubuntu 24.04's 3.12.3) are not
  locked out, but logs a warning: pass it only a `--url` you trust (CARLA's
  own packages are), or upgrade Python.
- **Hydra on Python 3.14** — Hydra 1.3 gives `--shell-completion` a help
  object that Python 3.14's argparse refuses ("badly formed help string"),
  so a `@hydra.main` command would fail before it parses anything (#692).
  `autoware_carla_scenario.hydra_compat` works around it: the `scenario`
  entry point and the lanelet sweeper import it, and it has Hydra build its
  parser with an `ArgumentParser` subclass that skips argparse's check for
  help that is not a string (argparse itself is left as it is, and
  `--hydra-help` still shows the completion instructions). On Python 3.10
  to 3.13 importing it changes nothing. A `@hydra.main` app of your own that runs on 3.14
  imports it before calling the decorated function:
  `import autoware_carla_scenario.hydra_compat  # noqa: F401`.

### CARLA Simulator

The framework targets **CARLA 1.0** (Unreal Engine 5.8). `uv run
scenario-setup` downloads the 1.0 release
(`https://downloads.carlasim.com/Linux/CARLA_1.0.tar.gz`, about 14 GB) into
`~/.autoware_carla_scenario/bin/carla`, and the runner launches it from there
(see the [Quick Start](quickstart.md)); `scenario-setup --nightly` installs
CARLA's nightly build (the `ue58-dev` branch) instead. A CARLA installed any
other way is used through `CARLA_EXECUTABLE`.

`--nightly` alone takes the latest nightly (`Linux/Dev/CARLA_UE5_Latest.tar.gz`),
which moves with every build. CARLA's CI also keeps each nightly it built under
its own name, `Linux/Dev/<YYYYMMDD>_<commit>.tar.gz` (the committer date and
the abbreviated hash of the `ue58-dev` commit), and `--nightly BUILD` picks one:

```bash
uv run scenario-setup --nightly 20261124           # the last nightly built that day
uv run scenario-setup --nightly 23d487e3           # the nightly built from that commit
uv run scenario-setup --nightly 20261124_23d487e3  # a nightly by its own name
```

A date (`YYYYMMDD` or `YYYY-MM-DD`) or a commit is looked up in `ue58-dev`'s
history through the GitHub API (anonymous requests are rate-limited; set
`GITHUB_TOKEN` to lift the limit), and the nightlies it could name are asked
for on the download server, which lists none. CI builds only some commits and
old nightlies may be deleted, so a date or commit with no nightly is reported
as such; a nightly's own name needs no lookup.

`--auto` picks the package from the client instead: it reads the CARLA ref and
commit typesafe-carla's selected client was built from (`BUILD_INFO.json`
beside its LibCarla; the client `TYPESAFE_CARLA_CARLA_REF` selects, `1.0` by
default) and installs the server that speaks its RPC:

```bash
uv run scenario-setup --auto                                   # the 1.0 client: the 1.0 release
TYPESAFE_CARLA_CARLA_REF=ue58-dev uv run scenario-setup --auto # the nightly of the client's commit
```

For the `ue58-dev` client it takes the nightly built from the client's commit,
or, when CARLA's CI did not build that commit (or has deleted it), the nightly
of `ue58-dev` whose commit is closest in time to it, within 14 days; it says
which. It looks commits up like `--nightly` (set `GITHUB_TOKEN`). The
`ue5-dev` client (CARLA 0.10) has no package to download and is refused; use
`--url` for it. A client of any CARLA release (`1.0`, or a later one a
newer typesafe-carla adds) gets that release's package,
`Linux/CARLA_<version>.tar.gz`, so moving the framework to a newer
typesafe-carla and running `scenario-setup --auto` again is all an upgrade
takes: an install that no longer matches is replaced. Both package layouts are
accepted: CARLA 1.0's, with `CarlaUnreal.sh` at the package's top, and
0.10's, with it in `Linux/`. An install made before CARLA 1.0 became the
default (the old nightly) is replaced by the next `scenario-setup`, since it
was downloaded from another URL.

The client must be built from the same CARLA branch as the server: their RPC
messages differ. typesafe_carla carries one client per branch, chosen by
`TYPESAFE_CARLA_CARLA_REF` when it is first imported, and the framework makes
CARLA 1.0's the default (`autoware_carla_scenario.carla_release`). Another
server wants it set in the environment that runs the scenarios (a `.env` file
is read too late, after the client is loaded), and SLURM jobs inherit it:

| Server | `TYPESAFE_CARLA_CARLA_REF` |
| --- | --- |
| CARLA 1.0 (`scenario-setup`) | unset (or empty), or `1.0` |
| CARLA's nightly (`scenario-setup --nightly`), a `ue58-dev` build | `ue58-dev` |
| CARLA 0.10.0, a `ue5-dev` build | `ue5-dev` |

Once a server is reached (launched or reused), the runner compares its
version with the client's and stops with a message naming the value to set
when they are of different branches, rather than failing later on the run's
first world settings. CARLA 0.9.x (UE4) is not supported. Ctrl-C during the download or the
unpack prints `scenario-setup: interrupted` and exits 130, leaving no partial
install behind.

The runner launches CARLA only for a **local** `server.host`: `localhost`
(or a `*.localhost` name), a loopback address (`127.0.0.0/8`, `::1`), this
machine's own host name, or any name or address that resolves to one of this
machine's interface addresses (its LAN address, `0.0.0.0`). For any other
host it uses the server already listening at `server.host:server.port`, and
when none answers there it stops at once with `No CARLA server reachable at
<host>:<port>; the runner only launches CARLA for a local host` rather than
launching one here, which could never answer at the remote address. Nor does
a run restart a remote server that goes away: a run it drops fails, as on any
server the runner did not launch itself. Start the remote server first, and
check `server.host` and `server.port` when the message appears.

### CARLA client

The Python client is
[typesafe_carla](https://github.com/hakuturu583/typesafe_carla), a plain
dependency of the package (`typesafe-carla==1.7.1`, from PyPI, Linux
x86_64 and aarch64), imported as `import typesafe_carla.carla as carla`. It
is a fully annotated Python package (`py.typed`) over a native library (a C
ABI over LibCarla) that the wheel carries, one wheel for every Python 3.10+:
`uv sync` (or `pip install`) is the whole installation, nothing is compiled
and no C compiler is needed. The static check reads its annotations
([Static Check](typecheck.md)). The official `carla` wheels are not used, and
no extra has to be requested.

### Package Manager

- **uv** (version 0.9.7+) — modern Python package manager, used as both
  the build backend and the workflow runner.

## Installing uv

If you don't have `uv` installed yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

For more options, see the [official uv documentation](https://docs.astral.sh/uv/).

## Installing the Package

The framework does not depend on
[`autoware_lanelet2_to_opendrive`](https://github.com/hakuturu583/autoware_lanelet2_to_opendrive),
the converter that typically produces its OpenDRIVE maps: a Lanelet2 map and an
OpenDRIVE map are loaded as two independent coordinate systems. Install the
converter separately when you need to generate a map.

### For Developers (Editable Installation)

1. Clone the repository:

    ```bash
    git clone https://github.com/autowarefoundation/autoware_carla_scenario.git
    cd autoware_carla_scenario
    ```

2. Sync dependencies from the lock file:

    ```bash
    uv sync
    ```

    The CARLA client arrives with its native library (see
    [CARLA client](#carla-client)). The workspace's `stl_driver` member is
    built by maturin from Rust, so in a checkout `uv sync` compiles it and
    needs a Rust toolchain (stable `cargo`, via [rustup](https://rustup.rs));
    installing the package from PyPI does not.

!!! note
    The Lanelet2 binding comes from
    [`simple-lanelet2`](https://github.com/hakuturu583/simple_lanelet2)
    as a prebuilt wheel, so `uv sync` needs no apt packages and no C++
    toolchain on any host, and the CARLA client's wheel carries its native
    library, so no `cc` either. Only `stl_driver` compiles native code, from
    Rust (above).

### From a Wheel

Installing the framework wheel also installs the [T4Scene SDK](https://pypi.org/project/t4scene/)
from PyPI (`>=1.1.0,<2`).
The optional [CARLA decision RPC](driver_interface.md#driving-with-t4scene-outputs)
also requires a matching driver interface at both endpoints.

A wheel installed outside a checkout (`pip install`, `uv pip install`) does
not carry the built-in Nishishinjuku map's files. Its `map` config falls back
to `data/nishishinjuku.osm` and `data/nishishinjuku_carla.xodr`, resolved
against the current directory, so they are found only from the repository
root. Anywhere else, point at the files with `NISHISHINJUKU_LANELET2_PATH` and
`NISHISHINJUKU_XODR_PATH` (see [Environment Configuration](#environment-configuration)),
or pass `map.lanelet2_path=` and `map.xodr_path=` on the command line.

The editor's new scenarios name the same relative files, never the variables'
values: a scenario document is exported into packages that run on other
machines. A run on the built-in map still reads the variables, because the
`map` group, composed after the scenario, wins over the paths a document names.

## Environment Configuration

Configure your environment by exporting the variables consumed by the
package, or by loading a `.env` file (the package depends on
`python-dotenv`): the first `.env` found from the working directory up
is loaded, wherever the package is installed, and an exported variable wins
over the file. These commands load it: `scenario` (the runner) and
`scenario-setup`, before they parse their options, so `--help` shows the
defaults it sets. Python code loads it when it imports
`autoware_carla_scenario.server`. In a
checkout of this repository that is a `.env` at its root (copy
`autoware_carla_scenario/.env.example` there), found from anywhere inside it.
Since the file can set `CARLA_EXECUTABLE`, the program the runner launches,
run the framework only from a directory whose `.env` (and its parents') you
trust. The file is read as UTF-8; one that is not, that cannot be
read, or that sets a variable the environment cannot hold (a NUL byte, a name
with `=`) is skipped -- none of its variables set -- with a one-line warning on
stderr naming it, and the command carries on without it. The most common variables:

| Variable | Required | Description |
|----------|----------|-------------|
| `CARLA_EXECUTABLE` | optional | Path to `CarlaUnreal.sh`, for a CARLA that `scenario-setup` did not install. Unset, the installed one is launched; pytest's CARLA tests skip when there is neither and no server answers at their host. |
| `AUTOWARE_CARLA_SCENARIO_HOME` | optional | Moves `~/.autoware_carla_scenario`, where `scenario-setup` installs CARLA (`bin/carla`). |
| `NISHISHINJUKU_MAP_PATH` | when overwriting the built-in `.xodr` | Path inside the CARLA install where the original `.xodr` lives. |
| `NISHISHINJUKU_XODR_PATH` | outside a checkout | Override the default OpenDRIVE file resolved in `conf/map/nishishinjuku.yaml`. |
| `NISHISHINJUKU_LANELET2_PATH` | outside a checkout | Override the default Lanelet2 `.osm` path (`data/nishishinjuku.osm`, relative to the current directory). |

See the [Usage Guide](usage.md) and [Architecture](architecture.md) for
the full list.

## Verifying Installation

```bash
python -c "import autoware_carla_scenario; print('Installation successful!')"
```

This works without CARLA — running an actual scenario additionally
requires a CARLA server: a live one, or one to launch (`scenario-setup`, or
`CARLA_EXECUTABLE`).

## Dependencies

The package's runtime dependencies (declared in `pyproject.toml`):

- `typesafe-carla==1.7.1` (Linux x86_64 and aarch64) — the CARLA client, a
  typed Python package over its native library. Pinned to one release, the
  version of `mini-carla`, below
- `mini-carla==1.7.1` (Linux x86_64 and aarch64) — the rendering-free
  simulator `server.backend=mini_carla` starts ([mini_carla.md](mini_carla.md)),
  released with typesafe-carla under the same version. A dependency rather
  than an extra, so an installation that requests no extras (rosdep's
  `python3-autoware-carla-scenario-pip` key) has it; the `mini-carla` extra
  is kept, and adds nothing
- `lxml>=5.0` — parses OpenDRIVE for `maps/road_network.py`, the road
  network `MapManager` / `to_opendrive` read; each road's reference line and
  elevation are sampled from its XML with numpy (`maps/opendrive_reader.py`,
  #3876)
- `pillow>=10.0` — JPEG (and PNG) encoding of the camera frames sent to a
  driver policy and to HILS devices, and decoding a T4 dataset's images into
  a T4Scene. It replaced `opencv-python-headless`, whose newest wheels need
  numpy 2: a plain install under ROS 2 Jazzy then put a numpy 2 in
  `~/.local` over the system numpy 1.x that ROS 2's compiled modules
  (`cv_bridge`, ...) are built against. Pillow needs no numpy, and Ubuntu
  24.04's `python3-pil` (10.2) already satisfies the floor
- `numpy>=1.21`
- `pytest>=9.0.1`
- `mypy>=1.19.0` — the static check's None check (`scenario-check`)
- `python-dotenv>=1.2.2`
- `simple-lanelet2>=1.5` — the Lanelet2 binding, plus the Autoware
  regulatory-element extensions, as a single wheel
- `tqdm>=4.67.1`
- `hydra-core>=1.3.2`, `omegaconf>=2.3.0`
- `jinja2>=3.1.0` — renders the scaffold's and an exported Scenario
  Package's templates
- `pyyaml>=6.0`, `pydantic>=2.0.0`
- `openodd-py>=0.49` — ASAM OpenODD: the ODD model, the sampler and
  coverage; this package is its CARLA backend
- `packaging>=23.0`, `tomli>=1.1.0` (Python < 3.11) — read a scenario
  package's `requires-python` for its wheelhouse
- `carla-driver-interface>=2.12.0,<3`, `grpcio>=1.60`,
  `protobuf>=6.31.1,<8` — the gRPC contract to an external driver policy
- [T4Scene SDK](https://pypi.org/project/t4scene/) — live observations,
  policy decisions, replay and Scene exports. The workspace pins v1.1.0.
- `orjson>=3.13.0` — serialises the trajectory log
- `sentry-sdk>=2.20,<4` (2.x and 3.x) — builds the [crash reports](crash_reports.md), written
  to files; nothing is sent unless `SCENARIO_CRASH_REPORT_DSN` is set
- `detect-secrets` — searches the outline of a crash report for tokens and keys
  before it is [sent](crash_reports.md#what-is-sent)
- `hilspy>=0.22,<0.23` (not on Pyodide) — the [HILS bridge](hils.md)'s
  channels (`scenario-hils`). A dependency rather than only an extra, as
  `mini-carla` is, so an installation that requests no extras (rosdep's
  `python3-autoware-carla-scenario-pip` key) has it; the `hils` extra is
  kept, and adds nothing

## Troubleshooting

### Import Errors

Ensure that:

1. You're using a supported Python (see [Python Version](#python-version)).
2. The package was installed in your active environment (`uv sync` from
   the repository root, or a fresh `uv venv` followed by `uv sync`).
3. If you see `ImportError: ... lanelet2 ...`, a `lanelet2` distribution
   from PyPI may be shadowing the one `simple-lanelet2` provides. Reset
   the environment with `rm -rf .venv && uv sync --dev`.

### CARLA Connection Issues

If you cannot connect to the CARLA simulator:

1. Ensure the CARLA server is running.
2. Check that your overrides match: `server.host`, `server.port`,
   `traffic_manager.port`.
3. Verify network connectivity to the CARLA server.

## Next Steps

Once installed, see the [Usage Guide](usage.md) to run scenarios.
