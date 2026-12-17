# Spike: running the framework in Pyodide (work in progress, #3570)

The recipe and harness scripts of the feasibility spike: the toolchain, the wheels it builds, and the scripts that import and run the framework in Pyodide under Node. Paths such as /home/user/pyodide-spike are the spike container's; recreate them from the steps below.

# Pyodide spike: acs in Pyodide under Node -- build and run recipe

Date: 2026-12-17. Host: Linux x86_64, 4 cores, 15 GB RAM, no swap.
Everything lives in `/home/user/pyodide-spike` (spike workspace, not a repo).
The harness scripts are also copied to
`/tmp/claude-0/s/218565285575/scratchpad/pyodide-spike-scripts/`.

## Versions

| Piece | Version | Source |
|---|---|---|
| Pyodide distribution | 314.0.8 (CPython 3.14.2, ABI `pyemscripten_2026_0`) | `github.com/pyodide/pyodide/releases/download/314.0.8/pyodide-314.0.8.tar.bz2` (338 MB, 423 files) |
| Pyodide cross-build env | 314.0.8 | `.../releases/download/314.0.8/xbuildenv-314.0.8.tar.bz2` |
| pyodide-build | 0.39.4 (pyodide CLI 0.5.0, auditwheel_emscripten 0.3.0) | PyPI |
| Emscripten (emsdk) | 5.0.3 | `pyodide xbuildenv install-emscripten` (GitHub + storage.googleapis.com) |
| Rust | 1.93.0 (Pyodide's `rust_toolchain`) for openodd_py; 1.95.0 (simple_lanelet2's `rust-toolchain.toml`) for simple_lanelet2 and orjson 3.13.0 (needs > 1.93); target `wasm32-unknown-emscripten` | rustup |
| maturin | 1.16.0 (pulled by `pyodide build` into its isolated build env) | PyPI |
| Node | 22.23.5 | preinstalled |
| `pyodide` npm package | 314.0.8 | npm |
| Host Python for pyodide-build | CPython 3.14.6 (uv) | uv |

Pyodide 314.x is the first line versioned after its CPython (3.14). The other
current line, 0.29.5, is CPython 3.13. 314.0.8 was picked: it is current
(2026-11-13) and 3.14 is inside acs's `>=3.10,<3.15`.

## Network notes

- `pyodide.github.io` is refused by the agent proxy, and `pyodide config` /
  `pyodide xbuildenv install` with no `--url` fetch their version index from
  there. Workaround: `--url` with the GitHub release asset (below).
- `releases.astral.sh` is refused (uv's self-update / python downloads; harmless here).
- `cdn.jsdelivr.net` not used: the distribution comes from GitHub releases and
  `loadPyodide({indexURL})` points at the local copy.
- Node's `fetch` ignores `HTTPS_PROXY` unless `NODE_USE_ENV_PROXY=1`, and needs
  `NODE_EXTRA_CA_CERTS=/root/.ccr/ca-bundle.crt`; only micropip installs from
  PyPI need this. The measured cold start is fully offline.

## 1. Toolchain

```bash
mkdir -p /home/user/pyodide-spike/dist && cd /home/user/pyodide-spike
# Pyodide distribution (local indexURL for Node)
curl -sL -o dist/pyodide-314.0.8.tar.bz2 \
  https://github.com/pyodide/pyodide/releases/download/314.0.8/pyodide-314.0.8.tar.bz2
tar -C dist -xjf dist/pyodide-314.0.8.tar.bz2          # -> dist/pyodide/
# pyodide-build
uv venv -p 3.14 .venv-build
uv pip install -p .venv-build "pyodide-build==0.39.4"
export PYODIDE_XBUILDENV_PATH=/home/user/pyodide-spike/xbuildenv
.venv-build/bin/pyodide xbuildenv install \
  --url https://github.com/pyodide/pyodide/releases/download/314.0.8/xbuildenv-314.0.8.tar.bz2
.venv-build/bin/pyodide xbuildenv install-emscripten   # emsdk 5.0.3
.venv-build/bin/pyodide config list                    # emscripten_version=5.0.3, rust_toolchain=1.93.0
# Rust
rustup toolchain install 1.93.0 --profile minimal -t wasm32-unknown-emscripten
rustup target add --toolchain 1.95.0 wasm32-unknown-emscripten
# Node side
npm init -y && npm install pyodide@314.0.8
```

Environment for every cross build:

```bash
export PYODIDE_XBUILDENV_PATH=/home/user/pyodide-spike/xbuildenv
source /home/user/pyodide-spike/xbuildenv/*/emsdk/emsdk_env.sh
```

## 2. simple-lanelet2 wheel (no source change needed)

```bash
cd /home/user/simple_lanelet2        # branch claude/pyodide-wheel
# rust-toolchain.toml selects 1.95.0
/home/user/pyodide-spike/.venv-build/bin/pyodide build -o /home/user/pyodide-spike/wheels
# -> simple_lanelet2-1.4.0-cp39-abi3-pyemscripten_2026_0_wasm32.whl (586 KB), ~50 s
```

(`just pyodide-wheel` on the branch does the same into `target/pyodide`.)

## 3. openodd-py wheel (needs branch claude/pyodide-wheel)

```bash
cd /home/user/openodd_py             # branch claude/pyodide-wheel
RUSTUP_TOOLCHAIN=1.93.0 /home/user/pyodide-spike/.venv-build/bin/pyodide build \
  -o /home/user/pyodide-spike/wheels
# -> openodd_py-0.48.0-cp310-abi3-pyemscripten_2026_0_wasm32.whl (1.7 MB), ~30 s
```

On `main` this fails: `fs2` has no Emscripten implementation (`cannot find
function allocate in module sys`). There is no rust-toolchain file, so
`RUSTUP_TOOLCHAIN` has to pick one that has the emscripten target.

## 4. Other wheels acs needs that Pyodide does not ship

```bash
cd /home/user/pyodide-spike
# orjson: acs wants >=3.13.0, Pyodide ships 3.11.8 -> cross-build the sdist
RUSTUP_TOOLCHAIN=1.95.0 .venv-build/bin/pyodide build \
  https://files.pythonhosted.org/packages/f2/72/380b97dc45bd162d23afe5194721ef678d9eac7cfaa549fe2873f7f0a518/orjson-3.13.0.tar.gz \
  -o extra/
# antlr4-python3-runtime 4.9.3 (hydra-core pins ==4.9.*; PyPI has only an sdist)
uv venv -p 3.14 .venv-tools && uv pip install -p .venv-tools pip
.venv-tools/bin/pip wheel --no-deps -w extra "antlr4-python3-runtime==4.9.3"
# acs itself (pure Python)
(cd /home/user/autoware_carla_scenario/autoware_carla_scenario && uv build --wheel -o /home/user/pyodide-spike/wheels)
# pure wheels from PyPI, downloaded for the offline start: hydra-core 1.3.8,
# omegaconf 2.3.1, python-dotenv 1.2.4, pyxodr 0.1.3, sentry-sdk 3.1.0,
# carla-driver-interface 2.8.0, z3-solver 5.3.3.0 (py3-none-pyemscripten_2026_0_wasm32) -> pypi/
# optional: precompile pure wheels to .pyc (saves ~1.5 s of import)
.venv-build/bin/pyodide py-compile pyc/
```

## 5. Running in Node

Harness: `scripts/run.mjs <script.py> [wheel ...]`. It loads Pyodide from
`dist/pyodide/`, mounts host directories with NODEFS (`MOUNTS=host:guest,...`),
loads Pyodide packages (`PKGS=`), installs local wheels with micropip
(`emfs:`), installs PyPI packages (`PIP=`), runs the script, and prints timing
and memory as JSON.

```bash
cd /home/user/pyodide-spike
# lanelet2: load nishishinjuku with MGRSProjector, routing query
node scripts/run.mjs scripts/ll2_routing.py wheels/simple_lanelet2-*.whl
# openodd's own test suite (JSPI is needed for its asyncio tests)
NODE_USE_ENV_PROXY=1 NODE_EXTRA_CA_CERTS=/root/.ccr/ca-bundle.crt \
MOUNTS=/home/user/openodd_py:/openodd PKGS="pytest pyyaml html5lib" PIP="hypothesis rdflib" \
  node --experimental-wasm-jspi scripts/run.mjs scripts/pytest_openodd.py wheels/openodd_py-*.whl
# simple_lanelet2 diff-harness cases, one fresh Pyodide per case
node scripts/sl2_cases.mjs wheels/simple_lanelet2-*.whl /home/user/pyodide-spike/sl2-cases-wasm
# acs: install, import with auto-stubs, run main()
cat scripts/acs_install.py scripts/acs_import.py scripts/acs_main.py > scripts/_acs_full.py
NODE_USE_ENV_PROXY=1 NODE_EXTRA_CA_CERTS=/root/.ccr/ca-bundle.crt \
MOUNTS=$PWD/wheels:/wheels,$PWD/extra:/extra,$PWD/stubs:/stubs,$PWD/scripts:/scripts,$PWD/out:/out \
PKGS=packaging node scripts/run.mjs scripts/_acs_full.py
# offline cold-start measurement (only the packages the import needs, .pyc wheels)
MINIMAL=1 PYC=1 node scripts/measure.mjs
```

`stubs/typesafe_carla/` is the stand-in CARLA client: `carla.Location`,
`Rotation`, `Transform`, `Vector3D`, `VehicleControl`... hold their fields;
any other `carla.X` is a class that raises when constructed; a stub class
also acts as an int (enum member).

## Gotchas

- `loadPackage` loads every shared library of a wheel eagerly. A package that
  is a dependency but never imported still costs: mypy (mypyc) 5.5 s and ~0.8 GB,
  scipy ~2 GB of transient JS heap when everything is loaded at once, opencv 1 s.
  Load only what the import needs.
- `node --stack-size` matters: deep recursion overflows the JS stack and kills
  the whole Pyodide instance (`pyodide_fatal_error`), instead of a
  `RecursionError`.
- `socket.create_connection` to a closed port *succeeds* under Node
  (Emscripten's emulated sockets); acs's port probe then waits 30 s.
- `time.sleep` blocks (busy-waits) the JS thread.
- `sys.maxsize` is 2**31-1: `len(range(n))` overflows past it.

## acs test suite under Pyodide (stubbed typesafe_carla, stubbed grpc)

```bash
ulimit -s unlimited
cat scripts/acs_install.py scripts/acs_import.py scripts/acs_pytest.py > scripts/_acs_pytest.py
NODE_USE_ENV_PROXY=1 NODE_EXTRA_CA_CERTS=/root/.ccr/ca-bundle.crt \
MOUNTS=$PWD/wheels:/wheels,$PWD/extra:/extra,$PWD/stubs:/stubs,$PWD/scripts:/scripts,$PWD/out:/out,$PWD/acs-copy:/repo \
PKGS="packaging pytest" PIP="pytest-mock hypothesis jsonschema" \
PYTEST_ARGS="--tb=line --continue-on-collection-errors -p no:faulthandler autoware_carla_scenario/test" \
  node --experimental-wasm-jspi --stack-size=30000 --max-old-space-size=8192 scripts/run.mjs scripts/_acs_pytest.py
```

`acs-copy/` is a copy of the acs checkout (without .venv, stl_driver, .git),
so tests cannot write into the real repository through NODEFS. One Pyodide
instance does not survive the whole suite: C-level recursion (ast.parse,
json.loads of deep input) overflows the JS stack and kills the instance
(test_batch_resume::...recursion_limit, test_document_parameters::...too_deep,
test_gate_unrecorded::test_random_runs_are_scanned_as_before[4]). Up to that
point (25% of the suite): 13160 passed, 460 failed, 28 errors, 95 skipped.
