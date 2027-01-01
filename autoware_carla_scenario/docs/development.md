# Development Guide

This guide is for developers who want to contribute to the `autoware-carla-scenario` project.

## Development Environment Setup

### Prerequisites

- Python 3.10 to 3.14 (`>=3.10,<3.15`)
- uv (version 0.9.7+)
- Git
- A Rust toolchain (stable `cargo`, via [rustup](https://rustup.rs)): `uv sync`
  builds the workspace's `stl_driver` member from Rust (see
  [Installation](installation.md))
- CARLA Simulator 1.0 (0.10.0 and the nightly with `TYPESAFE_CARLA_CARLA_REF`)

### Setting Up Your Environment

1. **Fork and clone the repository**:
```bash
git clone https://github.com/YOUR_USERNAME/autoware_carla_scenario.git
cd autoware_carla_scenario
```

2. **Create a virtual environment and install dependencies**:
```bash
uv venv
source .venv/bin/activate
uv sync
```

3. **Install pre-commit hooks**:
```bash
pre-commit install
```

## Project Structure

```
autoware_carla_scenario/
├── src/
│   ├── autoware_carla_scenario/      # Main package
│   │   ├── actions/                  # Trigger-driven side effects (turn, lane change, traffic signal, speed, spawn, adversarial, ...)
│   │   ├── conditions/               # Pass/fail condition evaluators
│   │   │   └── composition/          # Composed conditions (lane position, area, speed, waypoint, ...)
│   │   ├── coordinate/               # Lanelet2 / OpenDRIVE / CARLA-world transforms, MapManager, snap
│   │   ├── entity/                   # VehicleEntity, EgoVehicle, EgoConfig, the externally driven egos, spawn helpers
│   │   ├── examples/                 # Built-in scenarios + Hydra config tree (conf/)
│   │   ├── kinematics/               # Vector3, frame-tagged velocity and acceleration
│   │   ├── sensor/                   # CameraSensorBase + CARLA RGB camera
│   │   ├── sweeper/                  # Lanelet-constraint sweeper logic
│   │   ├── tools/                    # detect-no-3d-model CLI
│   │   ├── run_results/              # How a session's run outputs are named and matched (difftest, sweeper)
│   │   ├── utils/                    # Stop-line / traffic-light helpers
│   │   ├── constants.py, entity_role.py
│   │   ├── pytest_fixtures.py        # CarlaScenarioFixture
│   │   ├── scenario_base.py          # BaseScenario (re-exports EgoConfig)
│   │   ├── scenario_queue.py         # ScenarioQueue (batch / retry / cooldown)
│   │   ├── scenario_runner.py        # Single-scenario execution
│   │   └── server.py                 # CarlaServerManager
│   └── hydra_plugins/
│       └── autoware_scenario_sweeper/ # Hydra-discoverable sweeper plugin shim
├── test/                              # Tests (use `-m "not integration"` to skip CARLA-dependent tests)
├── docs/                              # Documentation source (this site)
├── pyproject.toml                     # Project configuration
└── mkdocs.yml                         # Documentation config
```

## Running Tests

```bash
# Run unit tests only (skip the `integration` marker)
uv run pytest -v -m "not integration" autoware_carla_scenario/test/

# Run integration tests too (requires a running CARLA server, or one to launch: `scenario-setup` or CARLA_EXECUTABLE)
uv run pytest -v autoware_carla_scenario/test/
```

The workspace `pyproject.toml` defines these custom pytest markers:

- `integration` — tests that need a live CARLA server; they skip themselves
  without one.
- `slow` — tests that take many seconds each: they export a package and build
  a wheelhouse over the network, or run scenarios on mini-carla. CI runs them
  apart from the others (`-m slow`), only in the files with a `mark.slow`, so
  spell the marker that way.

`AUTOWARE_CARLA_SCENARIO_TEST_SHARD=K/N` runs the K-th of N shards of a
selection (the conftest hashes each test's node id into one), to split a run
across jobs.

Local verification is the same command CI runs — no container involved:

```bash
# Full pytest suite (matches CI's `test` job)
uv run pytest -n auto

# Pre-commit (matches CI's `lint-and-format` job)
uv run pre-commit run --all-files
```

## Code Style and Quality

This project follows these coding standards:

- **Type Hints**: All functions and methods must include type annotations
- **Docstrings**: Use Google-style docstrings
- **Code Formatting**: Enforced by Ruff formatter via pre-commit hooks
- **Linting**: Ruff linter with auto-fix enabled
- **Type checking**: `mypy --ignore-missing-imports` over both `src/` and `test/`

The full pre-commit configuration lives in
[`.pre-commit-config.yaml`](https://github.com/autowarefoundation/autoware_carla_scenario/blob/master/.pre-commit-config.yaml)
at the repository root and runs the following hooks:

- `trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-toml`,
  `check-added-large-files`, `check-merge-conflict`, `debug-statements`,
  `mixed-line-ending`
- `ruff` (with `--fix`) and `ruff-format` (`astral-sh/ruff-pre-commit`)
- `mypy` (local hook over `src/` and `test/`, run when a commit touches
  Python or the project configuration)

pre-commit runs no tests. Run `uv run pytest` yourself; CI runs it on every
pull request.

## Building Documentation Locally

```bash
# Serve documentation locally
uv run mkdocs serve --config-file autoware_carla_scenario/mkdocs.yml

# Build documentation
uv run mkdocs build --config-file autoware_carla_scenario/mkdocs.yml
```

Visit `http://127.0.0.1:8000` to view the documentation.

## Contributing

### Contribution Guidelines

1. **Create an issue** first to discuss your proposed changes
2. **Fork the repository** and create a feature branch
3. **Write tests** for your changes
4. **Ensure all tests pass** and code is properly formatted
5. **Submit a pull request** with a clear description

### Commit Message Convention

Follow conventional commit format:

- `feat:` - New features
- `fix:` - Bug fixes
- `docs:` - Documentation changes
- `test:` - Test additions or changes
- `refactor:` - Code refactoring
- `chore:` - Maintenance tasks
