# Autoware CARLA Scenario

![Autoware CARLA Scenario](assets/logo/logo-light.svg#only-light){ width="480" }
![Autoware CARLA Scenario](assets/logo/logo-dark.svg#only-dark){ width="480" }

Welcome to the documentation for `autoware-carla-scenario`, a CARLA scenario testing framework for Autoware autonomous driving software.

## Overview

This package provides a framework for creating and running automated scenario tests in the [CARLA simulator](https://carla.org/), designed for validating Autoware's autonomous driving capabilities.

## Features

- Automated scenario execution in CARLA simulator (1.0 by default; its nightly and `0.10.0` too),
  through the statically typed [typesafe_carla](https://github.com/hakuturu583/typesafe_carla) client
- Configurable scenarios using Hydra `compose` + structured configs
- Glob-pattern batch execution of multiple scenarios in a single CARLA session
- Condition-based scenario evaluation: timing, collisions, traffic signals,
  speed / standstill, lane / area position, waypoint crossing, plus
  logical (`And` / `Or` / `Not`), latching (`Sticky`), and persistent combinators
- Action system for side effects: turns, lane changes, traffic-light state,
  speed and routing, spawning and despawning, adversarial NPCs and pedestrians
- Entity management for ego (`EgoVehicle`) and NPC vehicles with spawn
  retry and ground projection
- Coordinate transforms between Lanelet2, OpenDRIVE, and CARLA world
- Lanelet-based constraint sweeping via a Hydra `lanelet_constraint`
  sweeper plugin (also resolvable without CARLA with `scenario-expand`)
- A static web [Scenario Editor](scenario_editor.md) for authoring scenarios,
  with `scenario-document` to validate and export them as packages
- A trajectory log of every run (actors, lights, map, plan, conditions,
  verdict; JSON Schema published), which a Rerun recording is made from to
  see the run ([Seeing a run](usage.md#seeing-a-run)), beside CARLA's native
  recording
- `scenario-setup` downloads CARLA 1.0, which the runner then launches by
  itself
- pytest integration via `CarlaScenarioFixture` (auto-skip when no CARLA
  server answers and there is none to launch)

## Quick Links

- [Quick Start](quickstart.md) - Download CARLA and test a driving policy, in three commands
- [Tutorial: Driving with an AlpaSim-Compatible Model](tutorial_autoe2e.md) - Run AutoE2E as the ego
- [Tutorial: Running an ACS Policy in AlpaSim](tutorial_autoe2e_alpasim.md) - Run the same AutoE2E policy in AlpaSim
- [Installation Guide](installation.md) - Get started with installing the package
- [Usage Guide](usage.md) - Learn how to run scenarios
- [Architecture](architecture.md) - Software architecture and design decisions
- [API Reference](api.md) - Detailed API documentation
- [Development Guide](development.md) - Contributing and development setup

## Project Information

- **Repository**: [autowarefoundation/autoware_carla_scenario](https://github.com/autowarefoundation/autoware_carla_scenario)
- **Release Notes**: [View all releases on GitHub](https://github.com/autowarefoundation/autoware_carla_scenario/releases)
- **License**: Check the repository for license information
- **Python Version**: 3.10 - 3.14 (`>=3.10,<3.15`, the interpreters CI tests)

## Getting Help

If you encounter any issues or have questions:

1. Check the documentation sections above
2. Search existing [GitHub Issues](https://github.com/autowarefoundation/autoware_carla_scenario/issues)
3. Create a new issue if your problem hasn't been reported
