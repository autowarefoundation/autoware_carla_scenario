# SPDX-License-Identifier: Apache-2.0
"""Command line entry points.

``serve`` runs the policy as an egodriver gRPC server for a runtime in another
process to connect to.  (autoware_carla_scenario can also load it into its own
process: ``driver.policy=stl_driver.policy:warmed_up_policy``.)  ``demo`` closes the
loop against carla_driver_interface's fake straight road so the whole thing can
be exercised without CARLA, and ``explain`` prints the specification, because a
specification nobody can read is not much better than no specification.
``profile`` sums up the step timings a run wrote (``STL_DRIVER_PROFILE``,
:mod:`stl_driver.profile`).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from typing import Any

from stl_driver import __version__

__all__ = ["main"]


def _positive_int(text: str) -> int:
    """An argparse type for a count that must be at least one."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return value


def _port(text: str) -> int:
    """An argparse type for a TCP port to listen on, 1 to 65535."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a port number, got {text!r}") from None
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError(f"must be a port between 1 and 65535, got {value}")
    return value


def _positive_float(text: str) -> float:
    """An argparse type for a finite quantity greater than zero."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text!r}") from None
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite number above zero, got {text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stl-driver",
        description="An ego policy whose driving behaviour is written in Signal Temporal Logic.",
    )
    parser.add_argument("--version", action="version", version=f"stl-driver {__version__}")
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error"],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="run the policy as an egodriver gRPC server")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=_port, default=50051, help="1 to 65535")
    serve.add_argument(
        "--max-workers",
        type=_positive_int,
        default=8,
        help="gRPC worker threads, at least 1",
    )
    serve.add_argument(
        "--cruise-speed",
        type=_positive_float,
        default=None,
        help="speed to aim for when nothing else binds, m/s (above zero)",
    )
    serve.add_argument(
        "--settings",
        default=None,
        help=(
            "a JSON file of the policy's keyword arguments, as autoware_carla_scenario's "
            'driver.policy_settings: {"config": {"limits": {"max_accel_mps2": 1.0}}}'
        ),
    )
    serve.add_argument(
        "--map-dir",
        default=None,
        help=(
            "this machine's copy of the runtime's driver.map_dir: with it, a lateral "
            "offset the runtime asks for stays on the road"
        ),
    )
    serve.set_defaults(handler=_serve)

    demo = subparsers.add_parser(
        "demo", help="close the loop against a fake straight road, without CARLA"
    )
    demo.add_argument("--steps", type=_positive_int, default=120, help="rollout length, at least 1")
    demo.add_argument(
        "--cruise-speed",
        type=_positive_float,
        default=None,
        help="speed to aim for when nothing else binds, m/s (above zero)",
    )
    demo.add_argument("--metrics-json", default=None, help="write rollout metrics here")
    demo.set_defaults(handler=_demo)

    explain = subparsers.add_parser("explain", help="print the STL specification")
    explain.set_defaults(handler=_explain)

    profile = subparsers.add_parser(
        "profile",
        help="sum up the step timings STL_DRIVER_PROFILE wrote",
        description=(
            "Each phase of a policy step over all the steps the files hold: how many "
            "steps had it, its total, mean, median, 95th percentile and largest time, "
            "and its share of the steps' total (stl_driver.profile)."
        ),
    )
    profile.add_argument("files", nargs="+", help="JSON-lines files STL_DRIVER_PROFILE named")
    profile.add_argument(
        "--json", action="store_true", help="print the summary as JSON instead of a table"
    )
    profile.set_defaults(handler=_profile)

    return parser


def _settings(path: str | None) -> dict[str, Any]:
    """The keyword arguments the JSON file at *path* holds; none for ``None``."""
    if path is None:
        return {}
    with open(path, encoding="utf-8") as stream:
        settings = json.load(stream)
    if not isinstance(settings, dict):
        raise SystemExit(
            f"--settings {path} must hold a JSON object, got {type(settings).__name__}"
        )
    return settings


def _serve(args: argparse.Namespace) -> int:
    from carla_driver_interface.server import run_server

    from stl_driver.policy import EgoPolicy

    settings = _settings(args.settings)
    if args.cruise_speed is not None:
        settings["cruise_speed_mps"] = args.cruise_speed
    policy = EgoPolicy(**settings)
    if args.map_dir is not None:
        policy.map_dir = args.map_dir
    logging.info("checking the policy steps before serving")
    policy.warm_up()
    logging.info(
        "serving %s on %s:%d with %d rules",
        policy.name,
        args.host,
        args.port,
        len(policy.rules),
    )
    run_server(policy, port=args.port, host=args.host, max_workers=args.max_workers)
    return 0


def _demo(args: argparse.Namespace) -> int:
    """Run a closed-loop rollout against carla_driver_interface's fake road.

    Both halves in one process: the driver server and the loop that drives
    it. That is not how a real deployment looks, but it makes the whole loop
    reproducible in one command with no simulator.
    """
    import json

    import numpy as np
    from carla_driver_interface import polyline
    from carla_driver_interface.server import serving
    from carla_driver_interface.testing import FakeLoop

    from stl_driver.policy import EgoPolicy

    policy = EgoPolicy(cruise_speed_mps=args.cruise_speed)
    policy.warm_up()

    with serving(policy, port=0, host="127.0.0.1") as port:
        with FakeLoop(f"127.0.0.1:{port}") as loop:
            result = loop.run(args.steps)

    positions = result.ego.positions
    speeds = result.speeds_mps
    metrics = {
        "distance_travelled_m": float(polyline.arc_lengths(positions)[-1]),
        "speed_mps": float(np.mean(speeds)) if speeds else 0.0,
        "max_lateral_offset_m": float(np.abs(result.lateral_offsets_m).max()),
    }
    success = not result.terminated_by_policy
    logging.info("rollout finished after %d steps: success=%s", result.steps, success)
    for key in sorted(metrics):
        logging.info("  %s = %.3f", key, metrics[key])

    if args.metrics_json:
        with open(args.metrics_json, "w") as handle:
            json.dump({"steps": result.steps, "metrics": metrics}, handle, indent=2)

    return 0 if success else 1


def _explain(args: argparse.Namespace) -> int:
    """Print the specification: what this policy is promising to do."""
    from stl_driver.config import STLDriverConfig
    from stl_driver.rules import build_passing_rules, build_rules, build_signalling_rules
    from stl_driver.stl import Rule

    config = STLDriverConfig()
    rules = build_rules(config)
    signalling_rules = build_signalling_rules(config)
    passing_rules = build_passing_rules(config)

    def show(header: str, ruleset: Sequence[Rule], *, weights: bool = False) -> None:
        print(header + "\n")
        for rule in ruleset:
            if weights:
                kind = "hard" if rule.hard else "soft"
                if rule.unbounded_penalty and not rule.hard:
                    kind += ", unbounded penalty"
                print(f"  {rule.name}  [{kind}, weight {rule.weight:g}, margin {rule.margin:g}]")
            else:
                print(f"  {rule.name}")
            print(f"      {rule.description}")
            print(f"      {rule.formula}")
            print()

    signalling, passing = config.signalling, config.passing
    show(
        f"stl-driver {__version__} -- {len(rules)} rules over a "
        f"{config.horizon.duration_s:.1f} s horizon at {config.horizon.step_s:.2f} s",
        rules,
        weights=True,
    )
    show(
        f"turn indicators -- {len(signalling_rules)} rules over the next "
        f"{signalling.lookahead_m:g} m of route at {signalling.sample_m:g} m",
        signalling_rules,
    )
    show(
        f"passing a stopped vehicle -- {len(passing_rules)} rules over the last "
        f"{passing.wait_s:g} s at {passing.sample_s:g} s",
        passing_rules,
    )
    return 0


def _profile(args: argparse.Namespace) -> int:
    """Print the summary of the steps the profile files hold."""
    from stl_driver.profile import format_summary, read_steps, summarise

    steps = read_steps(args.files)
    if not steps:
        print("no steps in " + ", ".join(args.files), file=sys.stderr)
        return 1
    summary = summarise(steps)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"{len(steps)} step(s)")
        print(format_summary(summary))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
