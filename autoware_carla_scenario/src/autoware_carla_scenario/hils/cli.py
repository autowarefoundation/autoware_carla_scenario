"""``scenario-hils``: run the HILS bridge a configuration file describes.

::

    uvx --from 'autoware-carla-scenario[hils]' scenario-hils --example > hils.yaml
    uvx --from 'autoware-carla-scenario[hils]' scenario-hils hils.yaml
    uvx --from 'autoware-carla-scenario[hils]' --with 'carla-canvas[client]>=0.2' \\
        scenario-hils hils.yaml          # with `canvas:` in hils.yaml
    uvx --from 'autoware-carla-scenario[hils-setup]' scenario-hils --setup hils.yaml

``--setup`` prepares the PC for the configuration's virtual devices first
(vcan interfaces, v4l2loopback cameras: :mod:`.host_setup`), running hilspy's
ansible playbooks with the variables it derives; ``--setup-vars`` prints those
variables and runs nothing. Both take every bridge's configuration on the PC
(``scenario-hils a.yaml b.yaml --setup``) and set up their devices together:
the playbooks replace the PC's whole set, so a run for one bridge alone would
remove the others'.

It is meant to stay up on the HILS PC (a systemd service, say): it runs its
``startup`` steps, serves scenario runs one after another -- each one's
``scenario_start`` and ``scenario_end`` steps -- and, when interrupted
(Ctrl-C or SIGTERM), ends a running scenario and runs its ``shutdown`` steps.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import signal
import sys
import threading
from importlib import resources
from pathlib import Path
from types import FrameType
from typing import Dict, List, Optional, Tuple

from ..canvas import CanvasUnavailableError
from ..serve_cli import port as _port
from .config import PHASES, HilsConfig, HilsConfigError, load_config
from .signals import SIGNALS
from .wire import DEFAULT_PORT, parse_address

__all__ = ["example_config", "main"]

logger = logging.getLogger(__name__)


def example_config() -> str:
    """The commented example configuration ``--example`` prints."""
    return (
        resources.files("autoware_carla_scenario.hils")
        .joinpath("example.yaml")
        .read_text(encoding="utf-8")
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scenario-hils",
        description=(
            "Follow a scenario run's ego in CARLA and stream it to devices under "
            "test (CAN, GNSS, LiDAR, cameras) through hilspy."
        ),
    )
    parser.add_argument(
        "config",
        nargs="*",
        help=(
            "the bridge's YAML configuration; with --setup or --setup-vars, "
            "every bridge's on this PC"
        ),
    )
    parser.add_argument("--host", help="the CARLA host (overrides carla.host)")
    parser.add_argument(
        "--port", type=_port, help="the CARLA port, 1-65535 (overrides carla.port)"
    )
    parser.add_argument(
        "--role-name", help="the ego's role_name (overrides ego.role_name)"
    )
    parser.add_argument(
        "--listen",
        help=(
            "where runs reach the bridge, host:port or [host]:port for an IPv6 "
            "address (overrides runner.listen)"
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check the configuration, print what it runs, and exit",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help=(
            "set this PC up for the configurations' virtual devices (vcan, "
            "v4l2loopback) with hilspy's ansible playbooks, and exit; with "
            "--check, show what would change. The playbooks replace the PC's "
            "whole set: name every bridge's configuration on the PC at once"
        ),
    )
    parser.add_argument(
        "--setup-vars",
        action="store_true",
        help=(
            "print the playbooks --setup runs and their variables (JSON), for "
            "every configuration given, and exit"
        ),
    )
    parser.add_argument(
        "--example", action="store_true", help="print an example configuration"
    )
    parser.add_argument(
        "--signals", action="store_true", help="list the signals fields can use"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return parser


def _describe(config: HilsConfig) -> str:
    lines = [
        f"CARLA {config.host}:{config.port}, ego {config.role_name!r}, "
        f"{config.clock} clock"
        + (f", canvas {config.canvas}" if config.canvas else ""),
        (
            f"runs reach the bridge at {config.runner_listen}; "
            f"ECU commands as {config.command_mode}"
            if config.runner_listen
            else "no run link: the ego appearing starts a scenario"
        ),
    ]
    for device in config.devices:
        lines.append(f"  {device.name}: {device.url} ({device.codec})")
        if device.sensor is not None:
            lines.append(f"    {device.sensor.blueprint} on the ego")
        for message in device.messages:
            if device.is_ecus:
                period = "tick"
            elif message.period is None:
                period = "cycle time"
            else:
                period = f"{message.period} s"
            lines.append(
                f"    {message.name} every {period}: {', '.join(message.fields)}"
            )
        for input_spec in device.inputs:
            command = ", ".join(input_spec.command)
            lines.append(f"    <- {input_spec.name}: {command}")
    for phase in PHASES:
        steps = config.steps(phase)
        if steps:
            lines.append(f"  {phase}:")
            lines.extend(f"    {step.describe()}" for step in steps)
    return "\n".join(lines)


def _setup(
    configs: List[Tuple[str, HilsConfig]], *, check: bool, only_vars: bool
) -> int:
    from .host_setup import (  # noqa: PLC0415
        HostSetupConflictError,
        HostSetupError,
        host_setup_of,
        run_host_setup,
    )

    try:
        if only_vars:
            runs = host_setup_of(configs).playbooks()
            print(json.dumps(dict(runs), indent=2))
            return 0
        if len(configs) == 1:
            return run_host_setup(configs[0][1], check=check)
        return run_host_setup(host_setup_of(configs), check=check)
    except HostSetupConflictError as exc:
        # Two configurations at odds, as two cameras on one device in one
        # configuration are (load_config refuses those).
        print(f"scenario-hils: --setup: {exc}", file=sys.stderr)
        return 2
    except HostSetupError as exc:
        print(f"scenario-hils: --setup: {exc}", file=sys.stderr)
        return 1


def _names_file(exc: HilsConfigError, name: str) -> bool:
    """Whether *exc* starts with the path ``load_config`` made of *name*."""
    try:
        path = str(Path(name).expanduser())
    except RuntimeError:  # no such user: the message names no file
        return False
    return str(exc).startswith(path)


def main(argv: Optional[List[str]] = None) -> int:
    """The ``scenario-hils`` command; its exit status."""
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.example:
        sys.stdout.write(example_config())
        return 0
    if args.signals:
        width = max(map(len, SIGNALS))
        for name, meaning in SIGNALS.items():
            print(f"{name:<{width}}  {meaning}")
        return 0
    if not args.config:
        _parser().print_usage(sys.stderr)
        print("scenario-hils: a configuration file is needed", file=sys.stderr)
        return 2
    setup = args.setup or args.setup_vars
    if len(args.config) > 1 and not setup:
        print(
            f"scenario-hils: {len(args.config)} configurations given; a bridge "
            "runs one (start one scenario-hils per configuration). Several are "
            "for --setup and --setup-vars, which set this PC up for all of them",
            file=sys.stderr,
        )
        return 2
    configs: List[Tuple[str, HilsConfig]] = []
    for name in args.config:
        try:
            configs.append((name, load_config(name)))
        except HilsConfigError as exc:
            # Several files: name the one at fault, unless the message
            # starts with it, as load_config's own errors do.
            where = (
                f"{name}: "
                if len(args.config) > 1 and not _names_file(exc, name)
                else ""
            )
            print(f"scenario-hils: {where}{exc}", file=sys.stderr)
            return 2
    if len(configs) > 1:
        # One file named twice would set its cameras up against themselves.
        seen: Dict[Path, str] = {}
        for name, _ in configs:
            try:
                resolved = Path(name).expanduser().resolve()
            except (OSError, RuntimeError):
                continue
            if resolved in seen:
                print(
                    f"scenario-hils: {name}: the same file as {seen[resolved]}; "
                    "name each configuration once",
                    file=sys.stderr,
                )
                return 2
            seen[resolved] = name
    # An empty override names nothing, as "" does in the file (#2170): it
    # neither turns the run link off nor sets an empty host or role_name.
    for flag, value in (
        ("--host", args.host),
        ("--role-name", args.role_name),
        ("--listen", args.listen),
    ):
        if value is not None and not value.strip():
            print(
                f"scenario-hils: {flag}: {value!r} names nothing; leave it out "
                "to keep the file's setting",
                file=sys.stderr,
            )
            return 2
    if args.listen is not None:
        # Checked as runner.listen is when the file loads, so --check catches it.
        try:
            parse_address(args.listen)
        except ValueError as exc:
            print(
                f"scenario-hils: --listen: {exc}; write host:port, or [host]:port "
                f"for an IPv6 address (--listen '[::]:{DEFAULT_PORT}')",
                file=sys.stderr,
            )
            return 2
    overrides = {
        "host": args.host,
        "port": args.port,
        "role_name": args.role_name,
        "runner_listen": args.listen,
    }
    configs = [
        (
            name,
            dataclasses.replace(
                config, **{k: v for k, v in overrides.items() if v is not None}
            ),
        )
        for name, config in configs
    ]
    if setup:
        return _setup(configs, check=args.check, only_vars=args.setup_vars)
    ((_, config),) = configs
    if args.check:
        print(_describe(config))
        return 0

    from .bridge import (  # noqa: PLC0415
        HilsBridge,
        HilsListenError,
        HilsOpenError,
        HilsStepError,
        HilsUnavailableError,
    )

    try:
        bridge = HilsBridge(config)
    except (HilsUnavailableError, CanvasUnavailableError) as exc:
        print(f"scenario-hils: {exc}", file=sys.stderr)
        return 1

    def _stop(signum: int, frame: Optional[FrameType]) -> None:
        # Not bridge.stop() here: it sets an Event, whose lock the main
        # thread may hold, inside its wait(), when the signal arrives -- the
        # handler runs on that thread and would wait for itself (#2323).  A
        # thread of its own takes the lock once the main thread lets it go.
        logger.info("stopping (signal %d)", signum)
        threading.Thread(target=bridge.stop, name="hils-stop", daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    status = 0
    try:
        bridge.run()
    except KeyboardInterrupt:
        logger.info("interrupted")
    except (HilsListenError, HilsOpenError) as exc:
        # Before any startup step: close() sends the ECUs nothing (#2277,
        # #2557).
        print(f"scenario-hils: {exc}", file=sys.stderr)
        status = 1
    except HilsStepError as exc:
        logger.error("%s", exc)
        status = 1
    finally:
        bridge.close()
    return status


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
