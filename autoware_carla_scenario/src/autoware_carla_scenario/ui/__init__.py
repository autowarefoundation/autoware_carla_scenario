"""Scenario Result Viewer - Web UI for browsing scenario test results."""

from __future__ import annotations

import argparse
import os
import signal
import sys
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any, Optional, Union

from ..dotenv_file import run_dotenv_path
from ..serve_cli import add_bind_arguments, warn_if_exposed
from ..web_origin import is_wildcard

SHUTDOWN_TIMEOUT_SECONDS = 5
"""How long the viewer's server waits for open connections as it shuts down."""


#: The prefix of the variables the viewer takes from the run's ``.env``.
VIEWER_ENV_PREFIX = "VIEWER_"


def load_viewer_dotenv() -> list[str]:
    """Set the ``VIEWER_*`` variables of the run's ``.env`` that the
    environment does not; return their names.

    Only those (#2851): the viewer starts scenario and SLURM runs in its
    base path, which load that directory's own ``.env``, and anything else
    of the viewer's file it exported (``CARLA_EXECUTABLE``,
    ``NISHISHINJUKU_*``, ...) would override theirs.  An exported variable
    wins over the file, and ``PYTHON_DOTENV_DISABLED`` turns it off, as for
    ``load_dotenv()``.
    """
    disabled = os.environ.get("PYTHON_DOTENV_DISABLED", "").casefold()
    if disabled in {"1", "true", "t", "yes", "y"}:
        return []
    path = run_dotenv_path()
    if not path:
        return []
    from dotenv import dotenv_values  # noqa: PLC0415

    loaded: list[str] = []
    for key, value in dotenv_values(path).items():
        if (
            key.startswith(VIEWER_ENV_PREFIX)
            and value is not None
            and key not in os.environ
        ):
            os.environ[key] = value
            loaded.append(key)
    return loaded


def _fetch_web_viewer(argv: list[str]) -> None:
    """``viewer --fetch-rerun-web-viewer [--from TGZ] [--version V]``: keep a
    copy of Rerun's web viewer for the viewer to serve itself (offline)."""
    from .recordings import RecordingError, fetch_web_viewer  # noqa: PLC0415

    parser = argparse.ArgumentParser(
        prog="viewer --fetch-rerun-web-viewer",
        description="Keep a copy of Rerun's web viewer (@rerun-io/web-viewer) "
        "in the cache directory, which the viewer then serves itself instead "
        "of loading it from the CDN.",
    )
    parser.add_argument(
        "--from",
        dest="tarball",
        type=Path,
        default=None,
        help="the package's tarball (web-viewer-<version>.tgz) instead of the "
        "npm registry, for a machine without the network",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="the version (default: the one the installed converter writes)",
    )
    args = parser.parse_args(argv)
    try:
        # ~ too: bash leaves --from=~/x as it is (#3300).
        tarball = None if args.tarball is None else args.tarball.expanduser()
        target = fetch_web_viewer(args.version, tarball)
    except (RecordingError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    print(f"Rerun web viewer kept in {target}")  # noqa: T201


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="viewer",
        description="Scenario Result Viewer: a web UI for browsing scenario "
        "results and starting runs (FastAPI + Uvicorn).",
        epilog="Each option defaults to its environment variable. "
        "VIEWER_CACHE_DIR, VIEWER_RERUN_WEB_VIEWER, VIEWER_RERUN_MAP_DIR and "
        "VIEWER_SCENARIO_COMMAND are read from the environment only "
        "(docs/usage.md).",
    )
    add_bind_arguments(
        parser, host_env="VIEWER_HOST", port_env="VIEWER_PORT", default_port=9000
    )
    parser.add_argument(
        "--base-path",
        type=Path,
        default=os.environ.get("VIEWER_BASE_PATH") or None,
        help="directory scanned for outputs/ and multirun/ results "
        "(env VIEWER_BASE_PATH; default the working directory)",
    )
    parser.add_argument(
        "--fetch-rerun-web-viewer",
        dest="fetch_args",
        nargs=argparse.REMAINDER,
        default=None,
        metavar="[--from TGZ] [--version V]",
        help="keep a copy of Rerun's web viewer for offline use, then exit "
        "instead of serving; it takes the arguments after it "
        "(viewer --fetch-rerun-web-viewer --help)",
    )
    return parser


#: A signal's handler, as ``signal.getsignal()`` gives it (``None``: one not
#: set from Python) and ``signal.signal()`` takes it (but ``None``).
_Handler = Union[Callable[[int, Optional[FrameType]], Any], int, None]


def _hang_up_as_terminate() -> _Handler:
    """Take a hang-up (the terminal closed, an ssh session dropped) as a
    SIGTERM, which uvicorn shuts the app down on, and the app's shutdown
    stops the run (#3227); returns the handler it replaces.

    uvicorn handles SIGINT and SIGTERM only: a SIGHUP killed the viewer at
    once, its shutdown and its ``finally`` skipped, and the run's job --
    in a session of its own, which the hang-up does not reach -- ran on,
    holding CARLA and its port, out of reach of a viewer started again.
    A hang-up already ignored (``nohup``) stays ignored.
    """
    hangup = getattr(signal, "SIGHUP", None)
    if hangup is None:  # not on Windows
        return None
    previous = signal.getsignal(hangup)
    if previous is signal.SIG_IGN:
        return previous
    signal.signal(hangup, lambda _sig, _frame: signal.raise_signal(signal.SIGTERM))
    return previous


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``uv run viewer`` (``viewer --help`` for its options)."""
    # Before the parser, whose defaults read VIEWER_HOST, VIEWER_PORT and
    # VIEWER_BASE_PATH (#2851).
    load_viewer_dotenv()
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.fetch_args is not None:
        _fetch_web_viewer(args.fetch_args)
        return

    # Parsed before uvicorn and the app are imported, so --help and a
    # mistyped option exit without serving.
    import uvicorn  # noqa: PLC0415

    from ..registry import load_scenario_plugins  # noqa: PLC0415
    from . import runner  # noqa: PLC0415
    from .app import app  # noqa: PLC0415, F811

    # External scenario packages (the ``autoware_carla_scenario.scenarios``
    # entry point) register their scenarios and conf dirs, which the scenario
    # list, its globs and the sweep resolution read, as the ``scenario`` CLI
    # loads them; once per process (the scanner and the resolver ask again).
    load_scenario_plugins()

    from . import app as app_module  # noqa: PLC0415

    if args.base_path is not None:
        # ~ too: neither bash (--base-path=~/x) nor .env expands it (#3300).
        app_module.BASE_PATH = Path(args.base_path).expanduser().resolve()
    # The Host names it answers to: the loopback ones and the one it is bound
    # to; any, when bound to every interface (web_guard).
    app_module.HOSTS.bind(args.host)

    warn_if_exposed(
        "viewer",
        args.host,
        args.port,
        "browse the results and start scenario runs and SLURM submissions",
        rebinding=is_wildcard(args.host),
    )
    hangup_handler = _hang_up_as_terminate()
    try:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level="info",
            # An open progress stream (/api/run/progress) follows the run
            # until it is done: it does not keep the server from shutting
            # down past this, and the app's shutdown then stops the run (#1351).
            timeout_graceful_shutdown=SHUTDOWN_TIMEOUT_SECONDS,
        )
    finally:
        # A second Ctrl-C skips the app's shutdown: the run is stopped here
        # instead, its job not left running on its own -- and a hang-up
        # meanwhile, whose SIGTERM nothing handles any more, does not cut
        # that short.
        if hangup_handler is not None:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            runner.stop_run()
        finally:
            if hangup_handler is not None:
                signal.signal(signal.SIGHUP, hangup_handler)
