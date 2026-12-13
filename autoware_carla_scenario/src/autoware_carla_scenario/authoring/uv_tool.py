"""Running ``uv`` on behalf of an export.

Both halves of an export shell out to uv -- the package half locks and syncs,
the wheelhouse half exports the lock and builds wheels from it -- so the rules
about *how* uv is invoked live here rather than in either half.  There are only
two, but both are easy to get wrong and silent when they are:

* uv has to actually be installed.  Nothing downstream can invent a resolution.
* the editor's own ``VIRTUAL_ENV`` and ``UV_PROJECT_ENVIRONMENT`` (and the
  other variables :data:`~autoware_carla_scenario.uv_env.UV_PROJECT_ENV_VARS`
  lists) have to be dropped, or uv operates on the environment the editor is
  running in instead of the package's: ``uv sync --locked`` would strip it
  down to the package's lock (#3351).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Mapping, Optional

from ..uv_env import uv_child_environment

__all__ = ["UvUnavailable", "run_uv", "uv_executable", "uv_version"]


class UvUnavailable(RuntimeError):
    """Raised when ``uv`` is needed and is not installed."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


def uv_executable() -> Optional[str]:
    """Return the path to ``uv``, or ``None`` when it is not installed."""
    return shutil.which("uv")


def uv_version() -> Optional[str]:
    """Return the exact uv version, or ``None`` when it cannot be determined.

    A version is never guessed: when uv cannot be interrogated the caller
    records the absence instead of inventing a plausible number.
    """
    uv = uv_executable()
    if uv is None:
        return None
    executable: str = uv
    try:
        result = subprocess.run(  # noqa: S603
            [executable, "--version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    match = re.search(r"(\d+\.\d+\.\d+)", result.stdout)
    return match.group(1) if match else None


def run_uv(
    cwd: Path,
    *args: str,
    timeout: int,
    env: Optional[Mapping[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``uv`` inside *cwd* and return the completed process.

    Args:
        cwd: Working directory for the command.
        *args: Arguments after ``uv``.
        timeout: Seconds before the command is killed.
        env: Extra environment variables, layered over the inherited ones
            (which leave out :data:`~autoware_carla_scenario.uv_env.UV_PROJECT_ENV_VARS`).

    Raises:
        UvUnavailable: If uv is not installed.
    """
    uv = uv_executable()
    if uv is None:
        raise UvUnavailable(
            "uv is not installed, so the package's dependencies can be neither "
            "resolved nor built. An export needs both."
        )
    executable: str = uv
    # The editor's VIRTUAL_ENV, UV_PROJECT_ENVIRONMENT, ... would make uv
    # operate on the editor's environment instead of the package's own.
    environment = uv_child_environment()
    if env is not None:
        environment.update(env)
    return subprocess.run(  # noqa: S603
        [executable, *args],
        cwd=str(cwd),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout,
        env=environment,
    )
