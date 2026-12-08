"""The two checks ty does not make, from mypy (docs/typecheck.md).

ty reports what the scenario check needs but two mistakes Python only finds
when it runs:

* a comparison that is always ``False`` (#575): ``speed == "3"`` with
  ``speed: float``, an ``in`` that cannot hold, which mypy's
  ``--strict-equality`` reports as ``comparison-overlap``;
* a ``%`` format Python fails on (#589): ``"%d %d" % (x,)``, ``"%d" % "s"``,
  mypy's ``str-format``.

:func:`mypy_findings` runs mypy on the files and keeps those two codes only;
everything else mypy says is ty's to say.  mypy is given the stubs of
typesafe_carla (:mod:`.carla_stubs`) and keeps its cache under the user's
cache directory, so a second check of the same scenario is fast.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from ..utils.cache_dir import user_cache_dir

__all__ = ["KEPT_CODES", "MypyFinding", "mypy_findings"]

#: The error codes kept: what ty does not report.
KEPT_CODES = frozenset({"comparison-overlap", "str-format"})

#: ``path:line:column: error: message  [code]``
_LINE = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+):(?P<column>\d+): error: (?P<message>.*?)"
    r"\s+\[(?P<code>[a-z-]+)\]$"
)


class MypyFinding:
    """One kept mypy error."""

    __slots__ = ("code", "column", "line", "message", "path")

    def __init__(
        self, path: str, line: int, column: int, message: str, code: str
    ) -> None:
        self.path = path
        self.line = line
        self.column = column
        self.message = message
        self.code = code


def _cache_dir() -> Path | None:
    try:
        return user_cache_dir() / "autoware_carla_scenario" / "mypy"
    except RuntimeError:  # no home directory: no cache
        return None


def mypy_findings(
    paths: Iterable[Path],
    *,
    stub_root: Path | None,
    cwd: Path,
    timeout: float,
) -> list[MypyFinding]:
    """The comparisons and formats of *paths* that fail at run time.

    Raises:
        subprocess.TimeoutExpired: mypy took longer than *timeout* seconds.
    """
    files = [str(p) for p in paths]
    if not files:
        return []
    cache = _cache_dir()
    command = [
        sys.executable,
        "-m",
        "mypy",
        "--strict-equality",
        "--show-column-numbers",
        "--show-error-codes",
        "--no-error-summary",
        "--no-pretty",
        "--follow-imports=silent",
        "--ignore-missing-imports",
        "--python-version",
        f"{sys.version_info[0]}.{sys.version_info[1]}",
        *(["--cache-dir", str(cache)] if cache is not None else ["--no-incremental"]),
        *files,
    ]
    env = dict(os.environ)
    env.pop("MYPYPATH", None)
    from .check import search_paths  # noqa: PLC0415 - check imports this module

    roots = [*([stub_root] if stub_root is not None else []), *search_paths()]
    if roots:
        env["MYPYPATH"] = os.pathsep.join(str(r) for r in roots)
    done = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=cwd,
        check=False,
    )
    found: list[MypyFinding] = []
    for raw in done.stdout.splitlines():
        match = _LINE.match(raw.strip())
        if match is None or match["code"] not in KEPT_CODES:
            continue
        found.append(
            MypyFinding(
                match["path"],
                int(match["line"]),
                int(match["column"]),
                match["message"],
                match["code"],
            )
        )
    return found
