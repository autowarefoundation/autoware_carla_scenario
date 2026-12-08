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

mypy checks copies of the files, laid out by module name under the scratch
directory (:data:`COPY_DIR`), and the findings name the original files.  A
file mypy is given makes its directory "user code", and an installed
scenario or framework lives in site-packages, whose ``typing_extensions.py``
and ``mypy_extensions.py`` mypy then refuses to read as user modules
("shadows library module") and stops.  mypy names a module by the search path
it lies under (``--explicit-package-bases``), as Python does, so a scenario
package without ``__init__.py`` (a namespace package) is checked like any
other.  A mypy that stops without checking anyway raises :class:`MypyFailed`
rather than reading as "nothing found" (#3136).

The cache is shared by every check and keyed by module name, and mypy replays
the findings of an unchanged module at the path it had when they were cached
(#3137): another check's scratch directory, removed since, or another copy of
the same package.  Every file mypy is given is therefore a copy, the driver
and any other file without a module name too (as a top-level module), and a
reported path is read relative to its :data:`COPY_DIR`, which a module's name
alone decides, so it names this check's original whichever check cached it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from ..utils.cache_dir import user_cache_dir

__all__ = ["COPY_DIR", "KEPT_CODES", "MypyFailed", "MypyFinding", "mypy_findings"]

#: The error codes kept: what ty does not report.
KEPT_CODES = frozenset({"comparison-overlap", "str-format"})

#: ``path:line:column: error: message  [code]``
_LINE = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+):(?P<column>\d+): error: (?P<message>.*?)"
    r"\s+\[(?P<code>[a-z-]+)\]$"
)

#: Any located error, kept or not: an exit status of 1 without one is a
#: failure, not a finding.
_LOCATED = re.compile(r"^.+?:\d+(?::\d+)?: error: ")

#: The directory of *cwd* that holds the copies mypy checks.
COPY_DIR = "acs-mypy-src"

#: How much of mypy's output a :class:`MypyFailed` carries.
_MESSAGE_LINES = 8
_MESSAGE_CHARS = 1500


class MypyFailed(RuntimeError):
    """mypy stopped without checking the files (or its output is unreadable)."""


def _trimmed(text: str, stub_root: Path | None) -> str:
    """*text* cut short, its lines about the CARLA stubs last: mypy reports
    their ``valid-type`` errors on every run, and they must not crowd out the
    line that says why mypy stopped."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if stub_root is not None:
        stubs = str(stub_root)
        lines.sort(key=lambda line: line.startswith(stubs))
    shown = "\n".join(lines[:_MESSAGE_LINES])
    if len(lines) > _MESSAGE_LINES:
        shown += f"\n... ({len(lines) - _MESSAGE_LINES} more lines)"
    if len(shown) > _MESSAGE_CHARS:
        shown = shown[:_MESSAGE_CHARS] + " ..."
    return shown or "(no output)"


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


def _copy_modules(modules: Mapping[Path, str], root: Path) -> dict[Path, Path]:
    """Copy each file of *modules* (path to module name) to where its module
    name puts it under *root*, with the ``__init__.py`` of the packages above
    it, and return {copy: original}."""
    copies: dict[Path, Path] = {}

    def copy(original: Path, target: Path) -> None:
        if target in copies:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        copies[target] = original

    for original, name in modules.items():
        parts = name.split(".")
        if original.name == "__init__.py":
            target = root.joinpath(*parts, "__init__.py")
            package_dir, packages = original.parent.parent, parts[:-1]
        else:
            target = root.joinpath(*parts[:-1], parts[-1] + original.suffix)
            package_dir, packages = original.parent, parts[:-1]
        copy(original, target)
        # The packages above it, as regular or namespace packages as they are.
        while packages and package_dir.name == packages[-1]:
            init = package_dir / "__init__.py"
            if init.is_file():
                copy(init, root.joinpath(*packages, "__init__.py"))
            package_dir, packages = package_dir.parent, packages[:-1]
    return copies


def _original(path: str, originals: Mapping[Path, Path]) -> str:
    """The original of the copy at *path*.

    A path under any :data:`COPY_DIR` counts, not only this run's: mypy's
    cache replays a finding of an unchanged module at the path of the check
    that cached it, a scratch directory since removed.
    """
    parts = Path(path).parts
    if COPY_DIR not in parts:
        return path
    index = len(parts) - 1 - parts[::-1].index(COPY_DIR)
    original = originals.get(Path(*parts[index + 1 :]))
    return path if original is None else str(original)


def mypy_findings(
    paths: Iterable[Path],
    *,
    stub_root: Path | None,
    cwd: Path,
    timeout: float,
    modules: Mapping[Path, str] | None = None,
) -> list[MypyFinding]:
    """The comparisons and formats of *paths* that fail at run time.

    *modules* names the module of each of *paths* it holds; mypy checks a
    copy of those under *cwd* (the module docstring says why) and the
    findings name the originals.  A path without a name (the driver) is
    copied as the top-level module its file name makes, unless that is the
    copy of a named one, and is then checked where it is.

    Raises:
        subprocess.TimeoutExpired: mypy took longer than *timeout* seconds.
        MypyFailed: mypy did not check the files: its exit status is neither
            0 nor 1 (a blocking error, a crash), or it is 1 without a located
            error to show for it.
    """
    targets = list(paths)
    if not targets:
        return []
    named = {p: modules[p] for p in targets if modules is not None and p in modules}
    copy_root = cwd / COPY_DIR
    copies = _copy_modules(named, copy_root)
    # The rest too, or a finding mypy replays from its cache names the file of
    # the check that cached it (#3137).
    for path in targets:
        if (
            path in named
            or path.name == "__init__.py"
            or not path.stem.isidentifier()
            or not path.is_file()
        ):
            continue
        copy = copy_root / path.name
        if copy not in copies:
            copies.update(_copy_modules({path: path.stem}, copy_root))
    by_original = {original: copy for copy, original in copies.items()}
    files = [str(by_original.get(p, p)) for p in targets]
    originals = {
        copy.relative_to(copy_root): original for copy, original in copies.items()
    }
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
        # Name a module after the MYPYPATH entry (or cwd) it lies under, not
        # after its nearest directory without __init__.py: a namespace
        # package's module is otherwise also found by its bare name, and
        # mypy stops ("Source file found twice under different module names").
        "--explicit-package-bases",
        "--python-version",
        f"{sys.version_info[0]}.{sys.version_info[1]}",
        *(["--cache-dir", str(cache)] if cache is not None else ["--no-incremental"]),
        *files,
    ]
    env = dict(os.environ)
    env.pop("MYPYPATH", None)
    from .check import search_paths  # noqa: PLC0415 - check imports this module

    roots = [
        *([stub_root] if stub_root is not None else []),
        *([copy_root] if copies else []),
        *search_paths(),
    ]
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
    lines = [raw.strip() for raw in done.stdout.splitlines()]
    if done.returncode not in (0, 1) or (
        done.returncode == 1 and not any(_LOCATED.match(raw) for raw in lines)
    ):
        raise MypyFailed(
            f"mypy failed (exit status {done.returncode}): "
            + _trimmed(f"{done.stderr}\n{done.stdout}", stub_root)
        )
    found: list[MypyFinding] = []
    for raw in lines:
        match = _LINE.match(raw)
        if match is None or match["code"] not in KEPT_CODES:
            continue
        found.append(
            MypyFinding(
                _original(match["path"], originals),
                int(match["line"]),
                int(match["column"]),
                match["message"],
                match["code"],
            )
        )
    return found
