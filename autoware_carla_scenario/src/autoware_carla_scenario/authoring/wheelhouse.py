"""Turn an exported Scenario Package into a self-contained wheelhouse.

A Scenario Package is a uv project, and that is what makes it reproducible:
``[tool.uv.sources]`` points the framework at an exact commit and ``uv.lock``
pins everything under it.  It is also what makes it unusable where scenarios
actually run: a venv built from ``python3-venv`` and ``python3-pip`` -- both
rosdep-resolvable -- with no ``uv``, no ``git`` and, on a vehicle, no network.  Handing that
environment a uv project asks it for all three; handing it the package's wheel
alone is no better, because ``[tool.uv.sources]`` is not written into wheel
metadata, so pip goes looking on PyPI for a framework at a commit that is not
published there -- and, on a vehicle, cannot reach PyPI at all.

A wheelhouse is the same dependency graph with the resolution already done:
every wheel the lock names, in one directory, installable with nothing but pip::

    pip install --no-index --find-links <wheelhouse> <distribution>

The wheels are built here, where uv, git and the network are available, which
is the whole point -- none of them are needed again to install it.

Two consequences worth stating plainly, because they are properties of a
wheelhouse rather than of this code:

* it is built **for one platform**, the exporting machine's, but for *every*
  interpreter the package supports.  Wheels are selected by the interpreter
  that resolves them, so one pass is made per interpreter and the results are
  merged into the single directory: the pure-Python wheels are shared, and the
  compiled ones sit side by side with their own ``cp3xx`` tag.  That is what
  lets the same wheelhouse install under ROS 2 Humble's Python 3.10 and
  Jazzy's 3.12, which is the difference between a scenario that runs on a
  vehicle and one that needs a PPA first;
* it is **large** -- the CARLA client (``typesafe-carla`` and its native
  library), scipy and the lanelet2 bindings alone are well over a hundred
  megabytes.  That is the cost of not
  needing a network.

The CARLA client needs nothing beyond its wheels either: the released
``typesafe-carla`` wheel the wheelhouse holds is a Python package
(``typesafe_carla.carla``) over a native library it carries, one wheel for
every Python 3.10+, so an offline vehicle install is ``pip install`` and
nothing else -- no ``cc``, no build step.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from jinja2 import TemplateError

from packaging.specifiers import InvalidSpecifier, SpecifierSet

from ..templating import code_environment
from .framework_pin import DISTRIBUTION as _FRAMEWORK
from .framework_pin import SOURCE_STAMP as _SOURCE_STAMP

# The requirements pinning is plain string work and lives in requirements_pin;
# its names stay importable from here under the names they had.
from .requirements_pin import DIRECT_SCHEMES as _DIRECT_SCHEMES  # noqa: F401
from .requirements_pin import canonical_name as _canonical  # noqa: F401
from .requirements_pin import pin_direct_references as _pin_direct_references
from .requirements_pin import (  # noqa: F401
    referenced_distribution as _referenced_distribution,
)
from .uv_tool import UvUnavailable, run_uv

# tomllib landed in 3.11, and 3.10 is still the floor of the supported range.
# Branching on sys.version_info rather than catching ImportError keeps mypy from
# reading the fallback as a redefinition when it checks against 3.11+.
if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - only taken on 3.10
    import tomli as tomllib

logger = logging.getLogger(__name__)

__all__ = [
    "TESTED_PYTHONS",
    "Wheelhouse",
    "WheelhouseError",
    "build_wheelhouse",
    "pythons_admitted_by",
    "supported_pythons",
    "venv_python",
]

#: Directory holding the ``*.jinja`` templates for a generated package.
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

#: The interpreters CI tests the framework under, oldest first.  A wheelhouse
#: is resolved for each of them the package's ``requires-python`` admits -- see
#: :func:`supported_pythons`.  Raise it together with CI's interpreter matrix
#: and the framework's ``requires-python`` (a test checks the two agree).
TESTED_PYTHONS: tuple[str, ...] = ("3.10", "3.11", "3.12", "3.13", "3.14")

_EXPORT_TIMEOUT_SECONDS = 300
_BUILD_TIMEOUT_SECONDS = 900
_WHEEL_TIMEOUT_SECONDS = 3600


class WheelhouseError(RuntimeError):
    """Raised when a wheelhouse could not be built completely.

    Attributes:
        log: Captured tool output, when the failure came from a tool.
    """

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log


@dataclass(frozen=True)
class Wheelhouse:
    """What a wheelhouse build produced.

    Frozen, and :attr:`size_bytes` is a recorded number rather than a property
    that stats :attr:`root`: the editor deletes the build tree as soon as it has
    zipped it, and a report rendered afterwards would otherwise say the
    wheelhouse it just handed over is empty.  Use :func:`dataclasses.replace` to
    say where the directory ended up.

    Attributes:
        root: The wheelhouse directory.
        distribution: Distribution name to install from it.
        version: Version of that distribution.
        wheels: Every wheel filename in the directory, sorted.
        size_bytes: What those wheels came to, which is what a download costs.
        python_tags: Every interpreter the wheels were resolved for, in
            ascending order, e.g. ``("3.10", "3.11", "3.12")``.  The directory
            installs under any of them.
        log: Combined output of the tools that ran.
    """

    root: Path
    distribution: str
    version: str
    wheels: tuple[str, ...] = ()
    size_bytes: int = 0
    python_tags: tuple[str, ...] = ()
    log: str = ""


# ---------------------------------------------------------------------------
# Interpreters
# ---------------------------------------------------------------------------


def _declared_requires_python(package_root: Path) -> Optional[str]:
    """Return the ``requires-python`` the package at *package_root* declares."""
    pyproject = Path(package_root) / "pyproject.toml"
    if not pyproject.is_file():
        return None
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    value = data.get("project", {}).get("requires-python")
    return value if isinstance(value, str) and value.strip() else None


def supported_pythons(package_root: Path) -> list[str]:
    """Return every interpreter the package at *package_root* is built for.

    The interpreters of :data:`TESTED_PYTHONS` that the package's own
    ``requires-python`` admits.  A generated package inherits the framework's
    ``requires-python``, which is CI's tested range, so this is normally all
    of them -- and a wheelhouse resolved for 3.10, 3.11 and 3.12 is what lets
    one export serve both ROS 2 distributions.

    Intersected rather than taken from ``requires-python`` alone, because a
    specifier is not a list: ``>=3.10`` admits interpreters nobody has tested
    and that a builder environment may not even exist for.

    Returns:
        The versions in ascending order, e.g. ``["3.10", "3.11", "3.12"]``, or
        an empty list when the package declares no ``requires-python`` (or
        one that admits none of them) -- the caller then falls back to the
        interpreter the package recorded in ``.python-version``.
    """
    declared = _declared_requires_python(package_root)
    if declared is None:
        return []
    return pythons_admitted_by(declared)


_PATCH_RELEASES = 100
"""How many patch releases of a minor :func:`pythons_admitted_by` tries."""


def pythons_admitted_by(requires_python: str) -> list[str]:
    """Return the interpreters of :data:`TESTED_PYTHONS` *requires_python* admits.

    What :func:`supported_pythons` answers for a package on disk, for a
    ``requires-python`` that is not written yet: the export reads it to say
    which interpreters ``uv.lock`` must install on.

    A minor is admitted when one of its releases is: ``>=3.10.4`` admits
    3.10, as 3.10.12 meets it, though ``3.10`` alone reads as ``3.10.0``.

    Returns:
        The versions in ascending order, or an empty list for a specifier that
        does not parse or admits none of them.
    """
    try:
        specifier = SpecifierSet(requires_python)
    except InvalidSpecifier:
        return []
    return [
        version
        for version in TESTED_PYTHONS
        if any(
            specifier.contains(f"{version}.{patch}") for patch in range(_PATCH_RELEASES)
        )
    ]


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def venv_python(venv: Path) -> Path:
    """Return the interpreter inside *venv*."""
    posix = venv / "bin" / "python"
    return posix if posix.exists() else venv / "Scripts" / "python.exe"


def _export_requirements(package_root: Path) -> tuple[str, str]:
    """Return the package's locked dependencies as a requirements file.

    The project itself is excluded: it is built from source here rather than
    resolved, and naming it in a file that is fed to ``pip wheel`` would send
    pip looking for it on an index.  Editable dependencies are exported as
    ordinary ones: a development export points at a checkout by path, and pip
    cannot build a wheel from an editable requirement -- nor would a wheelhouse
    want one, since a wheel is a snapshot and an editable install is the
    opposite of a snapshot.

    Returns:
        ``(requirements, log)``.

    Raises:
        WheelhouseError: If the lock could not be exported.
    """
    arguments = (
        "export",
        "--format",
        "requirements-txt",
        "--locked",
        "--no-hashes",
        "--no-editable",
        "--no-emit-project",
        # The wheelhouse writes its own header onto this; uv's would sit above
        # it saying the same thing about a file the user never asked uv for.
        "--no-header",
    )
    result = run_uv(package_root, *arguments, timeout=_EXPORT_TIMEOUT_SECONDS)
    log = f"$ uv {' '.join(arguments)}\n{result.stderr}"
    if result.returncode != 0:
        raise WheelhouseError(
            "The package's lockfile could not be exported, so there is no "
            "pinned dependency set to build a wheelhouse from.",
            log=log,
        )
    return result.stdout.strip(), log


def _build_project_wheel(package_root: Path, destination: Path) -> str:
    """Build the scenario package's own wheel into *destination*.

    Raises:
        WheelhouseError: If the build failed.
    """
    result = run_uv(
        package_root,
        "build",
        "--wheel",
        "--out-dir",
        str(destination),
        timeout=_BUILD_TIMEOUT_SECONDS,
    )
    log = f"$ uv build --wheel\n{result.stdout}{result.stderr}"
    if result.returncode != 0:
        raise WheelhouseError("The scenario package's own wheel failed to build.", log)
    return log


def _builder_environment(parent: Path, python: str) -> tuple[Path, str]:
    """Create the venv whose pip downloads and builds the dependency wheels.

    uv creates environments without pip, and pip is what fills a wheelhouse:
    it is the tool that resolves a wheel *and builds one from a source
    distribution or a git checkout* when no wheel is published, which is the
    case for the framework itself.

    One per interpreter, named after it: a wheelhouse is filled by a pass per
    interpreter and the second pass must not find the first one's environment.

    Raises:
        WheelhouseError: If the environment could not be created.
    """
    venv = parent / f"builder-{python}"
    result = run_uv(
        parent,
        "venv",
        str(venv),
        "--python",
        python,
        "--seed",
        timeout=_BUILD_TIMEOUT_SECONDS,
    )
    log = f"$ uv venv --python {python} --seed\n{result.stdout}{result.stderr}"
    if result.returncode != 0 or not venv_python(venv).exists():
        raise WheelhouseError(
            f"No Python {python} environment could be created to build the "
            "wheelhouse with. A wheelhouse is only valid for the interpreter "
            "that resolved it, so it is not built with another one.",
            log,
        )
    return venv, log


def _download_wheels(venv: Path, requirements: Path, destination: Path) -> str:
    """Fill *destination* with a wheel for every pinned requirement.

    ``--no-deps`` is not a shortcut: the requirements file is the whole locked
    graph already, so letting pip resolve again could only pull in something
    the lock does not name.

    Raises:
        WheelhouseError: If any wheel could not be produced.
    """
    command = [
        str(venv_python(venv)),
        "-m",
        "pip",
        "wheel",
        "--no-deps",
        "--requirement",
        str(requirements),
        "--wheel-dir",
        str(destination),
    ]
    result = subprocess.run(  # noqa: S603
        command,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=_WHEEL_TIMEOUT_SECONDS,
    )
    log = f"$ pip wheel --no-deps -r requirements.txt\n{result.stdout}{result.stderr}"
    if result.returncode != 0:
        raise WheelhouseError(
            "Not every dependency could be turned into a wheel, so the "
            "wheelhouse would not install offline. Nothing was written.",
            log,
        )
    return log


def _framework_reference(requirements: str) -> Optional[str]:
    """Return the source the requirements build the framework from, or ``None``.

    That is the direct reference of the framework's line -- ``git+...@<sha>``
    for a package pinned to a commit, a ``file:`` URL or a path for a
    development export -- without its markers.  ``None`` when the framework is
    a version from an index, whose wheel is the index's own.
    """
    for line in requirements.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if " @ " in stripped:
            name, _sep, reference = stripped.partition(" @ ")
            if _canonical(name.split("[")[0].strip()) != _FRAMEWORK:
                continue
        elif stripped.startswith(_DIRECT_SCHEMES):
            if _canonical(_referenced_distribution(stripped)) != _FRAMEWORK:
                continue
            reference = stripped
        else:
            continue
        return reference.split(";", 1)[0].strip()
    return None


def _stamp_source(wheel: Path, source: str) -> None:
    """Record in *wheel*'s ``.dist-info`` the source it was built from.

    The framework's :data:`~.framework_pin.SOURCE_STAMP`, listed in ``RECORD``
    with its hash as any other file, so installers keep it.  It is what tells
    a framework installed from this wheelhouse -- with no ``direct_url.json``,
    as ``--find-links`` installs it -- from the index's release of the same
    version (#4490).  The wheel is rewritten beside itself and moved over it.

    Raises:
        WheelhouseError: If *wheel* is not a wheel with a ``RECORD``.
    """
    payload = (json.dumps({"url": source}, indent=2) + "\n").encode("utf-8")
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
    try:
        with zipfile.ZipFile(wheel) as archive:
            records = [
                info
                for info in archive.infolist()
                if info.filename.count("/") == 1
                and info.filename.endswith(".dist-info/RECORD")
            ]
            if len(records) != 1:
                raise WheelhouseError(
                    f"{wheel.name} has no single .dist-info/RECORD, so the "
                    "source it was built from cannot be recorded in it."
                )
            record = records[0]
            stamp = f"{record.filename.rsplit('/', 1)[0]}/{_SOURCE_STAMP}"
            lines = [
                line
                for line in archive.read(record).decode("utf-8").splitlines()
                if line and not line.startswith(f"{stamp},")
            ]
            lines.append(
                f"{stamp},sha256={digest.rstrip(b'=').decode()},{len(payload)}"
            )
            rewritten = wheel.with_name(f".{wheel.name}.stamping")
            with zipfile.ZipFile(rewritten, "w") as output:
                for info in archive.infolist():
                    if info.filename in (record.filename, stamp):
                        continue
                    output.writestr(info, archive.read(info))
                output.writestr(
                    zipfile.ZipInfo(stamp, date_time=record.date_time),
                    payload,
                    compress_type=zipfile.ZIP_DEFLATED,
                )
                output.writestr(
                    record,
                    ("\n".join(lines) + "\n").encode("utf-8"),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
    except (zipfile.BadZipFile, UnicodeDecodeError) as exc:
        raise WheelhouseError(
            f"{wheel.name} could not be read to record the source it was "
            f"built from: {exc}"
        ) from exc
    os.replace(rewritten, wheel)


def build_wheelhouse(
    package_root: Path,
    destination: Path,
    *,
    distribution: str,
    version: str,
    run_command: str,
    pythons: Sequence[str] = (),
) -> Wheelhouse:
    """Build a self-contained wheelhouse for the package at *package_root*.

    Args:
        package_root: A locked Scenario Package -- ``uv.lock`` must exist.
        destination: Directory to fill.  Created if missing; it must be empty
            or absent, since a stale wheel left in it would be installed.
        distribution: Distribution name a consumer installs from the wheelhouse.
        version: That distribution's version.  It has to be the one the
            package's own ``pyproject.toml`` declares, or the
            ``requirements.txt`` written here names a wheel that is not in the
            directory.
        run_command: The command that runs the scenario once installed, for the
            directory's own README.
        pythons: Interpreter versions to resolve the wheels for, e.g.
            ``("3.10", "3.12")``.  Defaults to every tested interpreter the
            package's ``requires-python`` admits -- see
            :func:`supported_pythons` -- and falls back to the package's
            ``.python-version`` when that yields none.  One pass is made per
            interpreter into the same directory.

    Returns:
        The :class:`Wheelhouse` describing what was built.

    Raises:
        WheelhouseError: If any step failed -- including a tool timing out or
            failing to start.  The destination is removed, so a partial
            wheelhouse is never left behind looking installable, and the next
            attempt does not find a non-empty directory.  Any other exception,
            an interruption (``KeyboardInterrupt``, ``SystemExit``) included,
            removes it too and propagates unchanged.
    """
    package_root = Path(package_root)
    destination = Path(destination)
    if not (package_root / "uv.lock").is_file():
        raise WheelhouseError(
            "A wheelhouse is the lockfile resolved into wheels, so it cannot "
            "be built for a package that was never locked."
        )
    if destination.exists():
        # Checked before iterating: `iterdir()` on a regular file raises
        # NotADirectoryError, which would leave this function through a path
        # that promises WheelhouseError for an unusable destination.
        if not destination.is_dir():
            raise WheelhouseError(f"{destination} exists and is not a directory.")
        if any(destination.iterdir()):
            raise WheelhouseError(f"{destination} is not empty.")

    targets = [str(interpreter) for interpreter in pythons]
    if not targets:
        targets = supported_pythons(package_root)
    if not targets:
        recorded = package_root / ".python-version"
        single = (
            recorded.read_text(encoding="utf-8").strip() if recorded.is_file() else ""
        )
        if not single:  # pragma: no cover - every generated package records one
            import platform  # noqa: PLC0415

            single = platform.python_version()
        targets = [single]
    # A Python named twice is one pass: two of it would race for its venv.
    targets = list(dict.fromkeys(targets))

    destination.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="scenario-wheelhouse-"))
    log = ""
    try:
        requirements, export_log = _export_requirements(package_root)
        log += export_log

        pinned = scratch / "dependencies.txt"
        pinned.write_text(f"{requirements}\n", encoding="utf-8")

        log += _build_project_wheel(package_root, destination)

        # A pass per interpreter. pip resolves the requirements file against
        # the interpreter that runs it -- markers and wheel tags both -- so
        # this is the only way to end up with a directory that installs under
        # more than one. The passes mostly wait on pip, so they run side by
        # side, each into a directory of its own inside the destination (two
        # pips writing one wheel into one directory would race), and their
        # wheels are moved up after, in the targets' order: as when the passes
        # ran one after another, a wheel two of them produce is the last one's.
        def one_pass(index: int, interpreter: str) -> tuple[Path, str]:
            venv, venv_log = _builder_environment(scratch, interpreter)
            directory = destination / f".pass-{index}"
            directory.mkdir()
            try:
                return directory, venv_log + _download_wheels(venv, pinned, directory)
            except WheelhouseError as exc:
                exc.log = venv_log + exc.log
                raise

        with ThreadPoolExecutor(max_workers=len(targets)) as pool:
            passes = [
                pool.submit(one_pass, index, interpreter)
                for index, interpreter in enumerate(targets)
            ]
            # In the targets' order, so the log reads as it did one pass after
            # another, and a failed pass's error carries the passes before it.
            gathered: list[Path] = []
            for future in passes:
                directory, pass_log = future.result()
                log += pass_log
                gathered.append(directory)
        for directory in gathered:
            for wheel in sorted(directory.glob("*.whl")):
                os.replace(wheel, destination / wheel.name)
            shutil.rmtree(directory)

        # A framework wheel built from a commit (or a directory) carries the
        # static version of that commit, which is usually the last release's.
        # Installed from here it leaves no direct_url.json, so without a stamp
        # an export run from it would pin that release from the index (#4490).
        source = _framework_reference(requirements)
        if source is not None:
            for wheel in sorted(destination.glob("*.whl")):
                if _canonical(wheel.name.split("-", 1)[0]) == _FRAMEWORK:
                    _stamp_source(wheel, source)

        # Inside the guard: the last two files are small, but the disk they go
        # on has just taken 160 MB of wheels, and a wheelhouse missing its
        # requirements.txt must not be what a failed build leaves behind.
        wheels = sorted(destination.glob("*.whl"))
        built = Wheelhouse(
            root=destination,
            distribution=distribution,
            version=version,
            wheels=tuple(path.name for path in wheels),
            size_bytes=sum(path.stat().st_size for path in wheels),
            python_tags=tuple(targets),
            log=log,
        )
        _write_install_files(built, requirements=requirements, run_command=run_command)
        logger.info("Built a wheelhouse of %d wheels at %s", len(wheels), destination)
        return built
    except WheelhouseError as exc:
        exc.log = f"{log}\n{exc.log}" if exc.log else log
        shutil.rmtree(destination, ignore_errors=True)
        raise
    except (UvUnavailable, subprocess.SubprocessError, OSError, TemplateError) as exc:
        # A tool that times out or cannot be spawned raises straight past the
        # checks above, and the destination is half-filled by then. Leaving it
        # would break the promise made below *and* refuse the next attempt,
        # which finds a non-empty directory.
        #
        # TemplateError belongs here for the same reason: the README is
        # rendered with StrictUndefined, so adding a variable to the template
        # and forgetting it at the call site raises past every other clause and
        # strands a wheelhouse holding every wheel and no README.
        shutil.rmtree(destination, ignore_errors=True)
        raise WheelhouseError(
            f"The wheelhouse build did not finish: {exc}", log
        ) from exc
    except BaseException:
        # Anything no clause above names: an unexpected exception, or an
        # interruption during the minutes `uv build` and pip take --
        # KeyboardInterrupt from Ctrl-C, SystemExit (for example from a SIGTERM
        # handler). It propagates as it is, but the half-filled destination
        # goes all the same.
        shutil.rmtree(destination, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _write_install_files(
    wheelhouse: Wheelhouse, *, requirements: str, run_command: str
) -> None:
    """Write the two files that make the directory installable by hand.

    ``requirements.txt`` names the whole pinned set including the scenario
    itself, so a consumer can install exactly what was resolved rather than let
    pip pick from the directory; ``README.md`` says how, for the person who
    unzips it a month later.
    """
    (wheelhouse.root / "requirements.txt").write_text(
        "# Every distribution this scenario needs, pinned to what the package's\n"
        "# uv.lock resolved. Install it against this directory and nothing is\n"
        "# fetched from an index:\n"
        "#\n"
        "#     pip install --no-index --find-links . -r requirements.txt\n"
        f"{wheelhouse.distribution}=={wheelhouse.version}\n"
        f"{_pin_direct_references(requirements, wheelhouse.wheels)}\n",
        encoding="utf-8",
    )
    environment = code_environment(TEMPLATES_DIR)
    (wheelhouse.root / "README.md").write_text(
        environment.get_template("wheelhouse_README.md.jinja").render(
            distribution=wheelhouse.distribution,
            version=wheelhouse.version,
            pythons=list(wheelhouse.python_tags),
            wheel_count=len(wheelhouse.wheels),
            run_command=run_command,
            # A wheelhouse installs on the platform it was built for and no
            # other -- the interpreter is the axis it covers several of -- so
            # the layout of the venv it tells the reader to make is this
            # platform's: `Scripts` on Windows, `bin` everywhere else.
            venv_bin="Scripts" if os.name == "nt" else "bin",
        ),
        encoding="utf-8",
    )
