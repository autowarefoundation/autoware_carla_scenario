"""Export an authored scenario as a reproducible Scenario Package.

The editor's output is not a YAML file -- it is a directory that another
machine can copy, sync and run:

1. validate the document;
2. render the Hydra config;
3. render the package source;
4. pin the framework to an exact version or commit (never a branch);
5. record the exporting Python's exact patch version and the uv version;
6. generate ``uv.lock``;
7. build a wheelhouse: the whole locked graph, as wheels;
8. write a machine-readable manifest;
9. verify the result with ``uv sync --locked`` and the package's own tests.

Step 7 is what makes the export *usable* rather than merely reproducible.  The
directory itself is a uv project and needs uv, git and a network to install;
the wheelhouse built from it needs pip and none of those, which is what the
environments scenarios actually run in have.  See :mod:`.wheelhouse`.

Steps 6, 7 and 9 can fail for reasons outside the scenario (no network, an
unpushed commit).  When they do, the export **fails**: a package whose
dependencies never resolved is not a successful export, so the half-built
directory is discarded rather than left behind looking finished.  Everything is
built in a temporary directory and moved into place only once the checks pass.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import tempfile
import zlib
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from ..atomic_file import make_staging_dir
from ..templating import code_environment
from ..text_escape import toml_string
from .framework_pin import Pin, PinResolutionError, resolve_framework_pin
from .framework_pin import _installed_version
from .hydra_config import (
    dump_map_group_config,
    dump_scenario_config,
    own_map_group,
    run_map_group,
)
from .models import ScenarioDocument
from .package_names import (  # noqa: F401  (re-exported)
    _pin_note,
    _pin_summary,
    _sanitize_identifier,
    names_for_id,
    scenario_id_problem,
)
from .persistence import dump_document_yaml, dump_yaml, utc_timestamp
from .scenario_table import (
    EDITOR_URL,
    ScenarioRow,
    editor_link,
    normalize_repository,
    render_table,
)
from .uv_tool import UvUnavailable, run_uv
from .uv_tool import uv_version as _uv_version
from .validator import validate_document
from .wheelhouse import (
    Wheelhouse,
    WheelhouseError,
    build_wheelhouse,
    pythons_admitted_by,
)

if TYPE_CHECKING:
    from .package_lock import LockTemplate

logger = logging.getLogger(__name__)

__all__ = [
    "ExportResult",
    "MANIFEST_FORMAT_VERSION",
    "MANIFEST_PATH",
    "PackageExportError",
    "export_package",
    "package_names",
]

#: Bumped when the manifest's own shape changes.  Version 2 moved the document
#: and the Hydra config inside the package module, so that they reach the wheel,
#: and added the ``wheelhouse`` section.  Version 3 turned that section's
#: ``python`` into a list: a wheelhouse is built for every interpreter the
#: package supports, not just the exporting one.  Version 4 added
#: ``generated``: every file the export wrote, so that an upgrade
#: (:mod:`.package_upgrade`) knows which files are the generator's to replace
#: or remove and which are the package author's own.
MANIFEST_FORMAT_VERSION = 4

#: Where an exported package keeps its manifest, relative to the package.
MANIFEST_PATH = "scenario/manifest.yaml"

#: Where an exported package's upgrade workflow goes: the
#: upgrade-scenario-package action, on a schedule (templates/upgrade_workflow.yml.jinja).
UPGRADE_WORKFLOW_PATH = ".github/workflows/upgrade-scenario-package.yml"

#: Directory holding the ``*.jinja`` templates for a generated package.
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

#: Version a generated package declares.  The wheelhouse writes it into its
#: ``requirements.txt``, so the two are the same literal or that file names a
#: wheel the directory does not hold.
PACKAGE_VERSION = "0.1.0"

#: The machines a generated package installs on, all of them Linux: the ones
#: the framework's CARLA client (``typesafe-carla``) ships wheels for, and so
#: the only ones the framework runs on.  ``uv.lock`` is required to install on
#: each of them -- see :func:`_required_environments`.
_REQUIRED_MACHINES: tuple[str, ...] = ("x86_64", "aarch64")

_LOCK_TIMEOUT_SECONDS = 900
_TEST_TIMEOUT_SECONDS = 900


@dataclass(frozen=True)
class Place:
    """Where a package is on GitHub, and the scenarios of the packages in
    folders below it."""

    repository: str
    below: tuple[ScenarioRow, ...] = ()


class PackageExportError(RuntimeError):
    """Raised when a package could not be exported completely.

    Attributes:
        log: Captured tool output, when the failure came from ``uv``.
    """

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log


@dataclass
class ExportResult:
    """What an export produced.

    Attributes:
        root: The generated package directory.
        manifest: The manifest that was written.
        pin: How the framework was pinned.
        locked: Whether ``uv.lock`` was generated.
        verified: Whether ``uv sync --locked`` succeeded against it.
        tests_run: Whether the package's own tests were run at all.
        tested: Whether the package's own tests were run and passed.  With
            ``tests_run`` this tells "failed" (run, not passed) from "not run".
        wheelhouse: The pip-installable wheelhouse built from the lock, when
            one was asked for and could be built.
        warnings: Reproducibility caveats worth showing the user.
        log: Combined output of the tools that ran.
    """

    root: Path
    manifest: dict[str, Any]
    pin: Pin
    locked: bool = False
    verified: bool = False
    tests_run: bool = False
    tested: bool = False
    wheelhouse: Optional[Wheelhouse] = None
    warnings: list[str] = field(default_factory=list)
    log: str = ""


# ---------------------------------------------------------------------------
# Naming
# ---------------------------------------------------------------------------


def package_names(document: ScenarioDocument) -> dict[str, str]:
    """Return the naming variants a package exported from *document* needs.

    :func:`.package_names.names_for_id` of ``document.id``; raises
    ``ValueError`` for an id whose package would be the framework's own, or
    that names a built-in scenario, which
    :func:`.validator.validate_document` reports as an error first.  The
    package is always ``<id>_scenario``, even for an id already ending in
    ``_scenario`` (#1358); :func:`export_package` refuses the ids
    :func:`.package_names.scenario_id_problem` flags, whose package would be
    another id's.
    """
    return names_for_id(document.id)


# ---------------------------------------------------------------------------
# Environment probing
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _requires_python() -> str:
    """Return the framework's own ``requires-python``, or a safe fallback.

    Installed metadata cannot change while the process runs, so this is read
    from disk once however many packages get exported.
    """
    from importlib import metadata  # noqa: PLC0415

    try:
        value = metadata.metadata("autoware-carla-scenario")["Requires-Python"]
    except (metadata.PackageNotFoundError, KeyError):  # pragma: no cover
        value = None
    if value:
        return str(value)
    major, minor = sys.version_info[:2]
    return f">={major}.{minor},<{major}.{minor + 1}"


#: The interpreter an export records, when it is not this one: an export
#: from a lock template records the one that locked the template.
_RECORDED_PYTHON: ContextVar[Optional[str]] = ContextVar(
    "_RECORDED_PYTHON", default=None
)


def _python_version() -> str:
    """Return the exporting interpreter's exact version, e.g. ``3.10.20``
    (the template's, for an export from a lock template)."""
    import platform  # noqa: PLC0415

    return _RECORDED_PYTHON.get() or platform.python_version()


def _required_environments() -> list[str]:
    """Return the ``[tool.uv] required-environments`` of a generated package.

    One marker per machine of :data:`_REQUIRED_MACHINES` and interpreter the
    package's ``requires-python`` admits -- the interpreters its wheelhouse is
    resolved for (:func:`.wheelhouse.supported_pythons`).  A universal lock
    only promises that *some* environment can install each version it picks;
    listed here, every one of these must have a wheel or a source distribution
    for it, so a release published with wheels for one interpreter and no
    sdist is passed over instead of locked, and ``uv sync --locked`` and the
    wheelhouse build cannot fail on it.  Falls back to the exporting
    interpreter alone, as the wheelhouse does, when ``requires-python`` admits
    none of the tested ones.
    """
    pythons = pythons_admitted_by(_requires_python())
    if not pythons:
        pythons = [".".join(_python_version().split(".")[:2])]
    return [
        f"sys_platform == 'linux' and platform_machine == '{machine}'"
        f" and python_version == '{python}'"
        for machine in _REQUIRED_MACHINES
        for python in pythons
    ]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _render_source_entry(pin: Pin) -> str:
    """Return the inline ``[tool.uv.sources]`` body for *pin*, or an empty string."""
    source = pin.uv_source()
    if source is None:
        return ""
    parts = []
    for key, value in source.items():
        if isinstance(value, bool):
            parts.append(f"{key} = {str(value).lower()}")
        else:
            parts.append(f"{key} = {toml_string(str(value))}")
    return ", ".join(parts)


def _template_context(
    document: ScenarioDocument,
    names: dict[str, str],
    pin: Pin,
    uv_version: Optional[str],
    warnings: list[str],
    generated_at: Optional[str] = None,
    upgrade_workflow: bool = False,
    place: Optional[Place] = None,
) -> dict[str, Any]:
    """What the package's templates are rendered with."""
    if generated_at is None:
        generated_at = utc_timestamp()
    # The template takes a list; the framework is the only pinned distribution.
    pins = [pin]
    sources = [(p.distribution, _render_source_entry(p)) for p in pins]

    context: dict[str, Any] = {
        **names,
        "description": document.description
        or f"{document.title} scenario, authored with the Scenario Editor.",
        "package_version": PACKAGE_VERSION,
        "requires_python": _requires_python(),
        "requirements": [p.requirement() for p in pins],
        "sources": [(name, body) for name, body in sources if body],
        "pin_summaries": [(p.distribution, _pin_summary(p)) for p in pins],
        "pin_note": _pin_note(pin),
        "uv_required_version": uv_version,
        "required_environments": _required_environments(),
        "uv_pin_summary": (
            f"`{uv_version}` (`tool.uv.required-version`)"
            if uv_version
            else "not recorded -- uv version could not be determined at export time"
        ),
        "python_version": _python_version(),
        "map_group": run_map_group(document),
        "own_map_group": own_map_group(document) is not None,
        "generated_at": generated_at,
        # Every authored action, disabled ones included: the generated test adds
        # `compiled.actions` and `compiled.disabled_actions` (#2845).
        "action_count": len(document.actions),
        "pass_count": len(document.assertions.pass_conditions),
        "fail_count": len(document.assertions.fail_conditions),
        "invalid_count": len(document.assertions.invalid_conditions),
        "warnings": warnings,
        "upgrade_workflow": UPGRADE_WORKFLOW_PATH if upgrade_workflow else None,
        "editor_url": EDITOR_URL,
        "scenario_table": None,
        "editor_link": None,
    }
    if place is not None:
        own = ScenarioRow(title=document.title, id=names["scenario_id"])
        context["scenario_table"] = render_table(place.repository, [own, *place.below])
        context["editor_link"] = editor_link(place.repository)
    return context


def _write_readme(
    root: Path,
    document: ScenarioDocument,
    names: dict[str, str],
    pin: Pin,
    uv_version: Optional[str],
    warnings: list[str],
    generated_at: str,
    upgrade_workflow: bool = False,
    place: Optional[Place] = None,
) -> None:
    """Render the package's ``README.md`` with the caveats in *warnings*.

    :func:`export_package` renders it again once the self check and the
    wheelhouse step have added theirs, so that its caveats are the manifest's
    ``notes`` (#2733), and its time is the manifest's ``generated_at``.
    """
    env = code_environment(TEMPLATES_DIR)
    context = _template_context(
        document,
        names,
        pin,
        uv_version,
        warnings,
        generated_at,
        upgrade_workflow,
        place,
    )
    (root / "README.md").write_text(
        env.get_template("README.md.jinja").render(**context), encoding="utf-8"
    )


def _upgrade_cron(scenario_id: str) -> str:
    """A weekly schedule for the upgrade workflow, at a time of its own per
    scenario (so the packages of one organisation do not all run at once,
    and none on the hour, when GitHub's scheduler is busiest)."""
    spread = zlib.crc32(scenario_id.encode("utf-8"))
    minute = 1 + spread % 58
    hour = (spread // 58) % 24
    weekday = 1 + (spread // (58 * 24)) % 5
    return f"{minute} {hour} * * {weekday}"


def _write_package_tree(
    root: Path,
    document: ScenarioDocument,
    names: dict[str, str],
    pin: Pin,
    uv_version: Optional[str],
    warnings: list[str],
    upgrade_workflow: bool = True,
) -> dict[str, str]:
    """Render every file of the package under *root*.  Returns the file map.

    *upgrade_workflow* adds the workflow that upgrades the package on a
    schedule (:data:`UPGRADE_WORKFLOW_PATH`), for a package pinned to a
    release: the action it runs is that release's.
    """
    env = code_environment(TEMPLATES_DIR)
    package_name = names["package_name"]
    scenario_id = names["scenario_id"]
    with_workflow = upgrade_workflow and pin.kind == "version" and bool(pin.version)
    context = _template_context(
        document, names, pin, uv_version, warnings, upgrade_workflow=with_workflow
    )

    files = {
        "pyproject.toml.jinja": "pyproject.toml",
        "README.md.jinja": "README.md",
        "package_init.py.jinja": f"src/{package_name}/__init__.py",
        "package_scenario.py.jinja": f"src/{package_name}/scenario.py",
        # Never ``test_scenario.py``: the package is ``<id>_scenario``, so the
        # id ``test`` would name the test module like the package, which
        # pytest's prepend import mode then shadows (#3143). ``test_package``
        # cannot end in ``_scenario``, whatever the id.
        "package_test.py.jinja": "tests/test_package.py",
    }
    for template_name, relative in files.items():
        out_path = root / relative
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            env.get_template(template_name).render(**context), encoding="utf-8"
        )

    (root / ".python-version").write_text(f"{_python_version()}\n", encoding="utf-8")
    (root / "src" / package_name / "py.typed").write_text("", encoding="utf-8")

    # Inside the module, not beside it: everything under ``src/<package>/``
    # reaches the wheel, and an installed scenario has no project directory
    # left to read a document out of.
    document_rel = f"src/{package_name}/document.yaml"
    hydra_rel = f"src/{package_name}/conf/scenario/{scenario_id}.yaml"

    document_path = root / document_rel
    document_path.parent.mkdir(parents=True, exist_ok=True)
    document_path.write_text(dump_document_yaml(document), encoding="utf-8")

    hydra_path = root / hydra_rel
    hydra_path.parent.mkdir(parents=True, exist_ok=True)
    hydra_path.write_text(dump_scenario_config(document), encoding="utf-8")

    # A map named by source or directory is no built-in group's: the package
    # carries the group that selects it (hydra_config's module docstring).
    map_files: dict[str, str] = {}
    map_config = dump_map_group_config(document)
    if map_config is not None:
        map_rel = f"src/{package_name}/conf/map/{run_map_group(document)}.yaml"
        map_path = root / map_rel
        map_path.parent.mkdir(parents=True, exist_ok=True)
        map_path.write_text(map_config, encoding="utf-8")
        map_files["map_config"] = map_rel

    if with_workflow:
        workflow_path = root / UPGRADE_WORKFLOW_PATH
        workflow_path.parent.mkdir(parents=True, exist_ok=True)
        workflow_path.write_text(
            env.get_template("upgrade_workflow.yml.jinja").render(
                framework_version=pin.version,
                upgrade_cron=_upgrade_cron(scenario_id),
            ),
            encoding="utf-8",
        )
        map_files["upgrade_workflow"] = UPGRADE_WORKFLOW_PATH

    (root / ".gitignore").write_text(
        "# uv.lock is intentionally tracked: it is what makes this package\n"
        "# reproducible. Everything below is build output.\n"
        ".venv/\n"
        "__pycache__/\n"
        "*.egg-info/\n"
        "dist/\n"
        "outputs/\n"
        "multirun/\n",
        encoding="utf-8",
    )

    return {
        "document": document_rel,
        "hydra_config": hydra_rel,
        "manifest": MANIFEST_PATH,
        "lockfile": "uv.lock",
        "python_version": ".python-version",
        **map_files,
    }


def _build_manifest(
    document: ScenarioDocument,
    names: dict[str, str],
    pin: Pin,
    uv_version: Optional[str],
    files: dict[str, str],
    wheelhouse: Optional[Wheelhouse],
    warnings: list[str],
    generated: list[str],
    upgrade_workflow: bool = True,
    place: Optional[Place] = None,
) -> dict[str, Any]:
    """Return the machine-readable manifest for the exported package.

    Every value here was actually observed at export time.  Anything that could
    not be determined is recorded as ``null`` with a note, never guessed.
    """
    runtime: dict[str, Any] = {
        "python": _python_version(),
        "uv": uv_version,
        "requires_python": _requires_python(),
    }
    notes = list(warnings)
    if uv_version is None:
        notes.append(
            "The uv version was not recorded: uv could not be interrogated at "
            "export time, so no required-version was written."
        )

    return {
        "format_version": MANIFEST_FORMAT_VERSION,
        "scenario": {
            "id": names["scenario_id"],
            "title": document.title,
            "document_version": document.version,
            "package": names["distribution_name"],
        },
        "runtime": runtime,
        "wheelhouse": (
            {
                "directory": wheelhouse.root.name,
                "install": (
                    f"pip install --no-index --find-links {wheelhouse.root.name} "
                    f"{wheelhouse.distribution}"
                ),
                "wheels": len(wheelhouse.wheels),
                "python": list(wheelhouse.python_tags),
            }
            if wheelhouse is not None
            else None
        ),
        "autoware_carla_scenario": pin.manifest(),
        "dependencies": {pin.distribution: pin.manifest()},
        "generated_by": {
            "editor_version": _installed_version(),
            "generated_at": utc_timestamp(),
        },
        "files": files,
        "generated": generated,
        # Whether the export was asked for the upgrade workflow: an upgrade
        # keeps the choice (package_upgrade).
        "upgrade_workflow": upgrade_workflow,
        # Where the package is on GitHub, for the README's links; an upgrade
        # keeps it too.
        "repository": place.repository if place is not None else None,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# uv steps
# ---------------------------------------------------------------------------


def _run_uv(root: Path, *args: str, timeout: int) -> subprocess.CompletedProcess[str]:
    """Run ``uv`` inside *root* and return the completed process.

    Every failure leaves as a :class:`PackageExportError`, including a timeout.
    A `TimeoutExpired` travelling as itself would fly past the handlers that
    roll an export back -- and the one around the final lock check runs after
    both directories are already in place, so what it left behind was a
    finished-looking export that also blocked the next one.

    Raises:
        PackageExportError: If uv is not installed, cannot be started, or does
            not finish in *timeout* seconds.
    """
    try:
        return run_uv(root, *args, timeout=timeout)
    except UvUnavailable as exc:
        raise PackageExportError(str(exc)) from exc
    except (subprocess.SubprocessError, OSError) as exc:
        raise PackageExportError(f"`uv {args[0]}` did not finish: {exc}") from exc


def _lock(root: Path) -> str:
    """Generate ``uv.lock``.

    Raises:
        PackageExportError: If locking fails or produces no lockfile.
    """
    result = _run_uv(root, "lock", timeout=_LOCK_TIMEOUT_SECONDS)
    log = f"$ uv lock\n{result.stdout}{result.stderr}\n"
    if result.returncode != 0:
        raise PackageExportError(
            "Dependency locking failed, so the exported package would not be "
            "reproducible. No package was written.",
            log=log,
        )
    if not (root / "uv.lock").is_file():
        raise PackageExportError(
            "uv lock reported success but produced no uv.lock.", log=log
        )
    return log


def _check_lock(root: Path) -> str:
    """Assert that ``uv.lock`` still matches ``pyproject.toml`` at *root*.

    Run after the package is moved into its final location: a path dependency
    is recorded in the lockfile *relative to the package*, so a move that
    changed the package's depth would silently invalidate a lockfile that was
    perfectly good where it was generated.

    Raises:
        PackageExportError: If the lockfile no longer matches.
    """
    result = _run_uv(root, "lock", "--check", timeout=_LOCK_TIMEOUT_SECONDS)
    log = f"$ uv lock --check\n{result.stdout}{result.stderr}\n"
    if result.returncode != 0:
        raise PackageExportError(
            "uv.lock does not match pyproject.toml in the exported package, so "
            "'uv sync --locked' would fail. No package was written.",
            log=log,
        )
    return log


def _verify_sync(root: Path) -> str:
    """Check that ``uv sync --locked`` succeeds against the generated lockfile.

    Raises:
        PackageExportError: If the sync fails.
    """
    result = _run_uv(root, "sync", "--locked", timeout=_LOCK_TIMEOUT_SECONDS)
    log = f"$ uv sync --locked\n{result.stdout}{result.stderr}\n"
    if result.returncode != 0:
        raise PackageExportError(
            "'uv sync --locked' failed in the exported package, so it is not "
            "reproducible. No package was written.",
            log=log,
        )
    return log


def _run_tests(root: Path) -> tuple[bool, str]:
    """Run the generated package's own tests.  Returns ``(passed, log)``."""
    result = _run_uv(
        root, "run", "--locked", "pytest", "-q", timeout=_TEST_TIMEOUT_SECONDS
    )
    log = f"$ uv run --locked pytest -q\n{result.stdout}{result.stderr}\n"
    return result.returncode == 0, log


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


#: Machine-specific build output that verification leaves behind and that must
#: not travel with the package.
_BUILD_OUTPUT_DIRS = (".venv", ".pytest_cache", ".ruff_cache", "__pycache__")


def _strip_build_output(root: Path) -> None:
    """Delete everything the lock/verify/test steps generated inside *root*.

    The walk is materialised before anything is deleted: ``rglob`` is lazy, so
    removing a directory while iterating would have it try to descend into a
    path that no longer exists.
    """
    doomed = [
        path
        for path in list(root.rglob("*"))
        if path.is_dir()
        and (path.name in _BUILD_OUTPUT_DIRS or path.suffix == ".egg-info")
    ]
    for path in doomed:
        shutil.rmtree(path, ignore_errors=True)


def _generated_files(root: Path, files: dict[str, str]) -> list[str]:
    """Every file of the package under *root* the export writes, as sorted
    POSIX paths relative to it: what is there once the build output is
    stripped, plus the README and the manifest, written last."""
    found = {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    }
    found.update(("README.md", files["manifest"]))
    return sorted(found)


def _self_check(
    staging: Path,
    *,
    lock: bool,
    verify: bool,
    run_tests: bool,
    warnings: list[str],
) -> tuple[tuple[bool, bool, bool, bool], str]:
    """Lock, sync and test the staged package.

    Each step gates the next: there is nothing to sync without a lockfile, and
    nothing to test without a synced environment.  Returns
    ``((locked, verified, tests_run, tested), log)`` and appends to *warnings*
    whenever a step is skipped or a test run fails -- a package that is not
    reproducible must not come back looking finished.  A skipped lock implies
    the rest are skipped, and its one warning says so.
    """
    if not lock:
        warnings.append(
            "Dependency locking was skipped: this package has no uv.lock "
            "and is not reproducible."
        )
        return (False, False, False, False), ""

    log = _lock(staging)
    if not verify:
        warnings.append(
            "'uv sync --locked' was skipped: nothing checked that this package's "
            "uv.lock installs, and its own tests were not run."
        )
        return (True, False, False, False), log

    log += _verify_sync(staging)
    if not run_tests:
        warnings.append(
            "The generated package's own tests were skipped: nothing checked "
            "that its scenario runs against the locked environment."
        )
        return (True, True, False, False), log

    passed, test_log = _run_tests(staging)
    log += test_log
    if not passed:
        warnings.append("The generated package's own tests failed; see the export log.")
    return (True, True, True, passed), log


def _wheelhouse_manifest(
    manifest: dict[str, Any], wheelhouse: Wheelhouse
) -> dict[str, Any]:
    """Return *manifest* with its file map rewritten for the wheelhouse.

    The map in the package's own manifest is relative to the package, and the
    package is a build input the editor deletes.  Whoever reads the copy that
    travels is standing in the wheelhouse, where none of those paths resolve --
    the manifest is at the root, and the document and Hydra config are inside
    the scenario's own wheel rather than files of their own.  Its list of
    generated files is the package's, so it is left out.
    """
    prefix = wheelhouse.distribution.replace("-", "_")
    wheel = next(
        (name for name in wheelhouse.wheels if name.startswith(f"{prefix}-")), None
    )
    travelling = dict(manifest)
    travelling["files"] = {
        "manifest": "manifest.yaml",
        "requirements": "requirements.txt",
        "readme": "README.md",
        # Holds the document and the Hydra config, which is what makes an
        # installed scenario self-contained.
        "scenario_wheel": wheel,
    }
    # The package's files, which the wheelhouse does not hold.
    travelling.pop("generated", None)
    return travelling


def _build_wheelhouse(
    staging: Path,
    destination: Path,
    document: ScenarioDocument,
    names: dict[str, str],
) -> Wheelhouse:
    """Build the package's wheelhouse.

    Raises:
        PackageExportError: If it could not be built.  A scenario that cannot
            be installed where it runs is not an export anyone can use, so this
            fails the whole thing rather than coming back half-done.
    """
    run = f"scenario scenario={names['scenario_id']} map={run_map_group(document)}"
    try:
        return build_wheelhouse(
            staging,
            destination,
            distribution=names["distribution_name"],
            version=PACKAGE_VERSION,
            run_command=run,
        )
    except WheelhouseError as exc:
        raise PackageExportError(
            f"The wheelhouse could not be built: {exc}", log=exc.log
        ) from exc


def _occupied(path: Path) -> bool:
    """Whether anything, a dangling symlink included, is at *path* (#3664).

    ``exists()`` follows a symlink, so a dangling one reads as free; as
    ``scaffold.placement._occupied``.
    """
    return path.exists() or path.is_symlink()


def _put_in_place(
    parent: Path,
    target: Path,
    wheelhouse_target: Path,
    staging: Path,
    wheelhouse_staging: Optional[Path],
    *,
    check_lock: bool,
) -> str:
    """Move a staged export to *target* (and its wheelhouse, if it has one,
    to *wheelhouse_target*), replacing what an earlier export left there,
    and check its lock (:func:`_check_lock`) when *check_lock*.  Returns the
    check's log.

    All or nothing (#2579): what is there already is moved aside, into a
    directory in *parent* (a rename on the same filesystem), not removed, and
    is removed only once the new export is in place and its lock checked.  On
    any exception on the way -- a lock that does not sync, an ``OSError``
    while moving -- what this export put in place is removed and the earlier
    export moved back, so a failed re-export leaves the previous one as it
    was.  A previous wheelhouse is not kept beside a new export that has
    none: it would sit stale wheels next to a manifest that says the package
    has no wheelhouse at all.
    """
    backup: Optional[Path] = None
    #: Paths whose earlier content is out of the way (moved aside, or there
    #: was none): whatever is found there on a rollback is this export's.
    cleared: list[Path] = []
    #: (where it was, where it is now) for each earlier directory moved aside.
    moved_aside: list[tuple[Path, Path]] = []
    log = ""
    try:
        for existing in (target, wheelhouse_target):
            # A symlink is moved aside as itself, dangling or not (#3664):
            # rename never follows it, and shutil.move cannot replace it.
            if _occupied(existing):
                if backup is None:
                    backup = Path(
                        tempfile.mkdtemp(
                            prefix=f".{target.name}.previous-", dir=str(parent)
                        )
                    )
                aside = backup / existing.name
                existing.rename(aside)
                moved_aside.append((existing, aside))
            cleared.append(existing)
        shutil.move(str(staging), str(target))
        if wheelhouse_staging is not None:
            shutil.move(str(wheelhouse_staging), str(wheelhouse_target))
        if check_lock:
            log += _check_lock(target)
    except BaseException:
        for path in cleared:
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
        restored = True
        for original, aside in moved_aside:
            try:
                aside.rename(original)
            except OSError:
                restored = False
                logger.exception(
                    "Could not move the previous export back to %s; it is "
                    "kept in %s",
                    original,
                    backup,
                )
        if backup is not None and restored:
            shutil.rmtree(backup, ignore_errors=True)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)
    return log


def _pin_from_manifest(entry: dict[str, Any]) -> Pin:
    kind = entry.get("source")
    if kind not in ("version", "git"):
        raise PackageExportError(
            f"the lock template pins the framework by {kind!r}, which does not "
            "travel to another machine"
        )
    return Pin(
        kind=kind,
        version=entry.get("version"),
        repository=entry.get("repository"),
        commit=entry.get("commit"),
        subdirectory=entry.get("subdirectory"),
    )


def _export_from_template(
    document: ScenarioDocument,
    names: dict[str, str],
    report: Any,
    template: LockTemplate,
    parent: Path,
    target: Path,
    wheelhouse_target: Path,
    upgrade_workflow: bool = True,
    place: Optional[Place] = None,
) -> ExportResult:
    """:func:`export_package` with a *template* (its *lock_template*).

    The staged package replaces what an earlier export left at *target* as
    the uv path's does (:func:`_put_in_place`, #3847): all or nothing, a
    symlink there moved aside as itself, and a wheelhouse an earlier export
    left at *wheelhouse_target* removed, since this one builds none.
    :func:`export_package` has already refused an occupied target without
    *force*.
    """
    from .package_lock import LockTemplateError, relock  # noqa: PLC0415

    installed = _installed_version()
    if template.framework_version != installed:
        raise PackageExportError(
            f"the lock template is {template.framework_version}'s, and this "
            f"framework is {installed}: a package is locked with its own "
            "release's template"
        )
    pin = _pin_from_manifest(template.pin)
    try:
        lock_text = relock(template, names["distribution_name"])
    except LockTemplateError as exc:
        raise PackageExportError(str(exc)) from exc
    warnings = [f"{i.path}: {i.message}" for i in report.warnings]
    warnings.append(
        "Locked from the release's lock template, without uv (the Scenario "
        "Editor): run `uv sync --locked` and the package's tests to check it, "
        "and `scenario-document export` for a wheelhouse."
    )
    parent.mkdir(parents=True, exist_ok=True)
    staging = make_staging_dir(parent, f".{names['package_name']}.export-")
    try:
        files = _write_package_tree(
            staging, document, names, pin, template.uv, warnings, upgrade_workflow
        )
        (staging / "uv.lock").write_text(lock_text, encoding="utf-8")
        manifest = _build_manifest(
            document,
            names,
            pin,
            template.uv,
            files,
            None,
            warnings,
            _generated_files(staging, files),
            upgrade_workflow,
            place,
        )
        _write_readme(
            staging,
            document,
            names,
            pin,
            template.uv,
            list(manifest["notes"]),
            manifest["generated_by"]["generated_at"],
            "upgrade_workflow" in files,
            place,
        )
        manifest_path = staging / files["manifest"]
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(dump_yaml(manifest), encoding="utf-8")
        _put_in_place(
            parent, target, wheelhouse_target, staging, None, check_lock=False
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return ExportResult(
        root=target,
        manifest=manifest,
        pin=pin,
        locked=True,
        verified=False,
        tests_run=False,
        tested=False,
        wheelhouse=None,
        warnings=warnings,
        log="",
    )


def export_package(
    document: ScenarioDocument,
    destination: str | Path,
    *,
    dev_mode: bool = False,
    lock: bool = True,
    verify: bool = True,
    run_tests: bool = True,
    pin_uv_version: bool = True,
    force: bool = False,
    lock_template: Optional[LockTemplate] = None,
    upgrade_workflow: bool = True,
    repository: Optional[str] = None,
    scenarios_below: Sequence[ScenarioRow] = (),
) -> ExportResult:
    """Export *document* as a reproducible Scenario Package under *destination*.

    Args:
        document: The scenario to export.
        destination: Parent directory.  Two directories are created inside it,
            both named after the scenario: the package, and -- whenever the
            package was locked -- the wheelhouse built from it.  The wheelhouse
            is a peer rather than a member: the package is meant to be
            committed and 160 MB of wheels are not.
        dev_mode: Allow a local-path dependency on the framework.  The result is
            not portable and says so in its manifest.
        lock: Generate ``uv.lock``.  Turning this off produces a package that is
            explicitly *not* reproducible and is only useful for tests.
        verify: Run ``uv sync --locked`` against the generated lockfile.
        run_tests: Run the generated package's own tests after syncing.  A test
            failure is reported as a warning, not an export failure -- the
            dependency graph is what an export guarantees.
        pin_uv_version: Write ``[tool.uv] required-version`` when the uv version
            could be determined.
        force: Replace existing directories of the same names.
        lock_template: Lock without uv, from this release's lock template
            (:mod:`.package_lock`), as the Scenario Editor does in the
            browser: the framework is pinned, and the interpreter and uv
            versions recorded, as the template's, and the lock is the
            template's renamed.  Nothing is verified or tested and no
            wheelhouse is built (*verify* and *run_tests* are ignored): there
            is no uv to do it with.
        upgrade_workflow: Add the GitHub workflow that upgrades the package
            to each new release in a pull request
            (``.github/workflows/upgrade-scenario-package.yml``, running the
            framework's ``upgrade-scenario-package`` action), for a package
            pinned to a release.  The manifest records the choice, which an
            upgrade keeps.
        repository: Where the package will be on GitHub: ``owner/name``, or
            the URL of its folder.  The README then has a table of the
            scenarios with a link that opens each in the published Scenario
            Editor.  Recorded in the manifest, which an upgrade keeps.
        scenarios_below: The scenarios of other packages in folders below
            this one, for that table (an upgrade finds them).

    Returns:
        An :class:`ExportResult` describing what was produced.

    Raises:
        PackageExportError: If the document is invalid, its id cannot name a
            package of its own (``scenario_id_problem``), *repository* is not
            on GitHub, the framework cannot be
            pinned immutably, the destination is occupied, or locking or
            verification failed.  Nothing this export made is left at
            *destination* in that case, and with *force* what an earlier
            export left there is as it was (:func:`_put_in_place`).
    """
    report = validate_document(document)
    if not report.ok:
        detail = "; ".join(f"{i.path}: {i.message}" for i in report.errors)
        raise PackageExportError(f"Cannot export an invalid scenario: {detail}")
    # Only a warning to validate_document, which also gates every run.
    id_problem = scenario_id_problem(document.id)
    if id_problem is not None:
        raise PackageExportError(f"Cannot export this scenario: {id_problem}")

    place: Optional[Place] = None
    if repository is not None:
        try:
            place = Place(normalize_repository(repository), tuple(scenarios_below))
        except ValueError as exc:
            raise PackageExportError(f"Cannot export this scenario: {exc}") from exc

    names = package_names(document)
    parent = Path(destination).expanduser().resolve()
    target = parent / names["package_name"]
    wheelhouse_target = parent / f"{names['package_name']}_wheelhouse"
    for occupied in (target, wheelhouse_target):
        if not _occupied(occupied):
            continue
        # An exported package is updated in place by `upgrade`, which keeps
        # what the export did not write; force replaces the whole directory
        # (#4189).
        exported = occupied.is_dir() and _occupied(occupied / MANIFEST_PATH)
        upgrade_hint = (
            f"`scenario-document upgrade {occupied}` updates its generated "
            "files and keeps everything else. "
            if exported
            else ""
        )
        if not force:
            raise PackageExportError(
                f"{occupied} already exists. {upgrade_hint}Choose another "
                "destination or export with force to replace it."
            )
        # A dangling symlink is replaced as a directory is; one that resolves
        # must resolve to a directory.
        if occupied.exists() and not occupied.is_dir():
            raise PackageExportError(f"{occupied} exists and is not a directory.")
        # Force replaces the whole directory: in a Git work tree that would
        # delete its history, its CI workflows and the author's own files
        # with it (#4189).  A symlink is replaced as itself, never what it
        # points at (#3664), so only a real directory is looked into.
        if not occupied.is_symlink() and _occupied(occupied / ".git"):
            raise PackageExportError(
                f"{occupied} is a Git work tree; export with force would "
                "delete it, .git included. To update an exported package, "
                f"run `scenario-document upgrade {occupied}`, which keeps "
                "everything the export did not write; to export it anew, "
                "choose another destination."
            )

    if lock_template is not None:
        token = _RECORDED_PYTHON.set(lock_template.python)
        try:
            return _export_from_template(
                document,
                names,
                report,
                lock_template,
                parent,
                target,
                wheelhouse_target,
                upgrade_workflow,
                place,
            )
        finally:
            _RECORDED_PYTHON.reset(token)

    try:
        pin = resolve_framework_pin(dev_mode=dev_mode)
    except PinResolutionError as exc:
        raise PackageExportError(str(exc)) from exc

    warnings = list(pin.warnings)
    warnings.extend(f"{i.path}: {i.message}" for i in report.warnings)

    uv_version = _uv_version() if pin_uv_version else None

    parent.mkdir(parents=True, exist_ok=True)
    # The staging directory is a *sibling* of the target, not a directory
    # inside one: a path dependency is locked relative to the package, so
    # staging one level deeper and then moving would leave a lockfile whose
    # relative paths no longer resolve.  So a scaffold's holder directory
    # (scaffold.generator) cannot be used here; both are made with a plain
    # mkdir instead (atomic_file.make_staging_dir), with the umask's mode
    # (#2582).
    staging = make_staging_dir(parent, f".{names['package_name']}.export-")
    try:
        wheelhouse_staging = make_staging_dir(
            parent, f".{names['package_name']}_wheelhouse.-"
        )
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    log = ""
    built: Optional[Wheelhouse] = None
    try:
        files = _write_package_tree(
            staging, document, names, pin, uv_version, warnings, upgrade_workflow
        )

        checks, check_log = _self_check(
            staging, lock=lock, verify=verify, run_tests=run_tests, warnings=warnings
        )
        locked, verified, tests_run, tested = checks
        log += check_log
        if not locked:
            # The manifest records only what was observed: without a lock
            # there is no uv.lock in the package to point at.
            files.pop("lockfile", None)

        # A wheelhouse *is* the lockfile resolved into wheels, so there is one
        # exactly when there is a lock -- which is the only reason an export
        # ever comes back without one.
        if locked:
            built = _build_wheelhouse(staging, wheelhouse_staging, document, names)
            log += built.log
            # Named for where it is about to be moved: the manifest below
            # records the directory a reader will actually find, not the
            # temporary one it was assembled in.
            built = replace(built, root=wheelhouse_target)
        else:
            warnings.append(
                "No wheelhouse was built: it is the lockfile resolved into "
                "wheels, and this package was exported without a lock."
            )

        _strip_build_output(staging)
        manifest = _build_manifest(
            document,
            names,
            pin,
            uv_version,
            files,
            built,
            warnings,
            _generated_files(staging, files),
            upgrade_workflow,
            place,
        )
        # Rendered first with only the caveats known before the self check;
        # again now that every step has added its own.
        _write_readme(
            staging,
            document,
            names,
            pin,
            uv_version,
            list(manifest["notes"]),
            manifest["generated_by"]["generated_at"],
            "upgrade_workflow" in files,
            place,
        )
        manifest_path = staging / files["manifest"]
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            dump_yaml(manifest),
            encoding="utf-8",
        )
        if built is not None:
            # The wheelhouse is the half that leaves the machine -- the editor
            # zips it and deletes the rest -- so the provenance travels with
            # it: which commit the framework came from, which interpreter
            # resolved the wheels, and what the export warned about. Its file
            # map is rewritten for where it is read from.
            (wheelhouse_staging / "manifest.yaml").write_text(
                dump_yaml(_wheelhouse_manifest(manifest, built)), encoding="utf-8"
            )

        log += _put_in_place(
            parent,
            target,
            wheelhouse_target,
            staging,
            wheelhouse_staging if built is not None else None,
            check_lock=locked,
        )
    except PackageExportError as exc:
        exc.log = f"{exc.log}\n{log}" if exc.log else log
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(wheelhouse_staging, ignore_errors=True)

    logger.info("Exported scenario package to %s", target)
    return ExportResult(
        root=target,
        manifest=manifest,
        pin=pin,
        locked=locked,
        verified=verified,
        tests_run=tests_run,
        tested=tested,
        wheelhouse=built,
        warnings=warnings,
        log=log,
    )
