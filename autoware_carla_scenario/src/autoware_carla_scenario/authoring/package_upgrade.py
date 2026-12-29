"""Upgrade an exported Scenario Package to the installed framework.

An exported package (:mod:`.package_export`) is generated from its document:
the document is the source, and every other file the export wrote -- the
Hydra config, ``scenario.py``, ``pyproject.toml``, ``uv.lock``, the
manifest -- follows from it and from the framework that exported it.  So a
package is upgraded mechanically, never by hand:

1. read its document (the manifest's ``files.document``, or the one
   ``src/<package>/document.yaml``) and bring it to the current document
   format (:mod:`.document_migrations`).  A document already in it is the
   author's, kept byte for byte -- comments and layout included -- and is
   written again only when a migration changed it;
2. export it again with *this* framework, into a scratch directory, with the
   same checks as any export (lock, ``uv sync --locked``, the package's own
   tests);
3. put each file the new export wrote into the package, and remove the files
   the old export wrote that the new one no longer does -- all or nothing:
   every new file is written beside its target first, and only then are the
   targets replaced, each in one rename; when a write or a rename fails, the
   files already replaced or removed are put back (:func:`_apply`).

Files the export did not write -- a ``.git`` directory, a CI workflow, notes
of the author's own -- are left alone.  Which files the old export wrote is
the manifest's ``generated`` list (manifest format 4); a package exported
before it has only its ``files`` map, so a file an older generator wrote and
this one no longer does may be left behind, and the result says nothing was
removed for it.  A generated file the author edited is overwritten: commit
before upgrading, and read the diff.

The wheelhouse is not rebuilt in place: it is build output, next to the
package rather than in it.  ``scenario-document export`` builds a new one.

To upgrade to a given release rather than the installed one, run that release:
``uvx --from autoware-carla-scenario==X.Y.Z scenario-document upgrade PKG``.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional

import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError

from ..atomic_file import _scratch as _new_scratch
from .document_migrations import DocumentFormatError, document_format
from .models import DOCUMENT_FORMAT_VERSION, ScenarioDocument
from .package_export import MANIFEST_PATH, PackageExportError, export_package
from .persistence import load_yaml
from .scenario_table import detect_repository, nested_scenarios, table_of

if TYPE_CHECKING:
    from .package_lock import LockTemplate

__all__ = [
    "MANIFEST_PATH",
    "PackageUpgradeError",
    "UpgradeResult",
    "upgrade_package",
]


class PackageUpgradeError(RuntimeError):
    """The package cannot be upgraded; nothing in it was changed (unless the
    message says a file could not be put back)."""

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log


@dataclass
class UpgradeResult:
    """What :func:`upgrade_package` did (or, dry, would do).

    Attributes:
        root: The package.
        document_format: The document's format before and after.
        framework: The framework version that exported the package (``None``
            when its manifest does not say) and the one that upgraded it.
        added: Generated files the package did not have.
        updated: Generated files whose content changed.
        unchanged: Generated files already as the new export writes them.
        removed: Files the old export wrote and the new one does not.
        warnings: The new export's warnings.
        log: The tools' log.
    """

    root: Path
    document_format: tuple[int, int]
    framework: tuple[Optional[str], Optional[str]]
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    log: str = ""

    @property
    def changed(self) -> bool:
        """Whether the upgrade changes any file of the package."""
        return bool(self.added or self.updated or self.removed)


def _read_manifest(package: Path) -> Optional[dict[str, Any]]:
    path = package / MANIFEST_PATH
    if not path.is_file():
        return None
    try:
        manifest = load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PackageUpgradeError(f"{path} cannot be read: {exc}") from exc
    if not isinstance(manifest, dict):
        raise PackageUpgradeError(f"{path} is not a manifest mapping")
    return manifest


def _inside(package: Path, relative: object, what: str) -> Path:
    """*relative*, a path the manifest gives, resolved inside *package*."""
    if not isinstance(relative, str) or not relative:
        raise PackageUpgradeError(f"the manifest's {what} is not a path: {relative!r}")
    path = (package / relative).resolve()
    if not path.is_relative_to(package):
        raise PackageUpgradeError(
            f"the manifest's {what} ({relative}) is outside the package"
        )
    return path


def _document_path(package: Path, manifest: Optional[Mapping[str, Any]]) -> Path:
    files = manifest.get("files") if manifest is not None else None
    if isinstance(files, Mapping) and "document" in files:
        path = _inside(package, files["document"], "files.document")
        if not path.is_file():
            raise PackageUpgradeError(f"{path}, the package's document, is missing")
        return path
    found = sorted(package.glob("src/*/document.yaml"))
    if len(found) != 1:
        raise PackageUpgradeError(
            f"{package} is not an exported scenario package: it has no "
            f"{MANIFEST_PATH} naming its document, and "
            + (
                "no src/<package>/document.yaml"
                if not found
                else "more than one src/<package>/document.yaml"
            )
        )
    return found[0]


def _old_generated(manifest: Optional[Mapping[str, Any]]) -> set[str]:
    """The files the old export says it wrote: its ``generated`` list, or,
    from a manifest older than format 4, its ``files`` map."""
    if manifest is None:
        return set()
    generated = manifest.get("generated")
    if isinstance(generated, list):
        return {item for item in generated if isinstance(item, str)}
    files = manifest.get("files")
    if isinstance(files, Mapping):
        return {item for item in files.values() if isinstance(item, str)}
    return set()


def _framework_version(manifest: Optional[Mapping[str, Any]]) -> Optional[str]:
    if manifest is None:
        return None
    pin = manifest.get("autoware_carla_scenario")
    if isinstance(pin, Mapping):
        version = pin.get("version")
        if isinstance(version, str):
            return version
    generated_by = manifest.get("generated_by")
    if isinstance(generated_by, Mapping):
        version = generated_by.get("editor_version")
        if isinstance(version, str):
            return version
    return None


def _generated_at(manifest: Optional[Mapping[str, Any]]) -> Optional[bytes]:
    """When the export that wrote *manifest* ran, as the files spell it."""
    generated_by = manifest.get("generated_by") if manifest is not None else None
    if isinstance(generated_by, Mapping):
        stamp = generated_by.get("generated_at")
        if isinstance(stamp, str) and stamp:
            return stamp.encode("utf-8")
    return None


def _load_document(path: Path) -> tuple[ScenarioDocument, int, bytes]:
    """The document at *path*, the format it was written in, and its bytes."""
    try:
        written = path.read_bytes()
        raw = load_yaml(written.decode("utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PackageUpgradeError(f"{path} cannot be read: {exc}") from exc
    if not isinstance(raw, dict):
        raise PackageUpgradeError(f"{path} is not a scenario document mapping")
    try:
        found = document_format(raw)
        return ScenarioDocument.model_validate(raw), found, written
    except DocumentFormatError as exc:
        raise PackageUpgradeError(f"{path}: {exc}") from exc
    except ValidationError as exc:
        raise PackageUpgradeError(f"{path} is not a scenario document:\n{exc}") from exc


def _files_under(root: Path) -> dict[str, Path]:
    return {
        path.relative_to(root).as_posix(): path
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _backup_name(path: Path) -> Path:
    """A name for *path*'s backup beside it: hidden, unique, and short enough
    for the system whatever the length of *path*'s name (as
    :mod:`~autoware_carla_scenario.atomic_file` names its scratch files)."""
    return path.with_name(f".{path.name[:50]}.{uuid.uuid4().hex}.bak")


def _reason(exc: OSError) -> str:
    return exc.strerror or str(exc)


def _apply(writes: list[tuple[Path, Path, bytes]], removals: list[Path]) -> None:
    """Write each ``(target, source, data)`` of *writes* and remove each of
    *removals*, all or nothing.

    Every file is first written beside its target (a scratch file, given the
    target's permission bits, or the new export's *source*'s for a new file).
    Only then is each target set aside under a backup name and the scratch
    file renamed over it, and each removal set aside; the backups are deleted
    once every rename has succeeded.  When a write or a rename fails (or the
    upgrade is interrupted, Ctrl-C), the scratch files are removed, the
    targets already replaced get their backups back, and the directories
    made for new files are removed: the package is left as it was.

    Raises:
        PackageUpgradeError: A file could not be written or replaced; it says
            which, and whether the package was left as it was (it names any
            file that could not be put back, and where its old content is).
    """
    made: list[Path] = []
    staged: list[tuple[Path, Path]] = []
    #: (target, backup or None, whether the new file is in place)
    moved: list[tuple[Path, Optional[Path], bool]] = []
    current = Path()
    try:
        try:
            for target, source, data in writes:
                current = target
                missing = [parent for parent in target.parents if not parent.exists()]
                for parent in reversed(missing):
                    parent.mkdir()
                    made.append(parent)
                real = Path(os.path.realpath(target))
                # Created empty (O_EXCL) and registered before it is
                # written, so a write that fails half way is cleaned up too.
                scratch = Path(_new_scratch(str(real)))
                staged.append((real, scratch))
                scratch.write_bytes(data)
                shutil.copymode(real if real.is_file() else source, scratch)
            for real, scratch in staged:
                current = real
                backup: Optional[Path] = None
                if real.is_file():
                    backup = _backup_name(real)
                    os.replace(real, backup)
                moved.append((real, backup, False))
                os.replace(scratch, real)
                moved[-1] = (real, backup, True)
            for path in removals:
                current = path
                if path.is_file():
                    backup = _backup_name(path)
                    os.replace(path, backup)
                    moved.append((path, backup, False))
        except BaseException as exc:
            lost = _roll_back(moved, [scratch for _, scratch in staged], made)
            if not isinstance(exc, OSError):
                raise
            message = f"{current}: {_reason(exc)}"
            if lost:
                message += (
                    "; the package is partly upgraded, and these files could "
                    "not be put back: "
                    + ", ".join(
                        f"{path} (its old content is in {backup})"
                        if backup is not None
                        else f"{path} (new)"
                        for path, backup in lost
                    )
                )
            else:
                message += "; the package was left as it was"
            raise PackageUpgradeError(message) from exc
        for _, backup, _ in moved:
            if backup is not None:
                try:
                    backup.unlink(missing_ok=True)
                except OSError:
                    pass  # The upgrade is done; a stray backup is harmless.
    finally:
        for _, scratch in staged:
            try:
                scratch.unlink(missing_ok=True)
            except OSError:
                pass


def _roll_back(
    moved: list[tuple[Path, Optional[Path], bool]],
    scratches: list[Path],
    made: list[Path],
) -> list[tuple[Path, Optional[Path]]]:
    """Undo what :func:`_apply` did, last first; the files that could not be
    put back, each with the backup holding its old content (``None`` for a
    new file that could not be removed)."""
    lost: list[tuple[Path, Optional[Path]]] = []
    for scratch in scratches:
        try:
            scratch.unlink(missing_ok=True)
        except OSError:
            pass
    for target, backup, placed in reversed(moved):
        try:
            if backup is not None:
                # Over the new file, if it is in place: no moment without one.
                os.replace(backup, target)
            elif placed:
                target.unlink(missing_ok=True)
        except OSError:
            lost.append((target, backup))
    for directory in reversed(made):
        try:
            directory.rmdir()
        except OSError:
            pass
    return lost


def _table_changed(old: Path, new: Path) -> bool:
    """Whether the README's table of scenarios differs between two exports."""
    before, after = (
        table_of(path.read_text(encoding="utf-8", errors="replace"))
        if path.is_file()
        else None
        for path in (old / "README.md", new / "README.md")
    )
    return before != after


def upgrade_package(
    package: str | Path,
    *,
    dev_mode: bool = False,
    lock: bool = True,
    verify: bool = True,
    run_tests: bool = True,
    dry_run: bool = False,
    lock_template: Optional[LockTemplate] = None,
    upgrade_workflow: Optional[bool] = None,
    repository: Optional[str] = None,
) -> UpgradeResult:
    """Upgrade the exported package at *package* to this framework.

    Args:
        package: The package's directory (the one holding ``pyproject.toml``
            and ``scenario/manifest.yaml``).
        dev_mode, lock, verify, run_tests: As for
            :func:`~.package_export.export_package`, which re-exports it.
        dry_run: Export and compare, but change nothing in the package.
        lock_template: Re-export without uv, locking from this release's
            lock template (:mod:`.package_lock`), as the Scenario Editor
            upgrades a package in the browser.
        upgrade_workflow: Whether the package carries the workflow that
            upgrades it on a schedule
            (:data:`~.package_export.UPGRADE_WORKFLOW_PATH`).  ``None`` keeps
            what its manifest says, and adds it to a package exported before
            the manifest said (the export's default).
        repository: Where the package is on GitHub, for the README's table
            of scenarios (as for ``export_package``).  ``None`` keeps what
            its manifest says or, when that says nothing, takes it from the
            Git checkout the package is committed in.  The table lists the
            packages in folders below this one too.

    Raises:
        PackageUpgradeError: The package or its document cannot be read, the
            document is in a format newer than this framework reads, or the
            re-export failed, and the package is unchanged; or a file of
            the package cannot be read, written or removed, and the package
            is left as it was (the error says if a file could not be put
            back).
    """
    root = Path(package).expanduser().resolve()
    if not root.is_dir():
        raise PackageUpgradeError(f"{root} is not a directory")
    manifest = _read_manifest(root)
    document, found, written = _load_document(_document_path(root, manifest))
    old_generated = _old_generated(manifest)

    if repository is None:
        recorded = (manifest or {}).get("repository")
        repository = recorded if isinstance(recorded, str) else detect_repository(root)

    scratch = Path(tempfile.mkdtemp(prefix="scenario-upgrade-"))
    try:
        try:
            exported = export_package(
                document,
                scratch,
                dev_mode=dev_mode,
                lock=lock,
                verify=verify,
                run_tests=run_tests,
                lock_template=lock_template,
                upgrade_workflow=(
                    upgrade_workflow
                    if upgrade_workflow is not None
                    else (manifest or {}).get("upgrade_workflow") is not False
                ),
                repository=repository,
                scenarios_below=nested_scenarios(root) if repository else (),
            )
        except PackageExportError as exc:
            raise PackageUpgradeError(
                f"the package could not be exported again: {exc}", exc.log
            ) from exc
        if found == DOCUMENT_FORMAT_VERSION:
            # No migration changed the document: it is the author's source,
            # kept as written -- comments, flow style and all -- rather than
            # dumped again (#4142).  It reads as the document just exported
            # (the ids a load derives follow from the file alone, #4141), so
            # every other file still follows from it.
            relative = exported.manifest["files"]["document"]
            (exported.root / relative).write_bytes(written)
        new_files = _files_under(exported.root)
        result = UpgradeResult(
            root=root,
            document_format=(found, DOCUMENT_FORMAT_VERSION),
            framework=(
                _framework_version(manifest),
                _framework_version(exported.manifest),
            ),
            warnings=list(exported.warnings),
            log=exported.log,
        )
        # Every path is checked before anything is written: a manifest naming
        # a file outside the package leaves the package as it was.
        doomed = [
            (relative, _inside(root, relative, "generated file"))
            for relative in sorted(old_generated - new_files.keys())
        ]
        old_stamp = _generated_at(manifest)
        new_stamp = _generated_at(exported.manifest)
        writes: list[tuple[Path, Path, bytes]] = []
        for relative, source in new_files.items():
            target = root / relative
            data = source.read_bytes()
            try:
                old = target.read_bytes() if target.is_file() else None
            except OSError as exc:
                raise PackageUpgradeError(
                    f"{target} cannot be read: {_reason(exc)}"
                ) from exc
            if (
                old is not None
                and old_stamp is not None
                and new_stamp is not None
                and old == data.replace(new_stamp, old_stamp)
            ):
                # Differs only in when it was generated (the README and the
                # manifest say): not a change.
                result.unchanged.append(relative)
                continue
            if old is None:
                result.added.append(relative)
            elif old != data:
                result.updated.append(relative)
            else:
                result.unchanged.append(relative)
                continue
            writes.append((target, source, data))
        result.removed = [relative for relative, path in doomed if path.is_file()]
        # The README and the manifest describe the export -- when, how it was
        # locked, its wheelhouse -- not the package: when nothing else
        # changes, there is nothing to upgrade, and they are left as they are.
        # The README's table of scenarios is about the package, though.
        if (
            not result.removed
            and not _table_changed(root, exported.root)
            and not result.added
            and set(result.updated)
            <= {
                "README.md",
                MANIFEST_PATH,
            }
        ):
            result.unchanged.extend(result.updated)
            result.unchanged.sort()
            result.updated = []
            writes = []
        elif (
            result.updated == ["README.md"]
            and not (result.added or result.removed)
            and old_stamp is not None
            and new_stamp is not None
        ):
            # Its table alone: it keeps the time the manifest, left as it is,
            # says.
            writes = [(t, s, d.replace(new_stamp, old_stamp)) for t, s, d in writes]
        if not dry_run:
            _apply(writes, [path for _, path in doomed])
        return result
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
