"""Upgrade an exported Scenario Package to the installed framework.

An exported package (:mod:`.package_export`) is generated from its document:
the document is the source, and every other file the export wrote -- the
Hydra config, ``scenario.py``, ``pyproject.toml``, ``uv.lock``, the
manifest -- follows from it and from the framework that exported it.  So a
package is upgraded mechanically, never by hand:

1. read its document (the manifest's ``files.document``, or the one
   ``src/<package>/document.yaml``) and bring it to the current document
   format (:mod:`.document_migrations`);
2. export it again with *this* framework, into a scratch directory, with the
   same checks as any export (lock, ``uv sync --locked``, the package's own
   tests);
3. put each file the new export wrote into the package, and remove the files
   the old export wrote that the new one no longer does.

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

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional

import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError

from ..atomic_file import write_bytes_atomically
from .document_migrations import DocumentFormatError, document_format
from .models import DOCUMENT_FORMAT_VERSION, ScenarioDocument
from .package_export import PackageExportError, export_package
from .persistence import load_yaml

if TYPE_CHECKING:
    from .package_lock import LockTemplate

__all__ = [
    "MANIFEST_PATH",
    "PackageUpgradeError",
    "UpgradeResult",
    "upgrade_package",
]

#: Where an exported package keeps its manifest, relative to the package.
MANIFEST_PATH = "scenario/manifest.yaml"


class PackageUpgradeError(RuntimeError):
    """The package cannot be upgraded; nothing in it was changed."""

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


def _load_document(path: Path) -> tuple[ScenarioDocument, int]:
    try:
        raw = load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PackageUpgradeError(f"{path} cannot be read: {exc}") from exc
    if not isinstance(raw, dict):
        raise PackageUpgradeError(f"{path} is not a scenario document mapping")
    try:
        found = document_format(raw)
        return ScenarioDocument.model_validate(raw), found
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

    Raises:
        PackageUpgradeError: The package or its document cannot be read, the
            document is in a format newer than this framework reads, or the
            re-export failed.  The package is unchanged.
    """
    root = Path(package).expanduser().resolve()
    if not root.is_dir():
        raise PackageUpgradeError(f"{root} is not a directory")
    manifest = _read_manifest(root)
    document, found = _load_document(_document_path(root, manifest))
    old_generated = _old_generated(manifest)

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
            )
        except PackageExportError as exc:
            raise PackageUpgradeError(
                f"the package could not be exported again: {exc}", exc.log
            ) from exc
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
        writes: list[tuple[Path, bytes]] = []
        for relative, source in new_files.items():
            target = root / relative
            data = source.read_bytes()
            if (
                target.is_file()
                and old_stamp is not None
                and new_stamp is not None
                and target.read_bytes() == data.replace(new_stamp, old_stamp)
            ):
                # Differs only in when it was generated (the README and the
                # manifest say): not a change.
                result.unchanged.append(relative)
                continue
            if not target.is_file():
                result.added.append(relative)
            elif target.read_bytes() != data:
                result.updated.append(relative)
            else:
                result.unchanged.append(relative)
                continue
            writes.append((target, data))
        result.removed = [relative for relative, path in doomed if path.is_file()]
        # The README and the manifest describe the export -- when, how it was
        # locked, its wheelhouse -- not the package: when nothing else
        # changes, there is nothing to upgrade, and they are left as they are.
        if (
            not result.removed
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
        if not dry_run:
            for target, data in writes:
                target.parent.mkdir(parents=True, exist_ok=True)
                write_bytes_atomically(target, data)
            for _, path in doomed:
                path.unlink(missing_ok=True)
        return result
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
