"""``scenario-document upgrade``: re-export a package, replacing what the
export generates and nothing else."""

from __future__ import annotations

import errno
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from autoware_carla_scenario.authoring import models, package_upgrade
from autoware_carla_scenario.authoring.document_cli import main
from autoware_carla_scenario.authoring.document_migrations import migrate_document
from autoware_carla_scenario.authoring.models import DOCUMENT_FORMAT_VERSION
from autoware_carla_scenario.authoring.package_export import (
    MANIFEST_FORMAT_VERSION,
    export_package,
)
from autoware_carla_scenario.authoring.package_upgrade import (
    MANIFEST_PATH,
    PackageUpgradeError,
    upgrade_package,
)
from autoware_carla_scenario.authoring.starter import new_document

#: An export that needs no network (test_authoring_export's OFFLINE).
OFFLINE: dict[str, Any] = {
    "dev_mode": True,
    "lock": False,
    "verify": False,
    "run_tests": False,
}

DOCUMENT = "src/my_cut_in_scenario/document.yaml"


@pytest.fixture
def package(tmp_path: Path) -> Path:
    return export_package(new_document(), tmp_path / "exported", **OFFLINE).root


def _manifest(package: Path) -> dict[str, Any]:
    return yaml.safe_load((package / MANIFEST_PATH).read_text())


def _write_manifest(package: Path, manifest: dict[str, Any]) -> None:
    (package / MANIFEST_PATH).write_text(yaml.safe_dump(manifest))


def _age(package: Path) -> None:
    """Make *package* look exported by an older framework: an unversioned
    document, a format 3 manifest (no ``generated``) naming a file this
    generator no longer writes, and a stale ``scenario.py``."""
    document = package / DOCUMENT
    data = yaml.safe_load(document.read_text())
    del data["version"]
    document.write_text(yaml.safe_dump(data))
    manifest = _manifest(package)
    manifest["format_version"] = 3
    del manifest["generated"]
    manifest["autoware_carla_scenario"] = {"source": "version", "version": "34.0.0"}
    manifest["files"]["old_tests"] = "tests/test_scenario.py"
    _write_manifest(package, manifest)
    (package / "tests/test_scenario.py").write_text("# written by an old export\n")
    (package / "src/my_cut_in_scenario/scenario.py").write_text("# stale\n")


def _a_second_format(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make this framework read format 2, migrating format 1 unchanged: there
    is no migration yet (``document_migrations.MIGRATIONS``), so a document
    can be in an older format only so."""
    monkeypatch.setattr(models, "DOCUMENT_FORMAT_VERSION", 2)
    monkeypatch.setattr(package_upgrade, "DOCUMENT_FORMAT_VERSION", 2)
    monkeypatch.setattr(
        models,
        "migrate_document",
        lambda data, target: migrate_document(data, target, {1: dict}),
    )


class TestTheManifest:
    def test_it_lists_every_file_the_export_wrote(self, package: Path) -> None:
        manifest = _manifest(package)
        assert manifest["format_version"] == MANIFEST_FORMAT_VERSION == 4
        on_disk = sorted(
            p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file()
        )
        assert manifest["generated"] == on_disk
        assert MANIFEST_PATH in manifest["generated"]
        assert "README.md" in manifest["generated"]


class TestUpgrade:
    def test_a_current_package_is_left_as_it_is(self, package: Path) -> None:
        result = upgrade_package(package, **OFFLINE)
        assert result.document_format == (
            DOCUMENT_FORMAT_VERSION,
            DOCUMENT_FORMAT_VERSION,
        )
        # Not even the time it was generated, which the README and the
        # manifest record, changes.
        assert not result.changed
        assert DOCUMENT in result.unchanged

    def test_an_old_package_is_brought_to_this_framework(self, package: Path) -> None:
        _age(package)
        notes = package / "NOTES.md"
        notes.write_text("the author's own\n")
        git = package / ".git" / "HEAD"
        git.parent.mkdir()
        git.write_text("ref: refs/heads/main\n")

        result = upgrade_package(package, **OFFLINE)

        # Unversioned is format 1, the current one: kept as written (#4142).
        assert result.document_format == (1, DOCUMENT_FORMAT_VERSION) == (1, 1)
        assert result.framework[0] == "34.0.0"
        assert DOCUMENT in result.unchanged
        assert "src/my_cut_in_scenario/scenario.py" in result.updated
        assert MANIFEST_PATH in result.updated
        assert result.removed == ["tests/test_scenario.py"]
        assert not (package / "tests/test_scenario.py").exists()
        assert (
            "stale" not in (package / "src/my_cut_in_scenario/scenario.py").read_text()
        )
        manifest = _manifest(package)
        assert manifest["format_version"] == MANIFEST_FORMAT_VERSION
        assert "NOTES.md" not in manifest["generated"]
        # What the export did not write is the author's.
        assert notes.read_text() == "the author's own\n"
        assert git.read_text() == "ref: refs/heads/main\n"

    def test_a_dry_run_changes_nothing(self, package: Path) -> None:
        _age(package)
        before = {p: p.read_bytes() for p in package.rglob("*") if p.is_file()}
        result = upgrade_package(package, dry_run=True, **OFFLINE)
        assert result.changed
        assert "tests/test_scenario.py" in result.removed
        after = {p: p.read_bytes() for p in package.rglob("*") if p.is_file()}
        assert after == before

    def test_a_file_the_new_export_adds_is_reported(self, package: Path) -> None:
        (package / "src/my_cut_in_scenario/py.typed").unlink()
        result = upgrade_package(package, **OFFLINE)
        assert "src/my_cut_in_scenario/py.typed" in result.added
        assert (package / "src/my_cut_in_scenario/py.typed").exists()

    def test_without_a_manifest_the_document_is_found(self, package: Path) -> None:
        (package / MANIFEST_PATH).unlink()
        result = upgrade_package(package, **OFFLINE)
        assert result.framework[0] is None
        assert MANIFEST_PATH in result.added
        assert result.removed == []

    def test_a_directory_without_a_document_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(PackageUpgradeError, match="not an exported scenario"):
            upgrade_package(tmp_path, **OFFLINE)

    def test_a_manifest_path_outside_the_package_is_refused(
        self, package: Path
    ) -> None:
        manifest = _manifest(package)
        manifest["files"]["document"] = "../elsewhere.yaml"
        _write_manifest(package, manifest)
        with pytest.raises(PackageUpgradeError, match="outside the package"):
            upgrade_package(package, **OFFLINE)

    def test_a_removal_outside_the_package_is_refused(self, package: Path) -> None:
        outside = package.parent / "victim.txt"
        outside.write_text("keep\n")
        manifest = _manifest(package)
        manifest["generated"].append("../victim.txt")
        _write_manifest(package, manifest)
        with pytest.raises(PackageUpgradeError, match="outside the package"):
            upgrade_package(package, **OFFLINE)
        assert outside.read_text() == "keep\n"

    def test_a_newer_document_is_refused_unchanged(self, package: Path) -> None:
        document = package / DOCUMENT
        data = yaml.safe_load(document.read_text())
        data["version"] = DOCUMENT_FORMAT_VERSION + 1
        document.write_text(yaml.safe_dump(data))
        text = document.read_text()
        with pytest.raises(PackageUpgradeError) as caught:
            upgrade_package(package, **OFFLINE)
        # The dedicated message, not a pydantic dump (#4589).
        assert str(caught.value) == (
            f"{document.resolve()}: the document is in format "
            f"{DOCUMENT_FORMAT_VERSION + 1}, written by a newer "
            "autoware-carla-scenario; this one reads formats up to "
            f"{DOCUMENT_FORMAT_VERSION}: upgrade autoware-carla-scenario to read it"
        )
        assert document.read_text() == text


def _snapshot(package: Path) -> dict[str, bytes | None]:
    """Every file and directory under *package* (a directory as ``None``)."""
    return {
        p.relative_to(package).as_posix(): (p.read_bytes() if p.is_file() else None)
        for p in package.rglob("*")
    }


class TestTheDocumentIsTheAuthors:
    """A current-format document is kept as written; only a migration
    writes it again (#4142)."""

    def test_its_comments_and_flow_style_are_kept(self, package: Path) -> None:
        document = package / DOCUMENT
        data = yaml.safe_load(document.read_text())
        written = (
            "# my notes about this scenario\n"
            + yaml.safe_dump(data, default_flow_style=True, width=60)
        ).encode()
        document.write_bytes(written)

        result = upgrade_package(package, **OFFLINE)

        assert document.read_bytes() == written
        assert DOCUMENT in result.unchanged
        assert not result.changed

    def test_a_dry_run_reports_no_change_for_a_comment(
        self,
        package: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        def offline(*args: Any, **kwargs: Any) -> Any:
            return export_package(*args, **{**kwargs, "lock": False})

        monkeypatch.setattr(package_upgrade, "export_package", offline)
        document = package / DOCUMENT
        written = b"# my notes about this scenario\n" + document.read_bytes()
        document.write_bytes(written)

        result = upgrade_package(package, dry_run=True, **OFFLINE)

        assert DOCUMENT not in result.updated
        assert DOCUMENT in result.unchanged
        assert not result.changed
        assert document.read_bytes() == written
        args = ["upgrade", str(package), "-n", "--dev-mode", "--no-verify"]
        assert main([*args, "--no-tests"]) == 0
        out = capsys.readouterr().out
        assert "nothing to change" in out
        assert "document.yaml" not in out

    def test_the_generated_files_follow_what_it_says(self, package: Path) -> None:
        document = package / DOCUMENT
        old = "description: NPC1 overtakes the ego and cuts into its lane 8 m ahead of it."
        text = document.read_text()
        assert old in text
        edited = "# my notes\n" + text.replace(
            old, "description: An edited cut-in.  # the author's own words"
        )
        document.write_text(edited)

        result = upgrade_package(package, **OFFLINE)

        assert document.read_text() == edited
        assert DOCUMENT in result.unchanged
        assert "pyproject.toml" in result.updated
        assert (
            'description = "An edited cut-in."'
            in (package / "pyproject.toml").read_text()
        )

    def test_an_old_document_is_migrated_and_written_again(
        self, package: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = package / DOCUMENT
        document.write_text("# my notes\n" + document.read_text())
        _a_second_format(monkeypatch)

        result = upgrade_package(package, **OFFLINE)

        assert result.document_format == (1, 2)
        assert DOCUMENT in result.updated
        text = document.read_text()
        assert "# my notes" not in text
        assert yaml.safe_load(text)["version"] == 2

    def test_a_dry_run_reports_the_migration(
        self, package: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = (package / DOCUMENT).read_bytes()
        _a_second_format(monkeypatch)
        result = upgrade_package(package, dry_run=True, **OFFLINE)
        assert DOCUMENT in result.updated
        assert (package / DOCUMENT).read_bytes() == before

    def test_an_invalid_document_is_refused_unchanged(self, package: Path) -> None:
        document = package / DOCUMENT
        written = b"# my notes\n" + document.read_bytes().replace(
            b"id: my_cut_in\n", b"id: Not An Id\n", 1
        )
        document.write_bytes(written)
        with pytest.raises(PackageUpgradeError, match="is not a scenario document"):
            upgrade_package(package, **OFFLINE)
        assert document.read_bytes() == written


class TestAWriteFailure:
    """A file that cannot be written leaves the package as it was (#3738)."""

    @pytest.fixture
    def aged(self, package: Path) -> Path:
        _age(package)
        # A file the new export adds, in a directory it makes.
        shutil.rmtree(package / "tests")
        return package

    def _fail_replace(
        self, monkeypatch: pytest.MonkeyPatch, package: Path, nth: int
    ) -> None:
        """The *nth* rename of a new file over its target fails: a full disk."""
        real = os.replace
        count = 0

        def replace(src: Any, dst: Any) -> None:
            nonlocal count
            if str(src).endswith(".tmp") and Path(dst).is_relative_to(package):
                count += 1
                if count == nth:
                    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(src))
            real(src, dst)

        monkeypatch.setattr(os, "replace", replace)

    @pytest.mark.parametrize("nth", [1, 3])
    def test_a_rename_failure_puts_back_what_was_replaced(
        self, aged: Path, monkeypatch: pytest.MonkeyPatch, nth: int
    ) -> None:
        before = _snapshot(aged)
        self._fail_replace(monkeypatch, aged, nth)
        with pytest.raises(PackageUpgradeError, match="left as it was") as raised:
            upgrade_package(aged, **OFFLINE)
        assert str(aged) in str(raised.value)
        assert "No space left on device" in str(raised.value)
        # No scratch file, no backup, no directory made for a new file.
        assert _snapshot(aged) == before

    def test_a_staging_failure_changes_nothing(
        self, aged: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = _snapshot(aged)
        real = Path.write_bytes
        count = 0

        def write_bytes(self: Path, data: Any) -> int:
            nonlocal count
            if self.name.endswith(".tmp") and self.is_relative_to(aged):
                count += 1
                if count == 3:
                    raise OSError(errno.EROFS, os.strerror(errno.EROFS))
            return real(self, data)

        monkeypatch.setattr(Path, "write_bytes", write_bytes)
        with pytest.raises(PackageUpgradeError, match="left as it was"):
            upgrade_package(aged, **OFFLINE)
        assert _snapshot(aged) == before

    def test_a_write_that_fails_half_way_leaves_no_scratch_file(
        self, aged: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = _snapshot(aged)
        real = Path.write_bytes
        count = 0

        def write_bytes(self: Path, data: Any) -> int:
            nonlocal count
            if self.name.endswith(".tmp") and self.is_relative_to(aged):
                count += 1
                if count == 2:
                    real(self, data[: len(data) // 2])
                    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            return real(self, data)

        monkeypatch.setattr(Path, "write_bytes", write_bytes)
        with pytest.raises(PackageUpgradeError, match="left as it was"):
            upgrade_package(aged, **OFFLINE)
        assert _snapshot(aged) == before

    def test_a_removal_that_fails_puts_back_what_was_replaced(
        self, package: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _age(package)
        doomed = package / "tests/test_scenario.py"
        before = _snapshot(package)
        real = os.replace

        def replace(src: Any, dst: Any) -> None:
            if Path(src) == doomed:
                raise OSError(errno.EACCES, os.strerror(errno.EACCES))
            real(src, dst)

        monkeypatch.setattr(os, "replace", replace)
        with pytest.raises(PackageUpgradeError, match="left as it was") as raised:
            upgrade_package(package, **OFFLINE)
        assert str(raised.value).startswith(f"{doomed}: ")
        assert _snapshot(package) == before

    def test_an_interruption_rolls_back(
        self, aged: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = _snapshot(aged)
        real = os.replace
        count = 0

        def replace(src: Any, dst: Any) -> None:
            nonlocal count
            if str(src).endswith(".tmp") and Path(dst).is_relative_to(aged):
                count += 1
                if count == 3:
                    raise KeyboardInterrupt
            real(src, dst)

        monkeypatch.setattr(os, "replace", replace)
        with pytest.raises(KeyboardInterrupt):
            upgrade_package(aged, **OFFLINE)
        assert _snapshot(aged) == before

    def test_a_directory_in_a_files_place_is_reported(self, aged: Path) -> None:
        blocked = aged / "src/my_cut_in_scenario/py.typed"
        blocked.unlink()
        blocked.mkdir()
        before = _snapshot(aged)
        with pytest.raises(PackageUpgradeError, match="left as it was") as raised:
            upgrade_package(aged, **OFFLINE)
        assert str(blocked) in str(raised.value)
        assert _snapshot(aged) == before

    def test_a_file_that_cannot_be_put_back_is_named(
        self, aged: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = os.replace
        count = 0

        def replace(src: Any, dst: Any) -> None:
            nonlocal count
            if not Path(dst).is_relative_to(aged):
                real(src, dst)
                return
            if str(src).endswith(".bak"):
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            if str(src).endswith(".tmp"):
                count += 1
                if count == 2:
                    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real(src, dst)

        monkeypatch.setattr(os, "replace", replace)
        with pytest.raises(PackageUpgradeError, match="partly upgraded") as raised:
            upgrade_package(aged, **OFFLINE)
        assert "its old content is in" in str(raised.value)

    def test_the_command_reports_it_and_exits_1(
        self,
        aged: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        def offline(*args: Any, **kwargs: Any) -> Any:
            return export_package(*args, **{**kwargs, "lock": False})

        monkeypatch.setattr(package_upgrade, "export_package", offline)
        before = _snapshot(aged)
        self._fail_replace(monkeypatch, aged, 2)
        args = ["upgrade", str(aged), "--dev-mode", "--no-verify", "--no-tests"]
        assert main(args) == 1
        err = capsys.readouterr().err
        assert err.startswith(f"Error: {aged}")
        assert "No space left on device" in err
        assert "Traceback" not in err
        assert _snapshot(aged) == before


class TestTheCommand:
    @pytest.fixture(autouse=True)
    def _offline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def offline(*args: Any, **kwargs: Any) -> Any:
            return export_package(*args, **{**kwargs, "lock": False})

        monkeypatch.setattr(package_upgrade, "export_package", offline)

    def test_it_lists_the_changes(
        self, package: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _age(package)
        args = ["upgrade", str(package), "--dev-mode", "--no-verify", "--no-tests"]
        assert main([*args, "-n"]) == 0
        out = capsys.readouterr().out
        assert (
            "document format 1"
            + (
                " (current)"
                if DOCUMENT_FORMAT_VERSION == 1
                else f" -> {DOCUMENT_FORMAT_VERSION}"
            )
            in out
        )
        assert "framework 34.0.0 -> " in out
        assert "would be removed: tests/test_scenario.py" in out
        assert (package / "tests/test_scenario.py").exists()

        assert main(args) == 0
        out = capsys.readouterr().out
        assert "  removed: tests/test_scenario.py" in out
        assert not (package / "tests/test_scenario.py").exists()

    def test_a_failure_exits_1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["upgrade", str(tmp_path)]) == 1
        assert "not an exported scenario" in capsys.readouterr().err


#: The manifest the web editor reads to explain an upgrade
#: (web_editor/app/src/model/packageManifest.ts).
EDITOR_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "web_editor/app/test/fixtures/package_manifest.yaml"
)


def test_the_editors_manifest_fixture_has_the_exports_shape(package: Path) -> None:
    """What the editor reads of a manifest is where an export writes it."""
    fixture = yaml.safe_load(EDITOR_FIXTURE.read_text())
    written = _manifest(package)
    assert fixture["format_version"] == written["format_version"]
    assert fixture.keys() == written.keys()
    for section in ("scenario", "generated_by"):
        assert fixture[section].keys() == written[section].keys(), section
    # This export is offline: no lock, so no lockfile to name.
    assert fixture["files"].keys() - {"lockfile"} == written["files"].keys()
    assert {"source", "version"} <= written["autoware_carla_scenario"].keys()
