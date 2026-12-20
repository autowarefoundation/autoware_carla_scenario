"""``scenario-document``: validate, compile, export and the web editor's schema."""

from __future__ import annotations

import errno
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.authoring import package_export
from autoware_carla_scenario.authoring.document_cli import main
from autoware_carla_scenario.authoring.editor_schema import (
    dump_editor_schema,
    editor_schema,
)
from autoware_carla_scenario.authoring.models import DOCUMENT_FORMAT_VERSION
from autoware_carla_scenario.authoring.persistence import save_document
from autoware_carla_scenario.authoring.registry import (
    action_specs,
    binding_specs,
    condition_specs,
    constraint_specs,
)
from autoware_carla_scenario.authoring.starter import new_document

#: The schema the web editor is built from, committed next to its sources.
COMMITTED_SCHEMA = (
    Path(__file__).resolve().parents[3]
    / "web_editor"
    / "app"
    / "src"
    / "generated"
    / "editor_schema.json"
)


def _without_entities() -> Any:
    """The starter document with no entities, which is an error."""
    document = new_document()
    document.entities = []
    return document


@pytest.fixture
def starter(tmp_path: Path) -> Path:
    """The starter scenario, saved as a document."""
    return save_document(new_document(), tmp_path / "starter.yaml")


class TestSchema:
    def test_it_is_deterministic(self) -> None:
        assert dump_editor_schema() == dump_editor_schema()

    def test_it_is_json(self) -> None:
        assert json.loads(dump_editor_schema()) == editor_schema()

    def test_it_carries_the_document_format(self) -> None:
        schema = editor_schema()
        assert schema["format_version"] == DOCUMENT_FORMAT_VERSION
        assert schema["document_schema"]["type"] == "object"

    def test_every_registered_type_is_in_it(self) -> None:
        schema = editor_schema()
        for key, specs in (
            ("actions", action_specs()),
            ("conditions", condition_specs()),
            ("constraints", constraint_specs()),
            ("bindings", binding_specs()),
        ):
            listed = {entry["type_id"] for entry in schema[key]}
            assert listed == {spec.type_id for spec in specs}, key

    def test_a_field_carries_every_attribute(self) -> None:
        action = editor_schema()["actions"][0]
        field = action["fields"][0]
        for name in ("name", "label", "kind", "default", "options", "required"):
            assert name in field
        assert "builder" not in action

    def test_its_templates_are_valid_documents(self, tmp_path: Path) -> None:
        templates = editor_schema()["templates"]
        assert set(templates) == {"starter", "blank"}
        for name, document in templates.items():
            path = tmp_path / f"{name}.yaml"
            path.write_text(json.dumps(document), encoding="utf-8")
            assert main(["validate", str(path)]) == 0, name

    def test_the_committed_schema_is_current(self) -> None:
        if not COMMITTED_SCHEMA.exists():
            pytest.skip("not a checkout with the web editor")
        assert COMMITTED_SCHEMA.read_text(encoding="utf-8") == dump_editor_schema(), (
            "web_editor/app/src/generated/editor_schema.json is stale; re-run "
            "`uv run scenario-document schema -o "
            "web_editor/app/src/generated/editor_schema.json`"
        )

    def test_it_writes_a_file(self, tmp_path: Path) -> None:
        output = tmp_path / "nested" / "schema.json"
        assert main(["schema", "-o", str(output)]) == 0
        assert output.read_text(encoding="utf-8") == dump_editor_schema()

    def test_it_writes_to_standard_output(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["schema"]) == 0
        assert capsys.readouterr().out == dump_editor_schema()


class TestValidate:
    def test_a_valid_document(
        self, starter: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["validate", str(starter)]) == 0
        assert "Valid." in capsys.readouterr().out

    def test_a_document_with_an_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = save_document(_without_entities(), tmp_path / "broken.yaml")
        assert main(["validate", str(path)]) == 1
        assert "error:" in capsys.readouterr().out

    def test_a_missing_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["validate", str(tmp_path / "missing.yaml")]) == 1
        assert "no such file" in capsys.readouterr().err

    def test_no_document(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "list.yaml"
        path.write_text("- 1\n- 2\n", encoding="utf-8")
        assert main(["validate", str(path)]) == 1
        assert capsys.readouterr().err.startswith("Error:")


class TestCompile:
    def test_it_prints_the_scenario_config(
        self, starter: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["compile", str(starter)]) == 0
        out = capsys.readouterr().out
        assert out.startswith(f"# conf/scenario/{new_document().id}.yaml\n")


@pytest.fixture
def stubbed_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """package_export with its lock, checks and wheelhouse stubbed out."""

    def _lock(root: Path) -> str:
        (root / "uv.lock").write_text("# stub\n", encoding="utf-8")
        return ""

    def _wheelhouse(_root: Path, destination: Path, **_: Any) -> Any:
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "stub-0.1.0-py3-none-any.whl").write_text("")
        return package_export.Wheelhouse(
            root=destination, distribution="stub", version="0.1.0"
        )

    monkeypatch.setattr(package_export, "_lock", _lock)
    monkeypatch.setattr(package_export, "_verify_sync", lambda _root: "")
    monkeypatch.setattr(package_export, "_run_tests", lambda _root: (True, ""))
    monkeypatch.setattr(package_export, "build_wheelhouse", _wheelhouse)
    monkeypatch.setattr(package_export, "_check_lock", lambda _root: "")


@pytest.mark.usefixtures("stubbed_export")
class TestExport:
    def test_into_a_directory(self, starter: Path, tmp_path: Path) -> None:
        output = tmp_path / "out"
        assert main(["export", str(starter), "-o", str(output), "--dev-mode"]) == 0
        names = sorted(path.name for path in output.iterdir())
        assert len(names) == 2
        package, wheelhouse = names
        assert wheelhouse == f"{package}_wheelhouse"
        assert (output / package / "pyproject.toml").is_file()
        assert (output / wheelhouse / "stub-0.1.0-py3-none-any.whl").is_file()

    def test_into_an_archive(self, starter: Path, tmp_path: Path) -> None:
        archive = tmp_path / "scenario.zip"
        assert main(["export", str(starter), "-o", str(archive), "--dev-mode"]) == 0
        with zipfile.ZipFile(archive) as bundle:
            names = bundle.namelist()
        roots = {name.split("/")[0] for name in names}
        assert len(roots) == 1 and roots.pop().endswith("_wheelhouse")
        assert any(name.endswith("/stub-0.1.0-py3-none-any.whl") for name in names)
        assert sorted(path.name for path in tmp_path.iterdir()) == [
            "scenario.zip",
            "starter.yaml",
        ]

    def test_an_existing_archive_needs_force(
        self, starter: Path, tmp_path: Path
    ) -> None:
        archive = tmp_path / "scenario.zip"
        archive.write_text("old")
        assert main(["export", str(starter), "-o", str(archive), "--dev-mode"]) == 1
        assert archive.read_text() == "old"
        command = ["export", str(starter), "-o", str(archive), "--dev-mode"]
        assert main([*command, "--force"]) == 0
        assert zipfile.is_zipfile(archive)

    def test_a_dangling_link_at_the_archive_needs_force(
        self, starter: Path, tmp_path: Path
    ) -> None:
        """A dangling link occupies the archive's path too (#3664)."""
        archive = tmp_path / "scenario.zip"
        archive.symlink_to(tmp_path / "missing.zip")
        command = ["export", str(starter), "-o", str(archive), "--dev-mode"]
        assert main(command) == 1
        assert archive.is_symlink()
        assert main([*command, "--force"]) == 0
        assert not archive.is_symlink()
        assert zipfile.is_zipfile(archive)
        assert not (tmp_path / "missing.zip").exists()

    def test_a_dangling_link_at_the_package_is_an_error_not_a_traceback(
        self, starter: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        output = tmp_path / "out"
        output.mkdir()
        link = output / package_export.package_names(new_document())["package_name"]
        link.symlink_to(tmp_path / "missing")
        command = ["export", str(starter), "-o", str(output), "--dev-mode"]
        assert main(command) == 1
        assert "already exists" in capsys.readouterr().err
        assert main([*command, "--force"]) == 0
        assert (link / "pyproject.toml").is_file()

    def test_an_invalid_document_is_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = save_document(_without_entities(), tmp_path / "broken.yaml")
        output = tmp_path / "out"
        assert main(["export", str(path), "-o", str(output), "--dev-mode"]) == 1
        assert "export failed" in capsys.readouterr().err

    def test_an_invalid_document_leaves_no_output_directory(
        self, tmp_path: Path
    ) -> None:
        path = save_document(_without_entities(), tmp_path / "broken.yaml")
        output = tmp_path / "a" / "b"
        assert main(["export", str(path), "-o", str(output), "--dev-mode"]) == 1
        assert not (tmp_path / "a").exists()

    def test_an_unwritable_output_directory_is_an_error_not_a_traceback(
        self,
        starter: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = tmp_path / "out"
        output.mkdir()
        mkdir = Path.mkdir

        def _denied(self: Path, *args: Any, **kwargs: Any) -> None:
            if self.parent == output:
                raise PermissionError(errno.EACCES, "Permission denied", str(self))
            mkdir(self, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", _denied)
        assert main(["export", str(starter), "-o", str(output), "--dev-mode"]) == 1
        assert capsys.readouterr().err.endswith(f"Error: {output}: Permission denied\n")
        assert list(output.iterdir()) == []

    def test_a_dangling_link_as_the_output_directory(
        self, starter: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        output = tmp_path / "out"
        output.symlink_to(tmp_path / "missing")
        assert main(["export", str(starter), "-o", str(output), "--dev-mode"]) == 1
        assert capsys.readouterr().err == (
            f"Error: {output}: {output} is a dangling link\n"
        )

    def test_an_archive_that_cannot_be_written_is_an_error_not_a_traceback(
        self, starter: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        archive = tmp_path / "scenario.zip"
        archive.mkdir()
        command = ["export", str(starter), "-o", str(archive), "--dev-mode"]
        assert main([*command, "--force"]) == 1
        assert capsys.readouterr().err.endswith(f"Error: {archive}: Is a directory\n")
        assert archive.is_dir()

    def test_an_empty_output_is_a_usage_error(
        self,
        starter: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit) as raised:
            main(["export", str(starter), "-o", "", "--dev-mode"])
        assert raised.value.code == 2
        assert "must not be empty" in capsys.readouterr().err
        assert sorted(path.name for path in tmp_path.iterdir()) == ["starter.yaml"]

    def test_into_a_file(
        self, starter: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        output = tmp_path / "file"
        output.write_text("kept", encoding="utf-8")
        assert main(["export", str(starter), "-o", str(output), "--dev-mode"]) == 1
        assert capsys.readouterr().err == f"Error: {output}: Not a directory\n"
        assert output.read_text(encoding="utf-8") == "kept"

    def test_under_a_file(
        self, starter: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (tmp_path / "file").write_text("kept", encoding="utf-8")
        output = tmp_path / "file" / "out"
        assert main(["export", str(starter), "-o", str(output), "--dev-mode"]) == 1
        assert capsys.readouterr().err == f"Error: {output}: Not a directory\n"

    def test_an_archive_under_a_file(
        self, starter: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (tmp_path / "file").write_text("kept", encoding="utf-8")
        archive = tmp_path / "file" / "scenario.zip"
        assert main(["export", str(starter), "-o", str(archive), "--dev-mode"]) == 1
        assert capsys.readouterr().err == f"Error: {archive}: Not a directory\n"


class TestUnwritableOutput:
    """An output that cannot be written is ``Error: PATH: REASON`` and exit 1,
    not a traceback; an empty ``-o`` (``.``) is a usage error (#3736)."""

    @pytest.fixture
    def old_document(self, tmp_path: Path) -> Path:
        source = tmp_path / "doc.yaml"
        source.write_text("id: unversioned\ntitle: Unversioned\n", encoding="utf-8")
        return source

    def test_schema_into_a_directory(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["schema", "-o", str(tmp_path)]) == 1
        assert capsys.readouterr().err == f"Error: {tmp_path}: Is a directory\n"
        assert list(tmp_path.iterdir()) == []

    def test_schema_under_a_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (tmp_path / "file").write_text("kept", encoding="utf-8")
        output = tmp_path / "file" / "schema.json"
        assert main(["schema", "-o", str(output)]) == 1
        assert capsys.readouterr().err == f"Error: {output}: Not a directory\n"
        assert (tmp_path / "file").read_text(encoding="utf-8") == "kept"

    def test_an_unsearchable_directory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Before 3.14, ``Path.exists()`` lets EACCES through."""
        locked = tmp_path / "locked"
        locked.mkdir()
        output = locked / "schema.json"

        def _guarded(stat: Any) -> Any:
            def _stat(path: Any, *args: Any, **kwargs: Any) -> Any:
                if locked in Path(os.fspath(path)).parents:
                    raise PermissionError(errno.EACCES, "Permission denied", path)
                return stat(path, *args, **kwargs)

            return _stat

        monkeypatch.setattr(Path, "stat", _guarded(Path.stat))
        monkeypatch.setattr(os, "stat", _guarded(os.stat))
        assert main(["schema", "-o", str(output)]) == 1
        assert capsys.readouterr().err.startswith(f"Error: {output}: ")

    def test_migrate_into_a_directory(
        self,
        old_document: Path,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = tmp_path / "out"
        output.mkdir()
        assert main(["migrate", str(old_document), "-o", str(output)]) == 1
        assert capsys.readouterr().err.endswith(f"Error: {output}: Is a directory\n")
        assert list(output.iterdir()) == []

    @pytest.mark.parametrize(
        "command",
        [
            ["schema", "-o", ""],
            ["migrate", "doc.yaml", "-o", ""],
            ["lock-template", "-o", ""],
        ],
    )
    def test_an_empty_output_is_a_usage_error(
        self,
        command: list[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from autoware_carla_scenario.authoring import package_lock  # noqa: PLC0415

        def _no_lock(_scratch: str) -> Any:
            raise AssertionError("an empty -o must be refused before locking")

        monkeypatch.setattr(package_lock, "make_lock_template", _no_lock)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit) as raised:
            main(command)
        assert raised.value.code == 2
        assert "must not be empty" in capsys.readouterr().err
        assert list(tmp_path.iterdir()) == []

    def test_lock_template_into_a_directory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from autoware_carla_scenario.authoring import package_lock  # noqa: PLC0415

        class _Template:
            def to_json(self) -> str:
                return "{}"

        monkeypatch.setattr(
            package_lock, "make_lock_template", lambda _scratch: _Template()
        )
        assert main(["lock-template", "-o", str(tmp_path)]) == 1
        assert capsys.readouterr().err == f"Error: {tmp_path}: Is a directory\n"

    def test_ctrl_c_exits_130(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from autoware_carla_scenario.authoring import editor_schema  # noqa: PLC0415

        def _interrupt() -> str:
            raise KeyboardInterrupt

        monkeypatch.setattr(editor_schema, "dump_editor_schema", _interrupt)
        assert main(["schema"]) == 130
        assert capsys.readouterr().err == "scenario-document: interrupted\n"
