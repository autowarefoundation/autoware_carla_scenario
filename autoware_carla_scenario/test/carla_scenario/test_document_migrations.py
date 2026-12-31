"""Scenario IR documents in older formats are brought to the current one.

:mod:`autoware_carla_scenario.authoring.document_migrations`: the chain of
migrations, the refusal of a newer format, the model reading every document
through it, ``scenario-document migrate``, and the cases under
``test/data/document_migrations/`` -- documents earlier releases wrote, and
what each becomes -- which the web editor's migrations are checked against
too (``web_editor/app/test/migrations.test.ts``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autoware_carla_scenario.authoring import document_cli
from autoware_carla_scenario.authoring.document_migrations import (
    MIGRATIONS,
    DocumentFormatError,
    document_format,
    migrate_document,
)
from autoware_carla_scenario.authoring.models import (
    DOCUMENT_FORMAT_VERSION,
    ScenarioDocument,
    read_document,
)
from autoware_carla_scenario.authoring.persistence import load_document, load_yaml

_CASES = Path(__file__).resolve().parents[1] / "data" / "document_migrations"

#: The format after this framework's, and what a reader says of a document
#: written in it.
_NEWER = DOCUMENT_FORMAT_VERSION + 1
_NEWER_MESSAGE = (
    f"the document is in format {_NEWER}, written by a newer "
    "autoware-carla-scenario; this one reads formats up to "
    f"{DOCUMENT_FORMAT_VERSION}: upgrade autoware-carla-scenario to read it"
)


def _cases() -> list[str]:
    return sorted(
        path.name.removesuffix(".before.yaml") for path in _CASES.glob("*.before.yaml")
    )


def _read(path: Path) -> Any:
    return load_yaml(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# The registry and the cases
# ---------------------------------------------------------------------------


def test_every_older_format_has_a_migration() -> None:
    assert sorted(MIGRATIONS) == list(range(1, DOCUMENT_FORMAT_VERSION))


def test_there_are_cases_and_each_has_its_result() -> None:
    assert _cases()
    for case in _cases():
        assert (_CASES / f"{case}.after.yaml").is_file(), case


def test_the_cases_cover_every_format() -> None:
    """A document of every format a release wrote is kept as a case."""
    formats = {
        document_format(_read(_CASES / f"{case}.before.yaml")) for case in _cases()
    }
    assert formats == set(range(1, DOCUMENT_FORMAT_VERSION + 1))


@pytest.mark.parametrize("case", _cases())
def test_a_case_migrates_to_its_result(case: str) -> None:
    before = _read(_CASES / f"{case}.before.yaml")
    after = _read(_CASES / f"{case}.after.yaml")
    assert after["version"] == DOCUMENT_FORMAT_VERSION
    assert migrate_document(before, DOCUMENT_FORMAT_VERSION) == after


@pytest.mark.parametrize("case", _cases())
def test_a_case_loads_as_its_result_does(case: str) -> None:
    loaded = load_document(_CASES / f"{case}.before.yaml")
    assert loaded.version == DOCUMENT_FORMAT_VERSION
    assert loaded == ScenarioDocument.model_validate(
        _read(_CASES / f"{case}.after.yaml")
    )


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------


def _rename_title(data: dict[str, Any]) -> dict[str, Any]:
    data["name"] = data.pop("title")
    return data


def _add_tag(data: dict[str, Any]) -> dict[str, Any]:
    data.setdefault("tags", []).append("migrated")
    return data


_CHAIN = {1: _rename_title, 2: _add_tag}


def test_the_migrations_run_in_turn_from_the_documents_format() -> None:
    assert migrate_document({"version": 1, "title": "t"}, 3, _CHAIN) == {
        "version": 3,
        "name": "t",
        "tags": ["migrated"],
    }
    assert migrate_document({"version": 2, "name": "t"}, 3, _CHAIN) == {
        "version": 3,
        "name": "t",
        "tags": ["migrated"],
    }


def test_a_document_with_no_version_is_in_the_first_format() -> None:
    assert document_format({}) == 1
    assert migrate_document({"title": "t"}, 2, _CHAIN) == {"version": 2, "name": "t"}


def test_a_current_document_is_copied_with_its_version() -> None:
    assert migrate_document({"title": "t"}, 1, _CHAIN) == {"version": 1, "title": "t"}


def test_the_document_given_is_not_changed() -> None:
    data = {"version": 1, "title": "t", "tags": ["a"]}
    migrate_document(data, 3, _CHAIN)
    assert data == {"version": 1, "title": "t", "tags": ["a"]}


def test_a_newer_format_is_refused() -> None:
    with pytest.raises(DocumentFormatError, match="format 3, written by a newer"):
        migrate_document({"version": 3}, 2, _CHAIN)


def test_a_missing_migration_is_refused() -> None:
    with pytest.raises(
        DocumentFormatError, match="no migration from document format 2"
    ):
        migrate_document({"version": 1, "title": "t"}, 3, {1: _rename_title})


@pytest.mark.parametrize("version", [0, -1, True, "1", 1.0, None])
def test_a_version_that_is_no_format_is_refused(version: object) -> None:
    with pytest.raises(DocumentFormatError, match="not a document format version"):
        document_format({"version": version})


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


def test_the_model_refuses_a_newer_format() -> None:
    with pytest.raises(
        ValidationError, match="written by a newer autoware-carla-scenario"
    ):
        ScenarioDocument.model_validate({"version": DOCUMENT_FORMAT_VERSION + 1})


def test_read_document_raises_the_format_error_itself() -> None:
    """Not wrapped into a ValidationError, as the model's validator is
    (#4589)."""
    with pytest.raises(DocumentFormatError) as caught:
        read_document({"version": _NEWER, "id": "a"})
    assert str(caught.value) == _NEWER_MESSAGE


def test_read_document_reads_a_current_document() -> None:
    assert read_document({"id": "a"}) == ScenarioDocument.model_validate({"id": "a"})


def test_load_document_raises_the_format_error_itself(tmp_path: Path) -> None:
    source = tmp_path / "doc.yaml"
    source.write_text(f"document:\n  version: {_NEWER}\n  id: a\n", encoding="utf-8")
    with pytest.raises(DocumentFormatError) as caught:
        load_document(source)
    assert str(caught.value) == _NEWER_MESSAGE


def test_the_model_reads_an_older_format_through_the_migrations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a format 2 that renamed ``id`` from ``name``, a format-1 document
    loads as format 2."""
    from autoware_carla_scenario.authoring import models

    def rename_id(data: dict[str, Any]) -> dict[str, Any]:
        data["id"] = data.pop("name")
        return data

    monkeypatch.setattr(models, "DOCUMENT_FORMAT_VERSION", 2)
    monkeypatch.setattr(
        models,
        "migrate_document",
        lambda data, target: migrate_document(data, target, {1: rename_id}),
    )
    document = ScenarioDocument.model_validate({"version": 1, "name": "renamed"})
    assert (document.id, document.version) == ("renamed", 2)


# ---------------------------------------------------------------------------
# scenario-document migrate
# ---------------------------------------------------------------------------


def test_migrate_writes_the_current_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "doc.yaml"
    source.write_text("id: unversioned\ntitle: Unversioned\n", encoding="utf-8")
    out = tmp_path / "out.yaml"
    assert document_cli.main(["migrate", str(source), "-o", str(out)]) == 0
    assert load_document(out) == load_document(source)
    assert _read(out)["version"] == DOCUMENT_FORMAT_VERSION
    assert "document format 1" in capsys.readouterr().err


def test_migrate_in_place_leaves_a_current_document_as_it_is(tmp_path: Path) -> None:
    source = tmp_path / "doc.yaml"
    text = f"# kept\nversion: {DOCUMENT_FORMAT_VERSION}\nid: a\n"
    source.write_text(text, encoding="utf-8")
    assert document_cli.main(["migrate", str(source), "-i"]) == 0
    assert source.read_text(encoding="utf-8") == text


def test_migrate_keeps_a_draft_wrapper(tmp_path: Path) -> None:
    source = tmp_path / "draft.yaml"
    source.write_text("id: d1\ntitle: Draft\ndocument:\n  id: a\n", encoding="utf-8")
    out = tmp_path / "out.yaml"
    assert document_cli.main(["migrate", str(source), "-o", str(out)]) == 0
    written = _read(out)
    assert (written["id"], written["title"]) == ("d1", "Draft")
    assert written["document"]["version"] == DOCUMENT_FORMAT_VERSION


def test_migrate_refuses_a_newer_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "doc.yaml"
    source.write_text(
        f"version: {DOCUMENT_FORMAT_VERSION + 1}\nid: a\n", encoding="utf-8"
    )
    assert document_cli.main(["migrate", str(source), "-i"]) == 1
    # The dedicated message, not a pydantic dump (#4589).
    assert capsys.readouterr().err == f"Error: {source}: {_NEWER_MESSAGE}\n"
    assert source.read_text(encoding="utf-8").startswith(
        f"version: {DOCUMENT_FORMAT_VERSION + 1}"
    )


@pytest.mark.parametrize("command", ["validate", "compile"])
def test_reading_commands_refuse_a_newer_format(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every command that reads a document says what a newer format is, with
    no pydantic dump (#4589)."""
    source = tmp_path / "doc.yaml"
    source.write_text(f"version: {_NEWER}\nid: a\n", encoding="utf-8")
    assert document_cli.main([command, str(source)]) == 1
    captured = capsys.readouterr()
    assert captured.err == f"Error: {source}: {_NEWER_MESSAGE}\n"
    assert captured.out == ""
