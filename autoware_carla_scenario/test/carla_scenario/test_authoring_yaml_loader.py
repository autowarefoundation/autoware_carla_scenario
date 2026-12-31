"""A document's YAML: a repeated key is refused, integers are YAML 1.2's (#2771).

PyYAML keeps the last of two equal keys and drops the first without a word,
and reads YAML 1.1's octal (``010`` is 8) and sexagesimal (``1:30`` is 90)
numbers.  A document is read with neither.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path
from typing import Any

import pytest
import yaml

from autoware_carla_scenario.authoring import persistence
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.persistence import (
    DocumentLoader,
    DraftStore,
    DuplicateKeyError,
    dump_document_yaml,
    dump_yaml,
    load_document,
    load_yaml,
)
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.authoring.validator import validate_document

_DUPLICATED = """\
id: dup
entities:
  - {id: ego, kind: ego, spawn: {lanelet_id: 183}, goal: {lanelet_id: 141}}
actions:
  - id: a_brake
    type: set_speed
    actor: ego
    trigger: {type: elapsed_time, params: {duration_seconds: 3}}
    trigger: {type: elapsed_time, params: {duration_seconds: 30}}
assertions:
  pass: [{type: elapsed_time, params: {duration_seconds: 10}}]
  fail: [{type: collision}]
"""


class TestDuplicateKeys:
    def test_a_repeated_key_is_refused_with_both_places(self) -> None:
        with pytest.raises(DuplicateKeyError) as caught:
            load_yaml(_DUPLICATED)
        text = str(caught.value)
        assert "duplicate key 'trigger'" in text
        assert "first given on line 8, column 5" in text
        assert "line 9, column 5" in text
        assert isinstance(caught.value, yaml.YAMLError)

    def test_a_repeated_list_key_is_refused(self) -> None:
        text = _DUPLICATED.replace(
            "    trigger: {type: elapsed_time, params: {duration_seconds: 30}}\n", ""
        )
        text += "  fail: [{type: timeout, params: {timeout_seconds: 60}}]\n"
        with pytest.raises(DuplicateKeyError, match="duplicate key 'fail'"):
            load_yaml(text)

    def test_keys_equal_as_values_are_repeated(self) -> None:
        with pytest.raises(DuplicateKeyError):
            load_yaml("1: a\n1.0: b\n")

    def test_a_merge_key_may_be_overridden(self) -> None:
        text = "base: &b {k: 1, j: 2}\nm:\n  <<: *b\n  k: 3\nn:\n  <<: *b\n"
        assert load_yaml(text) == {
            "base": {"k": 1, "j": 2},
            "m": {"k": 3, "j": 2},
            "n": {"k": 1, "j": 2},
        }

    def test_a_repeated_key_in_a_merge_source_is_refused(self) -> None:
        with pytest.raises(DuplicateKeyError):
            load_yaml("base: &b {k: 1, k: 2}\nm:\n  <<: *b\n")

    def test_a_key_repeated_through_an_alias_is_refused(self) -> None:
        # The alias is its anchor's very node (#3346).
        text = "a:\n  &k port: 2000\n  other: 1\n  *k : 3000\n"
        with pytest.raises(DuplicateKeyError, match="duplicate key 'port'"):
            load_yaml(text)

    def test_a_key_repeated_through_an_alias_in_a_flow_mapping_is_refused(
        self,
    ) -> None:
        with pytest.raises(DuplicateKeyError, match="duplicate key 'port'"):
            load_yaml("a: {&k port: 2000, *k: 3000}\n")
        with pytest.raises(DuplicateKeyError, match="duplicate key 'port'"):
            yaml.load("a: {&k port: 2000, *k: 3000}\n", Loader=DocumentLoader)

    def test_the_alias_is_named_and_placed_at_its_anchor(self) -> None:
        # The composer keeps no mark of the alias itself, only its anchor's.
        with pytest.raises(DuplicateKeyError) as caught:
            load_yaml("a:\n  &k port: 2000\n  other: 1\n  *k : 3000\n")
        assert (
            "found duplicate key 'port' (given again through an alias of the "
            "node anchored on line 2, column 3); a key may be given once"
        ) in str(caught.value)
        assert _problem_place(caught.value) == (2, 3)
        with pytest.raises(DuplicateKeyError) as caught:
            load_yaml("a: {&k port: 2000, *k: 3000}\n")
        assert "through an alias of the node anchored on line 1, column 5" in str(
            caught.value
        )
        assert _problem_place(caught.value) == (1, 5)

    def test_two_aliases_are_placed_at_their_anchor(self) -> None:
        with pytest.raises(DuplicateKeyError) as caught:
            load_yaml("x: &k port\ny: {*k: 1, b: [1, {c: 2}], *k: 2}\n")
        assert "through an alias of the node anchored on line 1, column 4" in str(
            caught.value
        )
        assert _problem_place(caught.value) == (1, 4)

    def test_an_alias_read_from_a_file_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "aliased.yaml"
        path.write_text("a:\n  &k port: 2000\n  *k : 3000\n", encoding="utf-8")
        with path.open(encoding="utf-8") as stream:
            with pytest.raises(DuplicateKeyError, match="through an alias") as caught:
                yaml.load(stream, Loader=DocumentLoader)
        mark = caught.value.problem_mark
        assert mark is not None
        assert mark.name == str(path)
        assert _problem_place(caught.value) == (2, 3)

    def test_a_plain_repeat_from_a_stream_of_sized_reads_is_refused(self) -> None:
        class _SizedReads:
            """A stream with only ``read(size)``, all PyYAML calls."""

            def __init__(self, text: str) -> None:
                self._text = text

            def read(self, size: int) -> str:
                chunk, self._text = self._text[:size], self._text[size:]
                return chunk

        with pytest.raises(DuplicateKeyError) as caught:
            # Not typeshed's SupportsRead, whose read() may omit the size.
            stream: Any = _SizedReads("p: 1\np: 2\n")
            yaml.load(stream, Loader=DocumentLoader)
        assert (
            "found duplicate key 'p' (first given on line 1, column 1); "
            "a key may be given once"
        ) in str(caught.value)
        assert _problem_place(caught.value) == (2, 1)

    def test_an_alias_key_of_another_mapping_is_still_read(self) -> None:
        text = "x: &k port\ny: {*k: 1, other: 2}\nz: {*k: 3}\n"
        assert load_yaml(text) == {
            "x": "port",
            "y": {"port": 1, "other": 2},
            "z": {"port": 3},
        }

    def test_an_alias_key_may_override_a_merged_one(self) -> None:
        text = (
            "base: &b {port: 1, j: 2}\nm:\n  <<: *b\n  &k port: 3\nn: {<<: *b, *k: 4}\n"
        )
        assert load_yaml(text) == {
            "base": {"port": 1, "j": 2},
            "m": {"port": 3, "j": 2},
            "n": {"port": 4, "j": 2},
        }

    def test_a_repeated_key_through_an_alias_in_a_merge_source_is_refused(
        self,
    ) -> None:
        with pytest.raises(DuplicateKeyError):
            load_yaml("base: &b {&k k: 1, *k: 2}\nm:\n  <<: *b\n")

    def test_load_document_refuses_it(self, tmp_path: Path) -> None:
        path = tmp_path / "document.yaml"
        path.write_text(_DUPLICATED, encoding="utf-8")
        with pytest.raises(yaml.YAMLError, match="duplicate key"):
            load_document(path)

    def test_the_draft_store_refuses_it_and_says_so(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = DraftStore(tmp_path)
        good = store.create(new_document())
        (tmp_path / "hand_edited.yaml").write_text(
            "id: hand_edited\ndocument:\n" + _indent(_DUPLICATED), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="duplicate key 'trigger'"):
            store.get("hand_edited")
        with caplog.at_level(logging.WARNING):
            assert [d.id for d in store.list()] == [good.id]
        assert "duplicate key 'trigger'" in caplog.text


def _problem_place(error: DuplicateKeyError) -> tuple[int, int]:
    """The line and column, from 1, *error* places the repeated key at."""
    mark = error.problem_mark
    assert mark is not None
    return mark.line + 1, mark.column + 1


def _indent(text: str) -> str:
    return "".join(f"  {line}\n" for line in text.splitlines())


class TestYaml12Strings:
    """What the web editor writes plain reads back as that text (#4587).

    The editor writes YAML 1.2, which quotes neither a date nor ``=`` nor
    ``<<``; YAML 1.1 read the first as a date a ``str`` field refuses and the
    others as tags nothing builds.
    """

    _PLAIN = (
        "2026-01-01",
        "2026-12-31 10:00:00",
        "2026-12-31T10:00:00Z",
        "2026-12-31t10:00:00.5+09:00",
        "=",
        "<<",
    )

    @pytest.mark.parametrize("title", _PLAIN)
    def test_a_plain_title_reads_back_as_written(
        self, title: str, tmp_path: Path
    ) -> None:
        document = new_document()
        text = dump_document_yaml(document)
        line = f"title: {document.title}\n"
        assert line in text
        text = text.replace(line, f"title: {title}\n", 1)
        path = tmp_path / "document.yaml"
        path.write_text(text, encoding="utf-8")
        assert load_document(path).title == title

    @pytest.mark.parametrize("written", _PLAIN)
    def test_a_plain_value_or_item_is_text(self, written: str) -> None:
        assert load_yaml(f"a: {written}\nb: [{written}]\n") == {
            "a": written,
            "b": [written],
        }

    @pytest.mark.parametrize("written", _PLAIN)
    def test_the_python_writer_still_round_trips(self, written: str) -> None:
        assert load_yaml(dump_yaml({"a": written})) == {"a": written}

    def test_an_explicit_timestamp_tag_still_makes_a_date(self) -> None:
        assert load_yaml("a: !!timestamp 2026-01-01\n") == {
            "a": datetime.date(2026, 1, 1)
        }

    def test_a_merge_key_still_merges(self) -> None:
        text = "base: &b {k: 1}\nm: {<<: *b, j: <<}\n"
        assert load_yaml(text) == {"base": {"k": 1}, "m": {"k": 1, "j": "<<"}}


class TestYaml12Integers:
    @pytest.mark.parametrize(
        ("written", "read"),
        [
            ("010", 10),
            ("0123", 123),
            ("-007", -7),
            ("+42", 42),
            ("0", 0),
            ("0o17", 15),
            ("0x1F", 31),
            ("1:30", "1:30"),
            ("1:30.5", "1:30.5"),
            ("1_000", "1_000"),
            ("0b101", "0b101"),
            ("1.5", 1.5),
            ("-2.0e+3", -2000.0),
            (".5", 0.5),
            ("1e3", 1000.0),
            ("2001-12-14", "2001-12-14"),
            ("~", None),
        ],
    )
    def test_a_plain_scalar_reads_as_yaml_1_2(self, written: str, read: Any) -> None:
        assert load_yaml(f"value: {written}\n") == {"value": read}

    @pytest.mark.parametrize(
        ("written", "read"),
        [
            ("1e1", 10.0),
            ("2e-3", 0.002),
            ("5E2", 500.0),
            ("-1e+2", -100.0),
            (".5e1", 5.0),
            ("1.e2", 100.0),
            ("1e-7", 1e-7),
            ("1.0e+3", 1000.0),
            ("1e", "1e"),
            ("e3", "e3"),
            ("1.2.3", "1.2.3"),
        ],
    )
    def test_an_exponent_needs_no_dot_or_sign(self, written: str, read: Any) -> None:
        # YAML 1.1 read 1e1 as text; YAML 1.2 and OmegaConf read it as 10.0.
        value = load_yaml(f"value: {written}\n")["value"]
        assert value == read and type(value) is type(read)

    def test_non_finite_floats_still_read(self) -> None:
        value = load_yaml("a: .inf\nb: -.inf\nc: .nan\n")
        assert value["a"] == float("inf") and value["b"] == float("-inf")
        assert value["c"] != value["c"]

    def test_an_explicit_int_tag_still_reads_yaml_1_1_spellings(self) -> None:
        assert load_yaml("a: !!int 0b11\nb: !!int '010'\n") == {"a": 3, "b": 10}

    def test_a_lanelet_id_with_a_leading_zero_is_its_decimal_value(self) -> None:
        document = new_document()
        text = dump_document_yaml(document).replace(
            "lanelet_id: 183", "lanelet_id: 0123", 1
        )
        assert "lanelet_id: 0123" in text
        reread = ScenarioDocument.model_validate(load_yaml(text))
        # YAML 1.1 read 0123 as octal 83.
        ids = [slot.lanelet_id for slot in reread.lanelet_slots()]
        assert 123 in ids and 83 not in ids

    @pytest.mark.parametrize(
        "value",
        [
            "09",
            "010",
            "0o17",
            "0x1F",
            "1:30",
            "-12",
            "+3",
            "1e3",
            "2e-3",
            "5E2",
            "1e-07",
            "1.",
            ".5",
            "yes",
            "inf",
            10,
            -4,
            1e-7,
            1e16,
            -2.5,
            1000.0,
        ],
    )
    def test_the_dumper_round_trips(self, value: Any) -> None:
        text = dump_yaml({"value": value})
        assert load_yaml(text) == {"value": value}
        assert yaml.safe_load(text) == {"value": value}

    def test_a_string_exponent_is_quoted(self) -> None:
        assert dump_yaml({"value": "1e3"}) == "value: '1e3'\n"

    def test_a_sweep_of_exponent_values_validates(self) -> None:
        raw = new_document().to_yaml_dict()
        raw.update(
            load_yaml(
                "parameters:\n"
                "  - {name: gap, default: 1e1, min: 0, max: 1e2}\n"
                "sweep:\n"
                "  constraints:\n"
                "    gap: [{type: values, values: [1e1, 2e1, 5.0]}]\n"
            )
        )
        raw["timeout_seconds"] = "${gap * 3}"
        document = ScenarioDocument.model_validate(raw)
        assert document.sweep is not None
        assert document.sweep.constraints["gap"][0]["values"] == [10.0, 20.0, 5.0]
        issues = validate_document(document).issues
        assert [i for i in issues if i.path.startswith("sweep")] == []

    def test_a_document_round_trips(self) -> None:
        document = new_document()
        text = dump_document_yaml(document)
        assert ScenarioDocument.model_validate(load_yaml(text)) == document


@pytest.mark.parametrize(
    "text",
    [
        "[" * 100_000 + "]" * 100_000,
        "- " * 100_000 + "x",
        "{a: " * 50_000 + "1" + "}" * 50_000,
    ],
    ids=["flow-sequences", "block-sequences", "flow-mappings"],
)
def test_a_document_nested_too_deep_is_refused_not_a_crash(text: str) -> None:
    """PyYAML's C composer recurses without a limit and crashes the process
    on such a document; it is refused as unreadable instead (#2957)."""
    with pytest.raises(yaml.YAMLError, match="nests deeper than"):
        load_yaml(text)


@pytest.mark.parametrize(
    ("opening", "closing"),
    [("[", "]"), ("{a: ", "}")],
    ids=["sequences", "mappings"],
)
def test_a_document_as_deep_as_allowed_is_read(opening: str, closing: str) -> None:
    depth = persistence.MAX_YAML_NESTING
    assert load_yaml(opening * depth + "1" * (opening == "{a: ") + closing * depth)
    with pytest.raises(yaml.YAMLError, match="nests deeper than"):
        load_yaml(
            opening * (depth + 1) + "1" * (opening == "{a: ") + closing * (depth + 1)
        )


def test_a_value_python_cannot_encode_is_a_yaml_error() -> None:
    """The nesting check reads the text as the loader does, so what it
    cannot read is the loader's YAMLError too (#1963)."""
    with pytest.raises(yaml.YAMLError):
        load_yaml("a: \ud800\n")


@pytest.mark.parametrize(
    ("text", "raised"),
    [
        ("k: !!bool maybe", KeyError),
        ("k: !!int ''", IndexError),
        ("k: !!int", IndexError),
        ("k: !!float ''", IndexError),
        ("k: !!float", IndexError),
        ("k: !!timestamp foo", AttributeError),
    ],
)
def test_an_explicit_tag_its_value_does_not_fit_is_a_yaml_error(
    text: str, raised: type[Exception]
) -> None:
    """PyYAML's constructors index, look up and call on a tagged value without
    checking it; what they raise is the loader's YAMLError, not a 500
    (#3112)."""
    with pytest.raises(yaml.YAMLError, match="tagged value") as caught:
        load_yaml(text)
    assert isinstance(caught.value.__cause__, raised)


@pytest.mark.parametrize("error", [LookupError, KeyError, AttributeError, TypeError])
def test_every_error_a_constructor_raises_is_a_yaml_error(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(loader: Any, node: Any) -> Any:
        raise error("boom")

    monkeypatch.setitem(persistence.DocumentLoader.yaml_constructors, "!boom", _boom)
    with pytest.raises(yaml.YAMLError, match="boom"):
        load_yaml("k: !boom x")


def test_a_repeated_key_is_still_a_duplicate_key_error() -> None:
    with pytest.raises(DuplicateKeyError):
        load_yaml("a: 1\na: 2\n")


def test_a_draft_with_a_badly_tagged_value_is_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = DraftStore(tmp_path)
    good = store.create(new_document())
    bad = store.create(new_document())
    path = store.path_for(bad.id)
    path.write_text(
        "notes: !!bool maybe\n" + path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not a draft"):
        store.get(bad.id)
    with caplog.at_level(logging.WARNING):
        assert [d.id for d in store.list()] == [good.id]
    assert any(bad.id in r.getMessage() for r in caplog.records)


def test_a_file_that_is_not_yaml_is_skipped_without_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = DraftStore(tmp_path)
    good = store.create(new_document())
    (tmp_path / "notes.yaml").write_text("a: [1\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert [d.id for d in store.list()] == [good.id]
    assert not caplog.records


def test_a_draft_whose_document_is_invalid_is_skipped_and_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A typo'd key, refused by the models, is most likely a hand edit: the
    list skips the draft with a warning, as for a repeated key (#3112)."""
    store = DraftStore(tmp_path)
    good = store.create(new_document())
    bad = store.create(new_document())
    path = store.path_for(bad.id)
    text = path.read_text(encoding="utf-8")
    assert "timeout_seconds:" in text
    path.write_text(text.replace("timeout_seconds:", "timeout_secs:", 1), "utf-8")
    with caplog.at_level(logging.WARNING):
        assert [d.id for d in store.list()] == [good.id]
    assert path.name in caplog.text
    assert "timeout_secs" in caplog.text
    assert path.exists()
