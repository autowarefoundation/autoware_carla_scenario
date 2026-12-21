"""``batch_results.json`` as batch_report lays it out (#560).

The module writes the file as text, a member at a time.  These tests hold
that layout to what
``json.dumps(entries, indent=2, ensure_ascii=False)`` gives.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.batch_report import write_batch_result_json
from autoware_carla_scenario.conditions.base import ConditionStatus, ScenarioResult
from autoware_carla_scenario.json_finite import finite_json


class _Result:
    """A result as batch_report reads one; *recording* ``False``: no attribute."""

    def __init__(self, data: dict[str, Any], recording: Any = None) -> None:
        self._data = data
        self.passed = bool(data.get("passed", False))
        self.message = ""
        self.elapsed_seconds = 0.0
        self.condition_statuses: list[Any] = []
        self.failure = None
        if recording is not False:
            self.rerun_recording = recording

    def to_dict(self) -> dict[str, Any]:
        return self._data


_DETAILED = {
    "passed": False,
    "message": "line one\nline two",
    "details": {"gap": [1.5, {"to": "日本語 ü"}], "none": {}, "empty": []},
}

_EXPECTED = """[
  {
    "scenario": "cut_in",
    "overrides": [
      "speed=10",
      "name=ü"
    ],
    "passed": false,
    "message": "line one\\nline two",
    "details": {
      "gap": [
        1.5,
        {
          "to": "日本語 ü"
        }
      ],
      "none": {},
      "empty": []
    },
    "rerun_error": "conversion failed: ü"
  },
  {
    "scenario": "lane_change",
    "overrides": [],
    "error": true
  }
]"""


def test_the_file_is_laid_out_as_json_dumps_with_indent_2(tmp_path: Path) -> None:
    path = write_batch_result_json(
        ["cut_in", "lane_change"],
        [_Result(_DETAILED, recording="a.rrd"), _Result({}, recording=False)],
        tmp_path,
        overrides=[["speed=10", "name=ü"], []],
        errored=[1],
        rerun_errors={0: "conversion failed: ü"},
    )

    text = path.read_text(encoding="utf-8")
    assert text == _EXPECTED
    assert text == json.dumps(json.loads(text), indent=2, ensure_ascii=False)


def test_an_entry_without_overrides_or_errors_has_the_result_members_only(
    tmp_path: Path,
) -> None:
    path = write_batch_result_json(
        ["stop"], [_Result({"passed": True, "elapsed_seconds": 2.0})], tmp_path
    )

    assert path.read_text(encoding="utf-8") == (
        '[\n  {\n    "scenario": "stop",\n    "passed": true,\n'
        '    "elapsed_seconds": 2.0\n  }\n]'
    )


def test_an_empty_batch_writes_an_empty_list(tmp_path: Path) -> None:
    path = write_batch_result_json([], [], tmp_path, overrides=[])

    assert path.name == "batch_results.json"
    assert path.read_text(encoding="utf-8") == "[]"


def _merged(
    names: list[str],
    results: list[_Result],
    overrides: list[list[str]] | None,
    errored: list[int],
    rerun_errors: dict[int, str],
) -> str:
    """The file as the dict merge before #560 wrote it, but strict JSON: a
    float that is not finite as null, as the result's own JSON (#2762)."""
    return json.dumps(
        [
            {
                "scenario": name,
                **({"overrides": overrides[i]} if overrides is not None else {}),
                **finite_json(result.to_dict()),
                **({"error": True} if i in errored else {}),
                **({"rerun_error": rerun_errors[i]} if i in rerun_errors else {}),
            }
            for i, (name, result) in enumerate(zip(names, results))
        ],
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )


_VALUES: dict[str, Any] = {
    "passed": True,
    "none": None,
    "int": -3,
    "big": 10**20,
    "float": 0.1 + 0.2,
    "exp": 1e-7,
    "nan": float("nan"),
    "inf": float("inf"),
    "-inf": float("-inf"),
    "escapes": 'quote " backslash \\ tab \t ctrl \x01 sep   emoji \U0001f697',
    'key "with" \\ escapes\n': "ü",
    "nested": [[], {}, [1, [2, {"a": [None, False]}]], {"b": {"c": {}}}],
}

# Keys of the result's dict that the entry also sets: the merge wrote each
# once, at its first place, with its last value.
_COLLIDING: dict[str, Any] = {
    "error": "from the result",
    "passed": False,
    "scenario": "from the result",
    "rerun_error": ["from", "the", "result"],
    "overrides": {"from": "the result"},
}


@pytest.mark.parametrize(
    ("data", "overrides", "errored", "rerun_errors"),
    [
        (_VALUES, None, [], {}),
        (_VALUES, [["x=1"]], [0], {0: "why"}),
        (_COLLIDING, None, [], {}),
        (_COLLIDING, [["x=1"]], [], {}),
        (_COLLIDING, None, [0], {0: "why"}),
        (_COLLIDING, [["x=1"]], [0], {0: "why"}),
    ],
)
def test_the_file_is_what_the_dict_merge_wrote(
    tmp_path: Path,
    data: dict[str, Any],
    overrides: list[list[str]] | None,
    errored: list[int],
    rerun_errors: dict[int, str],
) -> None:
    # A recording to fail: a rerun_error is written beside one only (#2819).
    results = [_Result(data, recording="a.rrd")]
    path = write_batch_result_json(
        ["case"],
        results,
        tmp_path,
        overrides=overrides,
        errored=errored,
        rerun_errors=rerun_errors,
    )

    text = path.read_text(encoding="utf-8")
    assert text == _merged(["case"], results, overrides, errored, rerun_errors)
    assert len(json.loads(text)[0]) == text.count('\n    "')


def test_a_rerun_error_of_no_recording_is_not_written(tmp_path: Path) -> None:
    """#2819: a case's rerun_error is written beside the recording its result
    names; with none named (no attribute, or None) there is none it is of."""
    path = write_batch_result_json(
        ["a", "b", "c"],
        [
            _Result({"passed": True}, recording="a.rrd"),
            _Result({"passed": True}),
            _Result({"passed": True}, recording=False),
        ],
        tmp_path,
        rerun_errors={0: "E: a", 1: "E: b", 2: "E: c", 3: "E: none"},
    )

    entries = json.loads(path.read_text(encoding="utf-8"))
    assert [e.get("rerun_error") for e in entries] == ["E: a", None, None]


def test_pending_writes_the_cases_not_run_yet_as_slurm_does(tmp_path: Path) -> None:
    # A batch cut short lists the cases it did not run, so scenario-gate
    # does not judge the ones that finished alone (#1831).
    path = write_batch_result_json(
        ["a", "b ü", "c"],
        [_Result({"passed": True})],
        tmp_path,
        overrides=[["x=1"], ["x=2"], ["x=3"]],
        pending=True,
    )
    text = path.read_text(encoding="utf-8")
    pending = {
        "passed": None,
        "message": "No result yet (the batch has not run this case)",
        "elapsed_seconds": None,
        "pending": True,
    }
    entries = [
        {"scenario": "a", "overrides": ["x=1"], "passed": True},
        {"scenario": "b ü", "overrides": ["x=2"], **pending},
        {"scenario": "c", "overrides": ["x=3"], **pending},
    ]
    assert text == json.dumps(entries, indent=2, ensure_ascii=False)


def test_pending_without_overrides_or_with_every_case_run(tmp_path: Path) -> None:
    path = write_batch_result_json(["a", "b"], [], tmp_path, pending=True)
    assert [e.get("overrides", "none") for e in json.loads(path.read_text())] == [
        "none",
        "none",
    ]
    assert all(e["pending"] for e in json.loads(path.read_text()))
    # Every case run: nothing pending, the file as it always was.
    with_pending = write_batch_result_json(
        ["a"], [_Result({"passed": True})], tmp_path / "p", pending=True
    ).read_text()
    without = write_batch_result_json(
        ["a"], [_Result({"passed": True})], tmp_path / "q"
    ).read_text()
    assert with_pending == without


def test_names_past_the_results_are_left_out_without_pending(tmp_path: Path) -> None:
    path = write_batch_result_json(["a", "b"], [_Result({"passed": True})], tmp_path)
    assert [e["scenario"] for e in json.loads(path.read_text())] == ["a"]


def test_stems_are_written_in_every_entry_pending_ones_too(tmp_path: Path) -> None:
    """Each entry names its case's file stem, by which a batch resumed into
    its own directory removes the outputs of the cases it runs again (#1957);
    the batch's stem wins over one in the result."""
    path = write_batch_result_json(
        ["a", "b", "c"],
        [_Result({"passed": True, "stem": "ignored"}), _Result({"passed": False})],
        tmp_path,
        overrides=[["x=1"], ["x=2"], ["x=3"]],
        pending=True,
        stems=["S", "S-1", "S-2"],
    )
    entries = json.loads(path.read_text(encoding="utf-8"))
    assert [list(e)[:3] for e in entries] == [["scenario", "overrides", "stem"]] * 3
    assert [e["stem"] for e in entries] == ["S", "S-1", "S-2"]
    assert entries[2]["pending"] is True
    # Without stems, none is written.
    plain = write_batch_result_json(["a"], [_Result({"passed": True})], tmp_path / "p")
    assert "stem" not in json.loads(plain.read_text())[0]


# ---------------------------------------------------------------------------
# The summary's name, the check of a stem it names and a member's layout: one
# of each, shared by batch_resume, gate.unrecorded and gate.errored (#2231)
# ---------------------------------------------------------------------------


def test_the_summary_has_one_name(tmp_path: Path) -> None:
    from autoware_carla_scenario import batch_report, batch_resume
    from autoware_carla_scenario.gate import evaluate, unrecorded

    assert batch_report.BATCH_RESULTS == "batch_results.json"
    for module in (batch_resume, unrecorded, evaluate):
        assert module.BATCH_RESULTS is batch_report.BATCH_RESULTS
    written = write_batch_result_json(["a"], [_Result({"passed": True})], tmp_path)
    assert written == tmp_path / batch_report.BATCH_RESULTS


@pytest.mark.parametrize(
    ("stem", "plain"),
    [
        ("run", True),
        ("Run-1", True),
        ("ünï", True),
        (".hidden", True),
        ("...", True),
        ("", False),
        (".", False),
        ("..", False),
        ("a/b", False),
        ("/abs", False),
        ("trailing/", False),
        ("a\\b", False),
        ("a\0b", False),
    ],
)
def test_a_plain_stem_names_a_file_of_its_own(stem: str, plain: bool) -> None:
    from autoware_carla_scenario.batch_report import is_plain_stem

    assert is_plain_stem(stem) is plain


_MEMBERS: list[Any] = [
    "text",
    'ünï\n"q"',
    0,
    -1.5,
    True,
    None,
    [],
    {},
    [1, [2, {"a": [3]}]],
    {"k": {"n": [None, "x"]}},
]


@pytest.mark.parametrize("value", _MEMBERS)
def test_a_member_is_laid_out_as_json_dumps_lays_it_out(value: Any) -> None:
    from autoware_carla_scenario.batch_report import json_member

    single = json.dumps({"key": value}, indent=2, ensure_ascii=False)
    other = json.dumps({"other": 1}, indent=2, ensure_ascii=False)
    # At the top: the document is the object (gate.errored's marker).
    assert "{\n" + ",\n".join([json_member(single), json_member(other)]) + "\n}" == (
        json.dumps({"key": value, "other": 1}, indent=2, ensure_ascii=False)
    )
    # An entry of an array (a batch's summary), and one level deeper still.
    entry = "  {\n" + json_member(single, 1) + "\n  }"
    assert "[\n" + entry + "\n]" == json.dumps(
        [{"key": value}], indent=2, ensure_ascii=False
    )
    deeper = "    {\n" + json_member(single, 2) + "\n    }"
    assert "[\n  [\n" + deeper + "\n  ]\n]" == json.dumps(
        [[{"key": value}]], indent=2, ensure_ascii=False
    )


def test_the_marker_lays_out_its_members_with_the_shared_layout() -> None:
    from autoware_carla_scenario import batch_report
    from autoware_carla_scenario.gate import errored

    assert errored._member is batch_report.json_member


def _strict(text: str) -> Any:
    """*text* as a strict parser (``JSON.parse``, jq) reads it: ``NaN`` and
    ``Infinity`` are not JSON."""

    def refuse(constant: str) -> Any:
        raise ValueError(f"not JSON: {constant}")

    return json.loads(text, parse_constant=refuse)


def test_a_value_that_is_not_finite_is_written_as_the_result_writes_it(
    tmp_path: Path,
) -> None:
    # The summary held NaN and Infinity where the result's own JSON holds
    # null (#2762).
    result = ScenarioResult(
        True,
        "ok",
        3.0,
        [
            ConditionStatus(
                "fail[0](ttc)",
                False,
                "min TTC",
                "TTCCondition",
                "fail",
                {
                    "min_ttc_s": float("inf"),
                    "x": float("nan"),
                    "gaps": (1.0, float("-inf")),
                },
            )
        ],
    )
    other = _Result({"passed": True, "elapsed_seconds": float("nan")})
    path = write_batch_result_json(["S", "T"], [result, other], tmp_path)

    text = path.read_text(encoding="utf-8")
    entries = _strict(text)
    own = _strict(result.to_json())
    assert entries[0] == {"scenario": "S", **own}
    assert entries[0]["condition_statuses"][0]["details"] == {
        "min_ttc_s": None,
        "x": None,
        "gaps": [1.0, None],
    }
    assert entries[1] == {"scenario": "T", "passed": True, "elapsed_seconds": None}
    assert text == json.dumps(entries, indent=2, ensure_ascii=False)


def test_a_lone_surrogate_is_written_as_its_json_escape(tmp_path: Path) -> None:
    """An error naming a file whose name is not UTF-8 holds a lone surrogate,
    which no UTF-8 file can: it is written as its JSON escape, which reads
    back as the same string, rather than cost the batch its summary; other
    text is written as it reads (#3482)."""
    import os

    bad = os.fsdecode(b"/data/carte_\xe9t\xe9/lanelet2_map.osm")
    message = f"Errored after 1 attempt(s): cannot read '{bad}'"
    results = [
        ScenarioResult(False, message, 0.0),
        ScenarioResult(True, "été", 1.0),
    ]
    path = write_batch_result_json(
        ["A", "B\udfff"],
        results,
        tmp_path,
        overrides=[["map=" + bad], []],
        errored={0},
        stems=["A-1", "B-2"],
    )
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    assert "carte_\\udce9t\\udce9" in text
    assert '"scenario": "B\\udfff"' in text
    assert '"message": "été"' in text
    data = json.loads(text)
    assert data[0]["message"] == message
    assert data[0]["overrides"] == ["map=" + bad]
    assert data[0]["error"] is True
    assert data[1]["scenario"] == "B\udfff"
    # The text is what json.dumps gives, but for the escapes.
    expected = json.dumps(
        [
            {
                "scenario": "A",
                "overrides": ["map=" + bad],
                "stem": "A-1",
                **finite_json(results[0].to_dict()),
                "error": True,
            },
            {
                "scenario": "B\udfff",
                "overrides": [],
                "stem": "B-2",
                **finite_json(results[1].to_dict()),
            },
        ],
        indent=2,
        ensure_ascii=False,
    )
    assert raw == expected.encode("utf-8", "backslashreplace")


def _surrogate_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, errors: str
) -> tuple[bool, str, Path]:
    """print_summary of a batch whose every printed text holds a lone
    surrogate, to a UTF-8 stdout with *errors*: (all passed, the bytes it
    printed as UTF-8 with backslash escapes, the batch directory)."""
    import io
    import os
    import sys

    from autoware_carla_scenario.batch_report import print_summary
    from autoware_carla_scenario.failure import Failure, FailureCategory

    bad = os.fsdecode(b"caf\xe9")
    output_dir = tmp_path / bad
    status = ConditionStatus(
        label=f"fail[0]({bad})",
        satisfied=True,
        message=f"reached {bad}",
        condition_type="ReachCondition",
        role="fail",
        details={},
    )
    failure = Failure(
        f"fail[0]({bad})", FailureCategory.PROGRESS, 1.0, "late", detail=f"at {bad}"
    )
    results = [
        ScenarioResult(
            False,
            f"cannot read {bad}\nsecond {bad}",
            1.0,
            condition_statuses=[status],
            failure=failure,
            rerun_recording=f"{bad}.rrd",
        ),
        ScenarioResult(True, "ok", 2.0, rerun_recording=f"{bad}-2.rrd"),
    ]
    buffer = io.BytesIO()
    stdout = io.TextIOWrapper(buffer, encoding="utf-8", errors=errors)
    monkeypatch.setattr(sys, "stdout", stdout)
    passed = print_summary(
        [f"A-{bad}", "B"],
        results,
        output_dir,
        errored={0},
        rerun_errors={1: f"cannot write {bad}-2.rrd"},
    )
    stdout.flush()
    return passed, buffer.getvalue().decode("utf-8", "backslashreplace"), output_dir


def test_a_lone_surrogate_prints_as_a_backslash_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A case's name, failure category, message lines, condition label and
    message, recording and recording error, and the result JSON's path can
    each hold a lone surrogate (a file name that is not UTF-8): a strict
    stdout prints each
    as a backslash escape, and the whole table and its verdict are printed
    and the summary written, rather than a UnicodeEncodeError part way
    (#3913)."""
    passed, out, output_dir = _surrogate_summary(tmp_path, monkeypatch, "strict")
    assert passed is False
    assert "  [ERROR] A-caf\\udce9 (1.0s)" in out
    assert "         [progress: at caf\\udce9]\n" in out
    assert "         cannot read caf\\udce9\n         second caf\\udce9\n" in out
    assert "    [OK] fail[0](caf\\udce9) : reached caf\\udce9" in out
    assert "    Rerun: caf\\udce9.rrd\n" in out
    assert "  [FAILED] B: cannot write caf\\udce9-2.rrd\n" in out
    assert "caf\\udce9/batch_results.json\n" in out
    assert out.endswith("1/2 scenarios passed, 1 errored\n" + "=" * 60 + "\n")
    assert (output_dir / "batch_results.json").is_file()


def test_a_surrogateescape_stdout_prints_the_file_name_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stdout that writes a surrogate back as its byte (the C locale, UTF-8
    mode) prints a name that is not UTF-8 as the bytes it is (#3913)."""
    passed, out, _ = _surrogate_summary(tmp_path, monkeypatch, "surrogateescape")
    assert passed is False
    # The byte \xe9 comes back, which UTF-8 decoding shows as \xe9.
    assert "  [ERROR] A-caf\\xe9 (1.0s)" in out
    assert "1/2 scenarios passed, 1 errored" in out
