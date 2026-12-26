"""``scenario-document compare-runs``: are two runs the same scenario?"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, Optional

import pytest

from autoware_carla_scenario.authoring.document_cli import main
from autoware_carla_scenario.authoring.run_comparison import (
    RunReadError,
    compare_runs,
)


def _run(
    directory: Path,
    *,
    passed: bool = True,
    goal_at: Optional[float] = 2.0,
    npc_speed: float = 10.0,
    ego_offset: float = 0.0,
    message: str = "reached",
    ego_id: int = 7,
    roles: tuple[str, ...] = ("ego", "npc"),
    end: float = 2.0,
    npc_ticks: Optional[range] = None,
    before_tick: Optional[dict[int, list[dict[str, Any]]]] = None,
    result_extra: Optional[dict[str, Any]] = None,
) -> Path:
    """Write a run: an ego and an npc driving along x at 20 Hz until *end*,
    the pass condition first satisfied at *goal_at*.

    The npc is in the ticks *npc_ticks* (all of them by default), with an
    ``actor_gone`` record before the first tick after them;
    *before_tick* holds the records to write before a tick (``prop`` and
    ``prop_gone`` records), by its step, with their ``frame`` and ``t``
    filled in."""
    directory.mkdir(parents=True)
    ids = {"ego": ego_id, "npc": ego_id + 1, "npc2": ego_id + 2}
    records: list[dict[str, Any]] = [{"type": "world", "episode": ego_id}]
    records += [
        {"type": "actor", "id": ids[role], "type_id": "vehicle.x", "role": role}
        for role in roles
    ]
    steps = round(end / 0.05)
    for step in range(steps + 1):
        t = round(step * 0.05, 3)
        frame = 100 + ego_id + step
        positions = {"ego": (5.0 * t + ego_offset, 0.0), "npc": (npc_speed * t, 3.5)}
        positions["npc2"] = (0.0, 7.0)
        present = [
            role
            for role in roles
            if role != "npc" or npc_ticks is None or step in npc_ticks
        ]
        if npc_ticks is not None and npc_ticks and step == npc_ticks[-1] + 1:
            records.append(
                {"type": "actor_gone", "id": ids["npc"], "frame": frame, "t": t}
            )
        for record in (before_tick or {}).get(step, []):
            records.append({**record, "frame": frame, "t": t})
        records.append(
            {
                "type": "tick",
                "frame": frame,
                "t": t,
                "actors": [
                    [ids[role], *positions[role], 0, 0, 0, 0, 0, 0, 0]
                    for role in present
                ],
            }
        )
        records.append(
            {
                "type": "condition",
                "frame": 100 + step,
                "t": t,
                "role": "pass",
                "index": 0,
                "label": "goal",
                "satisfied": goal_at is not None and t >= goal_at,
            }
        )
    (directory / "S.trajectory.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    result = {
        "passed": passed,
        "message": message,
        "elapsed_seconds": end,
        "condition_statuses": [
            {
                "label": "pass[0](goal)",
                "satisfied": goal_at is not None,
                "message": message,
            },
            {"label": "fail[0](collision)", "satisfied": not passed, "message": ""},
        ],
        "environment": {"host": str(directory)},
        **(result_extra or {}),
    }
    (directory / "S_result.json").write_text(json.dumps(result))
    return directory


def test_the_same_run_is_compatible(tmp_path: Path) -> None:
    # Ids, frames and the environment are each run's own.
    comparison = compare_runs(_run(tmp_path / "a"), _run(tmp_path / "b", ego_id=40))
    assert comparison.compatible
    assert comparison.breaking == comparison.notes == []
    assert comparison.max_drift_m == {"ego": 0.0, "npc": 0.0}


def test_a_changed_verdict_breaks(tmp_path: Path) -> None:
    comparison = compare_runs(
        _run(tmp_path / "a"), _run(tmp_path / "b", passed=False, message="hit")
    )
    assert not comparison.compatible
    assert "verdict: passed before, failed after (hit)" in comparison.breaking
    assert any("fail[0](collision)" in line for line in comparison.breaking)


#: What a result an invalid condition ended adds (#4212), ``passed`` false.
_INVALID = {
    "verdict": "invalid",
    "invalid": {"condition": "invalid[0](npc_not_spawned)", "message": "no npc"},
}


@pytest.mark.parametrize(
    ("before", "after", "line"),
    [
        (
            {"passed": False},
            {"passed": False, "result_extra": _INVALID},
            "failed before, invalid after",
        ),
        (
            {"passed": False, "result_extra": _INVALID},
            {"passed": False},
            "invalid before, failed after",
        ),
        (
            {},
            {"passed": False, "result_extra": _INVALID},
            "passed before, invalid after",
        ),
        # Either key says it.
        (
            {"passed": False},
            {"passed": False, "result_extra": {"invalid": _INVALID["invalid"]}},
            "failed before, invalid after",
        ),
        (
            {"passed": False},
            {"passed": False, "result_extra": {"verdict": "invalid"}},
            "failed before, invalid after",
        ),
    ],
)
def test_an_invalid_run_is_its_own_verdict(
    tmp_path: Path, before: dict[str, Any], after: dict[str, Any], line: str
) -> None:
    # A run that was not tested is not a failure (#4228).
    comparison = compare_runs(
        _run(tmp_path / "a", **before), _run(tmp_path / "b", **after, message="m")
    )
    assert f"verdict: {line} (m)" in comparison.breaking


def test_two_invalid_runs_share_their_verdict(tmp_path: Path) -> None:
    comparison = compare_runs(
        _run(tmp_path / "a", passed=False, result_extra=_INVALID),
        _run(tmp_path / "b", passed=False, result_extra=_INVALID),
    )
    assert comparison.compatible, comparison.breaking
    assert not any(line.startswith("verdict:") for line in comparison.breaking)


def test_a_result_with_a_null_invalid_keeps_its_verdict(tmp_path: Path) -> None:
    comparison = compare_runs(
        _run(tmp_path / "a", passed=False, result_extra={"invalid": None}),
        _run(tmp_path / "b", passed=False),
    )
    assert comparison.compatible, comparison.breaking


def test_a_condition_that_no_longer_holds_breaks(tmp_path: Path) -> None:
    comparison = compare_runs(_run(tmp_path / "a"), _run(tmp_path / "b", goal_at=None))
    assert any(
        "pass[0](goal): satisfied before, not after" in line
        for line in comparison.breaking
    )


def test_drift_within_tolerance_is_a_note(tmp_path: Path) -> None:
    comparison = compare_runs(
        _run(tmp_path / "a"), _run(tmp_path / "b", ego_offset=0.3)
    )
    assert comparison.compatible
    assert comparison.max_drift_m["ego"] == pytest.approx(0.3)
    assert any("actor ego: drifted at most" in note for note in comparison.notes)


def test_drift_beyond_tolerance_breaks(tmp_path: Path) -> None:
    a, b = _run(tmp_path / "a"), _run(tmp_path / "b", npc_speed=11.0)
    comparison = compare_runs(a, b)
    assert any("actor npc: drifted 2.00 m" in line for line in comparison.breaking)
    assert compare_runs(a, b, position_tolerance=3.0).compatible


def test_a_condition_holding_later_breaks_beyond_tolerance(tmp_path: Path) -> None:
    a = _run(tmp_path / "a")
    late = _run(tmp_path / "late", goal_at=1.0 + 1.0, end=3.0)
    comparison = compare_runs(a, late)
    assert "run length: 2.00 s -> 3.00 s" in comparison.breaking
    slightly = _run(tmp_path / "slightly", goal_at=1.8)
    comparison = compare_runs(a, slightly)
    assert comparison.compatible
    assert (
        "condition pass[0](goal): first satisfied at 2.00 s -> 1.80 s"
        in comparison.notes
    )


def test_a_changed_message_is_a_note(tmp_path: Path) -> None:
    comparison = compare_runs(
        _run(tmp_path / "a"), _run(tmp_path / "b", message="arrived")
    )
    assert comparison.compatible
    assert any("message 'reached' -> 'arrived'" in n for n in comparison.notes)


def test_an_actor_in_one_run_only_breaks(tmp_path: Path) -> None:
    comparison = compare_runs(
        _run(tmp_path / "a"), _run(tmp_path / "b", roles=("ego", "npc", "npc2"))
    )
    assert "actor npc2: only after" in comparison.breaking


def test_an_actor_gone_in_one_run_only_breaks(tmp_path: Path) -> None:
    """#3817: the npc is in the first 4 ticks of the run after, then gone;
    the 4 times both runs share agree, which alone read as compatible."""
    a = _run(tmp_path / "a", end=5.0)
    b = _run(tmp_path / "b", end=5.0, npc_ticks=range(4))
    comparison = compare_runs(a, b)
    assert not comparison.compatible
    assert comparison.breaking == ["actor npc: gone at 0.20 s after, not before"]
    assert compare_runs(b, a).breaking == [
        "actor npc: gone at 0.20 s before, not after"
    ]


def test_an_actor_gone_at_another_time_breaks_beyond_tolerance(
    tmp_path: Path,
) -> None:
    a = _run(tmp_path / "a", end=5.0, npc_ticks=range(40))
    much = _run(tmp_path / "much", end=5.0, npc_ticks=range(60))
    assert compare_runs(a, much).breaking == ["actor npc: gone at 2.00 s -> 3.00 s"]
    assert compare_runs(a, much, time_tolerance=1.5).notes == [
        "actor npc: gone at 2.00 s -> 3.00 s"
    ]
    slightly = _run(tmp_path / "slightly", end=5.0, npc_ticks=range(44))
    comparison = compare_runs(a, slightly)
    assert comparison.compatible
    assert comparison.notes == ["actor npc: gone at 2.00 s -> 2.20 s"]


def test_an_actor_appearing_at_another_time_breaks_beyond_tolerance(
    tmp_path: Path,
) -> None:
    a = _run(tmp_path / "a", end=5.0)
    late = _run(tmp_path / "late", end=5.0, npc_ticks=range(40, 101))
    assert compare_runs(a, late).breaking == ["actor npc: appeared at 0.00 s -> 2.00 s"]
    slightly = _run(tmp_path / "slightly", end=5.0, npc_ticks=range(4, 101))
    comparison = compare_runs(a, slightly)
    assert comparison.compatible
    assert comparison.notes == ["actor npc: appeared at 0.00 s -> 0.20 s"]


def _prop(
    x: float,
    y: float = 0.0,
    *,
    name: Optional[str] = "cone1",
    type_id: str = "static.prop.trafficcone01",
    id: int = 90,
) -> dict[str, Any]:
    return {
        "type": "prop",
        "id": id,
        "type_id": type_id,
        "name": name,
        "extent": [0.2, 0.2, 0.4],
        "center": [0.0, 0.0, 0.4],
        "pose": [x, y, 0.0, 0.0, 0.0, 90.0],
    }


def test_the_same_props_are_compatible(tmp_path: Path) -> None:
    props = {0: [_prop(10.0), _prop(20.0, name=None, id=91)]}
    # Each run's ids are its own.
    other = {0: [_prop(10.0, id=50), _prop(20.0, name=None, id=51)]}
    comparison = compare_runs(
        _run(tmp_path / "a", before_tick=props),
        _run(tmp_path / "b", before_tick=other),
    )
    assert comparison.compatible
    assert comparison.breaking == comparison.notes == []


def test_a_prop_in_one_run_only_breaks(tmp_path: Path) -> None:
    """#3818: props are in no tick, only in ``prop`` records."""
    a = _run(tmp_path / "a", before_tick={0: [_prop(10.0)]})
    c = _run(tmp_path / "c")
    assert compare_runs(a, c).breaking == ["prop cone1: only before"]
    assert compare_runs(c, a).breaking == ["prop cone1: only after"]


def test_a_moved_prop_breaks_beyond_tolerance(tmp_path: Path) -> None:
    """#3818: the same prop at (10, 0) and at (50, 30)."""
    a = _run(tmp_path / "a", before_tick={0: [_prop(10.0)]})
    b = _run(tmp_path / "b", before_tick={0: [_prop(50.0, 30.0)]})
    assert compare_runs(a, b).breaking == [
        "prop cone1: stood 50.00 m apart (more than 0.5 m)"
    ]
    near = _run(tmp_path / "near", before_tick={0: [_prop(10.3)]})
    comparison = compare_runs(a, near)
    assert comparison.compatible
    assert comparison.notes == ["prop cone1: stood at most 0.300 m apart"]


def test_a_prop_knocked_aside_in_one_run_breaks(tmp_path: Path) -> None:
    # Its later ``prop`` record holds where it was moved to.
    a = _run(tmp_path / "a", before_tick={0: [_prop(10.0)]})
    b = _run(tmp_path / "b", before_tick={0: [_prop(10.0)], 20: [_prop(12.0)]})
    assert compare_runs(a, b).breaking == [
        "prop cone1: stood 2.00 m apart (more than 0.5 m)"
    ]


def test_a_prop_with_another_blueprint_breaks(tmp_path: Path) -> None:
    a = _run(tmp_path / "a", before_tick={0: [_prop(10.0)]})
    b = _run(
        tmp_path / "b",
        before_tick={0: [_prop(10.0, type_id="static.prop.streetbarrier")]},
    )
    assert compare_runs(a, b).breaking == [
        "prop cone1: blueprint static.prop.trafficcone01 before, "
        "static.prop.streetbarrier after"
    ]


def test_a_prop_gone_in_one_run_only_breaks(tmp_path: Path) -> None:
    gone = {"type": "prop_gone", "id": 90}
    a = _run(tmp_path / "a", before_tick={0: [_prop(10.0)]})
    b = _run(tmp_path / "b", before_tick={0: [_prop(10.0)], 10: [gone]})
    assert compare_runs(a, b).breaking == [
        "prop cone1: gone at 0.50 s after, not before"
    ]
    c = _run(tmp_path / "c", before_tick={0: [_prop(10.0)], 30: [gone]})
    assert compare_runs(b, c).breaking == ["prop cone1: gone at 0.50 s -> 1.50 s"]
    late = _run(tmp_path / "late", before_tick={20: [_prop(10.0)]})
    assert compare_runs(a, late).breaking == [
        "prop cone1: appeared at 0.00 s -> 1.00 s"
    ]


def test_unnamed_props_are_paired_by_where_they_stand(tmp_path: Path) -> None:
    # Listed in another order (the server's map is unordered), and the ids
    # differ: still the same cones.
    cones = [_prop(x, name=None, id=90 + i) for i, x in enumerate((10, 20, 30))]
    a = _run(tmp_path / "a", before_tick={0: cones})
    b = _run(tmp_path / "b", before_tick={0: cones[::-1]})
    assert compare_runs(a, b).compatible
    moved = [*cones[:2], _prop(35.0, name=None, id=92)]
    c = _run(tmp_path / "c", before_tick={0: moved})
    (line,) = compare_runs(a, c).breaking
    assert line.startswith("prop (static.prop.trafficcone01) #")
    assert line.endswith("stood 5.00 m apart (more than 0.5 m)")
    fewer = _run(tmp_path / "fewer", before_tick={0: cones[:2]})
    assert compare_runs(a, fewer).breaking == [
        "prop (static.prop.trafficcone01): 3 before, 2 after"
    ]


def test_a_directory_without_a_run_is_refused(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(RunReadError, match="no \\*_result.json"):
        compare_runs(tmp_path / "empty", _run(tmp_path / "b"))


@pytest.mark.parametrize("name", ["position_tolerance", "time_tolerance"])
@pytest.mark.parametrize("value", [float("nan"), -1.0, -1, True, "0.5", None])
def test_a_tolerance_that_is_no_number_ge_0_is_refused(
    tmp_path: Path, name: str, value: Any
) -> None:
    # NaN let every drift through; a negative tolerance broke identical
    # runs, and raised formatting a drift of 0 (#3728).
    a, b = _run(tmp_path / "a"), _run(tmp_path / "b")
    with pytest.raises(ValueError, match=f"{name} must be a number >= 0"):
        compare_runs(a, b, **{name: value})


def test_an_infinite_tolerance_ignores_that_change(tmp_path: Path) -> None:
    a, b = _run(tmp_path / "a"), _run(tmp_path / "b", npc_speed=11.0)
    comparison = compare_runs(a, b, position_tolerance=float("inf"))
    assert comparison.compatible
    assert any("actor npc: drifted at most" in n for n in comparison.notes)
    assert compare_runs(a, b, position_tolerance=0).breaking


#: A message naming a file whose name is not UTF-8 (#3482): ``json.dumps``
#: writes its lone surrogate as ``"\\udce9"``.
_SURROGATE_MESSAGE = "cannot open /data/caf\udce9.xodr"


def test_a_lone_surrogate_in_a_message_reads_as_a_replacement(tmp_path: Path) -> None:
    """A result is read as every reader of a run's files reads it: a lone
    surrogate as U+FFFD (#2767, #3789)."""
    comparison = compare_runs(
        _run(tmp_path / "a"),
        _run(tmp_path / "b", passed=False, message=_SURROGATE_MESSAGE),
    )
    assert (
        "verdict: passed before, failed after (cannot open /data/caf\ufffd.xodr)"
        in comparison.breaking
    )


def test_a_trajectory_line_that_is_not_a_record_is_named(tmp_path: Path) -> None:
    """Refused as such, not as a file that cannot be read."""
    run = _run(tmp_path / "b")
    log = run / "S.trajectory.jsonl"
    log.write_text(log.read_text() + "[]\n")
    with pytest.raises(RunReadError, match=r"jsonl:\d+: not a record$") as error:
        compare_runs(_run(tmp_path / "a"), run)
    assert "cannot be read" not in str(error.value)


class TestTheCommand:
    def test_compatible_runs_exit_0(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        a, b = _run(tmp_path / "a"), _run(tmp_path / "b")
        assert main(["compare-runs", str(a), str(b)]) == 0
        assert "compatible" in capsys.readouterr().out

    def test_incompatible_runs_exit_1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        a, b = _run(tmp_path / "a"), _run(tmp_path / "b", npc_speed=11.0)
        assert main(["compare-runs", str(a), str(b)]) == 1
        assert "breaking: actor npc" in capsys.readouterr().out
        assert main(["compare-runs", str(a), str(b), "--position-tolerance", "3"]) == 0
        capsys.readouterr()
        assert main(["compare-runs", str(a), str(b), "--json"]) == 1
        data = json.loads(capsys.readouterr().out)
        assert data["compatible"] is False
        assert data["max_drift_m"]["npc"] == pytest.approx(2.0)

    def test_a_lone_surrogate_prints_on_a_strict_stdout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``PYTHONIOENCODING=utf-8:strict``: a failure naming a file that is
        not UTF-8 is printed, not a UnicodeEncodeError (#3789)."""
        a = _run(tmp_path / "a")
        b = _run(tmp_path / "b", passed=False, message=_SURROGATE_MESSAGE)
        stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict")
        monkeypatch.setattr(sys, "stdout", stdout)
        assert main(["compare-runs", str(a), str(b)]) == 1
        stdout.flush()
        printed = stdout.buffer.getvalue().decode("utf-8")  # type: ignore[attr-defined]
        assert "failed after (cannot open /data/caf\ufffd.xodr)" in printed
        assert "incompatible" in printed

    @pytest.mark.parametrize("member", ["S_result.json", "S.trajectory.jsonl"])
    def test_a_run_nested_too_deep_for_the_parser_exits_2(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        member: str,
    ) -> None:
        """A RecursionError from the parser (Python 3.10 and 3.11, near the
        nesting limit) is a file that cannot be read, not a traceback."""
        from autoware_carla_scenario.authoring import run_comparison

        a, b = _run(tmp_path / "a"), _run(tmp_path / "b")
        parse = run_comparison.loads_displayable
        marker = (b / member).read_text().splitlines()[0]

        def recursing(text: str) -> Any:
            if text.splitlines()[0] == marker:
                raise RecursionError("maximum recursion depth exceeded")
            return parse(text)

        monkeypatch.setattr(run_comparison, "loads_displayable", recursing)
        assert main(["compare-runs", str(a), str(b)]) == 2
        err = capsys.readouterr().err
        assert f"{member} cannot be read: maximum recursion depth" in err

    def test_the_issues_reproductions_exit_1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """#3817 and #3818, as reported: each printed ``compatible``."""
        before = _run(tmp_path / "before", end=5.0)
        after = _run(tmp_path / "after", end=5.0, npc_ticks=range(4))
        assert main(["compare-runs", str(before), str(after)]) == 1
        assert "actor npc: gone at 0.20 s after" in capsys.readouterr().out
        a = _run(tmp_path / "a", before_tick={0: [_prop(10.0)]})
        b = _run(tmp_path / "b", before_tick={0: [_prop(50.0, 30.0)]})
        c = _run(tmp_path / "c")
        assert main(["compare-runs", str(a), str(b)]) == 1
        assert main(["compare-runs", str(a), str(c)]) == 1
        assert main(["compare-runs", str(a), str(a)]) == 0

    def test_an_unreadable_run_exits_2(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (tmp_path / "empty").mkdir()
        assert main(["compare-runs", str(tmp_path / "empty"), str(tmp_path)]) == 2
        assert "Error:" in capsys.readouterr().err

    @pytest.mark.parametrize("flag", ["--position-tolerance", "--time-tolerance"])
    @pytest.mark.parametrize("value", ["nan", "-1", "-0.5", "x"])
    def test_a_bad_tolerance_is_a_usage_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str, value: str
    ) -> None:
        a, b = _run(tmp_path / "a"), _run(tmp_path / "b", npc_speed=11.0)
        with pytest.raises(SystemExit) as exc:
            main(["compare-runs", str(a), str(b), f"{flag}={value}"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert f"argument {flag}:" in err
        assert "compatible" not in err

    def test_an_infinite_tolerance_is_accepted(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        a, b = _run(tmp_path / "a"), _run(tmp_path / "b", npc_speed=11.0)
        argv = ["compare-runs", str(a), str(b), "--position-tolerance", "inf"]
        assert main(argv) == 0
        assert "compatible" in capsys.readouterr().out
