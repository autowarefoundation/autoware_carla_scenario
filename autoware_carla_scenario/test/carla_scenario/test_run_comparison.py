"""``scenario-document compare-runs``: are two runs the same scenario?"""

from __future__ import annotations

import json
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
) -> Path:
    """Write a run: an ego and an npc driving along x at 20 Hz until *end*,
    the pass condition first satisfied at *goal_at*."""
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
        positions = {"ego": (5.0 * t + ego_offset, 0.0), "npc": (npc_speed * t, 3.5)}
        positions["npc2"] = (0.0, 7.0)
        records.append(
            {
                "type": "tick",
                "frame": 100 + ego_id + step,
                "t": t,
                "actors": [
                    [ids[role], *positions[role], 0, 0, 0, 0, 0, 0, 0] for role in roles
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
