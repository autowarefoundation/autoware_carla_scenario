"""A run that did not test its scenario: the ``invalid`` verdict (#4212).

An invalid condition (``assertions.invalid``,
``BaseScenario.register_invalid_condition``) stops the run with the verdict
``invalid``: neither a pass nor a failure, which a batch and a gate leave out
of what they count.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    BaseScenario,
    ComparisonRule,
    EgoConfig,
    MetricCondition,
    ScenarioResult,
    SpawnTransform,
    TimeoutCondition,
)
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.models import ConditionNode, ScenarioDocument
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.batch_report import (
    batch_passed,
    counts,
    print_summary,
    write_batch_result_json,
)
from autoware_carla_scenario.failure import InvalidRun
from autoware_carla_scenario.gate.evaluate import EXIT_FAILED, compare, judge, main
from autoware_carla_scenario.gate.record import (
    GateRecord,
    read_gate_record,
    write_gate_record,
)
from autoware_carla_scenario.metrics import STEERING_REVERSALS

from .test_collision_prepare import _run
from .test_gate import _record, _write


def _invalid_result(message: str = "seen") -> ScenarioResult:
    return ScenarioResult(
        False,
        message,
        2.0,
        invalid=InvalidRun("invalid[0](seen)", 2.0, message),
    )


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------


def _sight(target: str = "npc1") -> ConditionNode:
    return ConditionNode(
        id="seen",
        type="entity_sight",
        params={"observer": "ego", "target": target, "state": "VISIBLE"},
    )


class TestTheDocument:
    def test_it_reads_and_compiles_the_invalid_conditions(self) -> None:
        data = new_document().to_yaml_dict()
        data["assertions"]["invalid"] = [_sight().model_dump(mode="json")]
        document = ScenarioDocument.model_validate(data)
        assert [c.id for c in document.assertions.invalid_conditions] == ["seen"]
        assert document.condition_roots()[-1].id == "seen"
        compiled = compile_document(document)
        assert len(compiled.invalid_conditions) == 1
        assert document.to_yaml_dict()["assertions"]["invalid"][0]["id"] == "seen"

    def test_a_document_without_one_dumps_as_it_did(self) -> None:
        assert "invalid" not in new_document().to_yaml_dict()["assertions"]

    def test_its_references_are_checked_at_its_path(self) -> None:
        document = new_document()
        document.assertions.invalid_conditions = [_sight("nobody")]
        errors = validate_document(document).errors
        assert any(i.path.startswith("assertions.invalid[0]") for i in errors)

    def test_a_metric_is_no_invalid_condition(self) -> None:
        document = new_document()
        document.assertions.invalid_conditions = [
            ConditionNode(id="m", type="metric", params={"metric": "offroad"})
        ]
        messages = [
            i.message
            for i in validate_document(document).errors
            if i.path == "assertions.invalid[0]"
        ]
        assert any("never make it invalid" in m for m in messages)


# ---------------------------------------------------------------------------
# The scenario and the run
# ---------------------------------------------------------------------------


class _Scenario(BaseScenario):
    def setup(self) -> None:
        pass

    def is_done(self) -> bool:
        return False


def _scenario() -> _Scenario:
    return _Scenario(
        EgoConfig(
            spawn_location=SpawnTransform(
                carla.Transform(carla.Location(x=0, y=0, z=0))
            ),
            vehicle_type="vehicle.mini.cooper",
        )
    )


class TestRegistering:
    def test_a_metric_condition_is_refused(self) -> None:
        metric = MetricCondition(
            STEERING_REVERSALS, ComparisonRule.GREATER_THAN, 3.0, label="weave"
        )
        with pytest.raises(ValueError, match="register_fail_condition"):
            _scenario().register_invalid_condition(metric)

    def test_a_run_starts_from_what_init_registered(self) -> None:
        scenario = _scenario()
        early = TimeoutCondition(1.0, label="early")
        scenario.register_invalid_condition(early)
        scenario._reset_registrations()
        scenario.register_invalid_condition(TimeoutCondition(2.0, label="later"))
        assert scenario.verdict_conditions()[-2:] == scenario._invalid_conditions
        scenario._reset_registrations()
        assert scenario._invalid_conditions == [early]


class TestTheRun:
    def test_an_invalid_condition_stops_the_run_as_invalid(
        self, tmp_path: Path
    ) -> None:
        result, _ = _run(
            tmp_path,
            [TimeoutCondition(60.0, label="late")],
            invalid_conditions=[TimeoutCondition(0.01, label="seen")],
            loops=20,
        )
        assert result.verdict == "invalid"
        assert result.passed is False
        assert result.failure is None
        assert result.invalid.condition == "invalid[0](seen)"
        assert result.invalid.also_triggered == []
        data = result.to_dict()
        assert data["verdict"] == "invalid"
        assert data["invalid"]["condition"] == "invalid[0](seen)"
        roles = [s.role for s in result.condition_statuses]
        assert roles == ["fail", "invalid"]

    def test_on_the_same_tick_it_decides_and_names_the_failures(
        self, tmp_path: Path
    ) -> None:
        result, _ = _run(
            tmp_path,
            [TimeoutCondition(0.01, label="late")],
            pass_conditions=[TimeoutCondition(0.01, label="there")],
            invalid_conditions=[TimeoutCondition(0.01, label="seen")],
            loops=20,
        )
        assert result.verdict == "invalid"
        assert result.invalid.also_triggered == ["fail[0](late)"]

    def test_its_metric_conditions_read_not_judged(self, tmp_path: Path) -> None:
        """An invalid run skips judging its metric conditions, and their
        statuses say so, as for the other runs not judged on them (#4234):
        not "judged after the run", which reads as a judgement still to
        come.  The verdict, and the other conditions' statuses -- the
        invalid condition's satisfied, which the video reads -- stand."""
        result, _ = _run(
            tmp_path,
            [
                TimeoutCondition(60.0, label="late"),
                MetricCondition(
                    STEERING_REVERSALS,
                    ComparisonRule.GREATER_THAN,
                    3.0,
                    label="weave",
                ),
            ],
            invalid_conditions=[TimeoutCondition(0.01, label="seen")],
            loops=20,
        )
        assert result.verdict == "invalid"
        assert result.passed is False
        assert result.failure is None
        statuses = {s.label: s for s in result.condition_statuses}
        assert list(statuses) == ["fail[0](late)", "fail[1](weave)", "invalid[0](seen)"]
        metric = statuses["fail[1](weave)"]
        assert metric.satisfied is False
        assert metric.message == "not judged: the run was invalid"
        assert metric.details["judged"] is False
        assert metric.details["reason"] == "the run was invalid"
        assert "ng_seconds" not in metric.details
        assert statuses["fail[0](late)"].satisfied is False
        assert statuses["fail[0](late)"].message == "not triggered"
        assert statuses["invalid[0](seen)"].satisfied is True
        entry = result.to_dict()["condition_statuses"][1]
        assert entry["message"] == "not judged: the run was invalid"
        assert entry["details"]["judged"] is False

    def test_one_that_never_holds_leaves_the_verdict_alone(
        self, tmp_path: Path
    ) -> None:
        result, _ = _run(
            tmp_path,
            [TimeoutCondition(0.01, label="late")],
            invalid_conditions=[TimeoutCondition(60.0, label="seen")],
            loops=20,
        )
        assert result.verdict == "failed"
        assert result.invalid is None
        assert "invalid" not in result.to_dict()


# ---------------------------------------------------------------------------
# A batch
# ---------------------------------------------------------------------------


class TestTheBatch:
    def test_an_invalid_case_is_neither_a_pass_nor_a_failure(self) -> None:
        results = [ScenarioResult(True, "ok", 1.0), _invalid_result()]
        assert counts(results) == {"passed": 1, "failed": 0, "invalid": 1, "error": 0}
        assert batch_passed(results)
        assert not batch_passed([*results, ScenarioResult(False, "hit", 1.0)])

    def test_a_batch_of_invalid_cases_alone_does_not_pass(self) -> None:
        assert not batch_passed([_invalid_result()])

    def test_the_summary_tags_and_counts_it(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        passed = print_summary(
            ["ok", "seen"],
            [ScenarioResult(True, "ok", 1.0), _invalid_result()],
            tmp_path,
        )
        out = capsys.readouterr().out
        assert passed
        assert "[INVALID] seen" in out
        assert "1/2 scenarios passed, 1 invalid" in out

    def test_its_entry_says_the_verdict(self, tmp_path: Path) -> None:
        path = write_batch_result_json(
            ["ok", "seen", "raised"],
            [
                ScenarioResult(True, "ok", 1.0),
                _invalid_result(),
                ScenarioResult(False, "raised", 0.0),
            ],
            tmp_path,
            errored=[2],
        )
        entries: list[dict[str, Any]] = json.loads(path.read_text())
        # A case that raised says so beside its stand-in result's verdict.
        assert [e["verdict"] for e in entries] == ["passed", "invalid", "failed"]
        assert entries[2]["error"] is True
        assert entries[1]["invalid"]["condition"] == "invalid[0](seen)"


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def _invalid_record(**kwargs: Any) -> GateRecord:
    record = _record(passed=False, **kwargs)
    record.failure_category = None
    record.invalid = True
    return record


class TestTheGate:
    def test_the_record_round_trips(self, tmp_path: Path) -> None:
        path = tmp_path / "a_gate.json"
        write_gate_record(path, _invalid_record())
        assert read_gate_record(path).invalid is True
        raw = json.loads(path.read_text())
        del raw["outcome"]["invalid"]
        path.write_text(json.dumps(raw))
        # A record of a version before invalid runs.
        assert read_gate_record(path).invalid is False

    def test_a_malformed_invalid_is_refused(self) -> None:
        raw = _invalid_record().to_dict()
        raw["outcome"]["invalid"] = "true"
        with pytest.raises(ValueError, match="'invalid' is not a JSON boolean"):
            GateRecord.from_dict(raw)

    def test_invalid_runs_are_left_out(self) -> None:
        gate = {"min_runs": 2, "min_success_rate": 1.0}
        verdict = judge(
            [
                _record(gate=gate),
                _record(gate=gate),
                _invalid_record(gate=gate),
            ]
        )
        assert verdict.passed
        assert (verdict.runs, verdict.passed_runs, verdict.invalid_runs) == (2, 2, 1)
        assert verdict.to_dict()["invalid_runs"] == 1
        assert "1 invalid run(s) left out" in verdict.to_markdown()

    def test_a_gate_whose_runs_were_all_invalid_judged_none(self) -> None:
        verdict = judge([_invalid_record(gate={"min_success_rate": 0.5})])
        assert not verdict.passed
        rate = next(c for c in verdict.criteria if c.name == "min_success_rate")
        assert rate.value is None

    def test_an_all_invalid_gate_fails_its_case_coverage_with_no_value(
        self,
    ) -> None:
        # No valid run left no case to divide by (#4396).
        gate = {"min_runs": 1, "min_case_coverage": 0.5}
        verdict = judge([_invalid_record(gate=gate), _invalid_record(gate=gate)])
        assert not verdict.passed
        coverage = next(c for c in verdict.criteria if c.name == "min_case_coverage")
        assert (coverage.passed, coverage.value) == (False, None)
        assert coverage.detail == "no valid run"
        assert verdict.to_dict()["criteria"][1]["value"] is None
        assert "| min_case_coverage | -" in verdict.to_markdown()

    def test_a_comparison_with_an_all_invalid_candidate_fails_its_coverage(
        self,
    ) -> None:
        gate = {"min_runs": 1, "min_case_coverage": 0.25}
        comparison = compare([_record(gate=gate)], [_invalid_record(gate=gate)])
        assert not comparison.passed
        change = next(c for c in comparison.criteria if c.name == "min_case_coverage")
        assert change.baseline is not None and change.baseline.passed
        assert change.candidate is not None and change.candidate.value is None
        assert (change.change, change.delta) == ("regressed", None)
        assert comparison.to_dict()["criteria"][1]["candidate"]["value"] is None
        assert "n/a (fail)" in comparison.to_markdown()

    def test_a_comparison_with_an_all_invalid_baseline_judges_it_none(
        self,
    ) -> None:
        gate = {"min_runs": 1, "min_case_coverage": 0.25}
        comparison = compare([_invalid_record(gate=gate)], [_record(gate=gate)])
        assert comparison.passed
        change = next(c for c in comparison.criteria if c.name == "min_case_coverage")
        assert change.baseline is not None and change.baseline.value is None
        assert change.change == "improved"

    def test_the_cli_writes_the_json_of_an_all_invalid_gate(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        gate = {"min_runs": 1, "min_case_coverage": 0.5}
        runs = tmp_path / "runs"
        runs.mkdir()
        for name in ("a", "b", "c"):
            _write(runs, name, _invalid_record(gate=gate))
        out = tmp_path / "v.json"
        assert main([str(runs), "--json", str(out)]) == EXIT_FAILED
        assert "Traceback" not in capsys.readouterr().err
        (verdict,) = json.loads(out.read_text())["verdicts"]
        assert verdict["passed"] is False
        assert verdict["invalid_runs"] == 3
        coverage = next(
            c for c in verdict["criteria"] if c["name"] == "min_case_coverage"
        )
        assert coverage["value"] is None

    def test_a_comparison_does_not_count_an_invalid_run_as_a_failure(self) -> None:
        comparison = compare([_record()], [_record(), _invalid_record()])
        assert comparison.newly_failing == []
