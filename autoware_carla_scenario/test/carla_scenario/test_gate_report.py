"""Golden tests of the gate's reports (``scenario-gate``'s Markdown) and of
how ``compare`` and the grouping by scenario read the records.

The expected values were captured from the code before it moved into the
checked ``gate.report`` (#1738), so they pin its output byte for byte.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import pytest

from autoware_carla_scenario.authoring.models import GateSpec
from autoware_carla_scenario.gate.evaluate import (
    CaseChange,
    CriterionChange,
    CriterionResult,
    GateComparison,
    GateVerdict,
    compare,
    compare_all,
)
from autoware_carla_scenario.gate.record import GateCase, GateRecord
from autoware_carla_scenario.gate.report import (
    criterion_cell,
    path_failures,
    records_by_scenario,
    unreadable_markdown,
)


def _rec(
    *,
    scenario: str = "left_turn",
    passed: bool = True,
    lanelets: tuple[int, ...] = (1, 2),
    map_name: str = "Town",
    digest: str = "d",
    gate: Optional[dict[str, Any]] = None,
    split: tuple[int, ...] = (),
) -> GateRecord:
    return GateRecord(
        scenario=scenario,
        title="Left turn",
        digest=digest * 64,
        gate=gate if gate is not None else GateSpec(min_success_rate=0.5).to_dict(),
        case=GateCase(
            map=map_name,
            index=0,
            lanelet_ids=lanelets,
            case_count=4,
            segment_kinds=("lane",),
            segment_ends=(100.0,),
            segment_lanelets=split,
        ),
        passed=passed,
        message="",
        elapsed_seconds=1.0,
        failure_category=None if passed else "collision",
        ego=[(0.0, 0.0, 0.0, 10.0), (0.1, 100.0, 0.0, 10.0)],
    )


_OK = CriterionResult("min_runs", True, 3.0, 2.0, ">=", "3 run(s)")
_BAD = CriterionResult("min_success_rate", False, 1 / 3, 0.9, ">=", "1 of 3 passed")
_NONE = CriterionResult("max_lateral_spread_m", False, None, 0.25, "<=", "")
_GOOD = CriterionResult("min_success_rate", True, 0.95, 0.9, ">=", "19 of 20 passed")
_SPREAD = CriterionResult("max_lateral_spread_m", True, 0.123456, 0.25, "<=", "")


def _passed_verdict() -> GateVerdict:
    return GateVerdict(
        "s1",
        "First",
        GateSpec(),
        [_rec(), _rec()],
        criteria=[_OK, _GOOD],
        warnings=["w one", "w two"],
        errors=["e one"],
    )


def _failed_verdict() -> GateVerdict:
    return GateVerdict(
        "s2",
        "",
        GateSpec(),
        [_rec(), _rec(passed=False), _rec(passed=False)],
        criteria=[_OK, _BAD, _NONE],
    )


def _empty_verdict() -> GateVerdict:
    return GateVerdict("s3", "Empty", GateSpec(), [])


class TestVerdictMarkdown:
    def test_passed_with_warnings_and_errors(self) -> None:
        assert _passed_verdict().to_markdown() == (
            "## First (`s1`): PASSED\n"
            "\n"
            "2 of 2 run(s) passed.\n"
            "\n"
            "| Criterion | Measured | Required | Result |\n"
            "|---|---|---|---|\n"
            "| min_runs | 3 (3 run(s)) | >= 2 | pass |\n"
            "| min_success_rate | 0.95 (19 of 20 passed) | >= 0.9 | pass |\n"
            "\n"
            "- warning: w one\n"
            "- warning: w two\n"
            "- error: e one"
        )

    def test_failed_untitled_unmeasured(self) -> None:
        assert _failed_verdict().to_markdown() == (
            "## s2 (`s2`): FAILED\n"
            "\n"
            "1 of 3 run(s) passed.\n"
            "\n"
            "| Criterion | Measured | Required | Result |\n"
            "|---|---|---|---|\n"
            "| min_runs | 3 (3 run(s)) | >= 2 | pass |\n"
            "| min_success_rate | 0.3333 (1 of 3 passed) | >= 0.9 | **FAIL** |\n"
            "| max_lateral_spread_m | - | <= 0.25 | **FAIL** |"
        )

    def test_empty(self) -> None:
        assert _empty_verdict().to_markdown() == (
            "## Empty (`s3`): PASSED\n"
            "\n"
            "0 of 0 run(s) passed.\n"
            "\n"
            "| Criterion | Measured | Required | Result |\n"
            "|---|---|---|---|"
        )


class TestCell:
    @pytest.mark.parametrize(
        "result, expected",
        [
            (None, "-"),
            (_OK, "3"),
            (_BAD, "0.3333 (fail)"),
            (_NONE, "n/a (fail)"),
            (CriterionResult("x", True, None, 1.0, ">="), "n/a"),
        ],
    )
    def test_cell(self, result: Optional[CriterionResult], expected: str) -> None:
        assert criterion_cell(result) == expected


class TestComparisonMarkdown:
    def test_regressed_with_cases_and_warnings(self) -> None:
        comparison = GateComparison(
            "s1",
            "First",
            baseline=_passed_verdict(),
            candidate=_failed_verdict(),
            criteria=[
                CriterionChange("min_runs", _OK, _OK),
                CriterionChange("min_success_rate", _GOOD, _BAD),
                CriterionChange("max_lateral_spread_m", None, _NONE),
                CriterionChange("max_speed_spread_mps", _SPREAD, None),
            ],
            newly_failing=[CaseChange("Town", (1, 2), (2, 2), (1, 3))],
            fixed=[
                CaseChange("", (7,), (0, 1), (2, 2)),
                CaseChange("Other", (), (1, 2), (1, 1)),
            ],
            warnings=["careful"],
        )
        assert comparison.to_markdown() == (
            "## First (`s1`): FAILED, REGRESSED\n"
            "\n"
            "- Baseline: 2 of 2 run(s) passed; gate passed\n"
            "- Candidate: 1 of 3 run(s) passed; gate failed\n"
            "\n"
            "| Criterion | Required | Baseline | Candidate | Change |\n"
            "|---|---|---|---|---|\n"
            "| min_runs | >= 2 | 3 | 3 | same |\n"
            "| min_success_rate | >= 0.9 | 0.95 | 0.3333 (fail) | **regressed** |\n"
            "| max_lateral_spread_m | <= 0.25 | - | n/a (fail) | new |\n"
            "| max_speed_spread_mps | <= 0.25 | 0.1235 | - | dropped |\n"
            "\n"
            "Newly failing cases:\n"
            "\n"
            "- Town [1,2]: baseline 2/2 passed, candidate 1/3\n"
            "\n"
            "Fixed cases:\n"
            "\n"
            "- ? [7]: baseline 0/1 passed, candidate 2/2\n"
            "- Other []: baseline 1/2 passed, candidate 1/1\n"
            "\n"
            "- warning: careful"
        )

    def test_not_run(self) -> None:
        comparison = GateComparison(
            "s1",
            "",
            baseline=_passed_verdict(),
            candidate=None,
            criteria=[CriterionChange("min_runs", _OK, None)],
        )
        assert comparison.to_markdown() == (
            "## s1 (`s1`): NOT RUN, REGRESSED\n"
            "\n"
            "- Baseline: 2 of 2 run(s) passed; gate passed\n"
            "- Candidate: no run\n"
            "\n"
            "| Criterion | Required | Baseline | Candidate | Change |\n"
            "|---|---|---|---|---|\n"
            "| min_runs | >= 2 | 3 | - | dropped |"
        )

    def test_no_baseline_no_regression(self) -> None:
        comparison = GateComparison(
            "s3",
            "Empty",
            baseline=None,
            candidate=_empty_verdict(),
        )
        assert comparison.to_markdown() == (
            "## Empty (`s3`): PASSED, no regression\n"
            "\n"
            "- Baseline: no run\n"
            "- Candidate: 0 of 0 run(s) passed; gate passed\n"
            "\n"
            "| Criterion | Required | Baseline | Candidate | Change |\n"
            "|---|---|---|---|---|"
        )


class TestCompare:
    def test_an_old_baseline_matches_a_new_candidate_by_its_lanelets(
        self,
    ) -> None:
        # The baseline was recorded before the split was: no segment_lanelets.
        baseline = [
            _rec(lanelets=(1, 2, 3)),
            _rec(lanelets=(1, 2, 3)),
            _rec(lanelets=(4, 5), passed=False),
            _rec(lanelets=(6,)),
        ]
        candidate = [
            _rec(lanelets=(1, 2, 3), split=(1, 2)),
            _rec(lanelets=(1, 2, 3), split=(2, 1), passed=False),
            _rec(lanelets=(4, 5), split=(1, 1)),
        ]
        result = compare(baseline, candidate)
        assert result.newly_failing == [
            CaseChange("Town", (1, 2, 3), (2, 2), (1, 2)),
        ]
        assert result.newly_failing[0].label() == "Town [1,2,3]"
        assert result.fixed == [CaseChange("Town", (4, 5), (0, 1), (1, 1))]
        assert result.warnings == ["1 case(s) the baseline ran did not run"]

    def test_a_new_baseline_matches_an_old_candidate_by_its_lanelets(
        self,
    ) -> None:
        baseline = [
            _rec(lanelets=(1, 2, 3), split=(1, 2)),
            _rec(lanelets=(1, 2, 3), split=(2, 1)),
        ]
        candidate = [_rec(lanelets=(1, 2, 3), passed=False)]
        result = compare(baseline, candidate)
        assert result.newly_failing == [
            CaseChange("Town", (1, 2, 3), (2, 2), (0, 1)),
        ]
        assert not result.warnings

    @pytest.mark.parametrize(
        ("splits", "missing"),
        [
            # A record without a split is one of the split cases of its
            # lanelets, as the case coverage counts it (#2662).
            (((), (1, 2), (2, 1)), 2),
            (((), (1, 2)), 1),
            (((),), 1),
            (((1, 2), (2, 1)), 2),
        ],
    )
    def test_missing_cases_are_counted_as_the_case_coverage_counts_them(
        self, splits: tuple[tuple[int, ...], ...], missing: int
    ) -> None:
        from autoware_carla_scenario.gate.criteria import _case_coverage

        baseline = [_rec(lanelets=(1, 2, 3), split=split) for split in splits]
        candidate = [_rec(lanelets=(7,))]
        result = compare(baseline, candidate)
        assert result.warnings == [f"{missing} case(s) the baseline ran did not run"]
        assert _case_coverage(baseline)[1].startswith(f"{missing} of ")

    def test_cases_split_differently_over_the_same_lanelets_stay_apart(
        self,
    ) -> None:
        baseline = [
            _rec(lanelets=(1, 2, 3), split=(1, 2)),
            _rec(lanelets=(1, 2, 3), split=(2, 1), passed=False),
            _rec(lanelets=(4, 5), split=(1, 1)),
        ]
        candidate = [
            _rec(lanelets=(1, 2, 3), split=(1, 2), passed=False),
            _rec(lanelets=(1, 2, 3), split=(2, 1)),
            _rec(lanelets=(4, 5), split=(1, 1), passed=False),
        ]
        result = compare(baseline, candidate)
        assert result.newly_failing == [
            CaseChange("Town", (1, 2, 3), (1, 1), (0, 1), (1, 2), True),
            CaseChange("Town", (4, 5), (1, 1), (0, 1), (1, 1), False),
        ]
        assert result.fixed == [
            CaseChange("Town", (1, 2, 3), (0, 1), (1, 1), (2, 1), True),
        ]
        assert [c.label() for c in result.newly_failing] == [
            "Town [1|2,3]",
            "Town [4,5]",
        ]
        assert result.fixed[0].label() == "Town [1,2|3]"
        assert result.fixed[0].to_dict()["segment_lanelets"] == [2, 1]
        assert not result.warnings

    def test_newly_failing_fixed_and_missing(self) -> None:
        baseline = [
            _rec(lanelets=(1,)),
            _rec(lanelets=(1,)),
            _rec(lanelets=(2,), passed=False),
            _rec(lanelets=(3,)),
            _rec(lanelets=(4,), map_name="A"),
            _rec(lanelets=(5,), map_name="B"),
        ]
        candidate = [
            _rec(lanelets=(1,)),
            _rec(lanelets=(1,), passed=False),
            _rec(lanelets=(2,)),
            _rec(lanelets=(9,)),
            _rec(lanelets=(3,), passed=True),
        ]
        result = compare(baseline, candidate)
        assert [(c.name, c.change) for c in result.criteria] == [
            ("min_runs", "worse"),
            ("min_success_rate", "worse"),
        ]
        assert result.newly_failing == [
            CaseChange("Town", (1,), (2, 2), (1, 2)),
        ]
        assert result.fixed == [CaseChange("Town", (2,), (0, 1), (1, 1))]
        assert result.warnings == ["2 case(s) the baseline ran did not run"]
        assert result.to_markdown() == (
            "## Left turn (`left_turn`): PASSED, REGRESSED\n"
            "\n"
            "- Baseline: 5 of 6 run(s) passed; gate passed\n"
            "- Candidate: 4 of 5 run(s) passed; gate passed\n"
            "\n"
            "| Criterion | Required | Baseline | Candidate | Change |\n"
            "|---|---|---|---|---|\n"
            "| min_runs | >= 1 | 6 | 5 | worse |\n"
            "| min_success_rate | >= 0.5 | 0.8333 | 0.8 | worse |\n"
            "\n"
            "Newly failing cases:\n"
            "\n"
            "- Town [1]: baseline 2/2 passed, candidate 1/2\n"
            "\n"
            "Fixed cases:\n"
            "\n"
            "- Town [2]: baseline 0/1 passed, candidate 1/1\n"
            "\n"
            "- warning: 2 case(s) the baseline ran did not run"
        )

    def test_a_case_the_candidate_ran_only_invalid_runs_of_is_not_unrun(
        self,
    ) -> None:
        """#4478: a case whose candidate runs were all invalid ran; it is
        counted apart from the cases the candidate did not run, and the
        verdicts are as before."""
        baseline = [_rec(lanelets=(1,)), _rec(lanelets=(2,)), _rec(lanelets=(3,))]
        candidate = [
            _rec(lanelets=(1,)),
            replace(_rec(lanelets=(2,), passed=False), invalid=True),
            replace(_rec(lanelets=(2,), passed=False), invalid=True),
        ]
        result = compare(baseline, candidate)
        assert result.newly_failing == []
        assert result.fixed == []
        assert result.warnings == [
            "1 case(s) the baseline ran did not run",
            "1 case(s) the baseline ran had only invalid runs in the candidate",
        ]
        # Every missing case was invalid: no "did not run" warning.
        result = compare(baseline[1:2], candidate[1:])
        assert result.warnings == [
            "1 case(s) the baseline ran had only invalid runs in the candidate"
        ]

    def test_without_a_candidate(self) -> None:
        result = compare([_rec(), _rec(lanelets=(3,), passed=False)], [])
        assert result.candidate is None
        assert [(c.name, c.change) for c in result.criteria] == [
            ("min_runs", "dropped"),
            ("min_success_rate", "dropped"),
        ]
        assert result.newly_failing == []
        assert result.fixed == []
        # The candidate did not run at all: no "did not run" warning.
        assert result.warnings == []

    def test_without_a_baseline(self) -> None:
        result = compare([], [_rec()])
        assert [(c.name, c.change) for c in result.criteria] == [
            ("min_runs", "new"),
            ("min_success_rate", "new"),
        ]
        assert result.warnings == []

    def test_baseline_warnings_come_first(self) -> None:
        baseline = [
            _rec(gate={"min_success_rate": 0.4}),
            _rec(gate={"min_success_rate": 0.5}, digest="e"),
        ]
        result = compare(baseline, [_rec(digest="f")])
        assert result.warnings == [
            "baseline: the runs ran 2 versions of the document",
            "the baseline's runs stated another gate; both are judged "
            "against the candidate's",
            "the baseline and the candidate ran different versions of the " "document",
        ]

    def test_candidate_warnings_follow_the_baseline_warnings(self) -> None:
        baseline = [_rec(), _rec(digest="e"), _rec(digest="h")]
        candidate = [_rec(digest="f"), _rec(digest="g")]
        result = compare(baseline, candidate)
        assert result.warnings == [
            "baseline: the runs ran 3 versions of the document",
            "candidate: the runs ran 2 versions of the document",
            "the baseline and the candidate ran different versions of the " "document",
        ]
        markdown = result.to_markdown()
        assert "candidate: the runs ran 2 versions of the document" in markdown
        assert result.to_dict()["warnings"] == result.warnings

    def test_candidate_warnings_without_a_baseline(self) -> None:
        result = compare([], [_rec(), _rec(digest="e")])
        assert result.warnings == ["candidate: the runs ran 2 versions of the document"]

    def test_a_warning_both_sides_give_names_each_side(self) -> None:
        baseline = [_rec(), _rec(digest="e")]
        candidate = [_rec(digest="f"), _rec(digest="g")]
        result = compare(baseline, candidate)
        assert result.warnings == [
            "baseline: the runs ran 2 versions of the document",
            "candidate: the runs ran 2 versions of the document",
            "the baseline and the candidate ran different versions of the " "document",
        ]


class TestByScenario:
    def test_groups_in_first_seen_order(self) -> None:
        a1, b1, a2 = _rec(scenario="a"), _rec(scenario="b"), _rec(scenario="a")
        groups = records_by_scenario([b1, a1, a2])
        assert list(groups) == ["b", "a"]
        assert groups["a"][0] is a1
        assert groups["a"][1] is a2
        assert groups["b"][0] is b1

    def test_only_the_scenario(self) -> None:
        a1, b1 = _rec(scenario="a"), _rec(scenario="b")
        groups = records_by_scenario([a1, b1], "b")
        assert list(groups) == ["b"]
        assert groups["b"][0] is b1
        assert records_by_scenario([a1], "c") == {}

    def test_empty(self) -> None:
        assert records_by_scenario([]) == {}

    def test_compare_all_uses_it(self) -> None:
        result = compare_all(
            [_rec(scenario="b"), _rec(scenario="a")], [_rec(scenario="a")]
        )
        assert [(c.scenario, c.candidate is None) for c in result] == [
            ("a", False),
            ("b", True),
        ]


class TestUnambiguousThresholdRows:
    """#2456: a failing value is never printed as its threshold."""

    def test_a_failing_value_rounding_to_its_threshold_shows_more_digits(
        self,
    ) -> None:
        failing = CriterionResult(
            "max_lateral_spread_m", False, 0.40004, 0.4, "<=", "segment 1"
        )
        verdict = GateVerdict(
            scenario="left_turn",
            title="Left turn",
            gate=GateSpec(max_lateral_spread_m=0.4),
            records=[],
            criteria=[failing],
        )
        row = [
            line
            for line in verdict.to_markdown().splitlines()
            if "max_lateral_spread_m" in line
        ]
        assert row == [
            "| max_lateral_spread_m | 0.40004 (segment 1) | <= 0.4 | **FAIL** |"
        ]

    def test_a_tiny_excess_shows_every_digit_needed(self) -> None:
        value = 0.4 + 1e-9
        failing = CriterionResult("max_speed_spread_mps", False, value, 0.4, "<=")
        verdict = GateVerdict(
            scenario="s",
            title="",
            gate=GateSpec(),
            records=[],
            criteria=[failing],
        )
        text = verdict.to_markdown()
        assert "| max_speed_spread_mps | 0.400000001 | <= 0.4 | **FAIL** |" in text

    def test_a_passing_value_equal_to_its_threshold_keeps_four_digits(
        self,
    ) -> None:
        passing = CriterionResult("min_success_rate", True, 0.90001, 0.9, ">=")
        verdict = GateVerdict(
            scenario="s", title="", gate=GateSpec(), records=[], criteria=[passing]
        )
        assert "| min_success_rate | 0.9 | >= 0.9 | pass |" in verdict.to_markdown()

    def test_a_failing_value_already_apart_keeps_four_digits(self) -> None:
        failing = CriterionResult("min_success_rate", False, 0.5, 0.9, ">=")
        verdict = GateVerdict(
            scenario="s", title="", gate=GateSpec(), records=[], criteria=[failing]
        )
        assert "| min_success_rate | 0.5 | >= 0.9 | **FAIL** |" in verdict.to_markdown()

    def test_the_comparison_cell_and_required_show_more_digits(self) -> None:
        before = CriterionResult("max_lateral_spread_m", True, 0.2, 0.4, "<=")
        after = CriterionResult("max_lateral_spread_m", False, 0.40004, 0.4, "<=")
        assert criterion_cell(after) == "0.40004 (fail)"
        assert criterion_cell(before) == "0.2"
        comparison = GateComparison(
            scenario="s",
            title="",
            baseline=None,
            candidate=None,
            criteria=[CriterionChange("max_lateral_spread_m", before, after)],
        )
        assert (
            "| max_lateral_spread_m | <= 0.4 | 0.2 | 0.40004 (fail) | regressed |"
            in comparison.to_markdown().replace("**regressed**", "regressed")
        )


class TestUnreadable:
    def test_nothing_unreadable_lists_nothing(self) -> None:
        assert path_failures([]) == []
        assert unreadable_markdown([]) == ""

    def test_an_unreadable_record_is_listed_in_the_json_and_the_markdown(
        self,
    ) -> None:
        failed = [(Path("runs/a/gate.json"), "not JSON")]
        assert path_failures(failed) == [
            {"path": "runs/a/gate.json", "reason": "not JSON"}
        ]
        assert unreadable_markdown(failed) == (
            "## Records that could not be read\n"
            "\n"
            "1 record(s) could not be read and are not judged "
            "(scenario-gate exits 2):\n"
            "\n"
            "- `runs/a/gate.json`: not JSON"
        )
