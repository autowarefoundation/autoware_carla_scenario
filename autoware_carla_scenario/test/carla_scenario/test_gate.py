"""A logical scenario's gate: the IR, the run's record, and judging it (docs/gate.md)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Optional

import pytest
from pydantic import ValidationError

from autoware_carla_scenario.authoring.models import (
    GateCoverageItem,
    GateSpec,
    LaneSegment,
    RouteSearch,
    ScenarioDocument,
)
from autoware_carla_scenario.authoring.persistence import load_document, save_document
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.coverage import CoverageCollector, CoverItem
from autoware_carla_scenario.gate.evaluate import (
    EXIT_ERROR,
    EXIT_FAILED,
    EXIT_PASSED,
    compare,
    compare_all,
    consistency,
    find_gate_records,
    judge,
    judge_all,
    load_gate_records,
    main,
    station_values,
    batch_read_errors,
    unrecorded_cases,
)
from autoware_carla_scenario.gate.probe import signed_lateral
from autoware_carla_scenario.gate.record import (
    GATE_RECORD_SCHEMA,
    GateCase,
    GateRecord,
    read_gate_record,
    write_gate_record,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _drive(
    lateral: float = 0.0, speed: float = 10.0, start: float = 0.0, end: float = 100.0
) -> list[tuple[float, float, float, float]]:
    """Rows of an ego driving from route s *start* to *end*, 1 m a row."""
    rows = []
    for i, s in enumerate(range(int(start), int(end) + 1)):
        rows.append((i * 0.1, float(s), lateral, speed))
    return rows


def _record(
    *,
    passed: bool = True,
    lanelets: tuple[int, ...] = (1, 2, 3),
    map_name: str = "Town",
    case_count: int = 4,
    gate: Optional[dict[str, Any]] = None,
    ego: Optional[list[tuple[float, float, float, float]]] = None,
    ends: tuple[float, ...] = (40.0, 60.0, 100.0),
    scenario: str = "left_turn",
    split: tuple[int, ...] = (),
    parameters: str = "",
    matches_counted: bool = False,
) -> GateRecord:
    return GateRecord(
        scenario=scenario,
        title="Left turn",
        digest="d" * 64,
        gate=gate if gate is not None else {"min_success_rate": 0.5},
        case=GateCase(
            map=map_name,
            index=0,
            lanelet_ids=lanelets,
            case_count=case_count,
            segment_kinds=("lane", "junction", "lane"),
            segment_ends=ends,
            segment_lanelets=split,
            parameters=parameters,
            matches_counted=matches_counted,
        ),
        passed=passed,
        message="ok" if passed else "collision",
        elapsed_seconds=12.0,
        failure_category=None if passed else "collision",
        ego=ego if ego is not None else _drive(),
    )


def _write(tmp_path: Path, name: str, record: GateRecord) -> Path:
    path = tmp_path / f"{name}_gate.json"
    record.files = {"coverage": f"{name}_coverage.json"}
    write_gate_record(path, record)
    record.path = path
    return path


def _route() -> RouteSearch:
    return RouteSearch(segments=[LaneSegment()])


# ---------------------------------------------------------------------------
# The IR
# ---------------------------------------------------------------------------


class TestGateSpec:
    def test_unset_thresholds_are_not_judged(self) -> None:
        gate = GateSpec(min_success_rate=0.9, max_lateral_spread_m=0.3)
        assert gate.judged() == [
            "min_runs",
            "min_success_rate",
            "max_lateral_spread_m",
        ]
        assert gate.judges_consistency

    @pytest.mark.parametrize(
        "field, value",
        [
            ("min_success_rate", 1.5),
            ("min_case_coverage", -0.1),
            ("max_speed_spread_mps", 0.0),
            ("min_runs", 0),
            ("min_runs", True),
            ("consistency_min_runs", 1),
            ("min_success_rate", math.nan),
        ],
    )
    def test_out_of_range_is_refused(self, field: str, value: Any) -> None:
        with pytest.raises(ValidationError):
            GateSpec(**{field: value})

    def test_a_typo_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            GateSpec.model_validate({"min_sucess_rate": 0.9})

    def test_the_document_round_trips(self, tmp_path: Path) -> None:
        document = new_document()
        document.route = _route()
        document.gate = GateSpec(
            min_success_rate=0.9,
            coverage_items=[GateCoverageItem(item="speed", min=0.5)],
        )
        path = tmp_path / "document.yaml"
        save_document(document, path)
        stored = document.to_yaml_dict()["gate"]
        assert "min_case_coverage" not in stored  # unset: left out
        assert load_document(path).gate == document.gate

    def test_no_gate_says_nothing(self) -> None:
        assert "gate" not in new_document().to_yaml_dict()


class TestValidation:
    @staticmethod
    def _messages(document: ScenarioDocument) -> list[tuple[str, str]]:
        return [
            (i.severity, i.message)
            for i in validate_document(document).issues
            if i.path.startswith("gate")
        ]

    def test_a_gate_needs_a_route_search(self) -> None:
        document = new_document()
        document.gate = GateSpec(min_success_rate=0.9)
        ((severity, message),) = self._messages(document)
        assert severity == "error"
        assert "route search" in message

    def test_a_gate_on_a_logical_scenario_is_fine(self) -> None:
        document = new_document()
        document.route = _route()
        document.gate = GateSpec(min_success_rate=0.9)
        assert self._messages(document) == []

    def test_a_gate_judging_only_runs_is_warned_about(self) -> None:
        document = new_document()
        document.route = _route()
        document.gate = GateSpec()
        ((severity, _),) = self._messages(document)
        assert severity == "warning"

    def test_an_item_named_twice_is_an_error(self) -> None:
        document = new_document()
        document.route = _route()
        document.gate = GateSpec(
            coverage_items=[
                GateCoverageItem(item="a", min=0.5),
                GateCoverageItem(item="a", min=0.6),
            ]
        )
        assert ("error", "Cover item 'a' is named twice.") in self._messages(document)

    def test_too_few_runs_for_the_spread_is_warned_about(self) -> None:
        document = new_document()
        document.route = _route()
        document.gate = GateSpec(max_lateral_spread_m=0.5, min_runs=1)
        assert [s for s, _ in self._messages(document)] == ["warning"]


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


class TestRecord:
    def test_it_round_trips(self, tmp_path: Path) -> None:
        record = _record(passed=False)
        path = _write(tmp_path, "Left", record)
        raw = json.loads(path.read_text())
        assert raw["schema"] == GATE_RECORD_SCHEMA
        assert raw["ego"]["columns"] == ["t", "s", "lateral_m", "speed_mps"]
        read = read_gate_record(path)
        assert read.case == record.case
        # Rounded to 4 decimals as written.
        assert read.ego == [tuple(round(v, 4) for v in row) for row in record.ego]
        assert (read.passed, read.failure_category) == (False, "collision")
        assert read.file("coverage") == tmp_path / "Left_coverage.json"

    def test_the_split_round_trips(self, tmp_path: Path) -> None:
        record = _record(split=(1, 1, 1))
        path = _write(tmp_path, "Split", record)
        assert json.loads(path.read_text())["case"]["segment_lanelets"] == [1, 1, 1]
        read = read_gate_record(path)
        assert read.case.segment_lanelets == (1, 1, 1)
        assert read.case.key == ("Town", (1, 2, 3), (1, 1, 1))

    def test_a_record_without_the_split_keys_by_its_lanelets(
        self, tmp_path: Path
    ) -> None:
        # Written before the split was recorded: keyed as it was then.
        path = _write(tmp_path, "Old", _record())
        raw = json.loads(path.read_text())
        raw["case"].pop("segment_lanelets")
        path.write_text(json.dumps(raw))
        read = read_gate_record(path)
        assert read.case.segment_lanelets == ()
        assert read.case.key == ("Town", (1, 2, 3), ())

    def test_matches_counted_round_trips(self, tmp_path: Path) -> None:
        record = _record(parameters="speed=10", matches_counted=True)
        path = _write(tmp_path, "Unexpanded", record)
        assert json.loads(path.read_text())["case"]["matches_counted"] is True
        read = read_gate_record(path)
        assert read.case.matches_counted
        # Its key still holds its parameters; its route key does not.
        assert read.case.key == ("Town [speed=10]", (1, 2, 3), ())
        assert read.case.route_key == ("Town", (1, 2, 3), ())

    def test_a_record_without_matches_counted_is_judged_as_it_was(
        self, tmp_path: Path
    ) -> None:
        path = _write(tmp_path, "Old", _record())
        raw = json.loads(path.read_text())
        raw["case"].pop("matches_counted")
        path.write_text(json.dumps(raw))
        assert not read_gate_record(path).case.matches_counted

    @pytest.mark.parametrize("value", ["true", 1, None, [True]])
    def test_a_matches_counted_that_is_no_boolean_is_refused(
        self, tmp_path: Path, value: Any
    ) -> None:
        path = _write(tmp_path, "x", _record())
        raw = json.loads(path.read_text())
        raw["case"]["matches_counted"] = value
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="'matches_counted' is not a JSON boolean"):
            read_gate_record(path)

    def test_another_schema_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "x_gate.json"
        path.write_text(json.dumps({"schema": "other"}))
        with pytest.raises(ValueError, match="not a gate record"):
            read_gate_record(path)

    def test_a_malformed_row_is_refused(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "x", _record())
        raw = json.loads(path.read_text())
        raw["ego"]["rows"][0] = [0.0, "nan", 0.0, 0.0]
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="malformed ego row"):
            read_gate_record(path)

    @pytest.mark.parametrize(
        ("key", "value", "match"),
        [
            ("case", "m", "'case' is not a JSON object"),
            ("files", ["x"], "'files' is not a JSON object"),
            ("outcome", [True], "'outcome' is not a JSON object"),
            ("ego", "rows", "'ego' is not a JSON object"),
            ("gate", "strict", "'gate' is not a JSON object"),
        ],
    )
    def test_a_part_of_the_wrong_type_is_refused(
        self, tmp_path: Path, key: str, value: Any, match: str
    ) -> None:
        path = _write(tmp_path, "x", _record())
        raw = json.loads(path.read_text())
        raw[key] = value
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match=match):
            read_gate_record(path)

    @pytest.mark.parametrize(
        ("part", "key", "value"),
        [
            ("case", "lanelet_ids", 7),
            ("ego", "rows", {"0": [0, 0, 0, 0]}),
            ("ego", "columns", "tslv"),
        ],
    )
    def test_a_nested_list_of_the_wrong_type_is_refused(
        self, tmp_path: Path, part: str, key: str, value: Any
    ) -> None:
        path = _write(tmp_path, "x", _record())
        raw = json.loads(path.read_text())
        raw[part][key] = value
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="is not a JSON array"):
            read_gate_record(path)

    def test_a_row_that_is_not_an_array_is_refused(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "x", _record())
        raw = json.loads(path.read_text())
        raw["ego"]["rows"][0] = "0000"
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="malformed ego row"):
            read_gate_record(path)

    @pytest.mark.parametrize("gate", ["missing", None])
    def test_a_record_without_a_gate_is_refused(
        self, tmp_path: Path, gate: Optional[str]
    ) -> None:
        path = _write(tmp_path, "x", _record())
        raw = json.loads(path.read_text())
        if gate == "missing":
            del raw["gate"]
        else:
            raw["gate"] = None
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="no 'gate' object"):
            read_gate_record(path)

    @pytest.mark.parametrize(
        ("passed", "named"),
        [
            ("false", "'false'"),
            ("true", "'true'"),
            ("no", "'no'"),
            (1, "1, int"),
            (0, "0, int"),
            ([0], "[0], list"),
            (None, "None, NoneType"),
            ("missing", "None, NoneType"),
        ],
    )
    def test_a_passed_that_is_not_a_boolean_is_refused(
        self, tmp_path: Path, passed: Any, named: str
    ) -> None:
        # bool("false") is True: read as a truthy value, the record would
        # count a failed run as passed and the gate would fail open.
        path = _write(tmp_path, "x", _record(passed=False))
        raw = json.loads(path.read_text())
        if passed == "missing":
            del raw["outcome"]["passed"]
        else:
            raw["outcome"]["passed"] = passed
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="'passed' is not a JSON boolean") as exc:
            read_gate_record(path)
        assert named in str(exc.value) and "x_gate.json" in str(exc.value)

    def test_a_record_without_an_outcome_is_refused(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "x", _record())
        raw = json.loads(path.read_text())
        del raw["outcome"]
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="'passed' is not a JSON boolean"):
            read_gate_record(path)

    def test_an_empty_gate_is_still_a_gate(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "x", _record(gate={}))
        assert read_gate_record(path).gate == {}

    def test_a_case_that_is_not_an_object_is_refused_on_its_own(self) -> None:
        with pytest.raises(ValueError, match="the case is not a JSON object"):
            GateCase.from_dict("m")  # type: ignore[arg-type]

    def test_a_record_that_is_not_an_object_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a JSON object"):
            GateRecord.from_dict(["x"])  # type: ignore[arg-type]

    def test_a_record_found_twice_is_judged_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The same directory named relatively and absolutely found each
        # record twice, so two runs met min_runs 3 (#3251).
        out = tmp_path / "outputs"
        out.mkdir()
        gate = {"min_success_rate": 0.5, "min_runs": 3}
        _write(out, "a", _record(gate=gate))
        _write(out, "b", _record(gate=gate))
        monkeypatch.chdir(tmp_path)
        paths = find_gate_records(
            [Path("outputs"), out, out / "a_gate.json", out / ".." / "outputs"]
        )
        assert [p.name for p in paths] == ["a_gate.json", "b_gate.json"]
        records, errors = load_gate_records(paths)
        assert not errors
        (verdict,) = judge_all(records)
        assert verdict.runs == 2
        assert verdict.passed is False

    def test_a_record_in_a_symlink_loop_is_unreadable(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        # Path.resolve raised on the loop on Python 3.10-3.12 (#3251).
        _write(tmp_path, "a", _record())
        (tmp_path / "loop_gate.json").symlink_to("loop_gate.json")
        paths = find_gate_records([tmp_path])
        assert [p.name for p in paths] == ["a_gate.json", "loop_gate.json"]
        assert main([str(tmp_path)]) == EXIT_ERROR
        assert "loop_gate.json" in capsys.readouterr().err

    def test_a_malformed_record_does_not_stop_the_others(self, tmp_path: Path) -> None:
        _write(tmp_path, "a", _record())
        bad = _write(tmp_path, "b", _record())
        raw = json.loads(bad.read_text())
        raw["case"] = "m"
        bad.write_text(json.dumps(raw))
        records, errors = load_gate_records(find_gate_records([tmp_path]))
        assert [r.path for r in records] == [tmp_path / "a_gate.json"]
        assert len(errors) == 1 and "b_gate.json" in errors[0]

    @pytest.mark.parametrize(
        ("key", "value", "named"),
        [
            ("case_count", True, "'case_count' must be a whole number, got True"),
            ("case_count", 12.9, "'case_count' must be a whole number, got 12.9"),
            ("case_count", "4", "'case_count' must be a whole number, got '4'"),
            ("index", False, "'index' must be a whole number, got False"),
            ("lanelet_ids", [1, True, 2], "'lanelet_ids'[1] must be a whole number"),
            ("lanelet_ids", [1, 2.7], "'lanelet_ids'[1] must be a whole number"),
            ("segment_lanelets", [0.5], "'segment_lanelets'[0] must be a whole"),
        ],
    )
    def test_a_count_or_id_that_is_no_whole_number_is_unreadable(
        self, tmp_path: Path, key: str, value: Any, named: str
    ) -> None:
        # int() read true as 1 and 12.9 as 12 (#2265).
        _write(tmp_path, "a", _record())
        bad = _write(tmp_path, "b", _record())
        raw = json.loads(bad.read_text())
        raw["case"][key] = value
        bad.write_text(json.dumps(raw))
        records, errors = load_gate_records(find_gate_records([tmp_path]))
        assert [r.path for r in records] == [tmp_path / "a_gate.json"]
        (error,) = errors
        assert error.startswith(f"{bad}: case ") and named in error

    def test_whole_floats_and_absent_counts_are_read(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "a", _record())
        raw = json.loads(path.read_text())
        raw["case"]["case_count"] = 4.0
        raw["case"]["lanelet_ids"] = [1.0, 2]
        del raw["case"]["index"]
        path.write_text(json.dumps(raw))
        case = read_gate_record(path).case
        assert (case.case_count, case.lanelet_ids, case.index) == (4, (1, 2), 0)
        assert all(type(v) is int for v in (case.case_count, *case.lanelet_ids))

    @pytest.mark.parametrize(
        ("ends", "named"),
        [
            ([math.nan, 60, 100], "'segment_ends'[0] is not finite (nan)"),
            ([40, math.inf, 100], "'segment_ends'[1] is not finite (inf)"),
            ([40, 60, -math.inf], "'segment_ends'[2] is not finite (-inf)"),
            (["40", 60, 100], "'segment_ends'[0] is not a JSON number ('40')"),
            ([40, True, 100], "'segment_ends'[1] is not a JSON number (True)"),
            ([40, None, 100], "'segment_ends'[1] is not a JSON number (None)"),
            ([40, [60], 100], "'segment_ends'[1] is not a JSON number ([60])"),
            ([-1.0, 60, 100], "'segment_ends'[0] (-1.0) is below the segment's"),
            ([40, 30, 100], "'segment_ends'[1] (30) is below the segment's start"),
        ],
        ids=["nan", "inf", "-inf", "str", "bool", "null", "list", "neg", "back"],
    )
    def test_segment_ends_that_are_no_route_s_are_unreadable(
        self, tmp_path: Path, ends: list[Any], named: str
    ) -> None:
        # float() read NaN, "40" and true; a NaN end left a third of the
        # route's stations, so the spread was judged on the rest (#2563).
        _write(tmp_path, "a", _record())
        bad = _write(tmp_path, "b", _record())
        raw = json.loads(bad.read_text())
        raw["case"]["segment_ends"] = ends
        bad.write_text(json.dumps(raw))
        records, errors = load_gate_records(find_gate_records([tmp_path]))
        assert [r.path for r in records] == [tmp_path / "a_gate.json"]
        (error,) = errors
        assert error.startswith(f"{bad}: case ") and named in error
        assert main([str(tmp_path)]) == EXIT_ERROR

    def test_segment_ends_from_zero_and_equal_ends_are_read(
        self, tmp_path: Path
    ) -> None:
        # A segment of no length (an end equal to the one before, or a
        # first at 0) is the route's, as RouteMatch allows; ints read too.
        path = _write(tmp_path, "a", _record())
        raw = json.loads(path.read_text())
        raw["case"]["segment_ends"] = [0, 60, 60.0, 100]
        path.write_text(json.dumps(raw))
        ends = read_gate_record(path).case.segment_ends
        assert ends == (0.0, 60.0, 60.0, 100.0)
        assert all(type(v) is float for v in ends)

    @pytest.mark.parametrize(
        "value",
        [math.nan, math.inf, "1.0", True, False, None, [1.0]],
        ids=["nan", "inf", "str", "true", "false", "null", "list"],
    )
    @pytest.mark.parametrize("column", range(4))
    def test_an_ego_value_that_is_no_finite_json_number_is_unreadable(
        self, tmp_path: Path, value: Any, column: int
    ) -> None:
        # float() read true as 1.0 and "1.0" as 1.0 (#2563).
        _write(tmp_path, "a", _record())
        bad = _write(tmp_path, "b", _record())
        raw = json.loads(bad.read_text())
        raw["ego"]["rows"][3][column] = value
        bad.write_text(json.dumps(raw))
        records, errors = load_gate_records(find_gate_records([tmp_path]))
        assert [r.path for r in records] == [tmp_path / "a_gate.json"]
        (error,) = errors
        assert error.startswith(f"{bad}: malformed ego row")

    def test_an_ego_row_of_ints_is_read(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "a", _record())
        raw = json.loads(path.read_text())
        raw["ego"]["rows"] = [[0, 0, 0, 10], [1, 2, 0, 10]]
        path.write_text(json.dumps(raw))
        assert read_gate_record(path).ego == [
            (0.0, 0.0, 0.0, 10.0),
            (1.0, 2.0, 0.0, 10.0),
        ]

    def test_a_too_large_integer_is_unreadable(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "a", _record())
        raw = json.loads(path.read_text())
        raw["case"]["segment_ends"] = [10**400]
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="'segment_ends'.0. is not finite"):
            read_gate_record(path)


class TestSignedLateral:
    def test_left_of_the_route_is_positive(self) -> None:
        # The route runs along +x; +y is its left.
        assert signed_lateral((0.0, 0.0, 0.0), 5.0, 1.5, 1.5) == 1.5
        assert signed_lateral((0.0, 0.0, 0.0), 5.0, -1.5, 1.5) == -1.5

    def test_the_heading_turns_the_sides(self) -> None:
        # Running along +y, +x is its right.
        assert signed_lateral((0.0, 0.0, math.pi / 2), 2.0, 0.0, 2.0) == -2.0

    def test_on_the_line_is_zero(self) -> None:
        assert signed_lateral((0.0, 0.0, 0.0), 3.0, 0.0, 0.0) == 0.0


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------


class TestConsistency:
    def test_stations_sit_at_fractions_of_each_segment(self) -> None:
        record = _record(ends=(10.0, 20.0))
        values = station_values(record, 2)
        # 2.5 and 7.5 in the first segment, 12.5 and 17.5 in the second.
        assert sorted(values) == [(0, 0), (0, 1), (1, 0), (1, 1)]

    def test_a_station_behind_the_spawn_is_not_passed(self) -> None:
        record = _record(ego=_drive(start=30.0), ends=(40.0, 60.0, 100.0))
        values = station_values(record, 4)
        # Segment 0's stations at 5, 15, 25 m lie behind a spawn at 30 m.
        assert [k for k in values if k[0] == 0] == [(0, 3)]

    def test_values_are_interpolated_between_rows(self) -> None:
        rows = [(0.0, 0.0, 0.0, 0.0), (1.0, 10.0, 1.0, 10.0)]
        record = _record(ego=rows, ends=(10.0,))
        assert station_values(record, 1)[(0, 0)] == pytest.approx((0.5, 5.0))

    def test_identical_drives_do_not_spread(self) -> None:
        spread = consistency([_record(), _record()], 10, 2)
        assert spread.stations == 30
        assert spread.lateral_spread_m == pytest.approx(0.0)
        assert spread.speed_spread_mps == pytest.approx(0.0)

    def test_a_station_with_a_value_that_is_not_finite_is_not_measured(
        self,
    ) -> None:
        # Built directly, past the bound read_gate_record holds a record to:
        # interpolating between -1e308 and 1e308 overflows to inf (and nan).
        rows = _drive()
        rows[5] = (rows[5][0], rows[5][1], 1e308, 10.0)
        rows[6] = (rows[6][0], rows[6][1], -1e308, 10.0)
        spread = consistency([_record(ego=rows), _record()], 10, 2)
        assert spread.stations == 29
        assert spread.lateral_spread_m is not None
        assert math.isfinite(spread.lateral_spread_m)

    def test_the_largest_spread_is_found(self) -> None:
        wide = _drive(lateral=1.0, speed=12.0)
        spread = consistency([_record(), _record(ego=wide)], 10, 2)
        assert spread.lateral_spread_m == pytest.approx(0.5)
        assert spread.speed_spread_mps == pytest.approx(1.0)

    def test_matches_of_different_lengths_compare_by_fraction(self) -> None:
        # The same drive, through a pattern stretched to twice the length.
        long = _record(ego=_drive(end=200.0), ends=(80.0, 120.0, 200.0))
        spread = consistency([_record(), long], 5, 2)
        assert spread.stations == 15

    def test_a_station_too_few_runs_passed_is_not_measured(self) -> None:
        short = _record(ego=_drive(end=50.0))
        spread = consistency([_record(), short], 10, 2)
        # Segment 0 (0-40 m) and the first half of segment 1 (40-60 m).
        assert spread.stations == 15


class TestJudge:
    def test_success_rate_and_runs(self) -> None:
        gate = {"min_runs": 3, "min_success_rate": 0.6}
        verdict = judge([_record(gate=gate), _record(gate=gate, passed=False)])
        by_name = {c.name: c for c in verdict.criteria}
        assert not by_name["min_runs"].passed
        assert by_name["min_success_rate"].value == 0.5
        assert not by_name["min_success_rate"].passed
        assert not verdict.passed

    def test_case_coverage_counts_cases_per_map(self) -> None:
        gate = {"min_case_coverage": 0.5}
        verdict = judge(
            [
                _record(gate=gate, lanelets=(1,), case_count=2),
                _record(gate=gate, lanelets=(1,), case_count=2),  # a repeat
                _record(gate=gate, lanelets=(9,), case_count=2, map_name="Other"),
            ]
        )
        (_, case) = verdict.criteria
        assert case.value == pytest.approx(2 / 4)
        assert case.passed
        assert "2 of 4 case(s) on 2 map(s)" == case.detail

    def test_an_unexpanded_run_s_combinations_on_one_match_are_one_case(
        self,
    ) -> None:
        """#3986: a Hydra --multirun over a grid's parameters on one of three
        matches counts the matches it searched (3), not the combinations on
        them: its three runs are one case of three, not three of three."""
        gate = {"min_case_coverage": 1.0}
        runs = [
            _record(
                gate=gate,
                lanelets=(1,),
                case_count=3,
                parameters=f"speed={speed}",
                matches_counted=True,
            )
            for speed in (10, 20, 30)
        ]
        (_, case) = judge(runs).criteria
        assert case.value == pytest.approx(1 / 3)
        assert case.detail == "1 of 3 case(s) on 1 map(s)"
        assert not case.passed
        # Each match run, at whatever combination, covers them all.
        every = [
            _record(
                gate=gate,
                lanelets=(lanelet,),
                case_count=3,
                parameters="speed=10",
                matches_counted=True,
            )
            for lanelet in (1, 2, 3)
        ]
        (_, case) = judge(every).criteria
        assert case.value == pytest.approx(1.0)
        assert case.passed

    def test_an_unexpanded_run_mixed_with_an_expanded_grid_is_not_counted(
        self,
    ) -> None:
        """Its route counts in matches, the expansion's cases in combinations
        times matches: the unexpanded run's case is left out, never raising
        the share past what ran."""
        gate = {"min_case_coverage": 0.0}
        expanded = [
            _record(gate=gate, lanelets=(1,), case_count=6, parameters=f"speed={v}")
            for v in (10, 20)
        ]
        unexpanded = _record(
            gate=gate,
            lanelets=(2,),
            case_count=3,
            parameters="speed=10",
            matches_counted=True,
        )
        (_, case) = judge([*expanded, unexpanded]).criteria
        assert case.detail == "2 of 6 case(s) on 1 map(s)"
        warnings = judge([*expanded, unexpanded]).warnings
        assert any("different case counts" in w for w in warnings)
        assert any("leaves the latter out" in w for w in warnings)

    def test_unexpanded_runs_left_out_are_warned_of_with_equal_counts(
        self,
    ) -> None:
        """One combination on three matches counts as many cases as the
        matches: the counts agree, but the unexpanded runs are still left
        out, and the report says so."""
        gate = {"min_case_coverage": 0.0}
        records = [
            _record(gate=gate, lanelets=(1,), case_count=3, parameters="speed=10"),
            *(
                _record(
                    gate=gate,
                    lanelets=(lanelet,),
                    case_count=3,
                    parameters="speed=10",
                    matches_counted=True,
                )
                for lanelet in (2, 3)
            ),
        ]
        warnings = judge(records).warnings
        assert not any("different case counts" in w for w in warnings)
        assert any("leaves the latter out" in w for w in warnings)

    def test_unexpanded_runs_counted_are_not_warned_of(self) -> None:
        """An old record whose drawn parameter is judged away (as a
        comparison judges its baseline) keys by route, so the unexpanded run
        beside it counts: no warning that it was left out, as there is when
        it is keyed by its cell.  Nor any when the coverage is not known."""
        gate = {"min_case_coverage": 0.0}
        old = _record(gate=gate, lanelets=(1,), case_count=3, parameters="seed=3")
        unexpanded = _record(
            gate=gate, lanelets=(2,), case_count=3, matches_counted=True
        )
        verdict = judge([old, unexpanded], None, {"seed"})
        (_, case) = verdict.criteria
        assert case.detail == "2 of 3 case(s) on 1 map(s)"
        assert not any("leaves the latter out" in w for w in verdict.warnings)
        keyed_by_cell = judge([old, unexpanded]).warnings
        assert any("leaves the latter out" in w for w in keyed_by_cell)
        told_nothing = _record(
            gate=gate, lanelets=(3,), case_count=0, parameters="seed=4"
        )
        cell = _record(gate=gate, lanelets=(1,), case_count=3, parameters="v=1")
        verdict = judge([cell, unexpanded, told_nothing])
        assert not any("leaves the latter out" in w for w in verdict.warnings)

    def test_an_unexpanded_run_without_a_grid_counts_beside_an_expansion(
        self,
    ) -> None:
        """Without parameters, matches are the expansion's cases too: both
        count in one unit."""
        gate = {"min_case_coverage": 1.0}
        (_, case) = judge(
            [
                _record(gate=gate, lanelets=(1,), case_count=2),
                _record(gate=gate, lanelets=(2,), case_count=2, matches_counted=True),
            ]
        ).criteria
        assert case.detail == "2 of 2 case(s) on 1 map(s)"
        assert case.passed

    def test_unexpanded_runs_still_pair_by_their_parameters(self) -> None:
        """A comparison tells an unexpanded run's combinations apart: one
        that newly fails is a regression of its own."""
        gate = {"min_success_rate": 0.5}

        def runs(*passed: bool) -> list[GateRecord]:
            return [
                _record(
                    gate=gate,
                    passed=ok,
                    lanelets=(1,),
                    case_count=3,
                    parameters=f"speed={speed}",
                    matches_counted=True,
                )
                for speed, ok in zip((10, 20, 30), passed)
            ]

        comparison = compare(runs(True, True, True), runs(True, True, False))
        (case,) = comparison.newly_failing
        assert (case.baseline, case.candidate) == ((1, 1), (0, 1))

    def test_matches_split_differently_over_the_same_lanelets_are_two_cases(
        self,
    ) -> None:
        gate = {"min_case_coverage": 1.0}
        verdict = judge(
            [
                _record(
                    gate=gate, lanelets=(1, 2, 3, 4), case_count=2, split=(1, 1, 2)
                ),
                _record(
                    gate=gate,
                    lanelets=(1, 2, 3, 4),
                    case_count=2,
                    split=(2, 1, 1),
                    ends=(60.0, 80.0, 100.0),
                ),
            ]
        )
        (_, case) = verdict.criteria
        assert case.value == pytest.approx(1.0)
        assert case.passed
        assert case.detail == "2 of 2 case(s) on 1 map(s)"

    def test_records_without_the_split_share_a_case(self) -> None:
        gate = {"min_case_coverage": 1.0}
        verdict = judge(
            [
                _record(gate=gate, case_count=2, ends=(40.0, 60.0, 100.0)),
                _record(gate=gate, case_count=2, ends=(60.0, 60.0, 100.0)),
            ]
        )
        (_, case) = verdict.criteria
        assert case.value == pytest.approx(0.5)

    def test_an_old_and_a_new_record_of_one_match_are_one_case(self) -> None:
        gate = {"min_case_coverage": 1.0}
        verdict = judge(
            [
                _record(gate=gate, case_count=2),  # no split: written before
                _record(gate=gate, case_count=2, split=(1, 1, 1)),
                _record(gate=gate, lanelets=(7, 8, 9), case_count=2),
            ]
        )
        (_, case) = verdict.criteria
        assert case.value == pytest.approx(1.0)
        assert case.detail == "2 of 2 case(s) on 1 map(s)"

    def test_an_old_and_a_new_record_of_one_match_count_once_below_the_cap(
        self,
    ) -> None:
        # With three cases the two distinct ones are not hidden by the clamp
        # to the case count: counting the old record too would read 3 of 3.
        gate = {"min_case_coverage": 1.0}
        verdict = judge(
            [
                _record(gate=gate, case_count=3),  # no split: written before
                _record(gate=gate, case_count=3, split=(1, 1, 1)),
                _record(gate=gate, lanelets=(7, 8, 9), case_count=3),
            ]
        )
        (_, case) = verdict.criteria
        assert case.value == pytest.approx(2 / 3)
        assert case.detail == "2 of 3 case(s) on 1 map(s)"

    def test_an_unknown_case_count_fails_the_case_coverage(self) -> None:
        verdict = judge([_record(gate={"min_case_coverage": 0.1}, case_count=0)])
        assert verdict.criteria[-1].value is None
        assert not verdict.passed

    @pytest.mark.parametrize("missing", [0, -1])
    def test_a_record_with_no_count_fails_the_case_coverage_beside_counted_ones(
        self, missing: int
    ) -> None:
        # #2231: folded with max(), the count-less record was absorbed by the
        # counted one on its map, and the gate passed.
        gate = {"min_case_coverage": 0.1}
        verdict = judge(
            [
                _record(gate=gate, case_count=2),
                _record(gate=gate, lanelets=(7, 8, 9), case_count=missing),
                _record(gate=gate, lanelets=(4,), case_count=1, map_name="Other"),
            ]
        )
        (_, case) = verdict.criteria
        assert case.value is None
        assert not case.passed
        assert case.detail == "the case count on Town is not known"
        assert not verdict.passed
        assert verdict.warnings == []

    def test_differing_case_counts_on_a_map_take_the_largest_and_warn(
        self,
    ) -> None:
        gate = {"min_case_coverage": 0.5}
        verdict = judge(
            [
                _record(gate=gate, case_count=4),
                _record(gate=gate, lanelets=(7, 8, 9), case_count=6),
                _record(gate=gate, lanelets=(5,), case_count=4),
                _record(gate=gate, lanelets=(4,), case_count=1, map_name="Other"),
                _record(gate=gate, lanelets=(2,), case_count=3, map_name="Third"),
            ]
        )
        (_, case) = verdict.criteria
        assert case.value == pytest.approx(5 / 10)
        assert case.passed
        assert case.detail == "5 of 10 case(s) on 3 map(s)"
        assert verdict.warnings == [
            "the runs on Town state 2 different case counts (4, 6); the case "
            "coverage takes the largest, 6"
        ]

    def test_differing_case_counts_do_not_warn_without_the_criterion(
        self,
    ) -> None:
        verdict = judge(
            [_record(case_count=4), _record(lanelets=(7, 8, 9), case_count=6)]
        )
        assert verdict.warnings == []

    def test_trajectory_spread(self) -> None:
        gate = {"max_lateral_spread_m": 0.3, "max_speed_spread_mps": 2.0}
        verdict = judge(
            [_record(gate=gate), _record(gate=gate, ego=_drive(lateral=1.0))]
        )
        by_name = {c.name: c for c in verdict.criteria}
        assert not by_name["max_lateral_spread_m"].passed
        assert by_name["max_speed_spread_mps"].passed
        assert "segment 0" in by_name["max_lateral_spread_m"].detail

    def test_a_spread_nothing_measured_fails(self) -> None:
        verdict = judge([_record(gate={"max_lateral_spread_m": 1.0})])
        assert verdict.criteria[-1].value is None
        assert "no station" in verdict.criteria[-1].detail
        assert not verdict.passed

    def test_a_given_gate_replaces_the_recorded_one(self) -> None:
        verdict = judge([_record(passed=False)], GateSpec(min_success_rate=0.0))
        assert verdict.passed

    def test_different_gates_are_warned_about(self, tmp_path: Path) -> None:
        records = [
            _record(gate={"min_success_rate": 0.1}),
            _record(gate={"min_success_rate": 0.2}),
        ]
        for i, record in enumerate(records):
            _write(tmp_path, f"r{i}", record)
        verdict = judge(records)
        assert any("different gates" in w for w in verdict.warnings)

    def test_records_of_two_scenarios_are_judged_apart(self) -> None:
        verdicts = judge_all([_record(), _record(scenario="other")])
        assert [v.scenario for v in verdicts] == ["left_turn", "other"]

    def test_coverage_is_merged_from_the_files_beside_the_records(
        self, tmp_path: Path
    ) -> None:
        gate = {
            "min_scenario_coverage": 0.5,
            "coverage_items": [{"item": "x", "min": 1.0}],
        }
        records = []
        for i, value in enumerate((1, 2)):
            record = _record(gate=gate)
            _write(tmp_path, f"run{i}", record)
            collector = CoverageCollector(
                [CoverItem("x", lambda world: world.value, values=[1, 2, 3])]
            )
            collector.end(_World(value), 0.0)
            collector.write(tmp_path / f"run{i}_coverage.json", "S")
            records.append(record)
        verdict = judge(records)
        by_name = {c.name: c for c in verdict.criteria}
        assert by_name["min_scenario_coverage"].value == pytest.approx(2 / 3)
        assert by_name["min_scenario_coverage"].passed
        assert not by_name["coverage_items[x]"].passed
        assert by_name["coverage_items[x]"].detail == "1 hole(s)"

    def test_no_coverage_file_fails_a_coverage_criterion(self, tmp_path: Path) -> None:
        # A record that names no coverage file (the run wrote none) is
        # warned about, not an error.
        record = _record(gate={"min_odd_coverage": 0.1})
        _write(tmp_path, "run", record)
        record.files = {}
        verdict = judge([record])
        assert not verdict.passed
        assert any("no coverage file" in w for w in verdict.warnings)
        assert verdict.errors == []

    def test_a_named_coverage_file_that_is_missing_is_an_error(
        self, tmp_path: Path
    ) -> None:
        # The run names its coverage file only when it wrote it: one gone
        # since is an error, as a corrupt one is, not a warning (#2563).
        record = _record(gate={"min_odd_coverage": 0.1})
        _write(tmp_path, "run", record)
        verdict = judge([record])
        missing = tmp_path / "run_coverage.json"
        assert verdict.errors == [
            f"{missing}: the coverage file {record.path} names is missing"
        ]
        assert not any("no coverage file" in w for w in verdict.warnings)


class _World:
    def __init__(self, value: Any) -> None:
        self.value = value


class TestCli:
    def test_a_passing_gate_exits_0(self, tmp_path: Path, capsys: Any) -> None:
        _write(tmp_path, "a", _record())
        assert main([str(tmp_path), "--json", str(tmp_path / "v.json")]) == EXIT_PASSED
        assert "PASSED" in capsys.readouterr().out
        verdicts = json.loads((tmp_path / "v.json").read_text())["verdicts"]
        assert verdicts[0]["passed"] is True

    def test_a_failing_gate_exits_1(self, tmp_path: Path) -> None:
        _write(tmp_path, "a", _record(passed=False))
        markdown = tmp_path / "gate.md"
        assert main([str(tmp_path), "--markdown", str(markdown)]) == EXIT_FAILED
        assert "**FAIL**" in markdown.read_text()

    def test_one_file_for_the_json_and_the_markdown_exits_2(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        # The JSON verdict was written over the Markdown report (#3251).
        _write(tmp_path, "a", _record())
        out = tmp_path / "gate.out"
        with pytest.raises(SystemExit) as exited:
            main([str(tmp_path), "--json", str(out), "--markdown", str(out)])
        assert exited.value.code == EXIT_ERROR
        assert "name the same file" in capsys.readouterr().err
        assert not out.exists()

    def test_a_json_file_in_a_symlink_loop_is_not_a_traceback(
        self, tmp_path: Path
    ) -> None:
        # Path.resolve raised on the loop on Python 3.10-3.12 (#3251).
        _write(tmp_path, "a", _record())
        loop = tmp_path / "loop.json"
        loop.symlink_to("loop.json")
        markdown = tmp_path / "gate.md"
        args = [str(tmp_path), "--json", str(loop), "--markdown", str(markdown)]
        assert main(args) == EXIT_ERROR
        assert markdown.exists()

    def test_nothing_to_judge_exits_2(self, tmp_path: Path) -> None:
        assert main([str(tmp_path)]) == EXIT_ERROR

    def test_only_unreadable_records_still_write_the_outputs(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        # Nothing to judge still writes the JSON and the Markdown the docs
        # promise: no verdicts, the unreadable record and the exit code.
        runs = tmp_path / "runs"
        runs.mkdir()
        bad = runs / "x_gate.json"
        bad.write_text("{")
        markdown = tmp_path / "gate.md"
        verdict = tmp_path / "v.json"
        argv = [str(runs), "--markdown", str(markdown), "--json", str(verdict)]
        assert main(argv) == EXIT_ERROR
        out, err = capsys.readouterr()
        assert out == ""
        assert "scenario-gate: no gate record to judge" in err
        payload = json.loads(verdict.read_text())
        assert payload["verdicts"] == []
        assert [r["path"] for r in payload["unreadable_records"]] == [str(bad)]
        assert payload["unwritable_outputs"] == []
        assert payload["exit_code"] == EXIT_ERROR
        text = markdown.read_text()
        assert "No gate record to judge" in text
        assert "## Records that could not be read" in text
        assert str(bad) in text

    def test_a_scenario_matching_nothing_still_writes_the_json(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        runs = tmp_path / "runs"
        runs.mkdir()
        _write(runs, "a", _record())
        verdict = tmp_path / "v.json"
        argv = [str(runs), "--scenario", "nowhere", "--json", str(verdict)]
        assert main(argv) == EXIT_ERROR
        out, err = capsys.readouterr()
        assert "No gate record to judge" in out
        assert "`nowhere`" in out
        assert "scenario-gate: no gate record to judge" in err
        payload = json.loads(verdict.read_text())
        assert payload["verdicts"] == []
        assert payload["unreadable_records"] == []
        assert payload["exit_code"] == EXIT_ERROR

    def test_two_sets_with_nothing_to_compare_still_write_the_json(
        self, tmp_path: Path
    ) -> None:
        base = tmp_path / "base"
        cand = tmp_path / "cand"
        base.mkdir()
        cand.mkdir()
        verdict = tmp_path / "v.json"
        assert main([str(base), str(cand), "--json", str(verdict)]) == EXIT_ERROR
        payload = json.loads(verdict.read_text())
        assert payload["comparisons"] == []
        assert payload["exit_code"] == EXIT_ERROR

    def test_nothing_to_judge_with_an_unwritable_json_names_it(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        verdict = tmp_path / "v.json"
        verdict.mkdir()
        runs = tmp_path / "runs"
        runs.mkdir()
        assert main([str(runs), "--json", str(verdict)]) == EXIT_ERROR
        err = capsys.readouterr().err
        assert f"scenario-gate: cannot write {verdict}: " in err
        assert "Traceback" not in err

    def test_a_missing_markdown_directory_exits_2(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        runs = tmp_path / "runs"
        runs.mkdir()
        _write(runs, "a", _record())
        markdown = tmp_path / "missing" / "gate.md"
        verdict = tmp_path / "v.json"
        argv = [str(runs), "--markdown", str(markdown), "--json", str(verdict)]
        assert main(argv) == EXIT_ERROR
        err = capsys.readouterr().err
        assert err.splitlines() == [
            f"scenario-gate: cannot write {markdown}: No such file or directory"
        ]
        assert "Traceback" not in err
        # The JSON is still written.
        assert json.loads(verdict.read_text())["verdicts"][0]["passed"] is True

    def test_a_json_path_that_is_a_directory_exits_2(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        runs = tmp_path / "runs"
        runs.mkdir()
        _write(runs, "a", _record())
        verdict = tmp_path / "v.json"
        verdict.mkdir()
        assert main([str(runs), "--json", str(verdict)]) == EXIT_ERROR
        out, err = capsys.readouterr()
        assert "PASSED" in out
        lines = err.splitlines()
        assert len(lines) == 1
        assert lines[0].startswith(f"scenario-gate: cannot write {verdict}: ")
        assert "Traceback" not in err

    def test_both_outputs_unwritable_name_both(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        runs = tmp_path / "runs"
        runs.mkdir()
        _write(runs, "a", _record(passed=False))
        markdown = tmp_path / "missing" / "gate.md"
        verdict = tmp_path / "v.json"
        verdict.mkdir()
        argv = [str(runs), "--markdown", str(markdown), "--json", str(verdict)]
        assert main(argv) == EXIT_ERROR
        out, err = capsys.readouterr()
        assert out == ""
        lines = err.splitlines()
        assert len(lines) == 2
        assert lines[0].startswith(f"scenario-gate: cannot write {markdown}: ")
        assert lines[1].startswith(f"scenario-gate: cannot write {verdict}: ")
        assert "Traceback" not in err

    def test_an_unreadable_record_exits_2(self, tmp_path: Path) -> None:
        _write(tmp_path, "a", _record())
        (tmp_path / "b_gate.json").write_text("{")
        assert main([str(tmp_path)]) == EXIT_ERROR

    @pytest.mark.parametrize(
        ("key", "value"),
        [("case", "m"), ("files", ["x"]), ("gate", None), ("outcome", 1)],
    )
    def test_a_malformed_record_exits_2(
        self, tmp_path: Path, capsys: Any, key: str, value: Any
    ) -> None:
        # A passing record beside it: the malformed one is reported as
        # unreadable (2), not as a failed gate (1), nor ignored (0).
        _write(tmp_path, "a", _record())
        path = _write(tmp_path, "b", _record())
        raw = json.loads(path.read_text())
        if value is None:
            del raw[key]
        else:
            raw[key] = value
        path.write_text(json.dumps(raw))
        assert main([str(tmp_path)]) == EXIT_ERROR
        assert "b_gate.json" in capsys.readouterr().err

    @pytest.mark.parametrize("passed", ["false", "no", 1, [0], "missing"])
    def test_a_passed_that_is_not_a_boolean_exits_2(
        self, tmp_path: Path, capsys: Any, passed: Any
    ) -> None:
        # Only failed runs on disk: read as truthy, "false" would make the
        # success rate 100% and the gate pass (0). It is unreadable (2), and
        # the error names the file and the value.
        verdict = tmp_path / "v.json"
        _write(tmp_path, "a", _record(passed=False))
        path = _write(tmp_path, "b", _record(passed=False))
        raw = json.loads(path.read_text())
        if passed == "missing":
            del raw["outcome"]["passed"]
        else:
            raw["outcome"]["passed"] = passed
        path.write_text(json.dumps(raw))
        assert main([str(tmp_path), "--json", str(verdict)]) == EXIT_ERROR
        err = capsys.readouterr().err
        assert "b_gate.json" in err
        assert "'passed' is not a JSON boolean" in err
        shown = None if passed == "missing" else passed
        assert repr(shown) in err
        # The other record is still judged, as the failed run it is.
        judged = json.loads(verdict.read_text())["verdicts"][0]
        assert (judged["runs"], judged["passed_runs"]) == (1, 0)

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ('"index":0', '"index":1e999'),
            ('"lanelet_ids":[1,', '"lanelet_ids":[Infinity,'),
            ('"case_count":4', '"case_count":-Infinity'),
        ],
    )
    def test_an_infinite_integer_exits_2(
        self, tmp_path: Path, capsys: Any, old: str, new: str
    ) -> None:
        verdict = tmp_path / "v.json"
        _write(tmp_path, "a", _record())
        path = _write(tmp_path, "b", _record())
        text = path.read_text()
        assert old in text
        path.write_text(text.replace(old, new))
        with pytest.raises(ValueError, match="b_gate.json"):
            read_gate_record(path)
        assert main([str(tmp_path), "--json", str(verdict)]) == EXIT_ERROR
        assert "b_gate.json" in capsys.readouterr().err
        # The other record is still judged.
        assert json.loads(verdict.read_text())["verdicts"][0]["runs"] == 1

    @pytest.mark.parametrize(
        "gate",
        [{"bogus_field": 1}, {"min_success_rate": "x"}, {"min_success_rate": 2.0}],
    )
    def test_a_malformed_gate_exits_2(
        self, tmp_path: Path, capsys: Any, gate: dict[str, Any]
    ) -> None:
        verdict = tmp_path / "v.json"
        _write(tmp_path, "a", _record())
        _write(tmp_path, "b", _record(gate=gate))
        assert main([str(tmp_path), "--json", str(verdict)]) == EXIT_ERROR
        assert "b_gate.json: not a valid gate" in capsys.readouterr().err
        # The other record is still judged.
        assert json.loads(verdict.read_text())["verdicts"][0]["runs"] == 1

    def test_a_malformed_gate_is_refused_with_a_document_too(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        # The document's gate replaces the records', but a record whose gate
        # is malformed is corrupt all the same.
        runs = tmp_path / "runs"
        _write(runs, "a", _record())
        _write(runs, "b", _record(gate={"bogus_field": 1}))
        document = new_document()
        document.id = "left_turn"
        document.route = _route()
        document.gate = GateSpec(min_success_rate=0.0)
        path = tmp_path / "document.yaml"
        save_document(document, path)
        assert main([str(runs), "--document", str(path)]) == EXIT_ERROR
        assert "b_gate.json: not a valid gate" in capsys.readouterr().err

    def test_a_gate_naming_a_cover_item_twice_is_unreadable(
        self, tmp_path: Path
    ) -> None:
        # GateSpec alone accepts it: judged, the two entries made two
        # criteria named coverage_items[x], of which a comparison reported
        # one only, hiding a regressed threshold.
        twice = {
            "coverage_items": [{"item": "x", "min": 0.9}, {"item": "x", "min": 0.5}]
        }
        _write(tmp_path, "a", _record())
        _write(tmp_path, "b", _record(gate=twice))
        records, errors = load_gate_records(find_gate_records([tmp_path]))
        assert [r.path for r in records] == [tmp_path / "a_gate.json"]
        assert errors == [
            f"{tmp_path / 'b_gate.json'}: not a valid gate (the gate names "
            "cover item(s) 'x' twice in coverage_items; keep one entry each)"
        ]

    def test_judging_a_gate_naming_a_cover_item_twice_raises(self) -> None:
        # The Python API (judge, compare, judge_all, compare_all) too: a
        # comparison would report one of the two criteria only.
        twice = {
            "coverage_items": [{"item": "x", "min": 0.9}, {"item": "x", "min": 0.5}]
        }
        with pytest.raises(ValueError, match="names cover item.*'x' twice"):
            judge([_record(gate=twice)])
        with pytest.raises(ValueError, match="names cover item.*'x' twice"):
            judge([_record()], GateSpec.model_validate(twice))

    def test_a_gate_naming_a_cover_item_twice_exits_2_in_a_comparison(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        # Without --document the latest record's gate is judged; one that
        # repeats an item is reported as a malformed gate is, and the other
        # records are still judged.
        twice = {
            "coverage_items": [{"item": "x", "min": 0.9}, {"item": "x", "min": 0.5}]
        }
        baseline = tmp_path / "baseline"
        candidate = tmp_path / "candidate"
        _write(baseline, "a", _record())
        _write(candidate, "a", _record())
        _write(candidate, "b", _record(gate=twice))
        verdict = tmp_path / "v.json"
        argv = [str(baseline), str(candidate), "--json", str(verdict)]
        assert main(argv) == EXIT_ERROR
        bad = candidate / "b_gate.json"
        assert f"{bad}: not a valid gate (" in capsys.readouterr().err
        payload = json.loads(verdict.read_text())
        assert payload["exit_code"] == EXIT_ERROR
        [entry] = payload["unreadable_records"]
        assert entry["path"] == str(bad)
        assert "cover item(s) 'x' twice" in entry["reason"]

    def test_a_gate_naming_a_cover_item_twice_is_refused_with_a_document_too(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        runs = tmp_path / "runs"
        _write(runs, "a", _record())
        _write(
            runs,
            "b",
            _record(
                gate={
                    "coverage_items": [
                        {"item": "x", "min": 0.5},
                        {"item": "x", "min": 0.5},
                    ]
                }
            ),
        )
        document = new_document()
        document.id = "left_turn"
        document.route = _route()
        document.gate = GateSpec(min_success_rate=0.0)
        path = tmp_path / "document.yaml"
        save_document(document, path)
        assert main([str(runs), "--document", str(path)]) == EXIT_ERROR
        assert "b_gate.json: not a valid gate" in capsys.readouterr().err

    def test_deeply_nested_json_exits_2(self, tmp_path: Path, capsys: Any) -> None:
        verdict = tmp_path / "v.json"
        _write(tmp_path, "a", _record())
        path = tmp_path / "b_gate.json"
        path.write_text("[" * 200_000 + "]" * 200_000)
        with pytest.raises(ValueError, match="b_gate.json: cannot be read"):
            read_gate_record(path)
        assert main([str(tmp_path), "--json", str(verdict)]) == EXIT_ERROR
        assert "b_gate.json" in capsys.readouterr().err
        assert json.loads(verdict.read_text())["verdicts"][0]["runs"] == 1

    def test_a_huge_integer_literal_names_the_file(self, tmp_path: Path) -> None:
        # Past Python's integer digit limit (4300 digits; 3.11, backported to
        # 3.10.7) json.loads raises ValueError, which names the file.
        path = tmp_path / "b_gate.json"
        path.write_text('{"schema": ' + "1" * 5000 + "}")
        with pytest.raises(ValueError, match="b_gate.json: "):
            read_gate_record(path)
        assert main([str(tmp_path)]) == EXIT_ERROR

    @pytest.mark.parametrize("column", [1, 2, 3])
    @pytest.mark.parametrize("value", [1e160, -1e308])
    def test_a_huge_ego_value_exits_2(
        self, tmp_path: Path, capsys: Any, column: int, value: float
    ) -> None:
        verdict = tmp_path / "v.json"
        gate = {"max_lateral_spread_m": 1.0, "max_speed_spread_mps": 1.0}
        _write(tmp_path, "a", _record(gate=gate))
        _write(tmp_path, "c", _record(gate=gate))
        path = _write(tmp_path, "b", _record(gate=gate))
        raw = json.loads(path.read_text())
        raw["ego"]["rows"][3][column] = value
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="b_gate.json: ego row .* beyond 1e"):
            read_gate_record(path)
        assert main([str(tmp_path), "--json", str(verdict)]) == EXIT_ERROR
        assert "b_gate.json" in capsys.readouterr().err
        assert json.loads(verdict.read_text())["verdicts"][0]["runs"] == 2

    def test_a_lone_surrogate_exits_2(self, tmp_path: Path, capsys: Any) -> None:
        verdict = tmp_path / "v.json"
        markdown = tmp_path / "gate.md"
        _write(tmp_path, "a", _record())
        path = _write(tmp_path, "b", _record())
        # json.dumps escapes it as \ud800, which json.loads reads back as a
        # lone surrogate.
        path.write_text(path.read_text().replace('"Left turn"', '"\\ud800"'))
        with pytest.raises(ValueError, match="b_gate.json: cannot be read"):
            read_gate_record(path)
        argv = [str(tmp_path), "--json", str(verdict), "--markdown", str(markdown)]
        assert main(argv) == EXIT_ERROR
        assert "b_gate.json" in capsys.readouterr().err
        assert json.loads(verdict.read_text())["verdicts"][0]["runs"] == 1

    @pytest.mark.parametrize("to_markdown", [True, False])
    def test_a_report_naming_a_file_that_is_not_utf_8_exits_2(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        to_markdown: bool,
    ) -> None:
        """An unreadable record whose name is not UTF-8 is named in the
        report with a lone surrogate, which the Markdown file and a strict
        stdout write as a backslash escape rather than fail on (#2956)."""
        import io
        import sys

        _write(tmp_path, "a", _record())
        name = os.fsdecode(b"caf\xe9_gate.json")
        (tmp_path / name).write_text("{not json")
        stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict")
        monkeypatch.setattr(sys, "stdout", stdout)
        # stderr as Python opens it: with backslashreplace.
        stderr = io.TextIOWrapper(
            io.BytesIO(), encoding="utf-8", errors="backslashreplace"
        )
        monkeypatch.setattr(sys, "stderr", stderr)
        markdown = tmp_path / "r.md"
        argv = [str(tmp_path)] + (["--markdown", str(markdown)] if to_markdown else [])
        assert main(argv) == EXIT_ERROR
        stdout.flush()
        written = (
            markdown.read_text(encoding="utf-8")
            if to_markdown
            else stdout.buffer.getvalue().decode("utf-8")  # type: ignore[attr-defined]
        )
        assert "caf\\udce9_gate.json" in written
        stderr.flush()
        assert b"cannot write" not in stderr.buffer.getvalue()  # type: ignore[attr-defined]

    def test_a_lone_surrogate_in_two_sets_exits_2(self, tmp_path: Path) -> None:
        base, cand = tmp_path / "base", tmp_path / "cand"
        _write(base, "a", _record())
        _write(cand, "a", _record())
        path = _write(cand, "b", _record())
        path.write_text(path.read_text().replace('"Left turn"', '"\\ud800"'))
        assert main([str(base), str(cand)]) == EXIT_ERROR

    @pytest.mark.parametrize(
        "content",
        # The last nested too deep for the decoder (#2955).
        [b"{", b"\xff", b"[1]", b"[" * 100_000 + b"]" * 100_000],
        ids=["unclosed", "not-utf-8", "not-an-object", "nested-too-deep"],
    )
    def test_a_corrupt_coverage_file_exits_2(
        self, tmp_path: Path, capsys: Any, content: bytes
    ) -> None:
        verdict = tmp_path / "v.json"
        gate = {"min_odd_coverage": 0.0}
        _write(tmp_path, "a", _record(gate=gate))
        _write(tmp_path, "b", _record(gate=gate))
        (tmp_path / "b_coverage.json").write_bytes(content)
        assert main([str(tmp_path), "--json", str(verdict)]) == EXIT_ERROR
        assert "b_coverage.json: the coverage file cannot be read" in (
            capsys.readouterr().err
        )
        judged = json.loads(verdict.read_text())["verdicts"][0]
        # Both records are still judged; the error is in the verdict.
        assert judged["runs"] == 2
        assert any("b_coverage.json" in e for e in judged["errors"])

    def test_a_missing_coverage_file_a_record_names_exits_2(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        # Two records name their coverage files and only one is there: the
        # grade judged on the one would pass, and the gate exited 0 (#2563).
        verdict = tmp_path / "v.json"
        gate = {"min_scenario_coverage": 0.3}
        for i in range(2):
            _write(tmp_path, f"run{i}", _record(gate=gate))
        collector = CoverageCollector(
            [CoverItem("x", lambda world: world.value, values=[1, 2, 3])]
        )
        collector.end(_World(1), 0.0)
        collector.write(tmp_path / "run0_coverage.json", "S")
        assert main([str(tmp_path), "--json", str(verdict)]) == EXIT_ERROR
        missing = tmp_path / "run1_coverage.json"
        assert f"{missing}: the coverage file" in capsys.readouterr().err
        judged = json.loads(verdict.read_text())["verdicts"][0]
        assert judged["runs"] == 2
        assert any(str(missing) in e and "missing" in e for e in judged["errors"])
        assert not any("no coverage file" in w for w in judged["warnings"])

    def test_a_coverage_file_two_records_name_counts_once(self, tmp_path: Path) -> None:
        # Read once per record, its one hit reached the target of 2 and the
        # grade was inflated (#3247, #3745).
        verdict = tmp_path / "v.json"
        gate = {"min_scenario_coverage": 0.3}
        _write(tmp_path, "a", _record(gate=gate))
        b = _write(tmp_path, "b", _record(gate=gate))
        raw = json.loads(b.read_text())
        raw["files"]["coverage"] = "a_coverage.json"
        b.write_text(json.dumps(raw))
        collector = CoverageCollector(
            [CoverItem("x", lambda world: world.value, values=[1, 2, 3], target=2)]
        )
        collector.end(_World(1), 0.0)
        collector.write(tmp_path / "a_coverage.json", "S")
        assert main([str(tmp_path), "--json", str(verdict)]) == EXIT_FAILED
        judged = json.loads(verdict.read_text())["verdicts"][0]
        assert judged["runs"] == 2
        (criterion,) = (
            c for c in judged["criteria"] if c["name"] == "min_scenario_coverage"
        )
        assert criterion["value"] == 0.0
        assert criterion["detail"] == "1 coverage file(s)"

    def test_a_record_naming_no_coverage_file_still_only_warns(
        self, tmp_path: Path
    ) -> None:
        # A run that wrote no coverage file names none: not an error.
        gate = {"min_scenario_coverage": 0.3}
        _write(tmp_path, "run0", _record(gate=gate))
        collector = CoverageCollector(
            [CoverItem("x", lambda world: world.value, values=[1, 2, 3])]
        )
        collector.end(_World(1), 0.0)
        collector.write(tmp_path / "run0_coverage.json", "S")
        bare = _record(gate=gate)
        write_gate_record(tmp_path / "run1_gate.json", bare)
        assert main([str(tmp_path)]) == EXIT_PASSED

    def test_a_corrupt_coverage_file_exits_2_in_two_sets(self, tmp_path: Path) -> None:
        base, cand = tmp_path / "base", tmp_path / "cand"
        gate = {"min_odd_coverage": 0.0}
        _write(base, "a", _record(gate=gate))
        _write(cand, "a", _record(gate=gate))
        (base / "a_coverage.json").write_text("{")
        assert main([str(base), str(cand)]) == EXIT_ERROR

    def test_a_file_not_in_utf8_exits_2(self, tmp_path: Path, capsys: Any) -> None:
        verdict = tmp_path / "v.json"
        _write(tmp_path, "a", _record())
        path = tmp_path / "b_gate.json"
        path.write_bytes(b'{"schema": "\xff\xfe"}')
        with pytest.raises(ValueError, match="b_gate.json: cannot be read"):
            read_gate_record(path)
        assert main([str(tmp_path), "--json", str(verdict)]) == EXIT_ERROR
        assert "b_gate.json" in capsys.readouterr().err
        assert json.loads(verdict.read_text())["verdicts"][0]["runs"] == 1

    def test_a_record_without_a_gate_alone_exits_2(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "a", _record())
        raw = json.loads(path.read_text())
        del raw["gate"]
        path.write_text(json.dumps(raw))
        assert main([str(tmp_path)]) == EXIT_ERROR

    def test_the_documents_gate_rejudges_the_runs(self, tmp_path: Path) -> None:
        _write(tmp_path, "a", _record(passed=False))
        document = new_document()
        document.id = "left_turn"
        document.route = _route()
        document.gate = GateSpec(min_success_rate=0.0)
        path = tmp_path / "document.yaml"
        save_document(document, path)
        assert main([str(tmp_path), "--document", str(path)]) == EXIT_PASSED

    def test_tilde_paths_are_the_home_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Bash leaves ~ in --flag=~/x as it is (#3553).
        monkeypatch.setenv("HOME", str(tmp_path))
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        runs = tmp_path / "runs"
        runs.mkdir()
        _write(runs, "a", _record(passed=False))
        document = new_document()
        document.id = "left_turn"
        document.route = _route()
        document.gate = GateSpec(min_success_rate=0.0)
        save_document(document, tmp_path / "document.yaml")
        code = main(
            [
                "~/runs",
                "--document=~/document.yaml",
                "--json=~/v.json",
                "--markdown=~/gate.md",
            ]
        )
        assert code == EXIT_PASSED
        assert json.loads((tmp_path / "v.json").read_text())["verdicts"]
        assert "PASS" in (tmp_path / "gate.md").read_text()
        assert not any(elsewhere.iterdir())  # no directory named ~

    def test_a_document_without_a_gate_exits_2(self, tmp_path: Path) -> None:
        _write(tmp_path, "a", _record())
        path = tmp_path / "document.yaml"
        save_document(new_document(), path)
        assert main([str(tmp_path), "--document", str(path)]) == EXIT_ERROR


class TestRegression:
    """Two sets of runs: a baseline's and a candidate's (degradation checks)."""

    GATE = {"min_success_rate": 0.5, "max_lateral_spread_m": 0.6}

    def _runs(self, *passed: bool, lateral: float = 0.0) -> list[GateRecord]:
        return [
            _record(
                gate=self.GATE,
                passed=ok,
                lanelets=(i,),
                ego=_drive(lateral=lateral * i),
            )
            for i, ok in enumerate(passed)
        ]

    def test_nothing_changed_is_no_regression(self) -> None:
        comparison = compare(self._runs(True, True), self._runs(True, True))
        assert not comparison.regressed
        assert comparison.passed
        assert {c.change for c in comparison.criteria} == {"same"}

    def test_a_criterion_that_passed_and_fails_regressed(self) -> None:
        comparison = compare(
            self._runs(True, True, True), self._runs(True, False, False)
        )
        by_name = {c.name: c for c in comparison.criteria}
        assert by_name["min_success_rate"].change == "regressed"
        assert by_name["min_success_rate"].delta == pytest.approx(1 / 3 - 1)
        assert comparison.regressed and not comparison.ok()

    def test_a_case_that_passed_and_fails_regressed_inside_the_gate(self) -> None:
        # Still above the success rate: the gate passes, the case regressed.
        comparison = compare(
            self._runs(True, True, True), self._runs(True, True, False)
        )
        assert comparison.candidate is not None and comparison.candidate.passed
        (case,) = comparison.newly_failing
        assert (case.lanelet_ids, case.baseline, case.candidate) == (
            (2,),
            (1, 1),
            (0, 1),
        )
        assert comparison.regressed
        # The gate decides by default; strict, the regression fails it.
        assert comparison.ok()
        assert not comparison.ok(strict=True)

    def test_a_fixed_case_is_reported(self) -> None:
        comparison = compare(self._runs(True, False), self._runs(True, True))
        assert [c.lanelet_ids for c in comparison.fixed] == [(1,)]
        by_name = {c.name: c for c in comparison.criteria}
        assert by_name["min_success_rate"].change == "better"
        assert not comparison.regressed

    def test_a_wider_spread_is_worse(self) -> None:
        comparison = compare(
            self._runs(True, True, lateral=0.2), self._runs(True, True, lateral=0.8)
        )
        by_name = {c.name: c for c in comparison.criteria}
        assert by_name["max_lateral_spread_m"].change == "worse"
        assert not comparison.regressed  # still within 0.6 m

    def test_both_are_judged_against_the_candidates_gate(self) -> None:
        baseline = [_record(gate={"min_success_rate": 0.1}, passed=False)]
        candidate = [_record(gate={"min_success_rate": 0.0}, passed=False)]
        comparison = compare(baseline, candidate)
        assert comparison.baseline is not None and comparison.baseline.passed
        assert any("another gate" in w for w in comparison.warnings)

    def test_a_scenario_the_candidate_did_not_run_regressed(self) -> None:
        (comparison,) = compare_all(self._runs(True), [])
        assert comparison.candidate is None
        assert comparison.regressed

    def test_a_scenario_new_to_the_candidate_is_judged_alone(self) -> None:
        (comparison,) = compare_all([], self._runs(True, True))
        assert comparison.baseline is None
        assert {c.change for c in comparison.criteria} == {"new"}
        assert comparison.passed


class TestRegressionCli:
    def _set(self, root: Path, *passed: bool) -> Path:
        root.mkdir()
        for i, ok in enumerate(passed):
            _write(root, f"r{i}", _record(passed=ok, lanelets=(i,)))
        return root

    def test_two_sets_with_no_regression_exit_0(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        base = self._set(tmp_path / "base", True, True)
        cand = self._set(tmp_path / "cand", True, True)
        out = tmp_path / "c.json"
        assert main([str(base), str(cand), "--json", str(out)]) == EXIT_PASSED
        assert "no regression" in capsys.readouterr().out
        payload = json.loads(out.read_text())
        assert payload["comparisons"][0]["regressed"] is False

    def test_a_newly_failing_case_inside_the_gate_exits_0(self, tmp_path: Path) -> None:
        # 1 of 2 passed: the gate's 0.5 success rate still holds.
        base = self._set(tmp_path / "base", True, True)
        cand = self._set(tmp_path / "cand", True, False)
        markdown = tmp_path / "c.md"
        argv = [str(base), str(cand), "--markdown", str(markdown)]
        assert main(argv) == EXIT_PASSED
        text = markdown.read_text()
        assert "REGRESSED" in text and "Newly failing cases" in text

    def test_fail_on_regression_makes_it_exit_1(self, tmp_path: Path) -> None:
        base = self._set(tmp_path / "base", True, True)
        cand = self._set(tmp_path / "cand", True, False)
        argv = [str(base), str(cand), "--fail-on-regression"]
        assert main(argv) == EXIT_FAILED

    def test_a_candidate_failing_the_gate_exits_1(self, tmp_path: Path) -> None:
        base = self._set(tmp_path / "base", True, True)
        cand = self._set(tmp_path / "cand", False, False)
        assert main([str(base), str(cand)]) == EXIT_FAILED

    def test_fail_on_regression_needs_two_sets(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit) as exited:
            main([str(tmp_path), "--fail-on-regression"])
        assert exited.value.code == 2

    def test_more_than_two_sets_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit) as exited:
            main([str(tmp_path), str(tmp_path), str(tmp_path)])
        assert exited.value.code == 2


class TestTheRunnerWritesTheRecord:
    """scenario_runner._write_gate_record: the scenario's record, and the
    outputs the run wrote beside it."""

    class _Scenario:
        def __init__(self, record: Optional[GateRecord]) -> None:
            self._record = record

        def gate_record(self, _result: Any, _stem: str) -> Optional[GateRecord]:
            return self._record

    def test_only_the_outputs_written_are_named(self, tmp_path: Path) -> None:
        from autoware_carla_scenario.conditions import ScenarioResult
        from autoware_carla_scenario.scenario_runner import _write_gate_record

        (tmp_path / "Left_result.json").write_text("{}")
        (tmp_path / "Left.trajectory.jsonl").write_text("")
        result = ScenarioResult(passed=True, message="", elapsed_seconds=1.0)
        _write_gate_record(tmp_path, "Left", self._Scenario(_record()), result)  # type: ignore[arg-type]
        record = read_gate_record(tmp_path / "Left_gate.json")
        assert record.files == {
            "result": "Left_result.json",
            "trajectory": "Left.trajectory.jsonl",
        }
        assert record.file("coverage") is None

    def test_the_result_written_after_the_record_is_named(self, tmp_path: Path) -> None:
        from autoware_carla_scenario.conditions import ScenarioResult
        from autoware_carla_scenario.scenario_runner import _write_gate_record

        result = ScenarioResult(passed=True, message="", elapsed_seconds=1.0)
        _write_gate_record(
            tmp_path,
            "Left",
            self._Scenario(_record()),  # type: ignore[arg-type]
            result,
            result_follows=True,
        )
        record = read_gate_record(tmp_path / "Left_gate.json")
        assert record.files == {"result": "Left_result.json"}

    def test_a_scenario_without_a_record_writes_none(self, tmp_path: Path) -> None:
        from autoware_carla_scenario.conditions import ScenarioResult
        from autoware_carla_scenario.scenario_runner import _write_gate_record

        result = ScenarioResult(passed=True, message="", elapsed_seconds=1.0)
        _write_gate_record(tmp_path, "X", self._Scenario(None), result)  # type: ignore[arg-type]
        _write_gate_record(tmp_path, "Y", object(), result)  # type: ignore[arg-type]
        assert not list(tmp_path.iterdir())


# ---------------------------------------------------------------------------
# Cases that raised and left no record (#1826)
# ---------------------------------------------------------------------------


def _batch_summary(directory: Path, passed: list[bool], errored: list[int]) -> None:
    """A local batch's ``batch_results.json``, as the batch writes it."""
    from autoware_carla_scenario.batch_report import write_batch_result_json
    from autoware_carla_scenario.conditions import ScenarioResult

    results = [
        ScenarioResult(passed=p, message="", elapsed_seconds=1.0) for p in passed
    ]
    names = [f"left_turn-{i}" for i in range(len(passed))]
    write_batch_result_json(names, results, directory, errored=errored)


def _slurm_batch(directory: Path, outcomes: list[Optional[dict[str, Any]]]) -> None:
    """A SLURM batch of one case per outcome (``None``: no outcome yet)."""
    root = directory / "slurm"
    (root / "results").mkdir(parents=True)
    cases = [
        {"index": i, "label": f"left_turn-{i}", "stem": f"left_turn-{i}"}
        for i in range(len(outcomes))
    ]
    (root / "manifest.json").write_text(json.dumps({"version": 2, "cases": cases}))
    for i, outcome in enumerate(outcomes):
        if outcome is not None:
            (root / "results" / f"{i}.json").write_text(json.dumps(outcome))


def _outcome(passed: bool, errored: bool = False) -> dict[str, Any]:
    result = {
        "passed": passed,
        "message": "",
        "elapsed_seconds": 1.0,
        "condition_statuses": [],
    }
    return {"result": result, "errored": errored}


class TestUnrecordedCases:
    """7 of 10 cases raise and 3 pass: judged over the 3 records alone, the
    gate would pass at 3/3 (#1826)."""

    def _three_passed(self, directory: Path) -> None:
        for i in range(3):
            _write(
                directory, f"left_turn-{i}", _record(gate={"min_success_rate": 0.95})
            )

    def test_a_batch_with_errored_cases_is_refused(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        self._three_passed(tmp_path)
        _batch_summary(tmp_path, [True] * 3 + [False] * 7, errored=list(range(3, 10)))
        assert main([str(tmp_path)]) == EXIT_ERROR
        captured = capsys.readouterr()
        assert captured.out == ""
        (line,) = captured.err.strip().splitlines()
        assert "7 of 10 case(s) raised" in line
        assert "left_turn-3, left_turn-4" in line and "and 2 more" in line
        assert "--allow-unrecorded" in line

    def test_allow_unrecorded_judges_the_records_with_a_warning(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        self._three_passed(tmp_path)
        _batch_summary(tmp_path, [True] * 3 + [False] * 7, errored=list(range(3, 10)))
        assert main([str(tmp_path), "--allow-unrecorded"]) == EXIT_PASSED
        assert "warning: " in capsys.readouterr().err

    def test_a_batch_without_errors_is_judged_as_before(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        self._three_passed(tmp_path)
        _batch_summary(tmp_path, [True] * 3, errored=[])
        assert unrecorded_cases(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_PASSED
        assert capsys.readouterr().err == ""

    def test_a_batch_nested_in_the_runs_is_found(self, tmp_path: Path) -> None:
        batch = tmp_path / "2026-11-06" / "12-00-00"
        batch.mkdir(parents=True)
        self._three_passed(batch)
        _batch_summary(batch, [True] * 3 + [False], errored=[3])
        (line,) = unrecorded_cases(tmp_path)
        assert line.startswith(f"{batch}: 1 of 4 case(s)")
        # A record named on its own is judged as it is.
        record = batch / "left_turn-0_gate.json"
        assert unrecorded_cases(record) == []
        assert main([str(record)]) == EXIT_PASSED

    def test_either_set_of_a_comparison_is_checked(self, tmp_path: Path) -> None:
        baseline, candidate = tmp_path / "v1", tmp_path / "v2"
        baseline.mkdir()
        candidate.mkdir()
        self._three_passed(baseline)
        self._three_passed(candidate)
        _batch_summary(baseline, [True] * 3 + [False], errored=[3])
        assert main([str(baseline), str(candidate)]) == EXIT_ERROR

    def test_an_unreadable_summary_is_refused(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        self._three_passed(tmp_path)
        (tmp_path / "batch_results.json").write_text("{not json")
        assert unrecorded_cases(tmp_path) == []
        (line,) = batch_read_errors(tmp_path)
        assert "cannot be read" in line
        assert main([str(tmp_path)]) == EXIT_ERROR
        (err,) = capsys.readouterr().err.strip().splitlines()
        assert "--allow-unrecorded does not apply" in err
        assert "Run them again" not in err

    @pytest.mark.parametrize(
        "entries", [[1, None], [{"scenario": "a"}, 1], ["x"], [[]], {"a": 1}, 1]
    )
    @pytest.mark.parametrize("allow", [False, True])
    def test_a_summary_that_is_no_array_of_objects_is_refused(
        self, tmp_path: Path, capsys: Any, entries: Any, allow: bool
    ) -> None:
        # #2231: an entry that is no object raised AttributeError out of
        # main(); the summary cannot be read, as batch_resume refuses it.
        self._three_passed(tmp_path)
        summary = tmp_path / "batch_results.json"
        summary.write_text(json.dumps(entries))
        argv = [str(tmp_path), *(["--allow-unrecorded"] if allow else [])]
        assert main(argv) == EXIT_ERROR
        captured = capsys.readouterr()
        assert captured.out == ""
        (err,) = captured.err.strip().splitlines()
        assert f"{summary}: not a batch summary (not a JSON array of objects)" in err
        assert "--allow-unrecorded does not apply" in err

    def test_an_unreadable_summary_is_refused_with_allow_unrecorded(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        # What it left without a record cannot be told: not a warning (#1830).
        self._three_passed(tmp_path)
        (tmp_path / "batch_results.json").write_text("{not json")
        assert main([str(tmp_path), "--allow-unrecorded"]) == EXIT_ERROR
        captured = capsys.readouterr()
        assert captured.out == ""
        (err,) = captured.err.strip().splitlines()
        assert "batch summary cannot be read" in err
        assert "warning" not in err

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
    def test_a_summary_that_is_a_fifo_is_unreadable_not_a_hang(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        # #3593: reading a FIFO with no writer blocked scenario-gate forever.
        # It is not opened: it cannot be read, as a corrupt summary cannot.
        # main() runs in a thread, so a regression fails here, not hangs.
        import threading

        self._three_passed(tmp_path)
        summary = tmp_path / "batch_results.json"
        os.mkfifo(summary)
        codes: list[int] = []
        thread = threading.Thread(
            target=lambda: codes.append(main([str(tmp_path), "--allow-unrecorded"])),
            daemon=True,
        )
        thread.start()
        thread.join(timeout=30)
        if thread.is_alive():
            # Let the blocked reader through (a writer opens, then closes:
            # the reader sees EOF), so the thread ends with the test.
            os.close(os.open(summary, os.O_WRONLY | os.O_NONBLOCK))
            thread.join(timeout=30)
            pytest.fail(f"scenario-gate blocked reading the FIFO {summary}")
        assert codes == [EXIT_ERROR]
        captured = capsys.readouterr()
        assert captured.out == ""
        (err,) = captured.err.strip().splitlines()
        assert f"{summary}: the batch summary cannot be read (not a regular file)" in (
            err
        )

    def test_a_summary_linked_to_a_regular_file_is_read_as_before(
        self, tmp_path: Path
    ) -> None:
        # #3593: a symbolic link to a regular summary is still followed, as
        # the gate always followed it: only a file that is no regular one is
        # refused.
        from autoware_carla_scenario.batch_report import write_batch_result_json
        from autoware_carla_scenario.conditions import ScenarioResult

        batch = tmp_path / "batch"
        self._three_passed(batch)
        names = [f"left_turn-{i}" for i in range(10)]
        done = [ScenarioResult(passed=True, message="", elapsed_seconds=1.0)] * 3
        write_batch_result_json(names, done, tmp_path / "elsewhere", pending=True)
        (batch / "batch_results.json").symlink_to(
            tmp_path / "elsewhere" / "batch_results.json"
        )
        (line,) = unrecorded_cases(batch)
        assert "7 of 10 case(s)" in line
        assert main([str(batch)]) == EXIT_ERROR
        assert main([str(batch), "--allow-unrecorded"]) == EXIT_PASSED

    def test_a_summary_with_pending_cases_is_refused(self, tmp_path: Path) -> None:
        # A batch that died on its 4th case: the 3 it passed, and the 7 it
        # never finished, pending (#1831).
        from autoware_carla_scenario.batch_report import write_batch_result_json
        from autoware_carla_scenario.conditions import ScenarioResult

        self._three_passed(tmp_path)
        names = [f"left_turn-{i}" for i in range(10)]
        done = [ScenarioResult(passed=True, message="", elapsed_seconds=1.0)] * 3
        write_batch_result_json(names, done, tmp_path, pending=True)
        (line,) = unrecorded_cases(tmp_path)
        assert "7 of 10 case(s)" in line
        assert "left_turn-3, left_turn-4" in line
        assert main([str(tmp_path)]) == EXIT_ERROR
        assert main([str(tmp_path), "--allow-unrecorded"]) == EXIT_PASSED

    def test_an_errored_local_case_with_a_record_at_its_stem_is_not_counted(
        self, tmp_path: Path
    ) -> None:
        # Its last attempt raised once its run had ended: the record it wrote
        # is judged, as a SLURM case's is (#1957).  A pending case counts
        # whatever is at its stem, and a summary naming no stem counts the
        # errored case as before.
        from autoware_carla_scenario.batch_report import write_batch_result_json
        from autoware_carla_scenario.conditions import ScenarioResult

        self._three_passed(tmp_path)
        names = [f"left_turn-{i}" for i in range(4)]
        stems = [f"left_turn-{i}" for i in range(4)]
        done = [ScenarioResult(passed=True, message="", elapsed_seconds=1.0)] * 3
        write_batch_result_json(names[:3], done, tmp_path, errored=[2], stems=stems)
        assert unrecorded_cases(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_PASSED
        # No record at the errored case's stem: counted.
        write_batch_result_json(
            names[:3], done, tmp_path, errored=[2], stems=["a", "b", "c"]
        )
        (line,) = unrecorded_cases(tmp_path)
        assert "1 of 3 case(s)" in line and "left_turn-2" in line
        # No stems: counted.
        write_batch_result_json(names[:3], done, tmp_path, errored=[2])
        assert len(unrecorded_cases(tmp_path)) == 1
        # An unsafe stem is not followed.
        write_batch_result_json(
            names[:3], done, tmp_path, errored=[2], stems=["a", "b", "../x"]
        )
        assert len(unrecorded_cases(tmp_path)) == 1
        # Pending, with a record at its stem (a case killed after writing
        # it): counted.
        write_batch_result_json(names, done, tmp_path, pending=True, stems=stems)
        (tmp_path / "left_turn-3_gate.json").write_bytes(
            (tmp_path / "left_turn-0_gate.json").read_bytes()
        )
        (line,) = unrecorded_cases(tmp_path)
        assert "1 of 4 case(s)" in line and "left_turn-3" in line

    def test_a_slurm_batch_counts_errored_and_missing_cases(
        self, tmp_path: Path
    ) -> None:
        self._three_passed(tmp_path)
        _slurm_batch(
            tmp_path,
            [
                *(_outcome(True) for _ in range(3)),
                _outcome(False, errored=True),
                None,  # no outcome: killed, or still running
                {"result": {"passed": "false"}},  # no verdict
            ],
        )
        (line,) = unrecorded_cases(tmp_path)
        assert "3 of 6 case(s)" in line
        assert "left_turn-3, left_turn-4, left_turn-5" in line
        assert main([str(tmp_path)]) == EXIT_ERROR

    def test_a_slurm_case_with_a_record_is_not_counted(self, tmp_path: Path) -> None:
        # Its run wrote a record, and then the task raised (#1826): the
        # record is judged, and the batch is not refused for it.
        self._three_passed(tmp_path)
        _slurm_batch(tmp_path, [_outcome(True), _outcome(True), _outcome(True, True)])
        # The collected summary lists the case as errored too; the outcomes
        # are read, not it.
        _batch_summary(tmp_path, [True] * 3, errored=[2])
        assert unrecorded_cases(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_PASSED

    def test_a_slurm_batch_without_errors_is_judged_as_before(
        self, tmp_path: Path
    ) -> None:
        self._three_passed(tmp_path)
        _slurm_batch(tmp_path, [_outcome(True) for _ in range(3)])
        assert unrecorded_cases(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_PASSED

    def test_an_unreadable_slurm_manifest_is_refused(self, tmp_path: Path) -> None:
        self._three_passed(tmp_path)
        (tmp_path / "slurm").mkdir()
        (tmp_path / "slurm" / "manifest.json").write_text(json.dumps({"version": 99}))
        assert unrecorded_cases(tmp_path) == []
        (line,) = batch_read_errors(tmp_path)
        assert "SLURM manifest cannot be read" in line
        assert main([str(tmp_path), "--allow-unrecorded"]) == EXIT_ERROR


class TestErroredJobs:
    """A ``--multirun`` sweep of 10 jobs, 7 given up: they leave a marker each
    (``case_errored.json``), and no summary (#1830)."""

    def _sweep(self, root: Path, given_up: int = 7) -> None:
        from autoware_carla_scenario.gate.errored import write_case_errored

        for i in range(3):
            job = root / str(i)
            job.mkdir(parents=True)
            _write(job, "App", _record(gate={"min_success_rate": 0.95}))
        for i in range(3, 3 + given_up):
            write_case_errored(
                root / str(i),
                overrides=[f"+case={i}"],
                exit_code=None if i == 3 else 1,
                attempts=1,
                reason="timed out after 900s" if i == 3 else "exit code 1",
            )

    def test_a_sweep_with_a_marker_is_refused(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        sweep = tmp_path / "multirun" / "2026-11-06" / "12-00-00"
        self._sweep(sweep)
        assert main([str(tmp_path)]) == EXIT_ERROR
        captured = capsys.readouterr()
        assert captured.out == ""
        (line,) = captured.err.strip().splitlines()
        assert line.startswith(f"scenario-gate: {sweep}: 7 job(s) of the sweep")
        assert "3 (timed out after 900s), 4 (exit code 1)" in line
        assert "and 2 more" in line
        assert "--allow-unrecorded" in line

    def test_allow_unrecorded_judges_the_sweep_with_a_warning(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        self._sweep(tmp_path)
        assert main([str(tmp_path), "--allow-unrecorded"]) == EXIT_PASSED
        (line,) = capsys.readouterr().err.strip().splitlines()
        assert line.startswith("scenario-gate: warning: ")

    @staticmethod
    def _dated(path: Path, marker: Path, offset: float) -> None:
        """Date *path* *offset* seconds after the marker *marker*."""
        at = marker.stat().st_mtime + offset
        os.utime(path, (at, at))

    def test_a_marker_beside_a_gate_record_is_not_counted(self, tmp_path: Path) -> None:
        from autoware_carla_scenario.gate.errored import (
            write_case_errored,
            write_case_unfinished,
        )

        self._sweep(tmp_path, given_up=0)
        # Its attempt started (the unfinished marker), its run wrote a record,
        # and then the job failed: the record is judged.  The marker of the
        # job given up keeps when the attempt started (#2416).
        marker = write_case_unfinished(tmp_path / "2", overrides=[], attempt=1)
        self._dated(tmp_path / "2" / "App_gate.json", marker, 0.0)
        self._dated(marker, marker, -10.0)
        write_case_errored(
            tmp_path / "2", overrides=[], exit_code=1, attempts=1, reason="x"
        )
        assert unrecorded_cases(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_PASSED

    def test_a_marker_beside_an_older_gate_record_is_counted(
        self, tmp_path: Path
    ) -> None:
        from autoware_carla_scenario.gate.errored import (
            write_case_errored,
            write_case_unfinished,
        )

        self._sweep(tmp_path, given_up=0)
        # Job 0 passed before; run again into the same directory (#2416), it
        # did not finish (a segfault): its marker is newer than the record,
        # which is the earlier run's.
        marker = write_case_unfinished(tmp_path / "0", overrides=[], attempt=1)
        self._dated(tmp_path / "0" / "App_gate.json", marker, -1.0)
        (line,) = unrecorded_cases(tmp_path)
        assert "1 job(s)" in line and "0 (did not finish" in line
        assert main([str(tmp_path)]) == EXIT_ERROR
        # Its rerun raised instead (Hydra's basic sweeper): the marker of the
        # job given up keeps when the attempt started, and still counts.
        write_case_errored(
            tmp_path / "0", overrides=[], exit_code=1, attempts=1, reason="x"
        )
        (line,) = unrecorded_cases(tmp_path)
        assert "0 (x)" in line
        # A given-up marker that replaced none is dated itself.
        marker = write_case_errored(
            tmp_path / "1", overrides=[], exit_code=1, attempts=1, reason="y"
        )
        self._dated(tmp_path / "1" / "App_gate.json", marker, -1.0)
        (line,) = unrecorded_cases(tmp_path)
        assert "2 job(s)" in line and "1 (y)" in line

    def test_a_gate_record_written_after_the_marker_is_judged(
        self, tmp_path: Path
    ) -> None:
        from autoware_carla_scenario.gate.errored import write_case_unfinished

        self._sweep(tmp_path, given_up=0)
        # The rerun wrote its record as old as its marker, or newer, and was
        # killed after it: the record is judged, as before.
        for job, offset in (("0", 0.0), ("1", 1.0)):
            marker = write_case_unfinished(tmp_path / job, overrides=[], attempt=1)
            self._dated(tmp_path / job / "App_gate.json", marker, offset)
        assert unrecorded_cases(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_PASSED

    def test_an_unfinished_marker_beside_a_result_is_not_counted(
        self, tmp_path: Path
    ) -> None:
        from autoware_carla_scenario.gate.errored import write_case_unfinished

        self._sweep(tmp_path, given_up=0)
        # A scenario without a gate wrote its result, and its job was killed
        # before the marker was removed (#1840).
        write_case_unfinished(tmp_path / "3", overrides=[], attempt=1)
        (tmp_path / "3" / "App_result.json").write_text("{}")
        assert unrecorded_cases(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_PASSED

    def test_a_given_up_marker_beside_a_result_still_counts(
        self, tmp_path: Path
    ) -> None:
        from autoware_carla_scenario.gate.errored import write_case_errored

        self._sweep(tmp_path, given_up=0)
        # The result may be an earlier attempt's: the job was given up.
        write_case_errored(
            tmp_path / "3", overrides=[], exit_code=1, attempts=2, reason="exit code 1"
        )
        (tmp_path / "3" / "App_result.json").write_text("{}")
        (line,) = unrecorded_cases(tmp_path)
        assert "1 job(s) of the sweep" in line and "3 (exit code 1)" in line
        assert main([str(tmp_path)]) == EXIT_ERROR

    def test_an_unreadable_marker_beside_a_result_still_counts(
        self, tmp_path: Path
    ) -> None:
        self._sweep(tmp_path, given_up=0)
        (tmp_path / "3").mkdir()
        (tmp_path / "3" / "case_errored.json").write_text("{not json")
        (tmp_path / "3" / "App_result.json").write_text("{}")
        (line,) = unrecorded_cases(tmp_path)
        assert "1 job(s) of the sweep" in line and "(3)" in line
        assert main([str(tmp_path)]) == EXIT_ERROR

    def test_an_unfinished_marker_beside_an_older_result_still_counts(
        self, tmp_path: Path
    ) -> None:
        import os

        from autoware_carla_scenario.gate.errored import write_case_unfinished

        self._sweep(tmp_path, given_up=0)
        # An earlier run in the same directory left its result; the attempt
        # after it was killed before it wrote one.
        result = tmp_path / "3" / "App_result.json"
        result.parent.mkdir()
        result.write_text("{}")
        marker = write_case_unfinished(tmp_path / "3", overrides=[], attempt=1)
        os.utime(result, (1_000_000, 1_000_000))
        os.utime(marker, (2_000_000, 2_000_000))
        (line,) = unrecorded_cases(tmp_path)
        assert "1 job(s) of the sweep" in line and "3 (did not finish" in line
        assert main([str(tmp_path)]) == EXIT_ERROR
        # A result written no earlier than the marker is this attempt's.
        os.utime(result, (2_000_000, 2_000_000))
        assert unrecorded_cases(tmp_path) == []

    def test_an_unreadable_marker_still_counts(self, tmp_path: Path) -> None:
        self._sweep(tmp_path, given_up=0)
        (tmp_path / "3").mkdir()
        (tmp_path / "3" / "case_errored.json").write_text("{not json")
        (line,) = unrecorded_cases(tmp_path)
        assert "1 job(s) of the sweep" in line and "(3)" in line
        assert batch_read_errors(tmp_path) == []

    def test_a_sweep_without_markers_is_judged_as_before(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        self._sweep(tmp_path, given_up=0)
        assert unrecorded_cases(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_PASSED
        assert capsys.readouterr().err == ""


class TestSweepPlan:
    """A lanelet sweep of 5 jobs, killed in job 3: its plan
    (``sweep_plan.json``) lists every job, jobs 1-2 wrote a record, job 3
    left its unfinished marker, and jobs 4-5 never started (#1833)."""

    def _sweep(self, root: Path, ran: int = 2, killed: bool = True) -> None:
        from autoware_carla_scenario.gate.errored import write_case_unfinished
        from autoware_carla_scenario.gate.sweep_plan import write_sweep_plan

        write_sweep_plan(root, [(root / str(i), [f"+case={i}"]) for i in range(5)])
        for i in range(ran):
            job = root / str(i)
            job.mkdir(parents=True)
            _write(job, "App", _record(gate={"min_success_rate": 0.5}))
        if killed:
            write_case_unfinished(root / str(ran), overrides=[], attempt=1)

    def test_planned_jobs_that_never_ran_are_refused(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        self._sweep(tmp_path)
        lines = unrecorded_cases(tmp_path)
        assert len(lines) == 2
        assert "1 job(s) of the sweep" in lines[0]
        assert "2 (did not finish" in lines[0]
        assert lines[1] == (
            f"{tmp_path}: 2 of 5 planned job(s) of the sweep never ran, and "
            "left no gate record (3, 4); the gate would be judged over the "
            "runs that survived"
        )
        assert batch_read_errors(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_ERROR
        assert "never ran" in capsys.readouterr().err

    def test_allow_unrecorded_judges_the_records_there_are(
        self, tmp_path: Path
    ) -> None:
        self._sweep(tmp_path)
        assert main([str(tmp_path), "--allow-unrecorded"]) == EXIT_PASSED

    def test_a_complete_sweep_is_judged_as_before(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        self._sweep(tmp_path, ran=5, killed=False)
        assert unrecorded_cases(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_PASSED
        assert capsys.readouterr().err == ""

    def test_a_job_with_a_result_and_no_record_ran(self, tmp_path: Path) -> None:
        """A scenario without a gate writes a result and no record: its job
        ran, and is no concern of the gate."""
        from autoware_carla_scenario.gate.sweep_plan import write_sweep_plan

        write_sweep_plan(tmp_path, [(tmp_path / "0", ["+case=0"])])
        (tmp_path / "0").mkdir()
        (tmp_path / "0" / "App_result.json").write_text('{"passed": true}')
        assert unrecorded_cases(tmp_path) == []

    def test_an_unreadable_plan_is_refused_either_way(self, tmp_path: Path) -> None:
        self._sweep(tmp_path, ran=5, killed=False)
        (tmp_path / "sweep_plan.json").write_text("{not json")
        assert unrecorded_cases(tmp_path) == []
        (line,) = batch_read_errors(tmp_path)
        assert "the sweep plan cannot be read" in line
        assert main([str(tmp_path), "--allow-unrecorded"]) == EXIT_ERROR

    @pytest.mark.parametrize(
        "schema", [None, "autoware_carla_scenario.sweep_plan/2", 1, "missing"]
    )
    def test_a_plan_of_another_schema_is_refused(
        self, tmp_path: Path, schema: Any
    ) -> None:
        # Its jobs may not be read as this one's are, as a gate record of
        # another schema is refused (#2265).
        import json as json_module

        from autoware_carla_scenario.gate.sweep_plan import (
            SWEEP_PLAN_SCHEMA,
            read_sweep_plan,
            write_sweep_plan,
        )

        path = write_sweep_plan(tmp_path, [(tmp_path / "0", ["+case=0"])])
        data = json_module.loads(path.read_text())
        assert data["schema"] == SWEEP_PLAN_SCHEMA
        if schema == "missing":
            del data["schema"]
            schema = None
        else:
            data["schema"] = schema
        path.write_text(json_module.dumps(data))
        with pytest.raises(ValueError, match=f"not a sweep plan \\(schema {schema!r}"):
            read_sweep_plan(path)
        (line,) = batch_read_errors(tmp_path)
        assert "the sweep plan cannot be read" in line
        # Planned again, it is replaced whole, as one that cannot be read.
        write_sweep_plan(tmp_path, [(tmp_path / "1", [])])
        assert [j.name for j, _ in read_sweep_plan(path)] == ["1"]

    def test_planning_again_keeps_the_jobs_it_does_not_run(
        self, tmp_path: Path
    ) -> None:
        """A ``--resume-from 3`` rerun into the same directory plans jobs
        2-4 again, and keeps jobs 0-1, which it skips."""
        import json as json_module

        from autoware_carla_scenario.gate.sweep_plan import (
            read_sweep_plan,
            write_sweep_plan,
        )

        self._sweep(tmp_path)
        write_sweep_plan(
            tmp_path,
            [(tmp_path / str(i), [f"+case={i}", "+new"]) for i in (2, 3, 4)],
            [tmp_path / "0", tmp_path / "1"],
        )
        jobs = read_sweep_plan(tmp_path / "sweep_plan.json")
        assert [(j.name, o) for j, o in jobs] == [
            ("0", ["+case=0"]),
            ("1", ["+case=1"]),
            ("2", ["+case=2", "+new"]),
            ("3", ["+case=3", "+new"]),
            ("4", ["+case=4", "+new"]),
        ]
        # Relative to the plan: a sweep directory moved whole keeps its plan.
        data = json_module.loads((tmp_path / "sweep_plan.json").read_text())
        assert [j["dir"] for j in data["jobs"]] == ["0", "1", "2", "3", "4"]

    def test_a_sweep_planned_again_without_resuming_drops_the_earlier_jobs(
        self, tmp_path: Path
    ) -> None:
        """#3146: a new sweep of 2 jobs into the directory of one of 5 that
        stopped after job 2 plans its own jobs alone: run to the end, it is
        judged, not refused for the earlier sweep's jobs 2-4."""
        from autoware_carla_scenario.gate.sweep_plan import (
            read_sweep_plan,
            write_sweep_plan,
        )

        self._sweep(tmp_path, killed=False)
        assert len(unrecorded_cases(tmp_path)) == 1
        write_sweep_plan(tmp_path, [(tmp_path / str(i), ["+b"]) for i in range(2)])
        jobs = read_sweep_plan(tmp_path / "sweep_plan.json")
        assert [(j.name, o) for j, o in jobs] == [("0", ["+b"]), ("1", ["+b"])]
        # Both jobs run again, replacing the earlier run's outputs.
        for i in range(2):
            job = tmp_path / str(i)
            for stale in job.iterdir():
                stale.unlink()
            _write(job, "App", _record(gate={"min_success_rate": 0.5}))
        assert unrecorded_cases(tmp_path) == []
        assert main([str(tmp_path)]) == EXIT_PASSED

    def test_a_resume_that_expands_to_fewer_jobs_drops_those_past_its_end(
        self, tmp_path: Path
    ) -> None:
        """#3146: a ``--resume-from 2`` rerun of a sweep that now has 3 jobs
        keeps job 0, which it skips, and drops the earlier plan's jobs 3-4,
        which the sweep no longer has."""
        from autoware_carla_scenario.gate.sweep_plan import (
            read_sweep_plan,
            write_sweep_plan,
        )

        self._sweep(tmp_path)
        write_sweep_plan(
            tmp_path,
            [(tmp_path / str(i), [f"+case={i}", "+new"]) for i in (1, 2)],
            [tmp_path / "0"],
        )
        jobs = read_sweep_plan(tmp_path / "sweep_plan.json")
        assert [(j.name, o) for j, o in jobs] == [
            ("0", ["+case=0"]),
            ("1", ["+case=1", "+new"]),
            ("2", ["+case=2", "+new"]),
        ]

    def test_a_job_outside_the_sweep_directory_is_written_absolute(
        self, tmp_path: Path
    ) -> None:
        from autoware_carla_scenario.gate.sweep_plan import (
            read_sweep_plan,
            write_sweep_plan,
        )

        elsewhere = tmp_path / "elsewhere" / "0"
        write_sweep_plan(tmp_path / "sweep", [(elsewhere, [])])
        ((job, _),) = read_sweep_plan(tmp_path / "sweep" / "sweep_plan.json")
        assert job == elsewhere


# ---------------------------------------------------------------------------
# #2456: --document with another --scenario, normalized gates, the JSON's
# unreadable records
# ---------------------------------------------------------------------------


def _left_turn_document(tmp_path: Path, min_success_rate: float) -> Path:
    document = new_document()
    document.id = "left_turn"
    document.route = _route()
    document.gate = GateSpec(min_success_rate=min_success_rate)
    path = tmp_path / "left_turn.yaml"
    save_document(document, path)
    return path


class TestDocumentAndScenario:
    def _cut_in_runs(self, runs: Path) -> None:
        # One of two passed under their own strict gate.
        strict = {"min_success_rate": 1.0}
        _write(runs, "a", _record(scenario="cut_in", passed=True, gate=strict))
        _write(
            runs,
            "b",
            _record(scenario="cut_in", passed=False, gate=strict, lanelets=(4, 5)),
        )

    def test_another_scenario_than_the_documents_exits_2(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        runs = tmp_path / "runs"
        runs.mkdir()
        self._cut_in_runs(runs)
        document = _left_turn_document(tmp_path, 0.5)
        assert main([str(runs)]) == EXIT_FAILED
        capsys.readouterr()
        argv = [str(runs), "--document", str(document), "--scenario", "cut_in"]
        assert main(argv) == EXIT_ERROR
        out, err = capsys.readouterr()
        assert out == ""
        assert "--scenario cut_in is not the id of --document" in err
        assert "(left_turn)" in err

    def test_another_scenario_is_refused_with_two_sets_too(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        baseline, candidate = tmp_path / "base", tmp_path / "cand"
        baseline.mkdir()
        candidate.mkdir()
        self._cut_in_runs(baseline)
        self._cut_in_runs(candidate)
        document = _left_turn_document(tmp_path, 0.5)
        argv = [
            str(baseline),
            str(candidate),
            "--document",
            str(document),
            "--scenario",
            "cut_in",
        ]
        assert main(argv) == EXIT_ERROR
        assert "is not the id of --document" in capsys.readouterr().err

    def test_the_documents_own_id_as_scenario_is_allowed(self, tmp_path: Path) -> None:
        _write(tmp_path, "a", _record(passed=False))
        document = _left_turn_document(tmp_path, 0.0)
        argv = [str(tmp_path), "--document", str(document), "--scenario", "left_turn"]
        assert main(argv) == EXIT_PASSED

    def test_a_document_naming_a_cover_item_twice_exits_2(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        # load_document() runs no validator: two entries for one item made
        # two criteria of one name, of which a comparison reported one only,
        # hiding a regressed threshold.
        _write(tmp_path, "a", _record())
        document = new_document()
        document.id = "left_turn"
        document.route = _route()
        document.gate = GateSpec(
            coverage_items=[
                GateCoverageItem(item="x", min=0.9),
                GateCoverageItem(item="x", min=0.5),
            ]
        )
        path = tmp_path / "left_turn.yaml"
        save_document(document, path)
        json_path = tmp_path / "v.json"
        argv = [str(tmp_path), str(tmp_path), "--document", str(path)]
        assert main([*argv, "--json", str(json_path)]) == EXIT_ERROR
        assert "names cover item(s) 'x' twice" in capsys.readouterr().err
        assert not json_path.exists()


class TestNormalizedGates:
    def test_identical_gates_leaving_out_defaults_do_not_warn(self) -> None:
        sparse = {"min_success_rate": 0.5}
        full = GateSpec(min_success_rate=0.5).to_dict()
        assert sparse != full  # the record leaves out the defaults
        comparison = compare([_record(gate=sparse)], [_record(gate=sparse)])
        assert not any("another gate" in w for w in comparison.warnings)
        comparison = compare([_record(gate=sparse)], [_record(gate=full)])
        assert not any("another gate" in w for w in comparison.warnings)
        verdict = judge([_record(gate=sparse), _record(gate=full, lanelets=(4,))])
        assert not any("different gates" in w for w in verdict.warnings)

    def test_really_different_gates_still_warn(self) -> None:
        comparison = compare(
            [_record(gate={"min_success_rate": 0.4})],
            [_record(gate={"min_success_rate": 0.5})],
        )
        assert any("another gate" in w for w in comparison.warnings)
        verdict = judge(
            [
                _record(gate={"min_success_rate": 0.4}),
                _record(gate={"min_success_rate": 0.5}, lanelets=(4,)),
            ]
        )
        assert any("different gates" in w for w in verdict.warnings)


class TestJsonReportsWhatWasNotRead:
    def test_a_clean_run_lists_nothing_and_its_exit_code(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        runs.mkdir()
        _write(runs, "a", _record(passed=False))
        verdict = tmp_path / "v.json"
        assert main([str(runs), "--json", str(verdict)]) == EXIT_FAILED
        payload = json.loads(verdict.read_text())
        assert payload["verdicts"][0]["passed"] is False
        assert payload["unreadable_records"] == []
        assert payload["unwritable_outputs"] == []
        assert payload["exit_code"] == EXIT_FAILED

    def test_an_unreadable_record_is_listed_in_the_json_and_markdown(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        runs = tmp_path / "runs"
        runs.mkdir()
        _write(runs, "a", _record())
        bad = runs / "b_gate.json"
        bad.write_text("{")
        verdict, markdown = tmp_path / "v.json", tmp_path / "gate.md"
        argv = [str(runs), "--json", str(verdict), "--markdown", str(markdown)]
        assert main(argv) == EXIT_ERROR
        err = capsys.readouterr().err
        payload = json.loads(verdict.read_text())
        # The surviving run passes, but the report does not hide the other.
        assert payload["verdicts"][0]["passed"] is True
        assert payload["exit_code"] == EXIT_ERROR
        [entry] = payload["unreadable_records"]
        assert entry["path"] == str(bad)
        assert entry["reason"].startswith("cannot be read (")
        # stderr names it as before.
        assert f"scenario-gate: {bad}: {entry['reason']}" in err.splitlines()
        text = markdown.read_text()
        assert "## Records that could not be read" in text
        assert f"- `{bad}`: {entry['reason']}" in text

    def test_an_invalid_gate_is_listed_with_its_reason(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        runs.mkdir()
        _write(runs, "a", _record())
        _write(runs, "b", _record(gate={"min_success_rate": 2.0}))
        verdict = tmp_path / "v.json"
        assert main([str(runs), "--json", str(verdict)]) == EXIT_ERROR
        [entry] = json.loads(verdict.read_text())["unreadable_records"]
        assert entry["path"] == str(runs / "b_gate.json")
        assert entry["reason"].startswith("not a valid gate (")

    def test_an_unwritable_markdown_is_listed_in_the_json(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        runs.mkdir()
        _write(runs, "a", _record())
        markdown = tmp_path / "missing" / "gate.md"
        verdict = tmp_path / "v.json"
        argv = [str(runs), "--markdown", str(markdown), "--json", str(verdict)]
        assert main(argv) == EXIT_ERROR
        payload = json.loads(verdict.read_text())
        assert payload["unwritable_outputs"] == [
            {"path": str(markdown), "reason": "No such file or directory"}
        ]
        assert payload["exit_code"] == EXIT_ERROR

    def test_two_sets_list_the_unreadable_records_too(self, tmp_path: Path) -> None:
        baseline, candidate = tmp_path / "base", tmp_path / "cand"
        baseline.mkdir()
        candidate.mkdir()
        _write(baseline, "a", _record())
        _write(candidate, "a", _record())
        (candidate / "b_gate.json").write_text("[]")
        verdict = tmp_path / "v.json"
        argv = [str(baseline), str(candidate), "--json", str(verdict)]
        assert main(argv) == EXIT_ERROR
        payload = json.loads(verdict.read_text())
        assert payload["comparisons"][0]["passed"] is True
        assert [e["path"] for e in payload["unreadable_records"]] == [
            str(candidate / "b_gate.json")
        ]
        assert payload["exit_code"] == EXIT_ERROR

    def test_load_gate_records_still_returns_lines(self, tmp_path: Path) -> None:
        bad = tmp_path / "b_gate.json"
        bad.write_text("{")
        records, errors = load_gate_records([bad])
        assert records == []
        assert len(errors) == 1
        assert errors[0].startswith(f"{bad}: cannot be read (")
