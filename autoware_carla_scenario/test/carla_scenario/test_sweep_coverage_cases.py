"""What a gate's case coverage counts of a route sweep's grid (#2813).

* A case is keyed by its grid cell, not by the values drawn for it: the
  samples of one cell on one match are one case.
* ``scenario.route.case_count`` counts the route cases ``sweep.relations``
  keep, once per route case, whatever ``sweep.case_tags_filter`` keeps.
* Two ``values`` that one override text writes are refused.
* ``derived``, ``tags`` and ``case_tags_filter`` in a sweep that expands
  nothing are refused.
* A normal truncated to its upper tail draws as finely as its lower tail.
* A tag comparing a string with a number is refused.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import pytest

import autoware_carla_scenario.sweeper.expand as expand
from autoware_carla_scenario.gate.criteria import _case_coverage
from autoware_carla_scenario.gate.record import GateCase, GateRecord
from autoware_carla_scenario.sweeper.distributions import (
    NormalDistribution,
    parse_distribution,
)
from autoware_carla_scenario.sweeper.expand import (
    check_constraint_keys,
    expand_config,
    expand_sweep,
)

_V = "scenario.params.v"
_P = "scenario.params.p"
_GAP = "scenario.params.gap"
_COUNT = "scenario.route.case_count"
_DRAWN = "scenario.route.drawn_params"


def _values(*values: float) -> list[dict[str, Any]]:
    return [{"type": "values", "values": list(values)}]


def _value(case: Sequence[str], key: str) -> str | None:
    for override in case:
        if override.lstrip("+").startswith(f"{key}="):
            return override.split("=", 1)[1]
    return None


@pytest.fixture
def two_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    """A map on which the route search finds two matches."""

    def fake_route(
        route: Any,
        lanelet_map: Any,
        arguments: Any = (),
        *,
        exclude: Any = None,
        lanelet2_path: Any = None,
    ) -> list[list[str]]:
        matches = [
            ["ego.spawn_lanelet_id=1", "scenario.route.index=0"],
            ["ego.spawn_lanelet_id=2", "scenario.route.index=1"],
        ]
        return [[*m, f"{_COUNT}={len(matches)}"] for m in matches]

    monkeypatch.setattr(expand, "expand_route", fake_route)


def _record(case: Sequence[str]) -> GateRecord:
    """The gate record a run of *case* leaves, its parameters split as
    ``DeclarativeScenario.gate_record`` splits them."""
    overrides = dict(o.lstrip("+").split("=", 1) for o in case)
    drawn = set((overrides.get(_DRAWN) or "[]").strip("[]").split(",")) - {""}
    params = {
        key.rsplit(".", 1)[1]: value
        for key, value in sorted(overrides.items())
        if key.startswith("scenario.params.")
    }
    lanelet = int(overrides["ego.spawn_lanelet_id"])
    return GateRecord(
        "s",
        "t",
        "",
        {},
        GateCase(
            map="M",
            index=int(overrides["scenario.route.index"]),
            lanelet_ids=(lanelet,),
            case_count=int(overrides[_COUNT]),
            parameters=" ".join(
                f"{k}={v}" for k, v in params.items() if k not in drawn
            ),
            drawn_parameters=" ".join(
                f"{k}={v}" for k, v in params.items() if k in drawn
            ),
        ),
        True,
    )


# -- 1. a case is its grid cell ----------------------------------------------------


def test_the_samples_of_one_grid_cell_are_one_case(two_matches: None) -> None:
    sweep = {
        "constraints": {
            _V: _values(10, 20, 30, 40),
            _GAP: [{"type": "uniform", "low": 5, "high": 10}],
        },
        "samples": 2,
        "route": {"segments": []},
    }
    cases = expand_sweep(sweep, object())
    assert len(cases) == 16
    assert {_value(case, _COUNT) for case in cases} == {"8"}
    # Each case names the parameter drawn for it, for its run to record
    # beside its gate case; the grid's are not named.
    assert {_value(case, _DRAWN) for case in cases} == {"[gap]"}
    # A killed sweep: only the first 8 jobs ran (v=10 and v=20, two samples
    # of each on each match), so half the cells never ran.
    share, detail = _case_coverage([_record(case) for case in cases[:8]])
    assert share == pytest.approx(0.5)
    assert detail == "4 of 8 case(s) on 1 map(s)"
    assert _case_coverage([_record(case) for case in cases])[0] == pytest.approx(1.0)


def test_a_sweep_drawing_nothing_names_no_drawn_parameter(two_matches: None) -> None:
    sweep = {"constraints": {_V: _values(10, 20)}, "route": {"segments": []}}
    cases = expand_sweep(sweep, object())
    assert all(_value(case, _DRAWN) is None for case in cases)


def test_the_drawn_parameters_are_not_part_of_a_cases_key() -> None:
    one = GateCase("M", 0, (1,), 4, parameters="v=10", drawn_parameters="gap=5.5")
    other = GateCase("M", 0, (1,), 4, parameters="v=10", drawn_parameters="gap=7.1")
    assert one.key == other.key
    assert GateCase.from_dict(one.to_dict()) == one


def test_a_record_written_before_keys_by_every_parameter() -> None:
    raw = GateCase("M", 0, (1,), 4, parameters="gap=5.5 v=10").to_dict()
    del raw["drawn_parameters"]
    old = GateCase.from_dict(raw)
    assert old.drawn_parameters == ""
    assert old.key == ("M [gap=5.5 v=10]", (1,), ())


def _run(params: str, drawn: str, passed: bool, count: int = 2) -> GateRecord:
    return GateRecord(
        "s",
        "t",
        "d",
        {},
        GateCase("M", 0, (1,), count, parameters=params, drawn_parameters=drawn),
        passed,
    )


def test_an_old_baseline_pairs_with_a_new_candidate() -> None:
    from autoware_carla_scenario.gate.evaluate import compare

    # The baseline was recorded before drawn parameters were told apart.
    baseline = [_run("gap=5.5 v=10", "", True), _run("gap=7.1 v=20", "", True)]
    candidate = [_run("v=10", "gap=5.5", False), _run("v=20", "gap=7.1", True)]
    comparison = compare(baseline, candidate)
    assert [c.map for c in comparison.newly_failing] == ["M [v=10]"]
    assert not any("did not run" in w for w in comparison.warnings)


def test_an_old_baseline_s_case_coverage_pairs_with_a_new_candidate() -> None:
    from autoware_carla_scenario.authoring.models import GateSpec
    from autoware_carla_scenario.gate.evaluate import compare

    # The same cells on both sides, three samples each: the baseline,
    # recorded before drawn parameters were told apart, covers what the
    # candidate does -- no regression (#2890).
    gate = GateSpec(min_case_coverage=0.5)
    baseline = [
        _run(f"gap={g} v={v}", "", True, count=4) for v in (10, 20) for g in (1, 2, 3)
    ]
    candidate = [
        _run(f"v={v}", f"gap={g}", True, count=4) for v in (10, 20) for g in (1, 2, 3)
    ]
    comparison = compare(baseline, candidate, gate)
    (coverage,) = [c for c in comparison.criteria if c.name == "min_case_coverage"]
    assert coverage.baseline is not None and coverage.candidate is not None
    assert (
        coverage.baseline.detail
        == coverage.candidate.detail
        == ("2 of 4 case(s) on 1 map(s)")
    )
    assert coverage.change == "same" and not comparison.regressed
    assert comparison.passed


def test_a_baseline_drawing_what_the_candidate_enumerates_leaves_its_cases() -> None:
    from autoware_carla_scenario.authoring.models import GateSpec
    from autoware_carla_scenario.gate.evaluate import compare, judge

    # gap was drawn, then made a grid axis: the candidate's six cells are
    # six cases, as when it is judged alone -- the baseline does not decide
    # its verdict (#2890).
    gate = GateSpec(min_case_coverage=0.8)
    baseline = [
        _run(f"v={v}", f"gap={g}", True, count=2) for v in (10, 20) for g in (1, 2)
    ]
    candidate = [
        _run(f"gap={g} v={v}", "", True, count=6) for v in (10, 20) for g in (1, 2, 3)
    ]
    alone = judge(candidate, gate)
    comparison = compare(baseline, candidate, gate)
    assert comparison.passed == alone.passed is True
    (coverage,) = [c for c in comparison.criteria if c.name == "min_case_coverage"]
    assert coverage.candidate is not None
    assert coverage.candidate.detail == "6 of 6 case(s) on 1 map(s)"


def test_old_and_new_records_mixed_count_a_cell_once() -> None:
    records = [
        _run("gap=5.5 v=10", "", True),
        _run("v=10", "gap=6.0", True),
    ]
    assert _case_coverage(records) == (0.5, "1 of 2 case(s) on 1 map(s)")
    # Old records alone key by every parameter, as they did.
    old = [_run("gap=5.5 v=10", "", True), _run("gap=6.0 v=10", "", True)]
    assert _case_coverage(old)[1] == "2 of 2 case(s) on 1 map(s)"


# -- 2. case_count after the relations ---------------------------------------------


def test_case_count_counts_the_route_cases_the_relations_keep(
    two_matches: None,
) -> None:
    pytest.importorskip("z3")
    sweep = {
        "constraints": {_V: _values(10, 20, 30), _P: _values(-50, 0, 50)},
        "relations": [f"{_V} >= 20 or {_P} == 0"],
        "route": {"segments": []},
    }
    cases = expand_sweep(sweep, object())
    # 9 combinations, 2 of them N/A, on 2 matches.
    assert len(cases) == 14
    assert {_value(case, _COUNT) for case in cases} == {"14"}
    # Its overrides keep their order: the count where the match wrote it.
    assert cases[0] == [
        f"{_V}=10",
        f"{_P}=0",
        "ego.spawn_lanelet_id=1",
        "scenario.route.index=0",
        f"{_COUNT}=14",
    ]


def test_case_count_is_per_route_case_not_per_sample(two_matches: None) -> None:
    pytest.importorskip("z3")
    sweep = {
        "constraints": {
            _V: _values(10, 20, 30),
            _GAP: [{"type": "uniform", "low": 0, "high": 10}],
        },
        "relations": [f"{_V} >= 20 or {_GAP} <= 5"],
        "samples": 3,
        "route": {"segments": []},
    }
    cases = expand_sweep(sweep, object())
    assert len(cases) == 18
    assert {_value(case, _COUNT) for case in cases} == {"6"}


def test_the_tag_filter_does_not_shrink_case_count(two_matches: None) -> None:
    sweep = {
        "constraints": {_V: _values(10, 20, 30)},
        "tags": {"fast": f"{_V} >= 30"},
        "case_tags_filter": ["fast"],
        "route": {"segments": []},
    }
    cases = expand_sweep(sweep, object())
    assert len(cases) == 2
    # The logical scenario still has 6 cases on the map; the filtered run
    # covers 2 of them.
    assert {_value(case, _COUNT) for case in cases} == {"6"}


# -- 3. values one override writes alike ----------------------------------------------


def test_values_that_round_alike_are_refused() -> None:
    with pytest.raises(
        ValueError, match=r"values\[1\] \(0.1000000001\) and .*values\[0\]"
    ):
        parse_distribution("k", _values(0.1, 0.1000000001))
    with pytest.raises(ValueError, match="rounded to 9 decimals"):
        parse_distribution("k", _values(0, 1e-10))
    with pytest.raises(ValueError, match="repeats the value"):
        parse_distribution("k", _values(0.0, -0.0))
    assert parse_distribution("k", _values(0.1, 0.100000001)).values == [
        0.1,
        0.100000001,
    ]


@pytest.mark.parametrize("value", [2e-10, 0.1234567891, -1.0000000004])
def test_a_value_its_override_would_write_rounded_is_refused(value: float) -> None:
    # Written rounded to 1e-9, 2e-10 ran as 0, a value the list does not
    # hold (#3658).
    with pytest.raises(
        ValueError,
        match=rf"sweep\.constraints\.k\.values\[0\] \({value!r}\) .*9 decimals",
    ):
        parse_distribution("k", _values(value, 1))
    with pytest.raises(ValueError, match=r"sweep\.constraints\.a\.x\.values\[0\]"):
        expand_sweep({"constraints": {"a.x": _values(value, 1)}}, None, scenario="S")


def test_values_of_nine_decimals_or_fewer_are_written_as_listed() -> None:
    listed = [0.1, 0.123456789, -2.5, 1e-9, 3, 1e20]
    cases = expand_sweep({"constraints": {"a.x": _values(*listed)}}, None, scenario="S")
    written = [c[0].split("=", 1)[1] for c in cases]
    assert written == ["0.1", "0.123456789", "-2.5", "1e-09", "3", str(10**20)]
    assert [float(w) for w in written] == [float(v) for v in listed]


# -- 4. grid sections with nothing to expand ------------------------------------------


@pytest.mark.parametrize(
    ("sweep", "named"),
    [
        ({"derived": {"scenario.params.x": "2 * 3"}}, "sweep.derived"),
        ({"tags": {"t": "1 < 2"}}, "sweep.tags"),
        ({"tags": {"t": "1 > 2"}, "case_tags_filter": ["t"]}, "case_tags_filter"),
    ],
)
def test_grid_sections_with_nothing_to_expand_are_refused(
    sweep: dict[str, Any], named: str
) -> None:
    from omegaconf import OmegaConf

    with pytest.raises(ValueError, match=f"{named}.*no constraints, route"):
        check_constraint_keys(sweep)
    with pytest.raises(ValueError, match=named):
        expand_sweep(sweep, None)
    cfg = OmegaConf.create(
        {"sweep": sweep, "scenario": {"name": "s", "params": {"x": None}}}
    )
    with pytest.raises(ValueError, match=named):
        expand_config(cfg)


def test_defaults_alone_are_let_be() -> None:
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {"sweep": {"defaults": {"scenario.params.x": 1}}, "scenario": {"name": "s"}}
    )
    assert expand_config(cfg, ["a=1"]) == [["a=1"]]


# -- minor -----------------------------------------------------------------------------


@pytest.mark.parametrize(("low", "high"), [(8.0, 9.0), (7.0, 7.5)])
def test_an_upper_tail_draws_as_finely_as_the_lower_one(
    low: float, high: float
) -> None:
    normal = NormalDistribution(0.0, 1.0)
    rng = random.Random(1)
    up = [normal.truncated(low, high).draw(rng) for _ in range(500)]
    down = [normal.truncated(-high, -low).draw(rng) for _ in range(500)]
    assert len(set(up)) == len(set(down)) == 500
    assert all(low <= x <= high for x in up)
    # The same shape mirrored: as many draws near the mean's side.
    near = sum(x < low + 0.1 for x in up)
    assert abs(near - sum(x > -low - 0.1 for x in down)) < 75
    assert normal.truncated(low, high).mass() == pytest.approx(
        normal.truncated(-high, -low).mass()
    )


def test_a_draw_spanning_the_mean_is_unchanged() -> None:
    normal = NormalDistribution(10.0, 2.0, low=5.0, high=20.0)
    rng = random.Random(3)
    assert [round(normal.draw(rng), 9) for _ in range(3)] == [
        round(v, 9) for v in _quantile_draws(normal, random.Random(3), 3)
    ]


def _quantile_draws(
    normal: NormalDistribution, rng: random.Random, n: int
) -> list[float]:
    from statistics import NormalDist

    std = NormalDist()
    lo = std.cdf((normal.low - normal.mean) / normal.std)
    hi = std.cdf((normal.high - normal.mean) / normal.std)
    return [
        normal.mean + normal.std * std.inv_cdf(rng.uniform(lo, hi)) for _ in range(n)
    ]


def test_a_tag_comparing_a_string_with_a_number_is_refused() -> None:
    sweep = {
        "constraints": {_V: _values(10, 20)},
        "defaults": {"scenario.params.mode": "fast"},
        "tags": {"t": "scenario.params.mode == 1"},
    }
    with pytest.raises(ValueError, match=r"sweep.tags.t"):
        expand_sweep(sweep, None)
