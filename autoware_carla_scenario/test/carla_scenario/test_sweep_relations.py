"""``sweep.relations``: relations between drawn parameters, solved with Z3.

Beside the distributions in ``sweep.constraints``, a sweep may list relations
between the parameters they draw ("the ego is faster than the lead"); each
case's values are drawn conditioned on them
(:mod:`autoware_carla_scenario.sweeper.relations`).
"""

from __future__ import annotations

import random
import statistics
from typing import Any

import pytest
from omegaconf import OmegaConf

from autoware_carla_scenario.sweeper.distributions import UniformDistribution
from autoware_carla_scenario.sweeper.expand import check_constraint_keys, expand_sweep
from autoware_carla_scenario.sweeper.relations import (
    RelationSolver,
    RelationsUnsatisfiable,
    parse_relation,
    parse_relations,
)

_EGO = "ego.initial_speed_kmh"
_LEAD = "scenario.lead_speed_kmh"
_GAP = "scenario.gap_m"
_OTHER = "scenario.other"


def _uniform(low: float, high: float) -> list[dict[str, Any]]:
    return [{"type": "uniform", "low": low, "high": high}]


def _sweep(relations: list[str], samples: int = 50, **extra: Any) -> dict[str, Any]:
    return {
        "constraints": {
            _EGO: _uniform(20.0, 60.0),
            _LEAD: _uniform(10.0, 50.0),
            _GAP: [{"type": "normal", "mean": 30.0, "std": 10.0, "low": 5.0}],
            _OTHER: _uniform(0.0, 1.0),
            **extra,
        },
        "relations": relations,
        "samples": samples,
    }


def _values(case: list[str]) -> dict[str, float]:
    return {o.split("=", 1)[0]: float(o.split("=", 1)[1]) for o in case}


# -- Parsing ---------------------------------------------------------------------


def test_a_relation_names_its_dotted_keys() -> None:
    relation = parse_relation(
        "ego.initial_speed_kmh > max(scenario.lead_speed_kmh, 5) + abs(-1)", "r"
    )
    assert relation.keys == {_EGO, _LEAD}
    assert relation.holds({_EGO: 30.0, _LEAD: 20.0})
    assert not relation.holds({_EGO: 21.0, _LEAD: 20.0})


def test_chained_comparisons_and_boolean_operators() -> None:
    relation = parse_relation("0 < a.x < b.y and not (a.x == 1 or b.y >= 9)", "r")
    assert relation.holds({"a.x": 2.0, "b.y": 3.0})
    assert not relation.holds({"a.x": 1.0, "b.y": 3.0})
    assert not relation.holds({"a.x": 2.0, "b.y": 9.0})
    assert not relation.holds({"a.x": 4.0, "b.y": 3.0})


def test_a_division_by_zero_fails_the_relation() -> None:
    assert not parse_relation("1 / a.x > 0", "r").holds({"a.x": 0.0})


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("a.x +", "does not parse"),
        ("a.x + 1", "is a number, where a condition"),
        ("a.x > (b.y < 1)", "takes a number, but (b.y < 1) is a bool"),
        ("a.x > 'fast'", "takes a number, but 'fast' is a string"),
        ("a.x and 3", "takes a bool, but 3 is a number"),
        ("a.x in b.y", "'in' takes a list of literals"),
        ("a.x in [1, 'a']", "mixes numbers and strings"),
        ("a.x in [b.y]", "is not a literal"),
        ("a.x is 3", "no comparison"),
        ("a.x == None", "None is not a number, string or bool"),
        ("a.x > sqrt(b.y)", "not a function"),
        ("a.x > abs(b.y, 1)", "abs() takes 1 argument"),
        ("a.x > b.y ** 2", "is not something a relation takes"),
        ("__import__('os').system('true') > 0", "is not something a relation takes"),
        ("", "must be a relation"),
        (3, "must be a relation"),
    ],
)
def test_malformed_relations_are_refused_naming_the_item(
    text: Any, message: str
) -> None:
    with pytest.raises(ValueError, match="sweep.relations\\[0\\]") as exc:
        parse_relations([text])
    assert message in str(exc.value)


def test_relations_must_be_a_list() -> None:
    with pytest.raises(ValueError, match="must be a list"):
        parse_relations("a.x > 1")
    assert parse_relations(None) == []
    assert len(parse_relations(OmegaConf.create(["a.x > 1"]))) == 1


# -- Checking the sweep before the map ----------------------------------------------


def test_unsatisfiable_relations_are_refused_naming_the_conflict() -> None:
    sweep = _sweep([f"{_EGO} < {_LEAD} - 45", f"{_OTHER} > 0.5"])
    with pytest.raises(RelationsUnsatisfiable) as exc:
        check_constraint_keys(sweep)
    assert "sweep.relations[0]" in str(exc.value)
    # The other relation is not part of the conflict.
    assert "sweep.relations[1]" not in str(exc.value)


def test_relations_need_something_to_expand() -> None:
    with pytest.raises(ValueError, match="no constraints, route or odd_sample"):
        check_constraint_keys({"relations": ["a.x > 1"]})


def test_a_drawn_parameter_compared_with_a_string_is_refused() -> None:
    with pytest.raises(ValueError, match="compares values of one type"):
        check_constraint_keys(_sweep([f"{_EGO} == 'fast'"]))
    with pytest.raises(ValueError, match="'in' over that list takes a string"):
        check_constraint_keys(_sweep([f"{_EGO} in ['a', 'b']"]))


# -- Drawing -------------------------------------------------------------------------


def test_every_draw_meets_the_relations() -> None:
    relations = [
        f"{_EGO} > {_LEAD} + 5",
        f"{_GAP} >= ({_EGO} - {_LEAD}) / 3.6 * 2",
    ]
    cases = expand_sweep(_sweep(relations, samples=200), None, scenario="s")
    assert len(cases) == 200
    for case in cases:
        v = _values(case)
        assert v[_EGO] > v[_LEAD] + 5
        assert v[_GAP] >= (v[_EGO] - v[_LEAD]) / 3.6 * 2 - 1e-6
        assert 20.0 <= v[_EGO] <= 60.0 and 10.0 <= v[_LEAD] <= 50.0
        assert v[_GAP] >= 5.0


def test_draws_are_the_distributions_conditioned_on_the_relations() -> None:
    # x, y uniform on [0, 1] conditioned on x > y: E[x] = 2/3, E[y] = 1/3.
    solver = RelationSolver(
        parse_relations(["a.x > a.y"]),
        {"a.x": UniformDistribution(0.0, 1.0), "a.y": UniformDistribution(0.0, 1.0)},
    )
    rng = random.Random(1)
    draws = [solver.draw({}, rng) for _ in range(4000)]
    assert statistics.fmean(d["a.x"] for d in draws) == pytest.approx(2 / 3, abs=0.02)
    assert statistics.fmean(d["a.y"] for d in draws) == pytest.approx(1 / 3, abs=0.02)


def test_ranges_are_narrowed_to_what_the_relations_leave() -> None:
    solver = RelationSolver(
        parse_relations(["a.x >= a.y + 8"]),
        {"a.x": UniformDistribution(0.0, 10.0), "a.y": UniformDistribution(0.0, 10.0)},
    )
    assert solver._case({}).ranges == {"a.x": (8.0, 10.0), "a.y": (0.0, 2.0)}


def test_a_range_no_relation_bounds_keeps_the_distribution_s() -> None:
    # Z3's box mode (several objectives in one Optimize) answered this with
    # a.x in [0, 0] on z3 4.15; each bound is optimised on its own instead.
    solver = RelationSolver(
        parse_relations(["scenario.weather != 'rain' or a.x < 20", "a.y <= a.x"]),
        {"a.x": UniformDistribution(0.0, 100.0), "a.y": UniformDistribution(0.0, 50.0)},
    )
    assert solver._case({"scenario.weather": "clear"}).ranges == {
        "a.x": (0.0, 100.0),
        "a.y": (0.0, 50.0),
    }
    assert solver._case({"scenario.weather": "rain"}).ranges == {
        "a.x": (0.0, 20.0),
        "a.y": (0.0, 20.0),
    }


def test_a_parameter_in_no_relation_draws_as_without_relations() -> None:
    with_relations = expand_sweep(_sweep([f"{_EGO} > {_LEAD}"]), None, scenario="s")
    without = expand_sweep(_sweep([]), None, scenario="s")
    for a, b in zip(with_relations, without):
        assert _values(a)[_OTHER] == _values(b)[_OTHER]
        assert _values(a)[_GAP] == _values(b)[_GAP]


def test_draws_are_reproducible() -> None:
    sweep = _sweep([f"{_EGO} > {_LEAD} + 5"])
    assert expand_sweep(sweep, None, scenario="s") == expand_sweep(
        sweep, None, scenario="s"
    )
    assert expand_sweep(sweep, None, scenario="s") != expand_sweep(
        sweep, None, scenario="s", seed=99
    )


def test_an_equality_is_met_by_drawing_one_after_another() -> None:
    sweep = {
        "constraints": {"a.x": _uniform(0.0, 10.0), "a.y": _uniform(0.0, 10.0)},
        "relations": ["a.x == 2 * a.y", "a.y >= 1"],
        "samples": 5,
    }
    cases = expand_sweep(sweep, None, scenario="s")
    assert len(cases) == 5
    for case in cases:
        v = _values(case)
        assert v["a.x"] == pytest.approx(2 * v["a.y"], abs=1e-8)
        assert 1.0 <= v["a.y"] <= 5.0
    # Not all the same point.
    assert len({_values(c)["a.y"] for c in cases}) > 1


@pytest.mark.parametrize(
    "relations",
    [
        # An equality: the rejection loop never passes.
        ["a.x == a.y"],
        # A narrow region: it passes for most rngs and fails for a few (#2868).
        ["a.x - a.y < 0.002", "a.y - a.x < 0.002"],
    ],
)
def test_a_case_s_draw_does_not_depend_on_the_draws_before_it(
    relations: list[str],
) -> None:
    # A draw that fails the rejection loop marks the case's constants; the
    # same rng gives the same values whether or not such a draw came first,
    # so a case keeps its values whichever cases come before it (#2868).
    def solver() -> RelationSolver:
        return RelationSolver(
            parse_relations(relations),
            {
                "a.x": UniformDistribution(0.0, 1.0),
                "a.y": UniformDistribution(0.0, 1.0),
            },
        )

    seeds = range(2000, 2040)
    alone = [solver().draw({}, random.Random(seed)) for seed in seeds]
    shared = solver()
    for seed in range(100):
        shared.draw({}, random.Random(seed))
        if shared._case({}).sequential:
            break
    assert shared._case({}).sequential
    assert [shared.draw({}, random.Random(seed)) for seed in seeds] == alone


@pytest.mark.parametrize(
    "distributions, relations, key, value",
    [
        # A third is no float: the model value of b, rounded, would pin the
        # solver to no solution before c is drawn (#2691).
        (
            {"a": (0.0, 10.0), "b": (0.0, 10.0), "c": (0.0, 10.0)},
            ["3 * b == a", "c >= 0"],
            "a",
            lambda v: 3 * v["b"],
        ),
        (
            {_EGO: (20.0, 60.0), _GAP: (0.0, 100.0), _OTHER: (0.0, 1.0)},
            [f"{_GAP} == {_EGO} / 3.6 * 2", f"{_OTHER} <= 1"],
            _GAP,
            lambda v: v[_EGO] / 3.6 * 2,
        ),
    ],
)
def test_an_equality_whose_solution_is_no_float_draws_every_key(
    distributions: dict[str, tuple[float, float]],
    relations: list[str],
    key: str,
    value: Any,
) -> None:
    solver = RelationSolver(
        parse_relations(relations),
        {
            k: UniformDistribution(low=lo, high=hi)
            for k, (lo, hi) in distributions.items()
        },
    )
    for seed in range(8):
        drawn = solver.draw({}, random.Random(seed))
        assert sorted(drawn) == sorted(distributions)
        assert drawn[key] == pytest.approx(value(drawn), abs=1e-9)
        for k, (lo, hi) in distributions.items():
            assert lo <= drawn[k] <= hi


@pytest.mark.parametrize(
    "relation", ["scenario.params.x in [5, 25]", "x == 5 or x == 25"]
)
def test_a_key_left_a_few_values_draws_among_them(relation: str) -> None:
    # Every candidate draw fails, so each value comes from the solver; the
    # case's rng picks among the values the relation allows rather than every
    # case taking Z3's first model (#3409).
    key = relation.split(" ", 1)[0]
    sweep = {
        "constraints": {key: _uniform(0.0, 40.0)},
        "relations": [relation],
        "samples": 20,
    }
    cases = expand_sweep(sweep, None, scenario="s")
    assert len(cases) == 20
    values = [_values(c)[key] for c in cases]
    assert set(values) == {5.0, 25.0}
    # Deterministic per case.
    assert expand_sweep(sweep, None, scenario="s") == cases
    solver = RelationSolver(
        parse_relations([relation]), {key: UniformDistribution(0.0, 40.0)}
    )
    seeds = range(16)
    alone = [solver.draw({}, random.Random(seed)) for seed in seeds]
    assert {d[key] for d in alone} == {5.0, 25.0}
    assert [solver.draw({}, random.Random(s)) for s in reversed(seeds)] == alone[::-1]


@pytest.mark.parametrize(
    "seed, expected, after",
    [
        (
            0,
            (33.77687406100193, 11.258958020333976, 30.318176117612097),
            0.420571580830845,
        ),
        (
            1,
            (5.374569764496049, 1.7915232548320164, 33.89734947748931),
            0.763774618976614,
        ),
        (
            2,
            (38.24137087556998, 12.747123625189992, 37.91309948237397),
            0.05655136772680869,
        ),
    ],
)
def test_a_key_left_one_value_keeps_the_draws_after_it(
    seed: int, expected: tuple[float, float, float], after: float
) -> None:
    # b has one value once a is drawn: picking it draws nothing from the rng,
    # so c (and the rng after the draw) is what it was before #3409.
    solver = RelationSolver(
        parse_relations(["a == 3 * b", "c <= 40"]),
        {k: UniformDistribution(0.0, 40.0) for k in "abc"},
    )
    rng = random.Random(seed)
    drawn = solver.draw({}, rng)
    assert (drawn["a"], drawn["b"], drawn["c"]) == pytest.approx(expected, abs=1e-9)
    assert rng.random() == after


def test_a_solver_failure_while_drawing_is_a_value_error_naming_the_relations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import z3

    # Seed 0 takes Z3's model value of b (no float drawn is a third of a).
    solver = RelationSolver(
        parse_relations(["3 * b == a", "c >= 0"]),
        {k: UniformDistribution(low=0.0, high=10.0) for k in "abc"},
    )

    def fail(self: Any, *args: Any) -> Any:
        raise z3.Z3Exception("model is not available")

    monkeypatch.setattr(z3.Solver, "model", fail)
    with pytest.raises(ValueError, match=r"sweep\.relations\[0\] \(3 \* b == a\)"):
        solver.draw({}, random.Random(0))


def test_a_relation_may_name_a_number_the_case_sets() -> None:
    sweep = {
        "constraints": {"a.x": _uniform(0.0, 10.0)},
        "relations": ["a.x > ego.spawn_s"],
        "samples": 20,
    }
    for case in expand_sweep(sweep, None, ["ego.spawn_s=7.5"], scenario="s"):
        assert _values(case)["a.x"] > 7.5


def test_a_case_the_relations_cannot_hold_for_is_dropped() -> None:
    solver = RelationSolver(
        parse_relations(["a.x > ego.spawn_s"]), {"a.x": UniformDistribution(0.0, 10.0)}
    )
    solver.check({"ego.spawn_s": 5.0})
    with pytest.raises(RelationsUnsatisfiable, match="ego.spawn_s=12"):
        solver.check({"ego.spawn_s": 12.0})
    sweep = {
        "constraints": {"a.x": _uniform(0.0, 10.0)},
        "relations": ["a.x > ego.spawn_s"],
    }
    with pytest.raises(ValueError, match="hold for none"):
        expand_sweep(sweep, None, ["ego.spawn_s=12"], scenario="s")


_SPEED = "scenario.speed"


def _speeds(relation: str, speeds: list[int], **extra: Any) -> list[dict[str, float]]:
    sweep = {
        "constraints": {_SPEED: [{"type": "values", "values": speeds}], **extra},
        "relations": [relation],
    }
    return [_values(case) for case in expand_sweep(sweep, None, scenario="s")]


def test_a_case_whose_relation_divides_by_zero_is_dropped() -> None:
    # holds() fails on a division by zero; Z3's x / 0 is any value, so the
    # formula rules the divisor out (#44).
    assert _speeds("100 / scenario.speed > 2", [0, 10]) == [{_SPEED: 10.0}]
    solver = RelationSolver(parse_relations(["100 / scenario.speed > 2"]), {})
    with pytest.raises(RelationsUnsatisfiable, match="scenario.speed=0"):
        solver.check({_SPEED: 0.0})


def test_a_relation_dividing_by_zero_drops_the_case_of_a_drawn_key() -> None:
    cases = _speeds(
        f"{_GAP} / scenario.speed > 2", [0, 10], **{_GAP: _uniform(1.0, 50.0)}
    )
    assert [case[_SPEED] for case in cases] == [10.0]
    assert cases[0][_GAP] / 10.0 > 2
    solver = RelationSolver(
        parse_relations(["a.x / (a.x - a.x) > 0"]),
        {"a.x": UniformDistribution(0.0, 10.0)},
    )
    with pytest.raises(RelationsUnsatisfiable):
        solver.check()


def test_or_short_circuits_a_division_by_zero_as_python_does() -> None:
    relation = "scenario.speed == 0 or 100 / scenario.speed > 2"
    assert parse_relation(relation, "r").holds({_SPEED: 0.0})
    assert _speeds(relation, [0, 10, 100]) == [{_SPEED: 0.0}, {_SPEED: 10.0}]
    # The other order evaluates the division first: it fails at 0.
    relation = "100 / scenario.speed > 2 or scenario.speed == 0"
    assert not parse_relation(relation, "r").holds({_SPEED: 0.0})
    assert _speeds(relation, [0, 10, 100]) == [{_SPEED: 10.0}]
    relation = "scenario.speed != 0 and 100 / scenario.speed > 2"
    assert _speeds(relation, [0, 10, 100]) == [{_SPEED: 10.0}]


def test_not_of_a_division_by_zero_still_fails() -> None:
    relation = "not (100 / scenario.speed > 2)"
    assert not parse_relation(relation, "r").holds({_SPEED: 0.0})
    assert _speeds(relation, [0, 10, 100]) == [{_SPEED: 100.0}]
    relation = "not (scenario.speed != 0 and 100 / scenario.speed > 2)"
    assert parse_relation(relation, "r").holds({_SPEED: 0.0})
    assert _speeds(relation, [0, 10, 100]) == [{_SPEED: 0.0}, {_SPEED: 100.0}]


def test_a_constant_the_case_does_not_set_is_refused() -> None:
    sweep = {
        "constraints": {"a.x": _uniform(0.0, 10.0)},
        "relations": ["a.x > ego.spawn_s"],
    }
    with pytest.raises(ValueError, match="neither drawn"):
        expand_sweep(sweep, None, scenario="s")


# -- Values of the case: typed constants, and relations as a filter -------------


def test_relations_compare_strings_bools_and_ids() -> None:
    relation = parse_relation(
        "scenario.weather in ['rain', 'fog'] and not scenario.night "
        "and scenario.npc_lanelet_id != ego.spawn_lanelet_id",
        "r",
    )
    base = {
        "scenario.weather": "rain",
        "scenario.night": False,
        "scenario.npc_lanelet_id": 12.0,
        "ego.spawn_lanelet_id": 34.0,
    }
    assert relation.holds(base)
    assert not relation.holds({**base, "scenario.weather": "clear"})
    assert not relation.holds({**base, "scenario.night": True})
    assert not relation.holds({**base, "scenario.npc_lanelet_id": 34.0})


def test_a_value_of_the_case_conditions_the_draws() -> None:
    sweep = {
        "constraints": {"a.x": _uniform(0.0, 100.0)},
        "relations": ["scenario.weather != 'rain' or a.x < 20"],
        "samples": 30,
    }
    rainy = expand_sweep(sweep, None, ["scenario.weather=rain"], scenario="s")
    assert all(float(_values_typed(c)["a.x"]) < 20 for c in rainy)
    clear = expand_sweep(sweep, None, ["scenario.weather=clear"], scenario="s")
    assert any(float(_values_typed(c)["a.x"]) >= 20 for c in clear)


def test_a_case_value_of_the_wrong_type_is_refused() -> None:
    sweep = {
        "constraints": {"a.x": _uniform(0.0, 10.0)},
        "relations": ["a.x < scenario.weather"],
    }
    with pytest.raises(ValueError, match="sets scenario.weather to a string"):
        expand_sweep(sweep, None, ["scenario.weather=rain"], scenario="s")


def test_the_config_s_own_values_are_the_default() -> None:
    from autoware_carla_scenario.sweeper.expand import config_lookup
    from autoware_carla_scenario.sweeper.relations import constant_value

    cfg = OmegaConf.create(
        {
            "scenario": {"lead_speed_kmh": 30, "weather": "rain", "night": True},
            "ego": {"limit": "${scenario.lead_speed_kmh}", "missing": "???"},
        }
    )
    lookup = config_lookup(cfg)
    assert [
        constant_value(lookup(key))
        for key in (
            "scenario.lead_speed_kmh",
            "ego.limit",
            "scenario.night",
            "scenario.weather",
            "ego.missing",
            "ego.unknown",
            "scenario",
        )
    ] == [30.0, 30.0, True, "rain", None, None, None]
    sweep: dict[str, Any] = {
        "constraints": {_EGO: _uniform(0.0, 100.0)},
        "relations": [
            f"{_EGO} > scenario.lead_speed_kmh",
            f"{_EGO} >= ego.limit",
            "scenario.night and scenario.weather == 'rain'",
        ],
        "samples": 20,
    }
    for case in expand_sweep(sweep, None, scenario="s", config_value=lookup):
        assert float(_values_typed(case)[_EGO]) > 30.0
    # An override of the run wins over the config's value.
    for case in expand_sweep(
        sweep, None, ["scenario.lead_speed_kmh=80"], scenario="s", config_value=lookup
    ):
        assert float(_values_typed(case)[_EGO]) > 80.0
    # A key the config does not hold is refused, naming the relation.
    sweep["relations"] = [f"{_EGO} > ego.missing"]
    with pytest.raises(ValueError, match="names ego.missing"):
        expand_sweep(sweep, None, scenario="s", config_value=lookup)


def test_override_values_are_read_as_hydra_reads_them() -> None:
    sweep = {
        "constraints": {"a.x": _uniform(0.0, 10.0)},
        "relations": ["scenario.mode == 'none' or a.x < 1"],
        "samples": 5,
    }
    # Hydra reads `none` as the string "none", not as null.
    cases = expand_sweep(sweep, None, ["scenario.mode=none"], scenario="s")
    assert len(cases) == 5


def test_relations_over_values_alone_filter_the_lanelet_cases(
    nishishinjuku: Any,
) -> None:
    ids = sorted(lanelet.id for lanelet in nishishinjuku.laneletLayer)[:3]
    sweep = {
        "constraints": {
            "ego.spawn_lanelet_id": [{"type": "in_set", "values": ids}],
        },
        "relations": [f"ego.spawn_lanelet_id != {ids[1]}"],
    }
    cases = expand_sweep(sweep, nishishinjuku, scenario="s")
    picked = sorted(int(_values_typed(c)["ego.spawn_lanelet_id"]) for c in cases)
    assert picked == [ids[0], ids[2]]
    sweep["relations"] = ["ego.spawn_lanelet_id < 0"]
    with pytest.raises(ValueError, match="hold for none"):
        expand_sweep(sweep, nishishinjuku, scenario="s")


@pytest.fixture(scope="module")
def nishishinjuku() -> Any:
    from pathlib import Path

    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    data = Path(__file__).resolve().parents[3] / "data"
    return load_lanelet2_map(
        data / "nishishinjuku.osm", data / "nishishinjuku_carla.xodr"
    )


def _values_typed(case: list[str]) -> dict[str, str]:
    return {o.split("=", 1)[0]: o.split("=", 1)[1] for o in case}


@pytest.mark.parametrize(
    ("relation", "kept"),
    [
        ("scenario.params.v / 3.6 >= 10", ["36", "50"]),
        ("scenario.params.v * 0.1 <= 2", ["20"]),
        ("scenario.params.v / 3.6 == 10", ["36"]),
    ],
)
def test_a_relation_of_case_values_is_decided_as_python_decides_it(
    relation: str, kept: list[str]
) -> None:
    # Z3's exact arithmetic on the floats' binary values made 36 / 3.6 a
    # hair under 10: the case was dropped while its tag held (#3243).
    key = "scenario.params.v"
    sweep = {
        "constraints": {key: [{"type": "values", "values": [20, 36, 50]}]},
        "relations": [relation],
        "tags": {"kept": relation},
    }
    cases = expand_sweep(sweep, None, scenario="s")
    assert [_values_typed(c)[key] for c in cases] == kept
    assert all(_values_typed(c)["scenario.case_tags"] == "[kept]" for c in cases)


def test_a_relation_mixing_case_values_and_draws_decides_the_values_as_python() -> None:
    # The part of the case's values alone was still decided in Z3's exact
    # arithmetic when the relation named a drawn key too: 36 / 3.6 a hair
    # under 10 dropped the 36 km/h case (#4055).
    speed, gap = "scenario.params.vut_speed_kmh", "scenario.params.gap_m"
    relation = f"{speed} / 3.6 >= 10 and {gap} < 3"
    sweep = {
        "constraints": {
            speed: [{"type": "values", "values": [20, 36, 50]}],
            gap: _uniform(0.0, 4.0),
        },
        "relations": [relation],
        "tags": {"kept": relation},
        "samples": 5,
    }
    cases = [_values_typed(c) for c in expand_sweep(sweep, None, scenario="s")]
    assert [c[speed] for c in cases] == ["36"] * 5 + ["50"] * 5
    assert all(c["scenario.case_tags"] == "[kept]" for c in cases)
    assert all(float(c[gap]) < 3 for c in cases)


def test_a_case_value_python_meets_frees_the_draws_of_an_or() -> None:
    # `v / 3.6 >= 10` holds at v = 36 in Python, so `or d > 5` leaves d any
    # value; Z3's exact arithmetic refused the sweep for d in [0, 4] and
    # drew every d above 5 for d in [0, 10] (#4055).
    relation = "scenario.v / 3.6 >= 10 or scenario.d > 5"
    sweep = {
        "constraints": {"scenario.d": _uniform(0.0, 4.0)},
        "relations": [relation],
        "samples": 5,
    }
    cases = expand_sweep(sweep, None, ["scenario.v=36"], scenario="s")
    assert len(cases) == 5
    sweep["constraints"] = {"scenario.d": _uniform(0.0, 10.0)}
    sweep["samples"] = 40
    cases = expand_sweep(sweep, None, ["scenario.v=36"], scenario="s")
    drawn = [float(_values_typed(c)["scenario.d"]) for c in cases]
    assert sum(d <= 5 for d in drawn) >= 10


def test_a_case_value_python_divides_by_zero_fails_a_mixed_relation() -> None:
    # 36 / 3.6 - 10 is 0 in Python, so the relation fails at v = 36 for
    # every d in [0, 4]; Z3 had a divisor a hair from 0 and kept the case,
    # drawing a d that fails it (#4055).
    sweep = {
        "constraints": {
            "v": [{"type": "values", "values": [20, 36]}],
            "d": _uniform(0.0, 4.0),
        },
        "relations": ["d > 5 or 1 / (v / 3.6 - 10) < 0"],
        "samples": 2,
    }
    cases = [_values_typed(c) for c in expand_sweep(sweep, None, scenario="s")]
    assert [c["v"] for c in cases] == ["20", "20"]


@pytest.mark.parametrize(
    ("sweep", "expected"),
    [
        (
            {
                "constraints": {
                    "c": [{"type": "values", "values": [20, 40]}],
                    "d": _uniform(0.0, 50.0),
                },
                "relations": ["d >= c / 2 + 1", "d < c"],
                "samples": 2,
                "seed": 7,
            },
            [
                ["c=20", "d=19.383901127"],
                ["c=20", "d=13.921489083"],
                ["c=40", "d=36.68320216"],
                ["c=40", "d=29.507053394"],
            ],
        ),
        (
            {
                "constraints": {
                    "c": [{"type": "values", "values": [0, 2]}],
                    "d": _uniform(0.0, 8.0),
                },
                "relations": ["c == 0 or d / c > 1.5"],
                "samples": 3,
            },
            [
                ["c=0", "d=4.423965384"],
                ["c=0", "d=7.149543548"],
                ["c=0", "d=5.947835708"],
                ["c=2", "d=7.619931384"],
                ["c=2", "d=4.940118383"],
                ["c=2", "d=3.114669738"],
            ],
        ),
        (
            # Drawn one after another from Z3's models: a relation folded
            # where nothing needed folding would hand Z3 another formula.
            {
                "constraints": {
                    "c": [{"type": "values", "values": [1, 2]}],
                    "d": _uniform(-5.0, 5.0),
                    "f": _uniform(0.0, 1.0),
                },
                "relations": [
                    "abs(d) <= max(c, f * 4)",
                    "not (c == 1 and d > 0.5)",
                    "d + f == c",
                ],
                "samples": 3,
                "seed": 11,
            },
            [
                ["c=1", "d=0.022899178", "f=0.977100822"],
                ["c=1", "d=0.195839683", "f=0.804160317"],
                ["c=1", "d=0.007712402", "f=0.992287598"],
                ["c=2", "d=1.78325955", "f=0.21674045"],
                ["c=2", "d=1.962239936", "f=0.037760064"],
                ["c=2", "d=1.271180169", "f=0.728819831"],
            ],
        ),
    ],
)
def test_a_mixed_relation_python_and_z3_agree_on_draws_as_before(
    sweep: dict[str, Any], expected: list[list[str]]
) -> None:
    # Only what Python evaluates otherwise than Z3 is folded (#4055): these
    # sweeps draw what they drew before it.
    assert expand_sweep(sweep, None, scenario="s") == expected


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_drawn_value_is_not_rounded_out_of_a_narrow_relation(seed: int) -> None:
    # Rounded to 1e-9 after the relations were checked, the override broke
    # them: a=0.5 for `a > 0.5` (#3245).
    sweep = {
        "constraints": {"a": [{"type": "uniform", "low": 0.5, "high": 1}]},
        "relations": ["a > 0.5", "a < 0.5000000004"],
        "samples": 4,
        "seed": seed,
    }
    for case in expand_sweep(sweep, None, scenario="s"):
        a = float(_values_typed(case)["a"])
        assert 0.5 < a < 0.5000000004


def test_a_drawn_value_meeting_its_relations_rounded_is_written_rounded() -> None:
    sweep = {
        "constraints": {"a": [{"type": "uniform", "low": 0, "high": 1}]},
        "relations": ["a > 0.25"],
        "samples": 5,
    }
    for case in expand_sweep(sweep, None, scenario="s"):
        text = _values_typed(case)["a"]
        assert text == str(round(float(text), 9))


# -- Non-linear relations (#4416) --------------------------------------------------

_TTC = {
    "v": _uniform(20.0, 60.0),
    "ttc": _uniform(1.0, 4.0),
    "gap": _uniform(0.0, 100.0),
}


class _OptimizeSpy:
    """What Z3's ``Optimize`` is asked: the variables it bounds, in order,
    and how many problems it checks.  A problem that holds non-linear
    arithmetic fails the test at once, rather than after the timeout a
    non-linear bound waited out."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.checks = 0


def _nonlinear_z3(expr: Any, pinned: set[str]) -> bool:
    """Whether Z3 expression *expr* multiplies two terms that are not
    numbers, or divides by one; a variable in *pinned* (asserted equal to a
    number) counts as a number."""
    import z3

    def number(e: Any) -> bool:
        if z3.is_rational_value(e) or z3.is_algebraic_value(e):
            return True
        if z3.is_const(e) and str(e) in pinned:
            return True
        return (
            z3.is_app(e) and e.num_args() > 0 and all(number(c) for c in e.children())
        )

    if z3.is_mul(expr) and sum(not number(c) for c in expr.children()) > 1:
        return True
    if z3.is_div(expr) and not number(expr.arg(1)):
        return True
    return any(_nonlinear_z3(c, pinned) for c in expr.children())


@pytest.fixture
def optimized(monkeypatch: pytest.MonkeyPatch) -> _OptimizeSpy:
    import z3

    found = _OptimizeSpy()
    for sense in ("minimize", "maximize"):
        original = getattr(z3.Optimize, sense)

        def spy(self: Any, expr: Any, _original: Any = original) -> Any:
            found.asked.append(str(expr))
            return _original(self, expr)

        monkeypatch.setattr(z3.Optimize, sense, spy)
    check = z3.Optimize.check

    def checked(self: Any, *args: Any) -> Any:
        found.checks += 1
        assertions = list(self.assertions())
        # A key fixed to a number (Z3 may write it on either side).
        pinned = {
            str(var)
            for a in assertions
            if z3.is_eq(a)
            for var, value in ((a.arg(0), a.arg(1)), (a.arg(1), a.arg(0)))
            if z3.is_const(var)
            and not z3.is_rational_value(var)
            and z3.is_rational_value(value)
        }
        for assertion in assertions:
            if _nonlinear_z3(assertion, pinned):
                raise AssertionError(f"Optimize holds non-linear {assertion}")
        return check(self, *args)

    monkeypatch.setattr(z3.Optimize, "check", checked)
    return found


def test_a_non_linear_relation_is_left_out_of_optimize(
    optimized: _OptimizeSpy,
) -> None:
    # Minimising a key over it waited out Optimize's 10 s timeout per key to
    # come back unknown: 30 s for this check (#4416).
    sweep = {"constraints": _TTC, "relations": ["gap >= v / 3.6 * ttc"]}
    check_constraint_keys(sweep)
    assert optimized.checks > 0
    solver = RelationSolver(
        parse_relations(sweep["relations"]),
        {k: UniformDistribution(c[0]["low"], c[0]["high"]) for k, c in _TTC.items()},
    )
    # Not narrowed: the distributions' bounds.
    assert solver._case({}).ranges == {
        "gap": (0.0, 100.0),
        "ttc": (1.0, 4.0),
        "v": (20.0, 60.0),
    }


def test_the_linear_relations_still_narrow_every_key(
    optimized: _OptimizeSpy,
) -> None:
    solver = RelationSolver(
        parse_relations(["gap >= v / 3.6 * ttc", "k >= v / 10", "k <= 8"]),
        {
            "v": UniformDistribution(20.0, 60.0),
            "ttc": UniformDistribution(1.0, 4.0),
            "gap": UniformDistribution(0.0, 100.0),
            "k": UniformDistribution(0.0, 10.0),
        },
    )
    ranges = solver._case({}).ranges
    assert ranges["k"] == (2.0, 8.0)
    # v is in both: `k >= v / 10` and `k <= 8` leave it v <= 80.
    assert ranges["v"] == (20.0, 60.0)
    assert set(optimized.asked) == {"gap", "k", "ttc", "v"}


@pytest.mark.parametrize(("bound", "high"), [(5.0, 5.0), (2.0, 2.0), (20.0, 20.0)])
def test_a_key_in_a_linear_and_a_non_linear_relation_is_narrowed(
    optimized: _OptimizeSpy, caplog: pytest.LogCaptureFixture, bound: float, high: float
) -> None:
    # The linear relation's bound is kept: without it, most draws missed
    # `gap <= 5` and fell back to drawing one after another.
    relations = parse_relations([f"gap <= {bound}", "gap >= v / 3.6 * ttc"])
    distributions = {
        "v": UniformDistribution(0.0, 100.0),
        "ttc": UniformDistribution(0.0, 10.0),
        "gap": UniformDistribution(0.0, 200.0),
    }
    solver = RelationSolver(relations, distributions)
    assert solver._case({}).ranges["gap"] == (0.0, high)
    with caplog.at_level("WARNING"):
        for seed in range(50):
            drawn = solver.draw({}, random.Random(seed))
            assert 0.0 <= drawn["gap"] <= high
    assert "one after another" not in caplog.text


def test_a_case_value_makes_a_product_linear(optimized: _OptimizeSpy) -> None:
    # `v * k` with k a value of the case is linear: v is narrowed as before.
    solver = RelationSolver(
        parse_relations(["v * k <= 40"]), {"v": UniformDistribution(20.0, 60.0)}
    )
    assert solver._case({"k": 1.0}).ranges == {"v": (20.0, 40.0)}
    assert set(optimized.asked) == {"v"}


def test_a_non_linear_relation_drawn_one_after_another_draws_as_before(
    optimized: _OptimizeSpy,
) -> None:
    # `a` is drawn first, within its distribution's bounds; `b` once `a` is
    # fixed, when the product is linear and Optimize bounds it as before.
    sweep = {
        "constraints": {"a": _uniform(1.0, 10.0), "b": _uniform(1.0, 10.0)},
        "relations": ["a * b == 6"],
        "samples": 3,
    }
    assert expand_sweep(sweep, None, scenario="s") == [
        ["a=2.20303617872543", "b=2.723514056619492"],
        ["a=4.887901900439216", "b=1.2275205440315513"],
        ["a=3.9011326328481615", "b=1.5380148702146241"],
    ]
    assert "b" in optimized.asked


@pytest.mark.parametrize(
    ("sweep", "expected"),
    [
        (
            # Linear: Optimize narrows the ranges as it did.
            {
                "constraints": {
                    "c": [{"type": "values", "values": [20, 40]}],
                    "d": _uniform(0.0, 50.0),
                },
                "relations": ["d >= c / 2 + 1", "d < c"],
                "samples": 3,
                "seed": 7,
            },
            [
                ["c=20", "d=19.383901127"],
                ["c=20", "d=13.921489083"],
                ["c=20", "d=11.016866904"],
                ["c=40", "d=36.68320216"],
                ["c=40", "d=29.507053394"],
                ["c=40", "d=33.909448747"],
            ],
        ),
        (
            # Non-linear: Optimize gave up on these bounds after its timeout.
            {"constraints": _TTC, "relations": ["gap >= v / 3.6 * ttc"], "samples": 4},
            [
                ["gap=30.768415473", "ttc=2.194497589", "v=39.618113321"],
                ["gap=43.198910005", "ttc=2.733341855", "v=39.809536589"],
                ["gap=32.234807032", "ttc=1.114303851", "v=27.333729557"],
                ["gap=45.630450611", "ttc=2.202056081", "v=26.847025759"],
            ],
        ),
    ],
)
def test_relations_draw_what_they_drew_before_4416(
    sweep: dict[str, Any], expected: list[list[str]]
) -> None:
    assert expand_sweep(sweep, None, scenario="s") == expected


# -- An element of a list the case holds ---------------------------------------


def test_a_relation_reads_an_element_of_a_list_the_case_holds() -> None:
    """``key[i]``: a route match's first segment end (#4551)."""
    relation = parse_relation(
        "scenario.gap_m + 10 <= scenario.route.segment_ends[0]", "r"
    )
    assert relation.keys == {_GAP, "scenario.route.segment_ends[0]"}
    assert relation.holds({_GAP: 30.0, "scenario.route.segment_ends[0]": 42.2})
    assert not relation.holds({_GAP: 35.0, "scenario.route.segment_ends[0]": 42.2})


@pytest.mark.parametrize("index", ["-1", "1.5", "True", "b.y", "'a'"])
def test_an_element_is_a_whole_number_from_zero(index: str) -> None:
    with pytest.raises(ValueError, match="is not an element of a key"):
        parse_relation(f"a.x[{index}] > 0", "r")


def test_a_case_holds_the_element_of_its_list() -> None:
    """The case's override of the list (a route match's) and the config's
    list give the element; a shorter list or a non-number holds none."""
    from autoware_carla_scenario.sweeper.expand import _held_values

    key, other = "scenario.route.segment_ends[1]", "scenario.route.segment_ends[3]"
    config = {"scenario.route.segment_ends": OmegaConf.create([1.0, 2.0])}
    held = _held_values(
        [key, other],
        [],
        ["scenario.route.segment_ends=[40.5,60.25,80.0]"],
        config.get,
        {},
    )
    assert held == {key: 60.25, other: None}
    assert _held_values([key], [], [], config.get, {}) == {key: 2.0}
    assert _held_values(
        [key], [], ["scenario.route.segment_ends=[1,x]"], config.get, {}
    ) == {key: "x"}


def test_a_drawn_parameter_is_kept_within_the_case_s_road() -> None:
    solver = RelationSolver(
        parse_relations(["scenario.gap_m + 10 <= scenario.route.segment_ends[0]"]),
        {_GAP: UniformDistribution(5.0, 50.0)},
    )
    rng = random.Random(1)
    for _ in range(50):
        drawn = solver.draw({"scenario.route.segment_ends[0]": 42.2}, rng)
        assert 5.0 <= drawn[_GAP] <= 32.2
    with pytest.raises(RelationsUnsatisfiable):
        solver.draw({"scenario.route.segment_ends[0]": 12.0}, rng)


def test_a_sweep_keeps_its_draws_within_the_road_its_case_holds() -> None:
    sweep = {
        "constraints": {_GAP: _uniform(5.0, 50.0)},
        "relations": [f"{_GAP} + 10 <= scenario.route.segment_ends[0]"],
        "samples": 30,
    }
    cases = expand_sweep(
        sweep, None, ["scenario.route.segment_ends=[42.2,60.0]"], scenario="s"
    )
    assert len(cases) == 30
    gaps = [
        float(o.split("=", 1)[1]) for c in cases for o in c if o.startswith(f"{_GAP}=")
    ]
    assert len(gaps) == 30 and all(5.0 <= g <= 32.2 for g in gaps)
