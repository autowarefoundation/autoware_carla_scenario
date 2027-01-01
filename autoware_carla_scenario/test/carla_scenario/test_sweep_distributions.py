"""A sweep draws scalar parameters from distributions in ``sweep.constraints``.

Beside the key it enumerates lanelets for, ``sweep.constraints`` may map a scalar
parameter to the one distribution it is drawn from (``type: uniform`` or
``type: normal``), drawn ``sweep.samples`` times for each case, from the run's
seed (:mod:`autoware_carla_scenario.sweeper.distributions`).
"""

from __future__ import annotations

import math
import random
import statistics
from statistics import NormalDist
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.sweeper.constraints import parse_constraint
from autoware_carla_scenario.sweeper.distributions import (
    NormalDistribution,
    UniformDistribution,
    draw_case,
    fnv1a,
    is_distribution,
    parse_distribution,
)
from autoware_carla_scenario.sweeper.expand import (
    SweepMap,
    check_constraint_keys,
    expand_sweep,
)
from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

_DATA = Path(__file__).resolve().parents[3] / "data"
_PICK = "ego.spawn_lanelet_id"
_DIST = "scenario.stop_line_distance_m"


@pytest.fixture(scope="module")
def nishishinjuku() -> Any:
    return load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )


def _value(case: list[str], key: str) -> float:
    return float(next(o for o in case if o.startswith(f"{key}=")).split("=", 1)[1])


# -- The distributions ---------------------------------------------------------


def test_uniform_draws_stay_in_range_and_spread_over_it() -> None:
    rng = random.Random(0)
    dist = UniformDistribution(low=0.5, high=3.0)
    values = [dist.draw(rng) for _ in range(5000)]
    assert min(values) >= 0.5 and max(values) <= 3.0
    assert statistics.fmean(values) == pytest.approx(1.75, abs=0.05)
    # Every fifth of the range is reached.
    assert {int((v - 0.5) / 0.5) for v in values} == {0, 1, 2, 3, 4}


def test_a_draw_over_the_widest_finite_range_stays_finite() -> None:
    # high - low overflows to inf: random.uniform() drew inf (or nan),
    # outside [low, high], and the sweep wrote `key=inf` into the case.
    rng = random.Random(0)
    wide = UniformDistribution(low=-1e308, high=1e308)
    values = [wide.draw(rng) for _ in range(1000)]
    assert all(-1e308 <= v <= 1e308 for v in values)
    assert min(values) < -1e307 and max(values) > 1e307
    # mean + std * z overflows for a huge std: the draw stays a float.
    huge = NormalDistribution(mean=0.0, std=1e308)
    assert all(math.isfinite(huge.draw(rng)) for _ in range(1000))
    sweep = {
        "constraints": {
            _DIST: [{"type": "uniform", "low": -1e308, "high": 1e308}],
            "ego.initial_speed_kmh": [{"type": "normal", "mean": 0, "std": 1e308}],
        },
        "samples": 50,
    }
    for case in expand_sweep(sweep, None, seed=1):
        assert math.isfinite(_value(case, _DIST))
        assert math.isfinite(_value(case, "ego.initial_speed_kmh"))


def test_a_normal_bound_far_from_a_huge_mean_is_still_a_bound() -> None:
    # low - mean (or high - mean) overflows to an infinity for finite bounds:
    # the bound was taken for no bound, or both for one point at infinity.
    def z(bound: float, mean: float, std: float) -> float:
        return bound / std - mean / std

    normal = NormalDist()
    # The low bound read as -inf: mass about 0.691, draws clipped to low.
    spread = NormalDistribution(mean=1e308, std=1e308, low=-1e308, high=1.5e308)
    assert spread.mass() == pytest.approx(
        normal.cdf(z(1.5e308, 1e308, 1e308)) - normal.cdf(z(-1e308, 1e308, 1e308))
    )
    rng = random.Random(0)
    values = [spread.draw(rng) for _ in range(2000)]
    assert all(-1e308 < v <= 1.5e308 for v in values)
    # Both bounds read as +inf: mass 0, refused as too far into the tail.
    spec = {"type": "normal", "mean": -1e308, "std": 1e308}
    tail = parse_distribution(_DIST, [{**spec, "low": 1e308, "high": 1.5e308}])
    assert tail.mass() == pytest.approx(
        normal.cdf(z(1.5e308, -1e308, 1e308)) - normal.cdf(z(1e308, -1e308, 1e308))
    )
    sweep = {
        "constraints": {_DIST: [{**spec, "low": 1e308, "high": 1.5e308}]},
        "samples": 200,
    }
    drawn = [_value(case, _DIST) for case in expand_sweep(sweep, None, seed=1)]
    assert len(drawn) == 200
    assert all(1e308 < v < 1.5e308 for v in drawn)


def test_normal_draws_have_its_mean_and_std() -> None:
    rng = random.Random(1)
    values = [NormalDistribution(mean=40.0, std=5.0).draw(rng) for _ in range(20000)]
    assert statistics.fmean(values) == pytest.approx(40.0, abs=0.15)
    assert statistics.stdev(values) == pytest.approx(5.0, rel=0.03)


def test_a_truncated_normal_stays_inside_its_bounds_and_keeps_its_shape() -> None:
    rng = random.Random(2)
    dist = NormalDistribution(mean=40.0, std=5.0, low=38.0, high=60.0)
    values = [dist.draw(rng) for _ in range(20000)]
    assert min(values) >= 38.0 and max(values) <= 60.0
    # Truncated below the mean: the mean moves up, by phi(a) / (1 - Phi(a)).
    a = (38.0 - 40.0) / 5.0
    phi = math.exp(-a * a / 2) / math.sqrt(2 * math.pi)
    expected = 40.0 + 5.0 * phi / (1 - NormalDist().cdf(a))
    assert statistics.fmean(values) == pytest.approx(expected, abs=0.1)


def test_a_one_sided_truncation_is_one_bound() -> None:
    rng = random.Random(3)
    dist = NormalDistribution(mean=0.0, std=1.0, low=0.0)
    values = [dist.draw(rng) for _ in range(2000)]
    assert min(values) >= 0.0
    assert max(values) > 2.0


def test_a_draw_follows_its_identity_and_each_key_draws_on_its_own() -> None:
    dists = {"a": UniformDistribution(0.0, 1.0), "b": NormalDistribution(0.0, 1.0)}
    first = draw_case(dists, fnv1a("case"))
    assert first == draw_case(dists, fnv1a("case"))
    assert first != draw_case(dists, fnv1a("other case"))
    # Adding a key does not move the values the others draw.
    more = draw_case({**dists, "c": UniformDistribution(5.0, 6.0)}, fnv1a("case"))
    assert (more["a"], more["b"]) == (first["a"], first["b"])


def test_fnv1a_continues_a_prefixs_hash() -> None:
    assert fnv1a("ab") == fnv1a("b", fnv1a("a"))
    assert fnv1a("a") != fnv1a("b")
    assert 0 <= fnv1a("x") < 2**64


# -- Parsing -------------------------------------------------------------------


def test_parse_reads_each_distribution() -> None:
    assert parse_distribution(_DIST, [{"type": "uniform", "low": 0.5, "high": 3}]) == (
        UniformDistribution(0.5, 3.0)
    )
    assert parse_distribution(
        "ego.initial_speed_kmh",
        [{"type": "normal", "mean": 40, "std": 5, "low": 30, "high": None}],
    ) == NormalDistribution(40.0, 5.0, 30.0, math.inf)


@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([{"type": "uniform", "low": 3.0, "high": 0.5}], "below high"),
        ([{"type": "uniform", "low": 1.0, "high": 1.0}], "below high"),
        ([{"type": "uniform", "low": 0.5}], "high is required"),
        ([{"type": "uniform", "low": "0.5", "high": 3}], "must be a number"),
        ([{"type": "uniform", "low": True, "high": 3}], "must be a number"),
        ([{"type": "uniform", "low": 0, "high": math.inf}], "must be finite"),
        ([{"type": "uniform", "low": 0, "high": 10**400}], "must be finite"),
        ([{"type": "uniform", "low": 0, "high": 1, "mean": 0}], "not 'mean'"),
        ([{"type": "normal", "mean": 0, "std": 0}], "std must be above 0"),
        ([{"type": "normal", "mean": 0, "std": -1}], "std must be above 0"),
        ([{"type": "normal", "mean": 0, "std": 1, "low": 2, "high": 1}], "below high"),
        ([{"type": "normal", "mean": 0, "std": 1, "low": 50}], "too far into the tail"),
        (
            [{"type": "uniform", "low": 0, "high": 1}, {"type": "is_junction"}],
            "nothing else",
        ),
    ],
)
def test_parse_refuses_a_bad_distribution_naming_its_key(
    items: list[Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message) as error:
        parse_distribution(_DIST, items)
    assert f"sweep.constraints.{_DIST}" in str(error.value)


def test_no_lanelet_constraint_is_named_as_a_distribution() -> None:
    for kind in ("uniform", "normal"):
        with pytest.raises(ValueError, match="type"):
            parse_constraint({"type": kind})


def test_only_a_list_with_a_distribution_type_is_one() -> None:
    assert is_distribution([{"type": "normal", "mean": 0, "std": 1}])
    assert not is_distribution([{"type": "has_traffic_light_stop_line"}])
    assert not is_distribution([])


#: A ``type`` that is no name: a list or a mapping does not even hash (#4067).
_NAMELESS_TYPES: list[Any] = [["values"], {"values": 1}, 5, 1.5, True]


def _hydra(items: list[Any]) -> Any:
    """*items* as a Hydra config hands them over: a ListConfig of DictConfigs."""
    from omegaconf import OmegaConf

    return OmegaConf.create({"items": items})["items"]


@pytest.mark.parametrize("kind", _NAMELESS_TYPES)
@pytest.mark.parametrize("wrap", [list, _hydra])
def test_a_type_that_is_no_name_is_no_distribution(kind: Any, wrap: Any) -> None:
    items = wrap([{"type": kind, "values": [20, 30]}])
    assert not is_distribution(items)
    with pytest.raises(ValueError) as error:
        parse_distribution(_DIST, items)
    message = str(error.value)
    assert message.startswith(
        f"sweep.constraints.{_DIST}.type must name a distribution "
        "(uniform, normal or values), got "
    ), message
    assert repr(kind) in message or str(kind) in message


def test_a_named_or_missing_type_reads_as_before() -> None:
    for wrap in (list, _hydra):
        assert is_distribution(wrap([{"type": "values", "values": [1]}]))
        assert not is_distribution(wrap([{"type": None}, {"values": [1]}]))
        for items in ([{"type": "beta"}], [{"values": [1]}], [{"type": None}]):
            with pytest.raises(ValueError, match="nothing else; got 1 item"):
                parse_distribution(_DIST, wrap(items))


# -- The sweep -----------------------------------------------------------------


def _sweep(**extra: Any) -> dict[str, Any]:
    return {
        "constraints": {
            _PICK: [{"type": "has_traffic_light_stop_line"}],
            _DIST: [{"type": "uniform", "low": 0.5, "high": 3.0}],
        },
        **extra,
    }


def test_a_distribution_key_is_no_second_swept_key() -> None:
    lanelet, dists = check_constraint_keys(_sweep())
    assert list(lanelet) == [_PICK]
    assert dists == {_DIST: UniformDistribution(0.5, 3.0)}
    # Two lanelet keys are still refused.
    with pytest.raises(ValueError, match="sweeps one parameter"):
        check_constraint_keys(
            {
                "constraints": {
                    _PICK: [{"type": "is_junction"}],
                    "ego.goal_lanelet_id": [{"type": "is_junction"}],
                    _DIST: [{"type": "uniform", "low": 0, "high": 1}],
                }
            }
        )


def test_the_key_check_refuses_a_bad_distribution_sample_count_or_seed() -> None:
    bad = _sweep()
    bad["constraints"][_DIST] = [{"type": "uniform", "low": 3, "high": 1}]
    with pytest.raises(ValueError, match="below high"):
        check_constraint_keys(bad)
    for samples in (0, -1, 1.5, "x", True):
        with pytest.raises(ValueError, match="sweep.samples"):
            check_constraint_keys(_sweep(samples=samples))
    for seed in (-1, 2**31, 1.5, "x", True):
        with pytest.raises(ValueError, match="sweep.seed"):
            check_constraint_keys(_sweep(seed=seed))
    check_constraint_keys(_sweep(samples=2, seed=0))


def test_each_lanelet_case_runs_samples_times_with_values_of_its_own(
    nishishinjuku: Any,
) -> None:
    plain = expand_sweep(
        {"constraints": {_PICK: [{"type": "has_traffic_light_stop_line"}]}},
        nishishinjuku,
    )
    cases = expand_sweep(_sweep(samples=3), nishishinjuku, ["foo=1"], seed=5)
    assert len(cases) == 3 * len(plain)
    for number, base in enumerate(plain):
        group = cases[3 * number : 3 * number + 3]
        for case in group:
            assert case[: len(base)] == base
            assert case[-1] == "foo=1"  # the run's own arguments last, as before
            assert 0.5 <= _value(case, _DIST) <= 3.0
        assert len({_value(case, _DIST) for case in group}) == 3
    # The same seed draws the same values; another draws others.
    assert cases == expand_sweep(_sweep(samples=3), nishishinjuku, ["foo=1"], seed=5)
    assert cases != expand_sweep(_sweep(samples=3), nishishinjuku, ["foo=1"], seed=6)


def test_without_a_seed_the_default_seed_draws(nishishinjuku: Any) -> None:
    from autoware_carla_scenario.seed import DEFAULT_SEED

    assert expand_sweep(_sweep(), nishishinjuku) == expand_sweep(
        _sweep(), nishishinjuku, seed=DEFAULT_SEED
    )


def test_sweep_seed_wins_over_the_runs(nishishinjuku: Any) -> None:
    own = expand_sweep(_sweep(seed=11), nishishinjuku, seed=5)
    assert own == expand_sweep(_sweep(seed=11), nishishinjuku, seed=6)
    assert own == expand_sweep(_sweep(), nishishinjuku, seed=11)
    assert own != expand_sweep(_sweep(), nishishinjuku, seed=5)


def test_a_case_keeps_its_values_whatever_other_cases_the_sweep_has(
    nishishinjuku: Any,
) -> None:
    every = expand_sweep(_sweep(samples=2), nishishinjuku, seed=5)
    picks = sorted({c[0] for c in every})
    kept = picks[1::3]
    fewer = _sweep(samples=2)
    fewer["constraints"][_PICK] = [
        {"type": "in_set", "values": [int(p.split("=")[1]) for p in kept]}
    ]
    some = expand_sweep(fewer, nishishinjuku, seed=5)
    assert some and all(case in every for case in some)
    assert {c[0] for c in some} == set(kept)


def test_two_scenarios_drawing_one_key_draw_other_values(nishishinjuku: Any) -> None:
    a = expand_sweep(_sweep(), nishishinjuku, seed=5, scenario="a")
    b = expand_sweep(_sweep(), nishishinjuku, seed=5, scenario="b")
    assert [_value(c, _DIST) for c in a] != [_value(c, _DIST) for c in b]
    assert a == expand_sweep(_sweep(), nishishinjuku, seed=5, scenario="a")


def test_a_sweep_of_distributions_alone_needs_no_map() -> None:
    sweep = {
        "constraints": {
            "ego.initial_speed_kmh": [{"type": "normal", "mean": 40, "std": 5}],
            _DIST: [{"type": "uniform", "low": 0.5, "high": 3.0}],
        },
        "samples": 4,
    }
    cases = expand_sweep(sweep, None, seed=1)
    assert len(cases) == 4
    for case in cases:
        assert [o.split("=")[0] for o in case] == ["ego.initial_speed_kmh", _DIST]


def _written(cases: list[list[str]], key: str) -> list[str]:
    """What each case's override writes for *key*, checked to read back, as
    Hydra parses it, as the float it shows."""
    from hydra.core.override_parser.overrides_parser import (  # noqa: PLC0415
        OverridesParser,
    )

    texts = [next(o for o in c if o.startswith(f"{key}=")) for c in cases]
    parsed = OverridesParser.create().parse_overrides(texts)
    for text, override in zip(texts, parsed):
        assert override.value() == float(text.split("=", 1)[1])
    return [t.split("=", 1)[1] for t in texts]


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "uniform", "low": 1e-10, "high": 3e-10},
        {"type": "uniform", "low": 0.5000000004, "high": 0.5000000009},
        {"type": "normal", "mean": 0, "std": 1e-10, "high": -1e-10},
        {
            "type": "normal",
            "mean": 0,
            "std": 1,
            "low": 2.0000000004,
            "high": 2.0000000009,
        },
    ],
)
def test_a_drawn_value_is_not_rounded_out_of_its_bounds(spec: dict[str, Any]) -> None:
    # Rounded to 1e-9, a=1e-10 was written as 0.0, below low, and all three
    # samples were the one value; 2.0000000004 as 2.0 (#3658).
    sweep = {"constraints": {"a.x": [spec]}, "samples": 3}
    texts = _written(expand_sweep(sweep, None, scenario="S"), "a.x")
    for text in texts:
        assert spec.get("low", -math.inf) <= float(text) <= spec.get("high", math.inf)
    assert len(set(texts)) == 3


def test_a_drawn_value_inside_ordinary_bounds_is_written_rounded() -> None:
    sweep = {
        "constraints": {
            "a.x": [{"type": "uniform", "low": 0.5, "high": 3.0}],
            "a.y": [{"type": "normal", "mean": 40, "std": 5, "low": 30}],
        },
        "samples": 8,
    }
    for key in ("a.x", "a.y"):
        for text in _written(expand_sweep(sweep, None, scenario="S"), key):
            assert text == str(round(float(text), 9))


def test_a_drawn_key_may_not_be_set_by_an_override_or_a_binding(
    nishishinjuku: Any,
) -> None:
    with pytest.raises(ValueError, match="an override may not set it"):
        expand_sweep(_sweep(), nishishinjuku, [f"{_DIST}=2.0"])
    # A base case -- a binding's, a route match's or an ODD draw's -- that sets it.
    from autoware_carla_scenario.sweeper.expand import _with_distribution_draws

    with pytest.raises(ValueError, match="bindings, route or ODD sample set it"):
        _with_distribution_draws(
            [[f"{_PICK}=1", f"{_DIST}=2.0"]],
            {_DIST: UniformDistribution(0.5, 3.0)},
            1,
            0,
            "",
            [],
            None,
            None,
            {},
        )


def _bound_sweep() -> dict[str, Any]:
    return {
        "constraints": {_PICK: [{"type": "has_traffic_light_stop_line"}]},
        "bindings": {"ego.spawn_s": {"type": "stop_line_offset", "offset": 15.0}},
    }


# A lanelet case's target key and bindings were never checked against the
# overrides, which come after each case: every case ran the override's value
# while its listing named its own (#4107).
@pytest.mark.parametrize(
    ("override", "message"),
    [
        (f"{_PICK}=242", r"sweep\.constraints sets ego\.spawn_lanelet_id .*target key"),
        (f"++{_PICK}=242", r"sweep\.constraints sets ego\.spawn_lanelet_id "),
        ("ego.spawn_s=10", r"sweep\.bindings sets ego\.spawn_s for each lanelet"),
        ("ego={spawn_s: 10}", r"sweep\.bindings sets ego\.spawn_s "),
        ("~ego.spawn_s", r"sweep\.bindings sets ego\.spawn_s "),
    ],
)
def test_an_override_may_not_set_a_key_a_lanelet_case_sets(
    nishishinjuku: Any, override: str, message: str
) -> None:
    with pytest.raises(ValueError, match=f"{message}.*an override may not set it"):
        expand_sweep(_bound_sweep(), nishishinjuku, [override])
    # One a run composed in already (scenario-expand's) is refused too.
    with pytest.raises(ValueError, match=message):
        expand_sweep(_bound_sweep(), nishishinjuku, composed=[override])


def test_an_override_may_not_set_a_key_a_bindings_walk_back_moves() -> None:
    from autoware_carla_scenario.sweeper.expand import (
        _refuse_overridden_lanelet_keys,
    )

    # A walk-back of the binding of npc.spawn_s moved npc.spawn_lanelet_id.
    sweep = {"bindings": {"npc.spawn_s": {"type": "stop_line_offset"}}}
    cases = [[f"{_PICK}=1", "npc.spawn_s=3.0", "npc.spawn_lanelet_id=7"]]
    with pytest.raises(ValueError, match=r"sweep\.bindings sets npc\.spawn_lanelet_id"):
        _refuse_overridden_lanelet_keys(
            {_PICK: []}, sweep, cases, ["npc.spawn_lanelet_id=9"]
        )
    _refuse_overridden_lanelet_keys({_PICK: []}, sweep, cases, ["npc.speed=9"])


def test_an_override_of_no_key_a_lanelet_case_sets_is_still_taken(
    nishishinjuku: Any,
) -> None:
    every = expand_sweep(_bound_sweep(), nishishinjuku)
    unrelated = [
        "server.host=x",
        "seed=7",
        # A key sharing only a text prefix with a bound one, a mapping
        # without it, and a config group's selection set none of them.
        "ego.spawn_s_offset=1",
        "ego={initial_speed_kmh: 20}",
        "ego=sedan",
        "scenario.expected_route_lanelet_ids=[1]",
    ]
    cases = expand_sweep(_bound_sweep(), nishishinjuku, unrelated)
    assert cases == [[*case, *unrelated] for case in every]
    assert expand_sweep(_bound_sweep(), nishishinjuku, composed=unrelated) == every


# An override of a parent key of a drawn one that wipes or writes it set it
# too, unrefused (#2750).
def test_an_override_over_or_under_a_drawn_key_may_not_set_it() -> None:
    sweep = {
        "constraints": {
            "scenario.speed": [{"type": "uniform", "low": 0.5, "high": 3.0}]
        }
    }
    for override in (
        "scenario={speed: 2.0}",
        "+scenario={speed: 2.0}",
        "scenario.speed.x=1",
        "~scenario",
    ):
        with pytest.raises(ValueError, match="draws scenario.speed from a"):
            expand_sweep(sweep, None, [override], seed=1)
    # A key sharing only a text prefix with it is another key; a mapping
    # without it is merged around it, and a config group's selection sets
    # none of its keys.
    for override in (
        "scenario.speed_factor=2",
        "scenario={speed_factor: 2}",
        "scenario=cut_in/left",
    ):
        (case,) = expand_sweep(sweep, None, [override], seed=1)
        assert case[-1] == override
        assert case[0].startswith("scenario.speed=")


def test_case_index_picks_among_the_drawn_cases(nishishinjuku: Any) -> None:
    every = expand_sweep(_sweep(samples=2), nishishinjuku, seed=3)
    one = expand_sweep(_sweep(samples=2, case_index=3), nishishinjuku, seed=3)
    assert one == [every[3]]


def test_a_route_case_keeps_its_values_whatever_other_matches_the_map_has() -> None:
    # #2607: a route case's index and the count of matches were part of its
    # draws' seed, so its values moved when another match appeared.
    from autoware_carla_scenario.sweeper.expand import _with_distribution_draws

    def drawn(index: int, count: int) -> float:
        case = [
            f"{_PICK}=56",
            "scenario.route.lanelet_ids=[56,57]",
            f"scenario.route.index={index}",
            f"scenario.route.case_count={count}",
        ]
        (out,) = _with_distribution_draws(
            [case], {_DIST: UniformDistribution(0.5, 3.0)}, 1, 5, "", [], None, None, {}
        )
        return _value(out, _DIST)

    assert drawn(0, 1) == drawn(2, 3) == drawn(1, 7)
    # The match itself still tells cases apart.
    other = _with_distribution_draws(
        [[f"{_PICK}=57", "scenario.route.index=0", "scenario.route.case_count=1"]],
        {_DIST: UniformDistribution(0.5, 3.0)},
        1,
        5,
        "",
        [],
        None,
        None,
        {},
    )
    assert _value(other[0], _DIST) != drawn(0, 1)


def _draws_by_case(cases: list[list[str]], key: str) -> dict[frozenset[str], float]:
    """Each case's value of *key*, by the case's other overrides as a set:
    what it draws whatever order they are in."""
    out: dict[frozenset[str], float] = {}
    for case in cases:
        rest = frozenset(o for o in case if not o.startswith(f"{key}="))
        assert rest not in out
        out[rest] = _value(case, key)
    return out


def test_reordering_the_grid_keys_keeps_each_cases_draws() -> None:
    # #3356: a case's overrides were hashed in the order the YAML wrote the
    # keys, so the same config with two keys swapped drew other values.
    drawn = [{"type": "uniform", "low": 0.0, "high": 10.0}]
    a = {"scenario.a": [{"type": "values", "values": [1.0, 2.0]}]}
    b = {"scenario.b": [{"type": "values", "values": [3.0, 4.0]}]}
    first = expand_sweep(
        {"constraints": {**a, **b, "scenario.c": drawn}, "samples": 2, "seed": 7},
        None,
        scenario="s",
    )
    second = expand_sweep(
        {"constraints": {**b, **a, "scenario.c": drawn}, "samples": 2, "seed": 7},
        None,
        scenario="s",
    )
    assert len(first) == len(second) == 8
    assert sorted(first, key=sorted) != sorted(second, key=sorted)  # b's first
    # Each case (and each of its samples) draws what it did.
    for sample in range(2):
        assert _draws_by_case(first[sample::2], "scenario.c") == _draws_by_case(
            second[sample::2], "scenario.c"
        )
    # Pinned, so that a change to a draw's identity is deliberate.
    assert second[0] == ["scenario.b=3", "scenario.a=1", "scenario.c=9.761555608"]


def test_reordering_the_bindings_keeps_each_cases_draws(nishishinjuku: Any) -> None:
    # #3356: as the grid's keys, sweep.bindings' order moved every draw.
    ego = {"ego.spawn_s": {"type": "stop_line_offset", "offset": 15.0}}
    npc = {"npc.spawn_s": {"type": "stop_line_offset", "offset": 5.0}}
    first = expand_sweep(_sweep(bindings={**ego, **npc}), nishishinjuku, seed=5)
    second = expand_sweep(_sweep(bindings={**npc, **ego}), nishishinjuku, seed=5)
    assert first and first != second
    assert _draws_by_case(first, _DIST) == _draws_by_case(second, _DIST)


@pytest.mark.parametrize(
    ("sweep", "message"),
    [
        # A distribution alone, or an ODD sample alone: no lanelet is picked.
        (
            {
                "constraints": {_DIST: [{"type": "uniform", "low": 0, "high": 1}]},
                "bindings": {"ego.spawn_s": {"type": "stop_line_offset"}},
            },
            "sweep.bindings",
        ),
        (
            {
                "odd_sample": {"count": 2},
                "bindings": {"ego.spawn_s": {"type": "stop_line_offset"}},
            },
            "sweep.bindings",
        ),
        (
            {
                "odd_sample": {"count": 2},
                "exclude": {_PICK: [1, 2]},
            },
            "sweep.exclude",
        ),
        (
            {
                "constraints": {_DIST: [{"type": "uniform", "low": 0, "high": 1}]},
                "exclude": {_PICK: [1]},
            },
            "sweep.exclude",
        ),
        (
            {"constraints": {_PICK: [{"type": "is_junction"}]}, "samples": 3},
            "sweep.samples",
        ),
        ({"odd_sample": {"count": 2}, "samples": 2}, "sweep.samples"),
    ],
)
def test_a_setting_nothing_in_the_sweep_reads_is_refused(
    sweep: dict[str, Any], message: str
) -> None:
    # #2607: these were silently ignored.
    with pytest.raises(ValueError, match=message):
        check_constraint_keys(sweep)


@pytest.mark.parametrize(
    "sweep",
    [
        # A grid enumerates its values: nothing is drawn to seed.
        {"constraints": {_DIST: [{"type": "values", "values": [1, 2]}]}, "seed": 7},
        {"constraints": {_PICK: [{"type": "is_junction"}]}, "seed": 7},
        {"route": {"pattern": "x"}, "seed": 7},
        # A sweep that expands nothing draws nothing either.
        {"seed": 7},
        # seed: 0 is a seed, not an unset one.
        {"constraints": {_DIST: [{"type": "values", "values": [1, 2]}]}, "seed": 0},
    ],
)
def test_a_seed_without_a_distribution_is_refused(sweep: dict[str, Any]) -> None:
    # #3125: it was silently ignored, as sweep.samples was (#2607).
    with pytest.raises(ValueError, match="sweep.seed seeds the values drawn"):
        check_constraint_keys(sweep)
    with pytest.raises(ValueError, match="sweep.seed"):
        expand_sweep(sweep, None, [], scenario="s", seed=1)


def test_a_seed_beside_an_odd_sample_only_is_refused_naming_its_seed() -> None:
    # #3125: the ODD draws follow odd_sample.seed (else the run's), never
    # sweep.seed, so this drew the same cases as no seed at all.
    sweep = {"odd_sample": {"count": 2}, "seed": 7}
    with pytest.raises(ValueError, match=r"sweep\.odd_sample\.seed") as info:
        check_constraint_keys(sweep)
    assert "drop sweep.seed" in str(info.value)
    with pytest.raises(ValueError, match=r"sweep\.odd_sample\.seed"):
        expand_sweep(sweep, None, [], scenario="s", seed=1)
    # Where the ODD draws' seed goes.
    check_constraint_keys({"odd_sample": {"count": 2, "seed": 7}})


def test_a_seed_with_a_distribution_is_taken_and_moves_the_draws() -> None:
    drawn = {"constraints": {_DIST: [{"type": "uniform", "low": 0.0, "high": 1.0}]}}
    for extra in ({}, {"odd_sample": {"count": 2}}):
        check_constraint_keys({**drawn, **extra, "seed": 7})
    # Beside a grid too: the uniform key is what it seeds.
    check_constraint_keys(
        {
            "constraints": {
                **drawn["constraints"],
                "scenario.other": [{"type": "values", "values": [1, 2]}],
            },
            "seed": 7,
        }
    )

    def values(**extra: Any) -> list[float]:
        cases = expand_sweep(
            {**drawn, "samples": 3, **extra}, None, [], scenario="s", seed=1
        )
        return [_value(case, _DIST) for case in cases]

    assert values(seed=7) == values(seed=7)
    assert values(seed=7) != values(seed=8)
    assert values(seed=7) != values()


def test_the_settings_the_sweep_reads_are_still_taken() -> None:
    pick = {_PICK: [{"type": "is_junction"}]}
    check_constraint_keys(
        {
            "constraints": pick,
            "bindings": {"ego.spawn_s": {"type": "stop_line_offset"}},
            "exclude": {_PICK: [1]},
        }
    )
    check_constraint_keys({"route": {"pattern": "x"}, "exclude": {_PICK: [1]}})
    # samples: 1 is the default a composed config always holds.
    check_constraint_keys({"constraints": pick, "samples": 1})
    check_constraint_keys({"odd_sample": {"count": 2}, "samples": 1})
    check_constraint_keys(_sweep(samples=4))
    # A sweep that expands nothing is not judged: it runs as concrete.
    check_constraint_keys({"bindings": {"ego.spawn_s": {"type": "stop_line_offset"}}})


@pytest.mark.parametrize(
    ("sweep", "loads"),
    [
        ({"constraints": {_DIST: [{"type": "uniform", "low": 0, "high": 1}]}}, False),
        ({"odd_sample": {"count": 2}}, False),
        (_sweep(), True),
        ({"route": {"pattern": "x"}}, True),
    ],
)
def test_the_hydra_sweeper_loads_the_map_only_when_the_sweep_reads_it(
    monkeypatch: pytest.MonkeyPatch, sweep: dict[str, Any], loads: bool
) -> None:
    # #2607: it loaded the Lanelet2 map for an ODD-only or a distributions-only
    # sweep too, which needs none (and may name none).
    from unittest.mock import MagicMock

    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper import lanelet_constraint_sweeper as mod

    the_map = object()
    loaded: list[Any] = []
    given: list[Any] = []

    def load(map_cfg: Any, **_: Any) -> Any:
        loaded.append(map_cfg)
        return SweepMap(the_map, None)

    def expand(sweep: Any, lanelet_map: Any, *_: Any, **__: Any) -> list[list[str]]:
        given.append(lanelet_map)
        return []

    monkeypatch.setattr(mod, "load_sweep_map", load)
    monkeypatch.setattr(mod, "expand_sweep", expand)
    sweeper = mod.LaneletConstraintSweeper()
    sweeper.config = OmegaConf.create(
        {
            "sweep": sweep,
            "hydra": {"runtime": {"choices": {"scenario": "cut_in/left"}}},
        }
    )
    sweeper.launcher = MagicMock()
    with pytest.raises(mod.SweepFailedError):
        sweeper.sweep([])
    assert len(loaded) == int(loads)
    assert given == [the_map if loads else None]
