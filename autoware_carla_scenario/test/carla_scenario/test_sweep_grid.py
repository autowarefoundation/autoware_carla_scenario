"""A sweep's grid: enumerated values, derived keys, defaults and case tags.

``type: values`` in ``sweep.constraints`` enumerates its values (the product
of several such keys); ``sweep.derived`` sets a key per combination,
``sweep.defaults`` stands in for a key nothing sets, ``sweep.tags`` labels each
case and ``sweep.case_tags_filter`` keeps those with a tag
(:mod:`autoware_carla_scenario.sweeper.grid`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.sweeper.distributions import (
    ValuesDistribution,
    enumerate_values,
    is_distribution,
    parse_distribution,
)
from autoware_carla_scenario.sweeper.expand import check_constraint_keys, expand_sweep
from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map
from autoware_carla_scenario.sweeper.relations import parse_term, rename_keys

_DATA = Path(__file__).resolve().parents[3] / "data"
_V = "scenario.params.vut_speed_kmh"
_O = "scenario.params.impact_location_pct"
_G = "scenario.params.gvt_speed_kmh"


def _values(*values: float) -> list[dict[str, Any]]:
    return [{"type": "values", "values": list(values)}]


def _ccrs(**extra: Any) -> dict[str, Any]:
    return {
        "constraints": {_V: _values(10, 20, 30), _O: _values(-25, 0, 125)},
        **extra,
    }


def _value(case: list[str], key: str) -> str:
    return next(o for o in case if o.startswith(f"{key}=")).split("=", 1)[1]


# -- type: values ----------------------------------------------------------------


def test_values_parse_as_an_enumerated_list() -> None:
    assert is_distribution(_values(1, 2))
    parsed = parse_distribution("k", _values(1, 2.5))
    assert isinstance(parsed, ValuesDistribution)
    assert parsed.values == [1.0, 2.5] and parsed.low == 1.0 and parsed.high == 2.5


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([], r"sweep.constraints.k.values is empty"),
        ([1, True], r"sweep.constraints.k.values\[1\]"),
        ([1, "x"], r"sweep.constraints.k.values\[1\]"),
        ([1, float("nan")], r"sweep.constraints.k.values\[1\] must be finite"),
        ([1, 1.0], r"repeats the value 1"),
        ("1, 2", r"must be a list of numbers"),
    ],
)
def test_a_bad_values_list_is_refused_naming_it(values: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_distribution("k", [{"type": "values", "values": values}])


def test_an_unknown_field_of_values_is_refused() -> None:
    with pytest.raises(ValueError, match="takes values, not 'low'"):
        parse_distribution("k", [{"type": "values", "values": [1], "low": 0}])


def test_the_product_varies_the_first_key_slowest() -> None:
    combos = enumerate_values(
        {"a": ValuesDistribution([1, 2]), "b": ValuesDistribution([10, 20])}
    )
    assert combos == [
        {"a": 1, "b": 10},
        {"a": 1, "b": 20},
        {"a": 2, "b": 10},
        {"a": 2, "b": 20},
    ]
    assert enumerate_values({}) == [{}]


def test_a_grid_alone_expands_to_its_product_without_a_map() -> None:
    cases = expand_sweep(_ccrs(), None, ["x=1"])
    assert len(cases) == 9
    assert cases[0] == [f"{_V}=10", f"{_O}=-25", "x=1"]
    assert cases[-1] == [f"{_V}=30", f"{_O}=125", "x=1"]


def test_samples_above_one_need_a_drawn_distribution() -> None:
    with pytest.raises(ValueError, match="sweep.samples"):
        check_constraint_keys(_ccrs(samples=3))


def test_drawn_keys_are_drawn_per_enumerated_case() -> None:
    sweep = _ccrs(samples=2)
    sweep["constraints"]["scenario.gap_m"] = [{"type": "uniform", "low": 1, "high": 2}]
    cases = expand_sweep(sweep, None)
    assert len(cases) == 18
    gaps = {float(_value(case, "scenario.gap_m")) for case in cases}
    assert len(gaps) == 18 and all(1 <= gap <= 2 for gap in gaps)


def test_the_grid_is_a_product_with_the_lanelet_cases() -> None:
    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    sweep = {
        "constraints": {
            "ego.spawn_lanelet_id": [{"type": "has_traffic_light_stop_line"}],
            _V: _values(10, 20),
        }
    }
    alone = expand_sweep(
        {
            "constraints": {
                "ego.spawn_lanelet_id": sweep["constraints"]["ego.spawn_lanelet_id"]
            }
        },
        lanelet_map,
    )
    cases = expand_sweep(sweep, lanelet_map)
    assert len(cases) == 2 * len(alone)
    assert cases[: len(alone)] == [[*case, f"{_V}=10"] for case in alone]


# -- derived, defaults, relations ---------------------------------------------------


def test_a_derived_key_is_worked_out_per_combination() -> None:
    cases = expand_sweep(_ccrs(derived={_G: f"{_V} / 2 + 1"}), None)
    assert [_value(case, _G) for case in cases[::3]] == ["6", "11", "16"]


def test_a_derived_key_reads_the_defaults_and_earlier_derived_keys() -> None:
    sweep = _ccrs(
        derived={_G: "scenario.params.base + 1", "scenario.params.h": f"{_G} * 2"},
        defaults={"scenario.params.base": 4},
    )
    case = expand_sweep(sweep, None)[0]
    assert _value(case, _G) == "5" and _value(case, "scenario.params.h") == "10"


def test_the_config_wins_over_a_default() -> None:
    sweep = _ccrs(
        derived={_G: "scenario.params.base + 1"}, defaults={"scenario.params.base": 4}
    )
    case = expand_sweep(
        sweep, None, config_value=lambda key: 9 if key.endswith("base") else None
    )[0]
    assert _value(case, _G) == "10"


@pytest.mark.parametrize(
    ("derived", "message"),
    [
        ({_V: "1"}, "is in sweep.constraints too"),
        ({_G: "scenario.gap_m"}, "reads scenario.gap_m, which is drawn"),
        ({_G: "scenario.params.h", "scenario.params.h": "1"}, "derived after it"),
        ({_G: "1 <"}, "does not parse"),
        ({_G: f"{_V} > 1"}, "where a number is expected"),
    ],
)
def test_a_bad_derived_key_is_refused_before_anything_is_expanded(
    derived: dict[str, str], message: str
) -> None:
    sweep = _ccrs(derived=derived)
    sweep["constraints"]["scenario.gap_m"] = [{"type": "uniform", "low": 1, "high": 2}]
    with pytest.raises(ValueError, match=message):
        check_constraint_keys(sweep)


def test_a_derived_key_nothing_holds_a_value_for_is_refused() -> None:
    with pytest.raises(ValueError, match="reads scenario.params.nope, which no case"):
        expand_sweep(_ccrs(derived={_G: "scenario.params.nope"}), None)


def test_a_derived_division_by_zero_is_refused_naming_it() -> None:
    with pytest.raises(
        ValueError, match=r"sweep.derived.scenario.params.gvt_speed_kmh"
    ):
        expand_sweep(_ccrs(derived={_G: f"1 / ({_V} - 10)"}), None)


def _config(key: str) -> Any:
    return {"scenario.flag": True, "scenario.name": "a"}.get(key)


@pytest.mark.parametrize(
    ("term", "message"),
    [
        # A bool is not read as 1 or 0 (#3828), as sweep.relations refuse it.
        (f"{_V} * scenario.flag", r"'\*' takes a number, but scenario.flag is a bool"),
        ("scenario.flag", r"'scenario.flag' is a bool, where a number is expected"),
        (
            "min(scenario.name, 1)",
            r"min\(\) takes a number, but scenario.name is a string",
        ),
    ],
)
def test_a_derived_term_reading_a_bool_or_a_string_is_refused(
    term: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        expand_sweep(_ccrs(derived={_G: term}), None, config_value=_config)


def test_a_derived_term_is_refused_as_a_relation_on_the_same_keys_is() -> None:
    def refusal(**sweep: Any) -> str:
        with pytest.raises(ValueError) as caught:
            expand_sweep(_ccrs(**sweep), None, config_value=_config)
        return str(caught.value).split(": ", 1)[1]

    assert refusal(derived={_G: f"{_V} * scenario.flag"}) == refusal(
        relations=[f"{_V} * scenario.flag > 5"]
    )


def test_a_numeric_derived_term_reads_a_numeric_config_value() -> None:
    cases = expand_sweep(
        _ccrs(derived={_G: f"{_V} * scenario.k"}),
        None,
        config_value=lambda key: 2 if key == "scenario.k" else None,
    )
    assert [_value(case, _G) for case in cases[::3]] == ["20", "40", "60"]


def test_relations_filter_the_enumerated_combinations() -> None:
    sweep = _ccrs(relations=[f"{_V} >= 20 or {_O} == 0"])
    cases = expand_sweep(sweep, None)
    assert len(cases) == 7
    assert [f"{_V}=10", f"{_O}=0"] in cases


def test_a_relation_reads_a_derived_key_and_a_default() -> None:
    sweep = _ccrs(
        derived={_G: f"{_V} * 2"},
        defaults={"scenario.params.cap": 40},
        relations=[f"{_G} <= scenario.params.cap"],
    )
    assert {_value(case, _V) for case in expand_sweep(sweep, None)} == {"10", "20"}


@pytest.mark.parametrize(
    "override", ["scenario.params.cap=null", "~scenario.params.cap"]
)
def test_an_override_to_null_leaves_a_relation_to_the_default(override: str) -> None:
    # A null config key reads sweep.defaults (the document's default); a
    # run override setting it to null, or deleting it, does the same.
    sweep = _ccrs(
        defaults={"scenario.params.cap": 20}, relations=[f"{_V} <= scenario.params.cap"]
    )
    cases = expand_sweep(sweep, None, [override])
    assert {_value(case, _V) for case in cases} == {"10", "20"}


@pytest.mark.parametrize("value", ["inf", "[30]"])
def test_an_override_no_relation_can_read_is_refused_despite_a_default(
    value: str,
) -> None:
    sweep = _ccrs(
        defaults={"scenario.params.cap": 20}, relations=[f"{_V} <= scenario.params.cap"]
    )
    with pytest.raises(ValueError, match="names scenario.params.cap, which is neither"):
        expand_sweep(sweep, None, [f"scenario.params.cap={value}"])


def test_an_override_to_null_leaves_a_drawn_relation_to_the_default() -> None:
    sweep = {
        "constraints": {"scenario.gap_m": [{"type": "uniform", "low": 1, "high": 9}]},
        "defaults": {"scenario.params.cap": 3},
        "relations": ["scenario.gap_m <= scenario.params.cap"],
        "samples": 5,
    }
    cases = expand_sweep(sweep, None, ["scenario.params.cap=null"])
    assert len(cases) == 5
    assert all(float(_value(case, "scenario.gap_m")) <= 3 for case in cases)


def test_an_override_to_null_leaves_a_tag_to_the_default() -> None:
    sweep = _ccrs(
        defaults={"scenario.params.cap": 20},
        tags={"slow": f"{_V} <= scenario.params.cap"},
        case_tags_filter=["slow"],
    )
    cases = expand_sweep(sweep, None, ["scenario.params.cap=null"])
    assert {_value(case, _V) for case in cases} == {"10", "20"}


def test_an_override_may_not_set_a_key_the_grid_sets() -> None:
    with pytest.raises(ValueError, match="the sweep's grid sets"):
        expand_sweep(_ccrs(), None, [f"{_V}=50"])


# -- tags ------------------------------------------------------------------------

_TAGS = {
    "standard": f"{_O} >= 0 and {_O} <= 100",
    "extended": f"{_O} < 0 or {_O} > 100",
    "fast": f"{_V} >= 30",
}


def test_every_case_carries_the_tags_that_hold_for_it() -> None:
    cases = expand_sweep(_ccrs(tags=_TAGS), None)
    assert _value(cases[0], "scenario.case_tags") == "[extended]"
    assert _value(cases[1], "scenario.case_tags") == "[standard]"
    assert _value(cases[-1], "scenario.case_tags") == "[extended,fast]"


def test_the_tag_filter_keeps_the_cases_with_one_of_its_tags() -> None:
    cases = expand_sweep(_ccrs(tags=_TAGS, case_tags_filter=["standard"]), None)
    assert [_value(case, _O) for case in cases] == ["0", "0", "0"]
    both = expand_sweep(_ccrs(tags=_TAGS, case_tags_filter=["standard", "fast"]), None)
    assert len(both) == 5


def test_case_index_counts_the_cases_the_filter_kept() -> None:
    cases = expand_sweep(
        _ccrs(tags=_TAGS, case_tags_filter=["standard"], case_index=2), None
    )
    assert cases == [[f"{_V}=30", f"{_O}=0", "scenario.case_tags=[standard,fast]"]]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"tags": {"Bad": "1 < 2"}}, "a tag's name is lowercase"),
        ({"tags": {"t": "1 +"}}, "does not parse"),
        ({"tags": _TAGS, "case_tags_filter": ["nope"]}, "names nope, which sweep.tags"),
        ({"case_tags_filter": "standard"}, "names standard"),
        ({"tags": "x"}, "sweep.tags must be a mapping"),
    ],
)
def test_bad_tags_are_refused_before_anything_is_expanded(
    extra: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        check_constraint_keys(_ccrs(**extra))


@pytest.mark.parametrize(
    "name", ["null", "true", "false", "inf", "nan", "0", "1e3", "1_000"]
)
def test_a_tag_hydra_reads_as_no_string_is_refused(name: str) -> None:
    # Written unquoted, scenario.case_tags=[null,true,1e3] would run as
    # 'None', 'True', '1000.0', and ++sweep.case_tags_filter=[true] would
    # name a tag 'True' the sweep does not define (#3410).
    with pytest.raises(ValueError, match=f"sweep.tags.{name}: Hydra reads"):
        check_constraint_keys(_ccrs(tags={name: f"{_V} > 0"}))


@pytest.mark.parametrize("name", ["01", "e3", "nan_x", "true_case", "1e", "x1_000"])
def test_a_tag_is_read_back_as_written(name: str) -> None:
    from hydra.core.override_parser.overrides_parser import OverridesParser

    cases = expand_sweep(_ccrs(tags={name: f"{_V} > 0"}), None)
    parser = OverridesParser.create()
    written = _value(cases[0], "scenario.case_tags")
    assert parser.parse_override(f"k={written}").value() == [name]
    kept = parser.parse_override(f"++sweep.case_tags_filter=[{name}]").value()
    filtered = expand_sweep(
        _ccrs(tags={name: f"{_V} > 0"}, case_tags_filter=kept), None
    )
    assert len(filtered) == len(cases)


def test_a_filter_keeping_nothing_is_refused() -> None:
    sweep = _ccrs(tags={"slow": f"{_V} < 0"}, case_tags_filter=["slow"])
    with pytest.raises(ValueError, match="keeps none of the sweep's 9 case"):
        expand_sweep(sweep, None)


# -- an element of a list the case holds (#4607) ---------------------------------

_ENDS = "scenario.route.segment_ends"
_CASE_ENDS = f"{_ENDS}=[42.2,60.0]"


def _ends_config(*ends: float) -> Any:
    """A config lookup whose own segment ends are *ends*, not the case's."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import config_lookup

    return config_lookup(
        OmegaConf.create({"scenario": {"route": {"segment_ends": list(ends)}}})
    )


def _v_sweep(**extra: Any) -> dict[str, Any]:
    return {"constraints": {_V: _values(10, 20)}, **extra}


def test_a_tag_reads_an_element_of_the_list_the_case_overrides() -> None:
    """``key[i]`` reads the case's override of the list, with no config, as
    ``sweep.relations`` read it."""
    sweep = _v_sweep(tags={"long": f"{_ENDS}[0] > 40"})
    cases = expand_sweep(sweep, None, [_CASE_ENDS], scenario="s")
    assert [_value(case, "scenario.case_tags") for case in cases] == ["[long]"] * 2


def test_a_tag_reads_the_case_s_element_not_the_config_s() -> None:
    sweep = _v_sweep(tags={"long": f"{_ENDS}[0] > 40"})
    look = _ends_config(5.0, 9.0)
    cases = expand_sweep(sweep, None, [_CASE_ENDS], scenario="s", config_value=look)
    assert [_value(case, "scenario.case_tags") for case in cases] == ["[long]"] * 2
    # An element the case does not override reads the config's list.
    cases = expand_sweep(sweep, None, scenario="s", config_value=look)
    assert [_value(case, "scenario.case_tags") for case in cases] == ["[]"] * 2


def test_the_tag_filter_keeps_by_the_case_s_element() -> None:
    look = _ends_config(5.0, 9.0)
    kept = _v_sweep(tags={"long": f"{_ENDS}[0] > 40"}, case_tags_filter=["long"])
    cases = expand_sweep(kept, None, [_CASE_ENDS], scenario="s", config_value=look)
    assert [_value(case, _V) for case in cases] == ["10", "20"]
    dropped = _v_sweep(
        tags={"long": f"{_ENDS}[0] > 40", "short": f"{_ENDS}[0] <= 40"},
        case_tags_filter=["short"],
    )
    with pytest.raises(ValueError, match="keeps none of the sweep's 2 case"):
        expand_sweep(dropped, None, [_CASE_ENDS], scenario="s", config_value=look)


@pytest.mark.parametrize("look", [None, _ends_config(5.0, 9.0)])
def test_a_derived_term_reads_the_case_s_element(look: Any) -> None:
    sweep = _v_sweep(derived={"scenario.params.gap_m": f"{_ENDS}[0] - 10"})
    cases = expand_sweep(sweep, None, [_CASE_ENDS], scenario="s", config_value=look)
    assert [_value(case, "scenario.params.gap_m") for case in cases] == ["32.2"] * 2


def test_a_tag_or_derived_term_reads_an_interpolated_element_of_the_case() -> None:
    """An element the config interpolates reads as the case's run resolves
    it, as ``sweep.relations`` read it (#4567)."""
    from autoware_carla_scenario.sweeper.expand import config_lookup

    look = config_lookup(_element_config())
    sweep = {
        "constraints": {"scenario.road_m": _values(50, 80)},
        "tags": {"long": "scenario.ends[0] >= 70"},
        "derived": {"scenario.gap_m": "scenario.ends[0] - 10"},
    }
    cases = expand_sweep(sweep, None, scenario="s", config_value=look)
    assert [_value(case, "scenario.case_tags") for case in cases] == ["[]", "[long]"]
    assert [_value(case, "scenario.gap_m") for case in cases] == ["40", "70"]


@pytest.mark.parametrize("look", [None, _ends_config(5.0, 9.0, 11.0)])
def test_an_element_past_the_case_s_list_is_refused_naming_the_reader(
    look: Any,
) -> None:
    """The case's list has two ends: the config's third is not the case's."""
    tag = _v_sweep(tags={"long": f"{_ENDS}[2] > 40"})
    with pytest.raises(
        ValueError, match=rf"sweep\.tags\.long reads {re.escape(_ENDS)}\[2\], which"
    ):
        expand_sweep(tag, None, [_CASE_ENDS], scenario="s", config_value=look)
    derived = _v_sweep(derived={"scenario.params.gap_m": f"{_ENDS}[2] - 10"})
    with pytest.raises(
        ValueError, match=r"sweep\.derived\.scenario\.params\.gap_m reads "
    ):
        expand_sweep(derived, None, [_CASE_ENDS], scenario="s", config_value=look)


# -- the relations' helpers --------------------------------------------------------


def test_a_term_is_a_number_of_its_keys() -> None:
    term = parse_term("a.b / 2 + max(c, 1)", "t")
    assert term.keys == frozenset({"a.b", "c"})
    assert term.value({"a.b": 4, "c": 3}) == 5.0
    with pytest.raises(ValueError, match="divides by zero"):
        parse_term("1 / a", "t").value({"a": 0})


def test_rename_keys_qualifies_bare_names() -> None:
    renamed = rename_keys("v >= 20 or abs(o) == 0", {"v": _V, "o": _O})
    assert renamed == f"{_V} >= 20 or abs({_O}) == 0"


# -- keys the cases set after the grid (#2919) ---------------------------------------


def _stop_line_sweep(**constraints: Any) -> dict[str, Any]:
    return {
        "constraints": {
            "ego.spawn_lanelet_id": [{"type": "has_traffic_light_stop_line"}],
            **constraints,
        },
        "bindings": {"ego.spawn_s": {"type": "stop_line_offset", "offset": 15.0}},
    }


def test_a_grid_key_a_binding_sets_is_refused() -> None:
    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    with pytest.raises(
        ValueError,
        match=r"grid sets ego\.spawn_s .*but the lanelet cases \(their target key",
    ):
        expand_sweep(_stop_line_sweep(**{"ego.spawn_s": _values(5, 10)}), lanelet_map)
    sweep = {**_stop_line_sweep(**{_V: _values(10)}), "derived": {"ego.spawn_s": _V}}
    with pytest.raises(ValueError, match=r"grid sets ego\.spawn_s "):
        expand_sweep(sweep, lanelet_map)


def test_a_derived_key_may_not_read_a_key_a_binding_sets() -> None:
    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    sweep = {
        **_stop_line_sweep(**{_V: _values(10)}),
        "derived": {"npc.s": f"ego.spawn_s + {_V}"},
    }
    with pytest.raises(
        ValueError, match=r"sweep\.derived reads ego\.spawn_s, which the lanelet cases"
    ):
        expand_sweep(sweep, lanelet_map, [], config_value={"ego.spawn_s": 0.0}.get)


def test_a_grid_key_or_derived_read_a_route_match_sets_is_refused() -> None:
    from autoware_carla_scenario.sweeper.expand import (
        _refuse_case_set_grid_keys,
        check_constraint_keys,
    )
    from autoware_carla_scenario.sweeper.grid import parse_grid as _parse

    def parse_grid(sweep: dict[str, Any]) -> Any:
        return _parse(sweep, check_constraint_keys(sweep)[1])

    match = [["ego.spawn_lanelet_id=100", "ego.spawn_s=3.0"]]
    grid = parse_grid({"constraints": {"ego.spawn_s": _values(1, 2)}})
    with pytest.raises(ValueError, match=r"grid sets ego\.spawn_s .*the route's"):
        _refuse_case_set_grid_keys(grid, match, "the route's matches")
    grid = parse_grid(
        {"constraints": {_V: _values(1)}, "derived": {_G: f"ego.spawn_s + {_V}"}}
    )
    with pytest.raises(ValueError, match=r"sweep\.derived reads ego\.spawn_s"):
        _refuse_case_set_grid_keys(grid, match, "the route's matches")
    # A grid over keys no match sets passes.
    _refuse_case_set_grid_keys(
        parse_grid({"constraints": {_V: _values(1)}}), match, "the route's matches"
    )


def test_a_derived_term_reading_an_element_of_a_case_set_list_is_refused() -> None:
    """An element key of a list the route's matches set is refused as its
    list key is: the term would read the config's list (#4610)."""
    from autoware_carla_scenario.sweeper.expand import (
        _refuse_case_set_grid_keys,
        check_constraint_keys,
    )
    from autoware_carla_scenario.sweeper.grid import parse_grid as _parse

    def parse_grid(sweep: dict[str, Any]) -> Any:
        return _parse(sweep, check_constraint_keys(sweep)[1])

    match = [["ego.spawn_lanelet_id=100", "scenario.route.segment_ends=[60.0,80.0]"]]
    grid = parse_grid(
        {"constraints": {_V: _values(1)}, "derived": {_G: f"{_ENDS}[0] - 1"}}
    )
    with pytest.raises(
        ValueError,
        match=r"sweep\.derived reads scenario\.route\.segment_ends\[0\], which "
        r"the route's matches set",
    ):
        _refuse_case_set_grid_keys(
            grid, match, "the route's matches", _ends_config(5.0, 9.0)
        )
    # An element of a list no match sets passes.
    _refuse_case_set_grid_keys(
        grid, [["ego.spawn_lanelet_id=100"]], "the route's matches", _ends_config(5.0)
    )


def test_a_derived_element_of_an_argued_list_is_not_refused_as_interpolated() -> None:
    """An element of a list an argument sets reads the argument's list, not
    the config's interpolation from a key the cases set (#4610)."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import (
        _refuse_case_set_grid_keys,
        check_constraint_keys,
        config_lookup,
    )
    from autoware_carla_scenario.sweeper.grid import parse_grid as _parse

    sweep = {"constraints": {_V: _values(1)}, "derived": {_G: "scenario.ends[0] + 1"}}
    grid = _parse(sweep, check_constraint_keys(sweep)[1])
    look = config_lookup(
        OmegaConf.create(
            {"ego": {"spawn_s": 0.0}, "scenario": {"ends": ["${ego.spawn_s}", 5.0]}}
        )
    )
    match = [["ego.spawn_lanelet_id=100", "ego.spawn_s=3.0"]]
    with pytest.raises(ValueError, match=r"interpolates from ego\.spawn_s"):
        _refuse_case_set_grid_keys(grid, match, "the route's matches", look)
    _refuse_case_set_grid_keys(
        grid, match, "the route's matches", look, ["scenario.ends=[1.0,2.0]"]
    )


def test_a_grid_key_or_derived_read_the_odd_sample_sets_is_refused() -> None:
    """An ODD control's key would be set twice, the ODD's value winning."""
    from autoware_carla_scenario.measures import VEHICLE_AHEAD_GAP_M
    from autoware_carla_scenario.odd import (
        OddAttribute,
        OddDefinition,
        scenario_measure,
    )

    gap = OddAttribute(
        "dynamic.lead_gap",
        scenario_measure(VEHICLE_AHEAD_GAP_M),
        unit="m",
        buckets=[0, 10, 20, 30, 50],
    )
    odd = OddDefinition("gap", [gap])
    key = "scenario.npc_gap_m"
    controls = {VEHICLE_AHEAD_GAP_M: {"key": key, "range": [6.0, 30.0]}}
    sweep = {"constraints": {key: _values(5, 40)}, "odd_sample": {"count": 2}}
    with pytest.raises(
        ValueError, match=r"grid sets scenario\.npc_gap_m .*but the ODD sample"
    ):
        expand_sweep(sweep, None, odd=odd, controls=controls)
    sweep = {
        "constraints": {_V: _values(10, 20)},
        "derived": {_G: f"{key} + {_V}"},
        "odd_sample": {"count": 2},
    }
    with pytest.raises(
        ValueError, match=r"sweep\.derived reads scenario\.npc_gap_m, which the ODD"
    ):
        expand_sweep(sweep, None, odd=odd, controls=controls, config_value={key: 0}.get)
    # A grid over keys the ODD sample does not set passes.
    sweep = {"constraints": {_V: _values(10, 20)}, "odd_sample": {"count": 2}}
    assert len(expand_sweep(sweep, None, odd=odd, controls=controls)) == 2


def _odd_pairs(keys: list[str], count: int) -> list[tuple[tuple[str, ...], str]]:
    """Each case of a grid over *keys* (each 1 or 2) with *count* ODD
    samples (seed 1), in run order: its grid overrides, sorted, and its
    ``++odd_case``."""
    sweep = {
        "constraints": {key: _values(1, 2) for key in keys},
        "odd_sample": {"count": count, "seed": 1},
    }
    return [
        (
            tuple(sorted(o for o in case if o.split("=")[0] in keys)),
            next(o for o in case if o.startswith("++odd_case=")),
        )
        for case in expand_sweep(sweep, None)
    ]


@pytest.mark.parametrize("count", [4, 3, 6])
def test_swapping_grid_keys_keeps_each_combination_s_odd_sample(count: int) -> None:
    """A combination gets the same ODD sample whatever order the grid's keys
    are written in (#4623); the cases run in the grid's own order."""
    a, b = "scenario.a", "scenario.b"
    ab, ba = _odd_pairs([a, b], count), _odd_pairs([b, a], count)
    assert sorted(ab) == sorted(ba)
    assert len({odd for _, odd in ab}) == count

    # The grid's order, its first key varying slowest, round by round; a
    # last round short of a sample for each runs the first in the canonical
    # order (a first), in the grid's order.
    def combos(*order: tuple[int, int]) -> list[tuple[str, str]]:
        return [(f"{a}={x}", f"{b}={y}") for x, y in order]

    a_first = combos((1, 1), (1, 2), (2, 1), (2, 2))
    b_first = combos((1, 1), (2, 1), (1, 2), (2, 2))
    if count == 4:
        assert [c for c, _ in ab] == a_first
        assert [c for c, _ in ba] == b_first
    elif count == 3:
        assert [c for c, _ in ab] == a_first[:3]
        assert [c for c, _ in ba] == combos((1, 1), (2, 1), (1, 2))
    else:
        assert [c for c, _ in ab] == a_first + a_first[:2]
        assert [c for c, _ in ba] == b_first + combos((1, 1), (1, 2))


def test_the_canonical_order_sorts_numbers_by_value_then_text() -> None:
    from autoware_carla_scenario.sweeper.expand import _canonical_order

    cases = [
        ["scenario.b=10", "scenario.a=x"],
        ["scenario.a=x", "scenario.b=9"],
        ["scenario.b=nan", "scenario.a=x"],
        ["scenario.a=10"],
    ]
    assert _canonical_order(cases) == [3, 1, 0, 2]


def test_a_route_case_is_on_its_spawn_not_a_grid_lanelet_key() -> None:
    from autoware_carla_scenario.sweeper.case_choice import case_lanelet

    assert (
        case_lanelet(["scenario.params.npc_lanelet_id=5", "ego.spawn_lanelet_id=100"])
        == 100
    )
    assert (
        case_lanelet(
            ["scenario.params.stop_lanelet_id=2.5", "ego.spawn_lanelet_id=100"]
        )
        == 100
    )
    # Without a spawn, the first *lanelet_id override, as before.
    assert case_lanelet(["npc.lanelet_id=7", "other.lanelet_id=8"]) == 7
    assert case_lanelet(["npc.lanelet_id=x"]) is None
    assert case_lanelet(["ego.spawn_s=1.0"]) is None


# -- a key the config interpolates (#4481) ---------------------------------------

_EGO = "scenario.ego_speed_kmh"
_LEAD = "scenario.lead_speed_kmh"


def _interpolated_config(**sweep: Any) -> Any:
    """A config whose lead speed is interpolated from the ego speed, which
    the sweep enumerates (the issue's)."""
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "seed": 1,
            "scenario": {
                "name": "s",
                "case_tags": [],
                "ego_speed_kmh": 10,
                "lead_speed_kmh": "${scenario.ego_speed_kmh}",
            },
            "sweep": {"constraints": {_EGO: _values(10, 40)}, **sweep},
        }
    )


def test_a_tag_reads_an_interpolated_key_as_the_case_runs_it() -> None:
    from autoware_carla_scenario.sweeper.expand import expand_config

    cfg = _interpolated_config(tags={"fast_lead": f"{_LEAD} >= 30"})
    assert expand_config(cfg) == [
        [f"{_EGO}=10", "scenario.case_tags=[]"],
        [f"{_EGO}=40", "scenario.case_tags=[fast_lead]"],
    ]


def test_a_relation_reads_an_interpolated_key_as_the_case_runs_it() -> None:
    from autoware_carla_scenario.sweeper.expand import expand_config

    cfg = _interpolated_config(relations=[f"{_LEAD} >= 30"])
    assert expand_config(cfg) == [[f"{_EGO}=40"]]


def test_a_derived_term_reads_an_interpolated_key_as_the_case_runs_it() -> None:
    from autoware_carla_scenario.sweeper.expand import expand_config

    cfg = _interpolated_config(derived={"scenario.gap_m": f"{_LEAD} / 3.6 * 2"})
    assert expand_config(cfg) == [
        [f"{_EGO}=10", "scenario.gap_m=5.555555556"],
        [f"{_EGO}=40", "scenario.gap_m=22.222222222"],
    ]


def test_a_derived_term_reads_one_interpolated_from_an_earlier_derived_key() -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import config_lookup

    cfg = OmegaConf.create({"a": {"lead": "${a.base}", "base": 0}})
    sweep = {
        "constraints": {_V: _values(10, 20)},
        "derived": {"a.base": f"{_V} * 2", "a.gap": "a.lead + 1"},
    }
    cases = expand_sweep(sweep, None, config_value=config_lookup(cfg))
    assert [_value(c, "a.gap") for c in cases] == ["21", "41"]
    # From a later derived key, its value is not yet the combination's.
    sweep["derived"] = {"a.gap": "a.lead + 1", "a.base": f"{_V} * 2"}
    with pytest.raises(
        ValueError,
        match=r"sweep\.derived\.a\.gap reads a\.lead, which the config "
        r"interpolates from a\.base",
    ):
        expand_sweep(sweep, None, config_value=config_lookup(cfg))


def test_a_tag_reads_an_interpolated_key_a_distribution_draws_for() -> None:
    from autoware_carla_scenario.sweeper.expand import expand_config

    cfg = _interpolated_config(tags={"fast_lead": f"{_LEAD} >= 30"})
    cfg.sweep.constraints = {_EGO: [{"type": "uniform", "low": 0, "high": 60}]}
    cfg.sweep.samples = 20
    cases = expand_config(cfg)
    assert cases == expand_config(cfg)  # deterministic
    for case in cases:
        fast = float(_value(case, _EGO)) >= 30
        assert _value(case, "scenario.case_tags") == ("[fast_lead]" if fast else "[]")
    assert {_value(c, "scenario.case_tags") for c in cases} == {"[]", "[fast_lead]"}


@pytest.mark.parametrize(
    ("section", "reader"),
    [
        ({"relations": [f"{_LEAD} >= 30"]}, r"sweep\.relations"),
        ({"derived": {"scenario.gap_m": f"{_LEAD} * 2"}}, r"sweep\.derived\.\S+"),
    ],
)
def test_reading_a_key_interpolated_from_a_drawn_one_is_refused(
    section: dict[str, Any], reader: str
) -> None:
    """Relations and derived terms are read before the draws: such a key
    would read the config's value."""
    from autoware_carla_scenario.sweeper.expand import expand_config

    cfg = _interpolated_config(**section)
    cfg.sweep.constraints = {_EGO: [{"type": "uniform", "low": 0, "high": 60}]}
    with pytest.raises(
        ValueError,
        match=rf"{reader} reads scenario\.lead_speed_kmh, which the config "
        r"interpolates from scenario\.ego_speed_kmh",
    ):
        expand_config(cfg)


def test_a_derived_term_reads_an_element_of_a_list_an_argument_sets() -> None:
    """An element of a list an argument sets reads the argument's value,
    though the config interpolates it from a drawn key: nothing is refused
    (#4607)."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import config_lookup

    cfg = OmegaConf.create(
        {"scenario": {"speed": 10, "drawn_ends": ["${scenario.speed}", 1]}}
    )
    sweep = {
        "constraints": {
            "scenario.road_m": _values(50, 80),
            "scenario.speed": [{"type": "uniform", "low": 0, "high": 60}],
        },
        "derived": {"scenario.gap_m": "scenario.drawn_ends[0] - 10"},
    }
    cases = expand_sweep(
        sweep,
        None,
        ["scenario.drawn_ends=[40,1]"],
        scenario="s",
        config_value=config_lookup(cfg),
    )
    assert [_value(case, "scenario.gap_m") for case in cases] == ["30", "30"]


def test_a_derived_read_interpolated_from_an_odd_sample_key_is_refused() -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.measures import VEHICLE_AHEAD_GAP_M
    from autoware_carla_scenario.odd import (
        OddAttribute,
        OddDefinition,
        scenario_measure,
    )
    from autoware_carla_scenario.sweeper.expand import config_lookup

    gap = OddAttribute(
        "dynamic.lead_gap",
        scenario_measure(VEHICLE_AHEAD_GAP_M),
        unit="m",
        buckets=[0, 10, 20, 30, 50],
    )
    odd = OddDefinition("gap", [gap])
    key = "scenario.npc_gap_m"
    controls = {VEHICLE_AHEAD_GAP_M: {"key": key, "range": [6.0, 30.0]}}
    cfg = OmegaConf.create({"scenario": {"npc_gap_m": 0, "gap": "${" + key + "}"}})
    sweep = {
        "constraints": {_V: _values(10, 20)},
        "derived": {_G: f"scenario.gap + {_V}"},
        "odd_sample": {"count": 2},
    }
    with pytest.raises(
        ValueError,
        match=r"sweep\.derived reads scenario\.gap, which the config "
        r"interpolates from scenario\.npc_gap_m, which the ODD sample",
    ):
        expand_sweep(
            sweep, None, odd=odd, controls=controls, config_value=config_lookup(cfg)
        )
    # A relation reads the ODD sample's value: it is in the case already.
    del sweep["derived"]
    sweep["tags"] = {"near": "scenario.gap < 100"}
    sweep["relations"] = ["scenario.gap >= 6"]
    cases = expand_sweep(
        sweep, None, odd=odd, controls=controls, config_value=config_lookup(cfg)
    )
    assert cases and all(_value(c, "scenario.case_tags") == "[near]" for c in cases)


def test_a_case_override_is_applied_as_hydra_applies_it() -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import config_lookup

    cfg = OmegaConf.create(
        {
            "a": {"x": 1, "y": "${a.x}", "z": "${oc.select:a.new,7}", "s": "v${a.x}"},
            "g": {"k": 1},
            "gk": "${g.k}",
        }
    )
    OmegaConf.set_readonly(cfg, True)
    look = config_lookup(cfg)
    assert look.interpolated("a.y") and not look.interpolated("a.x")
    assert look.under(["a.x=5"])("a.y") == 5
    assert look.under(["a.x=5"])("a.s") == "v5"
    assert look.under(["++a.new=3"])("a.z") == 3
    assert look.under(["+a.new=4"])("a.z") == 4
    assert look.under(["a.x=null"])("a.y") is None
    assert look.under(["~a.x"])("a.y") is None  # does not resolve
    # A config group's selection sets none of the group's keys.
    assert look.under(["g=other"])("gk") == 1
    # The config itself is left as it was.
    assert look("a.y") == 1 and cfg.a.x == 1


def test_a_sweep_over_no_interpolated_key_expands_as_before() -> None:
    """The config read as a plain function (as before #4481) and as a
    lookup give the very same cases, draws included."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import config_lookup

    cfg = OmegaConf.create(
        {"scenario": {"lead_speed_kmh": 25, "gap": "${scenario.lead_speed_kmh}"}}
    )
    sweep = {
        "constraints": {
            _EGO: _values(10, 40),
            "scenario.npc_speed_kmh": [{"type": "uniform", "low": 0, "high": 60}],
        },
        "derived": {"scenario.gap_m": f"{_LEAD} / 3.6 * 2 + {_EGO}"},
        "relations": [f"scenario.npc_speed_kmh <= {_LEAD} + {_EGO}"],
        "tags": {"fast_lead": f"{_LEAD} + scenario.npc_speed_kmh >= 50"},
        "samples": 5,
    }

    def plain(key: str) -> Any:
        return OmegaConf.select(cfg, key, default=None)

    expected = expand_sweep(sweep, None, config_value=plain)
    assert expand_sweep(sweep, None, config_value=config_lookup(cfg)) == expected
    assert len(expected) == 10


def _element_config() -> Any:
    """A config holding a list element interpolated from the road length,
    as a scalar key is (#4567)."""
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "scenario": {
                "road_m": 50,
                "end_m": "${scenario.road_m}",
                "ends": ["${scenario.road_m}", 500],
                "gap_m": 10,
            }
        }
    )


@pytest.mark.parametrize("key", ["scenario.end_m", "scenario.ends[0]"])
def test_a_relation_reads_an_interpolated_element_as_the_case_runs_it(
    key: str,
) -> None:
    """A list element reads the case's resolved value, as a scalar key does."""
    from autoware_carla_scenario.sweeper.expand import config_lookup

    road = {"scenario.road_m": _values(50, 80)}
    look = config_lookup(_element_config())
    for relation, kept in [(f"{key} <= 60", "50"), (f"{key} >= 70", "80")]:
        sweep = {"constraints": road, "relations": [relation]}
        cases = expand_sweep(sweep, None, scenario="s", config_value=look)
        assert cases == [[f"scenario.road_m={kept}"]]
    # An element the config does not interpolate reads as the config holds it.
    sweep = {"constraints": road, "relations": ["scenario.ends[1] >= 500"]}
    assert len(expand_sweep(sweep, None, scenario="s", config_value=look)) == 2


def test_an_element_of_an_interpolated_list_reads_the_case_value() -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import config_lookup

    cfg = OmegaConf.create(
        {"scenario": {"road_m": 50, "base": ["${scenario.road_m}"], "ends": "${.base}"}}
    )
    look = config_lookup(cfg)
    assert look.interpolated("scenario.ends[0]")
    assert look.under(["scenario.road_m=80"])("scenario.ends[0]") == 80
    sweep = {
        "constraints": {"scenario.road_m": _values(50, 80)},
        "relations": ["scenario.ends[0] >= 70"],
    }
    cases = expand_sweep(sweep, None, scenario="s", config_value=look)
    assert cases == [["scenario.road_m=80"]]


@pytest.mark.parametrize("key", ["scenario.end_m", "scenario.ends[0]"])
def test_a_relation_reading_an_element_interpolated_from_a_drawn_key_is_refused(
    key: str,
) -> None:
    from autoware_carla_scenario.sweeper.expand import config_lookup

    uniform = [{"type": "uniform", "low": 20, "high": 30}]
    sweep = {
        "constraints": {
            "scenario.road_m": uniform,
            "scenario.gap_m": [{"type": "uniform", "low": 0, "high": 100}],
        },
        "relations": [f"scenario.gap_m < {key}"],
        "samples": 3,
    }
    with pytest.raises(
        ValueError,
        match=rf"sweep\.relations reads {re.escape(key)}, which the config "
        r"interpolates from scenario\.road_m, which a distribution draws",
    ):
        expand_sweep(
            sweep, None, scenario="s", config_value=config_lookup(_element_config())
        )


def test_reads_interpolation_reads_an_element_key() -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.interpolation import (
        dotted_key,
        reads_interpolation,
    )

    cfg = OmegaConf.create({"a": {"ends": ["${a.x}", 5], "m": {"0": "${a.x}"}, "x": 1}})
    assert dotted_key("a.ends[0]") == "a.ends.0"
    assert dotted_key("a.b[1][2]") == "a.b.1.2"
    assert dotted_key("a.b") == "a.b"
    assert reads_interpolation(cfg, "a.ends[0]")
    assert reads_interpolation(cfg, "a.ends.0")
    assert not reads_interpolation(cfg, "a.ends[1]")
    assert not reads_interpolation(cfg, "a.ends[9]")
    # An element index reads a list, not a mapping's key or a string.
    assert not reads_interpolation(cfg, "a.m[0]")


def test_a_relation_reads_a_key_the_case_sets_whatever_it_interpolates() -> None:
    """A key the grid enumerates reads the case's own value, though the
    config interpolates it from a drawn key: nothing is refused."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import expand_config

    cfg = OmegaConf.create(
        {
            "seed": 1,
            "scenario": {"name": "s", "a": 0, "b": "${scenario.a}"},
            "sweep": {
                "constraints": {
                    "scenario.a": [{"type": "uniform", "low": 0, "high": 10}],
                    "scenario.b": _values(1, 2),
                },
                "samples": 1,
                "relations": ["scenario.b >= 2"],
            },
        }
    )
    cases = expand_config(cfg)
    assert len(cases) == 1 and cases[0][0] == "scenario.b=2"
    assert 0 <= float(_value(cases[0], "scenario.a")) <= 10


def test_a_derived_read_of_a_grid_key_is_not_refused_for_its_interpolation() -> None:
    """The grid sets the key a derived term reads: the term reads that, not
    the config's interpolation of a key the lanelet cases set."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import (
        _refuse_case_set_grid_keys,
        check_constraint_keys,
        config_lookup,
    )
    from autoware_carla_scenario.sweeper.grid import parse_grid as _parse

    def parse_grid(sweep: dict[str, Any]) -> Any:
        return _parse(sweep, check_constraint_keys(sweep)[1])

    cfg = OmegaConf.create(
        {"scenario": {"b": "${npc.lanelet_id}", "c": "${npc.lanelet_id}"}}
    )
    look = config_lookup(cfg)
    sweep: dict[str, Any] = {
        "constraints": {"scenario.b": _values(1, 2)},
        "derived": {"scenario.g": "scenario.b * 2"},
    }
    cases = [["npc.lanelet_id=7"]]
    _refuse_case_set_grid_keys(parse_grid(sweep), cases, "the lanelet cases", look)
    # One the grid does not set is read from the config: refused.
    sweep["derived"] = {"scenario.g": "scenario.c * 2"}
    with pytest.raises(
        ValueError, match=r"reads scenario\.c, which the config interpolates from "
    ):
        _refuse_case_set_grid_keys(parse_grid(sweep), cases, "the lanelet cases", look)
    # Nor one an argument sets.
    _refuse_case_set_grid_keys(
        parse_grid(sweep), cases, "the lanelet cases", look, ["scenario.c=3"]
    )


@pytest.mark.parametrize(
    "lead",
    [
        "${oc.select:scenario.ego_speed_kmh,0}",
        "${scenario.via}",  # through another key
        "v${oc.select:.ego_speed_kmh}",  # relative, in a string
    ],
)
def test_an_interpolation_is_followed_through_resolvers_and_keys(lead: str) -> None:
    """The keys an interpolation reads, through a resolver's key argument and
    other keys: a relation reading one from a drawn key is refused, a tag
    reads the case's draw."""
    from autoware_carla_scenario.sweeper.expand import expand_config

    cfg = _interpolated_config(relations=[f"{_LEAD} != 'x'"])
    cfg.scenario.lead_speed_kmh = lead
    cfg.scenario.via = "${scenario.ego_speed_kmh}"
    cfg.sweep.constraints = {_EGO: [{"type": "uniform", "low": 0, "high": 60}]}
    with pytest.raises(
        ValueError,
        match=r"sweep\.relations reads scenario\.lead_speed_kmh, which the config "
        r"interpolates from scenario\.ego_speed_kmh",
    ):
        expand_config(cfg)
    del cfg.sweep.relations
    cfg.sweep.tags = {"same": f"{_LEAD} == {_EGO}"}
    if lead.startswith("v"):
        cfg.sweep.tags = {"same": f"{_LEAD} != ''"}
    cfg.sweep.samples = 4
    cases = expand_config(cfg)
    assert [_value(c, "scenario.case_tags") for c in cases] == ["[same]"] * 4


def test_a_dynamic_interpolation_read_for_a_case_is_refused() -> None:
    from autoware_carla_scenario.sweeper.expand import expand_config

    cfg = _interpolated_config(tags={"fast_lead": f"{_LEAD} >= 30"})
    cfg.scenario.which = "ego_speed_kmh"
    cfg.scenario.lead_speed_kmh = "${scenario.${scenario.which}}"
    with pytest.raises(ValueError, match=r"naming its key by another interpolation"):
        expand_config(cfg)


def test_an_interpolated_key_is_resolved_once_per_value_of_what_it_reads() -> None:
    """Cases that set the keys an interpolation reads alike share its value,
    and the config is never copied: a plain ``${key}`` chain reads the
    case's override itself, any other is resolved on a config of what it
    reads, once per value of that."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import config_lookup

    cfg = OmegaConf.create(
        {
            "a": {
                "x": 1,
                "y": "${a.via}",
                "via": "${a.x}",
                "z": "${oc.select:a.x,0}",
                "big": list(range(1000)),
            }
        }
    )
    look = config_lookup(cfg)
    built: list[Any] = []
    interpolations = look._interpolations
    original = interpolations._build

    def counted(nodes: Any, overrides: Any) -> Any:
        built.append(sorted(nodes))
        return original(nodes, overrides)

    interpolations._build = counted  # type: ignore[method-assign]
    for other in range(50):
        assert look.under(["a.x=5", f"b.z={other}"])("a.y") == 5
        assert look.under(["a.via=4", "a.x=5"])("a.y") == 4
    assert built == []
    for other in range(50):
        assert look.under(["a.x=5", f"b.z={other}"])("a.z") == 5
    assert look.under(["a.x=6"])("a.z") == 6
    assert built == [["a.x", "a.z"], ["a.x", "a.z"]]
