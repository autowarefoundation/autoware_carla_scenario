"""Sampling concrete scenarios from an ODD (:mod:`autoware_carla_scenario.odd.sampler`)."""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import OmegaConf

from autoware_carla_scenario.coverage.collector import COVERAGE_SCHEMA
from autoware_carla_scenario.coverage.report import load_and_merge
from autoware_carla_scenario.odd import (
    INTENSITY_LEVELS,
    OddAttribute,
    OddDefinition,
    OddDraws,
    OddKnob,
    OddModule,
    OddSampler,
    default_odd,
    illumination,
    knobs_from_mapping,
    module_holds,
    rain,
)
from autoware_carla_scenario.measures import VEHICLE_AHEAD_GAP_M
from autoware_carla_scenario.odd import scenario_measure
from autoware_carla_scenario.odd.probes import (
    illumination_level,
    intensity_level,
    time_of_day_level,
)
from autoware_carla_scenario.odd.controls import validate_controls
from autoware_carla_scenario.odd.sampler import (
    FLAKY_LIMITS,
    MAX_SAMPLE_COUNT,
    controls_from_mapping,
    check_sample_settings,
    decode_case,
    encode_case,
    sample_count,
    sample_coverage_paths,
    sample_draws,
    sample_flaky,
    sample_seed,
    sampler_from_config,
    search_from_config,
    weights_from_config,
)
from autoware_carla_scenario.seed import DEFAULT_SEED
from autoware_carla_scenario.sweeper.expand import (
    expand_config,
    _sweep_set_keys,
    expand_sweep,
    scenario_rules,
)
from autoware_carla_scenario.sweeper.grid import parse_grid

_EC = "environment_conditions.environment_conditions"
_RAINFALL = f"{_EC}.weather.rain.rainfall_rate"
_FOG = f"{_EC}.weather.fog.fog_visibility_range"
_TIME = f"{_EC}.illumination.time_of_day"
_WIND = f"{_EC}.weather.wind.wind_speed"
_CLOUD = f"{_EC}.illumination.cloudiness"
#: What a case drawn from the default ODD sets: its conditions, and the CARLA
#: weather that follows from them (the rules' effects).
_DEFAULT_SETTINGS = {
    "environment.rainfall_rate_mm_h",
    "environment.fog_visibility_range_m",
    "environment.time_of_day",
    "environment.wind_speed_kmh",
    "environment.cloud_cover",
    "environment.precipitation",
    "environment.cloudiness",
    "environment.precipitation_deposits",
    "environment.wetness",
    "environment.wind_intensity",
    "environment.fog_density",
    "environment.sun_altitude_angle",
    "environment.sun_azimuth_angle",
}


def _value(overrides: list[str], key: str) -> float:
    for override in overrides:
        name, _, value = override.partition("=")
        if name == key:
            return float(value)
    raise AssertionError(f"{key} not in {overrides}")


def _speed() -> OddAttribute:
    return OddAttribute(
        "dynamic.lead_speed", lambda world: None, unit="km/h", buckets=[0, 30, 60, 90]
    )


def _weather_odd() -> OddDefinition:
    """Rain and illumination, both settable through the built-in knobs."""
    return OddDefinition(
        "weather",
        [
            OddAttribute("environment.rain", rain, values=INTENSITY_LEVELS),
            OddAttribute(
                "environment.illumination",
                illumination,
                values=["day", "low_sun", "twilight", "night"],
            ),
        ],
    )


# ---------------------------------------------------------------------------
# What is drawn
# ---------------------------------------------------------------------------


def test_built_in_probes_need_no_knob() -> None:
    sampler = OddSampler(default_odd(), seed=3)

    assert sampler.attributes == [_RAINFALL, _WIND, _FOG, _TIME, _CLOUD]
    # And CARLA's weather follows from them, drawn with each case.
    assert sampler.effects == [
        "carla_precipitation",
        "carla_cloudiness",
        "carla_precipitation_deposits",
        "carla_wetness",
        "carla_wind_intensity",
        "carla_fog_density",
        "carla_sun_altitude",
        "carla_sun_azimuth",
    ]


def test_a_drawn_value_reads_back_as_its_bucket() -> None:
    """The conditions are written as drawn, and the sun the rules draw for a
    time of day reads back as it."""
    for case in OddSampler(default_odd(), seed=7).sample(50):
        assert _value(case.overrides, "environment.rainfall_rate_mm_h") == (
            pytest.approx(case.values[_RAINFALL])
        )
        assert (
            case.overrides.count(f"environment.time_of_day={case.buckets[_TIME]}") == 1
        )
        sun = _value(case.overrides, "environment.sun_altitude_angle")
        azimuth = _value(case.overrides, "environment.sun_azimuth_angle")
        assert time_of_day_level(sun, azimuth) == case.buckets[_TIME]
        assert case.quantities["carla_sun_altitude"] == pytest.approx(sun)


def test_carlas_own_levels_read_back_as_their_buckets() -> None:
    """An ODD of CARLA's fields: the knob's ranges are the probes' own
    levels, read backwards."""
    for case in OddSampler(_weather_odd(), seed=7).sample(50):
        precipitation = _value(case.overrides, "environment.precipitation")
        sun = _value(case.overrides, "environment.sun_altitude_angle")
        assert intensity_level(precipitation) == case.buckets["environment.rain"]
        assert illumination_level(sun) == case.buckets["environment.illumination"]


def test_the_cloud_cover_drawn_is_the_one_measured() -> None:
    """A case's cloud cover is what the ODD measures for it, rain or not
    (#1930): rain clouds CARLA's sky past the drawn label, which the run
    records as its own, as it does the rainfall rate."""
    from unittest.mock import MagicMock

    import typesafe_carla.carla as carla

    from autoware_carla_scenario.actions.environment import (
        forget_weather_conditions,
    )
    from autoware_carla_scenario.examples.run import add_environment
    from autoware_carla_scenario.odd import probes

    rendered_otherwise = 0
    for case in OddSampler(default_odd(), seed=7).sample(60):
        environment: dict[str, Any] = {}
        for override in case.overrides:
            name, _, value = override.partition("=")
            key = name.removeprefix("environment.")
            if key in ("time_of_day", "cloud_cover"):
                environment[key] = value
            else:
                environment[key] = float(value)
        registered: list = []
        add_environment(
            OmegaConf.create({"environment": environment}),
            SimpleNamespace(register_init=registered.append),  # type: ignore[arg-type]
        )
        (action,) = registered
        world = MagicMock()
        world.id = 100 + case.index
        world.get_weather.return_value = carla.WeatherParameters()
        forget_weather_conditions()
        probes.reset_probes()
        action.execute(world)
        drawn = case.buckets[_CLOUD]
        assert probes.cloud_cover(world) == drawn, case.overrides
        if probes.cloud_cover_level(environment["cloudiness"]) != drawn:
            rendered_otherwise += 1
    forget_weather_conditions()
    probes.reset_probes()
    # The rain does cloud the sky past the label in some of them.
    assert rendered_otherwise > 0


def test_the_same_seed_draws_the_same_cases() -> None:
    first = [c.overrides for c in OddSampler(default_odd(), seed=11).sample(10)]
    again = [c.overrides for c in OddSampler(default_odd(), seed=11).sample(10)]
    other = [c.overrides for c in OddSampler(default_odd(), seed=12).sample(10)]

    assert first == again
    assert first != other


def test_nothing_outside_the_odd_is_drawn() -> None:
    base = _weather_odd()
    rain_attr = base.attributes[0]
    odd = OddDefinition(
        "weather",
        base.attributes,
        [OddModule("no_storms", exclude_or=[rain_attr.is_in(["heavy"])])],
    )

    buckets = Counter(
        c.buckets["environment.rain"] for c in OddSampler(odd, seed=1).sample(100)
    )

    assert "heavy" not in buckets
    assert set(buckets) == {"none", "light", "moderate"}


def test_a_combination_the_odd_rules_out_is_not_drawn() -> None:
    """No bucket is out on its own; only together: no rain at night."""
    base = _weather_odd()
    rain_attr, light = base.attributes
    odd = OddDefinition(
        "weather",
        base.attributes,
        [
            OddModule(
                "no_rain_at_night",
                exclude_and=[
                    rain_attr.is_in(["moderate", "heavy"]),
                    light.is_in(["night"]),
                ],
            )
        ],
    )

    for case in OddSampler(odd, seed=2).sample(200):
        assert not (
            case.buckets["environment.illumination"] == "night"
            and case.buckets["environment.rain"] in ("moderate", "heavy")
        )


def test_a_condition_finer_than_a_bucket_holds_for_the_value() -> None:
    """[30, 60) is partly inside a 0-45 km/h ODD; what is drawn in it is inside."""
    speed = _speed()
    odd = OddDefinition(
        "slow", [speed], [OddModule("slow", include_and=[speed.between(0, 45)])]
    )
    sampler = OddSampler(
        odd, {"dynamic.lead_speed": OddKnob("scenario.lead_speed_kmh")}, seed=5
    )

    cases = sampler.sample(100)

    assert {c.buckets["dynamic.lead_speed"] for c in cases} == {"[0, 30)", "[30, 60)"}
    assert all(0 <= c.values["dynamic.lead_speed"] <= 45 for c in cases)


def test_a_numeric_knob_scales_and_rounds() -> None:
    speed = _speed()
    odd = OddDefinition("speed", [speed])
    sampler = OddSampler(
        odd,
        {"dynamic.lead_speed": OddKnob("scenario.lead_speed_mps", scale=1 / 3.6)},
        seed=4,
    )
    for case in sampler.sample(30):
        written = _value(case.overrides, "scenario.lead_speed_mps")
        assert written == pytest.approx(
            case.values["dynamic.lead_speed"] / 3.6, abs=1e-3
        )

    integer = OddSampler(
        odd,
        {"dynamic.lead_speed": OddKnob("scenario.lead_speed_kmh", integer=True)},
        seed=4,
    )
    for case in integer.sample(30):
        (override,) = case.overrides
        assert override.split("=")[1].isdigit()


# ---------------------------------------------------------------------------
# Aiming at what earlier runs left uncovered
# ---------------------------------------------------------------------------


def _entry(name: str, buckets: list[str], hits: dict[str, int], **extra):
    def amount(bucket: str) -> float:
        return hits.get(bucket, 0)

    return SimpleNamespace(
        name=name,
        buckets=buckets,
        target=1.0,
        amount=amount,
        holes=[b for b in buckets if not hits.get(b)],
        **extra,
    )


def test_coverage_draws_the_holes_first() -> None:
    covered = {"none": 5, "light": 3, "moderate": 1}
    coverage = SimpleNamespace(
        entries=[_entry("odd.environment.rain", list(INTENSITY_LEVELS), covered)]
    )
    sampler = OddSampler(_weather_odd(), seed=0, strategy="coverage", coverage=coverage)

    first = sampler.sample(1)[0]

    assert first.buckets["environment.rain"] == "heavy"


def test_coverage_spreads_a_batch_over_the_buckets() -> None:
    sampler = OddSampler(_weather_odd(), seed=9, strategy="coverage")

    cases = sampler.sample(8)

    assert Counter(c.buckets["environment.rain"] for c in cases) == {
        label: 2 for label in INTENSITY_LEVELS
    }
    assert Counter(c.buckets["environment.illumination"] for c in cases) == {
        label: 2 for label in ("day", "low_sun", "twilight", "night")
    }


def test_an_uncovered_situation_is_aimed_at_first() -> None:
    base = _weather_odd()
    rain_attr, light = base.attributes
    odd = OddDefinition(
        "weather",
        base.attributes,
        [
            OddModule(
                "storm_at_night",
                include_and=[rain_attr.is_in(["heavy"]), light.is_in(["night"])],
                situation=True,
            )
        ],
    )
    coverage = SimpleNamespace(
        entries=[_entry("odd.situation.storm_at_night", ["holds"], {})]
    )
    sampler = OddSampler(odd, seed=0, strategy="coverage", coverage=coverage)

    first, second = sampler.sample(2)

    assert sampler.situation_holes == ["storm_at_night"]
    assert first.situation == "storm_at_night"
    assert first.buckets == {
        "environment.rain": "heavy",
        "environment.illumination": "night",
    }
    assert second.situation is None


def test_a_situation_no_knob_brings_about_is_given_up(caplog) -> None:
    speed = _speed()
    base = _weather_odd()
    odd = OddDefinition(
        "weather",
        [*base.attributes, speed],
        [
            OddModule(
                "impossible",
                include_and=[
                    speed.between(10, 20),
                    base.attributes[0].is_in(["heavy"]),
                ],
                situation=True,
            ),
            OddModule("bound", exclude_or=[base.attributes[0].is_in(["heavy"])]),
        ],
    )
    coverage = SimpleNamespace(
        entries=[_entry("odd.situation.impossible", ["holds"], {})]
    )
    sampler = OddSampler(
        odd, seed=0, strategy="coverage", coverage=coverage, max_tries=20
    )

    (case,) = sampler.sample(1)

    assert case.situation is None
    assert "impossible" in caplog.text


def test_coverage_is_read_from_earlier_runs_coverage_files(tmp_path: Path) -> None:
    document = {
        "schema": COVERAGE_SCHEMA,
        "scenario": "earlier",
        "items": [
            {
                "name": "odd.environment.rain",
                "group": "odd",
                "kind": "categorical",
                "event": "tick",
                "buckets": list(INTENSITY_LEVELS),
                "hits": {"none": 40, "light": 12, "moderate": 3},
                "target": 1,
            }
        ],
    }
    (tmp_path / "Earlier_coverage.json").write_text(json.dumps(document))

    sampler, count = sampler_from_config(
        {"count": 1, "strategy": "coverage", "coverage_from": [str(tmp_path)]},
        odd=_weather_odd(),
    )

    assert count == 1
    assert load_and_merge([tmp_path]).runs == 1
    assert sampler.sample(1)[0].buckets["environment.rain"] == "heavy"


@pytest.mark.parametrize("value", [False, 0, "", 5, 1.5, [5], ["x", None], [""]])
def test_a_coverage_from_that_is_not_paths_is_refused(value: Any) -> None:
    """Only a missing or null ``coverage_from`` reads no coverage: ``false``
    is not read as none, nor ``5`` refused with a bare TypeError (#2134)."""
    expected = (
        "sweep.odd_sample.coverage_from: expected a path or a list of paths, "
        f"got {value!r}"
    )
    raw = {"count": 1, "coverage_from": value}
    for read in (check_sample_settings, sample_coverage_paths):
        with pytest.raises(ValueError) as error:
            read(raw)
        assert str(error.value) == expected
    with pytest.raises(ValueError) as error:
        sampler_from_config(raw, odd=_weather_odd())
    assert str(error.value) == expected


def test_coverage_from_reads_a_path_or_a_list_of_paths(tmp_path: Path) -> None:
    assert sample_coverage_paths({}) == []
    assert sample_coverage_paths({"coverage_from": None}) == []
    assert sample_coverage_paths({"coverage_from": []}) == []
    assert sample_coverage_paths({"coverage_from": "runs"}) == ["runs"]
    assert sample_coverage_paths({"coverage_from": tmp_path}) == [tmp_path]
    assert sample_coverage_paths({"coverage_from": ("a", tmp_path)}) == ["a", tmp_path]
    listed = OmegaConf.create({"coverage_from": ["a", "b"]})
    assert sample_coverage_paths(listed) == ["a", "b"]


def _regions_odd() -> OddDefinition:
    """The weather ODD with no heavy rain at night, and modules that only
    name parts of it: rain of any strength, the dark, and both."""
    base = _weather_odd()
    rain_attr, light = base.attributes
    dark = light.is_in(["twilight", "night"])
    return OddDefinition(
        "weather",
        list(base.attributes),
        [
            OddModule(
                "bound",
                exclude_and=[rain_attr.is_in(["heavy"]), light.is_in(["night"])],
            ),
            OddModule(
                "rainy", include_and=[rain_attr.is_in(["light", "moderate", "heavy"])]
            ),
            OddModule("dark", include_and=[dark]),
            OddModule(
                "rainy_dark", include_and=[module_holds("rainy"), module_holds("dark")]
            ),
        ],
        roots=["bound"],
    )


def _rainy(case: Any) -> bool:
    return case.buckets["environment.rain"] in ("light", "moderate", "heavy")


def _dark(case: Any) -> bool:
    return case.buckets["environment.illumination"] in ("twilight", "night")


def test_weights_give_each_module_its_share_of_the_cases() -> None:
    sampler, count = sampler_from_config(
        {"count": 40, "seed": 2, "weights": {"rainy": 0.25, "dark": 0.5}},
        odd=_regions_odd(),
    )
    assert sampler.strategy == "weighted"
    cases = sampler.sample(count or 0)
    assert sum(_rainy(c) for c in cases) == 10
    assert sum(_dark(c) for c in cases) == pytest.approx(20, abs=1)
    assert not any(
        c.buckets["environment.rain"] == "heavy"
        and c.buckets["environment.illumination"] == "night"
        for c in cases
    )


def test_weights_of_one_module_of_several_conditions_from_a_file(
    tmp_path: Path,
) -> None:
    (tmp_path / "shares.yaml").write_text("rainy_dark: 0.5\n")
    sampler, _ = sampler_from_config(
        {"weights": "shares.yaml"}, odd=_regions_odd(), base_dir=tmp_path
    )
    cases = sampler.sample(10)
    assert sum(_rainy(c) and _dark(c) for c in cases) == 5


def test_weights_in_a_hydra_sweep_config() -> None:
    raw = OmegaConf.create({"strategy": "weighted", "weights": {"rainy": 1.0}})
    sampler, _ = sampler_from_config(raw, odd=_regions_odd())
    assert all(_rainy(c) for c in sampler.sample(5))


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ({"wet": 0.5}, "no module wet"),
        ({"bound": 0.5}, "root"),
        ({"rainy": "half"}, "must be a number"),
        ({"rainy": 2.0}, r"\[0, 1\]"),
        (["rainy"], "expected module -> share"),
        ("missing.yaml", "cannot read"),
    ],
)
def test_bad_weights_are_refused(weights: Any, message: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=message):
        sampler_from_config({"weights": weights}, odd=_regions_odd(), base_dir=tmp_path)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"urban: [0.5\n", id="unclosed-flow-sequence"),
        pytest.param(b"urban: 0.5\n  rural: 0.2\n", id="bad-indentation"),
        pytest.param(b"urban: \xff\n", id="not-utf-8"),
        pytest.param(b"urban: " + b"1" * 5000 + b"\n", id="huge-integer"),
    ],
)
def test_an_unreadable_weights_file_is_refused_with_the_key(
    content: bytes, tmp_path: Path
) -> None:
    """#1703: a weights file that is not YAML, not UTF-8, or holds an integer
    too long to read is the keyed one-line ``ValueError`` the docstring
    promises, not a ``yaml.YAMLError`` (a traceback in scenario-expand) or a
    bare ``UnicodeDecodeError`` or ``ValueError``."""
    path = tmp_path / "shares.yaml"
    path.write_bytes(content)
    with pytest.raises(
        ValueError, match="^sweep.odd_sample.weights: cannot read "
    ) as e:
        weights_from_config("shares.yaml", tmp_path)
    assert str(path) in str(e.value)
    # One line: a YAML error's text (a caret diagram) is collapsed.
    assert "\n" not in str(e.value)
    with pytest.raises(ValueError, match="^sweep.odd_sample.weights: cannot read "):
        sampler_from_config({"weights": str(path)}, odd=_regions_odd())


def test_a_valid_weights_file_reads_as_before(tmp_path: Path) -> None:
    (tmp_path / "shares.yaml").write_text("rainy: 0.25\ndark: 1\n", encoding="utf-8")
    assert weights_from_config("shares.yaml", tmp_path) == {"rainy": 0.25, "dark": 1.0}
    assert weights_from_config(tmp_path / "shares.yaml") == {"rainy": 0.25, "dark": 1.0}
    assert weights_from_config(None) is None
    assert weights_from_config({"rainy": 0.5}) == {"rainy": 0.5}


def test_weights_need_the_weighted_strategy() -> None:
    with pytest.raises(ValueError, match="'weighted'"):
        sampler_from_config(
            {"strategy": "coverage", "weights": {"rainy": 0.5}}, odd=_regions_odd()
        )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_knobs_from_config() -> None:
    knobs = knobs_from_mapping(
        {
            "dynamic.lead_speed": "scenario.lead_speed_kmh",
            "environment.rain": {
                "key": "environment.precipitation",
                "values": {"none": 0, "heavy": [80, 100]},
            },
        }
    )

    assert knobs["dynamic.lead_speed"] == OddKnob("scenario.lead_speed_kmh")
    assert knobs["environment.rain"].values["heavy"] == [80, 100]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"x": {"values": {}}}, "key is required"),
        ({"x": {"key": "k", "colour": 1}}, "unknown fields"),
        ({"x": 3}, "expected a key or a mapping"),
        ({"x": {"key": "k", "values": {"a": [5, 1]}}}, "low, high"),
    ],
)
def test_bad_knobs_are_refused(raw, message) -> None:
    with pytest.raises(ValueError, match=message):
        knobs_from_mapping(raw)


def test_a_knob_given_replaces_the_default() -> None:
    sampler = OddSampler(
        _weather_odd(),
        {"environment.rain": OddKnob("scenario.rain", values={"heavy": 99})},
        seed=0,
    )

    (case,) = sampler.sample(1)

    # Only the bucket the knob gives a value to can be drawn.
    assert case.buckets["environment.rain"] == "heavy"
    assert "scenario.rain=99" in case.overrides


def test_refusals() -> None:
    with pytest.raises(ValueError, match="no attributes"):
        OddSampler(_weather_odd(), {"no.such": OddKnob("k")})
    with pytest.raises(ValueError, match="nothing of ODD"):
        OddSampler(OddDefinition("map", [_speed()]))
    with pytest.raises(ValueError, match="no buckets"):
        OddSampler(
            OddDefinition("x", [OddAttribute("a", lambda w: None)]), {"a": OddKnob("k")}
        )
    with pytest.raises(ValueError, match="strategy"):
        OddSampler(_weather_odd(), strategy="greedy")
    with pytest.raises(ValueError, match="unknown fields"):
        sampler_from_config({"count": 1, "cases": 3}, odd=_weather_odd())


# ---------------------------------------------------------------------------
# A sweep that draws from the ODD
# ---------------------------------------------------------------------------


def test_a_null_seed_in_a_run_without_one_draws_from_the_default_seed() -> None:
    sweep = {"odd_sample": {"count": 2, "seed": None}}

    cases = expand_sweep(sweep, None, odd="default", seed=None)

    assert cases == expand_sweep(sweep, None, odd="default", seed=DEFAULT_SEED)
    assert cases == expand_sweep(
        {"odd_sample": {"count": 2}}, None, odd="default", seed=None
    )


def test_a_null_seed_follows_the_runs() -> None:
    sweep = {"odd_sample": {"count": 2, "seed": None}}

    assert expand_sweep(sweep, None, odd="default", seed=5) == expand_sweep(
        {"odd_sample": {"count": 2, "seed": 5}}, None, odd="default"
    )


def test_a_config_without_a_seed_expands_as_one_with_the_default_seed() -> None:
    def cfg(seed: Any) -> Any:
        return OmegaConf.create(
            {
                "odd": "default",
                "seed": seed,
                "sweep": {"odd_sample": {"count": 2, "seed": None}},
            }
        )

    assert expand_config(cfg(None), []) == expand_config(cfg(DEFAULT_SEED), [])


def test_a_null_or_missing_sample_seed_is_the_default_seed() -> None:
    assert sample_seed({}) == DEFAULT_SEED
    assert sample_seed({"seed": None}) == DEFAULT_SEED
    assert sample_seed({"seed": 4}) == 4

    def draws(raw: dict[str, Any]) -> list[list[str]]:
        sampler, _ = sampler_from_config(raw, odd="default")
        return [c.overrides for c in sampler.sample(3)]

    expected = draws({"seed": DEFAULT_SEED})
    assert draws({"seed": None}) == expected
    assert draws({}) == expected


def test_a_whole_float_sample_seed_and_count_are_whole_numbers() -> None:
    assert sample_seed({"seed": 4.0}) == 4
    assert sample_count({"count": 3.0}) == 3
    assert sample_count({"count": None}) is None
    assert sample_count({}) is None


@pytest.mark.parametrize("value", [1.9, True, "abc", "", -1, float("nan")])
def test_a_sample_seed_that_is_no_seed_is_refused(value: Any) -> None:
    # int() took 1.9 and true as seed 1 (#1437).
    with pytest.raises(ValueError, match=r"^sweep\.odd_sample\.seed must "):
        sample_seed({"seed": value})
    with pytest.raises(ValueError, match=r"^sweep\.odd_sample\.seed must "):
        search_from_config({"seed": value}, odd="default")


@pytest.mark.parametrize("value", [2.7, True, "two", "", 0, -2, float("inf")])
def test_a_sample_count_that_is_no_count_is_refused(value: Any) -> None:
    # int() drew 2 cases for 2.7; 0 drew none, a sweep refused for matching
    # nothing on the map (#1437).
    with pytest.raises(ValueError, match=r"^sweep\.odd_sample\.count must "):
        sample_count({"count": value})
    with pytest.raises(ValueError, match=r"^sweep\.odd_sample\.count must "):
        sampler_from_config({"count": value}, odd="default")


@pytest.mark.parametrize(
    ("odd_sample", "key"),
    [({"count": 2.7}, "count"), ({"count": 2, "seed": -1}, "seed")],
)
def test_expanding_a_sweep_refuses_a_bad_count_or_seed_before_the_map(
    odd_sample: dict[str, Any], key: str
) -> None:
    # The constraints would load the map first: the value is refused before.
    cfg = OmegaConf.create(
        {
            "odd": "default",
            "map": {"lanelet2_path": "/nonexistent/map.osm"},
            "sweep": {
                "constraints": {"ego.spawn": [{"type": "is_junction"}]},
                "odd_sample": odd_sample,
            },
        }
    )
    with pytest.raises(ValueError, match=rf"^sweep\.odd_sample\.{key} must "):
        expand_config(cfg, [])


def test_a_flaky_search_with_a_null_seed_is_built() -> None:
    _sampler, search, count = search_from_config(
        {"count": 2, "seed": None, "flaky": True}, odd="default"
    )

    assert search is not None
    assert count == 2


def test_a_sweep_of_samples_alone_needs_no_map() -> None:
    cfg = OmegaConf.create(
        {"odd": "default", "sweep": {"odd_sample": {"count": 3, "seed": 1}}}
    )

    cases = expand_config(cfg, ["ego.entity=autoware"])

    assert len(cases) == 3
    for case in cases:
        assert case[-1] == "ego.entity=autoware"
        # The settings, then the case itself for the run to record.
        assert case[-2].startswith("++odd_case=")
        assert {o.split("=")[0] for o in case[:-2]} == {
            *_DEFAULT_SETTINGS,
            # Where the case's grip is in the range its rain leaves.
            "environment.tire_friction_quantile",
            # And how far its drivers see, in the range its weather leaves.
            "environment.visibility_quantile",
        }


def test_an_empty_odd_sample_draws_as_one_of_defaults_does() -> None:
    # {} took every field's default no more than null did: the ODD draws were
    # dropped (#3827).
    def sweep(odd_sample: Any) -> dict[str, Any]:
        return {
            "constraints": {"scenario.x": [{"type": "uniform", "low": 0, "high": 1}]},
            "odd_sample": odd_sample,
        }

    cases = expand_sweep(sweep({}), None, odd="default", scenario="s")

    assert cases == expand_sweep(
        sweep({"count": None}), None, odd="default", scenario="s"
    )
    assert len(cases) == 1
    assert any(o.startswith("++odd_case=") for o in cases[0])
    assert {
        "environment.tire_friction_quantile",
        "environment.visibility_quantile",
    } <= {o.split("=")[0] for o in cases[0]}
    # Null still draws nothing.
    (plain,) = expand_sweep(sweep(None), None, odd="default", scenario="s")
    assert not any(o.startswith("++odd_case=") for o in plain)


def test_an_empty_odd_sample_alone_expands() -> None:
    # It was refused as "sweep.constraints is empty" (#3827).
    cases = expand_sweep({"odd_sample": {}}, None, odd="default", scenario="s")

    assert cases == expand_sweep(
        {"odd_sample": {"count": None}}, None, odd="default", scenario="s"
    )
    assert len(cases) == 1
    assert any(o.startswith("++odd_case=") for o in cases[0])


def test_expanding_a_config_does_not_read_an_empty_odd_sample_as_concrete() -> None:
    def cfg(odd_sample: Any) -> Any:
        return OmegaConf.create({"odd": "default", "sweep": {"odd_sample": odd_sample}})

    (case,) = expand_config(cfg({}), ["ego.entity=autoware"])

    assert case[-1] == "ego.entity=autoware"
    assert case[-2].startswith("++odd_case=")
    assert [case] == expand_config(cfg({"count": None}), ["ego.entity=autoware"])
    # Null is no sample: the scenario is concrete, its one case as given.
    assert expand_config(cfg(None), ["ego.entity=autoware"]) == [
        ["ego.entity=autoware"]
    ]


def test_drawn_cases_take_the_lanelet_cases_in_turn(monkeypatch) -> None:
    from autoware_carla_scenario.sweeper import expand as expand_module

    monkeypatch.setattr(
        expand_module,
        "_lanelet_cases",
        lambda sweep, lanelet_map: (
            [["ego.spawn_lanelet_id=1"], ["ego.spawn_lanelet_id=2"]],
            [1, 2],
        ),
    )
    odd_sample: dict[str, Any] = {"count": 3}
    sweep = {"constraints": {"ego.spawn_lanelet_id": [{}]}, "odd_sample": odd_sample}

    cases = expand_sweep(sweep, None, ["x=1"], odd="default")

    assert [c[0] for c in cases] == [
        "ego.spawn_lanelet_id=1",
        "ego.spawn_lanelet_id=2",
        "ego.spawn_lanelet_id=1",
    ]
    # The lanelet case, the settings, the grip's and the visibility's
    # quantiles, the case itself and the arguments.
    assert all(
        c[-1] == "x=1" and len(c) == 1 + len(_DEFAULT_SETTINGS) + 4 for c in cases
    )

    # Without a count, one drawn case per lanelet case.
    del odd_sample["count"]
    assert len(expand_sweep(sweep, None, (), odd="default")) == 2


def test_the_environment_config_sets_the_weather_before_the_run() -> None:
    from autoware_carla_scenario import EnvironmentAction
    from autoware_carla_scenario.examples.run import add_environment

    registered: list = []
    scenario = SimpleNamespace(register_init=registered.append)
    cfg = OmegaConf.create(
        {
            "environment": {
                "precipitation": 80,
                "sun_altitude_angle": -10,
                "fog_density": None,
            }
        }
    )

    add_environment(cfg, scenario)  # type: ignore[arg-type]

    (action,) = registered
    assert isinstance(action, EnvironmentAction)
    settings = action.settings
    assert settings["precipitation"] == 80.0 and settings["sun_altitude_angle"] == -10.0
    # What follows from the precipitation by the rules, worked out before the
    # run: the cloudiness, standing water and wetness CARLA's presets pair
    # with it.
    assert set(settings) == {
        "precipitation",
        "sun_altitude_angle",
        "cloudiness",
        "precipitation_deposits",
        "wetness",
    }

    registered.clear()
    add_environment(OmegaConf.create({"environment": {"fog_density": None}}), scenario)  # type: ignore[arg-type]
    add_environment(OmegaConf.create({}), scenario)  # type: ignore[arg-type]
    assert registered == []


def test_each_case_draws_its_grip_the_same_way_every_time() -> None:
    cfg = OmegaConf.create(
        {"odd": "default", "sweep": {"odd_sample": {"count": 8, "seed": 3}}}
    )

    def quantiles(cases: list[list[str]]) -> list[float]:
        return [
            float(o.split("=", 1)[1])
            for case in cases
            for o in case
            if o.startswith("environment.tire_friction_quantile=")
        ]

    first = quantiles(expand_config(cfg))
    assert len(first) == 8
    assert all(0.0 <= q <= 1.0 for q in first)
    assert len(set(first)) > 1
    assert quantiles(expand_config(cfg)) == first

    # The case carries it, for its run to record.
    case = expand_config(cfg)[0]
    sample, _space = decode_case(case[-1].split("=", 1)[1])
    assert any(
        o.startswith("environment.tire_friction_quantile=") for o in sample.overrides
    )


def test_a_sweep_can_leave_the_grip_at_the_middle() -> None:
    cfg = OmegaConf.create(
        {
            "odd": "default",
            "sweep": {"odd_sample": {"count": 2, "tire_friction": False}},
        }
    )

    for case in expand_config(cfg):
        assert not any("tire_friction" in o for o in case)


# The grip and visibility switches are read strictly, not by truthiness:
# "false" (what a Hydra override or ${oc.env:...} hands as text) turns a draw
# off, and a typo is refused, named, before anything is drawn (#1756).
@pytest.mark.parametrize("name", ["tire_friction", "visibility"])
@pytest.mark.parametrize(
    ("value", "draws"),
    [
        (False, False),
        ("false", False),
        ("off", False),
        (" No ", False),
        (0, False),
        ("0", False),
        (True, True),
        ("true", True),
        ("yes", True),
        (1, True),
        (None, True),
    ],
)
def test_a_sample_switch_is_read_strictly(name: str, value: Any, draws: bool) -> None:
    assert sample_draws({name: value}, name) is draws


@pytest.mark.parametrize("name", ["tire_friction", "visibility"])
def test_a_missing_sample_switch_draws(name: str) -> None:
    assert sample_draws({}, name) is True


@pytest.mark.parametrize("name", ["tire_friction", "visibility"])
@pytest.mark.parametrize(
    ("value", "shown"), [("ture", "'ture'"), (2, "2"), (0.5, "0.5"), ([], "[]")]
)
def test_a_bad_sample_switch_is_refused_naming_its_key(
    name: str, value: Any, shown: str
) -> None:
    message = f"^sweep.odd_sample.{name} must be true or false, got {re.escape(shown)}$"
    with pytest.raises(ValueError, match=message):
        sample_draws({name: value}, name)
    with pytest.raises(ValueError, match=message):
        check_sample_settings({"count": 2, name: value})


@pytest.mark.parametrize("name", ["tire_friction", "visibility"])
def test_a_bad_sample_switch_is_refused_before_anything_is_drawn(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.odd import sampler as sampler_module

    def no_draw(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("drew from the ODD")

    monkeypatch.setattr(sampler_module, "OddSampler", no_draw)
    cfg = OmegaConf.create(
        {"odd": "default", "sweep": {"odd_sample": {"count": 2, name: "ture"}}}
    )
    with pytest.raises(ValueError, match=f"^sweep.odd_sample.{name} must be"):
        expand_config(cfg)
    with pytest.raises(ValueError, match=f"^sweep.odd_sample.{name} must be"):
        search_from_config({"count": 2, name: "ture"}, odd="default")


@pytest.mark.parametrize("value", ["false", "off", 0, "no"])
def test_a_sweep_turns_the_draws_off_with_a_false_spelling(value: Any) -> None:
    cfg = OmegaConf.create(
        {
            "odd": "default",
            "sweep": {
                "odd_sample": {"count": 2, "tire_friction": value, "visibility": value}
            },
        }
    )

    for case in expand_config(cfg):
        assert not any("tire_friction" in o for o in case)
        assert not any(o.startswith("environment.visibility") for o in case)


@pytest.mark.parametrize("value", ["true", "yes", 1, None])
def test_a_sweep_keeps_the_draws_with_a_true_spelling(value: Any) -> None:
    cfg = OmegaConf.create(
        {
            "odd": "default",
            "sweep": {
                "odd_sample": {"count": 2, "tire_friction": value, "visibility": value}
            },
        }
    )

    for case in expand_config(cfg):
        assert any(o.startswith("environment.tire_friction_quantile=") for o in case)
        assert any(o.startswith("environment.visibility_quantile=") for o in case)


def test_each_case_draws_its_visibility_the_same_way_every_time() -> None:
    cfg = OmegaConf.create(
        {"odd": "default", "sweep": {"odd_sample": {"count": 8, "seed": 3}}}
    )

    def quantiles(cases: list[list[str]]) -> list[float]:
        return [
            float(o.split("=", 1)[1])
            for case in cases
            for o in case
            if o.startswith("environment.visibility_quantile=")
        ]

    first = quantiles(expand_config(cfg))
    assert len(first) == 8
    assert all(0.0 <= q <= 1.0 for q in first)
    assert len(set(first)) > 1
    assert quantiles(expand_config(cfg)) == first
    # Drawn apart from the grip, not the same number twice.
    grips = [
        float(o.split("=", 1)[1])
        for case in expand_config(cfg)
        for o in case
        if o.startswith("environment.tire_friction_quantile=")
    ]
    assert grips != first


def test_a_sweep_can_leave_the_visibility_at_the_middle() -> None:
    cfg = OmegaConf.create(
        {
            "odd": "default",
            "sweep": {"odd_sample": {"count": 2, "visibility": False}},
        }
    )

    for case in expand_config(cfg):
        assert not any(o.startswith("environment.visibility") for o in case)


@pytest.mark.parametrize("seed", [4.0, "4", " 4 "])
def test_a_seed_that_names_4_expands_to_the_cases_4_does(seed: Any) -> None:
    # The grip and the visibility were drawn from the seed as text, so 4.0
    # drew the ODD cases 4 does but other quantiles (#1442).
    def cfg(value: Any) -> Any:
        return OmegaConf.create(
            {"odd": "default", "sweep": {"odd_sample": {"count": 4, "seed": value}}}
        )

    expected = expand_config(cfg(4))

    assert any("environment.tire_friction_quantile=" in o for o in expected[0])
    assert any("environment.visibility_quantile=" in o for o in expected[0])
    assert expand_config(cfg(seed)) == expected


@pytest.mark.parametrize(
    "name, key, unit",
    [
        ("tire_friction", "environment.tire_friction", ""),
        ("road_wetness", "environment.wetness", ""),
        ("wind", "environment.wind_intensity", ""),
        ("cloudiness", "environment.cloudiness", ""),
    ],
)
def test_the_road_and_weather_probes_have_knobs(name: str, key: str, unit: str) -> None:
    from autoware_carla_scenario.odd import probes
    from autoware_carla_scenario.odd.backend import BUILT_IN_PROBES, DEFAULT_KNOBS

    probe = getattr(probes, name)
    assert BUILT_IN_PROBES[name] == (probe, unit)
    assert DEFAULT_KNOBS[probe].key == key


def test_the_grip_knob_spans_a_flooded_road_to_a_grippy_one() -> None:
    from autoware_carla_scenario.odd import probes
    from autoware_carla_scenario.odd.backend import DEFAULT_KNOBS

    assert DEFAULT_KNOBS[probes.tire_friction].range == (0.3, 1.1)


def test_the_weather_probes_read_the_levels_their_knobs_draw() -> None:
    from unittest.mock import MagicMock

    import typesafe_carla.carla as carla

    from autoware_carla_scenario.odd import probes

    probes.reset_probes()
    world = MagicMock()
    world.id = 77
    world.get_snapshot.return_value.frame = 1
    world.get_weather.return_value = carla.WeatherParameters(
        cloudiness=50.0,
        wetness=10.0,
        precipitation_deposits=90.0,
        wind_intensity=80.0,
    )
    try:
        # The wetness its knob writes, not rain's standing water.
        assert probes.road_wetness(world) == "light"
        assert probes.wind(world) == "heavy"
        assert probes.cloudiness(world) == "moderate"
        assert probes.tire_friction(world) is None
    finally:
        probes.reset_probes()


def test_the_visibility_probe_has_a_knob_in_metres() -> None:
    from autoware_carla_scenario.odd import probes
    from autoware_carla_scenario.odd.backend import BUILT_IN_PROBES, DEFAULT_KNOBS

    assert BUILT_IN_PROBES["visibility"] == (probes.visibility, "m")
    knob = DEFAULT_KNOBS[probes.visibility]
    assert knob.key == "environment.visibility_m"
    assert knob.range == (15.0, 400.0)


# ---------------------------------------------------------------------------
# Edges a draw must not cross
# ---------------------------------------------------------------------------


def test_an_unbounded_bucket_needs_a_range_from_its_knob() -> None:
    """OpenODD threshold buckets reach -inf and inf: nothing to draw from there."""
    attr = OddAttribute("x.v", lambda world: None, buckets=[-math.inf, 50, math.inf])
    odd = OddDefinition("x", [attr])

    # Without a range, only the bounded side can be drawn -- and none is.
    with pytest.raises(ValueError, match="no bucket"):
        OddSampler(odd, {"x.v": OddKnob("x.v")})
    with pytest.raises(ValueError, match="no bucket"):
        OddSampler(
            OddDefinition(
                "y", [attr], [OddModule("m", include_and=[attr.at_least(50)])]
            ),
            {"x.v": OddKnob("x.v")},
        )
    ranged = OddSampler(
        odd,
        {"x.v": OddKnob("x.v", values={"[-inf, 50)": [0, 50], "[50, inf]": [50, 80]})},
    )

    for case in ranged.sample(40):
        value = _value(case.overrides, "x.v")
        assert math.isfinite(value) and 0 <= value <= 80


def test_categorical_values_are_tested_as_values_not_labels() -> None:
    lanes = OddAttribute("scenery.lanes", lambda world: None, values=[1, 2, 3])
    odd = OddDefinition(
        "two", [lanes], [OddModule("two", include_and=[lanes.equals(2)])]
    )
    sampler = OddSampler(
        odd,
        {"scenery.lanes": OddKnob("scenario.lanes", values={"1": 1, "2": 2, "3": 3})},
    )

    cases = sampler.sample(5)

    assert {c.buckets["scenery.lanes"] for c in cases} == {"2"}
    assert all(c.values["scenery.lanes"] == 2 for c in cases)
    assert all(c.overrides == ["scenario.lanes=2"] for c in cases)


class _Visibility:
    """An attribute derived from others, as an OpenODD categorical is."""

    def __call__(self, world: object) -> None:
        return None

    @staticmethod
    def from_values(values: dict) -> object:
        rain_value, fog_value = (
            values.get("environment.rain"),
            values.get("environment.fog"),
        )
        if not isinstance(rain_value, str) or not isinstance(fog_value, str):
            return None
        bad = {"moderate", "heavy"}
        return "poor" if rain_value in bad and fog_value in bad else "good"


def test_attributes_derived_from_drawn_ones_are_worked_out() -> None:
    from autoware_carla_scenario.odd import fog

    visibility = OddAttribute(
        "environment.visibility", _Visibility(), values=["good", "poor"]
    )
    odd = OddDefinition(
        "clear",
        [
            OddAttribute("environment.rain", rain, values=INTENSITY_LEVELS),
            OddAttribute("environment.fog", fog, values=INTENSITY_LEVELS),
            visibility,
        ],
        [OddModule("clear", exclude_or=[visibility.is_in(["poor"])])],
    )

    for case in OddSampler(odd, seed=0).sample(60):
        poor = {"moderate", "heavy"}
        assert not (
            case.buckets["environment.rain"] in poor
            and case.buckets["environment.fog"] in poor
        )


def test_rounding_does_not_carry_a_value_into_another_bucket() -> None:
    attr = OddAttribute("x.v", lambda world: None, buckets=[0, 0.4, 0.6, 1])
    sampler = OddSampler(
        OddDefinition("x", [attr]), {"x.v": OddKnob("x.v", integer=True)}, seed=0
    )

    for case in sampler.sample(30):
        (override,) = case.overrides
        written = int(override.split("=")[1])
        assert attr.item is not None
        assert attr.item.bucket_of(written) == case.buckets["x.v"]
    assert all(c.buckets["x.v"] != "[0.4, 0.6)" for c in sampler.sample(30))


def test_what_is_written_reads_back_exactly() -> None:
    """Rendered in full: 29.9999 must not come back as 30, a level up."""
    for case in OddSampler(_weather_odd(), seed=21).sample(300):
        precipitation = _value(case.overrides, "environment.precipitation")
        assert intensity_level(precipitation) == case.buckets["environment.rain"]


# ---------------------------------------------------------------------------
# Situations and coverage entries
# ---------------------------------------------------------------------------


def _storm_odd(*, speed_too: bool = False) -> OddDefinition:
    base = _weather_odd()
    rain_attr, light = base.attributes
    attributes = list(base.attributes)
    conditions = [
        rain_attr.is_in(["heavy", "moderate"]),
        light.is_in(["night", "twilight"]),
    ]
    if speed_too:
        speed = _speed()
        attributes.append(speed)
        conditions.append(speed.between(10, 20))
    return OddDefinition(
        "weather",
        attributes,
        [OddModule("storm_at_night", include_and=conditions, situation=True)],
    )


def test_a_situation_no_run_measured_is_aimed_at() -> None:
    sampler = OddSampler(_storm_odd(), seed=0, strategy="coverage")

    (case,) = sampler.sample(1)

    assert sampler.situation_holes == ["storm_at_night"]
    assert case.situation == "storm_at_night"
    assert case.buckets["environment.rain"] in ("heavy", "moderate")
    assert case.buckets["environment.illumination"] in ("night", "twilight")


def test_a_covered_situation_is_not_aimed_at() -> None:
    coverage = SimpleNamespace(
        entries=[_entry("odd.situation.storm_at_night", ["holds"], {"holds": 3})]
    )
    sampler = OddSampler(_storm_odd(), seed=0, strategy="coverage", coverage=coverage)

    assert sampler.situation_holes == []


def test_a_situation_on_what_no_knob_sets_gets_a_case_it_can_hold_in() -> None:
    sampler = OddSampler(_storm_odd(speed_too=True), seed=0, strategy="coverage")

    (case,) = sampler.sample(1)

    assert case.situation == "storm_at_night"
    assert "dynamic.lead_speed" not in case.buckets
    assert case.buckets["environment.rain"] in ("heavy", "moderate")


def test_coverage_of_another_definition_of_an_item_is_not_read() -> None:
    stale = _entry("odd.environment.rain", ["dry", "wet"], {"dry": 9, "wet": 9})
    variant = _entry(
        "odd.environment.rain#2",
        list(INTENSITY_LEVELS),
        {"none": 5, "light": 5, "moderate": 5},
    )
    sampler = OddSampler(
        _weather_odd(),
        seed=0,
        strategy="coverage",
        coverage=SimpleNamespace(entries=[stale, variant]),
    )

    assert sampler.sample(1)[0].buckets["environment.rain"] == "heavy"


def test_boolean_bucket_keys_from_yaml() -> None:
    knobs = knobs_from_mapping({"x": {"key": "k", "values": {True: 1, False: 0}}})

    assert set(knobs["x"].values) == {"true", "false"}


def test_a_zero_scale_is_refused() -> None:
    with pytest.raises(ValueError, match="scale"):
        OddKnob("k", scale=0)


def test_a_point_range_on_an_integer_knob_writes_an_integer() -> None:
    lanes = OddAttribute("scenery.lanes", lambda world: None, values=["few", "many"])
    sampler = OddSampler(
        OddDefinition("x", [lanes]),
        {"scenery.lanes": OddKnob("x.n", values={"many": [5, 5]}, integer=True)},
    )

    assert sampler.sample(1)[0].overrides == ["x.n=5"]


def test_an_inactive_situation_is_not_aimed_at() -> None:
    base = _storm_odd()
    (situation,) = base.modules
    situation.active = False
    sampler = OddSampler(
        OddDefinition("weather", base.attributes, [situation]),
        seed=0,
        strategy="coverage",
    )

    assert sampler.situation_holes == []
    assert sampler.sample(1)[0].situation is None


def test_coverage_counted_another_way_is_not_read() -> None:
    by_seconds = _entry(
        "odd.environment.rain",
        list(INTENSITY_LEVELS),
        {"none": 5, "light": 5, "moderate": 5},
        cover_by="seconds",
    )
    sampler = OddSampler(
        _weather_odd(),
        seed=0,
        strategy="coverage",
        coverage=SimpleNamespace(entries=[by_seconds]),
    )

    # The ODD counts hits; seconds say nothing about them.
    assert sampler.coverage_amounts == {}


# ---------------------------------------------------------------------------
# A scenario's own controls, joined to the ODD through measures
# ---------------------------------------------------------------------------


def _gap_odd(name: str = "dynamic.lead_gap") -> OddDefinition:
    """An ODD whose own taxonomy maps a gap attribute onto the gap measure."""
    gap = OddAttribute(
        name,
        scenario_measure(VEHICLE_AHEAD_GAP_M),
        unit="m",
        buckets=[0, 10, 20, 30, 50],
    )
    return OddDefinition("gap", [gap])


_GAP_CONTROL = {VEHICLE_AHEAD_GAP_M: OddKnob("scenario.npc_ahead_m", range=(6.0, 30.0))}


def test_a_control_is_joined_to_the_attribute_mapped_onto_its_measure() -> None:
    """The scenario names a measure, the ODD maps its own name onto it."""
    for name in ("dynamic.lead_gap", "my_taxonomy.headway"):
        sampler = OddSampler(_gap_odd(name), controls=_GAP_CONTROL, seed=0)
        (case,) = sampler.sample(1)
        assert sampler.attributes == [name]
        assert case.overrides[0].startswith("scenario.npc_ahead_m=")


def test_a_range_keeps_draws_to_what_the_scenario_can_stage() -> None:
    sampler = OddSampler(_gap_odd(), controls=_GAP_CONTROL, seed=0)

    cases = sampler.sample(60)

    # [30, 50) meets the range only at 30: not a bucket the scenario drives in.
    assert {c.buckets["dynamic.lead_gap"] for c in cases} == {
        "[0, 10)",
        "[10, 20)",
        "[20, 30)",
    }
    assert all(6.0 <= c.values["dynamic.lead_gap"] <= 30.0 for c in cases)


def test_a_point_range_is_that_point() -> None:
    sampler = OddSampler(
        _gap_odd(), controls={VEHICLE_AHEAD_GAP_M: OddKnob("k", range=(12.0, 12.0))}
    )

    assert sampler.sample(1)[0].overrides == ["k=12.0"]


def test_limits_keep_what_is_written_to_what_the_key_takes() -> None:
    """A speed written as the ego's plus a relative one stays a speed."""
    speed = OddAttribute(
        "dynamic.lead_relative_speed",
        scenario_measure("vehicle_ahead_relative_speed_kph"),
        unit="km/h",
        buckets=[-30, -15, -5, 5, 15],
    )
    knob = OddKnob(
        "scenario.npc_initial_speed_kmh",
        offset=5.0,
        range=(-15.0, 15.0),
        limits=(0.0, math.inf),
    )
    sampler = OddSampler(
        OddDefinition("speed", [speed]),
        controls={"vehicle_ahead_relative_speed_kph": knob},
        seed=0,
    )

    cases = sampler.sample(60)

    # An ego at 5 km/h leaves no lead 15 to 5 km/h slower than it.
    assert {c.buckets["dynamic.lead_relative_speed"] for c in cases} == {
        "[-5, 5)",
        "[5, 15]",
    }
    written = [float(c.overrides[0].split("=")[1]) for c in cases]
    assert all(0.0 <= w <= 20.0 for w in written)
    assert knob.reach == (-5.0, 15.0)


def test_limits_from_config_take_an_open_end() -> None:
    knobs = knobs_from_mapping({"x": {"key": "k", "limits": [0, None]}})

    assert knobs["x"].limits == (0.0, math.inf)
    with pytest.raises(ValueError, match="limits must be"):
        knobs_from_mapping({"x": {"key": "k", "limits": [5, 1]}})


def test_a_slow_ego_draws_no_negative_cut_in_speed() -> None:
    from autoware_carla_scenario.examples.run import _compose_config
    from autoware_carla_scenario.sweeper.expand import scenario_controls

    cfg = _compose_config("cut_in/left", ["ego.initial_speed_kmh=5.0"])
    sampler, _ = sampler_from_config(
        {"count": 40, "seed": 1},
        odd=_relative_speed_odd(),
        controls=scenario_controls(cfg),
        rules=scenario_rules(cfg),
    )

    for case in sampler.sample(40):
        speed = _value(case.overrides, "scenario.npc_initial_speed_kmh")
        assert speed >= 0.0
        # The relative speed drawn, written as the absolute one.
        relative = case.quantities["vehicle_ahead_relative_speed"]
        assert speed == pytest.approx(max(relative + 5.0, 0.0))


def _relative_speed_odd() -> OddDefinition:
    speed = OddAttribute(
        "dynamic.lead_relative_speed",
        scenario_measure("vehicle_ahead_relative_speed_kph"),
        unit="km/h",
        buckets=[-15, -5, 5, 15],
    )
    return OddDefinition("speed", [speed])


def test_controls_of_measures_the_odd_does_not_map_are_unused() -> None:
    sampler, _ = sampler_from_config(
        {"count": 1},
        odd=_gap_odd(),
        controls={
            VEHICLE_AHEAD_GAP_M: {"key": "scenario.npc_ahead_m", "range": [6, 30]},
            "crossing_pedestrian_gap_m": {"key": "scenario.trigger_distance_m"},
            "a_measure_of_its_own": "scenario.x",
        },
    )

    assert sampler.attributes == ["dynamic.lead_gap"]


def test_an_attribute_not_mapped_onto_a_measure_is_not_controlled() -> None:
    probe_odd = OddDefinition(
        "probe", [OddAttribute("dynamic.lead_gap", lambda w: None, buckets=[0, 10, 20])]
    )
    with pytest.raises(ValueError, match="nothing of ODD"):
        OddSampler(probe_odd, controls=_GAP_CONTROL)


def test_sweep_knobs_replace_a_scenarios_controls() -> None:
    sampler, _ = sampler_from_config(
        {"count": 1, "knobs": {"dynamic.lead_gap": "sweep.key"}},
        odd=_gap_odd(),
        controls={VEHICLE_AHEAD_GAP_M: "scenario.npc_ahead_m"},
    )

    (case,) = sampler.sample(1)
    assert case.overrides[0].startswith("sweep.key=")
    # Knobs the sweep gives are for this ODD: a stray one is an error.
    with pytest.raises(ValueError, match="no attributes"):
        sampler_from_config({"count": 1, "knobs": {"no.such": "k"}}, odd=_gap_odd())


def test_the_example_scenarios_declare_their_controls_by_measure() -> None:
    from autoware_carla_scenario.examples.run import _compose_config
    from autoware_carla_scenario.sweeper.expand import scenario_controls

    cut_in = scenario_controls(_compose_config("cut_in/left", []))
    assert set(cut_in) == {VEHICLE_AHEAD_GAP_M, "vehicle_ahead_relative_speed_kph"}
    # The gap is drawn as the measure itself, which cut_in solves its NPC's
    # placement for.
    assert cut_in[VEHICLE_AHEAD_GAP_M]["key"] == "scenario.npc_gap_m"
    assert cut_in[VEHICLE_AHEAD_GAP_M]["target"] == "measure"
    # The relative speed is written on top of the ego's own, resolved.
    assert cut_in["vehicle_ahead_relative_speed_kph"]["offset"] == 30.0

    dart_out = scenario_controls(
        _compose_config("pedestrian_dart_out/pedestrian_dart_out", [])
    )
    assert set(dart_out) == {
        "crossing_pedestrian_gap_m",
        "crossing_pedestrian_speed_ms",
    }
    assert scenario_controls(_compose_config("lane_change/left", [])) == {}


def test_a_measure_targeted_control_writes_the_drawn_value_unchanged() -> None:
    sampler, _ = sampler_from_config(
        {"count": 30, "seed": 2},
        odd=_gap_odd(),
        controls={
            VEHICLE_AHEAD_GAP_M: {
                "key": "scenario.npc_gap_m",
                "target": "measure",
                "range": [6, 30],
            }
        },
    )

    for case in sampler.sample(30):
        # The gap, and where the case's grip is in the range its weather
        # leaves (a parameter of the case, #1995); no visibility's, which no
        # cause the case or config names gives (#3391).
        override, *quantiles = case.overrides
        assert [q.split("=")[0] for q in quantiles] == [
            "environment.tire_friction_quantile",
        ]
        key, value = override.split("=")
        assert key == "scenario.npc_gap_m"
        assert float(value) == pytest.approx(case.values["dynamic.lead_gap"])
        assert 6.0 <= float(value) <= 30.0


def test_a_control_is_a_raw_setting_unless_it_says_otherwise() -> None:
    raw = {"key": "scenario.npc_initial_speed_kmh", "offset": 30.0, "range": [-15, 15]}

    assert controls_from_mapping({"m": raw}) == knobs_from_mapping({"m": raw})
    assert controls_from_mapping({"m": {**raw, "target": "setting"}}) == (
        knobs_from_mapping({"m": raw})
    )
    assert controls_from_mapping({"m": "k"}) == knobs_from_mapping({"m": "k"})
    # A measure-targeted control is written as given, its range kept.
    measure = {"key": "k", "range": [-15, 15]}
    assert controls_from_mapping({"m": {**measure, "target": "measure"}}) == (
        knobs_from_mapping({"m": measure})
    )


@pytest.mark.parametrize(
    "mapping", [{"scale": 2.0}, {"offset": 1.0}, {"integer": True}, {"values": {}}]
)
def test_a_measure_targeted_control_maps_nothing(mapping: dict[str, Any]) -> None:
    field = next(iter(mapping))
    with pytest.raises(
        ValueError, match=rf"controls\.m\.{field}: not allowed with target: measure"
    ):
        controls_from_mapping({"m": {"key": "k", "target": "measure", **mapping}})


def test_a_control_target_is_setting_or_measure() -> None:
    with pytest.raises(ValueError, match=r"controls\.m\.target: expected one of"):
        controls_from_mapping({"m": {"key": "k", "target": "placement"}})


def test_a_null_control_target_is_the_default_setting() -> None:
    """#2171: ``target: null`` means the default, as everywhere else."""
    raw = {"key": "scenario.npc_initial_speed_kmh", "offset": 30.0, "range": [-15, 15]}

    assert controls_from_mapping({"m": {**raw, "target": None}}) == (
        knobs_from_mapping({"m": raw})
    )
    assert [
        d
        for d in validate_controls({VEHICLE_AHEAD_GAP_M: {**raw, "target": None}})
        if d.severity == "error"
    ] == []


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ([{"key": "k"}], "controls"),
        (False, "controls"),
        ("k", "controls"),
        ([1], "sweep.odd_sample.knobs"),
    ],
)
def test_controls_that_are_no_mapping_are_refused(raw: Any, key: str) -> None:
    """#2171: a list raised AttributeError, and ``false`` meant no controls."""
    with pytest.raises(ValueError) as raised:
        controls_from_mapping(raw, key)
    assert str(raised.value) == (
        f"{key}: expected a mapping of name -> knob, got {raw!r}"
    )


def test_null_controls_are_none() -> None:
    assert controls_from_mapping(None) == {}
    assert controls_from_mapping({}) == {}


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("odd", False, "sweep.odd_sample.odd: expected the name or path of an ODD"),
        ("odd", 0, "sweep.odd_sample.odd: expected the name or path of an ODD"),
        ("odd", "", "sweep.odd_sample.odd: expected the name or path of an ODD"),
        ("knobs", False, "sweep.odd_sample.knobs: expected a mapping"),
        ("knobs", [1], "sweep.odd_sample.knobs: expected a mapping"),
        ("strategy", False, "sweep.odd_sample.strategy: expected the name"),
        ("strategy", 0, "sweep.odd_sample.strategy: expected the name"),
        ("strategy", "", "sweep.odd_sample.strategy: expected the name"),
    ],
)
def test_odd_sample_settings_of_the_wrong_type_are_refused(
    field: str, value: Any, message: str
) -> None:
    """#2171: ``odd: false`` silently drew from the run's ODD, ``knobs:
    false`` meant none, ``knobs: [1]`` raised AttributeError and ``strategy:
    false`` was refused by openodd without the key."""
    raw = {"count": 1, field: value}
    for call in (
        lambda: check_sample_settings(raw),
        lambda: search_from_config(raw, odd=_gap_odd()),
    ):
        with pytest.raises(ValueError) as raised:
            call()
        assert str(raised.value).startswith(message)
        assert repr(value) in str(raised.value)


def test_null_odd_sample_settings_take_their_defaults() -> None:
    sampler, _ = sampler_from_config(
        {"count": 1, "odd": None, "knobs": None, "strategy": None},
        odd=_gap_odd(),
        controls={VEHICLE_AHEAD_GAP_M: "scenario.npc_ahead_m"},
    )
    assert sampler.attributes == ["dynamic.lead_gap"]


def test_sweep_knobs_may_target_the_measure_too() -> None:
    gap_knob = {"key": "sweep.gap", "target": "measure", "range": [8, 9]}
    sampler, _ = sampler_from_config(
        {"count": 1, "knobs": {"dynamic.lead_gap": gap_knob}},
        odd=_gap_odd(),
    )

    (case,) = sampler.sample(1)
    assert 8.0 <= float(case.overrides[0].split("=")[1]) <= 9.0


def test_a_scenarios_controls_are_drawn_without_naming_them_in_the_sweep() -> None:
    cfg = OmegaConf.create(
        {
            "odd": "default",
            "ego": {"initial_speed_kmh": 30.0},
            "scenario": {"npc_initial_speed_kmh": 0.0},
            "scenario_rules": {
                "version": 3,
                "taxonomy": {"bundled": "default"},
                "basis": {"kind": "expert"},
                "quantities": {
                    "vehicle_ahead_relative_speed": {
                        "parts": {"staged": {"uniform": {"low": -15, "high": 15}}}
                    }
                },
            },
            "controls": {
                "vehicle_ahead_relative_speed_kph": {
                    "key": "scenario.npc_initial_speed_kmh",
                    "offset": "${ego.initial_speed_kmh}",
                    "quantity": "vehicle_ahead_relative_speed",
                }
            },
            "sweep": {"odd_sample": {"count": 20, "seed": 3}},
        }
    )

    for case in expand_config(cfg):
        npc_speed = _value(case, "scenario.npc_initial_speed_kmh")
        assert 15.0 <= npc_speed <= 45.0


def test_drawn_cases_take_route_matches_in_turn(monkeypatch) -> None:
    from autoware_carla_scenario.sweeper import expand as expand_module

    monkeypatch.setattr(
        expand_module,
        "expand_route",
        lambda route, lanelet_map, arguments=(), **_: [
            ["route=a"],
            ["route=b"],
        ],
    )
    sweep = {"route": {"pattern": "x"}, "odd_sample": {"count": 3}}

    cases = expand_sweep(sweep, None, ["x=1"], odd="default")

    assert [c[0] for c in cases] == ["route=a", "route=b", "route=a"]
    assert all(c[-1] == "x=1" for c in cases)


# ---------------------------------------------------------------------------
# A batch: the cases earlier scenarios drew
# ---------------------------------------------------------------------------


def test_coverage_aims_at_the_buckets_earlier_draws_left_uncovered() -> None:
    earlier = OddSampler(_weather_odd(), seed=4, strategy="coverage").sample(2)

    later = OddSampler(
        _weather_odd(), seed=4, strategy="coverage", drawn=earlier
    ).sample(2)

    # Four cases, four rain levels: the later ones fill what the earlier left.
    for name in ("environment.rain", "environment.illumination"):
        assert len({c.buckets[name] for c in [*earlier, *later]}) == 4


def test_a_situation_an_earlier_case_was_aimed_at_is_not_aimed_at_again() -> None:
    (earlier,) = OddSampler(_storm_odd(), seed=0, strategy="coverage").sample(1)

    sampler = OddSampler(_storm_odd(), seed=0, strategy="coverage", drawn=[earlier])

    assert earlier.situation == "storm_at_night"
    assert sampler.situation_holes == []
    assert sampler.sample(1)[0].situation is None


def test_uniform_does_not_draw_the_earlier_cases_again() -> None:
    earlier = OddSampler(default_odd(), seed=5).sample(3)

    later = OddSampler(default_odd(), seed=5, drawn=earlier).sample(3)
    again = OddSampler(default_odd(), seed=5, drawn=earlier).sample(3)

    assert not {tuple(c.overrides) for c in later} & {
        tuple(c.overrides) for c in earlier
    }
    assert [c.overrides for c in later] == [c.overrides for c in again]


def test_nothing_drawn_before_is_a_sampler_of_its_own() -> None:
    alone = OddSampler(default_odd(), seed=5).sample(3)
    first = OddSampler(default_odd(), seed=5, drawn=[]).sample(3)

    assert [c.overrides for c in first] == [c.overrides for c in alone]


def test_draws_are_kept_per_odd() -> None:
    drawn = OddDraws()
    cases = OddSampler(_weather_odd(), seed=1).sample(2)

    drawn.add(_weather_odd(), cases)

    # One ODD built twice is one ODD; another starts afresh.
    assert drawn.of(_weather_odd()) == cases
    assert drawn.of(_storm_odd()) == []
    drawn.add(_weather_odd(), cases[:1])
    assert drawn.of(_weather_odd()) == [*cases, cases[0]]


def test_expanding_configs_in_turn_goes_on_from_the_earlier_draws() -> None:
    cfg = OmegaConf.create(
        {
            "odd": "default",
            "sweep": {"odd_sample": {"count": 3, "strategy": "coverage"}},
        }
    )
    drawn = OddDraws()

    first = expand_config(cfg, drawn=drawn)
    second = expand_config(cfg, drawn=drawn)

    assert len(drawn.of(default_odd())) == 6
    assert not {tuple(c) for c in first} & {tuple(c) for c in second}
    # Without a record, every expansion draws alike, as before.
    assert expand_config(cfg) == expand_config(cfg) == first


_NOT_NIGHT = 'environment.time_of_day != "night"'
_TOD = "environment.time_of_day"


def _setting(case: list[str], key: str) -> str:
    return next(o for o in case if o.startswith(f"{key}=")).split("=", 1)[1]


def _drawn_of(cases: list[list[str]]) -> list[tuple[int, list[str]]]:
    """The ODD samples *cases* carry, each once, in their order."""
    seen = [(s.index, s.overrides) for s in (_decoded(case)[0] for case in cases)]
    return [d for i, d in enumerate(seen) if d not in seen[:i]]


def _batch_record(drawn: OddDraws) -> list[tuple[int, list[str]]]:
    return [(s.index, s.overrides) for s in drawn.of(default_odd())]


def _night_free_batch(**extra: Any) -> tuple[OddDraws, list[list[str]]]:
    """Scenario a, its night draws dropped (by *extra*), then b, drawing on
    from what a's cases left uncovered (#4183)."""
    drawn = OddDraws()
    sweep: dict[str, Any] = {
        "odd_sample": {"count": 6, "strategy": "coverage"},
        **extra,
    }
    first = expand_sweep(sweep, None, odd="default", drawn=drawn, seed=1)
    assert len(first) == 4
    assert all(_setting(case, _TOD) != "night" for case in first)
    # Only the draws a's cases run, in the order they were drawn.
    assert _batch_record(drawn) == _drawn_of(first)
    second = expand_sweep(
        {"odd_sample": {"count": 6, "strategy": "coverage"}},
        None,
        odd="default",
        drawn=drawn,
        seed=1,
    )
    return drawn, second


def test_draws_the_relations_drop_are_not_counted_as_covered() -> None:
    """A sample whose cases the relations drop never runs: the batch's record
    leaves it out, so the next scenario aims at it (#4183)."""
    drawn, second = _night_free_batch(relations=[_NOT_NIGHT])
    assert [_setting(case, _TOD) for case in second] == [
        "night",
        "night",
        "dusk",
        "day",
        "night",
        "dawn",
    ]
    assert len(drawn.of(default_odd())) == 10


def test_draws_the_tag_filter_drops_are_not_counted_as_covered() -> None:
    drawn, second = _night_free_batch(
        tags={"lit": _NOT_NIGHT}, case_tags_filter=["lit"]
    )
    assert [_setting(case, _TOD) for case in second][:2] == ["night", "night"]
    assert len(drawn.of(default_odd())) == 10


def test_case_index_leaves_the_record_alone() -> None:
    """Runs that each keep one case with ``sweep.case_index`` all record
    what the whole expansion keeps."""
    sweep: dict[str, Any] = {
        "odd_sample": {"count": 6, "strategy": "coverage"},
        "relations": [_NOT_NIGHT],
    }
    whole = OddDraws()
    cases = expand_sweep(sweep, None, odd="default", drawn=whole, seed=1)
    assert _batch_record(whole) == _drawn_of(cases) and len(cases) == 4
    for index in range(len(cases)):
        task = OddDraws()
        (case,) = expand_sweep(
            {**sweep, "case_index": index}, None, odd="default", drawn=task, seed=1
        )
        assert case == cases[index]
        assert task.of(default_odd()) == whole.of(default_odd())


def test_a_sample_is_kept_when_one_of_its_cases_is() -> None:
    """With distributions, one draw makes several cases; it counts as covered
    when the filter keeps any of them."""
    gap = "scenario.gap_m"
    sweep: dict[str, Any] = {
        "odd_sample": {"count": 6, "strategy": "coverage"},
        "constraints": {gap: [{"type": "uniform", "low": 0.0, "high": 10.0}]},
        "samples": 3,
        "seed": 2,
        "tags": {"near": f"{gap} < 3"},
        "case_tags_filter": ["near"],
    }
    drawn = OddDraws()
    cases = expand_sweep(sweep, None, odd="default", drawn=drawn, seed=1)
    unfiltered = {k: v for k, v in sweep.items() if k != "case_tags_filter"}
    every = _drawn_of(expand_sweep(unfiltered, None, odd="default", seed=1))
    recorded = _batch_record(drawn)
    assert len(every) == 6 and 0 < len(recorded) < 6
    # Some of the draws kept had a case of theirs dropped too.
    assert len(recorded) < len(cases) < 3 * len(recorded)
    # In the order drawn, each with a case kept.
    assert recorded == _drawn_of(cases)
    assert recorded == [d for d in every if d in recorded]


def test_nothing_dropped_records_every_draw() -> None:
    drawn = OddDraws()
    sweep = {"odd_sample": {"count": 6, "strategy": "coverage"}}
    cases = expand_sweep(sweep, None, odd="default", drawn=drawn, seed=1)
    assert len(cases) == 6
    assert _batch_record(drawn) == _drawn_of(cases)


# ---------------------------------------------------------------------------
# Recording the cases and their outcomes; the flaky search
# ---------------------------------------------------------------------------


def _decoded(case: list[str]):
    from autoware_carla_scenario.odd.sampler import ODD_CASE_KEY, decode_case

    (encoded,) = [
        o.split("=", 1)[1] for o in case if o.startswith(f"++{ODD_CASE_KEY}=")
    ]
    return decode_case(encoded)


def test_a_drawn_case_travels_to_its_run_whole() -> None:
    cfg = OmegaConf.create(
        {"odd": "default", "sweep": {"odd_sample": {"count": 2, "seed": 1}}}
    )
    for case in expand_config(cfg):
        sample, space = _decoded(case)
        # What the run is given is the case's own settings.
        assert [o for o in case if not o.startswith("++")] == sample.overrides
        assert sample.flaky is None
        assert set(space.names) == set(sample.values)


def test_the_flaky_search_learns_from_the_runs_recorded_before(tmp_path: Path) -> None:
    from openodd import CoverageCollector

    sweep: dict[str, Any] = {
        "odd_sample": {"count": 20, "seed": 3, "strategy": "coverage"}
    }
    cfg = OmegaConf.create({"odd": "default", "sweep": sweep})
    # A first sweep, run: heavy fog fails, as the runner would record it.
    for i, case in enumerate(expand_config(cfg)):
        sample, space = _decoded(case)
        collector = CoverageCollector([])
        collector.record_case(sample, space)
        collector.record_outcome(sample.values[_FOG] >= 450.0)
        (tmp_path / f"run{i}").mkdir()
        collector.write(tmp_path / f"run{i}" / "S_coverage.json", "S")

    sweep["odd_sample"]["coverage_from"] = [str(tmp_path)]
    sweep["odd_sample"]["flaky"] = {"explore_fraction": 1.0, "coverage_depth": 0}
    second = [
        _decoded(c)[0]
        for c in expand_config(OmegaConf.create({"odd": "default", "sweep": sweep}))
    ]
    assert all(s.flaky is not None for s in second)
    report = load_and_merge([tmp_path])
    assert len(report.cases) == 20 and all(c.passed is not None for c in report.cases)
    assert "## Flaky cases" in report.to_markdown()


def test_an_unknown_flaky_field_is_refused() -> None:
    from autoware_carla_scenario.odd.sampler import search_from_config

    with pytest.raises(ValueError, match="flaky: unknown fields"):
        search_from_config({"flaky": {"bogus": 1}}, odd=_weather_odd())
    with pytest.raises(ValueError, match="flaky: unknown fields"):
        check_sample_settings({"flaky": {"bogus": 1}})
    with pytest.raises(ValueError, match="search_from_config"):
        sampler_from_config({"flaky": True}, odd=_weather_odd())


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({5: 1, "zz": 2}, r"sweep\.odd_sample: unknown fields \['zz', 5\]"),
        (
            {16**5000: 1},
            r"sweep\.odd_sample: unknown fields \[an integer of about 10\*\*6020\]",
        ),
        (
            {"flaky": {5: 1, "zz": 1}},
            r"sweep\.odd_sample\.flaky: unknown fields \['zz', 5\]",
        ),
        (
            {"flaky": {16**5000: 1}},
            r"sweep\.odd_sample\.flaky: unknown fields "
            r"\[an integer of about 10\*\*6020\]",
        ),
    ],
)
def test_unknown_fields_that_are_no_strings_are_named(
    raw: dict[Any, Any], message: str
) -> None:
    """A key that is no string (YAML's ``5:``, or an integer too long for
    ``repr()``) is named among the unknown fields, not a bare ``TypeError``
    from sorting it with the strings or a ``ValueError`` from showing it
    (#2974)."""
    from autoware_carla_scenario.odd.sampler import search_from_config

    with pytest.raises(ValueError, match=message):
        search_from_config(raw, odd=_weather_odd())
    if "flaky" in raw:
        with pytest.raises(ValueError, match=message):
            check_sample_settings(raw)


def test_unknown_string_fields_keep_their_order() -> None:
    """The names that are strings are listed as ``sorted()`` lists them, as
    before #2974, the others after them."""
    from autoware_carla_scenario.odd.sampler import search_from_config

    raw: dict[Any, Any] = {"it's": 1, 5: 1, "a": 1}
    with pytest.raises(ValueError, match=r"\['a', \"it's\", 5\]"):
        search_from_config(raw, odd=_weather_odd())


def test_unknown_fields_sorted_does_compare_keep_its_order() -> None:
    """Names ``sorted()`` can compare (all integers) are listed in its order,
    as before #2974: ``[9, 10]``, not ``[10, 9]``."""
    from autoware_carla_scenario.odd.sampler import search_from_config

    raw: dict[Any, Any] = {"flaky": {10: 1, 9: 1}}
    with pytest.raises(ValueError, match=r"flaky: unknown fields \[9, 10\]"):
        search_from_config(raw, odd=_weather_odd())


def test_a_huge_count_is_refused_through_the_sweep() -> None:
    """A count openodd's sampler cannot take is refused naming
    ``sweep.odd_sample.count``, not a bare ``OverflowError`` (#2974)."""
    config = OmegaConf.create({"sweep": {"odd_sample": {"count": 10**400}}})
    with pytest.raises(ValueError, match=r"sweep\.odd_sample\.count must be at most"):
        expand_config(config, [])


@pytest.mark.parametrize("count", [MAX_SAMPLE_COUNT + 1, 2**32, 2**61, 2**63 - 1])
def test_a_count_too_large_to_draw_is_refused(count: int) -> None:
    """openodd's sampler reserves room for every case: ``2**32`` aborted the
    process and ``2**61`` raised a ``PanicException`` past ``except
    Exception`` (#2975).  Refused naming the key, before anything is drawn."""
    message = (
        rf"^sweep\.odd_sample\.count must be at most {MAX_SAMPLE_COUNT}, got {count}$"
    )
    with pytest.raises(ValueError, match=message):
        sample_count({"count": count})
    with pytest.raises(ValueError, match=message):
        check_sample_settings({"count": count})
    with pytest.raises(ValueError, match=message):
        search_from_config({"count": count}, odd=_weather_odd())
    config = OmegaConf.create({"sweep": {"odd_sample": {"count": count}}})
    with pytest.raises(ValueError, match=r"sweep\.odd_sample\.count must be at most"):
        expand_config(config, [])


def test_the_largest_count_is_taken() -> None:
    assert sample_count({"count": MAX_SAMPLE_COUNT}) == MAX_SAMPLE_COUNT
    assert sample_count({"count": float(MAX_SAMPLE_COUNT)}) == MAX_SAMPLE_COUNT


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (
            {"b": 2**1100},
            r"knobs\.a\.values\.b: expected a value a float can hold, got 1358\d+$",
        ),
        (
            {"b": -(2**1100)},
            r"knobs\.a\.values\.b: expected a value a float can hold",
        ),
        (
            {"b": [0, 2**1100]},
            r"knobs\.a\.values\.b: expected a value a float can hold",
        ),
        (
            {"b": (2**1100, 1)},
            r"knobs\.a\.values\.b: expected a value a float can hold",
        ),
        (
            {2**1100: 1},
            r"knobs\.a\.values\.\d+: expected a bucket label a float can hold",
        ),
        (
            {16**5000: 1},
            r"knobs\.a\.values\.an integer of about 10\*\*6020: expected a bucket label",
        ),
    ],
)
def test_a_knob_value_too_large_for_a_float_is_refused(
    values: dict[Any, Any], message: str
) -> None:
    """openodd reads a knob's values (and numeric labels) with ``float()``: an
    integer too large for one was a bare ``OverflowError`` (#2975)."""
    raw = {"knobs": {"a": {"key": "x", "values": values}}}
    with pytest.raises(ValueError, match=message):
        check_sample_settings(raw)
    with pytest.raises(ValueError, match=message):
        controls_from_mapping(raw["knobs"], "sweep.odd_sample.knobs")


@pytest.mark.parametrize(
    "values",
    [
        {"b": 2**60},
        {"b": [0, 2**60]},
        {"b": "x"},
        {"b": True},
        {"b": 1.5},
        {"b": {"c": 2**1100}},
        {5: 1},
    ],
)
def test_a_knob_value_a_float_can_hold_is_taken(values: dict[Any, Any]) -> None:
    knobs = controls_from_mapping({"a": {"key": "x", "values": values}}, "knobs")
    assert set(knobs) == {"a"}


def test_a_key_too_long_to_show_is_named_through_the_sweep() -> None:
    """A YAML key that reads as an integer too long for ``str()`` (an explicit
    hex key) is named by the sweep's ODD sample, not a bare ``ValueError``
    from naming its keys (#2974)."""
    from autoware_carla_scenario.sweeper.expand import _with_odd_samples

    config = OmegaConf.create(
        "sweep:\n  odd_sample:\n    ? 0x" + "f" * 5000 + "\n    : 1\n"
    )
    with pytest.raises(
        ValueError,
        match=r"sweep\.odd_sample: unknown fields .*an integer of about 10\*\*6020",
    ):
        _with_odd_samples([[]], config.sweep.odd_sample, None)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"odd": 16**5000}, r"sweep\.odd_sample\.odd: expected"),
        ({"strategy": 16**5000}, r"sweep\.odd_sample\.strategy: expected"),
        ({"knobs": 16**5000}, r"sweep\.odd_sample\.knobs: expected"),
        ({"coverage_from": 16**5000}, r"sweep\.odd_sample\.coverage_from: expected"),
        ({"knobs": {16**5000: {}}}, r"knobs\.an integer of about 10\*\*6020\.key"),
        ({"knobs": {"a": 16**5000}}, r"knobs\.a: expected a key or a mapping"),
        ({"knobs": {"a": {"key": 16**5000}}}, r"knobs\.a\.key: expected a config key"),
        (
            {"knobs": {"a": {"key": "x", "target": 16**5000}}},
            r"knobs\.a\.target: expected",
        ),
        (
            {"knobs": {"a": {"key": "x", "integer": 16**5000}}},
            r"knobs\.a\.integer: expected",
        ),
        (
            {"knobs": {"a": {"key": "x", "quantity": 16**5000}}},
            r"knobs\.a\.quantity: expected",
        ),
        (
            {"knobs": {"a": {"key": "x", "values": 16**5000}}},
            r"knobs\.a\.values: expected",
        ),
        (
            {"knobs": {"a": {"key": "x", "range": [16**5000, 0]}}},
            r"knobs\.a\.range: expected",
        ),
        (
            {"knobs": {"a": {"key": "x", "range": [16**5000, "a"]}}},
            r"knobs\.a\.range: expected",
        ),
        (
            {"knobs": {"a": {"key": "x", "scale": 16**5000}}},
            r"knobs\.a\.scale: expected a finite",
        ),
        (
            {"knobs": {"a": {"key": "x", "offset": 16**5000}}},
            r"knobs\.a\.offset: expected a finite",
        ),
        (
            {"knobs": {"a": {"key": "x", 16**5000: 1}}},
            r"knobs\.a\.an integer of about 10\*\*6020: unknown field",
        ),
        ({"tire_friction": [16**5000]}, r"tire_friction must be true or false"),
        ({"visibility": [16**5000]}, r"visibility must be true or false"),
        ({"seed": [16**5000]}, r"seed must be a whole number"),
        (
            {"knobs": {"a": {"key": "x", "range": [0, 2**1100]}}},
            r"knobs\.a\.range: expected \[low, high\] with ends a float can hold",
        ),
        (
            {"knobs": {"a": {"key": "x", "limits": [None, 2**1100]}}},
            r"knobs\.a\.limits: expected \[low, high\] with ends a float can hold",
        ),
        ({"count": 2**64}, r"sweep\.odd_sample\.count must be at most"),
        ({"count": 10**400}, r"sweep\.odd_sample\.count must be at most"),
    ],
)
def test_a_setting_too_long_to_show_is_named(raw: dict[Any, Any], message: str) -> None:
    """An integer too long for ``repr()`` given as a ``sweep.odd_sample``
    setting, or as a knob's name, is described, not a bare ``ValueError``
    from showing it (#2974)."""
    with pytest.raises(ValueError, match=message):
        check_sample_settings(raw)


def test_a_knob_named_by_an_integer_too_long_to_show_is_read() -> None:
    """openodd names a knob ``str(name)``: one named by an integer too long for
    it is read under its description, not a bare ``ValueError`` (#2974)."""
    check_sample_settings({"knobs": {16**5000: {"key": "x"}}})


@pytest.mark.parametrize(
    "flaky", [True, {}, {"scenario": "cut_in/left"}, "true", " On ", 1]
)
def test_sampler_from_config_refuses_any_flaky_search(flaky: Any) -> None:
    # ``{}`` is falsy, but search_from_config reads it as ``true``: the defaults.
    with pytest.raises(ValueError, match="needs search_from_config"):
        sampler_from_config({"count": 1, "flaky": flaky}, odd=_weather_odd())


@pytest.mark.parametrize(
    "raw",
    [
        {"count": 1},
        {"count": 1, "flaky": None},
        {"count": 1, "flaky": False},
        {"count": 1, "flaky": "false"},
        {"count": 1, "flaky": "off"},
        {"count": 1, "flaky": 0},
    ],
)
def test_sampler_from_config_takes_no_flaky_search(raw: dict[str, Any]) -> None:
    sampler, count = sampler_from_config(raw, odd=_weather_odd())
    assert count == 1
    assert sampler is not None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({}, None),
        ({"flaky": None}, None),
        ({"flaky": False}, None),
        ({"flaky": 0}, None),
        ({"flaky": "false"}, None),
        ({"flaky": " Off "}, None),
        ({"flaky": "no"}, None),
        ({"flaky": True}, {}),
        ({"flaky": 1}, {}),
        ({"flaky": "true"}, {}),
        ({"flaky": "ON"}, {}),
        ({"flaky": {}}, {}),
        ({"flaky": {"scenario": "s", "pool": 4}}, {"scenario": "s", "pool": 4}),
    ],
)
def test_sample_flaky_reads_a_mapping_or_a_switch(
    raw: dict[str, Any], expected: Any
) -> None:
    """``flaky`` is read as its sibling switches are (#2269): check_flag."""
    assert sample_flaky(raw) == expected
    check_sample_settings(raw)


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("", "''"),
        ("ture", "'ture'"),
        (2, "2"),
        (0.0, "0.0"),
        (1.5, "1.5"),
        ([], "[]"),
        (["pool"], "['pool']"),
        pytest.param(10**5000, "an integer of about 10**5000", id="huge-integer"),
    ],
)
def test_a_bad_flaky_is_refused_naming_its_key_and_value(
    value: Any, shown: str
) -> None:
    """Before anything is drawn, by every reader (#2269)."""
    message = (
        "^sweep.odd_sample.flaky: expected a mapping, or true or false, "
        f"got {re.escape(shown)}$"
    )
    raw = {"count": 2, "flaky": value}
    with pytest.raises(ValueError, match=message):
        sample_flaky(raw)
    with pytest.raises(ValueError, match=message):
        check_sample_settings(raw)
    with pytest.raises(ValueError, match=message):
        search_from_config(raw, odd=_weather_odd())
    with pytest.raises(ValueError, match=message):
        sampler_from_config(raw, odd=_weather_odd())


@pytest.mark.parametrize(("value", "searches"), [("true", True), ("false", False)])
def test_a_flaky_switch_given_as_text_means_what_it_says(
    value: str, searches: bool
) -> None:
    _sampler, search, _count = search_from_config(
        {"count": 1, "flaky": value}, odd=_weather_odd()
    )
    assert (search is not None) is searches


def test_a_run_reads_its_case_back_from_the_override() -> None:
    from autoware_carla_scenario.examples.run import _compose_config, _odd_case

    cfg = OmegaConf.create(
        {"odd": "default", "sweep": {"odd_sample": {"count": 1, "seed": 1}}}
    )
    case = expand_config(cfg)[0]
    drawn, space = _decoded(case)
    run_case = _odd_case(_compose_config("cut_in/left", case))
    assert run_case is not None
    assert run_case[0] == drawn and run_case[1] == space
    assert _odd_case(_compose_config("cut_in/left", [])) is None


# ---------------------------------------------------------------------------
# The road a case is on: the attributes the map decides
# ---------------------------------------------------------------------------


def _road_odd() -> OddDefinition:
    return OddDefinition(
        "road",
        [
            OddAttribute("scenery.junction", lambda world: None, values=[True, False]),
            OddAttribute(
                "scenery.speed_limit",
                lambda world: None,
                unit="km/h",
                buckets=[0, 30, 60, 90],
            ),
            # What a run sets, so there is something to draw without a map.
            OddAttribute("environment.rain", rain, values=INTENSITY_LEVELS),
        ],
    )


#: The value a lanelet reads, by its bucket, in the road tests.
_VALUES: dict[str, Any] = {
    "true": True,
    "false": False,
    "[0, 30)": 20.0,
    "[30, 60)": 50.0,
}


def _on_road(monkeypatch, buckets: list[dict[str, str]]) -> None:
    from autoware_carla_scenario.sweeper import expand as expand_module

    monkeypatch.setattr(
        expand_module,
        "_lanelet_cases",
        lambda sweep, lanelet_map: (
            [[f"ego.spawn_lanelet_id={i + 1}"] for i in range(len(buckets))],
            [i + 1 for i in range(len(buckets))],
        ),
    )
    readings = [
        {name: (label, _VALUES[label]) for name, label in b.items()} for b in buckets
    ]
    monkeypatch.setattr(
        expand_module,
        "_case_readings",
        lambda lanelets, definition, lanelet_map: readings,
    )


def _recorded(case: list[str]) -> Any:
    from autoware_carla_scenario.odd.sampler import ODD_CASE_KEY, decode_case

    encoded = next(o for o in case if o.startswith(f"++{ODD_CASE_KEY}="))
    sample, _space = decode_case(encoded.split("=", 1)[1])
    return sample


def _drawn(case: list[str]) -> dict[str, str]:
    return _recorded(case).buckets


def test_each_case_goes_on_a_lanelet_in_the_buckets_drawn(monkeypatch) -> None:
    buckets = [
        {"scenery.junction": "true", "scenery.speed_limit": "[30, 60)"},
        {"scenery.junction": "false", "scenery.speed_limit": "[30, 60)"},
        {"scenery.junction": "false", "scenery.speed_limit": "[0, 30)"},
    ]
    _on_road(monkeypatch, buckets)
    sweep = {
        "constraints": {"ego.spawn_lanelet_id": [{}]},
        "odd_sample": {"count": 12, "seed": 3},
    }

    cases = expand_sweep(sweep, object(), (), odd=_road_odd())

    by_lanelet = {f"ego.spawn_lanelet_id={i + 1}": b for i, b in enumerate(buckets)}
    for case in cases:
        drawn = _drawn(case)
        on = by_lanelet[case[0]]
        assert drawn["scenery.junction"] == on["scenery.junction"]
        assert drawn["scenery.speed_limit"] == on["scenery.speed_limit"]
        # The knobs' own setting is no override of the run.
        assert not any(o.startswith("_odd_map.") for o in case)
    # Only the buckets some lanelet is in are drawn, and every one of them.
    assert {_drawn(c)["scenery.speed_limit"] for c in cases} == {"[0, 30)", "[30, 60)"}
    assert {_drawn(c)["scenery.junction"] for c in cases} == {"true", "false"}


def test_without_a_map_the_cases_are_taken_in_turn(monkeypatch) -> None:
    _on_road(monkeypatch, [{"scenery.junction": "true"}, {"scenery.junction": "false"}])
    sweep = {
        "constraints": {"ego.spawn_lanelet_id": [{}]},
        "odd_sample": {"count": 4, "seed": 3},
    }

    cases = expand_sweep(sweep, None, (), odd=_road_odd())

    assert [c[0] for c in cases] == [
        "ego.spawn_lanelet_id=1",
        "ego.spawn_lanelet_id=2",
    ] * 2


def test_a_knob_the_sweep_gives_is_not_replaced_by_the_map(monkeypatch) -> None:
    from autoware_carla_scenario.sweeper.expand import _map_knobs

    knobs = _map_knobs(
        _road_odd(),
        [{"scenery.junction": "true", "scenery.speed_limit": "[30, 60)"}],
        {"scenery.junction": {"key": "x"}},
    )

    assert set(knobs) == {"scenery.speed_limit"}
    assert knobs["scenery.speed_limit"]["values"] == {"[30, 60)": [30.0, 60.0]}


def test_a_case_records_its_lanelet_s_values_not_the_draw(monkeypatch) -> None:
    _on_road(
        monkeypatch,
        [
            {"scenery.junction": "true", "scenery.speed_limit": "[30, 60)"},
            {"scenery.junction": "false", "scenery.speed_limit": "[0, 30)"},
        ],
    )
    sweep = {
        "constraints": {"ego.spawn_lanelet_id": [{}]},
        "odd_sample": {"count": 8, "seed": 5},
    }

    for case in expand_sweep(sweep, object(), (), odd=_road_odd()):
        recorded = _recorded(case)
        expected = 50.0 if case[0] == "ego.spawn_lanelet_id=1" else 20.0
        assert recorded.values["scenery.speed_limit"] == pytest.approx(expected)
        assert not any(o.startswith("_odd_map.") for o in recorded.overrides)


def test_cases_in_the_same_buckets_are_run_in_turn(monkeypatch) -> None:
    # One junction lanelet and three that are not: every draw that is not in
    # a junction goes on one of the three, the least run first.
    _on_road(
        monkeypatch,
        [{"scenery.junction": "true"}] + [{"scenery.junction": "false"}] * 3,
    )
    sweep = {
        "constraints": {"ego.spawn_lanelet_id": [{}]},
        "odd_sample": {"count": 12, "seed": 2},
    }

    cases = expand_sweep(sweep, object(), (), odd=_road_odd())

    off = Counter(c[0] for c in cases if _drawn(c)["scenery.junction"] == "false")
    assert set(off) == {f"ego.spawn_lanelet_id={i}" for i in (2, 3, 4)}
    assert max(off.values()) - min(off.values()) <= 1


def test_too_few_fitting_draws_go_on_the_nearest_case(caplog) -> None:
    from autoware_carla_scenario.sweeper.expand import _on_some_case

    def sample(junction: str, limit: str) -> Any:
        return SimpleNamespace(
            buckets={"scenery.junction": junction, "scenery.speed_limit": limit}
        )

    fits, misfit = sample("true", "[30, 60)"), sample("true", "[0, 30)")
    sampler = SimpleNamespace(sample=lambda count: [misfit, fits] + [misfit] * 38)
    buckets = [{"scenery.junction": "true", "scenery.speed_limit": "[30, 60)"}]

    chosen = _on_some_case(
        sampler, 2, buckets, ["scenery.junction", "scenery.speed_limit"]
    )

    assert chosen == [fits, misfit]
    assert "Only 1 of 40" in caplog.text


# A lanelet leaves some attributes undecided -- junction_type off a junction,
# lane_count in one -- and a knob draws only buckets: drawn in a junction and
# with a lane count, no case fit any lanelet (#4435).


def _placed(monkeypatch) -> list[tuple[dict[str, Any], dict[str, str]]]:
    """Each drawn case's buckets as it is put on a case, and that case's
    buckets, as expand chooses them."""
    from autoware_carla_scenario.sweeper import expand as expand_module

    placed: list[tuple[dict[str, Any], dict[str, str]]] = []
    choose = expand_module._choose_cases

    def spy(drawn: Any, buckets: Any, attributes: Any) -> Any:
        indices, full = choose(drawn, buckets, attributes)
        placed.extend((dict(d), buckets[i]) for d, i in zip(drawn, indices))
        return indices, full

    monkeypatch.setattr(expand_module, "_choose_cases", spy)
    return placed


def _on_its_lanelet(drawn: dict[str, Any], on: dict[str, str]) -> bool:
    """Whether a case drawn in *drawn* (``None``: undecided) is on a lanelet
    in *on* in every bucket: an undecided one on a lanelet leaving it out."""
    return all(on.get(a) == label for a, label in drawn.items())


@pytest.fixture(scope="module")
def nishishinjuku_map() -> Any:
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    data = Path(__file__).resolve().parents[3] / "data"
    return load_lanelet2_map(
        data / "nishishinjuku.osm", data / "nishishinjuku_carla.xodr"
    )


def test_picks_that_decide_other_attributes_each_fit_a_case(
    monkeypatch, caplog, nishishinjuku_map: Any
) -> None:
    from autoware_carla_scenario.sweeper import expand as expand_module

    # 203 (4 lanes), the junction lanelet 411 and 207 (2 lanes): 411 has no
    # lane count, the other two no junction type.
    picks = [203, 411, 207]
    monkeypatch.setattr(
        expand_module,
        "_lanelet_cases",
        lambda sweep, lanelet_map: (
            [[f"ego.spawn_lanelet_id={p}"] for p in picks],
            list(picks),
        ),
    )
    placed = _placed(monkeypatch)
    sweep = {
        "constraints": {"ego.spawn_lanelet_id": [{}]},
        "odd_sample": {"count": 12, "seed": 3},
    }

    with caplog.at_level("INFO"):
        cases = expand_sweep(sweep, nishishinjuku_map, (), odd="default")

    assert len(cases) == len(placed) == 12
    # Every case is on a lanelet in every bucket it was drawn in.
    assert all(_on_its_lanelet(d, on) for d, on in placed)
    assert "fit a lanelet" not in caplog.text
    assert "12 of 12 on a lanelet in every bucket drawn" in caplog.text
    # Drawn only in buckets some pick is in; and each pick in turn.
    reached = {(a, b) for _d, on in placed for a, b in on.items()}
    for drawn, _on in placed:
        assert {(a, b) for a, b in drawn.items() if b is not None} <= reached
    assert {c[0] for c in cases} == {f"ego.spawn_lanelet_id={p}" for p in picks}
    # Each records its own lanelet's buckets: no lane count in the junction.
    for case in cases:
        recorded = {a.rsplit(".", 1)[-1] for a in _drawn(case)}
        junction = case[0] == "ego.spawn_lanelet_id=411"
        assert ("junction_type" in recorded) is junction
        assert ("lane_count" in recorded) is not junction


def test_one_junction_among_many_picks_is_not_drawn_for_every_case(
    monkeypatch,
) -> None:
    # One junction, which says nothing of the speed limit, and nine lanelets
    # that say nothing of the junction.
    buckets = [{"scenery.junction": "true"}] + [
        {"scenery.speed_limit": "[30, 60)" if i % 2 else "[0, 30)"} for i in range(9)
    ]
    _on_road(monkeypatch, buckets)
    placed = _placed(monkeypatch)
    sweep = {
        "constraints": {"ego.spawn_lanelet_id": [{}]},
        "odd_sample": {"count": 60, "seed": 4},
    }

    cases = expand_sweep(sweep, object(), (), odd=_road_odd())

    junction = [d.get("scenery.junction") == "true" for d, _on in placed]
    assert 0 < sum(junction) < len(junction)
    assert all(_on_its_lanelet(d, on) for d, on in placed)
    on_junction = [c[0] == "ego.spawn_lanelet_id=1" for c in cases]
    assert on_junction == junction
    # And the records say so: a junction case alone records the junction.
    for case, is_junction in zip(cases, on_junction):
        recorded = _drawn(case)
        assert ("scenery.junction" in recorded) is is_junction
        assert ("scenery.speed_limit" in recorded) is not is_junction


def test_picks_that_decide_the_same_attributes_are_drawn_as_before(
    monkeypatch,
) -> None:
    from autoware_carla_scenario.sweeper import expand as expand_module

    def undecided(*args: Any) -> Any:
        raise AssertionError("no attribute is undecided")

    # raising=False: master, which this pins, has no _road_drawn.
    monkeypatch.setattr(expand_module, "_road_drawn", undecided, raising=False)
    _on_road(
        monkeypatch,
        [
            {"scenery.junction": "true", "scenery.speed_limit": "[30, 60)"},
            {"scenery.junction": "false", "scenery.speed_limit": "[30, 60)"},
            {"scenery.junction": "false", "scenery.speed_limit": "[0, 30)"},
        ],
    )
    sweep = {
        "constraints": {"ego.spawn_lanelet_id": [{}]},
        "odd_sample": {"count": 12, "seed": 3},
    }

    cases = expand_sweep(sweep, object(), (), odd=_road_odd())

    # The lanelets and records drawn before #4435.
    assert [int(c[0].rsplit("=", 1)[1]) for c in cases] == MASTER_LANELETS
    assert [
        (_drawn(c)["scenery.junction"], _drawn(c)["environment.rain"]) for c in cases
    ] == MASTER_RECORDS


def test_an_attribute_a_maximal_pick_leaves_out_is_undecided_by_a_bucket_s_share() -> (
    None
):
    from autoware_carla_scenario.sweeper.expand import _undecided_shares

    knobs = {
        "a": {"values": {"x": "x"}},
        "b": {"values": {"1": [0.0, 1.0], "2": [1.0, 2.0]}},
        "c": {"values": {"y": "y"}},
    }
    # Two maximal sets, {a, c} and {b, c}; {c} and {} are neither.
    buckets = [{"a": "x", "c": "y"}, {"b": "1", "c": "y"}, {"c": "y"}, {}]

    assert _undecided_shares(buckets, knobs) == ({"a": 1 / 2, "b": 1 / 3}, [0, 1])
    # A pick deciding every attribute: nothing undecided, every pick placed.
    full = [{"a": "x", "b": "1", "c": "y"}, {"c": "y"}, {}]
    assert _undecided_shares(full, knobs) == ({}, [0, 1, 2])


@pytest.mark.parametrize(
    "deficient",
    [
        pytest.param({"scenery.junction": "false"}, id="untagged-speed-limit"),
        pytest.param({}, id="not-on-the-map"),
    ],
)
def test_a_pick_short_of_a_tag_takes_no_case_as_before(
    monkeypatch, deficient: dict[str, str]
) -> None:
    # Nine picks decide both, one decides less (no speed limit tag, or no
    # reading at all), one is a junction: some pick decides every attribute,
    # so nothing is drawn undecided and the deficient pick, which no case
    # fits, runs none -- as before #4435's fix.
    buckets = (
        [
            {
                "scenery.junction": "false",
                "scenery.speed_limit": "[30, 60)" if i % 2 else "[0, 30)",
            }
            for i in range(9)
        ]
        + [deficient]
        + [{"scenery.junction": "true", "scenery.speed_limit": "[30, 60)"}]
    )
    _on_road(monkeypatch, buckets)
    sweep = {
        "constraints": {"ego.spawn_lanelet_id": [{}]},
        "odd_sample": {"count": 200, "seed": 4},
    }

    cases = expand_sweep(sweep, object(), (), odd=_road_odd())

    assert len(cases) == 200
    assert not any(c[0] == "ego.spawn_lanelet_id=10" for c in cases)
    assert all("scenery.speed_limit" in _drawn(c) for c in cases)


#: Where the picks of test_picks_that_decide_the_same_attributes_are_drawn_as_
#: before put their cases, and what those record, before #4435.
MASTER_LANELETS = [2, 3, 2, 2, 1, 2, 2, 1, 1, 1, 1, 1]
MASTER_RECORDS = [
    ("false", "none"),
    ("false", "moderate"),
    ("false", "none"),
    ("false", "light"),
    ("true", "light"),
    ("false", "moderate"),
    ("false", "none"),
    ("true", "none"),
    ("true", "light"),
    ("true", "light"),
    ("true", "heavy"),
    ("true", "none"),
]


def test_a_derived_attribute_gets_no_knob_of_its_own() -> None:
    from autoware_carla_scenario.sweeper.expand import _map_knobs

    odd = _road_odd()
    derived = SimpleNamespace(
        name="scenery.junction", derived=True, item=odd.attributes[0].item
    )
    definition = SimpleNamespace(attributes=[derived, *odd.attributes[1:]])

    knobs = _map_knobs(
        definition,
        [{"scenery.junction": "true", "scenery.speed_limit": "[30, 60)"}],
        {},
    )

    assert set(knobs) == {"scenery.speed_limit"}


# A run's own override of a key a drawn case sets won at run time, while the
# case recorded (++odd_case), weathered and counted the value drawn (#1995).
def test_an_override_of_a_drawn_attribute_is_refused_naming_it() -> None:
    with pytest.raises(ValueError) as refused:
        expand_sweep(
            {"odd_sample": {"count": 2}},
            None,
            ["environment.time_of_day=night"],
            odd="default",
        )

    message = str(refused.value)
    assert f"environment.time_of_day is drawn by the ODD's {_TIME}" in message
    # And how to hold it instead.
    assert "sweep.odd_sample.knobs" in message


@pytest.mark.parametrize("prefix", ["", "+", "++", "~"])
def test_an_override_of_a_weather_effect_is_refused(prefix: str) -> None:
    override = f"{prefix}environment.sun_altitude_angle"
    if prefix != "~":
        override += "=10"
    with pytest.raises(
        ValueError,
        match=r"environment\.sun_altitude_angle follows from the conditions "
        r"each case draws, by the weather rules' carla_sun_altitude",
    ):
        expand_sweep({"odd_sample": {"count": 2}}, None, [override], odd="default")


def test_an_override_composed_into_the_config_is_refused_too() -> None:
    # scenario-expand and the UI compose the run's overrides into the config
    # and add them to each case themselves.
    cfg = OmegaConf.create(
        {"odd": "default", "sweep": {"odd_sample": {"count": 2, "seed": 1}}}
    )

    with pytest.raises(ValueError, match="environment.rainfall_rate_mm_h is drawn"):
        expand_config(cfg, composed=["environment.rainfall_rate_mm_h=3"])
    # Overrides of keys no case sets expand as before.
    assert expand_config(cfg, composed=["map=nishishinjuku", "ego.entity=x"]) == (
        expand_config(cfg)
    )


def test_a_knob_pins_what_an_override_would_have_set() -> None:
    # What the refusal recommends: the case records the label, and its
    # weather follows it.
    knob = {"key": "environment.time_of_day", "values": {"night": "night"}}
    cases = expand_sweep(
        {"odd_sample": {"count": 3, "knobs": {_TIME: knob}}}, None, (), odd="default"
    )

    for case in cases:
        assert "environment.time_of_day=night" in case
        sample, _space = decode_case(case[-1].split("=", 1)[1])
        assert sample.values[_TIME] == "night"
        (altitude,) = [o for o in case if o.startswith("environment.sun_altitude")]
        assert float(altitude.split("=", 1)[1]) < 0


@pytest.mark.parametrize(
    "override",
    [
        "environment.tire_friction=0.5",
        "environment.tire_friction_quantile=0.2",
        "++environment.visibility_quantile=0.2",
        "environment.visibility_m=40",
    ],
)
def test_an_override_of_the_grip_or_visibility_turns_that_draw_off(
    override: str,
) -> None:
    key = override.lstrip("+").split("=")[0]
    drawn = (
        "environment.tire_friction_quantile"
        if "tire_friction" in key
        else "environment.visibility_quantile"
    )
    other = (
        "environment.visibility_quantile"
        if drawn.endswith("tire_friction_quantile")
        else "environment.tire_friction_quantile"
    )

    for case in expand_sweep(
        {"odd_sample": {"count": 2}}, None, [override], odd="default"
    ):
        assert case[-1] == override
        assert not any(o.startswith(f"{drawn}=") for o in case[:-1])
        assert any(o.startswith(f"{other}=") for o in case)
        sample, space = decode_case(case[-2].split("=", 1)[1])
        assert f"quantile({drawn.split('.')[1]})" not in space.names


# A grip or a visibility in the scenario's own config did not turn the
# quantile draw off: each case still drew one, recorded but never run (#2750).
@pytest.mark.parametrize(
    "environment,off",
    [
        ({"tire_friction": 0.6}, "environment.tire_friction_quantile"),
        ({"tire_friction_quantile": 0.2}, "environment.tire_friction_quantile"),
        ({"visibility_m": 80.0}, "environment.visibility_quantile"),
        ({"visibility_quantile": 0.3}, "environment.visibility_quantile"),
    ],
)
def test_a_grip_or_visibility_in_the_config_turns_that_draw_off(
    environment: dict[str, float], off: str
) -> None:
    other = (
        "environment.visibility_quantile"
        if off.endswith("tire_friction_quantile")
        else "environment.tire_friction_quantile"
    )
    cfg = OmegaConf.create(
        {
            "odd": "default",
            "environment": {
                "tire_friction": None,
                "tire_friction_quantile": None,
                "visibility_m": None,
                "visibility_quantile": None,
                **environment,
            },
            "sweep": {"odd_sample": {"count": 2, "seed": 3}},
        }
    )

    for case in expand_config(cfg):
        assert not any(o.startswith(f"{off}=") for o in case)
        assert any(o.startswith(f"{other}=") for o in case)
        _sample, space = decode_case(case[-1].split("=", 1)[1])
        assert f"quantile({off.split('.')[1]})" not in space.names
    # As the same value given as the run's override does.
    plain = OmegaConf.create({"odd": "default", "sweep": cfg.sweep})
    ((key, value),) = environment.items()
    assert expand_config(cfg) == [
        case[:-1] for case in expand_config(plain, [f"environment.{key}={value}"])
    ]


# An override of a parent key of a drawn one replaced the value drawn, while
# the case recorded it: only an exact key was refused (#2750).
@pytest.mark.parametrize(
    "override",
    [
        "environment={time_of_day: night}",
        "+environment={time_of_day: night, foo: 1}",
        "environment=null",
        "~environment",
        "++environment.time_of_day.extra=1",
    ],
)
def test_an_override_over_or_under_a_drawn_key_is_refused(override: str) -> None:
    with pytest.raises(ValueError) as refused:
        expand_sweep({"odd_sample": {"count": 2}}, None, [override], odd="default")

    message = str(refused.value)
    key = override.lstrip("~+").split("=")[0]
    # One reason for the argument, naming what it sets and what draws it.
    assert f"{key} sets " in message
    assert f"environment.time_of_day (drawn by the ODD's {_TIME})" in message
    assert "sweep.odd_sample.knobs" in message
    assert message.count(f"{key} sets ") == 1


def _traffic_odd() -> OddDefinition:
    from autoware_carla_scenario.odd.backend import BUILT_IN_PROBES

    probe, unit = BUILT_IN_PROBES["vehicle_speed_factor_mean"]
    return OddDefinition(
        "traffic",
        [OddAttribute("behaviour.speed", probe, unit=unit, buckets=[0.5, 1.0, 1.5])],
    )


# Hydra merges a mapping into the node, and a value that is no mapping at a
# parent key selects a config group: neither sets a drawn key under it, and
# refusing them refused every run choosing its scenario or traffic (#2750).
@pytest.mark.parametrize(
    "override",
    [
        "traffic.vehicles.speed_factor={std: 0.1}",
        "traffic.vehicles={lane_changes: true}",
        "traffic=sumo",
        "traffic=traffic_manager",
        "environment={time_of_day: night}",
    ],
)
def test_an_override_over_a_drawn_key_that_does_not_set_it_is_not_refused(
    override: str,
) -> None:
    cases = expand_sweep(
        {"odd_sample": {"count": 2, "seed": 1}}, None, [override], odd=_traffic_odd()
    )

    for case in cases:
        assert case[-1] == override
        assert any(o.startswith("traffic.vehicles.speed_factor.mean=") for o in case)
        # The grip is still drawn: the mapping keeps it.
        quantiles = set(_quantiles(case))
        assert "environment.tire_friction_quantile" in quantiles
        if not override.startswith("environment="):
            # Nor the ODD nor any override names a cause of the visibility,
            # so none is drawn (#3391).  (environment={time_of_day: night}
            # names one; an exact-key reader of the run's overrides does not
            # see inside the mapping, but a run reads it from its composed
            # config.)
            assert "environment.visibility_quantile" not in quantiles


def test_a_scenario_group_selection_expands_with_its_drawn_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `scenario=cut_in/left` lies over every scenario.* key the cut-in's
    # controls draw; it selects the group, and sets none of them (#2750).
    from hydra import compose, initialize_config_dir

    from autoware_carla_scenario.examples import conf as conf_package

    # The map config's default files are relative to the repository root.
    monkeypatch.chdir(Path(__file__).resolve().parents[3])

    conf_dir = str(Path(conf_package.__file__).parent.resolve())
    for extra in ([], ["traffic=sumo"]):
        arguments = [
            "scenario=cut_in/left",
            "+sweep.odd_sample.count=1",
            "+sweep.odd_sample.seed=0",
            *extra,
        ]
        with initialize_config_dir(config_dir=conf_dir, version_base=None):
            cfg = compose(config_name="config", overrides=arguments)

        (case,) = expand_config(cfg, arguments)

        assert any(o.startswith("scenario.") for o in case[: -len(arguments)])
        assert case[-len(arguments) :] == arguments


def _quantiles(case: list[str]) -> dict[str, float]:
    return {
        o.split("=")[0]: float(o.split("=", 1)[1])
        for o in case
        if o.startswith(
            ("environment.tire_friction_quantile=", "environment.visibility_quantile=")
        )
    }


# The grip's and the visibility's quantiles were drawn after the case, from
# its index, apart from its values and space: the flaky search saw two cases
# alike with unrelated grips (#1995).
@pytest.mark.parametrize("flaky", [None, {}])
def test_the_grip_and_visibility_quantiles_are_parameters_of_the_case(
    flaky: Any,
) -> None:
    odd_sample: dict[str, Any] = {"count": 4, "seed": 5}
    if flaky is not None:
        odd_sample["flaky"] = flaky

    cases = expand_sweep({"odd_sample": odd_sample}, None, (), odd="default")

    for case in cases:
        sample, space = decode_case(case[-1].split("=", 1)[1])
        quantiles = _quantiles(case)
        assert set(quantiles) == {
            "environment.tire_friction_quantile",
            "environment.visibility_quantile",
        }
        # In the space the flaky search learns in, over [0, 1] ...
        assert space.numeric["quantile(tire_friction_quantile)"] == (0.0, 1.0)
        assert space.numeric["quantile(visibility_quantile)"] == (0.0, 1.0)
        # ... and recorded with the case, as the value its run is given.
        assert sample.values["quantile(tire_friction_quantile)"] == pytest.approx(
            quantiles["environment.tire_friction_quantile"]
        )
        assert sample.values["quantile(visibility_quantile)"] == pytest.approx(
            quantiles["environment.visibility_quantile"]
        )
    # Reproducible.
    assert expand_sweep({"odd_sample": odd_sample}, None, (), odd="default") == cases


def test_the_flaky_search_moves_the_grip_and_visibility_quantiles() -> None:
    _sampler, search, _count = search_from_config(
        {"seed": 1, "flaky": {}}, odd="default"
    )
    assert search is not None
    assert {"quantile(tire_friction_quantile)", "quantile(visibility_quantile)"} <= (
        set(search.space.numeric)
    )
    case = search.sample(1)[0]
    near = dict(case.values)
    near["quantile(tire_friction_quantile)"] = (
        near["quantile(tire_friction_quantile)"] + 0.5
    ) % 1.0
    # Cases alike but for their grip are apart in the space it learns in.
    assert search.space.encode(case) != search.space.encode(near)


def test_a_knob_that_sets_the_grip_draws_no_quantile_for_it() -> None:
    from openodd import ParameterSpace

    sampler, _count = sampler_from_config(
        {
            "seed": 1,
            "knobs": {
                _RAINFALL: {"key": "environment.tire_friction", "range": [0.3, 1.0]}
            },
        },
        odd="default",
    )

    space = ParameterSpace.of(sampler)
    assert "quantile(tire_friction_quantile)" not in space.names
    assert "quantile(visibility_quantile)" in space.names


# An ODD of CARLA's own weather fields names no condition: the run derives no
# visibility from them (resolve_environment), so a visibility quantile drawn
# for it was recorded and searched over for nothing (#3391).
def test_a_case_that_names_no_cause_of_the_visibility_draws_no_quantile() -> None:
    from openodd import ParameterSpace

    sampler, search, _count = search_from_config(
        {"count": 4, "seed": 1, "flaky": {}}, odd=_weather_odd()
    )

    assert search is not None
    for case in sampler.sample(4):
        assert not any(
            o.startswith("environment.visibility_quantile=") for o in case.overrides
        )
        assert "visibility_quantile" not in case.quantities
        # The grip's still is: it changes the dry road's grip too.
        assert any(
            o.startswith("environment.tire_friction_quantile=") for o in case.overrides
        )
    names = ParameterSpace.of(sampler).names
    assert "quantile(visibility_quantile)" not in names
    assert "quantile(tire_friction_quantile)" in names
    assert "quantile(visibility_quantile)" not in search.space.names


@pytest.mark.parametrize(
    "key",
    [
        "environment.rainfall_rate_mm_h",
        "environment.fog_visibility_range_m",
        "environment.time_of_day",
    ],
)
def test_a_cause_of_the_visibility_the_config_names_draws_its_quantile(
    key: str,
) -> None:
    from openodd import ParameterSpace

    values = {key: "night" if key.endswith("time_of_day") else 5.0}
    sampler, _search, _count = search_from_config(
        {"count": 2, "seed": 1}, odd=_weather_odd(), config_value=values.get
    )

    assert "quantile(visibility_quantile)" in ParameterSpace.of(sampler).names
    for case in sampler.sample(2):
        assert any(
            o.startswith("environment.visibility_quantile=") for o in case.overrides
        )


# A cause the sweep itself sets -- its grid, or a distribution drawn after the
# ODD's cases -- has the run derive a visibility: the quantile is drawn.
@pytest.mark.parametrize(
    "constraint",
    [
        {"type": "values", "values": [5.0, 20.0]},
        {"type": "uniform", "low": 1.0, "high": 30.0},
    ],
)
def test_a_cause_of_the_visibility_the_sweep_sets_draws_its_quantile(
    constraint: dict[str, Any],
) -> None:
    sweep = {
        "constraints": {"environment.rainfall_rate_mm_h": [constraint]},
        "odd_sample": {"seed": 1},
    }

    cases = expand_sweep(sweep, None, (), odd=_weather_odd())

    assert cases
    for case in cases:
        assert any(o.startswith("environment.rainfall_rate_mm_h=") for o in case)
        assert "environment.visibility_quantile" in _quantiles(case)
        _sample, space = decode_case(
            next(o for o in case if o.lstrip("+").startswith("odd_case=")).split(
                "=", 1
            )[1]
        )
        assert "quantile(visibility_quantile)" in space.names


def test_a_cause_the_visibility_does_not_read_draws_no_quantile() -> None:
    from openodd import ParameterSpace

    # The wind is a cause, but no part of the visibility reads it.
    values = {"environment.wind_speed_kmh": 20.0}
    sampler, _search, _count = search_from_config(
        {"count": 2, "seed": 1}, odd=_weather_odd(), config_value=values.get
    )

    assert "quantile(visibility_quantile)" not in ParameterSpace.of(sampler).names


@pytest.mark.parametrize(
    ("key", "drawn"),
    [
        ("environment.rainfall_rate_mm_h", False),
        ("environment.fog_visibility_range_m", True),
    ],
)
def test_the_causes_of_the_visibility_follow_the_environment_rules(
    tmp_path: Path, key: str, drawn: bool
) -> None:
    import yaml
    from openodd import ParameterSpace

    import autoware_carla_scenario.weather_rules as weather_rules

    # Rules whose visibility reads the fog alone (each part merged over the
    # bundled one of its name): the rain no longer shortens it, so a
    # rainfall rate leaves the run without one.
    doc = yaml.safe_load(
        (Path(weather_rules.__file__).parent / "weather_rules.yaml").read_text()
    )
    visibility = doc["quantities"]["visibility"]
    fog = visibility["parts"]["fog"]
    visibility["parts"] = {name: fog for name in visibility["parts"]}
    doc["quantities"] = {"visibility": visibility}
    rules = tmp_path / "rules.yaml"
    rules.write_text(yaml.safe_dump(doc, sort_keys=False))

    values = {key: 5.0}
    sampler, _search, _count = search_from_config(
        {"count": 2, "seed": 1},
        odd=_weather_odd(),
        environment_rules=str(rules),
        config_value=values.get,
    )

    assert ("quantile(visibility_quantile)" in ParameterSpace.of(sampler).names) is (
        drawn
    )


def _chained_visibility_rules(path: Path) -> Path:
    """Rules whose visibility reads no cause but the light: the fog bounds it
    through CARLA's fog density, the rain through the road's wetness, which
    the precipitation the rainfall rate gives is worked out into."""
    path.write_text(
        "version: 3\ntaxonomy: {bundled: default}\nquantities:\n"
        "  visibility:\n    combine: min\n    parts:\n"
        "      fog:\n        at: {carla_fog_density: [0, 50, 100]}\n"
        "        uniform: {low: [250, 80, 10], high: [400, 120, 20]}\n"
        "      rain:\n        at: {carla_wetness: [0, 100]}\n"
        "        uniform: {low: [250, 60], high: [400, 90]}\n"
    )
    return path


# A cause the visibility reads through another quantity -- the fog through
# CARLA's fog density -- has the run derive a visibility as one it reads
# itself does (#4465).
@pytest.mark.parametrize(
    ("key", "drawn"),
    [
        ("environment.fog_visibility_range_m", True),
        ("environment.rainfall_rate_mm_h", True),
        ("environment.wind_speed_kmh", False),
    ],
)
def test_a_cause_of_the_visibility_through_a_quantity_draws_its_quantile(
    tmp_path: Path, key: str, drawn: bool
) -> None:
    from openodd import ParameterSpace

    values = {key: 20.0}
    sampler, _search, _count = search_from_config(
        {"count": 2, "seed": 1},
        odd=_weather_odd(),
        environment_rules=str(_chained_visibility_rules(tmp_path / "chain.yaml")),
        config_value=values.get,
    )

    assert ("quantile(visibility_quantile)" in ParameterSpace.of(sampler).names) is (
        drawn
    )
    for case in sampler.sample(2):
        assert (
            any(
                o.startswith("environment.visibility_quantile=") for o in case.overrides
            )
            is drawn
        )


def test_a_fog_odd_draws_the_visibility_quantile_through_the_fog_density(
    tmp_path: Path,
) -> None:
    from openodd import ParameterSpace

    from autoware_carla_scenario.odd import probes

    fog = OddDefinition(
        "fog",
        [
            OddAttribute(
                "environment.fog_visibility_range_m",
                probes.fog_visibility_range_m,
                unit="m",
                buckets=[15, 50, 450],
            )
        ],
    )
    sampler, _search, _count = search_from_config(
        {"count": 2, "seed": 1},
        odd=fog,
        environment_rules=str(_chained_visibility_rules(tmp_path / "chain.yaml")),
    )

    assert "quantile(visibility_quantile)" in ParameterSpace.of(sampler).names
    for case in sampler.sample(2):
        assert "visibility_quantile" in case.quantities


def test_carlas_fields_alone_draw_no_visibility_quantile_through_a_chain(
    tmp_path: Path,
) -> None:
    from openodd import ParameterSpace

    # The ODD's rain and illumination set CARLA's precipitation and sun, which
    # the chained visibility reads through the wetness: no cause is named, so
    # no visibility follows, and no quantile is drawn.
    sampler, _search, _count = search_from_config(
        {"count": 2, "seed": 1},
        odd=_weather_odd(),
        environment_rules=str(_chained_visibility_rules(tmp_path / "chain.yaml")),
    )

    assert "quantile(visibility_quantile)" not in ParameterSpace.of(sampler).names
    for case in sampler.sample(2):
        assert "visibility_quantile" not in case.quantities


def test_the_default_odd_draws_the_visibility_quantile() -> None:
    from openodd import ParameterSpace

    sampler, _search, _count = search_from_config(
        {"count": 2, "seed": 1}, odd="default"
    )

    assert "quantile(visibility_quantile)" in ParameterSpace.of(sampler).names
    for case in sampler.sample(2):
        assert "visibility_quantile" in case.quantities


def test_scenario_rules_may_not_define_the_quantile_nodes() -> None:
    rules = {
        "version": 3,
        "taxonomy": {"bundled": "default"},
        "basis": {"kind": "expert", "by": "test"},
        "quantities": {
            "tire_friction_quantile": {
                "parts": {"x": {"uniform": {"low": 0.0, "high": 1.0}}}
            }
        },
    }

    with pytest.raises(ValueError, match="tire_friction_quantile is the node"):
        sampler_from_config({"seed": 1}, odd="default", rules=rules)
    # Unless the sweep draws no grip.
    sampler_from_config({"seed": 1, "tire_friction": False}, odd="default", rules=rules)


def test_the_quantiles_alone_do_not_make_an_odd_drawable() -> None:
    # A sweep over an ODD nothing can set is still refused, not drawn as its
    # grip and visibility alone.
    probe_odd = OddDefinition(
        "probe", [OddAttribute("dynamic.lead_gap", lambda w: None, buckets=[0, 10, 20])]
    )

    with pytest.raises(ValueError, match="nothing of ODD"):
        sampler_from_config({"seed": 1}, odd=probe_odd)


# ---------------------------------------------------------------------------
# A scenario's effects and the ODD's own knobs (#2072)
# ---------------------------------------------------------------------------


def _headway_binding(directory: Path) -> Path:
    """A binding that measures the gap cut_in sets up, as docs/odd.md maps it."""
    (directory / "taxonomy.yml").write_text(
        "TAXONOMY:\n  dynamic_elements:\n    headway: float length\n"
    )
    binding = directory / "gap.binding.yaml"
    binding.write_text(
        "openodd: [taxonomy.yml]\n"
        "name: gap\n"
        "probes:\n"
        "  headway: {measure: vehicle_ahead_gap_m, buckets: [0, 10, 20, 40]}\n"
    )
    return binding


def test_a_measure_whose_control_writes_a_quantity_is_the_scenarios_effect(
    tmp_path: Path,
) -> None:
    """An ODD that measures cut_in's gap draws the gap as the scenario's
    effect: the control is no knob of the attribute, which no input of the
    rules stands for (#2072)."""
    from autoware_carla_scenario.examples.run import _compose_config
    from autoware_carla_scenario.odd import load_odd_binding
    from autoware_carla_scenario.odd.sampler import case_settings, scenario_backend
    from autoware_carla_scenario.sweeper.expand import scenario_controls

    odd = load_odd_binding(_headway_binding(tmp_path))
    (headway,) = odd.attributes
    assert headway.source == ("measure", VEHICLE_AHEAD_GAP_M)
    cfg = _compose_config("cut_in/left", [])
    controls = controls_from_mapping(scenario_controls(cfg))
    backend = scenario_backend(scenario_rules(cfg))

    assert backend.knob(headway, controls) is None
    # The gap is filed as the control's, not as the attribute's.
    written = case_settings(odd, {}, controls, backend)
    assert written["scenario.npc_gap_m"] == ("control", VEHICLE_AHEAD_GAP_M)

    sampler, _ = sampler_from_config(
        {"count": 3, "seed": 1},
        odd=odd,
        controls=scenario_controls(cfg),
        rules=scenario_rules(cfg),
    )
    assert "vehicle_ahead_gap" in sampler.effects
    for case in sampler.sample(3):
        gap = _value(case.overrides, "scenario.npc_gap_m")
        assert gap == pytest.approx(case.quantities["vehicle_ahead_gap"])
        assert "quantile(vehicle_ahead_gap)" in case.values


def test_a_sweeps_knob_for_a_measured_effect_replaces_the_control(
    tmp_path: Path,
) -> None:
    """A sweep's knob for the attribute that measures cut_in's gap replaces
    the gap's control, as any explicit knob replaces a control: the gap is
    not drawn as the scenario's effect too, over what the knob drew."""
    from autoware_carla_scenario.examples.run import _compose_config
    from autoware_carla_scenario.odd import load_odd_binding
    from autoware_carla_scenario.sweeper.expand import scenario_controls

    odd = load_odd_binding(_headway_binding(tmp_path))
    (headway,) = odd.attributes
    cfg = _compose_config("cut_in/left", [])
    sampler, _ = sampler_from_config(
        {
            "count": 6,
            "seed": 1,
            "knobs": {headway.name: {"key": "scenario.npc_gap_m", "range": [5, 30]}},
        },
        odd=odd,
        controls=scenario_controls(cfg),
        rules=scenario_rules(cfg),
    )

    assert "vehicle_ahead_gap" not in sampler.effects
    for case in sampler.sample(6):
        assert sum(o.startswith("scenario.npc_gap_m=") for o in case.overrides) == 1
        gap = _value(case.overrides, "scenario.npc_gap_m")
        assert gap == pytest.approx(case.values[headway.name])
        assert "vehicle_ahead_gap" not in case.quantities


def test_case_settings_drop_a_control_a_sweeps_knob_replaces(tmp_path: Path) -> None:
    """case_settings files what the sampler draws: a control a sweep's knob
    replaces is not filed as drawn, even when the knob writes another key."""
    from autoware_carla_scenario.examples.run import _compose_config
    from autoware_carla_scenario.odd import load_odd_binding
    from autoware_carla_scenario.odd.sampler import case_settings, scenario_backend
    from autoware_carla_scenario.sweeper.expand import scenario_controls

    odd = load_odd_binding(_headway_binding(tmp_path))
    (headway,) = odd.attributes
    cfg = _compose_config("cut_in/left", [])
    raw_knobs = {headway.name: {"key": "scenario.other_gap_m", "range": [5, 30]}}
    written = case_settings(
        odd,
        controls_from_mapping(raw_knobs),
        controls_from_mapping(scenario_controls(cfg)),
        scenario_backend(scenario_rules(cfg)),
    )
    sampler, _ = sampler_from_config(
        {"count": 4, "seed": 1, "knobs": raw_knobs},
        odd=odd,
        controls=scenario_controls(cfg),
        rules=scenario_rules(cfg),
    )

    assert "scenario.npc_gap_m" not in written
    assert written["scenario.other_gap_m"] == ("attribute", headway.name)
    for case in sampler.sample(4):
        drawn = {o.partition("=")[0] for o in case.overrides}
        assert "scenario.npc_gap_m" not in drawn
        assert set(written) <= drawn


@pytest.mark.usefixtures("at_repo_root")
def test_a_shipped_quantity_control_scenario_expands_with_an_odd_measuring_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`scenario-expand scenario=cut_in/left odd=<binding>` used to fail:
    "no input of the rules stands for dynamic_elements.headway" (#2072)."""
    from autoware_carla_scenario.examples.expand import main

    binding = _headway_binding(tmp_path)
    assert (
        main(["scenario=cut_in/left", f"odd={binding}", "+sweep.odd_sample.count=2"])
        == 0
    )
    (listing,) = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert listing["cases"]
    for case in listing["cases"]:
        assert any(o.startswith("scenario.npc_gap_m=") for o in case)


def _rain_and_wetness_odd() -> OddDefinition:
    """The taxonomy's rainfall rate, with CARLA's rain and road wetness."""
    from autoware_carla_scenario.odd import road_wetness

    (rainfall,) = [a for a in default_odd().attributes if a.name == _RAINFALL]
    return OddDefinition(
        "rain_and_wetness",
        [
            rainfall,
            OddAttribute("environment.rain", rain, values=INTENSITY_LEVELS),
            OddAttribute(
                "environment.road_wetness", road_wetness, values=INTENSITY_LEVELS
            ),
        ],
    )


def _environment_of(overrides: list[str]) -> dict[str, Any]:
    environment: dict[str, Any] = {}
    for override in overrides:
        name, _, value = override.partition("=")
        if not name.startswith("environment."):
            continue
        key = name.removeprefix("environment.")
        if key in ("time_of_day", "cloud_cover"):
            environment[key] = value
        else:
            environment[key] = float(value)
    return environment


def _run_weather(overrides: list[str], world_id: int) -> Any:
    """A world with the weather the run applies for *overrides* (the config's
    ``environment``, worked out and applied by its EnvironmentAction)."""
    from unittest.mock import MagicMock

    import typesafe_carla.carla as carla

    from autoware_carla_scenario.actions.environment import (
        forget_weather_conditions,
    )
    from autoware_carla_scenario.examples.run import add_environment
    from autoware_carla_scenario.odd import probes

    registered: list = []
    add_environment(
        OmegaConf.create({"environment": _environment_of(overrides)}),
        SimpleNamespace(register_init=registered.append),  # type: ignore[arg-type]
    )
    (action,) = registered
    world = MagicMock()
    world.id = world_id
    world.get_weather.return_value = carla.WeatherParameters()
    forget_weather_conditions()
    probes.reset_probes()
    action.execute(world)
    (applied,) = world.set_weather.call_args.args
    world.get_weather.return_value = applied
    probes.reset_probes()
    return world


def test_an_odds_own_knob_wins_over_the_weather_effect() -> None:
    """The ODD of #2072: the rain and the wetness its knobs draw are what the
    run gets, so their buckets read back; no effect overwrites them."""
    from autoware_carla_scenario.actions.environment import (
        forget_weather_conditions,
    )
    from autoware_carla_scenario.odd import probes

    sampler = OddSampler(_rain_and_wetness_odd(), seed=3)

    # Every effect follows the precipitation, which the rain's knob writes.
    assert sampler.effects == []
    try:
        for case in sampler.sample(20):
            for key in ("environment.precipitation", "environment.wetness"):
                assert [o for o in case.overrides if o.startswith(f"{key}=")], key
                assert sum(o.startswith(f"{key}=") for o in case.overrides) == 1
            precipitation = _value(case.overrides, "environment.precipitation")
            wetness = _value(case.overrides, "environment.wetness")
            assert intensity_level(precipitation) == case.buckets["environment.rain"]
            assert intensity_level(wetness) == case.buckets["environment.road_wetness"]

            world = _run_weather(case.overrides, 300 + case.index)
            applied = world.get_weather.return_value
            assert applied.precipitation == pytest.approx(precipitation)
            assert applied.wetness == pytest.approx(wetness)
            assert probes.rain(world) == case.buckets["environment.rain"]
            assert (
                probes.road_wetness(world) == case.buckets["environment.road_wetness"]
            )
            assert probes.rainfall_rate_mm_h(world) == pytest.approx(
                case.values[_RAINFALL]
            )
    finally:
        forget_weather_conditions()
        probes.reset_probes()


def test_the_settings_an_odds_knob_writes_are_filed_as_its_attributes() -> None:
    from autoware_carla_scenario.odd.backend import CARLA_BACKEND
    from autoware_carla_scenario.odd.sampler import case_settings

    written = case_settings(_rain_and_wetness_odd(), {}, {}, CARLA_BACKEND)

    assert written == {
        "environment.rainfall_rate_mm_h": ("attribute", _RAINFALL),
        "environment.precipitation": ("attribute", "environment.rain"),
        "environment.wetness": ("attribute", "environment.road_wetness"),
    }


@pytest.mark.parametrize(
    ("cause", "name", "probe", "field"),
    [
        (_RAINFALL, "environment.rain", "rain", "precipitation"),
        (_RAINFALL, "environment.road_wetness", "road_wetness", "wetness"),
        (_CLOUD, "environment.cloudiness", "cloudiness", "cloudiness"),
        (_WIND, "environment.wind", "wind", "wind_intensity"),
        (_FOG, "environment.fog", "fog", "fog_density"),
    ],
)
def test_a_carla_field_knob_beside_its_condition_reads_back(
    cause: str, name: str, probe: str, field: str
) -> None:
    """Each condition beside the CARLA field that follows from it: the
    field's knob wins, and both buckets read back from the run."""
    from autoware_carla_scenario.actions.environment import (
        forget_weather_conditions,
    )
    from autoware_carla_scenario.odd import probes

    (condition,) = [a for a in default_odd().attributes if a.name == cause]
    odd = OddDefinition(
        "pair",
        [
            condition,
            OddAttribute(name, getattr(probes, probe), values=INTENSITY_LEVELS),
        ],
    )
    sampler = OddSampler(odd, seed=3)

    assert f"carla_{field}" not in sampler.effects
    try:
        for case in sampler.sample(12):
            value = _value(case.overrides, f"environment.{field}")
            world = _run_weather(case.overrides, 400 + case.index)
            applied = world.get_weather.return_value
            assert getattr(applied, field) == pytest.approx(value)
            assert getattr(probes, probe)(world) == case.buckets[name]
            drawn = case.values[cause]
            if isinstance(drawn, str):
                assert condition.probe(world) == drawn
            else:
                assert condition.probe(world) == pytest.approx(drawn)
    finally:
        forget_weather_conditions()
        probes.reset_probes()


def test_an_odd_whose_knob_sets_what_another_attribute_reads_is_refused() -> None:
    """The illumination's knob sets the sun's altitude, which the time of
    day is read back from: no run keeps both buckets, so the ODD is refused,
    not drawn with buckets the run never has (#2072)."""
    (time_of_day,) = [a for a in default_odd().attributes if a.name == _TIME]
    odd = OddDefinition(
        "sun",
        [
            time_of_day,
            OddAttribute(
                "environment.illumination",
                illumination,
                values=["day", "low_sun", "twilight", "night"],
            ),
        ],
    )

    with pytest.raises(ValueError, match="time_of_day is read back from"):
        OddSampler(odd, seed=3)
    with pytest.raises(ValueError, match="environment.sun_altitude_angle"):
        sampler_from_config({"count": 1, "seed": 3}, odd=odd)


@pytest.mark.parametrize(
    ("cause", "unit", "buckets"),
    [
        (_RAINFALL, "mm/h", [0.0, 0.1, 2.5, 7.6]),
        (_FOG, "m", [15.0, 50.0, 1000.0]),
        (_WIND, "km/h", [0.0, 5.0, 20.0, 50.0]),
    ],
)
def test_a_condition_only_measured_sets_no_weather(
    cause: str, unit: str, buckets: list[float]
) -> None:
    """A condition the ODD binds to a probe of its own (no knob) is measured,
    not drawn: no case writes the CARLA weather that follows from it at the
    rule input's default -- no rain, no fog, no wind -- over the scenario
    config's weather (#2826)."""
    from autoware_carla_scenario.odd.backend import weather_effects

    odd = OddDefinition(
        "measured",
        [
            OddAttribute(cause, lambda world: None, unit=unit, buckets=buckets),
            *_weather_odd().attributes[1:],  # the illumination, drawn
        ],
    )

    assert weather_effects(odd) == []
    sampler = OddSampler(odd, seed=3)
    assert sampler.effects == []
    for case in sampler.sample(5):
        assert {o.partition("=")[0] for o in case.overrides} == {
            "environment.sun_altitude_angle"
        }


def test_a_cloud_cover_only_measured_sets_no_weather() -> None:
    from autoware_carla_scenario.odd import probes
    from autoware_carla_scenario.odd.backend import weather_effects

    odd = OddDefinition(
        "measured",
        [
            OddAttribute(_CLOUD, lambda world: None, values=list(probes.CLOUD_COVERS)),
            *_weather_odd().attributes[1:],
        ],
    )

    assert weather_effects(odd) == []


@pytest.mark.parametrize("drawn", ["rain", "sky"])
def test_a_field_reading_a_measured_condition_is_not_drawn(drawn: str) -> None:
    """CARLA's cloudiness reads the sky and the rain.  With one drawn and the
    other only measured, the sampler would read the measured one at its
    default -- a clear sky, no rain -- so the case writes no cloudiness: the
    runner works it out from the config's sky or rain (#2826)."""
    from autoware_carla_scenario.odd import probes
    from autoware_carla_scenario.odd.backend import weather_effects
    from autoware_carla_scenario.weather_rules import resolve_environment

    (rainfall,) = [a for a in default_odd().attributes if a.name == _RAINFALL]
    (cloud,) = [a for a in default_odd().attributes if a.name == _CLOUD]
    if drawn == "rain":
        cloud = OddAttribute(
            _CLOUD, lambda world: None, values=list(probes.CLOUD_COVERS)
        )
        config: dict[str, Any] = {"cloud_cover": "overcast"}
    else:
        rainfall = OddAttribute(
            _RAINFALL, lambda world: None, unit="mm/h", buckets=[0.0, 0.1, 2.5]
        )
        config = {"rainfall_rate_mm_h": 10.0}
    odd = OddDefinition("mixed", [rainfall, cloud])

    quantities = {str(e.quantity) for e in weather_effects(odd)}
    assert "carla_cloudiness" not in quantities
    if drawn == "rain":
        assert "carla_precipitation" in quantities
    else:
        assert quantities == set()
    for case in OddSampler(odd, seed=3).sample(10):
        written = {o.partition("=")[0] for o in case.overrides}
        assert "environment.cloudiness" not in written
        # What the run then has: the config's condition, and the case's.
        environment = {**config, **_environment_of(case.overrides)}
        cloudiness = resolve_environment(environment)["cloudiness"]
        if drawn == "rain":
            assert cloudiness >= 70.0  # overcast, whatever the rain adds
        else:
            assert cloudiness > 80.0  # the config's 10 mm/h clouds the sky


@pytest.mark.parametrize("drawn", ["rain", "sky"])
def test_a_field_reading_a_condition_not_in_the_odd_is_not_drawn(drawn: str) -> None:
    """A Python ODD that draws the rainfall rate alone has no attribute of
    the cloud cover, or one that draws the cloud cover alone none of the
    rain: the sampler would read the other at its default -- a clear sky, no
    rain -- so the case writes no cloudiness, which the runner works out from
    the config's sky or rain (#2826)."""
    from autoware_carla_scenario.odd import probes
    from autoware_carla_scenario.odd.backend import weather_effects
    from autoware_carla_scenario.weather_rules import resolve_environment

    if drawn == "rain":
        attribute = OddAttribute(
            _RAINFALL,
            probes.rainfall_rate_mm_h,
            unit="mm/h",
            buckets=[0.0, 0.1, 2.5, 7.6],
        )
        config: dict[str, Any] = {"cloud_cover": "overcast"}
    else:
        (attribute,) = [a for a in default_odd().attributes if a.name == _CLOUD]
        config = {"rainfall_rate_mm_h": 10.0}
    odd = OddDefinition(f"{drawn}_only", [attribute])

    quantities = {str(e.quantity) for e in weather_effects(odd)}
    assert "carla_cloudiness" not in quantities
    if drawn == "rain":
        assert "carla_precipitation" in quantities
    for case in OddSampler(odd, seed=1).sample(10):
        written = {o.partition("=")[0] for o in case.overrides}
        assert "environment.cloudiness" not in written
        environment = {**config, **_environment_of(case.overrides)}
        cloudiness = resolve_environment(environment)["cloudiness"]
        if drawn == "rain":
            assert cloudiness >= 70.0  # the config's overcast sky stands
        else:
            assert cloudiness > 80.0  # the config's 10 mm/h clouds the sky


def test_a_binding_over_the_bundled_taxonomy_draws_no_unread_cloudiness(
    tmp_path: Path,
) -> None:
    """A binding file over the bundled taxonomy that probes the rainfall rate
    alone still has every concept as an attribute: its rain draws CARLA's
    rain and what follows from it, and no cloudiness (#2826)."""
    import openodd

    from autoware_carla_scenario.odd import load_odd_binding
    from autoware_carla_scenario.odd.backend import weather_effects

    bundled = Path(openodd.__file__).parent / "odds" / "default"
    binding = tmp_path / "rain.binding.yaml"
    binding.write_text(
        f"openodd: [{bundled / 'default.yaml'}, {bundled / 'pending_upstream.yaml'}]\n"
        "name: rain\n"
        "probes:\n"
        f"  {_RAINFALL}:\n"
        "    {probe: rainfall_rate_mm_h, unit: mm/h, buckets: [0, 0.1, 2.5, 7.6]}\n"
    )
    odd = load_odd_binding(binding)

    assert [e.key for e in weather_effects(odd)] == [
        "environment.precipitation",
        "environment.precipitation_deposits",
        "environment.wetness",
    ]
    for case in OddSampler(odd, seed=1).sample(5):
        written = {o.partition("=")[0] for o in case.overrides}
        assert "environment.cloudiness" not in written


def test_no_effect_follows_from_a_field_a_knob_writes_that_is_no_effect() -> None:
    """The rain's knob writes CARLA's precipitation, which the cloudiness
    reads, though the precipitation is no effect here (the sky is the only
    drawn cause): the case writes no cloudiness, which the sampler would draw
    from no rain; the runner works it out from the rain the case has (#2895)."""
    from autoware_carla_scenario.odd.backend import weather_effects
    from autoware_carla_scenario.weather_rules import resolve_environment

    (cloud,) = [a for a in default_odd().attributes if a.name == _CLOUD]
    odd = OddDefinition(
        "sky_and_rain",
        [cloud, OddAttribute("environment.rain", rain, values=INTENSITY_LEVELS)],
    )

    assert weather_effects(odd) == []
    rainy_clear = 0
    for case in OddSampler(odd, seed=2).sample(10):
        environment = _environment_of(case.overrides)
        assert "cloudiness" not in environment
        assert "precipitation" in environment
        if environment["cloud_cover"] == "clear" and environment["precipitation"]:
            # Rain clouds a clear sky: the rules' cloudiness, not one of none.
            assert resolve_environment(environment)["cloudiness"] > 10.0
            rainy_clear += 1
    assert rainy_clear


def test_a_backend_naming_some_input_knobs_keeps_the_built_in_others() -> None:
    """A backend's ``rule_input_knobs`` naming one input leaves the others'
    built-in knobs: the default ODD's other conditions still draw their
    weather (#2826)."""
    from autoware_carla_scenario.odd.backend import CarlaBackend, weather_effects

    backend = CarlaBackend(
        rule_input_knobs={"rainfall_rate": "environment.rainfall_rate_mm_h"}
    )
    quantities = {
        str(e.quantity) for e in weather_effects(default_odd(), backend=backend)
    }
    assert {"carla_precipitation", "carla_fog_density", "carla_sun_altitude"} <= (
        quantities
    )


def test_an_odds_own_names_cannot_hide_a_knob_another_reads_back() -> None:
    """The illumination's knob sets the sun the time of day is read back
    from, whatever a binding file calls the two: the ODD is refused, though
    no attribute is a concept of the rules (#2826)."""
    from autoware_carla_scenario.odd import probes

    odd = OddDefinition(
        "own_names",
        [
            OddAttribute("tod", probes.time_of_day, values=list(probes.TIMES_OF_DAY)),
            OddAttribute(
                "light", illumination, values=["day", "low_sun", "twilight", "night"]
            ),
        ],
    )

    with pytest.raises(ValueError, match="light sets environment.sun_altitude_angle"):
        OddSampler(odd, seed=3)
    with pytest.raises(ValueError, match="which tod is read back from"):
        sampler_from_config({"count": 1, "seed": 3}, odd=odd)


def test_every_default_odd_rain_bucket_renders_its_own_level() -> None:
    """A case drawn from the default ODD renders its rainfall bucket's
    level of CARLA rain and the road it leaves: no rain is dry, and light,
    moderate and heavy rain read back as such (#2826)."""
    from autoware_carla_scenario.odd.probes import road_surface_level

    expected = (
        (0.1, "none", "dry"),
        (2.5, "light", "wet"),
        (7.6, "moderate", "standing_water"),
        (math.inf, "heavy", "standing_water"),
    )
    seen = set()
    for case in OddSampler(default_odd(), seed=7).sample(400):
        rate = case.values[_RAINFALL]
        level, surface = next((lv, sf) for edge, lv, sf in expected if rate < edge)
        precipitation = _value(case.overrides, "environment.precipitation")
        wetness = _value(case.overrides, "environment.wetness")
        deposits = _value(case.overrides, "environment.precipitation_deposits")
        assert intensity_level(precipitation) == level, (rate, precipitation)
        assert road_surface_level(wetness, deposits) == surface, (
            rate,
            wetness,
            deposits,
        )
        seen.add(level)
    assert seen == {"none", "light", "moderate", "heavy"}


def test_every_default_odd_fog_not_detectable_case_renders_no_fog() -> None:
    """A case drawn from the default ODD in fog_not_detectable (1600 m and
    over) renders no CARLA fog, as no rain renders no rain; one in fog_mist,
    just under it, keeps its fog (#3390)."""
    not_detectable = mist = 0
    for case in OddSampler(default_odd(), seed=7).sample(400):
        visibility = case.values[_FOG]
        density = _value(case.overrides, "environment.fog_density")
        if visibility >= 1600.0:
            assert case.buckets[_FOG] == "[1600, inf]"
            assert intensity_level(density) == "none", (visibility, density)
            not_detectable += 1
        else:
            assert intensity_level(density) != "none", (visibility, density)
            mist += visibility >= 800.0
    assert not_detectable and mist


def test_a_replaced_built_in_probe_keeps_its_knob_and_read_back_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The built-in lookup returns a probe replaced in .probes, so an ODD
    bound afterwards measures with it; its knob and its read-back fields
    were keyed by the original function and dropped (#2226)."""
    from autoware_carla_scenario.odd import probes
    from autoware_carla_scenario.odd.backend import (
        BUILT_IN_PROBES,
        CARLA_BACKEND,
        DEFAULT_KNOBS,
        _READ_BACK_FIELDS,
    )

    original = probes.illumination
    monkeypatch.setattr(probes, "illumination", lambda world: "day")
    monkeypatch.setattr(probes, "time_of_day", lambda world: "noon")
    fake_sun = BUILT_IN_PROBES["illumination"][0]
    fake_time = BUILT_IN_PROBES["time_of_day"][0]
    assert fake_sun is not original
    assert DEFAULT_KNOBS[fake_sun].key == "environment.sun_altitude_angle"
    assert DEFAULT_KNOBS[original] is DEFAULT_KNOBS["illumination"]
    assert _READ_BACK_FIELDS[fake_time] == ("sun_altitude_angle", "sun_azimuth_angle")
    assert DEFAULT_KNOBS.get(lambda world: 0) is None
    assert DEFAULT_KNOBS.get("no_such_probe") is None
    assert DEFAULT_KNOBS.get([]) is None  # unhashable: no knob
    sun = OddAttribute(
        "environment.illumination",
        fake_sun,
        values=["day", "low_sun", "twilight", "night"],
    )
    assert CARLA_BACKEND.knob(sun, {}) is DEFAULT_KNOBS["illumination"]
    time = OddAttribute(_TIME, fake_time, values=list(probes.TIMES_OF_DAY))
    with pytest.raises(ValueError, match="time_of_day is read back from"):
        OddSampler(OddDefinition("sun", [time, sun]), seed=3)


def test_the_knobs_name_every_built_in_probe_they_set() -> None:
    from autoware_carla_scenario.odd.backend import BUILT_IN_PROBES, DEFAULT_KNOBS

    probes = {name: probe for name, (probe, _unit) in BUILT_IN_PROBES.items()}
    by_id = {id(probe): name for name, probe in probes.items()}
    assert {id(probe) for probe in DEFAULT_KNOBS} <= set(by_id)
    for probe in DEFAULT_KNOBS:
        assert DEFAULT_KNOBS[by_id[id(probe)]] is DEFAULT_KNOBS[probe]


def test_a_copy_of_the_knobs_is_keyed_by_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy of DEFAULT_KNOBS -- a backend given the built-in knobs and one
    of its own -- is keyed by the probes the built-in lookup gives, as the
    dict keyed by probe it replaced was, so Backend.knob still finds the
    built-in knobs in it, a replaced probe's included (#2226)."""
    from autoware_carla_scenario.odd import probes
    from autoware_carla_scenario.odd.backend import (
        BUILT_IN_PROBES,
        DEFAULT_KNOBS,
        CarlaBackend,
    )

    monkeypatch.setattr(probes, "illumination", lambda world: "day")
    fake_sun = BUILT_IN_PROBES["illumination"][0]
    copy = dict(DEFAULT_KNOBS)
    assert len(copy) == len(DEFAULT_KNOBS)
    assert copy[fake_sun] is DEFAULT_KNOBS["illumination"]
    backend = CarlaBackend(knobs={**DEFAULT_KNOBS})
    sun = OddAttribute(
        "environment.illumination",
        fake_sun,
        values=["day", "low_sun", "twilight", "night"],
    )
    assert backend.knob(sun, {}) is DEFAULT_KNOBS["illumination"]


_KNOBS = "sweep.odd_sample.knobs"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("integer", "false", "integer: expected true or false"),
        ("integer", 0, "integer: expected true or false"),
        ("values", False, "values: expected a mapping"),
        ("values", [1, 2], "values: expected a mapping"),
        ("quantity", "", "quantity: expected the name of a quantity"),
        ("quantity", 5, "quantity: expected the name of a quantity"),
        ("range", False, "range: expected [low, high]"),
        ("limits", "x", "limits: expected [low, high]"),
        ("scale", "2", "scale: expected a number"),
        ("offset", True, "offset: expected a number"),
        # #2577: a NaN or infinite scale or offset was taken, and the sampler
        # then found no case inside the ODD.
        ("scale", math.nan, "scale: expected a finite number, got nan"),
        ("scale", -math.inf, "scale: expected a finite number, got -inf"),
        ("offset", math.inf, "offset: expected a finite number, got inf"),
        ("offset", math.nan, "offset: expected a finite number, got nan"),
    ],
)
def test_a_sweep_knob_is_checked_with_its_full_path(
    field: str, value: Any, message: str
) -> None:
    # #2226: openodd took `integer: "false"` as true and `values: false` as
    # none, and kept `quantity: ""`; the sweep's knobs were never checked.
    spec = {"key": "scenario.npc_initial_speed_kmh", field: value}
    expected = re.escape(f"{_KNOBS}.a.{message}")
    with pytest.raises(ValueError, match=expected):
        controls_from_mapping({"a": spec}, _KNOBS)
    with pytest.raises(ValueError, match=expected):
        check_sample_settings({"knobs": {"a": spec}})
    with pytest.raises(ValueError, match=re.escape(f"controls.a.{message}")):
        controls_from_mapping({"a": spec})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scale", math.nan),
        ("scale", math.inf),
        ("offset", -math.inf),
        ("offset", math.nan),
    ],
)
def test_a_control_with_a_non_finite_scale_or_offset_is_refused(
    field: str, value: float
) -> None:
    # #2577: validate_controls returned [] for `scale: nan`.
    from autoware_carla_scenario.odd.controls import control_errors, validate_controls

    spec = {"key": "a.b", field: value}
    message = f"expected a finite number, got {value!r}"
    found = validate_controls({"vehicle_ahead_gap_m": spec})
    assert [(d.path, d.message, d.severity) for d in found] == [
        (f"controls.vehicle_ahead_gap_m.{field}", message, "error")
    ]
    errors = control_errors({"a": spec}, _KNOBS)
    assert [(d.path, d.message) for d in errors] == [(f"{_KNOBS}.a.{field}", message)]


@pytest.mark.parametrize(
    "field", ["scale", "offset", "integer", "range", "limits", "quantity", "values"]
)
def test_a_null_knob_field_is_its_default(field: str) -> None:
    # #2226: `scale: null` raised a bare TypeError, and validate_controls
    # refused `integer: null` and `quantity: null`.
    key = "scenario.npc_initial_speed_kmh"
    spec = {"key": key, "range": [0, 10], field: None}
    plain = {"key": key, "range": [0, 10]} if field != "range" else {"key": key}
    assert controls_from_mapping({"a": spec}, _KNOBS) == knobs_from_mapping(
        {"a": plain}
    )
    from autoware_carla_scenario.odd.controls import validate_controls

    found = validate_controls({"vehicle_ahead_gap_m": spec})
    assert [d for d in found if d.severity == "error"] == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pool", "x"),
        ("threshold", [1]),
        ("directions", True),
        ("perturbations", 2.5),
        ("draws", None),
        ("epsilon", math.inf),
        ("explore_fraction", 1.1),
        ("coverage_depth", -1),
    ],
)
def test_bad_flaky_options_name_the_setting(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=re.escape(f"sweep.odd_sample.flaky.{field}")):
        check_sample_settings({"flaky": {field: value}})


def test_flaky_numeric_strings_are_normalized() -> None:
    assert sample_flaky({"flaky": {"pool": "4", "threshold": "0.5"}}) == {
        "pool": 4,
        "threshold": 0.5,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("perturbations", 100_000),
        ("perturbations", 4097),
        ("perturbations", "100000"),
        ("perturbations", 1e5),
        ("draws", 1_000_001),
        ("draws", 2**62),
        ("directions", 100_001),
        ("directions", 10**9),
    ],
)
def test_a_flaky_option_too_large_to_assess_is_refused(field: str, value: Any) -> None:
    """openodd allocates (perturbations + 1)**2 doubles per assessment, so
    ``perturbations: 100000`` aborted the process asking for 80 GB (#4541).
    Refused naming the key, before openodd is handed it."""
    limit = FLAKY_LIMITS[field]
    message = (
        rf"^sweep\.odd_sample\.flaky\.{field} must be a whole number between 0 "
        rf"and {limit}, got "
    )
    raw = {"count": 1, "flaky": {field: value}}
    with pytest.raises(ValueError, match=message):
        sample_flaky(raw)
    with pytest.raises(ValueError, match=message):
        check_sample_settings(raw)
    with pytest.raises(ValueError, match=message):
        search_from_config(raw, odd=_weather_odd())
    config = OmegaConf.create({"sweep": {"odd_sample": raw}})
    with pytest.raises(ValueError, match=message):
        expand_config(config, [])


def test_the_flaky_limits() -> None:
    """Far above openodd's defaults (32 perturbations, 256 draws, 16
    directions) and each taken; ``pool`` and ``coverage_depth`` cost no
    memory held at once and keep the machine integer's range (#4541)."""
    assert FLAKY_LIMITS == {
        "pool": sys.maxsize,
        "coverage_depth": sys.maxsize,
        "draws": 1_000_000,
        "directions": 100_000,
        "perturbations": 4096,
    }
    taken = {
        field: float(limit) if limit < 2**53 else limit
        for field, limit in FLAKY_LIMITS.items()
    }
    assert sample_flaky({"flaky": taken}) == FLAKY_LIMITS


def test_huge_sweep_key_is_reported_as_an_unknown_setting() -> None:
    from autoware_carla_scenario.sweeper.expand import check_sweep_keys, sweep_section  # noqa: PLC0415

    section = sweep_section({1 << 16000: 1})
    assert section is not None
    with pytest.raises(ValueError, match="sweep has unknown key"):
        check_sweep_keys(section)


def test_knobs_cannot_overwrite_one_another_after_conversion() -> None:
    raw: dict[Any, Any] = {5: {"key": "x"}, "5": {"key": "y"}}
    with pytest.raises(ValueError, match="sweep.odd_sample.knobs.*5"):
        controls_from_mapping(raw, _KNOBS)


def test_a_knob_error_is_a_value_error_naming_each_field() -> None:
    with pytest.raises(ValueError) as caught:
        controls_from_mapping(
            {"a": {"key": "k", "integer": "no", "scale": []}, "b": {"rnge": 1}},
            _KNOBS,
        )
    lines = str(caught.value).splitlines()
    assert f"{_KNOBS}.a.integer: expected true or false, got 'no'" in lines
    assert f"{_KNOBS}.a.scale: expected a number, got []" in lines
    assert any(line.startswith(f"{_KNOBS}.b.rnge: unknown field") for line in lines)
    assert f"{_KNOBS}.b.key: required" in lines


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        (5, "expected module -> share"),
        ([1], "expected module -> share"),
        ({"m": "x"}, "the share of m must be a number"),
        ({"m": True}, "the share of m must be a number"),
        ("", "expected module -> share, or a YAML file of them, got ''"),
    ],
)
def test_the_weights_are_checked_with_the_other_sample_settings(
    weights: Any, message: str
) -> None:
    # #2226: refused only once the ODD was resolved and the coverage loaded.
    with pytest.raises(
        ValueError, match=re.escape(f"sweep.odd_sample.weights: {message}")
    ):
        check_sample_settings({"weights": weights})


def test_a_weights_file_is_read_when_the_sampler_is_built() -> None:
    # Against the sampler's base directory, which the up-front check has not.
    check_sample_settings({"weights": "shares.yaml"})
    check_sample_settings({"weights": {"m": 1, "n": 2.5}})
    check_sample_settings({"weights": None})


def test_a_negative_sample_seed_is_refused_once() -> None:
    from autoware_carla_scenario.odd.sampler import seed_setting

    with pytest.raises(ValueError, match="^sweep.odd_sample.seed must not be negative"):
        seed_setting("sweep.odd_sample.seed", -1)


def test_a_case_keeps_what_it_drew_on_its_way_to_the_run() -> None:
    from openodd import ParameterSpace

    sampler, _count = sampler_from_config({"seed": 1}, odd="default")
    case = sampler.sample(1)[0]
    # The weather effects and the quantile nodes the rules drew.
    assert case.quantities

    decoded, _space = decode_case(encode_case(case, ParameterSpace.of(sampler)))

    # The run measures and records each drawn quantity (docs/odd.md).
    assert decoded.quantities == case.quantities
    assert decoded == case


def test_a_case_encoded_without_quantities_decodes_with_none() -> None:
    import base64
    import json

    from openodd import ParameterSpace

    sampler, _count = sampler_from_config({"seed": 1}, odd="default")
    case = sampler.sample(1)[0]
    text = encode_case(case, ParameterSpace.of(sampler))
    raw = json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))
    del raw["quantities"]
    old = base64.urlsafe_b64encode(json.dumps(raw).encode()).decode().rstrip("=")

    assert decode_case(old)[0].quantities == {}


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ("9" * 400, "the share of road is an integer too large"),
        ("0x" + "f" * 5000, "the share of road is an integer too large"),
        ("[" * 3000 + "]" * 3000, "cannot read"),
    ],
    ids=["too-large-for-a-float", "too-long-to-show", "nested-too-deep"],
)
def test_a_weights_file_it_cannot_read_is_a_value_error(
    tmp_path: Path, value: str, match: str
) -> None:
    # An OverflowError or a RecursionError escaped (#2972).
    (tmp_path / "shares.yaml").write_text(f"road: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        weights_from_config("shares.yaml", tmp_path)


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        ({"road": [16**5000]}, "the share of road must be a number, got a list"),
        ({16**5000: "x"}, "the share of an integer of about 10"),
    ],
    ids=["share", "module"],
)
def test_weights_too_long_to_show_are_named(weights: dict, match: str) -> None:
    # repr() and str() raised a bare ValueError building the message (#2972).
    with pytest.raises(ValueError, match=match):
        weights_from_config(weights, None)


def test_a_share_nested_too_deep_to_show_is_named() -> None:
    # repr() of it in the message raised a RecursionError (#2972) -- where
    # it recurses that deep: Python 3.14 on arm64 writes it all.
    share: list = [1]
    for _ in range(20000):
        share = [share]
    with pytest.raises(
        ValueError, match=r"got (a list nested too deep to show|\[\[\[)"
    ):
        weights_from_config({"road": share}, None)


def test_the_weights_keys_are_their_text() -> None:
    # As str() writes them, a date's included (#2972).
    import datetime

    raw: dict[Any, Any] = {datetime.date(2024, 1, 1): 1, 5: 0.5}
    weights = weights_from_config(raw, None)
    assert weights == {"2024-01-01": 1.0, "5": 0.5}


def test_a_backend_without_rules_draws_no_weather_effect() -> None:
    """Its None fell back to the built-in backend's rules, whose effects it
    then refused: the sampler raised (#3249)."""
    from autoware_carla_scenario.odd.backend import CarlaBackend, weather_effects

    backend = CarlaBackend(rules=None)
    assert backend.active_rules is None
    assert weather_effects(default_odd(), backend.active_rules, backend=backend) == []
    assert len(OddSampler(default_odd(), backend=backend, seed=1).sample(2)) == 2


# A base case's override that clears a key (``~``, or a null in any letter
# case, as Hydra reads it) sets no cause of the visibility (#3391).
def test_a_cleared_key_is_not_a_key_the_sweep_sets() -> None:
    rain = "environment.rainfall_rate_mm_h"
    cleared = [[f"~{rain}"], [f"{rain}=null"], [f"{rain}=NULL"], [f"{rain}= "]]
    assert _sweep_set_keys(parse_grid({}, {}), {}, cleared) == set()
    assert _sweep_set_keys(parse_grid({}, {}), {}, [[f"{rain}=5"]]) == {rain}
