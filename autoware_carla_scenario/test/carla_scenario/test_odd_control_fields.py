"""odd.control_fields' names against the copies they replace (#1733).

The values are odd.sampler's and odd.controls' as they were before the move,
copied verbatim; odd.sampler and odd.controls must hold the moved objects
themselves, and :func:`sets_any` must answer as ``_with_quantile``'s test did
for an override that names a key -- and, for one over it, as Hydra applies
it (#2750).
"""

from __future__ import annotations

import itertools

import pytest

from autoware_carla_scenario.odd import control_fields, controls, sampler

_ORIGINAL = {
    "ODD_CASE_KEY": "odd_case",
    "CONTROL_FIELDS": (
        "key",
        "target",
        "values",
        "scale",
        "offset",
        "integer",
        "range",
        "limits",
        # Added since the move: a control that writes a node of the rules.
        "quantity",
    ),
    "CONTROL_TARGETS": ("setting", "measure"),
    "MAPPING_FIELDS": ("scale", "offset", "integer", "values"),
    "SAMPLE_FIELDS": {
        "count",
        "seed",
        "strategy",
        "odd",
        "coverage_from",
        "knobs",
        "weights",
        "flaky",
        "tire_friction",
        "visibility",
    },
    "TIRE_FRICTION_KEY": "environment.tire_friction_quantile",
    "VISIBILITY_KEY": "environment.visibility_quantile",
    "FLAKY_FIELDS": {
        "explore_fraction",
        "pool",
        "coverage_depth",
        "threshold",
        "epsilon",
        "perturbations",
        "draws",
        "directions",
        "scenario",
    },
}


@pytest.mark.parametrize("name", sorted(_ORIGINAL))
def test_the_moved_values_and_types_are_unchanged(name: str) -> None:
    value = getattr(control_fields, name)
    assert type(value) is type(_ORIGINAL[name])
    assert value == _ORIGINAL[name]


@pytest.mark.parametrize(
    "name",
    [
        "ODD_CASE_KEY",
        "CONTROL_TARGETS",
        "SAMPLE_FIELDS",
        "TIRE_FRICTION_KEY",
        "VISIBILITY_KEY",
        "FLAKY_FIELDS",
    ],
)
def test_sampler_holds_the_moved_objects(name: str) -> None:
    assert getattr(sampler, name) is getattr(control_fields, name)


def test_sampler_still_exports_its_public_names() -> None:
    for name in (
        "ODD_CASE_KEY",
        "CONTROL_TARGETS",
        "TIRE_FRICTION_KEY",
        "VISIBILITY_KEY",
    ):
        assert name in sampler.__all__


def test_controls_holds_the_moved_objects() -> None:
    assert controls._FIELDS is control_fields.CONTROL_FIELDS
    assert controls._CONTROL_TARGETS is control_fields.CONTROL_TARGETS
    assert controls._MAPPING_FIELDS is control_fields.MAPPING_FIELDS


def _original_sets_any(overrides: list[str], key: str, *fixed: str) -> bool:
    """``_with_quantile``'s test before the move, copied verbatim."""
    given = tuple(f"{k}=" for k in (key, *fixed))
    return any(o.lstrip("+").startswith(given) for o in overrides)


def _sets_any(overrides: list[str], keys: tuple[str, ...]) -> bool:
    """:func:`sets_any` of *overrides* as the sweep reads them."""
    from autoware_carla_scenario.sweeper.expand import _parsed_overrides

    return control_fields.sets_any(_parsed_overrides(overrides), keys)


_OVERRIDES = [
    "environment.visibility_quantile=0.5",
    "+environment.visibility_quantile=0.5",
    "++environment.visibility_m=30",
    "environment.visibility_quantile_extra=1",
    "environment.visibility=1",
    "a.b=1",
    "environment.tire_friction=0.7",
    "++environment.tire_friction_quantile=0.1",
]
_KEYS = [
    ("environment.visibility_quantile", "environment.visibility_m"),
    ("environment.tire_friction_quantile", "environment.tire_friction"),
    ("a.b",),
]


@pytest.mark.parametrize(
    "overrides,keys",
    [
        (list(combo), keys)
        for n in range(3)
        for combo in itertools.combinations(_OVERRIDES, n)
        for keys in _KEYS
    ],
)
def test_sets_any_answers_as_the_original(
    overrides: list[str], keys: tuple[str, ...]
) -> None:
    # None of _OVERRIDES is of a key over or under one of _KEYS.
    assert _sets_any(overrides, keys) is _original_sets_any(overrides, *keys)


# An override of a key over a drawn one was taken to set it whatever its
# value; Hydra merges a mapping, and a value that is no mapping selects a
# config group (#2750).
@pytest.mark.parametrize(
    "override,sets",
    [
        ("environment={visibility_m: 30}", True),
        ("+environment={visibility_quantile: 0.5}", True),
        ("environment={visibility_m: null}", True),
        ("environment={visibility_m: {x: 1}}", True),
        ("environment=null", True),
        ("~environment", True),
        ("++environment.visibility_m.x=1", True),
        ("~environment.visibility_m", True),
        ("environment.visibility_m=30", True),
        # Hydra merges the mapping: the visibility is kept.
        ("environment={time_of_day: night}", False),
        ("environment={}", False),
        # A config group's selection.
        ("environment=foggy", False),
        # Compared by dotted segments: a shared text prefix is another key.
        ("environment={visibility_m_x: 1}", False),
        ("environment.visibility=1", False),
        ("environment.visibility_m_x=1", False),
        ("env={visibility_m: 30}", False),
    ],
)
def test_sets_any_reads_an_override_over_a_key_as_hydra_applies_it(
    override: str, sets: bool
) -> None:
    keys = ("environment.visibility_quantile", "environment.visibility_m")
    assert _sets_any([override], keys) is sets


@pytest.mark.parametrize(
    "set_key,written,key,sets",
    [
        ("a.b", [], "a.b", True),
        ("a.b.c", [], "a.b", True),
        ("a", None, "a.b", True),
        ("a", ["b"], "a.b.c", True),
        ("a", ["b.c"], "a.b", True),
        ("a", ["c"], "a.b", False),
        ("a", [], "a.b", False),
        ("a.c", None, "a.b", False),
        ("traffic.vehicles", ["speed"], "traffic.vehicles.speed_factor", False),
    ],
)
def test_sets_key(
    set_key: str, written: list[str] | None, key: str, sets: bool
) -> None:
    assert control_fields.sets_key(set_key, written, key) is sets


@pytest.mark.parametrize(
    "a,b,overlap",
    [
        ("a.b", "a.b", True),
        ("a", "a.b", True),
        ("a.b.c", "a.b", True),
        ("traffic.vehicles.speed", "traffic.vehicles.speed_factor", False),
        ("traffic.vehicles.speed_factor", "traffic.vehicles.speed", False),
        ("a.b", "a.c", False),
    ],
)
def test_keys_overlap_compares_dotted_segments(a: str, b: str, overlap: bool) -> None:
    assert control_fields.keys_overlap(a, b) is overlap
