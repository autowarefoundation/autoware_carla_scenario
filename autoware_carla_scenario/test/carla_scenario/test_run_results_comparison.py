"""run_results.comparison: how a case of one set of runs is matched with
the same case of another (``scenario-difftest``)."""

from __future__ import annotations

import pytest

from autoware_carla_scenario.run_results import comparison


def test_a_case_s_outcome_is_read_off_its_verdict() -> None:
    assert comparison.outcome_of(False, True) == "pass"
    assert comparison.outcome_of(False, False) == "fail"
    assert comparison.outcome_of(False, None) == "none"
    for passed in (True, False, None):
        assert comparison.outcome_of(True, passed) == "error"
    assert comparison.scenario_of("pkg/cut_in#3") == "pkg/cut_in"
    assert comparison.scenario_of("pkg/cut_in") == "pkg/cut_in"


def test_an_invalid_run_is_neither_a_pass_nor_a_failure() -> None:
    # After an error, before the rest (#4228).
    for passed in (True, False, None):
        assert comparison.outcome_of(False, passed, invalid=True) == "invalid"
        assert comparison.outcome_of(True, passed, invalid=True) == "error"


@pytest.mark.parametrize(
    ("document", "invalid"),
    [
        ({"passed": False, "verdict": "invalid"}, True),
        ({"passed": False, "invalid": {"condition": "invalid[0](x)"}}, True),
        ({"passed": False, "verdict": "failed"}, False),
        ({"passed": False, "invalid": None}, False),
        # A result of a version before invalid conditions.
        ({"passed": False}, False),
        (None, False),
        ([], False),
    ],
)
def test_an_invalid_run_is_read_off_its_document(
    document: object, invalid: bool
) -> None:
    assert comparison.is_invalid(document) is invalid


def _key_before_1721(scenario: str, overrides: list[str]) -> str | None:
    """A case's key by its overrides as it was built before it moved to
    ``override_key`` (#1721), but for Hydra's own overrides, which are left
    out with a leading ``+`` too (#2602)."""
    own = sorted(
        o.lstrip("+")
        for o in overrides
        if not o.lstrip("+").startswith(("odd_case=",))
        and not o.lstrip("+").startswith(("hydra.", "hydra/"))
    )
    return f"{scenario}|" + "|".join(own) if own else None


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["ego.speed=3"],
        ["b=2", "a=1", "+c=3", "++d=4"],
        ["odd_case=abc"],
        ["+odd_case=abc", "++odd_case=abc"],
        ["hydra.run.dir=out", "hydra/launcher=slurm"],
        ["+hydra.job.name=x"],
        ["ego.speed=3", "++odd_case=x", "hydra.run.dir=o", "hydra/sweeper=basic"],
        ["z=1", "+hydra.verbose=true", "odd_case=7", "a=b|c", "scenario=pkg/x"],
    ],
)
def test_a_case_s_key_by_overrides_is_what_it_was(overrides: list[str]) -> None:
    """Sessions are matched by key: the moved code gives the same bytes."""
    expected = _key_before_1721("pkg/cut_in", overrides)
    assert comparison.override_key("pkg/cut_in", overrides) == expected


def _labels(seed: int, count: int) -> list[str]:
    import random  # noqa: PLC0415

    rng = random.Random(seed)
    pieces = ("a", "pkg/cut_in", "#", "#3", "##", " ", "\t", ",", "ü", "", "/", "\n")
    return [
        "".join(rng.choice(pieces) for _ in range(rng.randrange(0, 8)))
        for _ in range(count)
    ]


def test_a_label_s_scenario_is_the_split_session_scenarios_made() -> None:
    for label in ["", "#", "a#", "#a", "a#b#c", "pkg/cut_in#3", *_labels(2386, 1000)]:
        assert comparison.scenario_of(label) == label.split("#", 1)[0], label


@pytest.mark.parametrize(
    "hydra", ["+hydra.job.name=x", "++hydra.verbose=true", "+hydra/launcher=slurm"]
)
def test_hydra_s_own_overrides_with_a_plus_are_no_part_of_the_key(
    hydra: str,
) -> None:
    """#2602: Hydra's own overrides are left out of a case's key with a
    leading ``+`` as without one, as the positional ones are."""
    assert comparison.override_key("pkg/x", ["a=1", hydra]) == "pkg/x|a=1"
    assert comparison.override_key("pkg/x", [hydra]) is None


def test_a_route_case_s_position_among_the_matches_is_no_part_of_the_key() -> None:
    """#3492: ``scenario.route.index`` and ``scenario.route.case_count`` say
    where a route case stands among the matches, which another match changes;
    the match itself (its lanelets, ``start_s``, ...) stays in the key."""

    def route(index: int, count: int, start_s: float) -> list[str]:
        return [
            f"scenario.route.index={index}",
            f"+scenario.route.case_count={count}",
            "scenario.route.lanelet_ids=[10,11]",
            f"scenario.route.start_s={start_s}",
        ]

    key = comparison.override_key("pkg/x", route(0, 2, 0.0))
    assert key == (
        "pkg/x|scenario.route.lanelet_ids=[10,11]|scenario.route.start_s=0.0"
    )
    assert comparison.override_key("pkg/x", route(1, 3, 0.0)) == key
    assert comparison.override_key("pkg/x", route(0, 2, 5.0)) != key
