"""An enum parameter given as its name, and a flag given as text (#3292).

A member's name as text compared unequal to every member, so the code fell
through to its last branch: the indicators turned off, the lateral component
measured.  A name now reads as its member, and anything else is refused when
the action or condition is built, naming the parameter.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest

from autoware_carla_scenario import (
    AccelerationCondition,
    AccelerationDirection,
    ComparisonRule,
    EmergencyAction,
    LaneChangeAction,
    LaneChangeDirection,
    RelativeSpeedCondition,
    SpeedCondition,
    SpeedCoordinateSystem,
    SpeedDirection,
    TurnAction,
    TurnDirection,
    TurnIndicatorAction,
    TurnIndicatorState,
)
from autoware_carla_scenario.conditions.comparison import ScalarComparisonRule
from autoware_carla_scenario.enum_settings import bool_setting, enum_setting


def test_enum_setting_reads_a_member_and_its_name() -> None:
    assert enum_setting("d", TurnDirection, TurnDirection.LEFT) is TurnDirection.LEFT
    assert enum_setting("d", TurnDirection, "LEFT") is TurnDirection.LEFT
    assert enum_setting("d", TurnDirection, " left ") is TurnDirection.LEFT


@pytest.mark.parametrize(
    "value", ["SIDEWAYS", "", None, 0, 1, True, LaneChangeDirection.LEFT]
)
def test_enum_setting_refuses_what_names_no_member(value: Any) -> None:
    with pytest.raises(
        ValueError, match=r"^d must be one of TurnDirection's members \(LEFT"
    ):
        enum_setting("d", TurnDirection, value)


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_bool_setting_refuses_what_is_no_bool(value: Any) -> None:
    with pytest.raises(ValueError, match="flag must be True or False"):
        bool_setting("flag", value)


_BUILT: list[tuple[str, Callable[[Any], Any], str, Any, Any]] = [
    (
        "turn indicator",
        lambda v: TurnIndicatorAction("npc", v, label="t"),
        "_state",
        "left",
        TurnIndicatorState.LEFT,
    ),
    (
        "turn",
        lambda v: TurnAction("npc", v, label="t"),
        "_direction",
        "RIGHT",
        TurnDirection.RIGHT,
    ),
    (
        "lane change",
        lambda v: LaneChangeAction("npc", v, label="t"),
        "_direction",
        "left",
        LaneChangeDirection.LEFT,
    ),
    (
        "acceleration",
        lambda v: AccelerationCondition("npc", -3.0, direction=v, label="a"),
        "_direction",
        "LONGITUDINAL",
        AccelerationDirection.LONGITUDINAL,
    ),
    (
        "speed",
        lambda v: SpeedCondition(
            "npc", 3.0, ComparisonRule.LESS_THAN, direction=v, label="s"
        ),
        "_direction",
        "longitudinal",
        SpeedDirection.LONGITUDINAL,
    ),
    (
        "relative speed",
        lambda v: RelativeSpeedCondition("npc", "Ego", 3.0, direction=v, label="r"),
        "_direction",
        "LATERAL",
        SpeedDirection.LATERAL,
    ),
]


@pytest.mark.parametrize(
    ("build", "attribute", "name", "member"),
    [pytest.param(*row[1:], id=row[0]) for row in _BUILT],
)
def test_a_name_is_read_as_its_member(
    build: Callable[[Any], Any], attribute: str, name: str, member: Any
) -> None:
    assert getattr(build(name), attribute) is member
    assert getattr(build(member), attribute) is member


@pytest.mark.parametrize("build", [pytest.param(row[1], id=row[0]) for row in _BUILT])
@pytest.mark.parametrize("value", ["NOWHERE", None, 1])
def test_what_names_no_member_is_refused_when_built(
    build: Callable[[Any], Any], value: Any
) -> None:
    with pytest.raises(ValueError, match="members"):
        build(value)


def test_a_text_entity_frame_still_needs_its_reference() -> None:
    # As text, ENTITY skipped the check and failed an assert when checked.
    with pytest.raises(ValueError, match="reference_entity_name is required"):
        SpeedCondition(
            "npc",
            3.0,
            ComparisonRule.LESS_THAN,
            coordinate_system="ENTITY",  # type: ignore[arg-type]
            label="s",
        )
    built = SpeedCondition(
        "npc",
        3.0,
        ComparisonRule.LESS_THAN,
        coordinate_system="entity",  # type: ignore[arg-type]
        reference_entity_name="Ego",
        label="s",
    )
    assert built._coordinate_system is SpeedCoordinateSystem.ENTITY


def test_a_comparison_rule_is_read_by_name() -> None:
    rule = ScalarComparisonRule("s", "less_than", 1.0)  # type: ignore[arg-type]
    assert rule.rule is ComparisonRule.LESS_THAN
    assert rule.satisfied(0.5)
    with pytest.raises(ValueError, match="s: rule must be one of ComparisonRule's"):
        ScalarComparisonRule("s", "BELOW", 1.0)  # type: ignore[arg-type]
    built = AccelerationCondition("npc", -3.0, rule="LESS_THAN", label="a")  # type: ignore[arg-type]
    assert built._comparison.rule is ComparisonRule.LESS_THAN


@pytest.mark.parametrize("active", ["false", "true", 0, 1, None])
def test_an_emergency_flag_must_be_a_bool(active: Any) -> None:
    with pytest.raises(ValueError, match="active must be True or False"):
        EmergencyAction("npc", active, label="e")


def test_the_sibling_conditions_read_a_name_too() -> None:
    from autoware_carla_scenario import (
        EntityCountCondition,
        EntityFilter,
        TurnIndicatorCondition,
    )
    from autoware_carla_scenario.conditions.route_progress import (
        RouteProgressCondition,
    )

    indicator = TurnIndicatorCondition("npc", "left", label="i")  # type: ignore[arg-type]
    assert indicator._state is TurnIndicatorState.LEFT
    count = EntityCountCondition(EntityFilter(), "equal_to", 1, label="c")  # type: ignore[arg-type]
    assert count._rule is ComparisonRule.EQUAL_TO
    progress = RouteProgressCondition(value=0.5, rule="GREATER_THAN", label="p")  # type: ignore[arg-type]
    assert progress._rule is ComparisonRule.GREATER_THAN
    with pytest.raises(ValueError, match="rule must be one of"):
        EntityCountCondition(EntityFilter(), "MORE", 1, label="c")  # type: ignore[arg-type]
