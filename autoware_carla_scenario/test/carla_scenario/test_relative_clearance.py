"""RelativeClearanceCondition: nothing close ahead of or behind an entity along
the road."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import pytest

import autoware_carla_scenario.conditions.relative_clearance as module
from autoware_carla_scenario import RelativeClearanceCondition


class _Actor:
    """An actor on a straight road along x, facing +x."""

    def __init__(self, x: float, half_length: float = 2.0, yaw: float = 0.0) -> None:
        self.x, self.yaw = x, yaw
        self.bounding_box = SimpleNamespace(
            extent=SimpleNamespace(x=half_length, y=1.0)
        )

    def get_location(self) -> Any:
        return SimpleNamespace(x=self.x, y=0.0, z=0.0)

    def get_transform(self) -> Any:
        return SimpleNamespace(rotation=SimpleNamespace(yaw=self.yaw))


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Optional[_Actor]]:
    actors: dict[str, Optional[_Actor]] = {"ego": _Actor(0.0)}
    monkeypatch.setattr(
        module, "find_present_actor_by_role_name", lambda w, n: actors.get(str(n))
    )
    # Along the road: how far ahead, or behind (negative); None where no road
    # joins the two (a target past x=1000 here).
    monkeypatch.setattr(
        module,
        "lane_offset",
        lambda source, target: None if target.x > 1000 else target.x - source.x,
    )
    return actors


def _clear(condition: RelativeClearanceCondition) -> bool:
    return condition.check(None, 1.0) is not None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("x", "clear"), [(12.0, True), (8.0, False), (-0.5, False), (-3.0, True)]
)
def test_a_target_in_the_range_is_not_clear(
    world: dict[str, Optional[_Actor]], x: float, clear: bool
) -> None:
    world["npc"] = _Actor(x)
    condition = RelativeClearanceCondition(
        "ego", ["npc"], forward=10.0, backward=1.0, label="clear"
    )
    assert _clear(condition) is clear


def test_no_bound_is_all_the_way(world: dict[str, Optional[_Actor]]) -> None:
    world["npc"] = _Actor(-500.0)
    condition = RelativeClearanceCondition("ego", "npc", forward=1.0, label="clear")
    assert not _clear(condition)


def test_between_the_boxes_the_lengths_come_off(
    world: dict[str, Optional[_Actor]],
) -> None:
    world["npc"] = _Actor(6.0)  # 2 m between the 4 m boxes
    centres = RelativeClearanceCondition("ego", ["npc"], forward=3.0, label="c")
    boxes = RelativeClearanceCondition(
        "ego", ["npc"], forward=3.0, free_space=True, label="b"
    )
    assert _clear(centres) and not _clear(boxes)
    # Square across the road, its half width comes off, not its half length:
    # 6 - 2 - 1 = 3 m between them.
    world["npc"] = _Actor(6.0, yaw=90.0)
    assert _clear(
        RelativeClearanceCondition(
            "ego", ["npc"], forward=2.9, free_space=True, label="x"
        )
    )


def test_the_entity_itself_is_passed_over(world: dict[str, Optional[_Actor]]) -> None:
    # As OpenSCENARIO leaves the triggering entities out.
    assert _clear(RelativeClearanceCondition("ego", ["ego"], label="alone"))
    world["npc"] = _Actor(1.0)
    assert not _clear(RelativeClearanceCondition("ego", ["ego", "npc"], label="both"))


def test_a_target_absent_or_out_of_reach_is_clear(
    world: dict[str, Optional[_Actor]],
) -> None:
    world["far"] = _Actor(2000.0)
    condition = RelativeClearanceCondition(
        "ego", ["far", "not_spawned"], forward=None, backward=None, label="clear"
    )
    assert _clear(condition)
    world["near"] = _Actor(5.0)
    condition = RelativeClearanceCondition(
        "ego", "far, near", forward=None, backward=None, label="clear"
    )
    assert not _clear(condition)


def test_without_the_entity_in_the_scene_it_does_not_hold(
    world: dict[str, Optional[_Actor]],
) -> None:
    world["ego"] = None
    condition = RelativeClearanceCondition("ego", ["npc"], label="clear")
    assert not _clear(condition)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"targets": []},
        {"targets": ["npc"], "forward": -1.0},
        {"targets": ["npc"], "backward": float("nan")},
    ],
)
def test_it_refuses_what_could_never_mean_anything(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        RelativeClearanceCondition("ego", label="clear", **kwargs)


# ---------------------------------------------------------------------------
# The card: a set of the document's entities
# ---------------------------------------------------------------------------


def _card(targets: Any) -> Any:
    from autoware_carla_scenario.authoring.models import ConditionNode
    from autoware_carla_scenario.authoring.starter import new_document

    document = new_document()
    document.assertions.fail_conditions.append(
        ConditionNode(
            id="clear",
            type="relative_clearance",
            params={"entity": "ego", "targets": targets, "forward": 5.0},
        )
    )
    return document


def _messages(document: Any) -> list[str]:
    from autoware_carla_scenario.authoring.validator import validate_document

    return [
        i.message for i in validate_document(document).errors if i.object_id == "clear"
    ]


def test_the_card_needs_an_entity_and_knows_them_all() -> None:
    assert any("required" in m for m in _messages(_card([])))
    (message,) = _messages(_card(["npc1", "ghost"]))
    assert "ghost" in message
    assert _messages(_card(["npc1"])) == []


def test_the_card_is_built_with_the_entities_role_names() -> None:
    from autoware_carla_scenario.authoring.compiler import compile_document
    from autoware_carla_scenario.authoring.models import condition_refs

    document = _card(["npc1"])
    node = document.assertions.fail_conditions[-1]
    assert condition_refs(node, "entity") == ["ego", "npc1"]
    compiled = compile_document(document)
    (clear,) = [
        c for c in compiled.fail_conditions if c.spec.type_id == "relative_clearance"
    ]
    assert clear.params["targets"] == [compiled.role_of("npc1")]
