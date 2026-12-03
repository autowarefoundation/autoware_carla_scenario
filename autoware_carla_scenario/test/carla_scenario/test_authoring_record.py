"""The ``record`` field kind: one mapping of typed fields (a body-frame point).

Checked where a field kind is handled: coercion, validation, the references
walked through a node's fields, the inspector's controls and what they post,
and a run's ``param_overrides``.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario.authoring import validator
from autoware_carla_scenario.authoring.compiler import coerce_params
from autoware_carla_scenario.authoring.models import ActionNode
from autoware_carla_scenario.authoring.registry import FieldSpec, field_holders
from autoware_carla_scenario.editor.app import create_app
from autoware_carla_scenario.editor.forms import field_present, parse_params

POINT = FieldSpec(
    name="point",
    label="Point",
    kind="record",
    default=None,
    required=False,
    item_fields=(
        FieldSpec("x", "Forward", "number", 0.0, required=False),
        FieldSpec("y", "Left", "number", 0.0, required=False),
    ),
)


def test_a_record_is_coerced_as_a_node_s_params_are() -> None:
    params = coerce_params((POINT,), {"point": {"x": "2.5", "stale": 1}})
    assert params == {"point": {"x": 2.5, "y": 0.0}}


@pytest.mark.parametrize("unset", [None, ""])
def test_an_unset_record_is_none(unset: Any) -> None:
    assert coerce_params((POINT,), {"point": unset}) == {"point": None}


def _issues(value: Any) -> list[tuple[str, str, str]]:
    out = validator._Collector()
    refs = validator._Refs(entities=set(), actions=set(), entity_kinds={})
    validator._check_field(out, "card", POINT, {"point": value}, refs, None)
    return [(issue.severity, issue.path, issue.message) for issue in out.issues]


def test_a_record_is_validated_by_its_fields() -> None:
    assert _issues({"x": 1.0, "y": -0.5}) == []
    assert _issues(None) == []
    assert _issues({"x": "front", "z": 1}) == [
        ("error", "card.point.x", "Forward must be a number."),
        (
            "warning",
            "card.point.z",
            "Parameter 'z' is not used by this type and will be dropped.",
        ),
    ]
    assert _issues([1.0, 2.0]) == [
        ("error", "card.point", "Point must be a record (a mapping).")
    ]


def test_its_fields_are_walked_as_top_level_ones_are() -> None:
    held = list(field_holders((POINT,), {"point": {"x": 1.0, "y": 2.0}}))
    assert [spec.name for spec, _holder in held] == ["x", "y"]
    assert list(field_holders((POINT,), {"point": None})) == []


def _render(point: Any, tmp_path: Path) -> dict[str, str]:
    """The record's controls as the form posts them: every input."""
    env = create_app(draft_dir=tmp_path).state.templates.env
    html = env.from_string(
        '{% import "partials/fields.html" as f %}{{ f.control(spec, point, none) }}'
    ).render(spec=POINT, point=point)
    form: dict[str, str] = {}
    for tag in re.findall(r"<input[^>]*>", html):
        name = re.search(r'name="([^"]+)"', tag)
        value = re.search(r'value="([^"]*)"', tag)
        if name:
            form[name.group(1)] = value.group(1) if value else ""
    return form


def test_the_controls_post_what_they_show(tmp_path: Path) -> None:
    form = _render({"x": 2.3, "y": -0.4}, tmp_path)
    assert form == {"point.__record": "1", "point.x": "2.3", "point.y": "-0.4"}
    assert field_present(POINT, form)
    assert parse_params((POINT,), form) == {"point": {"x": 2.3, "y": -0.4}}


def test_an_unset_record_posts_back_unset(tmp_path: Path) -> None:
    """Its fields show blank, not their ``0.0`` defaults, which would post
    the origin as a record and save a form posted unchanged."""
    form = _render(None, tmp_path)
    assert form == {"point.__record": "1", "point.x": "", "point.y": ""}
    assert parse_params((POINT,), form) == {"point": None}


def test_blank_controls_post_no_record() -> None:
    form = {"point.__record": "1", "point.x": "", "point.y": " "}
    assert parse_params((POINT,), form) == {"point": None}
    # A form without the record keeps the default.
    assert not field_present(POINT, {})
    assert parse_params((POINT,), {}) == {"point": None}


def test_a_control_that_does_not_parse_says_which() -> None:
    with pytest.raises(ValueError, match="Point: Forward"):
        parse_params((POINT,), {"point.__record": "1", "point.x": "front"})


def test_an_override_reaches_one_field_of_the_record() -> None:
    from autoware_carla_scenario.declarative import DeclarativeScenario

    node = ActionNode(
        id="sync",
        type="arrive_together",
        actor="npc1",
        params={"partner_reference": {"x": 2.3, "y": 0.0}},
    )
    scenario = DeclarativeScenario.__new__(DeclarativeScenario)
    scenario._config = SimpleNamespace(  # type: ignore[assignment]
        param_overrides={"sync": {"partner_reference": {"y": 0.5}}}
    )
    scenario._document = SimpleNamespace(  # type: ignore[assignment]
        action=lambda node_id: node if node_id == "sync" else None,
        condition=lambda node_id: None,
    )
    scenario._apply_param_overrides()
    assert node.params["partner_reference"] == {"x": 2.3, "y": 0.5}
