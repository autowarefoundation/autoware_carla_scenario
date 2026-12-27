"""The ego's specified vehicle (#4311): the specification's ego, kept on the
document, which nothing at run time reads."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from autoware_carla_scenario.authoring.models import Entity, SpecifiedVehicle
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.persistence import dump_document_yaml, load_yaml
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.authoring.validator import validate_document

MJ20: dict[str, Any] = {
    "category": "bus",
    "length_m": 7.237,
    "width_m": 2.427,
    "height_m": 3.08,
    "wheelbase_m": 4.76,
    "wheel_tread_m": 1.754,
    "minimum_turning_radius_m": 7.9,
}


def test_it_round_trips_on_the_ego() -> None:
    document = new_document()
    ego = document.ego
    assert ego is not None
    ego.specified_vehicle = SpecifiedVehicle(**MJ20)
    again = ScenarioDocument.model_validate(load_yaml(dump_document_yaml(document)))
    assert (
        again.ego is not None and again.ego.specified_vehicle == ego.specified_vehicle
    )
    assert not [
        i for i in validate_document(again).issues if "specified_vehicle" in i.path
    ]


def test_only_length_and_width_are_needed() -> None:
    v = SpecifiedVehicle(length_m=4.5, width_m=1.8)
    assert v.category is None and v.minimum_turning_radius_m is None


@pytest.mark.parametrize(
    "change",
    [
        {"width_m": 0.0},
        {"length_m": -1.0},
        {"height_m": math.inf},
        {"wheelbase_m": math.nan},
        {"minimum_turning_radius_m": True},
    ],
)
def test_a_size_that_is_not_one_is_refused(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SpecifiedVehicle(**{**MJ20, **change})


def test_another_entity_may_not_have_one() -> None:
    document = new_document()
    document.entities.append(
        Entity(id="car", kind="vehicle", specified_vehicle=SpecifiedVehicle(**MJ20))
    )
    issues = [
        i
        for i in validate_document(document).issues
        if i.path.endswith("specified_vehicle")
    ]
    assert issues and issues[0].severity == "error"
