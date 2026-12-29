"""The ego's specified vehicle (#4311): the specification's ego, kept on the
document, which nothing at run time reads."""

from __future__ import annotations

import math
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from autoware_carla_scenario.authoring.models import Entity, SpecifiedVehicle
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.persistence import dump_document_yaml, load_yaml
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.declarative import document_digest

BUS: dict[str, Any] = {
    "category": "bus",
    "length_m": 7.2,
    "width_m": 2.4,
    "height_m": 3.0,
    "wheelbase_m": 4.7,
    "wheel_tread_m": 1.7,
    "minimum_turning_radius_m": 8.0,
}


def test_it_round_trips_on_the_ego() -> None:
    document = new_document()
    ego = document.ego
    assert ego is not None
    ego.specified_vehicle = SpecifiedVehicle(**BUS)
    again = ScenarioDocument.model_validate(load_yaml(dump_document_yaml(document)))
    assert (
        again.ego is not None and again.ego.specified_vehicle == ego.specified_vehicle
    )
    assert not [
        i for i in validate_document(again).issues if "specified_vehicle" in i.path
    ]


def test_a_set_one_is_written() -> None:
    document = new_document()
    assert document.ego is not None
    document.ego.specified_vehicle = SpecifiedVehicle(**BUS)
    dumped = document.to_yaml_dict()
    (ego,) = [e for e in dumped["entities"] if e["kind"] == "ego"]
    assert ego["specified_vehicle"] == BUS


# -- an unset one is not written (#4393) --------------------------------------

#: The SHA-256 ``document_digest`` gave :data:`PLAIN` before #4313 added
#: ``specified_vehicle`` (computed with 17be166a2^'s source).  A document that
#: does not use the field digests as it did, so a gate baseline from before
#: #4313 still names the same document.
PLAIN_DIGEST = "34d748e67fb01789a966a170eaa740192f3260d4ddf14fb68262531140f5d637"
PLAIN: dict[str, Any] = {
    "id": "pinned",
    "entities": [{"id": "ego", "kind": "ego"}, {"id": "car", "kind": "vehicle"}],
}


def test_an_unset_one_is_not_written() -> None:
    document = new_document()
    for entity in document.entities:
        entity.specified_vehicle = None
    dumped = document.to_yaml_dict()
    assert dumped["entities"]
    assert all("specified_vehicle" not in e for e in dumped["entities"])
    assert "specified_vehicle" not in dump_document_yaml(document)


def test_a_document_without_one_digests_as_it_did() -> None:
    assert document_digest(ScenarioDocument.model_validate(PLAIN)) == PLAIN_DIGEST


def test_a_document_without_one_dumps_as_it_was_written() -> None:
    written = new_document().to_yaml_dict()
    for entity in written["entities"]:
        # What a version before #4313 wrote: no key at all.
        entity.pop("specified_vehicle", None)
    assert ScenarioDocument.model_validate(written).to_yaml_dict() == written


def test_an_explicit_null_loads_and_is_not_written() -> None:
    # 37.0.x wrote ``specified_vehicle: null`` on every entity.
    raw = {
        **PLAIN,
        "entities": [{**e, "specified_vehicle": None} for e in PLAIN["entities"]],
    }
    document = ScenarioDocument.model_validate(load_yaml(yaml.safe_dump(raw)))
    assert all(e.specified_vehicle is None for e in document.entities)
    assert all(
        "specified_vehicle" not in e for e in document.to_yaml_dict()["entities"]
    )
    assert document_digest(document) == PLAIN_DIGEST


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
        SpecifiedVehicle(**{**BUS, **change})


def test_another_entity_may_not_have_one() -> None:
    document = new_document()
    document.entities.append(
        Entity(id="car", kind="vehicle", specified_vehicle=SpecifiedVehicle(**BUS))
    )
    issues = [
        i
        for i in validate_document(document).issues
        if i.path.endswith("specified_vehicle")
    ]
    assert issues and issues[0].severity == "error"
