"""A map named by its directory or source needs no built-in group."""

from __future__ import annotations

from autoware_carla_scenario.authoring.hydra_config import run_map_group
from autoware_carla_scenario.authoring.models import MapRef, ScenarioDocument
from autoware_carla_scenario.authoring.persistence import (
    dump_document_yaml,
    load_yaml,
)


def test_a_directory_map_needs_no_group() -> None:
    assert MapRef(group="", directory="/maps/here").group == ""
    assert MapRef(group="", source="https://example.com/map.git").group == ""


def test_the_default_is_still_the_default_group() -> None:
    assert MapRef().group == "nishishinjuku"


def _doc() -> ScenarioDocument:
    return ScenarioDocument.model_validate(
        {"id": "here", "map": {"group": "", "directory": "/maps/here"}, "entities": []}
    )


def test_a_directory_map_of_no_group_runs_through_its_own() -> None:
    assert run_map_group(_doc()) == "here_map"


def test_no_group_survives_a_save() -> None:
    again = ScenarioDocument.model_validate(load_yaml(dump_document_yaml(_doc())))
    assert again.map.group == ""
