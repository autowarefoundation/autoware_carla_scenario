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


def _map_issues(**map_fields: object) -> list[str]:
    from autoware_carla_scenario.authoring.validator import validate_document

    doc = ScenarioDocument.model_validate(
        {"id": "here", "map": map_fields, "entities": []}
    )
    return [i.message for i in validate_document(doc).errors if i.path == "map.group"]


def test_a_map_named_by_nothing_is_refused() -> None:
    (message,) = _map_issues(group=" ")
    assert "not named" in message


def test_a_map_named_by_its_directory_source_or_group_is_not() -> None:
    assert _map_issues(group="", directory="/maps/here") == []
    assert _map_issues(group="", source="https://example.com/map.git") == []
    assert _map_issues(group="nishishinjuku") == []
