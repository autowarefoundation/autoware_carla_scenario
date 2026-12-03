"""An entity's colour: its vehicle blueprint's ``color`` attribute.

Euro NCAP's obstruction vehicles must be "of a dark colour" (AEB C2C,
Appendix B).  ``Entity.color`` -- ``"R,G,B"`` or a name of ``NAMED_COLORS`` --
is set on the blueprint when the vehicle spawns, if the blueprint has the
attribute; a run warns once per blueprint that has not
(``docs/logical_scenarios.md``, "Entities in a logical scenario").
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest
import typesafe_carla.carla as carla
from fastapi.testclient import TestClient

from autoware_carla_scenario import EgoConfig, Lanelet2Pose
from autoware_carla_scenario.authoring.models import (
    NAMED_COLORS,
    ScenarioDocument,
    color_attribute,
)
from autoware_carla_scenario.authoring.persistence import DraftStore
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.declarative import DeclarativeScenario
from autoware_carla_scenario.editor.app import create_app
from autoware_carla_scenario.entity import _spawn as spawn_module
from autoware_carla_scenario.entity._spawn import (
    COLOR_ATTRIBUTE,
    SpawnTransform,
    spawn_vehicle_actor,
)
from autoware_carla_scenario.entity.ego import EgoVehicle
from autoware_carla_scenario.entity.vehicle_entity import (
    BicycleEntityConfig,
    MotorcycleEntityConfig,
    VehicleEntity,
    VehicleEntityConfig,
)

from .test_entity_field_parity import built_entities


def _document(**car: Any) -> ScenarioDocument:
    return ScenarioDocument.model_validate(
        {
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
                {"id": "car", "kind": "vehicle", "spawn": {"lanelet_id": 243}, **car},
                {"id": "walker", "kind": "pedestrian", "spawn": {"lanelet_id": 244}},
            ],
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 5.0}}],
                "fail": [{"type": "timeout", "params": {"timeout_seconds": 30.0}}],
            },
        }
    )


# -- the text ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "attribute"),
    [
        ("50,50,50", "50,50,50"),
        (" 0, 128 ,255 ", "0,128,255"),
        ("dark_grey", "50,50,50"),
        ("Dark Gray", "50,50,50"),
        ("dark-grey", "50,50,50"),
        ("BLACK", "10,10,10"),
    ],
)
def test_a_colour_reads_as_the_attribute(text: str, attribute: str) -> None:
    assert color_attribute(text) == attribute


@pytest.mark.parametrize(
    "text", ["", "256,0,0", "1,2", "1,2,3,4", "-1,0,0", "1.5,0,0", "mauve"]
)
def test_anything_else_is_refused_saying_what_a_colour_is(text: str) -> None:
    with pytest.raises(ValueError, match="R,G,B"):
        color_attribute(text)


def test_every_named_colour_is_a_valid_attribute() -> None:
    for name, rgb in NAMED_COLORS.items():
        assert color_attribute(name) == ",".join(map(str, rgb))
        assert all(0 <= c <= 255 for c in rgb)


# -- the document ----------------------------------------------------------------


def test_the_colour_round_trips_and_none_is_not_written() -> None:
    document = _document(color="dark_grey")
    dumped = document.to_yaml_dict()
    assert dumped["entities"][1]["color"] == "dark_grey"
    assert "color" not in dumped["entities"][0]
    assert ScenarioDocument.model_validate(dumped) == document


def test_a_malformed_colour_is_an_error_at_the_field() -> None:
    errors = validate_document(_document(color="300,0,0")).errors
    assert [e.path for e in errors] == ["entities[1].color"]
    assert "R,G,B" in errors[0].message


def test_a_pedestrian_takes_no_colour() -> None:
    document = _document()
    document.entities[2].color = "black"
    errors = validate_document(document).errors
    assert [e.path for e in errors] == ["entities[2].color"]
    assert "pedestrian has no colour" in errors[0].message


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("kind", ["vehicle", "motorcycle", "bicycle"])
def test_a_vehicle_like_kind_takes_one(kind: str, index: int) -> None:
    document = _document(kind=kind)
    document.entities[index].color = "10,20,30"
    assert validate_document(document).ok


# -- the spawn ---------------------------------------------------------------


class _Blueprint:
    def __init__(self, blueprint_id: str, colored: bool) -> None:
        self.id = blueprint_id
        self.attributes: Dict[str, str] = {"role_name": ""}
        if colored:
            # CARLA's recommended colours aside, the value is set directly.
            self.attributes[COLOR_ATTRIBUTE] = "255,255,255"

    def has_attribute(self, name: str) -> bool:
        return name in self.attributes

    def set_attribute(self, name: str, value: str) -> None:
        if name not in self.attributes:
            raise IndexError(name)  # as CARLA does
        self.attributes[name] = value


class _World:
    def __init__(self, blueprint: _Blueprint) -> None:
        self.blueprint = blueprint
        self._library = SimpleNamespace(
            filter=lambda _pattern: [blueprint], find=lambda _id: blueprint
        )

    def get_blueprint_library(self) -> Any:
        return self._library

    def try_spawn_actor(self, blueprint: _Blueprint, transform: Any) -> Any:
        return SimpleNamespace(attributes=dict(blueprint.attributes))


def _transform() -> Any:
    location = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    rotation = SimpleNamespace(pitch=0.0, yaw=0.0, roll=0.0)
    return SimpleNamespace(location=location, rotation=rotation)


def _spawn(world: _World, color: Any) -> Any:
    return spawn_vehicle_actor(
        world,  # type: ignore[arg-type]
        world.blueprint.id,
        "npc1",
        SpawnTransform(_transform()),
        color=color,
    )


@pytest.fixture(autouse=True)
def _forget_warnings() -> Any:
    spawn_module._colorless_blueprints.clear()
    yield
    spawn_module._colorless_blueprints.clear()


class TestTheBlueprintsColour:
    def test_it_is_set_when_the_blueprint_has_one(self) -> None:
        actor = _spawn(_World(_Blueprint("vehicle.mini.cooper", True)), "50,50,50")
        assert actor.attributes[COLOR_ATTRIBUTE] == "50,50,50"

    def test_none_leaves_the_blueprints_own(self) -> None:
        actor = _spawn(_World(_Blueprint("vehicle.mini.cooper", True)), None)
        assert actor.attributes[COLOR_ATTRIBUTE] == "255,255,255"

    def test_a_blueprint_without_one_spawns_and_is_warned_of_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        world = _World(_Blueprint("vehicle.carlamotors.firetruck", False))
        with caplog.at_level(logging.WARNING, logger=spawn_module.__name__):
            first = _spawn(world, "50,50,50")
            _spawn(world, "50,50,50")
        assert COLOR_ATTRIBUTE not in first.attributes
        warnings = [r for r in caplog.records if "has no 'color'" in r.getMessage()]
        assert len(warnings) == 1
        assert "vehicle.carlamotors.firetruck" in warnings[0].getMessage()

    def test_an_npc_vehicle_spawns_in_its_configs_colour(self) -> None:
        world = _World(_Blueprint("vehicle.mini.cooper", True))
        entity = VehicleEntity(
            VehicleEntityConfig(
                role_name="npc1",
                spawn_location=SpawnTransform(_transform()),
                color="10,10,10",
            )
        )
        actor = entity.spawn(world)  # type: ignore[arg-type]
        assert actor.attributes[COLOR_ATTRIBUTE] == "10,10,10"

    def test_the_ego_spawns_in_its_configs_colour(self) -> None:
        world = _World(_Blueprint("vehicle.mini.cooper", True))
        config = EgoConfig(spawn_location=SpawnTransform(_transform()))
        config.color = "245,245,245"
        actor = EgoVehicle().spawn(world, config)  # type: ignore[arg-type]
        assert actor.attributes[COLOR_ATTRIBUTE] == "245,245,245"

    def test_the_subclass_configs_take_it(self) -> None:
        config = MotorcycleEntityConfig(
            "npc1", SpawnTransform(_transform()), color="1,2,3"
        )
        assert config.color == "1,2,3"
        assert config != MotorcycleEntityConfig("npc1", config.spawn_location)
        bicycle = BicycleEntityConfig(
            "npc1", SpawnTransform(_transform()), color="4,5,6"
        )
        assert bicycle.color == "4,5,6"
        assert bicycle != BicycleEntityConfig("npc1", bicycle.spawn_location)


# -- the run -------------------------------------------------------------------


def _scenario(document: ScenarioDocument, ego_color: Any = None) -> DeclarativeScenario:
    config = EgoConfig(spawn_location=SpawnTransform(carla.Transform()))
    config.color = ego_color
    return DeclarativeScenario(
        config, spawn_pose=Lanelet2Pose(lanelet_id=242, s=0.0), document=document
    )


class TestTheRun:
    def test_an_npc_is_built_with_its_colour_as_r_g_b(self) -> None:
        built = built_entities(_document(color="dark_grey"))
        assert built["car"]._config.color == "50,50,50"
        assert built_entities(_document())["car"]._config.color is None

    def test_the_egos_colour_lands_on_its_config(self) -> None:
        document = _document()
        document.entities[0].color = "white"
        assert _scenario(document).ego_config.color == "245,245,245"

    def test_a_colour_the_run_set_wins(self) -> None:
        document = _document()
        document.entities[0].color = "white"
        assert _scenario(document, "1,2,3").ego_config.color == "1,2,3"


# -- the editor ---------------------------------------------------------------


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(
        create_app(draft_dir=tmp_path / "drafts", export_dir=tmp_path / "packages"),
        base_url="http://127.0.0.1",
    )


@pytest.fixture
def draft_id(client: TestClient) -> str:
    response = client.post(
        "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
    )
    return response.headers["location"].rsplit("/", 1)[-1]


def _stored(tmp_path: Path, draft_id: str) -> ScenarioDocument:
    draft = DraftStore(tmp_path / "drafts").get(draft_id)
    assert draft is not None
    return draft.document


class TestTheEditor:
    def test_the_entity_card_sets_and_clears_the_colour(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        body = client.get(f"/draft/{draft_id}/inspector/npc1").text
        assert 'name="color"' in body
        assert '<option value="dark_grey">' in body
        client.post(f"/draft/{draft_id}/entity/npc1", data={"color": " dark_grey "})
        assert _stored(tmp_path, draft_id).entity("npc1").color == "dark_grey"  # type: ignore[union-attr]
        body = client.get(f"/draft/{draft_id}/inspector/npc1").text
        assert 'value="dark_grey"' in body
        client.post(f"/draft/{draft_id}/entity/npc1", data={"color": ""})
        assert _stored(tmp_path, draft_id).entity("npc1").color is None  # type: ignore[union-attr]

    def test_a_malformed_colour_is_stored_and_reported(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        client.post(f"/draft/{draft_id}/entity/npc1", data={"color": "mauve"})
        report = validate_document(_stored(tmp_path, draft_id))
        assert any(e.path == "entities[1].color" for e in report.errors)
