"""An NPC bicycle, in the runtime and in the Scenario IR (``kind: bicycle``).

:class:`BicycleEntity` picks the bicycle of the server the run is on when its
config names none, refuses a blueprint that is not a bicycle's, and is
otherwise every NPC vehicle.  In a document a ``bicycle`` does whatever a
``vehicle`` may, and its ``vehicle_type`` is ``auto`` by default.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List

import pytest

import autoware_carla_scenario as acs
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.models import (
    AUTO_MODEL,
    DEFAULT_MODELS,
    ScenarioDocument,
    actor_kind,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.entity import (
    ANY_BICYCLE,
    BicycleEntity,
    BicycleEntityConfig,
    MotorcycleEntity,
    SpawnPointIndex,
    VehicleEntity,
)
from autoware_carla_scenario.entity import vehicle_entity
from autoware_carla_scenario.entity.vehicle_entity import (
    bicycle_blueprints,
    is_bicycle_blueprint,
    resolve_bicycle_type,
)

from .test_entity_field_parity import built_entities
from .test_motorcycle_entity import _Blueprint, _BlueprintWorld


def _world() -> Any:
    """The bicycles and motorcycles of the official CARLA 1.0 release."""
    return _BlueprintWorld(
        [
            _Blueprint("vehicle.mini.cooper", "car"),
            _Blueprint("vehicle.gazelle.omafiets", "bicycle"),
            _Blueprint("vehicle.bh.crossbike", "bicycle"),
            _Blueprint("vehicle.diamondback.century", "Bicycle"),
            _Blueprint("vehicle.yamaha.yzf", "motorcycle"),
            _Blueprint("vehicle.old.server", None),
        ]
    )


def _config(**kwargs: Any) -> BicycleEntityConfig:
    return BicycleEntityConfig(
        role_name="cyclist", spawn_location=SpawnPointIndex(0), **kwargs
    )


class TestTheBlueprint:
    def test_a_bicycle_is_a_blueprint_whose_base_type_says_so(self) -> None:
        assert is_bicycle_blueprint(_Blueprint("vehicle.a.b", "bicycle"))
        assert is_bicycle_blueprint(_Blueprint("vehicle.a.b", "Bicycle"))
        assert not is_bicycle_blueprint(_Blueprint("vehicle.a.b", "motorcycle"))
        assert not is_bicycle_blueprint(_Blueprint("vehicle.a.b", None))

    def test_the_bicycles_of_a_world_are_listed_by_id(self) -> None:
        assert bicycle_blueprints(_world()) == [
            "vehicle.bh.crossbike",
            "vehicle.diamondback.century",
            "vehicle.gazelle.omafiets",
        ]

    def test_none_named_is_the_first_bicycle_of_the_server(self) -> None:
        assert resolve_bicycle_type(_world(), ANY_BICYCLE) == "vehicle.bh.crossbike"

    def test_a_bicycle_named_is_the_one_ridden(self) -> None:
        assert resolve_bicycle_type(_world(), "vehicle.gazelle.omafiets") == (
            "vehicle.gazelle.omafiets"
        )

    @pytest.mark.parametrize(
        "name", ["vehicle.mini.cooper", "vehicle.yamaha.yzf", "vehicle.no.such"]
    )
    def test_a_blueprint_that_is_no_bicycle_is_refused(self, name: str) -> None:
        with pytest.raises(ValueError, match="not a bicycle") as raised:
            resolve_bicycle_type(_world(), name)
        assert "vehicle.bh.crossbike" in str(raised.value)

    def test_a_server_without_bicycles_is_refused(self) -> None:
        world = _BlueprintWorld([_Blueprint("vehicle.mini.cooper", "car")])
        with pytest.raises(ValueError, match="no bicycle blueprint"):
            resolve_bicycle_type(world, ANY_BICYCLE)


class TestTheEntity:
    def test_it_is_an_npc_vehicle(self) -> None:
        cyclist = BicycleEntity(_config())
        assert isinstance(cyclist, VehicleEntity)
        assert cyclist.role_name == "cyclist"
        assert _config().vehicle_type == ANY_BICYCLE

    def test_it_is_spawned_as_the_bicycle_resolved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spawned: List[Any] = []
        actor = SimpleNamespace(id=7)

        def spawn(
            world: Any, vehicle_type: str, role_name: str, *a: Any, **k: Any
        ) -> Any:
            spawned.append((vehicle_type, role_name))
            return actor

        monkeypatch.setattr(vehicle_entity, "spawn_vehicle_actor", spawn)
        cyclist = BicycleEntity(_config())
        assert cyclist.spawn(_world()) is actor
        assert spawned == [("vehicle.bh.crossbike", "cyclist")]
        assert cyclist.vehicle_type == "vehicle.bh.crossbike"

    def test_a_motorcycle_blueprint_is_refused_before_anything_is_spawned(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            vehicle_entity,
            "spawn_vehicle_actor",
            lambda *a, **k: pytest.fail("spawned"),
        )
        cyclist = BicycleEntity(_config(vehicle_type="vehicle.yamaha.yzf"))
        with pytest.raises(ValueError, match="not a bicycle"):
            cyclist.spawn(_world())
        assert cyclist.actor is None

    def test_the_ego_s_role_is_refused(self) -> None:
        with pytest.raises(ValueError):
            BicycleEntityConfig(role_name="ego", spawn_location=SpawnPointIndex(0))

    def test_the_package_exports_it(self) -> None:
        assert acs.BicycleEntity is BicycleEntity
        assert acs.BicycleEntityConfig is BicycleEntityConfig


def _document(
    actions: tuple[dict[str, Any], ...] = (), **bicycle: Any
) -> ScenarioDocument:
    return ScenarioDocument.model_validate(
        {
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
                {"id": "car", "kind": "vehicle", "spawn": {"lanelet_id": 243}},
                {
                    "id": "bike",
                    "kind": "bicycle",
                    "spawn": {"lanelet_id": 244},
                    **bicycle,
                },
            ],
            "actions": list(actions),
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 5.0}}],
                "fail": [{"type": "timeout", "params": {"timeout_seconds": 30.0}}],
            },
        }
    )


def _errors_on(document: ScenarioDocument, field: str) -> list[str]:
    return [
        i.message
        for i in validate_document(document).errors
        if i.path == f"entities[2].{field}"
    ]


def _action(type_id: str, **params: Any) -> dict[str, Any]:
    return {"id": "a1", "type": type_id, "actor": "bike", "params": params}


class TestTheDocument:
    def test_its_blueprint_is_the_servers_bicycle_by_default(self) -> None:
        bike = _document().entities[2]
        assert bike.vehicle_type == AUTO_MODEL
        assert DEFAULT_MODELS["bicycle"] == AUTO_MODEL
        assert _errors_on(_document(), "vehicle_type") == []

    def test_a_named_vehicle_blueprint_is_valid(self) -> None:
        document = _document(vehicle_type="vehicle.gazelle.omafiets")
        assert _errors_on(document, "vehicle_type") == []

    def test_a_walker_blueprint_is_refused(self) -> None:
        document = _document(vehicle_type="walker.pedestrian.0015")
        assert _errors_on(document, "vehicle_type")

    def test_a_size_chooses_an_auto_one(self) -> None:
        document = _document(
            vehicle_type=AUTO_MODEL,
            size={"length": {"min": 1.045, "max": 1.9}, "width": {"max": 0.6}},
        )
        assert _errors_on(document, "size") == []

    def test_a_size_on_a_named_one_is_refused(self) -> None:
        document = _document(
            vehicle_type="vehicle.bh.crossbike", size={"length": 1.8, "width": 0.6}
        )
        assert _errors_on(document, "size")

    def test_it_is_an_npc_and_round_trips(self) -> None:
        document = _document()
        compiled = compile_document(document)
        assert [e.id for e in compiled.npcs] == ["car", "bike"]
        again = ScenarioDocument.model_validate(document.model_dump(mode="json"))
        assert again.entities[2].kind == "bicycle"

    def test_it_acts_as_a_vehicle(self) -> None:
        assert actor_kind("bicycle") == "vehicle"

    @pytest.mark.parametrize(
        ("type_id", "params"),
        [
            ("lane_change", {"direction": "left"}),
            ("set_speed", {"target_speed_kmh": 15.0}),
            ("turn_indicator", {"state": "LEFT"}),
        ],
    )
    def test_a_vehicles_action_on_it_is_valid(
        self, type_id: str, params: dict[str, Any]
    ) -> None:
        document = _document((_action(type_id, **params),))
        assert not [
            i
            for i in validate_document(document).errors
            if "cannot be performed" in i.message
        ]

    def test_a_pedestrians_action_on_it_is_refused(self) -> None:
        document = _document((_action("walk_straight", speed_ms=1.0),))
        assert any(
            "cannot be performed by a bicycle" in i.message
            for i in validate_document(document).errors
        )


class TestTheRun:
    def test_it_is_spawned_as_a_bicycle_entity(self) -> None:
        built = built_entities(_document())
        assert type(built["car"]) is VehicleEntity
        bike = built["bike"]
        assert isinstance(bike, BicycleEntity)
        assert not isinstance(bike, MotorcycleEntity)
        assert bike.vehicle_type == ANY_BICYCLE

    def test_a_named_blueprint_is_the_one_asked_for(self) -> None:
        built = built_entities(_document(vehicle_type="vehicle.gazelle.omafiets"))
        assert built["bike"].vehicle_type == "vehicle.gazelle.omafiets"
