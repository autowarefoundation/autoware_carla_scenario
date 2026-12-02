"""A pedestrian chosen by its age: ``vehicle_type: auto:child``.

Euro NCAP's pedestrian targets include a child.  CARLA's walker blueprints say
their ``age`` (``child`` for walker.pedestrian.0049-0052 on CARLA 1.0, ``adult``
for the rest), so a pedestrian of ``auto:child``, ``auto:adult`` or ``auto``
is the first walker, by id, of that age on the running server.
"""

from __future__ import annotations

from typing import Any, Optional
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario.authoring.models import (
    PEDESTRIAN_AUTO_MODELS,
    ScenarioDocument,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.entity import PedestrianEntity, PedestrianEntityConfig
from autoware_carla_scenario.entity._spawn import SpawnTransform
from autoware_carla_scenario.entity.pedestrian_entity import (
    ANY_ADULT,
    ANY_CHILD,
    ANY_WALKER,
    resolve_walker_type,
    walker_blueprints,
)

from .test_entity_field_parity import built_entities


class _Attribute:
    def __init__(self, value: str) -> None:
        self._value = value

    def as_str(self) -> str:
        return self._value


class _Blueprint:
    def __init__(self, blueprint_id: str, age: Optional[str]) -> None:
        self.id = blueprint_id
        self._age = age

    def has_attribute(self, name: str) -> bool:
        return name == "age" and self._age is not None

    def get_attribute(self, name: str) -> _Attribute:
        assert self._age is not None
        return _Attribute(self._age)


class _Library:
    def __init__(self, blueprints: list[_Blueprint]) -> None:
        self._blueprints = blueprints

    def filter(self, pattern: str) -> list[_Blueprint]:
        assert pattern == "walker.pedestrian.*"
        return list(self._blueprints)


class _World:
    def __init__(self, blueprints: list[_Blueprint]) -> None:
        self._library = _Library(blueprints)

    def get_blueprint_library(self) -> _Library:
        return self._library


def _world() -> Any:
    """CARLA 1.0's walkers, in no particular order."""
    return _World(
        [
            _Blueprint("walker.pedestrian.0052", "child"),
            _Blueprint("walker.pedestrian.0030", "adult"),
            _Blueprint("walker.pedestrian.0049", "child"),
            _Blueprint("walker.pedestrian.0015", "adult"),
            _Blueprint("walker.pedestrian.0050", "Child"),
            _Blueprint("walker.pedestrian.0099", None),
        ]
    )


class TestTheChoice:
    def test_the_walkers_of_an_age_are_listed_by_id(self) -> None:
        assert walker_blueprints(_world(), "child") == [
            "walker.pedestrian.0049",
            "walker.pedestrian.0050",
            "walker.pedestrian.0052",
        ]
        assert walker_blueprints(_world(), "adult") == [
            "walker.pedestrian.0015",
            "walker.pedestrian.0030",
        ]
        assert len(walker_blueprints(_world())) == 6

    @pytest.mark.parametrize(
        ("walker_type", "expected"),
        [
            (ANY_CHILD, "walker.pedestrian.0049"),
            (ANY_ADULT, "walker.pedestrian.0015"),
            (ANY_WALKER, "walker.pedestrian.0015"),
            ("walker.pedestrian.0030", "walker.pedestrian.0030"),
        ],
    )
    def test_the_first_by_id_is_chosen(self, walker_type: str, expected: str) -> None:
        assert resolve_walker_type(_world(), walker_type) == expected

    def test_the_choice_is_the_same_every_time(self) -> None:
        chosen = {resolve_walker_type(_world(), ANY_CHILD) for _ in range(5)}
        assert chosen == {"walker.pedestrian.0049"}

    def test_a_server_without_children_is_refused(self) -> None:
        world = _World([_Blueprint("walker.pedestrian.0015", "adult")])
        with pytest.raises(ValueError, match="age 'child'"):
            resolve_walker_type(world, ANY_CHILD)

    def test_the_document_s_values_are_the_entity_s(self) -> None:
        assert PEDESTRIAN_AUTO_MODELS == (ANY_WALKER, ANY_CHILD, ANY_ADULT)


class TestTheSpawn:
    def test_a_child_is_spawned_as_the_child_chosen(self) -> None:
        world = MagicMock()
        library = _world().get_blueprint_library()
        world.get_blueprint_library.return_value.filter.side_effect = library.filter
        walker = MagicMock()
        world.try_spawn_actor.return_value = walker
        pedestrian = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="child",
                spawn_location=SpawnTransform(carla.Transform()),
                walker_type=ANY_CHILD,
            )
        )
        assert pedestrian.spawn(world) is walker
        world.get_blueprint_library.return_value.find.assert_called_once_with(
            "walker.pedestrian.0049"
        )
        assert pedestrian.walker_type == "walker.pedestrian.0049"


def _document(**pedestrian: Any) -> ScenarioDocument:
    return ScenarioDocument.model_validate(
        {
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
                {"id": "car", "kind": "vehicle", "spawn": {"lanelet_id": 243}},
                {
                    "id": "kid",
                    "kind": "pedestrian",
                    "spawn": {"lanelet_id": 243},
                    **pedestrian,
                },
            ],
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 5.0}}],
                "fail": [{"type": "timeout", "params": {"timeout_seconds": 30.0}}],
            },
        }
    )


def _errors_on(document: ScenarioDocument, index: int, field: str) -> list[str]:
    return [
        i.message
        for i in validate_document(document).errors
        if i.path == f"entities[{index}].{field}"
    ]


class TestTheDocument:
    @pytest.mark.parametrize("vehicle_type", PEDESTRIAN_AUTO_MODELS)
    def test_a_pedestrian_may_be_chosen_by_its_age(self, vehicle_type: str) -> None:
        document = _document(vehicle_type=vehicle_type)
        assert _errors_on(document, 2, "vehicle_type") == []
        assert _errors_on(document, 2, "size") == []

    def test_a_pedestrian_by_its_age_takes_no_size(self) -> None:
        document = _document(
            vehicle_type="auto:child", size={"length": 0.5, "width": 0.5}
        )
        assert _errors_on(document, 2, "size")

    @pytest.mark.parametrize("kind", ["vehicle", "motorcycle"])
    @pytest.mark.parametrize("vehicle_type", ["auto:child", "auto:adult"])
    def test_another_kind_is_not_chosen_by_age(
        self, kind: str, vehicle_type: str
    ) -> None:
        document = ScenarioDocument.model_validate(
            {
                **_document().model_dump(mode="json"),
                "entities": [
                    {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
                    {
                        "id": "other",
                        "kind": kind,
                        "vehicle_type": vehicle_type,
                        "spawn": {"lanelet_id": 243},
                    },
                ],
            }
        )
        errors = _errors_on(document, 1, "vehicle_type")
        assert any("pedestrian's walker by its age" in m for m in errors)

    def test_the_ego_is_not_chosen_by_age(self) -> None:
        document = ScenarioDocument.model_validate(
            {
                **_document().model_dump(mode="json"),
                "entities": [
                    {
                        "id": "ego",
                        "kind": "ego",
                        "vehicle_type": "auto:child",
                        "spawn": {"lanelet_id": 242},
                    }
                ],
            }
        )
        assert _errors_on(document, 0, "vehicle_type")

    def test_a_named_walker_still_works(self) -> None:
        document = _document(vehicle_type="walker.pedestrian.0049")
        assert _errors_on(document, 2, "vehicle_type") == []

    def test_the_run_builds_a_pedestrian_left_to_choose(self) -> None:
        built = built_entities(_document(vehicle_type="auto:child"))
        kid = built["kid"]
        assert isinstance(kid, PedestrianEntity)
        assert kid.walker_type == ANY_CHILD
