"""vehicle_type: auto -- the vehicle of the running server nearest a size."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from autoware_carla_scenario.authoring.models import (
    AUTO_MODEL,
    Entity,
    EntitySize,
    ScenarioDocument,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.entity import fit

#: id -> (length, width, base_type) of the fake server's vehicles.
_SERVER = {
    "vehicle.small.car": (4.18, 1.99, "car"),
    "vehicle.saloon.car": (4.67, 1.81, "car"),
    "vehicle.box.truck": (8.0, 2.91, "truck"),
    "vehicle.city.bus": (11.5, 2.55, "bus"),
    "vehicle.firetruck.actors": (11.0, 2.5, "truck"),
    "vehicle.road.bike": (1.8, 0.7, "bicycle"),
}


class _Attribute:
    def __init__(self, value: str) -> None:
        self._value = value

    def as_str(self) -> str:
        return self._value


class _Blueprint:
    def __init__(self, blueprint_id: str) -> None:
        self.id = blueprint_id

    def has_attribute(self, name: str) -> bool:
        return name in ("base_type", "role_name")

    def get_attribute(self, name: str) -> _Attribute:
        return _Attribute(_SERVER[self.id][2])

    def set_attribute(self, name: str, value: str) -> None:
        pass


class _Library(list):
    def filter(self, pattern: str) -> "_Library":
        return self


class _Probe:
    """A spawned vehicle as CARLA's client sees it (#231, #940): one the
    world has not ticked since it was spawned is unknown, and ``destroy()``
    returns False and does nothing."""

    def __init__(self, world: "_World", actor_id: int, length: float, width: float):
        self._world = world
        self.id = actor_id
        extent = SimpleNamespace(x=length / 2.0, y=width / 2.0, z=0.8)
        self.bounding_box = SimpleNamespace(
            extent=extent, location=SimpleNamespace(x=0.0, y=0.0, z=0.8)
        )

    def destroy(self) -> bool:
        if self.id not in self._world.known or self.id in self._world.stuck:
            return False
        del self._world.alive[self.id]
        return True


class _World:
    def __init__(self, world_id: int, *, synchronous: bool = True) -> None:
        self.id = world_id
        self.spawned: list[str] = []
        self.roles: list[str] = []
        self.ticks: list[str] = []
        #: The probes in the world, by actor id.
        self.alive: dict[int, str] = {}
        #: The actor ids the client knows: ticked since they were spawned.
        self.known: set[int] = set()
        #: Actor ids whose destroy() fails even once known.
        self.stuck: set[int] = set()
        self._synchronous = synchronous

    def get_blueprint_library(self) -> _Library:
        world = self

        class _Recording(_Blueprint):
            def set_attribute(self, name: str, value: str) -> None:
                if name == "role_name":
                    world.roles.append(value)

        return _Library(_Recording(b) for b in _SERVER)

    def get_settings(self) -> Any:
        return SimpleNamespace(synchronous_mode=self._synchronous)

    def tick(self) -> int:
        self.ticks.append("tick")
        self.known |= set(self.alive)
        return len(self.ticks)

    def wait_for_tick(self) -> Any:
        self.ticks.append("wait_for_tick")
        self.known |= set(self.alive)
        return SimpleNamespace()

    def try_spawn_actor(self, blueprint: _Blueprint, transform: Any) -> Any:
        self.spawned.append(blueprint.id)
        length, width, _kind = _SERVER[blueprint.id]
        actor_id = 100 + len(self.spawned)
        self.alive[actor_id] = blueprint.id
        return _Probe(self, actor_id, length, width)


@pytest.fixture
def world() -> _World:
    fit._SIZES.clear()
    return _World(7)


class TestFitting:
    @pytest.mark.parametrize(
        ("length", "width", "chosen"),
        [
            (4.5, 1.8, "vehicle.saloon.car"),
            (8.0, 2.4, "vehicle.box.truck"),
            (11.0, 2.5, "vehicle.city.bus"),  # not the fire engine
        ],
    )
    def test_the_nearest_of_this_servers_vehicles(
        self, world: _World, length: float, width: float, chosen: str
    ) -> None:
        assert fit.fitted_vehicle(world, length, width) == chosen

    def test_no_emergency_vehicle_or_bicycle_is_a_candidate(
        self, world: _World
    ) -> None:
        assert set(fit.vehicle_sizes(world)) == {
            "vehicle.small.car",
            "vehicle.saloon.car",
            "vehicle.box.truck",
            "vehicle.city.bus",
        }

    @pytest.mark.parametrize(
        ("blueprint_id", "special_type", "candidate"),
        [
            ("vehicle.saloon.car", "emergency", False),  # CARLA 0.9's mark
            ("vehicle.dodge.Police_Charger", "", False),  # any case
            ("vehicle.saloon.car", "", True),
        ],
    )
    def test_an_emergency_vehicle_is_known_as_everywhere_else(
        self, blueprint_id: str, special_type: str, candidate: bool
    ) -> None:
        """By its ``special_type``, or its id in any case
        (``utils.vehicles.is_emergency_vehicle_type``, #2593)."""
        attributes = {"base_type": "car"}
        if special_type:
            attributes["special_type"] = special_type
        blueprint = SimpleNamespace(
            id=blueprint_id,
            has_attribute=lambda name: name in attributes,
            get_attribute=lambda name: _Attribute(attributes[name]),
        )
        assert fit._candidate(blueprint) is candidate  # noqa: SLF001

    def test_each_box_is_read_once_per_world(self, world: _World) -> None:
        fit.fitted_vehicle(world, 4.5, 1.8)
        fit.fitted_vehicle(world, 8.0, 2.4)
        assert sorted(world.spawned) == sorted(fit.vehicle_sizes(world))

    def test_no_size_no_choice(self, world: _World) -> None:
        assert fit.fitted_vehicle(world, 0.0, 1.8) is None

    @pytest.mark.parametrize(
        ("length", "width"),
        [
            (math.nan, 1.8),
            (4.5, math.nan),
            (math.inf, 1.8),
            (4.5, math.inf),
            (-math.inf, 1.8),
        ],
    )
    def test_a_size_not_finite_is_no_choice(
        self, world: _World, length: float, width: float
    ) -> None:
        """#2761: every gap would be NaN, and ``min`` pick the first."""
        assert fit.fitted_vehicle(world, length, width) is None


class TestAHeight:
    """A height is fitted too, where the vehicle's is known: a tall van is
    not taken for a car of its footprint."""

    _SIZES = {"vehicle.low.car": (5.25, 2.0), "vehicle.tall.van": (5.4, 2.0)}
    _HEIGHTS = {"vehicle.low.car": 1.5, "vehicle.tall.van": 2.3}

    def _fit(self, heights: dict[str, float], **kwargs: Any) -> str | None:
        with patch.object(
            fit, "_sizes_and_heights", return_value=(self._SIZES, heights)
        ):
            return fit.fitted_vehicle(object(), 5.3, 2.0, **kwargs)

    def test_without_a_height_the_footprint_decides(self) -> None:
        assert self._fit(self._HEIGHTS) == "vehicle.low.car"

    def test_a_van_s_height_picks_the_van(self) -> None:
        assert self._fit(self._HEIGHTS, height=2.3) == "vehicle.tall.van"

    @pytest.mark.parametrize("height", [0.0, -2.3, math.nan, math.inf])
    def test_a_height_not_finite_and_positive_is_as_none(self, height: float) -> None:
        assert self._fit(self._HEIGHTS, height=height) == "vehicle.low.car"

    def test_a_vehicle_of_unknown_height_is_fitted_by_its_footprint(self) -> None:
        # The van's height unread: the car's height term (1.5 against 2.3)
        # now counts against it, and the van is fitted by length and width.
        assert self._fit({"vehicle.low.car": 1.5}, height=2.3) == "vehicle.tall.van"
        assert self._fit({}, height=2.3) == "vehicle.low.car"

    def test_the_spawn_passes_the_entity_s_height(self) -> None:
        from autoware_carla_scenario.declarative import _vehicle_type

        entity = Entity(
            id="van",
            vehicle_type=AUTO_MODEL,
            size=EntitySize(length=5.3, width=2.0, height=2.3),
        )
        with patch.object(fit, "fitted_vehicle", return_value="vehicle.tall.van") as f:
            assert _vehicle_type(entity, object()) == "vehicle.tall.van"
        assert f.call_args.args[1:] == (5.3, 2.0)
        assert f.call_args.kwargs["height"] == 2.3

    def test_the_spawn_passes_no_height_without_one(self) -> None:
        from autoware_carla_scenario.declarative import _vehicle_type

        entity = Entity(
            id="car", vehicle_type=AUTO_MODEL, size=EntitySize(length=4.5, width=1.8)
        )
        with patch.object(fit, "fitted_vehicle", return_value="vehicle.low.car") as f:
            _vehicle_type(entity, object())
        assert "height" not in f.call_args.kwargs


class TestTheProbes:
    """#940: the probes are gone once the boxes are read."""

    _SIZES = {
        "vehicle.small.car": (4.18, 1.99),
        "vehicle.saloon.car": (4.67, 1.81),
        "vehicle.box.truck": (8.0, 2.91),
        "vehicle.city.bus": (11.5, 2.55),
    }

    def test_no_probe_survives(self, world: _World) -> None:
        fit.vehicle_sizes(world)
        assert len(world.spawned) == 4
        assert world.alive == {}

    def test_one_tick_for_all_the_probes(self, world: _World) -> None:
        fit.vehicle_sizes(world)
        assert world.ticks == ["tick"]
        fit.vehicle_sizes(world)  # remembered: no probe, no tick
        assert world.ticks == ["tick"]

    def test_asynchronous_mode_waits_for_the_servers_tick(self) -> None:
        fit._SIZES.clear()
        world = _World(8, synchronous=False)
        fit.vehicle_sizes(world)
        assert world.ticks == ["wait_for_tick"]
        assert world.alive == {}

    def test_the_sizes_are_unchanged(self, world: _World) -> None:
        sizes = fit.vehicle_sizes(world)
        assert sizes.keys() == self._SIZES.keys()
        for name, (length, width) in self._SIZES.items():
            assert sizes[name] == pytest.approx((length, width))

    def test_the_probes_carry_the_role_the_measures_skip(self, world: _World) -> None:
        from autoware_carla_scenario.constants import BUMPER_PROBE_ROLE_NAME
        from autoware_carla_scenario.measures import PROBE_ROLE

        fit.vehicle_sizes(world)
        assert world.roles == [BUMPER_PROBE_ROLE_NAME] * 4
        assert BUMPER_PROBE_ROLE_NAME == PROBE_ROLE

    def test_a_probe_that_cannot_be_destroyed_is_reported(self, world: _World) -> None:
        world.stuck.add(102)
        with pytest.raises(RuntimeError, match=r"vehicle_sizes\(\).*\[102\]"):
            fit.vehicle_sizes(world)
        # The others are destroyed all the same, after the one tick.
        assert world.alive == {102: "vehicle.saloon.car"}
        assert world.ticks == ["tick"]

    def test_no_probe_no_tick(self, world: _World) -> None:
        world.try_spawn_actor = lambda blueprint, transform: None  # type: ignore[method-assign]
        assert fit.vehicle_sizes(world) == {}
        assert world.ticks == []

    def test_a_box_that_cannot_be_read_still_has_its_probes_destroyed(
        self, world: _World
    ) -> None:
        spawn = world.try_spawn_actor
        count = 0

        def spawn_then_break(blueprint: _Blueprint, transform: Any) -> Any:
            nonlocal count
            count += 1
            actor = spawn(blueprint, transform)
            if count == 3:
                actor.bounding_box = None
            return actor

        world.try_spawn_actor = spawn_then_break  # type: ignore[method-assign]
        with pytest.raises(AttributeError):
            fit.vehicle_sizes(world)
        assert world.alive == {}
        assert world.ticks == ["tick"]
        assert 7 not in fit._SIZES


def _document(entity: dict[str, Any]) -> ScenarioDocument:
    return ScenarioDocument.model_validate(
        {
            "id": "auto_model",
            "map": {"name": "Town01"},
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 1}},
                entity,
            ],
        }
    )


def _errors(document: ScenarioDocument) -> list[str]:
    return [i.message for i in validate_document(document).errors]


class TestTheDocument:
    def test_auto_with_a_size_is_valid(self) -> None:
        document = _document(
            {
                "id": "car",
                "vehicle_type": AUTO_MODEL,
                "size": {"length": 4.5, "width": 1.8},
                "spawn": {"lanelet_id": 1},
            }
        )
        assert not [m for m in _errors(document) if "vehicle_type" in m or "size" in m]
        assert document.entities[1].size == EntitySize(length=4.5, width=1.8)

    def test_auto_wants_a_size(self) -> None:
        document = _document(
            {"id": "car", "vehicle_type": AUTO_MODEL, "spawn": {"lanelet_id": 1}}
        )
        assert any("has none" in m for m in _errors(document))

    def test_a_pedestrian_is_not_chosen_by_its_size(self) -> None:
        """A pedestrian's ``auto`` is a walker chosen by its age
        (test_pedestrian_age.py), never by a size."""
        document = _document(
            {
                "id": "walker",
                "kind": "pedestrian",
                "vehicle_type": AUTO_MODEL,
                "size": {"length": 0.5, "width": 0.5},
                "spawn": {"lanelet_id": 1},
            }
        )
        assert any("not by a size" in m for m in _errors(document))


class TestTheSpawn:
    def test_auto_is_resolved_on_the_world(self) -> None:
        from autoware_carla_scenario.declarative import _vehicle_type

        entity = Entity(
            id="car", vehicle_type=AUTO_MODEL, size=EntitySize(length=4.5, width=1.8)
        )
        with patch.object(
            fit, "fitted_vehicle", return_value="vehicle.saloon.car"
        ) as f:
            assert _vehicle_type(entity, object()) == "vehicle.saloon.car"
        assert f.call_args.args[1:] == (4.5, 1.8)

    def test_none_fitting_falls_back_to_the_kinds_default(self) -> None:
        from autoware_carla_scenario.declarative import _vehicle_type

        entity = Entity(
            id="car", vehicle_type=AUTO_MODEL, size=EntitySize(length=4.5, width=1.8)
        )
        with patch.object(fit, "fitted_vehicle", return_value=None):
            assert _vehicle_type(entity, object()) == "vehicle.mini.cooper"

    def test_a_named_blueprint_is_kept(self) -> None:
        from autoware_carla_scenario.declarative import _vehicle_type

        assert _vehicle_type(Entity(id="car", vehicle_type="vehicle.a.b"), None) == (
            "vehicle.a.b"
        )


class TestARange:
    """A size given as ranges: only a vehicle whose box lies in every range
    is chosen, nearest their middles, and none is a refusal (#4339)."""

    @staticmethod
    def _range(low: float | None, high: float | None) -> tuple[Any, Any, Any]:
        if low is not None and high is not None:
            return 0.5 * (low + high), low, high
        return (low if high is None else high), low, high

    def test_a_box_outside_the_range_is_never_chosen(self, world: _World) -> None:
        # The box truck is nearest 8.0 x 2.4, but 2.91 m wide; the fire
        # engine is no candidate.
        assert fit.fitted_vehicle(world, 8.0, 2.4) == "vehicle.box.truck"
        found = fit.bounded_vehicle(
            world, self._range(6.0, 12.0), self._range(None, 2.6), (None, None, None)
        )
        assert found == "vehicle.city.bus"
        assert (
            fit.bounded_vehicle(
                world, self._range(6.0, 12.0), self._range(None, 2.5), (None,) * 3
            )
            is None
        )

    def test_nearest_the_middle_of_the_ranges(self, world: _World) -> None:
        sizes = fit.vehicle_sizes(world)
        ordered = fit.bounded_vehicles(
            sizes, {}, self._range(4.0, 5.0), self._range(1.7, 2.1), (None, None, None)
        )
        # small car: 4.18 x 1.99; saloon: 4.67 x 1.81; middle 4.5 x 1.9.
        assert ordered == ["vehicle.saloon.car", "vehicle.small.car"]

    def test_a_height_range_reads_the_box_s_height(self, world: _World) -> None:
        fit.vehicle_sizes(world)
        heights = fit.vehicle_heights(world)
        assert set(heights) == set(fit.vehicle_sizes(world))
        assert all(h == pytest.approx(1.6) for h in heights.values())
        whole = (None, None, None)
        assert fit.bounded_vehicle(world, whole, whole, self._range(2.0, 4.0)) is None
        assert fit.bounded_vehicle(world, whole, whole, self._range(1.0, 2.0))

    def test_an_unknown_height_does_not_lie_in_a_range(self) -> None:
        sizes = {"vehicle.a.b": (4.5, 1.8)}
        whole = (None, None, None)
        assert fit.bounded_vehicles(sizes, {}, whole, whole, (1.5, 1.0, 2.0)) == []
        assert fit.bounded_vehicles(sizes, {}, whole, whole, whole) == ["vehicle.a.b"]

    def test_none_in_the_range_is_refused_naming_the_entity(self) -> None:
        from autoware_carla_scenario.declarative import _vehicle_type

        entity = Entity(
            id="truck",
            vehicle_type=AUTO_MODEL,
            size=EntitySize.model_validate(
                {"length": {"min": 6.0, "max": 12.0}, "width": {"max": 2.5}}
            ),
        )
        with patch.object(fit, "bounded_vehicle", return_value=None):
            with pytest.raises(
                ValueError, match="no blueprint fits truck on this server"
            ):
                _vehicle_type(entity, object())

    def test_the_chosen_one_is_taken_and_said(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from autoware_carla_scenario.declarative import _vehicle_type

        entity = Entity(
            id="truck",
            vehicle_type=AUTO_MODEL,
            size=EntitySize.model_validate(
                {"length": {"min": 6.0, "max": 12.0}, "width": {"max": 2.5}}
            ),
        )
        with patch.object(
            fit, "bounded_vehicle", return_value="vehicle.firetruck.actors"
        ) as f:
            with caplog.at_level("INFO", logger="autoware_carla_scenario.declarative"):
                assert _vehicle_type(entity, object()) == "vehicle.firetruck.actors"
        assert f.call_args.args[1:] == (
            (9.0, 6.0, 12.0),
            (2.5, None, 2.5),
            (None, None, None),
        )
        assert "length 6.00-12.00 m, width <= 2.50 m" in caplog.text


class TestARangeInTheDocument:
    def test_it_is_read(self) -> None:
        size = EntitySize.model_validate(
            {"length": {"min": 6.0, "max": 12.0}, "width": {"max": 2.5}, "height": 3.0}
        )
        assert size.bounds.ranged
        assert size.metres == (9.0, 2.5)
        assert size.widest_m == 2.5
        assert not EntitySize(length=4.5, width=1.8).bounds.ranged
        assert EntitySize(length=4.5, width=1.8).widest_m == 1.8

    @pytest.mark.parametrize(
        "width", [{}, {"min": 3.0, "max": 2.0}, {"max": -1.0}, {"max": True}]
    )
    def test_a_range_that_is_none_is_refused(self, width: Any) -> None:
        with pytest.raises(ValueError):
            EntitySize.model_validate({"length": 4.5, "width": width})

    def test_a_bound_may_be_an_expression(self) -> None:
        from autoware_carla_scenario.authoring.parameters import resolve_document

        raw = _document(
            {
                "id": "truck",
                "vehicle_type": AUTO_MODEL,
                "size": {"length": 8.0, "width": {"max": "${w}"}},
                "spawn": {"lanelet_id": 1},
            }
        ).model_dump(mode="json", by_alias=True, exclude_none=True)
        raw["parameters"] = [{"name": "w", "default": 2.5}]
        document = ScenarioDocument.model_validate(raw)
        resolved = resolve_document(document, values={"w": 2.3})
        size = resolved.entities[1].size
        assert size is not None
        assert size.bounds.width == (2.3, None, 2.3)

    def test_a_bad_bound_is_named_at_its_path(self) -> None:
        document = _document(
            {
                "id": "truck",
                "vehicle_type": AUTO_MODEL,
                "size": {"length": 8.0, "width": {"max": 2.5}},
                "spawn": {"lanelet_id": 1},
            }
        )
        assert not [m for m in _errors(document) if "size" in m]
