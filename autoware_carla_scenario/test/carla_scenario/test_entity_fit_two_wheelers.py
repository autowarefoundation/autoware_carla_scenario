"""vehicle_type: auto with a size on a motorcycle or a bicycle: the server's
one of its kind (its ``base_type``) whose box is nearest the size, or lies in
its ranges, as a vehicle's is chosen (#4339).

The boxes are mini-carla's.
"""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import patch

import pytest

from autoware_carla_scenario.authoring.models import AUTO_MODEL, Entity, EntitySize
from autoware_carla_scenario.declarative import _vehicle_type
from autoware_carla_scenario.entity import ANY_BICYCLE, ANY_MOTORCYCLE, fit

from . import test_entity_fit as base

#: id -> (length, width, base_type): mini-carla's two-wheelers, and a car.
_SERVER = {
    "vehicle.saloon.car": (4.67, 1.81, "car"),
    "vehicle.diamondback.century": (1.656, 0.582, "bicycle"),
    "vehicle.gazelle.omafiets": (1.844, 0.66, "bicycle"),
    "vehicle.bh.crossbike": (1.51, 0.866, "bicycle"),
    "vehicle.yamaha.yzf": (2.19, 0.866, "motorcycle"),
    "vehicle.harley-davidson.low_rider": (2.35, 0.766, "motorcycle"),
    "vehicle.kawasaki.ninja": (2.044, 0.796, "motorcycle"),
    "vehicle.vespa.zx125": (1.818, 0.866, "motorcycle"),
}
#: The ODD's ranges: (target, low, high) as SizeBounds holds them.
_BICYCLE = ((1.4725, 1.045, 1.9), (0.515, 0.43, 0.6), (None, None, None))
_MOTORCYCLE = ((2.1325, 1.65, 2.615), (0.7875, 0.615, 0.96), (None, None, None))
#: The ODD's motorcycle height range, which the fake boxes (1.6 m high) miss.
_MOTORCYCLE_HEIGHT = (1.25, 0.995, 1.505)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(base, "_SERVER", _SERVER)
    fit._SIZES.clear()
    fit._BASE_TYPE_SIZES.clear()
    fit._HEIGHTS.clear()
    return base._World(31)


class TestTheBoxes:
    def test_each_kind_has_its_own(self, world: Any) -> None:
        assert set(fit.base_type_sizes(world, "bicycle")) == {
            "vehicle.diamondback.century",
            "vehicle.gazelle.omafiets",
            "vehicle.bh.crossbike",
        }
        assert len(fit.base_type_sizes(world, "MOTORCYCLE")) == 4
        # A car is none of them, and no two-wheeler is a fitted vehicle.
        assert set(fit.vehicle_sizes(world)) == {"vehicle.saloon.car"}

    def test_they_are_read_once_per_world(self, world: Any) -> None:
        fit.base_type_sizes(world, "bicycle")
        fit.base_type_sizes(world, "bicycle")
        assert sorted(world.spawned) == sorted(fit.base_type_sizes(world, "bicycle"))
        assert world.alive == {}


class TestTheChoice:
    def test_only_the_diamondback_lies_in_the_bicycle_range(self, world: Any) -> None:
        found = fit.bounded_vehicle(world, *_BICYCLE, base_type="bicycle")
        assert found == "vehicle.diamondback.century"

    def test_every_motorcycle_lies_in_its_range_the_nearest_first(
        self, world: Any
    ) -> None:
        sizes, heights = fit._sizes_and_heights(world, "motorcycle")
        ordered = fit.bounded_vehicles(sizes, heights, *_MOTORCYCLE)
        assert len(ordered) == 4
        assert ordered[0] == "vehicle.kawasaki.ninja"
        assert fit.bounded_vehicle(world, *_MOTORCYCLE, base_type="motorcycle") == (
            "vehicle.kawasaki.ninja"
        )
        # A height range reads their boxes' heights too.
        high = (*_MOTORCYCLE[:2], _MOTORCYCLE_HEIGHT)
        assert fit.bounded_vehicle(world, *high, base_type="motorcycle") is None

    def test_a_box_alone_takes_the_nearest(self, world: Any) -> None:
        assert (
            fit.fitted_vehicle(world, 1.5, 0.85, base_type="bicycle")
            == "vehicle.bh.crossbike"
        )
        assert fit.fitted_vehicle(world, 1.5, 0.85) == "vehicle.saloon.car"

    def test_none_in_a_range_is_none(self, world: Any) -> None:
        narrow = ((0.4, None, 0.4), (0.4, None, 0.4), (None, None, None))
        assert fit.bounded_vehicle(world, *narrow, base_type="bicycle") is None


def _entity(kind: str, size: Any = None) -> Entity:
    raw: dict[str, Any] = {"id": "vru", "kind": kind, "vehicle_type": AUTO_MODEL}
    if size is not None:
        raw["size"] = size
    return Entity.model_validate(raw)


class TestTheSpawn:
    @pytest.mark.parametrize(
        ("kind", "anyone"), [("bicycle", ANY_BICYCLE), ("motorcycle", ANY_MOTORCYCLE)]
    )
    def test_no_size_is_whichever_the_server_has(self, kind: str, anyone: str) -> None:
        assert _vehicle_type(_entity(kind), cast(Any, object())) == anyone

    def test_a_range_picks_among_its_kind(self, world: Any) -> None:
        bike = _entity(
            "bicycle",
            {"length": {"min": 1.045, "max": 1.9}, "width": {"min": 0.43, "max": 0.6}},
        )
        assert _vehicle_type(bike, world) == "vehicle.diamondback.century"

    def test_none_in_the_range_is_refused_naming_the_kind(self, world: Any) -> None:
        bike = _entity("bicycle", {"length": {"max": 1.9}, "width": {"max": 0.5}})
        with pytest.raises(
            ValueError, match="no bicycle's box lies in length <= 1.90 m, width <= 0.50"
        ):
            _vehicle_type(bike, world)

    def test_a_box_picks_the_nearest_of_its_kind(self, world: Any) -> None:
        moto = _entity("motorcycle", {"length": 2.3, "width": 0.77})
        assert _vehicle_type(moto, world) == "vehicle.harley-davidson.low_rider"

    def test_a_server_with_none_of_its_kind_spawns_whichever(self) -> None:
        moto = _entity("motorcycle", EntitySize(length=2.0, width=0.8).model_dump())
        with patch.object(fit, "fitted_vehicle", return_value=None) as f:
            assert _vehicle_type(moto, cast(Any, object())) == ANY_MOTORCYCLE
        assert f.call_args.kwargs == {"base_type": "motorcycle"}
