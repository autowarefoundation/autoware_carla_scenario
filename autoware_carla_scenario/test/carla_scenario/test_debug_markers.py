"""Unit tests for the ego's debug markers, which the trajectory log records."""

from __future__ import annotations

from types import SimpleNamespace

from autoware_carla_scenario.debug_markers import DebugMarkers, DebugPolyline
from autoware_carla_scenario.entity.ego import EgoVehicle
from autoware_carla_scenario.ego_route import EgoRoute
from autoware_carla_scenario.scenario_runner import _ego_markers, _ego_route


def _markers(*points: tuple[float, float, float]) -> DebugMarkers:
    markers = DebugMarkers()
    markers.add_polyline(DebugPolyline(list(points)))
    return markers


def test_an_ego_shows_nothing_by_default() -> None:
    assert not EgoVehicle().debug_markers()


def test_the_runner_takes_what_the_ego_shows() -> None:
    markers = _markers((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    ego = SimpleNamespace(debug_markers=lambda: markers)
    assert _ego_markers(ego) is markers  # type: ignore[arg-type]


def test_an_ego_whose_markers_fail_does_not_fail_the_run() -> None:
    def _fail() -> DebugMarkers:
        raise RuntimeError("boom")

    assert _ego_markers(SimpleNamespace(debug_markers=_fail)) is None  # type: ignore[arg-type]


def test_an_ego_has_no_route_by_default() -> None:
    assert EgoVehicle().mission_route() is None


def test_the_runner_takes_the_egos_route_and_survives_one_that_fails() -> None:
    route = EgoRoute((1, 2), ())
    assert _ego_route(SimpleNamespace(mission_route=lambda: route)) is route  # type: ignore[arg-type]

    def _fail() -> EgoRoute:
        raise RuntimeError("boom")

    assert _ego_route(SimpleNamespace(mission_route=_fail)) is None  # type: ignore[arg-type]
