"""A roadside place written to the thing's near side (#4288):
``RouteRoadsidePose(kerb_to="near_side")``.

``kerb_distance`` puts the centre of what is spawned there that far beyond
the road's edge; a document does not know how wide a ``vehicle_type: auto``
turns out (the server's vehicle nearest its size).  A wall asked for as
10 x 2.5 m spawned as an 8.0 x 2.91 m truck, its near side 0.2 m nearer the
route than written, and the stl driver took it for an obstacle in its way.
With ``kerb_to: near_side`` the spawn moves it out by its actor's own half
extent across the route.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from autoware_carla_scenario import SpawnAction
from autoware_carla_scenario.actions import spawn as spawn_module
from autoware_carla_scenario.trajectory.authoring import (
    format_route_vertices,
    parse_route_vertices,
    route_pose,
)
from autoware_carla_scenario.trajectory.model import (
    RouteRoadsidePose,
    near_side_to_centre,
)


class TestTheModel:
    def test_the_default_is_the_centre(self) -> None:
        assert RouteRoadsidePose().kerb_to == "centre"

    def test_anything_else_is_refused(self) -> None:
        with pytest.raises(
            ValueError, match="kerb_to must be one of centre, near_side"
        ):
            RouteRoadsidePose(kerb_to="edge")

    def test_a_near_side_pose_is_out_by_the_half_width(self) -> None:
        pose = RouteRoadsidePose(
            ds=3.0, side="kerb", kerb_distance=1.2, kerb_to="near_side", yaw=0.0
        )
        centre = near_side_to_centre(pose, 4.0, 1.455)
        assert (centre.ds, centre.side, centre.kerb_to, centre.yaw) == (
            3.0,
            "kerb",
            "centre",
            0.0,
        )
        assert centre.kerb_distance == pytest.approx(2.655)

    def test_without_a_yaw_it_is_along_the_route(self) -> None:
        pose = RouteRoadsidePose(kerb_distance=1.0, kerb_to="near_side")
        assert near_side_to_centre(pose, 4.0, 1.0).kerb_distance == pytest.approx(2.0)

    def test_turned_across_it_is_out_by_the_half_length(self) -> None:
        pose = RouteRoadsidePose(
            kerb_distance=1.0, kerb_to="near_side", yaw=math.pi / 2.0
        )
        assert near_side_to_centre(pose, 4.0, 1.0).kerb_distance == pytest.approx(5.0)

    def test_a_centre_pose_is_as_it_is(self) -> None:
        pose = RouteRoadsidePose(kerb_distance=1.0)
        assert near_side_to_centre(pose, 4.0, 1.0) is pose


class TestTheText:
    def test_it_is_read_and_written(self) -> None:
        (row,) = parse_route_vertices(
            "roadside ds=4 side=kerb kerb_distance=1.2 kerb_to=near_side yaw=0"
        )
        assert route_pose(row) == RouteRoadsidePose(
            ds=4.0, side="kerb", kerb_distance=1.2, kerb_to="near_side", yaw=0.0
        )
        assert "kerb_to=near_side" in format_route_vertices([row])

    def test_the_default_is_left_out(self) -> None:
        (row,) = parse_route_vertices("roadside ds=4 kerb_distance=1.2")
        assert "kerb_to" not in format_route_vertices([row])


class _World:
    """A world with no road users: every place is clear."""

    id = 428800
    frame = 1

    def get_snapshot(self) -> list[Any]:
        return []

    def get_actors(self) -> list[Any]:
        return []

    def get_actor(self, actor_id: int) -> None:
        return None


def test_a_spawn_puts_the_near_side_kerb_distance_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spawn resolves the pose moved out by its actor's half width: the
    pose it resolves is the centre one, the thing's near side where written."""
    resolved: list[Any] = []

    def resolve(
        position: Any, reference: Any = None
    ) -> tuple[float, float, float, float]:
        resolved.append(position)
        return (0.0, 0.0, 0.0, 0.0)

    monkeypatch.setattr(spawn_module, "resolve_along_lane", resolve)
    monkeypatch.setattr(spawn_module, "resolve_position", resolve)
    pose = RouteRoadsidePose(
        ds=-6.0,
        side="kerb",
        kerb_distance=1.2,
        kerb_to="near_side",
        yaw=0.0,
        anchor="junction:0:entry",
    )
    spawn = SpawnAction("corner", position=pose, shift_max=0.0)
    assert spawn._place(_World(), -1, 4.0, 1.455) is not None  # type: ignore[arg-type]
    (given,) = resolved
    assert given.kerb_to == "centre"
    assert given.kerb_distance == pytest.approx(1.2 + 1.455)
