"""A hidden entity brought in by its Spawn card is cleared, claimed and
given its room to stop for its box where it will stand -- its blueprint's
box offset read at setup (``deferred_centre``) -- not for a box centred on
its origin (#4367), as an actor already in the world is (#884).

A car's box sits about 1.3 m ahead of its origin: centred on the origin, the
check covered ground behind the car and missed the 1.3 m in front of it, so
a hidden car was brought in 0.6 m into a stopped car with no warning.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from autoware_carla_scenario.actions import spawn as spawn_module
from autoware_carla_scenario.actions.spawn import SpawnAction
from autoware_carla_scenario.coordinate.poses import Lanelet2Pose
from autoware_carla_scenario.utils import clearance

from .test_clearance_box_centre import _World

#: The pending car's box: 4.6 m x 2.0 m, 1.3 m ahead of its origin.
_SIZE = (4.6, 2.0)
_CENTRE = (1.3, 0.0)


def _stopped_car(origin_x: float) -> Any:
    """A stopped car facing +x, its 4.6 m box 1.3 m ahead of its origin at
    *origin_x*: its body spans ``[origin_x - 1.0, origin_x + 3.6]``."""
    return _World({1: ("vehicle.stopped", origin_x, 0.0, 0.0, (2.3, 1.0), _CENTRE)})


class _Pending:
    """A vehicle entity declared but not spawned yet, its box read at setup."""

    def __init__(self, centre: Optional[tuple[float, float]]) -> None:
        self.deferred_size: Optional[tuple[float, float]] = _SIZE
        self.deferred_centre = centre
        self.spawned_at: list[Any] = []

    def spawn_deferred(self, world: Any, spot: Any) -> Any:
        self.spawned_at.append(spot)
        return SimpleNamespace(id=77)

    def enter_traffic(self, world: Any) -> None:
        pass


@pytest.fixture
def lane(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[float, float]]]:
    """A straight lane along +x, ``s`` metres on it at ``x = s``; where each
    one brought in is put, ``(x, y)``; the frame's claims cleared."""
    monkeypatch.setattr(
        spawn_module,
        "resolve_position",
        lambda position, reference: (float(position.s), 0.0, 0.0, 0.0),
    )
    monkeypatch.setattr(
        spawn_module,
        "_along_lane",
        lambda pose, d, lanes=None: Lanelet2Pose(pose.lanelet_id, pose.s + d),
    )
    put: list[tuple[float, float]] = []

    def _put(
        world: Any, found: Any, x: float, y: float, z: float, yaw: float, speed: float
    ) -> float:
        put.append((x, y))
        return z

    monkeypatch.setattr(spawn_module, "_put", _put)
    monkeypatch.setattr(spawn_module, "_keep_entry_speed", lambda found, speed: None)
    clearance._CACHE.claims = []
    clearance._CACHE.claims_z = []
    clearance._CACHE.claims_frame = -1
    yield put
    clearance._CACHE.claims = []
    clearance._CACHE.claims_z = []
    clearance._CACHE.claims_frame = -1
    spawn_module._BROUGHT_IN.clear()
    spawn_module._ENTERED.clear()


def _bring_in(
    world: Any,
    centre: Optional[tuple[float, float]],
    *,
    shift_max: float = 10.0,
    speed: float = 0.0,
) -> SpawnAction:
    action = SpawnAction(
        "npc", position=Lanelet2Pose(3, 0.0), shift_max=shift_max, speed=speed
    )
    pending: Any = _Pending(centre)
    assert action._bring_in_pending(world, pending)
    return action


def _claimed() -> list[tuple[float, float, float, float]]:
    """Each claim of this frame: its id, box centre ``(x, y)`` and half length."""
    return [(i, x, y, hl) for i, x, y, _yaw, hl, _hw in clearance._CACHE.claims]


class TestItsPlaceIsClearedForItsBox:
    def test_a_stopped_car_on_its_box_s_front_shifts_it_along_its_lane(
        self, lane: list[tuple[float, float]], caplog: pytest.LogCaptureFixture
    ) -> None:
        """The issue's repro: the stopped car's body at 3.0 to 7.6; the
        pending car's at -1.0 to 3.6 (centred on its origin: -2.3 to 2.3,
        clear).  Its box clears the stopped car's (and the 0.3 m margin)
        once its origin is past 8.9: 10 m on, the first step that is."""
        with caplog.at_level(logging.WARNING):
            _bring_in(_stopped_car(4.0), _CENTRE)
        assert lane == [(10.0, 0.0)]
        said = [r.getMessage() for r in caplog.records]
        assert any("10 m on along its lane" in m and "actor 1" in m for m in said)

    def test_with_no_room_to_shift_it_says_what_stands_there(
        self, lane: list[tuple[float, float]], caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            _bring_in(_stopped_car(4.0), _CENTRE, shift_max=4.0)
        assert lane == [(0.0, 0.0)]
        said = [r.getMessage() for r in caplog.records]
        assert any("where it was due, on actor 1" in m for m in said)

    def test_its_claim_is_its_box(self, lane: list[tuple[float, float]]) -> None:
        """Claimed for the frame where its box will stand, 1.3 m ahead of
        the origin it is put at: a second put there on the tick sees it."""
        _bring_in(_stopped_car(4.0), _CENTRE)
        assert _claimed() == [(-1, pytest.approx(11.3), pytest.approx(0.0), 2.3)]

    def test_the_room_to_stop_is_measured_from_its_box_s_front(
        self, lane: list[tuple[float, float]]
    ) -> None:
        """Entering at 4 m/s it needs 4 m clear ahead (2 m to stop and the
        2 m kept).  The stopped car's rear at 7.25: clear of a box centred on
        the origin (front 2.3, +4 +0.3 = 6.6) but not of its box (front 3.6,
        +4 +0.3 = 7.9).  Its box itself is clear, so it keeps its place,
        entering slower: at 3 m/s it needs 3.125 m (front at 7.025)."""
        action = _bring_in(_stopped_car(8.25), _CENTRE, speed=4.0)
        assert lane == [(0.0, 0.0)]
        assert action._speed == pytest.approx(3.0)


class TestUnchangedWithNoOffset:
    @pytest.mark.parametrize("centre", [None, (0.0, 0.0)])
    def test_a_box_on_its_origin_is_cleared_there(
        self,
        lane: list[tuple[float, float]],
        caplog: pytest.LogCaptureFixture,
        centre: Optional[tuple[float, float]],
    ) -> None:
        """Centred on its origin (-2.3 to 2.3, +0.3), the stopped car's rear
        at 3.0 is clear: put where it was due, unshifted, unsaid."""
        with caplog.at_level(logging.WARNING):
            _bring_in(_stopped_car(4.0), centre)
        assert lane == [(0.0, 0.0)]
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert _claimed() == [(-1, 0.0, 0.0, 2.3)]

    @pytest.mark.parametrize("centre", [None, (0.0, 0.0)])
    def test_its_room_to_stop_is_from_its_origin_centred_box(
        self, lane: list[tuple[float, float]], centre: Optional[tuple[float, float]]
    ) -> None:
        action = _bring_in(_stopped_car(8.25), centre, speed=4.0)
        assert action._speed == pytest.approx(4.0)


def test_an_actor_in_the_world_is_read_from_its_actor_not_offset() -> None:
    """*offset* is for one with no actor yet: an actor's own box offset
    stands (#884)."""
    world: Any = _World(
        {
            1: ("vehicle.stopped", 4.0, 0.0, 0.0, (2.3, 1.0), _CENTRE),
            2: ("vehicle.entering", -50.0, 0.0, 0.0, (2.3, 1.0), (0.0, 0.0)),
        }
    )
    # Actor 2's box is on its origin: -2.3 to 2.3 at 0, clear, whatever
    # offset is passed.
    assert spawn_module._taken(world, 2, 0.0, 0.0, 0.0, 2.3, 1.0, z=0.0) == -1
    taken = spawn_module._taken(
        world, 2, 0.0, 0.0, 0.0, 2.3, 1.0, z=0.0, offset=_CENTRE
    )
    assert taken == -1
    # With no actor (-1), the offset turns with its heading: facing +y its
    # box is 1.3 m along +y.
    turned = spawn_module._box_at(world, -1, 0.0, 0.0, 90.0, _CENTRE)
    assert turned == pytest.approx((0.0, 1.3))
    assert spawn_module._box_at(world, -1, 5.0, 6.0, 90.0, None) == (5.0, 6.0)


def test_a_pending_walker_is_cleared_on_its_origin(
    lane: list[tuple[float, float]],
) -> None:
    """A walker's box is taken at its origin, whatever offset was read."""
    from autoware_carla_scenario.entity.pedestrian_entity import PedestrianEntity

    walker: Any = object.__new__(PedestrianEntity)
    walker.deferred_size = (0.6, 0.6)
    walker.deferred_centre = _CENTRE
    walker.spawn_deferred = lambda world, spot: SimpleNamespace(id=78)
    walker.enter_traffic = lambda world: None
    action = SpawnAction("npc", position=Lanelet2Pose(3, 0.0))
    world: Any = _World({})
    assert action._bring_in_pending(world, walker)
    assert lane == [(0.0, 0.0)]
    assert _claimed() == [(-1, 0.0, 0.0, 0.3)]
