"""A contact's start frame is its earliest event's, whatever order the two
actors' sensors deliver them in."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from autoware_carla_scenario.collision_events import REPEAT_S, CollisionEventMonitor


def _event(frame: int, other_id: int, role: str) -> NS:
    other = NS(id=other_id, type_id="vehicle.x", attributes={"role_name": role})
    return NS(frame=frame, other_actor=other, normal_impulse=NS(x=3.0, y=0.0, z=0.0))


def _monitor() -> CollisionEventMonitor:
    monitor = CollisionEventMonitor()
    monitor._frame = 12
    monitor._names = {1: "a", 2: "b"}
    return monitor


def test_a_later_frame_heard_first_does_not_start_the_contact() -> None:
    monitor = _monitor()
    monitor._on_event(1, _event(12, 2, "b"))
    monitor._on_event(2, _event(11, 1, "a"))
    (start,) = monitor._collisions(0.6)
    assert start.phase == "start"
    assert start.start_frame == 11


def test_an_earlier_frame_heard_a_tick_late_moves_the_contact_back() -> None:
    monitor = _monitor()
    monitor._on_event(1, _event(12, 2, "b"))
    assert [r.start_frame for r in monitor._collisions(0.6)] == [12]
    monitor._on_event(2, _event(11, 1, "a"))
    assert monitor._collisions(0.65) == []
    monitor._frame = 40
    (end,) = monitor._collisions(0.65 + REPEAT_S + 0.1)
    assert end.phase == "end"
    assert end.start_frame == 11


@pytest.mark.parametrize("server_start", [0.0, 3.7, 12.35, 101.15])
@pytest.mark.parametrize("last_tick", [10, 11])
def test_a_pair_quiet_for_exactly_repeat_s_is_still_one_contact(
    server_start: float, last_tick: int
) -> None:
    """A pair that touches again 21 ticks of 0.05 s after its last event was
    quiet for REPEAT_S on the 20th, which keeps it one contact, wherever the
    server's clock started (#3327)."""
    monitor = _monitor()
    server = server_start
    phases: list[str] = []
    for tick in range(last_tick + 21 + 40):
        server += 0.05  # CARLA's elapsed_seconds
        if tick <= last_tick or tick == last_tick + 21:
            monitor._on_event(1, _event(tick, 2, "b"))
        phases += [r.phase for r in monitor._collisions(server - server_start)]
    assert phases == ["start", "end"]
