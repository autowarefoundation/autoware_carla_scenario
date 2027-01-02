"""A recording played by where the ego is on it (replay/place.py)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

from autoware_carla_scenario.actions import replay_traffic
from autoware_carla_scenario.actions.replay_traffic import ReplayTrafficAction
from autoware_carla_scenario.replay import EgoPath, PlaceClock, load_recording
from autoware_carla_scenario.signals import controller as signals
from autoware_carla_scenario.signals.controller import Phase, SignalController
from autoware_carla_scenario.signals.registry import (
    clear_signal_controllers,
    register_signal_controller,
)

from .test_replay_traffic import _World, _straight, write_t4_dataset
from .test_t4scene_import import _write

_DT = 0.1


def _path(
    places: list[tuple[float, float]], yaws: Optional[list[float]] = None
) -> EgoPath:
    """A path with a sample every 0.1 s."""
    return EgoPath(
        times_s=np.arange(len(places), dtype=np.float64) * np.float64(_DT),
        places=np.array(places),
        yaws=np.array(yaws if yaws is not None else [0.0] * len(places)),
    )


#: 10 m/s for 10 s.
_DRIVE = _path([(float(k), 0.0) for k in range(101)])


def _times(
    path: EgoPath, xs: list[float], standstill_s: float = 5.0, start_s: float = 0.0
) -> list[float]:
    """The recording's time at each of an ego's places, 0.1 s apart."""
    clock = PlaceClock(path, start_s, standstill_s)
    return [
        clock.advance(x, 0.0, 0.0, abs(x - before) / _DT, _DT)
        for before, x in zip(xs, xs[1:])
    ]


def test_an_ego_driving_as_recorded_sees_the_recording_by_the_clock() -> None:
    times = _times(_DRIVE, [float(k) for k in range(60)])
    np.testing.assert_allclose(times, _DT * np.arange(1, 60), atol=1e-9)


@pytest.mark.parametrize("speed", [4.0, 25.0])
def test_the_recording_goes_as_fast_as_the_ego(speed: float) -> None:
    """Never farther off than the reach: a slower ego is waited for, and a
    faster one caught up with."""
    xs = [speed * _DT * k for k in range(38)]
    for x, t in zip(xs[1:], _times(_DRIVE, xs)):
        assert abs(10.0 * t - x) <= 1.5 + 1e-9


def test_the_recording_never_runs_back() -> None:
    times = _times(_DRIVE, [0.0, 20.0, 15.0, 10.0])
    assert times == sorted(times)


def test_what_the_recorded_ego_waited_through_takes_as_long_again() -> None:
    """3 s at a light, with a jitter that adds up to no distance."""
    places = [(float(k), 0.0) for k in range(21)]
    places += [(20.0 + 0.03 * (-1) ** k, 0.0) for k in range(30)]
    places += [(20.0 + k, 0.0) for k in range(1, 20)]
    path = _path(places)
    # The ego stops a metre short of where the recorded one did.
    xs = [float(k) for k in range(20)] + [19.0] * 31
    times = _times(path, xs)
    np.testing.assert_allclose(times, _DT * np.arange(1, 51), atol=1e-9)


def test_an_ego_standing_short_is_waited_for_and_then_the_clock_runs() -> None:
    """Else it and a road user it waits for would wait for each other."""
    xs = [0.5 * k for k in range(21)] + [10.0] * 40
    times = _times(_DRIVE, xs, standstill_s=2.0)
    held = 1.15  # 10 m and the reach, at 10 m/s
    assert times[20 + 18] == pytest.approx(held)
    assert times[-1] == pytest.approx(held + 2.0, abs=0.11)
    # It moves on: the recording waits for it again.
    clock = PlaceClock(_DRIVE, 0.0, 0.5)
    for _ in range(20):
        ahead = clock.advance(0.0, 0.0, 0.0, 0.0, _DT)
    assert ahead > 1.0
    assert clock.advance(0.3, 0.0, 0.0, 3.0, _DT) == ahead


def test_the_recording_plays_out_once_the_ego_is_at_its_end() -> None:
    clock = PlaceClock(_DRIVE, 9.0, 5.0)
    for k in range(30):
        clock.advance(min(90.0 + k, 99.0), 0.0, 0.0, 10.0, _DT)
    assert clock.time_s > 10.0


def test_a_place_passed_twice_is_taken_in_order() -> None:
    """Out and back in the lane beside: the heading tells them apart."""
    out = [(float(k), 0.0) for k in range(31)]
    turn = [
        (30.0 + 1.75 * math.sin(a), 1.75 - 1.75 * math.cos(a))
        for a in np.linspace(0.3, math.pi, 6)
    ]
    back = [(30.0 - k, 3.5) for k in range(1, 31)]
    yaws = [0.0] * 31 + np.linspace(0.3, math.pi, 6).tolist() + [math.pi] * 30
    clock = PlaceClock(_path(out + turn + back, yaws), 0.0, 5.0)
    for k in range(1, 30):
        # A lane's width over, nearer the way back.
        clock.advance(float(k), 2.5, 0.0, 10.0, _DT)
    assert clock.time_s == pytest.approx(2.9)


def test_a_recorded_ego_that_never_moved_is_played_by_the_clock() -> None:
    times = _times(_path([(0.0, 0.0)] * 5), [5.0] * 5)
    assert times == pytest.approx([0.1, 0.2, 0.3, 0.4])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("times_s", np.zeros(0), "no samples"),
        ("times_s", np.zeros(2), "not increasing"),
        ("yaws", np.zeros(3), "yaws"),
        ("places", np.full((2, 2), np.nan), "places are not all finite"),
    ],
)
def test_a_path_that_is_none_is_refused(field: str, value: Any, message: str) -> None:
    fields: dict[str, Any] = {
        "times_s": np.array([0.0, 1.0]),
        "places": np.zeros((2, 2)),
        "yaws": np.zeros(2),
    }
    with pytest.raises(ValueError, match=message):
        EgoPath(**{**fields, field: value})


# -- the action ------------------------------------------------------------------


def test_a_scene_s_ego_is_read_at_its_middle(tmp_path: Path) -> None:
    ego = load_recording(_write(tmp_path)).ego
    assert ego is not None
    # base_link at x = 20 + row, heading 0.02; the middle is 1.4 m ahead.
    np.testing.assert_allclose(
        ego.places[:2], [[21.4, 0.528], [22.4, 0.528]], atol=1e-3
    )
    np.testing.assert_allclose(ego.yaws, 0.02)
    assert load_recording(_write(tmp_path / "b", with_ego=False)).ego is None


class _Ego:
    """An ego the test moves along x, in CARLA's frame (the map's, y flipped)."""

    def __init__(self) -> None:
        self.x = 21.4
        self.speed = 0.0

    def get_transform(self) -> Any:
        return SimpleNamespace(
            location=SimpleNamespace(x=self.x, y=-0.5, z=0.0),
            rotation=SimpleNamespace(yaw=0.0),
        )

    def get_velocity(self) -> Any:
        return SimpleNamespace(x=self.speed, y=0.0, z=0.0)


@pytest.fixture
def ego(monkeypatch: pytest.MonkeyPatch) -> _Ego:
    ego = _Ego()
    monkeypatch.setattr(
        replay_traffic, "find_actor_by_role_name", lambda world, role: ego
    )
    monkeypatch.setattr(
        ReplayTrafficAction, "_map_offsets", lambda self: (0.0, 0.0, 0.0)
    )
    return ego


def _drive(action: Any, world: Any, ego: _Ego, speed: float, ticks: int, first: int):
    ego.speed = speed
    for k in range(first, first + ticks):
        ego.x += speed * _DT
        action.tick(world, k * _DT)


def test_the_road_users_wait_for_a_slow_ego(tmp_path: Path, ego: _Ego) -> None:
    world = _World()
    action = ReplayTrafficAction(
        _write(tmp_path), follow="ego", include_pedestrians=True
    )
    action.tick(world, 0.0)  # type: ignore[arg-type]
    car = next(a for a in world.alive.values() if a.type_id.startswith("vehicle"))
    assert car.velocity.x == pytest.approx(5.0)
    # Half as fast as recorded (10 m/s), over 5 m: where the recorded ego was
    # at 0.5 s, and up to the reach, 0.15 s, further.
    _drive(action, world, ego, 5.0, 10, 1)
    box = car.transform.location.x + 0.1
    assert box == pytest.approx(60.0 + 5.0 * 0.65, abs=0.02)
    assert car.velocity.x == pytest.approx(2.5, abs=0.01)
    # It stops, and so do they.
    _drive(action, world, ego, 0.0, 3, 11)
    assert car.transform.location.x + 0.1 == pytest.approx(box)
    assert car.velocity.x == 0.0
    # It jumps ahead, and they with it, at no more than twice their speed.
    ego.x += 9.0
    _drive(action, world, ego, 10.0, 1, 14)
    assert car.transform.location.x + 0.1 > box + 3.0
    assert car.velocity.x == pytest.approx(10.0)


def test_the_replay_ends_at_its_end_time_whoever_keeps_the_time(
    tmp_path: Path, ego: _Ego
) -> None:
    scene = _write(tmp_path)
    for follow in ("clock", "ego"):
        ego.x = 21.4
        world = _World()
        action = ReplayTrafficAction(scene, follow=follow, end_time_s=0.5)
        action.tick(world, 0.0)  # type: ignore[arg-type]
        _drive(action, world, ego, 10.0, 5, 1)
        assert not action.finished
        _drive(action, world, ego, 10.0, 1, 6)
        assert action.finished and not world.alive


def test_the_recorded_lights_keep_step_with_the_replay(
    tmp_path: Path, ego: _Ego, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    shown: list[str] = []
    monkeypatch.setattr(signals, "world_seconds", lambda world: now[0])
    monkeypatch.setattr(
        signals, "_apply", lambda phase, world, name: shown.append(phase.name)
    )
    lights = SignalController(
        "recorded_signals", (Phase("red", 1.0, ()), Phase("green", 60.0, ()))
    )
    clear_signal_controllers()
    register_signal_controller(lights)
    world: Any = _World()
    action = ReplayTrafficAction(
        _write(tmp_path), follow="ego", signal_controller="recorded_signals"
    )
    try:
        for k in range(31):
            # Half the recorded speed: 1 s into the recording after 1.7 s.
            ego.speed = 5.0
            ego.x = 21.4 + 0.5 * k
            now[0] = 100.0 + k * _DT
            lights.tick(world)
            action.tick(world, k * _DT)
            if shown == ["red", "green"]:
                break
        assert shown == ["red", "green"]
        assert k == pytest.approx(17, abs=1)
    finally:
        clear_signal_controllers()


def test_a_replay_says_once_that_its_lights_are_missing(
    tmp_path: Path, ego: _Ego, caplog: pytest.LogCaptureFixture
) -> None:
    clear_signal_controllers()
    world = _World()
    action = ReplayTrafficAction(
        _write(tmp_path), follow="ego", signal_controller="gone"
    )
    _drive(action, world, ego, 10.0, 4, 0)
    assert caplog.text.count("no signal controller named 'gone'") == 1


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"follow": "ego"}, "has none: it is read from a T4Scene"),
        ({"follow": "place"}, "follow must be one of clock, ego"),
        ({"start_time_s": 0.2, "end_time_s": 0.2}, "not after start_time_s"),
        ({"standstill_s": -1.0}, "standstill_s must be finite"),
        ({"end_time_s": math.nan}, "end_time_s must be finite"),
    ],
)
def test_a_replay_that_cannot_be_is_refused(
    tmp_path: Path, settings: dict[str, Any], message: str
) -> None:
    dataset = write_t4_dataset(
        tmp_path / "Run.t4", {"car": ("car", _straight(range(5), 0.0, 1.0))}
    )
    with pytest.raises(ValueError, match=message):
        ReplayTrafficAction(dataset, **settings)
