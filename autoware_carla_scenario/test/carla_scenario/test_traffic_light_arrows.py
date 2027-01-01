"""Green arrow lamps: lit by the traffic_signal action, told to the driver and
written to the trajectory log (coordinate.traffic_light_arrows)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest
import typesafe_carla.carla as carla
from carla_driver_interface.protocol import carla_driver_pb2

from autoware_carla_scenario.actions.traffic_signal import (
    TrafficLightTarget,
    TrafficSignalAction,
)
from autoware_carla_scenario.coordinate import traffic_light_arrows
from autoware_carla_scenario.coordinate.traffic_light_arrows import (
    arrows_setting,
    clear_green_arrows,
    green_arrows,
    set_green_arrows,
)
from autoware_carla_scenario.trajectory_recorder import TrajectoryRecorder

from .test_driver_renderer import _build, _ego, _light, _world
from .test_traffic_signal_action import _FakeTrafficLight, _FakeWorld
from .test_trajectory_recorder import _ActorSnapshot, _lines, _validator, _World

RED = carla.TrafficLightState.Red
GREEN = carla.TrafficLightState.Green


@pytest.fixture(autouse=True)
def _no_arrows() -> Iterator[None]:
    clear_green_arrows()
    yield
    clear_green_arrows()


class _Light(_FakeTrafficLight):
    """A fake light that tells its state, as typesafe_carla's does (an int)."""

    def get_state(self) -> int:
        return int(self._state)  # type: ignore[call-overload]


@pytest.mark.parametrize(
    ("value", "arrows"),
    [
        (None, ()),
        ("none", ()),
        ("right", ("right",)),
        ("straight+left", ("left", "straight")),
        (["straight", "right", "right"], ("right", "straight")),
        ((), ()),
    ],
)
def test_arrows_are_read_as_a_list_or_joined(value: Any, arrows: tuple) -> None:
    assert arrows_setting("s", value) == arrows


@pytest.mark.parametrize("value", ["up", ["left", "back"], "left,right", 3, {"left"}])
def test_what_is_no_arrow_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match="s: green_arrows"):
        arrows_setting("s", value)


def test_the_arrows_go_out_with_the_state_they_were_lit_beside() -> None:
    light = _Light()
    light.set_state(RED)
    set_green_arrows(light, RED, ("right",))
    assert green_arrows(light) == ("right",)
    light.set_state(GREEN)  # CARLA cycled it on
    assert green_arrows(light) == ()
    light.set_state(RED)
    assert green_arrows(light, GREEN) == ()  # as read elsewhere
    assert green_arrows(light, RED) == ("right",)
    set_green_arrows(light, RED, ())
    assert green_arrows(light) == ()


def test_the_action_lights_its_arrows_and_a_later_one_puts_them_out() -> None:
    light = _Light()
    world = _FakeWorld([light])  # type: ignore[list-item]
    TrafficSignalAction(
        state="Red",
        lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
        green_arrows=["right"],
    ).execute(world)  # type: ignore[arg-type]
    assert green_arrows(light) == ("right",)
    TrafficSignalAction(
        state="Red", lanelet2_traffic_light_ids=TrafficLightTarget.ALL
    ).execute(world)  # type: ignore[arg-type]
    assert green_arrows(light) == ()


def test_the_action_refuses_arrows_that_are_none_before_it_fires() -> None:
    with pytest.raises(ValueError, match="red_arrow: green_arrows"):
        TrafficSignalAction(state="Red", label="red_arrow", green_arrows=["up"])


def test_the_log_names_the_arrows_it_lit(caplog: pytest.LogCaptureFixture) -> None:
    world = _FakeWorld([_Light()])  # type: ignore[list-item]
    with caplog.at_level("INFO"):
        TrafficSignalAction(
            state="Red",
            lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
            green_arrows="left+straight",
        ).execute(world)  # type: ignore[arg-type]
    assert "to Red with green arrows left, straight" in caplog.text


def test_the_driver_is_told_the_arrows_of_the_light_that_governs_it() -> None:
    light = _light("Red", stop_x=30.0)
    set_green_arrows(light, RED, ("left", "straight"))
    message = _build(_world(actors=[light], junction_at=35.0), _ego())
    assert message.ego_traffic_light == carla_driver_pb2.TRAFFIC_LIGHT_STATE_RED
    assert list(message.ego_traffic_light_green_arrows) == [
        carla_driver_pb2.TRAFFIC_LIGHT_ARROW_LEFT,
        carla_driver_pb2.TRAFFIC_LIGHT_ARROW_STRAIGHT,
    ]


def test_no_arrow_is_told_of_a_light_without_any() -> None:
    light = _light("Red", stop_x=30.0)
    message = _build(_world(actors=[light], junction_at=35.0), _ego())
    assert list(message.ego_traffic_light_green_arrows) == []


def test_the_log_writes_the_arrows_as_they_change(tmp_path: Path) -> None:
    world = _World()
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)  # red, no arrow
    set_green_arrows(world.light, world.light.state, ("right",))
    world.frame += 1
    recorder.record(world, 0.05)
    world.frame += 1
    recorder.record(world, 0.1)  # unchanged
    world.light.state = int(GREEN)  # the arrow goes out with the red
    world.frame += 1
    recorder.record(world, 0.15)
    recorder.close()
    ticks = [r for r in _lines(recorder.path) if r["type"] == "tick"]
    assert [t.get("light_arrows") for t in ticks] == [
        None,
        {"9": ["right"]},
        None,
        {"9": []},
    ]
    validator = _validator()
    for record in _lines(recorder.path):
        validator.validate(record)


def test_a_reset_puts_every_arrow_out() -> None:
    light = _Light()
    light.set_state(RED)
    set_green_arrows(light, RED, ("left",))
    clear_green_arrows()
    assert green_arrows(light) == ()
    assert traffic_light_arrows._LIT == {}
