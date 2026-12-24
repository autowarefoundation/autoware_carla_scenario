"""Issue #4020: a DBC signal with a value table (``VAL_``) reaches the bridge as
its number, through hilspy's real ``dbc:`` decode over an in-process
``mem://`` bus: an input's command field on it is not dropped, and a ``wait``
on its number matches.  A device that asks for labels (``decode_choices:
true``) gets them, and a label that is not a number is logged, once."""

from __future__ import annotations

import itertools
import logging
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional

import pytest

from autoware_carla_scenario.hils import parse_config
from autoware_carla_scenario.hils.config import (
    InputSource,
    InputSpec,
    channel_options,
)

hilspy = pytest.importorskip("hilspy")

_bus = itertools.count()

_DBC = """VERSION ""


NS_ :

BS_:

BU_: SIM ECU


BO_ 256 Wake: 1 SIM
 SG_ On : 0|1@1+ (1,0) [0|1] "" ECU

BO_ 512 ControlCmd: 2 ECU
 SG_ AccelPedal : 0|8@1+ (1,0) [0|255] "%" SIM
 SG_ ParkingBrake : 8|1@1+ (1,0) [0|1] "" SIM

BO_ 768 EcuStatus: 1 ECU
 SG_ Ready : 0|1@1+ (1,0) [0|1] "" SIM

VAL_ 512 ParkingBrake 0 "Released" 1 "Applied" ;
VAL_ 768 Ready 0 "NotReady" 1 "Ready" ;
"""


@pytest.fixture
def dbc(tmp_path: Path) -> Path:
    path = tmp_path / "vehicle.dbc"
    path.write_text(_DBC)
    return path


def _config(url: str, dbc: Path, ready: Any, **options: Any) -> Dict[str, Any]:
    device: Dict[str, Any] = {
        "url": url,
        "codec": f"dbc:{dbc}",
        "inputs": [
            {
                "name": "ControlCmd",
                "command": {
                    "throttle": {"field": "AccelPedal", "scale": 0.01},
                    "hand_brake": "ParkingBrake",
                },
            }
        ],
    }
    if options:
        device["options"] = options
    return {
        "clock": "wall",
        "devices": {"can": device},
        "lifecycle": {
            "scenario_start": [
                {
                    "wait": "can",
                    "name": "EcuStatus",
                    "fields": {"Ready": ready},
                    "timeout": 0.5,
                }
            ]
        },
    }


def _until(condition: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


@pytest.fixture
def bridge_for(dbc: Path) -> Iterator[Callable[..., Any]]:
    """A bridge on the configuration :func:`_config` describes, its devices
    open, and an ECU on the same bus; closed after the test."""
    opened: list[Any] = []

    def make(ready: Any = 1, **options: Any) -> Any:
        from autoware_carla_scenario.hils.bridge import HilsBridge

        url = f"mem://hils-value-tables-{next(_bus)}"
        bridge = HilsBridge(
            parse_config(_config(url, dbc, ready, **options)),
            carla_module=types.SimpleNamespace(),
        )
        ecu = hilspy.open(url, f"dbc:{dbc}")
        opened.extend([bridge, ecu])
        bridge.open_devices()
        return bridge, ecu

    yield make
    for item in reversed(opened):
        item.close()


def _wait(bridge: Any) -> None:
    [step] = bridge.config.steps("scenario_start")
    bridge._run_step(step, time.monotonic() - 1.0)


def test_a_value_table_signal_drives_the_ego_as_its_number(
    bridge_for: Callable[..., Any],
) -> None:
    bridge, ecu = bridge_for()
    ecu.send("ControlCmd", {"AccelPedal": 30, "ParkingBrake": "Applied"})
    assert _until(lambda: "hand_brake" in bridge.command)
    assert bridge.command == {
        "throttle": pytest.approx(0.3),
        "hand_brake": 1.0,
    }


def test_a_wait_on_a_value_table_signal_s_number_matches(
    bridge_for: Callable[..., Any],
) -> None:
    bridge, ecu = bridge_for(ready=1)
    ecu.send("EcuStatus", {"Ready": "Ready"})
    _wait(bridge)  # raises HilsStepError on a timeout


def test_a_device_asking_for_labels_gets_them(
    bridge_for: Callable[..., Any],
) -> None:
    """``decode_choices: true`` set in the device's options is kept: a ``wait``
    on the label matches."""
    bridge, ecu = bridge_for(ready="Ready", decode_choices=True)
    ecu.send("EcuStatus", {"Ready": 1})
    _wait(bridge)


def test_a_wait_on_a_label_says_a_number_came(
    bridge_for: Callable[..., Any],
) -> None:
    from autoware_carla_scenario.hils.bridge import HilsStepError

    bridge, ecu = bridge_for(ready="Ready")
    ecu.send("EcuStatus", {"Ready": 1})
    with pytest.raises(HilsStepError) as raised:
        _wait(bridge)
    message = str(raised.value)
    assert "the last one had {'Ready': 1}" in message
    assert "decode_choices" in message


@pytest.mark.parametrize(
    "codec, options, expected",
    [
        ("dbc:v.dbc", {}, {"decode_choices": False}),
        ("DBC:v.dbc", {"ecu": "VCU"}, {"ecu": "VCU", "decode_choices": False}),
        ("fibex:v.xml", {}, {"decode_choices": False}),
        ("someip:v.xml", {}, {"decode_choices": False}),
        ("dbc:v.dbc", {"decode_choices": True}, {"decode_choices": True}),
        ("nmea", {"talker": "GN"}, {"talker": "GN"}),
        ("raw", {}, {}),
        ("lidar:vlp16", {"rpm": 600}, {"rpm": 600}),
    ],
)
def test_channel_options_read_value_tables_as_numbers(
    codec: str, options: Dict[str, Any], expected: Dict[str, Any]
) -> None:
    assert channel_options(codec, options) == expected


def _spec() -> InputSpec:
    return InputSpec(
        name="ControlCmd",
        command={
            "throttle": InputSource(field="AccelPedal", scale=0.01),
            "hand_brake": InputSource(field="ParkingBrake"),
        },
    )


def test_a_field_that_is_not_a_number_is_logged_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    spec = _spec()
    with caplog.at_level(logging.WARNING, logger="autoware_carla_scenario.hils"):
        for _ in range(3):
            values = spec.values({"AccelPedal": 30, "ParkingBrake": "Applied"})
            assert values == {"throttle": pytest.approx(0.3)}
    warnings = [
        r.getMessage() for r in caplog.records if "not a number" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "ParkingBrake is 'Applied'" in warnings[0]
    assert "hand_brake" in warnings[0]


@pytest.mark.parametrize(
    "fields", [{"AccelPedal": 30}, {"AccelPedal": 30, "ParkingBrake": None}]
)
def test_a_missing_field_is_not_logged(
    caplog: pytest.LogCaptureFixture, fields: Dict[str, Optional[Any]]
) -> None:
    with caplog.at_level(logging.WARNING, logger="autoware_carla_scenario.hils"):
        assert _spec().values(fields) == {"throttle": pytest.approx(0.3)}
    assert not caplog.records
