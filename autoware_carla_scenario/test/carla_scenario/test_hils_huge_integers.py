"""An integer of more digits than Python turns to or from text
(``sys.get_int_max_str_digits()``, 4300 by default) in a HILS configuration
is a :class:`HilsConfigError` naming where it is, not a bare ``ValueError``
(#1625)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.hils.config import (
    HilsConfigError,
    load_config,
    parse_config,
)

#: Too long for ``repr()`` and ``str()``.
HUGE = 10**5000


def _device(**extra: Any) -> dict[str, Any]:
    return {"devices": {"can": {"url": "mem://x", **extra}}}


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (
            HUGE,
            r"configuration: expected a mapping, got an integer of about 10\*\*5000",
        ),
        ({"devices": HUGE}, r"devices: expected a mapping, got an integer of about"),
        ({HUGE: 1}, r"configuration: unknown key\(s\) an integer of about 10\*\*5000"),
        ({HUGE: 1, "zzz": 2}, r"unknown key\(s\) an integer of about .*, zzz"),
        ({"clock": HUGE}, r"clock: expected text, got an integer of about"),
        ({"runner": {"listen": HUGE}}, r"runner\.listen: expected host:port text"),
        (
            {**_device(), "carla": {"port": HUGE}},
            r"carla\.port: must be within 1-65535, got an integer of about",
        ),
        ({"devices": {HUGE: {}}}, r"devices: key an integer of about .*expected text"),
        (
            _device(messages=[{"name": "M", "fields": {"F": [HUGE]}}]),
            r"fields\.F: expected a constant.*a list holding an integer too long",
        ),
        (
            _device(options={HUGE: 1}),
            r"devices\.can\.options: key: expected an integer of fewer digits",
        ),
        (
            _device(
                codec="lidar:vlp16",
                sensor={"blueprint": "sensor.lidar.ray_cast", "attributes": {HUGE: 1}},
            ),
            r"sensor\.attributes: key: expected an integer of fewer digits",
        ),
        (
            {
                **_device(),
                "lifecycle": {"startup": [{"send": "can", "data": [HUGE]}]},
            },
            r"startup\[0\]\.data: a list holds byte values .*too long",
        ),
        (
            {**_device(), "lifecycle": {"startup": [{HUGE: 1}]}},
            r"startup\[0\]: a step is one of .*an integer of about",
        ),
    ],
    ids=[
        "document",
        "devices",
        "root-key",
        "root-keys",
        "clock",
        "listen",
        "port",
        "device-key",
        "field",
        "option-key",
        "attribute-key",
        "data",
        "step-key",
    ],
)
def test_parse_config_names_a_huge_integer(document: Any, message: str) -> None:
    with pytest.raises(HilsConfigError, match=message):
        parse_config(document)


@pytest.mark.parametrize(
    ("document", "where"),
    [
        (_device(messages=[{"name": HUGE}]), r"devices\.can\.messages\[0\]\.name"),
        (
            _device(inputs=[{"name": HUGE, "command": {"throttle": "T"}}]),
            r"devices\.can\.inputs\[0\]\.name",
        ),
        (
            {**_device(), "lifecycle": {"startup": [{"send": "can", "name": HUGE}]}},
            r"lifecycle\.startup\[0\]\.name",
        ),
    ],
    ids=["message", "input", "step"],
)
def test_a_number_name_too_long_for_text_is_refused(document: Any, where: str) -> None:
    # _text(number=True) takes an integer as its decimal text.
    with pytest.raises(
        HilsConfigError,
        match=where + r": expected an integer of fewer digits, got an integer of about",
    ):
        parse_config(document)


def test_a_huge_command_key_is_named() -> None:
    document = _device(inputs=[{"name": "M", "command": {HUGE: "T"}}])
    with pytest.raises(
        HilsConfigError, match=r"command: an integer of about .* is not a field"
    ):
        parse_config(document)


@pytest.mark.parametrize(
    "text",
    [
        "devices: " + "9" * 5000,
        "devices: {can: {url: 'mem://x', messages: [{name: " + "1" * 5000 + "}]}}",
        # A plain key is at most 1024 characters; an explicit one is not.
        "devices:\n  ? " + "7" * 5000 + "\n  : {}",
    ],
    ids=["value", "name", "key"],
)
def test_load_config_names_the_file_for_a_huge_integer(
    tmp_path: Path, text: str
) -> None:
    # PyYAML's int constructor raises a bare ValueError for it.
    path = tmp_path / "hils.yaml"
    path.write_text(text + "\n")
    # "the limit (4300 digits)" from 3.11 on, "the limit (4300)" on 3.10.
    with pytest.raises(HilsConfigError, match=r"hils\.yaml: .*limit \(4300"):
        load_config(path)


def test_load_config_still_reports_a_yaml11_scalar(tmp_path: Path) -> None:
    # The new ValueError handler must not swallow HilsConfigError (a
    # ValueError) into a message of its own.
    path = tmp_path / "hils.yaml"
    path.write_text("clock: 0102\n")
    with pytest.raises(HilsConfigError, match=r"hils\.yaml:1:8: clock: unquoted"):
        load_config(path)


def test_an_ordinary_value_is_still_shown_by_repr() -> None:
    with pytest.raises(HilsConfigError, match=r"carla\.port: .*got 70000$"):
        parse_config({**_device(), "carla": {"port": 70000}})
    with pytest.raises(HilsConfigError, match=r"clock: expected text, got the int 5;"):
        parse_config({**_device(), "clock": 5})


@pytest.mark.parametrize(
    "value",
    [HUGE, -HUGE, 10**6000, 10**4300 + 1, -(10**4300 + 1), 2**20000, 2**20000 - 1],
    # The default ids are repr(), which refuses these.
    ids=[
        "1e5000",
        "-1e5000",
        "1e6000",
        "1e4300+1",
        "-1e4300-1",
        "2^20000",
        "2^20000-1",
    ],
)
def test_a_huge_integer_is_shown_as_bit_length_says(value: int) -> None:
    # hils.config's _huge is the checked value_text.huge_integer (#1704); its
    # text is the one bit_length() gives, as it was.
    from autoware_carla_scenario.hils import config
    from autoware_carla_scenario.value_text import huge_integer, shown

    sign = "-" if value < 0 else ""
    expected = f"an integer of about {sign}10**{int(abs(value).bit_length() * 0.30103)}"
    assert config._huge is huge_integer
    assert huge_integer(value) == expected
    assert shown(value) == expected
    assert config._shown(value) == expected


def test_the_signal_check_is_the_sensor_specs() -> None:
    from autoware_carla_scenario.hils import config, sensor_spec

    assert config._signal is sensor_spec.checked_signal
    assert config._signal("speed", "x") == "speed"
    with pytest.raises(
        HilsConfigError, match=r"^x: unknown signal 'nope'; signals: time, frame, "
    ):
        config._signal("nope", "x")


def test_an_rpm_too_large_for_a_float_is_refused() -> None:
    # float() raised an OverflowError out of the codec's rpm check (#2970).
    document = _device(
        codec="lidar:vlp16",
        sensor={"blueprint": "sensor.lidar.ray_cast", "attributes": {}},
        options={"rpm": 10**400},
    )
    with pytest.raises(HilsConfigError, match=r"devices\.can\.options\.rpm"):
        parse_config(document, Path("."))


def test_an_rpm_too_long_to_show_is_refused(tmp_path: Path) -> None:
    # Hexadecimal, PyYAML reads an integer of any length; repr() of it in
    # the message raised a bare ValueError (#2970).
    path = tmp_path / "rpm.yaml"
    path.write_text(
        "devices:\n"
        "  can:\n"
        "    url: mem://x\n"
        "    codec: lidar:vlp16\n"
        "    sensor: {blueprint: sensor.lidar.ray_cast, attributes: {}}\n"
        "    options: {rpm: 0x" + "f" * 5000 + "}\n",
        encoding="utf-8",
    )
    with pytest.raises(HilsConfigError, match="rpm.*an integer of about"):
        load_config(path)


def test_a_configuration_nested_too_deep_is_refused(tmp_path: Path) -> None:
    # PyYAML's composer recursed past the limit: a RecursionError (#2970).
    path = tmp_path / "deep.yaml"
    path.write_text("a: " + "[" * 3000 + "]" * 3000 + "\n", encoding="utf-8")
    with pytest.raises(HilsConfigError, match="nested too deep"):
        load_config(path)


def test_a_value_nested_too_deep_to_show_is_refused() -> None:
    # repr() of it in the message raised a RecursionError (#2970): YAML
    # aliases nest a list so without nesting the document, which loads.
    # 2000 deep: a repr() short enough to show (#2973), but deeper than
    # repr() recurses on Python 3.10 and 3.11 (their limit is the recursion
    # limit, 1000); later ones show it.
    clock: list = [1]
    for _ in range(2000):
        clock = [clock]
    with pytest.raises(
        HilsConfigError,
        match=r"got (a list nested too deep to show|the list \[\[\[)",
    ):
        parse_config({"clock": clock}, Path("."))


def test_a_value_too_deep_and_too_long_to_show_is_refused() -> None:
    # 20000 deep, its repr() would be 40000 characters: too large to show
    # before it is too deep (#2973).
    clock: list = [1]
    for _ in range(20000):
        clock = [clock]
    with pytest.raises(HilsConfigError, match="a list too large to show"):
        parse_config({"clock": clock}, Path("."))


def _aliased(depth: int, width: int) -> list[Any]:
    """The value YAML aliases build without nesting the document: a list of
    *depth* lists, each holding the one before *width* times
    (``[&a0 [1], &a1 [*a0], ...]`` for 1, ``&b1 [*b0, *b0]`` for 2)."""
    items: list[Any] = []
    item: list[Any] = [1]
    for _ in range(depth):
        items.append(item)
        item = [item] * width
    return items


@pytest.mark.parametrize(("depth", "width"), [(3000, 1), (60, 2)])
def test_a_value_aliases_make_too_long_to_show_is_refused_shortly(
    depth: int, width: int
) -> None:
    """repr() of a list YAML aliases build grows as the square of its depth
    or exponentially: the message showed it all, a minute or more of work and
    megabytes of message, or never finished (#2973).  It is described."""
    clock = _aliased(depth, width)
    with pytest.raises(HilsConfigError, match="a list too large to show") as caught:
        parse_config({"clock": clock}, Path("."))
    assert len(str(caught.value)) < 1000


def test_a_value_aliases_make_is_refused_shortly_when_loaded(tmp_path: Path) -> None:
    """The same through ``load_config()`` of the YAML (#2973)."""
    items = ["&a0 [1]"] + [f"&a{i} [*a{i - 1}]" for i in range(1, 3000)]
    path = tmp_path / "aliases.yaml"
    path.write_text("clock: [" + ", ".join(items) + "]\n", encoding="utf-8")
    with pytest.raises(HilsConfigError, match="a list too large to show"):
        load_config(path)


def test_a_value_short_enough_is_shown_as_before() -> None:
    """A value whose repr() fits is shown as repr() writes it."""
    clock = [[1, "a"], {"b": 2.5}]
    with pytest.raises(
        HilsConfigError, match=r"the list \[\[1, 'a'\], \{'b': 2\.5\}\]"
    ):
        parse_config({"clock": clock}, Path("."))


@pytest.mark.parametrize(
    "expected",
    [10**400, -(10**400), HUGE, float("nan"), float("inf")],
    ids=["huge", "-huge", "unshowable", "nan", "inf"],
)
def test_a_wait_refuses_a_number_no_float_holds(expected: Any) -> None:
    # The bridge compares it as a float: float() raised an OverflowError in
    # its receiver, and a NaN matched any number (#4601).
    document = {
        **_device(codec="nmea"),
        "lifecycle": {
            "startup": [{"wait": "can", "name": "GGA", "fields": {"F": expected}}]
        },
    }
    with pytest.raises(
        HilsConfigError,
        match=r"startup\[0\]\.fields\.F: expected a finite number, got ",
    ):
        parse_config(document)


@pytest.mark.parametrize("expected", [2**64, 1.5, True, "Ready"])
def test_a_wait_takes_a_constant_a_float_holds(expected: Any) -> None:
    document = {
        **_device(codec="nmea"),
        "lifecycle": {
            "startup": [{"wait": "can", "name": "GGA", "fields": {"F": expected}}]
        },
    }
    (step,) = parse_config(document).steps("startup")
    assert step.match == {"F": expected}
