"""What ``launcher.*`` (slurm.settings) refuses, and the values it reads as
before (#2133).

A falsy value is not an unset one: JSON's 0 is a count of 0, ``type: false``
is no launcher, ``env: []`` no mapping; a null or blank list item no
``sbatch`` argument; and the port range check counts the ports a slot uses.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from autoware_carla_scenario.slurm.port_slots import SlotPorts, slot_order
from autoware_carla_scenario.slurm.settings import SlurmSettings, launcher_type

# ── launcher.type ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "shown"),
    [(False, "False"), (0, "0"), ("", "''"), (True, "True"), ("pbs", "'pbs'")],
)
def test_a_falsy_launcher_type_is_no_launcher(value: Any, shown: str) -> None:
    with pytest.raises(ValueError) as caught:
        launcher_type({"launcher": {"type": value}})
    assert str(caught.value) == (
        f"Unknown launcher.type: {shown}. Expected one of: 'local', 'slurm', "
        "'flyte'."
    )


def test_a_missing_or_null_launcher_type_is_local() -> None:
    assert launcher_type(None) == "local"
    assert launcher_type({}) == "local"
    assert launcher_type({"launcher": None}) == "local"
    assert launcher_type({"launcher": {}}) == "local"
    assert launcher_type({"launcher": {"type": None}}) == "local"
    assert launcher_type({"launcher": {"type": "local"}}) == "local"
    assert launcher_type({"launcher": {"type": "slurm"}}) == "slurm"
    assert launcher_type({"launcher": {"type": "flyte"}}) == "flyte"


# ── launcher.env ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "shown"),
    [([], "[]"), (0, "0"), ("", "''"), (False, "False"), (["A=1"], "['A=1']")],
)
def test_launcher_env_must_be_a_mapping(value: Any, shown: str) -> None:
    with pytest.raises(ValueError) as caught:
        SlurmSettings.from_mapping({"env": value})
    assert str(caught.value) == f"launcher.env must be a mapping, got {shown}"


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (None, "None"),
        (True, "True"),
        (False, "False"),
        (["x"], "['x']"),
        ({"a": 1}, "{'a': 1}"),
    ],
)
def test_a_launcher_env_value_must_be_text(value: Any, shown: str) -> None:
    with pytest.raises(ValueError) as caught:
        SlurmSettings.from_mapping({"env": {"A": "1", "B": value}})
    assert str(caught.value) == f"launcher.env.B must be text, got {shown}"


def test_launcher_env_reads_as_before() -> None:
    assert SlurmSettings.from_mapping({"env": None}).env == {}
    assert SlurmSettings.from_mapping({"env": {}}).env == {}
    assert SlurmSettings.from_mapping({}).env == {}
    env = SlurmSettings.from_mapping(
        {"env": {"A": "x y", "B": 5, "C": 1.5, "D": "", "E": "$HOME"}}
    ).env
    assert env == {"A": "x y", "B": "5", "C": "1.5", "D": "", "E": "$HOME"}


# ── The list settings ──────────────────────────────────────────────────────


@pytest.mark.parametrize("key", ["extra_sbatch_args", "env_passthrough", "setup"])
@pytest.mark.parametrize(
    ("value", "item"),
    [
        (["--nice=10", None], None),
        (["--nice=10", ""], ""),
        (["  "], "  "),
        ("", ""),
    ],
)
def test_a_null_or_blank_list_item_is_refused(key: str, value: Any, item: Any) -> None:
    # It became "", an empty sbatch argument (or line).
    with pytest.raises(ValueError) as caught:
        SlurmSettings.from_mapping({key: value})
    assert str(caught.value) == (
        f"launcher.{key} must be a list of non-blank text, got the item {item!r}"
    )


def test_a_list_item_of_another_type_is_still_refused_as_before() -> None:
    with pytest.raises(ValueError) as caught:
        SlurmSettings.from_mapping({"extra_sbatch_args": [True]})
    assert str(caught.value) == "launcher.extra_sbatch_args must be text, got True"


def test_list_settings_read_as_before() -> None:
    settings = SlurmSettings.from_mapping(
        {
            "extra_sbatch_args": ["--nice=10", 5, " --x "],
            "env_passthrough": "CARLA_*",
            "setup": [],
        }
    )
    assert settings.extra_sbatch_args == ("--nice=10", "5", " --x ")
    assert settings.env_passthrough == ("CARLA_*",)
    assert settings.setup == ()
    assert SlurmSettings.from_mapping({"setup": None}).setup == ()
    assert SlurmSettings.from_mapping({"env_passthrough": []}).env_passthrough == ()


# ── The port range ─────────────────────────────────────────────────────────


def _highest_port(base: int, slots: int) -> int:
    """The highest port any slot of the range uses, slot by slot."""
    return max(
        port
        for index, first in slot_order(base, slots, 0)
        for port in SlotPorts(index, first).ports()
    )


@pytest.mark.parametrize(
    ("base", "slots"), [(65530, 1), (20000, 4554), (65520, 2), (1030, 6451)]
)
def test_a_range_whose_last_port_is_65535_is_taken(base: int, slots: int) -> None:
    assert _highest_port(base, slots) == 65535
    settings = SlurmSettings.from_mapping({"port_base": base, "port_slots": slots})
    assert (settings.port_base, settings.port_slots) == (base, slots)


@pytest.mark.parametrize(
    ("base", "slots"), [(65531, 1), (20000, 4555), (65521, 2), (1030, 6452)]
)
def test_a_range_past_65535_is_refused(base: int, slots: int) -> None:
    highest = _highest_port(base, slots)
    assert highest > 65535
    with pytest.raises(ValueError) as caught:
        SlurmSettings.from_mapping({"port_base": base, "port_slots": slots})
    assert str(caught.value) == (
        "launcher.port_base/port_slots must keep every task's ports within "
        f"1024-65535 (got base {base}, {slots} slots: ports up to {highest})"
    )


def test_the_default_port_range_is_taken() -> None:
    assert _highest_port(20000, 1000) <= 65535
    assert SlurmSettings.from_mapping({"port_base": 20000, "port_slots": 1000}) == (
        SlurmSettings()
    )


def test_the_message_names_the_keys() -> None:
    with pytest.raises(ValueError, match=re.escape("launcher.port_base/port_slots")):
        SlurmSettings.from_mapping({"port_slots": 100000})


@pytest.mark.parametrize(
    "args",
    [
        ["--clusters", "other"],
        ["--clusters=other"],
        ["--cluster=other"],
        ["--cluster", "other"],
        ["--nice=10", "-M", "other"],
        ["-Mother"],
        ["-vMother"],
        ["-v", "-vM", "other"],
        "--clusters=a,b",
    ],
)
def test_extra_sbatch_args_may_not_name_another_cluster(args: Any) -> None:
    """#2247: squeue, scancel and the collect job's dependency ask the
    default cluster, so a batch on another one would be followed, checked
    for and cancelled wrongly."""
    with pytest.raises(ValueError) as caught:
        SlurmSettings.from_mapping({"extra_sbatch_args": args})
    message = str(caught.value)
    assert message.startswith("launcher.extra_sbatch_args: ")
    assert "does not support" in message
    first = next(
        a
        for a in ([args] if isinstance(args, str) else args)
        if "M" in a or "cluster" in a
    )
    assert repr(first) in message


def test_extra_sbatch_args_that_only_look_like_a_cluster_are_kept() -> None:
    settings = SlurmSettings.from_mapping(
        {
            "extra_sbatch_args": [
                "--cluster-constraint=x",
                "-m",
                "block",
                "--mem=1M",
                # #2601: a group's M after a letter taking a value is that value.
                "-pMain",
                "-vJM",
            ]
        }
    )
    assert settings.extra_sbatch_args == (
        "--cluster-constraint=x",
        "-m",
        "block",
        "--mem=1M",
        "-pMain",
        "-vJM",
    )


@pytest.mark.parametrize(
    "time", ["12h", "tomorrow", "01:00:00x", "1:2:3:4", "1-2-3", "1::2", "-2", "\u0661"]
)
def test_launcher_time_must_be_an_sbatch_time(time: str) -> None:
    """#2601: refused before the manifest and the job script are written,
    not by sbatch after."""
    with pytest.raises(ValueError, match=re.escape("launcher.time is sbatch's --time")):
        SlurmSettings.from_mapping({"time": time})


@pytest.mark.parametrize(
    "time",
    # sbatch's own reading (time_str2secs) takes fields of any width (#2601).
    ["90", "1:30", "1:2", "168:00:00", "2-00", "1-2:3", "1-100", "unlimited", "-1", ""],
)
def test_launcher_time_takes_every_sbatch_time(time: str) -> None:
    assert SlurmSettings.from_mapping({"time": time}).time == (time or None)


def test_a_setup_line_ending_in_a_backslash_is_refused() -> None:
    """#2601: a trailing backslash would join the next line of the script."""
    for line in ("a \\", "a \\\\\\"):
        with pytest.raises(ValueError, match="ends in a backslash"):
            SlurmSettings.from_mapping({"setup": [line]})
    assert SlurmSettings.from_mapping({"setup": ["a \\\\"]}).setup == ("a \\\\",)
