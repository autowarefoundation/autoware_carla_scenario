"""Tests for :mod:`autoware_carla_scenario.autoware_stack.topic_rates`.

No ROS 2 and no ros2_pulse: a probe log is a jsonl file written by hand, and a
stack is a Python process that writes one where the probe would.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from autoware_carla_scenario.autoware_stack import (
    AutowareStackError,
    CommandAutowareLauncher,
    TopicRates,
)
from autoware_carla_scenario.autoware_stack.topic_rates import (
    preload,
    probe_environment,
    summarize,
    summary_path,
    topic_rates_dir,
    write_summary,
)


def _wait_for(predicate, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.02)


def _window(
    topics: list[dict[str, Any]],
    *,
    nodes: tuple[str, ...] = ("/sensing",),
    endpoints: list[dict[str, Any]] | None = None,
    warns: list[dict[str, Any]] | None = None,
    partial: bool = False,
    at_s: int = 1,
) -> str:
    window: dict[str, Any] = {
        "ts_ns": str(at_s * 1_000_000_000),
        "window_s": 5.0,
        "topics": topics,
        "nodes": list(nodes),
        "endpoints": endpoints or [],
        "warns": warns or [],
    }
    if partial:
        window["partial"] = True
    return json.dumps(window)


def _rates(topic: str, *, pub: float = 0.0, recv: float = 0.0) -> dict[str, Any]:
    return {
        "topic": topic,
        "pub_inter_hz": pub,
        "pub_intra_hz": 0.0,
        "recv_inter_hz": recv,
        "recv_intra_hz": 0.0,
        "recv_endpoint_seen": recv > 0.0,
    }


def _endpoint(topic: str, side: str, hz: float, node: str) -> dict[str, Any]:
    return {
        "topic": topic,
        "side": side,
        "id": 1,
        "node": node,
        "inter_hz": hz,
        "intra_hz": 0.0,
    }


def _publisher_log(directory: Path) -> None:
    """A sensing process whose lidar stops publishing in its last window."""

    def window(hz: float, **kwargs: Any) -> str:
        return _window(
            [_rates("/lidar", pub=hz)],
            endpoints=[_endpoint("/lidar", "pub", hz, "/sensing")],
            **kwargs,
        )

    lines = [
        window(3.0, partial=True),
        window(10.0),
        window(8.0),
        window(0.0),
        window(0.0, partial=True),
    ]
    (directory / "topic_freq.100.log").write_text("\n".join(lines) + "\n")


def _subscriber_log(directory: Path) -> None:
    """A perception process that keeps receiving, and a broken line."""
    warn = [{"kind": "topic_rate", "topic": "/lidar", "hz": 0.0, "min_hz": 5}]
    lines = [
        _window(
            [_rates("/lidar", recv=10.0)],
            nodes=("/perception",),
            endpoints=[_endpoint("/lidar", "recv", 10.0, "/perception")],
        ),
        "{not json",
        _window(
            [_rates("/lidar", recv=6.0)],
            nodes=("/perception",),
            endpoints=[_endpoint("/lidar", "recv", 6.0, "/perception")],
            warns=warn,
        ),
    ]
    (directory / "topic_freq.200.log").write_text("\n".join(lines) + "\n")


def test_a_summary_reports_each_process_and_side_and_what_went_quiet(
    tmp_path: Path,
) -> None:
    _publisher_log(tmp_path)
    _subscriber_log(tmp_path)

    summary = summarize(tmp_path)

    assert summary["processes"] == [
        {
            "log": "topic_freq.100.log",
            "nodes": ["/sensing"],
            "windows": 3,
            "exited": False,
        },
        {
            "log": "topic_freq.200.log",
            "nodes": ["/perception"],
            "windows": 2,
            "exited": False,
        },
    ]
    # Only the side each process has an endpoint on: the publisher's 0 Hz
    # receives and the subscriber's 0 Hz publishes are not reported.
    assert summary["topics"] == {
        "/lidar": {
            "pub": [
                {
                    "log": "topic_freq.100.log",
                    "nodes": ["/sensing"],
                    "windows": 3,
                    "min_hz": 0.0,
                    "mean_hz": 6.0,
                    "max_hz": 10.0,
                    "last_hz": 0.0,
                }
            ],
            "recv": [
                {
                    "log": "topic_freq.200.log",
                    "nodes": ["/perception"],
                    "windows": 2,
                    "min_hz": 6.0,
                    "mean_hz": 8.0,
                    "max_hz": 10.0,
                    "last_hz": 6.0,
                }
            ],
        }
    }
    # The partial windows are not judged: the exit sliver's 0 Hz is not the
    # topic going quiet, the last complete window's is.
    assert [(q["topic"], q["side"], q["log"]) for q in summary["quiet"]] == [
        ("/lidar", "pub", "topic_freq.100.log")
    ]
    assert summary["warns"] == [{"kind": "topic_rate", "topic": "/lidar", "windows": 1}]
    assert summary["exited"] == []
    # Two partial windows and the broken line.
    assert summary["skipped_lines"] == 3


def test_a_publisher_that_stops_in_a_process_that_also_subscribes_is_quiet(
    tmp_path: Path,
) -> None:
    """``topics[]`` leaves ``pub_*`` out of a window the process received the
    topic in but did not publish it: the rates come from ``endpoints[]``,
    which lists the silent publisher at 0."""
    lines = [
        _window(
            [_rates("/odom", pub=10.0, recv=10.0)],
            endpoints=[
                _endpoint("/odom", "pub", 10.0, "/loc"),
                _endpoint("/odom", "recv", 10.0, "/loc"),
            ],
        ),
        _window(
            [{"topic": "/odom", "recv_inter_hz": 10.0, "recv_endpoint_seen": True}],
            endpoints=[
                _endpoint("/odom", "pub", 0.0, "/loc"),
                _endpoint("/odom", "recv", 10.0, "/loc"),
            ],
        ),
    ]
    (tmp_path / "topic_freq.1.log").write_text("\n".join(lines) + "\n")
    summary = summarize(tmp_path)
    assert [(q["topic"], q["side"]) for q in summary["quiet"]] == [("/odom", "pub")]
    assert summary["topics"]["/odom"]["recv"][0]["last_hz"] == 10.0


def test_endpoints_of_a_side_are_summed_and_a_destroyed_one_drops_out(
    tmp_path: Path,
) -> None:
    lines = [
        _window(
            [],
            endpoints=[
                _endpoint("/objects", "recv", 4.0, "/planning"),
                _endpoint("/objects", "recv", 6.0, "/planning"),
            ],
        ),
        _window([], endpoints=[]),
    ]
    (tmp_path / "topic_freq.1.log").write_text("\n".join(lines) + "\n")
    (record,) = summarize(tmp_path)["topics"]["/objects"]["recv"]
    assert (record["windows"], record["last_hz"]) == (1, 10.0)


def test_a_log_without_endpoints_is_read_from_its_topics(tmp_path: Path) -> None:
    """A probe older than 0.7 writes no ``endpoints``: a side counts once it
    moved a message."""
    window = json.loads(_window([_rates("/imu", recv=50.0)]))
    del window["endpoints"]
    (tmp_path / "topic_freq.1.log").write_text(json.dumps(window) + "\n")
    topics = summarize(tmp_path)["topics"]
    assert topics["/imu"]["pub"] == []
    assert topics["/imu"]["recv"][0]["last_hz"] == 50.0


def test_a_rate_past_the_largest_float_is_skipped(tmp_path: Path) -> None:
    """#3256: an int rate no float can hold raised a bare OverflowError; it
    is skipped as a NaN is."""
    window = json.loads(_window([_rates("/imu", recv=50.0)]))
    del window["endpoints"]
    window["topics"][0]["recv_intra_hz"] = 10**400
    (tmp_path / "topic_freq.1.log").write_text(json.dumps(window) + "\n")
    topics = summarize(tmp_path)["topics"]
    assert topics["/imu"]["recv"][0]["last_hz"] == 50.0


def test_a_stamp_past_the_largest_float_is_no_end(tmp_path: Path) -> None:
    """#3256: ``ts_ns`` no float can hold raised a bare OverflowError and lost
    the whole summary; it reads as a window that does not say when."""
    window = json.loads(_window([_rates("/imu", recv=50.0)]))
    del window["endpoints"]
    window["ts_ns"] = str(10**400)
    (tmp_path / "topic_freq.1.log").write_text(json.dumps(window) + "\n")
    topics = summarize(tmp_path)["topics"]
    assert topics["/imu"]["recv"][0]["last_hz"] == 50.0


def test_a_process_that_ended_early_is_exited(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """More than twice the longest window plus 5 s behind the newest log, as
    pulse-check leaves such a log out."""
    for pid, last_s, node in (
        (1, 100, "/planning"),
        (2, 84, "/crashed"),
        (3, 86, "/fine"),
    ):
        (tmp_path / f"topic_freq.{pid}.log").write_text(
            _window(
                [],
                nodes=(node,),
                endpoints=[_endpoint("/x", "pub", 1.0, node)],
                at_s=last_s,
            )
            + "\n"
        )
    with caplog.at_level(logging.WARNING):
        summary = write_summary(tmp_path, tmp_path / "s.json", "CutIn")
    assert summary is not None
    assert [p["exited"] for p in summary["processes"]] == [False, True, False]
    assert [(e["nodes"], e["behind_s"]) for e in summary["exited"]] == [
        (["/crashed"], 16.0)
    ]
    assert "A process of the CutIn stack (/crashed) ended 16.0 s before" in caplog.text


def _one_log(
    directory: Path, pid: int, node: str, windows: list[tuple[int, bool]]
) -> None:
    """A log of *node*'s windows, each ``(at_s, partial)``."""
    endpoints = [_endpoint("/x", "pub", 1.0, node)]
    lines = [
        _window([], nodes=(node,), endpoints=endpoints, at_s=at_s, partial=partial)
        for at_s, partial in windows
    ]
    (directory / f"topic_freq.{pid}.log").write_text("\n".join(lines) + "\n")


def test_a_process_with_only_a_partial_window_is_exited_and_named(
    tmp_path: Path,
) -> None:
    """A node that crashed at start wrote only its partial first window: it is
    still named, and exited, though it has no rates."""
    _one_log(tmp_path, 1, "/planning", [(3, True), (8, False), (100, False)])
    _one_log(tmp_path, 2, "/crashed", [(4, True)])
    summary = summarize(tmp_path)
    assert summary["processes"][1] == {
        "log": "topic_freq.2.log",
        "nodes": ["/crashed"],
        "windows": 0,
        "exited": True,
    }
    assert [(e["nodes"], e["behind_s"]) for e in summary["exited"]] == [
        (["/crashed"], 96.0)
    ]
    assert summary["topics"]["/x"]["pub"][0]["nodes"] == ["/planning"]
    assert len(summary["topics"]["/x"]["pub"]) == 1


def test_every_process_says_whether_it_exited_without_complete_windows(
    tmp_path: Path,
) -> None:
    _one_log(tmp_path, 1, "/a", [(3, True), (40, True)])
    _one_log(tmp_path, 2, "/b", [(4, True)])
    _one_log(tmp_path, 3, "/c", [(3, True), (41, True)])
    summary = summarize(tmp_path)
    assert [(p["nodes"], p["exited"]) for p in summary["processes"]] == [
        (["/a"], False),
        (["/b"], True),
        (["/c"], False),
    ]
    assert [e["nodes"] for e in summary["exited"]] == [["/b"]]


def test_a_partial_last_window_sets_the_end_of_a_process(tmp_path: Path) -> None:
    """A process that exits cleanly writes a partial last window: that is when
    it ended, so the one whose last complete window is long before it but
    which ended with the rest is not exited, and the one that did not is."""
    _one_log(tmp_path, 1, "/long", [(5, False), (100, False)])
    # Complete windows end at 10 s, but it ran until 98 s.
    _one_log(tmp_path, 2, "/slow", [(10, False), (98, True)])
    _one_log(tmp_path, 3, "/early", [(10, False), (20, True)])
    summary = summarize(tmp_path)
    assert [p["exited"] for p in summary["processes"]] == [False, False, True]
    assert [(e["nodes"], e["behind_s"]) for e in summary["exited"]] == [
        (["/early"], 80.0)
    ]


def test_a_last_window_without_a_stamp_keeps_the_end_of_the_one_before(
    tmp_path: Path,
) -> None:
    _one_log(tmp_path, 1, "/long", [(5, False), (100, False)])
    _one_log(tmp_path, 2, "/early", [(10, False), (20, True)])
    path = tmp_path / "topic_freq.2.log"
    unstamped = json.loads(_window([], nodes=("/early",), partial=True))
    del unstamped["ts_ns"]
    path.write_text(path.read_text() + json.dumps(unstamped) + "\n")
    summary = summarize(tmp_path)
    assert [(e["nodes"], e["behind_s"]) for e in summary["exited"]] == [
        (["/early"], 80.0)
    ]


def test_without_complete_windows_the_bound_is_the_longest_partial_window(
    tmp_path: Path,
) -> None:
    """Partial windows of 5 s: a process that ended 6 s early is within the
    bound (2 * 5 + 5 s), one 20 s early is not."""
    _one_log(tmp_path, 1, "/a", [(3, True), (40, True)])
    _one_log(tmp_path, 2, "/b", [(3, True), (34, True)])
    _one_log(tmp_path, 3, "/c", [(3, True), (20, True)])
    summary = summarize(tmp_path)
    assert [p["exited"] for p in summary["processes"]] == [False, False, True]


def test_an_exited_process_without_a_complete_window_is_warned_as_such(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _one_log(tmp_path, 1, "/planning", [(3, True), (8, False), (100, False)])
    _one_log(tmp_path, 2, "/once", [(4, True)])
    _one_log(tmp_path, 3, "/crashed", [(3, True), (8, False), (60, False)])
    with caplog.at_level(logging.WARNING):
        write_summary(tmp_path, tmp_path / "s.json", "CutIn")
    assert (
        "A process of the CutIn stack (/once) ended 96.0 s before the rest of "
        "it, before its first complete window: a crash at startup, or a "
        "short-lived command" in caplog.text
    )
    assert (
        "A process of the CutIn stack (/crashed) ended 40.0 s before the rest "
        "of it: it crashed or exited early" in caplog.text
    )


def test_a_topic_never_heard_is_not_quiet(tmp_path: Path) -> None:
    """A subscriber that never received anything is reported at 0 Hz, but it
    did not stop: nothing ever came."""
    recv = [{"topic": "/objects", "side": "recv", "id": 1, "node": "/planning"}]
    (tmp_path / "topic_freq.1.log").write_text(
        _window([_rates("/objects")], nodes=("/planning",), endpoints=recv) + "\n"
    )
    summary = summarize(tmp_path)
    assert summary["topics"]["/objects"]["recv"][0]["max_hz"] == 0.0
    assert summary["topics"]["/objects"]["pub"] == []
    assert summary["quiet"] == []


def test_no_logs_summarize_to_nothing(tmp_path: Path) -> None:
    empty = {
        "processes": [],
        "topics": {},
        "quiet": [],
        "exited": [],
        "warns": [],
        "skipped_lines": 0,
    }
    assert summarize(tmp_path) == empty
    assert summarize(tmp_path / "missing") == empty


def test_write_summary_writes_the_json_and_logs_what_went_quiet(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    directory = tmp_path / "autoware-CutIn.topic_rates"
    directory.mkdir()
    _publisher_log(directory)
    target = tmp_path / "autoware-CutIn.topic_rates.json"

    with caplog.at_level(logging.INFO):
        record = write_summary(directory, target, "CutIn")

    assert record is not None
    assert json.loads(target.read_text()) == record
    assert "Topic /lidar went quiet in the CutIn stack (published by /sensing)" in (
        caplog.text
    )


def test_write_summary_says_when_the_probe_left_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        write_summary(tmp_path, tmp_path / "s.json", "CutIn")
    assert "left no topic rates" in caplog.text
    assert json.loads((tmp_path / "s.json").read_text())["processes"] == []


def test_the_paths_are_beside_the_stacks_log(tmp_path: Path) -> None:
    log = tmp_path / "autoware-CutIn-2.log"
    assert topic_rates_dir(log) == tmp_path / "autoware-CutIn-2.topic_rates"
    assert summary_path(log) == tmp_path / "autoware-CutIn-2.topic_rates.json"


def test_the_probe_environment() -> None:
    env = probe_environment(TopicRates(period_s=2), "/logs", "/spec.yaml")
    assert env == {
        "TMPDIR": "/logs",
        "ROS_TOPIC_STATS_FORMAT": "jsonl",
        "ROS_TOPIC_STATISTICS_PUBLISH_PERIOD": "2.0",
        "ROS_TOPIC_STATS_MAX_BYTES": "0",
        "ROS_PULSE_EMIT_IDLE": "1",
        "ROS_TOPIC_STATS_QUIET": "1",
        "ROS_TOPIC_STATS_EXPECTED": "/spec.yaml",
    }
    assert "ROS_TOPIC_STATS_EXPECTED" not in probe_environment(
        TopicRates(), "/logs", None
    )
    assert preload(None, "libros2_pulse.so") == "libros2_pulse.so"
    assert preload("", "libros2_pulse.so") == "libros2_pulse.so"
    assert preload("liba.so", "libros2_pulse.so") == "libros2_pulse.so:liba.so"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"library": ""}, "library must name one shared library"),
        ({"library": "a.so:b.so"}, "library must name one shared library"),
        ({"library": 3}, "library must be text"),
        ({"period_s": 0}, "period_s must be positive and finite"),
        ({"period_s": float("nan")}, "period_s must be positive and finite"),
        # An int no float can hold raised a bare OverflowError (#3256).
        ({"period_s": 10**400}, "period_s must be positive and finite"),
        ({"period_s": True}, "period_s must be a number"),
        ({"period_s": "5"}, "period_s must be a number"),
        ({"expected": " "}, "expected must be a path"),
        ({"expected": 1}, "expected must be a path or null"),
    ],
)
def test_settings_are_refused_naming_the_field(
    options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        TopicRates(**options)


#: A stack standing in for one with the probe: it records its environment and
#: writes a probe log into $TMPDIR, where the probe would.
_STACK = """
import json, os, sys
json.dump(dict(os.environ), open(sys.argv[1], "w"))
with open(os.path.join(os.environ["TMPDIR"], f"topic_freq.{os.getpid()}.log"), "w") as log:
    for hz in (100.0, 0.0):
        pub = [{"topic": "/imu", "side": "pub", "id": 1, "node": "/imu", "inter_hz": hz}]
        log.write(json.dumps({"topics": [{"topic": "/imu", "pub_inter_hz": hz}],
                              "nodes": ["/imu"], "endpoints": pub, "warns": []}) + "\\n")
"""


def test_the_command_launcher_preloads_the_probe_and_summarizes_its_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    env_out = tmp_path / "env.json"
    launcher = CommandAutowareLauncher(
        [sys.executable, "-c", _STACK, str(env_out)],
        env={"LD_PRELOAD": "libother.so"},
        topic_rates=TopicRates(library="/nowhere/libpulse_test.so"),
    )
    out = tmp_path / "out"
    launcher.prepare(log_dir=out)
    launcher.use_log_stem("CutIn")
    directory = out / "autoware-CutIn.topic_rates"
    # What an earlier attempt under the stem left goes when the stack starts.
    directory.mkdir(parents=True)
    (directory / "topic_freq.1.log").write_text("stale\n")

    with caplog.at_level(logging.INFO):
        launcher.start(name="cut in", bridge_address="localhost:1")
        _wait_for(lambda: launcher.poll() is not None)
        launcher.stop()

    env = json.loads(env_out.read_text())
    assert env["LD_PRELOAD"] == "/nowhere/libpulse_test.so:libother.so"
    assert env["TMPDIR"] == str(directory.resolve())
    assert env["ROS_TOPIC_STATS_FORMAT"] == "jsonl"
    assert not (directory / "topic_freq.1.log").exists()
    summary = json.loads((out / "autoware-CutIn.topic_rates.json").read_text())
    assert list(summary["topics"]) == ["/imu"]
    assert [q["topic"] for q in summary["quiet"]] == ["/imu"]
    assert "Topic /imu went quiet in the cut in stack" in caplog.text

    # Stopping again summarizes nothing more.
    launcher.stop()


def test_the_command_launcher_without_a_log_dir_records_no_topic_rates(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    env_out = tmp_path / "env.json"
    launcher = CommandAutowareLauncher(
        [
            sys.executable,
            "-c",
            "import json, os, sys; "
            "json.dump(dict(os.environ), open(sys.argv[1], 'w'))",
            str(env_out),
        ],
        topic_rates=TopicRates(),
    )
    with caplog.at_level(logging.WARNING):
        launcher.start(name="x", bridge_address="localhost:1")
        _wait_for(lambda: launcher.poll() is not None)
        launcher.stop()
    assert "ROS_TOPIC_STATS_FORMAT" not in json.loads(env_out.read_text())
    assert "Not recording the topic rates of the x stack" in caplog.text


def test_a_missing_spec_is_refused_before_the_stack_starts(tmp_path: Path) -> None:
    launcher = CommandAutowareLauncher(
        ["true"], topic_rates=TopicRates(expected=str(tmp_path / "missing.yaml"))
    )
    launcher.prepare(log_dir=tmp_path)
    with pytest.raises(AutowareStackError, match="topic_rates.expected is not a file"):
        launcher.start(name="x", bridge_address="localhost:1")
    assert launcher.poll() is None


class TestTheRunsConfig:
    """``autoware.launcher.topic_rates`` of the run's config."""

    @staticmethod
    def _cfg(**launcher: object) -> Any:
        return OmegaConf.create(
            {
                "ego": {"entity": "autoware"},
                "scenario": {"name": "left_turn"},
                "autoware": {
                    "address": "localhost:0",
                    "launcher": {"type": "command", "command": ["true"], **launcher},
                },
            }
        )

    def test_enabled_gives_the_launcher_its_settings(self) -> None:
        from autoware_carla_scenario.examples.run import build_autoware_launcher

        # A null library is the default.
        launcher = build_autoware_launcher(
            self._cfg(
                topic_rates={
                    "enabled": True,
                    "library": None,
                    "period_s": 2.0,
                    "expected": None,
                }
            )
        )
        assert isinstance(launcher, CommandAutowareLauncher)
        assert launcher.topic_rates == TopicRates(period_s=2.0)

    def test_off_and_absent_record_none(self) -> None:
        from autoware_carla_scenario.examples.run import build_autoware_launcher

        for value in ({"enabled": False, "period_s": 3.0}, None):
            launcher = build_autoware_launcher(self._cfg(topic_rates=value))
            assert isinstance(launcher, CommandAutowareLauncher)
            assert launcher.topic_rates is None

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ({"enabled": True, "perid_s": 1}, "Unknown autoware.launcher.topic_rates"),
            ({"enabled": "yes please"}, "autoware.launcher.topic_rates.enabled"),
            (
                {"enabled": True, "period_s": -1},
                "autoware.launcher.topic_rates.period_s",
            ),
            ([1], "autoware.launcher.topic_rates must be a mapping"),
        ],
    )
    def test_a_bad_value_is_refused_naming_the_key(
        self, value: object, message: str
    ) -> None:
        from autoware_carla_scenario.examples.run import build_autoware_launcher

        with pytest.raises(ValueError, match=message):
            build_autoware_launcher(self._cfg(topic_rates=value))
