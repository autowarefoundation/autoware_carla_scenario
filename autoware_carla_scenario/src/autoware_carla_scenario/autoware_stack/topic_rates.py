"""Record the topic rates of each Autoware stack with ros2_pulse.

When a sensor or perception topic stops during a scenario, the run fails or
times out like any other, and nothing says which topic stopped.
`ros2_pulse <https://github.com/TanayK07/ros2_pulse>`_ says: an
``LD_PRELOAD`` library that counts every publish and every received message
per topic from the tracetools hooks rclcpp and rcl already call -- no
subscriber, no rebuild -- and writes the rates of each window
(``ROS_TOPIC_STATISTICS_PUBLISH_PERIOD``, 5 s by default) to a log of each
process.

A launcher given :class:`TopicRates` preloads the probe into the stack it
starts (the ``ros2 launch``, not the ``scenario_bridge`` node beside it where
it can tell them apart) and points it at a directory of the stack's own,
beside the stack's log: ``autoware-<stem>.topic_rates/``, holding one
``topic_freq.<pid>.log`` (jsonl) per process, which ``pulse-check`` reads as
they are.  It is emptied when the stack starts, so a retry under the same
stem judges only its own stack.  When the stack has stopped, the launcher
reads them (:func:`summarize`) and writes what each process published and
received of each topic, and which topics went quiet before the end, to
``autoware-<stem>.topic_rates.json`` (:func:`write_summary`), and logs the
topics that went quiet as warnings.

Nothing here imports ROS 2: the probe is the stack's, installed with it
(``apt install ros-$ROS_DISTRO-ros2-pulse``); the framework only sets the
probe's environment and reads the logs it leaves.
"""

from __future__ import annotations

import logging
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_LIBRARY",
    "SUMMARY_SUFFIX",
    "TOPIC_RATES_SUFFIX",
    "TopicRates",
    "preload",
    "probe_environment",
    "reset_directory",
    "summarize",
    "summary_path",
    "topic_rates_dir",
    "write_summary",
]

#: The probe's library, by the name the stack's sourced workspace resolves
#: (its ``LD_LIBRARY_PATH``).
DEFAULT_LIBRARY = "libros2_pulse.so"

#: The directory of a stack's probe logs, beside its log ``X.log``:
#: ``X.topic_rates/``.
TOPIC_RATES_SUFFIX = ".topic_rates"

#: The summary of a stack's probe logs, beside its log ``X.log``:
#: ``X.topic_rates.json``.
SUMMARY_SUFFIX = ".topic_rates.json"


@dataclass(frozen=True)
class TopicRates:
    """Record the topic rates of each stack a launcher starts.

    Attributes:
        library: The probe's shared library, as ``LD_PRELOAD`` takes it: a
            name the stack's environment resolves (the default, found once
            the workspace's ``setup.bash`` is sourced) or an absolute path
            (``/opt/ros/humble/lib/libros2_pulse.so``).  Where it cannot be
            found, ``ld.so`` says so on the stack's log and runs the process
            without it.
        period_s: The window the probe reports rates over, in wall-clock
            seconds, positive and finite.
        expected: A ``pulse-check`` spec (YAML, host path) the probe judges
            each window against; its violations are in the logs (``warns``)
            and counted in the summary.  ``None`` judges nothing.

    Raises:
        ValueError: Naming the field, when ``library`` is empty or holds a
            ``:``, a space or a NUL, ``period_s`` is not a positive finite
            number, or ``expected`` is neither ``None`` nor non-empty text.
    """

    library: str = DEFAULT_LIBRARY
    period_s: float = 5.0
    expected: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.library, str):
            raise ValueError(f"library must be text, got {self.library!r}")
        if self.expected is not None and not isinstance(self.expected, str):
            raise ValueError(f"expected must be a path or null, got {self.expected!r}")
        # LD_PRELOAD separates libraries with `:` and spaces.
        if (
            not self.library
            or ":" in self.library
            or " " in self.library
            or "\0" in self.library
        ):
            raise ValueError(
                "library must name one shared library (no ':', space or NUL), "
                f"got {self.library!r}"
            )
        period = self.period_s
        if isinstance(period, bool) or not isinstance(period, (int, float)):
            raise ValueError(f"period_s must be a number, got {period!r}")
        try:
            finite = math.isfinite(period)
        except OverflowError:
            finite = False  # An int no float can hold (#3256).
        if not finite or period <= 0.0:
            raise ValueError(f"period_s must be positive and finite, got {period!r}")
        if self.expected is not None and (
            not self.expected.strip() or "\0" in self.expected
        ):
            raise ValueError(
                f"expected must be a path to a pulse-check spec, got {self.expected!r}"
            )

    def expected_path(self) -> Optional[Path]:
        """:attr:`expected` with ``~`` expanded, ``None`` without one."""
        if self.expected is None:
            return None
        return Path(self.expected).expanduser()


def topic_rates_dir(log_path: Path) -> Path:
    """The directory of the probe logs of the stack whose log is *log_path*:
    ``X.topic_rates/`` beside ``X.log``."""
    return log_path.parent / f"{log_path.stem}{TOPIC_RATES_SUFFIX}"


def summary_path(log_path: Path) -> Path:
    """The summary of the probe logs of the stack whose log is *log_path*:
    ``X.topic_rates.json`` beside ``X.log``."""
    return log_path.parent / f"{log_path.stem}{SUMMARY_SUFFIX}"


def reset_directory(directory: Path, summary: Path) -> None:
    """Make *directory* empty, and remove *summary*: what an earlier stack of
    the same name (an attempt retried under its stem) left there.

    Raises:
        OSError: If the directory cannot be made.
    """
    if directory.is_dir() and not directory.is_symlink():
        shutil.rmtree(directory)
    elif directory.exists() or directory.is_symlink():
        directory.unlink()
    if summary.exists() or summary.is_symlink():
        summary.unlink()
    directory.mkdir(parents=True, exist_ok=True)


def preload(existing: Optional[str], library: str) -> str:
    """``LD_PRELOAD`` with *library* added in front of *existing*'s libraries."""
    if existing:
        return f"{library}:{existing}"
    return library


def probe_environment(
    settings: TopicRates, directory: str, expected: Optional[str]
) -> dict[str, str]:
    """The variables that have the probe write jsonl logs into *directory*.

    *directory* and *expected* (the spec, or ``None``) are paths as the stack
    sees them (inside its container, for the Docker launcher).  ``TMPDIR`` is
    where the probe writes ``topic_freq.<pid>.log``, one per process, so the
    stack's processes keep their own logs.  ``LD_PRELOAD`` is not among them:
    it is added to the stack's own (:func:`preload`).

    The logs are not rotated (a scenario's stack runs for minutes), and a
    topic an endpoint was made for is reported at 0 Hz while it is silent,
    so a topic that went quiet reads as 0 rather than missing.
    """
    env = {
        "TMPDIR": directory,
        "ROS_TOPIC_STATS_FORMAT": "jsonl",
        "ROS_TOPIC_STATISTICS_PUBLISH_PERIOD": repr(float(settings.period_s)),
        "ROS_TOPIC_STATS_MAX_BYTES": "0",
        "ROS_PULSE_EMIT_IDLE": "1",
        "ROS_TOPIC_STATS_QUIET": "1",
    }
    if expected is not None:
        env["ROS_TOPIC_STATS_EXPECTED"] = expected
    return env


@dataclass
class _Series:
    """The rates one process reported for one side of one topic."""

    windows: int = 0
    total: float = 0.0
    low: float = math.inf
    high: float = 0.0
    last: float = 0.0

    def add(self, hz: float) -> None:
        self.windows += 1
        self.total += hz
        self.low = min(self.low, hz)
        self.high = max(self.high, hz)
        self.last = hz


def _hz(entry: Any, *keys: str) -> Optional[float]:
    """The sum of *entry*'s rates under *keys*, ``None`` when it has none."""
    total = 0.0
    seen = False
    for key in keys:
        value = entry.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        try:
            rate = float(value)
        except OverflowError:  # An int no float can hold (#3256).
            continue
        if math.isfinite(rate):
            total += rate
            seen = True
    return total if seen else None


def _read_log(
    path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """The complete windows of the probe log *path*, every window it holds
    (the partial first and last ones too), and the count of lines that are
    not a complete window (unreadable, or partial)."""
    import json  # noqa: PLC0415

    windows: list[dict[str, Any]] = []
    every: list[dict[str, Any]] = []
    skipped = 0
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        logger.warning("Could not read the topic rates %s: %s", path, exc)
        return windows, every, skipped
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            window = json.loads(line)
        except ValueError:
            skipped += 1
            continue
        if not isinstance(window, dict):
            skipped += 1
            continue
        every.append(window)
        if window.get("partial") is True:
            skipped += 1
            continue
        windows.append(window)
    return windows, every, skipped


def _window_rates(window: dict[str, Any]) -> dict[tuple[str, str], float]:
    """The rate of each side of each topic in *window*, by ``(topic, side)``.

    From ``endpoints[]``, each endpoint's ``inter_hz`` and ``intra_hz``
    summed per topic and side: with ``ROS_PULSE_EMIT_IDLE=1`` every endpoint
    of the process is listed in every window, at 0 while idle, and one that
    was destroyed drops out.  ``topics[]`` cannot say as much: it lists a
    topic with no traffic at all at 0 on both sides, and leaves ``pub_*`` out
    of a window the process received the topic in but did not publish it.
    A log without ``endpoints`` (a probe older than 0.7) is read from
    ``topics[]``, a side counted only once it moved a message.
    """
    rates: dict[tuple[str, str], float] = {}
    endpoints = window.get("endpoints")
    if isinstance(endpoints, list):
        for endpoint in endpoints:
            if not isinstance(endpoint, dict):
                continue
            topic = endpoint.get("topic")
            side = endpoint.get("side")
            if not isinstance(topic, str) or side not in ("pub", "recv"):
                continue
            hz = _hz(endpoint, "inter_hz", "intra_hz")
            key = (topic, str(side))
            rates[key] = rates.get(key, 0.0) + (0.0 if hz is None else hz)
        return rates
    for entry in window.get("topics") or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("topic"), str):
            continue
        pub = _hz(entry, "pub_inter_hz", "pub_intra_hz")
        recv = _hz(entry, "recv_inter_hz", "recv_intra_hz")
        for side, hz in (("pub", pub), ("recv", recv)):
            if hz is not None and hz > 0.0:
                rates[(entry["topic"], side)] = hz
    return rates


def _window_end_s(window: dict[str, Any]) -> Optional[float]:
    """When *window* was written, in seconds (its ``ts_ns``), if it says."""
    stamp = window.get("ts_ns")
    try:
        return int(str(stamp)) / 1e9
    except (ValueError, OverflowError):  # OverflowError: past any float (#3256)
        return None


def summarize(directory: Path) -> dict[str, Any]:
    """What the probe logs in *directory* say of the stack's topics.

    Only complete windows count for the rates: the first after the probe
    attached and the last, at exit, are partial (``"partial": true``).  Each
    process (``topic_freq.<pid>.log``) is reported on its own, by the nodes it
    ran (in any window, partial ones too), on each side of each topic it had
    an endpoint on (``endpoints[]``): the number of complete windows, the
    lowest, mean, highest and last rate (publishes or received messages per
    second, inter- and intra-process together).

    A process whose last window that has a ``ts_ns``, partial or not, ends
    more than twice the longest complete window (the longest partial one
    when no log has a complete window) plus 5 s before the newest of the
    stack's did is ``exited``: it crashed or ended early, its own last window
    still non-zero.  One with no complete window (``"windows": 0``) ended
    before its first: a crash at startup, or a short-lived command of the
    stack's (``ros2 topic pub --once``, ``ros2 lifecycle set``).
    ``pulse-check`` leaves such a log out by the same bound, measured between
    complete windows only, and leaves out one with no complete window.  Every
    process has ``exited``, ``False`` when no log says when it ended.

    Returns:
        ``{"processes": [...], "topics": {topic: {"pub": [...], "recv":
        [...]}}, "quiet": [...], "exited": [...], "warns": [...],
        "skipped_lines": n}``.  ``quiet`` lists each process and side of a
        topic whose last window was 0 Hz after an earlier one was not -- a
        topic that stopped before the stack did; ``exited`` the processes
        that ended early; ``warns`` counts the windows each violation of the
        ``expected`` spec was reported in, by kind and topic.
    """
    processes: list[dict[str, Any]] = []
    topics: dict[str, dict[str, list[dict[str, Any]]]] = {}
    quiet: list[dict[str, Any]] = []
    warns: dict[tuple[str, str], int] = {}
    ends: list[Optional[float]] = []
    longest = 0.0
    # The longest partial window: the bound when no complete window gives one.
    longest_partial = 0.0
    skipped_lines = 0
    logs = sorted(directory.glob("topic_freq.*.log")) if directory.is_dir() else []
    for path in logs:
        windows, every, skipped = _read_log(path)
        skipped_lines += skipped
        nodes: list[str] = []
        for window in every:
            for node in window.get("nodes") or []:
                if isinstance(node, str) and node not in nodes:
                    nodes.append(node)
            if window.get("partial") is True:
                length = _hz(window, "window_s")
                if length is not None:
                    longest_partial = max(longest_partial, length)
        series: dict[tuple[str, str], _Series] = {}
        for window in windows:
            for key, hz in _window_rates(window).items():
                series.setdefault(key, _Series()).add(hz)
            length = _hz(window, "window_s")
            if length is not None:
                longest = max(longest, length)
            for warn in window.get("warns") or []:
                if not isinstance(warn, dict):
                    continue
                key = (str(warn.get("kind", "")), str(warn.get("topic", "")))
                warns[key] = warns.get(key, 0) + 1
        # The last window that says when it was written.
        end: Optional[float] = None
        for window in reversed(every):
            end = _window_end_s(window)
            if end is not None:
                break
        ends.append(end)
        processes.append({"log": path.name, "nodes": nodes, "windows": len(windows)})
        for (topic, side), one in sorted(series.items()):
            record = {
                "log": path.name,
                "nodes": nodes,
                "windows": one.windows,
                "min_hz": round(one.low, 3),
                "mean_hz": round(one.total / one.windows, 3),
                "max_hz": round(one.high, 3),
                "last_hz": round(one.last, 3),
            }
            topics.setdefault(topic, {"pub": [], "recv": []})[side].append(record)
            if one.last == 0.0 and one.high > 0.0:
                quiet.append({"topic": topic, "side": side, **record})
    exited: list[dict[str, Any]] = []
    known = [end for end in ends if end is not None]
    newest = max(known) if known else None
    if longest == 0.0:
        longest = longest_partial
    for process, last in zip(processes, ends):
        behind = None if last is None or newest is None else newest - last
        process["exited"] = behind is not None and behind > 2 * longest + 5.0
        if process["exited"]:
            exited.append({**process, "behind_s": round(behind or 0.0, 3)})
    return {
        "processes": processes,
        "topics": dict(sorted(topics.items())),
        "quiet": quiet,
        "exited": exited,
        "warns": [
            {"kind": kind, "topic": topic, "windows": count}
            for (kind, topic), count in sorted(warns.items())
        ],
        "skipped_lines": skipped_lines,
    }


def write_summary(
    directory: Path, summary: Path, stack: str
) -> Optional[dict[str, Any]]:
    """Summarize the probe logs in *directory* into *summary*, and log it.

    *stack* names the stack in the messages.  Never raises: a summary that
    cannot be made is a warning, not the end of a run.

    Returns:
        The summary (:func:`summarize`), ``None`` when none was written.
    """
    import json  # noqa: PLC0415

    from ..atomic_file import write_text_atomically  # noqa: PLC0415

    try:
        record = summarize(directory)
        write_text_atomically(summary, json.dumps(record, indent=2) + "\n")
    except Exception:  # noqa: BLE001 - teardown must not raise
        logger.warning(
            "Could not summarize the topic rates of %s in %s",
            stack,
            directory,
            exc_info=True,
        )
        return None
    if not record["processes"]:
        logger.warning(
            "The %s stack left no topic rates in %s: is ros2_pulse installed "
            "(apt install ros-$ROS_DISTRO-ros2-pulse) and the library on its "
            "LD_LIBRARY_PATH? (see the stack's log)",
            stack,
            directory,
        )
    else:
        logger.info(
            "Topic rates of the %s stack: %d process(es), %d topic(s); %s",
            stack,
            len(record["processes"]),
            len(record["topics"]),
            summary,
        )
    for item in record["quiet"]:
        logger.warning(
            "Topic %s went quiet in the %s stack (%s by %s): 0 Hz in its last "
            "window, up to %.3f Hz before",
            item["topic"],
            stack,
            "published" if item["side"] == "pub" else "received",
            ", ".join(item["nodes"]) or item["log"],
            item["max_hz"],
        )
    for item in record["exited"]:
        if item["windows"] == 0:
            logger.warning(
                "A process of the %s stack (%s) ended %.1f s before the rest of "
                "it, before its first complete window: a crash at startup, or "
                "a short-lived command",
                stack,
                ", ".join(item["nodes"]) or item["log"],
                item["behind_s"],
            )
        else:
            logger.warning(
                "A process of the %s stack (%s) ended %.1f s before the rest of "
                "it: it crashed or exited early",
                stack,
                ", ".join(item["nodes"]) or item["log"],
                item["behind_s"],
            )
    for warn in record["warns"]:
        logger.warning(
            "Topic rates of the %s stack broke the expected spec: %s %s in %d "
            "window(s)",
            stack,
            warn["kind"],
            warn["topic"],
            warn["windows"],
        )
    return record
