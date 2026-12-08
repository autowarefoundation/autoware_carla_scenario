"""The ROS bridge's turn-indicator forwarding decision (``ros_bridge._turn_indicators``).

``_OldTurnIndicatorForwarder`` below is ``ros_bridge/client.py``'s
``TurnIndicatorForwarder`` as it was before its decision and state moved into
the library check, copied verbatim but for its name (and the lock's
``blocking`` keyword, as it was).  What ``client.TurnIndicatorForwarder`` is
now -- a ``_turn_indicators.TurnIndicatorGate`` that adds the RPC -- must
report the same commands, return the same answers and raise the same errors,
for any sequence of messages, clock readings, failing reports and reports in
flight.  The only change in the code is the lock taken with a positional
``acquire(False)``, which Codon needs, and the annotations.
"""

from __future__ import annotations

import random
import threading
import time
from typing import Callable, Optional

import pytest

from autoware_carla_scenario.autoware_bridge.ros_bridge import _turn_indicators
from autoware_carla_scenario.autoware_bridge.ros_bridge import client as client_module
from autoware_carla_scenario.autoware_bridge.ros_bridge.client import (
    ScenarioBridgeClient,
    TurnIndicatorForwarder,
)
from autoware_carla_scenario.typecheck.library import CHECKED, EXCLUDED

_MODULE = "autoware_carla_scenario.autoware_bridge.ros_bridge._turn_indicators"


# -- the oracle: ros_bridge/client.py's TurnIndicatorForwarder as it was ---------


class _OldTurnIndicatorForwarder:
    """Forwards Autoware's turn-indicator command to the scenario.

    Autoware publishes ``TurnIndicatorsCommand`` every control cycle.  A change is
    reported at once; the command in force is reported again every
    ``resend_s``, so a scenario that started over -- a retried attempt, a fresh
    ego, a bridge restarted with nothing kept -- learns it without waiting for
    Autoware to change its mind.  ``NO_COMMAND`` is not forwarded.

    One report at a time: a message arriving while one is in flight is skipped,
    not queued behind it, so a server that stops answering holds one executor
    thread, not one per message.

    Args:
        client: The bridge client to report through.
        timeout: Per-RPC timeout in seconds.
        resend_s: Seconds after which an unchanged command is reported again.
        clock: Monotonic seconds; tests substitute their own.
    """

    #: ``TurnIndicatorsCommand.NO_COMMAND``.
    NO_COMMAND = 0

    def __init__(
        self,
        client: ScenarioBridgeClient,
        timeout: Optional[float],
        *,
        resend_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._timeout = timeout
        self._resend_s = resend_s
        self._clock = clock
        self._sent: Optional[int] = None
        self._sent_at = 0.0
        self._lock = threading.Lock()

    def observe(self, command: int) -> Optional[bool]:
        """Take one published command.

        Returns:
            ``True`` if it was reported as a change, ``False`` if reported again
            unchanged, ``None`` if nothing was sent.

        Raises:
            grpc.RpcError: If reporting it failed; a later message retries.
        """
        if command == self.NO_COMMAND:
            return None
        if not self._lock.acquire(blocking=False):
            return None
        try:
            now = self._clock()
            changed = command != self._sent
            if not changed and now - self._sent_at < self._resend_s:
                return None
            self._client.report_turn_indicators(command, timeout=self._timeout)
            self._sent, self._sent_at = command, now
            return changed
        finally:
            self._lock.release()


# -- fakes ---------------------------------------------------------------------


class _ReportFailed(Exception):
    pass


class _FakeClient:
    """Records the reports; raises while ``failing``."""

    def __init__(self) -> None:
        self.reports: list[tuple[int, Optional[float]]] = []
        self.failing = False

    def report_turn_indicators(
        self, command: int, timeout: Optional[float] = None
    ) -> None:
        if self.failing:
            raise _ReportFailed(command)
        self.reports.append((command, timeout))


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        return self.now


def _pair(
    rng: random.Random,
) -> tuple[
    tuple[_OldTurnIndicatorForwarder, _FakeClient, _Clock],
    tuple[TurnIndicatorForwarder, _FakeClient, _Clock],
]:
    timeout = rng.choice([None, 0.2, 1.0, 5.0])
    resend_s = rng.choice([0.0, 0.25, 1.0, 2.5, -1.0])
    old_client, old_clock = _FakeClient(), _Clock()
    new_client, new_clock = _FakeClient(), _Clock()
    old = _OldTurnIndicatorForwarder(
        old_client,  # type: ignore[arg-type]
        timeout,
        resend_s=resend_s,
        clock=old_clock,
    )
    new = TurnIndicatorForwarder(
        new_client,  # type: ignore[arg-type]
        timeout,
        resend_s=resend_s,
        clock=new_clock,
    )
    return (old, old_client, old_clock), (new, new_client, new_clock)


def _observe(forwarder: object, command: int) -> tuple[str, object]:
    try:
        return "ok", forwarder.observe(command)  # type: ignore[attr-defined]
    except _ReportFailed as error:
        return "raised", error.args


# -- tests ---------------------------------------------------------------------


def test_the_module_is_checked_and_client_stays_excluded() -> None:
    assert _MODULE in CHECKED
    assert _MODULE not in EXCLUDED
    reason = EXCLUDED["autoware_carla_scenario.autoware_bridge.ros_bridge.client"]
    assert reason.startswith("imports grpc")
    assert "ros_bridge._turn_indicators" in reason


def test_client_keeps_its_public_names() -> None:
    assert client_module.__all__ == [
        "ScenarioBridgeClient",
        "Mission",
        "TurnIndicatorForwarder",
        "LocalizationForwarder",
    ]
    assert issubclass(TurnIndicatorForwarder, _turn_indicators.TurnIndicatorGate)
    assert TurnIndicatorForwarder.NO_COMMAND == _OldTurnIndicatorForwarder.NO_COMMAND
    assert type(TurnIndicatorForwarder.NO_COMMAND) is int


def test_the_default_clock_is_monotonic() -> None:
    forwarder = TurnIndicatorForwarder(_FakeClient(), 1.0)  # type: ignore[arg-type]
    assert forwarder._clock is time.monotonic  # noqa: SLF001
    assert forwarder._resend_s == 1.0  # noqa: SLF001


def test_the_state_starts_as_it_did() -> None:
    rng = random.Random(0)
    (old, _, _), (new, _, _) = _pair(rng)
    for name in ("_resend_s", "_sent", "_sent_at", "_timeout"):
        assert getattr(new, name) == getattr(old, name)
        assert type(getattr(new, name)) is type(getattr(old, name))
    assert type(new._lock) is type(old._lock)  # noqa: SLF001
    assert not new._lock.locked()  # noqa: SLF001


def test_the_lock_is_released_after_a_failed_report() -> None:
    client = _FakeClient()
    client.failing = True
    forwarder = TurnIndicatorForwarder(client, 1.0, clock=_Clock())  # type: ignore[arg-type]
    with pytest.raises(_ReportFailed):
        forwarder.observe(2)
    assert not forwarder._lock.locked()  # noqa: SLF001
    assert forwarder._sent is None  # noqa: SLF001


def test_the_client_is_read_at_each_report() -> None:
    """A client swapped in after construction is the one reported through."""
    forwarder = TurnIndicatorForwarder(_FakeClient(), 3.0, clock=_Clock())  # type: ignore[arg-type]
    replacement = _FakeClient()
    forwarder._client = replacement  # type: ignore[assignment]  # noqa: SLF001
    assert forwarder.observe(1) is True
    assert replacement.reports == [(1, 3.0)]


def test_the_gate_alone_reports_through_the_callable() -> None:
    clock = _Clock()
    gate = _turn_indicators.TurnIndicatorGate(1.0, clock)
    reported: list[int] = []
    assert gate._observe(0, reported.append) is None  # noqa: SLF001
    assert gate._observe(2, reported.append) is True  # noqa: SLF001
    assert gate._observe(2, reported.append) is None  # noqa: SLF001
    clock.now = 1.0
    assert gate._observe(2, reported.append) is False  # noqa: SLF001
    assert reported == [2, 2]


@pytest.mark.parametrize("seed", range(40))
def test_random_sequences_match_the_old_code(seed: int) -> None:
    rng = random.Random(seed)
    (old, old_client, old_clock), (new, new_client, new_clock) = _pair(rng)
    for _ in range(300):
        op = rng.random()
        if op < 0.55:
            command = rng.choice([0, 0, 1, 2, 3, rng.randint(-2, 9)])
            in_flight = rng.random() < 0.1
            if in_flight:
                old._lock.acquire()  # noqa: SLF001
                new._lock.acquire()  # noqa: SLF001
            try:
                assert _observe(new, command) == _observe(old, command)
            finally:
                if in_flight:
                    old._lock.release()  # noqa: SLF001
                    new._lock.release()  # noqa: SLF001
        elif op < 0.85:
            step = rng.choice([0.0, 0.1, 0.25, 0.5, 0.999, 1.0, 1.001, 2.5])
            if rng.random() < 0.05:
                step = -step  # a clock that steps back
            old_clock.now += step
            new_clock.now += step
        else:
            failing = rng.random() < 0.5
            old_client.failing = failing
            new_client.failing = failing
        assert new_client.reports == old_client.reports
        assert new_clock.reads == old_clock.reads
        assert new._sent == old._sent  # noqa: SLF001
        assert new._sent_at == old._sent_at  # noqa: SLF001
        assert new._lock.locked() == old._lock.locked()  # noqa: SLF001
