"""When the ``scenario_bridge`` node reports Autoware's turn-indicator command.

The decision and the state of
:class:`~autoware_carla_scenario.autoware_bridge.ros_bridge.client.TurnIndicatorForwarder`:
whether a published command is reported now -- a change at once, the command
in force again every ``resend_s``, ``NO_COMMAND`` never -- and one report at a
time.  Split out of ``client`` (which imports grpc, so the Codon check cannot
compile it); the forwarder there derives :class:`TurnIndicatorGate` and hands
it the report, the RPC.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional


__all__ = ["TurnIndicatorGate"]


class TurnIndicatorGate:
    """Decides which published turn-indicator commands are reported.

    A change is reported at once; the command in force is reported again every
    ``resend_s``.  ``NO_COMMAND`` is not reported.  One report at a time: a
    command arriving while one is in flight is skipped, not queued behind it.

    Args:
        resend_s: Seconds after which an unchanged command is reported again.
        clock: Monotonic seconds.
    """

    #: ``TurnIndicatorsCommand.NO_COMMAND``.
    NO_COMMAND = 0

    _resend_s: float
    _clock: Callable[[], float]
    _sent: Optional[int]
    _sent_at: float
    _lock: threading.Lock

    def __init__(self, resend_s: float, clock: Callable[[], float]) -> None:
        self._resend_s = resend_s
        self._clock = clock
        self._sent = None
        self._sent_at = 0.0
        self._lock = threading.Lock()

    def _observe(self, command: int, report: Callable[[int], None]) -> Optional[bool]:
        """Take one published command, reporting it with *report* if it is due.

        Returns:
            ``True`` if it was reported as a change, ``False`` if reported again
            unchanged, ``None`` if nothing was sent.

        Raises:
            Whatever *report* raises; nothing is recorded as sent then, so a
            later command retries.
        """
        if command == self.NO_COMMAND:
            return None
        # Positional: Codon's keyword is ``block``, CPython's ``blocking``.
        if not self._lock.acquire(False):
            return None
        try:
            now = self._clock()
            changed = command != self._sent
            if not changed and now - self._sent_at < self._resend_s:
                return None
            report(command)
            self._sent, self._sent_at = command, now
            return changed
        finally:
            self._lock.release()
