"""The CommonRoad worker, a process of its own, and how it is found.

CriMe and CommonRoad-Reach cannot share the framework's environment:
commonroad-io pins protobuf 3.20 where the framework's gRPC code needs 4 or
later, and CommonRoad-Reach builds for CPython 3.10 and 3.11 only.  They run
in the ``commonroad_metrics`` project at the root of the repository, with an
environment and a lock of its own, as ``commonroad-metrics-worker``: a process
that reads one JSON request a line on its standard input and answers each with
one line on its output (``commonroad_metrics/README.md`` has the protocol).

The command that starts it is, in order:

1. ``$AUTOWARE_CARLA_SCENARIO_COMMONROAD_WORKER``, split as a shell would;
2. ``commonroad-metrics-worker`` on the ``PATH``;
3. in a checkout of the repository, ``uv run --project <checkout>/commonroad_metrics
   commonroad-metrics-worker``, which builds the environment the first time.

A request may be given a timeout: a worker that has not answered it in time
(a solver stuck on a frame) is killed, and the request raises
:class:`CommonRoadWorkerError`, rather than hold up the run -- and a batch
after it -- forever (#1954).
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import numbers
import os
import select
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

# The command that starts the worker and the worker's error are
# worker_start's (#2116): the same objects, re-exported.
from .worker_start import _EXCERPT_CHARS as _EXCERPT_CHARS
from .worker_start import WORKER_ENV, CommonRoadWorkerError, worker_command
from .worker_start import WORKER_SCRIPT as WORKER_SCRIPT
from .worker_start import _checkout_project as _checkout_project
from .worker_start import _excerpt, worker_environment

__all__ = [
    "WORKER_ENV",
    "CommonRoadWorker",
    "CommonRoadWorkerError",
    "worker_command",
]

logger = logging.getLogger(__name__)

#: How long :meth:`CommonRoadWorker.close` lets the worker exit before
#: killing it, in seconds.
_CLOSE_TIMEOUT_S = 5.0

#: The least time :meth:`CommonRoadWorker.request`, the worker's output
#: ended, gives it to exit before killing it, in seconds: the end of its
#: output comes a moment before its exit.
_EXIT_GRACE_S = 0.1

#: How long :meth:`CommonRoadWorker.close`, the worker gone, waits for a
#: request still holding a pipe to let go of it, in seconds.
_PIPE_RELEASE_S = 1.0

#: How much of the worker's output :meth:`CommonRoadWorker.request` reads at
#: once, in bytes.
_READ_CHUNK = 65536

#: The longest wait one ``poll()`` takes, in milliseconds (a C ``int``).
_MAX_POLL_MS = 2**31 - 1


def _out_of_protocol(
    op: str, field: str, expected: str, value: Any
) -> CommonRoadWorkerError:
    """The error of an answer to *op* whose *field* is not *expected*."""
    try:
        shown = json.dumps(value)
    except (TypeError, ValueError):  # Not JSON-able: never from json.loads().
        shown = repr(value)
    return CommonRoadWorkerError(
        f"the CommonRoad worker answered {op!r} out of protocol: {field} must "
        f"be {expected}, got {_excerpt(shown)}"
    )


def _poll_ms(left: float) -> int:
    """How long one poll() waits, in milliseconds, with *left* seconds (more
    than 0) to the deadline: at most :data:`_MAX_POLL_MS`, so that a deadline
    too far for an int of milliseconds (infinite, or past 1e305 s, where
    ``left * 1000`` is infinite) is polled in pieces rather than raising
    with a request in flight (#3205)."""
    if left * 1000 >= _MAX_POLL_MS:
        return _MAX_POLL_MS
    return max(1, int(left * 1000) + 1)


class CommonRoadWorker:
    """A running worker, spoken to one request at a time.

    Args:
        command: The command starting it (:func:`worker_command`).
        map_path: The CommonRoad scenario of the map
            (:func:`~autoware_carla_scenario.commonroad.map.commonroad_map`).
        settings: The worker's evaluator settings (``dt``, ``horizon_steps``,
            ``radius_m``, ``reach_settings``).
        on_start: Called with the worker as soon as its process runs, before
            it is given the map: whoever starts it can close it while it is
            still starting (an interrupt).  Should it raise, the worker is
            closed and the error raised.
        timeout: How long the worker may take to answer its ``init`` (to
            start, import CommonRoad and read the map), in seconds; ``None``
            waits as long as it takes.

    The worker runs in a session (and process group) of its own, so that
    :meth:`close` can kill all of it, the Python worker under a ``uv run``
    too.  So the terminal's Ctrl-C does not reach it: whoever starts it closes
    it (:func:`~autoware_carla_scenario.commonroad.session.close_commonroad_workers`
    does, at exit too).

    Raises:
        CommonRoadWorkerError: It could not be started, did not take the map,
            or did not answer within *timeout*.
    """

    def __init__(
        self,
        command: Sequence[str],
        map_path: Path,
        settings: Optional[dict[str, Any]] = None,
        *,
        on_start: Optional[Callable[["CommonRoadWorker"], None]] = None,
        timeout: Optional[float] = None,
    ) -> None:
        self.command = list(command)
        # What the worker has written past the last line read: its output is
        # read a chunk at a time, so that a read can wait with a deadline.
        self._pending = b""
        # Held while a request writes to, or reads from, the worker: close()
        # touches a pipe only when no other thread is in it, as closing a
        # buffered pipe waits for the thread holding it (#1780).
        self._write_lock = threading.Lock()
        self._read_lock = threading.Lock()
        # Held across a request's write and its read, so that two threads'
        # requests do not interleave and one read the other's answer
        # (#2323).  close() never takes it: it waits on the two above.
        self._request_lock = threading.Lock()
        # Set by close(): a request that fails from then on closes the pipe
        # it holds, which close() did not wait for.
        self._closing = False
        try:
            self._process: subprocess.Popen[str] = subprocess.Popen(  # noqa: S603
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
                # Not the framework's VIRTUAL_ENV/UV_PROJECT_ENVIRONMENT
                # (#3351): `uv run --project` would sync it to the worker's lock.
                env=worker_environment(),
            )
        except OSError as exc:
            raise CommonRoadWorkerError(
                f"could not start the CommonRoad worker {self.command}: {exc}"
            ) from exc
        try:
            if on_start is not None:
                on_start(self)
            answer = self.request(
                {"op": "init", "map": str(map_path), "settings": settings or {}},
                timeout=timeout,
            )
            measures = answer.get("measures", [])
            if not isinstance(measures, list) or not all(
                isinstance(m, str) for m in measures
            ):
                raise _out_of_protocol(
                    "init", "measures", "a list of measure names", measures
                )
        except BaseException:
            # Not handed to the caller, so not left running: in a session of
            # its own, nothing else would stop it (an interrupt included).
            self.close()
            raise
        self.measures: list[str] = list(measures)

    def request(
        self, request: dict[str, Any], *, timeout: Optional[float] = None
    ) -> dict[str, Any]:
        """Send *request*; its answer.

        Args:
            request: The request, a JSON object.
            timeout: How long the worker may take to read *request* and
                answer it, in seconds; ``None`` waits as long as it takes.  A
                worker that has not answered in time is killed (its answer
                would come out of step with the next request's), as is one
                that has not read the whole request in time, or has closed
                its output and not exited in time (#2774).

        Raises:
            CommonRoadWorkerError: *request* is not JSON-serializable, or
                *timeout* is not a number (nothing is sent), the worker is
                gone, answered out of protocol (a line that is not a JSON
                object), answered not ok, or did not answer within
                *timeout*.
        """
        # Checked before anything is sent: a request whose answer is never
        # read would answer the next one (#3205).  A timeout too long for a
        # float, or infinite, waits as long as it takes (_poll_ms).
        if timeout is not None:
            # numbers.Real: a NumPy number too (np.float32 is no float).
            if isinstance(timeout, bool) or not isinstance(timeout, numbers.Real):
                raise CommonRoadWorkerError(
                    f"timeout must be a number of seconds or None, got {timeout!r}"
                )
            try:
                timeout = float(timeout)
            except OverflowError:
                timeout = math.inf if timeout > 0 else -math.inf
            if math.isnan(timeout):
                raise CommonRoadWorkerError(
                    f"timeout must be a number of seconds or None, got {timeout!r}"
                )
        try:
            encoded = json.dumps(request) + "\n"
        except (TypeError, ValueError) as exc:
            # A value JSON cannot carry (a NumPy float32): nothing is sent.
            raise CommonRoadWorkerError(
                f"cannot send {request.get('op')!r} to the CommonRoad worker: {exc}"
            ) from exc
        process = self._process
        if (
            process.stdin is None
            or process.stdout is None
            or process.poll() is not None
        ):
            raise CommonRoadWorkerError(
                f"the CommonRoad worker has exited ({process.returncode})"
            )
        try:
            with self._request_lock:
                # Counted from here, not before the lock: a request that waited
                # behind a slow one does not spend its own time waiting (#2403).
                # The write is under it too: a worker that stops reading
                # blocks a request longer than the pipe's buffer (#2774).
                deadline = None if timeout is None else time.monotonic() + timeout
                pipe_broken = False
                with self._write_lock:
                    try:
                        sent = self._write_all(
                            process.stdin, encoded.encode("utf-8"), deadline
                        )
                    except BrokenPipeError:
                        # The worker exited (or closed its input) after the
                        # check above, before it read the request: reported
                        # below as an output that ended, with its exit
                        # status (#2938).
                        self._close_if_closing(process.stdin)
                        sent = True
                        pipe_broken = True
                    except (OSError, ValueError):
                        self._close_if_closing(process.stdin)
                        raise
                if not sent:
                    # Out of time with the request half written: killed, as
                    # below.  The write lock is released first, for _kill()
                    # to close the input; the output, no request reading it,
                    # is closed here.
                    self._kill()
                    self._close_pipe(process.stdout, self._read_lock)
                    raise CommonRoadWorkerError(
                        f"the CommonRoad worker did not take the whole request "
                        f"{request.get('op')!r} within {timeout:g} s; killed it"
                    )
                with self._read_lock:
                    try:
                        # A worker whose input broke was sent no whole
                        # request: what it wrote is no answer, so its output
                        # is not read.
                        line = (
                            ""
                            if pipe_broken
                            else self._read_line(process.stdout, deadline)
                        )
                    except (OSError, ValueError):
                        self._close_if_closing(process.stdout)
                        raise
                    if line is None:
                        # Out of time: the worker is stuck, or slower than it may
                        # be.  Killed rather than asked to exit, which it would
                        # not hear until it is done; this request holds its
                        # output, so closes that itself.
                        self._kill()
                        with contextlib.suppress(OSError, ValueError):
                            process.stdout.close()
                        raise CommonRoadWorkerError(
                            f"the CommonRoad worker did not answer "
                            f"{request.get('op')!r} within {timeout:g} s; killed it"
                        )
                    if not line:
                        self._close_if_closing(process.stdout)
        except (OSError, ValueError) as exc:
            # ValueError: its pipes were closed (close()) meanwhile.
            raise CommonRoadWorkerError(f"the CommonRoad worker failed: {exc}") from exc
        if not line:
            self._end_of_output(request.get("op"), deadline)
        try:
            parsed = json.loads(line)
        except ValueError as exc:
            raise CommonRoadWorkerError(
                f"the CommonRoad worker answered {request.get('op')!r} out of "
                f"protocol, not with JSON: {_excerpt(line)}"
            ) from exc
        if not isinstance(parsed, dict):
            raise CommonRoadWorkerError(
                f"the CommonRoad worker answered {request.get('op')!r} out of "
                f"protocol, not with a JSON object: {_excerpt(line)}"
            )
        answer: dict[str, Any] = parsed
        if not answer.get("ok"):
            raise CommonRoadWorkerError(
                f"the CommonRoad worker refused {request.get('op')!r}: "
                f"{answer.get('error')}"
            )
        return answer

    @staticmethod
    def _write_all(stdin: Any, data: bytes, deadline: Optional[float]) -> bool:
        """Write *data* to the worker's input, *stdin*: whether all of it was
        written by *deadline* (:func:`time.monotonic`, ``None`` for no
        deadline).

        Written to the descriptor, made non-blocking, a piece at a time as
        the pipe takes it, waiting with ``poll()`` in between: a blocking
        write to a worker that has stopped reading would wait past any
        deadline once the request fills the pipe (#2774).  The file object's
        buffer is flushed first, so nothing it holds comes after *data*.
        """
        stdin.flush()
        fd = stdin.fileno()
        os.set_blocking(fd, False)
        view = memoryview(data)
        poller = None
        while view:
            try:
                written = os.write(fd, view)
            except BlockingIOError:
                written = 0
            view = view[written:]
            if not view:
                break
            if poller is None:
                poller = select.poll()
                poller.register(fd, select.POLLOUT)
            if deadline is None:
                wait_ms = _MAX_POLL_MS
            else:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                wait_ms = _poll_ms(left)
            # Ready: room in the pipe, or an error (the worker gone), which
            # the write above then raises (BrokenPipeError).
            poller.poll(wait_ms)
        return True

    def _end_of_output(self, op: Any, deadline: Optional[float]) -> None:
        """Raise the error of a worker whose output ended before it answered
        *op*: with its exit status once it has exited, which it is given the
        time left to *deadline* (at most :data:`_CLOSE_TIMEOUT_S`, and at
        least :data:`_EXIT_GRACE_S`, for a worker that has just exited) to do;
        a worker that has not by then -- it closed its output and lingers --
        is killed with its process group (#2774)."""
        process = self._process
        wait_s = _CLOSE_TIMEOUT_S
        if deadline is not None:
            wait_s = min(wait_s, max(_EXIT_GRACE_S, deadline - time.monotonic()))
        try:
            returncode = process.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            self._kill()
            self._close_pipe(process.stdout, self._read_lock)
            raise CommonRoadWorkerError(
                f"the CommonRoad worker closed its output without answering "
                f"{op!r}, and had not exited {wait_s:.1f} s later; killed it"
            ) from None
        raise CommonRoadWorkerError(
            f"the CommonRoad worker exited ({returncode}) without answering"
        )

    def _read_line(self, stdout: Any, deadline: Optional[float]) -> Optional[str]:
        """The next line the worker writes on *stdout*, with its newline;
        what is left of its output (``""`` when nothing is) once it ends;
        ``None`` when no whole line has come by *deadline*
        (:func:`time.monotonic`, ``None`` for no deadline).

        Read off the descriptor, not the file object, whose buffer a wait on
        the descriptor would not see; a partial line is kept for the next
        read.
        """
        fd = stdout.fileno()
        poller = None
        while b"\n" not in self._pending:
            if deadline is not None:
                if poller is None:
                    poller = select.poll()
                    poller.register(fd, select.POLLIN)
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                # Ready: data, the end of the output, or an error, which the
                # read below then reads or raises.  poll() takes a C int of
                # milliseconds: a longer wait is polled in pieces.
                wait_ms = _poll_ms(left)
                if not poller.poll(wait_ms):
                    continue
            chunk = os.read(fd, _READ_CHUNK)
            if not chunk:
                rest, self._pending = self._pending, b""
                return rest.decode("utf-8", errors="replace")
            self._pending += chunk
        line, _, self._pending = self._pending.partition(b"\n")
        return line.decode("utf-8", errors="replace") + "\n"

    def evaluate(
        self,
        measures: Sequence[str],
        ego: dict[str, Any],
        others: Sequence[dict[str, Any]],
        *,
        timeout: Optional[float] = None,
    ) -> tuple[dict[str, Optional[float]], dict[str, str]]:
        """The *measures* in a frame, and the error of each that failed; the
        worker may take *timeout* seconds (:meth:`request`)."""
        answer = self.request(
            {
                "op": "evaluate",
                "measures": list(measures),
                "ego": ego,
                "others": list(others),
            },
            timeout=timeout,
        )
        raw_values = answer.get("values", {})
        if not isinstance(raw_values, dict):
            raise _out_of_protocol(
                "evaluate", "values", "an object of measure -> number", raw_values
            )
        values: dict[str, Optional[float]] = {}
        for key, value in raw_values.items():
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise _out_of_protocol(
                    "evaluate", f"values[{key!r}]", "a number or null", value
                )
            try:
                values[str(key)] = None if value is None else float(value)
            except OverflowError:  # An integer too big for a float.
                raise _out_of_protocol(
                    "evaluate", f"values[{key!r}]", "a number or null", value
                ) from None
        raw_errors = answer.get("errors", {})
        if not isinstance(raw_errors, dict):
            raise _out_of_protocol(
                "evaluate", "errors", "an object of measure -> error", raw_errors
            )
        errors = {str(k): str(v) for k, v in raw_errors.items()}
        return values, errors

    def _close_if_closing(self, pipe: Any) -> None:
        """Close *pipe*, which the caller holds the lock of, if the worker is
        being closed: close() may have left it to this request (#1780)."""
        if self._closing:
            with contextlib.suppress(OSError, ValueError):
                pipe.close()

    def running(self) -> bool:
        """Whether the worker's process has not exited."""
        return self._process.poll() is None

    def close(self) -> None:
        """Ask the worker to exit, and make sure it does.

        The ``close`` request is sent, and the worker's input closed, without
        waiting for an answer: a worker deep in an evaluation (or stuck in
        one) would not give it, and a run interrupted with Ctrl-C would wait
        for it forever (#1775).  The worker exits on the request or on the end
        of its input; one that has not after :data:`_CLOSE_TIMEOUT_S` is
        killed with its whole process group (a ``uv run`` and the Python
        worker under it, #1780).  It returns while another thread is blocked
        in :meth:`request`, which then raises: once the worker is dead it
        waits at most :data:`_PIPE_RELEASE_S` per pipe that request holds,
        to close it.  Closing a worker that has
        exited, or closing it twice, does nothing more.
        """
        process = self._process
        self._closing = True
        self._ask_to_exit()
        try:
            process.wait(timeout=_CLOSE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            logger.warning(
                "the CommonRoad worker did not exit within %.0f s of being "
                "closed; killing it",
                _CLOSE_TIMEOUT_S,
            )
            self._kill_group()
        # Its answer to ``close``, if any, is not read.  A thread blocked in
        # request() holds a pipe's buffer, which closing would wait for.  Now
        # the worker is gone, that request fails (the end of the output, or a
        # broken input pipe) and, seeing _closing, closes the pipe itself;
        # the lock is waited for briefly, so that whichever of the two takes
        # it second finds the pipe closed (or closes it).  A pipe held open
        # by a process outside the worker's group is left to that request.
        self._close_pipe(process.stdin, self._write_lock)
        self._close_pipe(process.stdout, self._read_lock)

    def _kill_group(self) -> None:
        """Kill the worker's whole process group, and reap the worker."""
        process = self._process
        # The worker leads its group (start_new_session), and the group
        # keeps that id while any of it lives, even once the leader is
        # reaped (by a request() that read the end of its output
        # meanwhile): the id cannot name another group then.
        # ProcessLookupError: all of it exited meanwhile.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            logger.warning(
                "could not kill the CommonRoad worker's process group",
                exc_info=True,
            )
            process.kill()
        process.wait()

    def _kill(self) -> None:
        """Kill the worker at once, from a request that holds its output
        (a request out of time): its input is closed, its output left to the
        caller.  A :meth:`close` after it does nothing more."""
        self._closing = True
        self._kill_group()
        self._close_pipe(self._process.stdin, self._write_lock)

    @staticmethod
    def _close_pipe(pipe: Any, lock: threading.Lock) -> None:
        """Close *pipe* once no request holds *lock*, waiting at most
        :data:`_PIPE_RELEASE_S` for that."""
        if pipe is None or not lock.acquire(timeout=_PIPE_RELEASE_S):
            return
        try:
            with contextlib.suppress(OSError, ValueError):
                pipe.close()
        finally:
            lock.release()

    def _ask_to_exit(self) -> None:
        """Send ``close`` and the end of the worker's input, without blocking.

        Skipped while another thread is writing a request: it is blocked on a
        worker that reads nothing, and closing the input would wait for it.
        The kill in :meth:`close` ends that write (``BrokenPipeError``).
        """
        process = self._process
        stdin = process.stdin
        if stdin is None or not self._write_lock.acquire(blocking=False):
            return
        try:
            if stdin.closed:
                return
            # A worker that reads nothing may have a full pipe: the request
            # is dropped (BlockingIOError) rather than waited for.
            with contextlib.suppress(OSError, ValueError):
                os.set_blocking(stdin.fileno(), False)
            if process.poll() is None:
                # A dead worker's pipe raises BrokenPipeError (an OSError).
                with contextlib.suppress(OSError, ValueError):
                    stdin.write(json.dumps({"op": "close"}) + "\n")
                    stdin.flush()
            # The end of its input, should it not read the request.  The
            # descriptor is closed even if the flush fails.
            with contextlib.suppress(OSError, ValueError):
                stdin.close()
        finally:
            self._write_lock.release()
