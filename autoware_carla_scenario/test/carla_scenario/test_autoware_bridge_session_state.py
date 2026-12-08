"""The gRPC Autoware bridge's session state (``autoware_bridge._session_state``).

``_OldSessionState`` below is the state ``autoware_bridge/grpc_server.py``'s
``GrpcAutowareBridgeServer`` kept itself before it moved into the library
check: its attributes as ``__init__`` set them, the reset ``start()`` made,
and ``client_connected``, ``seconds_since_mission_poll()``, the locked part
of ``_mission_response()``, ``_record_readiness()``,
``_record_turn_indicators()``, ``configure()``, ``reroute()``, ``is_ready()``
and ``take_turn_indicators()``, copied verbatim but for their names and the
server they no longer touch.  What ``BridgeSessionState`` does now -- and the
server delegates to -- must answer the same and log the same.  The only
changes in the code are the mission's waypoints held as a list rather than a
tuple, the variables a branch sets set before it, and the annotations, which
Codon needs.
"""

from __future__ import annotations

import logging
import random
import threading
import time
import uuid
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, Callable, Optional, Tuple

import pytest

from autoware_carla_scenario.autoware_bridge import _session_state as state
from autoware_carla_scenario.autoware_bridge.base import BridgePose
from autoware_carla_scenario.typecheck.library import CHECKED, EXCLUDED

_LOGGER = "autoware_carla_scenario.autoware_bridge.grpc_server"
logger = logging.getLogger(_LOGGER)

# -- the oracle: grpc_server.py's state as it was ------------------------------


class _OldSessionState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mission: Optional[
            Tuple[BridgePose, BridgePose, Tuple[BridgePose, ...]]
        ] = None
        self._mission_version: int = 0
        self._session_id: str = ""
        self._stale_sessions_warned: set[str] = set()
        self._ready: bool = False
        self._contacted: bool = False
        self._last_mission_poll: Optional[float] = None
        self._turn_indicators: Optional[int] = None

    def start(self) -> None:
        with self._lock:
            self._session_id = uuid.uuid4().hex
            self._stale_sessions_warned = set()
            self._mission = None
            self._ready = False
            self._contacted = False
            self._last_mission_poll = None
            self._turn_indicators = None

    @property
    def client_connected(self) -> bool:
        with self._lock:
            return self._contacted

    def seconds_since_mission_poll(self) -> Optional[float]:
        with self._lock:
            last = self._last_mission_poll
        if last is None:
            return None
        return time.monotonic() - last

    def _mission_response(self) -> Any:
        with self._lock:
            mission = self._mission
            version = self._mission_version
            session_id = self._session_id
            self._last_mission_poll = time.monotonic()
        return mission, version, session_id

    def _record_readiness(self, ready: bool, session_id: str = "") -> Optional[str]:
        with self._lock:
            current = self._session_id
            if session_id and session_id != current:
                warn = session_id not in self._stale_sessions_warned
                self._stale_sessions_warned.add(session_id)
                refusal = (
                    f"ReportReadiness for bridge session {session_id}, but this "
                    f"is session {current}: poll GetMission for its mission"
                )
            else:
                refusal = None
                first = not self._contacted
                self._contacted = True
                if self._ready:
                    return None
                self._ready = ready
        if refusal is not None:
            if warn:
                logger.warning("Refused a stale report: %s", refusal)
            return refusal
        if ready:
            logger.info("Autoware reported ready via ReportReadiness")
        elif first:
            logger.info(
                "Autoware reported in via ReportReadiness (localized, not ready yet)"
            )
        return None

    def _record_turn_indicators(self, command: int) -> None:
        with self._lock:
            self._turn_indicators = command

    def configure(
        self,
        initial_pose: BridgePose,
        goal: BridgePose,
        waypoints: Optional[Sequence[BridgePose]] = None,
    ) -> None:
        with self._lock:
            self._mission = (
                initial_pose,
                goal,
                tuple(waypoints) if waypoints is not None else (),
            )
            self._mission_version += 1
            count, version = len(self._mission[2]), self._mission_version
        logger.info(
            "AutowareBridge mission %d configured (%d waypoint(s)); "
            "awaiting Autoware readiness",
            version,
            count,
        )

    def reroute(
        self,
        goal: BridgePose,
        waypoints: Optional[Sequence[BridgePose]] = None,
    ) -> None:
        with self._lock:
            if self._mission is None:
                raise RuntimeError(
                    "AutowareBridge.reroute() before configure(): there is no "
                    "mission to re-route"
                )
            self._mission = (
                self._mission[0],
                goal,
                tuple(waypoints) if waypoints is not None else (),
            )
            self._mission_version += 1
            count, version = len(self._mission[2]), self._mission_version
        logger.info(
            "AutowareBridge mission %d: re-routed (%d waypoint(s))", version, count
        )

    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    def take_turn_indicators(self) -> Optional[int]:
        with self._lock:
            command = self._turn_indicators
            self._turn_indicators = None
        return command


# -- helpers --------------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(time, "monotonic", fake)
    return fake


def _draw(monkeypatch: pytest.MonkeyPatch, hex_: str) -> None:
    """Make the next uuid4() (each state draws one per session) be *hex_*."""
    monkeypatch.setattr(uuid, "uuid4", lambda: SimpleNamespace(hex=hex_))


def _pose(x: float) -> BridgePose:
    return BridgePose.from_yaw(x, -x, 0.5, x / 10.0)


def _mission(polled: Any) -> Any:
    mission, version, session_id = polled
    if mission is None:
        return None, version, session_id
    initial, goal, waypoints = mission
    return (initial, goal, tuple(waypoints)), version, session_id


def _outcome(call: Callable[[], Any]) -> Any:
    try:
        return ("ok", call())
    except Exception as exc:  # noqa: BLE001 - compared, not handled
        return ("raised", type(exc), str(exc))


# -- differential: the same answers, the same logs ------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_it_answers_and_logs_as_the_server_did(
    seed: int,
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    rng = random.Random(seed)
    old, new = _OldSessionState(), state.BridgeSessionState()
    sessions: list[str] = []
    caplog.set_level(logging.DEBUG, logger=_LOGGER)

    def both(
        old_call: Callable[[], Any], new_call: Callable[[], Any], polled: bool = False
    ) -> None:
        caplog.clear()
        expected = _outcome(old_call)
        old_logs = [(r.name, r.levelno, r.getMessage()) for r in caplog.records]
        caplog.clear()
        actual = _outcome(new_call)
        new_logs = [(r.name, r.levelno, r.getMessage()) for r in caplog.records]
        if polled and expected[0] == "ok":
            expected, actual = (
                ("ok", _mission(expected[1])),
                ("ok", _mission(actual[1])),
            )
        assert actual == expected
        assert new_logs == old_logs

    for step in range(rng.randint(20, 80)):
        clock.now += rng.choice([0.0, 0.25, 1.5])
        op = rng.randrange(10)
        if op == 0:
            hex_ = f"{seed:04x}{step:028x}"
            sessions.append(hex_)
            _draw(monkeypatch, hex_)
            old.start()
            new.new_session()
        elif op == 1:
            ready = rng.random() < 0.5
            pick = rng.randrange(4)
            if pick == 0 or not sessions:
                session_id = ""
            elif pick == 1:
                session_id = sessions[-1]
            elif pick == 2:
                session_id = rng.choice(sessions)
            else:
                session_id = f"unknown{rng.randrange(3)}"
            both(
                lambda: old._record_readiness(ready, session_id),  # noqa: SLF001
                lambda: new.record_readiness(ready, session_id),
            )
        elif op == 2:
            command = rng.randrange(5)
            both(
                lambda: old._record_turn_indicators(command),  # noqa: SLF001
                lambda: new.record_turn_indicators(command),
            )
        elif op in (3, 4):
            initial, goal = _pose(rng.uniform(-50, 50)), _pose(rng.uniform(-50, 50))
            waypoints: Optional[list[BridgePose]] = (
                None
                if rng.random() < 0.3
                else [_pose(rng.uniform(-50, 50)) for _ in range(rng.randrange(4))]
            )
            if op == 3:
                both(
                    lambda: old.configure(initial, goal, waypoints),
                    lambda: new.configure(initial, goal, waypoints),
                )
            else:
                both(
                    lambda: old.reroute(goal, waypoints),
                    lambda: new.reroute(goal, waypoints),
                )
        elif op == 5:
            both(
                old._mission_response,  # noqa: SLF001
                new.poll_mission,
                polled=True,
            )
        elif op == 6:
            both(lambda: old.client_connected, lambda: new.client_connected)
        elif op == 7:
            both(old.seconds_since_mission_poll, new.seconds_since_mission_poll)
        elif op == 8:
            both(old.is_ready, new.is_ready)
        else:
            both(old.take_turn_indicators, new.take_turn_indicators)
        assert new.session_id == old._session_id  # noqa: SLF001


# -- the state's own contract ---------------------------------------------------


def test_it_starts_without_a_session_a_mission_or_a_client(clock: _Clock) -> None:
    session = state.BridgeSessionState()
    assert session.session_id == ""
    assert session.poll_mission() == (None, 0, "")
    assert not session.client_connected
    assert not session.is_ready()
    assert session.take_turn_indicators() is None


def test_a_new_session_forgets_all_but_the_mission_version(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    session = state.BridgeSessionState()
    _draw(monkeypatch, "a" * 32)
    session.new_session()
    session.configure(_pose(1), _pose(2), [_pose(3)])
    session.poll_mission()
    session.record_readiness(True, "a" * 32)
    session.record_turn_indicators(2)

    _draw(monkeypatch, "b" * 32)
    session.new_session()
    assert session.session_id == "b" * 32
    assert session.poll_mission() == (None, 1, "b" * 32)
    assert not session.client_connected and not session.is_ready()
    assert session.take_turn_indicators() is None
    session.configure(_pose(1), _pose(2))
    assert session.poll_mission()[1] == 2  # never handed out twice


def test_the_mission_keeps_its_own_copy_of_the_waypoints(clock: _Clock) -> None:
    session = state.BridgeSessionState()
    waypoints = [_pose(3)]
    session.configure(_pose(1), _pose(2), waypoints)
    waypoints.append(_pose(4))
    mission, _, _ = session.poll_mission()
    assert mission is not None and mission[2] == [_pose(3)]

    session.reroute(_pose(5), (_pose(6), _pose(7)))
    mission, version, _ = session.poll_mission()
    assert mission == (_pose(1), _pose(5), [_pose(6), _pose(7)]) and version == 2


def test_a_reroute_before_a_mission_is_refused() -> None:
    with pytest.raises(RuntimeError, match=r"reroute\(\) before configure\(\)"):
        state.BridgeSessionState().reroute(_pose(1))


def test_a_stale_report_is_refused_and_warned_about_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    session = state.BridgeSessionState()
    _draw(monkeypatch, "c" * 32)
    session.new_session()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        refusals = [session.record_readiness(True, "old") for _ in range(3)]
    assert refusals[0] is not None and "old" in refusals[0] and "c" * 32 in refusals[0]
    assert refusals == [refusals[0]] * 3
    assert [r.name for r in caplog.records] == [_LOGGER]
    assert not session.client_connected and not session.is_ready()
    assert session.record_readiness(False, "") is None  # an older client
    assert session.client_connected and not session.is_ready()


def test_readiness_is_latched(clock: _Clock) -> None:
    session = state.BridgeSessionState()
    assert session.record_readiness(True) is None
    assert session.record_readiness(False) is None
    assert session.is_ready()


def test_the_time_since_the_mission_poll(clock: _Clock) -> None:
    session = state.BridgeSessionState()
    assert session.seconds_since_mission_poll() is None
    session.poll_mission()
    clock.now += 2.5
    assert session.seconds_since_mission_poll() == 2.5


def test_the_module_is_in_the_library_check() -> None:
    assert "autoware_carla_scenario.autoware_bridge._session_state" in CHECKED
    assert (
        "autoware_bridge._session_state"
        in EXCLUDED["autoware_carla_scenario.autoware_bridge.grpc_server"]
    )


def test_the_session_id_can_be_set_as_an_old_server_answers(clock: _Clock) -> None:
    # The server's `_session_id` was an attribute, which tests set to "".
    session = state.BridgeSessionState()
    session.session_id = "d" * 32
    assert session.poll_mission() == (None, 0, "d" * 32)
