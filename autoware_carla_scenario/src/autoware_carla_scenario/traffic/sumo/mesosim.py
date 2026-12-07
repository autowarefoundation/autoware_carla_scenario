"""Far traffic in SUMO's own mesoscopic simulation (``sumo --mesosim``).

The ``sumo`` backend's far traffic runs in a mesoscopic model
(:mod:`..fidelity`); this is the model it runs in by default
(``mesoscopic.engine: sumo``): a second SUMO, on the same network, started
with ``--mesosim``, whose vehicles are the ones the backend took out of its
microscopic SUMO.  It has the queue model's interface
(:class:`~..mesoscopic.MesoscopicTraffic`), so the backend moves a vehicle
between the two levels the same way whichever model holds the far traffic;
what changes is what drives it there -- Eissfeldt's model as SUMO has it,
with SUMO's junction model and its signals, rather than the cut-down queue
model of :mod:`..mesoscopic`.

libsumo runs one simulation per process, and the microscopic SUMO is that one
when libsumo is installed, so this one is always a TraCI connection to a SUMO
process of its own, kept apart from TraCI's module-level connection (never
switched to), which the microscopic SUMO uses when libsumo is missing.

What SUMO's mesoscopic model does not do, this module does around it:

* **Where a vehicle is.** SUMO puts a mesoscopic vehicle at the start of the
  segment it is in (``--meso-edgelength`` long); the model here moves it on
  from there at its speed, up to the segment's end, so a vehicle that becomes
  microscopic comes back where it would be rather than up to a segment behind.
* **A vehicle told to stand.** SUMO's mesoscopic model refuses a top speed
  of 0, implements neither ``setSpeed`` nor ``resume``, and takes a speed
  change only at the next segment.  One told to stand is taken out of SUMO
  and held where it is, and goes back in, from there, once it may drive
  again.  It does not hold up those behind it meanwhile: a stop that never
  ends would, but SUMO does not wake the vehicles queued behind a vehicle
  taken out of it, so they would stand on after it drove off.  A speed it
  is told to keep (above standing) takes it out and puts it back in at once,
  so the new speed holds from where it is rather than from the next segment.
* **Stepping.** SUMO runs with a step of ``step_interval_s`` (a whole
  number of the microscopic steps), not the tick's, and is stepped once
  every so often: each step reads back every vehicle in it over TraCI, and
  SUMO's own step over a large network takes milliseconds, which for a
  thousand vehicles cost more than the rest of a tick together -- every
  tick, or all at once every interval when it ran at the tick's step.  Its
  model is one of events (a vehicle leaving a segment), for which a step of
  half a second or so is SUMO's usual.  Between two steps a vehicle moves
  on in its segment as above.
* **Signals.** The microscopic SUMO's signals are the run's (after CARLA's,
  when CARLA's are the authority); each step copies the ones that changed
  into this one, whose junction control (``--meso-junction-control``) then
  holds a vehicle at red as SUMO's mesoscopic model does.
"""

from __future__ import annotations

import logging
import math
import random
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Callable, Iterator, Mapping, Optional, Sequence, TypeVar

from ..base import TrafficBackendError
from ..mesoscopic import _STANDING_MS, MesoLink, MesoVehicle
from .geometry import Pose2D, cumulative_lengths, shape_pose

# Re-exported: the model's pure helpers live in the checked .geometry
# (#2306); the tests import them from here.
from .geometry import (
    _angle_between as _angle_between,
    _height_at as _height_at,
    segment_count as segment_count,
)

__all__ = [
    "MesoRoads",
    "SumoMesoscopicTraffic",
    "drop_traci_connection",
    "segment_count",
    "start_sumo",
    "stop_sumo",
]

logger = logging.getLogger(__name__)

#: Roads a route is given ahead of a vehicle, and given again as it nears its
#: end: the TrafficManager plans no further than this either.
ROUTE_EDGES = 6
#: How far from a road's centre line a vehicle may be and still be on it, m:
#: half of a wide lane, and some.
LOCATE_RADIUS_M = 3.5
#: How far a vehicle's heading may be from its road's to be on it, degrees:
#: a vehicle changing lanes is still on its road, one on the other
#: carriageway is not.
LOCATE_HEADING_DEG = 60.0
#: The side of a cell of the index of lanes by place, m.
_CELL_M = 50.0

#: How long SUMO may take to listen for TraCI, s: a large network loads first.
_CONNECT_TIMEOUT_S = 60.0
#: How long SUMO may take to exit, s, once told to or killed.
_EXIT_TIMEOUT_S = 5.0
#: How much of SUMO's standard error a failure to start quotes, characters.
_STDERR_TAIL_CHARS = 2000
#: How many SUMOs, one after another, a start tries when the port picked for
#: one was taken before it bound it.
_PORT_TRIES = 3
#: What SUMO writes when its TraCI port is taken (strerror(EADDRINUSE)).
_PORT_IN_USE = "Address already in use"

# TraCI's variable ids (traci.constants), named here so the module does not
# import traci until it starts SUMO.
_VAR_ROAD_ID = 0x50
_VAR_LANEPOSITION = 0x56
_VAR_SPEED = 0x40
_VAR_ROUTE_INDEX = 0x69


@dataclass
class _Running:
    """Where SUMO last had a vehicle that has departed."""

    road: str
    segment_start_m: float
    #: When it was first seen at the start of the segment, simulated seconds.
    segment_entered_s: float
    speed: float
    #: When SUMO had it enter the segment, as near as its steps tell:
    #: SUMO's own clock, which the next segment is reckoned from.  ``None``:
    #: :attr:`segment_entered_s`.
    sumo_entered_s: Optional[float] = None


class SumoMesoscopicTraffic:
    """Vehicles in SUMO's mesoscopic simulation; see the module docstring.

    The interface is :class:`~..mesoscopic.MesoscopicTraffic`'s.

    Args:
        links: Every road the backend's vehicles may become mesoscopic on, by
            id; what :meth:`has_link` and :meth:`link` answer.  SUMO itself
            simulates the whole network.
        net_file: The network the microscopic SUMO runs.
        binary: The ``sumo`` binary.
        step_length: SUMO's step, s: the microscopic SUMO's.
        seed: SUMO's random seed.
        segment_length_m: ``--meso-edgelength``: the length of the segments
            SUMO's mesoscopic model cuts each road into.
        junction_control: Hold a vehicle at a red signal
            (``--meso-junction-control``) and copy the signals from
            *signal_states* every step.
        signal_states: The run's signal states, ``{tls id: state}``, read
            every step under *junction_control*.
        step_interval_s: SUMO's step, s, rounded to a whole number of
            *step_length* (at least one): :meth:`step` runs SUMO up to the
            last multiple of it at or before the time it is given.  ``0``:
            *step_length*, every call.
        additional_files: Vehicle type files, so a vehicle keeps its type.
        log_file: Where SUMO writes its log.
        extra_args: More SUMO options.
    """

    def __init__(
        self,
        links: Mapping[str, MesoLink],
        *,
        net_file: Path,
        binary: str,
        step_length: float,
        seed: int,
        segment_length_m: float = 20.0,
        junction_control: bool = True,
        signal_states: Optional[Callable[[], Mapping[str, str]]] = None,
        step_interval_s: float = 0.0,
        additional_files: Sequence[str] = (),
        log_file: Optional[Path] = None,
        extra_args: Sequence[str] = (),
    ) -> None:
        self._links = dict(links)
        self._segment_length_m = float(segment_length_m)
        self._junction_control = junction_control
        self._signal_states = signal_states
        self._vehicles: dict[str, MesoVehicle] = {}
        #: Vehicles in SUMO that have not departed yet: their record says
        #: where they are.
        self._pending: set[str] = set()
        self._running: dict[str, _Running] = {}
        #: Vehicles told to stand: out of SUMO, where their record says.
        self._held: set[str] = set()
        #: A vehicle's id in SUMO, by its own: a new one each time it goes
        #: in, since SUMO keeps a removed vehicle's own type a while and
        #: refuses it to a vehicle of the same id meanwhile.
        self._sumo_ids: dict[str, str] = {}
        self._routes = 0
        self._pushed_signals: dict[str, str] = {}
        #: The time SUMO has been stepped to: kept here, not asked each step.
        self._stepped_s = 0.0
        #: SUMO's step, s: the times SUMO is stepped to are its multiples.
        self._step_s = meso_step_length(step_length, step_interval_s)
        cmd = [
            binary,
            "-n",
            str(net_file),
            "--mesosim",
            "true",
            "--meso-edgelength",
            f"{self._segment_length_m:g}",
            "--meso-junction-control",
            "true" if junction_control else "false",
            "--step-length",
            f"{self._step_s:g}",
            "--seed",
            str(seed),
            # A vehicle the backend put here waits as long as its road is full.
            "--time-to-teleport",
            "-1",
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
            "--xml-validation",
            "never",
        ]
        if additional_files:
            cmd += ["--additional-files", ",".join(additional_files)]
        if log_file is not None:
            cmd += ["--log", str(log_file)]
        cmd += list(extra_args)
        self._process: Optional[subprocess.Popen[bytes]] = None
        #: SUMO's standard error: a file, not a pipe nobody drains during the
        #: run (a full pipe would block SUMO), read when SUMO fails to start.
        self._stderr: Optional[IO[bytes]] = None
        self._conn: Any = None
        self._conn = self._start(cmd)
        try:
            self._types = set(self._conn.vehicletype.getIDList())
        except BaseException:
            # No object reaches the caller to close: stop SUMO here (#2174).
            self.close()
            raise

    # ------------------------------------------------------------------
    # SUMO
    # ------------------------------------------------------------------

    def _start(self, cmd: list[str]) -> Any:
        """Start SUMO on a free port and connect to it, without switching
        TraCI's module-level connection over to it."""
        import traci  # noqa: PLC0415

        def connect(port: int, process: subprocess.Popen[bytes]) -> Any:
            # One try each: traci.connect sleeps a second between its own.
            return traci.connect(port, numRetries=0, proc=process)

        conn, self._process, self._stderr = start_sumo(
            cmd, connect, what=" (mesoscopic)"
        )
        return conn

    def _stop_process(self, *, kill: bool) -> None:
        """Stop SUMO's process -- waiting for it to exit unless *kill*, and
        killing it if it does not -- reap it, and close its standard error."""
        process, self._process = self._process, None
        stderr, self._stderr = self._stderr, None
        stop_sumo(process, stderr, kill=kill, what=" (mesoscopic)")

    def close(self) -> None:
        """Stop SUMO."""
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close(False)
            except Exception as exc:  # noqa: BLE001 - teardown must go on
                logger.debug("SUMO (mesoscopic) close: %s", exc)
        self._stop_process(kill=False)
        self._vehicles = {}
        self._pending = set()
        self._running = {}
        self._held = set()
        self._sumo_ids = {}
        # The callback is the backend's: a closed model keeps it no longer.
        self._signal_states = None

    @property
    def time(self) -> float:
        """SUMO's clock, s."""
        return float(self._conn.simulation.getTime())

    # ------------------------------------------------------------------
    # The vehicles
    # ------------------------------------------------------------------

    def __contains__(self, vehicle_id: str) -> bool:
        return vehicle_id in self._vehicles

    def __len__(self) -> int:
        return len(self._vehicles)

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._vehicles))

    def has_link(self, link_id: str) -> bool:
        """Whether *link_id* is a road a vehicle may become mesoscopic on."""
        return link_id in self._links

    def link(self, link_id: str) -> MesoLink:
        """The road *link_id*."""
        return self._links[link_id]

    def vehicle(self, vehicle_id: str) -> MesoVehicle:
        """The vehicle *vehicle_id*; ``KeyError`` if the model has none."""
        return self._vehicles[vehicle_id]

    def held(self, vehicle_id: str) -> bool:
        """Whether *vehicle_id* is told to stand, and so out of SUMO."""
        return vehicle_id in self._held

    def add(
        self,
        vehicle_id: str,
        route: Sequence[str],
        *,
        now: float,
        offset_m: float = 0.0,
        max_speed: float = math.inf,
        length: float = 5.0,
        type_id: str = "",
        speed_cap: Optional[float] = None,
    ) -> MesoVehicle:
        """Put a vehicle on the first road of *route*, *offset_m* along it.

        Raises:
            ValueError: The route is empty, or starts on a road the model does
                not have, or the vehicle is in the model already, or SUMO
                refused it.
        """
        if vehicle_id in self._vehicles:
            raise ValueError(f"{vehicle_id} is in the mesoscopic model already")
        if not route or route[0] not in self._links:
            raise ValueError(f"{vehicle_id}: no mesoscopic road {list(route)[:1]}")
        link = self._links[route[0]]
        vehicle = MesoVehicle(
            id=vehicle_id,
            route=list(route),
            index=0,
            entered_s=now,
            start_m=min(max(offset_m, 0.0), link.length),
            exit_s=math.inf,
            max_speed=max_speed,
            length=length,
            type_id=type_id,
            speed_cap=speed_cap,
        )
        if self._stands(vehicle):
            self._held.add(vehicle_id)
        else:
            self._insert(vehicle)
        self._vehicles[vehicle_id] = vehicle
        return vehicle

    def remove(self, vehicle_id: str) -> Optional[MesoVehicle]:
        """Take *vehicle_id* out of the model; ``None`` if it was not in it."""
        vehicle = self._vehicles.pop(vehicle_id, None)
        if vehicle is None:
            return None
        self._take_out(vehicle_id)
        self._held.discard(vehicle_id)
        return vehicle

    def clear(self) -> None:
        """Take every vehicle out."""
        for vehicle_id in list(self._vehicles):
            self.remove(vehicle_id)

    # ------------------------------------------------------------------
    # Telling a vehicle what to do
    # ------------------------------------------------------------------

    def set_speed_cap(
        self, vehicle_id: str, speed: Optional[float], now: float
    ) -> None:
        """Hold *vehicle_id* to *speed* (m/s) from where it is now; ``None``
        lets it drive at the road's speed again."""
        vehicle = self._vehicles[vehicle_id]
        before = self._cap(vehicle)
        self._settle(vehicle, now)
        vehicle.speed_cap = speed
        if self._cap(vehicle) != before:
            self._reinsert(vehicle)

    def set_max_speed(self, vehicle_id: str, speed: float, now: float) -> None:
        """Give *vehicle_id* the top speed *speed* (m/s) from where it is now."""
        vehicle = self._vehicles[vehicle_id]
        before = self._cap(vehicle)
        self._settle(vehicle, now)
        vehicle.max_speed = speed
        if self._cap(vehicle) != before:
            self._reinsert(vehicle)

    def set_route(self, vehicle_id: str, route: Sequence[str]) -> None:
        """Drive *route* from now on; it starts with the road the vehicle is on."""
        vehicle = self._vehicles[vehicle_id]
        if not route or route[0] != vehicle.link:
            raise ValueError(
                f"{vehicle_id}: a new route must start on {vehicle.link} "
                f"(got {list(route)[:1]})"
            )
        if vehicle_id in self._sumo_ids:
            # The class the connection raises: importing libsumo replaces
            # traci.exceptions' with its own (#2637).
            from traci.connection import TraCIException  # noqa: PLC0415

            try:
                self._conn.vehicle.setRoute(self._sumo_ids[vehicle_id], list(route))
            except TraCIException as exc:
                raise ValueError(
                    f"{vehicle_id}: SUMO refused the route: {exc}"
                ) from exc
        vehicle.route = list(route)
        vehicle.index = 0

    # ------------------------------------------------------------------
    # Where a vehicle is
    # ------------------------------------------------------------------

    def position(self, vehicle_id: str, now: float) -> tuple[str, float]:
        """The road *vehicle_id* is on and how far along it, metres.

        SUMO's segment start, moved on at the vehicle's speed since it got
        there, up to the segment's end.  On a road outside the model's
        *links*, whose length it does not know, the segment has no end: the
        start moved on at the vehicle's speed.
        """
        vehicle = self._vehicles[vehicle_id]
        running = self._running.get(vehicle_id)
        if running is None:
            return vehicle.link, vehicle.start_m
        moved = running.speed * max(now - running.segment_entered_s, 0.0)
        end = self._segment_end(running)
        return running.road, max(min(running.segment_start_m + moved, end), 0.0)

    def speed(self, vehicle_id: str, now: float) -> float:  # noqa: ARG002 - the queue model's signature
        """How fast *vehicle_id* is going now, m/s, as SUMO has it."""
        running = self._running.get(vehicle_id)
        return running.speed if running is not None else 0.0

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------

    def step(self, now: float) -> list[MesoVehicle]:
        """Run SUMO up to the last of its steps at or before *now*; nothing
        when it is there already.

        Returns:
            The vehicles that reached the end of their route, which are out of
            the model now.
        """
        target = round(math.floor(now / self._step_s + 1e-9) * self._step_s, 9)
        if self._stepped_s >= target - 1e-9:
            return []
        conn = self._conn
        if not self._vehicles:
            # Nothing to follow: SUMO is only kept in time, and the signals
            # catch up (their diff, _copy_signals) when a vehicle is back.
            self._step_to(target)
            return []
        if self._junction_control and self._signal_states is not None:
            self._copy_signals(self._signal_states())
        previous = self._stepped_s
        self._step_to(target)
        # The class the connection raises: importing libsumo replaces
        # traci.exceptions' with its own (#2637).
        from traci.connection import TraCIException  # noqa: PLC0415

        ids = self._sumo_ids
        # No list of every vehicle: one in SUMO is subscribed to from the
        # step it departs, and one that has left is missing from the results.
        departed: list[str] = []
        gone: list[str] = []
        if self._pending:
            waiting = set(conn.simulation.getPendingVehicles())
            for vehicle_id in [i for i in self._pending if ids[i] not in waiting]:
                self._pending.discard(vehicle_id)
                try:
                    conn.vehicle.subscribe(
                        ids[vehicle_id],
                        (_VAR_ROAD_ID, _VAR_ROUTE_INDEX, _VAR_LANEPOSITION, _VAR_SPEED),
                    )
                except TraCIException:
                    gone.append(vehicle_id)  # in and out within the step
                    continue
                departed.append(vehicle_id)
        results = conn.vehicle.getAllSubscriptionResults()
        gone += [i for i in self._running if ids[i] not in results]
        arrived: list[MesoVehicle] = []
        for vehicle_id in gone:
            ids.pop(vehicle_id, None)
            self._pending.discard(vehicle_id)
            self._running.pop(vehicle_id, None)
            vehicle = self._vehicles.pop(vehicle_id, None)
            if vehicle is not None:
                vehicle.index = len(vehicle.route) - 1
                arrived.append(vehicle)
        for vehicle_id in [*self._running, *departed]:
            values = results.get(ids.get(vehicle_id, ""))
            vehicle = self._vehicles.get(vehicle_id)
            if not values or vehicle is None:
                continue
            road = str(values[_VAR_ROAD_ID])
            offset = float(values[_VAR_LANEPOSITION])
            speed = float(values[_VAR_SPEED])
            index = int(values[_VAR_ROUTE_INDEX])
            if 0 <= index < len(vehicle.route) and vehicle.route[index] == road:
                vehicle.index = index
            before = self._running.get(vehicle_id)
            if before is None:
                # SUMO puts a vehicle in at the start of the segment its
                # offset is in, at the end of the step it departs in: it
                # goes on from the offset it was given.
                entered = target
                if road == vehicle.link and offset <= vehicle.start_m and speed > 0.0:
                    entered = target - (vehicle.start_m - offset) / speed
                self._running[vehicle_id] = _Running(
                    road, offset, entered, speed, sumo_entered_s=target
                )
            elif before.road != road or abs(before.segment_start_m - offset) > 1e-6:
                # Some time within the step SUMO just took: when, by SUMO's
                # clock, it would have left the segment it was in at its
                # speed -- stamped at the step's end, a vehicle would fall up
                # to a step behind at every segment.
                entered = min(max(self._segment_left_s(before), previous), target)
                self._running[vehicle_id] = _Running(
                    road, offset, entered, speed, sumo_entered_s=entered
                )
            else:
                before.speed = speed
        return arrived

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _segment_end(self, running: _Running) -> float:
        """Where the segment *running* is in ends, metres along its road
        (``inf`` on a road outside the model's links)."""
        link = self._links.get(running.road)
        length = link.length if link is not None else math.inf
        segment = length / segment_count(length, self._segment_length_m)
        return min(running.segment_start_m + segment, length)

    def _segment_left_s(self, running: _Running) -> float:
        """When, by SUMO's clock, *running* reaches the end of its segment at
        its speed; ``inf`` when it stands, or never gets there."""
        if running.speed <= 0.0:
            return math.inf
        entered = running.sumo_entered_s
        if entered is None:
            entered = running.segment_entered_s
        return (
            entered
            + (self._segment_end(running) - running.segment_start_m) / running.speed
        )

    def _step_to(self, now: float) -> None:
        if self._stepped_s < now - 1e-9:
            self._conn.simulationStep(now)
            self._stepped_s = now

    @staticmethod
    def _cap(vehicle: MesoVehicle) -> float:
        speed = vehicle.max_speed
        if vehicle.speed_cap is not None:
            speed = min(speed, vehicle.speed_cap)
        return speed

    def _stands(self, vehicle: MesoVehicle) -> bool:
        return self._cap(vehicle) < _STANDING_MS

    def _insert(self, vehicle: MesoVehicle) -> None:
        """Add *vehicle* to SUMO, from its record's road and offset."""
        # The class the connection raises: importing libsumo replaces
        # traci.exceptions' with its own (#2637).
        from traci.connection import TraCIException  # noqa: PLC0415

        conn = self._conn
        route = vehicle.remaining_route
        link = self._links.get(route[0])
        offset = vehicle.start_m
        if link is not None:
            offset = min(offset, max(link.length - 0.1, 0.0))
        self._routes += 1
        sumo_id = f"{vehicle.id}@meso{self._routes}"
        try:
            type_id = self._type_of(vehicle)
            conn.route.add(sumo_id, route)
            conn.vehicle.add(
                sumo_id,
                sumo_id,
                typeID=type_id,
                departPos=f"{offset:.2f}",
                departSpeed="max",
            )
            cap = self._cap(vehicle)
            if math.isfinite(cap):
                conn.vehicle.setMaxSpeed(sumo_id, cap)
        except TraCIException as exc:
            try:
                conn.vehicle.remove(sumo_id)
            except TraCIException:
                pass
            raise ValueError(
                f"{vehicle.id}: SUMO (mesoscopic) refused it: {exc}"
            ) from exc
        vehicle.route = list(route)
        vehicle.index = 0
        self._sumo_ids[vehicle.id] = sumo_id
        self._pending.add(vehicle.id)

    def _type_of(self, vehicle: MesoVehicle) -> str:
        """A type of *vehicle*'s own type and length, shared by every vehicle
        of both: SUMO need not make each vehicle a type of its own."""
        base = vehicle.type_id if vehicle.type_id in self._types else "DEFAULT_VEHTYPE"
        type_id = f"{base}@{vehicle.length:.2f}m"
        if type_id not in self._types:
            self._conn.vehicletype.copy(base, type_id)
            self._conn.vehicletype.setLength(type_id, vehicle.length)
            self._types.add(type_id)
        return type_id

    def _take_out(self, vehicle_id: str) -> None:
        """Remove *vehicle_id* from SUMO, if it is there."""
        sumo_id = self._sumo_ids.pop(vehicle_id, None)
        self._pending.discard(vehicle_id)
        subscribed = self._running.pop(vehicle_id, None) is not None
        if sumo_id is None:
            return
        try:
            if subscribed:
                # Else SUMO keeps answering the subscription of a vehicle it
                # no longer has, with an error on its console each step.
                self._conn.vehicle.unsubscribe(sumo_id)
            self._conn.vehicle.remove(sumo_id)
        except Exception as exc:  # noqa: BLE001 - it may have arrived this step
            logger.debug("SUMO (mesoscopic): removing %s: %s", vehicle_id, exc)

    def _settle(self, vehicle: MesoVehicle, now: float) -> None:
        """Write where *vehicle* is now into its record."""
        if vehicle.id in self._held or vehicle.id not in self._running:
            return
        road, offset = self.position(vehicle.id, now)
        if road in vehicle.route[vehicle.index :]:
            vehicle.index = vehicle.route.index(road, vehicle.index)
        elif road in self._links:
            vehicle.route = [road, *vehicle.remaining_route]
            vehicle.index = 0
        vehicle.start_m = offset
        vehicle.entered_s = now

    def _reinsert(self, vehicle: MesoVehicle) -> None:
        """Put *vehicle* back into SUMO with its new speed, or hold it."""
        self._take_out(vehicle.id)
        if self._stands(vehicle):
            self._held.add(vehicle.id)
            return
        self._held.discard(vehicle.id)
        try:
            self._insert(vehicle)
        except ValueError as exc:
            # Not lost: held where it is until it is told something new.
            logger.debug("%s; held", exc)
            self._held.add(vehicle.id)

    def _copy_signals(self, states: Mapping[str, str]) -> None:
        """Set this SUMO's signals to *states* where they changed."""
        for tls, state in states.items():
            if self._pushed_signals.get(tls) == state:
                continue
            try:
                self._conn.trafficlight.setRedYellowGreenState(tls, state)
            except Exception as exc:  # noqa: BLE001 - one signal must not end the run
                logger.debug("SUMO (mesoscopic): signal %s: %s", tls, exc)
                continue
            self._pushed_signals[tls] = state


class MesoRoads:
    """The roads of a SUMO network a car may drive, for a backend whose
    vehicles are not in SUMO: the mesoscopic model's links, where a point is
    on them, where a place on them is, and routes on.

    Positions are in SUMO's frame (:mod:`.geometry` turns CARLA's into it):
    a vehicle's front bumper, as SUMO places a vehicle, and the edge offset
    along its road's rightmost lane a car may use -- the mesoscopic model has
    no lanes.  A place's height is its lane's, interpolated along the lane's
    3D shape: a network converted from OpenDRIVE keeps the road's elevation
    (:attr:`has_elevation` says whether this one has any).
    """

    def __init__(self, net: Any) -> None:
        """Index *net* (a ``sumolib.net.Net``)."""
        self._net = net
        self.links: dict[str, MesoLink] = {}
        #: Each road's rightmost lane a car may use: where a vehicle on it is.
        self._shapes: dict[str, list[tuple[float, float]]] = {}
        #: How far along :attr:`_shapes` each of its points is, m.
        self._cumulative: dict[str, list[float]] = {}
        #: The height of each point of :attr:`_shapes`, m.
        self._heights: dict[str, list[float]] = {}
        #: Whether any lane of the network has a height other than 0: a
        #: network without elevation (one from ``netgenerate``, or a flat
        #: map) puts every place at z = 0, which the caller had better look
        #: up in CARLA instead.
        self.has_elevation = False
        #: Every lane a car may use, as ``(edge, shape)``, and those near each
        #: cell of the plane, so a point is matched against a few.
        self._lanes: list[tuple[str, list[tuple[float, float]]]] = []
        self._cells: dict[tuple[int, int], list[int]] = {}
        for edge in net.getEdges():
            if edge.getFunction() != "" or not edge.allows("passenger"):
                continue
            lanes = [lane for lane in edge.getLanes() if lane.allows("passenger")]
            if not lanes:
                continue
            edge_id = str(edge.getID())
            self.links[edge_id] = MesoLink(
                edge_id, float(edge.getLength()), len(lanes), float(edge.getSpeed())
            )
            shape, heights = _shape(lanes[0])
            self._shapes[edge_id] = shape
            self._cumulative[edge_id] = cumulative_lengths(shape)
            self._heights[edge_id] = heights
            for lane in lanes:
                shape, heights = _shape(lane)
                if any(z != 0.0 for z in heights):
                    self.has_elevation = True
                self._index(edge_id, shape)

    def _index(self, edge_id: str, shape: list[tuple[float, float]]) -> None:
        index = len(self._lanes)
        self._lanes.append((edge_id, shape))
        xs = [p[0] for p in shape]
        ys = [p[1] for p in shape]
        r = LOCATE_RADIUS_M
        for i in range(_cell(min(xs) - r), _cell(max(xs) + r) + 1):
            for j in range(_cell(min(ys) - r), _cell(max(ys) + r) + 1):
                self._cells.setdefault((i, j), []).append(index)

    def locate(
        self, x: float, y: float, heading_deg: float
    ) -> Optional[tuple[str, float]]:
        """The road a vehicle at SUMO's ``(x, y)``, heading *heading_deg*
        (SUMO's angle: clockwise from north), is on, and how far along it;
        ``None`` in a junction or off every road, or facing against it."""
        import sumolib  # noqa: PLC0415

        geom = sumolib.geomhelper
        best: Optional[tuple[float, str, float]] = None
        for index in self._cells.get((_cell(x), _cell(y)), ()):
            edge_id, shape = self._lanes[index]
            distance = float(geom.distancePointToPolygon((x, y), shape))
            if distance > LOCATE_RADIUS_M or (best is not None and distance >= best[0]):
                continue
            offset = float(
                geom.polygonOffsetWithMinimumDistanceToPoint((x, y), shape, False)
            )
            # Just short of the end, where sumolib has a rotation (it answers
            # None at the end itself, where a point past the lane projects).
            along = min(offset, max(geom.polyLength(shape) - 1e-6, 0.0))
            rotation = geom.rotationAtShapeOffset(shape, along)
            if rotation is None:
                continue
            angle = 90.0 - math.degrees(rotation)
            if _angle_between(angle, heading_deg) > LOCATE_HEADING_DEG:
                continue
            best = (distance, edge_id, offset)
        if best is None:
            return None
        _distance, edge_id, offset = best
        length = self.links[edge_id].length
        return edge_id, min(max(offset, 0.0), max(length - 0.1, 0.0))

    def pose(self, edge_id: str, offset: float) -> Pose2D:
        """Where *offset* metres along *edge_id* is, in SUMO's frame, facing
        along the road (SUMO's angle), at the lane's height there (0 on a
        network without elevation).  On the shape, whose length is not quite
        the edge's."""
        x, y, z, angle = shape_pose(
            self._shapes[edge_id],
            self._cumulative[edge_id],
            self._heights[edge_id],
            offset,
        )
        return Pose2D(x, y, z, angle)

    def route_on(
        self, route: list[str], rng: random.Random, edges: int = ROUTE_EDGES
    ) -> list[str]:
        """*route* extended by up to *edges* roads a car may drive, each taken
        at random where a road branches; shorter at a dead end."""
        route = list(route)
        for _ in range(edges):
            outgoing = sorted(
                str(to_edge.getID())
                for to_edge in self._net.getEdge(route[-1]).getOutgoing()
                if str(to_edge.getID()) in self.links
            )
            if not outgoing:
                break
            route.append(rng.choice(outgoing))
        return route


def meso_step_length(step_length: float, step_interval_s: float) -> float:
    """The mesoscopic SUMO's step, s: *step_interval_s* rounded to a whole
    number of *step_length* (the microscopic step, which the times it is
    stepped to are multiples of), at least one."""
    steps = max(int(round(max(step_interval_s, 0.0) / step_length)), 1)
    return round(steps * step_length, 9)


def _shape(lane: Any) -> tuple[list[tuple[float, float]], list[float]]:
    """*lane*'s shape across the ground, and the height of each point: z as
    the network has it (sumolib reads a missing one as 0)."""
    points = lane.getShape3D()
    return (
        [(float(p[0]), float(p[1])) for p in points],
        [float(p[2]) if len(p) > 2 else 0.0 for p in points],
    )


def _cell(value: float) -> int:
    return int(math.floor(value / _CELL_M))


# ----------------------------------------------------------------------
# SUMO as a process of its own
# ----------------------------------------------------------------------

_Connection = TypeVar("_Connection")


def start_sumo(
    cmd: Sequence[str],
    connect: Callable[[int, "subprocess.Popen[bytes]"], _Connection],
    *,
    what: str = "",
    stdout: Any = subprocess.DEVNULL,
) -> tuple[_Connection, "subprocess.Popen[bytes]", IO[bytes]]:
    """Start SUMO (*cmd*) on a free port and connect to it with *connect*.

    *connect* is called with the port and the process, once per try (it
    tries once itself: ``numRetries=0``), until it answers, SUMO exits or
    :data:`_CONNECT_TIMEOUT_S` passes.  Unlike ``traci.start``, which
    launches a new SUMO for each of its tries and leaves them running, this
    starts one SUMO, and kills and reaps it on any failure; *connect* undoes
    whatever a failed try of its own left behind (a registered label).  Only
    a SUMO that exits because its port was taken before it bound it is
    started again, on another port (up to :data:`_PORT_TRIES` in all).

    Returns:
        What *connect* answered, SUMO's process and its standard error (a
        file, not a pipe nobody drains during the run, which would block
        SUMO once full); hand the last two to :func:`stop_sumo`.

    Raises:
        TrafficBackendError: If SUMO exits, does not listen in time or the
            connection fails, with the tail of SUMO's standard error.
    """
    deadline = time.monotonic() + _CONNECT_TIMEOUT_S
    for launch in range(1, _PORT_TRIES + 1):
        try:
            return _launch_sumo(cmd, connect, what, stdout, deadline)
        except _PortTaken as exc:
            # Something took the free port before SUMO bound it: a new port,
            # as traci.start would, but never more than one SUMO at a time.
            if launch == _PORT_TRIES:
                raise
            logger.debug("SUMO%s: %s; trying another port", what, exc)
    raise AssertionError("unreachable")  # pragma: no cover


class _PortTaken(TrafficBackendError):
    """SUMO exited at once because its TraCI port was taken meanwhile."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


def _launch_sumo(
    cmd: Sequence[str],
    connect: Callable[[int, "subprocess.Popen[bytes]"], _Connection],
    what: str,
    stdout: Any,
    deadline: float,
) -> tuple[_Connection, "subprocess.Popen[bytes]", IO[bytes]]:
    """One SUMO of :func:`start_sumo`, on a port of its own."""
    from traci.exceptions import FatalTraCIError, TraCIException  # noqa: PLC0415

    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        port = int(probe.getsockname()[1])
    stderr = tempfile.TemporaryFile()  # noqa: SIM115 - closed by stop_sumo()
    try:
        process = subprocess.Popen(  # noqa: S603 - SUMO's own binary
            [*cmd, "--remote-port", str(port)],
            stdout=stdout,
            stderr=stderr,
        )
    except BaseException as exc:
        stderr.close()
        if isinstance(exc, OSError):
            raise TrafficBackendError(f"SUMO{what} did not start: {exc}") from exc
        raise
    timeout_s = _CONNECT_TIMEOUT_S
    try:
        while True:
            if process.poll() is not None:
                tail = _stderr_tail(stderr)
                if _PORT_IN_USE in tail:
                    raise _PortTaken(f"SUMO{what} did not start: {tail}")
                raise TrafficBackendError(f"SUMO{what} did not start: {tail}")
            try:
                return connect(port, process), process, stderr
            except Exception as exc:  # noqa: BLE001 - narrowed just below
                if not _refused(exc, (FatalTraCIError, TraCIException, OSError)):
                    raise
                if time.monotonic() > deadline:
                    raise TrafficBackendError(
                        f"SUMO{what} did not listen for TraCI within "
                        f"{timeout_s:g} s{_tail_suffix(stderr)}"
                    ) from None
                time.sleep(0.02)
    except BaseException as exc:
        # Killed and reaped, so no SUMO and no zombie outlives the error.
        stop_sumo(process, None, kill=True, what=what)
        tail = _tail_suffix(stderr)
        stderr.close()
        if isinstance(exc, Exception) and not isinstance(exc, TrafficBackendError):
            raise TrafficBackendError(f"SUMO{what} did not start: {exc}{tail}") from exc
        raise


def drop_traci_connection(traci: Any, label: str) -> None:
    """Close *traci*'s connection *label*, if one is registered, and make sure
    it is no longer, even when SUMO broke the socket mid-handshake: what a
    :func:`start_sumo` *connect* undoes when a try of its own fails."""
    try:
        conn = traci.getConnection(label)
    except Exception:  # noqa: BLE001 - none registered
        return
    try:
        conn.close(False)
    except Exception as exc:  # noqa: BLE001 - the socket is gone
        logger.debug("SUMO close after a failed start: %s", exc)
        # Without its socket, close() only unregisters the connection.
        sock = getattr(conn, "_socket", None)
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
            conn._socket = None
        try:
            conn.close(False)
        except Exception as again:  # noqa: BLE001 - nothing more to do
            logger.debug("SUMO connection %r stays registered: %s", label, again)


def stop_sumo(
    process: Optional["subprocess.Popen[bytes]"],
    stderr: Optional[IO[bytes]],
    *,
    kill: bool,
    what: str = "",
) -> None:
    """Stop SUMO's *process* -- waiting for it to exit unless *kill*, and
    killing it if it does not -- reap it, and close its *stderr*."""
    if process is not None:
        try:
            if kill:
                process.kill()
            process.wait(timeout=_EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=_EXIT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "SUMO%s (pid %s) did not exit when killed", what, process.pid
                )
    if stderr is not None:
        stderr.close()


def _refused(exc: Exception, errors: tuple[type[BaseException], ...]) -> bool:
    """Whether *exc* is TraCI failing to connect, to be tried again.

    By name too: importing libsumo replaces ``traci.exceptions.TraCIException``
    with its own class, while traci's connection code still raises the one it
    imported, so the class alone misses it.
    """
    return isinstance(exc, errors) or type(exc).__name__ in (
        "TraCIException",
        "FatalTraCIError",
    )


def _stderr_tail(stderr: IO[bytes]) -> str:
    """The end of what SUMO has written to its standard error so far."""
    try:
        stderr.seek(0)
        text = stderr.read().decode(errors="replace").strip()
    except (OSError, ValueError):
        return ""
    if len(text) > _STDERR_TAIL_CHARS:
        return "..." + text[-_STDERR_TAIL_CHARS:]
    return text


def _tail_suffix(stderr: IO[bytes]) -> str:
    """``": <tail>"`` of SUMO's standard error, or nothing when it is empty."""
    tail = _stderr_tail(stderr)
    return f": {tail}" if tail else ""
