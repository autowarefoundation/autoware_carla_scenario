"""A mesoscopic traffic model a backend can run its far traffic on.

The model is the queue model of SUMO's own mesoscopic simulation (Eissfeldt's,
as in ``sumo --mesosim``), cut down to what far traffic needs: a road is a
queue, a vehicle that enters it may leave it once it has driven its length at
the road's speed (or its own, or the speed it was told to keep), and then only

* first in, first out,
* one per ``headway_s / lanes`` seconds at most -- the road's capacity; on
  a slow road the ones queued behind drive up from where they stood, slower
  than that (#3188),
* when the road it goes on to is not full -- ``lanes * length / jam_spacing_m``
  vehicles -- so a queue spills back road by road, and
* when the junction lets it through (an optional *gate*: a red light).

What is left out is everything about lanes: no lane changes, no overtaking
within a road -- a vehicle is held a jam spacing behind the one ``lanes``
places ahead of it in the queue (the lanes are only the queue's order), so a
faster one catches a slower one up and follows it -- and no car-following
beyond that.  Nobody sees a mesoscopic vehicle, so none of that shows; what
does show, when it comes back, is when it arrives and how long the queue it
arrives in is, and those the model keeps.

A step costs a look at the vehicle at the head of every road that has one,
not a look at every vehicle: a road whose head is still driving costs one
comparison, one whose head leaves a pass over its queue (the ones it held
drive on from where they stand).  Nothing here knows a simulator.  A backend builds the roads from
its own network (:class:`MesoLink`), moves a vehicle in when it becomes
mesoscopic (:meth:`MesoscopicTraffic.add`), reads where it is to decide when to
bring it back (:meth:`MesoscopicTraffic.position`), and takes it out again
(:meth:`MesoscopicTraffic.remove`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterator, Mapping, Optional, Sequence

__all__ = ["MesoLink", "MesoVehicle", "MesoscopicTraffic"]

#: A speed slower than this is a vehicle told to stand, m/s.
_STANDING_MS = 0.01


@dataclass(frozen=True)
class MesoLink:
    """A road of the mesoscopic model: one direction of travel.

    Attributes:
        id: The backend's name for it (a SUMO edge id, say).
        length: Metres.
        lanes: Lanes the model's vehicles may use; at least one.
        speed: The speed limit, m/s.
    """

    id: str
    length: float
    lanes: int
    speed: float


@dataclass
class MesoVehicle:
    """A vehicle the mesoscopic model holds.

    Attributes:
        id: The backend's name for it.
        route: The roads it drives, in order.
        index: Which of *route* it is on.
        entered_s: When it entered the road (or was put on it, or last told
            a new speed), simulated seconds.
        start_m: How far along the road it was then.
        exit_s: The earliest it may leave the road: when it reaches its end.
        max_speed: Its own top speed, m/s.
        length: Metres, for a backend bringing it back.
        type_id: The backend's vehicle type, for the same.
        speed_cap: The speed it was told to keep, m/s; ``None`` for none.
    """

    id: str
    route: list[str]
    index: int
    entered_s: float
    start_m: float
    exit_s: float
    max_speed: float
    length: float = 5.0
    type_id: str = ""
    speed_cap: Optional[float] = None

    @property
    def link(self) -> str:
        """The road it is on."""
        return self.route[self.index]

    @property
    def remaining_route(self) -> list[str]:
        """The roads it has still to drive, the one it is on first."""
        return self.route[self.index :]


@dataclass
class _Queue:
    """The vehicles on one road, the one nearest its end first."""

    vehicles: list[str] = field(default_factory=list)
    #: When the next vehicle may leave: the road's capacity.
    next_exit_s: float = -math.inf


class MesoscopicTraffic:
    """Vehicles as queues on roads; see the module docstring.

    Args:
        links: Every road a vehicle may drive, by id.  A vehicle whose route
            goes on to a road not here arrives where that road starts.
        headway_s: Time gap between two vehicles leaving a road, per lane.
        jam_spacing_m: Road length one vehicle takes up in a queue.
        gate: ``gate(from_link, to_link)`` -- whether a vehicle may cross from
            one road to the next now; ``None`` lets every one through.
    """

    # Declared for the static check (docs/typecheck.md); to Python it is a
    # bare annotation.
    _links: dict[str, MesoLink]
    _headway_s: float
    _jam_spacing_m: float
    _gate: Optional[Callable[[str, str], bool]]
    _vehicles: dict[str, MesoVehicle]
    _queues: dict[str, _Queue]
    _version: int
    _now: float
    _places: dict[str, tuple[int, float, list[float], list[float]]]

    def __init__(
        self,
        links: Mapping[str, MesoLink],
        *,
        headway_s: float = 1.5,
        jam_spacing_m: float = 7.5,
        gate: Optional[Callable[[str, str], bool]] = None,
    ) -> None:
        self._links = dict(links)
        self._headway_s = headway_s
        self._jam_spacing_m = jam_spacing_m
        self._gate = gate
        self._vehicles: dict[str, MesoVehicle] = {}
        self._queues: dict[str, _Queue] = {}
        # Every road's positions and speeds for one ``now`` (_queue_state()),
        # good while nothing has changed since: _version counts the changes.
        self._version = 0
        # The latest time the model was told (remove() is told none).
        self._now = -math.inf
        self._places: dict[str, tuple[int, float, list[float], list[float]]] = {}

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
        """Whether *link_id* is a road of the model."""
        return link_id in self._links

    def link(self, link_id: str) -> MesoLink:
        """The road *link_id*."""
        return self._links[link_id]

    def vehicle(self, vehicle_id: str) -> MesoVehicle:
        """The vehicle *vehicle_id*; ``KeyError`` if the model has none.

        To read: the model keeps where its vehicles are for the time last
        asked about, so a field written here is not seen until something
        else changes; tell a vehicle what to do with the ``set_*`` methods.
        """
        return self._vehicles[vehicle_id]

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

        It takes its place in that road's queue by the distance it has still
        to drive, nearest the end first, as :meth:`position` and :meth:`step`
        read the queue: ahead of every vehicle that has further to drive,
        behind the rest -- and behind one with as far to drive, so a vehicle
        put at the start of a road joins its back, and of several put at one
        offset the first is first out.  Its own distance is *offset_m*;
        another's is where it would be driving freely, but no further than a
        jam spacing ahead of where :meth:`position` reports it now: one held
        back by the queue fills the gap up to the one ahead of it, and no
        more.  Put at the back whatever its offset, a vehicle near the road's
        end was held behind ones physically behind it, reported standing, and
        could leave only after them (#2283); compared with where the others
        would be driving freely alone -- the road's end, for every one in a
        jam -- one put into a jam still went to its back (#2928).

        No vehicle moves back for it, and it is not moved back from
        *offset_m* either: the others drive on from where they are, as after
        :meth:`remove`, and one held a jam spacing behind a vehicle ahead of
        it in the queue that is behind where it stands waits there instead.
        Held behind whichever vehicle ended up ``lanes`` places ahead, one
        standing a little behind the new one was pushed a jam spacing behind
        it, and the new one behind the one ahead of it.

        Raises:
            ValueError: The route is empty, or starts on a road the model does
                not have, or the vehicle is in the model already.
        """
        if vehicle_id in self._vehicles:
            raise ValueError(f"{vehicle_id} is in the mesoscopic model already")
        self._now = max(self._now, now)
        if not route or route[0] not in self._links:
            raise ValueError(f"{vehicle_id}: no mesoscopic road {list(route)[:1]}")
        link = self._links[route[0]]
        vehicle = MesoVehicle(
            id=vehicle_id,
            route=list(route),
            index=0,
            entered_s=now,
            start_m=min(max(offset_m, 0.0), link.length),
            exit_s=now,
            max_speed=max_speed,
            length=length,
            type_id=type_id,
            speed_cap=speed_cap,
        )
        vehicle.exit_s = self._exit_time(vehicle, link, now)
        queue = self._queue(link.id).vehicles
        offsets = self._queue_state(link, now)[0]
        place = len(queue)
        for index, offset in enumerate(offsets):
            free = self._free_offset(self._vehicles[queue[index]], link, now)
            if min(free, offset + self._jam_spacing_m) < vehicle.start_m:
                place = index
                break
        # Where the others are now is where they drive on from: the queue
        # holds each behind another vehicle from here on.
        self._release_held(link.id)
        self._vehicles[vehicle_id] = vehicle
        queue.insert(place, vehicle_id)
        self._version += 1
        return vehicle

    def remove(self, vehicle_id: str) -> Optional[MesoVehicle]:
        """Take *vehicle_id* out of the model; ``None`` if it was not in it.

        The vehicles it held back drive on from where they are, at the
        latest time the model was told: left with where they would be
        driving freely, a follower jumped to the road's end and left it on
        the next step (#2928).  None moves back either: a vehicle now held
        behind one that is behind it waits where it is until there is room;
        on a road of several lanes a follower, held by whichever vehicle had
        moved up to ``lanes`` places ahead, went back up to the road's
        length.
        """
        if vehicle_id not in self._vehicles:
            return None
        self._release_held(self._vehicles[vehicle_id].link)
        vehicle = self._vehicles.pop(vehicle_id)
        queue = self._queues.get(vehicle.link)
        if queue is not None and vehicle_id in queue.vehicles:
            queue.vehicles.remove(vehicle_id)
        self._version += 1
        return vehicle

    def clear(self) -> None:
        """Take every vehicle out."""
        self._vehicles = {}
        self._queues = {}
        self._places = {}
        self._version += 1

    def close(self) -> None:
        """Nothing to stop: the model is in-process.  As SUMO's mesoscopic
        model's, so a backend closes either alike."""
        self.clear()

    # ------------------------------------------------------------------
    # Telling a vehicle what to do
    # ------------------------------------------------------------------

    def set_speed_cap(
        self, vehicle_id: str, speed: Optional[float], now: float
    ) -> None:
        """Hold *vehicle_id* to *speed* (m/s) from where it is now; ``None``
        lets it drive at the road's speed again."""
        self._now = max(self._now, now)
        vehicle = self._vehicles[vehicle_id]
        link = self._links[vehicle.link]
        vehicle.start_m = self.position(vehicle_id, now)[1]
        vehicle.entered_s = now
        vehicle.speed_cap = speed
        vehicle.exit_s = self._exit_time(vehicle, link, now)
        self._version += 1

    def set_max_speed(self, vehicle_id: str, speed: float, now: float) -> None:
        """Give *vehicle_id* the top speed *speed* (m/s) from where it is
        now -- one that held it down, the visibility's, has changed."""
        self._now = max(self._now, now)
        vehicle = self._vehicles[vehicle_id]
        link = self._links[vehicle.link]
        vehicle.start_m = self.position(vehicle_id, now)[1]
        vehicle.entered_s = now
        vehicle.max_speed = speed
        vehicle.exit_s = self._exit_time(vehicle, link, now)
        self._version += 1

    def set_route(self, vehicle_id: str, route: Sequence[str]) -> None:
        """Drive *route* from now on; it starts with the road the vehicle is on."""
        vehicle = self._vehicles[vehicle_id]
        if not route or route[0] != vehicle.link:
            raise ValueError(
                f"{vehicle_id}: a new route must start on {vehicle.link} "
                f"(got {list(route)[:1]})"
            )
        vehicle.route = list(route)
        vehicle.index = 0

    # ------------------------------------------------------------------
    # Where a vehicle is
    # ------------------------------------------------------------------

    def position(self, vehicle_id: str, now: float) -> tuple[str, float]:
        """The road *vehicle_id* is on and how far along it, metres.

        Where it would be driving freely, but no further forward than its
        place in the queue: the first ``lanes`` vehicles of a road's queue
        at most at its end, every other at least a jam spacing behind the one
        ``lanes`` places ahead of it -- but never behind where it was last
        put or released (:meth:`add`, :meth:`remove`), so a vehicle never
        moves back.  Held only by its index -- the n-th
        ``n // lanes`` jam spacings short of the end --, a faster vehicle
        drove past a slower one it was queued behind (#2928).
        """
        self._now = max(self._now, now)
        vehicle = self._vehicles[vehicle_id]
        link = self._links[vehicle.link]
        index = self._queue(link.id).vehicles.index(vehicle_id)
        return link.id, self._queue_state(link, now)[0][index]

    def speed(self, vehicle_id: str, now: float) -> float:
        """How fast *vehicle_id* is going now, m/s: its free speed while it
        drives, the speed of the one ahead holding it back while that one
        does, nothing once it waits in a queue, at the road's end or at its
        start behind one just ahead of it."""
        self._now = max(self._now, now)
        vehicle = self._vehicles[vehicle_id]
        link = self._links[vehicle.link]
        index = self._queue(link.id).vehicles.index(vehicle_id)
        return self._queue_state(link, now)[1][index]

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------

    def step(self, now: float) -> list[MesoVehicle]:
        """Move every vehicle that may leave its road by *now* on to the next.

        Returns:
            The vehicles that reached the end of their route, which are out of
            the model now.
        """
        self._now = max(self._now, now)
        arrived: list[MesoVehicle] = []
        for link_id in [k for k, q in self._queues.items() if q.vehicles]:
            link = self._links[link_id]
            queue = self._queues[link_id]
            while queue.vehicles:
                vehicle = self._vehicles[queue.vehicles[0]]
                if now < vehicle.exit_s or now < queue.next_exit_s:
                    break
                if vehicle.index + 1 >= len(vehicle.route) or not self.has_link(
                    vehicle.route[vehicle.index + 1]
                ):
                    # The ones it held back drive on from where they are, as
                    # when it is removed (#2928, #3188).
                    self._release_held(link_id)
                    queue.vehicles.pop(0)
                    del self._vehicles[vehicle.id]
                    self._version += 1
                    arrived.append(vehicle)
                    continue
                to_link = self._links[vehicle.route[vehicle.index + 1]]
                if self._gate is not None and not self._gate(link_id, to_link.id):
                    break
                if len(self._queue(to_link.id).vehicles) >= self._capacity(to_link):
                    break
                self._release_held(link_id)
                queue.vehicles.pop(0)
                queue.next_exit_s = now + self._headway_s / max(link.lanes, 1)
                vehicle.index += 1
                vehicle.entered_s = now
                vehicle.start_m = 0.0
                vehicle.exit_s = self._exit_time(vehicle, to_link, now)
                self._version += 1
                # At the road's start, so at the back of its queue: every
                # vehicle on it is at least as far along (add() keeps the
                # queue in that order too).
                self._queue(to_link.id).vehicles.append(vehicle.id)
        return arrived

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _queue(self, link_id: str) -> _Queue:
        queue = self._queues.get(link_id)
        if queue is None:
            queue = _Queue()
            self._queues[link_id] = queue
        return queue

    def _queue_state(
        self, link: MesoLink, now: float
    ) -> tuple[list[float], list[float]]:
        """Where every vehicle of *link*'s queue is at *now*, and how fast it
        goes, in the queue's order (:meth:`position`, :meth:`speed`).

        Worked out head first, each from the one ``lanes`` places ahead of
        it, so a road costs one pass, and kept for the next caller asking
        about the same *now* until anything changes: a backend reads every
        vehicle each tick.  A vehicle is held no further back than where it
        was put or released (its ``start_m``, which :meth:`_release_held`
        moves up to where it is whenever the queue changes): one whose limit
        is behind that stands there.
        """
        cached = self._places.get(link.id)
        if cached is not None and cached[0] == self._version and cached[1] == now:
            return cached[2], cached[3]
        lanes = max(link.lanes, 1)
        offsets: list[float] = []
        speeds: list[float] = []
        for index, vehicle_id in enumerate(self._queue(link.id).vehicles):
            vehicle = self._vehicles[vehicle_id]
            free = self._free_offset(vehicle, link, now)
            own = self._free_speed(vehicle, link)
            if index < lanes:
                limit = link.length
                ahead = 0.0
            else:
                limit = offsets[index - lanes] - self._jam_spacing_m
                ahead = speeds[index - lanes]
            if free > limit and limit < vehicle.start_m:
                # Held behind one that is behind it -- the queue changed
                # under it (add(), remove()): it waits where it is.
                offsets.append(vehicle.start_m)
                speeds.append(0.0)
            elif free > limit:
                # Held back by the one ahead, whose speed it goes at -- but
                # one with no room left on the road stands at its start.
                offsets.append(max(limit, 0.0))
                speeds.append(min(ahead, own) if limit > 0.0 else 0.0)
            elif index >= lanes and free >= limit - 1e-9:
                # Just at its limit -- as one released where it was held is
                # (add(), remove()) --: it goes no faster than the one ahead.
                offsets.append(max(free, 0.0))
                if now >= vehicle.exit_s or limit <= 0.0:
                    speeds.append(0.0)
                else:
                    speeds.append(min(ahead, own))
            else:
                offsets.append(max(free, 0.0))
                speeds.append(0.0 if now >= vehicle.exit_s else own)
        self._places[link.id] = (self._version, now, offsets, speeds)
        return offsets, speeds

    def _release_held(self, link_id: str) -> None:
        """Let every vehicle of *link_id*'s queue held back by the one ahead
        drive on from where it is now, as if put there now; and have every
        other one start from where it is now too, driving on as it did, so
        that none is held behind that (:meth:`_queue_state`) once the queue
        changes."""
        link = self._links[link_id]
        now = self._now
        if not math.isfinite(now):
            return
        offsets = self._queue_state(link, now)[0]
        for index, vehicle_id in enumerate(list(self._queue(link_id).vehicles)):
            vehicle = self._vehicles[vehicle_id]
            if now < vehicle.entered_s:
                continue
            if offsets[index] < self._free_offset(vehicle, link, now) - 1e-9:
                vehicle.start_m = offsets[index]
                vehicle.entered_s = now
                vehicle.exit_s = self._exit_time(vehicle, link, now)
            else:
                # Driving freely: the same course from a later start.
                vehicle.start_m = offsets[index]
                vehicle.entered_s = now
        self._version += 1

    def _capacity(self, link: MesoLink) -> int:
        """How many vehicles *link* holds; at least one, so none is closed."""
        return max(int(link.lanes * link.length / self._jam_spacing_m), 1)

    @staticmethod
    def _free_speed(vehicle: MesoVehicle, link: MesoLink) -> float:
        speed = min(link.speed, vehicle.max_speed)
        if vehicle.speed_cap is not None:
            speed = min(speed, vehicle.speed_cap)
        return max(speed, 0.0)

    def _free_offset(self, vehicle: MesoVehicle, link: MesoLink, now: float) -> float:
        """How far along *link* *vehicle* would be at *now* driving freely,
        whatever its place in the queue; no further than the road's end."""
        speed = self._free_speed(vehicle, link)
        free = vehicle.start_m + speed * max(now - vehicle.entered_s, 0.0)
        return min(free, link.length)

    def _exit_time(self, vehicle: MesoVehicle, link: MesoLink, now: float) -> float:
        speed = self._free_speed(vehicle, link)
        if speed < _STANDING_MS:
            return math.inf
        return now + max(link.length - vehicle.start_m, 0.0) / speed
