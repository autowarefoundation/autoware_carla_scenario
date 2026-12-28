"""A walker's velocity, measured from where it stands.

CARLA's walker controller (``controller.ai.walker``) moves its walker by
placing it, not by driving it, so ``get_velocity()`` reads 0 for a walker
walking on its controller.  :class:`WalkerVelocities` measures a walker's
velocity instead from where it stood when last asked and how much time has
passed since: everything that reads how fast a walker goes -- the speed
conditions, the pedestrian measures, a walker watching for a threat -- reads
it through one, and every other actor keeps what CARLA reports.

Each reader keeps its own :class:`WalkerVelocities` (a condition its own, the
measures theirs), so what one asks does not change what another measures,
and clears it when its run ends (a condition also when it is reset, as a
repeating action resets its *until* for each of its runs: a walker read
before the action stood by is not measured across that wait).  A clock that
has gone back -- a new run -- starts over too, and so does a walker teleported
(put where its walk starts, brought in from under the map): that is no walk to
measure.

A reader made ``consecutive`` -- every condition that reads a walker's
velocity -- also starts a walker over where it was last read more than a
tick ago (:data:`GAP_TICKS` of the reader's tick, the shortest time it has
seen between two reads): a condition does not read its walker on the ticks
it is absent, hidden under the map or its guards do not hold, and the move
across those ticks is an average over the gap, not a speed (#4359).  Such
a walker is not known yet until it is read again on the next tick, as the
adversity scene measures a walker afresh after ticks with no scene (#4128).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ..utils.clearance import HIDDEN_BELOW_M
from .vector import Vector3

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = [
    "GAP_TICKS",
    "HIDDEN_BELOW_M",
    "TELEPORT_MPS",
    "WalkerVelocities",
    "is_walker",
    "simulated_seconds",
    "world_seconds",
]


def is_walker(actor: "carla.Actor") -> bool:
    """Whether *actor* is a walker (``walker.*``)."""
    return str(actor.type_id).startswith("walker.")


def world_seconds(world: "carla.World") -> float:
    """*world*'s simulated time (s), read from its snapshot; what fails to
    read it raises (:func:`simulated_seconds` answers ``None`` instead)."""
    return float(world.get_snapshot().timestamp.elapsed_seconds)


def simulated_seconds(world: "carla.World") -> Optional[float]:
    """*world*'s simulated time (s), or ``None`` where it does not say."""
    try:
        return world_seconds(world)
    except Exception:
        return None


#: Faster than this (m/s) no walker walks: a move that fast between two reads
#: is a teleport (put where its walk starts, brought in), not a walk.
TELEPORT_MPS: float = 15.0
#: Slower than this (m/s) a walker reports standing (see :meth:`velocity`).
_STILL_MPS: float = 1e-6
#: A ``consecutive`` reader's walker last read longer ago than this many of
#: the reader's ticks was skipped since: it starts over (#4359).  Half a tick
#: of slack for a clock's rounding, as the adversity scene allows its frames
#: (#4128).
GAP_TICKS: float = 1.5


class WalkerVelocities:
    """Walkers' velocities, each measured from where it stood when last
    asked.

    The first time a walker is asked about, again once the clock has gone
    back (a new run), and where it has been teleported since (moved faster
    than :data:`TELEPORT_MPS`, or out of the world below
    :data:`HIDDEN_BELOW_M`), there is nothing to measure from: it reads what
    CARLA reports.  Asked again at the same time, the same as before.

    Args:
        consecutive: Measure a walker only across consecutive ticks: one last
            read more than :data:`GAP_TICKS` of this reader's tick ago (the
            shortest time between two of its reads, learnt from the second
            read on) has nothing to measure from either (:meth:`spans_gap`).
            For a reader that skips ticks -- a condition is not read while
            its entity is absent or hidden (#4359).  A reader that reads on
            a cadence of its own (a recorder, the renderer) leaves it off and
            measures across however long it waited.
    """

    #: Each walker's last place and the velocity read there, by actor id:
    #: ``(elapsed, x, y, z, vx, vy, vz, measured)``, *measured* whether the
    #: velocity was measured rather than reported.
    _placed: dict[int, tuple[float, float, float, float, float, float, float, bool]]
    #: Whether a walker is measured only across consecutive ticks.
    _consecutive: bool
    #: The time of this reader's last read (any walker's), and its tick: the
    #: shortest time it has seen between two reads (``None`` until then).
    _last_read: Optional[float]
    _tick: Optional[float]

    def __init__(self, *, consecutive: bool = False) -> None:
        self._placed = {}
        self._consecutive = bool(consecutive)
        self._last_read = None
        self._tick = None

    def clear(self) -> None:
        """Forget every walker, and the reader's tick (a run ended)."""
        self._placed.clear()
        self._last_read = None
        self._tick = None

    def spans_gap(self, span: float) -> bool:
        """Whether *span* (s) since a walker's last read is longer than this
        ``consecutive`` reader's tick allows (:data:`GAP_TICKS`): the reader
        skipped the walker meanwhile, and what it read then is no tick
        before.  Always ``False`` for a reader that is not ``consecutive``,
        and before its tick is known."""
        if not self._consecutive or self._tick is None:
            return False
        tick: float = self._tick
        return span > GAP_TICKS * tick

    def _clock(self, now: float) -> None:
        """Learn this reader's tick from a read at *now*."""
        if self._last_read is not None:
            last: float = self._last_read
            if now < last:
                # The clock went back (a new run): its tick is learnt afresh.
                self._tick = None
            elif now > last:
                step = now - last
                if self._tick is None or step < self._tick:
                    self._tick = step
        self._last_read = now

    def forget(self, actor_id: int) -> None:
        """Forget walker *actor_id* (it is gone)."""
        self._placed.pop(int(actor_id), None)

    def _read(
        self,
        walker: "carla.Actor",
        elapsed: Optional[float],
        location: Optional["carla.Location"],
    ) -> tuple[Vector3, bool]:
        """*walker*'s velocity, and whether it was measured (else reported)."""
        reported = Vector3.from_carla_vector3d(walker.get_velocity())
        if elapsed is None:
            return reported, False
        now: float = elapsed
        if self._consecutive:
            self._clock(now)
        if location is None:
            location = walker.get_location()
        key = int(walker.id)
        velocity = reported
        measured = False
        if key in self._placed:
            when, x, y, z, vx, vy, vz, was = self._placed[key]
            span = now - when
            if span == 0.0:
                # Asked again at the same time.
                return Vector3(vx, vy, vz), was
            if (
                span > 0.0
                and not self.spans_gap(span)
                and z >= HIDDEN_BELOW_M
                and float(location.z) >= HIDDEN_BELOW_M
            ):
                moved = Vector3(
                    (location.x - x) / span,
                    (location.y - y) / span,
                    (location.z - z) / span,
                )
                if moved.magnitude() <= TELEPORT_MPS:
                    velocity = moved
                    measured = True
        self._placed[key] = (
            now,
            float(location.x),
            float(location.y),
            float(location.z),
            velocity.x,
            velocity.y,
            velocity.z,
            measured,
        )
        return velocity, measured

    def walker(
        self,
        walker: "carla.Actor",
        elapsed: Optional[float],
        location: Optional["carla.Location"] = None,
    ) -> Vector3:
        """*walker*'s velocity, measured from where it stood when last asked
        to where it stands now (*location*, else asked), *elapsed* the time
        now.  Without a time, or with nothing to measure from, what CARLA
        reports."""
        velocity, _measured = self._read(walker, elapsed, location)
        return velocity

    def velocity(
        self,
        actor: "carla.Actor",
        elapsed: Optional[float],
        location: Optional["carla.Location"] = None,
    ) -> Optional[Vector3]:
        """*actor*'s velocity: a walker's measured (:meth:`walker`, to
        *location*, else asked), any other actor's what CARLA reports.

        ``None`` -- not known yet -- for a walker with nothing to measure from
        (:meth:`walker`) that reports standing: a walker on CARLA's controller
        reports that walking too, so a condition read first while it walks
        would otherwise see it stand.  It is known from the next read.
        """
        if not is_walker(actor):
            return Vector3.from_carla_vector3d(actor.get_velocity())
        velocity, measured = self._read(actor, elapsed, location)
        if not measured and elapsed is not None and velocity.magnitude() < _STILL_MPS:
            return None
        return velocity
