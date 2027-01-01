"""Place a road user so a scenario measure reads a given value at the start.

A scenario parameter usually is a raw setting -- "the NPC starts 10 m further
along its lanelet than the ego along its own" -- and an ODD-sampled sweep
writes the value it drew for a measure into it through a control's ``scale``
and ``offset``.  Where the raw setting and the measure are not the same
quantity that mapping is a guess: the ego's and the NPC's lanelets do not run
alike on a curve (the outer one is longer, and neighbouring lanelets need not
start or end side by side), and the measure is bumper to bumper, so the arc
length along one is not the gap
:data:`~autoware_carla_scenario.measures.VEHICLE_AHEAD_GAP_M` reads, and no
constant offset is right everywhere.

A measure that the initial placement alone determines can instead be the
parameter: the scenario takes "the measure should read *v* at the start"
and solves for the placement, evaluating the measure's own definition -- the
same code, not a copy of it -- on the poses and the vehicles it would spawn.
:func:`solve_along` is the solver, a 1-D root find along a lanelet;
:func:`place_at_vehicle_ahead_gap` applies it to the gap to a vehicle ahead,
with the vehicles' bumpers read off their blueprints before either is
spawned (:func:`vehicle_bumpers`)::

    ego = self.ego_config.spawn_location.value      # after _setup_ego_spawn()
    npc_pose = place_at_vehicle_ahead_gap(
        ego, cfg.npc_lanelet_id, cfg.npc_gap_m,
        ego_bumpers=vehicle_bumpers(world, self.ego_config.vehicle_type),
        npc_bumpers=vehicle_bumpers(world, cfg.npc_vehicle_type),
    )

:func:`place_at_stop_line_distance` places the ego itself the same way, so
:data:`~autoware_carla_scenario.measures.STOP_LINE_DISTANCE_M` reads a given
distance to the stop line ahead.

A placement reads from nothing kept before it, as a run does on its first
tick: the ego's lane is not kept from an earlier read, as a run keeps it
while the ego drives on (#4001).  A stop-line placement, whose trials move
the ego, finds it afresh for every read; a vehicle-ahead placement, whose
ego stands still, finds it once and keeps it for its own reads.

A control that writes such a parameter declares ``target: measure``
(:mod:`autoware_carla_scenario.odd.sampler`, docs/odd.md, "Controls").
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import typesafe_carla.carla as carla

from .constants import BUMPER_PROBE_ROLE_NAME
from .coordinate.poses import Lanelet2Pose
from .coordinate.transform import lanelet_length, to_carla_world
from .coordinate.map_manager import MapManager
from .measures import (
    AHEAD_RANGE_M,
    STOP_LINE_DISTANCE_M,
    VEHICLE_AHEAD_GAP_M,
    Bumpers,
    _fresh_reads,
    _isolated_reads,
    _stop_line_and_lane_between,
    bumpers_of_box,
    stop_line_lane,
    vehicle_ahead_gap_between,
)
from .route.stop_index import StopLineRecord
from .trajectory.relative_lane import _lane_behind

__all__ = [
    "place_at_stop_line_distance",
    "place_at_vehicle_ahead_gap",
    "solve_along",
    "vehicle_bumpers",
]

#: How far apart :func:`solve_along` reads the measure, in metres of ``s``,
#: before it narrows a crossing down.
SCAN_STEP_M = 0.5
#: How close to the target :func:`solve_along` settles, in the measure's unit.
TOLERANCE = 1e-3
#: How far either side of where the lane's length puts it
#: :func:`place_at_stop_line_distance` looks for the ego's place, in metres.
_STOP_LINE_SEARCH_M = 5.0
#: How far into its own lanelet :func:`place_at_stop_line_distance` looks at a
#: spawn the measure places on the lanelet next to it, in metres.
_NUDGE_M = 0.5
#: The fewest metres of ``s`` :func:`solve_along` narrows a crossing to.
_MIN_INTERVAL_M = 1e-7
#: How many times the tolerance the best point of a narrowed crossing may miss
#: the target by and still be taken (:func:`_narrow`).
_LOOSE_TOLERANCE_FACTOR = 10.0
#: The ``max_step`` the placements give :func:`solve_along`, in metres.  A
#: lane's heading changes at each vertex of its polyline, moving the front
#: bumper: stop_line_distance_m steps by a few centimetres there, and a
#: target inside such a step was refused (#2931).  The jumps a placement
#: must not take -- another vehicle ahead, a stop line passed -- are metres.
_PLACEMENT_MAX_STEP_M = 0.1
#: How far, in metres of ``s``, :func:`solve_along` moves a point it takes
#: off an edge where the measure stops reading or jumps by more than
#: ``max_step``, largest first, as long as it still reads within the loose
#: tolerance there.  Right on the edge (the bisection pins it to
#: :data:`_MIN_INTERVAL_M`), float error in the run reads the other side --
#: no stop line, or the next one (#3860).  Even the smallest is well above
#: the float error of a pose kilometres from the map's origin.
_EDGE_MARGINS_M = (2e-3, 1e-3, 2e-4)


def _narrow(
    read_at: Callable[[float], Optional[float]],
    target: float,
    low: float,
    low_value: float,
    high: float,
    high_value: float,
    tolerance: float,
    max_step: float,
) -> Optional[float]:
    """Bisect ``[low, high]``, across which ``read_at`` crosses *target*.

    ``None`` when a point inside reads nothing, or when the bisection ends on
    no point that reads within :data:`_LOOSE_TOLERANCE_FACTOR` times
    *tolerance* of *target* and the measure steps by more than *max_step*
    across the bracket it ends on: it jumps over the target there (the
    vehicle ahead changes, a stop line is passed) rather than crossing it,
    and :func:`solve_along` keeps scanning for a real crossing.  Across a
    smaller step the side nearer the target is taken, either end of the
    bracket included.  Whatever the step, a point -- either end of the
    bracket included -- that reads within the loose tolerance of *target*
    is taken rather than refused as a jump -- moved off the jump by
    :func:`_off_edge` when that is one the measure must not take.
    """
    below = low_value < target
    start, end = low, high
    # Both ends are candidates: across a small step the target may lie nearer
    # the high end, which the bisection never reads again.
    best = low
    best_error = abs(low_value - target)
    if abs(high_value - target) < best_error:
        best, best_error = high, abs(high_value - target)
    while high - low > _MIN_INTERVAL_M:
        mid = 0.5 * (low + high)
        value = read_at(mid)
        if value is None:
            return None
        error = abs(value - target)
        if error < best_error:
            best, best_error = mid, error
        if error <= tolerance:
            return mid
        if (value < target) == below:
            low, low_value = mid, value
        else:
            high, high_value = mid, value
    loose = _LOOSE_TOLERANCE_FACTOR * tolerance
    if best_error <= loose:
        if abs(high_value - low_value) > max_step:
            # The bisection ended on a jump: off it, on *best*'s side.
            if best <= low:
                return _off_edge(read_at, target, best, low, start, loose)
            return _off_edge(read_at, target, best, high, end, loose)
        return best
    if abs(high_value - low_value) <= max_step:
        return best
    return None


def _off_edge(
    read_at: Callable[[float], Optional[float]],
    target: float,
    s: float,
    edge: float,
    bound: float,
    loose: float,
) -> float:
    """*s*, a point between *edge* and *bound* -- past *edge* the measure
    reads nothing, or jumps -- moved off *edge* towards *bound* by the
    largest of :data:`_EDGE_MARGINS_M` that still reads within *loose* of
    *target* and does not pass *bound* (#3860).  An *s* already that far off
    it is left where it is, and so is one that no such point reads within
    *loose* for."""
    away = 1.0 if bound >= edge else -1.0
    for margin in _EDGE_MARGINS_M:
        if abs(s - edge) >= margin:
            return s
        if abs(bound - edge) < margin:
            continue
        moved = edge + away * margin
        value = read_at(moved)
        if value is not None and abs(value - target) <= loose:
            return moved
    return s


def _readable_edge(
    read_at: Callable[[float], Optional[float]],
    readable: float,
    readable_value: float,
    unreadable: float,
) -> tuple[float, float]:
    """Bisect between *readable*, where ``read_at`` reads *readable_value*,
    and *unreadable*, where it reads nothing, for the readable point nearest
    the edge between them, and what it reads there.  *unreadable* may lie
    either side of *readable*."""
    while abs(unreadable - readable) > _MIN_INTERVAL_M:
        mid = 0.5 * (readable + unreadable)
        value = read_at(mid)
        if value is None:
            unreadable = mid
        else:
            readable, readable_value = mid, value
    return readable, readable_value


def _jump_edge(
    read_at: Callable[[float], Optional[float]],
    target: float,
    low: float,
    low_value: float,
    high: float,
    high_value: float,
    least_jump: float,
    drift_proof: bool,
) -> Optional[tuple[float, float, Optional[float]]]:
    """Bisect ``[low, high]`` for where ``read_at``, nearing *target* at
    *low*, jumps away from it before *high*, and return the point before the
    jump, what it reads there and what it reads past it.

    The half kept is the one the measure changes more across.  That may be
    drift alone, the jump being in the other half (#3860): *drift_proof*
    keeps instead, while the bracket's low end is still on *low*'s side of
    *target*, the half across which the measure moves back at all, against
    the way it neared *target* -- a lane vertex's small step included, which
    is why it is only :func:`solve_along`'s second try.  Where it reads
    nothing inside, the point is :func:`_readable_edge`'s and nothing is
    read past it.  ``None`` when the half it ends on changes by *least_jump*
    or less: it does not jump there, it turns."""
    # The way the measure nears the target at *low*: up from below it, or
    # down from above.
    rising = low_value < target
    while high - low > _MIN_INTERVAL_M:
        mid = 0.5 * (low + high)
        value = read_at(mid)
        if value is None:
            return (*_readable_edge(read_at, low, low_value, mid), None)
        if drift_proof and (low_value < target) == rising:
            back_half = (value < low_value) == rising and value != low_value
        else:
            back_half = abs(value - low_value) >= abs(high_value - value)
        if back_half:
            high, high_value = mid, value
        else:
            low, low_value = mid, value
    if abs(high_value - low_value) <= least_jump:
        return None
    return low, low_value, high_value


class _Reach:
    """What a scan of :func:`solve_along`'s window read, for its error."""

    lowest: float
    highest: float
    jumped: bool
    jump_low: float
    jump_high: float

    def __init__(self) -> None:
        self.lowest = float("inf")
        self.highest = float("-inf")
        # The first pair of reads that straddle the target with no crossing
        # between them: "reads 5 to 50" alone does not say why 20 was not
        # found.
        self.jumped = False
        self.jump_low = 0.0
        self.jump_high = 0.0

    def read(self, value: float) -> None:
        self.lowest = min(self.lowest, value)
        self.highest = max(self.highest, value)

    def jump(self, low: float, high: float) -> None:
        if not self.jumped:
            self.jumped, self.jump_low, self.jump_high = True, low, high


def solve_along(
    read_at: Callable[[float], Optional[float]],
    target: float,
    low: float,
    high: float,
    *,
    step: float = SCAN_STEP_M,
    tolerance: float = TOLERANCE,
    max_step: float = 0.0,
    what: str = "the measure",
) -> float:
    """The smallest ``s`` in ``[low, high]`` at which ``read_at(s)`` is *target*.

    ``read_at`` reads the measure for a road user placed at ``s`` -- along a
    lanelet, say -- and ``None`` where the measure would not see it.  It is
    read every *step* from *low* to *high*; the first two neighbouring reads
    on either side of *target* are narrowed down by bisection to a point
    that reads within *tolerance* of it (or the loose tolerance, or the
    *max_step* below, at a step).  The measure needs only to be continuous
    in ``s`` and to cross *target*, not to be monotonic: on a curve the
    first crossing is the one nearest *low*.  A measure that only touches
    *target* between two reads, without crossing it, is not found.

    Where the measure steps over *target* rather than crossing it, it is a
    jump, and the scan goes on -- unless the step is no larger than
    *max_step* (in the measure's unit; none by default): then the side of
    it nearer *target* is taken, which reads up to ``max_step / 2`` off it.
    Whatever the step, a side of it that reads within
    :data:`_LOOSE_TOLERANCE_FACTOR` times *tolerance* of *target* is taken
    too, rather than scanned past.

    Where the measure starts or stops reading between two reads, or jumps
    away from *target* after nearing it -- past a stop line it reads nothing,
    or the next stop line, say -- the edge is narrowed down by bisection too,
    and the stretch from the read beside it to the edge is searched like any
    other: a *target* reached only there, between the last read and the
    edge, is found, and so is one the edge itself reads within the loose
    tolerance of (#3857).

    A point taken at such an edge, or at a jump larger than *max_step* --
    with the default *max_step* of 0, at any step of the measure -- is moved
    off it by up to 2 mm (:data:`_EDGE_MARGINS_M`) while it still reads
    within the loose tolerance, so that float error once spawned does not
    read past it (#3860).  That point may then read up to the loose
    tolerance off *target*, not *tolerance*.

    Where that scan finds no ``s``, the window is scanned once more, harder
    (#3860): a jump away right after the window's first read, or the first
    since the measure started reading, is looked for too, and the bisection
    for a jump keeps the half the measure moves back across, against the
    way it was nearing *target*, rather than the half it changes more
    across, which may be drift alone.  This does not depend on *max_step*.
    So an ``s`` the first scan finds is never changed by the second.  A
    refusal costs the first scan's reads, as many again, and a bisection
    of about 23 reads after the window's first read and after each read
    where the measure starts reading again.

    Raises:
        ValueError: When no ``s`` in ``[low, high]`` reads *target*.  The
            message names *what* and the values it does read there.  When
            *step* is not positive, the interval is empty, or either is NaN
            or so large that the number of reads is not finite (#3005).
    """
    if not step > 0.0:
        raise ValueError(f"solve_along(): step must be positive, got {step}")
    if not high >= low:
        raise ValueError(
            f"solve_along(): no interval [{low}, {high}]: the bounds must be numbers with low <= high"
        )
    # A span or step so extreme the number of reads overflows -- an infinite
    # bound, or bounds of opposite signs near the float limit -- is refused,
    # not left to int() to raise a bare OverflowError (#3005).
    reads = (high - low) / step
    if not math.isfinite(reads):
        raise ValueError(
            f"solve_along(): cannot read [{low:g}, {high:g}] every {step:g}: "
            "the bounds and the step must give a finite number of reads"
        )
    reach = _Reach()
    for thorough in (False, True):
        found = _scan(
            read_at,
            target,
            low,
            high,
            step,
            int(reads),
            tolerance,
            max_step,
            thorough,
            reach if not thorough else _Reach(),
        )
        if found is not None:
            return found
    if reach.lowest > reach.highest:
        raise ValueError(
            f"{what} cannot read {target:g}: it reads nothing for s in "
            f"[{low:g}, {high:g}]"
        )
    passes = ""
    if reach.jumped:
        passes = (
            f", passing {target:g} only where it jumps or reads nothing "
            f"(first between s = {reach.jump_low:.2f} and {reach.jump_high:.2f})"
        )
    raise ValueError(
        f"{what} cannot read {target:g}: for s in [{low:g}, {high:g}] it reads "
        f"{reach.lowest:.2f} to {reach.highest:.2f}{passes}"
    )


def _scan(
    read_at: Callable[[float], Optional[float]],
    target: float,
    low: float,
    high: float,
    step: float,
    count: int,
    tolerance: float,
    max_step: float,
    thorough: bool,
    reach: _Reach,
) -> Optional[float]:
    """One scan of :func:`solve_along`'s window: the ``s`` it finds, or
    ``None``, with what it read kept in *reach*.  *thorough* is the second
    scan's (see there)."""
    previous_s = low
    previous: Optional[float] = None
    # The read before *previous*, to tell a measure nearing the target from
    # one moving away from it.
    before_previous: Optional[float] = None
    # How near the target an edge, like the end of a bisection, may read.
    loose = _LOOSE_TOLERANCE_FACTOR * tolerance
    for i in range(count + 2):
        s = min(low + i * step, high)
        if i > 0 and s <= previous_s:
            break
        value = read_at(s)
        # Where the measure stops reading, or jumps away from *target* after
        # nearing it, between the two reads -- past a stop line it reads
        # nothing, or the next stop line -- or starts reading, the target
        # may lie between the read beside the edge and the edge itself, a
        # stretch no pair of reads straddles (#3857).
        # The read beside the edge, what it reads, the edge, what it reads,
        # and what is read past it: nothing where it starts or stops reading.
        edge: Optional[tuple[float, float, float, float, Optional[float]]] = None
        if i > 0 and previous is not None and value is None:
            edge = (
                previous_s,
                previous,
                *_readable_edge(read_at, previous_s, previous, s),
                None,
            )
        elif i > 0 and previous is None and value is not None:
            edge = (s, value, *_readable_edge(read_at, s, value, previous_s), None)
        elif (
            previous is not None
            and value is not None
            # Nearing the target at *previous*.  The window's first read (or
            # the first since it started reading) has no read before it to
            # tell: the thorough scan looks for a jump right after it too.
            and (
                abs(previous - target) < abs(before_previous - target)
                if before_previous is not None
                else thorough
            )
            and abs(value - target) > abs(previous - target)
            and (previous < target) == (value < target)
        ):
            jump = _jump_edge(
                read_at, target, previous_s, previous, s, value, loose, thorough
            )
            if jump is not None:
                edge = (previous_s, previous, *jump)
        if edge is not None:
            near, near_value, edge_s, edge_value, beyond = edge
            reach.read(edge_value)
            # Past an edge it reads nothing, or jumps by more than a placement
            # may take: a point taken right on it is moved off it (#3860).
            hard = beyond is None or abs(beyond - edge_value) > max_step
            # Where it starts reading the edge comes first along s; where it
            # stops or jumps, the stretch before the edge does.
            if near > edge_s and abs(edge_value - target) <= loose:
                if hard:
                    return _off_edge(read_at, target, edge_s, edge_s, near, loose)
                return edge_s
            if (near_value < target) != (edge_value < target):
                low_s, low_value, high_s, high_value = (
                    (near, near_value, edge_s, edge_value)
                    if near < edge_s
                    else (edge_s, edge_value, near, near_value)
                )
                found = _narrow(
                    read_at,
                    target,
                    low_s,
                    low_value,
                    high_s,
                    high_value,
                    tolerance,
                    max_step,
                )
                if found is not None:
                    if hard:
                        return _off_edge(read_at, target, found, edge_s, near, loose)
                    return found
                reach.jump(low_s, high_s)
            if near < edge_s and abs(edge_value - target) <= loose:
                if hard:
                    return _off_edge(read_at, target, edge_s, edge_s, near, loose)
                return edge_s
        if value is not None:
            reach.read(value)
            if abs(value - target) <= tolerance:
                return s
            if previous is not None and (previous < target) != (value < target):
                found = _narrow(
                    read_at,
                    target,
                    previous_s,
                    previous,
                    s,
                    value,
                    tolerance,
                    max_step,
                )
                if found is not None:
                    return found
                reach.jump(previous_s, s)
        before_previous = previous
        previous_s, previous = s, value
    return None


#: Where :func:`vehicle_bumpers` spawns it: this high above the map's origin,
#: clear of everything on the road, and higher by as much again if that fails.
_PROBE_HEIGHT_M = 500.0
#: ``(world id, blueprint id)`` -> its bumpers, as measured: per world, as
#: :mod:`~autoware_carla_scenario.entity.fit` keeps its boxes, so one
#: server's (or map's) box is not served to another.
_BUMPERS: dict[tuple[int, str], Bumpers] = {}


def _destroy_probes(world: carla.World, probes: list[carla.Actor], what: str) -> None:
    """Tick *world* once, then destroy every one of *probes*.

    An actor the world has not ticked since it was spawned is one CARLA's
    client does not know yet, and ``destroy()`` does nothing to it
    (:func:`vehicle_bumpers`), so the world is ticked first: this client's
    tick in synchronous mode, the server's waited for otherwise.  Every probe
    is destroyed, or tried, before a failure is reported.  No probes, no tick.

    Raises:
        RuntimeError: When a probe cannot be destroyed even after the tick;
            *what* names the caller.  It is then left in the world.
    """
    if len(probes) == 0:
        return
    if world.get_settings().synchronous_mode:
        world.tick()
    else:
        world.wait_for_tick()
    left: list[int] = []
    for probe in probes:
        if not probe.destroy():
            left.append(int(probe.id))
    if len(left) > 0:
        raise RuntimeError(
            f"{what}: the probe vehicle(s) {left} could not be destroyed; "
            "left in the world until the next run clears them"
        )


def _destroy_probe(world: carla.World, probe: carla.Actor) -> None:
    """Destroy *probe*, ticking the world once first if CARLA does not know
    it yet (:func:`vehicle_bumpers`, :func:`_destroy_probes`)."""
    if probe.destroy():
        return
    _destroy_probes(world, [probe], "vehicle_bumpers()")


def vehicle_bumpers(world: carla.World, vehicle_type: str) -> Bumpers:
    """The bumpers of a vehicle of blueprint *vehicle_type*, before one is
    spawned where it will drive.

    CARLA gives a blueprint no size: a vehicle's bounding box is known only
    once it is spawned.  A vehicle of the blueprint already in the world --
    an ego kept from an earlier scenario, a vehicle another one spawned -- is
    read as it is: its bounding box taken as is, scaled or modded as that
    actor may be, not the blueprint's stock one.  Otherwise one is spawned
    high above the map (tried at :data:`_PROBE_HEIGHT_M`, then twice and
    three times as high), read and destroyed straight away; the
    vehicle-ahead measures do not count it, by its role name
    (:data:`~autoware_carla_scenario.constants.BUMPER_PROBE_ROLE_NAME`) or by
    its height.  An actor the world has not ticked since it was spawned is
    one CARLA's client does not know yet, and ``destroy()`` does nothing to it
    ("attempting to destroy an actor that is already dead"): the probe would
    stay, falling from on high, for every vehicle loop of the run to find;
    once the TrafficManager is given it, the next synchronous tick never
    returns.  So when ``destroy()`` says it did nothing, the world is ticked
    once (waited for, off synchronous mode) and the probe destroyed then.  In
    synchronous mode that tick is this client's, whoever else ticks the world:
    call it where the caller owns the ticking, as a scenario's ``setup()``
    does.
    The result is remembered by the world's id and the blueprint id for the
    rest of the process.
    Placing a vehicle for a bumper-to-bumper gap needs its size where it is
    placed, and this way it is placed once, where the gap reads right, rather
    than spawned and then moved.

    Raises:
        ValueError: When the blueprint is not a vehicle CARLA has, or no
            vehicle of it can be spawned to measure.
        RuntimeError: When the probe cannot be destroyed even after a tick;
            it is then left in the world.
    """
    key = (int(world.id), vehicle_type)
    if key in _BUMPERS:
        return _BUMPERS[key]
    for existing in world.get_actors():
        if existing.type_id == vehicle_type:
            found = bumpers_of_box(existing.bounding_box)
            _BUMPERS[key] = found
            return found
    library = world.get_blueprint_library()
    known = {bp.id for bp in library.filter("vehicle.*")}
    if vehicle_type not in known:
        raise ValueError(
            f"vehicle_bumpers(): {vehicle_type!r} is not a vehicle blueprint"
        )
    blueprint = library.find(vehicle_type)
    blueprint.set_attribute("role_name", BUMPER_PROBE_ROLE_NAME)
    for attempt in range(1, 4):
        at = carla.Transform(
            carla.Location(x=0.0, y=0.0, z=_PROBE_HEIGHT_M * attempt),
            carla.Rotation(),
        )
        actor = world.try_spawn_actor(blueprint, at)
        if actor is None:
            continue
        spawned: carla.Actor = actor
        try:
            bumpers = bumpers_of_box(spawned.bounding_box)
        except Exception:
            # The error being raised is the one to report; the probe is
            # destroyed as far as it can be.
            try:
                _destroy_probe(world, spawned)
            except Exception:
                pass
            raise
        _destroy_probe(world, spawned)
        _BUMPERS[key] = bumpers
        return bumpers
    raise ValueError(
        f"vehicle_bumpers(): no {vehicle_type} could be spawned to measure"
    )


# The ego stands still across the trials: the first read finds its lane
# afresh and the rest read by it.
@_isolated_reads()
def place_at_vehicle_ahead_gap(
    ego: carla.Transform,
    lanelet_id: int,
    gap_m: float,
    *,
    ego_bumpers: Bumpers,
    npc_bumpers: Bumpers,
) -> Lanelet2Pose:
    """The pose on *lanelet_id* at which a vehicle is *gap_m* ahead of the ego.

    "Ahead" is what :data:`~autoware_carla_scenario.measures.VEHICLE_AHEAD_GAP_M`
    reads, by the same code
    (:func:`~autoware_carla_scenario.measures.vehicle_ahead_gap_between`):
    bumper to bumper along the ego's lane on the Lanelet2 map, from an ego at
    *ego* (its spawn transform) with *ego_bumpers*, to a vehicle with
    *npc_bumpers* on the centreline of *lanelet_id*, heading along it, as a
    :class:`~autoware_carla_scenario.Lanelet2Pose` spawns
    (:func:`~autoware_carla_scenario.snap_to_carla_road` takes x, y and the
    heading from the lanelet).  The NPC's ``s`` is solved for on its own
    lanelet, reading the gap where it would stand, so the measure reads
    *gap_m* at the start however the two lanelets are cut, how long they are
    and how they curve.  The bumpers come from :func:`vehicle_bumpers`.

    Raises:
        ValueError: When no point of the lanelet is *gap_m* ahead -- it is too
            short, turns away, or is not on the ego's lane or beside it --
            saying what gaps it does reach.
    """
    length = lanelet_length(lanelet_id)

    def read_at(s: float) -> Optional[float]:
        at = to_carla_world(Lanelet2Pose(lanelet_id=lanelet_id, s=s))
        other = carla.Transform(
            carla.Location(x=at.x, y=at.y, z=at.z), carla.Rotation(yaw=at.yaw)
        )
        return vehicle_ahead_gap_between(ego, ego_bumpers, other, npc_bumpers)

    s = solve_along(
        read_at,
        gap_m,
        0.0,
        length,
        max_step=_PLACEMENT_MAX_STEP_M,
        what=f"{VEHICLE_AHEAD_GAP_M} on lanelet {lanelet_id} (length {length:.1f} m)",
    )
    return Lanelet2Pose(lanelet_id=lanelet_id, s=s)


def _lanelets_before(lanelet_id: int, reach_m: float) -> list[int]:
    """The lanelets before *lanelet_id*, nearest first, until *reach_m*
    metres of them: of the routing graph's ``previous`` of each, one that is
    not a left or right turn, then the one that turns least into it, then the
    lowest id, as ``stop_line_offset`` walks back (#3398), so the same map
    always gives the same lane, the lane that leads in."""
    mm = MapManager.get_instance()
    layer = mm.lanelet_map.laneletLayer
    graph = mm.routing_graph
    behind: list[int] = []
    current_id = lanelet_id
    walked = 0.0
    while walked < reach_m:
        current = layer[current_id]
        before = _lane_behind(graph.previous(current), current, graph)
        if before is None:
            break
        before_id = int(before.id)
        if before_id in behind or before_id == lanelet_id:
            break
        current_id = before_id
        behind.append(current_id)
        walked += lanelet_length(current_id)
    return behind


def _pose_on(
    lane: list[int],
    starts: list[float],
    lengths: list[float],
    u: float,
    t: float,
    heading: float,
) -> Lanelet2Pose:
    """The pose *u* metres along *lane*, whose lanelets start at *starts*,
    *t* to the left of its centreline and turned *heading* from it."""
    i = len(lane) - 1
    while i > 0 and u < starts[i]:
        i -= 1
    return Lanelet2Pose(
        lanelet_id=lane[i],
        s=min(max(u - starts[i], 0.0), lengths[i]),
        t=t,
        heading=heading,
    )


def _reads_along(read_along: list[int], lane: list[int]) -> bool:
    """Whether the lane a stop line is read along, *read_along* (from the
    ego's lanelet to the stop line's, :func:`stop_line_lane`), is the end
    of *lane*: the measure reads the stop line *lane* leads to, along it,
    not one on another branch where the lane forks.  The ego's own lanelet
    may be another that overlaps *lane*'s there and runs into it -- a
    lanelet merging in, which the measure may take the ego to be on -- but
    every lanelet after it must be *lane*'s."""
    if not read_along or read_along[-1] != lane[-1]:
        return False
    after = read_along[1:]
    return lane[len(lane) - len(after) :] == after


def _stop_lines_along(lane: list[int]) -> list[StopLineRecord]:
    """The stop lines lying across *lane*'s last lanelet, as the measure
    finds them."""
    return list(MapManager.get_instance().features.stop_lines.on(lane[-1]))


def _named(record: StopLineRecord) -> str:
    """Which stop line *record* is, for a message."""
    return f"line {record.line_id}, {record.kind}, at s={record.s:.2f}"


def _nearest(lines: list[float], u: float, gap: float, ego_bumpers: Bumpers) -> int:
    """Which of *lines* (:func:`_stop_lines_along`) an ego *u* metres along
    the lane reads *gap* metres ahead of its front bumper: the one nearest
    where that puts it.  Several lie across one lanelet metres apart; the
    lane's curve moves the front bumper by centimetres."""
    station = u + ego_bumpers.front + gap
    return min(range(len(lines)), key=lambda i: abs(lines[i] - station), default=-1)


def _transform(pose: Lanelet2Pose) -> carla.Transform:
    """Where an ego at *pose* stands."""
    at = to_carla_world(pose)
    return carla.Transform(
        carla.Location(x=at.x, y=at.y, z=at.z), carla.Rotation(yaw=at.yaw)
    )


@_fresh_reads()
def place_at_stop_line_distance(
    spawn: Lanelet2Pose, distance_m: float, *, ego_bumpers: Bumpers
) -> Lanelet2Pose:
    """The pose, on the lane through *spawn*, at which an ego with
    *ego_bumpers* is *distance_m* before the stop line ahead.

    "Before" is what :data:`~autoware_carla_scenario.measures.STOP_LINE_DISTANCE_M`
    reads, by the same code
    (:func:`~autoware_carla_scenario.measures.stop_line_distance_between`):
    along the ego's lane from its front bumper.  The ego is moved along the
    lane *spawn* is on: on towards the stop line the measure reads from
    *spawn*, along the branch it is on where the lane forks
    (:func:`~autoware_carla_scenario.measures.stop_line_lane`), or back onto
    the lanelets before *spawn*'s, up to
    :data:`~autoware_carla_scenario.measures.AHEAD_RANGE_M`.  So *spawn* need
    only be somewhere within that range before the stop line.  Only ``s``
    and the lanelet change: *spawn*'s ``t`` and ``heading`` are kept, and
    the measure is read for an ego standing with them (#3858).

    Only a read of that stop line, along that lane, counts.  Before a
    lanelet that forks, the measure reads the nearest stop line on any
    branch -- it does not know the route -- and where that is another
    branch's, an ego placed there would be measured against it: there the
    lane counts as reading nothing, and a distance reached only there is
    refused (#3997).

    Small positive distances, up to the line, are found too (#3857).  0 is
    refused: the measure stops reading at the line -- past it, it reads
    nothing or the next stop line -- so an ego placed on it, nudged by
    float error once spawned, may start with no stop line ahead.

    Raises:
        ValueError: When no point of that lane is *distance_m* before
            *spawn*'s stop line, read as above, saying which stop line it
            measured, what distances it does reach, and which other stop
            line of that lanelet it reads instead there, if any; when
            *distance_m* is negative, which the measure never reads (a stop
            line passed is not the one ahead); when it is 0 (or NaN), see
            above.
    """
    if distance_m < 0.0:
        raise ValueError(
            f"{STOP_LINE_DISTANCE_M} cannot read {distance_m:g}: it reads the "
            "distance to a stop line ahead, never a negative one"
        )
    if not distance_m > 0.0:
        # 0 (or NaN): a pose on the line reads nothing, or the next stop
        # line, once CARLA has nudged it by float error (#3857).
        raise ValueError(
            f"{STOP_LINE_DISTANCE_M} cannot be placed at {distance_m:g}: the "
            "distance must be positive, as the measure stops reading at the line"
        )
    ahead: list[int] = []
    # Where the spawn lanelet meets the next one, or a branch overlaps its
    # sibling, the lane the measure finds may start on the other lanelet: the
    # spawn is looked at a little way into its own lanelet too.
    length = lanelet_length(spawn.lanelet_id)
    s_read = spawn.s
    for s_read in (
        spawn.s,
        min(spawn.s + _NUDGE_M, length),
        max(spawn.s - _NUDGE_M, 0.0),
    ):
        ahead = stop_line_lane(
            _transform(
                Lanelet2Pose(
                    lanelet_id=spawn.lanelet_id,
                    s=s_read,
                    t=spawn.t,
                    heading=spawn.heading,
                )
            ),
            ego_bumpers,
        )
        if spawn.lanelet_id in ahead:
            break
    if not ahead:
        raise ValueError(
            f"{STOP_LINE_DISTANCE_M}: no stop line within {AHEAD_RANGE_M:g} m "
            f"ahead of lanelet {spawn.lanelet_id} at s={spawn.s:.2f}"
        )
    if spawn.lanelet_id not in ahead:
        raise ValueError(
            f"{STOP_LINE_DISTANCE_M}: the stop line ahead of lanelet "
            f"{spawn.lanelet_id} at s={spawn.s:.2f} is read along lanelets "
            f"{ahead}, a lane the spawn's lanelet is not on"
        )
    # The lane the measure reads the stop line along -- its branch, where the
    # lane forks -- from the spawn's lanelet, and the lane back from that.
    ahead = ahead[ahead.index(spawn.lanelet_id) :]
    lane = [*reversed(_lanelets_before(spawn.lanelet_id, AHEAD_RANGE_M)), *ahead]
    lengths = [lanelet_length(lanelet_id) for lanelet_id in lane]
    starts: list[float] = []
    total = 0.0
    for length in lengths:
        starts.append(total)
        total += length

    def measured_at(u: float) -> tuple[Optional[float], list[int]]:
        """What the measure reads for the ego *u* metres along *lane*, and
        the lane it reads that along."""
        at = _transform(_pose_on(lane, starts, lengths, u, spawn.t, spawn.heading))
        return _stop_line_and_lane_between(at, ego_bumpers)

    # The stop line the measure reads from *spawn*: which of those lying
    # across the last lanelet of *lane* it is, by where along *lane* it lies.
    spawn_start = starts[lane.index(spawn.lanelet_id)]
    records = _stop_lines_along(lane)
    lines = [starts[-1] + record.s for record in records]
    # Read where the lane ahead was found: there it is read along *lane*.
    spawn_gap, _read_along = measured_at(spawn_start + s_read)
    spawn_line = (
        None
        if spawn_gap is None
        else _nearest(lines, spawn_start + s_read, spawn_gap, ego_bumpers)
    )

    # The other stop lines of the lanelet read where *spawn*'s is not, for
    # the refusal: a distance out of reach is often one where the ego reads
    # a nearer stop line first (#2934).
    read_instead: set[int] = set()

    def read_at(u: float) -> Optional[float]:
        # Only a read of *spawn*'s own stop line, along *lane*, counts.
        # Before a lanelet that forks, the measure reads the nearest stop
        # line on any branch, for it does not know the route; where that is
        # another branch's, an ego placed there would be measured against
        # it, so the placement reads nothing there (#3997).
        value, read_along = measured_at(u)
        if value is None or not _reads_along(read_along, lane):
            return None
        nearest = _nearest(lines, u, value, ego_bumpers)
        if nearest != spawn_line:
            read_instead.add(nearest)
            return None
        return value

    # The stop line is the one ahead of *spawn*; along the lane the distance
    # falls metre for metre, so the answer is near where that says, and is
    # looked for only there -- not before a stop line further back.
    # Read where the lane ahead was found: each read finds the ego's lanelet
    # afresh, and at *spawn* itself that may be another (#4001).
    u_spawn = spawn_start + s_read
    gap = spawn_gap
    if gap is None:
        raise ValueError(
            f"{STOP_LINE_DISTANCE_M}: no stop line within {AHEAD_RANGE_M:g} m "
            f"ahead of lanelet {spawn.lanelet_id} at s={spawn.s:.2f}"
        )
    guess = u_spawn + gap - distance_m
    low = max(0.0, guess - _STOP_LINE_SEARCH_M)
    high = min(total, guess + _STOP_LINE_SEARCH_M)
    if high < low:
        raise ValueError(
            f"{STOP_LINE_DISTANCE_M} cannot read {distance_m:g}: the lane back "
            f"from lanelet {spawn.lanelet_id} (lanelets {lane}) reaches only "
            f"{u_spawn + gap:.1f} m before the stop line"
        )
    measured = (
        f" ({_named(records[spawn_line])})"
        if spawn_line is not None and 0 <= spawn_line < len(records)
        else ""
    )
    try:
        u = solve_along(
            read_at,
            distance_m,
            low,
            high,
            max_step=_PLACEMENT_MAX_STEP_M,
            what=(
                f"{STOP_LINE_DISTANCE_M} to the stop line on lanelet {lane[-1]}"
                f"{measured}, read along the lane through lanelet "
                f"{spawn.lanelet_id} (lanelets {lane})"
            ),
        )
    except ValueError as error:
        if spawn_line is None or not 0 <= spawn_line < len(records):
            raise
        own = lines[spawn_line]
        others = [
            f"a nearer stop line ({_named(records[i])}) first"
            if lines[i] < own
            else f"the next stop line ({_named(records[i])}) instead"
            for i in sorted(read_instead)
            if 0 <= i < len(records)
        ]
        if not others:
            raise
        verb = "does" if len(others) == 1 else "do"
        raise ValueError(
            f"{error}; for part of that window it reads {' and '.join(others)}, "
            f"which {verb} not count: only the spawn's own stop line does"
        ) from error
    return _pose_on(lane, starts, lengths, u, spawn.t, spawn.heading)
