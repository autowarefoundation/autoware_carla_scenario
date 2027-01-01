"""Background traffic: vehicles that come and go without a scenario entity behind them.

Modelled on OpenSCENARIO's ``TrafficSourceAction`` and ``TrafficSinkAction``,
with one change: where OpenSCENARIO places a source or a sink at a *position*
with a *radius*, these take **lanelet constraints** -- the vocabulary a sweep
picks its cases with (``sweep.constraints``) -- so the same action describes
"every lane outside a junction" or "the dead ends of the map" on any map::

    TrafficSourceAction(
        [{"type": "not", "constraint": {"type": "is_junction"}}],
        initial_vehicles=20,
        vehicles_per_minute=6.0,
    )

Who drives the vehicles is the run's traffic backend
(:meth:`~autoware_carla_scenario.traffic.TrafficBackend.spawn_background`):
under ``traffic=sumo`` they are SUMO's own traffic, mirrored into CARLA; under
``traffic=traffic_manager`` they are CARLA vehicles on autopilot.

**When they act.**  Both are ordinary actions, so a trigger decides when they
start and ``until`` when they stop.  Registered with ``register_init`` a source
places its ``initial_vehicles`` during the scenario's initialization -- before
SUMO's warm-up, which spreads them along their routes -- and stops there,
because the initialization phase runs once.  Registered with
``register_pre_tick`` it keeps the rate going through the run until ``until``
fires, e.g. ``until=ElapsedTimeCondition(10.0, label=...)`` for "only during
the first ten seconds".  A sink is the same: it removes whatever background
vehicle is on its lanelets on every tick it runs.
"""

from __future__ import annotations

import logging
import math
import random
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

from ..enum_settings import bool_setting
from ..action_state import ActionState
from ..conditions import BaseCondition
from ..conditions.always_true import NeverCondition
from ..kinematics.walker_motion import simulated_seconds
from ..number_settings import finite_number_setting
from ..seed import (
    TRAFFIC_SOURCE_STREAM,
    check_seed,
    check_whole_number,
    derived_seed,
    resolve_seed,
)
from ..traffic.base import check_background_speed
from ..utils.clearance import HIDDEN_BELOW_M
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..traffic import TrafficBackend

logger = logging.getLogger(__name__)

__all__ = [
    "LaneletRegion",
    "TrafficSinkAction",
    "TrafficSourceAction",
    "constraints_from_text",
    "parse_constraints",
]

#: A spawn point is kept this far from either end of its lanelet, metres.
_END_MARGIN_M = 3.0
#: How many places a source tries for one vehicle before giving up this tick.
_SPAWN_ATTEMPTS = 8
#: How far (m) a vehicle's origin may be above or below a spawn point and
#: still stand on its level of road (#1599): one on a deck over or under it
#: takes no room there, however near in plan.  Origins, not boxes, so more
#: than ``utils.clearance._SAME_LEVEL_MARGIN_M``: a vehicle's origin sits a
#: little off the road surface the spawn point is on, and a slope rises
#: within ``min_gap_m``; an overpass is 4.5 m or more over the road below.
_OTHER_LEVEL_M = 2.0

ConstraintSpec = Union[Mapping[str, Any], Any]
#: What a source, a sink or a region takes: a list of constraints, or a single
#: constraint mapping, read as a list of one (:func:`parse_constraints`).
Constraints = Union[Sequence[ConstraintSpec], Mapping[str, Any]]


def constraints_from_text(text: str) -> list[dict[str, Any]]:
    """Sweep constraints written as YAML (or JSON): a list, or a single mapping.

    How the scenario editor hands a source or sink its constraints -- the same
    text a sweep's ``constraints:`` holds.  Each is parsed once here, so a
    constraint the sweeper does not know is refused when the scenario is built
    rather than when the first vehicle is due.

    The text is read as the rest of the document is
    (:func:`~autoware_carla_scenario.authoring.persistence.load_yaml`): YAML
    1.2's numbers, so ``0123`` is lanelet 123 and ``1e1`` is 10.0, and a key
    given twice in a mapping is refused rather than keeping its last value
    (#3344).  Only ``true`` / ``false`` are YAML booleans there, and a
    constraint's ``bool`` field takes ``yes`` / ``no`` / ``on`` / ``off`` as
    the document's own ``bool`` fields do (:func:`_read_bool_fields`).

    Raises:
        yaml.YAMLError: If *text* is not YAML, repeats a key, or holds a
            value that cannot be built (an explicit tag its value does not
            fit, such as ``!!timestamp 2026-13-45``; a plain impossible date
            is text, #4587).
        ValueError: If it is blank, or holds no list of constraints.
    """
    # Imported when called, as yaml was: the authoring package (the editor's
    # models, its compiler) need not load with the actions.
    from ..authoring.persistence import load_yaml  # noqa: PLC0415

    loaded = load_yaml(text) if text and text.strip() else None
    if isinstance(loaded, Mapping):
        loaded = [loaded]
    if not isinstance(loaded, list) or not loaded:
        raise ValueError(f"expected a list of lanelet constraints, got {text!r}")
    _read_bool_fields(loaded)
    # Parsed before dict() is asked to read an item: "- is_junction" or "- 5"
    # is refused as no constraint (a ValueError), not as a sequence dict()
    # cannot read (#2191).
    parse_constraints(loaded)
    return [dict(item) for item in loaded]


def _read_bool_fields(item: Any, seen: Optional[set[int]] = None) -> None:
    """Read, in place, each ``bool`` field of the constraint mapping *item*
    and of the constraints it holds (a ``not``'s ``constraint``, an
    ``and``'s or an ``or``'s ``constraints``), as a document's ``bool``
    field is read
    (:func:`~autoware_carla_scenario.authoring.registry.read_bool`).

    The text is read with YAML 1.2's booleans, so a ``yes`` / ``no`` /
    ``on`` / ``off`` stays a word, which the sweeper refuses for a flag
    (#3344); a structured constraint's params read it as a bool
    (``ConstraintNode.to_sweep_dict``).  Only the fields the constraint's
    spec marks ``bool`` are read; a word that spells neither, an unknown
    type and an unknown key are left as written for the sweeper to refuse.

    Each list and mapping is walked once (*seen*, by ``id``): YAML aliases
    share one object, so a self-referencing one (``- &a [*a]``) is left for
    the sweeper to refuse rather than recursed into without end, and an
    alias repeated many times is not walked as often.
    """
    if not isinstance(item, (list, dict)):
        return
    if seen is None:
        seen = set()
    if id(item) in seen:
        return
    seen.add(id(item))
    if isinstance(item, list):
        for child in item:
            _read_bool_fields(child, seen)
        return
    from ..authoring.registry import (  # noqa: PLC0415
        get_constraint_spec,
        read_bool,
    )

    spec = (
        get_constraint_spec(item["type"]) if isinstance(item.get("type"), str) else None
    )
    for field in spec.fields if spec is not None else ():
        if field.kind == "bool" and field.name in item:
            flag = read_bool(item[field.name])
            if flag is not None:
                item[field.name] = flag
    for key in ("constraint", "constraints"):
        if key in item:
            _read_bool_fields(item[key], seen)


def parse_constraints(constraints: Any, key: str = "constraints") -> list[Any]:
    """*constraints*, sweep constraints, each parsed
    (:func:`~autoware_carla_scenario.sweeper.constraints.parse_constraint`).

    A list (or another sequence, a Hydra ``ListConfig`` among them) of
    constraint mappings or constraints already parsed, or a single mapping,
    read as a list of one.  What a source or sink is given, parsed when it is
    built -- or when the run's config is checked -- rather than when the first
    vehicle is due (#2191).  An empty sequence gives an empty list.

    Raises:
        ValueError: naming *key* (and the item's index, ``constraints[0]``),
            for anything else -- ``false``, ``''`` or a number among them -- or
            for an item that is not a constraint.
    """
    from ..sweeper.constraints import Constraint, parse_constraint  # noqa: PLC0415

    if isinstance(constraints, Mapping):
        items: list[Any] = [constraints]
    elif isinstance(constraints, Sequence) and not isinstance(
        constraints, (str, bytes)
    ):
        items = list(constraints)
    else:
        raise ValueError(
            f"{key} must be a list of lanelet constraints, not {constraints!r}"
        )
    parsed: list[Any] = []
    for index, item in enumerate(items):
        if isinstance(item, Constraint):
            parsed.append(item)
            continue
        try:
            # dict() of a mapping only: parse_constraint refuses anything else
            # as no constraint, where dict() would fail on it first.
            parsed.append(
                parse_constraint(dict(item) if isinstance(item, Mapping) else item)
            )
        except ValueError as exc:
            raise ValueError(f"{key}[{index}]: {exc}") from exc
    return parsed


class LaneletRegion:
    """The vehicle lanelets a list of sweep constraints matches on the run's map.

    Only lanelets a vehicle drives on count: a crosswalk, walkway, stairs,
    road shoulder, bicycle lane or parking lot is never part of a region,
    whatever the constraints say, as for every lanelet constraint
    (:func:`~autoware_carla_scenario.sweeper.constraints.find_matching_lanelets`
    keeps only those
    :meth:`~autoware_carla_scenario.route.geometry.MapFeatures.is_road`
    accepts, as the test vehicle routes do).  Those have no vehicle successor, so "no
    successor" alone would put every crosswalk in a sink and remove a vehicle
    driving over it; and a source would place vehicles across the road.

    The constraints are parsed when the region is built
    (:func:`parse_constraints`), so one the sweeper does not know is refused
    then (#2191); the lanelets they match are resolved on first use, against
    the map the run loaded, so an action can be built before the map is --
    from a Hydra config, for instance.

    *name* says whose region it is in the log; one that matches no vehicle
    lanelet is a warning, unless *warn_if_empty* is false (a source's copy of
    its sink's region, #2765: a map with no dead ends has no sink, which the
    sink itself already says).

    Raises:
        ValueError: when *constraints* is empty, is neither a list nor a
            single mapping, or holds an item that is not a constraint.
    """

    _ids: Optional[list[int]]
    _name: str
    _warn_if_empty: bool

    def __init__(
        self,
        constraints: Constraints,
        *,
        name: str = "Background traffic region",
        warn_if_empty: bool = True,
    ) -> None:
        # "false" would read as true (#3468).
        warn_if_empty = bool_setting("warn_if_empty", warn_if_empty)
        parsed = parse_constraints(constraints)
        if not parsed:
            raise ValueError("a lanelet region needs at least one constraint")
        self._constraints = parsed
        self._ids: Optional[list[int]] = None
        self._name = name
        self._warn_if_empty = warn_if_empty

    @property
    def lanelet_ids(self) -> list[int]:
        """The matching vehicle lanelet IDs, sorted."""
        if self._ids is None:
            from ..coordinate.map_manager import MapManager  # noqa: PLC0415
            from ..sweeper.constraints import (  # noqa: PLC0415
                Constraint,
                find_matching_lanelets,
            )

            parsed: list[Constraint] = list(self._constraints)
            manager = MapManager.get_instance()
            lanelet_map = manager.lanelet_map
            # Vehicle lanelets only: find_matching_lanelets keeps no other.
            self._ids = find_matching_lanelets(
                parsed, lanelet_map, manager.routing_graph
            )
            if self._ids or not self._warn_if_empty:
                logger.info("%s: %d lanelet(s)", self._name, len(self._ids))
            else:
                # A source places nothing on it and a sink removes nothing:
                # said, rather than a run without the traffic it asked for
                # and no word why (#2765: a source wholly inside its sink).
                logger.warning(
                    "%s: the constraints match no vehicle lanelet on this map",
                    self._name,
                )
        return self._ids

    def contains(self, x: float, y: float, z: Optional[float] = None) -> bool:
        """Whether the CARLA position ``(x, y, z)`` lies on one of the lanelets.

        By its elevation *z* too, as
        :func:`~autoware_carla_scenario.coordinate.on_lanelet` reads it: a
        point on a road under a region's overpass is not on the region.
        Without *z* (``None``), by ``(x, y)`` alone.
        """
        from ..coordinate import CarlaWorldPose, on_lanelet  # noqa: PLC0415

        by_height = z is not None
        pose = CarlaWorldPose(x=x, y=y, z=z if z is not None else 0.0, yaw=0.0)
        return any(
            on_lanelet(pose, lanelet_id, by_height=by_height)
            for lanelet_id in self.lanelet_ids
        )


class _BackendAction(BaseAction):
    """An action that acts through the run's traffic backend.

    Like OpenSCENARIO's traffic actions it lasts until it is stopped: with no
    *until* it runs for the rest of the run, where an ordinary action with
    none is over on the tick after it fired.
    """

    REISSUES_BY_DEFAULT = True

    _backend: Optional[TrafficBackend]

    def __init__(
        self, label: str, *, until: Optional[BaseCondition] = None, **kwargs: Any
    ) -> None:
        stop: BaseCondition
        if until is not None:
            stop = until
        else:
            stop = NeverCondition()
        super().__init__(label, until=stop, **kwargs)
        self._backend: Optional["TrafficBackend"] = None

    @property
    def needs_tick_loop(self) -> bool:
        """``False``: registered for initialization, a source places its
        initial vehicles (a sink clears its lanelets) once and stops there,
        as the module says; on the tick loop it runs until *until*."""
        return False

    def set_traffic_backend(self, backend: "TrafficBackend") -> None:
        """Inject the run's traffic backend; the scenario does this on registration."""
        self._backend = backend

    def _require_backend(self) -> Optional["TrafficBackend"]:
        if self._backend is None:
            logger.warning(
                "%s '%s': no traffic backend; register it on a scenario",
                type(self).__name__,
                self.label,
            )
        return self._backend


class TrafficSourceAction(_BackendAction):
    """Create background vehicles on the vehicle lanelets *constraints* match.

    Args:
        constraints: Sweep constraints, as YAML mappings or parsed constraints.
            Every one has to hold (an implicit ``and``), on a lanelet vehicles
            drive on: crosswalks, walkways, road shoulders and the like are
            never picked (:class:`LaneletRegion`).
        initial_vehicles: Vehicles placed at once on the first tick the action
            runs -- of its first run only: a later run of a ``once=False``
            source places none (the next run of the scenario, after
            :meth:`reset`, places them again).
        vehicles_per_minute: Then, the rate at which more are added while it
            runs, in simulated time.  ``0`` places only the initial ones.
            Only the time a run lasts counts: a ``once=False`` source starting
            another run owes nothing for the time it was idle in between.
        max_vehicles: The most background vehicles on the road at once -- this
            source's and any other's -- past which it adds none; ``None`` for
            no limit.
        speed_kmh: The speed each drives at: the traffic model may hold it
            below that (a queue, a bend, a red light), and SUMO also caps it
            at its lane's speed limit times its speed factor, where the
            TrafficManager does not (``spawn_background``).  At least
            :data:`~autoware_carla_scenario.constants.MIN_BACKGROUND_SPEED_KMH`
            (1 km/h) and finite: a vehicle that never moves is no traffic.
        min_gap_m: The least distance from a new vehicle to any other one.
        blueprint: CARLA blueprint, or ``None`` for the backend's own.
        seed: Seeds the choice of lanelet and position, for a reproducible run;
            ``None`` (default) takes the run's seed
            (:mod:`~autoware_carla_scenario.seed`).  The draws come from a
            stream of the seed keyed by *label*
            (:func:`~autoware_carla_scenario.seed.derived_seed`), not from
            the seed itself: two sources given the same seed -- or both
            following the run's -- place apart, and none draws what the
            traffic backend draws from the run's seed for how its vehicles
            drive (#2798).  The same seed and label place the same.
        avoid: A sink's constraints, which the source keeps clear of: no
            lanelet they match is part of its region, and a spot on one of
            their lanelets -- where a lanelet of the region overlaps it in
            shape, without sharing its id -- is not taken, so the sink does
            not remove a vehicle on its next tick that the source has just
            placed (#2765).  Where the two do not overlap, in lanelet ids or
            in shape, the source's lanelets are the same, in the same order,
            and so are its seeded draws.  It holds for the whole of the
            source's run, also once the sink has stopped.  ``None`` (default)
            or an empty list avoids nothing.
        label, condition, timing, once, until, reissue: as for
            :class:`~autoware_carla_scenario.actions.base.BaseAction`, except
            that with no *until* it runs until the scenario ends.  It reissues
            by default: each tick of its run is a tick it may add a vehicle on.

    Raises:
        ValueError: If *initial_vehicles*, *max_vehicles* (when given) or
            *seed* (when given) is not a whole number (``2`` or ``2.0``, read
            as 2; not ``2.5``, NaN, infinity or a boolean) or is negative,
            *vehicles_per_minute* or *min_gap_m* is negative, not finite or
            not a number (a bool, a string), or *speed_kmh* is below 1 km/h,
            not finite or not a number.  The error names the parameter.
    """

    _region: LaneletRegion
    _avoid: Optional[LaneletRegion]
    _initial: int
    _rate: float
    _max: Optional[int]
    _speed_kmh: float
    _min_gap: float
    _blueprint: Optional[str]
    _seed: int  # the seed given, or the run's
    _stream_seed: int  # what _rng is seeded with: derived_seed of _seed
    _rng: random.Random
    _handles: set[str]
    _started: bool
    _last_time: Optional[float]
    _owed: float
    _warned_short: bool  # the first shortfall of this run said
    _short_total: int  # vehicles due this run that found no spot
    _short_first: int  # of them, the ones the first warning counted

    def __init__(
        self,
        constraints: Constraints,
        *,
        initial_vehicles: int = 0,
        vehicles_per_minute: float = 0.0,
        max_vehicles: Optional[int] = None,
        speed_kmh: float = 30.0,
        min_gap_m: float = 15.0,
        blueprint: Optional[str] = None,
        seed: Optional[int] = None,
        avoid: Optional[Constraints] = None,
        label: str = "traffic_source",
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        once: bool = True,
        until: Optional[BaseCondition] = None,
        reissue: Optional[bool] = None,
    ) -> None:
        # Whole numbers, read as ints: 2.5, NaN or True passed `< 0` and
        # reached range() mid-run, after the world was up (#1492).
        initial_vehicles = _vehicle_count("initial_vehicles", initial_vehicles)
        # NaN passes `< 0`, and NaN or infinity would fail int() on a later
        # tick, mid-run (#1321).
        # A bool or a string is no rate (#3290): True would read as 1.
        vehicles_per_minute = finite_number_setting(
            "vehicles_per_minute", vehicles_per_minute
        )
        if vehicles_per_minute < 0:
            raise ValueError(
                f"vehicles_per_minute must be finite and not negative, "
                f"not {vehicles_per_minute!r}"
            )
        if max_vehicles is not None:
            max_vehicles = _vehicle_count("max_vehicles", max_vehicles)
        # Checked as the config's background_traffic.seed is: int() alone
        # would read 2.5 or True as a seed.
        if seed is not None:
            seed = check_seed("seed", seed)
        speed_kmh = check_background_speed(speed_kmh)
        # A NaN gap would let every spot through: no distance is below it.
        min_gap_m = finite_number_setting("min_gap_m", min_gap_m)
        if min_gap_m < 0:
            raise ValueError(
                f"min_gap_m must be finite and not negative, not {min_gap_m!r}"
            )
        super().__init__(
            label,
            condition=condition,
            timing=timing,
            once=once,
            until=until,
            reissue=reissue,
        )
        name = f"{type(self).__name__} '{self.label}'"
        # Refused when empty before the avoided ones are added: with them the
        # list is never empty, and [] would take every road lanelet (#2191).
        own = parse_constraints(constraints)
        if not own:
            raise ValueError("a lanelet region needs at least one constraint")
        avoided = [] if avoid is None else parse_constraints(avoid, "avoid")
        if avoided:
            from ..sweeper.constraints import (  # noqa: PLC0415
                AndConstraint,
                NotConstraint,
            )

            # Anded with the source's own: find_matching_lanelets gives the
            # lanelets sorted, so dropping the avoided ones leaves the rest in
            # their order (#2765).
            outside = NotConstraint(constraint=AndConstraint(tuple(avoided)))
            self._region = LaneletRegion([*own, outside], name=name)
            self._avoid: Optional[LaneletRegion] = LaneletRegion(
                avoided, name=f"{name}, avoided", warn_if_empty=False
            )
        else:
            self._region = LaneletRegion(own, name=name)
            self._avoid = None
        self._initial = initial_vehicles
        self._rate = vehicles_per_minute / 60.0
        self._max = max_vehicles
        self._speed_kmh = speed_kmh
        self._min_gap = min_gap_m
        self._blueprint = blueprint
        self._seed = resolve_seed(seed)
        self._stream_seed = derived_seed(self._seed, TRAFFIC_SOURCE_STREAM, self.label)
        self._rng = random.Random(self._stream_seed)
        self._handles: set[str] = set()
        self._started = False
        self._last_time: Optional[float] = None
        self._owed = 0.0
        self._warned_short = False
        self._short_total = 0
        self._short_first = 0

    def reset(self) -> None:
        """Start the next run as the first (:meth:`BaseAction.reset`): its
        initial vehicles placed again, the same draws from the seed."""
        BaseAction.reset(self)
        self._rng = random.Random(self._stream_seed)
        self._handles = set()
        self._started = False
        self._last_time = None
        self._owed = 0.0
        self._warned_short = False
        self._short_total = 0
        self._short_first = 0

    def close(self) -> None:
        """As :meth:`BaseAction.close`, and say, at the run's end, how many
        vehicles in all found no spot, where more did after the first
        warning (:meth:`_report_shortfall`)."""
        super().close()
        if self._short_total > self._short_first:
            logger.warning(
                "%s: %d background vehicle(s) due in this run were not placed "
                "in all: no spot clear of min_gap_m=%g m",
                self.label,
                self._short_total,
                self._min_gap,
            )
        self._short_total = 0
        self._short_first = 0

    @property
    def spawned(self) -> int:
        """How many vehicles this source has created so far."""
        return len(self._handles)

    def execute(self, world: "carla.World") -> None:
        """Add the vehicles owed since the last tick, up to the limit."""
        backend = self._require_backend()
        if backend is None:
            return
        now = simulated_seconds(world)
        if not self._started:
            self._started = True
            self._last_time = now
            due = self._initial
        elif self._lifecycle is ActionState.STANDBY:
            # The trigger's call of a later run of a repeating source: the
            # rate counts from now, not from the end of the last run -- the
            # time it was idle in between is owed nothing (#2597).
            self._last_time = now
            self._owed = 0.0
            due = 0
        else:
            if self._last_time is not None and now is not None:
                self._owed += self._rate * max(now - self._last_time, 0.0)
            self._last_time = now
            # A running sum of rate * dt reads 0.9999999999999998 on the tick
            # a vehicle falls due, which int() took for 0: the vehicle came a
            # tick late.  A tolerance of 1e-9 vehicles, as the run's clocks
            # allow 1e-9 s (#3319).
            due = int(self._owed + 1e-9)
            # A remainder of -2e-16 is the sum's error, not a vehicle owed back.
            self._owed = max(self._owed - due, 0.0)
        if due <= 0:
            return
        live = backend.background_vehicles(world)
        if self._max is not None:
            due = min(due, max(self._max - len(live), 0))
        # With each vehicle's height where it is known (None where not: one
        # SUMO's queue model holds), so a vehicle on another level of road
        # does not block a spawn (#1599).
        occupied: list[tuple[float, float, Optional[float]]] = []
        for position in live.values():
            occupied.append((position[0], position[1], position[2]))
        occupied += _vehicle_positions(world)
        added = 0
        for _ in range(due):
            handle = self._spawn_one(world, backend, occupied)
            if handle is None:
                continue
            self._handles.add(handle)
            added += 1
        if added:
            logger.info("%s: %d background vehicle(s) added", self.label, added)
        if added < due:
            self._report_shortfall(due, added)

    def _report_shortfall(self, due: int, added: int) -> None:
        """Say that this tick placed *added* of the *due* vehicles (#4185).

        The rest are dropped -- a rate source has already taken them off what
        it owes -- so a run would have less traffic than its config says, and
        no word why.  Warned on the first shortfall of a run; later ones, a
        rate source's on every tick of a full road, are counted and logged at
        debug level, and :meth:`close` gives the total.  An empty region has
        warned already (:class:`LaneletRegion`) and is not warned again.
        """
        if not self._region.lanelet_ids:
            return
        missed = due - added
        self._short_total += missed
        if self._warned_short:
            logger.debug(
                "%s: placed %d of %d background vehicle(s) due",
                self.label,
                added,
                due,
            )
            return
        self._warned_short = True
        self._short_first = missed
        logger.warning(
            "%s: placed %d of %d background vehicle(s) due: for %d no spot "
            "clear of min_gap_m=%g m (or one the backend would take) in %d "
            "tries each; lower min_gap_m or the number of vehicles, or give "
            "the source a larger region.  Further shortfalls of this run are "
            "counted, and the total given at its end",
            self.label,
            added,
            due,
            missed,
            self._min_gap,
            _SPAWN_ATTEMPTS,
        )

    def _spawn_one(
        self,
        world: "carla.World",
        backend: "TrafficBackend",
        occupied: list[tuple[float, float, Optional[float]]],
    ) -> Optional[str]:
        from ..coordinate import Lanelet2Pose, lanelet_length, to_carla_world  # noqa: PLC0415

        ids = self._region.lanelet_ids
        if not ids:
            return None
        for _ in range(_SPAWN_ATTEMPTS):
            lanelet_id = self._rng.choice(ids)
            length = lanelet_length(lanelet_id)
            if length > 2 * _END_MARGIN_M:
                s = self._rng.uniform(_END_MARGIN_M, length - _END_MARGIN_M)
            else:
                s = length / 2
            pose = to_carla_world(Lanelet2Pose(lanelet_id=lanelet_id, s=s))
            # On a lanelet of the region that overlaps an avoided one: the
            # sink would remove the vehicle on its next tick (#2765).
            avoid = self._avoid
            if avoid is not None and avoid.contains(pose.x, pose.y, pose.z):
                continue
            if _too_near(pose.x, pose.y, pose.z, occupied, self._min_gap):
                continue
            handle: Optional[str] = None
            handle = backend.spawn_background(
                world,
                pose.to_carla_transform(),
                speed_kmh=self._speed_kmh,
                blueprint=self._blueprint,
            )
            if handle is not None:
                placed_z: Optional[float] = pose.z  # the list's type
                occupied.append((pose.x, pose.y, placed_z))
                return handle
        return None


class TrafficSinkAction(_BackendAction):
    """Remove the background vehicles that are on the vehicle lanelets *constraints* match.

    Every background vehicle the run's backend has -- whichever source made it --
    is checked on each tick the sink runs.

    Args:
        constraints: Sweep constraints, as for :class:`TrafficSourceAction`:
            only vehicle lanelets count, so a vehicle crossing a crosswalk (a
            lanelet with no vehicle successor) is not removed there.
        label, condition, timing, once, until, reissue: as for
            :class:`~autoware_carla_scenario.actions.base.BaseAction`, except
            that with no *until* it runs until the scenario ends.
    """

    _region: LaneletRegion
    removed: int

    def __init__(
        self,
        constraints: Constraints,
        *,
        label: str = "traffic_sink",
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        once: bool = True,
        until: Optional[BaseCondition] = None,
        reissue: Optional[bool] = None,
    ) -> None:
        super().__init__(
            label,
            condition=condition,
            timing=timing,
            once=once,
            until=until,
            reissue=reissue,
        )
        self._region = LaneletRegion(
            constraints, name=f"{type(self).__name__} '{self.label}'"
        )
        self.removed = 0

    def reset(self) -> None:
        """Count the next run's removals from nothing (:meth:`BaseAction.reset`)."""
        BaseAction.reset(self)
        self.removed = 0

    def execute(self, world: "carla.World") -> None:
        """Take every background vehicle on the region off the road, but one
        an adversity drives: that one goes on a later tick, once handed back,
        if it is still on the region (#3419)."""
        backend = self._require_backend()
        if backend is None:
            return
        held = backend.released_background(world)
        for handle, (x, y, z) in backend.background_vehicles(world).items():
            if handle in held:
                continue
            if self._region.contains(x, y, z):
                backend.remove_background(world, handle)
                self.removed += 1


def _vehicle_count(key: str, value: int) -> int:
    """*value*, a source's vehicle count, as an ``int``: a whole number
    (:func:`~autoware_carla_scenario.seed.check_whole_number`), not negative.

    Raises:
        ValueError: naming *key*.
    """
    count = check_whole_number(key, value)
    if count < 0:
        raise ValueError(f"{key} must not be negative, got {value!r}")
    return count


def _too_near(
    x: float,
    y: float,
    z: float,
    occupied: list[tuple[float, float, Optional[float]]],
    gap: float,
) -> bool:
    """Whether a vehicle of *occupied* stands within *gap* (m, in plan) of the
    CARLA point ``(x, y, z)`` on the same level of road: one more than
    :data:`_OTHER_LEVEL_M` above or below it is on a deck over or under it
    (#1599).  One whose height is unknown (``None``) is placed in plan alone."""
    for px, py, pz in occupied:
        if math.hypot(x - px, y - py) >= gap:
            continue
        if pz is not None and abs(pz - z) > _OTHER_LEVEL_M:
            continue
        return True
    return False


def _vehicle_positions(
    world: "carla.World",
) -> list[tuple[float, float, Optional[float]]]:
    try:
        actors = world.get_actors().filter("vehicle.*")
    except Exception:  # noqa: BLE001
        return []
    out: list[tuple[float, float, Optional[float]]] = []
    for actor in actors:
        try:
            location = actor.get_location()
        except Exception:  # noqa: BLE001
            continue
        # One parked under the map until its spawn takes no room (#853).
        if location.z < HIDDEN_BELOW_M:
            continue
        z: Optional[float] = location.z  # the list's type
        out.append((location.x, location.y, z))
    return out
