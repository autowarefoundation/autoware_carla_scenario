"""Dataclass definitions for scenario parameters.

Each dataclass corresponds to a YAML config group and provides typed,
documented defaults.  Hydra composes the YAML into a plain config, which no
structured config types: the builder that
:func:`~autoware_carla_scenario.register_scenario` registers builds the
scenario's config class from the composed ``scenario`` mapping
(``config_cls(**scenario)``), as the pre-run check does first, so the class's
``__post_init__`` refuses a value before anything starts.

The **shared** configs (``ServerConfig``, ``MapConfig``, ``EntityConfig``,
``EgoVehicleConfig``, ``NpcVehicleConfig``, ``SweepConfig``) live in the public
:mod:`autoware_carla_scenario.scenario_config` module so that external scenario
packages can reuse them; import them from the top-level package::

    from autoware_carla_scenario import ServerConfig, MapConfig

This module defines only the *example-specific* scenario configs and the root
``ScenarioRunConfig`` (which composes the shared configs below).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from ..number_settings import finite_number_setting, number_setting

# The shared configs are imported because the composite configs in this module
# (``ScenarioRunConfig`` and ``IntersectionPassingConfig``) reference them.
from ..scenario_config import (
    EgoVehicleConfig,
    EntityConfig,
    MapConfig,
    NpcVehicleConfig,
    ServerConfig,
    SweepConfig,
    vehicle_type_setting,
    walker_type_setting,
)
from ..seed import check_seed, check_whole_number

# ---------------------------------------------------------------------------
# Bounds shared by the scenario configs
# ---------------------------------------------------------------------------

#: The kinds of adversity an NPC carries out
#: (:class:`~autoware_carla_scenario.examples.adversity.AdversityScenario`).
ADVERSITY_VEHICLE_KINDS = ("brake_check", "ignore_leader", "cut_in", "traffic_rule")

#: Every ``AdversityConfig.kind``: the NPC's, ``jaywalking`` (a pedestrian's)
#: and ``nade``.  The config refuses another kind when it is built, and the
#: scenario's setup again, as a backstop.
ADVERSITY_KINDS = (
    "brake_check",
    "ignore_leader",
    "cut_in",
    "traffic_rule",
    "jaywalking",
    "nade",
)


#: How long past ``AdversityConfig.nade_seconds``, when NADE's run passes, its
#: timeout fires at the earliest (s): a few ticks of slack, so the pass is
#: never raced by the timeout.
NADE_TIMEOUT_MARGIN_SECONDS = 5.0


#: Every ``CutInConfig.side``: the side of the ego the NPC comes from.  The
#: config refuses another side when it is built, and the scenario's setup
#: again, as a backstop.
CUT_IN_SIDES = ("left", "right")

#: How long after the green the traffic-light-compliance run first checks
#: that the ego has pulled away (s): its pass holds from
#: ``light_switch_delay_seconds`` plus this.  A timeout that fires by then
#: fails every run, so ``TrafficLightComplianceConfig`` refuses one (#2586).
GREEN_DEPARTURE_CHECK_SECONDS = 0.5

#: Every ``IntersectionPassingConfig.turn_direction`` but ``None`` (no
#: movement named): the movements the scenario's indicator checks know.  The
#: route steers the ego (``expected_route_lanelet_ids``, #4617); the config
#: refuses another direction when it is built.
TURN_DIRECTIONS = ("left", "right", "straight")


def _require_number(key: str, value: Union[float, bool, str]) -> float:
    """*value* of ``scenario.<key>``, a number, as a ``float``.

    A config dataclass is not coerced, so a field typed ``float`` holds
    whatever its mapping did (#1818): Hydra reads ``=true`` as a bool, which
    would pass as 1, ``=null`` as None and a quoted ``='10'`` as a string,
    which ``math.isfinite()`` refuses with a ``TypeError`` naming no key.  An
    int (Hydra reads ``=10`` as one) or a float is a number; a bool, a string
    or anything ``float()`` refuses is not, and an int too big for a float
    (``10**400``) is refused as not finite: the one check of a number
    setting, :func:`~autoware_carla_scenario.number_settings.number_setting`
    (#2398).

    Raises:
        ValueError: naming ``scenario.<key>``.
    """
    return number_setting(f"scenario.{key}", value)


def _require_finite(key: str, value: float) -> None:
    """Refuse *value* of ``scenario.<key>`` unless it is a finite number
    (:func:`~autoware_carla_scenario.number_settings.finite_number_setting`)."""
    finite_number_setting(f"scenario.{key}", value)


def _require_map_name(key: str, value: str) -> None:
    """Refuse *value* of ``scenario.<key>`` unless it is a map's name, a
    non-blank string: a dataclass is not coerced, so Hydra's ``=true`` or
    ``=10`` would otherwise be compared with ``map.name`` as text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"scenario.{key} must be a map name (map.name) or null, not {value!r}"
        )


def _require_positive(key: str, value: float) -> None:
    """Refuse *value* of ``scenario.<key>`` unless it is a number, finite and
    above 0.

    A threshold, distance or duration at 0 or below makes the check that
    reads it vacuous (#1815), or is refused only once CARLA is up (#1816);
    NaN fails every comparison, and so the ``<=`` too.
    """
    number = _require_number(key, value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"scenario.{key} must be finite and positive, not {value}")


def _require_not_negative(key: str, value: float) -> None:
    """Refuse *value* of ``scenario.<key>`` unless it is a number, finite and
    at least 0."""
    number = _require_number(key, value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"scenario.{key} must be finite and not negative, not {value}")


def _require_not_zero(key: str, value: float) -> None:
    """Refuse *value* of ``scenario.<key>`` unless it is a number, finite and
    not 0: a distance whose sign is ignored, at 0 on the line it is measured
    from."""
    number = _require_number(key, value)
    if not math.isfinite(number) or number == 0.0:
        raise ValueError(f"scenario.{key} must be finite and not 0, not {value}")


def _require_vehicle_type(key: str, value: str, default: str) -> str:
    """*value* of ``scenario.<key>``, a vehicle's blueprint: *default* when
    null, else a ``vehicle.*`` blueprint id
    (:func:`~autoware_carla_scenario.scenario_config.vehicle_type_setting`),
    which the spawn would otherwise refuse once CARLA is up (#3880)."""
    return vehicle_type_setting(f"scenario.{key}", value, default)


def _require_walker_type(key: str, value: str, default: str) -> str:
    """*value* of ``scenario.<key>``, a pedestrian's blueprint: *default*
    when null, else a ``walker.*`` blueprint id or ``auto``, ``auto:child``
    or ``auto:adult``
    (:func:`~autoware_carla_scenario.scenario_config.walker_type_setting`),
    which the pedestrian would otherwise refuse once CARLA is up (#3880)."""
    return walker_type_setting(f"scenario.{key}", value, default)


def _require_bool(key: str, value: bool) -> None:
    """Refuse *value* of ``scenario.<key>`` unless it is a boolean.

    A config dataclass is not coerced, and a switch is read by its truth, so
    a quoted ``='false'`` (or any text) would turn it on (#1946, #2672).
    """
    if not isinstance(value, bool):
        raise ValueError(f"scenario.{key} must be true or false, got {value!r}")


def _require_lanelet_id(key: str, value: int) -> int:
    """*value* of ``scenario.<key>``, a lanelet id, checked and returned as an
    ``int``: a whole number
    (:func:`~autoware_carla_scenario.seed.check_whole_number`), not a bool,
    which would name lanelet 1 or 0, a string or a fraction (#2672)."""
    return check_whole_number(f"scenario.{key}", value)


def _require_list(key: str, value: Any) -> list[Any]:
    """*value* of ``scenario.<key>``, a list key, as a list of its items.

    A Python list or tuple, or OmegaConf's ``ListConfig``, is taken; a
    mapping, which would be iterated over its keys, a string, iterated over
    its characters, or a scalar is refused, naming the key (#3881).  A
    ``None`` is the caller's to read: what null means differs by key.
    """
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, Sequence
    ):
        raise ValueError(f"scenario.{key} must be a list, got {value!r}")
    return list(value)


def _require_count(key: str, value: int) -> None:
    """Refuse *value* of ``scenario.<key>`` unless it is a whole number (an
    int, not a bool, which would pass as 1 or 0) of at least 1."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"scenario.{key} must be a whole number, got {value!r}")
    if value < 1:
        raise ValueError(f"scenario.{key} must be at least 1, not {value}")


# ---------------------------------------------------------------------------
# Scenario-specific configs
# ---------------------------------------------------------------------------


@dataclass
class IntersectionPassingConfig:
    """Parameters for the intersection-passing scenario.

    Supports straight-through, left-turn, and right-turn variants via the
    optional ``turn_direction`` field.
    """

    name: str = "intersection_passing"

    #: Ordered lanelets the ego is expected to traverse.
    expected_route_lanelet_ids: list[int] = field(default_factory=lambda: [460, 265])

    #: Pass only once the ego is on the route's last lanelet itself -- its
    #: lane, and so its direction -- not anywhere on that lanelet's road.  A
    #: turn onto the oncoming lane of the right road passes otherwise.
    pass_on_last_lanelet: bool = False

    #: Fail-safe timeout in seconds.
    timeout_seconds: float = 5.0

    #: Minimum speed (km/h) — scenario fails if ego drops below this.
    #: ``None`` disables the speed check.
    min_speed_kmh: float | None = None

    #: Grace period (seconds) before the minimum-speed check activates.
    #: Gives the ego time to reach cruising speed after spawn.
    speed_check_delay_seconds: float = 0.3

    #: The movement through the intersection: ``"left"``, ``"right"`` or
    #: ``"straight"``; ``None`` names none.  It steers nothing -- the ego
    #: follows ``expected_route_lanelet_ids`` (#4617) -- and is what the
    #: indicator checks below judge the turn by.
    turn_direction: str | None = None

    #: From this many metres before the junction (the start of the route's
    #: first junction lanelet, where its stop line is; the route's first
    #: lanelet when none is tagged ``turn_direction``) until it is on that
    #: lanelet,
    #: the ego must show the turn indicator of ``turn_direction``; the run
    #: fails once it has not for ``turn_indicator_grace_seconds``, and as it
    #: enters the junction if it never showed it on that approach (one fast
    #: enough is through it before the grace runs out).  In the junction the
    #: indicator is ``max_turn_indicator_changes``' to judge.
    #: ``None`` checks nothing; otherwise finite and above 0.  Needs a
    #: ``"left"`` or ``"right"`` turn.
    turn_indicator_before_m: float | None = None

    #: How long the indicator may be wrong before the run fails, in seconds:
    #: a blink of the command, not a turn without one.
    turn_indicator_grace_seconds: float = 0.5

    #: The run fails once the steering applied to the ego has turned back
    #: this many times (the ``steering_reversals`` metric, docs/metrics.md),
    #: counted from the start until the run passes.  ``None`` checks nothing.
    max_steering_reversals: int | None = None

    #: The run fails once the ego's turn indicators have changed this many
    #: times (the ``turn_indicator_changes`` metric), counted apart from the
    #: steering, from the start until the run passes.  ``None`` checks
    #: nothing.
    max_turn_indicator_changes: int | None = None

    #: Fail the run once the ego, not yet out of the junction -- on the road
    #: of the route's last lanelet, any of its lanes -- has shown the
    #: indicator of the other side for ``turn_indicator_grace_seconds``: a
    #: left turn signalled right.  Out of it, the other side's indicator is
    #: the next turn's.  Needs a ``"left"`` or ``"right"`` turn.
    opposite_turn_indicator_fails: bool = False

    #: Optional list of NPC vehicles to spawn in the scenario.
    #: Empty by default for backwards compatibility with existing YAML configs.
    npc_vehicles: list[NpcVehicleConfig] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Convert raw dicts from OmegaConf into NpcVehicleConfig instances,
        and refuse a value the scenario would refuse or never act on, naming
        its key (#1815, #1816)."""
        npc_vehicles: list[NpcVehicleConfig] = []
        raw_npc_vehicles: Any = self.npc_vehicles
        # Null is the default, no NPCs (#2143, #3881).
        for i, v in enumerate(
            []
            if raw_npc_vehicles is None
            else _require_list("npc_vehicles", raw_npc_vehicles)
        ):
            if not isinstance(v, Mapping) and not isinstance(v, NpcVehicleConfig):
                # A bare number or string would reach setup() as it is (#1984).
                raise ValueError(
                    f"scenario.npc_vehicles[{i}] must be a mapping of an NPC "
                    f"vehicle's settings, got {v!r}"
                )
            try:
                npc_vehicles.append(
                    NpcVehicleConfig(**v) if isinstance(v, Mapping) else v
                )
            except ValueError as exc:
                # Named by its key, as a run's other refusals are (#1809).
                raise ValueError(f"scenario.npc_vehicles[{i}].{exc}") from None
            except TypeError as exc:
                # A key NpcVehicleConfig does not take: a value it does take
                # is checked as a ValueError naming its key (#2193).
                raise ValueError(f"scenario.npc_vehicles[{i}]: {exc}") from None
        self.npc_vehicles = npc_vehicles
        raw_route: Any = self.expected_route_lanelet_ids
        # Null names no lanelet, as an empty list does: the default route is
        # the fixture map's, no other map's (#3881).
        route = (
            []
            if raw_route is None
            else _require_list("expected_route_lanelet_ids", raw_route)
        )
        if len(route) == 0:
            # setup() reads the route's first and last lanelet, and builds the
            # pass condition from one per lanelet: an empty route fails only
            # once CARLA is up, naming no key.
            raise ValueError(
                "scenario.expected_route_lanelet_ids must name at least one "
                f"lanelet, not {raw_route!r}"
            )
        self.expected_route_lanelet_ids = [
            _require_lanelet_id(f"expected_route_lanelet_ids[{i}]", lanelet_id)
            for i, lanelet_id in enumerate(route)
        ]
        _require_bool("pass_on_last_lanelet", self.pass_on_last_lanelet)
        _require_positive("timeout_seconds", self.timeout_seconds)
        min_speed_kmh = self.min_speed_kmh
        if min_speed_kmh is not None:
            # At 0 or below the ego is never slower: the check never fires.
            _require_positive("min_speed_kmh", min_speed_kmh)
        # ElapsedTimeCondition's bound, whether or not min_speed_kmh is set.
        _require_positive("speed_check_delay_seconds", self.speed_check_delay_seconds)
        turn_direction = self.turn_direction
        if turn_direction is not None and turn_direction not in TURN_DIRECTIONS:
            # A movement the indicator checks know (a bare KeyError, #1818).
            raise ValueError(
                f"scenario.turn_direction must be one of "
                f"{', '.join(TURN_DIRECTIONS)} or null, not {turn_direction!r}"
            )
        turn_indicator_before_m = self.turn_indicator_before_m
        if turn_indicator_before_m is not None:
            # At 0 or below the ego is never "that close and not yet in the
            # junction": near_junction never latches, and the check fails the
            # run on junction entry even while the ego signals.
            _require_positive("turn_indicator_before_m", turn_indicator_before_m)
        if self.turn_indicator_before_m is not None and self.turn_direction not in (
            "left",
            "right",
        ):
            raise ValueError(
                "scenario.turn_indicator_before_m needs scenario.turn_direction "
                f"left or right, not {self.turn_direction!r}"
            )
        _require_positive(
            "turn_indicator_grace_seconds", self.turn_indicator_grace_seconds
        )
        for name, limit in (
            ("max_steering_reversals", self.max_steering_reversals),
            ("max_turn_indicator_changes", self.max_turn_indicator_changes),
        ):
            if limit is not None:
                _require_count(name, limit)
        # Read by its truth, so the text "false" would turn it on (#1946).
        _require_bool(
            "opposite_turn_indicator_fails", self.opposite_turn_indicator_fails
        )
        if self.opposite_turn_indicator_fails and self.turn_direction not in (
            "left",
            "right",
        ):
            raise ValueError(
                "scenario.opposite_turn_indicator_fails needs "
                f"scenario.turn_direction left or right, not {self.turn_direction!r}"
            )
        if (
            self.turn_indicator_before_m is not None
            and self.max_turn_indicator_changes is not None
            and self.max_turn_indicator_changes < 3
        ):
            # Its own on and off are two changes of a turn that signals.
            raise ValueError(
                "scenario.max_turn_indicator_changes must be at least 3 with "
                "scenario.turn_indicator_before_m: the turn's own indicator on "
                "and off are two changes"
            )


@dataclass
class TrafficLightComplianceConfig:
    """Parameters for the traffic-light-compliance scenario."""

    name: str = "traffic_light_compliance"

    #: Delay (seconds) before switching traffic lights from red to green.
    light_switch_delay_seconds: float = 3.0

    #: Fail-safe timeout in seconds: the scenario's own timeout, so the run's
    #: default timeout is not added on top of it.  It must be above
    #: ``light_switch_delay_seconds`` plus
    #: :data:`GREEN_DEPARTURE_CHECK_SECONDS`, when the run can first pass.
    #: Ignored when
    #: ``timeout_after_green_seconds`` is set -- a ``scenario.timeout_seconds=``
    #: override then no longer caps the run.
    timeout_seconds: float = 5.0

    #: Speed (km/h) the ego must reach after green when
    #: ``departure_speed_kmh`` is unset.  Moving on red no longer fails a run
    #: by itself: crossing the stop line does (``stop_zone_min_m``).
    moving_speed_kmh: float = 1.0

    #: Speed (km/h) the ego must reach after the light turns green for the run
    #: to pass, before ``timeout_seconds``. ``None`` uses ``moving_speed_kmh``,
    #: which passes a mere creep; set it higher to require a real departure.
    departure_speed_kmh: float | None = None

    #: Deprecated and unused: the run no longer fails on the ego moving on red
    #: after this many seconds, but on its front bumper crossing the stop line.
    #: Kept so a config that sets it still loads.
    merging_time_seconds: float = 0.5

    #: The stop zone: where the ego's front bumper has to stand still before
    #: the light turns green, as metres before the stop line
    #: (:data:`~autoware_carla_scenario.measures.STOP_LINE_DISTANCE_M`), from
    #: ``stop_zone_min_m`` to ``stop_zone_max_m``.  Standing still farther
    #: back until the green fails the run.
    stop_zone_min_m: float = 0.0

    #: The far end of the stop zone (``stop_zone_min_m``): 5 m takes in
    #: where CARLA's Traffic Manager stops.  It brakes once the ego's box
    #: meets the light's trigger box, which ue58-dev puts 4.5 m to 1.5 m
    #: before the stop line, so the front bumper comes to rest about 3.6 m
    #: before it (CARLA 1.0 and ue5-dev put the box on the line of a
    #: left-hand-traffic road).
    stop_zone_max_m: float = 5.0

    #: How far (metres) the front bumper may pass the stop line while the
    #: light is red before the run fails for running the red.  Up to this far
    #: past it counts as at the line (0 m) for the stop zone.
    stop_line_tolerance_m: float = 0.0

    #: Seconds the ego has to stand still (at ``standstill_speed_mps`` or
    #: less, as :class:`~autoware_carla_scenario.StandstillCondition` counts
    #: it) in the stop zone before the green for it to count as stopped there.
    #: Once it has, it may move again (short of crossing the line on red).
    standstill_seconds: float = 0.5

    #: The speed (m/s) at or below which the ego stands still
    #: (:class:`~autoware_carla_scenario.StandstillCondition`'s
    #: ``speed_threshold``).
    standstill_speed_mps: float = 0.1

    #: Where the ego starts, as
    #: :data:`~autoware_carla_scenario.measures.STOP_LINE_DISTANCE_M` reads it:
    #: metres from its front bumper to the stop line ahead, along its lane.
    #: The ego is moved along the lane its spawn pose is on to read it,
    #: keeping its lateral offset and heading
    #: (:func:`~autoware_carla_scenario.place_at_stop_line_distance`).  It
    #: must be above 0: the measure stops reading at the line.
    #: ``None`` leaves the spawn pose as it is.
    stop_line_distance_m: float | None = None

    #: The fail-safe timeout counted from the green light instead:
    #: ``light_switch_delay_seconds`` plus this, in seconds, in place of
    #: ``timeout_seconds``, so a sweep that draws the delay keeps the time
    #: the ego has to pull away.  ``None`` uses ``timeout_seconds``.  It
    #: must be above :data:`GREEN_DEPARTURE_CHECK_SECONDS`.
    #:
    #: When set, the run lasts until this limit however short
    #: ``timeout_seconds`` is: the scenario registers its own timeout, so
    #: ``ScenarioRunner`` adds no default, and neither ``timeout_seconds`` (a
    #: ``scenario.timeout_seconds=`` override included) nor a
    #: ``run_scenario``/``ScenarioQueue.add`` timeout caps it.  A sweep's
    #: ``sweep.job_timeout_seconds`` still guards each job on the wall clock.
    timeout_after_green_seconds: float | None = None

    def __post_init__(self) -> None:
        """Refuse a value the scenario would refuse once CARLA is up, or one
        that passes an ego standing still at the green, naming its key
        (#1815, #1816)."""
        _require_positive("timeout_seconds", self.timeout_seconds)
        # The green's ElapsedTimeCondition.
        _require_positive("light_switch_delay_seconds", self.light_switch_delay_seconds)
        # At 0 or below an ego standing still has "reached" it.
        _require_positive("moving_speed_kmh", self.moving_speed_kmh)
        departure_speed_kmh = self.departure_speed_kmh
        if departure_speed_kmh is not None:
            _require_positive("departure_speed_kmh", departure_speed_kmh)
        timeout_after_green_seconds = self.timeout_after_green_seconds
        if timeout_after_green_seconds is not None:
            # Below 0 the run times out before the light turns green.
            _require_positive(
                "timeout_after_green_seconds", timeout_after_green_seconds
            )
            # The pass first holds GREEN_DEPARTURE_CHECK_SECONDS after the
            # green: a timeout by then fails every run (#2586).
            if timeout_after_green_seconds <= GREEN_DEPARTURE_CHECK_SECONDS:
                raise ValueError(
                    "scenario.timeout_after_green_seconds "
                    f"({timeout_after_green_seconds}) must be above "
                    f"{GREEN_DEPARTURE_CHECK_SECONDS} s: the run passes only "
                    "once the ego has pulled away that long after the green"
                )
        elif (
            self.timeout_seconds
            <= self.light_switch_delay_seconds + GREEN_DEPARTURE_CHECK_SECONDS
        ):
            # The same, counted from the start (#2586).
            raise ValueError(
                f"scenario.timeout_seconds ({self.timeout_seconds}) must be "
                "above scenario.light_switch_delay_seconds "
                f"({self.light_switch_delay_seconds}) plus "
                f"{GREEN_DEPARTURE_CHECK_SECONDS} s: the run passes only once "
                "the ego has pulled away that long after the green; set "
                "scenario.timeout_after_green_seconds to count the timeout "
                "from the green instead"
            )
        # StopLineWatch's, which takes a NaN zone that nothing is ever in.
        for key, value in (
            ("stop_zone_min_m", self.stop_zone_min_m),
            ("stop_zone_max_m", self.stop_zone_max_m),
        ):
            _require_finite(key, value)
        if self.stop_zone_min_m > self.stop_zone_max_m:
            raise ValueError(
                f"scenario.stop_zone_min_m ({self.stop_zone_min_m}) is past "
                f"scenario.stop_zone_max_m ({self.stop_zone_max_m})"
            )
        _require_not_negative("stop_line_tolerance_m", self.stop_line_tolerance_m)
        # The StandstillCondition's.
        _require_positive("standstill_seconds", self.standstill_seconds)
        _require_not_negative("standstill_speed_mps", self.standstill_speed_mps)
        stop_line_distance_m = self.stop_line_distance_m
        if stop_line_distance_m is not None:
            # place_at_stop_line_distance's, which refuses one not above 0
            # only once CARLA is up, and takes a bool, naming no key.  At 0
            # the ego is placed on the line, where the measure stops reading
            # (#3857).
            _require_positive("stop_line_distance_m", stop_line_distance_m)


@dataclass
class LaneChangeConfig:
    """Parameters for the lane-change scenario."""

    name: str = "lane_change"

    #: Direction of the lane change (``"left"`` or ``"right"``).
    direction: str = "left"

    #: Expected outcome: ``"success"`` expects the lane change to complete,
    #: ``"fail"`` expects it to NOT complete (scenario passes if lane change
    #: does not happen within the timeout).
    expect: str = "success"

    #: Fail-safe timeout in seconds.
    timeout_seconds: float = 10.0

    def __post_init__(self) -> None:
        """Refuse an unknown ``direction`` or ``expect``, or a timeout that is
        not positive, naming its key.

        ``lane_change.py`` checks the failure outcome only for ``"fail"``, so
        without this a typo (``"fial"``) would check the opposite outcome.
        """
        if self.direction not in ("left", "right"):
            raise ValueError(
                "scenario.direction must be 'left' or 'right', "
                f"not {self.direction!r}"
            )
        if self.expect not in ("success", "fail"):
            raise ValueError(
                f"scenario.expect must be 'success' or 'fail', not {self.expect!r}"
            )
        _require_positive("timeout_seconds", self.timeout_seconds)


#: How close to the pass point the ego of ``pedestrian_dart_out`` has to come
#: for the run to pass (m): the width of a lane.
DART_OUT_PASS_RADIUS_M = 3.0


@dataclass
class PedestrianDartOutConfig:
    """Parameters for the pedestrian dart-out scenario."""

    name: str = "pedestrian_dart_out"

    #: How far ahead of the ego's spawn, along its lanelet, the pedestrian
    #: waits at the kerb (m): above 0.  The crossing and the pass point
    #: (``pass_beyond_m`` past it) must lie on the spawn lanelet, which the
    #: scenario's setup checks against the lanelet's length.
    pedestrian_ahead_m: float = 35.0

    #: The pedestrian's distance from the lane's centreline, on its kerb side
    #: (m): the right of the direction of travel in right-hand traffic, the
    #: left in left-hand traffic, by the OpenDRIVE road's ``rule``.  Half a
    #: lane and a little more puts it at the kerb of a lane at the road's edge.
    #: The sign is ignored (``-3.0``, the old right-hand value, is 3 m too).
    pedestrian_offset_m: float = 3.0

    #: The pedestrian steps out once the ego is this close to it (m).
    trigger_distance_m: float = 20.0

    #: Walking speed into the road (m/s); a run, not a stroll.
    walk_speed_ms: float = 2.0

    #: The pedestrian turns back when a vehicle's time to collision with it,
    #: along the road, is at most this (s); ``None``: not by TTC.  See
    #: :class:`~autoware_carla_scenario.actions.WalkStraightAction`.
    turn_back_ttc_s: Optional[float] = None

    #: The pedestrian turns back when a vehicle is at most this far from it
    #: along the road (m); ``None``: not by distance.
    turn_back_distance_m: Optional[float] = None

    #: How far onto the road, from the kerb, the pedestrian may be and still
    #: turn back (m).
    turn_back_within_m: float = 1.0

    #: CARLA blueprint of the pedestrian: one CARLA 0.9 and 0.10 both ship.
    #: A ``walker.*`` id, or ``auto``, ``auto:child`` or ``auto:adult``; null
    #: is this default.
    walker_type: str = "walker.pedestrian.0015"

    #: How far past the pedestrian's crossing line, on the ego's own lanelet,
    #: the pass point lies (m): the run passes once the ego is within 3 m of
    #: it.  At least 3, else the run passes before the ego reaches the
    #: crossing; no further than the lanelet's end.
    pass_beyond_m: float = 10.0

    #: Fail-safe timeout in seconds.
    timeout_seconds: float = 25.0

    def __post_init__(self) -> None:
        """Refuse a value the scenario would refuse once CARLA is up, or one
        with which the pedestrian never darts out, naming its key (#1815,
        #1816)."""
        # Along the lanelet from the ego's spawn, strictly ahead of it: at or
        # behind the spawn, the pass point is where the ego already is, and
        # the run passes on the first tick (#2586).  NaN puts it nowhere.
        _require_positive("pedestrian_ahead_m", self.pedestrian_ahead_m)
        # The sign is ignored; at 0 the pedestrian stands on the lane's
        # centre, facing off the road in right-hand traffic.
        _require_not_zero("pedestrian_offset_m", self.pedestrian_offset_m)
        # A distance (unsigned) never below 0: the trigger would never fire.
        _require_positive("trigger_distance_m", self.trigger_distance_m)
        # At 0 the pedestrian stays at the kerb.
        _require_positive("walk_speed_ms", self.walk_speed_ms)
        # Below 0 the pass point lies before the crossing; within the pass
        # radius of it, the run passes before the ego reaches the pedestrian
        # (#2882).
        _require_not_negative("pass_beyond_m", self.pass_beyond_m)
        if self.pass_beyond_m < DART_OUT_PASS_RADIUS_M:
            raise ValueError(
                f"scenario.pass_beyond_m must be at least {DART_OUT_PASS_RADIUS_M} "
                "with the run passing within that distance of the pass point: "
                "nearer the crossing, it passes before the ego reaches the "
                f"pedestrian, not {self.pass_beyond_m}"
            )
        # WalkStraightAction's.
        turn_back_ttc_s = self.turn_back_ttc_s
        if turn_back_ttc_s is not None:
            _require_not_negative("turn_back_ttc_s", turn_back_ttc_s)
        turn_back_distance_m = self.turn_back_distance_m
        if turn_back_distance_m is not None:
            _require_not_negative("turn_back_distance_m", turn_back_distance_m)
        _require_not_negative("turn_back_within_m", self.turn_back_within_m)
        _require_positive("timeout_seconds", self.timeout_seconds)
        self.walker_type = _require_walker_type(
            "walker_type", self.walker_type, "walker.pedestrian.0015"
        )


@dataclass
class CutInConfig:
    """Parameters for the cut-in scenario."""

    name: str = "cut_in"

    #: The side of the ego the NPC comes from (``"left"`` or ``"right"``).
    side: str = "left"

    #: The lanelet beside the ego's spawn lanelet the NPC starts on, on
    #: ``side``: the scenario's setup refuses any other (the default, 0, names
    #: none).  A sweep binds it to the lane beside the pick (``adjacent``
    #: binding).
    npc_lanelet_id: int = 0

    #: How far ahead of the ego the NPC starts, along its lanelet (m): its
    #: ``s`` less the ego's.  A raw setting -- the lanelets beside each other
    #: need not be the same length, so on a curve this is not the gap measured.
    npc_ahead_m: float = 10.0

    #: The gap the NPC starts at, as ``vehicle_ahead_gap_m`` measures it (m):
    #: bumper to bumper along the ego's lane.  When given it replaces
    #: :attr:`npc_ahead_m`, and the NPC's ``s`` is solved for so the measure
    #: reads exactly this at the start (``place_at_vehicle_ahead_gap``).
    npc_gap_m: float | None = None

    #: NPC blueprint (a ``vehicle.*`` id; null is this default) and starting
    #: speed.
    npc_vehicle_type: str = "vehicle.mini.cooper"
    npc_initial_speed_kmh: float = 30.0

    #: The NPC changes into the ego's lane this long after the start (s).
    cut_in_after_seconds: float = 2.0

    #: The run passes once the NPC has been on the ego's lane this long
    #: without a collision (s).
    hold_seconds: float = 3.0

    #: Fail-safe timeout in seconds.
    timeout_seconds: float = 20.0

    #: Fail when the ego leaves the lanes ahead of it: its spawn lanelet and
    #: the lanelets that follow it (:func:`lanelets_ahead`) -- a lane change,
    #: a turn onto a lanelet that does not follow it, or leaving the road.
    fail_on_leaving_lane: bool = True

    #: How far ahead of the start of the spawn lanelet the lanes ahead reach
    #: (m), the ones the ego is to stay on and the ones the NPC cuts in on
    #: (those only up to the first junction).  The ego's never include a
    #: lanelet beside its lane, however far they loop round a block.
    #: Further than the ego can drive before the timeout.
    lanes_ahead_m: float = 1000.0

    #: How long the ego has to be off those lanes before the run fails (s):
    #: a tick or two off at a seam between lanelets is not leaving them.
    leaving_lane_seconds: float = 0.2

    #: Fail on any collision of the ego, with an actor or a static object;
    #: ``False`` fails only on a collision with the cut-in vehicle.
    fail_on_any_collision: bool = True

    def __post_init__(self) -> None:
        """Refuse a value the scenario would refuse once CARLA is up, naming
        its key (#1816, #1818)."""
        if self.side not in CUT_IN_SIDES:
            raise ValueError(
                f"scenario.side must be one of {', '.join(CUT_IN_SIDES)}, "
                f"not {self.side!r}"
            )
        # A bool would name lanelet 1 (or 0, none).
        self.npc_lanelet_id = _require_lanelet_id("npc_lanelet_id", self.npc_lanelet_id)
        # Along the NPC's lanelet, negative behind the ego; NaN puts it nowhere.
        _require_finite("npc_ahead_m", self.npc_ahead_m)
        npc_gap_m = self.npc_gap_m
        if npc_gap_m is not None:
            # Bumper to bumper: at 0 or below the two vehicles overlap.
            _require_positive("npc_gap_m", npc_gap_m)
        # VehicleEntityConfig's and SetSpeedAction's.
        _require_not_negative("npc_initial_speed_kmh", self.npc_initial_speed_kmh)
        # The cut-in's ElapsedTimeCondition, and the PersistentCondition held.
        _require_positive("cut_in_after_seconds", self.cut_in_after_seconds)
        _require_positive("hold_seconds", self.hold_seconds)
        _require_positive("timeout_seconds", self.timeout_seconds)
        # At 0 or below the lanes ahead are none, or shrink silently.
        _require_positive("lanes_ahead_m", self.lanes_ahead_m)
        # The PersistentCondition the leaving-lane check is held by, which
        # refuses one only once CARLA is up, naming no key.
        _require_positive("leaving_lane_seconds", self.leaving_lane_seconds)
        # Read by their truth, so the text "false" would keep the check on.
        _require_bool("fail_on_leaving_lane", self.fail_on_leaving_lane)
        _require_bool("fail_on_any_collision", self.fail_on_any_collision)
        self.npc_vehicle_type = _require_vehicle_type(
            "npc_vehicle_type", self.npc_vehicle_type, "vehicle.mini.cooper"
        )


@dataclass
class TemporaryStopConfig:
    """Parameters for the temporary-stop scenario."""

    name: str = "temporary_stop"

    #: Arc-length margin (m) around the stop position.
    s_margin: float = 5.0

    #: Maximum speed (m/s) considered as stopped.
    speed_threshold: float = 0.1

    #: Minimum consecutive seconds the entity must remain stopped.
    stop_duration: float = 1.0

    #: Speed (km/h) above which the ego is considered to have restarted.
    restart_speed_kmh: float = 3.0

    #: Fail-safe timeout in seconds.
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        """Refuse a value the scenario would refuse once CARLA is up, or one
        that passes an ego which never pulls away, naming its key (#1815,
        #1816)."""
        # TemporaryStopCondition's.
        _require_positive("s_margin", self.s_margin)
        _require_not_negative("speed_threshold", self.speed_threshold)
        _require_positive("stop_duration", self.stop_duration)
        # At 0 or below an ego standing still has restarted.
        _require_positive("restart_speed_kmh", self.restart_speed_kmh)
        _require_positive("timeout_seconds", self.timeout_seconds)


# ---------------------------------------------------------------------------
# Top-level Hydra config
# ---------------------------------------------------------------------------


@dataclass
class AdversityConfig:
    """Parameters for the adversity examples: one of TeraSim's phase-1
    adversities carried out by an NPC (or a pedestrian) placed to make it
    fire, or NADE among background traffic (#404).

    The shipped cases (``conf/scenario/adversity``) are placed on Town10HD_Opt
    (``map=town10hd_opt``), and say so with :attr:`required_map`.
    """

    name: str = "adversity"

    #: The ``map.name`` the config's lanelet ids (``npc_lanelet_id``, the
    #: ego's spawn) were written for; ``None``: any map.  A run composed on
    #: another map is refused before it starts
    #: (:func:`~autoware_carla_scenario.authoring.hydra_config.required_map_refusal`,
    #: #2253): a config cannot select its map group, and on the default map
    #: the shipped cases' ids name other lanelets or none.
    required_map: Optional[str] = None

    #: What is carried out: ``brake_check``, ``ignore_leader``, ``cut_in``,
    #: ``traffic_rule``, ``jaywalking`` (by one NPC or pedestrian), or ``nade``.
    kind: str = "brake_check"

    #: The lanelet of the NPC (or the pedestrian's kerb).
    npc_lanelet_id: int = 324

    #: How far ahead of the ego's spawn ``s`` the NPC starts, along its
    #: lanelet (m; negative: behind).
    npc_ahead_m: float = 15.0

    #: The pedestrian's distance from its lanelet's centreline, on its kerb
    #: side (m): the right of the direction of travel in right-hand traffic,
    #: the left in left-hand traffic, by the OpenDRIVE road's ``rule``, as
    #: ``PedestrianDartOutConfig.pedestrian_offset_m``.  The sign is ignored
    #: (``-3.0``, the old right-hand value, is 3 m too).
    npc_offset_m: float = 3.0

    #: The NPC's speed, held until the adversity takes it over (km/h).
    npc_speed_kmh: float = 30.0

    #: The NPC's blueprint: a ``vehicle.*`` id; null is this default.
    npc_vehicle_type: str = "vehicle.mini.cooper"

    #: The pedestrian's blueprint: a ``walker.*`` id, or ``auto``,
    #: ``auto:child`` or ``auto:adult``; null is this default.
    walker_type: str = "walker.pedestrian.0015"

    #: The ego's speed, held for the run (km/h); ``None``: the traffic
    #: manager's own.
    ego_speed_kmh: Optional[float] = None

    #: Every traffic light red (``traffic_rule``: the NPC stops for it, then
    #: runs it); green otherwise.
    red_light: bool = False

    #: The run fails when the adversity has not been carried out by then (s).
    #: ``nade``: the run passes at ``nade_seconds``, so its timeout is this or
    #: ``nade_seconds`` plus :data:`NADE_TIMEOUT_MARGIN_SECONDS`, whichever is
    #: longer (:meth:`effective_timeout_seconds`).
    timeout_seconds: float = 30.0

    #: ``nade``: how long the run lasts (s): it passes then.
    nade_seconds: float = 45.0

    #: ``nade``: each kind's naturalistic probability a tick when its trigger
    #: holds.
    nade_probability: float = 0.05

    #: ``nade``: the importance-sampling probability every adversity is drawn
    #: with (TeraSim's is far smaller, so a short run shows several).
    nade_is_probability: float = 0.5

    #: ``nade``: how long after a sampled adversity none is (s).
    nade_cooldown: float = 2.0

    #: ``nade``: an adversity counts when it challenges another NPC, not only
    #: the ego.
    nade_challenge_npcs: bool = True

    #: ``nade``: the sampler's seed; ``None`` follows the run's ``seed``, as
    #: the scenario's other adversarial actions do.
    nade_seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Refuse an unknown kind, or a number outside its bounds, naming its
        key (#1458, #1816).

        As :class:`~autoware_carla_scenario.NadeSettings`, the adversarial
        traffic action (which refuses a ``probability`` outside [0, 1]), the
        NPC's ``VehicleEntityConfig``, ``SetSpeedAction``,
        ``TimeoutCondition`` and the scenario's setup (an unknown ``kind``)
        would once the scenario is set up, but when the config is built: a
        run checks it before anything starts
        (``examples.run.check_batch_configs``).
        """
        if self.kind not in ADVERSITY_KINDS:
            raise ValueError(
                f"scenario.kind must be one of {', '.join(ADVERSITY_KINDS)}, "
                f"not {self.kind!r}"
            )
        required_map = self.required_map
        if required_map is not None:
            _require_map_name("required_map", required_map)
        _require_not_negative("npc_speed_kmh", self.npc_speed_kmh)
        ego_speed_kmh = self.ego_speed_kmh
        if ego_speed_kmh is not None:
            _require_not_negative("ego_speed_kmh", ego_speed_kmh)
        _require_positive("timeout_seconds", self.timeout_seconds)
        for key, value in (
            ("nade_probability", self.nade_probability),
            ("nade_is_probability", self.nade_is_probability),
        ):
            if not (0.0 <= _require_number(key, value) <= 1.0):  # NaN fails it too
                raise ValueError(f"scenario.{key} must be in [0, 1], not {value}")
        _require_not_negative("nade_cooldown", self.nade_cooldown)
        _require_positive("nade_seconds", self.nade_seconds)
        # As the sampler's own seed (NadeSettings) refuses it once the
        # scenario is set up, but naming the config key (#2465).
        nade_seed = self.nade_seed
        if nade_seed is not None:
            check_seed("scenario.nade_seed", nade_seed)
        # The sign is ignored; at 0 the pedestrian stands on the lane's centre.
        _require_not_zero("npc_offset_m", self.npc_offset_m)
        # The NPC's (or the pedestrian's) place, as CutInConfig's: a bool
        # names lanelet 1, NaN puts it at s=nan, and a quoted '15' fails the
        # setup with a bare TypeError once CARLA is up (#2672).
        self.npc_lanelet_id = _require_lanelet_id("npc_lanelet_id", self.npc_lanelet_id)
        _require_finite("npc_ahead_m", self.npc_ahead_m)
        # Read by their truth: the text "false" would turn every light red.
        _require_bool("red_light", self.red_light)
        _require_bool("nade_challenge_npcs", self.nade_challenge_npcs)
        # Both, whatever the kind: the case's kind is a setting a sweep may
        # change (#3880).
        self.npc_vehicle_type = _require_vehicle_type(
            "npc_vehicle_type", self.npc_vehicle_type, "vehicle.mini.cooper"
        )
        self.walker_type = _require_walker_type(
            "walker_type", self.walker_type, "walker.pedestrian.0015"
        )

    def effective_timeout_seconds(self) -> float:
        """The fail-safe timeout the scenario registers (s).

        ``timeout_seconds``, but for ``nade`` at least ``nade_seconds`` plus
        :data:`NADE_TIMEOUT_MARGIN_SECONDS`: NADE's run passes once
        ``nade_seconds`` have elapsed, so a shorter timeout -- the shipped
        single-adversity cases' 30 s, under ``scenario.kind=nade`` -- would
        fail every run before it could pass.
        """
        if self.kind != "nade":
            return self.timeout_seconds
        return max(
            self.timeout_seconds, self.nade_seconds + NADE_TIMEOUT_MARGIN_SECONDS
        )


@dataclass
class ScenarioRunConfig:
    """Root configuration assembled by Hydra.

    ``defaults`` in ``conf/config.yaml`` populate the ``server``, ``map``,
    ``ego``, and ``scenario`` sub-trees automatically.
    """

    server: ServerConfig = field(default_factory=ServerConfig)
    map: MapConfig = field(default_factory=MapConfig)
    ego: EgoVehicleConfig = field(default_factory=EgoVehicleConfig)
    entity: EntityConfig = field(default_factory=EntityConfig)
    scenario: (
        IntersectionPassingConfig
        | LaneChangeConfig
        | TrafficLightComplianceConfig
        | TemporaryStopConfig
        | PedestrianDartOutConfig
        | CutInConfig
        | AdversityConfig
    ) = field(default_factory=IntersectionPassingConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    #: The run's seed, which every random draw of the run follows
    #: (:mod:`autoware_carla_scenario.seed`).
    seed: int = 0
    #: Static check before the run: ``auto``, ``required`` or ``off``
    #: (:mod:`autoware_carla_scenario.typecheck.mode`).
    typecheck: str = "auto"
