"""Package-wide constants for autoware_carla_scenario."""

import math
from typing import TYPE_CHECKING

from .entity_role import EntityRole
from .number_settings import is_finite
from .value_text import shown

# For annotations only: the authoring side, the WOSAC package and the scaffold
# check import this module without loading CARLA.
if TYPE_CHECKING:
    import typesafe_carla.carla as carla

# CARLA role_name attribute value assigned to the ego vehicle actor.
EGO_ROLE_NAME: EntityRole = EntityRole.ego()

# CARLA role_name of the vehicle placement.vehicle_bumpers() spawns high above
# the map to measure a blueprint, and the vehicle-ahead measures skip.
BUMPER_PROBE_ROLE_NAME: str = "bumper_probe"

# The end time of a stalled object with no ``end_time`` (TeraSim's ``-1``):
# never.  Here, not in actions.stalled_object, so the validator compares a
# card's start time with it without loading the actions and CARLA (#4067).
STALLED_OBJECT_FOREVER_S: float = 1.0e9

# Default port for the CARLA TrafficManager.
# The CARLA default (8000) often conflicts with other services (e.g. VS Code),
# so we use a different port to avoid ``RuntimeError: std::exception``.
# This value is used as a fallback when no Hydra config is available.
DEFAULT_TM_PORT: int = 8100

# The ``role_name`` values that make an actor the ego of a trajectory log: the
# recorder logs their control inputs, and a reader of the log finds the ego by
# them (t4_scene).  They are also the role names CARLA's native Autoware
# interface serves, and the framework finds its ego by them too
# (entity_role.EGO_ROLE_ALIASES, which must stay the same; the tests check it).
EGO_ROLES = ("ego", "hero")

# CARLA's bicycles: the vehicle blueprints whose ``base_type`` is ``bicycle``.
# The trajectory log keeps an actor's blueprint, not its ``base_type``, so a
# reader of it (wosac, t4_scene) tells a cyclist by these; the SUMO backend mirrors a
# SUMO bicycle as one of them by default.
CARLA_BICYCLE_BLUEPRINTS = (
    "vehicle.bh.crossbike",
    "vehicle.diamondback.century",
    "vehicle.gazelle.omafiets",
)

# The simulation step the runner drives the world at (20 Hz).
#
# Named here because three places have to agree on it: the runner applies it to
# the world, an entity that converts ticks to simulation time reads it, and a
# traffic backend stepping a second simulator matches its step length to it.
# Three private copies that must agree is exactly the coupling this avoids.
FIXED_DELTA_SECONDS: float = 0.05


def tick_multiple(seconds: float, key: str, tick_s: float = FIXED_DELTA_SECONDS) -> int:
    """The ticks in *seconds*, which must be a positive multiple of the tick.

    Every setting the run can only honour on a tick boundary -- the driver
    policy's step, a LiDAR's sweep, the T4 dataset's and the T4Scene's step --
    goes through this one check, so a value between two ticks is refused when
    the config is read instead of being rounded to the next tick at run time.
    A value within 1e-9 s of a multiple counts as one (0.15 is not exact in
    binary).  NaN, infinity, an int too large for a float (``10**400``) and a
    value too large to count in ticks are refused the same way, naming *key*.

    Args:
        seconds: The interval.
        key: The setting's name, which the error names (``driver.policy_timestep_s``).

    Raises:
        ValueError: If *seconds* is not a positive multiple of the tick.
    """
    # An int too big for a float (10**400) is refused as an infinity is, here
    # and in *seconds* below, not with a bare OverflowError (#4576); and shown
    # through shown(), as str() raises for one of more than 4300 digits.
    if not is_finite(tick_s) or tick_s <= 0.0:
        raise ValueError(
            f"the simulation tick must be positive and finite, got {shown(tick_s)}"
        )
    error = ValueError(
        f"{key}={shown(seconds)} is not a positive multiple of the {tick_s} s tick"
    )
    # Before round(): it raises OverflowError for infinity and ValueError
    # without the key for NaN.  The quotient, not *seconds*: a finite value
    # above about 9e306 (the float maximum times the tick) overflows to infinity
    # when divided by the tick, and an int too big for a float raises.
    try:
        quotient = seconds / tick_s
    except OverflowError:
        raise error from None
    if not math.isfinite(quotient):
        raise error
    ticks = int(round(quotient))
    if ticks < 1 or abs(ticks * tick_s - seconds) > 1e-9:
        raise error
    return ticks


def tick_seconds(world: "carla.World") -> float:
    """How much simulated time *world*'s last tick covered.

    Read from the world's snapshot rather than from
    :data:`FIXED_DELTA_SECONDS`, so a rate follows what the server actually
    did.  What the snapshot read raises propagates;
    :func:`tick_seconds_or_fixed` falls back on the fixed step instead.
    """
    return float(world.get_snapshot().timestamp.delta_seconds)


def tick_seconds_or_fixed(world: "carla.World") -> float:
    """:func:`tick_seconds`, or :data:`FIXED_DELTA_SECONDS` where *world*
    cannot say (an ``AttributeError`` or a ``RuntimeError`` reading it)."""
    try:
        return tick_seconds(world)
    except (AttributeError, RuntimeError):
        return FIXED_DELTA_SECONDS


# Microseconds per second: simulation time as an integer, the clock the
# trajectory follower, the ego observation and the ROS 2 command arbiter keep.
US_PER_S: int = 1_000_000

# The highest ``ROS_DOMAIN_ID`` ROS 2 can use: the DDS (RTPS) port of a domain
# above it is past 65535 ("The ROS_DOMAIN_ID", ROS 2 documentation,
# https://docs.ros.org/en/rolling/Concepts/Intermediate/About-Domain-ID.html).
# On Linux that page advises 0 to 101, below the kernel's ephemeral ports.
# Both the docker launcher's ``ros_domain_ids`` and the ROS 2 ego's
# ``domain_id`` are refused above it.
MAX_ROS_DOMAIN_ID: int = 232

# When a lane change counts as completed.
#
# The traffic backend's lane change returns as soon as the command is issued
# (TrafficManager ``force_lane_change``, SUMO ``changeLane``), so the action
# watches the vehicle afterwards: the manoeuvre is over once the vehicle is on a
# different lane *and* has settled onto it.  Straddling the boundary is not
# finishing, which is why a lane id change alone is not enough -- a reaction
# triggered on "the cut-in completed" would otherwise fire while the car is
# still diagonal.
LANE_CHANGE_CENTER_TOLERANCE_M: float = 0.5
LANE_CHANGE_HEADING_TOLERANCE_DEG: float = 10.0

# There is deliberately no action-level timeout: a lane change that never
# happens stays in runningState and never reaches completeState, so a condition
# waiting on completion cannot be satisfied by a manoeuvre that did not occur.
# Ending such a run is the scenario timeout's job, which is already a FAIL
# condition.

# Background traffic, as every backend's spawn_background agrees on it (#967).
#
# The least speed a background vehicle may be asked to drive at, km/h.  A
# smaller one -- 0, a negative one, NaN or infinity -- is refused where it
# enters (TrafficSourceAction, background_traffic.source.speed_kmh, the
# editor's validator, the backends), not raised to this: ``speed_kmh`` is the
# most a vehicle drives at, so a cap above the one asked for would break that,
# and 0 would be a vehicle that never moves, which is no traffic.
MIN_BACKGROUND_SPEED_KMH: float = 1.0
