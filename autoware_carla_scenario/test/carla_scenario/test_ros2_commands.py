"""Tests for the ROS 2 ego's command arbitration and plan building."""

from __future__ import annotations

import math
import random
from typing import List, Tuple

import numpy as np
import pytest

from autoware_carla_scenario.entity.ros2_entity import plan_from_trajectory
from autoware_carla_scenario.ros2 import (
    CommandArbiter,
    CommandSourceConfig,
    ControlCommand,
    SteerAccelCommand,
    TrajectoryCommand,
    TrajectoryCommandPoint,
)
from autoware_carla_scenario.driver.geometry import POSITION_LIMIT_M, Pose
from autoware_carla_scenario.ros2.commands import (
    Command,
    SteerAccelPairer,
    command_is_applicable,
    command_is_finite,
    fits_float32,
)
from autoware_carla_scenario.ros2 import commands as commands_module
from autoware_carla_scenario.ros2.config import FLOAT32_MAX
from autoware_carla_scenario.ros2.transport import Received

_VP = CommandSourceConfig(
    name="vp",
    kind="steer_accel",
    steering_topic="/s",
    acceleration_topic="/a",
    priority=0,
    stale_s=0.3,
)
_SI = CommandSourceConfig(
    name="si", kind="control", topic="/c", priority=10, stale_s=0.3
)
_PLANNER = CommandSourceConfig(name="planner", kind="trajectory", topic="/t")


def _us(seconds: float) -> int:
    return int(round(seconds * 1_000_000))


def _control(velocity: float = 1.0) -> ControlCommand:
    return ControlCommand(0.0, velocity, -3.0)


# ---------------------------------------------------------------------------
# CommandArbiter
# ---------------------------------------------------------------------------


def test_nothing_is_selected_before_any_command() -> None:
    assert CommandArbiter([_VP, _SI]).select(_us(0.0)) is None


def test_a_fresh_higher_priority_source_wins() -> None:
    arbiter = CommandArbiter([_VP, _SI])
    arbiter.observe("vp", SteerAccelCommand(0.1, 0.5), _us(1.0))
    arbiter.observe("si", _control(), _us(1.0))
    selection = arbiter.select(_us(1.05))
    assert selection is not None
    assert selection.source.name == "si"
    assert selection.fresh


def test_a_stale_higher_priority_source_gives_way() -> None:
    arbiter = CommandArbiter([_VP, _SI])
    arbiter.observe("si", _control(), _us(1.0))
    arbiter.observe("vp", SteerAccelCommand(0.1, 0.5), _us(1.4))
    selection = arbiter.select(_us(1.4))
    assert selection is not None
    assert selection.source.name == "vp"


def test_a_command_exactly_stale_s_old_is_still_fresh() -> None:
    arbiter = CommandArbiter([_SI])
    arbiter.observe("si", _control(), _us(1.0))
    assert arbiter.select(_us(1.3)).fresh  # type: ignore[union-attr]
    assert not arbiter.select(_us(1.31)).fresh  # type: ignore[union-attr]


def test_with_every_source_stale_the_last_driver_is_returned_not_fresh() -> None:
    arbiter = CommandArbiter([_VP, _SI])
    arbiter.observe("vp", SteerAccelCommand(0.1, 0.5), _us(1.0))
    assert arbiter.select(_us(1.0)).source.name == "vp"  # type: ignore[union-attr]
    stale = arbiter.select(_us(5.0))
    assert stale is not None
    assert stale.source.name == "vp"
    assert not stale.fresh
    assert stale.command == SteerAccelCommand(0.1, 0.5)


def test_equal_priorities_take_the_most_recent() -> None:
    other = CommandSourceConfig(name="other", kind="control", topic="/o", priority=10)
    arbiter = CommandArbiter([_SI, other])
    arbiter.observe("si", _control(1.0), _us(1.0))
    arbiter.observe("other", _control(2.0), _us(1.1))
    assert arbiter.select(_us(1.1)).source.name == "other"  # type: ignore[union-attr]


def test_equal_priorities_take_the_most_recent_within_one_tick() -> None:
    """Every command polled on a tick arrives at the tick's time: the order
    they were observed in, not that time, says which is the most recent."""
    other = CommandSourceConfig(name="other", kind="control", topic="/o", priority=10)
    arbiter = CommandArbiter([_SI, other])
    arbiter.observe("si", _control(1.0), 100)
    assert arbiter.select(100).source.name == "si"  # type: ignore[union-attr]
    arbiter.observe("other", _control(2.0), 200)
    arbiter.observe("si", _control(3.0), 200)
    assert arbiter.select(200).source.name == "si"  # type: ignore[union-attr]
    arbiter.observe("si", _control(4.0), 300)
    arbiter.observe("other", _control(5.0), 300)
    selection = arbiter.select(300)
    assert selection is not None
    assert (selection.source.name, selection.command) == ("other", _control(5.0))
    # The arrival time is still what freshness is judged by.
    assert selection.received_us == 300


def test_a_newer_command_replaces_the_older_from_the_same_source() -> None:
    arbiter = CommandArbiter([_SI])
    arbiter.observe("si", _control(1.0), _us(1.0))
    arbiter.observe("si", _control(2.0), _us(1.1))
    assert arbiter.select(_us(1.1)).command == _control(2.0)  # type: ignore[union-attr]


def test_an_unknown_source_is_refused() -> None:
    with pytest.raises(KeyError):
        CommandArbiter([_SI]).observe("ghost", _control(), _us(0.0))


def _trajectory(
    x: float = 0.0, w: float = 1.0, velocity: float = 1.0, acceleration: float = 0.0
) -> TrajectoryCommand:
    return TrajectoryCommand(
        stamp_us=0,
        points=(
            TrajectoryCommandPoint(
                0,
                Pose(np.array([x, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, w])),
                velocity,
                acceleration,
            ),
        ),
    )


@pytest.mark.parametrize(
    "command",
    [
        SteerAccelCommand(0.1, 0.5),
        ControlCommand(0.1, -2.0, -3.0),
        ControlCommand(0.1, 2.0, -3.0, jerk_mps3=-1.0),
        _trajectory(),
    ],
)
def test_a_finite_command_is_finite(command: Command) -> None:
    assert command_is_finite(command)


@pytest.mark.parametrize(
    "command",
    [
        SteerAccelCommand(math.nan, 0.5),
        SteerAccelCommand(0.1, math.inf),
        ControlCommand(math.nan, 2.0, -3.0),
        ControlCommand(0.1, -math.inf, -3.0),
        ControlCommand(0.1, 2.0, math.nan),
        ControlCommand(0.1, 2.0, -3.0, jerk_mps3=math.nan),
        _trajectory(x=math.nan),
        _trajectory(velocity=math.nan),
        _trajectory(acceleration=-math.inf),
    ],
)
def test_a_non_finite_command_is_not_finite(command: Command) -> None:
    assert not command_is_finite(command)


def _at(position: Tuple[float, float, float]) -> TrajectoryCommand:
    """A two-point trajectory at 5 m/s, untimed (as many planners leave it), from
    the origin to *position*."""
    return TrajectoryCommand(
        stamp_us=0,
        points=tuple(
            TrajectoryCommandPoint(
                0, Pose(np.array(xyz), np.array([0.0, 0.0, 0.0, 1.0])), 5.0
            )
            for xyz in ((0.0, 0.0, 0.0), position)
        ),
    )


_BEYOND_LIMIT = math.nextafter(POSITION_LIMIT_M, math.inf)


@pytest.mark.parametrize(
    "position",
    [
        (1e303, 0.0, 0.0),  # the issue's repro
        (-1e303, 0.0, 0.0),
        (0.0, 1e160, 0.0),
        (0.0, 0.0, -1e200),
        (_BEYOND_LIMIT, 0.0, 0.0),
        (0.0, -_BEYOND_LIMIT, 0.0),
        (0.0, 0.0, _BEYOND_LIMIT),
    ],
)
def test_a_trajectory_position_beyond_any_map_is_refused(
    position: Tuple[float, float, float],
) -> None:
    """#4088: finite, so it used to pass, and then end the run with an
    ``OverflowError`` in the plan's timing (``int(round(inf))``) or the pid
    follower's nearest-point search (``** 2``).  Refused now, as a NaN is."""
    command = _at(position)
    assert not command_is_finite(command)
    assert not command_is_applicable(command, _PLANNER)
    assert not CommandArbiter([_PLANNER]).observe("planner", command, 0)


def test_the_issues_trajectory_overflowed_its_timing() -> None:
    """Why #4088's trajectory must not reach the entity: timing it from its
    speeds overflows."""
    with pytest.raises(OverflowError):
        plan_from_trajectory(_at((1e303, 0.0, 0.0)), 0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_trajectory_position_at_the_limit_is_kept(axis: int, sign: float) -> None:
    position = [0.0, 0.0, 0.0]
    position[axis] = sign * POSITION_LIMIT_M
    command = _at((position[0], position[1], position[2]))
    assert command_is_finite(command)
    assert CommandArbiter([_PLANNER]).observe("planner", command, 0)
    # And its timing copes: a segment's ground length (x and y) at 5 m/s, at
    # least a microsecond.
    length = math.hypot(position[0], position[1])
    for truncate in (True, False):
        plan = plan_from_trajectory(command, 0, truncate=truncate)
        assert len(plan) == 2
        assert plan.timestamps_us[1] == max(int(round(length / 5.0 * 1e6)), 1)


@pytest.mark.parametrize(
    "command",
    [
        _at((350.0, -1200.0, 40.0)),
        # A UTM northing, beyond any CARLA map but within the limit.
        _at((5.4e5, 4.0e6, 0.0)),
        _trajectory(x=-9.9e7),
    ],
)
def test_a_trajectory_on_a_map_is_still_kept(command: TrajectoryCommand) -> None:
    assert command_is_finite(command)
    assert CommandArbiter([_PLANNER]).observe("planner", command, 0)


@pytest.mark.parametrize(
    "velocity, acceleration", [(1e300, 0.0), (5.0, 1e300), (-1e300, -1e300)]
)
def test_a_trajectory_s_huge_speeds_are_not_bounded(
    velocity: float, acceleration: float
) -> None:
    """Unlike its positions, a trajectory's speeds and accelerations overflow
    nothing however large: timed from them, a segment takes a microsecond."""
    command = TrajectoryCommand(
        stamp_us=0,
        points=tuple(
            TrajectoryCommandPoint(
                0,
                Pose(np.array([x, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])),
                velocity,
                acceleration,
            )
            for x in (0.0, 10.0)
        ),
    )
    assert command_is_finite(command)
    plan_from_trajectory(command, 0, truncate=False)


def _pose_refuses_a_non_finite_quaternion() -> bool:
    """Whether the installed carla-driver-interface's ``Pose`` refuses a
    non-finite quaternion when it is built, as 2.10 and later do (#3870)."""
    try:
        _trajectory(w=math.inf)
    except ValueError:
        return True
    return False


@pytest.mark.skipif(
    not _pose_refuses_a_non_finite_quaternion(),
    reason="this carla-driver-interface's Pose takes a non-finite quaternion "
    "(#3870)",
)
def test_a_trajectory_pose_cannot_hold_a_non_finite_orientation() -> None:
    """A ``Pose`` refuses a non-finite quaternion when it is built
    (carla-driver-interface 2.10), so no trajectory command can carry one; a
    message that has one is decoded to a NaN position instead, which
    :func:`command_is_finite` refuses (test_ros2_cyclone.py)."""
    with pytest.raises(ValueError, match="finite quaternion"):
        _trajectory(w=math.inf)


@pytest.mark.skipif(
    _pose_refuses_a_non_finite_quaternion(),
    reason="this carla-driver-interface's Pose cannot hold one (#3870)",
)
def test_a_trajectory_pose_with_a_non_finite_orientation_is_not_finite() -> None:
    """Below carla-driver-interface 2.10 a ``Pose`` takes a non-finite
    quaternion, and :func:`command_is_finite` refuses the command (#3870)."""
    assert not command_is_finite(_trajectory(w=math.inf))


def test_a_non_finite_command_does_not_keep_its_source_fresh() -> None:
    """#2434: a source sending NaN every cycle used to count as fresh forever."""
    arbiter = CommandArbiter([_VP, _SI])
    assert arbiter.observe("si", _control(2.0), _us(1.0))
    assert arbiter.observe("vp", SteerAccelCommand(0.1, 0.5), _us(1.0))
    for seconds in (1.1, 1.2, 1.3, 1.4):
        assert not arbiter.observe("si", _control(math.nan), _us(seconds))
        assert arbiter.observe("vp", SteerAccelCommand(0.1, 0.5), _us(seconds))
    # Within stale_s, its last good command still drives...
    selection = arbiter.select(_us(1.3))
    assert selection is not None
    assert (selection.source.name, selection.command) == ("si", _control(2.0))
    # ...and then it ages out as a silent source does.
    selection = arbiter.select(_us(1.4))
    assert selection is not None
    assert selection.source.name == "vp"


# ---------------------------------------------------------------------------
# Float32 range (#2505)
# ---------------------------------------------------------------------------


def test_float32_max_is_the_largest_finite_float32() -> None:
    assert FLOAT32_MAX == float(np.finfo(np.float32).max)
    with np.errstate(over="ignore"):
        assert np.isinf(np.float32(3.5e38))


@pytest.mark.parametrize("value", [0.0, -1.5, FLOAT32_MAX, -FLOAT32_MAX, 1e38])
def test_a_value_within_float32_s_range_fits(value: float) -> None:
    assert fits_float32(value)


@pytest.mark.parametrize(
    "value",
    [
        math.nan,
        math.inf,
        -math.inf,
        1e39,
        -1e39,
        1e308,
        np.nextafter(FLOAT32_MAX, math.inf),
    ],
)
def test_a_value_beyond_float32_s_range_does_not_fit(value: float) -> None:
    assert not fits_float32(value)


@pytest.mark.parametrize(
    "command",
    [
        SteerAccelCommand(1e39, 0.5),
        SteerAccelCommand(0.1, 1e39),
        SteerAccelCommand(0.1, -1e39),
        ControlCommand(1e39, 2.0, -3.0),
        ControlCommand(0.1, 1e39, -3.0),
        ControlCommand(0.1, 2.0, -1e39),
        ControlCommand(0.1, 2.0, -3.0, jerk_mps3=1e39),
    ],
)
def test_a_command_beyond_float32_s_range_is_refused(command: Command) -> None:
    """#2505: finite as a double, but an infinity once CARLA's
    VehicleAckermannControl stores it as a float32."""
    assert not command_is_finite(command)
    assert not CommandArbiter([_VP, _SI]).observe(
        "vp" if isinstance(command, SteerAccelCommand) else "si", command, 0
    )


def test_a_trajectory_is_not_bounded_to_float32() -> None:
    """A trajectory is read by the framework's follower, in doubles."""
    assert command_is_finite(_trajectory(velocity=1e39))


@pytest.mark.parametrize(
    "acceleration",
    [
        # Each fits a float32 itself; the step, twice it, does not.
        2e38,
        FLOAT32_MAX,
        -FLOAT32_MAX,
    ],
)
def test_a_steer_accel_step_beyond_float32_s_range_is_refused(
    acceleration: float,
) -> None:
    """#2505: ``acceleration * speed_horizon_s`` (2 s) is the target speed's
    step; it must fit a float32 too, or CARLA gets an infinite target."""
    command = SteerAccelCommand(0.1, acceleration)
    assert command_is_finite(command)
    assert not command_is_applicable(command, _VP)
    assert not CommandArbiter([_VP]).observe("vp", command, 0)


def test_a_steer_accel_step_within_float32_s_range_is_applicable() -> None:
    command = SteerAccelCommand(0.1, FLOAT32_MAX / 2.0)
    assert command_is_applicable(command, _VP)  # the step is FLOAT32_MAX


def test_a_steer_accel_steering_scaled_beyond_float32_s_range_is_refused() -> None:
    source = CommandSourceConfig(
        name="vp",
        kind="steer_accel",
        steering_topic="/s",
        acceleration_topic="/a",
        steering_sign=1e10,
    )
    assert command_is_applicable(SteerAccelCommand(1e28, 0.5), source)
    assert not command_is_applicable(SteerAccelCommand(1e29, 0.5), source)


def test_an_overflowing_command_is_never_selected_or_held() -> None:
    """#2505: the last good command drives on, then the source goes stale."""
    arbiter = CommandArbiter([_VP])
    assert arbiter.observe("vp", SteerAccelCommand(0.1, 0.5), _us(1.0))
    for seconds in (1.1, 1.2, 1.3, 1.4):
        assert not arbiter.observe("vp", SteerAccelCommand(0.1, 1e308), _us(seconds))
    selection = arbiter.select(_us(1.3))
    assert selection is not None
    assert (selection.command, selection.fresh) == (SteerAccelCommand(0.1, 0.5), True)
    selection = arbiter.select(_us(1.4))
    assert selection is not None
    assert (selection.command, selection.fresh) == (SteerAccelCommand(0.1, 0.5), False)


def test_a_source_with_only_non_finite_commands_never_drives() -> None:
    arbiter = CommandArbiter([_SI])
    assert not arbiter.observe("si", _control(math.nan), _us(1.0))
    assert arbiter.select(_us(1.0)) is None


# ---------------------------------------------------------------------------
# SteerAccelPairer
# ---------------------------------------------------------------------------


_MS = 1_000_000


def test_a_command_needs_a_fresh_value_on_both_topics() -> None:
    pairer = SteerAccelPairer()
    assert pairer.steering(0.1, 0) is None
    assert pairer.acceleration(0.5, 1 * _MS) == SteerAccelCommand(0.1, 0.5)
    # Each value is used once.
    assert pairer.acceleration(0.6, 100 * _MS) is None
    assert pairer.steering(0.2, 101 * _MS) == SteerAccelCommand(0.2, 0.6)


def test_the_newest_value_of_a_topic_is_paired() -> None:
    pairer = SteerAccelPairer()
    pairer.steering(0.1, 0)
    pairer.steering(0.2, 100 * _MS)
    assert pairer.acceleration(0.5, 101 * _MS) == SteerAccelCommand(0.2, 0.5)


def test_halves_written_further_apart_than_the_window_do_not_pair() -> None:
    pairer = SteerAccelPairer(window_ns=20 * _MS)
    pairer.acceleration(0.5, 0)
    # The stale acceleration is dropped, not paired with this steering ...
    assert pairer.steering(0.1, 21 * _MS) is None
    # ... which waits for its own acceleration.
    assert pairer.acceleration(0.6, 22 * _MS) == SteerAccelCommand(0.1, 0.6)
    # Exactly the window apart still pairs.
    pairer.steering(0.2, 100 * _MS)
    assert pairer.acceleration(0.7, 120 * _MS) == SteerAccelCommand(0.2, 0.7)


def test_a_half_delivered_late_is_dropped_and_keeps_the_pending_one() -> None:
    pairer = SteerAccelPairer(window_ns=20 * _MS)
    pairer.steering(0.2, 100 * _MS)
    # An acceleration written long before the pending steering: a lost cycle's.
    assert pairer.acceleration(0.5, 0) is None
    assert pairer.acceleration(0.6, 101 * _MS) == SteerAccelCommand(0.2, 0.6)


def test_the_window_defaults_to_half_the_measured_cycle() -> None:
    pairer = SteerAccelPairer()
    # Unmeasured: the first two halves pair whatever their distance.
    assert pairer.window_ns is None
    pairer.steering(0.1, 0)
    assert pairer.acceleration(0.5, 45 * _MS) == SteerAccelCommand(0.1, 0.5)
    pairer.steering(0.2, 100 * _MS)
    pairer.acceleration(0.6, 145 * _MS)
    assert pairer.window_ns == 50 * _MS
    # One interval doubled by a lost message does not move it.
    pairer.steering(0.4, 300 * _MS)
    assert pairer.window_ns == 50 * _MS
    assert pairer.dropped == 0


def test_lost_halves_do_not_widen_the_window_to_a_whole_cycle() -> None:
    """#2758: 10 Hz, the acceleration 1 ms after the steering, and one half of
    each of cycles 1 to 4 lost (S1, A2, S3, A4).  The window was half the upper
    median of the intervals, which the two-cycle intervals the losses leave
    made a whole cycle: cycle 2's steering paired with cycle 1's acceleration,
    and cycle 4's with cycle 3's."""
    pairer = SteerAccelPairer()
    written = [
        (0, "S", 0),
        (1, "A", 0),
        (101, "A", 1),
        (200, "S", 2),
        (301, "A", 3),
        (400, "S", 4),
        (500, "S", 5),
        (501, "A", 5),
    ]
    got: List[Tuple[float, float]] = []
    for stamp_ms, topic, cycle in written:
        take = pairer.steering if topic == "S" else pairer.acceleration
        command = take(float(cycle), stamp_ms * _MS)
        if command is not None:
            got.append((command.steering_rad, command.acceleration_mps2))
        assert pairer.window_ns is None or pairer.window_ns <= 50 * _MS
    assert got == [(0.0, 0.0), (5.0, 5.0)]
    # A1, A3 and S4 had no partner within the window (S2 is still pending
    # when A3 drops it); every orphan is dropped, none paired.
    assert pairer.dropped == 4


@pytest.mark.parametrize(
    ("gap_ms", "loss", "jitter_ms"),
    [(1.0, 0.3, 10.0), (1.0, 0.5, 0.0), (30.0, 0.3, 5.0)],
)
def test_random_losses_and_jitter_never_pair_two_cycles(
    gap_ms: float, loss: float, jitter_ms: float
) -> None:
    """#2758: with halves lost at random and the write times jittered, a
    command always holds one cycle's steering and that cycle's acceleration.

    The first cycles arrive whole: until one interval of a single cycle has
    been seen, a run of intervals that each span several cycles cannot be told
    from a slower publisher's (``SteerAccelPairer``)."""
    rng = random.Random(2758)
    cycle_ms = 100.0
    written: List[Tuple[int, int, int]] = []
    whole = 3
    for cycle in range(400):
        start = cycle * cycle_ms + rng.uniform(-jitter_ms, jitter_ms)
        if cycle < whole or rng.random() >= loss:
            written.append((int(start * _MS), 0, cycle))
        if cycle < whole or rng.random() >= loss:
            written.append((int((start + gap_ms) * _MS), 1, cycle))
    written.sort()
    pairer = SteerAccelPairer()
    commands: List[SteerAccelCommand] = []
    for stamp_ns, topic, cycle in written:
        take = pairer.steering if topic == 0 else pairer.acceleration
        command = take(float(cycle), stamp_ns)
        if command is not None:
            commands.append(command)
    crossed = [c for c in commands if c.steering_rad != c.acceleration_mps2]
    assert crossed == []
    # Most cycles whose two halves both arrived still pair.
    both = 400 * (1.0 - loss) ** 2
    assert len(commands) > 0.8 * both


def _pair_all(written: List[Tuple[int, int, int]]) -> List[Tuple[int, int]]:
    """Feed *written* ``(stamp_ns, topic, cycle)`` in write order; return each
    command as ``(steering cycle, acceleration cycle)``."""
    pairer = SteerAccelPairer()
    got: List[Tuple[int, int]] = []
    for stamp_ns, topic, cycle in sorted(written):
        take = pairer.steering if topic == 0 else pairer.acceleration
        command = take(float(cycle), stamp_ns)
        if command is not None:
            got.append((int(command.steering_rad), int(command.acceleration_mps2)))
    return got


def test_jitter_without_losses_pairs_every_cycle() -> None:
    """#2758 review: estimating the cycle from the shortest intervals let
    jitter narrow the window below the gap; at 30 Hz with the halves 0.4 of a
    cycle apart and every cycle up to 5 ms early or late, it dropped about half
    the cycles and paired a dozen across cycles.  The median, as before #2758,
    pairs all 500."""
    rng = random.Random(2758)
    cycle_ms = 1000.0 / 30.0
    gap_ms = 0.4 * cycle_ms
    written: List[Tuple[int, int, int]] = []
    for cycle in range(500):
        start = cycle * cycle_ms + rng.uniform(-5.0, 5.0)
        written.append((int(start * _MS), 0, cycle))
        written.append((int((start + gap_ms) * _MS), 1, cycle))
    assert _pair_all(written) == [(cycle, cycle) for cycle in range(500)]


def test_one_late_cycle_does_not_narrow_the_window() -> None:
    """#2758 review: docs/ros2.md's two timers 40 ms apart at 10 Hz, cycle 10
    written 25 ms late.  The intervals around it (125 and 75 ms, on both
    topics) narrowed a shortest-interval window to 37.5 ms, below the gap, and
    cycles 11 to 26 were all dropped."""
    written: List[Tuple[int, int, int]] = []
    for cycle in range(30):
        start = cycle * 100 + (25 if cycle == 10 else 0)
        written.append((start * _MS, 0, cycle))
        written.append(((start + 40) * _MS, 1, cycle))
    assert _pair_all(written) == [(cycle, cycle) for cycle in range(30)]


def test_a_drop_in_rate_is_followed_within_the_interval_history() -> None:
    """100 Hz with the halves 1 ms apart, then 10 Hz with them 20 ms apart:
    a tenth of the rate reads as losses until the faster intervals have left
    the history, and the cycles in between, whose halves are further apart than
    half the faster cycle, are dropped; none is paired across cycles."""
    written: List[Tuple[int, int, int]] = []
    start = 0
    for cycle in range(60):
        fast = cycle < 30
        written.append((start, 0, cycle))
        written.append((start + (1 if fast else 20) * _MS, 1, cycle))
        start += (10 if fast else 100) * _MS
    got = _pair_all(written)
    assert all(steering == acceleration for steering, acceleration in got)
    missing = set(range(60)) - {steering for steering, _ in got}
    assert len(missing) <= commands_module._CYCLE_INTERVALS


def test_a_lost_half_at_a_fast_rate_does_not_shift_the_pairing() -> None:
    # 50 Hz with the acceleration 8 ms after the steering, so the next cycle's
    # steering is 12 ms after it: a fixed 20 ms window would pair the orphaned
    # acceleration with it, and every later command would lag by a cycle.
    pairer = SteerAccelPairer()
    got: List[Tuple[float, float]] = []
    for k in range(1, 9):
        stamp = k * 20 * _MS
        commands = [pairer.steering(k / 10, stamp)] if k != 4 else []
        commands.append(pairer.acceleration(float(k), stamp + 8 * _MS))
        got += [
            (command.steering_rad, command.acceleration_mps2)
            for command in commands
            if command is not None
        ]
    assert got == [(k / 10, float(k)) for k in (1, 2, 3, 5, 6, 7, 8)]
    assert pairer.dropped == 1


def test_dropped_counts_every_half_left_unpaired() -> None:
    pairer = SteerAccelPairer(window_ns=20 * _MS)
    pairer.steering(0.1, 0)
    pairer.steering(0.2, 100 * _MS)  # supersedes 0.1
    pairer.acceleration(0.5, 0)  # late: dropped itself
    pairer.acceleration(0.6, 200 * _MS)  # 0.2 is stale
    assert pairer.dropped == 3
    assert pairer.window_ns == 20 * _MS


def test_a_negative_window_is_refused() -> None:
    with pytest.raises(ValueError):
        SteerAccelPairer(window_ns=-1)
    with pytest.raises(ValueError):
        CommandSourceConfig(
            name="vp",
            kind="steer_accel",
            steering_topic="/s",
            acceleration_topic="/a",
            pair_window_s=-0.1,
        )


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


def _point(t: float, x: float, v: float) -> TrajectoryCommandPoint:
    return TrajectoryCommandPoint(_us(t), Pose.from_xyz_yaw(x, 0.0, 0.0, 0.0), v)


def test_a_timed_trajectory_keeps_its_timing() -> None:
    command = TrajectoryCommand(
        stamp_us=_us(10.0), points=(_point(0.0, 0.0, 2.0), _point(0.5, 1.0, 2.0))
    )
    plan = plan_from_trajectory(command, anchor_us=_us(10.0))
    assert plan.timestamps_us == [10_000_000, 10_500_000]
    assert plan.positions[1][0] == pytest.approx(1.0)


def test_an_untimed_trajectory_is_timed_from_its_speeds() -> None:
    command = TrajectoryCommand(
        stamp_us=0,
        points=(_point(0.0, 0.0, 2.0), _point(0.0, 2.0, 2.0), _point(0.0, 6.0, 6.0)),
    )
    plan = plan_from_trajectory(command, anchor_us=_us(1.0))
    # 2 m at 2 m/s, then 4 m at a mean of 4 m/s.
    assert plan.timestamps_us == [1_000_000, 2_000_000, 3_000_000]


def test_an_untimed_segment_length_is_math_dist() -> None:
    # plan_from_trajectory spells math.dist as math.hypot of the differences:
    # the two give the same number.
    start = Pose.from_xyz_yaw(0.1, 0.7, 5.0, 0.0)
    end = Pose.from_xyz_yaw(3.3, -2.9, -1.0, 0.0)
    command = TrajectoryCommand(
        stamp_us=0,
        points=(
            TrajectoryCommandPoint(0, start, 1.0),
            TrajectoryCommandPoint(0, end, 1.0),
        ),
    )
    plan = plan_from_trajectory(command, anchor_us=0)
    length = math.dist(start.position[:2], end.position[:2])
    assert plan.timestamps_us == [0, int(round(length * 1_000_000))]


def test_received_is_a_source_name_and_a_command() -> None:
    assert Received == Tuple[str, Command]


def test_an_untimed_trajectory_ends_where_it_stops() -> None:
    command = TrajectoryCommand(
        stamp_us=0,
        points=(_point(0.0, 0.0, 1.0), _point(0.0, 1.0, 0.0), _point(0.0, 2.0, 0.0)),
    )
    plan = plan_from_trajectory(command, anchor_us=0)
    # The second segment has no speed to be timed by: the plan ends before it.
    assert len(plan) == 2
