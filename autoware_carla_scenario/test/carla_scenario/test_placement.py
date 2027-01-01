"""Placing a road user so a measure reads a value at the start
(:mod:`autoware_carla_scenario.placement`), and cut_in's measured gap."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import measures, placement
from autoware_carla_scenario.constants import BUMPER_PROBE_ROLE_NAME, EGO_ROLE_NAME
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose, Lanelet2Pose
from autoware_carla_scenario.coordinate.transform import lanelet_length, to_carla_world
from autoware_carla_scenario.measures import (
    VEHICLE_AHEAD_GAP_M,
    Bumpers,
    read_measure,
    set_measured_scenario,
)
from autoware_carla_scenario.placement import (
    place_at_vehicle_ahead_gap,
    solve_along,
    vehicle_bumpers,
)

from . import _lane_maps
from ._fake_world import ActorsById, FakeActorList
from ._lane_maps import LaneMap, bend, build_road, straight

_DATA = Path(__file__).resolve().parents[3] / "data"


# ---------------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------------


def test_the_solver_finds_a_linear_crossing() -> None:
    s = solve_along(lambda s: 2.0 * s - 4.0, 13.0, 0.0, 50.0)

    assert s == pytest.approx(8.5, abs=1e-3)


def test_the_solver_takes_the_first_crossing() -> None:
    # Up to 10 at s = 10, back down after: 5 is read at s = 5 first.
    s = solve_along(lambda s: 10.0 - abs(s - 10.0), 5.0, 0.0, 30.0, step=0.7)

    assert s == pytest.approx(5.0, abs=1e-3)


def test_the_solver_skips_where_nothing_is_read() -> None:
    s = solve_along(lambda s: None if s < 3.0 else s, 7.25, 0.0, 10.0)

    assert s == pytest.approx(7.25, abs=1e-3)


def test_the_solver_reads_the_high_end_of_the_interval() -> None:
    # Samples at 0, 1, ..., 10, then high itself: 10.4 is only read at 10.5.
    s = solve_along(lambda s: s, 10.4, 0.0, 10.5, step=1.0)

    assert s == pytest.approx(10.4, abs=1e-3)


def _step(s: float) -> float:
    # 5 before s = 10, where it jumps to 50 and falls 1.5 per metre after.
    if s < 10.0:
        return 5.0
    return 50.0 - 1.5 * (s - 10.0)


def test_the_solver_passes_over_a_jump_to_the_real_crossing() -> None:
    # The reads at s = 9.5 and s = 10 straddle 20 across the jump; the
    # measure reads 20 only at s = 30.
    s = solve_along(_step, 20.0, 0.0, 40.0)

    assert s == pytest.approx(30.0, abs=1e-3)
    assert _step(s) == pytest.approx(20.0, abs=1e-3)


def test_a_jump_alone_is_no_answer() -> None:
    # Only the jump straddles 20 on [0, 15]: nothing there reads it.
    with pytest.raises(
        ValueError,
        match=r"cannot read 20: .* reads 5\.00 to 50\.00, passing 20 only where "
        r"it jumps or reads nothing \(first between s = 9\.50 and 10\.00\)",
    ):
        solve_along(_step, 20.0, 0.0, 15.0)


def _vertex(s: float) -> float:
    # Falls 1 per metre, and steps down 4 cm at s = 5, as stop_line_distance_m
    # does where a lane's heading changes at a vertex.
    return 10.0 - s - (0.04 if s > 5.0 else 0.0)


def test_a_target_inside_a_few_cm_step_is_taken_at_the_step() -> None:
    # 4.98 lies inside the step from 5.00 to 4.96: refused as a jump, it made
    # place_at_stop_line_distance refuse a distance its lane reaches (#2931).
    s = solve_along(_vertex, 4.98, 0.0, 10.0, max_step=0.1)

    assert s == pytest.approx(5.0, abs=1e-3)


@pytest.mark.parametrize("target", [5.06, 5.07])
def test_a_target_in_the_upper_half_of_a_rising_step_takes_its_top(
    target: float,
) -> None:
    # Rises 1 per metre and steps up 8 cm at s = 5: the bracket's high end,
    # s = 5 reading 5.08, is nearer these targets than its low side (5.00),
    # so the answer reads no more than max_step / 2 off the target.
    def rising(s: float) -> float:
        return s + (0.08 if s >= 5.0 else 0.0)

    s = solve_along(rising, target, 0.0, 10.0, max_step=0.1)

    assert s == pytest.approx(5.0, abs=1e-3)
    assert abs(rising(s) - target) <= 0.02 + 1e-9


@pytest.mark.parametrize(
    ("target", "sides"),
    [
        (14.93, [14.92]),
        # Midway: either side reads 4 cm off.
        (14.96, [14.92, 15.0]),
        (14.99, [15.0]),
    ],
)
def test_a_falling_step_takes_its_side_nearer_the_target(
    target: float, sides: list[float]
) -> None:
    # Falls 1 per metre and steps down 8 cm at s = 5, from 15.00 to 14.92, as
    # stop_line_distance_m does: each target is taken on the side nearer it.
    def falling(s: float) -> float:
        return 20.0 - s - (0.08 if s >= 5.0 else 0.0)

    s = solve_along(falling, target, 0.0, 10.0, max_step=0.1)

    assert s == pytest.approx(5.0, abs=1e-3)
    assert any(falling(s) == pytest.approx(side, abs=1e-6) for side in sides)


def test_a_step_is_a_jump_unless_the_caller_allows_it() -> None:
    # Unit-agnostic by default: any step over the target is a jump.
    with pytest.raises(ValueError, match="only where it jumps"):
        solve_along(_vertex, 4.98, 0.0, 5.2)
    with pytest.raises(ValueError, match="only where it jumps"):
        solve_along(
            lambda s: 10.0 - s - (0.5 if s > 5.0 else 0.0), 4.8, 0.0, 5.2, max_step=0.1
        )


def _stops_reading(s: float) -> float | None:
    # Falls 1 per metre to 0 at s = 5.2, and reads nothing past it, as
    # stop_line_distance_m does once the front bumper is past the line.
    return None if s > 5.2 else 5.2 - s


@pytest.mark.parametrize(("target", "expected"), [(0.1, 5.1), (0.3, 4.9)])
def test_the_solver_finds_a_target_between_the_last_read_and_where_it_stops(
    target: float, expected: float
) -> None:
    # Read at 5.0 (0.2) and 5.5 (nothing): 0.1 lies only between the last
    # read and the edge, which no pair of reads straddles (#3857).
    s = solve_along(_stops_reading, target, 0.0, 10.0)

    assert s == pytest.approx(expected, abs=1e-3)
    value = _stops_reading(s)
    assert value is not None
    assert value == pytest.approx(target, abs=1e-3)


def test_the_solver_takes_an_edge_within_its_loose_tolerance() -> None:
    # Stops reading at s = 5.1, where it reads 0.104: as near 0.1 as a
    # bisection's end may read, and as near as the measure comes.  It is
    # taken 2 mm short of the edge, which reads 0.106 (#3860).
    def stops_short(s: float) -> float | None:
        return None if s > 5.1 else 5.204 - s

    s = solve_along(stops_short, 0.1, 0.0, 10.0)

    assert s == pytest.approx(5.098, abs=1e-6)


def _assert_clear_of(s: float, edge: float, value: float | None) -> None:
    """*s* reads within the solver's loose tolerance of the target, *value*
    off it, and lies 2 mm off *edge*, not on it, where float error in the
    run would read past it (#3860)."""
    assert value is not None
    assert abs(value) <= 10 * placement.TOLERANCE
    assert abs(s - edge) == pytest.approx(2e-3, abs=1e-6)


def _stops_short(s: float) -> float | None:
    return None if s > 5.1 else 5.204 - s


def _starts_short(s: float) -> float | None:
    return None if s < 4.9 else s - 4.796


def _jumps_away_short(s: float) -> float:
    # Nears 0.1 to 0.104 at s = 5.1, then jumps to the next stop line.
    return 5.204 - s if s <= 5.1 else 63.4 - s


def _jumps_over_short(s: float) -> float:
    # Nears 0.1 to 0.105 at s = 5.1, then jumps to -1 past it: the reads at
    # 5.0 and 5.5 straddle 0.1, and the bisection ends on the jump.
    return 5.205 - s if s < 5.1 else 4.1 - s


@pytest.mark.parametrize(
    ("measure", "edge"),
    [
        (_stops_short, 5.1),
        (_starts_short, 4.9),
        (_jumps_away_short, 5.1),
        (_jumps_over_short, 5.1),
    ],
)
def test_a_placement_taken_at_an_edge_keeps_off_it(measure: Any, edge: float) -> None:
    """Where it stops reading, starts reading or jumps by more than
    max_step, the edge itself is not taken (#3860)."""
    s = solve_along(measure, 0.1, 0.0, 10.0, max_step=0.1)

    value = measure(s)
    _assert_clear_of(s, edge, None if value is None else value - 0.1)


@pytest.mark.parametrize(
    ("at_edge", "expected"),
    [
        # 2 mm and 1 mm off read 0.1115 and 0.1105: 0.2 mm off is taken.
        (0.1095, 5.1 - 2e-4),
        # 0.2 mm off reads 0.1101 too: the edge is all there is.
        (0.1099, 5.1),
    ],
)
def test_a_placement_keeps_the_largest_margin_that_still_reads(
    at_edge: float, expected: float
) -> None:
    s = solve_along(lambda s: None if s > 5.1 else at_edge + 5.1 - s, 0.1, 0.0, 10.0)

    assert s == pytest.approx(expected, abs=1e-6)


def test_a_jump_right_after_the_window_s_first_read_is_found() -> None:
    """Read at 5.0 (0.203) and 5.5 (57.9): with no read before 5.0 to say
    the measure nears 0.1 there, the jump between was not looked for, and
    0.1, at 5.103, was refused, though found from low = 4.6 (#3860)."""

    def jumps_away(s: float) -> float:
        return 5.203 - s if s <= 5.2 else 63.4 - s

    s = solve_along(jumps_away, 0.1, 5.0, 10.0, max_step=0.1)

    assert s == pytest.approx(5.103, abs=1e-3)
    assert jumps_away(s) == pytest.approx(0.1, abs=1e-3)
    assert solve_along(jumps_away, 0.1, 4.6, 10.0, max_step=0.1) == pytest.approx(
        s, abs=1e-6
    )


@pytest.mark.parametrize("max_step", [0.0, 0.1])
def test_a_jump_is_found_where_drift_outweighs_it(max_step: float) -> None:
    """Falls 1 per metre to 0.3 at s = 0.7, jumps up to 0.5 and rises 1 per
    metre after: reads 0.5 at 0.5, 0.55 at 0.75 and 0.8 at 1.0.  The later
    half changes more, by drift alone; the jump, with 0.4 before it at 0.6,
    is in the earlier one, which the second scan keeps, whatever max_step
    (#3860)."""

    def drifts(s: float) -> float:
        return 1.0 - s if s < 0.7 else s - 0.2

    s = solve_along(drifts, 0.4, 0.0, 2.0, max_step=max_step)

    assert s == pytest.approx(0.6, abs=1e-3)
    assert drifts(s) == pytest.approx(0.4, abs=1e-3)


def test_a_jump_right_after_the_first_read_since_it_started_reading_is_found() -> None:
    """Reads nothing before 4.75, then 0.203 at 5.0 and 57.9 at 5.5: no read
    before 5.0 says the measure nears 0.1 there either (#3860)."""

    def starts_then_jumps(s: float) -> float | None:
        if s < 4.75:
            return None
        return 5.203 - s if s <= 5.2 else 63.4 - s

    s = solve_along(starts_then_jumps, 0.1, 0.0, 10.0, max_step=0.1)

    assert s == pytest.approx(5.103, abs=1e-3)


@pytest.mark.parametrize("max_step", [0.0, 0.1])
def test_a_vertex_step_before_the_jump_is_not_taken_for_it(max_step: float) -> None:
    """Falls 1 per metre, steps up 4 cm at a vertex at 4.94 and jumps to the
    next stop line at 5.0.  Moving back across the step alone does not make
    the first scan keep the half it is in: 0.05, at 4.99, between the vertex
    and the line, is found, where master finds it, whatever max_step."""

    def vertex_then_line(s: float) -> float:
        if s >= 5.0:
            return 65.0 - s
        return 5.0 - s + (0.04 if s >= 4.94 else 0.0)

    s = solve_along(vertex_then_line, 0.05, 1.0, 11.0, max_step=max_step)

    assert s == 4.990234316559508
    assert vertex_then_line(s) == pytest.approx(0.05, abs=1e-3)


def test_a_crossing_bracketed_past_the_target_is_kept() -> None:
    """A measure that rises, falls past -0.138, turns, falls and rises
    again: the first scan's answer, master's, stands -- the second scan's
    bisection is only tried where the first finds nothing."""

    def zigzag(s: float) -> float:
        if s < 0.19:
            return 1.03 + s
        if s < 1.526:
            return 1.18 - (s - 0.19)
        if s < 1.749:
            return -0.27 + (s - 1.526)
        if s < 1.869:
            return -0.047 - (s - 1.749)
        return 0.517 + (s - 1.869)

    s = solve_along(zigzag, -0.138, 0.0, 2.99)

    assert s == 1.8401718363165855
    assert zigzag(s) == pytest.approx(-0.138, abs=1e-3)


def test_a_bisection_ending_on_a_jump_keeps_off_it_on_its_high_side() -> None:
    """Falls to 0.2 at 5.1 and jumps down to 0.095 there, across 0.1: the
    high side reads nearer, and is taken 2 mm past the jump (#3860)."""

    def jumps_down(s: float) -> float:
        return 5.3 - s if s < 5.1 else 5.195 - s

    s = solve_along(jumps_down, 0.1, 0.0, 10.0, max_step=0.1)

    assert s == pytest.approx(5.102, abs=1e-6)
    _assert_clear_of(s, 5.1, jumps_down(s) - 0.1)


@pytest.mark.parametrize(
    ("low", "high", "step"),
    [
        # high - low overflows to inf.
        (-1e308, 1e308, 0.5),
        # (high - low) / step does.
        (0.0, 1e300, 1e-300),
        (0.0, math.inf, 0.5),
        (-math.inf, 0.0, 0.5),
    ],
)
def test_a_span_too_large_to_read_across_is_refused(
    low: float, high: float, step: float
) -> None:
    """A ValueError saying why, not a bare OverflowError from int() (#3005)."""
    with pytest.raises(ValueError, match="finite number of reads"):
        solve_along(lambda s: s, 0.5, low, high, step=step)


@pytest.mark.parametrize(
    ("low", "high", "step", "match"),
    [
        (0.0, math.nan, 0.5, "no interval"),
        (math.nan, 1.0, 0.5, "no interval"),
        (0.0, 1.0, math.nan, "step must be positive"),
    ],
)
def test_a_nan_bound_or_step_is_refused(
    low: float, high: float, step: float, match: str
) -> None:
    """Not int()'s "cannot convert float NaN to integer"."""
    with pytest.raises(ValueError, match=match):
        solve_along(lambda s: s, 0.5, low, high, step=step)


@pytest.mark.parametrize(("target", "expected"), [(0.1, 5.103), (0.05, 5.153)])
def test_the_solver_finds_a_target_between_the_last_read_and_a_jump_away(
    target: float, expected: float
) -> None:
    # Falls 1 per metre to 0.003 at s = 5.2, then jumps to 58 and falls on,
    # as stop_line_distance_m does once it reads the next stop line: read at
    # 5.0 (0.203) and 5.5 (57.9), the target lies before the jump (#3857).
    def jumps_away(s: float) -> float:
        return 5.203 - s if s <= 5.2 else 63.4 - s

    s = solve_along(jumps_away, target, 0.0, 10.0, max_step=0.1)

    assert s == pytest.approx(expected, abs=1e-3)
    assert jumps_away(s) == pytest.approx(target, abs=1e-3)


def test_the_solver_finds_a_target_between_where_it_starts_and_the_first_read() -> None:
    # Read at 4.5 (nothing) and 5.0 (0.2): 0.1 lies between the edge and the
    # first read.
    def starts_reading(s: float) -> float | None:
        return None if s < 4.8 else s - 4.8

    s = solve_along(starts_reading, 0.1, 0.0, 10.0)

    assert s == pytest.approx(4.9, abs=1e-3)


def test_past_where_it_stops_reading_is_still_out_of_reach() -> None:
    with pytest.raises(ValueError, match=r"cannot read 6: .* reads 0\.00 to 5\.20"):
        solve_along(_stops_reading, 6.0, 0.0, 10.0)


def _fixture_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MapManager, "_instance", None)
    MapManager().initialize(
        _DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm"
    )


def _stop_line_distance_at(pose: Lanelet2Pose, bumpers: Bumpers) -> float | None:
    from autoware_carla_scenario.measures import stop_line_distance_between

    at = to_carla_world(pose)
    return stop_line_distance_between(
        carla.Transform(
            carla.Location(x=at.x, y=at.y, z=at.z), carla.Rotation(yaw=at.yaw)
        ),
        bumpers,
    )


@pytest.mark.parametrize(
    ("spawn", "distance"),
    [
        # The measure reads 0.06 m, then nothing 0.5 m further on.
        (Lanelet2Pose(lanelet_id=27, s=60.0), 0.1),
        (Lanelet2Pose(lanelet_id=27, s=60.0), 0.3),
        # It reads 0.04 m, then the next stop line, 58 m on.
        (Lanelet2Pose(lanelet_id=551, s=0.0), 0.1),
        (Lanelet2Pose(lanelet_id=439, s=0.0), 0.1),
        (Lanelet2Pose(lanelet_id=439, s=0.0), 0.3),
        # Turned from the lane, with an offset.
        (Lanelet2Pose(lanelet_id=19, s=60.0, heading=-0.5), 0.1),
        (Lanelet2Pose(lanelet_id=19, s=60.0, t=1.2, heading=0.3), 0.05),
    ],
)
def test_the_fixture_map_s_stop_line_is_reached_close_to_the_line(
    monkeypatch: pytest.MonkeyPatch, spawn: Lanelet2Pose, distance: float
) -> None:
    """Refused where no pair of reads 0.5 m apart straddles the distance
    (#3857)."""
    from autoware_carla_scenario.placement import place_at_stop_line_distance

    _fixture_map(monkeypatch)
    bumpers = Bumpers(front=2.4, rear=2.4)

    pose = place_at_stop_line_distance(spawn, distance, ego_bumpers=bumpers)

    assert (pose.t, pose.heading) == (spawn.t, spawn.heading)
    value = _stop_line_distance_at(pose, bumpers)
    assert value is not None
    # Within solve_along's loose tolerance: the measure steps by a few
    # centimetres where the lane's heading changes.
    assert value == pytest.approx(distance, abs=0.01)


@pytest.mark.parametrize(
    ("spawn", "distance"),
    [
        # It reads 0.041 m, then nothing, 1e-6 m further on.
        (Lanelet2Pose(lanelet_id=242, s=0.0), 0.04),
        # It reads 0.107 m, then the next stop line, 58.7 m.
        (Lanelet2Pose(lanelet_id=439, s=0.0), 0.1),
    ],
)
def test_a_stop_line_placement_near_where_the_measure_jumps_keeps_off_it(
    monkeypatch: pytest.MonkeyPatch, spawn: Lanelet2Pose, distance: float
) -> None:
    """Where the measure comes only within the loose tolerance of the
    distance, it was taken on the edge: an ego 1 mm further on, as float
    error may put it, read no stop line or the next one (#3860)."""
    from autoware_carla_scenario.placement import place_at_stop_line_distance

    _fixture_map(monkeypatch)
    bumpers = Bumpers(front=2.4, rear=2.4)

    pose = place_at_stop_line_distance(spawn, distance, ego_bumpers=bumpers)

    for nudge in (-1e-3, 0.0, 1e-3):
        nudged = Lanelet2Pose(lanelet_id=pose.lanelet_id, s=pose.s + nudge)
        value = _stop_line_distance_at(nudged, bumpers)
        assert value is not None
        assert value == pytest.approx(distance, abs=0.01)


@pytest.mark.parametrize("distance", [0.0, math.nan])
def test_the_stop_line_itself_is_refused(
    monkeypatch: pytest.MonkeyPatch, distance: float
) -> None:
    """On the line the measure stops reading: nudged by float error, the ego
    would start with no stop line ahead, or the next one."""
    from autoware_carla_scenario.placement import place_at_stop_line_distance

    _fixture_map(monkeypatch)
    with pytest.raises(ValueError, match="must be positive"):
        place_at_stop_line_distance(
            Lanelet2Pose(lanelet_id=27, s=60.0),
            distance,
            ego_bumpers=Bumpers(front=2.4, rear=2.4),
        )


def test_the_stop_line_placement_keeps_the_spawn_offset_and_heading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ego was moved onto the centreline and turned along the lane, and
    the measure read for that pose, not the one it spawns at (#3858)."""
    from autoware_carla_scenario.placement import place_at_stop_line_distance

    _fixture_map(monkeypatch)
    bumpers = Bumpers(front=2.4, rear=2.4)
    spawn = Lanelet2Pose(lanelet_id=19, s=60.0, t=1.2, heading=0.3)

    pose = place_at_stop_line_distance(spawn, 25.0, ego_bumpers=bumpers)

    assert (pose.t, pose.heading) == (1.2, 0.3)
    value = _stop_line_distance_at(pose, bumpers)
    assert value is not None
    assert value == pytest.approx(25.0, abs=0.01)


def test_the_fixture_map_s_stop_line_distance_is_placed_across_a_vertex() -> None:
    """Refused on lanelet 439, where the measure steps 2.017 -> 1.976 m at a
    vertex of the lane (#2931)."""
    from pathlib import Path

    from autoware_carla_scenario.coordinate.map_manager import MapManager
    from autoware_carla_scenario.coordinate.poses import Lanelet2Pose
    from autoware_carla_scenario.coordinate.transform import to_carla_world
    from autoware_carla_scenario.measures import Bumpers, stop_line_distance_between
    from autoware_carla_scenario.placement import place_at_stop_line_distance

    data = Path(__file__).resolve().parents[3] / "data"
    MapManager._instance = None
    MapManager().initialize(
        data / "nishishinjuku_carla.xodr", data / "nishishinjuku.osm"
    )
    bumpers = Bumpers(front=2.6, rear=2.2)
    pose = place_at_stop_line_distance(
        Lanelet2Pose(lanelet_id=439, s=0.0), 2.0, ego_bumpers=bumpers
    )
    at = to_carla_world(pose).to_carla_transform()
    assert stop_line_distance_between(at, bumpers) == pytest.approx(2.0, abs=0.05)


def _fresh_stop_line_distance_at(
    monkeypatch: pytest.MonkeyPatch, pose: Lanelet2Pose, bumpers: Bumpers
) -> float | None:
    """What a run reads at *pose* on its first tick: nothing read before
    it, no lane frame kept."""
    monkeypatch.setattr(measures, "_FRAME_MEMO", measures._FrameMemo())
    monkeypatch.setattr(measures, "_STOP_LINES", measures._StopLines())
    return _stop_line_distance_at(pose, bumpers)


@pytest.mark.parametrize(
    ("spawn", "bumpers", "distance", "placed"),
    [
        # Placed on 3002203 at s=31.63, read 30 by the solver, 30.9 fresh:
        # fresh, the lane jumps from 25 to 35.9 there, never reading 30.
        *(
            (Lanelet2Pose(lanelet_id=lanelet, s=1.0), Bumpers(4.0, 1.0), 30.0, False)
            for lanelet in (3002209, 3002210, 3002211)
        ),
        # At the spawn the ego is taken to be on 3002040, whose lane has no
        # stop line; 0.5 m on, on 3012427: the lane is read from there.
        (Lanelet2Pose(lanelet_id=3012427, s=4.2), Bumpers(2.4, 2.4), 10.0, True),
    ],
)
def test_the_stop_line_placement_reads_as_a_run_starts(
    monkeypatch: pytest.MonkeyPatch,
    spawn: Lanelet2Pose,
    bumpers: Bumpers,
    distance: float,
    placed: bool,
) -> None:
    """The solver's reads kept the lane frame of the read before, so the pose
    it took could read otherwise fresh: what the run starts with (#4001).
    Each read is fresh now, so a pose taken reads the distance fresh too."""
    from autoware_carla_scenario.placement import place_at_stop_line_distance

    _fixture_map(monkeypatch)
    # Something read before, as in a sweep: no read depends on it.
    _stop_line_distance_at(Lanelet2Pose(lanelet_id=19, s=60.0), bumpers)
    if not placed:
        with pytest.raises(ValueError, match=f"cannot read {distance:g}"):
            place_at_stop_line_distance(spawn, distance, ego_bumpers=bumpers)
        return

    pose = place_at_stop_line_distance(spawn, distance, ego_bumpers=bumpers)

    value = _fresh_stop_line_distance_at(monkeypatch, pose, bumpers)
    assert value is not None
    assert value == pytest.approx(distance, abs=0.02)


def test_a_placement_leaves_the_run_s_lane_frame_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A placement during a run reads fresh, and the frame the run kept is
    still the one it reads by (#4001)."""
    from autoware_carla_scenario.placement import place_at_stop_line_distance

    _fixture_map(monkeypatch)
    bumpers = Bumpers(front=2.4, rear=2.4)
    assert _stop_line_distance_at(Lanelet2Pose(lanelet_id=19, s=60.0), bumpers)
    kept = measures._FRAME_MEMO.frame
    assert kept is not None

    place_at_stop_line_distance(
        Lanelet2Pose(lanelet_id=3002209, s=1.0), 30.0, ego_bumpers=bumpers
    )

    assert measures._FRAME_MEMO.frame is kept
    # A run starts afresh: what the run before kept is not read by.
    set_measured_scenario(None)
    assert measures._FRAME_MEMO.frame is None


def test_the_vehicle_ahead_placement_finds_the_ego_s_lane_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its trials move only the vehicle ahead: the ego's lane is found
    afresh once and read by for the rest (658 frames, 20 times slower,
    were it found for each), and the run's frame is left as it was (#4001)."""
    _fixture_map(monkeypatch)
    bumpers = Bumpers(front=4.0, rear=1.0)
    assert _stop_line_distance_at(Lanelet2Pose(lanelet_id=19, s=60.0), bumpers)
    kept = measures._FRAME_MEMO.frame
    assert kept is not None
    ego = to_carla_world(
        Lanelet2Pose(lanelet_id=3013032, s=0.8 * lanelet_length(3013032))
    ).to_carla_transform()
    built = measures._FRAMES_BUILT["count"]

    pose = place_at_vehicle_ahead_gap(
        ego, 3013032, 40.0, ego_bumpers=bumpers, npc_bumpers=Bumpers(2.4, 2.4)
    )

    assert measures._FRAMES_BUILT["count"] == built + 1
    assert measures._FRAME_MEMO.frame is kept
    other = to_carla_world(pose).to_carla_transform()
    gap = measures.vehicle_ahead_gap_between(ego, bumpers, other, Bumpers(2.4, 2.4))
    assert gap == pytest.approx(40.0, abs=0.02)


def test_the_lane_before_a_stop_line_is_the_one_straight_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lanelet 2 is entered by 124322, a left turn of the junction before,
    and by 124461, the road straight behind it: the lane back is the road
    (#3398), not the lowest id."""
    from autoware_carla_scenario.measures import AHEAD_RANGE_M

    monkeypatch.setattr(MapManager, "_instance", None)
    MapManager().initialize(
        _DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm"
    )
    assert placement._lanelets_before(2, AHEAD_RANGE_M)[0] == 124461
    # At a junction's exit the turns end as straight as the straight
    # lanelet: the one tagged straight is taken (19: 394 right, 395 straight;
    # 46: 425 right, 428 straight).
    assert placement._lanelets_before(19, AHEAD_RANGE_M)[0] == 395
    assert placement._lanelets_before(46, AHEAD_RANGE_M)[0] == 428


def _stop_line_lane_at(pose: Lanelet2Pose, bumpers: Bumpers) -> list[int]:
    from autoware_carla_scenario.measures import stop_line_lane

    at = to_carla_world(pose)
    return stop_line_lane(
        carla.Transform(
            carla.Location(x=at.x, y=at.y, z=at.z), carla.Rotation(yaw=at.yaw)
        ),
        bumpers,
    )


#: Lanelet 124209's lane to its stop line, on lanelet 3001220.  Back from it
#: the lane runs through 583, 543 and 306; 543 forks into 583 and 581, whose
#: branch leads to the stop line on 3001225 (#3997).
_SPAWN_BRANCH = [583, 124199, 124204, 124209, 584, 554, 3001220]


@pytest.mark.parametrize("distance", [20.0, 25.0])
def test_the_stop_line_placement_reads_the_spawn_s_own_stop_line(
    monkeypatch: pytest.MonkeyPatch, distance: float
) -> None:
    """Behind the fork on 543 the measure reads the stop line on 3001225, the
    other branch's, 25 m away at 543 s=0.41: the ego is placed where it reads
    the spawn's own, on 583 for 25 m (#3997)."""
    from autoware_carla_scenario.placement import place_at_stop_line_distance

    _fixture_map(monkeypatch)
    bumpers = Bumpers(front=2.4, rear=2.4)
    spawn = Lanelet2Pose(lanelet_id=124209, s=5.8)

    pose = place_at_stop_line_distance(spawn, distance, ego_bumpers=bumpers)

    read_along = _stop_line_lane_at(pose, bumpers)
    assert read_along == _SPAWN_BRANCH[_SPAWN_BRANCH.index(pose.lanelet_id) :]
    value = _stop_line_distance_at(pose, bumpers)
    assert value is not None
    assert value == pytest.approx(distance, abs=0.01)


def test_a_stop_line_distance_reached_only_behind_a_fork_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """30 m before the spawn's stop line lies behind the fork on 543, where
    the measure reads the other branch's, nearer: it was placed on 306 at
    s=9.79, reading 30 m to the stop line on 3001225 and 32.6 m from the
    spawn's (#3997)."""
    from autoware_carla_scenario.placement import place_at_stop_line_distance

    _fixture_map(monkeypatch)
    with pytest.raises(ValueError, match="stop line on lanelet 3001220"):
        place_at_stop_line_distance(
            Lanelet2Pose(lanelet_id=124209, s=5.8),
            30.0,
            ego_bumpers=Bumpers(front=2.4, rear=2.4),
        )


def test_a_stop_line_distance_refused_says_a_nearer_stop_line_is_read_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lanelet 439 carries a traffic-light line at s=0 and a road-marking
    line at s=7.84.  From the spawn the ego reads the second; 10 m before it,
    on lanelet 12, the ego reads the first, nearer, so 10 m is refused: the
    refusal says which stop line it measured and which it read instead
    (#2934)."""
    from autoware_carla_scenario.placement import place_at_stop_line_distance

    _fixture_map(monkeypatch)
    with pytest.raises(ValueError) as refused:
        place_at_stop_line_distance(
            Lanelet2Pose(lanelet_id=439, s=0.0),
            10.0,
            ego_bumpers=Bumpers(front=2.6, rear=2.2),
        )

    message = str(refused.value)
    assert (
        "the stop line on lanelet 439 (line 1865, road_marking, at s=7.84)" in message
    )
    assert "cannot read 10: " in message and "reads 5.00 to 7.84" in message
    assert (
        "; for part of that window it reads a nearer stop line (line 1864, "
        "traffic_light, at s=0.00) first, which does not count" in message
    )


def test_the_solver_says_what_it_can_reach() -> None:
    with pytest.raises(
        ValueError, match=r"the gap cannot read 40: .* reads 0\.00 to 20\.00"
    ):
        solve_along(lambda s: s, 40.0, 0.0, 20.0, what="the gap")
    with pytest.raises(ValueError, match="reads nothing"):
        solve_along(lambda s: None, 1.0, 0.0, 5.0)


# ---------------------------------------------------------------------------
# Placement -> measure, on synthetic Lanelet2 maps
# ---------------------------------------------------------------------------

#: The ego's and the NPC's bumpers (a Lincoln MKZ and a Mini, about).
_EGO = Bumpers(front=2.6, rear=2.2)
_NPC = Bumpers(front=1.9, rear=1.8)


def _measured(ego: carla.Transform, npc: Lanelet2Pose) -> Any:
    """What the measure reads with the ego at *ego* and the NPC spawned at
    *npc*, as a Lanelet2Pose spawns (x, y and heading off the lanelet)."""
    at = to_carla_world(npc)
    world = _World(
        [
            _Actor(1, str(EGO_ROLE_NAME), ego, _EGO),
            _Actor(2, "npc1", at.to_carla_transform(), _NPC),
        ]
    )
    return read_measure(VEHICLE_AHEAD_GAP_M, world)


def _ego_at(built: LaneMap, lane: str, segment: int, s: float) -> carla.Transform:
    return to_carla_world(
        Lanelet2Pose(lanelet_id=built.id(lane, segment), s=s)
    ).to_carla_transform()


@pytest.fixture
def straight_road() -> Iterator[LaneMap]:
    built = build_road(
        straight(300.0),
        [0.0, 100.0, 200.0, 300.0],
        [-1.75, 1.75, 5.25],
        {"ego": (0, False), "left": (1, False)},
    )
    yield from _lane_maps.loaded(built)


_RADIUS = 120.0


@pytest.fixture
def curve() -> Iterator[LaneMap]:
    """Town04's highway: three lanes round a bend, the outer one longer, so
    the same ``s`` lies at different places on lanelets beside each other."""
    arc = _RADIUS * math.radians(90.0)
    built = build_road(
        bend(30.0, _RADIUS, 90.0, 80.0),
        [0.0, 30.0, 30.0 + arc / 2, 30.0 + arc, 30.0 + arc + 80.0],
        [-5.25, -1.75, 1.75, 5.25],
        {"outer": (0, False), "ego": (1, False), "inner": (2, False)},
    )
    yield from _lane_maps.loaded(built)


@pytest.fixture
def widths() -> Iterator[LaneMap]:
    built = build_road(
        straight(200.0),
        [0.0, 200.0],
        [-8.25, -1.25, 1.25, 3.75],
        {"wide": (0, False), "ego": (1, False), "narrow": (2, False)},
    )
    yield from _lane_maps.loaded(built)


@pytest.fixture(autouse=True)
def _no_scenario() -> Iterator[None]:
    set_measured_scenario(None)
    yield
    set_measured_scenario(None)


def test_on_a_straight_road_the_gap_is_bumper_to_bumper(straight_road: LaneMap) -> None:
    ego = _ego_at(straight_road, "ego", 0, 40.0)

    pose = place_at_vehicle_ahead_gap(
        ego, straight_road.id("left"), 15.0, ego_bumpers=_EGO, npc_bumpers=_NPC
    )

    # The NPC's origin 15 m plus both overhangs ahead of the ego's.
    assert pose.s == pytest.approx(40.0 + 2.6 + 15.0 + 1.8, abs=1e-3)
    assert _measured(ego, pose) == pytest.approx(15.0, abs=1e-3)


@pytest.mark.parametrize("lane", ["outer", "inner"])
@pytest.mark.parametrize("target", [2.0, 8.0, 15.0, 25.0])
@pytest.mark.parametrize("ego_s", [5.0, 40.0])
def test_on_a_curve_placement_reads_back_as_the_measure(
    curve: LaneMap, lane: str, target: float, ego_s: float
) -> None:
    ego = _ego_at(curve, "ego", 1, ego_s)

    # The NPC's lanelet is the one beside the ego's; a gap past its end is
    # not this lanelet's to stage.
    pose = place_at_vehicle_ahead_gap(
        ego, curve.id(lane, 1), target, ego_bumpers=_EGO, npc_bumpers=_NPC
    )

    assert _measured(ego, pose) == pytest.approx(target, abs=0.05)
    # The raw setting -- the NPC's s the ego's plus the gap and overhangs --
    # is off by the lanes' difference in length up to there.
    raw = Lanelet2Pose(lanelet_id=curve.id(lane, 1), s=ego_s + 2.6 + target + 1.8)
    error = _measured(ego, raw) - target
    assert (error < 0) == (lane == "outer")


def test_placement_on_the_next_lanelet_of_the_lane_beside(curve: LaneMap) -> None:
    """The ego near the end of its lanelet, the NPC on the lanelet after the
    one beside it: s runs on from one lanelet to the next."""
    ego = _ego_at(curve, "ego", 1, 85.0)

    pose = place_at_vehicle_ahead_gap(
        ego, curve.id("outer", 2), 20.0, ego_bumpers=_EGO, npc_bumpers=_NPC
    )

    assert _measured(ego, pose) == pytest.approx(20.0, abs=0.05)


def test_placement_in_a_wide_lane_beside(widths: LaneMap) -> None:
    ego = _ego_at(widths, "ego", 0, 30.0)

    pose = place_at_vehicle_ahead_gap(
        ego, widths.id("wide"), 12.0, ego_bumpers=_EGO, npc_bumpers=_NPC
    )

    assert _measured(ego, pose) == pytest.approx(12.0, abs=0.05)


def test_a_gap_the_lanelet_cannot_reach_is_refused(straight_road: LaneMap) -> None:
    ego = _ego_at(straight_road, "ego", 0, 60.0)

    with pytest.raises(ValueError, match=r"on lanelet \d+ \(length 100\.0 m\)"):
        place_at_vehicle_ahead_gap(
            ego, straight_road.id("left"), 50.0, ego_bumpers=_EGO, npc_bumpers=_NPC
        )


class _Probe:
    def __init__(self, actor_id: int, type_id: str = "vehicle.lincoln.mkz") -> None:
        self.id = actor_id
        self.type_id = type_id
        self.bounding_box = SimpleNamespace(
            location=SimpleNamespace(x=0.1), extent=SimpleNamespace(x=2.4)
        )
        self.destroyed = False
        #: Whether the world has ticked since it was spawned: CARLA's client
        #: destroys nothing it does not know yet.
        self.known = True

    def destroy(self) -> bool:
        if not self.known:
            return False
        self.destroyed = True
        return True


class _Blueprint:
    def __init__(self, bp_id: str) -> None:
        self.id = bp_id
        self.attributes: dict[str, str] = {}

    def set_attribute(self, key: str, value: str) -> None:
        self.attributes[key] = value


class _Library:
    def filter(self, pattern: str) -> list[_Blueprint]:
        return [_Blueprint("vehicle.lincoln.mkz")]

    def find(self, bp_id: str) -> _Blueprint:
        return _Blueprint(bp_id)


class _ProbeWorld:
    """A world that spawns the probe after *refusals* refusals."""

    def __init__(
        self,
        refusals: int = 0,
        actors: list[Any] | None = None,
        *,
        synchronous: bool = True,
        known: bool = True,
        world_id: int = 1,
    ) -> None:
        self.id = world_id
        self.refusals = refusals
        self.actors = actors or []
        self.heights: list[float] = []
        self.probes: list[_Probe] = []
        self.synchronous = synchronous
        self.known = known
        self.ticks: list[str] = []

    def get_settings(self) -> Any:
        return SimpleNamespace(synchronous_mode=self.synchronous)

    def _ticked(self, how: str) -> None:
        self.ticks.append(how)
        for probe in self.probes:
            probe.known = True

    def tick(self) -> None:
        self._ticked("tick")

    def wait_for_tick(self) -> None:
        self._ticked("wait_for_tick")

    def get_blueprint_library(self) -> _Library:
        return _Library()

    def get_actors(self) -> list[Any]:
        return self.actors

    def try_spawn_actor(self, blueprint: _Blueprint, at: Any) -> _Probe | None:
        self.heights.append(at.location.z)
        assert blueprint.attributes["role_name"] == BUMPER_PROBE_ROLE_NAME
        if len(self.heights) <= self.refusals:
            return None
        probe = _Probe(7)
        probe.known = self.known
        self.probes.append(probe)
        return probe


@pytest.fixture
def _no_bumpers_known(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(placement, "_BUMPERS", {})


def test_the_probe_has_the_role_the_measure_skips() -> None:
    from autoware_carla_scenario.measures import PROBE_ROLE

    assert BUMPER_PROBE_ROLE_NAME == PROBE_ROLE


@pytest.mark.usefixtures("_no_bumpers_known")
def test_the_bumpers_are_measured_once_per_blueprint() -> None:
    world: Any = _ProbeWorld()

    first = vehicle_bumpers(world, "vehicle.lincoln.mkz")
    again = vehicle_bumpers(world, "vehicle.lincoln.mkz")

    assert first == again
    assert (first.front, first.rear) == pytest.approx((2.5, 2.3))
    assert world.heights == [500.0]
    assert [p.destroyed for p in world.probes] == [True]


@pytest.mark.usefixtures("_no_bumpers_known")
def test_the_bumpers_are_measured_once_per_world() -> None:
    # #2219: keyed by blueprint alone, one world's (one server's) box was
    # served to every other for the rest of the process.
    first: Any = _ProbeWorld(world_id=1)
    other: Any = _ProbeWorld(world_id=2)

    vehicle_bumpers(first, "vehicle.lincoln.mkz")
    vehicle_bumpers(other, "vehicle.lincoln.mkz")
    vehicle_bumpers(first, "vehicle.lincoln.mkz")

    assert first.heights == [500.0]
    assert other.heights == [500.0]


@pytest.mark.usefixtures("_no_bumpers_known")
@pytest.mark.parametrize(
    ("synchronous", "tick"), [(True, "tick"), (False, "wait_for_tick")]
)
def test_a_probe_the_client_does_not_know_yet_is_destroyed_after_a_tick(
    synchronous: bool, tick: str
) -> None:
    """Destroyed before the world has ticked, the probe outlived its destroy():
    it fell from on high for the whole run, and the TrafficManager given it
    stalled the next synchronous tick until the process ran out of memory."""
    world: Any = _ProbeWorld(synchronous=synchronous, known=False)

    vehicle_bumpers(world, "vehicle.lincoln.mkz")

    assert world.ticks == [tick]
    assert [p.destroyed for p in world.probes] == [True]


@pytest.mark.usefixtures("_no_bumpers_known")
def test_a_probe_that_cannot_be_destroyed_is_reported() -> None:
    world: Any = _ProbeWorld(known=False)
    world._ticked = lambda how: world.ticks.append(how)  # stays unknown

    with pytest.raises(RuntimeError, match="could not be destroyed"):
        vehicle_bumpers(world, "vehicle.lincoln.mkz")


@pytest.mark.usefixtures("_no_bumpers_known")
def test_a_failed_read_is_the_error_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(box: Any) -> Any:
        raise KeyError("no extent")

    monkeypatch.setattr(placement, "bumpers_of_box", broken)
    world: Any = _ProbeWorld(known=False)
    world._ticked = lambda how: world.ticks.append(how)  # destroy fails too

    with pytest.raises(KeyError, match="no extent"):
        vehicle_bumpers(world, "vehicle.lincoln.mkz")


@pytest.mark.usefixtures("_no_bumpers_known")
def test_a_known_probe_is_destroyed_without_a_tick() -> None:
    world: Any = _ProbeWorld()

    vehicle_bumpers(world, "vehicle.lincoln.mkz")

    assert world.ticks == []
    assert [p.destroyed for p in world.probes] == [True]


@pytest.mark.usefixtures("_no_bumpers_known")
def test_a_vehicle_of_the_blueprint_already_spawned_is_read_not_probed() -> None:
    world: Any = _ProbeWorld(actors=[_Probe(1, "vehicle.lincoln.mkz")])

    bumpers = vehicle_bumpers(world, "vehicle.lincoln.mkz")

    assert (bumpers.front, bumpers.rear) == pytest.approx((2.5, 2.3))
    assert world.heights == []


@pytest.mark.usefixtures("_no_bumpers_known")
def test_a_refused_probe_is_tried_higher() -> None:
    world: Any = _ProbeWorld(refusals=2)

    bumpers = vehicle_bumpers(world, "vehicle.lincoln.mkz")

    assert (bumpers.front, bumpers.rear) == pytest.approx((2.5, 2.3))
    assert world.heights == [500.0, 1000.0, 1500.0]


@pytest.mark.usefixtures("_no_bumpers_known")
def test_no_probe_spawned_or_no_such_blueprint_is_an_error() -> None:
    world: Any = _ProbeWorld(refusals=3)

    with pytest.raises(ValueError, match="could be spawned to measure"):
        vehicle_bumpers(world, "vehicle.lincoln.mkz")
    assert world.heights == [500.0, 1000.0, 1500.0]
    with pytest.raises(ValueError, match="not a vehicle blueprint"):
        vehicle_bumpers(world, "vehicle.no.such")


# ---------------------------------------------------------------------------
# cut_in: the NPC placed so the measure reads the gap asked for
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def nishishinjuku() -> Iterator[MapManager]:
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(_DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm")
    yield manager
    MapManager._instance = saved


class _Actor:
    def __init__(
        self, actor_id: int, role: str, transform: Any, bumpers: Bumpers
    ) -> None:
        self.id = actor_id
        self.is_alive = True
        self.type_id = "vehicle.test"
        self.attributes = {"role_name": role}
        self._transform = transform
        self.bounding_box = SimpleNamespace(
            location=SimpleNamespace(x=(bumpers.front - bumpers.rear) / 2),
            extent=SimpleNamespace(x=(bumpers.front + bumpers.rear) / 2),
        )

    def get_location(self) -> Any:
        return self._transform.location

    def get_transform(self) -> Any:
        return self._transform

    def get_velocity(self) -> Any:
        return SimpleNamespace(x=0.0, y=0.0, z=0.0)


class _World(ActorsById):
    def __init__(self, actors: list[_Actor]) -> None:
        self._actors = actors

    def get_snapshot(self) -> Any:
        return SimpleNamespace(frame=id(self))

    def get_actors(self) -> FakeActorList:
        return FakeActorList(self._actors)


def _cut_in_npc_transform(monkeypatch, **config: Any) -> tuple[Any, Any]:
    """Run cut_in's setup with the world faked: the ego's and the NPC's spawn
    transforms, placed as the scenario places them."""
    from autoware_carla_scenario import EgoConfig, SpawnTransform
    from autoware_carla_scenario.coordinate.transform import to_opendrive
    from autoware_carla_scenario.examples import cut_in
    from autoware_carla_scenario.examples.configs import CutInConfig

    spawned: list[Any] = []

    class _Npc:
        def __init__(self, cfg: Any) -> None:
            self.config = cfg

        def spawn(self, world: Any) -> None:
            spawned.append(self.config)

    def snap(pose: Any, world: Any, **_kw: Any) -> CarlaWorldPose:
        # As the real one: x, y and heading off the lanelet, z from the world.
        return to_carla_world(pose)

    spawn = Lanelet2Pose(lanelet_id=20, s=5.0)
    ego_at = to_carla_world(spawn).to_carla_transform()

    def setup_ego_spawn(self: Any) -> Any:
        self.ego_config.spawn_location = SpawnTransform(ego_at)
        return to_opendrive(to_carla_world(spawn))

    monkeypatch.setattr(cut_in, "snap_to_carla_road", snap)
    monkeypatch.setattr(
        cut_in,
        "vehicle_bumpers",
        lambda world, vehicle_type: _EGO if vehicle_type == "vehicle.x" else _NPC,
    )
    monkeypatch.setattr(cut_in, "VehicleEntity", _Npc)
    monkeypatch.setattr(cut_in.CutInScenario, "_setup_ego_spawn", setup_ego_spawn)
    monkeypatch.setattr(cut_in.CutInScenario, "world", property(lambda self: None))
    monkeypatch.setattr(cut_in.CutInScenario, "register_entity", lambda self, e: None)

    scenario = cut_in.CutInScenario(
        EgoConfig(vehicle_type="vehicle.x", spawn_location=SpawnTransform(ego_at)),
        spawn_pose=spawn,
        config=CutInConfig(npc_lanelet_id=19, **config),
    )
    scenario.setup()
    (npc,) = spawned
    return ego_at, npc.spawn_location.value


@pytest.mark.parametrize("gap", [6.0, 12.5, 25.0])
def test_cut_in_places_the_npc_at_the_measured_gap(
    nishishinjuku: MapManager, monkeypatch, gap: float
) -> None:
    set_measured_scenario(None)
    ego_at, npc_at = _cut_in_npc_transform(monkeypatch, npc_gap_m=gap)

    world = _World(
        [
            _Actor(1, str(EGO_ROLE_NAME), ego_at, _EGO),
            _Actor(2, "npc1", npc_at, _NPC),
        ]
    )

    assert read_measure(VEHICLE_AHEAD_GAP_M, world) == pytest.approx(gap, abs=1e-2)


def test_cut_in_still_takes_the_raw_offset(
    nishishinjuku: MapManager, monkeypatch
) -> None:
    _ego_at, npc_at = _cut_in_npc_transform(monkeypatch, npc_ahead_m=10.0)

    expected = to_carla_world(Lanelet2Pose(lanelet_id=19, s=15.0))
    assert npc_at.location.x == pytest.approx(expected.x)
    assert npc_at.location.y == pytest.approx(expected.y)
