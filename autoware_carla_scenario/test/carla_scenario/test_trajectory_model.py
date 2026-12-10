"""The trajectory model: what a trajectory may be, and where it puts an entity.

Everything here is arithmetic on resolved CARLA world points -- the geometry
the follow-trajectory action asks every tick -- so it runs without a simulator.
"""

from __future__ import annotations

import math
from typing import Optional

import pytest

from autoware_carla_scenario import (
    AlwaysTrueCondition,
    CarlaWorldPose,
    MapPose,
    ReferenceContext,
    Trajectory,
    TrajectoryTimeCondition,
    TrajectoryTiming,
    TrajectoryVertex,
)
from autoware_carla_scenario.trajectory.model import (
    RelativeLanePose,
    ResolvedTrajectory,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteOppositePose,
    RouteRoadsidePose,
)
from autoware_carla_scenario.trajectory.resolve import (
    map_pose_to_carla,
    resolve_trajectory,
)


def _at(time: Optional[float]) -> Optional[TrajectoryTimeCondition]:
    """A vertex's time, as the condition it departs on."""
    return None if time is None else TrajectoryTimeCondition(time)


def _straight(times=(0.0, 1.0, 2.0), step=10.0, yaws=None) -> ResolvedTrajectory:
    """Vertices *step* m apart along CARLA +x."""
    count = len(times) if times is not None else 3
    return ResolvedTrajectory(
        xs=[step * index for index in range(count)],
        ys=[0.0] * count,
        zs=[0.0] * count,
        yaws=yaws if yaws is not None else [None] * count,
        times=list(times) if times is not None else None,
    )


# ---------------------------------------------------------------------------
# What a trajectory may be
# ---------------------------------------------------------------------------


class TestTrajectory:
    def test_a_bare_time_is_refused_saying_how_to_write_it(self) -> None:
        with pytest.raises(TypeError, match=r"advance=TrajectoryTimeCondition\(1.5\)"):
            TrajectoryVertex(MapPose(0.0, 0.0), 1.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"advance=TrajectoryTimeCondition\(2.0\)"):
            TrajectoryVertex(MapPose(0.0, 0.0), time=2.0)  # type: ignore[call-arg]

    def test_every_old_call_form_is_told_how_to_write_it_now(self) -> None:
        gate = AlwaysTrueCondition()
        pose = MapPose(0.0, 0.0)
        with pytest.raises(TypeError, match="one departure condition"):
            TrajectoryVertex(pose, 1.0, gate)  # type: ignore[call-arg, arg-type]
        with pytest.raises(TypeError, match="one departure condition"):
            TrajectoryVertex(pose, None, gate)  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="one departure condition"):
            TrajectoryVertex(pose, None, advance=gate)  # type: ignore[misc]
        with pytest.raises(TypeError, match=r"drop time=None"):
            TrajectoryVertex(pose, time=None, advance=gate)  # type: ignore[call-arg]
        with pytest.raises(TypeError, match=r"drop time=None"):
            TrajectoryVertex(pose, time=None)  # type: ignore[call-arg]
        with pytest.raises(TypeError, match=r"advance=TrajectoryTimeCondition\(2.0\)"):
            TrajectoryVertex(pose, 2.0, gate)  # type: ignore[call-arg, arg-type]

    def test_reading_a_vertex_does_not_import_carla(self) -> None:
        """The editor builds and reads trajectories without a simulator."""
        import subprocess
        import sys

        code = (
            "import sys\n"
            "from autoware_carla_scenario.trajectory.model import ("
            "MapPose, Trajectory, TrajectoryVertex)\n"
            # A condition of its own: anything with a check() will do.
            "class Gate:\n"
            "    label = 'gate'\n"
            "    def check(self, world, elapsed):\n"
            "        return None\n"
            "t = Trajectory('t', [TrajectoryVertex(MapPose(0, 0), Gate()), "
            "TrajectoryVertex(MapPose(1, 0))])\n"
            "assert t.is_gated and t.vertices[0].time is None\n"
            "assert t.vertices[0].gate is not None\n"
            "assert 'typesafe_carla.carla' not in sys.modules\n"
            "assert 'autoware_carla_scenario.conditions' not in sys.modules\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_its_time_is_its_time_condition(self) -> None:
        vertex = TrajectoryVertex(MapPose(0.0, 0.0), _at(1.5))
        assert vertex.time == 1.5 and vertex.gate is None
        assert vertex == TrajectoryVertex(MapPose(0.0, 0.0), _at(1.5))
        assert hash(vertex) == hash(TrajectoryVertex(MapPose(0.0, 0.0), _at(1.5)))
        assert TrajectoryVertex(MapPose(0.0, 0.0)).time is None

    def test_it_needs_two_vertices(self) -> None:
        with pytest.raises(ValueError, match="at least two"):
            Trajectory("t", [TrajectoryVertex(MapPose(0.0, 0.0), _at(0.0))])

    def test_timing_is_all_or_nothing(self) -> None:
        with pytest.raises(ValueError, match="every vertex"):
            Trajectory(
                "t",
                [
                    TrajectoryVertex(MapPose(0.0, 0.0), _at(0.0)),
                    TrajectoryVertex(MapPose(1.0, 0.0)),
                ],
            )

    def test_times_may_not_go_back(self) -> None:
        with pytest.raises(ValueError, match="decrease"):
            Trajectory(
                "t",
                [
                    TrajectoryVertex(MapPose(0.0, 0.0), _at(1.0)),
                    TrajectoryVertex(MapPose(1.0, 0.0), _at(0.5)),
                ],
            )

    def test_a_closed_trajectory_carries_no_times(self) -> None:
        with pytest.raises(ValueError, match="closed"):
            Trajectory(
                "t",
                [
                    TrajectoryVertex(MapPose(0.0, 0.0), _at(0.0)),
                    TrajectoryVertex(MapPose(1.0, 0.0), _at(1.0)),
                ],
                closed=True,
            )

    def test_is_timed(self) -> None:
        timed = Trajectory(
            "t",
            [
                TrajectoryVertex(MapPose(0.0, 0.0), _at(0.0)),
                TrajectoryVertex(MapPose(1.0, 0.0), _at(1.0)),
            ],
        )
        untimed = Trajectory(
            "t",
            [TrajectoryVertex(MapPose(0.0, 0.0)), TrajectoryVertex(MapPose(1.0, 0.0))],
        )
        assert timed.is_timed and not untimed.is_timed


class TestTiming:
    def test_relative_counts_from_the_action(self) -> None:
        timing = TrajectoryTiming(ReferenceContext.RELATIVE)
        assert timing.trajectory_time(12.0, action_start=10.0) == pytest.approx(2.0)

    def test_absolute_counts_from_the_scenario(self) -> None:
        timing = TrajectoryTiming(ReferenceContext.ABSOLUTE)
        assert timing.trajectory_time(12.0, action_start=10.0) == pytest.approx(12.0)

    def test_scale_and_offset_follow_openscenario(self) -> None:
        """A vertex at ``τ`` is reached at ``τ * scale + offset``."""
        timing = TrajectoryTiming(ReferenceContext.ABSOLUTE, scale=2.0, offset=1.0)
        assert timing.trajectory_time(2.0 * 3.0 + 1.0, 0.0) == pytest.approx(3.0)

    def test_scale_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="scale"):
            TrajectoryTiming(scale=0.0)

    @pytest.mark.parametrize("scale", [math.nan, math.inf, -math.inf])
    def test_scale_must_be_finite(self, scale: float) -> None:
        # #1328: an infinite scale froze a timed trajectory at its first vertex.
        with pytest.raises(ValueError, match="scale must be finite"):
            TrajectoryTiming(scale=scale)

    @pytest.mark.parametrize("offset", [math.nan, math.inf, -math.inf])
    def test_offset_must_be_finite(self, offset: float) -> None:
        # #1328: a NaN offset made every trajectory time NaN.
        with pytest.raises(ValueError, match="offset must be finite"):
            TrajectoryTiming(offset=offset)


# ---------------------------------------------------------------------------
# Where a trajectory puts the entity
# ---------------------------------------------------------------------------


class TestAtTime:
    def test_between_vertices_it_interpolates(self) -> None:
        sample = _straight().at_time(0.5)
        assert (sample.x, sample.y) == pytest.approx((5.0, 0.0))

    def test_the_velocity_is_the_segments(self) -> None:
        sample = _straight(times=(0.0, 2.0, 4.0)).at_time(1.0)
        assert (sample.vx, sample.vy) == pytest.approx((5.0, 0.0))
        assert sample.speed == pytest.approx(5.0)

    def test_before_the_start_it_waits_at_rest(self) -> None:
        sample = _straight(times=(1.0, 2.0, 3.0)).at_time(0.0)
        assert (sample.x, sample.speed) == pytest.approx((0.0, 0.0))

    def test_after_the_end_it_stays_at_rest(self) -> None:
        sample = _straight().at_time(99.0)
        assert (sample.x, sample.speed) == pytest.approx((20.0, 0.0))

    def test_a_heading_turns_the_short_way(self) -> None:
        """170 to -170 degrees is a 20 degree turn through 180, not 340 back."""
        trajectory = _straight(times=(0.0, 1.0, 2.0), yaws=[170.0, -170.0, -170.0])
        assert abs(trajectory.at_time(0.5).yaw) == pytest.approx(180.0)

    def test_an_untimed_trajectory_has_no_clock(self) -> None:
        with pytest.raises(ValueError, match="timed"):
            _straight(times=None).at_time(0.0)


class TestHeadings:
    def test_a_missing_heading_follows_the_path(self) -> None:
        """CARLA's yaw is clockwise from +x, and +y is South: +y is 90 degrees."""
        trajectory = ResolvedTrajectory(
            xs=[0.0, 0.0], ys=[0.0, 10.0], zs=[0.0, 0.0], yaws=[None, None]
        )
        assert trajectory.at_distance(5.0).yaw == pytest.approx(90.0)

    def test_a_stop_keeps_the_heading_it_stopped_with(self) -> None:
        trajectory = ResolvedTrajectory(
            xs=[0.0, 0.0, 10.0, 10.0],
            ys=[10.0, 0.0, 0.0, 0.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            times=[0.0, 1.0, 2.0, 3.0],
        )
        assert trajectory.at_time(2.5).yaw == pytest.approx(0.0)

    def test_a_derived_heading_is_the_segment_s_own_on_an_l(self) -> None:
        """Half way along the first leg of an L the entity faces along that
        leg, not half way round the corner it has yet to reach (#2022)."""
        corner = ResolvedTrajectory(
            xs=[0.0, 100.0, 100.0], ys=[0.0, 0.0, 100.0], zs=[0.0] * 3, yaws=[None] * 3
        )
        first = corner.at_distance(50.0, speed=1.0)
        assert (first.yaw, first.vx, first.vy) == pytest.approx((0.0, 1.0, 0.0))
        assert first.yaw_rate == 0.0
        # Up to the corner's window, still along the first leg.
        assert corner.at_distance(98.9).yaw == pytest.approx(0.0)
        second = corner.at_distance(150.0, speed=1.0)
        assert (second.yaw, second.vx, second.vy) == pytest.approx((90.0, 0.0, 1.0))
        assert corner.at_distance(101.1).yaw == pytest.approx(90.0)

    def test_a_derived_corner_turns_only_within_its_window(self) -> None:
        """The turn at a vertex without a yaw takes a metre either side of it,
        the vertex itself facing half way round."""
        corner = ResolvedTrajectory(
            xs=[0.0, 100.0, 100.0],
            ys=[0.0, 0.0, 100.0],
            zs=[0.0] * 3,
            yaws=[None] * 3,
            times=[0.0, 10.0, 20.0],
        )
        assert corner.at_vertex(1).yaw == pytest.approx(45.0)
        assert corner.at_distance(99.5).yaw == pytest.approx(22.5)
        assert corner.at_distance(100.5).yaw == pytest.approx(67.5)
        # 90 degrees over 2 m at 10 m/s.
        assert corner.at_time(9.95).yaw_rate == pytest.approx(450.0)
        assert corner.at_time(10.05).yaw_rate == pytest.approx(450.0)
        assert corner.at_time(9.85).yaw_rate == 0.0
        assert corner.at_time(10.15).yaw_rate == 0.0
        # The vertex reads as both segments' ends do.
        assert corner.at_time(10.0 - 1e-9).yaw == pytest.approx(45.0)
        assert corner.vertices()[1].yaw == pytest.approx(45.0)

    def test_a_dense_curve_turns_smoothly_at_its_own_rate(self) -> None:
        """A recording of a quarter circle (r = 10 m, 41 points 0.1 s apart)
        turns 90 degrees in 4 s: 22.5 degrees a second all the way, its yaw
        within half a segment's turn of the tangent."""
        count = 41
        angles = [index * (math.pi / 2.0) / (count - 1) for index in range(count)]
        curve = ResolvedTrajectory(
            xs=[10.0 * math.sin(angle) for angle in angles],
            ys=[10.0 - 10.0 * math.cos(angle) for angle in angles],
            zs=[0.0] * count,
            yaws=[None] * count,
            times=[0.1 * index for index in range(count)],
        )
        step = 90.0 / (count - 1)
        # The first and last half segments face along their segment.
        for tenth in range(1, 390):
            time = 0.05 + tenth * 0.01 + 0.003
            sample = curve.at_time(time)
            assert sample.yaw_rate == pytest.approx(22.5)
            tangent = time / 4.0 * 90.0
            assert abs(sample.yaw - tangent) <= step / 2.0 + 1e-9

    @pytest.mark.parametrize(
        ("time", "position", "yaw", "velocity"),
        [
            (2.5, (25.0, 0.0), 0.0, (10.0, 0.0)),
            (4.5, (45.0, 0.0), 0.0, (10.0, 0.0)),
            (7.5, (50.0, 25.0), 90.0, (0.0, 10.0)),
            (12.5, (25.0, 50.0), 180.0, (-10.0, 0.0)),
        ],
    )
    def test_a_timed_square_faces_along_each_leg(
        self,
        time: float,
        position: tuple[float, float],
        yaw: float,
        velocity: tuple[float, float],
    ) -> None:
        """Every leg of a sparse timed square, not only the last, is driven
        facing along it, without turning (#2022)."""
        square = ResolvedTrajectory(
            xs=[0.0, 50.0, 50.0, 0.0],
            ys=[0.0, 0.0, 50.0, 50.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            times=[0.0, 5.0, 10.0, 15.0],
        )
        sample = square.at_time(time)
        assert (sample.x, sample.y) == pytest.approx(position)
        assert math.cos(math.radians(sample.yaw - yaw)) == pytest.approx(1.0)
        assert (sample.vx, sample.vy) == pytest.approx(velocity)
        assert sample.yaw_rate == 0.0

    def test_a_closed_square_faces_along_each_leg_and_the_closing_one(self) -> None:
        square = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 0.0],
            ys=[0.0, 0.0, 10.0, 10.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            closed=True,
        )
        for distance, yaw in ((5.0, 0.0), (15.0, 90.0), (25.0, 180.0), (35.0, -90.0)):
            sample = square.at_distance(distance)
            assert math.cos(math.radians(sample.yaw - yaw)) == pytest.approx(1.0)
            assert sample.yaw_rate == 0.0
        # A lap later it wraps onto the first leg again.
        assert square.at_distance(45.0).yaw == pytest.approx(0.0)

    def test_an_unevenly_sampled_curve_turns_steadily(self) -> None:
        """A quarter circle (r = 10 m) recorded every 0.02 s with its points
        alternately 0.1 m and 0.3 m apart: each corner turns half before its
        vertex and half after, so the rate holds steady between the first and
        last half segments, never 0 mid-curve -- the samples exactly half way
        along a segment, where two windows meet, included."""
        along = [0.0]
        while along[-1] < 15.7:
            along.append(along[-1] + (0.1 if len(along) % 2 == 1 else 0.3))
        count = len(along)
        curve = ResolvedTrajectory(
            xs=[10.0 * math.sin(s / 10.0) for s in along],
            ys=[10.0 - 10.0 * math.cos(s / 10.0) for s in along],
            zs=[0.0] * count,
            yaws=[None] * count,
            times=[0.02 * index for index in range(count)],
        )
        # Each vertex turns by the chord angle, (0.1 + 0.3) / 2 / 10 rad, in
        # one sample's time: about 57.3 degrees a second.
        rate = math.degrees(0.02) / 0.02
        end = 0.02 * (count - 1)
        for step in range(20, int(end / 0.0005) - 20):
            time = step * 0.0005
            sample = curve.at_time(time)
            assert sample.yaw_rate == pytest.approx(rate, rel=0.01)
            tangent = math.degrees(curve.distance_at_time(time) / 10.0)
            assert abs(sample.yaw - tangent) < 0.5

    def test_a_u_turn_turns_one_way_without_a_jump(self) -> None:
        """East, a metre South, then West: both corners turn clockwise (towards
        +y), and the yaw never jumps on the way round."""
        u_turn = ResolvedTrajectory(
            xs=[0.0, 20.0, 20.0, 0.0],
            ys=[0.0, 0.0, 1.0, 1.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            times=[0.0, 2.0, 2.1, 4.1],
        )
        assert u_turn.at_distance(10.0).yaw == pytest.approx(0.0)
        assert u_turn.at_distance(20.5).yaw == pytest.approx(90.0)
        assert abs(u_turn.at_distance(31.0).yaw) == pytest.approx(180.0)
        previous = u_turn.at_distance(0.0).yaw
        for step in range(1, 4101):
            sample = u_turn.at_time(step * 0.001)
            assert sample.yaw_rate >= 0.0
            assert abs(math.remainder(sample.yaw - previous, 360.0)) < 5.0
            previous = sample.yaw

    def test_a_closed_loop_turns_across_its_seam(self) -> None:
        square = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 0.0],
            ys=[0.0, 0.0, 10.0, 10.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            closed=True,
            times=[0.0, 1.0, 2.0, 3.0],
        )
        # The closing leg runs North (-90); the first one East (0).
        assert square.at_distance(39.5).yaw == pytest.approx(-67.5)
        assert square.at_distance(40.0).yaw == pytest.approx(-45.0)
        assert square.at_distance(0.0).yaw == pytest.approx(-45.0)
        assert square.at_distance(0.5).yaw == pytest.approx(-22.5)
        assert square.at_distance(40.5).yaw == pytest.approx(-22.5)
        assert square.at_vertex(0).yaw == pytest.approx(-45.0)
        # Its clock never drives the closing leg (#2030): it starts facing
        # along the first leg and ends at the last vertex written facing
        # along the leg arriving there, as an open path's do.
        assert square.start().yaw == pytest.approx(0.0)
        assert square.at_time(0.05).yaw == pytest.approx(0.0)
        assert square.at_time(0.05).yaw_rate == 0.0
        assert abs(square.end().yaw) == pytest.approx(180.0)
        assert abs(square.at_time(2.95).yaw) == pytest.approx(180.0)
        # Untimed, the path starts and ends half way round the seam.
        untimed = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 0.0],
            ys=[0.0, 0.0, 10.0, 10.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            closed=True,
        )
        assert untimed.start().yaw == pytest.approx(-45.0)
        assert untimed.end().yaw == pytest.approx(-45.0)

    def test_given_headings_still_interpolate(self) -> None:
        trajectory = ResolvedTrajectory(
            xs=[0.0, 10.0],
            ys=[0.0, 0.0],
            zs=[0.0, 0.0],
            yaws=[0.0, 90.0],
            times=[0.0, 2.0],
        )
        sample = trajectory.at_time(1.0)
        assert sample.yaw == pytest.approx(45.0)
        assert sample.yaw_rate == pytest.approx(45.0)
        assert trajectory.at_distance(2.5).yaw == pytest.approx(22.5)

    def test_one_given_end_turns_to_or_from_the_segment_s_heading(self) -> None:
        """A given heading at one end and none at the other: the yaw turns
        between the given heading and the segment's own direction, outside
        the window of the corner at the other end."""
        given_first = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0],
            ys=[0.0, 0.0, 10.0],
            zs=[0.0] * 3,
            yaws=[-60.0, None, None],
            times=[0.0, 2.0, 4.0],
        )
        # -60 to 0 over the first 9 m (the last metre is the corner's).
        sample = given_first.at_time(0.9)
        assert sample.yaw == pytest.approx(-30.0)
        assert sample.yaw_rate == pytest.approx(60.0 / 1.8)
        assert given_first.at_time(1.8).yaw == pytest.approx(0.0)
        # Then the corner: half of its 90 degrees by the vertex.
        assert given_first.at_vertex(1).yaw == pytest.approx(45.0)
        assert given_first.at_time(1.9).yaw == pytest.approx(22.5)
        given_last = ResolvedTrajectory(
            xs=[0.0, 10.0],
            ys=[0.0, 0.0],
            zs=[0.0] * 2,
            yaws=[None, 40.0],
            times=[0.0, 2.0],
        )
        sample = given_last.at_time(0.5)
        assert sample.yaw == pytest.approx(10.0)
        assert sample.yaw_rate == pytest.approx(20.0)
        assert given_last.at_distance(5.0).yaw == pytest.approx(20.0)

    def test_a_stop_turns_on_the_spot_to_the_next_leg(self) -> None:
        """A segment that does not move has no direction of its own: the yaw
        turns from the heading the entity stopped with to the next leg's."""
        trajectory = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 10.0],
            ys=[0.0, 0.0, 0.0, 10.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            times=[0.0, 1.0, 3.0, 4.0],
        )
        stopped = trajectory.at_time(2.0)
        assert (stopped.x, stopped.y) == pytest.approx((10.0, 0.0))
        assert stopped.yaw == pytest.approx(45.0)
        assert stopped.yaw_rate == pytest.approx(45.0)
        assert trajectory.at_time(0.5).yaw == pytest.approx(0.0)
        assert trajectory.at_time(3.5).yaw == pytest.approx(90.0)

    def test_a_curve_with_every_sample_written_twice_turns_at_its_own_rate(
        self,
    ) -> None:
        """A quarter circle (r = 10 m) recorded at 10 Hz and written onto a
        20 Hz tick, every sample twice: the corners look past the segments
        that do not move, so the yaw neither jumps along the path nor turns in
        bursts on the clock, at the curve's 22.5 degrees a second (#2027)."""
        count = 41
        xs: list[float] = []
        ys: list[float] = []
        for index in range(count):
            angle = index * (math.pi / 2.0) / (count - 1)
            for _ in range(2):
                xs.append(10.0 * math.sin(angle))
                ys.append(10.0 - 10.0 * math.cos(angle))
        times = [0.05 * index for index in range(len(xs))]
        curve = ResolvedTrajectory(
            xs=xs, ys=ys, zs=[0.0] * len(xs), yaws=[None] * len(xs), times=times
        )
        step = 90.0 / (count - 1)
        previous = curve.at_distance(0.0).yaw
        for millimetre in range(1, int(curve.length * 1000.0)):
            yaw = curve.at_distance(millimetre / 1000.0).yaw
            assert abs(yaw - previous) < 0.01
            previous = yaw
        # Between the first and last half segments, which face along theirs.
        previous = curve.at_time(0.1).yaw
        for tick in range(1, int((times[-1] - 0.2) / 0.0005)):
            time = 0.1 + tick * 0.0005
            sample = curve.at_time(time)
            assert sample.yaw_rate == pytest.approx(22.5, rel=0.01)
            assert abs(sample.yaw - previous) < 0.05
            previous = sample.yaw
            # Each chord's heading half way along it, 0.025 s before the
            # sample it ends at was first written.
            assert sample.yaw == pytest.approx((time - 0.025) * 22.5)
        # Both copies of a sample face half way round its corner.
        assert curve.at_vertex(40).yaw == pytest.approx(curve.at_vertex(41).yaw)
        assert curve.at_vertex(40).yaw == pytest.approx(20 * step)

    def test_an_untimed_duplicate_vertex_is_looked_past(self) -> None:
        """An L whose corner is written twice turns across the same window as
        one written once, both copies facing half way round."""
        once = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0], ys=[0.0, 0.0, 10.0], zs=[0.0] * 3, yaws=[None] * 3
        )
        twice = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 10.0],
            ys=[0.0, 0.0, 0.0, 10.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
        )
        for distance in (5.0, 9.0, 9.5, 10.0, 10.5, 11.0, 15.0):
            assert twice.at_distance(distance).yaw == pytest.approx(
                once.at_distance(distance).yaw
            )
        assert twice.at_vertex(1).yaw == pytest.approx(45.0)
        assert twice.at_vertex(2).yaw == pytest.approx(45.0)

    def test_a_closed_path_repeating_its_first_vertex_turns_across_its_seam(
        self,
    ) -> None:
        """Written with its first vertex again at the end, a closed square
        turns at the seam as one written without it, rather than jumping from
        the closing leg's North to the first leg's East (#2027)."""
        square = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 0.0, 0.0],
            ys=[0.0, 0.0, 10.0, 10.0, 0.0],
            zs=[0.0] * 5,
            yaws=[None] * 5,
            closed=True,
        )
        assert square.at_distance(39.5).yaw == pytest.approx(-67.5)
        assert square.at_distance(40.0).yaw == pytest.approx(-45.0)
        assert square.at_distance(0.5).yaw == pytest.approx(-22.5)
        assert square.at_vertex(4).yaw == pytest.approx(-45.0)
        assert square.at_vertex(0).yaw == pytest.approx(-45.0)
        previous = square.at_distance(-2.0).yaw
        for millimetre in range(-1999, 42001):
            yaw = square.at_distance(millimetre / 1000.0).yaw
            assert abs(math.remainder(yaw - previous, 360.0)) < 0.1
            previous = yaw

    def test_a_short_pause_at_a_corner_turns_through_it(self) -> None:
        """A pause shorter than a stop between two legs is part of the
        corner: the clock turns through the window and the pause at one steady
        rate, and along the path the turn is continuous."""
        corner = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 10.0],
            ys=[0.0, 0.0, 0.0, 10.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            times=[0.0, 1.0, 1.2, 2.2],
        )
        # 1 m either side at 10 m/s, and the 0.2 s pause: 90 degrees in 0.4 s.
        for time in (0.95, 1.1, 1.25):
            assert corner.at_time(time).yaw_rate == pytest.approx(225.0)
        assert corner.at_time(0.85).yaw_rate == 0.0
        assert corner.at_time(1.35).yaw_rate == 0.0
        assert corner.at_time(1.0).yaw == pytest.approx(22.5)
        assert corner.at_time(1.1).yaw == pytest.approx(45.0)
        assert corner.at_time(1.2).yaw == pytest.approx(67.5)
        previous = corner.at_time(0.0).yaw
        for tick in range(1, 2201):
            yaw = corner.at_time(tick * 0.001).yaw
            assert abs(yaw - previous) < 0.5
            previous = yaw
        assert corner.at_distance(9.5).yaw == pytest.approx(22.5)
        assert corner.at_distance(10.0).yaw == pytest.approx(45.0)
        assert corner.at_distance(10.5).yaw == pytest.approx(67.5)

    def test_a_stop_at_a_corner_is_not_one(self) -> None:
        """Half a second or more on one point is a stop: the legs either side
        do not turn, the stopped vertex keeps its arriving heading and the
        whole turn is on the spot."""
        stop = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 10.0],
            ys=[0.0, 0.0, 0.0, 10.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            times=[0.0, 1.0, 1.5, 2.5],
        )
        assert stop.at_time(0.99).yaw == pytest.approx(0.0)
        assert stop.at_vertex(1).yaw == pytest.approx(0.0)
        assert stop.at_time(1.25).yaw == pytest.approx(45.0)
        assert stop.at_time(1.25).yaw_rate == pytest.approx(180.0)
        assert stop.at_time(1.51).yaw == pytest.approx(90.0)

    def test_a_stop_written_as_two_pauses_off_a_round_time_is_one(self) -> None:
        """Two 0.25 s pauses written from a time base of 0.502 s add up a hair
        short of 0.5 s in floating point: still a stop, not a corner."""
        base = 0.502
        arrived = base + 1.0
        times = [base, arrived, arrived + 0.25, arrived + 0.25 + 0.25]
        assert times[3] - times[1] < 0.5
        stop = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 10.0, 10.0],
            ys=[0.0, 0.0, 0.0, 0.0, 10.0],
            zs=[0.0] * 5,
            yaws=[None] * 5,
            times=[*times, times[3] + 1.0],
        )
        assert stop.at_time(arrived - 0.01).yaw == pytest.approx(0.0)
        assert stop.at_vertex(1).yaw == pytest.approx(0.0)
        assert stop.at_vertex(2).yaw == pytest.approx(0.0)
        assert stop.at_time(times[3] + 0.01).yaw == pytest.approx(90.0)
        # The turn is spread over the whole stop, not its last pause (#2438):
        # 90 degrees in its 0.5 s, half way round between the two pauses.
        duration = times[3] - times[1]
        assert stop.at_time(times[2]).yaw == pytest.approx(
            90.0 * (times[2] - times[1]) / duration
        )
        for time in (arrived + 0.1, times[2], times[2] + 0.1):
            assert stop.at_time(time).yaw_rate == pytest.approx(90.0 / duration)
            assert stop.at_time(time).yaw == pytest.approx(
                90.0 * (time - arrived) / duration
            )

    def test_a_stop_written_as_repeated_samples_turns_over_the_stop(self) -> None:
        """A 10 Hz track standing at (10, 0) from 1 s to 3 s, then leaving
        North: the turn is spread over the 2 s on the spot, 45 degrees a
        second, rather than all 90 degrees in its last 0.1 s (#2438)."""
        xs = [0.0, *([10.0] * 21), 10.0]
        ys = [0.0, *([0.0] * 21), 10.0]
        times = [0.0, *(1.0 + 0.1 * index for index in range(21)), 4.0]
        stop = ResolvedTrajectory(
            xs=xs, ys=ys, zs=[0.0] * len(xs), yaws=[None] * len(xs), times=times
        )
        middle = stop.at_time(2.0)
        assert (middle.x, middle.y) == pytest.approx((10.0, 0.0))
        assert middle.yaw == pytest.approx(45.0)
        assert middle.yaw_rate == pytest.approx(45.0)
        for tick in range(1, 200):
            time = 1.0 + tick * 0.01
            sample = stop.at_time(time)
            assert sample.yaw == pytest.approx(45.0 * (time - 1.0))
            assert sample.yaw_rate == pytest.approx(45.0)
        assert stop.at_time(0.99).yaw == pytest.approx(0.0)
        assert stop.at_time(3.01).yaw == pytest.approx(90.0)
        # The stop's vertices keep their resolved headings.
        assert stop.at_vertex(1).yaw == pytest.approx(0.0)
        assert stop.at_vertex(11).yaw == pytest.approx(0.0)
        assert stop.at_vertex(21).yaw == pytest.approx(90.0)

    def test_a_stop_turns_alike_written_as_samples_or_as_one_pause(self) -> None:
        """The same stop written as one pause and as twenty samples turns the
        same on the clock, at every time."""
        once = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 0.0],
            ys=[0.0, 0.0, 0.0, -10.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            times=[0.0, 1.0, 3.0, 4.0],
        )
        xs = [0.0, *([10.0] * 21), 0.0]
        ys = [0.0, *([0.0] * 21), -10.0]
        times = [0.0, *(1.0 + 0.1 * index for index in range(21)), 4.0]
        samples = ResolvedTrajectory(
            xs=xs, ys=ys, zs=[0.0] * len(xs), yaws=[None] * len(xs), times=times
        )
        for tick in range(0, 401):
            time = tick * 0.01
            expected = once.at_time(time)
            got = samples.at_time(time)
            assert (got.x, got.y) == pytest.approx((expected.x, expected.y))
            assert math.remainder(got.yaw - expected.yaw, 360.0) == pytest.approx(
                0.0, abs=1e-9
            )
            assert got.yaw_rate == pytest.approx(expected.yaw_rate)

    def test_a_reversal_at_a_stop_turns_alike_written_either_way(self) -> None:
        """A 180 degree turn back at a stop turns the same way, at the same
        rate, written as one pause or as several samples."""
        once = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 0.0],
            ys=[0.0] * 4,
            zs=[0.0] * 4,
            yaws=[None] * 4,
            times=[0.0, 1.0, 3.0, 4.0],
        )
        samples = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 10.0, 10.0, 0.0],
            ys=[0.0] * 6,
            zs=[0.0] * 6,
            yaws=[None] * 6,
            times=[0.0, 1.0, 1.5, 2.0, 3.0, 4.0],
        )
        for tick in range(0, 401):
            time = tick * 0.01
            expected = once.at_time(time)
            got = samples.at_time(time)
            assert math.remainder(got.yaw - expected.yaw, 360.0) == pytest.approx(
                0.0, abs=1e-9
            )
            assert got.yaw_rate == pytest.approx(expected.yaw_rate)
        assert samples.at_time(2.0).yaw_rate == pytest.approx(-90.0)

    def test_a_stop_on_a_closed_path_turns_over_the_stop(self) -> None:
        """A stop written as samples inside a closed path (not at its seam)
        turns over its whole time too."""
        stop = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 10.0, 10.0, 0.0],
            ys=[0.0, 0.0, 0.0, 0.0, 10.0, 10.0],
            zs=[0.0] * 6,
            yaws=[None] * 6,
            times=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            closed=True,
        )
        assert stop.at_time(1.5).yaw == pytest.approx(22.5)
        assert stop.at_time(2.5).yaw == pytest.approx(67.5)
        assert stop.at_time(2.5).yaw_rate == pytest.approx(45.0)

    def test_a_stop_with_a_given_yaw_keeps_it(self) -> None:
        """A stop whose samples have yaws of their own is not spread: the
        given yaws are what the clock faces."""
        yaws: list[Optional[float]] = [None, 0.0, 0.0, 0.0, 0.0, 90.0, None]
        stop = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            ys=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
            zs=[0.0] * 7,
            yaws=yaws,
            times=[0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
        )
        assert stop.at_time(2.25).yaw == pytest.approx(0.0)
        assert stop.at_time(2.75).yaw == pytest.approx(45.0)
        assert stop.at_time(2.75).yaw_rate == pytest.approx(180.0)


class TestAlongThePath:
    def test_a_segment_under_a_millimetre_is_projected_along(self) -> None:
        """#2608: its squared length was compared with a linear epsilon, so
        a 0.9 mm segment was taken as a point and every projection was 0."""
        short = ResolvedTrajectory(
            xs=[0.0, 0.0009], ys=[0.0, 0.0], zs=[0.0, 0.0], yaws=[None, None]
        )
        assert short.project(0.0009, 0.0) == pytest.approx(0.0009)

    def test_at_distance(self) -> None:
        sample = _straight().at_distance(15.0, speed=3.0)
        assert (sample.x, sample.vx, sample.vy) == pytest.approx((15.0, 3.0, 0.0))

    def test_an_open_path_clamps(self) -> None:
        assert _straight().at_distance(100.0).x == pytest.approx(20.0)

    def test_a_closed_path_wraps(self) -> None:
        square = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 0.0],
            ys=[0.0, 0.0, 10.0, 10.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            closed=True,
        )
        assert square.length == pytest.approx(40.0)
        sample = square.at_distance(45.0)
        assert (sample.x, sample.y) == pytest.approx((5.0, 0.0))

    def test_a_closed_timed_path_ends_its_clock_at_the_last_written_vertex(
        self,
    ) -> None:
        """The closing segment has no time: at the last time the entity is at
        the last vertex written, and stays there; the clock does not lap,
        while the distance still wraps (#2030)."""
        square = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 0.0],
            ys=[0.0, 0.0, 10.0, 10.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
            times=[0.0, 1.0, 2.0, 3.0],
            closed=True,
        )
        last = square.at_time(3.0)
        assert (last.x, last.y, last.speed) == pytest.approx((0.0, 10.0, 0.0))
        # Along the last leg it drove, not round onto the closing one.
        assert abs(last.yaw) == pytest.approx(180.0)
        assert square.start().yaw == pytest.approx(0.0)
        assert square.at_time(4.0) == last
        assert square.end() == last
        assert square.end_time == 3.0
        vertices = square.vertices()
        assert len(vertices) == 5
        assert (vertices[1].x, vertices[1].vx, vertices[1].vy) == pytest.approx(
            (10.0, 0.0, 10.0)
        )
        assert vertices[3] == last
        assert (vertices[4].x, vertices[4].y) == pytest.approx((0.0, 0.0))
        assert square.distance_at_time(3.0) == pytest.approx(30.0)
        assert square.distance_at_time(99.0) == pytest.approx(30.0)
        assert square.time_at_distance(25.0) == pytest.approx(2.5)
        assert square.time_at_distance(35.0) == pytest.approx(3.0)
        assert square.time_at_distance(45.0) == pytest.approx(3.0)
        assert square.at_distance(45.0).x == pytest.approx(5.0)
        previous = square.at_time(-1.0).yaw
        for tick in range(1, 4001):
            sample = square.at_time(-1.0 + tick * 0.00125)
            assert abs(math.remainder(sample.yaw - previous, 360.0)) < 1.0
            previous = sample.yaw

    def test_a_closed_timed_path_repeating_its_first_vertex(self) -> None:
        """Written back to its first vertex, the last written vertex is that
        one: the clock ends there facing along the leg it arrived on, and
        starts there facing along the first, never turning across the seam
        it does not drive -- which, along the path, is a corner."""
        square = ResolvedTrajectory(
            xs=[0.0, 10.0, 10.0, 0.0, 0.0],
            ys=[0.0, 0.0, 10.0, 10.0, 0.0],
            zs=[0.0] * 5,
            yaws=[None] * 5,
            times=[0.0, 1.0, 2.0, 3.0, 4.0],
            closed=True,
        )
        end = square.at_time(4.0)
        assert (end.x, end.y, end.yaw) == pytest.approx((0.0, 0.0, -90.0))
        assert square.at_time(0.0).yaw == pytest.approx(0.0)
        assert square.at_time(0.05).yaw == pytest.approx(0.0)
        assert square.at_time(3.95).yaw == pytest.approx(-90.0)
        assert square.at_distance(39.5).yaw == pytest.approx(-67.5)
        assert square.at_distance(40.0).yaw == pytest.approx(-45.0)
        assert len(square.vertices()) == 6
        assert square.distance_at_time(4.0) == pytest.approx(40.0)

    def test_time_and_distance_convert_both_ways(self) -> None:
        trajectory = _straight(times=(0.0, 1.0, 3.0))
        assert trajectory.distance_at_time(2.0) == pytest.approx(15.0)
        assert trajectory.time_at_distance(15.0) == pytest.approx(2.0)

    def test_project_finds_the_nearest_point(self) -> None:
        assert _straight().project(12.0, 3.0) == pytest.approx(12.0)

    def test_project_near_picks_the_pass_the_entity_is_on(self) -> None:
        """A U-turn passes (5, 0) twice; the window tells the passes apart."""
        u_turn = ResolvedTrajectory(
            xs=[0.0, 50.0, 50.0, 0.0],
            ys=[0.0, 0.0, 1.0, 1.0],
            zs=[0.0] * 4,
            yaws=[None] * 4,
        )
        assert u_turn.project(5.0, 0.5, near=96.0, window=10.0) == pytest.approx(96.0)
        assert u_turn.project(5.0, 0.4, near=5.0, window=10.0) == pytest.approx(5.0)

    def test_project_near_past_an_open_path_s_ends_looks_from_that_end(self) -> None:
        """A FOLLOW's initial offset can lie past either end (#2526)."""
        path = ResolvedTrajectory(
            xs=[0.0, 10.0, 20.0], ys=[0.0] * 3, zs=[0.0] * 3, yaws=[None] * 3
        )
        assert path.project(19.0, 0.0, near=60.0) == pytest.approx(19.0)
        assert path.project(1.0, 0.0, near=-40.0) == pytest.approx(1.0)
        assert path.project(12.0, 0.0, near=-40.0) == pytest.approx(12.0)

    def test_project_near_answers_as_a_scan_of_every_segment_would(self) -> None:
        """The window is found by bisection rather than by testing each
        segment; the answer is the one a test of each segment gives, at the
        window's edges, with repeated vertices, and with *near* off the path."""
        import random

        rng = random.Random(7)
        xs, ys = [0.0], [0.0]
        for _ in range(200):
            if rng.random() < 0.1:  # a repeated vertex: a zero-length segment
                xs.append(xs[-1])
                ys.append(ys[-1])
            else:
                xs.append(xs[-1] + rng.uniform(-5.0, 5.0))
                ys.append(ys[-1] + rng.uniform(-5.0, 5.0))
        path = ResolvedTrajectory(xs=xs, ys=ys, zs=[0.0] * len(xs), yaws=[None] * 201)

        def scanned(x: float, y: float, near: float, window: float) -> float:
            arc = path._arc
            # Past an open path's ends, *near* looks from that end.
            near = min(max(near, 0.0), path.length)
            best, along = math.inf, 0.0
            for i in range(len(arc) - 1):
                if arc[i + 1] < near - window or arc[i] > near + window:
                    continue
                x0, y0 = path.xs[i], path.ys[i]
                dx, dy = path.xs[i + 1] - x0, path.ys[i + 1] - y0
                squared = dx * dx + dy * dy
                f = (
                    0.0
                    if squared < 1e-6
                    else min(max(((x - x0) * dx + (y - y0) * dy) / squared, 0.0), 1.0)
                )
                gap = math.hypot(x0 + f * dx - x, y0 + f * dy - y)
                if gap < best:
                    best, along = gap, arc[i] + f * math.sqrt(squared)
            return along

        edges = [path._arc[i] for i in range(0, len(path._arc), 17)]
        nears = [*edges, -50.0, path.length + 50.0, *(e + 30.0 for e in edges)]
        for near in nears:
            for window in (0.0, 3.0, 30.0):
                x, y = rng.uniform(-60.0, 60.0), rng.uniform(-60.0, 60.0)
                assert path.project(x, y, near=near, window=window) == scanned(
                    x, y, near, window
                ), (near, window)

    def test_project_near_wraps_on_a_closed_path(self) -> None:
        """Past the first vertex of a closed loop longer than the window, the
        entity is found on its next lap, not at the end of the closing
        segment; and before the first vertex, on the closing segment (#1168)."""
        square = _big_square()
        assert square.length == pytest.approx(400.0)
        near = 398.0
        for x in (1.0, 3.0, 5.0, 10.0, 20.0, 40.0):
            near = square.project(x, 0.2, near=near)
            assert near == pytest.approx(x)
        # Backwards over the seam: the closing segment, a lap before.
        assert square.project(0.2, 5.0, near=2.0) == pytest.approx(395.0)
        # A near laps on (the distance an untimed run counts up) is the same
        # place on the loop.
        assert square.project(1.0, 0.2, near=798.0) == pytest.approx(1.0)
        assert square.project(0.2, 5.0, near=-2.0) == pytest.approx(395.0)

    def test_project_near_on_a_closed_path_answers_as_a_wrapped_scan(self) -> None:
        """The wrapped window is the one a test of each segment against the
        window taken modulo the length gives.  The first vertex is both ``0``
        and ``length`` along, so the answers are compared modulo the length."""
        import random

        rng = random.Random(11)
        square = _big_square()
        length = square.length

        def scanned(x: float, y: float, near: float, window: float) -> float:
            arc = square._arc
            best, along = math.inf, 0.0
            for i in range(len(arc) - 1):
                inside = any(
                    arc[i + 1] >= near - window + shift
                    and arc[i] <= near + window + shift
                    for shift in (-length, 0.0, length)
                )
                if not inside:
                    continue
                x0, y0 = square.xs[i], square.ys[i]
                dx, dy = square.xs[i + 1] - x0, square.ys[i + 1] - y0
                squared = dx * dx + dy * dy
                f = min(max(((x - x0) * dx + (y - y0) * dy) / squared, 0.0), 1.0)
                gap = math.hypot(x0 + f * dx - x, y0 + f * dy - y)
                if gap < best:
                    best, along = gap, arc[i] + f * math.sqrt(squared)
            return along

        for _ in range(300):
            centre = rng.uniform(0.0, length)
            x, y = rng.uniform(-20.0, 120.0), rng.uniform(-20.0, 120.0)
            for window in (3.0, 30.0, 150.0):
                found = square.project(x, y, near=centre, window=window)
                assert 0.0 <= found <= length
                apart = (found - scanned(x, y, centre, window)) % length
                assert min(apart, length - apart) == pytest.approx(0.0, abs=1e-9), (
                    centre,
                    window,
                    x,
                    y,
                )


def _big_square() -> ResolvedTrajectory:
    """A closed 100 m square: a 400 m loop, much longer than the window."""
    return ResolvedTrajectory(
        xs=[0.0, 100.0, 100.0, 0.0],
        ys=[0.0, 0.0, 100.0, 100.0],
        zs=[0.0] * 4,
        yaws=[None] * 4,
        closed=True,
    )


class TestWrittenVertices:
    """Points a resolution adds between the written vertices leave the
    vertex queries on the vertices as written (#2860)."""

    @staticmethod
    def _square(vertex_points: Optional[list[int]]) -> ResolvedTrajectory:
        # A 100 m square, with a point half way along its second side.
        return ResolvedTrajectory(
            xs=[0.0, 100.0, 100.0, 100.0, 0.0],
            ys=[0.0, 0.0, 50.0, 100.0, 100.0],
            zs=[0.0] * 5,
            yaws=[None] * 5,
            closed=True,
            vertex_points=vertex_points,
        )

    def test_the_vertex_queries_take_the_written_index(self) -> None:
        square = self._square([0, 1, 3, 4])
        assert [square.vertex_distance(i) for i in range(5)] == pytest.approx(
            [0.0, 100.0, 200.0, 300.0, 400.0]
        )
        assert [square.point_distance(i) for i in range(6)] == pytest.approx(
            [0.0, 100.0, 150.0, 200.0, 300.0, 400.0]
        )
        third = square.at_vertex(2)
        assert (third.x, third.y) == (100.0, 100.0)
        # The closing vertex: the first again, a lap later, facing as it.
        closing = square.at_vertex(4)
        assert (closing.x, closing.y) == (0.0, 0.0)
        assert closing.yaw == pytest.approx(square.at_vertex(0).yaw)

    def test_the_identity_is_the_default(self) -> None:
        given = self._square([0, 1, 2, 3, 4])
        assert given.vertex_points is None
        assert given == self._square(None)
        assert self._square([0, 1, 3, 4]) != self._square(None)
        assert [given.vertex_distance(i) for i in range(6)] == pytest.approx(
            [given.point_distance(i) for i in range(6)]
        )

    def test_it_survives_pickling(self) -> None:
        import pickle

        square = self._square([0, 1, 3, 4])
        again = pickle.loads(pickle.dumps(square))
        assert again == square
        assert again.vertex_distance(2) == pytest.approx(200.0)

    @pytest.mark.parametrize(
        "vertex_points", [[], [1, 4], [0, 3], [0, 2, 2, 4], [0, 3, 2, 4]]
    )
    def test_a_mapping_off_the_points_is_refused(
        self, vertex_points: list[int]
    ) -> None:
        with pytest.raises(ValueError, match="vertex_points"):
            self._square(vertex_points)


# ---------------------------------------------------------------------------
# Placing a trajectory in CARLA
# ---------------------------------------------------------------------------


class TestResolve:
    def test_a_map_pose_goes_through_the_projector_offset(self) -> None:
        """The inverse of to_map_frame: subtract the offset, flip y and yaw."""
        x, y, z, yaw = map_pose_to_carla(
            MapPose(1010.0, 2020.0, yaw=math.pi / 2, z=45.0),
            mgrs_offset=(1000.0, 2000.0),
            z_offset=40.0,
        )
        assert (x, y, z, yaw) == pytest.approx((10.0, -20.0, 5.0, -90.0))

    def test_an_unstated_height_and_heading_stay_unstated(self) -> None:
        _, _, z, yaw = map_pose_to_carla(MapPose(0.0, 0.0), (0.0, 0.0), 0.0)
        assert z is None and yaw is None

    def test_a_vertex_without_a_height_stands_on_the_ground(self) -> None:
        trajectory = Trajectory(
            "t",
            [
                TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 7.0), _at(0.0)),
                TrajectoryVertex(MapPose(10.0, 0.0), _at(1.0)),
            ],
        )

        def resolve(position):
            if isinstance(position, MapPose):
                return position.x, -position.y, None, None
            return position.x, position.y, position.z, position.yaw

        resolved = resolve_trajectory(trajectory, lambda x, y, z: 2.5, resolve=resolve)
        assert resolved.zs == pytest.approx([7.0, 2.5])
        assert resolved.times == [0.0, 1.0]


# ---------------------------------------------------------------------------
# Non-finite numbers (#1480)
# ---------------------------------------------------------------------------

_NOT_FINITE = [math.nan, math.inf, -math.inf]


class TestNotFinite:
    @pytest.mark.parametrize("bad", _NOT_FINITE)
    @pytest.mark.parametrize("field", ["x", "y", "yaw", "z"])
    def test_a_map_pose_refuses_a_number_that_is_not_finite(
        self, field: str, bad: float
    ) -> None:
        values: dict = {"x": 1.0, "y": 2.0, "yaw": 0.5, "z": 3.0}
        values[field] = bad
        with pytest.raises(ValueError, match=rf"MapPose\.{field} must be finite"):
            MapPose(**values)

    def test_a_map_pose_still_leaves_yaw_and_z_unset(self) -> None:
        pose = MapPose(1.0, 2.0)
        assert pose.yaw is None and pose.z is None

    @pytest.mark.parametrize("bad", _NOT_FINITE)
    @pytest.mark.parametrize(
        "build",
        [
            lambda yaw: RelativeLanePose(yaw=yaw),
            lambda yaw: RouteLanePose(yaw=yaw),
            lambda yaw: RouteOppositePose(yaw=yaw),
            lambda yaw: RouteCrossingPose(yaw=yaw),
            lambda yaw: RouteCrosswalkPose(yaw=yaw),
            lambda yaw: RouteRoadsidePose(yaw=yaw),
        ],
    )
    def test_a_relative_pose_refuses_a_yaw_that_is_not_finite(
        self, build, bad: float
    ) -> None:
        with pytest.raises(ValueError, match=r"\.yaw must be finite"):
            build(bad)
        assert build(None).yaw is None
        assert build(0.25).yaw == 0.25

    @pytest.mark.parametrize("bad", _NOT_FINITE)
    @pytest.mark.parametrize("column", ["xs", "ys", "zs", "yaws", "times"])
    def test_a_resolved_trajectory_refuses_a_value_that_is_not_finite(
        self, column: str, bad: float
    ) -> None:
        columns: dict = {
            "xs": [0.0, 10.0, 20.0],
            "ys": [0.0, 0.0, 0.0],
            "zs": [0.0, 0.0, 0.0],
            "yaws": [None, 0.0, None],
            "times": [0.0, 1.0, 2.0],
        }
        columns[column][1] = bad
        with pytest.raises(
            ValueError, match=rf"ResolvedTrajectory\.{column}\[1\] must be finite"
        ):
            ResolvedTrajectory(**columns)

    def test_a_carla_world_vertex_resolving_to_nan_is_refused(self) -> None:
        """No pose of the coordinate package checks itself: the backstop does."""
        trajectory = Trajectory(
            "t",
            [
                TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0), _at(0.0)),
                TrajectoryVertex(CarlaWorldPose(math.nan, 0.0, 0.0), _at(1.0)),
                TrajectoryVertex(CarlaWorldPose(20.0, 0.0, 0.0), _at(2.0)),
            ],
        )

        def resolve(position):
            return position.x, position.y, position.z, position.yaw

        with pytest.raises(ValueError, match=r"ResolvedTrajectory\.xs\[1\]"):
            resolve_trajectory(trajectory, None, resolve=resolve)


# ---------------------------------------------------------------------------
# What a pose's and a timing's fields may hold (#2261)
# ---------------------------------------------------------------------------


class TestFieldTypes:
    @pytest.mark.parametrize("domain", ["absolute", "relative", None, 1])
    def test_a_timing_domain_is_a_reference_context(self, domain: object) -> None:
        """Every consumer tests ``domain is ABSOLUTE``: "absolute" counted
        from the action instead."""
        with pytest.raises(
            ValueError, match=r"^TrajectoryTiming\.domain must be a ReferenceContext"
        ):
            TrajectoryTiming(domain=domain)  # type: ignore[arg-type]

    @pytest.mark.parametrize("key", ["scale", "offset"])
    @pytest.mark.parametrize("value", [True, False, "2", None, [2.0]])
    def test_a_timing_scale_or_offset_is_a_number(
        self, key: str, value: object
    ) -> None:
        with pytest.raises(
            ValueError, match=rf"^TrajectoryTiming\.{key} must be a number, got "
        ):
            TrajectoryTiming(**{key: value})  # type: ignore[arg-type]

    def test_a_timing_keeps_its_numbers_as_floats(self) -> None:
        import numpy as np

        timing = TrajectoryTiming(scale=np.int64(2), offset=1)  # type: ignore[arg-type]
        assert (timing.scale, timing.offset) == (2.0, 1.0)
        assert type(timing.scale) is float and type(timing.offset) is float

    @pytest.mark.parametrize("value", ["5", True, None, b"5", [1.0]])
    def test_a_map_pose_coordinate_is_a_number(self, value: object) -> None:
        """ "5" failed only as the action started; True was read as 1.0."""
        with pytest.raises(ValueError, match=r"^MapPose\.y must be a number, got "):
            MapPose(x=0.0, y=value)  # type: ignore[arg-type]

    def test_a_numpy_bool_or_array_is_no_coordinate(self) -> None:
        import numpy as np

        for value in (np.True_, np.array([1.0])):
            with pytest.raises(ValueError, match=r"must be a number"):
                RelativeLanePose(ds=value)  # type: ignore[arg-type]

    def test_a_number_is_stored_as_a_float(self) -> None:
        import numpy as np

        pose = MapPose(x=np.float32(1.5), y=2, yaw=np.float64(0.5), z=None)  # type: ignore[arg-type]
        assert (pose.x, pose.y, pose.yaw, pose.z) == (1.5, 2.0, 0.5, None)
        assert all(type(v) is float for v in (pose.x, pose.y, pose.yaw))

    @pytest.mark.parametrize(
        ("pose", "field"),
        [
            (lambda v: RouteLanePose(offset=v), "RouteLanePose.offset"),
            (lambda v: RouteOppositePose(ds=v), "RouteOppositePose.ds"),
            (lambda v: RouteCrossingPose(distance=v), "RouteCrossingPose.distance"),
            (lambda v: RouteCrosswalkPose(along=v), "RouteCrosswalkPose.along"),
            (
                lambda v: RouteRoadsidePose(kerb_distance=v),
                "RouteRoadsidePose.kerb_distance",
            ),
            (lambda v: RelativeLanePose(yaw=v), "RelativeLanePose.yaw"),
        ],
    )
    def test_every_pose_refuses_a_bool_naming_its_field(self, pose, field: str) -> None:
        with pytest.raises(ValueError, match=rf"^{field} must be a number, got True"):
            pose(True)

    def test_a_non_finite_coordinate_is_still_refused(self) -> None:
        with pytest.raises(ValueError, match=r"^MapPose\.x must be finite, got nan"):
            MapPose(x=math.nan, y=0.0)

    @pytest.mark.parametrize("entity_ref", ["", 5, ["npc1"]])
    def test_an_entity_ref_is_a_role_name(self, entity_ref: object) -> None:
        """ "" named a role no entity has: the action waited for it all run."""
        with pytest.raises(ValueError, match=r"^RelativeLanePose\.entity_ref must be"):
            RelativeLanePose(entity_ref=entity_ref)  # type: ignore[arg-type]

    def test_an_entity_ref_is_kept_as_its_role_name(self) -> None:
        from autoware_carla_scenario.entity_role import EntityRole

        assert RelativeLanePose(entity_ref=EntityRole.npc(1)).entity_ref == "npc1"
        assert RelativeLanePose(entity_ref="npc2").entity_ref == "npc2"
        assert RelativeLanePose().entity_ref is None


def test_the_package_docstring_names_every_submodule() -> None:
    """#2608: it listed only .model, .resolve and .authoring."""
    import pkgutil

    import autoware_carla_scenario.trajectory as package

    names = [info.name for info in pkgutil.iter_modules(package.__path__)]
    assert names
    missing = [name for name in names if f":mod:`.{name}`" not in package.__doc__]
    assert not missing


class TestResolvedTrajectoryLookupsRefuseNaN:
    """A NaN fell through every comparison and indexed out of the list (#2912)."""

    @staticmethod
    def _path(closed: bool = False) -> ResolvedTrajectory:
        """Timed when open; a closed path carries no times."""
        return ResolvedTrajectory(
            [0.0, 10.0, 10.0],
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0],
            [None, None, None],
            times=None if closed else [0.0, 1.0, 2.0],
            closed=closed,
        )

    @pytest.mark.parametrize(
        "lookup", ["at_time", "distance_at_time", "at_distance", "time_at_distance"]
    )
    def test_a_nan_argument_is_refused(self, lookup: str) -> None:
        with pytest.raises(ValueError, match="is NaN"):
            getattr(self._path(), lookup)(math.nan)

    def test_an_infinite_argument_still_clamps_to_an_end(self) -> None:
        path = self._path()
        assert path.at_distance(math.inf).y == pytest.approx(10.0)
        assert path.at_time(math.inf).y == pytest.approx(10.0)
        assert path.at_time(-math.inf).x == pytest.approx(0.0)
        assert path.distance_at_time(-math.inf) == 0.0
        assert path.time_at_distance(math.inf) == 2.0
        assert path.time_at_distance(-math.inf) == 0.0

    def test_an_infinite_distance_on_a_closed_path_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no end to clamp"):
            self._path(closed=True).at_distance(math.inf)


def test_a_resolved_trajectory_refuses_decreasing_times() -> None:
    """Trajectory refuses them; read as given, the entity waited and then
    jumped ahead (#2912)."""
    with pytest.raises(ValueError, match=r"times decrease at \[1\]"):
        ResolvedTrajectory(
            [0.0, 10.0], [0.0, 0.0], [0.0, 0.0], [None, None], times=[1.0, 0.0]
        )


def test_equal_times_are_still_a_pause() -> None:
    path = ResolvedTrajectory(
        [0.0, 0.0, 10.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [None, None, None],
        times=[0.0, 0.0, 1.0],
    )
    assert path.at_time(0.5).x == pytest.approx(5.0)


def test_a_trajectory_time_is_no_bool() -> None:
    """A pose field refuses a bool (#2261); so does a vertex time (#2912)."""
    from autoware_carla_scenario.conditions import TrajectoryTimeCondition

    with pytest.raises(ValueError, match="not a bool"):
        TrajectoryTimeCondition(True)  # type: ignore[arg-type]


class TestRefusedSettings:
    """A bool, a fractional index and a truthy non-bool ``closed`` (#3308)."""

    @staticmethod
    def _line() -> Trajectory:
        return Trajectory(
            "t",
            [
                TrajectoryVertex(MapPose(0.0, 0.0)),
                TrajectoryVertex(MapPose(1.0, 0.0)),
                TrajectoryVertex(MapPose(2.0, 0.0)),
            ],
        )

    @pytest.mark.parametrize("index", [True, False, 1.9, 1.0, "1"])
    def test_a_gate_index_that_is_no_integer_is_refused(self, index: object) -> None:
        """``int(index)`` gated vertex 1 for ``True`` and for ``1.9``."""
        with pytest.raises(ValueError, match="vertex index must be an integer"):
            self._line().gated({index: AlwaysTrueCondition()})  # type: ignore[dict-item]

    def test_a_numpy_integer_index_is_accepted(self) -> None:
        np = pytest.importorskip("numpy")
        gate = AlwaysTrueCondition()
        gated = self._line().gated({np.int64(1): gate, -1: gate})
        assert gated.vertices[1].advance is gate
        assert gated.vertices[2].advance is gate
        assert gated.vertices[0].advance is None

    @pytest.mark.parametrize("closed", ["no", 1, 0, None])
    def test_closed_must_be_a_bool(self, closed: object) -> None:
        """``closed="no"`` is truthy, and was taken as a closed trajectory."""
        with pytest.raises(ValueError, match="^closed must be True or False"):
            Trajectory(
                "t",
                [
                    TrajectoryVertex(MapPose(0.0, 0.0)),
                    TrajectoryVertex(MapPose(1.0, 0.0)),
                ],
                closed=closed,  # type: ignore[arg-type]
            )
