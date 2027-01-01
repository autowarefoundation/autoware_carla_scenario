"""A lane shift: a ``lane`` route vertex's ``lateral_speed`` and
``lateral_acceleration`` (``trajectory.lane_shift``).

The stretch arriving at such a vertex is the quickest sideways move the
bounds allow at the run's speed, the vertex moved on along the route as far
as the move takes.  Tested here: the keys as text and on the pose, the
profile's timing, the plan on fake frames (a straight road and a curve), the
plan on the crossroads of :mod:`._route_maps` as a run resolves it, the
speed a run draws it for, and what is refused.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Optional

import pytest

from autoware_carla_scenario import (
    CarlaWorldPose,
    RouteLanePose,
    RoutingMode,
    Trajectory,
    TrajectoryVertex,
)
from autoware_carla_scenario.conditions import (
    AlwaysTrueCondition,
    TrajectoryTimeCondition,
)
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity
from autoware_carla_scenario.trajectory.authoring import (
    authored_place,
    authored_route_pose,
    format_route_vertices,
    parse_route_vertices,
)
from autoware_carla_scenario.trajectory.lane_shift import (
    plan_lane_shift,
    route_offset,
    shift_duration,
    shift_offset,
)
from autoware_carla_scenario.trajectory.resolve import resolve_trajectory

from .test_route_positions import loaded, road, straight  # noqa: F401 -- fixtures
from .test_routing_trajectory_action import _Actor, _Entity, _route

V_LAT = 1.8
A_LAT = 1.6


# ---------------------------------------------------------------------------
# The keys
# ---------------------------------------------------------------------------


class TestTheKeys:
    def test_read_and_written_back(self) -> None:
        text = "lane anchor=start ds=66 lateral_speed=1.8 lateral_acceleration=1.6"
        (row,) = parse_route_vertices(text)
        assert row["lateral_speed"] == 1.8
        assert row["lateral_acceleration"] == 1.6
        assert format_route_vertices([row]) == (
            "lane ds=66 anchor=start lateral_speed=1.8 lateral_acceleration=1.6"
        )

    def test_left_out_they_are_none(self) -> None:
        (row,) = parse_route_vertices("lane ds=10")
        assert row["lateral_speed"] is None
        assert row["lateral_acceleration"] is None
        assert format_route_vertices([row]) == "lane ds=10"
        assert not RouteLanePose(ds=10.0).shifts_lanes

    def test_either_alone(self) -> None:
        assert RouteLanePose(lateral_speed=1.0).shifts_lanes
        assert RouteLanePose(lateral_acceleration=1.0).shifts_lanes

    @pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
    @pytest.mark.parametrize("key", ["lateral_speed", "lateral_acceleration"])
    def test_a_bound_is_finite_and_positive(self, key: str, value: str) -> None:
        with pytest.raises(ValueError, match="vertex 1: "):
            parse_route_vertices(f"lane ds=10 {key}={value}")

    def test_a_boolean_is_no_bound(self) -> None:
        with pytest.raises(ValueError, match="lateral_speed must be a number"):
            RouteLanePose(lateral_speed=True)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "text", ["opposite ds=10 lateral_speed=1", "roadside ds=10 lateral_speed=1"]
    )
    def test_only_a_lane_vertex_takes_them(self, text: str) -> None:
        with pytest.raises(ValueError, match="does not take"):
            parse_route_vertices(text)

    def test_a_place_takes_none(self) -> None:
        with pytest.raises(ValueError, match="a place takes no lateral_speed"):
            authored_place(route_vertex="lane ds=10 lateral_speed=1.8")
        with pytest.raises(ValueError, match="takes no lateral_acceleration"):
            authored_route_pose("lane ds=10 lateral_acceleration=1.6")


def _vertices(
    *poses: RouteLanePose, advance: Optional[dict[int, Any]] = None
) -> list[TrajectoryVertex]:
    gates = advance or {}
    return [TrajectoryVertex(pose, gates.get(i)) for i, pose in enumerate(poses)]


class TestATrajectoryRefuses:
    def test_one_on_the_first_vertex(self) -> None:
        with pytest.raises(ValueError, match="vertex 0: .*first vertex has none"):
            Trajectory(
                "t", _vertices(RouteLanePose(lateral_speed=1.0), RouteLanePose(ds=9))
            )

    def test_one_on_a_closed_trajectory(self) -> None:
        with pytest.raises(ValueError, match="open trajectory only"):
            Trajectory(
                "t",
                _vertices(RouteLanePose(), RouteLanePose(ds=9, lateral_speed=1.0)),
                closed=True,
            )

    def test_one_with_waypoint_conditions(self) -> None:
        with pytest.raises(ValueError, match="drop the waypoint conditions"):
            Trajectory(
                "t",
                _vertices(
                    RouteLanePose(),
                    RouteLanePose(ds=9, lateral_speed=1.0),
                    advance={
                        0: TrajectoryTimeCondition(0.0),
                        1: TrajectoryTimeCondition(3.0),
                    },
                ),
            )

    def test_gated_later(self) -> None:
        path = Trajectory(
            "t", _vertices(RouteLanePose(), RouteLanePose(ds=9, lateral_speed=1.0))
        )
        with pytest.raises(ValueError, match="drop the waypoint conditions"):
            path.gated({1: AlwaysTrueCondition()})

    def test_driver_mode(self) -> None:
        path = Trajectory(
            "t", _vertices(RouteLanePose(), RouteLanePose(ds=9, lateral_speed=1.0))
        )
        with pytest.raises(ValueError, match="in driver mode its driver"):
            _route("npc1", path, mode=RoutingMode.DRIVER)
        _route("npc1", path, mode=RoutingMode.FOLLOW, speed=5.0)
        _route("npc1", path, mode=RoutingMode.POSITION, speed=5.0)


# ---------------------------------------------------------------------------
# The profile
# ---------------------------------------------------------------------------


class TestTheProfile:
    def test_a_trapezoid(self) -> None:
        # 3.5 m > v^2 / a = 2.025 m: up to 1.8 m/s, along it, down.
        total = shift_duration(3.5, V_LAT, A_LAT)
        assert total == pytest.approx(3.5 / V_LAT + V_LAT / A_LAT)
        rise = V_LAT / A_LAT
        assert shift_offset(rise, 3.5, V_LAT, A_LAT) == pytest.approx(
            0.5 * A_LAT * rise**2
        )
        assert shift_offset(total / 2, 3.5, V_LAT, A_LAT) == pytest.approx(1.75)
        assert shift_offset(total - rise, 3.5, V_LAT, A_LAT) == pytest.approx(
            3.5 - 0.5 * A_LAT * rise**2
        )

    def test_a_triangle(self) -> None:
        # 1 m < 2.025 m: the speed never reaches its bound.
        total = shift_duration(1.0, V_LAT, A_LAT)
        assert total == pytest.approx(2.0 * math.sqrt(1.0 / A_LAT))
        assert A_LAT * total / 2 < V_LAT
        assert shift_offset(total / 2, 1.0, V_LAT, A_LAT) == pytest.approx(0.5)
        assert shift_offset(total / 4, 1.0, V_LAT, A_LAT) == pytest.approx(
            0.5 * A_LAT * (total / 4) ** 2
        )

    def test_speed_only(self) -> None:
        assert shift_duration(3.6, V_LAT, None) == pytest.approx(2.0)
        assert shift_offset(0.5, 3.6, V_LAT, None) == pytest.approx(0.9)

    def test_acceleration_only(self) -> None:
        assert shift_duration(3.6, None, 1.6) == pytest.approx(2 * math.sqrt(3.6 / 1.6))

    def test_before_and_after(self) -> None:
        assert shift_offset(-1.0, 3.5, V_LAT, A_LAT) == 0.0
        assert shift_offset(99.0, 3.5, V_LAT, A_LAT) == 3.5
        assert shift_duration(0.0, V_LAT, A_LAT) == 0.0

    @pytest.mark.parametrize(
        "bounds", [(V_LAT, A_LAT), (V_LAT, None), (None, A_LAT), (0.5, 3.0)]
    )
    def test_within_its_bounds(self, bounds: tuple[Any, Any]) -> None:
        speed, accel = bounds
        total = shift_duration(3.2, speed, accel)
        dt = total / 400
        offsets = [shift_offset(k * dt, 3.2, speed, accel) for k in range(401)]
        _within(offsets, dt, speed, accel)

    def test_needs_a_bound(self) -> None:
        with pytest.raises(ValueError, match="needs a lateral_speed"):
            shift_duration(3.0, None, None)


def _within(
    offsets: list[float], dt: float, speed: Optional[float], accel: Optional[float]
) -> None:
    """The sideways speed and acceleration of *offsets*, *dt* apart, stay
    within *speed* and *accel* (finite differences; ``None``: unbounded)."""
    rates = [(b - a) / dt for a, b in zip(offsets, offsets[1:])]
    if speed is not None:
        assert max(abs(r) for r in rates) <= speed + 1e-6
    if accel is not None:
        changes = [(b - a) / dt for a, b in zip(rates, rates[1:])]
        assert max(abs(c) for c in changes) <= accel + 1e-6


# ---------------------------------------------------------------------------
# The plan, on fake frames (map frame)
# ---------------------------------------------------------------------------


class _Straight:
    """A route along +x from the origin: route s is x, the offset y."""

    def reference(self, s: float) -> tuple[float, float, float]:
        return s, 0.0, 0.0

    def project(
        self, x: float, y: float, near: Optional[float] = None
    ) -> tuple[float, float]:
        return x, abs(y)


class _Arc:
    """A route turning left on a circle of radius *radius* about the origin,
    route s 0 at ``(radius, 0)`` heading North."""

    def __init__(self, radius: float) -> None:
        self.radius = radius

    def reference(self, s: float) -> tuple[float, float, float]:
        angle = s / self.radius
        return (
            self.radius * math.cos(angle),
            self.radius * math.sin(angle),
            angle + math.pi / 2,
        )

    def project(
        self, x: float, y: float, near: Optional[float] = None
    ) -> tuple[float, float]:
        return math.atan2(y, x) * self.radius, abs(math.hypot(x, y) - self.radius)


def _lane(frame: Any, offset: Callable[[float], float]) -> Callable[[float], Any]:
    """A target on the lane *offset(s)* left of *frame*'s reference line."""

    def target(s: float) -> tuple[float, float]:
        rx, ry, heading = frame.reference(s)
        o = offset(s)
        return rx - o * math.sin(heading), ry + o * math.cos(heading)

    return target


def _path_offsets(frame: Any, shift: Any, start: tuple[float, float]) -> list[Any]:
    """``(s, offset)`` of the start, every point of *shift*, in order."""
    return [route_offset(frame, *start)] + [
        route_offset(frame, x, y) for x, y, _s in shift.points
    ]


class TestThePlan:
    def test_pushed_to_where_the_move_ends(self) -> None:
        # From the lane 3.5 m to the right to the reference line at 10 m/s:
        # the move takes T = 3.5 / 1.8 + 1.8 / 1.6 s, 10 T metres.
        frame = _Straight()
        shift = plan_lane_shift(
            frame, (30.0, -3.5), _lane(frame, lambda s: 0.0), 36.0, 10.0, V_LAT, A_LAT
        )
        duration = 3.5 / V_LAT + V_LAT / A_LAT
        assert shift.duration == pytest.approx(duration)
        assert shift.width == pytest.approx(3.5)
        assert shift.start_s == pytest.approx(30.0)
        assert shift.end_s == pytest.approx(30.0 + 10.0 * duration)
        assert shift.vertex_s == pytest.approx(shift.end_s)

    def test_written_further_on_it_is_kept_there(self) -> None:
        # At 2 m/s the move takes 6.1 m: the vertex stays at 66, the path
        # keeps to the lane from the move's end to it.
        frame = _Straight()
        shift = plan_lane_shift(
            frame, (30.0, -3.5), _lane(frame, lambda s: 0.0), 66.0, 2.0, V_LAT, A_LAT
        )
        assert shift.end_s == pytest.approx(30.0 + 2.0 * shift.duration)
        assert shift.vertex_s == 66.0
        after = [(x, y) for x, y, s in shift.points if s >= shift.end_s]
        assert after and all(y == pytest.approx(0.0) for _x, y in after)
        assert max(x for x, _y in after) < 66.0
        gaps = [b[0] - a[0] for a, b in zip(after, after[1:])]
        assert all(gap == pytest.approx(2.0) for gap in gaps)

    @pytest.mark.parametrize("speed", [3.0, 10.0, 25.0])
    @pytest.mark.parametrize("bounds", [(V_LAT, A_LAT), (V_LAT, None), (None, A_LAT)])
    def test_the_path_keeps_within_the_bounds(
        self, speed: float, bounds: tuple[Any, Any]
    ) -> None:
        lateral_speed, lateral_acceleration = bounds
        frame = _Straight()
        shift = plan_lane_shift(
            frame,
            (0.0, -3.2),
            _lane(frame, lambda s: 0.0),
            0.0,
            speed,
            lateral_speed,
            lateral_acceleration,
        )
        placed = _path_offsets(frame, shift, (0.0, -3.2))
        placed.append((shift.vertex_s, 0.0))
        # Evenly spaced along the move: time is s / speed.
        moving = [(s, o) for s, o in placed if s <= shift.end_s + 1e-9]
        dt = (moving[1][0] - moving[0][0]) / speed
        assert len(moving) >= 17
        _within([o for _s, o in moving], dt, lateral_speed, lateral_acceleration)
        assert moving[0][1] == pytest.approx(-3.2)
        assert moving[-1][1] == pytest.approx(0.0)
        # Yaws come from the path: the points are bare positions.
        assert all(len(point) == 3 for point in shift.points)

    def test_on_a_curve_it_follows_the_road(self) -> None:
        # Round a 60 m radius bend, from 3.5 m outside the reference line to
        # it: every point is at the profile's offset from the curve, none on
        # the chord.
        frame = _Arc(60.0)
        start = _lane(frame, lambda s: -3.5)(0.0)
        shift = plan_lane_shift(
            frame, start, _lane(frame, lambda s: 0.0), 0.0, 12.0, V_LAT, A_LAT
        )
        for s, offset in _path_offsets(frame, shift, start)[1:]:
            expected = -3.5 + shift_offset(s / 12.0, 3.5, V_LAT, A_LAT)
            assert offset == pytest.approx(expected, abs=1e-6)
        assert shift.end_s / 60.0 > 0.5  # a bend, not a straight

    def test_a_lane_widening_on_is_timed_for_its_width_there(self) -> None:
        # The target lane drifts 1 cm a metre: W is its offset where the move
        # ends, not where the vertex was written.
        frame = _Straight()
        target = _lane(frame, lambda s: 0.01 * s)
        shift = plan_lane_shift(frame, (0.0, -3.0), target, 0.0, 10.0, V_LAT, A_LAT)
        assert shift.width == pytest.approx(3.0 + 0.01 * shift.end_s, abs=1e-3)
        assert shift.end_s == pytest.approx(
            10.0 * shift_duration(shift.width, V_LAT, A_LAT), abs=1e-3
        )

    def test_a_move_that_never_ends_is_refused(self) -> None:
        frame = _Straight()
        with pytest.raises(ValueError, match="does not settle"):
            plan_lane_shift(
                frame, (0.0, -1.0), _lane(frame, lambda s: s), 0.0, 10.0, V_LAT, None
            )

    def test_no_way_across_is_no_move(self) -> None:
        frame = _Straight()
        shift = plan_lane_shift(
            frame, (0.0, 0.0), _lane(frame, lambda s: 0.0), 10.0, 5.0, V_LAT, A_LAT
        )
        assert shift.duration == 0.0
        assert shift.vertex_s == 10.0

    @pytest.mark.parametrize("speed", [0.0, -1.0, math.nan])
    def test_at_rest_it_is_refused(self, speed: float) -> None:
        frame = _Straight()
        with pytest.raises(ValueError, match="at rest, an entity cannot move across"):
            plan_lane_shift(
                frame, (0.0, -3.5), _lane(frame, lambda s: 0.0), 10.0, speed, 1.8, 1.6
            )


# ---------------------------------------------------------------------------
# As a run resolves it, on the crossroads: the route along y = -1.75 (map
# frame) from x = -70 (route s 0), the lane on its right at y = -5.25
# ---------------------------------------------------------------------------


def _cut_in(second: float = 20.0, third: float = 55.0, **bounds: Any) -> Trajectory:
    """From the right-hand lane at route s 10 into the route's lane, the
    second vertex at route s *second* with *bounds* (1.8 m/s, 1.6 m/s² by
    default), then on to *third*."""
    if not bounds:
        bounds = {"lateral_speed": V_LAT, "lateral_acceleration": A_LAT}
    return Trajectory(
        "cut_in",
        [
            TrajectoryVertex(RouteLanePose(ds=10.0, d_lane=-1, anchor="start")),
            TrajectoryVertex(RouteLanePose(ds=second, anchor="start", **bounds)),
            TrajectoryVertex(RouteLanePose(ds=third, anchor="start")),
        ],
    )


def _written(resolved: Any) -> list[int]:
    """Where *resolved*'s written vertices are among its points."""
    points = resolved.vertex_points
    assert points is not None
    return list(points)


def _map_offsets(resolved: Any, last: int) -> list[tuple[float, float]]:
    """``(route s, offset left of the route)`` of *resolved*'s points up to
    point *last*: x + 70 and the map frame's y + 1.75 (CARLA's y flipped)."""
    return [(resolved.xs[i] + 70.0, -resolved.ys[i] + 1.75) for i in range(last + 1)]


@pytest.mark.usefixtures("loaded")
class TestAsARunResolvesIt:
    def test_pushed_on_at_speed(self) -> None:
        resolved = resolve_trajectory(_cut_in(), speed=10.0)
        duration = 3.5 / V_LAT + V_LAT / A_LAT
        first, second, third = _written(resolved)
        assert (resolved.xs[first], -resolved.ys[first]) == pytest.approx(
            (-60.0, -5.25)
        )
        assert (resolved.xs[second], -resolved.ys[second]) == pytest.approx(
            (-60.0 + 10.0 * duration, -1.75)
        )
        assert (resolved.xs[third], -resolved.ys[third]) == pytest.approx(
            (-15.0, -1.75)
        )
        # The stretch is drawn point by point, facing along the path.
        assert second - first >= 16
        assert all(resolved.yaws[i] is None for i in range(first + 1, second))

    @pytest.mark.parametrize("speed", [2.0, 5.0, 10.0, 14.0])
    def test_its_sideways_speed_and_acceleration_at_speed(self, speed: float) -> None:
        resolved = resolve_trajectory(_cut_in(), speed=speed)
        moving = [
            (s, o)
            for s, o in _map_offsets(resolved, _written(resolved)[1])
            if s <= 10.0 + speed * shift_duration(3.5, V_LAT, A_LAT) + 1e-6
        ]
        dt = (moving[1][0] - moving[0][0]) / speed
        _within([o for _s, o in moving], dt, V_LAT, A_LAT)
        assert moving[0][1] == pytest.approx(-3.5)
        assert moving[-1][1] == pytest.approx(0.0)

    def test_slow_it_keeps_its_written_place(self) -> None:
        resolved = resolve_trajectory(_cut_in(), speed=2.0)
        second = _written(resolved)[1]
        assert (resolved.xs[second], -resolved.ys[second]) == pytest.approx(
            (-50.0, -1.75)
        )
        # In the lane from the move's end (6.1 m on) to the vertex.
        end = 10.0 + 2.0 * shift_duration(3.5, V_LAT, A_LAT)
        for s, offset in _map_offsets(resolved, second):
            if s >= end - 1e-6:
                assert offset == pytest.approx(0.0)

    def test_later_vertices_keep_their_places(self) -> None:
        plain = resolve_trajectory(
            _cut_in(lateral_speed=None, lateral_acceleration=None), speed=10.0
        )
        shifted = resolve_trajectory(_cut_in(), speed=10.0)
        assert shifted.at_vertex(2).x == pytest.approx(plain.at_vertex(2).x)
        assert shifted.at_vertex(2).y == pytest.approx(plain.at_vertex(2).y)

    def test_past_the_next_vertex_it_is_refused(self) -> None:
        with pytest.raises(ValueError, match="vertex 1: .*past the next vertex"):
            resolve_trajectory(_cut_in(third=30.0), speed=10.0)

    def test_without_a_speed_it_is_refused(self) -> None:
        with pytest.raises(ValueError, match="none was given"):
            resolve_trajectory(_cut_in())

    def test_at_rest_it_is_refused(self) -> None:
        with pytest.raises(ValueError, match="vertex 1: .*at rest"):
            resolve_trajectory(_cut_in(), speed=0.0)

    def test_with_a_resolver_of_its_own_it_is_refused(self) -> None:
        with pytest.raises(ValueError, match="resolver of its own"):
            resolve_trajectory(
                _cut_in(), resolve=lambda p: (0.0, 0.0, 0.0, 0.0), speed=10.0
            )

    def test_from_the_ego(self) -> None:
        # Unanchored: ds counts from the ego, at route s 20 (x = -50).
        path = Trajectory(
            "cut_in",
            [
                TrajectoryVertex(RouteLanePose(ds=5.0, d_lane=-1)),
                TrajectoryVertex(RouteLanePose(ds=6.0, lateral_speed=V_LAT)),
                TrajectoryVertex(RouteLanePose(ds=40.0)),
            ],
        )
        ego = CarlaWorldPose(-50.0, 1.75, 0.0, 0.0)
        resolved = resolve_trajectory(path, reference=lambda ref: ego, speed=9.0)
        second = _written(resolved)[1]
        assert resolved.xs[second] == pytest.approx(-45.0 + 9.0 * 3.5 / V_LAT)
        assert -resolved.ys[second] == pytest.approx(-1.75)


# ---------------------------------------------------------------------------
# The speed a run draws it for
# ---------------------------------------------------------------------------


class TestTheRunsSpeed:
    @staticmethod
    def _speed(own: float, **kwargs: Any) -> float:
        actor = _Actor(speed=own)
        action = _route("npc1", _cut_in(), mode=RoutingMode.FOLLOW, **kwargs)
        return action._shift_speed(actor)

    def test_the_speed_given(self) -> None:
        assert self._speed(3.0, speed=12.0) == 12.0

    def test_else_its_own(self) -> None:
        assert self._speed(7.0) == pytest.approx(7.0)

    def test_a_ramp_the_faster_end(self) -> None:
        assert self._speed(3.0, speed=12.0, acceleration=1.0) == 12.0
        assert self._speed(3.0, speed=4.0, acceleration=1.0, initial_speed=9.0) == 9.0
        assert self._speed(8.0, speed=4.0, acceleration=1.0) == pytest.approx(8.0)

    def test_an_entity_not_there_is_waited_for(self) -> None:
        from autoware_carla_scenario.actions._trajectory_run import _ReferenceMissing

        action = _route("nobody", _cut_in(), mode=RoutingMode.FOLLOW)
        with pytest.raises(_ReferenceMissing):
            action._shift_speed(None)

    @pytest.mark.usefixtures("loaded")
    def test_a_run_resolves_it_at_its_speed(self) -> None:
        from .test_route_positions import _RouteWorld

        actor = _Actor(x=-60.0, y=5.25, speed=10.0)
        register_entity("npc1", _Entity(actor))
        try:
            action = _route("npc1", _cut_in(), mode=RoutingMode.POSITION)
            action.tick(_RouteWorld(actor), 0.0)
            resolved = action._resolved
            assert resolved is not None
            duration = 3.5 / V_LAT + V_LAT / A_LAT
            assert resolved.at_vertex(1).x == pytest.approx(-60.0 + 10.0 * duration)
        finally:
            unregister_entity("npc1")


# ---------------------------------------------------------------------------
# The validator
# ---------------------------------------------------------------------------


def _errors(
    vertices: str, place: str = "lane anchor=start ds=10", **params: Any
) -> list[str]:
    """The errors of the left-turn document with the oncoming car's Set Goal
    card given *vertices* (and *params*; ``advance=True`` keeps its waypoint
    condition, on vertex 2) and its Spawn card *place*; compiled too where
    there are none."""
    import yaml

    from autoware_carla_scenario.authoring.compiler import compile_document
    from autoware_carla_scenario.authoring.models import ScenarioDocument
    from autoware_carla_scenario.authoring.validator import validate_document

    from .test_route_authoring import LOGICAL

    raw = copy.deepcopy(yaml.safe_load(LOGICAL))
    advance = params.pop("advance", False)
    for action in raw["actions"]:
        if action["id"] == "oncoming_drive":
            action["params"]["route_vertices"] = vertices
            action["params"].update(params)
            if not advance:
                action.pop("advance_conditions", None)
        if action["id"] == "oncoming_enters":
            action["params"]["route_pose"] = place
    document = ScenarioDocument.model_validate(raw)
    errors = [
        i.message for i in validate_document(document).issues if i.severity == "error"
    ]
    if not errors:
        compile_document(document)
    return errors


_SHIFT = (
    "lane anchor=start ds=10\n"
    "lane anchor=start ds=30 lateral_speed=1.8 lateral_acceleration=1.6\n"
    "lane anchor=start ds=50\n"
)


class TestTheValidator:
    def test_a_follow_run_takes_one(self) -> None:
        assert _errors(_SHIFT) == []

    def test_not_on_the_first_vertex(self) -> None:
        (error,) = _errors("lane ds=10 lateral_speed=1.8\nlane ds=30\n")
        assert "the first vertex has none" in error

    def test_not_in_driver_mode(self) -> None:
        (error,) = _errors(_SHIFT, mode="driver")
        assert "Follow or Position mode" in error

    def test_not_with_waypoint_conditions(self) -> None:
        errors = _errors(_SHIFT, advance=True)
        assert any("no waypoint conditions" in e for e in errors), errors

    def test_a_place_takes_none(self) -> None:
        (error,) = _errors(_SHIFT, place="lane anchor=start ds=10 lateral_speed=1.8")
        assert "a place takes no lateral_speed" in error
