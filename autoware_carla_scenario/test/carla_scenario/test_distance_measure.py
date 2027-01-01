"""Relative distance type and edge_to_edge: what "20 m apart" is actually asking.

Both options exist because the default answers a question scenarios rarely
mean.  These tests are built around the two cases that motivated them: a car in
the next lane, and two vehicles close enough that their own length is most of
the threshold.
"""

from __future__ import annotations

import math
import re
from unittest.mock import MagicMock

import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario import (
    ComparisonRule,
    EntityDistanceCondition,
    RelativeDistanceType,
)


def _actor(
    role: str,
    position: tuple[float, float, float],
    heading: tuple[float, float] = (1.0, 0.0),
    extent: tuple[float, float, float] | None = (2.5, 1.0, 0.75),
    box_offset: tuple[float, float, float] | None = None,
    box_yaw: float = 0.0,
) -> MagicMock:
    """A fake actor; *extent* is the bounding box half-size, or None for no box."""
    actor = MagicMock()
    actor.attributes = {"role_name": role}
    actor.get_location.return_value = carla.Location(*position)
    transform = MagicMock()
    transform.get_forward_vector.return_value = carla.Vector3D(*heading, 0.0)
    actor.get_transform.return_value = transform
    if extent is None:
        actor.bounding_box = None
    else:
        box = MagicMock()
        box.extent = carla.Vector3D(*extent)
        box.location = carla.Location(*(box_offset or (0.0, 0.0, 0.0)))
        box.rotation = carla.Rotation(yaw=box_yaw)
        actor.bounding_box = box
    return actor


def _world(*actors: MagicMock) -> MagicMock:
    world = MagicMock()
    world.get_actors.return_value = list(actors)
    return world


def _measured(condition: EntityDistanceCondition, world: MagicMock) -> float:
    """Return the number the condition reports, by making the rule always true."""
    result = condition.check(world, 0.0)
    assert result is not None, "the condition did not fire"
    match = re.search(r"\(([0-9.]+) m\)", result.message)
    assert match is not None, result.message
    return float(match.group(1))


def _condition(**kwargs: object) -> EntityDistanceCondition:
    """A condition with a threshold high enough to always fire."""
    return EntityDistanceCondition(
        source="Ego",
        target="npc1",
        value=1e9,
        rule=ComparisonRule.LESS_THAN,
        label="measure",
        **kwargs,  # type: ignore[arg-type]
    )


class TestDistanceType:
    def test_a_car_in_the_next_lane_is_near_longitudinally_and_far_in_a_line(
        self,
    ) -> None:
        """The case the option exists for."""
        world = _world(
            _actor("Ego", (0, 0, 0), heading=(1.0, 0.0)),
            _actor("npc1", (2, 20, 0)),
        )

        straight = _measured(_condition(), world)
        longitudinal = _measured(
            _condition(distance_type=RelativeDistanceType.LONGITUDINAL), world
        )
        lateral = _measured(
            _condition(distance_type=RelativeDistanceType.LATERAL), world
        )

        assert math.isclose(straight, math.hypot(2, 20), abs_tol=0.01)
        assert math.isclose(longitudinal, 2.0, abs_tol=0.01)
        assert math.isclose(lateral, 20.0, abs_tol=0.01)

    def test_the_components_follow_the_subject_heading(self) -> None:
        """Turn the subject 90 degrees and longitudinal and lateral swap."""
        world = _world(
            _actor("Ego", (0, 0, 0), heading=(0.0, 1.0)),
            _actor("npc1", (2, 20, 0)),
        )
        longitudinal = _measured(
            _condition(distance_type=RelativeDistanceType.LONGITUDINAL), world
        )
        assert math.isclose(longitudinal, 20.0, abs_tol=0.01)

    def test_a_component_is_a_distance_not_a_signed_offset(self) -> None:
        """A vehicle 30 m behind is 30 m away, so `< 20` stays false.

        A signed reading would make a following-distance rule fire for the car
        that is nowhere near.
        """
        behind = _world(
            _actor("Ego", (0, 0, 0), heading=(1.0, 0.0)),
            _actor("npc1", (-30, 0, 0)),
        )
        condition = EntityDistanceCondition(
            source="Ego",
            target="npc1",
            value=20.0,
            rule=ComparisonRule.LESS_THAN,
            distance_type=RelativeDistanceType.LONGITUDINAL,
            label="following",
        )
        assert condition.check(behind, 0.0) is None


class TestSignedComponent:
    """``signed`` in the entity frame: which side of the subject the target is
    on, ahead or behind along its heading, left or right across it -- what a
    road user crossing a junction, reached by no chain of roads, needs."""

    def _gap(self, world: MagicMock, **kwargs: object) -> float:
        condition = EntityDistanceCondition(
            source="Ego",
            target="npc1",
            value=1e9,
            rule=ComparisonRule.LESS_THAN,
            label="measure",
            signed=True,
            **kwargs,  # type: ignore[arg-type]
        )
        result = condition.check(world, 0.0)
        assert result is not None, "the condition did not fire"
        match = re.search(r"\((-?[0-9.]+) m\)", result.message)
        assert match is not None, result.message
        return float(match.group(1))

    def test_behind_is_negative_and_ahead_positive(self) -> None:
        for x, expected in ((-30.0, -30.0), (30.0, 30.0)):
            world = _world(
                _actor("Ego", (0, 0, 0), heading=(1.0, 0.0)),
                _actor("npc1", (x, 2, 0)),
            )
            gap = self._gap(world, distance_type=RelativeDistanceType.LONGITUDINAL)
            assert math.isclose(gap, expected, abs_tol=0.01)

    def test_the_box_gap_keeps_its_side_and_is_zero_alongside(self) -> None:
        # Boxes 2.5 m long each way: 10 m between centres is a 5 m gap, ahead
        # or behind; level with the subject it is 0.
        for x, expected in ((10.0, 5.0), (-10.0, -5.0), (1.0, 0.0)):
            world = _world(
                _actor("Ego", (0, 0, 0)),
                _actor("npc1", (x, 3, 0)),
            )
            gap = self._gap(
                world,
                distance_type=RelativeDistanceType.LONGITUDINAL,
                edge_to_edge=True,
            )
            assert math.isclose(gap, expected, abs_tol=0.01)

    def test_left_is_positive_across_the_subject(self) -> None:
        # CARLA's frame is left-handed: facing +x, the left is -y.
        for y, sign in ((-4.0, 1.0), (4.0, -1.0)):
            world = _world(
                _actor("Ego", (0, 0, 0), heading=(1.0, 0.0)),
                _actor("npc1", (0, y, 0)),
            )
            gap = self._gap(world, distance_type=RelativeDistanceType.LATERAL)
            assert math.copysign(1.0, gap) == sign

    def test_a_target_behind_never_reads_as_near_ahead(self) -> None:
        # "wholly ahead of the front" is > 0: a car 30 m behind is not.
        world = _world(
            _actor("Ego", (0, 0, 0)),
            _actor("npc1", (-30, 0, 0)),
        )
        ahead = EntityDistanceCondition(
            source="Ego",
            target="npc1",
            value=0.0,
            rule=ComparisonRule.GREATER_THAN,
            distance_type=RelativeDistanceType.LONGITUDINAL,
            edge_to_edge=True,
            signed=True,
            label="ahead",
        )
        assert ahead.check(world, 0.0) is None


class TestFreespace:
    def test_the_gap_is_shorter_than_the_centre_distance_by_both_extents(self) -> None:
        world = _world(
            _actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)),
            _actor("npc1", (10, 0, 0), extent=(2.5, 1.0, 0.75)),
        )
        centres = _measured(_condition(), world)
        gap = _measured(_condition(edge_to_edge=True), world)

        assert math.isclose(centres, 10.0, abs_tol=0.01)
        assert math.isclose(gap, 5.0, abs_tol=0.01)

    def test_the_narrow_axis_is_used_when_the_vehicles_are_side_by_side(self) -> None:
        """An oriented box, not a radius: a car is wider than it is long only across."""
        world = _world(
            _actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)),
            _actor("npc1", (0, 10, 0), extent=(2.5, 1.0, 0.75)),
        )
        gap = _measured(_condition(edge_to_edge=True), world)
        assert math.isclose(gap, 8.0, abs_tol=0.01)

    def test_overlapping_boxes_clamp_at_zero(self) -> None:
        world = _world(
            _actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)),
            _actor("npc1", (3, 0, 0), extent=(2.5, 1.0, 0.75)),
        )
        assert _measured(_condition(edge_to_edge=True), world) == 0.0

    def test_a_diagonal_gap_is_the_real_box_to_box_distance(self) -> None:
        """Not the centre distance minus each box's reach along that line.

        Boxes of half-extent (2.5, 1.0) whose centres are (6, 6) apart are
        4.12 m apart: 1 m of clearance along x and 4 m along y.  Subtracting
        each box's radial reach gives 3.54 m, so a 4 m threshold would fire
        for a pair that is not that close.
        """
        world = _world(
            _actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)),
            _actor("npc1", (6, 6, 0), extent=(2.5, 1.0, 0.75)),
        )
        gap = _measured(_condition(edge_to_edge=True), world)
        assert math.isclose(gap, math.hypot(1.0, 4.0), abs_tol=0.01)

    def test_height_counts_when_vertical_is_asked_for(self) -> None:
        """The box has a roof, so a vertical edge_to_edge gap has to use it."""
        world = _world(
            _actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)),
            _actor("npc1", (0, 0, 10), extent=(2.5, 1.0, 0.75)),
        )
        gap = _measured(_condition(edge_to_edge=True, vertical=True), world)
        assert math.isclose(gap, 10.0 - 1.5, abs_tol=0.01)

    def test_the_box_offset_from_the_actor_origin_is_used(self) -> None:
        """A CARLA box sits near the actor's origin, not on it."""
        plain = _world(
            _actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)),
            _actor("npc1", (10, 0, 0), extent=(2.5, 1.0, 0.75)),
        )
        # The same pair, but the target's box is a metre further forward.
        offset = _world(
            _actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)),
            _actor(
                "npc1", (10, 0, 0), extent=(2.5, 1.0, 0.75), box_offset=(1.0, 0.0, 0.0)
            ),
        )
        assert math.isclose(
            _measured(_condition(edge_to_edge=True), offset)
            - _measured(_condition(edge_to_edge=True), plain),
            1.0,
            abs_tol=0.01,
        )

    def test_the_box_turns_with_its_own_rotation(self) -> None:
        """A box yawed 90 degrees is as wide as the actor is long.

        Nearly every CARLA blueprint has an axis-aligned box, which is exactly
        why the rotation has to be read rather than assumed: the cases where it
        is not are the ones nobody would think to check.
        """
        aligned = _world(
            _actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)),
            _actor("npc1", (10, 0, 0), extent=(2.5, 1.0, 0.75)),
        )
        # Turned across the direction of measurement: its 2.5 m half-length now
        # lies sideways and only its 1.0 m half-width faces the subject.
        turned = _world(
            _actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)),
            _actor("npc1", (10, 0, 0), extent=(2.5, 1.0, 0.75), box_yaw=90.0),
        )
        assert math.isclose(
            _measured(_condition(edge_to_edge=True), aligned), 5.0, abs_tol=0.01
        )
        assert math.isclose(
            _measured(_condition(edge_to_edge=True), turned), 6.5, abs_tol=0.01
        )

    def test_a_box_with_no_rotation_reported_uses_the_actor_axes(self) -> None:
        """An actor whose box does not report a rotation still measures."""
        actor = _actor("npc1", (10, 0, 0), extent=(2.5, 1.0, 0.75))
        del actor.bounding_box.rotation
        world = _world(_actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)), actor)
        assert math.isclose(
            _measured(_condition(edge_to_edge=True), world), 5.0, abs_tol=0.01
        )

    def test_an_actor_without_a_bounding_box_contributes_nothing(self) -> None:
        """Degrade to the centre for that actor rather than refuse to measure."""
        world = _world(
            _actor("Ego", (0, 0, 0), extent=(2.5, 1.0, 0.75)),
            _actor("npc1", (10, 0, 0), extent=None),
        )
        assert math.isclose(
            _measured(_condition(edge_to_edge=True), world), 7.5, abs_tol=0.01
        )


def _heading(degrees: float) -> tuple[float, float]:
    """The forward vector of an actor yawed *degrees* in CARLA's world frame."""
    return (math.cos(math.radians(degrees)), math.sin(math.radians(degrees)))


def _placed(degrees: float, along: float, across: float) -> tuple[float, float, float]:
    """The world point *along* metres ahead and *across* metres to the right
    of the origin, in a frame yawed *degrees* (CARLA's +y is to the right)."""
    fx, fy = _heading(degrees)
    return (along * fx - across * fy, along * fy + across * fx, 0.0)


class TestFreespaceOnATurnedRoad:
    """The gap between two boxes does not depend on how the road is turned (#2528).

    Each box used to be taken as its world-aligned enclosure, which for a car
    not heading along a world axis is far bigger than the car: on a 45 degree
    road two cars 10 m apart read 3 m, and a car in the next lane read as
    touching.
    """

    @pytest.mark.parametrize("road", [0.0, 30.0, 45.0, 60.0, 90.0, 135.0, -30.0])
    def test_a_car_following_at_10_m_is_5_m_away(self, road: float) -> None:
        world = _world(
            _actor("Ego", (0, 0, 0), heading=_heading(road)),
            _actor("npc1", _placed(road, 10.0, 0.0), heading=_heading(road)),
        )
        gap = _measured(_condition(edge_to_edge=True), world)
        assert math.isclose(gap, 5.0, abs_tol=0.01)

    @pytest.mark.parametrize("road", [0.0, 30.0, 45.0, 90.0])
    def test_a_car_in_the_next_lane_is_not_touching(self, road: float) -> None:
        """3.5 m between the lane centres, 1.0 m half-widths: 1.5 m between them."""
        world = _world(
            _actor("Ego", (0, 0, 0), heading=_heading(road)),
            _actor("npc1", _placed(road, 0.0, -3.5), heading=_heading(road)),
        )
        gap = _measured(_condition(edge_to_edge=True), world)
        assert math.isclose(gap, 1.5, abs_tol=0.01)

    @pytest.mark.parametrize("road", [0.0, 30.0, 45.0])
    def test_a_diagonal_gap_turns_with_the_road(self, road: float) -> None:
        """The (6, 6) pair of TestFreespace, turned: still 4.12 m apart."""
        world = _world(
            _actor("Ego", (0, 0, 0), heading=_heading(road)),
            _actor("npc1", _placed(road, 6.0, 6.0), heading=_heading(road)),
        )
        gap = _measured(_condition(edge_to_edge=True), world)
        assert math.isclose(gap, math.hypot(1.0, 4.0), abs_tol=0.01)

    def test_overlapping_boxes_on_a_turned_road_clamp_at_zero(self) -> None:
        world = _world(
            _actor("Ego", (0, 0, 0), heading=_heading(45.0)),
            _actor("npc1", _placed(45.0, 1.0, 1.5), heading=_heading(45.0)),
        )
        assert _measured(_condition(edge_to_edge=True), world) == 0.0

    def test_actors_with_different_headings(self) -> None:
        """A car crossing 10 m ahead of the subject, both off the world axes.

        The subject heads at 45 degrees, the other car at -45 degrees, side on
        to it: the subject's front is 2.5 m ahead of its centre and the other
        car's flank 1.0 m from its own, so 6.5 m remain.  The world-aligned
        enclosures read 3.0 m.
        """
        world = _world(
            _actor("Ego", (0, 0, 0), heading=_heading(45.0)),
            _actor("npc1", _placed(45.0, 10.0, 0.0), heading=_heading(-45.0)),
        )
        gap = _measured(_condition(edge_to_edge=True), world)
        assert math.isclose(gap, 6.5, abs_tol=0.01)

    def test_a_corner_nearest_a_face(self) -> None:
        """A car turned 30 degrees, 10 m ahead of an aligned subject: its rear
        corner, 2.5 cos 30 + 1.0 sin 30 m behind its centre and within the
        subject's width, is the nearest point."""
        world = _world(
            _actor("Ego", (0, 0, 0)),
            _actor("npc1", (10, 0, 0), heading=_heading(30.0)),
        )
        gap = _measured(_condition(edge_to_edge=True), world)
        reach = 2.5 * math.cos(math.radians(30.0)) + 1.0 * math.sin(math.radians(30.0))
        assert math.isclose(gap, 10.0 - 2.5 - reach, abs_tol=0.01)

    def test_height_combines_with_the_ground_gap(self) -> None:
        """On a 30 degree road, 5 m of ground gap and 8.5 m of height gap."""
        x, y, _ = _placed(30.0, 10.0, 0.0)
        world = _world(
            _actor("Ego", (0, 0, 0), heading=_heading(30.0)),
            _actor("npc1", (x, y, 10.0), heading=_heading(30.0)),
        )
        gap = _measured(_condition(edge_to_edge=True, vertical=True), world)
        assert math.isclose(gap, math.hypot(5.0, 8.5), abs_tol=0.01)

    def test_the_box_offset_turns_with_the_actor(self) -> None:
        """A box a metre forward of its origin, on a 45 degree road."""
        world = _world(
            _actor("Ego", (0, 0, 0), heading=_heading(45.0)),
            _actor(
                "npc1",
                _placed(45.0, 10.0, 0.0),
                heading=_heading(45.0),
                box_offset=(1.0, 0.0, 0.0),
            ),
        )
        gap = _measured(_condition(edge_to_edge=True), world)
        assert math.isclose(gap, 6.0, abs_tol=0.01)

    def test_an_actor_without_a_box_on_a_turned_road(self) -> None:
        world = _world(
            _actor("Ego", (0, 0, 0), heading=_heading(45.0)),
            _actor("npc1", _placed(45.0, 10.0, 0.0), extent=None),
        )
        gap = _measured(_condition(edge_to_edge=True), world)
        assert math.isclose(gap, 7.5, abs_tol=0.01)


class TestDefaultsAndGuards:
    def test_the_default_is_the_previous_behaviour(self) -> None:
        world = _world(_actor("Ego", (0, 0, 0)), _actor("npc1", (3, 4, 0)))
        assert math.isclose(_measured(_condition(), world), 5.0, abs_tol=0.01)

    def test_vertical_with_a_directional_component_is_refused(self) -> None:
        """Ground-plane components plus height is a contradiction, not a refinement."""
        with pytest.raises(ValueError, match="ground-plane component"):
            EntityDistanceCondition(
                source="Ego",
                target="npc1",
                value=10.0,
                vertical=True,
                distance_type=RelativeDistanceType.LONGITUDINAL,
                label="contradiction",
            )

    def test_a_degenerate_heading_makes_a_component_unknown(self) -> None:
        world = _world(
            _actor("Ego", (0, 0, 0), heading=(0.0, 0.0)),
            _actor("npc1", (10, 0, 0)),
        )
        condition = EntityDistanceCondition(
            source="Ego",
            target="npc1",
            value=1e9,
            distance_type=RelativeDistanceType.LONGITUDINAL,
            label="unknown",
        )
        assert condition.check(world, 0.0) is None

    def test_details_report_both_choices(self) -> None:
        condition = _condition(
            distance_type=RelativeDistanceType.LATERAL, edge_to_edge=True
        )
        details = condition.get_details()
        assert details["distance_type"] == "LATERAL"
        assert details["edge_to_edge"] is True


def test_a_tick_reads_the_two_entities_and_not_every_actor() -> None:
    """Both ends are looked up by id once found: a scan by role name reads the
    ``attributes`` of every actor on the map (CARLA builds that dict anew on
    each read), and a condition is checked every tick."""
    from ._fake_world import ActorsById

    reads: list[int] = []

    class _Counted:
        def __init__(self, actor_id: int, role: str) -> None:
            self.id = actor_id
            self.is_alive = True
            self._role = role
            mock = _actor(role, (float(actor_id), 0.0, 0.0))
            self.get_location = mock.get_location
            self.get_transform = mock.get_transform
            self.bounding_box = mock.bounding_box

        @property
        def attributes(self) -> dict[str, str]:
            reads.append(self.id)
            return {"role_name": self._role}

    class _World(ActorsById):
        def __init__(self) -> None:
            # Lights and sensors first: what a scan walks before the cars.
            self.actors = [_Counted(i, f"light{i}") for i in range(50)]
            self.actors += [_Counted(100, "Ego"), _Counted(101, "npc1")]

        def get_actors(self) -> list[_Counted]:
            return self.actors

    world = _World()
    condition = _condition()
    condition.check(world, 0.0)  # the first tick finds them
    reads.clear()
    for tick in range(1, 11):
        condition.check(world, tick * 0.05)
    # The two entities, a few reads a tick; never the 50 actors before them.
    assert sorted(set(reads)) == [100, 101]
    assert len(reads) <= 3 * 10


class _Polyline:
    """A stand-in for the scenario's :class:`RouteFrame`: the two calls a
    route-frame distance makes, on a polyline in the map's frame."""

    def __init__(self, points: list[tuple[float, float]]) -> None:
        self.points = points

    def _pieces(self):  # noqa: ANN202
        s = 0.0
        for (x0, y0), (x1, y1) in zip(self.points, self.points[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            yield s, length, x0, y0, x1, y1
            s += length

    def project(
        self, x: float, y: float, near: float | None = None
    ) -> tuple[float, float]:
        best = (math.inf, 0.0)
        for s, length, x0, y0, x1, y1 in self._pieces():
            u = ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / length**2
            u = min(max(u, 0.0), 1.0)
            px, py = x0 + u * (x1 - x0), y0 + u * (y1 - y0)
            best = min(best, (math.hypot(x - px, y - py), s + u * length))
        return best[1], best[0]

    def reference(self, s: float) -> tuple[float, float, float]:
        for start, length, x0, y0, x1, y1 in self._pieces():
            if s <= start + length:
                f = (s - start) / length
                return (
                    x0 + f * (x1 - x0),
                    y0 + f * (y1 - y0),
                    math.atan2(y1 - y0, x1 - x0),
                )
        raise AssertionError(s)


class TestRouteFrame:
    """``measure: route``: along and across the scenario's route, which
    follows the route through a turn where the subject's own axes do not.

    The route runs 50 m east and turns left, 50 m on.  In CARLA's left-handed
    frame (the map's with y flipped) left of east is -y, so after the turn the
    route runs towards -y."""

    @pytest.fixture(autouse=True)
    def _route(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from autoware_carla_scenario.conditions import route_progress
        from autoware_carla_scenario.route import active

        frame = _Polyline([(0.0, 0.0), (50.0, 0.0), (50.0, 50.0)])
        monkeypatch.setattr(active, "scenario_route_frame", lambda: frame)
        monkeypatch.setattr(route_progress, "route_map_point", lambda x, y: (x, -y))

    def _gap(self, world: MagicMock, **kwargs: object) -> float:
        from autoware_carla_scenario import DistanceCoordinateSystem

        condition = EntityDistanceCondition(
            source="Ego",
            target="npc1",
            value=1e9,
            rule=ComparisonRule.LESS_THAN,
            label="measure",
            coordinate_system=DistanceCoordinateSystem.ROUTE,
            **kwargs,  # type: ignore[arg-type]
        )
        result = condition.check(world, 0.0)
        assert result is not None, "the condition did not fire"
        assert "on route" in result.message
        match = re.search(r"\((-?[0-9.]+) m\)", result.message)
        assert match is not None, result.message
        return float(match.group(1))

    def test_a_road_user_on_the_road_the_route_turns_into_is_in_its_way(
        self,
    ) -> None:
        # 10 m ahead and 20 m to the left of the ego as it heads east; on the
        # route 30 m ahead of it, on its line.
        world = _world(
            _actor("Ego", (40, 0, 0), heading=(1.0, 0.0)),
            _actor("npc1", (50, -20, 0), extent=(0.3, 0.3, 0.9)),
        )
        along = self._gap(world, distance_type=RelativeDistanceType.LONGITUDINAL)
        across = self._gap(world, distance_type=RelativeDistanceType.LATERAL)
        assert math.isclose(along, 30.0, abs_tol=0.01)
        assert math.isclose(across, 0.0, abs_tol=0.01)
        entity = _measured(
            _condition(distance_type=RelativeDistanceType.LATERAL), world
        )
        assert math.isclose(entity, 20.0, abs_tol=0.01)

    def test_left_of_the_route_is_positive_after_the_turn(self) -> None:
        for x, expected in ((47.0, 3.0), (53.0, -3.0)):
            world = _world(
                _actor("Ego", (40, 0, 0), heading=(1.0, 0.0)),
                _actor("npc1", (x, -20, 0), extent=(0.3, 0.3, 0.9)),
            )
            gap = self._gap(
                world, distance_type=RelativeDistanceType.LATERAL, signed=True
            )
            assert math.isclose(gap, expected, abs_tol=0.01)

    def test_the_box_gap_comes_off_across_and_along_the_route(self) -> None:
        world = _world(
            _actor("Ego", (40, 0, 0), heading=(1.0, 0.0)),
            _actor("npc1", (47, -20, 0), extent=(0.3, 0.3, 0.9)),
        )
        across = self._gap(
            world,
            distance_type=RelativeDistanceType.LATERAL,
            edge_to_edge=True,
            signed=True,
        )
        # 3 m, less the ego's half width (1.0) and the pedestrian's (0.3).
        assert math.isclose(across, 1.7, abs_tol=0.01)
        behind = _world(
            _actor("Ego", (40, 0, 0), heading=(1.0, 0.0)),
            _actor("npc1", (20, 0, 0), extent=(0.3, 0.3, 0.9)),
        )
        along = self._gap(
            behind,
            distance_type=RelativeDistanceType.LONGITUDINAL,
            edge_to_edge=True,
            signed=True,
        )
        # 20 m behind, less the ego's half length (2.5) and the pedestrian's.
        assert math.isclose(along, -17.2, abs_tol=0.01)

    @pytest.mark.parametrize("vertical", [False, True])
    def test_a_euclidean_or_vertical_distance_is_refused(self, vertical: bool) -> None:
        from autoware_carla_scenario import DistanceCoordinateSystem

        with pytest.raises(ValueError, match="route-frame"):
            EntityDistanceCondition(
                source="Ego",
                target="npc1",
                value=1.0,
                label="measure",
                coordinate_system=DistanceCoordinateSystem.ROUTE,
                distance_type=(
                    RelativeDistanceType.LONGITUDINAL
                    if vertical
                    else RelativeDistanceType.EUCLIDEAN
                ),
                vertical=vertical,
            )

    @pytest.mark.parametrize("kind", ["ttc", "headway"])
    def test_a_headway_and_a_time_to_collision_refuse_it(self, kind: str) -> None:
        from autoware_carla_scenario import (
            DistanceCoordinateSystem,
            TimeHeadwayCondition,
            TimeToCollisionCondition,
        )

        cls = TimeToCollisionCondition if kind == "ttc" else TimeHeadwayCondition
        with pytest.raises(ValueError, match="route frame"):
            cls(
                source="Ego",
                target="npc1",
                value=1.0,
                label="measure",
                coordinate_system=DistanceCoordinateSystem.ROUTE,
            )
