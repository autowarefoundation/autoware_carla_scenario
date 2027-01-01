"""Which road users an EntityFilter takes, and EntityCountCondition over it.

The world is a fake: actors with a type id, a role name and a transform.  The
ego stands at the origin facing +x, so its left is -y (CARLA's frame is
left-handed).
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    ComparisonRule,
    EntityCountCondition,
    EntityFilter,
    RoadUserKind,
)
from autoware_carla_scenario.conditions.entity_filter import (
    entity_filter_from_fields,
    name_matches,
)


class _Actor:
    def __init__(
        self,
        actor_id: int,
        type_id: str,
        role: str,
        x: float,
        y: float,
        z: float = 0.0,
        yaw: float = 0.0,
    ) -> None:
        self.id = actor_id
        self.type_id = type_id
        self.attributes = {"role_name": role} if role else {}
        self._transform = carla.Transform(
            carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw)
        )

    def get_transform(self) -> carla.Transform:
        return self._transform


def _world(*actors: _Actor) -> Any:
    return SimpleNamespace(get_actors=lambda: list(actors))


EGO = _Actor(1, "vehicle.mini.cooper", "Ego", 0.0, 0.0)
AHEAD = _Actor(2, "vehicle.lincoln.mkz", "npc1", 20.0, 0.0)
BEHIND = _Actor(3, "vehicle.lincoln.mkz", "background4", -15.0, 0.0)
LEFT = _Actor(4, "vehicle.lincoln.mkz", "background7", 5.0, -3.5)
WALKER = _Actor(5, "walker.pedestrian.0015", "pedestrian1", 30.0, 4.0)
HIDDEN = _Actor(6, "vehicle.lincoln.mkz", "npc2", 0.0, 0.0, z=-500.0)
NAMELESS = _Actor(7, "vehicle.lincoln.mkz", "", 10.0, 0.0)
SENSOR = _Actor(8, "sensor.camera.rgb", "npc_camera", 1.0, 0.0)
WORLD = _world(EGO, AHEAD, BEHIND, LEFT, WALKER, HIDDEN, NAMELESS, SENSOR)


def _names(entities: EntityFilter, world: Any = WORLD) -> list[str]:
    return [entity.name for entity in entities.select(world)]


class TestEntityFilter:
    def test_with_no_bounds_it_takes_every_named_road_user_but_the_reference(
        self,
    ) -> None:
        # Not the ego, one parked under the map, a nameless one or a sensor.
        assert _names(EntityFilter()) == [
            "npc1",
            "background4",
            "background7",
            "pedestrian1",
        ]

    def test_names_are_patterns(self) -> None:
        assert _names(EntityFilter(names=("background*",))) == [
            "background4",
            "background7",
        ]
        assert _names(EntityFilter(names=("npc?", "pedestrian1"))) == [
            "npc1",
            "pedestrian1",
        ]

    @pytest.mark.parametrize(
        "pattern, name, matches",
        [
            ("*", "anything", True),
            ("sumo:*", "sumo:veh.3", True),
            ("background*", "background", True),
            ("npc?", "npc12", False),
            ("*car*", "my_car_1", True),
            ("a*b*c", "aXbYc", True),
            ("a*b*c", "aXbY", False),
            ("Ego", "ego", False),
        ],
    )
    def test_a_pattern_matches_as_a_glob(
        self, pattern: str, name: str, matches: bool
    ) -> None:
        assert name_matches(pattern, name) is matches

    def test_kind(self) -> None:
        assert _names(EntityFilter(kind=RoadUserKind.PEDESTRIAN)) == ["pedestrian1"]
        assert "pedestrian1" not in _names(EntityFilter(kind=RoadUserKind.VEHICLE))

    def test_distance_from_the_reference(self) -> None:
        assert _names(EntityFilter(max_distance_m=10.0)) == ["background7"]
        assert _names(EntityFilter(min_distance_m=18.0, max_distance_m=25.0)) == [
            "npc1"
        ]

    def test_ahead_and_behind_in_the_reference_s_frame(self) -> None:
        assert _names(EntityFilter(min_ahead_m=0.0, max_ahead_m=25.0)) == [
            "npc1",
            "background7",
        ]
        assert _names(EntityFilter(max_ahead_m=0.0)) == ["background4"]

    def test_left_and_right_in_the_reference_s_frame(self) -> None:
        # Facing +x in CARLA's left-handed frame, -y is the ego's left.
        assert _names(EntityFilter(min_left_m=1.0)) == ["background7"]
        assert _names(EntityFilter(max_left_m=-1.0)) == ["pedestrian1"]

    def test_the_offsets_turn_with_the_reference(self) -> None:
        # Facing +y (yaw 90): npc1, at +x, is to its left.
        turned = _Actor(1, "vehicle.mini.cooper", "Ego", 0.0, 0.0, yaw=90.0)
        (entity,) = [
            e
            for e in EntityFilter(names=("npc1",)).select(_world(turned, AHEAD))
            if e.name == "npc1"
        ]
        assert entity.ahead == pytest.approx(0.0, abs=1e-6)
        assert entity.left == pytest.approx(20.0)
        assert entity.distance == pytest.approx(20.0)

    def test_the_reference_is_any_entity_and_may_be_counted(self) -> None:
        around_npc = EntityFilter(reference="npc1", max_distance_m=21.0)
        assert _names(around_npc) == ["Ego", "background7", "pedestrian1"]
        assert "npc1" in _names(
            EntityFilter(reference="npc1", max_distance_m=1.0, include_reference=True)
        )

    @pytest.mark.parametrize("alias", ["ego", "hero", "EGO", "Hero"])
    def test_the_ego_is_the_reference_under_any_of_its_role_names(
        self, alias: str
    ) -> None:
        """#2193: actors are named as canonical_role_name reads them, so a
        reference given as one of the ego's aliases finds it, and is left out
        unless asked for."""
        assert _names(EntityFilter(reference=alias, max_distance_m=16.0)) == [
            "background4",
            "background7",
        ]
        assert "Ego" not in _names(EntityFilter(reference=alias))
        assert "Ego" in _names(EntityFilter(reference=alias, include_reference=True))
        # The ego spawned under an alias is found the same way.
        hero = _Actor(1, "vehicle.mini.cooper", "hero", 0.0, 0.0)
        assert _names(
            EntityFilter(reference=alias, max_distance_m=21.0), _world(hero, AHEAD)
        ) == ["npc1"]

    def test_without_its_reference_a_relative_filter_takes_nothing(self) -> None:
        assert _names(EntityFilter(max_distance_m=100.0), _world(AHEAD)) == []
        # One with no relative bound does not need it.
        assert _names(EntityFilter(), _world(AHEAD)) == ["npc1"]
        (alone,) = EntityFilter().select(_world(AHEAD))
        assert math.isnan(alone.distance)

    def test_try_select_tells_no_reference_from_nothing_matched(self) -> None:
        far = EntityFilter(min_distance_m=1000.0)
        assert far.try_select(WORLD) == []
        assert far.try_select(_world(AHEAD)) is None
        assert far.select(_world(AHEAD)) == []
        typo = EntityFilter(reference="Egoo", max_distance_m=100.0)
        assert typo.try_select(WORLD) is None
        assert typo.select(WORLD) == []
        # Without a relative bound, the reference is not needed.
        assert [e.name for e in (EntityFilter().try_select(_world(AHEAD)) or [])] == [
            "npc1"
        ]

    def test_a_reference_parked_under_the_map_counts_as_absent(self) -> None:
        # A pedestrian spawned hidden, 500 m under where it will appear; a
        # vehicle already stands next to that spot.
        hidden_ped = _Actor(10, "walker.pedestrian.0001", "Ped", 100.0, 0.0, z=-500.0)
        car = _Actor(11, "vehicle.lincoln.mkz", "npc9", 105.0, 0.5)
        near_ped = EntityFilter(
            reference="Ped",
            kind=RoadUserKind.VEHICLE,
            min_ahead_m=0.0,
            max_ahead_m=10.0,
            min_left_m=-2.0,
            max_left_m=2.0,
        )
        assert _names(near_ped, _world(hidden_ped, car, EGO)) == []
        # Even with every point under the road in range: no distance at all.
        assert (
            _names(
                EntityFilter(reference="Ped", max_distance_m=1e6),
                _world(hidden_ped, car),
            )
            == []
        )
        # No relative bound: as without the reference, nan distances.
        (alone,) = EntityFilter(reference="Ped").select(_world(hidden_ped, car))
        assert alone.name == "npc9"
        assert math.isnan(alone.distance) and math.isnan(alone.ahead)
        # Once it is brought in, it is the reference again.
        shown_ped = _Actor(10, "walker.pedestrian.0001", "Ped", 100.0, 0.0)
        (entity,) = near_ped.select(_world(shown_ped, car, EGO))
        assert entity.name == "npc9"
        assert entity.ahead == pytest.approx(5.0)

    def test_bounds_that_can_never_hold_are_refused(self) -> None:
        with pytest.raises(ValueError, match="above"):
            EntityFilter(min_ahead_m=5.0, max_ahead_m=1.0).validate()
        with pytest.raises(ValueError, match="negative"):
            EntityFilter(max_distance_m=-1.0).validate()

    def test_a_document_s_fields_build_one(self) -> None:
        built = entity_filter_from_fields(
            names="npc*, background*",
            kind="vehicle",
            reference=None,
            max_distance_m=30.0,
            lanelet_ids=[3, 4],
        )
        assert built == EntityFilter(
            names=("npc*", "background*"),
            kind=RoadUserKind.VEHICLE,
            reference="Ego",
            max_distance_m=30.0,
            lanelet_ids=(3, 4),
        )
        # The same check, and the same message, as a filter built in Python.
        with pytest.raises(ValueError, match="^EntityFilter: kind must be one of"):
            entity_filter_from_fields(kind="bicycle")
        assert entity_filter_from_fields(kind=" Pedestrian ").kind is (
            RoadUserKind.PEDESTRIAN
        )


class TestEntityCountCondition:
    def test_at_least_one_by_default(self) -> None:
        ahead = EntityCountCondition(
            EntityFilter(min_ahead_m=0.0, max_ahead_m=25.0, kind=RoadUserKind.VEHICLE),
            label="vehicle_ahead",
        )
        result = ahead.check(WORLD, 1.0)
        assert result is not None and result.passed
        assert "npc1" in result.message and "background7" in result.message
        assert ahead.matched == ["npc1", "background7"]

    def test_reset_forgets_the_last_run_s_matches(self) -> None:
        """The next run has taken none yet (#3184)."""
        ahead = EntityCountCondition(
            EntityFilter(min_ahead_m=0.0, max_ahead_m=25.0, kind=RoadUserKind.VEHICLE),
            label="vehicle_ahead",
        )
        assert ahead.check(WORLD, 1.0) is not None
        ahead.reset()
        assert ahead.matched == []
        assert ahead.get_details()["matched"] == []

    def test_none_is_a_count_too(self) -> None:
        clear = EntityCountCondition(
            EntityFilter(kind=RoadUserKind.PEDESTRIAN, max_distance_m=10.0),
            ComparisonRule.EQUAL_TO,
            0,
            label="no_pedestrian_near",
        )
        assert clear.check(WORLD, 0.0) is not None
        crowded = EntityCountCondition(
            EntityFilter(), ComparisonRule.GREATER_THAN, 4, label="crowd"
        )
        assert crowded.check(WORLD, 0.0) is None

    def test_a_hidden_reference_is_like_a_missing_one(self) -> None:
        hidden_ped = _Actor(10, "walker.pedestrian.0001", "Ped", 100.0, 0.0, z=-500.0)
        shown_ped = _Actor(10, "walker.pedestrian.0001", "Ped", 100.0, 0.0)
        car = _Actor(11, "vehicle.lincoln.mkz", "npc9", 105.0, 0.5)
        # On the ground plane: the 500 m under the road do not keep it out.
        near_ped = EntityFilter(
            reference="Ped",
            kind=RoadUserKind.VEHICLE,
            min_ahead_m=0.0,
            max_ahead_m=10.0,
            min_left_m=-2.0,
            max_left_m=2.0,
        )
        vehicle_near_ped = EntityCountCondition(near_ped, label="vehicle_near_ped")
        # Not passing early, around the spot where it will appear.
        assert vehicle_near_ped.check(_world(hidden_ped, car, EGO), 1.0) is None
        assert vehicle_near_ped.matched == []
        # Nor does "none near it": pending while it is hidden, as while it is
        # missing -- not "0 of ..., equal to 0" (#2833).
        none_near = EntityCountCondition(
            near_ped, ComparisonRule.EQUAL_TO, 0, label="no_vehicle_near_ped"
        )
        assert none_near.check(_world(car, EGO), 1.0) is None
        assert none_near.check(_world(hidden_ped, car, EGO), 1.0) is None
        # Shown, it counts the vehicle beside it.
        shown = vehicle_near_ped.check(_world(shown_ped, car, EGO), 2.0)
        assert shown is not None and shown.passed
        assert vehicle_near_ped.matched == ["npc9"]
        assert none_near.check(_world(shown_ped, car, EGO), 2.0) is None

    @pytest.mark.parametrize(
        ("rule", "count"),
        [
            (ComparisonRule.EQUAL_TO, 0),
            (ComparisonRule.LESS_THAN, 1),
            (ComparisonRule.LESS_THAN_OR_EQUAL, 0),
            (ComparisonRule.GREATER_THAN_OR_EQUAL, 0),
        ],
    )
    @pytest.mark.parametrize("reference", ["ped", "nobody"])
    def test_without_its_reference_a_relative_count_is_pending(
        self, rule: ComparisonRule, count: int, reference: str
    ) -> None:
        # #2833: a hidden walker with a vehicle 3 m away, and a reference no
        # actor is called (a typo): "no vehicle within 10 m" must not hold.
        hidden_ped = _Actor(10, "walker.pedestrian.0001", "ped", 0.0, 0.0, z=-500.0)
        car = _Actor(11, "vehicle.lincoln.mkz", "npc9", 3.0, 0.0)
        clear = EntityCountCondition(
            EntityFilter(reference=reference, max_distance_m=10.0),
            rule,
            count,
            label="crossing_clear",
        )
        assert clear.check(_world(hidden_ped, car, EGO), 1.0) is None
        assert clear.matched == []
        # A filter with no relative bound does not need the reference.
        anyone = EntityCountCondition(
            EntityFilter(reference=reference, kind=RoadUserKind.VEHICLE),
            ComparisonRule.EQUAL_TO,
            2,
            label="vehicles",
        )
        assert anyone.check(_world(hidden_ped, car, EGO), 1.0) is not None

    def test_a_negative_count_is_refused(self) -> None:
        with pytest.raises(ValueError, match="count"):
            EntityCountCondition(EntityFilter(), count=-1, label="x")

    @pytest.mark.parametrize("count", [0.5, 1.9, True, False, math.nan, math.inf, "2"])
    def test_a_count_that_is_not_a_whole_number_is_refused(self, count: Any) -> None:
        # int() would compare against 0.5 as 0, so ">= 0.5" always held (#1474).
        with pytest.raises(ValueError, match="count"):
            EntityCountCondition(EntityFilter(), count=count, label="x")

    @pytest.mark.parametrize(
        "count", [10**400, -(10**400), 10**5000], ids=["huge", "-huge", "unshowable"]
    )
    def test_a_count_too_large_for_a_float_is_refused(self, count: int) -> None:
        # float() raised a bare OverflowError (#4572); infinity is refused.
        with pytest.raises(ValueError, match="count must be finite"):
            EntityCountCondition(EntityFilter(), count=count, label="x")

    def test_a_whole_float_count_is_read_as_an_int(self) -> None:
        whole: Any = 2.0
        condition = EntityCountCondition(EntityFilter(), count=whole, label="x")
        count = condition.get_details()["count"]
        assert count == 2 and type(count) is int


class TestNamesMatchTheSpawnedRoleName:
    """#2717: a pattern matches the role name an actor was spawned under as
    well as the canonical one, so the ego spawned as ``hero`` is ``hero``."""

    HERO = _Actor(11, "vehicle.mini.cooper", "hero", 0.0, 0.0)
    NPC = _Actor(12, "vehicle.lincoln.mkz", "npc1", 20.0, 0.0)

    @pytest.mark.parametrize("pattern", ["hero", "h*", "Ego", "E?o"])
    def test_the_ego_spawned_as_hero_is_taken_by_either_name(
        self, pattern: str
    ) -> None:
        world = _world(self.HERO, self.NPC)
        entities = EntityFilter(names=(pattern,), reference="npc1")
        assert _names(entities, world) == ["Ego"]

    def test_a_pattern_matching_neither_takes_nothing(self) -> None:
        world = _world(self.HERO, self.NPC)
        assert _names(EntityFilter(names=("ego",), reference="npc1"), world) == []

    def test_the_reference_is_still_left_out(self) -> None:
        world = _world(self.HERO, self.NPC)
        assert _names(EntityFilter(names=("hero", "npc*")), world) == ["npc1"]


class TestRoleNamesReadOnce:
    """#2336: ``actor.attributes`` builds a dict through the FFI on every
    read, so a role name is read once an actor, for the world's episode."""

    @pytest.fixture
    def reads(self, monkeypatch: pytest.MonkeyPatch) -> list[int]:
        from autoware_carla_scenario import entity_role

        read: list[int] = []
        original = entity_role._role_name

        def counting(actor: Any) -> Any:
            read.append(int(actor.id))
            return original(actor)

        monkeypatch.setattr(entity_role, "_role_name", counting)
        return read

    def test_each_actor_s_role_name_is_read_once(self, reads: list[int]) -> None:
        world = _world(EGO, AHEAD, BEHIND, LEFT, WALKER, HIDDEN, NAMELESS, SENSOR)
        expected = ["npc1", "background4", "background7", "pedestrian1"]
        for _tick in range(3):
            assert _names(EntityFilter(), world) == expected
            assert _names(EntityFilter(names=("npc*",)), world) == ["npc1"]
        # Once each road user (a sensor is never named), though the
        # reference is looked for and each one named on every select.
        assert sorted(reads) == [1, 2, 3, 4, 5, 6, 7]

    def test_an_id_used_again_in_another_world_is_read_again(
        self, reads: list[int]
    ) -> None:
        first = _world(EGO, _Actor(2, "vehicle.lincoln.mkz", "npc1", 20.0, 0.0))
        assert _names(EntityFilter(), first) == ["npc1"]
        second = _world(EGO, _Actor(2, "vehicle.lincoln.mkz", "npc5", 20.0, 0.0))
        assert _names(EntityFilter(), second) == ["npc5"]

    def test_an_id_used_again_in_another_episode_is_read_again(
        self, reads: list[int]
    ) -> None:
        actors = [EGO, _Actor(2, "vehicle.lincoln.mkz", "npc1", 20.0, 0.0)]
        world = SimpleNamespace(id=1, get_actors=lambda: list(actors))
        assert _names(EntityFilter(), world) == ["npc1"]
        # The world loaded again: a new episode, its ids its own.
        world.id = 2
        actors[1] = _Actor(2, "vehicle.lincoln.mkz", "npc5", 20.0, 0.0)
        assert _names(EntityFilter(), world) == ["npc5"]


class TestAMisspelledReferenceIsRefused:
    @pytest.mark.parametrize("type_id", ["entity_count", "adversity_active"])
    def test_a_document_names_a_declared_reference(self, type_id: str) -> None:
        # The run-time count is only pending under a typo (#2833); a scenario
        # document refuses the typo outright, as every entity field.
        from autoware_carla_scenario.authoring import validator
        from autoware_carla_scenario.authoring.registry import get_condition_spec

        spec = get_condition_spec(type_id)
        assert spec is not None
        (reference,) = [f for f in spec.fields if f.name == "reference"]
        refs = validator._Refs(entities={"ped"}, actions=set(), entity_kinds={})
        out = validator._Collector()
        validator._check_field(out, "c", reference, {"reference": "pedd"}, refs, None)
        assert [issue.message for issue in out.issues] == [
            "Relative to references unknown entity 'pedd'."
        ]
        out = validator._Collector()
        validator._check_field(out, "c", reference, {"reference": "ped"}, refs, None)
        assert out.issues == []


class TestEntityFilterFields:
    """What the fields take when the filter is built in Python (#3293)."""

    def test_a_string_of_names_is_one_pattern(self) -> None:
        # Iterated, "npc*" was n, p, c and *, which took every road user.
        assert _names(EntityFilter(names="npc*")) == ["npc1"]  # type: ignore[arg-type]
        assert EntityFilter(names="npc1").names == ("npc1",)  # type: ignore[arg-type]

    def test_a_list_of_names_is_kept_as_a_tuple(self) -> None:
        assert EntityFilter(names=["npc1", "pedestrian1"]).names == (  # type: ignore[arg-type]
            "npc1",
            "pedestrian1",
        )

    @pytest.mark.parametrize(
        "names", [("npc1", ""), ("npc1", 3), (None,), 5, b"npc", ("  ",)]
    )
    def test_a_name_that_is_no_pattern_is_refused(self, names: Any) -> None:
        with pytest.raises(ValueError, match="EntityFilter"):
            EntityFilter(names=names)

    def test_a_bare_lanelet_id_is_the_one_lanelet(self) -> None:
        assert EntityFilter(lanelet_ids=34500).lanelet_ids == (34500,)  # type: ignore[arg-type]
        assert EntityFilter(lanelet_ids=[1, 2.0]).lanelet_ids == (1, 2)  # type: ignore[arg-type]
        assert EntityFilter(lanelet_ids=np.array(7)).lanelet_ids == (7,)  # type: ignore[arg-type]

    @pytest.mark.parametrize("ids", [(True,), (1.5,), ("12",), "12", None])
    def test_a_lanelet_id_that_is_no_whole_number_is_refused(self, ids: Any) -> None:
        with pytest.raises(ValueError, match="lanelet_ids"):
            EntityFilter(lanelet_ids=ids)

    def test_from_fields_takes_lanelet_ids_as_the_filter_does(self) -> None:
        # The loop of int() failed on a bare id with a TypeError (#3765).
        assert entity_filter_from_fields(lanelet_ids=587).lanelet_ids == (587,)
        assert entity_filter_from_fields(lanelet_ids=[1, 2.0]).lanelet_ids == (1, 2)  # type: ignore[list-item]
        assert entity_filter_from_fields(lanelet_ids=None).lanelet_ids == ()
        assert entity_filter_from_fields(lanelet_ids=[]).lanelet_ids == ()

    @pytest.mark.parametrize("ids", [[587.5], [True], True, ["12"], "12", [None]])
    def test_from_fields_refuses_a_lanelet_id_that_is_no_whole_number(
        self, ids: Any
    ) -> None:
        # int() read 587.5 as 587 and True as 1 (#3765).
        with pytest.raises(ValueError, match="lanelet_ids"):
            entity_filter_from_fields(lanelet_ids=ids)

    @pytest.mark.parametrize(
        ("name", "kind", "taken", "said"),
        [
            ("VEHICLE", RoadUserKind.VEHICLE, ["npc1"], "vehicles"),
            ("vehicle", RoadUserKind.VEHICLE, ["npc1"], "vehicles"),
            ("Pedestrian", RoadUserKind.PEDESTRIAN, ["pedestrian1"], "pedestrians"),
            (" any ", RoadUserKind.ANY, ["npc1", "pedestrian1"], "entities"),
        ],
    )
    def test_a_kind_is_read_by_its_name_in_any_case(
        self, name: str, kind: RoadUserKind, taken: list[str], said: str
    ) -> None:
        # As text it matched neither kind, and took every road user (#3748).
        pair = ("npc1", "pedestrian1")
        built = EntityFilter(names=pair, kind=name)  # type: ignore[arg-type]
        assert built.kind is kind
        assert built == EntityFilter(names=pair, kind=kind)
        assert _names(built) == taken
        assert built.describe().startswith(said + " ")

    def test_a_kind_given_as_a_member_or_none(self) -> None:
        assert EntityFilter().kind is RoadUserKind.ANY
        assert EntityFilter(kind=RoadUserKind.VEHICLE).kind is RoadUserKind.VEHICLE
        assert EntityFilter(kind=None).kind is RoadUserKind.ANY  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "kind", ["PEDESTRAIN", "bicycle", "", "vehicles", 0, 1, True, "ANY_VEHICLE"]
    )
    def test_a_kind_that_names_no_member_is_refused(self, kind: Any) -> None:
        with pytest.raises(
            ValueError, match=r"^EntityFilter: kind must be one of RoadUserKind's"
        ):
            EntityFilter(kind=kind)

    def test_a_count_of_a_misspelt_kind_is_refused(self) -> None:
        # "a pedestrian within 20 m" counted the vehicles too (#3748).
        with pytest.raises(ValueError, match="EntityFilter: kind"):
            EntityCountCondition(
                EntityFilter(kind="PEDESTRAIN", max_distance_m=20.0),  # type: ignore[arg-type]
                label="c",
            )
