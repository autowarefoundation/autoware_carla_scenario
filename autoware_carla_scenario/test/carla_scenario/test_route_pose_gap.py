"""A route pose placed by the gap between two boxes along the route (``gap=``).

``trajectory.gap``: the ``gap`` and ``ref`` keys of a ``lane``, ``opposite``
and ``roadside`` route vertex, read and written as text; refused on the kinds
not placed at a route s; settled into a ``ds`` from two bounding boxes (ahead,
behind, a walker's, the box's centre off its origin); and settled by a spawn
for the box of the actor it brings in.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario import SpawnAction
from autoware_carla_scenario.actions import spawn as spawn_module
from autoware_carla_scenario.authoring.compiler import _resolve_entity_refs
from autoware_carla_scenario.authoring.registry import FieldSpec
from autoware_carla_scenario.route.positions import resolve_route_pose
from autoware_carla_scenario.trajectory import gap as gap_module
from autoware_carla_scenario.trajectory.authoring import (
    format_route_vertices,
    parse_route_vertices,
    route_pose,
)
from autoware_carla_scenario.trajectory.gap import (
    POINT_BOX,
    Box,
    Reach,
    gap_origin_shift,
    settle_gap,
    settle_gap_in_run,
)
from autoware_carla_scenario.trajectory.model import (
    RouteLanePose,
    RouteOppositePose,
    RouteRoadsidePose,
)

#: A car 4.8 m x 2.0 m, its box centred on its origin.
CAR = Box(2.4, 1.0)
#: A bus 10.55 m x 2.5 m.
BUS = Box(5.275, 1.25)
#: A walker 0.375 m x 0.375 m (CARLA's half extents are 0.1875 m).
WALKER = Box(0.1875, 0.1875)


class TestParsing:
    def test_lane_reads_gap_and_ref(self) -> None:
        (row,) = parse_route_vertices(
            "lane anchor=start ds=20 gap=-5 ref=lead d_lane=1"
        )
        assert row["gap"] == -5.0
        assert row["ref"] == "lead"
        pose = route_pose(row)
        assert isinstance(pose, RouteLanePose)
        assert pose.gap == -5.0 and pose.ref == "lead" and pose.ds == 20.0

    def test_opposite_and_roadside_take_a_gap(self) -> None:
        rows = parse_route_vertices(
            "opposite gap=30 lane=1\nroadside gap=3 side=kerb yaw=1.5708"
        )
        assert isinstance(route_pose(rows[0]), RouteOppositePose)
        assert route_pose(rows[0]).gap == 30.0
        assert isinstance(route_pose(rows[1]), RouteRoadsidePose)
        assert route_pose(rows[1]).gap == 3.0

    def test_left_out_they_are_none(self) -> None:
        (row,) = parse_route_vertices("lane ds=10")
        assert row["gap"] is None and row["ref"] is None
        assert route_pose(row) == RouteLanePose(ds=10.0)

    def test_written_back_as_read(self) -> None:
        text = "lane ds=20 d_lane=1 anchor=start gap=-5 ref=lead"
        assert format_route_vertices(parse_route_vertices(text)) == text
        assert format_route_vertices(parse_route_vertices("lane ds=3")) == "lane ds=3"

    @pytest.mark.parametrize(
        "text",
        [
            "crossing junction=0 approach=left distance=-20 gap=3",
            "crosswalk junction=0 leg=exit gap=3",
            "crossing junction=0 approach=left ref=lead",
        ],
    )
    def test_crossing_and_crosswalk_refuse_it(self, text: str) -> None:
        with pytest.raises(ValueError, match="takes no gap"):
            parse_route_vertices(text)

    def test_ref_needs_a_gap(self) -> None:
        with pytest.raises(ValueError, match="takes a gap"):
            parse_route_vertices("lane ds=3 ref=lead")

    def test_a_gap_is_finite(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            RouteLanePose(gap=math.inf)

    def test_the_compiler_turns_ref_into_a_role(self) -> None:
        spec = FieldSpec(name="route_pose", label="Route pose", kind="route_trajectory")
        params = {"route_pose": parse_route_vertices("lane gap=8 ref=lead")}
        out = _resolve_entity_refs((spec,), params, {"lead": "npc1", "ego": "ego"})
        assert out["route_pose"][0]["ref"] == "npc1"


class TestBoxReach:
    def test_along_the_route(self) -> None:
        assert CAR.reach() == Reach(front=2.4, rear=2.4)

    def test_its_centre_off_the_origin(self) -> None:
        # A box centred 1.3 m ahead of its origin (a rear-axle origin).
        reach = Box(2.4, 1.0, centre_x=1.3).reach()
        assert reach.front == pytest.approx(3.7)
        assert reach.rear == pytest.approx(1.1)

    def test_turned_across_the_route(self) -> None:
        reach = Box(2.4, 1.0, centre_x=1.3).reach(math.pi / 2.0)
        assert reach.front == pytest.approx(1.0)
        assert reach.rear == pytest.approx(1.0)

    def test_turned_half_round(self) -> None:
        reach = Box(2.4, 1.0, centre_x=1.3).reach(math.pi)
        assert reach.front == pytest.approx(1.1)
        assert reach.rear == pytest.approx(3.7)


class TestSettle:
    def test_ahead_front_to_rear(self) -> None:
        pose = settle_gap(RouteLanePose(anchor="start", ds=20.0, gap=10.0), CAR, CAR)
        assert pose.ds == pytest.approx(20.0 + 2.4 + 10.0 + 2.4)
        assert pose.gap is None and pose.ref is None and pose.anchor == "start"

    def test_ahead_with_a_longer_box(self) -> None:
        pose = settle_gap(RouteLanePose(anchor="start", ds=20.0, gap=1.5), BUS, CAR)
        assert pose.ds == pytest.approx(20.0 + 2.4 + 1.5 + 5.275)

    def test_behind_rear_to_front(self) -> None:
        pose = settle_gap(RouteLanePose(ds=0.0, gap=-15.0, d_lane=1), BUS, CAR)
        assert pose.ds == pytest.approx(-(2.4 + 15.0 + 5.275))
        assert isinstance(pose, RouteLanePose) and pose.d_lane == 1

    def test_the_gap_between_the_boxes_is_the_gap(self) -> None:
        """Whatever the boxes and their centres, the placed box is gap
        metres from the reference's along the route."""
        ref = Box(2.3, 1.0, centre_x=1.4)
        placed = Box(5.0, 1.2, centre_x=-0.6)
        for gap in (0.0, 2.5, 12.0, -0.5, -7.0):
            ds = settle_gap(RouteLanePose(gap=gap), placed, ref).ds
            ref_front, ref_rear = 1.4 + 2.3, 1.4 - 2.3
            front, rear = ds - 0.6 + 5.0, ds - 0.6 - 5.0
            if gap >= 0.0:
                assert rear - ref_front == pytest.approx(gap)
            else:
                assert front - ref_rear == pytest.approx(gap)

    def test_a_walker_at_the_roadside(self) -> None:
        pose = settle_gap(
            RouteRoadsidePose(anchor="start", ds=20.0, gap=3.0, side="kerb"),
            WALKER,
            CAR,
        )
        assert isinstance(pose, RouteRoadsidePose)
        assert pose.ds == pytest.approx(20.0 + 2.4 + 3.0 + 0.1875)
        assert pose.side == "kerb"

    def test_a_walker_turned_across_reaches_by_its_half_width(self) -> None:
        walker = Box(0.25, 0.4)
        pose = settle_gap(
            RouteRoadsidePose(ds=0.0, gap=3.0, yaw=math.pi / 2.0), walker, CAR
        )
        assert pose.ds == pytest.approx(2.4 + 3.0 + 0.4)

    def test_on_the_opposite_road_its_front_faces_the_reference(self) -> None:
        # Its box centred 1 m ahead of its origin; facing back, that is
        # towards the reference, so its origin is 3.4 m beyond its near end
        # (its front).
        placed = Box(2.4, 1.0, centre_x=1.0)
        pose = settle_gap(RouteOppositePose(gap=30.0), placed, CAR)
        assert pose.ds == pytest.approx(2.4 + 30.0 + (2.4 + 1.0))

    def test_against_another_entity_without_an_anchor(self) -> None:
        # The lead is 25 m ahead of the ego's origin: the pose, counted from
        # the ego, is 25 m further on.
        pose = settle_gap(RouteLanePose(gap=8.0, ref="npc1"), BUS, CAR, 25.0)
        assert pose.ds == pytest.approx(25.0 + 2.4 + 8.0 + 5.275)
        assert pose.ref is None

    def test_a_point(self) -> None:
        pose = settle_gap(RouteLanePose(gap=-4.0), POINT_BOX, CAR)
        assert pose.ds == pytest.approx(-6.4)

    def test_a_pose_without_a_gap_is_as_it_is(self) -> None:
        pose = RouteLanePose(ds=7.0)
        assert settle_gap(pose, BUS, CAR) is pose

    def test_shift(self) -> None:
        assert gap_origin_shift(0.0, Reach(1.0, 2.0), Reach(3.0, 4.0)) == 5.0
        assert gap_origin_shift(-1.0, Reach(1.0, 2.0), Reach(3.0, 4.0)) == -6.0


def test_an_unsettled_gap_is_refused_where_it_is_placed() -> None:
    with pytest.raises(ValueError, match="gap"):
        resolve_route_pose(RouteLanePose(gap=3.0), None, 0.0)  # type: ignore[arg-type]


class TestInRun:
    def test_the_references_box_and_where_it_is(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        boxes = {"Ego": CAR, "npc1": BUS}
        monkeypatch.setattr(
            gap_module, "entity_box", lambda name, world=None: boxes[name]
        )
        from autoware_carla_scenario.conditions import route_progress

        monkeypatch.setattr(
            route_progress, "route_s_of_carla_point", lambda x, y, near=None: (x, 0.0)
        )
        # Stand-ins for CarlaWorldPose: only x and y are read.
        poses: dict[str, Any] = {
            "Ego": SimpleNamespace(x=10.0, y=0.0),
            "npc1": SimpleNamespace(x=40.0, y=0.0),
        }
        pose = settle_gap_in_run(
            RouteLanePose(gap=5.0, ref="npc1"), lambda name: poses[str(name)], CAR
        )
        assert pose.ds == pytest.approx(30.0 + 5.275 + 5.0 + 2.4)
        # The ego by default: no lookup of where it is.
        pose = settle_gap_in_run(RouteLanePose(gap=5.0), None, BUS)
        assert pose.ds == pytest.approx(2.4 + 5.0 + 5.275)

    def test_any_other_position_is_as_it_is(self) -> None:
        pose = RouteLanePose(ds=3.0)
        assert settle_gap_in_run(pose, None) is pose

    def test_entity_box_of_an_actor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from autoware_carla_scenario.actions import _trajectory_run

        actor = SimpleNamespace(
            bounding_box=SimpleNamespace(
                extent=SimpleNamespace(x=5.0, y=1.25, z=1.6),
                location=SimpleNamespace(x=0.4, y=0.0, z=1.6),
            )
        )
        monkeypatch.setattr(_trajectory_run, "_entity_actor", lambda name: actor)
        assert gap_module.entity_box("npc1") == Box(5.0, 1.25, 0.4, 0.0)

    def test_entity_box_unknown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from autoware_carla_scenario.actions import _trajectory_run

        monkeypatch.setattr(_trajectory_run, "_entity_actor", lambda name: None)
        with pytest.raises(ValueError, match="box"):
            gap_module.entity_box("nobody")


class _World:
    """A world with no road users: every place is clear."""

    id = 428801
    frame = 1

    def get_snapshot(self) -> list[Any]:
        return []

    def get_actors(self) -> list[Any]:
        return []

    def get_actor(self, actor_id: int) -> None:
        return None


@pytest.mark.parametrize(
    ("pose", "box", "ds"),
    [
        (
            RouteLanePose(anchor="start", ds=20.0, gap=10.0),
            BUS,
            20.0 + 2.4 + 10.0 + 5.275,
        ),
        (
            RouteLanePose(anchor="start", ds=20.0, gap=-10.0),
            CAR,
            20.0 - 2.4 - 10.0 - 2.4,
        ),
        (
            RouteRoadsidePose(anchor="start", ds=20.0, gap=3.0, side="kerb"),
            WALKER,
            20.0 + 2.4 + 3.0 + 0.1875,
        ),
    ],
)
def test_a_spawn_settles_the_gap_for_its_own_box(
    monkeypatch: pytest.MonkeyPatch, pose: Any, box: Box, ds: float
) -> None:
    resolved: list[Any] = []

    def resolve(
        position: Any, reference: Any = None
    ) -> tuple[float, float, float, float]:
        resolved.append(position)
        return (0.0, 0.0, 0.0, 0.0)

    monkeypatch.setattr(spawn_module, "resolve_along_lane", resolve)
    monkeypatch.setattr(spawn_module, "resolve_position", resolve)
    monkeypatch.setattr(gap_module, "entity_box", lambda name, world=None: CAR)
    spawn = SpawnAction("target", position=pose, shift_max=0.0)
    world: Any = _World()
    assert (
        spawn._place(world, -1, 2.0 * box.extent_x, 2.0 * box.extent_y, box) is not None
    )
    (given,) = resolved
    assert given.gap is None
    assert given.ds == pytest.approx(ds)


def test_a_spawn_without_a_box_refuses_a_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prop's box is not known before it is put: no place, said."""
    monkeypatch.setattr(gap_module, "entity_box", lambda name, world=None: CAR)
    spawn = SpawnAction("target", position=RouteLanePose(gap=3.0), shift_max=0.0)
    world: Any = _World()
    assert spawn._place(world, -1, 1.0, 1.0) is None


# ---------------------------------------------------------------------------
# The validator
# ---------------------------------------------------------------------------


def _validated(pose: str, card: str = "spawn") -> list[str]:
    """The errors of the left-turn document with the oncoming car's Spawn
    card (or a construction zone) placed at *pose*."""
    import copy

    import yaml

    from autoware_carla_scenario.authoring.models import ScenarioDocument
    from autoware_carla_scenario.authoring.validator import validate_document

    from .test_route_authoring import LOGICAL

    raw = copy.deepcopy(yaml.safe_load(LOGICAL))
    for action in raw["actions"]:
        if action["id"] == "oncoming_enters":
            action["params"]["route_pose"] = pose
    if card == "zone":
        raw["actions"].append(
            {
                "id": "works",
                "type": "construction_zone",
                "params": {
                    "lanelet_id": 0,
                    "route_pose": pose,
                    "start_s": 0,
                    "end_s": 40,
                },
            }
        )
    document = ScenarioDocument.model_validate(raw)
    return [
        i.message for i in validate_document(document).issues if i.severity == "error"
    ]


class TestValidator:
    def test_a_spawn_takes_a_gap_and_a_ref(self) -> None:
        assert _validated("lane anchor=start ds=10 gap=-5") == []
        assert _validated("lane gap=8 ref=walker") == []

    def test_a_ref_names_an_entity(self) -> None:
        (error,) = _validated("lane gap=8 ref=nobody")
        assert "names no entity" in error

    def test_a_ref_is_another_entity(self) -> None:
        (error,) = _validated("lane gap=8 ref=oncoming")
        assert "the entity placed here" in error

    def test_a_construction_zone_takes_none(self) -> None:
        errors = _validated("lane anchor=start ds=10 gap=3", card="zone")
        assert any("this card does not" in e for e in errors), errors


def test_a_card_this_case_leaves_out_is_not_refused_for_its_kind() -> None:
    """An entity whose kind each case chooses: the default case's kind (a
    prop) refuses a gap only on a card that case builds; a card left out
    (``enabled`` false) is written for the cases of another kind."""
    from autoware_carla_scenario.authoring.validator import _gap_problem

    row = {"gap": 5.0}
    kinds = {"obstacle": "prop", "Ego": "ego"}
    assert "prop 'obstacle'" in str(_gap_problem(row, "obstacle", kinds))
    assert _gap_problem(row, "obstacle", kinds, built=False) is None
    # Its ref is still checked.
    bad = {"gap": 5.0, "ref": "nobody"}
    assert "names no entity" in str(_gap_problem(bad, "obstacle", kinds, built=False))


class TestDisabledRef:
    """A vertex's ``ref=`` naming an entity some cases leave out is warned of,
    as any other reference to it is: in those cases the gap has no box to be
    measured from, and what it places is never put (#4411)."""

    WARNING = "This names 'walker', which is disabled in some cases"

    @staticmethod
    def _issues(
        enabled: Any,
        *,
        spawn: Any = None,
        routing: Any = None,
        place: Any = None,
        place_entity: str = "ego",
    ) -> tuple[list[str], list[tuple[str, str]]]:
        """The errors and the ``(path, message)`` warnings of the left-turn
        document with ``walker`` switched by *enabled* and the oncoming car's
        Spawn card (*spawn*), its Set Goal card (*routing*) or a pass
        condition's place (*place*, measured to *place_entity*) given those
        route vertices.  The parameters ``g`` and ``x`` are there for them
        to sweep."""
        import copy

        import yaml

        from autoware_carla_scenario.authoring.models import ScenarioDocument
        from autoware_carla_scenario.authoring.validator import validate_document

        from .test_route_authoring import LOGICAL

        raw = copy.deepcopy(yaml.safe_load(LOGICAL))
        raw["parameters"] = [
            {"name": "crossing", "default": 1, "min": 0, "max": 1},
            {"name": "g", "default": 8, "min": 4, "max": 12},
            {"name": "x", "default": 40, "min": 30, "max": 50},
        ]
        raw["sweep"] = {
            "constraints": {"crossing": [{"type": "values", "values": [0, 1]}]}
        }
        raw["entities"][2]["enabled"] = enabled
        for action in raw["actions"]:
            if action["id"] == "oncoming_enters" and spawn is not None:
                action["params"]["route_pose"] = spawn
            if action["id"] == "oncoming_drive" and routing is not None:
                action["params"]["route_vertices"] = routing
        if place is not None:
            raw["assertions"]["pass"].append(
                {
                    "type": "distance",
                    "params": {
                        "entity": place_entity,
                        "route_pose": place,
                        "rule": "less_than",
                        "distance": 30.0,
                    },
                }
            )
        report = validate_document(ScenarioDocument.model_validate(raw))
        return (
            [i.message for i in report.errors],
            [(i.path, i.message) for i in report.warnings],
        )

    def _disabled_warnings(self, warnings: list[tuple[str, str]]) -> list[str]:
        return [path for path, message in warnings if self.WARNING in message]

    @pytest.mark.parametrize("enabled", [False, "${crossing == 1}"])
    def test_a_spawn_route_pose(self, enabled: Any) -> None:
        errors, warnings = self._issues(enabled, spawn="lane gap=8 ref=walker")
        assert errors == []
        assert self._disabled_warnings(warnings) == ["actions[3].route_pose"]

    @pytest.mark.parametrize("enabled", [False, "${crossing == 1}"])
    def test_set_goal_route_vertices(self, enabled: Any) -> None:
        errors, warnings = self._issues(
            enabled,
            routing=[
                {"kind": "lane", "gap": 8, "ref": "walker"},
                {"kind": "lane", "ds": 40},
            ],
        )
        assert errors == []
        assert self._disabled_warnings(warnings) == ["actions[0].route_vertices"]

    def test_a_conditions_place(self) -> None:
        errors, warnings = self._issues(False, place="lane gap=8 ref=walker")
        assert errors == []
        assert self._disabled_warnings(warnings) == ["assertions.pass[1]"]

    def test_none_for_an_entity_always_enabled(self) -> None:
        errors, warnings = self._issues(
            True,
            spawn="lane gap=8 ref=walker",
            routing="lane gap=8 ref=walker\nlane ds=40",
            place="lane gap=8 ref=walker",
        )
        assert errors == []
        assert self._disabled_warnings(warnings) == []

    @pytest.mark.parametrize(
        "value",
        [
            "lane gap=x ref=walker",
            "lane gap",
            5,
            {"kind": "lane"},
            [1, "lane"],
            [{"kind": "lane", "ref": ["walker"]}],
        ],
    )
    def test_a_malformed_value_is_skipped(self, value: Any) -> None:
        errors, warnings = self._issues(False, spawn=value)
        assert errors, "a malformed route pose is refused against its field"
        # The ref of a row that still reads as key=value pairs is warned of.
        expected = ["actions[3].route_pose"] if value == "lane gap=x ref=walker" else []
        assert self._disabled_warnings(warnings) == expected

    @pytest.mark.parametrize(
        "spawn",
        [
            "lane gap=${g} ref=walker",
            [{"kind": "lane", "gap": "${g}", "ref": "walker"}],
        ],
    )
    def test_an_expression_in_the_row_hides_no_ref(self, spawn: Any) -> None:
        errors, warnings = self._issues(False, spawn=spawn)
        assert errors == []
        assert self._disabled_warnings(warnings) == ["actions[3].route_pose"]

    def test_an_expression_in_another_row_hides_no_ref(self) -> None:
        errors, warnings = self._issues(
            False, routing="lane gap=8 ref=walker\nlane ds=${x}"
        )
        assert errors == []
        assert self._disabled_warnings(warnings) == ["actions[0].route_vertices"]

    def test_a_ref_that_is_an_expression_is_skipped(self) -> None:
        from autoware_carla_scenario.authoring.validator import _route_vertex_refs

        assert _route_vertex_refs("lane gap=8 ref=${who}") == []
        assert _route_vertex_refs([{"kind": "lane", "ref": "${who}"}]) == []
        assert _route_vertex_refs("lane gap=8 ref=walker\nlane ref=walker") == [
            "walker"
        ]

    @pytest.mark.parametrize(
        "spawn",
        [
            "lane ds=${x * 2} gap=8 ref=walker",
            "lane gap=${g / 2 * 2} ref=walker",
            "lane gap=${max(g, 4)} ref=walker",
        ],
    )
    def test_a_spaced_expression_in_the_row_hides_no_ref(self, spawn: Any) -> None:
        errors, warnings = self._issues(False, spawn=spawn)
        assert errors == []
        assert self._disabled_warnings(warnings) == ["actions[3].route_pose"]

    def test_a_spaced_expression_in_a_set_goal_row_hides_no_ref(self) -> None:
        errors, warnings = self._issues(
            False, routing="lane ds=0\nlane ds=${x / 2 + 5} gap=8 ref=walker"
        )
        assert errors == []
        assert self._disabled_warnings(warnings) == ["actions[0].route_vertices"]

    def test_a_list_of_text_rows(self) -> None:
        errors, warnings = self._issues(
            False, routing=["lane gap=8 ref=walker", "lane ds=40"]
        )
        assert errors == []
        assert self._disabled_warnings(warnings) == ["actions[0].route_vertices"]

    def test_a_spaced_ref_expression_is_skipped(self) -> None:
        from autoware_carla_scenario.authoring.validator import _route_vertex_refs

        assert _route_vertex_refs("lane gap=8 ref=${a + b}") == []
        assert _route_vertex_refs(["lane gap=8 ref=${a + b}"]) == []
        assert _route_vertex_refs("lane gap=8 ref=${a + b}\nlane ref=walker") == [
            "walker"
        ]
        # Only the expression is skipped, not the row's neighbours.
        assert _route_vertex_refs(
            ["lane ref=${a + b} gap=8", "lane ds=${x * 2} ref=walker"]
        ) == ["walker"]

    def test_a_condition_naming_it_twice_is_warned_of_once(self) -> None:
        errors, warnings = self._issues(
            False, place="lane gap=8 ref=walker", place_entity="walker"
        )
        assert errors == []
        assert self._disabled_warnings(warnings) == ["assertions.pass[1]"]
