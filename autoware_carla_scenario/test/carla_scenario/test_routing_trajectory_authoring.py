"""Authoring a *Set Goal* card with written-out waypoints: the text, the checks and what it builds.

The card keeps its path in the document -- map-frame vertices, a route of
lanelets, or vertices relative to an entity's lane -- so these tests follow a card from the editor's form, through the
validator, to the runtime action its builder returns.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml
from fastapi.testclient import TestClient

from autoware_carla_scenario import (
    RoutingAction,
    RoutingMode,
    Lanelet2Pose,
    MapPose,
    ReferenceContext,
    RelativeLanePose,
    TrajectoryTimeCondition,
)
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    Assertions,
    ConditionNode,
    Entity,
    ScenarioDocument,
    SpawnSpec,
    VertexCondition,
)
from autoware_carla_scenario.authoring.persistence import DraftStore
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.editor.app import create_app
from autoware_carla_scenario.trajectory.authoring import (
    authored_place,
    authored_route,
    authored_timing,
    authored_trajectory,
    format_relative_vertices,
    format_route_vertices,
    format_vertices,
    parse_relative_vertices,
    parse_vertices,
    relative_trajectory_summary,
    trajectory_summary,
)

_ROWS = [[100.0, 200.0, 0.5], [110.0, 200.0, None], [120.0, 200.0, None]]
#: The times _ROWS's vertices depart at: their waypoint conditions.
_TIMES = [0.0, 1.0, 2.0]


def _timed(times: list[float]) -> list[VertexCondition]:
    """A trajectory_time waypoint condition per vertex."""
    return [
        VertexCondition(
            vertex=index,
            condition=ConditionNode(type="trajectory_time", params={"time": t}),
        )
        for index, t in enumerate(times, start=1)
    ]


def _at(times: list[float]) -> dict[int, TrajectoryTimeCondition]:
    """The runtime's form of :func:`_timed`, for ``authored_trajectory``."""
    return {index: TrajectoryTimeCondition(t) for index, t in enumerate(times)}


def _document(
    params: dict[str, Any],
    *,
    hidden: bool = False,
    kind: Literal["vehicle", "pedestrian"] = "vehicle",
    times: list[float] | None = None,
) -> ScenarioDocument:
    # Timed from when the action starts unless the card says: these cards
    # write their waypoints out (a Set Goal card's own default is none).
    params = {"time_domain": "relative", **params}
    return ScenarioDocument(
        id="s",
        entities=[
            Entity(id="ego", kind="ego", spawn=SpawnSpec(lanelet_id=1)),
            Entity(id="npc1", kind=kind, spawn=SpawnSpec(lanelet_id=2, hidden=hidden)),
        ],
        actions=[
            ActionNode(
                id="a1",
                type="routing",
                actor="npc1",
                params=params,
                advance_conditions=_timed(times or []),
            )
        ],
        assertions=Assertions.model_validate(
            {
                "pass": [
                    ConditionNode(type="elapsed_time", params={"duration_seconds": 5.0})
                ]
            }
        ),
    )


def _messages(document: ScenarioDocument, severity: str = "error") -> list[str]:
    report = validate_document(document)
    issues = report.errors if severity == "error" else report.warnings
    return [issue.message for issue in issues]


# ---------------------------------------------------------------------------
# Vertices as text
# ---------------------------------------------------------------------------


class TestVertexText:
    def test_one_vertex_per_line_with_optional_cells(self) -> None:
        rows = parse_vertices("100, 200, 0.5\n# a comment\n\n110, 200, \n120,200")
        assert rows == [
            (100.0, 200.0, 0.5),
            (110.0, 200.0, None),
            (120.0, 200.0, None),
        ]

    def test_rows_and_mappings_are_read_too(self) -> None:
        assert parse_vertices([[1, 2], {"x": 3, "y": 4}]) == [
            (1.0, 2.0, None),
            (3.0, 4.0, None),
        ]

    def test_a_mapping_with_an_unknown_key_is_refused(self) -> None:
        """#2608: ``z`` was dropped; ``time: null`` is still read as no time."""
        with pytest.raises(ValueError, match=r"^vertex 2: .*not \['z'\]"):
            parse_vertices([[0, 0], {"x": 1, "y": 2, "z": 5.0}])
        assert parse_vertices([{"x": 1, "y": 2, "time": None}]) == [(1.0, 2.0, None)]

    def test_a_time_cell_is_refused_saying_how_to_write_it(self) -> None:
        """Times are waypoint conditions now; a row with one is pointed there."""
        for value in (
            "1, 2\n3, 4, , 5",
            [[1, 2], [3, 4, None, 5]],
            [[1, 2], {"x": 3, "y": 4, "time": 5}],
        ):
            with pytest.raises(
                ValueError, match="vertex 2: a vertex row has no time"
            ) as raised:
                parse_vertices(value)
            assert "type: trajectory_time, params: {time: 5" in str(raised.value)
        # An empty time cell, as old text often had, is just nothing.
        assert parse_vertices([[1, 2, None, None]]) == [(1.0, 2.0, None)]

    def test_a_bad_line_is_named(self) -> None:
        with pytest.raises(ValueError, match="vertex 2"):
            parse_vertices("1, 2\n3, north")
        with pytest.raises(ValueError, match="vertex 1"):
            parse_vertices("1")

    def test_the_text_reads_back_the_same(self) -> None:
        text = format_vertices(_ROWS)
        assert text.splitlines() == ["100, 200, 0.5", "110, 200", "120, 200"]
        assert [list(row) for row in parse_vertices(text)] == _ROWS

    def test_map_coordinates_keep_their_precision(self) -> None:
        text = format_vertices([[81234.567, 50123.125]])
        assert parse_vertices(text) == [(81234.567, 50123.125, None)]

    def test_full_precision_coordinates_read_back_exactly(self) -> None:
        # Saving a card writes its text back: no digit may be lost (#2709).
        rows = [[3712345.678912, 0.1, 0.30000000000000004], [1e-300, 2.5e16]]
        text = format_vertices(rows)
        assert text.splitlines() == [
            "3712345.678912, 0.1, 0.30000000000000004",
            "1e-300, 2.5e+16",
        ]
        assert [list(row) for row in parse_vertices(text)] == [
            rows[0],
            [*rows[1], None],
        ]
        relative = format_relative_vertices([[123456.78901234567, -0.1, 1]])
        assert relative == "123456.78901234567, -0.1, 1"
        assert parse_relative_vertices(relative)[0][:2] == (123456.78901234567, -0.1)

    def test_rows_that_do_not_parse_come_back_as_stored(self) -> None:
        # The inspector shows the error above and the rows to correct (#2709).
        assert format_vertices([[100, 200, None, 0.0], [110, 200, None, 1.0]]) == (
            "100, 200, , 0\n110, 200, , 1"
        )
        assert format_vertices([[100, 200], [110, 200, float("inf")]]) == (
            "100, 200\n110, 200, inf"
        )
        assert format_vertices([{"x": 1, "y": 2, "time": 3}]) == "1, 2, time=3"
        assert format_relative_vertices([[1, 0, 0.5]]) == "1, 0, 0.5"
        assert format_route_vertices([{"kind": "lane", "ds": 1, "bogus": 2}]) == (
            "lane ds=1 bogus=2"
        )

    def test_the_summary(self) -> None:
        assert trajectory_summary(_ROWS) == "3 vertices, 20.0 m"
        assert trajectory_summary(None) == "no vertices"


# ---------------------------------------------------------------------------
# What the builder calls
# ---------------------------------------------------------------------------


class TestFactories:
    def test_vertices_become_map_poses(self) -> None:
        trajectory = authored_trajectory(
            "vertices", vertices=_ROWS, advance=_at(_TIMES)
        )
        first = trajectory.vertices[0]
        assert first.position == MapPose(100.0, 200.0, 0.5)
        assert first.time == 0.0
        assert trajectory.is_timed
        assert not authored_trajectory("vertices", vertices=_ROWS).is_timed

    def test_a_lanelet_path_follows_the_centrelines_at_a_speed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "autoware_carla_scenario.coordinate.transform.lanelet_length",
            lambda lanelet_id: {1: 10.0, 2: 4.0}[lanelet_id],
        )
        trajectory = authored_trajectory(
            "lanelets", lanelet_ids=[1, 2], speed_kmh=36.0, lateral_offset_m=0.5
        )
        positions = [vertex.position for vertex in trajectory.vertices]
        assert positions[0] == Lanelet2Pose(1, 0.0, 0.5)
        assert positions[-1] == Lanelet2Pose(2, 4.0, 0.5)
        # Lanelet 2 starts where lanelet 1 ends: that point is taken once.
        assert Lanelet2Pose(2, 0.0, 0.5) not in positions
        # 14 m at 10 m/s.
        assert trajectory.vertices[-1].time == pytest.approx(1.4)

    def test_a_lanelet_path_without_a_speed_is_untimed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "autoware_carla_scenario.coordinate.transform.lanelet_length",
            lambda lanelet_id: 10.0,
        )
        assert not authored_trajectory(
            "lanelets", lanelet_ids=[1], speed_kmh=0
        ).is_timed

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ("fast", "must be a number, got 'fast'"),
            (math.nan, "must be finite, got nan"),
            (math.inf, "must be finite, got inf"),
            (-30.0, "must not be negative, got -30"),
            (True, "must be a number, got True"),
        ],
        ids=["text", "nan", "inf", "negative", "bool"],
    )
    def test_a_lanelet_path_speed_that_is_no_speed_is_refused_by_its_name(
        self, monkeypatch: pytest.MonkeyPatch, value: Any, message: str
    ) -> None:
        """#2608: not a bare ``TypeError``, nor an untimed path."""
        monkeypatch.setattr(
            "autoware_carla_scenario.coordinate.transform.lanelet_length",
            lambda lanelet_id: 10.0,
        )
        with pytest.raises(ValueError, match=rf"^route: speed_kmh {message}"):
            authored_route("lanelets", lanelet_ids=[1], speed_kmh=value)

    def test_a_lanelet_path_speed_given_as_text_is_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """As the card's other fields are (#2608): '36' is 10 m/s."""
        monkeypatch.setattr(
            "autoware_carla_scenario.coordinate.transform.lanelet_length",
            lambda lanelet_id: 10.0,
        )
        trajectory = authored_trajectory(
            "lanelets",
            lanelet_ids=[1],
            speed_kmh="36",  # type: ignore[arg-type]
        )
        assert trajectory.vertices[-1].time == pytest.approx(1.0)
        assert not authored_trajectory(
            "lanelets", lanelet_ids=[1], speed_kmh=None
        ).is_timed

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ("wide", "must be a number, got 'wide'"),
            (10**400, "must be finite, got 1000"),
            (10**5000, "must be finite, got an integer of about 10\\*\\*"),
        ],
        ids=["text", "huge", "too-long-for-repr"],
    )
    def test_a_lateral_offset_float_cannot_read_is_refused_by_its_name(
        self, monkeypatch: pytest.MonkeyPatch, value: Any, message: str
    ) -> None:
        """#1660: not an unkeyed ``ValueError`` or ``OverflowError``."""
        monkeypatch.setattr(
            "autoware_carla_scenario.coordinate.transform.lanelet_length",
            lambda lanelet_id: 10.0,
        )
        with pytest.raises(ValueError, match=rf"^route: lateral_offset_m {message}"):
            authored_route("lanelets", lanelet_ids=[1], lateral_offset_m=value)

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("lanelet_id", "abc", "must be a whole number, got 'abc'"),
            ("lanelet_id", math.inf, "must be a whole number, got inf"),
            ("s", "far", "must be a number, got 'far'"),
            ("t", 10**400, "must be finite, got 1000"),
            ("heading", -(10**5000), "must be finite, got an integer of about -10"),
        ],
        ids=["lanelet_id-text", "lanelet_id-inf", "s-text", "t-huge", "heading-long"],
    )
    def test_a_place_float_or_int_cannot_read_is_refused_by_its_name(
        self, field: str, value: Any, message: str
    ) -> None:
        """#1660: not an unkeyed ``ValueError`` or ``OverflowError``."""
        with pytest.raises(ValueError, match=rf"^{field} {message}"):
            authored_place(**{field: value})

    def test_a_place_reads_what_float_and_int_read_as_before(self) -> None:
        # The editor's fields may arrive as text: read as int() and float() do.
        fields: dict[str, Any] = {"lanelet_id": "7", "s": "2.5", "t": 1}
        place = authored_place(heading=None, **fields)
        assert place == Lanelet2Pose(7, 2.5, 1.0, 0.0)
        # A boolean is no number, though float() read true as 1.0 (#2398).
        with pytest.raises(ValueError, match=r"^t must be a number, got True$"):
            authored_place(t=True)

    def test_timing(self) -> None:
        assert authored_timing("none") is None
        timing = authored_timing("absolute", 2.0, 1.0)
        assert timing is not None
        assert timing.domain is ReferenceContext.ABSOLUTE
        assert (timing.scale, timing.offset) == (2.0, 1.0)


# ---------------------------------------------------------------------------
# The document checks
# ---------------------------------------------------------------------------


class TestValidation:
    def test_a_good_card_has_no_errors(self) -> None:
        assert (
            _messages(
                _document({"path_source": "vertices", "vertices": _ROWS}, times=_TIMES)
            )
            == []
        )

    def test_too_few_vertices(self) -> None:
        document = _document({"path_source": "vertices", "vertices": _ROWS[:1]})
        assert any("at least two" in m for m in _messages(document))

    def test_a_time_reference_needs_times(self) -> None:
        document = _document({"path_source": "vertices", "vertices": [[0, 0], [1, 0]]})
        assert any("needs a time on every vertex" in m for m in _messages(document))
        untimed = _document(
            {
                "path_source": "vertices",
                "vertices": [[0, 0], [1, 0]],
                "time_domain": "none",
            }
        )
        assert _messages(untimed) == []

    def test_unparseable_vertices_are_a_field_error(self) -> None:
        document = _document({"path_source": "vertices", "vertices": "1, 2\n3, x"})
        assert any(m.startswith("Vertices: vertex 2") for m in _messages(document))

    def test_a_lanelet_path_needs_lanelets_and_a_speed(self) -> None:
        document = _document({"path_source": "lanelets", "speed_kmh": 0})
        messages = _messages(document)
        assert any("at least one lanelet" in m for m in messages)
        assert any("needs a speed" in m for m in messages)

    def test_a_pedestrian_may_follow_a_trajectory(self) -> None:
        document = _document(
            {"path_source": "vertices", "vertices": _ROWS},
            kind="pedestrian",
            times=_TIMES,
        )
        assert _messages(document) == []

    def test_a_hidden_spawn_nothing_brings_in_is_warned_about(self) -> None:
        document = _document(
            {"path_source": "vertices", "vertices": _ROWS}, hidden=True, times=_TIMES
        )
        assert any("stays there" in m for m in _messages(document, "warning"))
        brought_in = _document(
            {"path_source": "vertices", "vertices": _ROWS}, hidden=True, times=_TIMES
        )
        brought_in.actions.append(
            ActionNode(id="enters", type="spawn", actor=brought_in.actions[0].actor)
        )
        assert not any("stays there" in m for m in _messages(brought_in, "warning"))

    def test_the_ego_never_spawns_hidden(self) -> None:
        document = ScenarioDocument(
            id="s",
            entities=[
                Entity(id="ego", kind="ego", spawn=SpawnSpec(lanelet_id=1, hidden=True))
            ],
        )
        assert any("ego cannot spawn" in m for m in _messages(document))


# ---------------------------------------------------------------------------
# What it builds
# ---------------------------------------------------------------------------


class TestBuild:
    def test_the_card_builds_the_runtime_action(self) -> None:
        from autoware_carla_scenario.actions.base import TickTiming
        from autoware_carla_scenario.authoring.builders import instantiate_action
        from autoware_carla_scenario.authoring.compiler import BuildContext

        document = _document(
            {
                "path_source": "vertices",
                "vertices": format_vertices(_ROWS),  # text, as a hand edit may leave it
                "time_domain": "absolute",
                "time_scale": 2.0,
                "mode": "follow",
                "initial_distance_offset": 3.0,
            },
            times=_TIMES,
        )
        compiled = compile_document(document)
        (card,) = [a for a in compiled.actions if a.node.id == "a1"]
        action = instantiate_action(card, BuildContext(scenario=None))
        assert isinstance(action, RoutingAction)
        assert action.timing is TickTiming.PRE_TICK
        assert len(action.trajectory.vertices) == 3
        assert action.trajectory.vertices[0].position == MapPose(100.0, 200.0, 0.5)
        assert [v.time for v in action.trajectory.vertices] == _TIMES
        assert action._time_reference is not None
        assert action._time_reference.domain is ReferenceContext.ABSOLUTE
        assert action._time_reference.scale == 2.0
        assert action.mode is RoutingMode.FOLLOW
        assert math.isclose(action._initial_distance_offset, 3.0)


# ---------------------------------------------------------------------------
# The editor
# ---------------------------------------------------------------------------


def _stored(store: DraftStore, draft_id: str) -> ScenarioDocument:
    draft = store.get(draft_id)
    assert draft is not None
    return draft.document


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(
        create_app(draft_dir=tmp_path / "drafts", export_dir=tmp_path / "packages"),
        base_url="http://127.0.0.1",
    )


class TestEditor:
    def test_a_card_is_written_in_the_inspector(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        response = client.post(
            "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
        )
        draft_id = response.headers["location"].rsplit("/", 1)[-1]
        store = DraftStore(tmp_path / "drafts")
        actor = next(e.id for e in _stored(store, draft_id).entities if e.kind != "ego")

        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "routing", "actor": actor},
        )
        document = _stored(store, draft_id)
        card = next(a for a in document.actions if a.type == "routing")

        page = client.post(
            f"/draft/{draft_id}/action/{card.id}",
            data={
                "path_source": "vertices",
                "vertices": "100, 200, 0.5\n110, 200\n120, 200",
                "time_domain": "absolute",
                "time_scale": "1",
                "time_offset": "0",
                "mode": "position",
                "initial_distance_offset": "0",
                "speed_kmh": "30",
                "lateral_offset_m": "0",
            },
        )
        assert page.status_code == 200
        stored = _stored(store, draft_id).action(card.id)
        assert stored is not None
        assert stored.params["vertices"] == _ROWS

        inspector = client.get(f"/draft/{draft_id}/inspector/{card.id}").text
        assert "3 vertices, 20.0 m" in inspector
        assert "110, 200" in inspector

    def test_stored_rows_that_do_not_parse_are_shown(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        # A card written before the time cell was dropped: the inspector, the
        # only place to fix it, shows the error and the rows (#2709).
        response = client.post(
            "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
        )
        draft_id = response.headers["location"].rsplit("/", 1)[-1]
        store = DraftStore(tmp_path / "drafts")
        actor = next(e.id for e in _stored(store, draft_id).entities if e.kind != "ego")
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "routing", "actor": actor},
        )
        card = next(a for a in _stored(store, draft_id).actions if a.type == "routing")
        path = store.path_for(draft_id)
        raw = yaml.safe_load(path.read_text())
        params = next(a for a in raw["document"]["actions"] if a["id"] == card.id)[
            "params"
        ]
        params["path_source"] = "vertices"
        params["vertices"] = [[100, 200, None, 0.0], [110, 200, None, 1.0]]
        path.write_text(yaml.safe_dump(raw))

        response = client.get(f"/draft/{draft_id}/inspector/{card.id}")
        assert response.status_code == 200
        assert "a vertex row has no time cell any more" in response.text
        assert "100, 200, , 0\n110, 200, , 1" in response.text

    def test_a_time_cell_in_the_text_is_refused_by_the_form(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        response = client.post(
            "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
        )
        draft_id = response.headers["location"].rsplit("/", 1)[-1]
        store = DraftStore(tmp_path / "drafts")
        actor = next(e.id for e in _stored(store, draft_id).entities if e.kind != "ego")
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "routing", "actor": actor},
        )
        card = next(a for a in _stored(store, draft_id).actions if a.type == "routing")
        page = client.post(
            f"/draft/{draft_id}/action/{card.id}",
            data={
                "path_source": "vertices",
                "vertices": "100, 200, , 0\n110, 200, , 1",
            },
        )
        assert "trajectory_time" in page.text
        stored = _stored(store, draft_id).action(card.id)
        assert stored is not None
        assert stored.params.get("vertices") in (None, [])

    def test_an_entity_is_set_to_spawn_hidden(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        response = client.post(
            "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
        )
        draft_id = response.headers["location"].rsplit("/", 1)[-1]
        store = DraftStore(tmp_path / "drafts")
        actor = next(e.id for e in _stored(store, draft_id).entities if e.kind != "ego")

        client.post(
            f"/draft/{draft_id}/entity/{actor}",
            data={"spawn_hidden_shown": "1", "spawn_hidden": "on"},
        )
        entity = _stored(store, draft_id).entity(actor)
        assert entity is not None and entity.spawn.hidden

        # The help names the card that brings it in, as the validator does
        # (_check_hidden_spawns): a Spawn card, not a Set Goal one (#1525).
        inspector = client.get(f"/draft/{draft_id}/inspector/{actor}").text
        assert "until a Spawn card brings it in" in inspector
        assert "until a Set Goal card brings it in" not in inspector

        client.post(
            f"/draft/{draft_id}/entity/{actor}", data={"spawn_hidden_shown": "1"}
        )
        entity = _stored(store, draft_id).entity(actor)
        assert entity is not None and not entity.spawn.hidden


class TestHiddenSpawn:
    def test_a_hidden_entity_is_spawned_under_the_map(self) -> None:
        import typesafe_carla.carla as carla

        from autoware_carla_scenario.actions._trajectory_run import HIDDEN_DEPTH_M
        from autoware_carla_scenario.declarative import _hidden_if_asked

        at = carla.Transform(
            carla.Location(x=1.0, y=2.0, z=3.0), carla.Rotation(yaw=90.0)
        )
        hidden = Entity(id="npc1", spawn=SpawnSpec(lanelet_id=2, hidden=True))
        shown = Entity(id="npc2", spawn=SpawnSpec(lanelet_id=2))

        moved = _hidden_if_asked(hidden, at)
        assert (moved.location.x, moved.location.y) == (1.0, 2.0)
        assert moved.location.z == pytest.approx(3.0 - HIDDEN_DEPTH_M)
        assert moved.rotation.yaw == pytest.approx(90.0)
        assert _hidden_if_asked(shown, at) is at


# ---------------------------------------------------------------------------
# Lane-relative vertices
# ---------------------------------------------------------------------------

#: Pull out one lane to the left over 20 m and drive on, at 10 m/s.
_RELATIVE_ROWS = [
    [0.0, 0.0, 0, None],
    [20.0, 0.0, 1, None],
    [40.0, -0.5, 1, 0.1],
]
_RELATIVE_TIMES = [0.0, 2.0, 4.0]
_RELATIVE_TEXT = "0, 0, 0\n20, 0, 1\n40, -0.5, 1, 0.1"


def _relative(params: dict[str, Any]) -> dict[str, Any]:
    return {"path_source": "relative_lane", **params}


class TestRelativeVertexText:
    def test_only_ds_is_required(self) -> None:
        rows = parse_relative_vertices("10\n# a comment\n\n20, 0.5\n30, , -1")
        assert rows == [
            (10.0, 0.0, 0, None),
            (20.0, 0.5, 0, None),
            (30.0, 0.0, -1, None),
        ]

    def test_a_mapping_with_an_unknown_key_is_refused(self) -> None:
        """#2608: ``dlane`` was dropped, leaving the vertex on its own lane."""
        with pytest.raises(ValueError, match=r"^vertex 1: .*not \['dlane'\]"):
            parse_relative_vertices([{"ds": 10, "dlane": 1}])

    def test_rows_and_mappings_are_read_too(self) -> None:
        assert parse_relative_vertices([[1, 2, 1], {"ds": -3, "d_lane": -2}]) == [
            (1.0, 2.0, 1, None),
            (-3.0, 0.0, -2, None),
        ]

    def test_a_time_cell_is_refused_saying_how_to_write_it(self) -> None:
        for value in ("0\n10, 0, 0, , 3", [[0], {"ds": 10, "time": 3}]):
            with pytest.raises(ValueError, match="vertex 2: a vertex row has no time"):
                parse_relative_vertices(value)

    def test_d_lane_is_a_whole_number(self) -> None:
        with pytest.raises(ValueError, match="vertex 2: d_lane is a number of lanes"):
            parse_relative_vertices("1, 0, 1\n2, 0, 1.5")

    def test_a_bad_line_is_named(self) -> None:
        with pytest.raises(ValueError, match="vertex 1: ds is required"):
            parse_relative_vertices(", 1")
        with pytest.raises(ValueError, match="vertex 2: 'left' is not a number"):
            parse_relative_vertices("1\n2, 0, left")
        with pytest.raises(ValueError, match="got 6 values"):
            parse_relative_vertices("1, 2, 3, 4, 5, 6")

    def test_the_text_reads_back_the_same(self) -> None:
        text = format_relative_vertices(_RELATIVE_ROWS)
        assert text == _RELATIVE_TEXT
        assert [list(row) for row in parse_relative_vertices(text)] == _RELATIVE_ROWS

    def test_the_summary(self) -> None:
        assert (
            relative_trajectory_summary(_RELATIVE_ROWS)
            == "3 vertices, ds 0 to 40 m, lanes +0, +1"
        )
        assert (
            relative_trajectory_summary([[5.0], [10.0]]) == "2 vertices, ds 5 to 10 m"
        )
        assert relative_trajectory_summary(None) == "no vertices"


class TestRelativeFactory:
    def test_rows_become_relative_lane_poses(self) -> None:
        trajectory = authored_trajectory(
            "relative_lane",
            relative_vertices=_RELATIVE_ROWS,
            reference_entity="Ego",
            advance=_at(_RELATIVE_TIMES),
        )
        positions = [vertex.position for vertex in trajectory.vertices]
        assert positions[1] == RelativeLanePose(20.0, 0.0, 1, entity_ref="Ego")
        assert positions[2] == RelativeLanePose(40.0, -0.5, 1, 0.1, "Ego")
        assert trajectory.is_relative and trajectory.is_timed

    def test_no_reference_is_the_actor_itself(self) -> None:
        trajectory = authored_trajectory(
            "relative_lane", relative_vertices="0\n10", reference_entity=None
        )
        assert trajectory.vertices[0].position == RelativeLanePose(0.0)

    def test_too_few_vertices(self) -> None:
        with pytest.raises(ValueError, match="at least two"):
            authored_trajectory("relative_lane", relative_vertices="0")


class TestRelativeValidation:
    def test_a_good_card_has_no_errors(self) -> None:
        document = _document(
            _relative({"relative_vertices": _RELATIVE_ROWS, "reference_entity": "ego"}),
            times=_RELATIVE_TIMES,
        )
        assert _messages(document) == []

    def test_without_a_reference_it_is_the_actor(self) -> None:
        assert (
            _messages(
                _document(
                    _relative({"relative_vertices": _RELATIVE_ROWS}),
                    times=_RELATIVE_TIMES,
                )
            )
            == []
        )

    def test_an_unknown_reference_is_an_error(self) -> None:
        document = _document(
            _relative({"relative_vertices": _RELATIVE_ROWS, "reference_entity": "npc9"})
        )
        assert any("unknown entity 'npc9'" in m for m in _messages(document))

    def test_a_fractional_lane_change_is_a_field_error(self) -> None:
        document = _document(_relative({"relative_vertices": "0\n10, 0, 0.5"}))
        assert any(
            m.startswith("Relative vertices: vertex 2: d_lane")
            for m in _messages(document)
        )

    def test_too_few_and_mixed_times(self) -> None:
        assert any(
            "at least two" in m
            for m in _messages(
                _document(_relative({"relative_vertices": "0"}), times=[0.0])
            )
        )
        assert any(
            "either every vertex has a time" in m.lower()
            for m in _messages(
                _document(_relative({"relative_vertices": "0\n10"}), times=[0.0])
            )
        )

    def test_a_time_reference_needs_times(self) -> None:
        document = _document(_relative({"relative_vertices": "0\n10"}))
        assert any("needs a time on every vertex" in m for m in _messages(document))
        untimed = _document(
            _relative({"relative_vertices": "0\n10", "time_domain": "none"})
        )
        assert _messages(untimed) == []


class TestRelativeBuild:
    def test_the_card_builds_relative_vertices_against_a_role(self) -> None:
        from autoware_carla_scenario.authoring.builders import instantiate_action
        from autoware_carla_scenario.authoring.compiler import BuildContext

        document = _document(
            _relative(
                {
                    # Text, as a hand edit may leave it.
                    "relative_vertices": _RELATIVE_TEXT,
                    "reference_entity": "ego",
                }
            ),
            times=_RELATIVE_TIMES,
        )
        compiled = compile_document(document)
        (card,) = [a for a in compiled.actions if a.node.id == "a1"]
        # The document's entity id is resolved to the role the runtime knows.
        assert card.params["reference_entity"] == "Ego"
        action = instantiate_action(card, BuildContext(scenario=None))
        assert isinstance(action, RoutingAction)
        positions = [vertex.position for vertex in action.trajectory.vertices]
        assert positions[1] == RelativeLanePose(20.0, 0.0, 1, entity_ref="Ego")
        assert action._time_reference is not None

    def test_without_a_reference_the_vertices_name_none(self) -> None:
        from autoware_carla_scenario.authoring.builders import instantiate_action
        from autoware_carla_scenario.authoring.compiler import BuildContext

        compiled = compile_document(
            _document(
                _relative({"relative_vertices": _RELATIVE_ROWS}), times=_RELATIVE_TIMES
            )
        )
        (card,) = [a for a in compiled.actions if a.node.id == "a1"]
        action = instantiate_action(card, BuildContext(scenario=None))
        assert isinstance(action, RoutingAction)
        assert all(
            isinstance(vertex.position, RelativeLanePose)
            and vertex.position.entity_ref is None
            for vertex in action.trajectory.vertices
        )


class TestRelativeEditor:
    def test_a_relative_card_is_written_in_the_inspector(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        response = client.post(
            "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
        )
        draft_id = response.headers["location"].rsplit("/", 1)[-1]
        store = DraftStore(tmp_path / "drafts")
        document = _stored(store, draft_id)
        actor = next(e.id for e in document.entities if e.kind != "ego")
        ego = next(e.id for e in document.entities if e.kind == "ego")

        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "routing", "actor": actor},
        )
        card = next(a for a in _stored(store, draft_id).actions if a.type == "routing")
        page = client.post(
            f"/draft/{draft_id}/action/{card.id}",
            data={
                "path_source": "relative_lane",
                "reference_entity": ego,
                "relative_vertices": _RELATIVE_TEXT,
                "vertices": "",
                "time_domain": "none",
                "time_scale": "1",
                "time_offset": "0",
                "mode": "position",
                "initial_distance_offset": "0",
                "speed_kmh": "30",
                "lateral_offset_m": "0",
            },
        )
        assert page.status_code == 200
        stored = _stored(store, draft_id).action(card.id)
        assert stored is not None
        assert stored.params["path_source"] == "relative_lane"
        assert stored.params["reference_entity"] == ego
        assert stored.params["relative_vertices"] == _RELATIVE_ROWS

        inspector = client.get(f"/draft/{draft_id}/inspector/{card.id}").text
        assert "3 vertices, ds 0 to 40 m, lanes +0, +1" in inspector
        assert "40, -0.5, 1, 0.1" in inspector
        assert "Relative to an entity&#39;s lane" in inspector
        assert validate_document(_stored(store, draft_id)).ok

    def test_a_bad_lane_count_is_refused_by_the_form(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        response = client.post(
            "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
        )
        draft_id = response.headers["location"].rsplit("/", 1)[-1]
        store = DraftStore(tmp_path / "drafts")
        actor = next(e.id for e in _stored(store, draft_id).entities if e.kind != "ego")
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "routing", "actor": actor},
        )
        card = next(a for a in _stored(store, draft_id).actions if a.type == "routing")
        client.post(
            f"/draft/{draft_id}/action/{card.id}",
            data={"path_source": "relative_lane", "relative_vertices": "0\n5, 0, 0.5"},
        )
        stored = _stored(store, draft_id).action(card.id)
        assert stored is not None
        assert stored.params.get("relative_vertices") in (None, [])

    def test_deleting_the_reference_entity_clears_it(self, tmp_path: Path) -> None:
        from autoware_carla_scenario.editor.service import EditorService

        document = _document(
            _relative(
                {"relative_vertices": _RELATIVE_ROWS, "reference_entity": "npc2"}
            ),
            times=_RELATIVE_TIMES,
        )
        document.entities.append(Entity(id="npc2", spawn=SpawnSpec(lanelet_id=3)))
        assert _messages(document) == []
        EditorService(DraftStore(tmp_path / "drafts")).delete_entity(document, "npc2")
        card = document.action("a1")
        assert card is not None
        # The card stays, measured from its own actor now: no dangling id.
        assert card.params["reference_entity"] is None
        assert card.params["relative_vertices"] == _RELATIVE_ROWS
        assert _messages(document) == []


# ---------------------------------------------------------------------------
# A waypoint condition on a vertex the card does not have (#2261)
# ---------------------------------------------------------------------------


class TestAdvanceOnAMissingVertex:
    @pytest.mark.parametrize("index", [3, 5, -1])
    @pytest.mark.parametrize(
        "source",
        [
            {"path_source": "vertices", "vertices": _ROWS},
            {"path_source": "relative_lane", "relative_vertices": _RELATIVE_ROWS},
        ],
    )
    def test_it_is_refused_rather_than_dropped(
        self, source: dict[str, Any], index: int
    ) -> None:
        """As Trajectory.gated() refuses it: it was silently ignored."""
        with pytest.raises(
            ValueError, match=rf"^trajectory: no vertex {index} \(it has 3\)$"
        ):
            authored_trajectory(**source, advance={index: TrajectoryTimeCondition(1.0)})

    def test_a_document_is_told_by_the_validator_first(self) -> None:
        document = _document({"path_source": "vertices", "vertices": _ROWS})
        document.actions[0].advance_conditions = [
            VertexCondition(
                vertex=5,
                condition=ConditionNode(type="trajectory_time", params={"time": 1.0}),
            )
        ]
        assert "There is no vertex 5: the trajectory has 3." in _messages(document)

    def test_a_numpy_integer_index_still_gates_its_vertex(self) -> None:
        """A numpy integer key looked up its vertex before the check (#2261)."""
        import numpy as np

        conditions = [TrajectoryTimeCondition(float(i)) for i in range(3)]
        advance: dict[Any, TrajectoryTimeCondition] = {
            np.int64(i): c for i, c in enumerate(conditions)
        }
        trajectory = authored_trajectory("vertices", vertices=_ROWS, advance=advance)
        assert [v.advance for v in trajectory.vertices] == conditions

    @pytest.mark.parametrize("index", [True, "1", 1.5])
    def test_an_index_that_is_no_integer_is_refused(self, index: Any) -> None:
        with pytest.raises(ValueError, match=r"^trajectory: no vertex "):
            authored_trajectory(
                "vertices",
                vertices=_ROWS,
                advance={index: TrajectoryTimeCondition(1.0)},
            )


@pytest.mark.parametrize(
    "stored",
    [
        5,
        {"x": 1, "y": 2},
        {"kind": "lane", "ds": 1},
        [["1,5", 2], [3, 4]],
        [[1, "0, 1"]],
        ["# x\n5, 6"],
        [{"kind": "lane ds=3", "ds": 1}],
    ],
)
def test_unparsable_stored_rows_shown_are_refused_when_saved_unchanged(
    stored: Any,
) -> None:
    """The text shown for rows that do not parse is not new data (#2709).

    Saving the inspector's form unchanged sends that text back: a cell or row
    that would read as other cells or rows is quoted, and a value that is no
    list of rows is shown as such, so the save is refused rather than storing
    something the document never said.
    """
    from autoware_carla_scenario.trajectory import authoring

    for format_rows, parse_rows, summary in (
        (
            authoring.format_vertices,
            authoring.parse_vertices,
            authoring.trajectory_summary,
        ),
        (
            authoring.format_relative_vertices,
            authoring.parse_relative_vertices,
            authoring.relative_trajectory_summary,
        ),
        (
            authoring.format_route_vertices,
            authoring.parse_route_vertices,
            authoring.route_trajectory_summary,
        ),
    ):
        text = format_rows(stored)
        with pytest.raises(ValueError):
            parse_rows(text)
        assert summary(stored)
