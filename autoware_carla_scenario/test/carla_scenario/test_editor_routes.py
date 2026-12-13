"""Scenario Editor routes.

The editor keeps no client-side model: every edit is a form post that returns
re-rendered HTML. So the tests drive it the way a browser does -- post a form,
then assert on the stored document *and* on what came back -- which is also the
only way to catch a template that renders but shows the wrong thing.
"""

from __future__ import annotations

import errno
import html
import io
import math
import os
import re
import threading
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, MutableMapping, Optional, TypeVar

import pytest
import yaml
from fastapi.testclient import TestClient

from autoware_carla_scenario.authoring.models import (
    AUTO_MODEL,
    ActionNode,
    ConditionNode,
    DocumentParameter,
    DocumentSweep,
    Entity,
    EntitySize,
    ScenarioDocument,
    VertexCondition,
)
from autoware_carla_scenario.authoring.persistence import Draft, DraftStore
from autoware_carla_scenario.authoring.registry import (
    action_specs,
    condition_specs,
    constraint_specs,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.editor import app as editor_app
from autoware_carla_scenario.editor.app import create_app
from autoware_carla_scenario.editor.service import EditorError, EditorService

T = TypeVar("T")

#: How long a test waits on another thread before it calls that a hang. It
#: bounds a hang and nothing else: on a loaded machine (a full ``-n auto``
#: run) the thread it waits for can take tens of seconds to be scheduled,
#: which must not fail the test.
_HANG_S = 120.0


def _present(value: T | None, what: str) -> T:
    """Return *value*, failing the test when the editor dropped it."""
    assert value is not None, f"{what} is missing from the stored document"
    return value


def _draft(store: DraftStore, draft_id: str) -> Draft:
    """Return the stored draft, failing the test when it is gone."""
    return _present(store.get(draft_id), f"draft {draft_id}")


def _document(store: DraftStore, draft_id: str) -> ScenarioDocument:
    """Return the stored document for a draft."""
    return _draft(store, draft_id).document


def _entity(store: DraftStore, draft_id: str, entity_id: str) -> Entity:
    """Return a stored entity, failing the test when it is gone."""
    return _present(_document(store, draft_id).entity(entity_id), entity_id)


def _action(store: DraftStore, draft_id: str, action_id: str) -> ActionNode:
    """Return a stored action, failing the test when it is gone."""
    return _present(_document(store, draft_id).action(action_id), action_id)


def _condition(store: DraftStore, draft_id: str, node_id: str) -> ConditionNode:
    """Return a stored condition, failing the test when it is gone."""
    return _present(_document(store, draft_id).condition(node_id), node_id)


class _FormPost(HTMLParser):
    """What a browser posts for the form whose ``hx-post`` is *target*.

    A checkbox posts only when checked, a select posts its selected option (or,
    with none marked, its first), and a select whose chosen option is disabled
    posts nothing -- which is what a test of "the form round-trips unchanged"
    must reproduce, rather than what the template meant to say.
    """

    def __init__(self, target: str) -> None:
        super().__init__()
        self._target = target
        self._inside = False
        self._select: list[Any] | None = None
        self._textarea: list[str] | None = None
        self.data: dict[str, Any] = {}
        self.found = False

    def _post(self, name: str, value: str) -> None:
        previous = self.data.get(name)
        if previous is None:
            self.data[name] = value
        elif isinstance(previous, list):
            previous.append(value)
        else:
            self.data[name] = [previous, value]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if tag == "form":
            self._inside = a.get("hx-post") == self._target
            self.found = self.found or self._inside
        if not self._inside:
            return
        name = a.get("name")
        if tag == "input" and name:
            kind = a.get("type", "text")
            if kind in ("checkbox", "radio"):
                if "checked" in a:
                    self._post(name, a.get("value", "on"))
            elif kind not in ("submit", "button"):
                self._post(name, a.get("value", ""))
        elif tag == "select" and name:
            # name, first option, the selected option
            self._select = [name, None, None]
        elif tag == "option" and self._select is not None:
            option = (a.get("value", ""), "disabled" in a)
            if self._select[1] is None:
                self._select[1] = option
            if "selected" in a:
                self._select[2] = option
        elif tag == "textarea" and name:
            self._textarea = [name, ""]

    def handle_endtag(self, tag: str) -> None:
        if tag == "select" and self._select is not None:
            name, first, chosen = self._select
            value, disabled = chosen or first or ("", False)
            if not disabled:
                self._post(name, value)
            self._select = None
        elif tag == "textarea" and self._textarea is not None:
            self._post(*self._textarea)
            self._textarea = None
        elif tag == "form":
            self._inside = False

    def handle_data(self, data: str) -> None:
        if self._textarea is not None:
            self._textarea[1] += data


def _inspector_post(
    client: TestClient, draft_id: str, kind: str, node_id: str
) -> dict[str, Any]:
    """What the node's inspector form posts if the author changes nothing."""
    target = f"/draft/{draft_id}/{kind}/{node_id}"
    form = _FormPost(target)
    form.feed(client.get(f"/draft/{draft_id}/inspector/{node_id}").text)
    assert form.found, f"no inspector form posting to {target}"
    return form.data


@pytest.fixture
def store(tmp_path: Path) -> DraftStore:
    return DraftStore(tmp_path / "drafts")


@pytest.fixture
def client(tmp_path: Path, at_repo_root: Path) -> TestClient:
    # A new draft names the fixture map relative to the repository root, and
    # the editor resolves it (and its map roots) against the working directory.
    return TestClient(
        create_app(draft_dir=tmp_path / "drafts", export_dir=tmp_path / "packages"),
        base_url="http://127.0.0.1",
    )


@pytest.fixture
def offline_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make an export cheap, because the wheels are not what these tests decide.

    A real export locks, syncs, runs the generated package's own tests and
    builds some seventy wheels -- minutes of network, all of it covered by the
    slow tests in ``test_authoring_export.py``. Replacing the steps that talk to
    the outside world leaves exactly the part these tests exist for under test:
    that the wheelhouse is zipped, staged where the browser can fetch it, and
    served.
    """
    import autoware_carla_scenario.authoring.package_export as module

    def _lock(root: Path) -> str:
        (root / "uv.lock").write_text("# stub\n", encoding="utf-8")
        return "$ uv lock\n"

    def _wheelhouse(
        package_root: Path, destination: Path, *, distribution: str, **_: Any
    ) -> Any:
        destination.mkdir(parents=True, exist_ok=True)
        wheel = f"{distribution.replace('-', '_')}-0.1.0-py3-none-any.whl"
        (destination / wheel).write_text("", encoding="utf-8")
        (destination / "requirements.txt").write_text(
            f"{distribution}==0.1.0\n", encoding="utf-8"
        )
        return module.Wheelhouse(
            root=destination,
            distribution=distribution,
            version="0.1.0",
            wheels=(wheel,),
            size_bytes=0,
            python_tags=("3.10", "3.12"),
        )

    monkeypatch.setattr(module, "_lock", _lock)
    monkeypatch.setattr(module, "_check_lock", lambda root: "$ uv lock --check\n")
    monkeypatch.setattr(module, "_verify_sync", lambda root: "$ uv sync --locked\n")
    monkeypatch.setattr(module, "_run_tests", lambda root: (True, "$ pytest -q\n"))
    monkeypatch.setattr(module, "build_wheelhouse", _wheelhouse)


@pytest.fixture
def draft_id(client: TestClient) -> str:
    response = client.post(
        "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


class TestPages:
    def test_index_lists_drafts(self, client: TestClient, draft_id: str) -> None:
        body = client.get("/").text
        assert draft_id in body
        assert "Cut in" in body

    def test_editor_page_renders_the_arrangement(
        self, client: TestClient, draft_id: str
    ) -> None:
        body = client.get(f"/draft/{draft_id}").text
        assert "Arrangement" in body
        assert "not elapsed time" in body
        # Actors, the triggered action, and both verdict lanes.
        for expected in ("Ego", "NPC1", "Cut in", "PASS", "FAIL"):
            assert expected in body, expected

    def test_the_step_ruler_is_as_long_as_the_busiest_track(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The ruler numbers every slot, including the trailing "add" one.

        The cut-in starter's longest track is NPC1: a spawn, one action and the
        slot its "+ action" control sits in.
        """
        body = client.get(f"/draft/{draft_id}").text
        steps = body.count('class="ed-ruler-step"')
        assert steps == 3, steps

    def test_a_condition_links_back_to_the_action_it_waits_on(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The canvas draws its causal link from the document's own reference.

        Without ``data-caused-by`` the reaction and its cause are two cards in
        neighbouring columns with nothing joining them, which reads as "these
        happen at the same time" rather than "this one causes that one".  The
        attribute must carry the referenced action id and nothing inferred from
        where the cards sit.
        """
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        cut_in = document["actions"][0]["id"]
        client.post(
            f"/draft/{draft_id}/action",
            data={"actor": "ego", "type_id": "lane_change"},
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        ego_action = document["actions"][-1]["id"]
        client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": f"trigger:{ego_action}", "type_id": "action_state"},
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        node = document["actions"][-1]["trigger"]["id"]
        client.post(
            f"/draft/{draft_id}/condition/{node}",
            data={"action": cut_in, "state": "completeState"},
        )

        body = client.get(f"/draft/{draft_id}").text
        assert f'data-caused-by="{cut_in}"' in body

    def test_a_condition_that_names_no_action_claims_no_cause(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Position must never be enough to draw a causal link.

        The starter's trigger is a distance/TTC pair -- true of the world, not
        produced by any action -- so it has to stay unlinked however the cards
        are arranged.
        """
        body = client.get(f"/draft/{draft_id}").text
        assert 'data-caused-by=""' in body

    def test_an_action_moves_into_an_empty_step(
        self, client: TestClient, draft_id: str
    ) -> None:
        """A lone card still moves, or a reaction could never follow its cause.

        The cut-in starter gives NPC1 a single action; packing a lane against
        its neighbours would pin it to the first step forever.
        """
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        action_id = document["actions"][0]["id"]
        # A move is one step (#2559), so two of them make two.
        for _ in range(2):
            client.post(
                f"/draft/{draft_id}/action/{action_id}/move", data={"delta": "1"}
            )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        assert document["ui"]["nodes"][action_id]["column_hint"] == 2

    def test_the_map_route_refuses_a_file_outside_its_roots(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The map path is a document field, and the editor binds 0.0.0.0.

        Handed straight to a FileResponse it made this route an arbitrary local
        file read for anyone who could reach the port.
        """
        draft = _draft(store, draft_id)
        for path in ("/etc/hostname", "../../../../etc/hosts", "pyproject.toml"):
            draft.document.map.lanelet2_path = path
            store.save(draft)
            assert client.get(f"/draft/{draft_id}/map.osm").status_code == 404, path

    def test_the_map_route_still_serves_a_map_inside_its_roots(
        self, client: TestClient, draft_id: str
    ) -> None:
        assert client.get(f"/draft/{draft_id}/map.osm").status_code == 200

    def test_deleting_an_action_drops_what_waited_on_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A dangling reference would block compilation and export.

        The user would have to hunt down every dependent condition by hand for
        a delete they did not know was destructive.
        """
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        cut_in = document["actions"][0]["id"]
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "turn", "actor": "ego"}
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        reaction = document["actions"][-1]["id"]
        client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": f"trigger:{reaction}", "type_id": "action_state"},
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        node = document["actions"][-1]["trigger"]["id"]
        client.post(
            f"/draft/{draft_id}/condition/{node}",
            data={"action": cut_in, "state": "completeState"},
        )

        client.post(f"/draft/{draft_id}/action/{cut_in}/delete")
        stored = _document(store, draft_id)
        survivor = stored.action(reaction)
        assert survivor is not None, "the dependent action survives"
        assert survivor.trigger is None
        assert validate_document(stored).ok

    def test_an_unconfigured_reference_says_so_on_its_card(
        self, client: TestClient, draft_id: str
    ) -> None:
        """A condition that needs an action must not read as world-scoped.

        `action_state` declares a reference; before one is chosen it used to
        render as "world", exactly like a collision or a timeout, so the card
        looked finished and gave no reason to open the inspector.
        """
        client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": "fail", "type_id": "action_state"},
        )
        body = client.get(f"/draft/{draft_id}").text
        assert "pick action" in body

        # A genuinely world-scoped condition keeps saying "world".
        assert 'class="cond-world">world' in body

    def test_choosing_the_action_gives_the_card_its_link(
        self, client: TestClient, draft_id: str
    ) -> None:
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        cut_in = document["actions"][0]["id"]
        client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": "fail", "type_id": "action_state"},
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        node = document["assertions"]["fail"][-1]["id"]
        client.post(
            f"/draft/{draft_id}/condition/{node}",
            data={"action": cut_in, "state": "completeState"},
        )

        body = client.get(f"/draft/{draft_id}").text
        assert f'data-caused-by="{cut_in}"' in body
        assert "pick action" not in body

    def test_an_untriggered_action_drawn_late_is_warned_about(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Its position says "later"; the runtime fires it on the first tick.

        An action with no trigger gets `AlwaysTrueCondition`, and everything is
        armed from tick one, so the step number is simply wrong about it.
        """
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "turn", "actor": "ego"}
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        action = document["actions"][-1]["id"]
        for _ in range(3):
            client.post(f"/draft/{draft_id}/action/{action}/move", data={"delta": "1"})

        report = validate_document(_document(store, draft_id))
        assert report.ok, "a position is presentation; it must not block anything"
        assert any("fires on the first tick" in w.message for w in report.warnings)

    def test_a_position_can_be_narrowed_to_a_stretch_of_the_lane(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The runtime has always taken `s`/`t` rules; the editor threw them away.

        What this route owns is the round trip: a bound typed into the form has
        to reach the compiled parameters as a number.  Turning the pair into
        one-sided comparison rules is the generator's half, asserted against the
        spec in `test_authoring_registry` -- building the condition here would
        need a loaded map, which is neither what broke nor what this covers.
        """
        from autoware_carla_scenario.authoring.compiler import compile_document

        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        node = document["assertions"]["pass"][0]["children"][0]["id"]
        client.post(
            f"/draft/{draft_id}/condition/{node}",
            data={"entity": "npc1", "lanelet_id": "183", "s_min": "20", "s_max": "50"},
        )

        compiled = compile_document(_document(store, draft_id))
        params = compiled.pass_conditions[0].children[0].params

        assert (params["s_min"], params["s_max"]) == (20.0, 50.0)
        assert params["t_min"] is None and params["t_max"] is None

    def test_a_lanelet_field_gets_a_map_to_pick_from(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Nobody knows lanelet ids by heart, so the map is part of the control.

        The picker writes into the very input the form submits, so a picked id
        and a typed one are saved by the same path.
        """
        import yaml as _yaml

        document = _yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        node = document["assertions"]["pass"][0]["children"][0]["id"]
        body = client.get(f"/draft/{draft_id}/inspector/{node}").text

        assert 'id="pick-lanelet_id"' in body
        assert 'data-picks-into="pick-lanelet_id"' in body
        # The map is the only editor: a typed id would be a second way in to
        # keep in step with the picked one.
        assert "readonly" in body.split('id="pick-lanelet_id"')[1].split(">")[0]
        assert 'data-open-picker="picker-lanelet_id"' in body
        assert f'data-map-src="/draft/{draft_id}/map.osm"' in body
        # The current value is highlighted, or the map cannot show what is set.
        assert 'data-highlight="183"' in body

    def test_the_spawn_lanelet_uses_the_same_picker(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The spawn section is hand-written, so it can drift from the rest.

        It did: conditions stopped having a text box for a lanelet id while the
        entity inspector kept one. Both now render the same macro.
        """
        body = client.get(f"/draft/{draft_id}/inspector/ego").text
        assert 'id="pick-spawn_lanelet_id"' in body
        assert 'data-open-picker="picker-spawn_lanelet_id"' in body
        assert 'data-picks-into="pick-spawn_lanelet_id"' in body
        field = body.split('id="pick-spawn_lanelet_id"')[0].rsplit("<input", 1)[1]
        assert "ed-input-locked" in field

    def test_the_spawn_is_chosen_where_the_map_is(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Pinned or searched is a question about the map, so it is asked there.

        The column states which it is and offers Edit; the choice, and the
        search it leads to, live in the picker beside the map they are about.
        """
        body = client.get(f"/draft/{draft_id}/inspector/npc1").text
        picker = body.split('id="picker-spawn_lanelet_id"', 1)[1]
        column = body.split('id="picker-spawn_lanelet_id"', 1)[0]

        assert 'name="lanelet_mode_npc1_spawn"' not in column
        assert 'name="lanelet_mode_npc1_spawn"' in picker
        # The constraint tree, and each node's own parameters, come with it:
        # the inspector column is behind the map while the picker is open.
        assert "ed-constraint-fields" in picker
        assert "ed-constraint" not in column
        # Where along the lanelet is the same kind of question, so it is asked
        # in the same place -- the column only says what the answer is.
        assert 'name="spawn_s_mode"' not in column
        assert 'name="spawn_s_mode"' in picker
        assert 'name="spawn_s"' in picker

    def test_the_goal_is_picked_from_the_map_like_the_spawn(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The ego's goal is a lanelet, so it is chosen the way every one is."""
        body = client.get(f"/draft/{draft_id}/inspector/ego").text

        assert 'id="pick-goal_lanelet_id"' in body
        assert 'data-open-picker="picker-goal_lanelet_id"' in body
        assert 'name="goal_s"' in body

    def test_only_the_ego_is_offered_a_goal(
        self, client: TestClient, draft_id: str
    ) -> None:
        body = client.get(f"/draft/{draft_id}/inspector/npc1").text
        assert "goal_lanelet_id" not in body

    def test_the_scenario_exclusion_list_is_picked_too(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Hand-written sections drift; this one is a set, not a single id."""
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'id="pick-map_no_3d_model_lanelet_ids"' in body
        assert "data-picks-many" in body

    def test_a_picker_ships_the_layers_a_click_may_land_on(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Refusing a bad click needs the accepted layers on the client.

        A `bound` reports a linestring id, so accepting it would save a
        boundary as a lanelet.
        """
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        layers = body.split('data-picks-layer="')[1].split('"')[0].split(",")
        assert "direction" in layers, "a click on a road lands on the arrow"
        assert "bound" not in layers

    def test_only_a_lanelet_field_gets_a_map(
        self, client: TestClient, draft_id: str
    ) -> None:
        """A plain number must not drag a wasm map into the inspector."""
        import yaml as _yaml

        document = _yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        # The cut-in trigger's TTC condition is seconds, not a lanelet.
        ttc = document["actions"][0]["trigger"]["children"][1]["id"]
        body = client.get(f"/draft/{draft_id}/inspector/{ttc}").text
        assert "ed-map-picker" not in body

    def test_a_dependent_action_cannot_be_moved_onto_its_dependency(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Within a step nothing is ordered, so a dependency cannot share one.

        The move is repaired rather than refused: the card lands as close to
        where it was aimed as its dependencies allow.
        """
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        cut_in = document["actions"][0]["id"]
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "turn", "actor": "npc1"}
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        reaction = document["actions"][-1]["id"]

        client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": f"trigger:{reaction}", "type_id": "action_state"},
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        node = document["actions"][-1]["trigger"]["id"]
        client.post(
            f"/draft/{draft_id}/condition/{node}",
            data={"action": cut_in, "state": "completeState"},
        )

        stored = _document(store, draft_id)
        assert stored.ui.column_of(reaction) > stored.ui.column_of(cut_in)

        client.post(f"/draft/{draft_id}/action/{reaction}/move", data={"delta": "-1"})
        stored = _document(store, draft_id)
        assert stored.ui.column_of(reaction) > stored.ui.column_of(cut_in)

    def test_moving_a_dependency_carries_its_dependents(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        cut_in = document["actions"][0]["id"]
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "turn", "actor": "ego"}
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        reaction = document["actions"][-1]["id"]
        client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": f"trigger:{reaction}", "type_id": "action_state"},
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        node = document["actions"][-1]["trigger"]["id"]
        client.post(
            f"/draft/{draft_id}/condition/{node}",
            data={"action": cut_in, "state": "completeState"},
        )

        for _ in range(2):
            client.post(f"/draft/{draft_id}/action/{cut_in}/move", data={"delta": "1"})
        stored = _document(store, draft_id)
        assert stored.ui.column_of(cut_in) == 2
        assert stored.ui.column_of(reaction) == 3

    def test_an_init_card_offers_no_move(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The init phase has no steps to move a card along (#3477)."""
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "set_speed", "actor": "npc1", "phase": "init"},
        )
        init = _document(store, draft_id).actions[-1]
        assert init.phase == "init"

        body = client.get(f"/draft/{draft_id}").text
        assert f"/action/{init.id}/move" not in body
        client.post(f"/draft/{draft_id}/action/{init.id}/move", data={"delta": "1"})
        assert init.id not in _document(store, draft_id).ui.nodes

    def test_a_condition_reads_as_subject_target_metric_value(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The reading the whole canvas is built around."""
        body = client.get(f"/draft/{draft_id}/canvas").text
        # Subject and target, the metric, and the value with its unit -- asserted
        # as the pieces the reading is made of rather than as one literal string,
        # so restyling the chip does not look like a regression.
        assert 'class="cond-subject"' in body
        assert "&#8594;" in body or "→" in body
        assert ">Distance<" in body
        assert ">TTC<" in body
        for value, unit in (("20.0", "m"), ("4.0", "s")):
            assert value in body
            assert '<span class="cond-unit">%s</span>' % unit in body

    def test_triggers_are_attached_to_actions_not_a_separate_lane(
        self, client: TestClient, draft_id: str
    ) -> None:
        body = client.get(f"/draft/{draft_id}/canvas").text
        assert 'data-links-to="node-' in body
        assert "Events" not in body

    def test_partials_render(self, client: TestClient, draft_id: str) -> None:
        assert client.get(f"/draft/{draft_id}/canvas").status_code == 200
        for object_id in ("scenario", "ego", "npc1"):
            response = client.get(f"/draft/{draft_id}/inspector/{object_id}")
            assert response.status_code == 200, object_id

    def test_the_ir_is_downloadable_as_yaml(
        self, client: TestClient, draft_id: str
    ) -> None:
        body = client.get(f"/draft/{draft_id}/yaml").text
        assert body.startswith("version: 1")
        assert "assertions:" in body

    def test_a_missing_draft_is_a_404_page_not_a_crash(
        self, client: TestClient
    ) -> None:
        response = client.get("/draft/does_not_exist")
        assert response.status_code == 404
        assert "Back to drafts" in response.text

    def test_the_page_styles_itself_without_a_cdn(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The editor is often run on a closed network; layout must not be remote."""
        body = client.get(f"/draft/{draft_id}").text
        assert '<link rel="stylesheet" href="/static/editor.css">' in body
        assert "cdn.tailwindcss.com" not in body
        assert client.get("/static/editor.css").status_code == 200

    def test_an_inspector_can_be_opened_without_javascript(
        self, client: TestClient, draft_id: str
    ) -> None:
        """?selected= renders server-side, so a deep link works and so do tests."""
        body = client.get(f"/draft/{draft_id}?selected=npc1").text
        assert "How this lanelet is chosen" in body
        assert "Constraint search" in body


class TestEntityEditing:
    def test_adding_an_entity_numbers_it_like_its_carla_role(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(f"/draft/{draft_id}/entity", data={"kind": "vehicle"})
        document = _document(store, draft_id)
        assert [e.id for e in document.entities] == ["ego", "npc1", "npc2"]

    def test_a_second_ego_is_refused(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        response = client.post(f"/draft/{draft_id}/entity", data={"kind": "ego"})
        assert "already has an ego" in response.text
        assert len(_document(store, draft_id).entities) == 2

    def test_updating_an_entity_persists(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/entity/npc1",
            data={
                "title": "Cut-in car",
                "vehicle_type": "vehicle.audi.tt",
                "initial_speed_kmh": "30",
                "spawn_lanelet_id": "200",
                "spawn_s_mode": "fixed",
                "spawn_s": "12.5",
            },
        )
        # Fixed or searched comes from the picker's own route, not this form:
        # it is the question every lanelet field asks, and one place answers it.
        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": "npc1.spawn", "mode": "fixed"},
        )
        entity = _entity(store, draft_id, "npc1")
        assert (entity.title, entity.vehicle_type, entity.initial_speed_kmh) == (
            "Cut-in car",
            "vehicle.audi.tt",
            30.0,
        )
        assert entity.spawn.mode == "fixed"
        assert (entity.spawn.lanelet_id, entity.spawn.s.value) == (200, 12.5)

    def test_the_ego_is_given_a_goal_beside_its_spawn(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/entity/ego",
            data={"goal_lanelet_id": "265", "goal_s": "12.5"},
        )
        ego = _entity(store, draft_id, "ego")
        assert ego.goal is not None
        assert (ego.goal.lanelet_id, ego.goal.s) == (265, 12.5)

    def test_an_empty_goal_lanelet_clears_the_goal(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        # An ego the TrafficManager drives may have no destination, and Clear
        # goal is how it goes back to having none.
        from autoware_carla_scenario.authoring.validator import validate_document

        client.post(f"/draft/{draft_id}/entity/ego", data={"goal_lanelet_id": ""})

        assert _entity(store, draft_id, "ego").goal is None
        assert validate_document(_document(store, draft_id)).ok

    def test_an_autoware_ego_left_without_a_goal_is_reported(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        from autoware_carla_scenario.authoring.validator import validate_document

        client.post(
            f"/draft/{draft_id}/entity/ego",
            data={"driven_by": "autoware", "goal_lanelet_id": ""},
        )

        entity = _entity(store, draft_id, "ego")
        assert (entity.driven_by, entity.goal) == ("autoware", None)
        report = validate_document(_document(store, draft_id))
        assert not report.ok
        assert any("no goal" in issue.message for issue in report.errors)

    def test_the_ego_says_which_stack_drives_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(f"/draft/{draft_id}/entity/ego", data={"driven_by": "autoware"})
        assert _entity(store, draft_id, "ego").driven_by == "autoware"

        # An unknown value is ignored rather than stored: the document only ever
        # holds a stack the export can name.
        client.post(f"/draft/{draft_id}/entity/ego", data={"driven_by": "__nope__"})
        assert _entity(store, draft_id, "ego").driven_by == "autoware"

    def test_a_vehicle_that_is_not_the_ego_is_not_given_a_driver(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(f"/draft/{draft_id}/entity/npc1", data={"driven_by": "autoware"})
        assert _entity(store, draft_id, "npc1").driven_by == "autopilot"

    def test_a_partial_form_leaves_the_goal_alone(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Clicking a lanelet on the map posts the spawn alone; the goal stays."""
        client.post(
            f"/draft/{draft_id}/entity/ego",
            data={"goal_lanelet_id": "265", "goal_s": "12.5"},
        )
        client.post(f"/draft/{draft_id}/entity/ego", data={"spawn_lanelet_id": "200"})

        ego = _entity(store, draft_id, "ego")
        assert ego.spawn.lanelet_id == 200
        assert ego.goal is not None
        assert ego.goal.lanelet_id == 265

    def test_a_vehicle_that_is_not_the_ego_is_given_no_goal(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        # The inspector offers the control for the ego only; a form that names
        # one anyway must not store what validation would then reject.
        client.post(f"/draft/{draft_id}/entity/npc1", data={"goal_lanelet_id": "265"})
        assert _entity(store, draft_id, "npc1").goal is None

    def test_a_derived_offset_stores_a_binding(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/entity/npc1",
            data={
                "spawn_s_mode": "derived",
                "spawn_s": "10",
                "binding_type": "stop_line_offset",
                "binding_offset": "18",
            },
        )
        entity = _entity(store, draft_id, "npc1")
        assert entity.spawn.s.binding is not None
        assert entity.spawn.s.binding.type == "stop_line_offset"
        assert entity.spawn.s.binding.params == {"offset": 18.0}

    def test_a_bad_number_is_explained_and_not_stored(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        before = _entity(store, draft_id, "npc1")
        response = client.post(
            f"/draft/{draft_id}/entity/npc1", data={"initial_speed_kmh": "fast"}
        )
        assert "must be a number" in response.text
        after = _entity(store, draft_id, "npc1")
        assert after.initial_speed_kmh == before.initial_speed_kmh

    def test_deleting_an_entity_removes_conditions_that_named_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A delete must not leave behind a validation error the user did not cause."""
        client.post(f"/draft/{draft_id}/entity/npc1/delete")
        document = _document(store, draft_id)
        assert document.entity("npc1") is None
        assert not [a for a in document.actions if a.actor == "npc1"]
        for root in document.condition_roots():
            for node in root.walk():
                assert "npc1" not in {str(v) for v in node.params.values()}

    def test_deleting_an_entity_a_required_field_names_deletes_the_card(
        self, tmp_path: Path
    ) -> None:
        """A Set Relative Speed card cannot be without its relative_to: it
        goes with the entity, rather than stay with the required field empty
        (#2876)."""
        from autoware_carla_scenario.authoring.starter import new_document

        service = EditorService(DraftStore(tmp_path / "drafts"))
        document = new_document()
        other = service.add_entity(document)
        actor = next(
            e.id for e in document.entities if e.id != other.id and e.kind != "ego"
        )
        card = service.add_action(document, "set_relative_speed", actor)
        card.params["relative_to"] = other.id
        assert not [
            i for i in validate_document(document).issues if i.severity == "error"
        ]
        service.delete_entity(document, other.id)
        assert document.action(card.id) is None
        assert not [
            i for i in validate_document(document).issues if i.severity == "error"
        ]


class TestDeletePrunesOnlyWhatNamedIt:
    """Deleting an entity or an action takes the conditions that named it,
    not the condition trees they sat in (#3475)."""

    @staticmethod
    def _setup(tmp_path: Path) -> tuple[EditorService, ScenarioDocument, str]:
        from autoware_carla_scenario.authoring.starter import new_document

        service = EditorService(DraftStore(tmp_path / "drafts"))
        document = new_document()
        cut_in = document.actions[0].id
        return service, document, cut_in

    @staticmethod
    def _errors(document: ScenarioDocument) -> list[str]:
        return [
            i.message
            for i in validate_document(document).issues
            if i.severity == "error"
        ]

    @staticmethod
    def _collision(target: str) -> ConditionNode:
        return ConditionNode(
            type="collision", params={"entity": "ego", "target": target}
        )

    def test_an_any_keeps_the_collision_with_the_surviving_npc(
        self, tmp_path: Path
    ) -> None:
        service, document, _ = self._setup(tmp_path)
        npc2 = service.add_entity(document, "vehicle").id
        survivor = self._collision("npc1")
        document.assertions.fail_conditions.append(
            ConditionNode(type="any", children=[survivor, self._collision(npc2)])
        )
        before = len(document.assertions.fail_conditions)
        assert not self._errors(document)

        service.delete_entity(document, npc2)

        fail = document.assertions.fail_conditions
        assert len(fail) == before, "the assertion survives"
        # An ANY of one child is that child.
        assert fail[-1] is survivor
        assert not self._errors(document)

    def test_a_trigger_stays_gated_on_what_did_not_name_the_action(
        self, tmp_path: Path
    ) -> None:
        service, document, cut_in = self._setup(tmp_path)
        reaction = service.add_action(document, "set_speed", "ego")
        elapsed = service.add_condition(
            document, f"trigger:{reaction.id}", "elapsed_time"
        )
        waits = service.add_condition(
            document, f"trigger:{reaction.id}", "action_state"
        )
        waits.params.update({"action": cut_in, "state": "completeState"})
        trigger = reaction.trigger
        assert trigger is not None and trigger.type == "all"
        assert not self._errors(document)

        service.delete_action(document, cut_in)

        assert reaction.trigger is elapsed, "still gated on elapsed time"
        assert not self._errors(document)

    def test_a_not_around_the_named_leaf_goes_with_it(self, tmp_path: Path) -> None:
        service, document, _ = self._setup(tmp_path)
        npc2 = service.add_entity(document, "vehicle").id
        keep = self._collision("npc1")
        document.assertions.fail_conditions.append(
            ConditionNode(
                type="any",
                children=[
                    keep,
                    ConditionNode(type="not", children=[self._collision(npc2)]),
                    self._collision("npc1"),
                ],
            )
        )
        lone = ConditionNode(type="not", children=[self._collision(npc2)])
        document.assertions.pass_conditions.append(lone)

        service.delete_entity(document, npc2)

        root = document.assertions.fail_conditions[-1]
        assert root.type == "any"
        assert [c.type for c in root.children] == ["collision", "collision"]
        assert root.children[0] is keep
        assert all(c.id != lone.id for c in document.assertions.pass_conditions)
        assert not self._errors(document)

    def test_nested_compositions_collapse_upward(self, tmp_path: Path) -> None:
        service, document, cut_in = self._setup(tmp_path)
        reaction = service.add_action(document, "set_speed", "ego")

        def waits() -> ConditionNode:
            return ConditionNode(
                type="action_state",
                params={"action": cut_in, "state": "completeState"},
            )

        elapsed = ConditionNode(type="elapsed_time")
        # ALL[ ANY[waits, NOT[waits]], ALL[elapsed, sticky[waits]] ]
        reaction.trigger = ConditionNode(
            type="all",
            children=[
                ConditionNode(
                    type="any",
                    children=[
                        waits(),
                        ConditionNode(type="not", children=[waits()]),
                    ],
                ),
                ConditionNode(
                    type="all",
                    children=[
                        elapsed,
                        ConditionNode(type="sticky", children=[waits()]),
                    ],
                ),
            ],
        )

        service.delete_action(document, cut_in)

        # The ANY lost every child, the inner ALL kept only the elapsed time,
        # and the outer ALL was left with that alone.
        assert reaction.trigger is elapsed
        assert not self._errors(document)

    def test_a_trigger_that_only_named_the_action_goes(self, tmp_path: Path) -> None:
        service, document, cut_in = self._setup(tmp_path)
        reaction = service.add_action(document, "set_speed", "ego")
        waits = service.add_condition(
            document, f"trigger:{reaction.id}", "action_state"
        )
        waits.params.update({"action": cut_in, "state": "completeState"})

        service.delete_action(document, cut_in)

        assert reaction.trigger is None
        assert not self._errors(document)

    def test_a_short_composition_left_short_by_the_author_is_kept(
        self, tmp_path: Path
    ) -> None:
        """Only a node that lost a child collapses: a draft's one-child ALL
        whose grandchild was pruned stays for the author to finish."""
        service, document, _ = self._setup(tmp_path)
        npc2 = service.add_entity(document, "vehicle").id
        keep = self._collision("npc1")
        inner = ConditionNode(type="any", children=[keep, self._collision(npc2)])
        draft = ConditionNode(type="all", children=[inner])
        document.assertions.fail_conditions.append(draft)

        service.delete_entity(document, npc2)

        assert document.assertions.fail_conditions[-1] is draft
        assert draft.children == [keep]

    def test_a_waypoint_condition_keeps_what_did_not_name_the_entity(
        self, tmp_path: Path
    ) -> None:
        service, document, _ = self._setup(tmp_path)
        npc2 = service.add_entity(document, "vehicle").id
        routing = service.add_action(document, "routing", "ego")
        keep = self._collision("npc1")
        routing.advance_conditions.append(
            VertexCondition(
                vertex=1,
                condition=ConditionNode(
                    type="any", children=[keep, self._collision(npc2)]
                ),
            )
        )

        service.delete_entity(document, npc2)

        assert [g.vertex for g in routing.advance_conditions] == [1]
        assert routing.advance_conditions[0].condition is keep

    def test_a_waypoint_condition_that_only_named_the_entity_goes(
        self, tmp_path: Path
    ) -> None:
        service, document, _ = self._setup(tmp_path)
        npc2 = service.add_entity(document, "vehicle").id
        routing = service.add_action(document, "routing", "ego")
        routing.advance_conditions.append(
            VertexCondition(
                vertex=1,
                condition=ConditionNode(type="not", children=[self._collision(npc2)]),
            )
        )
        routing.advance_conditions.append(
            VertexCondition(vertex=2, condition=self._collision("npc1"))
        )

        service.delete_entity(document, npc2)

        assert [g.vertex for g in routing.advance_conditions] == [2]

    def test_an_untouched_tree_is_left_as_it_was(self, tmp_path: Path) -> None:
        service, document, _ = self._setup(tmp_path)
        npc2 = service.add_entity(document, "vehicle").id
        root = ConditionNode(
            type="any", children=[self._collision("npc1"), self._collision("ego")]
        )
        document.assertions.fail_conditions.append(root)
        dumped = root.model_dump()

        service.delete_entity(document, npc2)

        assert document.assertions.fail_conditions[-1] is root
        assert root.model_dump() == dumped


class TestActionEditing:
    def test_add_update_and_delete(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "turn", "actor": "ego"}
        )
        document = _document(store, draft_id)
        action = next(a for a in document.actions if a.type == "turn")

        client.post(
            f"/draft/{draft_id}/action/{action.id}",
            data={
                "title": "Turn right",
                "actor": "ego",
                "direction": "right",
                "search_distance": "120",
                "phase": "post_tick",
                "once": "on",
            },
        )
        updated = _action(store, draft_id, action.id)
        assert updated.title == "Turn right"
        assert updated.params == {"direction": "right", "search_distance": 120.0}
        assert updated.phase == "post_tick"

        client.post(f"/draft/{draft_id}/action/{action.id}/delete")
        assert _document(store, draft_id).action(action.id) is None

    def test_unchecking_once_is_stored(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        action = _document(store, draft_id).actions[0]
        client.post(f"/draft/{draft_id}/action/{action.id}", data={"direction": "left"})
        assert _action(store, draft_id, action.id).once is False

    def test_an_action_that_cannot_repeat_offers_no_fire_only_once(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Its constructor takes no ``once`` (#966): the checkbox would be
        dropped by the builder, and leaving it out of the form must not store
        ``once: false`` either."""
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "stalled_object", "actor": "npc1"},
        )
        stalled = next(
            a for a in _document(store, draft_id).actions if a.type == "stalled_object"
        )
        page = client.get(f"/draft/{draft_id}?selected={stalled.id}").text
        assert "Fire only once" not in page
        client.post(f"/draft/{draft_id}/action/{stalled.id}", data={"s": "5.0"})
        assert _action(store, draft_id, stalled.id).once is True

        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "turn", "actor": "ego"}
        )
        turn = next(a for a in _document(store, draft_id).actions if a.type == "turn")
        assert (
            "Fire only once" in client.get(f"/draft/{draft_id}?selected={turn.id}").text
        )

    def test_checking_overrides_is_stored_where_it_means_something(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "turn", "actor": "ego"}
        )
        turn = next(a for a in _document(store, draft_id).actions if a.type == "turn")
        page = client.get(f"/draft/{draft_id}?selected={turn.id}").text
        assert "Override a running action" in page
        client.post(
            f"/draft/{draft_id}/action/{turn.id}",
            data={"direction": "left", "overrides": "on"},
        )
        assert _action(store, draft_id, turn.id).overrides is True
        client.post(f"/draft/{draft_id}/action/{turn.id}", data={"direction": "left"})
        assert _action(store, draft_id, turn.id).overrides is False

    def test_an_action_on_no_entity_offers_no_override(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(f"/draft/{draft_id}/action", data={"type_id": "environment"})
        weather = next(
            a for a in _document(store, draft_id).actions if a.type == "environment"
        )
        page = client.get(f"/draft/{draft_id}?selected={weather.id}").text
        assert "Override a running action" not in page
        client.post(f"/draft/{draft_id}/action/{weather.id}", data={"overrides": "on"})
        assert _action(store, draft_id, weather.id).overrides is False

    def test_moving_an_action_changes_layout_only(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "turn", "actor": "npc1"}
        )
        document = _document(store, draft_id)
        before = [a.id for a in document.actions_for("npc1")]

        client.post(f"/draft/{draft_id}/action/{before[1]}/move", data={"delta": "-1"})
        after_document = _document(store, draft_id)
        # Nothing sequences these two, so they may share a step -- moving one
        # onto the other no longer pushes it aside.
        assert after_document.ui.column_of(before[0]) == after_document.ui.column_of(
            before[1]
        )
        assert len(after_document.action_slots("npc1")[0]) == 2
        # The semantic content is untouched: same actions, same triggers.
        assert {a.id for a in after_document.actions} == {
            a.id for a in document.actions
        }


class TestFieldsAFormCannotLeaveUnset:
    """A post of the inspector stores only what the author chose (#1135).

    The form auto-posts on every change, so a control that cannot show a
    field's stored value posts something else on the next unrelated edit.
    """

    @pytest.mark.parametrize(
        ("type_id", "actor"),
        [("traffic_parameters", ""), ("vehicle_parameters", "npc1")],
    )
    def test_a_nullable_bool_round_trips_as_unset(
        self,
        client: TestClient,
        store: DraftStore,
        draft_id: str,
        type_id: str,
        actor: str,
    ) -> None:
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": type_id, "actor": actor}
        )
        node = next(a for a in _document(store, draft_id).actions if a.type == type_id)
        assert node.params["lane_changes"] is None
        assert node.params["follow_visibility"] is None

        data = _inspector_post(client, draft_id, "action", node.id)
        # A three-way select, showing "keep the run's", not a checkbox.
        assert data["lane_changes"] == ""
        assert data["follow_visibility"] == ""
        data["speed_factor_mean"] = "1.2"
        client.post(f"/draft/{draft_id}/action/{node.id}", data=data)

        params = _action(store, draft_id, node.id).params
        assert params["speed_factor_mean"] == 1.2
        assert params["lane_changes"] is None
        assert params["follow_visibility"] is None

    def test_a_nullable_bool_stores_on_off_and_unset(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(f"/draft/{draft_id}/action", data={"type_id": "traffic_parameters"})
        node = next(
            a
            for a in _document(store, draft_id).actions
            if a.type == "traffic_parameters"
        )
        url = f"/draft/{draft_id}/action/{node.id}"

        client.post(url, data={"lane_changes": "off", "follow_visibility": "on"})
        params = _action(store, draft_id, node.id).params
        assert params["lane_changes"] is False
        assert params["follow_visibility"] is True
        # The inspector shows what is stored, so the next post keeps it.
        data = _inspector_post(client, draft_id, "action", node.id)
        assert (data["lane_changes"], data["follow_visibility"]) == ("off", "on")

        # A post that leaves the field out keeps the stored value ...
        client.post(url, data={"speed_factor_mean": "0.9"})
        params = _action(store, draft_id, node.id).params
        assert params["lane_changes"] is False
        assert params["follow_visibility"] is True

        # ... and only the blank choice puts it back to the run's.
        client.post(url, data={"lane_changes": "", "follow_visibility": ""})
        params = _action(store, draft_id, node.id).params
        assert params["lane_changes"] is None
        assert params["follow_visibility"] is None

    def test_what_the_bool_controls_post_validates(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The editor's own output is never refused by the bool check (#1459):
        a checkbox checked and cleared, a nullable select on, off and blank."""
        for type_id in ("traffic_signal", "traffic_parameters"):
            client.post(
                f"/draft/{draft_id}/action", data={"type_id": type_id, "actor": ""}
            )
        nodes = {
            a.type: a.id
            for a in _document(store, draft_id).actions
            if a.type in ("traffic_signal", "traffic_parameters")
        }
        signal_url = f"/draft/{draft_id}/action/{nodes['traffic_signal']}"
        traffic_url = f"/draft/{draft_id}/action/{nodes['traffic_parameters']}"

        def bool_issues() -> list[str]:
            return [
                f"{i.path}: {i.message}"
                for i in validate_document(_document(store, draft_id)).issues
                if "true or false" in i.message
            ]

        for node_id in nodes.values():
            data = _inspector_post(client, draft_id, "action", node_id)
            client.post(f"/draft/{draft_id}/action/{node_id}", data=data)
        assert _action(store, draft_id, nodes["traffic_signal"]).params["freeze"]
        assert bool_issues() == []

        data = _inspector_post(client, draft_id, "action", nodes["traffic_signal"])
        data.pop("freeze", None)  # the box cleared
        client.post(signal_url, data=data)
        stored = _action(store, draft_id, nodes["traffic_signal"]).params
        assert stored["freeze"] is False
        assert bool_issues() == []

        for choice, expected in (("on", True), ("off", False), ("", None)):
            client.post(traffic_url, data={"lane_changes": choice})
            stored = _action(store, draft_id, nodes["traffic_parameters"]).params
            assert stored["lane_changes"] is expected
            assert bool_issues() == []

    @pytest.mark.parametrize(
        ("spelling", "expected"),
        [
            ("false", False),
            ("OFF", False),
            ("0", False),
            ("no", False),
            ("yes", True),
            (" On ", True),
            ("1", True),
        ],
    )
    def test_a_hand_written_bool_shows_what_the_compiler_reads(
        self,
        client: TestClient,
        store: DraftStore,
        draft_id: str,
        spelling: str,
        expected: bool,
    ) -> None:
        """A bool spelled in text renders as the compiler reads it (#1462): a
        checkbox for ``"false"`` is unchecked, so the next post keeps it off,
        and a nullable select shows On or Off, not by the text's truthiness."""
        for type_id in ("traffic_signal", "traffic_parameters"):
            client.post(
                f"/draft/{draft_id}/action", data={"type_id": type_id, "actor": ""}
            )
        draft = _draft(store, draft_id)
        nodes = {
            a.type: a
            for a in draft.document.actions
            if a.type in ("traffic_signal", "traffic_parameters")
        }
        nodes["traffic_signal"].params["freeze"] = spelling
        nodes["traffic_parameters"].params["lane_changes"] = spelling
        store.save(draft)
        signal_id = nodes["traffic_signal"].id
        traffic_id = nodes["traffic_parameters"].id

        data = _inspector_post(client, draft_id, "action", signal_id)
        assert ("freeze" in data) is expected
        client.post(f"/draft/{draft_id}/action/{signal_id}", data=data)
        assert _action(store, draft_id, signal_id).params["freeze"] is expected

        data = _inspector_post(client, draft_id, "action", traffic_id)
        assert data["lane_changes"] == ("on" if expected else "off")
        client.post(f"/draft/{draft_id}/action/{traffic_id}", data=data)
        assert _action(store, draft_id, traffic_id).params["lane_changes"] is expected

    def test_a_blank_bool_checkbox_shows_its_default(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Blank text is the field's default to the compiler, so to the box."""
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "traffic_signal", "actor": ""},
        )
        draft = _draft(store, draft_id)
        node = next(a for a in draft.document.actions if a.type == "traffic_signal")
        node.params["freeze"] = ""
        store.save(draft)
        data = _inspector_post(client, draft_id, "action", node.id)
        # freeze defaults to True.
        assert data.get("freeze") == "on"

    def test_a_forged_bool_post_is_refused_not_stored_as_off(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "traffic_parameters", "actor": ""},
        )
        node = next(
            a
            for a in _document(store, draft_id).actions
            if a.type == "traffic_parameters"
        )
        client.post(f"/draft/{draft_id}/action/{node.id}", data={"lane_changes": "on"})
        client.post(
            f"/draft/{draft_id}/action/{node.id}", data={"lane_changes": "keep"}
        )
        assert _action(store, draft_id, node.id).params["lane_changes"] is True

    def test_a_required_select_with_no_value_stores_nothing(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """An unset ``location`` shows a placeholder, not its first option."""
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "adversarial_brake", "actor": "npc1"},
        )
        node = next(
            a
            for a in _document(store, draft_id).actions
            if a.type == "adversarial_brake"
        )
        assert node.params["location"] is None

        body = client.get(f"/draft/{draft_id}/inspector/{node.id}").text
        select = body.split('name="location"')[1].split("</select>")[0]
        assert re.search(r'<option value="" selected disabled>', select)
        assert len(re.findall(r"\bselected\b", select)) == 1

        data = _inspector_post(client, draft_id, "action", node.id)
        assert "location" not in data
        client.post(f"/draft/{draft_id}/action/{node.id}", data=data)
        assert _action(store, draft_id, node.id).params["location"] is None
        issues = validate_document(_document(store, draft_id)).issues
        assert any(
            i.object_id == node.id and i.message == "Where is required." for i in issues
        )

        client.post(f"/draft/{draft_id}/action/{node.id}", data={"location": "any"})
        assert _action(store, draft_id, node.id).params["location"] == "any"
        select = (
            client.get(f"/draft/{draft_id}/inspector/{node.id}")
            .text.split('name="location"')[1]
            .split("</select>")[0]
        )
        assert "disabled" not in select
        assert re.search(r'<option value="any"\s+selected>', select)

    def test_a_select_shows_a_stored_value_it_does_not_offer(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A hand-edited value outside the options round-trips, not the first."""
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "adversarial_brake", "actor": "npc1"},
        )
        node = next(
            a
            for a in _document(store, draft_id).actions
            if a.type == "adversarial_brake"
        )
        client.post(f"/draft/{draft_id}/action/{node.id}", data={"location": "parking"})
        data = _inspector_post(client, draft_id, "action", node.id)
        assert data["location"] == "parking"

    def test_an_entity_the_document_lacks_survives_a_save(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Shown as "choose", it was cleared by the next post (#1519)."""
        draft = _draft(store, draft_id)
        trigger = _present(draft.document.actions[0].trigger, "trigger")
        node = next(c for c in trigger.children if c.type == "entity_distance")
        node.params["source"] = "ghost"
        store.save(draft)

        body = client.get(f"/draft/{draft_id}/inspector/{node.id}").text
        select = body.split('name="source"')[1].split("</select>")[0]
        assert '<option value="ghost" selected>' in select
        assert "no such entity" in select

        data = _inspector_post(client, draft_id, "condition", node.id)
        assert data["source"] == "ghost"
        client.post(f"/draft/{draft_id}/condition/{node.id}", data=data)
        assert _condition(store, draft_id, node.id).params["source"] == "ghost"

    def test_an_action_the_document_lacks_survives_a_save(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The action picker keeps an unknown id as the entity picker does."""
        client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": "pass", "type_id": "action_state"},
        )
        draft = _draft(store, draft_id)
        node = draft.document.assertions.pass_conditions[-1]
        assert node.type == "action_state"
        node.params["action"] = "deleted_action"
        store.save(draft)

        body = client.get(f"/draft/{draft_id}/inspector/{node.id}").text
        select = body.split('name="action"')[1].split("</select>")[0]
        assert '<option value="deleted_action" selected>' in select
        assert "no such action" in select

        data = _inspector_post(client, draft_id, "condition", node.id)
        assert data["action"] == "deleted_action"
        client.post(f"/draft/{draft_id}/condition/{node.id}", data=data)
        assert _condition(store, draft_id, node.id).params["action"] == "deleted_action"

    def test_a_known_entity_shows_no_extra_option(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        trigger = _present(_document(store, draft_id).actions[0].trigger, "trigger")
        node = next(c for c in trigger.children if c.type == "entity_distance")
        body = client.get(f"/draft/{draft_id}/inspector/{node.id}").text
        select = body.split('name="source"')[1].split("</select>")[0]
        assert "no such entity" not in select
        assert len(re.findall(r"\bselected\b", select)) == 1


class TestPredicateEditing:
    def test_a_second_trigger_condition_wraps_both_in_all(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        document = _document(store, draft_id)
        action = document.actions[0]
        assert action.trigger is not None
        assert action.trigger.type == "all"

        client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": f"trigger:{action.id}", "type_id": "speed"},
        )
        trigger = _present(_action(store, draft_id, action.id).trigger, "trigger")
        assert [c.type for c in trigger.children] == [
            "entity_distance",
            "ttc",
            "speed",
        ]

    def test_a_wrapper_refuses_a_second_child(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/condition", data={"slot": "fail", "type_id": "not"}
        )
        wrapper = _document(store, draft_id).assertions.fail_conditions[-1]
        client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": f"node:{wrapper.id}", "type_id": "collision"},
        )
        response = client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": f"node:{wrapper.id}", "type_id": "collision"},
        )
        assert "already has its" in response.text
        assert len(_condition(store, draft_id, wrapper.id).children) == 1

    def test_a_metric_is_offered_only_as_a_fail_condition(
        self, client: TestClient, draft_id: str
    ) -> None:
        """#2316: a condition judged once the run is over is no trigger, child
        of a composition or pass condition, so those pickers leave it out."""
        body = client.get(f"/draft/{draft_id}").text
        offered: dict[str, bool] = {}
        pickers = re.findall(
            rf'<form hx-post="/draft/{draft_id}/condition"[^>]*>.*?</form>', body, re.S
        )
        for form in pickers:
            slot = re.search(r'name="slot" value="([^"]*)"', form)
            assert slot is not None
            offered[slot.group(1).split(":")[0]] = 'value="metric"' in form
        assert offered["fail"]
        assert not offered["pass"]
        assert not offered["trigger"]
        assert not offered["node"]

    def test_pass_and_fail_conditions_can_be_added_and_edited(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/condition",
            data={"slot": "pass", "type_id": "elapsed_time"},
        )
        node = _document(store, draft_id).assertions.pass_conditions[-1]
        client.post(
            f"/draft/{draft_id}/condition/{node.id}",
            data={"rule": "greater_than", "duration_seconds": "12"},
        )
        updated = _condition(store, draft_id, node.id)
        # The tolerance a form left blank keeps its default (#2717).
        assert updated.params == {
            "rule": "greater_than",
            "duration_seconds": 12.0,
            "tolerance": 1e-6,
        }

    def test_deleting_the_only_trigger_condition_clears_the_trigger(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        action = _document(store, draft_id).actions[0]
        trigger = _present(action.trigger, "trigger")
        client.post(f"/draft/{draft_id}/condition/{trigger.id}/delete")
        assert _action(store, draft_id, action.id).trigger is None


class TestLaneletSearches:
    """Every lanelet a document names is chosen the same way.

    The spawn could be searched for years before anything else could, because
    the panel that asks was written into the entity inspector rather than into
    the picker every lanelet field opens.
    """

    @staticmethod
    def _lane_condition(store: DraftStore, draft_id: str) -> ConditionNode:
        """The starter's PASS assertion names a lanelet; return that node."""
        return _document(store, draft_id).assertions.pass_conditions[0].children[0]

    def test_a_condition_lanelet_is_offered_the_same_choice_as_a_spawn(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        node = self._lane_condition(store, draft_id)
        body = client.get(f"/draft/{draft_id}/inspector/{node.id}").text
        picker = body.split('id="picker-lanelet_id"', 1)[1]
        column = body.split('id="picker-lanelet_id"', 1)[0]

        group = f"lanelet_mode_{node.id}_lanelet_id"
        assert f'name="{group}"' in picker
        assert f'name="{group}"' not in column
        assert f'"slot": "{node.id}.lanelet_id"' in picker

    def test_a_goal_is_offered_the_same_choice_as_a_spawn(
        self, client: TestClient, draft_id: str
    ) -> None:
        body = client.get(f"/draft/{draft_id}/inspector/ego").text
        picker = body.split('id="picker-goal_lanelet_id"', 1)[1]
        assert 'name="lanelet_mode_ego_goal"' in picker
        assert '"slot": "ego.goal"' in picker

    def test_a_set_of_lanelets_is_picked_by_hand(
        self, client: TestClient, draft_id: str
    ) -> None:
        """A search names one lanelet per run, so it cannot fill a set."""
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        picker = body.split('id="picker-map_no_3d_model_lanelet_ids"', 1)[1]
        assert "How this lanelet is chosen" not in picker
        assert "data-picks-many" in picker

    def test_a_condition_lanelet_can_be_searched_for(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The whole point: a constraint tree on something that is not a spawn."""
        node = self._lane_condition(store, draft_id)
        slot = f"{node.id}.lanelet_id"

        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": slot, "mode": "constraint_search"},
        )
        client.post(
            f"/draft/{draft_id}/constraint",
            data={"slot": slot, "type_id": "is_junction"},
        )

        stored = _condition(store, draft_id, node.id).searches["lanelet_id"]
        assert stored.mode == "constraint_search"
        assert [c.type for c in stored.constraints] == ["is_junction"]

    def test_a_search_survives_a_flip_back_to_fixed(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Changing one's mind twice must not cost the tree already written."""
        node = self._lane_condition(store, draft_id)
        slot = f"{node.id}.lanelet_id"
        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": slot, "mode": "constraint_search"},
        )
        client.post(
            f"/draft/{draft_id}/constraint",
            data={"slot": slot, "type_id": "is_junction"},
        )
        client.post(
            f"/draft/{draft_id}/lanelet-mode", data={"slot": slot, "mode": "fixed"}
        )

        stored = _condition(store, draft_id, node.id).searches["lanelet_id"]
        assert stored.mode == "fixed"
        assert [c.type for c in stored.constraints] == ["is_junction"]

    def test_a_goal_can_be_searched_for_before_one_is_pinned(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The search is *how* a goal is chosen, so it cannot need one first."""
        client.post(f"/draft/{draft_id}/entity/ego", data={"goal_lanelet_id": ""})
        assert _entity(store, draft_id, "ego").goal is None

        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": "ego.goal", "mode": "constraint_search"},
        )
        goal = _present(_entity(store, draft_id, "ego").goal, "goal")
        assert goal.mode == "constraint_search"

    def test_a_searched_condition_lanelet_reaches_the_sweeper(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A search is only real if the exported config can be swept on it."""
        from autoware_carla_scenario.authoring.hydra_config import (
            build_scenario_config,
        )

        node = self._lane_condition(store, draft_id)
        slot = f"{node.id}.lanelet_id"
        # The starter already searches NPC1's spawn, and the sweeper drives one
        # key per run; pin it so this search is the one that is driven.
        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": "npc1.spawn", "mode": "fixed"},
        )
        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": slot, "mode": "constraint_search"},
        )
        client.post(
            f"/draft/{draft_id}/constraint",
            data={"slot": slot, "type_id": "is_junction"},
        )

        config = build_scenario_config(_document(store, draft_id))
        key = f"scenario.param_overrides.{node.id}.lanelet_id"
        assert config["sweep"]["constraints"] == {key: [{"type": "is_junction"}]}
        # And the key it writes to is declared, or Hydra's struct mode refuses
        # it -- null, the document's, unless the sweeper sets it.
        assert config["scenario"]["param_overrides"][node.id] == {"lanelet_id": None}

    def test_no_inspector_nests_a_form_inside_another(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The whole reason the pickers are rendered outside the forms.

        A search is made of forms -- one per constraint node, one to add one --
        and a nested `<form>` is dropped by the parser, so the controls inside
        it simply stop submitting. It fails silently, hence the test.
        """
        from html.parser import HTMLParser

        class _Nesting(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.depth = 0
                self.nested = 0

            def handle_starttag(self, tag: str, attrs: object) -> None:
                if tag == "form":
                    self.nested += 1 if self.depth else 0
                    self.depth += 1

            def handle_endtag(self, tag: str) -> None:
                if tag == "form":
                    self.depth = max(0, self.depth - 1)

        node = self._lane_condition(store, draft_id)
        # With a search open, which is when the picker holds the most forms.
        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": f"{node.id}.lanelet_id", "mode": "constraint_search"},
        )
        client.post(
            f"/draft/{draft_id}/constraint",
            data={"slot": f"{node.id}.lanelet_id", "type_id": "lanelet_length"},
        )

        for target in ("scenario", "ego", "npc1", node.id):
            parser = _Nesting()
            parser.feed(client.get(f"/draft/{draft_id}/inspector/{target}").text)
            assert parser.nested == 0, f"{target} nests a form"

    def test_a_second_search_is_reported_rather_than_dropped(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        node = self._lane_condition(store, draft_id)
        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": f"{node.id}.lanelet_id", "mode": "constraint_search"},
        )
        client.post(
            f"/draft/{draft_id}/constraint",
            data={"slot": f"{node.id}.lanelet_id", "type_id": "is_junction"},
        )
        report = validate_document(_document(store, draft_id))
        assert report.ok
        assert any("searches one lanelet" in i.message for i in report.warnings)


class TestSpawnConstraints:
    def test_constraints_nest_and_delete(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        root = _entity(store, draft_id, "npc1").spawn.constraints[0]

        client.post(
            f"/draft/{draft_id}/constraint",
            data={
                "slot": "npc1.spawn",
                "type_id": "lanelet_length",
                "parent_id": root.id,
            },
        )
        added = _entity(store, draft_id, "npc1").spawn.constraints[0].constraints[-1]
        assert added.type == "lanelet_length"

        client.post(
            f"/draft/{draft_id}/constraint/{added.id}",
            data={"rule": "less_than", "value": "42.5", "selected": "npc1"},
        )
        updated = _entity(store, draft_id, "npc1").spawn.constraints[0].constraints[-1]
        assert updated.params == {"rule": "less_than", "value": 42.5}

        client.post(
            f"/draft/{draft_id}/constraint/{added.id}/delete", data={"selected": "npc1"}
        )
        remaining = _entity(store, draft_id, "npc1").spawn.constraints[0]
        assert added.id not in {n.id for n in remaining.walk()}

    def test_the_editor_uses_the_sweepers_own_syntax(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """No GUI-only constraint engine: the tree must parse with the sweeper."""
        from autoware_carla_scenario.sweeper.constraints import parse_constraint

        for node in _entity(store, draft_id, "npc1").spawn.constraints:
            assert parse_constraint(node.to_sweep_dict()) is not None

    def test_preview_without_a_loaded_map_still_describes_the_constraints(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Constraint editing must not wait on a Lanelet2 map."""
        from autoware_carla_scenario.editor import map_preview

        map_preview.clear_cache()
        response = client.post(
            f"/draft/{draft_id}/lanelet-preview", data={"slot": "npc1.spawn"}
        )
        assert response.status_code == 200
        assert "Not evaluated yet" in response.text
        assert "Preview matches" in response.text

    def test_the_map_is_served_for_the_wasm_viewer(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The viewer parses the .osm in the browser, so the editor serves it."""
        response = client.get(f"/draft/{draft_id}/map.osm")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/xml")
        assert b"<osm" in response.content[:512]

    def test_a_scenario_without_a_map_file_cannot_serve_one(
        self, client: TestClient, draft_id: str
    ) -> None:
        client.post(f"/draft/{draft_id}/scenario", data={"map_lanelet2_path": ""})
        response = client.get(f"/draft/{draft_id}/map.osm")
        assert response.status_code == 404
        assert "Lanelet2" in response.text

    def test_the_picker_hands_the_viewer_what_it_needs(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The data attributes on the frame are the whole client-side contract."""
        body = client.get(f"/draft/{draft_id}/inspector/npc1").text
        assert 'data-map-src="/draft/%s/map.osm"' % draft_id in body
        assert 'data-picks-into="pick-spawn_lanelet_id"' in body
        assert "data-highlight=" in body
        assert "hakuturu583.github.io/simple_lanelet2/viewer.js" in body

    def test_the_viewer_frame_is_hidden_until_the_module_loads(
        self, client: TestClient, draft_id: str
    ) -> None:
        """An empty box where a map should be is worse than no box."""
        body = client.get(f"/draft/{draft_id}/inspector/npc1").text
        assert '<div class="ed-map-frame ed-map-full" hidden' in body
        # The viewer is the only renderer; nothing is drawn server-side to sit
        # underneath it and be mistaken for a second map.
        assert "data-map-fallback" not in body
        assert "<svg viewBox" not in body

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_a_blank_viewer_setting_is_unset(
        self, monkeypatch: pytest.MonkeyPatch, blank: str
    ) -> None:
        """Blank reads as unset, as for the other editor variables (#2166)."""
        from autoware_carla_scenario.editor.app import (
            DEFAULT_MAP_VIEWER_URL,
            MAP_VIEWER_ENV,
            map_viewer_url,
        )

        monkeypatch.setenv(MAP_VIEWER_ENV, blank)
        assert map_viewer_url() == DEFAULT_MAP_VIEWER_URL

    def test_a_self_hosted_viewer_can_be_configured(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.editor import map_preview
        from autoware_carla_scenario.editor.app import MAP_VIEWER_ENV, create_app

        monkeypatch.setenv(MAP_VIEWER_ENV, "/vendor/viewer.js")
        map_preview.clear_cache()
        client = TestClient(
            create_app(draft_dir=tmp_path / "drafts"), base_url="http://127.0.0.1"
        )
        draft_id = (
            client.post("/new", data={"kind": "cut_in"}, follow_redirects=False)
            .headers["location"]
            .rsplit("/", 1)[-1]
        )
        body = client.get(f"/draft/{draft_id}/inspector/npc1").text
        assert 'data-map-viewer="/vendor/viewer.js"' in body

    def test_a_fixed_spawn_outlines_the_lanelet_it_pins(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Nothing is evaluated for it: the pinned id is what the map outlines."""
        body = client.get(f"/draft/{draft_id}/inspector/ego").text
        picker = body.split('id="picker-spawn_lanelet_id"', 1)[1]

        assert 'data-highlight="183"' in picker  # the ego's fixed spawn lanelet
        # No match readout: there are no constraints to match.
        assert "picker-matches" not in picker

    def test_a_constraint_search_outlines_its_matches(
        self, client: TestClient, draft_id: str
    ) -> None:
        """What the single highlight channel means has to follow the mode.

        Under a search it is the matches; mixing the current spawn in would
        paint it the same colour and claim it is one of them.
        """
        from autoware_carla_scenario.editor import map_preview

        map_preview.clear_cache()
        body = client.post(
            f"/draft/{draft_id}/lanelet-preview",
            data={"slot": "npc1.spawn", "load_map": "1"},
        ).text
        highlight = body.split('data-picker-highlight="')[1].split('"')[0]
        matched = body.split("Matched IDs")[1]
        assert highlight, "a search with matches must outline them"
        assert all(f"{i}" in matched for i in highlight.split(",")[:5])

    def test_preview_reports_an_unloadable_map_without_failing(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        from autoware_carla_scenario.editor import map_preview

        map_preview.clear_cache()
        client.post(
            f"/draft/{draft_id}/scenario",
            data={"map_lanelet2_path": "", "map_xodr_path": ""},
        )
        response = client.post(
            f"/draft/{draft_id}/lanelet-preview",
            data={"slot": "npc1.spawn", "load_map": "1"},
        )
        assert response.status_code == 200
        assert "no map configured" in response.text


class TestScenarioMetadata:
    def test_updating_scenario_fields(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/scenario",
            data={
                "title": "Cut in v2",
                "scenario_id": "cut_in_v2",
                "description": "desc",
                "timeout_seconds": "45",
                "map_group": "nishishinjuku",
                "map_name": "NishishinjukuMap",
                "map_no_3d_model_lanelet_ids": "3, 4, 41",
            },
        )
        document = _document(store, draft_id)
        assert (document.id, document.title, document.timeout_seconds) == (
            "cut_in_v2",
            "Cut in v2",
            45.0,
        )
        assert document.map.no_3d_model_lanelet_ids == [3, 4, 41]

    @pytest.mark.parametrize("ids", ["12, 3.5", "12 abc"])
    def test_a_bad_excluded_lanelet_id_is_explained_and_not_stored(
        self, client: TestClient, store: DraftStore, draft_id: str, ids: str
    ) -> None:
        """A typo in the id list is an inline error, not an HTTP 500 (#1518)."""
        client.post(
            f"/draft/{draft_id}/scenario",
            data={"map_no_3d_model_lanelet_ids": "3, 4"},
        )
        response = client.post(
            f"/draft/{draft_id}/scenario",
            data={"title": "Renamed", "map_no_3d_model_lanelet_ids": ids},
        )
        assert response.status_code == 200
        bad = ids.split()[-1]
        assert f"Excluded lanelet IDs: must be whole numbers, got {bad!r}" in (
            html.unescape(response.text)
        )
        document = _document(store, draft_id)
        assert document.map.no_3d_model_lanelet_ids == [3, 4]
        assert document.title != "Renamed"

    def test_a_reference_is_not_an_excluded_lanelet_list(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The map's own list cannot name itself: refused beside the field,
        not dropped (#2235)."""
        client.post(
            f"/draft/{draft_id}/scenario",
            data={"map_no_3d_model_lanelet_ids": "3, 4"},
        )
        ref = "${map.no_3d_model_lanelet_ids}"
        response = client.post(
            f"/draft/{draft_id}/scenario",
            data={"title": "Renamed", "map_no_3d_model_lanelet_ids": ref},
        )
        assert response.status_code == 200
        assert f"Excluded lanelet IDs: must be whole numbers, got {ref!r}" in (
            html.unescape(response.text)
        )
        assert _document(store, draft_id).map.no_3d_model_lanelet_ids == [3, 4]

    def test_an_invalid_identifier_is_refused(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        response = client.post(
            f"/draft/{draft_id}/scenario", data={"scenario_id": "Not Valid"}
        )
        assert "Scenario id" in response.text
        assert _document(store, draft_id).id == "my_cut_in"

    @pytest.mark.parametrize(
        ("field", "label"),
        [("map_name", "CARLA map name"), ("map_group", "Map group")],
    )
    def test_a_blank_map_name_or_group_is_refused_whole(
        self,
        client: TestClient,
        store: DraftStore,
        draft_id: str,
        field: str,
        label: str,
    ) -> None:
        before = _document(store, draft_id).map.model_copy()
        form = {
            "map_group": "other_group",
            "map_name": "OtherMap",
            "map_lanelet2_path": "elsewhere/lanelet2_map.osm",
            "map_xodr_path": "elsewhere/map.xodr",
            "title": "Renamed",
        }
        form[field] = "   "
        response = client.post(f"/draft/{draft_id}/scenario", data=form)
        assert response.status_code == 200
        assert f"{label} cannot be blank." in response.text
        # Nothing of the submission is kept -- neither a fallback name nor the
        # other fields -- so the map is still entirely the one it was.
        document = _document(store, draft_id)
        assert document.map == before
        assert document.title == "Cut in"

    def test_a_map_directory_outside_the_map_roots_is_not_resolved(
        self,
        client: TestClient,
        store: DraftStore,
        draft_id: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Resolving a typed directory globs it and reads its files, and the
        inspector shows what it found: held to the map roots (#2707)."""
        from autoware_carla_scenario.editor import map_preview

        roots = tmp_path / "roots"
        inside = roots / "insidemap"
        outside = tmp_path / "outside" / "secretdir"
        inside.mkdir(parents=True)
        outside.mkdir(parents=True)
        (inside / "inside_name.osm").write_text("<osm/>", encoding="utf-8")
        (outside / "private_name.osm").write_text("<osm/>", encoding="utf-8")
        monkeypatch.setenv(map_preview.MAP_ROOTS_ENV, str(roots))

        response = client.post(
            f"/draft/{draft_id}/scenario", data={"map_directory": str(outside)}
        )
        assert response.status_code == 200
        document = _document(store, draft_id)
        assert document.map.directory == str(outside)
        # The directory's name is not taken for the CARLA map name.
        assert document.map.name != "secretdir"
        assert map_preview.map_paths(document).lanelet2_path is None
        page = html.unescape(client.get(f"/draft/{draft_id}").text)
        assert "private_name" not in page
        assert 'value="secretdir"' not in page
        assert "outside the editor's map roots" in page

        # Inside the roots the same directory is resolved and named after.
        client.post(f"/draft/{draft_id}/scenario", data={"map_directory": str(inside)})
        document = _document(store, draft_id)
        assert document.map.name == "insidemap"
        assert map_preview.map_paths(document).lanelet2_path == (
            inside / "inside_name.osm"
        )
        assert "inside_name.osm" in client.get(f"/draft/{draft_id}").text

    def test_a_map_directory_that_cannot_be_stat_ed_leaves_the_draft_usable(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        # Before Python 3.14 stat-ing a name this long raises ENAMETOOLONG (an
        # unreadable directory or a stale NFS mount raises the same way).
        # Naming the map in the same form skipped the directory check, so the
        # draft was saved and its every page answered 500 from then on (#1963).
        # A name too long for the OS is now refused by the form (#2759), so
        # the draft keeps its map; one written by hand still renders.
        directory = "9" * 300
        for form in (
            {"map_directory": directory, "map_name": "Foo"},
            {"map_directory": "8" * 300},
        ):
            response = client.post(f"/draft/{draft_id}/scenario", data=form)
            assert response.status_code == 200
            assert "Map directory: the path is too long" in response.text
            assert _document(store, draft_id).map.directory is None
        draft = _draft(store, draft_id)
        draft.document.map.directory = directory
        store.save(draft)
        for page in (f"/draft/{draft_id}", f"/draft/{draft_id}/canvas"):
            response = client.get(page)
            assert response.status_code == 200, page
        # The form that fixes it is on the page, holding the bad directory,
        # and the fix is taken.
        inspector = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'name="map_directory"' in inspector and directory in inspector
        client.post(f"/draft/{draft_id}/scenario", data={"map_directory": ""})
        assert _document(store, draft_id).map.directory is None
        assert client.get(f"/draft/{draft_id}").status_code == 200

    @pytest.mark.parametrize(
        "route",
        [
            # Past Python's integer string limit: YAML's ValueError (#1963).
            "9" * 5000,
            "segments: [{kind: junction, turn: " + "9" * 5000 + "}]",
            # Not a date, though it reads as one: also a ValueError.
            "segments: 2001-13-45",
            # An explicit tag its value does not fit: a KeyError, an
            # IndexError and an AttributeError in PyYAML (#3112).
            "segments: []\nseed: !!bool maybe",
            "segments: []\nseed: !!int",
            "segments: []\nseed: !!timestamp foo",
        ],
    )
    def test_a_route_yaml_python_cannot_build_is_reported_not_stored(
        self, client: TestClient, store: DraftStore, draft_id: str, route: str
    ) -> None:
        before = _document(store, draft_id).route
        response = client.post(
            f"/draft/{draft_id}/scenario",
            data={"route_yaml": route, "title": "Renamed"},
        )
        assert response.status_code == 200
        assert "Route search: not YAML" in html.unescape(response.text)
        document = _document(store, draft_id)
        assert document.route == before
        assert document.title != "Renamed"

    def test_a_draft_file_python_cannot_build_is_not_a_500(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        path = store.path_for(draft_id)
        path.write_text(
            path.read_text(encoding="utf-8") + "huge: " + "9" * 5000 + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="not a draft"):
            store.get(draft_id)
        assert client.get(f"/draft/{draft_id}").status_code == 404
        assert client.get("/").status_code == 200

    def test_a_badly_tagged_draft_file_hides_no_other_draft(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        other = (
            client.post(
                "/new",
                data={"kind": "cut_in", "title": "Other"},
                follow_redirects=False,
            )
            .headers["location"]
            .rsplit("/", 1)[-1]
        )
        path = store.path_for(draft_id)
        path.write_text(
            "notes: !!bool maybe\n" + path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        assert client.get(f"/draft/{draft_id}").status_code == 404
        index = client.get("/")
        assert index.status_code == 200
        assert other in index.text
        assert draft_id not in index.text

    def test_an_invalid_value_a_model_refuses_is_reported(
        self,
        client: TestClient,
        store: DraftStore,
        draft_id: str,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # A handler that stores a form value unchecked reaches the model's own
        # validation; that must come back as a message, not a 500 -- and, as
        # it may be a handler's bug, still be logged.
        def _unchecked(
            self: EditorService, document: ScenarioDocument, form: Any
        ) -> None:
            document.timeout_seconds = form["timeout_seconds"]

        monkeypatch.setattr(EditorService, "update_scenario", _unchecked)
        before = _document(store, draft_id).timeout_seconds
        response = client.post(
            f"/draft/{draft_id}/scenario", data={"timeout_seconds": "soon"}
        )
        assert response.status_code == 200
        assert "Invalid value" in response.text
        assert "timeout_seconds" in response.text
        assert "soon" in response.text
        assert _document(store, draft_id).timeout_seconds == before
        assert any(
            record.exc_info and "timeout_seconds" in str(record.exc_info[1])
            for record in caplog.records
        )
        # A long value is cut short rather than echoed whole.
        response = client.post(
            f"/draft/{draft_id}/scenario", data={"timeout_seconds": "x" * 500}
        )
        assert response.status_code == 200
        assert "x" * 500 not in response.text
        assert "xxx..." in response.text


class TestValidateSaveExport:
    def test_validation_reports_a_clean_document(
        self, client: TestClient, draft_id: str
    ) -> None:
        assert "ready to export" in client.post(f"/draft/{draft_id}/validate").text

    def test_validation_reports_errors(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        draft = _draft(store, draft_id)
        draft.document.assertions.pass_conditions = []
        store.save(draft)
        response = client.post(f"/draft/{draft_id}/validate")
        assert "cannot be exported" in response.text

    def test_a_trigger_cycle_is_reported_and_the_draft_still_opens(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Two actions waiting on each other are shown as any error is (#2771).

        The canvas leaves their layout as it is
        (``ScenarioDocument.enforce_dependency_order``), so the draft opens.
        """
        draft = _draft(store, draft_id)
        first = draft.document.actions[0]
        second = ActionNode(
            type="set_speed", actor=first.actor, params={"target_speed_kmh": 20}
        )
        draft.document.actions.append(second)
        for action, other in ((first, second), (second, first)):
            action.trigger = ConditionNode(
                type="action_state",
                params={"action": other.id, "state": "completeState"},
            )
        store.save(draft)
        assert client.get(f"/draft/{draft_id}").status_code == 200
        text = html.unescape(client.post(f"/draft/{draft_id}/validate").text)
        assert "cannot be exported" in text
        assert f"{first.id} -> {second.id} -> {first.id}" in text

    def test_a_column_hint_out_of_range_still_opens(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A hand-edited ``column_hint: -1`` is clamped, not a 500 (#2771)."""
        path = store.path_for(draft_id)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        for node in raw["document"]["ui"]["nodes"].values():
            node["column_hint"] = -1
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert client.get(f"/draft/{draft_id}").status_code == 200
        assert client.get(f"/draft/{draft_id}/canvas").status_code == 200

    def test_a_built_in_scenario_id_is_an_error(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The id ``cut_in`` names a built-in scenario: stored, then refused (#1808)."""
        client.post(f"/draft/{draft_id}/scenario", data={"scenario_id": "cut_in"})
        assert _document(store, draft_id).id == "cut_in"
        response = client.post(f"/draft/{draft_id}/validate")
        text = html.unescape(response.text)
        assert "cannot be exported" in text
        assert "names a built-in scenario" in text

    def test_saving_a_draft_reports_where_it_went(
        self, client: TestClient, draft_id: str
    ) -> None:
        assert "Draft saved" in client.post(f"/draft/{draft_id}/save").text

    def test_deleting_a_draft_returns_to_the_list(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        response = client.post(f"/draft/{draft_id}/delete", follow_redirects=False)
        assert response.status_code == 303
        assert store.get(draft_id) is None

    def test_export_produces_a_downloadable_wheelhouse(
        self, client: TestClient, offline_export: None, draft_id: str
    ) -> None:
        """The report comes back with a link, and the link serves the wheelhouse.

        The editor is used from other machines on the LAN, so an export that
        only wrote a directory on the host would put the wheels somewhere the
        person exporting cannot reach.
        """
        response = client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
        assert response.status_code == 200
        assert "Wheelhouse exported" in response.text
        assert f"/draft/{draft_id}/wheelhouse.zip" in response.text
        # The report says how to install it, because that is the whole point.
        assert "pip install --no-index --find-links" in response.text
        # And under which interpreters, which is the other half of "can I
        # install this": these templates render with Jinja's default
        # undefined, so a field the report names but the result does not
        # carry comes out as a blank rather than an error.
        assert "3.10, 3.12" in response.text

        download = client.get(f"/draft/{draft_id}/wheelhouse.zip")
        assert download.status_code == 200
        assert download.headers["content-type"] == "application/zip"
        assert (
            'filename="my_cut_in-wheelhouse.zip"'
            in download.headers["content-disposition"]
        )

        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            names = archive.namelist()
        # One top-level directory, so unpacking does not spray wheels into the
        # CWD -- and one named after the scenario, so two of them can be
        # unpacked side by side.
        assert {n.split("/")[0] for n in names} == {"my_cut_in_scenario_wheelhouse"}
        assert any(n.endswith(".whl") for n in names)
        assert "my_cut_in_scenario_wheelhouse/requirements.txt" in names
        # Provenance travels in the download; the tree holding it is deleted.
        assert "my_cut_in_scenario_wheelhouse/manifest.yaml" in names

    @pytest.mark.parametrize(
        ("form", "tests_pass", "reported"),
        [
            ({"verify": "on", "run_tests": "on"}, True, "passed"),
            ({"verify": "on", "run_tests": "on"}, False, "failed"),
            ({"verify": "on"}, True, "not run"),
            ({}, True, "not run"),
        ],
    )
    def test_the_report_tells_failed_tests_from_tests_not_run(
        self,
        client: TestClient,
        offline_export: None,
        monkeypatch: pytest.MonkeyPatch,
        draft_id: str,
        form: dict[str, str],
        tests_pass: bool,
        reported: str,
    ) -> None:
        """A failed test run is not "not run" (#2166), and a skipped step says
        it was skipped."""
        import autoware_carla_scenario.authoring.package_export as module

        monkeypatch.setattr(
            module, "_run_tests", lambda root: (tests_pass, "$ pytest -q\n")
        )
        response = client.post(
            f"/draft/{draft_id}/export", data={"dev_mode": "on", **form}
        )
        assert response.status_code == 200
        text = html.unescape(response.text)
        assert f"<dt>Package tests</dt><dd>{reported}</dd>" in text
        if "verify" not in form:
            assert "'uv sync --locked' was skipped" in text
        elif "run_tests" not in form:
            assert "own tests were skipped" in text

    def test_the_uv_project_is_not_left_on_the_host(
        self, client: TestClient, offline_export: None, tmp_path: Path, draft_id: str
    ) -> None:
        """Only the wheelhouse outlives the request; the project it was built
        from is a build input and goes with the temporary directory."""
        client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
        packages = tmp_path / "packages"
        staged = sorted(str(p.relative_to(packages)) for p in packages.rglob("*"))
        assert staged == [draft_id, f"{draft_id}/my_cut_in-wheelhouse.zip"]

    def test_downloading_before_an_export_is_an_error_not_a_traceback(
        self, client: TestClient, draft_id: str
    ) -> None:
        """A stale or guessed link is a normal thing to click."""
        assert (
            "No exported wheelhouse"
            in client.get(f"/draft/{draft_id}/wheelhouse.zip").text
        )

    def test_a_failed_export_is_reported_as_a_failure(
        self, client: TestClient, store: DraftStore, tmp_path: Path, draft_id: str
    ) -> None:
        """No stubbing needed: validation refuses this before any tool runs."""
        draft = _draft(store, draft_id)
        draft.document.assertions.pass_conditions = []
        store.save(draft)
        response = client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
        assert "Export failed" in response.text
        assert not list((tmp_path / "packages").rglob("*.zip"))


class TestServiceGuards:
    def test_the_export_dir_follows_its_variable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The service's default is the app's, variable included (#2166)."""
        from autoware_carla_scenario.editor.app import EXPORT_DIR_ENV

        monkeypatch.setenv(EXPORT_DIR_ENV, str(tmp_path / "exports"))
        service = EditorService(DraftStore(tmp_path / "drafts"))
        assert service.export_dir == (tmp_path / "exports").resolve()
        monkeypatch.setenv(EXPORT_DIR_ENV, "  ")
        monkeypatch.chdir(tmp_path)
        service = EditorService(DraftStore(tmp_path / "drafts"))
        assert service.export_dir == (tmp_path / "scenario_packages").resolve()

    def test_unknown_drafts_raise(self, tmp_path: Path) -> None:
        service = EditorService(DraftStore(tmp_path))
        with pytest.raises(EditorError):
            service.require_draft("missing")

    def test_a_traversal_draft_id_raises(self, tmp_path: Path) -> None:
        service = EditorService(DraftStore(tmp_path))
        with pytest.raises(EditorError):
            service.require_draft("../secrets")

    def test_deleting_an_invalid_draft_id_raises(self, tmp_path: Path) -> None:
        service = EditorService(DraftStore(tmp_path))
        with pytest.raises(EditorError):
            service.delete_draft("a.b")


class TestFilesThatAreNotDrafts:
    """Other YAML in the drafts directory is a 404 by id, not a 500 (#810)."""

    @pytest.mark.parametrize(
        ("name", "text"), [("notes", "just some text\n"), ("broken", "a: [\n")]
    )
    def test_opening_one_by_id_is_a_404(
        self, client: TestClient, tmp_path: Path, name: str, text: str
    ) -> None:
        drafts = tmp_path / "drafts"
        drafts.mkdir(parents=True, exist_ok=True)
        (drafts / f"{name}.yaml").write_text(text, encoding="utf-8")
        assert client.get("/").status_code == 200
        assert client.get(f"/draft/{name}").status_code == 404

    def test_deleting_an_invalid_id_is_a_404(self, client: TestClient) -> None:
        response = client.post("/draft/a.b/delete", follow_redirects=False)
        assert response.status_code == 404

    @pytest.mark.parametrize(
        ("name", "text"),
        [
            ("notes", "just some text\n"),
            ("broken", "a: [\n"),
            ("config", "name: x\nversion: 3\n"),
        ],
    )
    def test_deleting_one_by_id_is_a_404_and_leaves_it(
        self, client: TestClient, tmp_path: Path, name: str, text: str
    ) -> None:
        # #820: get() refuses the file, so delete must too.
        drafts = tmp_path / "drafts"
        drafts.mkdir(parents=True, exist_ok=True)
        other = drafts / f"{name}.yaml"
        other.write_text(text, encoding="utf-8")
        response = client.post(f"/draft/{name}/delete", follow_redirects=False)
        assert response.status_code == 404
        assert other.read_text(encoding="utf-8") == text

    def test_the_store_refuses_to_delete_one(self, tmp_path: Path) -> None:
        store = DraftStore(tmp_path)
        (tmp_path / "notes.yaml").write_text("- a list\n", encoding="utf-8")
        with pytest.raises(ValueError, match="not a draft"):
            store.delete("notes")
        assert (tmp_path / "notes.yaml").is_file()


_AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


def _refuse_writes(monkeypatch: pytest.MonkeyPatch, code: int = errno.EACCES) -> None:
    """Make every draft write fail as a drafts directory refusing it would.

    A monkeypatch rather than ``chmod``, so it also holds as root.  The store
    writes a temporary ``.tmp`` file first (``write_text_atomically``), so
    refusing that refuses the write, before anything reaches the draft itself.
    """
    open_ = Path.open

    def _open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name.endswith(".tmp"):
            raise OSError(code, os.strerror(code), str(self))
        return open_(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _open)


def _assert_storage_page(response: Any, drafts: Path, status: int = 500) -> None:
    assert response.status_code == status
    assert "Cannot save drafts" in response.text
    assert str(drafts) in html.unescape(response.text)
    assert "Traceback" not in response.text


class TestADraftsDirectoryTheEditorCannotUse:
    """An unreadable draft or an unwritable drafts directory is no 500 traceback (#1747)."""

    def test_the_list_skips_an_unreadable_draft(
        self,
        client: TestClient,
        tmp_path: Path,
        draft_id: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        other = client.post("/new", data={"title": "Other"}, follow_redirects=False)
        other_id = other.headers["location"].rsplit("/", 1)[-1]
        refused = tmp_path / "drafts" / f"{draft_id}.yaml"
        read_text = Path.read_text

        def _read_text(self: Path, *args: Any, **kwargs: Any) -> str:
            if self == refused:
                raise PermissionError(13, "Permission denied", str(self))
            return read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", _read_text)
        response = client.get("/")
        assert response.status_code == 200
        assert other_id in response.text
        assert draft_id not in response.text
        opened = client.get(f"/draft/{draft_id}")
        assert opened.status_code == 404
        assert "cannot be read" in opened.text

    @pytest.mark.skipif(_AS_ROOT, reason="root reads files whatever their mode")
    def test_a_draft_without_read_permission_is_skipped_and_a_404(
        self, client: TestClient, tmp_path: Path, draft_id: str
    ) -> None:
        path = tmp_path / "drafts" / f"{draft_id}.yaml"
        path.chmod(0)
        try:
            assert client.get("/").status_code == 200
            assert client.get(f"/draft/{draft_id}").status_code == 404
        finally:
            path.chmod(0o644)

    def test_a_new_draft_that_cannot_be_written_names_the_directory(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _refuse_writes(monkeypatch)
        response = client.post("/new", data={"kind": "cut_in"}, follow_redirects=False)
        _assert_storage_page(response, tmp_path / "drafts")
        assert "Permission denied" in response.text
        assert not list((tmp_path / "drafts").glob("*"))

    def test_saving_into_an_unwritable_directory_keeps_the_draft(
        self,
        client: TestClient,
        tmp_path: Path,
        draft_id: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        drafts = tmp_path / "drafts"
        before = (drafts / f"{draft_id}.yaml").read_text(encoding="utf-8")
        _refuse_writes(monkeypatch)
        response = client.post(f"/draft/{draft_id}/save", data={"title": "Renamed"})
        _assert_storage_page(response, drafts)
        assert (drafts / f"{draft_id}.yaml").read_text(encoding="utf-8") == before
        assert sorted(p.name for p in drafts.iterdir()) == [f"{draft_id}.yaml"]

    def test_an_edit_that_cannot_be_saved_is_the_storage_error(
        self,
        client: TestClient,
        tmp_path: Path,
        draft_id: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The inspector's edits save through the same path; the storage error
        # is not shown as a notice beside the form, as an EditorError is.
        _refuse_writes(monkeypatch)
        response = client.post(f"/draft/{draft_id}/entity", data={"kind": "vehicle"})
        _assert_storage_page(response, tmp_path / "drafts")

    def test_a_full_disk_is_a_507(
        self,
        client: TestClient,
        tmp_path: Path,
        draft_id: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _refuse_writes(monkeypatch, errno.ENOSPC)
        response = client.post(f"/draft/{draft_id}/save", data={"title": "Renamed"})
        _assert_storage_page(response, tmp_path / "drafts", status=507)

    def test_a_new_draft_on_a_map_that_cannot_be_written(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(EditorService, "use_map", lambda self, document, uri: None)
        _refuse_writes(monkeypatch)
        response = client.post(
            "/maps/new",
            data={"uri": "https://example.com/maps.git#town", "title": "On a map"},
            follow_redirects=False,
        )
        _assert_storage_page(response, tmp_path / "drafts")

    def test_a_delete_the_directory_refuses_is_the_storage_error(
        self,
        client: TestClient,
        tmp_path: Path,
        draft_id: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _unlink(self: Path, missing_ok: bool = False) -> None:
            raise PermissionError(13, "Permission denied", str(self))

        monkeypatch.setattr(Path, "unlink", _unlink)
        response = client.post(f"/draft/{draft_id}/delete", follow_redirects=False)
        _assert_storage_page(response, tmp_path / "drafts")
        assert "could not be removed from" in response.text

    @pytest.mark.skipif(_AS_ROOT, reason="root writes whatever the mode")
    def test_a_read_only_drafts_directory(
        self, client: TestClient, tmp_path: Path, draft_id: str
    ) -> None:
        drafts = tmp_path / "drafts"
        drafts.chmod(0o555)
        try:
            saved = client.post(f"/draft/{draft_id}/save", data={"title": "Renamed"})
            _assert_storage_page(saved, drafts)
            created = client.post("/new", data={"kind": "cut_in"})
            _assert_storage_page(created, drafts)
        finally:
            drafts.chmod(0o755)
        assert sorted(p.name for p in drafts.iterdir()) == [f"{draft_id}.yaml"]


class TestADraftWhoseStoredIdIsNotItsFileName:
    """A draft is the file it is read from, whatever id it stores (#820)."""

    @pytest.mark.parametrize("stored", ["someone_else", "a.b"])
    def test_saving_it_writes_back_its_own_file(
        self, client: TestClient, tmp_path: Path, draft_id: str, stored: str
    ) -> None:
        drafts = tmp_path / "drafts"
        path = drafts / f"{draft_id}.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        raw["id"] = stored
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")

        response = client.post(f"/draft/{draft_id}/save", data={"title": "Renamed"})
        assert response.status_code == 200
        assert "Draft saved" in response.text
        assert sorted(p.name for p in drafts.glob("*.yaml")) == [path.name]
        saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert saved["id"] == draft_id
        assert saved["document"]["title"] == "Renamed"

    def test_the_list_links_to_its_file(
        self, client: TestClient, store: DraftStore, tmp_path: Path, draft_id: str
    ) -> None:
        path = tmp_path / "drafts" / f"{draft_id}.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        raw["id"] = "someone_else"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert [d.id for d in store.list()] == [draft_id]


class TestEnvironmentTrack:
    """The canvas has a track for actions no vehicle performs."""

    def test_the_track_is_always_there(self, client: TestClient, draft_id: str) -> None:
        """Including when it is empty: it is where you go to add one."""
        body = client.get(f"/draft/{draft_id}").text
        assert "ed-lane-env" in body
        assert ">Environment<" in body

    def test_each_track_offers_only_its_own_actions(
        self, client: TestClient, draft_id: str
    ) -> None:
        """A car cannot set the lights, and the world cannot change lane."""
        body = client.get(f"/draft/{draft_id}").text
        forms = re.findall(r'<form[^>]*?/action"[\s\S]*?</form>', body)
        offers = {}
        for form in forms:
            actor = re.search(r'name="actor" value="([^"]*)"', form)
            assert actor is not None
            offers[actor.group(1)] = set(re.findall(r'<option value="([^"]+)"', form))
        assert offers["ego"] == {
            "communication_loss",
            "follow_speed",
            "lane_change",
            "routing",
            "set_relative_speed",
            "set_speed",
            "turn",
            "turn_indicator",
            "vehicle_lights",
        }
        assert offers[""] == {
            "adversarial_traffic",
            "construction_zone",
            "despawn",
            "environment",
            "replay_traffic",
            "spawn",
            "traffic_signal",
            "traffic_parameters",
            "traffic_signal_controller",
            "traffic_sink",
            "traffic_source",
            "urban_construction_zone",
        }

    def test_a_motorcycle_track_offers_what_a_vehicles_does(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A motorcycle is a vehicle on a motorcycle's blueprint: added from
        the canvas as one, it is offered every action an NPC vehicle is."""
        client.post(f"/draft/{draft_id}/entity", data={"kind": "motorcycle"})
        rider = _entity(store, draft_id, "moto1")
        assert rider.kind == "motorcycle"
        assert rider.vehicle_type == AUTO_MODEL
        body = client.get(f"/draft/{draft_id}").text
        assert '<option value="motorcycle">Motorcycle</option>' in body

        forms = re.findall(r'<form[^>]*?/action"[\s\S]*?</form>', body)
        offers = {}
        for form in forms:
            actor = re.search(r'name="actor" value="([^"]*)"', form)
            assert actor is not None
            offers[actor.group(1)] = set(re.findall(r'<option value="([^"]+)"', form))
        assert offers["moto1"] == offers["npc1"]
        inspector = client.get(f"/draft/{draft_id}/inspector/moto1").text
        assert ">Motorcycle<" in inspector
        assert 'name="initial_speed_kmh"' in inspector

    def test_a_bicycle_track_offers_what_a_vehicles_does(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A bicycle is a vehicle on a bicycle's blueprint, as a motorcycle
        is on a motorcycle's: offered under + Actor, and every action an NPC
        vehicle is."""
        client.post(f"/draft/{draft_id}/entity", data={"kind": "bicycle"})
        cyclist = _entity(store, draft_id, "bike1")
        assert cyclist.kind == "bicycle"
        assert cyclist.vehicle_type == AUTO_MODEL
        body = client.get(f"/draft/{draft_id}").text
        assert '<option value="bicycle">Bicycle</option>' in body

        forms = re.findall(r'<form[^>]*?/action"[\s\S]*?</form>', body)
        offers = {}
        for form in forms:
            actor = re.search(r'name="actor" value="([^"]*)"', form)
            assert actor is not None
            offers[actor.group(1)] = set(re.findall(r'<option value="([^"]+)"', form))
        assert offers["bike1"] == offers["npc1"]
        inspector = client.get(f"/draft/{draft_id}/inspector/bike1").text
        assert ">Bicycle<" in inspector

    def test_a_pedestrian_track_offers_walking_and_following_a_path(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The other half of the rule above, for the kind that has its own.

        A pedestrian walks, follows a trajectory -- a recorded one, say --
        carries out a pedestrian's adversity, plays a motion on its skeleton
        or moves as a motion generator has it, and is offered nothing a vehicle does to its lane.
        """
        client.post(f"/draft/{draft_id}/entity", data={"kind": "pedestrian"})
        body = client.get(f"/draft/{draft_id}").text

        forms = re.findall(r'<form[^>]*?/action"[\s\S]*?</form>', body)
        offers = {}
        for form in forms:
            actor = re.search(r'name="actor" value="([^"]*)"', form)
            assert actor is not None
            offers[actor.group(1)] = set(re.findall(r'<option value="([^"]+)"', form))

        pedestrian_only = {
            "jaywalk",
            "pedestrian_run_red_light",
            "play_motion",
            "smart_pedestrian",
            "stop_crossing",
            "walk_straight",
        }
        # Misreported to the ego's driver, as a vehicle can be.
        # And has the pace of the path it is walked along changed, or timed
        # to arrive with another road user.
        shared = {
            "arrive_together",
            "despawn",
            "follow_speed",
            "perception_fault_injection",
            "routing",
            "spawn",
        }
        assert offers["walker1"] == shared | pedestrian_only
        assert not pedestrian_only & offers["ego"]

    @pytest.mark.parametrize("type_id", ["spawn", "despawn"])
    def test_the_actor_picker_lists_only_the_kinds_a_card_is_for(
        self, client: TestClient, draft_id: str, type_id: str
    ) -> None:
        """A Spawn or Despawn card may leave its actor out, but never takes
        the ego (#1993): its inspector does not offer it, as the validator
        refuses it."""
        client.post(f"/draft/{draft_id}/action", data={"type_id": type_id})
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        card = document["actions"][-1]
        assert card["type"] == type_id
        body = client.get(f"/draft/{draft_id}/inspector/{card['id']}").text
        picker = re.search(r'<select name="actor"[\s\S]*?</select>', body)
        assert picker is not None
        offered = set(re.findall(r'<option value="([^"]*)"', picker.group(0)))
        assert offered == {"", "npc1"}

    def test_an_environment_action_needs_no_actor(
        self, client: TestClient, draft_id: str
    ) -> None:
        response = client.post(
            f"/draft/{draft_id}/action", data={"type_id": "traffic_signal", "actor": ""}
        )
        assert response.status_code == 200
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        assert document["actions"][-1]["actor"] is None

    def test_an_actor_cannot_be_pinned_on_one(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Nothing reads the field when the action is built, so storing it would
        only move the card into a lane whose vehicle does nothing."""
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "traffic_signal", "actor": ""}
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        lights = document["actions"][-1]["id"]

        client.post(
            f"/draft/{draft_id}/action/{lights}",
            data={"title": "Lights", "actor": "ego", "state": "red", "target": "all"},
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        assert document["actions"][-1]["actor"] is None

    def test_its_inspector_states_what_it_acts_on(
        self, client: TestClient, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "traffic_signal", "actor": ""}
        )
        document = yaml.safe_load(client.get(f"/draft/{draft_id}/yaml").text)
        lights = document["actions"][-1]["id"]

        body = client.get(f"/draft/{draft_id}/inspector/{lights}").text
        assert "The environment, not a vehicle" in body
        assert 'name="actor"' not in body


class TestMapViewerReuse:
    """The spawn preview re-renders constantly; the map behind it does not.

    The frame carries the key `editor.js` parks it under, so the parsed wasm
    scene survives an edit instead of being fetched and parsed again.
    """

    def test_the_picker_frame_is_marked_for_reuse(
        self, client: TestClient, draft_id: str
    ) -> None:
        """An edit made in the picker re-renders it; the parsed map is kept."""
        body = client.get(f"/draft/{draft_id}/inspector/ego").text
        assert 'data-viewer-key="picker-spawn_lanelet_id"' in body

    def test_the_script_still_honours_that_key(self) -> None:
        """The attribute is only worth rendering if something reads it."""
        script = (Path(editor_app.__file__).parent / "static" / "editor.js").read_text()
        assert "viewerKey" in script
        assert "function reuseMap(" in script


class _Elements(HTMLParser):
    """Every element of a page, with its attributes and its parent's index."""

    _VOID = frozenset(
        "area base br col embed hr img input link meta source track wbr".split()
    )

    def __init__(self) -> None:
        super().__init__()
        self.elements: list[tuple[str, dict[str, str | None], int | None]] = []
        self._open: list[int] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        parent = self._open[-1] if self._open else None
        self.elements.append((tag, dict(attrs), parent))
        if tag not in self._VOID:
            self._open.append(len(self.elements) - 1)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        parent = self._open[-1] if self._open else None
        self.elements.append((tag, dict(attrs), parent))

    def handle_endtag(self, tag: str) -> None:
        # Close back to the nearest open element of this tag; a stray end tag
        # (none open) is ignored, as a browser does.
        for depth in range(len(self._open) - 1, -1, -1):
            if self.elements[self._open[depth]][0] == tag:
                del self._open[depth:]
                return


_NAVIGATION_HARNESS = r"""
'use strict';
const source = require('fs').readFileSync(process.argv[1], 'utf8');
const start = source.indexOf('  var SELECTABLE');
const end = source.indexOf('  window.toggleExportPanel');
if (start < 0 || end < 0) throw new Error('navigation block not found');

function el(tag, attrs, parent) {
  return {
    tagName: tag, attrs: attrs, parent: parent, id: attrs.id || '',
    hasAttribute(name) { return name in this.attrs; },
    closest(selector) {
      for (let node = this; node; node = node.parent) {
        if (selector === '[data-object-id]' && 'data-object-id' in node.attrs) return node;
        if (selector === '#canvas' && node.id === 'canvas') return node;
      }
      return null;
    },
    // Like a browser: focus() on an element that cannot take focus is a no-op.
    focus() { if ('tabindex' in this.attrs || this.tagName === 'BUTTON') doc.activeElement = this; },
  };
}

const body = el('BODY', {}, null);
const canvas = el('SECTION', { id: 'canvas' }, body);
const card = el('DIV', { 'data-object-id': 'a', tabindex: '0' }, canvas);
const group = el('DIV', { 'data-object-id': 'g' }, canvas);
const head = el('DIV', { class: 'ed-cond-group-head', tabindex: '0' }, group);
const remove = el('BUTTON', {}, head);
const leaf = el('DIV', { 'data-object-id': 'l', tabindex: '0' }, group);
const last = el('DIV', { 'data-object-id': 'b', tabindex: '0' }, canvas);
const toolbar = el('BUTTON', {}, body);
const names = new Map([[body, 'body'], [card, 'card'], [head, 'head'], [remove, 'remove'],
  [leaf, 'leaf'], [last, 'last'], [toolbar, 'toolbar']]);

// Document order. Enough of querySelectorAll for the selectors the canvas
// code may use: `#canvas` followed by `[data-object-id]`, optionally with
// `[tabindex]`, or by `[data-object-id] > .ed-cond-group-head[tabindex]`.
let all = [body, canvas, card, group, head, remove, leaf, last, toolbar];
function matches(node, part) {
  const inCanvas = (n) => !!(n.parent && n.parent.closest('#canvas'));
  const focusable = !/\[tabindex\]$/.test(part) || 'tabindex' in node.attrs;
  if (part === '#canvas [data-object-id]' || part === '#canvas [data-object-id][tabindex]') {
    return inCanvas(node) && 'data-object-id' in node.attrs && focusable;
  }
  if (part === '#canvas [data-object-id] > .ed-cond-group-head[tabindex]') {
    return inCanvas(node) && focusable && node.attrs.class === 'ed-cond-group-head' &&
      !!node.parent && 'data-object-id' in node.parent.attrs;
  }
  throw new Error('selector not modelled: ' + part);
}
let listener = null;
const clicks = [];
const doc = {
  activeElement: body,
  querySelectorAll(selector) {
    const parts = selector.split(/\s*,\s*/);
    return all.filter((node) => parts.some((part) => matches(node, part)));
  },
  getElementById() { return null; },
  addEventListener(type, fn) { if (type === 'keydown') listener = fn; },
};
new Function('document', 'window', 'commitAndClose', source.slice(start, end))(
  doc, { htmx: { trigger(node) { clicks.push(names.get(node)); } } }, () => {});

function press(key) {
  const event = { key: key, target: doc.activeElement, prevented: false,
    preventDefault() { this.prevented = true; } };
  listener(event);
  return [key, names.get(doc.activeElement), event.prevented];
}
function from(node, keys) { doc.activeElement = node; return keys.map(press); }

const R = 'ArrowRight', L = 'ArrowLeft';
const result = {
  forward: from(card, [R, R, R, R]),
  backward: from(last, [L, L, L, L]),
  fromInside: from(remove, ['ArrowDown']),
  outside: from(toolbar, ['ArrowDown', 'ArrowUp']),
  nothingFocused: from(body, ['ArrowDown']),
  enterOnHead: from(head, ['Enter']),
};
all = [body, toolbar];
result.noCanvas = from(body, ['ArrowDown']);
result.clicks = clicks;
process.stdout.write(JSON.stringify(result));
"""


_FAILED_REQUESTS_HARNESS = r"""
'use strict';
const source = require('fs').readFileSync(process.argv[process.argv.length - 1], 'utf8');
const start = source.indexOf('  var REQUEST_ERROR_ATTR');
const end = source.indexOf('  function refresh()');
if (start < 0 || end < 0 || end < start) throw new Error('failed-requests block not found');

class El {
  constructor(tag, attrs) {
    this.tag = tag; this.attrs = Object.assign({}, attrs || {}); this.children = [];
    this.parent = null; this.style = {}; this._text = '';
  }
  get id() { return this.attrs.id || ''; }
  set className(v) { this.attrs.class = v; }
  get className() { return this.attrs.class || ''; }
  set innerHTML(v) { throw new Error('innerHTML written'); }
  insertAdjacentHTML() { throw new Error('insertAdjacentHTML called'); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(' '); }
  set textContent(v) { this.children = []; this._text = String(v); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  appendChild(c) { c.remove(); c.parent = this; this.children.push(c); return c; }
  insertBefore(c, ref) {
    c.remove(); c.parent = this;
    const i = ref ? this.children.indexOf(ref) : -1;
    if (i < 0) this.children.push(c); else this.children.splice(i, 0, c);
    return c;
  }
  replaceChildren(...cs) { this.children.forEach((c) => { c.parent = null; }); this.children = []; this._text = ''; cs.forEach((c) => this.appendChild(c)); }
  remove() { if (this.parent) { this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; } }
  matches(sel) {
    let m;
    if ((m = /^#([\w-]+)$/.exec(sel))) return this.id === m[1];
    if ((m = /^\[([\w-]+)\]$/.exec(sel))) return m[1] in this.attrs;
    if (sel === 'main') return this.tag === 'main';
    throw new Error('selector not modelled: ' + sel);
  }
  closest(sel) { for (let n = this; n; n = n.parent) if (n.matches(sel)) return n; return null; }
  descendants() { return this.children.flatMap((c) => [c, ...c.descendants()]); }
  querySelectorAll(sel) {
    const m = /^:scope > (.*)$/.exec(sel);
    if (m) return this.children.filter((c) => c.matches(m[1]));
    return this.descendants().filter((c) => c.matches(sel));
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  scrollIntoView() {}
}

const listeners = {};
let body;
const doc = {
  createElement: (tag) => new El(tag),
  getElementById: (id) => body.descendants().find((n) => n.id === id) || null,
  querySelector: (sel) => body.querySelector(sel),
  querySelectorAll: (sel) => body.querySelectorAll(sel),
};
Object.defineProperty(doc, 'body', { get: () => body });

// Enough of DOMParser for an error page: the text of the first element
// carrying the attribute, tags stripped -- as textContent would be.
class DOMParser {
  parseFromString(text) {
    return {
      querySelector(sel) {
        const attr = /^\[([\w-]+)\]$/.exec(sel)[1];
        const m = new RegExp('<(\\w+)[^>]*\\s' + attr + '[\\s>][^>]*?>?([\\s\\S]*?)</\\1>').exec(text);
        return m ? { textContent: m[2].replace(/<[^>]*>/g, '') } : null;
      },
    };
  }
}
const win = { DOMParser };

function fresh(withStatus) {
  body = new El('body');
  const main = body.appendChild(new El('main'));
  if (withStatus) main.appendChild(new El('div', { id: 'status' }));
  const exp = main.appendChild(new El('div', { id: 'export-result' }));
  const button = main.appendChild(new El('button'));
  const mapButton = main.appendChild(new El('button', { 'data-handles-errors': '' }));
  return { main, exp, button, mapButton };
}
fresh(true);
const realBodyAdd = (type, fn) => { listeners[type] = fn; };
Object.defineProperty(El.prototype, 'addEventListener', { value: function (t, f) { realBodyAdd(t, f); } });
new Function('document', 'window', source.slice(start, end))(doc, win);

function xhr(status, type, text) {
  return { status, responseText: text, getResponseHeader: (h) => (h === 'Content-Type' ? type : null) };
}
function fire(type, detail) { listeners[type]({ detail }); }
function notices() {
  return body.querySelectorAll('[data-request-error]').map((n) => ({
    where: n.parent.id || n.parent.tag, verb: n.getAttribute('data-request-error'), text: n.textContent.trim(),
  }));
}
const page = '<h2 class="ed-heading" data-error-heading>Cannot save drafts</h2>' +
  '<p class="ed-help" data-error-message>No write to /d: <b>Permission</b> denied</p><script>x()</script>';
const out = {};
let dom = fresh(true);
fire('htmx:responseError', { elt: dom.button, target: dom.button, xhr: xhr(500, 'text/html; charset=utf-8', page), requestConfig: { verb: 'post' } });
out.storage = notices();
fire('htmx:afterRequest', { elt: dom.button, successful: true, requestConfig: { verb: 'get' } });
out.afterRead = notices();
fire('htmx:afterRequest', { elt: dom.button, successful: false, requestConfig: { verb: 'post' } });
out.afterFailedWrite = notices();
fire('htmx:afterRequest', { elt: dom.button, successful: true, requestConfig: { verb: 'post' } });
out.afterWrite = notices();
fire('htmx:sendError', { elt: dom.button, target: dom.button, xhr: xhr(0, null, ''), requestConfig: { verb: 'get' } });
out.unreachable = notices();
fire('htmx:afterRequest', { elt: dom.button, successful: true, requestConfig: { verb: 'get' } });
out.unreachableAfterRead = notices();
fire('htmx:responseError', { elt: dom.button, target: dom.exp, xhr: xhr(500, 'text/plain', 'disk full'), requestConfig: { verb: 'post' } });
fire('htmx:afterRequest', { elt: dom.button, successful: true, requestConfig: { verb: 'post' } });
out.exportFailed = notices();
dom = fresh(true);
fire('htmx:responseError', { elt: dom.mapButton, target: body, xhr: xhr(404, 'text/html', page), requestConfig: { verb: 'post' } });
out.handlesErrors = notices();
dom = fresh(false);
fire('htmx:responseError', { elt: dom.button, target: body, xhr: xhr(503, 'application/json', '{"detail": "busy"}'), requestConfig: { verb: 'post' } });
fire('htmx:responseError', { elt: dom.button, target: body, xhr: xhr(503, 'application/json', 'nope'), requestConfig: { verb: 'post' } });
out.noStatus = notices();
out.reasons = [
  xhr(422, 'text/plain; charset=utf-8', ' Not a map \n'),
  xhr(404, 'text/html', '<p>no marks</p>'),
  xhr(422, 'application/json', '{"detail": [{"msg": "x"}]}'),
  null,
].map((x) => win.editorRequestError(x));
process.stdout.write(JSON.stringify(out));
"""


class TestAFailedRequestIsShown:
    """htmx swaps no error response, so the page says why a request failed (#2215).

    The error pages mark their heading and message for ``editor.js``, which
    reads them out of the response as text and shows them as a notice.
    """

    _SCRIPT = Path(editor_app.__file__).parent / "static" / "editor.js"

    @staticmethod
    def _marked(page: str, attribute: str) -> str:
        match = re.search(rf"<[^>]*\s{attribute}[\s>][^<]*", page)
        assert match is not None, f"no element marked {attribute}"
        return html.unescape(match.group(0).split(">", 1)[1]).strip()

    def test_a_missing_draft_s_page_marks_its_message(self, client: TestClient) -> None:
        response = client.post(
            "/draft/no-such-draft/save", headers={"HX-Request": "true"}
        )
        assert response.status_code == 404
        assert self._marked(response.text, "data-error-heading") == "Not found"
        assert "no-such-draft" in self._marked(response.text, "data-error-message")

    def test_a_storage_error_s_page_marks_its_message(
        self,
        client: TestClient,
        tmp_path: Path,
        draft_id: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _refuse_writes(monkeypatch)
        response = client.post(f"/draft/{draft_id}/save", data={"title": "Renamed"})
        assert response.status_code == 500
        assert self._marked(response.text, "data-error-heading") == "Cannot save drafts"
        message = self._marked(response.text, "data-error-message")
        assert str(tmp_path / "drafts") in message
        assert "Permission denied" in message

    def test_the_script_listens_for_failed_requests(self) -> None:
        script = self._SCRIPT.read_text(encoding="utf-8")
        assert "addEventListener('htmx:responseError', showRequestError)" in script
        assert "addEventListener('htmx:sendError', showRequestError)" in script
        section = script.split("* Failed requests", 1)[1].split(
            "function refresh()", 1
        )[0]
        # It reads the error page's marked elements, as text.
        assert "[data-error-heading]" in section
        assert "[data-error-message]" in section
        assert "textContent" in section
        assert "innerHTML" not in section
        assert "insertAdjacentHTML" not in section
        # A failed export is shown where the export's answer goes.
        assert "'export-result'" in section
        assert "window.editorRequestError = requestError" in section

    def test_the_script_shows_and_clears_failures(self) -> None:
        """Run the failed-requests code against a stub DOM.

        The stub's elements throw on ``innerHTML``, so a reason put into the
        page as markup fails the run, as a selector the stub does not model
        does.
        """
        import json
        import shutil
        import subprocess

        node = shutil.which("node")
        if node is None:
            pytest.skip("node is not installed")
        run = subprocess.run(
            [node, "-e", _FAILED_REQUESTS_HARNESS, str(self._SCRIPT)],
            capture_output=True,
            text=True,
            timeout=_HANG_S,
            check=True,
        )
        result = json.loads(run.stdout)
        storage = {
            "where": "status",
            "verb": "post",
            "text": "Cannot save drafts No write to /d: Permission denied",
        }
        # The error page's heading and message, as text, in the status line.
        assert result["storage"] == [storage]
        # A read going through says nothing about a refused write; a failed
        # write neither; a write going through does.
        assert result["afterRead"] == [storage]
        assert result["afterFailedWrite"] == [storage]
        assert result["afterWrite"] == []
        # An unreachable server; a failed read is taken down by a read.
        assert result["unreachable"] == [
            {
                "where": "status",
                "verb": "get",
                "text": "Request failed The server could not be reached.",
            }
        ]
        assert result["unreachableAfterRead"] == []
        # A failed export is shown where the export's answer goes, and stays.
        assert result["exportFailed"] == [
            {
                "where": "export-result",
                "verb": "post",
                "text": "Export failed \u2014 nothing to download Request failed: disk full",
            }
        ]
        # The map library's button shows its own failures.
        assert result["handlesErrors"] == []
        # Without a status line, one notice at the top of the page, the last.
        assert result["noStatus"] == [
            {
                "where": "main",
                "verb": "post",
                "text": "Request failed The server answered HTTP 503.",
            }
        ]
        assert [r["message"] for r in result["reasons"]] == [
            "Not a map",
            "The server answered HTTP 404.",
            "The server answered HTTP 422.",
            "The server could not be reached.",
        ]


class TestKeyboardNavigation:
    """Arrow keys walk the canvas, and only the canvas.

    ``editor.js`` is loaded on every editor page, so an arrow key it claims is
    one the page can no longer scroll with. It claims one only when focus is on
    a card and the card selection actually moved.
    """

    _SCRIPT = Path(editor_app.__file__).parent / "static" / "editor.js"

    def test_every_object_on_the_canvas_has_one_focusable_target(
        self, client: TestClient, draft_id: str
    ) -> None:
        """``selectable()`` lists focusable elements, one per canvas object.

        A composite condition keeps ``data-object-id`` on its wrapper (that is
        what the selection outlines) and takes focus on its head, so the script
        selects ``[data-object-id][tabindex]`` and a wrapper's direct
        ``.ed-cond-group-head``. An object with neither would be one that arrow
        navigation sticks at.
        """
        script = self._SCRIPT.read_text()
        assert "'#canvas [data-object-id][tabindex], '" in script
        assert "'#canvas [data-object-id] > .ed-cond-group-head[tabindex]'" in script

        parser = _Elements()
        parser.feed(client.get(f"/draft/{draft_id}").text)
        elements = parser.elements

        def inside_canvas(index: int) -> bool:
            parent: int | None = index
            while parent is not None:
                if elements[parent][1].get("id") == "canvas":
                    return True
                parent = elements[parent][2]
            return False

        def classes(index: int) -> list[str]:
            return (elements[index][1].get("class") or "").split()

        objects = [
            i
            for i, (_, attrs, _) in enumerate(elements)
            if "data-object-id" in attrs and inside_canvas(i)
        ]
        composites = [i for i in objects if "ed-cond-group" in classes(i)]
        assert composites, "the cut-in draft's trigger should draw as a composite"
        for index in objects:
            attrs = elements[index][1]
            heads = [
                i
                for i, (_, child, parent) in enumerate(elements)
                if parent == index
                and "ed-cond-group-head" in classes(i)
                and "tabindex" in child
            ]
            targets = int("tabindex" in attrs) + len(heads)
            assert (
                targets == 1
            ), f"{attrs['data-object-id']} has {targets} focusable targets"

    def test_arrow_keys_are_claimed_only_when_the_selection_moves(self) -> None:
        """Run the navigation code against a stub DOM.

        The stub is the shape the templates render: a card, a composite
        condition (an id-carrying wrapper whose head takes focus) holding a
        leaf, a last card, and a toolbar button outside the canvas.
        """
        import json
        import shutil
        import subprocess

        node = shutil.which("node")
        if node is None:
            pytest.skip("node is not installed")
        run = subprocess.run(
            [node, "-e", _NAVIGATION_HARNESS, str(self._SCRIPT)],
            capture_output=True,
            text=True,
            timeout=_HANG_S,
            check=True,
        )
        result = json.loads(run.stdout)
        R, L = "ArrowRight", "ArrowLeft"
        # Through the composite, not stuck at its wrapper; the end of the
        # canvas is not a move, so the key is left to the page.
        assert result["forward"] == [
            [R, "head", True],
            [R, "leaf", True],
            [R, "last", True],
            [R, "last", False],
        ]
        assert result["backward"] == [
            [L, "leaf", True],
            [L, "head", True],
            [L, "card", True],
            [L, "card", False],
        ]
        # A button inside a card counts as being on that card.
        assert result["fromInside"] == [["ArrowDown", "leaf", True]]
        # Outside the canvas, and with no canvas at all, the page scrolls.
        assert result["outside"] == [
            ["ArrowDown", "toolbar", False],
            ["ArrowUp", "toolbar", False],
        ]
        assert result["nothingFocused"] == [["ArrowDown", "body", False]]
        assert result["noCanvas"] == [["ArrowDown", "body", False]]
        # Enter activates a composite's head like any card.
        assert result["enterOnHead"] == [["Enter", "head", True]]
        assert result["clicks"] == [
            "head",
            "leaf",
            "last",
            "leaf",
            "head",
            "card",
            "leaf",
            "head",
        ]


_FLUSH_HARNESS = r"""
'use strict';
const source = require('fs').readFileSync(process.argv[process.argv.length - 1], 'utf8');
const start = source.indexOf('  var CLIENT_ID');
const end = source.indexOf('  var REQUEST_ERROR_ATTR');
if (start < 0 || end < 0 || end < start) throw new Error('edits-across-a-swap block not found');

function listeners() {
  const on = {};
  return {
    on,
    addEventListener(type, fn) { (on[type] = on[type] || []).push(fn); },
    removeEventListener(type, fn) { on[type] = (on[type] || []).filter((f) => f !== fn); },
  };
}
function fire(target, type, detail) {
  const event = { type, detail, prevented: false, preventDefault() { this.prevented = true; } };
  (target.on[type] || []).slice().forEach((fn) => fn(event));
  return event;
}

class FormData {
  constructor(entries) { this.entries = Object.entries(entries); }
  has(k) { return this.entries.some((e) => e[0] === k); }
  get(k) { const e = this.entries.find((x) => x[0] === k); return e ? e[1] : null; }
  getAll(k) { return this.entries.filter((e) => e[0] === k).map((e) => e[1]); }
  set(k, v) { this.entries = this.entries.filter((e) => e[0] !== k); this.entries.push([k, String(v)]); }
}

const body = Object.assign(listeners(), { id: 'body', isConnected: true, contains: () => true });
function node(id, parent) {
  return Object.assign(listeners(), {
    id, parent, isConnected: true,
    contains(other) { for (let n = other; n; n = n.parent) if (n === this) return true; return false; },
    getAttribute(name) { return name === 'hx-post' ? this.post || null : null; },
    closest(sel) {
      for (let n = this; n; n = n.parent) if (sel === '[hx-post]' && n.post) return n;
      return null;
    },
  });
}
const form = Object.assign(node('form', body), { post: '/draft/d/scenario' });
const field = Object.assign(node('field', form), { tagName: 'TEXTAREA', type: 'textarea', name: 'description', form });
const card = node('card', body);
const rowButton = Object.assign(node('row-button', body), { post: '/draft/d/signal-group/1/delete' });
const inspector = node('inspector', body);
const editorBody = node('editor-body', body);

// Row-addressed forms (a waypoint condition's), as `data-row` inputs name
// their rows: on the page, and in an answer as `<form hx-post="URL" row="V">`.
function rowForm(url, value) {
  const form = { getAttribute: (a) => (a === 'hx-post' ? url : null) };
  const input = { name: 'row', value, form,
    getAttribute: (a) => (a === 'data-row-field' ? 'vertex' : null) };
  form.elements = { namedItem: () => ({ value }) };
  form.querySelectorAll = () => [input];
  return form;
}
let rowForms = [];
const FORMS = 'form[hx-post]';

const docOn = listeners();
const doc = Object.assign(docOn, { body, activeElement: body,
  querySelectorAll: (sel) => (sel === FORMS ? rowForms : []) });

// Enough of DOMParser for an editor body: its revision, its refusal, its rows.
class DOMParser {
  parseFromString(text) {
    return {
      querySelectorAll(sel) {
        if (sel !== FORMS) throw new Error('selector not modelled: ' + sel);
        return [...text.matchAll(/<form hx-post="([^"]+)" row="([^"]+)">/g)]
          .map((m) => rowForm(m[1], m[2]));
      },
      querySelector(sel) {
        if (sel === 'input[name="draft_revision"]') {
          const m = /name="draft_revision" value="(\d+)"/.exec(text);
          return m ? { value: m[1] } : null;
        }
        if (sel === '[data-edit-refused]') return /data-edit-refused/.test(text) ? {} : null;
        throw new Error('selector not modelled: ' + sel);
      },
    };
  }
}

const log = [];
const flushes = [];   // [{ctx, answer(status, text)}]
const htmx = {
  config: {},
  // As htmx does: `htmx:confirm` first, which may hold the request back and
  // send it later through `issueRequest`; then the request, answered by the
  // harness through `flushes`.
  ajax(verb, path, ctx) {
    const send = (resolve) => {
      const config = { headers: {}, elt: ctx.source, verb: 'post', path,
        formData: new FormData({ description: 'typed', draft_revision: '7' }) };
      fire(body, 'htmx:configRequest', config);
      fire(body, 'htmx:beforeSend', { elt: ctx.source, requestConfig: config });
      log.push('ajax ' + path + ' sent ' + config.formData.get('draft_revision') +
        (ctx.swap ? ' swap:' + ctx.swap : ''));
      flushes.push({ ctx, answer(status, text) {
        const detail = { elt: ctx.source, target: ctx.target, successful: status < 400,
          requestConfig: config, xhr: { status, responseText: text } };
        fire(ctx.source, 'htmx:afterRequest', detail);
        fire(body, 'htmx:afterRequest', detail);
        resolve();
      }, halt() {
        // As htmx does for a form the browser finds invalid: no request, no
        // `htmx:afterRequest`, and the promise resolved all the same.
        fire(ctx.source, 'htmx:validation:halted', { elt: ctx.source, errors: [{}] });
        resolve();
      } });
    };
    return new Promise((resolve) => {
      const held = fire(body, 'htmx:confirm', { elt: ctx.source, target: ctx.target || editorBody,
        verb: 'post', path, issueRequest() { send(() => {}); } }).prevented;
      if (held) resolve(); else send(resolve);
    });
  },
};
new Function('document', 'window', source.slice(start, end))(doc, { htmx, DOMParser, setTimeout });

const tick = () => new Promise((r) => setImmediate(r));
// The debounced post of the change typed last, sent: nothing is pending.
function unsentGone() { fire(body, 'htmx:configRequest', { headers: {}, elt: form }); }
function typed() { (docOn.on.change || []).forEach((fn) => fn({ target: field })); }
function navigate(elt, target, cause) {
  return fire(body, 'htmx:confirm', { elt, target, verb: 'get', path: '/x',
    triggeringEvent: { type: cause || 'click' },
    issueRequest(confirmed) { log.push('navigate ' + elt.id + ' confirmed=' + confirmed); } });
}
const saved = '<input type="hidden" name="draft_revision" value="8">';

(async () => {
  const out = {};

  // A change, then a click on a card before its debounced post.
  typed();
  out.held = navigate(card, inspector).prevented;
  await tick();
  out.flushedWith = flushes.length && flushes[0].ctx;
  // The debounced post fires while the flush is on its way: dropped.
  out.debouncedDropped = navigate(form, editorBody, 'change').prevented;
  out.beforeAnswer = log.splice(0);
  flushes.shift().answer(200, saved);
  await tick(); await tick();
  out.afterAnswer = log.splice(0);

  // A form still showing revision 7 names the one the flush made.
  const later = { headers: {}, elt: rowButton, formData: new FormData({ draft_revision: '7' }) };
  fire(body, 'htmx:configRequest', later);
  out.rewritten = later.formData.get('draft_revision');
  out.clientHeader = !!later.headers['X-Editor-Client'];

  // Typing after a flush, without a navigation, is posted as usual.
  typed();
  navigate(card, inspector);
  await tick();
  typed();
  flushes.shift().answer(200, saved.replace('8', '9'));
  await tick(); await tick();
  out.laterChangeHeld = navigate(form, editorBody, 'change').prevented;
  log.splice(0);
  unsentGone();

  // Nothing pending: the navigation goes as it is.
  out.nothingPending = navigate(card, inspector).prevented;
  // A request that replaces neither panel does not flush.
  typed();
  out.otherTarget = navigate(card, { id: 'export-result' }).prevented;

  // A flush that fails stops the navigation.
  navigate(rowButton, editorBody);
  await tick();
  flushes.shift().answer(409, 'Changed elsewhere');
  await tick(); await tick();
  out.failed = log.splice(0);
  // What it posted is still a change not posted: its debounce is not dropped.
  out.keptAfterFailure = !navigate(form, editorBody, 'change').prevented;

  // A refused value is posted again as an edit, and the navigation stopped.
  typed();
  navigate(card, inspector);
  await tick();
  flushes.shift().answer(200, '<div data-edit-refused>bad</div>');
  await tick(); await tick();
  out.refusedRepost = flushes.length === 1 && flushes[0].ctx.source === form && !flushes[0].ctx.swap;
  out.refused = log.splice(0);

  // A flush that moved rows (a waypoint condition put on another vertex
  // re-sorts them): a row button rendered before it keeps its revision, and
  // is refused rather than acting on the row now at its index.
  flushes.shift().answer(200, saved.replace('8', '10'));
  await tick(); await tick();
  rowForms = [rowForm('/a/0', '2'), rowForm('/a/1', '5')];
  const rows = (a, b) => '<form hx-post="/a/0" row="' + a + '"><form hx-post="/a/1" row="' + b + '">';
  typed();
  navigate(rowButton, editorBody);
  await tick();
  flushes.shift().answer(200, saved.replace('8', '10') + rows('5', '9'));
  await tick(); await tick();
  const moved = { headers: {}, elt: rowButton, formData: new FormData({ draft_revision: '9' }) };
  fire(body, 'htmx:configRequest', moved);
  out.movedKept = moved.formData.get('draft_revision');
  // Rows where they were: the revision is moved on as before.
  typed();
  navigate(rowButton, editorBody);
  await tick();
  flushes.shift().answer(200, saved.replace('8', '10') + rows('2', '5'));
  await tick(); await tick();
  const stayed = { headers: {}, elt: rowButton, formData: new FormData({ draft_revision: '9' }) };
  fire(body, 'htmx:configRequest', stayed);
  out.stayedRewritten = stayed.formData.get('draft_revision');
  log.splice(0);

  // A form htmx does not send because the browser finds it invalid: the
  // navigation stops, and the change is kept (#2632).
  form.reportValidity = () => { log.push('reportValidity'); return false; };
  typed();
  navigate(card, inspector);
  await tick();
  flushes.shift().halt();
  await tick(); await tick();
  out.halted = log.splice(0).filter((line) => !line.startsWith('ajax '));
  out.keptAfterHalt = !navigate(form, editorBody, 'change').prevented;

  out.flushedWith = out.flushedWith && {
    source: out.flushedWith.source.id, target: out.flushedWith.target.id, swap: out.flushedWith.swap };
  process.stdout.write(JSON.stringify(out));
})();
"""


class TestPendingChangeBeforeNavigating:
    """A change still in its 200 ms debounce is saved before a navigation (#2348).

    Clicking another card swaps only ``#inspector``, so the form holding the
    change left the page before its post was sent. ``editor.js`` now posts it
    first, with ``swap: 'none'``, sends the navigation once it is answered, and
    drops the debounced post. Checked against a stub DOM and a stub htmx.
    """

    _SCRIPT = Path(editor_app.__file__).parent / "static" / "editor.js"

    def test_a_refused_edit_is_marked(self, client: TestClient, draft_id: str) -> None:
        # How the script tells a refused flush from a saved one: the answer
        # is not swapped in, so it is read for this mark.
        refused = client.post(
            f"/draft/{draft_id}/scenario", data={"scenario_id": "Not An Id!"}
        )
        assert refused.status_code == 200
        assert "data-edit-refused" in refused.text
        saved = client.post(f"/draft/{draft_id}/scenario", data={"title": "Fine"})
        assert "data-edit-refused" not in saved.text

    def test_the_change_is_posted_before_the_navigation(self) -> None:
        import json
        import shutil
        import subprocess

        node = shutil.which("node")
        if node is None:
            pytest.skip("node is not installed")
        run = subprocess.run(
            [node, "-e", _FLUSH_HARNESS, str(self._SCRIPT)],
            capture_output=True,
            text=True,
            timeout=_HANG_S,
            check=True,
        )
        result = json.loads(run.stdout)
        # The click waits; the form is posted on its own, swapping nothing.
        assert result["held"] is True
        assert result["flushedWith"] == {
            "source": "form",
            "target": "form",
            "swap": "none",
        }
        # Its debounced post is not sent as well.
        assert result["debouncedDropped"] is True
        assert result["beforeAnswer"] == ["ajax /draft/d/scenario sent 7 swap:none"]
        # Only once the flush is answered is the navigation sent, and an
        # `hx-confirm` question on it is still asked.
        assert result["afterAnswer"] == ["navigate card confirmed=false"]
        # A row button rendered before the flush names the revision it made,
        # so its strict check does not refuse the click that caused it.
        assert result["rewritten"] == "8"
        # A change typed after a flush is posted by its own debounce.
        assert result["laterChangeHeld"] is False
        assert result["clientHeader"] is True
        assert result["nothingPending"] is False
        assert result["otherTarget"] is False
        # A second flush, answered with revision 9, moved every revision the
        # page has seen on to 9: the flushes below send that.
        # A failed flush stops the navigation; its error is shown as any
        # other request's (showRequestError, on the form's own event).
        assert result["failed"] == ["ajax /draft/d/scenario sent 9 swap:none"]
        # A refused value is posted again as an ordinary edit, whose answer
        # shows why; the navigation does not happen.
        assert result["refusedRepost"] is True
        assert result["refused"] == [
            "ajax /draft/d/scenario sent 9 swap:none",
            "ajax /draft/d/scenario sent 9",
        ]
        # A failed flush leaves the change to be posted again.
        assert result["keptAfterFailure"] is True
        # A flush that moved rows does not vouch for a row button rendered
        # before it: the strict check refuses that click, as it should.
        assert result["movedKept"] == "9"
        assert result["stayedRewritten"] == "10"
        # A flush the browser's validation halted is a failure, not a form
        # that left: the navigation stays and the change waits (#2632).
        assert result["halted"] == ["reportValidity"]
        assert result["keptAfterHalt"] is True


class TestScenarioMap:
    """The places panel: every lanelet a scenario names, drawn once.

    The canvas says what happens and in what order; these tests are about the
    other half of the question -- where -- and about what an *abstract* scenario
    draws, which is one bound pattern rather than a set of matches.
    """

    @pytest.fixture(autouse=True)
    def _unloaded_map(self) -> None:
        """Start every test with no map parsed.

        The parse cache is process-global on purpose -- a map takes seconds and
        a session edits one -- so whether the panel binds a pattern depends on
        what ran *before* it. Without this, a test asserting on the id a
        document stores passed or failed on the order pytest happened to pick.
        """
        from autoware_carla_scenario.editor import map_preview

        map_preview.clear_cache()

    def test_the_page_opens_with_the_places_on_it(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The first thing on screen already says where the scenario happens."""
        body = client.get(f"/draft/{draft_id}").text
        panel = body.split('id="scenario-map"', 1)[1].split('id="editor-body"', 1)[0]

        assert 'data-viewer-key="scenario-map"' in panel
        # The ego's spawn and goal, the NPC's spawn, and the lanelet the PASS
        # condition watches -- every slot the document holds, not just spawns.
        for label in ("Ego", "NPC1", "Position (Lanelet2)"):
            assert label in panel
        assert 'data-lanelet="183"' in panel  # the ego's spawn
        assert 'data-lanelet="141"' in panel  # its goal

    def test_the_map_outlines_every_place_at_once(
        self, client: TestClient, draft_id: str
    ) -> None:
        highlight = (
            client.get(f"/draft/{draft_id}/map-view")
            .text.split('data-highlight="', 1)[1]
            .split('"', 1)[0]
        )
        assert set(highlight.split(",")) == {"183", "141", "184"}

    def test_clicking_a_place_opens_what_named_it(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The panel is read-only: a click routes to the object, not the id.

        Each place is one row carrying its lanelet and the request that selects
        what named it -- which is also what a click on the map reads, so the
        mapping is not sent a second time.
        """
        body = client.get(f"/draft/{draft_id}/map-view").text

        for lanelet, owner in ((183, "ego"), (184, "npc1")):
            row = body.split(f'data-focus-lanelet="{lanelet}"', 1)[1].split(">", 1)[0]
            assert f"/draft/{draft_id}/inspector/{owner}" in row
        # And no picking: a place is edited where it is written.
        assert "data-picks-into" not in body

    def test_an_unloaded_map_offers_to_bind_rather_than_binding(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Binding parses a city, so it is asked for rather than assumed."""
        body = client.get(f"/draft/{draft_id}/map-view").text

        assert "Bind a pattern" in body
        assert "searched, not bound yet" in body
        # The default the document carries is still drawn: that is what a run
        # without a sweep would use.
        assert 'data-lanelet="184"' in body

    def test_binding_draws_one_of_the_runs_a_sweep_would_perform(
        self, client: TestClient, draft_id: str
    ) -> None:
        body = client.get(f"/draft/{draft_id}/map-view?load_map=1").text

        assert "Pattern <b>1</b> of" in body
        # "bound: match 1 of", or "match 1 of N is dropped by the sweep" when
        # the starter's stop_line_offset fails on it (#1524).
        assert "match 1 of" in body
        # The bound lanelet is a match of the search, not the stored default.
        highlight = body.split('data-highlight="', 1)[1].split('"', 1)[0]
        assert "183" in highlight and "141" in highlight

    def test_stepping_the_pattern_binds_a_different_lanelet(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Each step is one more of the runs the sweeper would enumerate."""
        client.get(f"/draft/{draft_id}/map-view?load_map=1")
        first = client.get(f"/draft/{draft_id}/map-view?pattern=0").text
        third = client.get(f"/draft/{draft_id}/map-view?pattern=2").text

        assert "Pattern <b>3</b> of" in third
        bound_first = first.split('data-highlight="', 1)[1].split('"', 1)[0]
        bound_third = third.split('data-highlight="', 1)[1].split('"', 1)[0]
        assert bound_first != bound_third

    def test_the_pattern_survives_an_edit_elsewhere(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The panel refreshes itself from a URL carrying what it is showing."""
        client.get(f"/draft/{draft_id}/map-view?load_map=1")
        body = client.get(f"/draft/{draft_id}/map-view?pattern=4").text

        assert f'hx-get="/draft/{draft_id}/map-view?pattern=4"' in body
        assert 'hx-trigger="scenario-changed from:body"' in body

    def test_a_pattern_past_the_last_wraps_to_the_first(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The arrows can be held down without falling off the end."""
        client.get(f"/draft/{draft_id}/map-view?load_map=1")
        first = client.get(f"/draft/{draft_id}/map-view?pattern=0").text
        count = int(first.split("Pattern <b>1</b> of ", 1)[1].split("\n", 1)[0].strip())
        wrapped = client.get(f"/draft/{draft_id}/map-view?pattern={count}").text

        assert "Pattern <b>1</b> of" in wrapped

    def test_a_scenario_with_no_map_file_says_so(
        self, client: TestClient, draft_id: str
    ) -> None:
        """An empty box where a map should be is worse than no box."""
        client.post(f"/draft/{draft_id}/scenario", data={"map_lanelet2_path": ""})
        body = client.get(f"/draft/{draft_id}/map-view").text

        assert "No map" in body
        assert "ed-map-frame" not in body
        # The places are still listed: they are what the document says.
        assert "Ego" in body

    @staticmethod
    def _count_map_scans(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        """Count how often a search is really walked against the map.

        The number is the point of the memo: matching visits every lanelet, and
        a real map is many times the size of this fixture's.
        """
        from autoware_carla_scenario.sweeper import constraints

        scans: list[int] = []
        real = constraints.find_matching_lanelets

        def counted(*args: Any, **kwargs: Any) -> Any:
            scans.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(constraints, "find_matching_lanelets", counted)
        return scans

    def test_an_edit_that_is_not_the_search_does_not_re_scan_the_map(
        self, monkeypatch: pytest.MonkeyPatch, client: TestClient, draft_id: str
    ) -> None:
        """The panel re-renders on every edit; the city is walked once."""
        scans = self._count_map_scans(monkeypatch)

        client.get(f"/draft/{draft_id}/map-view?load_map=1")
        assert len(scans) == 1

        client.post(f"/draft/{draft_id}/scenario", data={"title": "Renamed"})
        client.get(f"/draft/{draft_id}/map-view")
        assert len(scans) == 1, "an unrelated edit re-scanned the map"

    def test_the_picker_shares_that_answer(
        self, monkeypatch: pytest.MonkeyPatch, client: TestClient, draft_id: str
    ) -> None:
        """Choosing a spawn or a goal in the inspector asks the same question.

        The picker's match readout and the panel are two routes onto one
        search, so the answer is remembered for both -- and the memo is keyed on
        the constraint tree rather than on the slot, which is what makes that
        true even for two slots searching for the same thing.
        """
        scans = self._count_map_scans(monkeypatch)

        client.post(
            f"/draft/{draft_id}/lanelet-preview",
            data={"slot": "npc1.spawn", "load_map": "1"},
        )
        assert len(scans) == 1

        # Re-opening the picker, and the panel drawing the same search.
        client.post(f"/draft/{draft_id}/lanelet-preview", data={"slot": "npc1.spawn"})
        client.get(f"/draft/{draft_id}/map-view")
        assert len(scans) == 1, "the picker and the panel each walked the map"

    def test_editing_the_search_does_re_scan(
        self,
        monkeypatch: pytest.MonkeyPatch,
        client: TestClient,
        store: DraftStore,
        draft_id: str,
    ) -> None:
        """The memo is keyed on the question, so a new question is asked."""
        scans = self._count_map_scans(monkeypatch)

        client.get(f"/draft/{draft_id}/map-view?load_map=1")
        length = _entity(store, draft_id, "npc1").spawn.constraints[0].constraints[1]
        client.post(
            f"/draft/{draft_id}/constraint/{length.id}",
            data={"rule": "greater_than_or_equal", "value": "30", "selected": "npc1"},
        )
        client.get(f"/draft/{draft_id}/map-view")

        assert len(scans) == 2

    @staticmethod
    def _offset_from_the_stop_line(store: DraftStore, draft_id: str) -> None:
        """Derive NPC1's spawn s 40 m before its lanelet's stop line (#1524).

        On the fixture map that walks some picks back onto a predecessor and
        fails on others, which have no stop line ahead -- the two ways the
        sweep's binding moves or drops a run.
        """
        from autoware_carla_scenario.authoring.models import BindingRef

        draft = _draft(store, draft_id)
        spawn = _present(draft.document.entity("npc1"), "npc1").spawn
        spawn.s.mode = "derived"
        spawn.s.binding = BindingRef(type="stop_line_offset", params={"offset": 40.0})
        store.save(draft)

    def test_each_pattern_is_the_run_the_sweep_performs(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A derived spawn offset places the spawn where the sweep puts it (#1524).

        The pattern used to pin the spawn on the pick, while the sweep resolves
        its binding: a walk-back moves it to a predecessor, and a pick whose
        binding fails is no run at all.  Stepping every pattern must give the
        sweep's cases, in order, with the dropped picks said to be dropped.
        """
        from autoware_carla_scenario.authoring.hydra_config import (
            build_scenario_config,
            swept_slot,
        )
        from autoware_carla_scenario.editor import map_preview, scenario_map
        from autoware_carla_scenario.sweeper.expand import _lanelet_cases

        self._offset_from_the_stop_line(store, draft_id)
        document = _document(store, draft_id)
        slot = _present(swept_slot(document), "the swept slot")
        sweep = build_scenario_config(document)["sweep"]
        (key,) = sweep["constraints"]
        sweep["constraints"][key] = map_preview.materialize_constraints(
            slot.choice.constraints, document
        )
        loaded = map_preview._load(document, map_preview.map_paths(document))
        cases = [
            dict(item.split("=", 1) for item in case)
            for case in _lanelet_cases(sweep, loaded.lanelet_map)[0]
        ]

        count = scenario_map.build_map_view(document, load_map=True).pattern_count
        runs: list[tuple[str, str]] = []
        walked_back = dropped = 0
        for pattern in range(count):
            view = scenario_map.build_map_view(document, pattern=pattern)
            (spawn,) = [
                p for p in view.points if p.owner_id == "npc1" and p.role == "spawn"
            ]
            if view.dropped:
                dropped += 1
                assert "dropped by the sweep" in spawn.note
                assert not spawn.bound
                continue
            walked_back += "moved from lanelet" in spawn.note
            runs.append((str(spawn.lanelet_id), spawn.detail))

        assert dropped and walked_back, "the fixture no longer exercises #1524"
        # Patterns are the matches; picks whose spawns walk back to the same
        # place are one case of the sweep, which runs it once (#1950).  The
        # panel shows s to 0.1 m, so both sides are compared as it shows them.
        shown_runs = [(lanelet, detail.split(" m ", 1)[0]) for lanelet, detail in runs]
        shown_cases = [
            (case[key], f"{float(case['scenario.spawn_overrides.npc1.s']):.1f}")
            for case in cases
        ]
        assert len(cases) <= len(runs)
        assert set(shown_runs) == set(shown_cases)
        assert list(dict.fromkeys(shown_runs)) == list(dict.fromkeys(shown_cases))

    def test_a_pattern_the_sweep_drops_says_so(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._offset_from_the_stop_line(store, draft_id)
        first = client.get(f"/draft/{draft_id}/map-view?load_map=1").text
        count = int(first.split("Pattern <b>1</b> of ", 1)[1].split("\n", 1)[0].strip())

        bodies = (
            client.get(f"/draft/{draft_id}/map-view?pattern={pattern}").text
            for pattern in range(count)
        )
        body = next(b for b in bodies if "The sweep drops pattern" in b)
        assert "is dropped by the sweep: its offset binding fails" in body
        # The binding's own reason, which is what the sweep logs.
        assert "stop_line_offset" in body

    def test_the_script_places_the_pins_it_is_handed(self) -> None:
        """The labels are the server's; only the coordinates are the viewer's."""
        script = (Path(editor_app.__file__).parent / "static" / "editor.js").read_text()
        assert "function layoutPins(" in script
        # Positions come from the viewer's own API rather than a second
        # projection of the .osm, which could disagree with the drawing.
        assert "focusOn(id)" in script
        assert "getView()" in script


class TestAreasOnTheMap:
    """A Distance to an area card outlines its whole area on the places panel:
    the lanelets its ground and filters match on the map, read with the
    framework's own matcher, so the outline is the ground the run measures to."""

    @pytest.fixture(autouse=True)
    def _unloaded_map(self) -> None:
        from autoware_carla_scenario.editor import map_preview

        map_preview.clear_cache()

    @staticmethod
    def _area_card(store: DraftStore, draft_id: str, **params: Any) -> str:
        from autoware_carla_scenario.authoring.models import ConditionNode

        draft = _draft(store, draft_id)
        node = ConditionNode(
            type="area_distance",
            params={"entity": "ego", "rule": "less_than", "distance": 0.5, **params},
        )
        draft.document.assertions.fail_conditions.append(node)
        store.save(draft)
        return node.id

    def test_an_unloaded_map_offers_to_outline_the_area(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._area_card(store, draft_id, ground="CROSSWALK", lanelet_ids=[587])
        body = client.get(f"/draft/{draft_id}/map-view").text
        assert "Distance to an area" in body
        assert "crosswalks (lanelet 587)" in body
        assert "outlined once the map is parsed" in body

    def test_the_area_is_outlined_with_the_places(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        node_id = self._area_card(store, draft_id, ground="CROSSWALK")
        body = client.get(f"/draft/{draft_id}/map-view?load_map=1").text
        highlight = set(
            body.split('data-highlight="', 1)[1].split('"', 1)[0].split(",")
        )
        # The cut-in's own places, and every crosswalk of the map besides.
        assert {"183", "141"} <= highlight
        assert "587" in highlight
        assert "84 lanelets outlined" in body
        row = body.split("data-areas", 1)[1]
        assert f"/draft/{draft_id}/inspector/{node_id}" in row

    def test_polygons_are_counted_not_drawn(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._area_card(store, draft_id, ground="DETECTION_AREA")
        body = client.get(f"/draft/{draft_id}/map-view?load_map=1").text
        assert "2 polygons (not drawn)" in body

    def test_a_picked_lanelet_of_another_ground_is_said(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        # 183 is a road: the ego's spawn.
        self._area_card(store, draft_id, ground="CROSSWALK", lanelet_ids=[183])
        body = client.get(f"/draft/{draft_id}/map-view?load_map=1").text
        assert "lanelet 183 is not one of the crosswalks" in body

    def test_an_area_the_map_lacks_is_said(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._area_card(store, draft_id, ground="PARKING_LOT")
        body = client.get(f"/draft/{draft_id}/map-view?load_map=1").text
        assert "nothing on this map is in it" in body

    def test_the_road_surface_is_read_off_the_opendrive_map_unasked(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """No Lanelet2 parse is needed, so it is answered without Outline
        areas: the fixture map has no OpenCRG grid, and says so."""
        self._area_card(store, draft_id, ground="SURFACE_RAISED", relief_m=0.02)
        body = client.get(f"/draft/{draft_id}/map-view").text
        assert "raised road surface (0.02 m and more)" in body
        assert "nothing on this map is in it" in body


class TestAMapSourceThatIsNoURL:
    """An unclosed ``[`` is urlsplit's ValueError, which MapSource.parse turns
    into a MapSourceError: each route shows the reason, none is a 500, and a
    stored draft holding such a source still opens (#2279)."""

    _BAD = "https://[github.com/x/y"
    _REASON = "is not a URL a repository can be cloned from"

    def _shows_reason(self, response: Any, status: int = 200) -> None:
        assert response.status_code == status
        assert self._REASON in html.unescape(response.text)

    def test_the_scenario_form(self, client: TestClient, draft_id: str) -> None:
        self._shows_reason(
            client.post(f"/draft/{draft_id}/scenario", data={"map_source": self._BAD})
        )

    def test_using_it(self, client: TestClient, draft_id: str) -> None:
        self._shows_reason(
            client.post(f"/draft/{draft_id}/map/use", data={"uri": self._BAD}),
            status=422,
        )

    def test_a_new_draft_on_it(self, client: TestClient) -> None:
        self._shows_reason(client.post("/maps/new", data={"uri": self._BAD}))

    def test_browsing_it(self, client: TestClient) -> None:
        self._shows_reason(client.get("/maps", params={"repo": self._BAD}))

    def test_a_stored_draft_holding_it_opens(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        draft = _draft(store, draft_id)
        draft.document.map.source = self._BAD
        store.save(draft)
        self._shows_reason(client.get(f"/draft/{draft_id}"))


class TestJunctionCardsOfferWhatTheDocumentDeclares:
    """The two junction fields are pickers, not text boxes.

    A controller name and a phase name are the document's own vocabulary: it
    already says which junctions it runs and what each one's phases are called.
    Making the author retype them is what the validator's "no controller named"
    and "has no phase named" errors exist to catch, and an error after the fact
    is a worse answer than a list of the right names.
    """

    @staticmethod
    def _declare(store: DraftStore, draft_id: str, *extra: Any) -> None:
        """Give the draft two junctions, plus any extra nodes passed."""
        from autoware_carla_scenario.authoring.models import (
            SignalControllerRef,
            SignalPhaseRef,
        )

        draft = _draft(store, draft_id)
        draft.document.map.traffic_signal_controllers = [
            SignalControllerRef(
                name="crossing",
                phases=[
                    SignalPhaseRef(name="ns_green", duration_seconds=20.0),
                    SignalPhaseRef(name="ns_amber", duration_seconds=3.0),
                ],
            ),
            SignalControllerRef(
                name="next_junction",
                phases=[SignalPhaseRef(name="ew_green", duration_seconds=15.0)],
            ),
        ]
        draft.document.actions.extend(extra)
        store.save(draft)

    @staticmethod
    def _card(node_id: str, controller: str, phase: str) -> Any:
        from autoware_carla_scenario.authoring.models import ActionNode

        return ActionNode(
            id=node_id,
            type="traffic_signal_controller",
            actor=None,
            params={"controller": controller, "signal_phase": phase},
        )

    @staticmethod
    def _control(body: str, name: str) -> str:
        return body.split(f'name="{name}"')[1].split("</select>")[0]

    def test_the_controller_field_lists_the_declared_controllers(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._declare(store, draft_id, self._card("a_junction", "crossing", "ns_amber"))
        body = client.get(f"/draft/{draft_id}/inspector/a_junction").text
        control = self._control(body, "controller")

        assert '<option value="crossing" selected>' in control
        assert '<option value="next_junction" >' in control

    def test_the_phase_field_offers_only_that_controllers_phases(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A phase means nothing outside the junction that declares it."""
        self._declare(store, draft_id, self._card("a_junction", "crossing", "ns_amber"))
        control = self._control(
            client.get(f"/draft/{draft_id}/inspector/a_junction").text, "signal_phase"
        )

        assert '<optgroup label="crossing">' in control
        assert 'value="ns_green"' in control
        assert 'value="ns_amber"' in control
        # Declared by the *other* junction, so it is not on offer here.
        assert 'value="ew_green"' not in control

    def test_the_phase_durations_are_shown_beside_the_names(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """How long a phase holds is the thing being chosen between."""
        self._declare(store, draft_id, self._card("a_junction", "crossing", "ns_amber"))
        control = self._control(
            client.get(f"/draft/{draft_id}/inspector/a_junction").text, "signal_phase"
        )
        assert "20.0 s" in control
        assert "3.0 s" in control

    def test_a_name_the_document_no_longer_declares_is_kept(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Dropping it on save would edit the scenario behind the author's back.

        A select can only submit what it offers, so a value missing from the
        options would be replaced by the first one the moment anything else on
        the card changed -- a silent edit, and of exactly the kind this card
        already had one of.
        """
        self._declare(store, draft_id, self._card("a_stale", "gone", "vanished"))
        body = client.get(f"/draft/{draft_id}/inspector/a_stale").text

        controller = self._control(body, "controller")
        phase = self._control(body, "signal_phase")
        assert '<option value="gone" selected>' in controller
        assert "not declared" in controller
        assert '<option value="vanished" selected>' in phase
        assert "not declared" in phase

    def test_saving_a_stale_card_does_not_lose_its_names(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The round trip the previous test protects, driven through the form."""
        self._declare(store, draft_id, self._card("a_stale", "gone", "vanished"))

        client.post(
            f"/draft/{draft_id}/action/a_stale",
            data={
                "title": "",
                "controller": "gone",
                "signal_phase": "vanished",
                "phase": "init",
                "once": "on",
            },
        )

        node = _present(
            next(
                (a for a in _document(store, draft_id).actions if a.id == "a_stale"),
                None,
            ),
            "the stale card",
        )
        assert node.params["controller"] == "gone"
        assert node.params["signal_phase"] == "vanished"
        assert node.phase == "init"


class TestTheJunctionEditor:
    """Declaring a junction without leaving the editor.

    The phase table used to be YAML-only, which made the two junction cards
    pickers for names nothing in the editor could create. These routes are the
    other half: the movements a map has, and the cycle this scenario runs on
    them.

    Most of what is tested here is what a rename or a delete has to drag with
    it. A phase state names a group, a card names a controller and a phase, an
    offset names another controller -- and every one of those is a string, so
    an edit that does not carry is a document that validates as a screenful of
    errors about edits nobody made.
    """

    @staticmethod
    def _groups(client: TestClient, draft_id: str, *names: str) -> None:
        for index, name in enumerate(names):
            client.post(f"/draft/{draft_id}/signal-group")
            client.post(
                f"/draft/{draft_id}/signal-group/{index}",
                data={
                    "name": name,
                    "lanelet2_regulatory_element_ids": f"{1330 + index}",
                },
            )

    @staticmethod
    def _map(store: DraftStore, draft_id: str) -> Any:
        return _document(store, draft_id).map

    # -- reached from the Environment track --------------------------------

    def test_the_environment_track_opens_the_junction_editor(
        self, client: TestClient, draft_id: str
    ) -> None:
        """The head column is where the canvas says the state at t=0 is.

        A junction's movements and cycle are exactly that, so the track's own
        head is the way in -- not a section of the scenario, which is where
        they were first put and where nothing pointed at them.
        """
        canvas = client.get(f"/draft/{draft_id}/canvas").text
        head = canvas.split('data-object-id="environment"')[0].rsplit("<div", 1)[1]

        assert "is-static" not in head
        assert f'hx-get="/draft/{draft_id}/inspector/environment"' in canvas

    def test_the_environment_inspector_is_the_junction_editor(
        self, client: TestClient, draft_id: str
    ) -> None:
        body = client.get(f"/draft/{draft_id}/inspector/environment").text
        assert "Signal groups" in body
        assert "Controllers" in body

    def test_the_scenario_inspector_no_longer_holds_it(
        self, client: TestClient, draft_id: str
    ) -> None:
        """One home. Two ways in would be two things to keep in step."""
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert "Signal groups" not in body

    def test_the_track_head_counts_the_junctions(
        self, client: TestClient, draft_id: str
    ) -> None:
        """A track that says "nothing to place" hides what is declared on it."""
        assert "no junctions yet" in client.get(f"/draft/{draft_id}/canvas").text

        self._groups(client, draft_id, "ns", "ew")
        client.post(f"/draft/{draft_id}/signal-controller")

        canvas = client.get(f"/draft/{draft_id}/canvas").text
        chip = canvas.split('data-object-id="environment"')[1].split("ed-spawn-chip")[1]
        assert "1 junction" in chip
        assert "2 movements" in chip

    def test_an_edit_leaves_the_junction_editor_open(
        self, client: TestClient, draft_id: str
    ) -> None:
        """Otherwise every change throws the author back to the scenario."""
        response = client.post(f"/draft/{draft_id}/signal-group")
        assert 'data-selected="environment"' in response.text

    # -- signal groups -----------------------------------------------------

    def test_a_new_group_is_born_with_a_free_name(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Two rows sharing a name is an error the author did not make."""
        client.post(f"/draft/{draft_id}/signal-group")
        client.post(f"/draft/{draft_id}/signal-group")

        assert [g.name for g in self._map(store, draft_id).signal_groups] == [
            "group_1",
            "group_2",
        ]

    def test_a_bad_regulatory_element_id_is_explained_and_not_stored(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A typo in the id list is an inline error, not an HTTP 500 (#1518)."""
        self._groups(client, draft_id, "ns")
        response = client.post(
            f"/draft/{draft_id}/signal-group/0",
            data={"name": "renamed", "lanelet2_regulatory_element_ids": "1330, 1333x"},
        )
        assert response.status_code == 200
        assert "Regulatory element IDs: must be whole numbers, got '1333x'" in (
            html.unescape(response.text)
        )
        group = self._map(store, draft_id).signal_groups[0]
        assert (group.name, group.lanelet2_regulatory_element_ids) == ("ns", [1330])

    def test_renaming_a_group_carries_into_the_phases_that_set_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns", "ew")
        client.post(f"/draft/{draft_id}/signal-controller")

        client.post(
            f"/draft/{draft_id}/signal-group/0",
            data={"name": "north_south", "lanelet2_regulatory_element_ids": "1330"},
        )

        phase = self._map(store, draft_id).traffic_signal_controllers[0].phases[0]
        assert [state.group for state in phase.states] == ["north_south", "ew"]

    def test_renaming_a_group_carries_into_the_conflicts_naming_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns", "ew")
        client.post(
            f"/draft/{draft_id}/signal-group/1",
            data={
                "name": "ew",
                "lanelet2_regulatory_element_ids": "1331",
                "conflicts_with": "ns",
            },
        )

        # The form ticks "ew" on ns's side too, so a browser posts it back.
        client.post(
            f"/draft/{draft_id}/signal-group/0",
            data={
                "name": "north_south",
                "lanelet2_regulatory_element_ids": "1330",
                "conflicts_with": "ew",
            },
        )

        groups = self._map(store, draft_id).signal_groups
        assert groups[1].conflicts_with == ["north_south"]

    def test_unticking_a_conflict_declared_on_the_other_side_removes_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The box reads both sides, so unticking it clears both (#1517)."""
        self._groups(client, draft_id, "ns", "ew")
        client.post(
            f"/draft/{draft_id}/signal-group/1",
            data={
                "name": "ew",
                "lanelet2_regulatory_element_ids": "1331",
                "conflicts_with": "ns",
            },
        )

        client.post(
            f"/draft/{draft_id}/signal-group/0",
            data={"name": "ns", "lanelet2_regulatory_element_ids": "1330"},
        )

        groups = self._map(store, draft_id).signal_groups
        assert groups[0].conflicts_with == []
        assert groups[1].conflicts_with == []
        body = client.get(f"/draft/{draft_id}/inspector/environment").text
        first = body.split('name="conflicts_with" value="ew"')[1].split(">")[0]
        assert "checked" not in first

    def test_unticking_one_conflict_keeps_the_ticked_ones(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Only the groups left unticked lose their reference to this one."""
        self._groups(client, draft_id, "ns", "ew", "diag")
        document = _document(store, draft_id)
        document.map.signal_groups[1].conflicts_with = ["ns", "diag"]
        document.map.signal_groups[2].conflicts_with = ["ns"]

        EditorService(store).update_signal_group(
            document, 0, {"name": "ns", "conflicts_with": ["diag"]}
        )

        groups = document.map.signal_groups
        assert groups[0].conflicts_with == ["diag"]
        assert groups[1].conflicts_with == ["diag"]
        assert groups[2].conflicts_with == ["ns"]

    def test_renaming_and_unticking_in_one_post_drops_the_renamed_reference(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The rename carries the reference first; the untick then removes it."""
        self._groups(client, draft_id, "ns", "ew")
        document = _document(store, draft_id)
        document.map.signal_groups[1].conflicts_with = ["ns"]

        EditorService(store).update_signal_group(
            document, 0, {"name": "north_south", "conflicts_with": []}
        )

        assert document.map.signal_groups[1].conflicts_with == []

    @pytest.mark.parametrize("new_name", ["ns", "north_south"])
    def test_a_self_conflict_survives_the_form(
        self, client: TestClient, store: DraftStore, draft_id: str, new_name: str
    ) -> None:
        """The form has no box for the group itself, so a self-reference is
        kept, under the new name, for the validator to report (#2279)."""
        self._groups(client, draft_id, "ns", "ew")
        draft = _draft(store, draft_id)
        draft.document.map.signal_groups[0].conflicts_with = ["ns", "ew"]
        store.save(draft)

        client.post(
            f"/draft/{draft_id}/signal-group/0",
            data={
                "name": new_name,
                "lanelet2_regulatory_element_ids": "1330",
                "conflicts_with": ["ew"],
            },
        )

        document = _document(store, draft_id)
        assert document.map.signal_groups[0].conflicts_with == ["ew", new_name]
        messages = [issue.message for issue in validate_document(document).issues]
        assert any(
            f"Signal group '{new_name}' conflicts with itself" in m for m in messages
        )

    def test_unticking_on_one_of_two_same_named_groups_leaves_the_references(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """An ``ns`` in another group's list may mean the other ``ns``."""
        self._same_named_groups(client, store, draft_id)
        document = _document(store, draft_id)

        EditorService(store).update_signal_group(
            document, 0, {"name": "ns", "conflicts_with": []}
        )

        assert document.map.signal_groups[1].conflicts_with == ["ns"]
        assert document.map.signal_groups[2].conflicts_with == ["ns", "ew"]

    def test_a_conflict_reads_the_same_from_either_side(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Declared on one side, ticked on both: a crossing is not directional."""
        self._groups(client, draft_id, "ns", "ew")
        client.post(
            f"/draft/{draft_id}/signal-group/1",
            data={
                "name": "ew",
                "lanelet2_regulatory_element_ids": "1331",
                "conflicts_with": "ns",
            },
        )

        body = client.get(f"/draft/{draft_id}/inspector/environment").text
        first = body.split('name="conflicts_with" value="ew"')[1].split(">")[0]
        assert "checked" in first

    def test_deleting_a_group_takes_its_phase_states_with_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A state whose group is gone sets nothing, and reads as if it did."""
        self._groups(client, draft_id, "ns", "ew")
        client.post(f"/draft/{draft_id}/signal-controller")

        client.post(f"/draft/{draft_id}/signal-group/0/delete")

        document_map = self._map(store, draft_id)
        assert [g.name for g in document_map.signal_groups] == ["ew"]
        phase = document_map.traffic_signal_controllers[0].phases[0]
        assert [state.group for state in phase.states] == ["ew"]

    def test_deleting_a_group_takes_the_conflicts_naming_it_with_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns", "ew")
        client.post(
            f"/draft/{draft_id}/signal-group/1",
            data={
                "name": "ew",
                "lanelet2_regulatory_element_ids": "1331",
                "conflicts_with": "ns",
            },
        )

        client.post(f"/draft/{draft_id}/signal-group/0/delete")

        assert self._map(store, draft_id).signal_groups[0].conflicts_with == []

    def _same_named_groups(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """``ns``, ``ew`` and a hand-written second ``ns``, with a cycle.

        The editor never makes two groups share a name, so the duplicate is
        written into the draft the way a hand-edited document would hold it.
        """
        self._groups(client, draft_id, "ns", "ew")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(f"/draft/{draft_id}/signal-group")
        draft = _draft(store, draft_id)
        groups = draft.document.map.signal_groups
        groups[1].conflicts_with = ["ns"]
        groups[2].name = "ns"
        groups[2].conflicts_with = ["ns", "ew"]
        store.save(draft)

    def test_deleting_one_of_two_same_named_groups_keeps_the_references(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A hand-written duplicate: the name the phases use is still declared."""
        self._same_named_groups(client, store, draft_id)

        client.post(f"/draft/{draft_id}/signal-group/2/delete")

        document_map = self._map(store, draft_id)
        assert [g.name for g in document_map.signal_groups] == ["ns", "ew"]
        assert document_map.signal_groups[1].conflicts_with == ["ns"]
        phase = document_map.traffic_signal_controllers[0].phases[0]
        assert [state.group for state in phase.states] == ["ns", "ew"]

    def test_renaming_one_of_two_same_named_groups_leaves_the_other_its_references(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The phases and conflicts naming ``ns`` still mean the ``ns`` left."""
        self._same_named_groups(client, store, draft_id)

        client.post(
            f"/draft/{draft_id}/signal-group/2",
            data={
                "name": "diagonal",
                "lanelet2_regulatory_element_ids": "1332",
                "conflicts_with": ["ns", "ew"],
            },
        )

        groups = self._map(store, draft_id).signal_groups
        assert [g.name for g in groups] == ["ns", "ew", "diagonal"]
        assert groups[0].conflicts_with == []
        assert groups[1].conflicts_with == ["ns"]
        assert groups[2].conflicts_with == ["ns", "ew"]
        phase = self._map(store, draft_id).traffic_signal_controllers[0].phases[0]
        assert [state.group for state in phase.states] == ["ns", "ew"]

    def test_renaming_a_group_that_conflicts_with_itself_keeps_the_self_reference(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Rewritten with the rest, so the validator still has it to report.

        The form always posts the conflicts and never offers a group its own
        name, so this is the service, applying a rename alone.
        """
        self._groups(client, draft_id, "ns", "ew")
        document = _document(store, draft_id)
        document.map.signal_groups[0].conflicts_with = ["ns"]

        EditorService(store).update_signal_group(document, 0, {"name": "north_south"})

        assert document.map.signal_groups[0].conflicts_with == ["north_south"]

    def test_renaming_one_of_two_same_named_groups_keeps_its_conflict_with_the_other(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Its ``ns`` is the sibling it shared the name with, not itself."""
        self._same_named_groups(client, store, draft_id)
        document = _document(store, draft_id)

        EditorService(store).update_signal_group(document, 2, {"name": "diagonal"})

        assert document.map.signal_groups[2].conflicts_with == ["ns", "ew"]
        assert document.map.signal_groups[1].conflicts_with == ["ns"]

    # -- controllers and phases -------------------------------------------

    def test_a_new_controller_arrives_runnable(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A controller with no phases is an error the moment it exists."""
        self._groups(client, draft_id, "ns", "ew")

        client.post(f"/draft/{draft_id}/signal-controller")

        controller = self._map(store, draft_id).traffic_signal_controllers[0]
        assert len(controller.phases) == 1
        assert [s.group for s in controller.phases[0].states] == ["ns", "ew"]
        # All red: a half-filled cycle is a junction stopped, not one letting
        # two crossing movements through.
        assert {s.state for s in controller.phases[0].states} == {"red"}

    def test_a_new_phase_names_every_group(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns", "ew")
        client.post(f"/draft/{draft_id}/signal-controller")

        client.post(f"/draft/{draft_id}/signal-controller/0/phase")

        phases = self._map(store, draft_id).traffic_signal_controllers[0].phases
        assert len(phases) == 2
        assert [s.group for s in phases[1].states] == ["ns", "ew"]

    def test_a_phase_form_sets_the_colours(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns", "ew")
        client.post(f"/draft/{draft_id}/signal-controller")

        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0",
            data={
                "name": "ns_amber",
                "duration_seconds": "3",
                "state_ns": "yellow",
                "state_ew": "red",
            },
        )

        phase = self._map(store, draft_id).traffic_signal_controllers[0].phases[0]
        assert phase.name == "ns_amber"
        assert phase.duration_seconds == 3.0
        assert {s.group: s.state for s in phase.states} == {"ns": "yellow", "ew": "red"}

    @staticmethod
    def _phase_states_spelled(store: DraftStore, draft_id: str, **states: str) -> None:
        """Set the first phase's group states as a hand-written file spells them.

        The draft is read back through the model, so a CARLA spelling arrives
        lower-cased; the template compares lower-cased as well, and either
        alone keeps these tests green.  An unknown word passes both untouched,
        which is what the "not a state" test relies on.
        """
        from autoware_carla_scenario.authoring.models import SignalStateRef

        draft = _draft(store, draft_id)
        phase = draft.document.map.traffic_signal_controllers[0].phases[0]
        phase.states = [
            SignalStateRef(group=group, state=state) for group, state in states.items()
        ]
        store.save(draft)

    @staticmethod
    def _colour_select(client: TestClient, draft_id: str, group: str) -> str:
        body = client.get(f"/draft/{draft_id}/inspector/environment").text
        return body.split(f'name="state_{group}"')[1].split("</select>")[0]

    def test_a_carla_spelled_state_is_read_lower_cased(self) -> None:
        """The model stores the spelling the validator and runtime mean (#1519)."""
        from autoware_carla_scenario.authoring.models import SignalStateRef

        assert SignalStateRef(group="ns", state="Red").state == "red"
        assert SignalStateRef(group="ns", state="YELLOW").state == "yellow"
        # Only the case is normalised; an unknown word stays for the validator.
        assert SignalStateRef(group="ns", state="Purple").state == "purple"

    def test_a_carla_spelled_state_shows_as_its_colour(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """It used to match no option, so the browser showed "green"."""
        self._groups(client, draft_id, "ns", "ew")
        client.post(f"/draft/{draft_id}/signal-controller")
        self._phase_states_spelled(store, draft_id, ns="Red", ew="Yellow")

        ns = self._colour_select(client, draft_id, "ns")
        ew = self._colour_select(client, draft_id, "ew")
        assert re.search(r'<option value="red"\s+selected>', ns)
        assert re.search(r'<option value="yellow"\s+selected>', ew)
        assert len(re.findall(r"\bselected\b", ns)) == 1
        assert "not a state" not in ns

    def test_editing_only_the_duration_keeps_a_carla_spelled_red(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The silent flip of #1519: a duration edit posted state=green."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        self._phase_states_spelled(store, draft_id, ns="Red")

        target = f"/draft/{draft_id}/signal-controller/0/phase/0"
        form = _FormPost(target)
        form.feed(client.get(f"/draft/{draft_id}/inspector/environment").text)
        assert form.found
        assert form.data["state_ns"] == "red"
        form.data["duration_seconds"] = "7"
        client.post(target, data=form.data)

        phase = self._map(store, draft_id).traffic_signal_controllers[0].phases[0]
        assert phase.duration_seconds == 7.0
        assert {s.group: s.state for s in phase.states} == {"ns": "red"}

    def test_a_state_that_is_no_colour_is_kept_by_the_form(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Left for the validator to name, not replaced by the first colour."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        self._phase_states_spelled(store, draft_id, ns="purple")

        select = self._colour_select(client, draft_id, "ns")
        assert '<option value="purple" selected>' in select
        assert "not a state" in select

    def test_a_state_named_by_element_id_survives_the_form(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The escape hatch is hand-written, and this form does not show it.

        A form that cannot display something must not be able to delete it
        either -- that is how an author loses work they cannot see.
        """
        from autoware_carla_scenario.authoring.models import SignalStateRef

        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")

        draft = _draft(store, draft_id)
        phase = draft.document.map.traffic_signal_controllers[0].phases[0]
        phase.states.append(
            SignalStateRef(lanelet2_regulatory_element_id=9999, state="off")
        )
        store.save(draft)

        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0",
            data={"name": "ns_green", "duration_seconds": "20", "state_ns": "green"},
        )

        phase = self._map(store, draft_id).traffic_signal_controllers[0].phases[0]
        by_id = [s for s in phase.states if s.group is None]
        assert [(s.lanelet2_regulatory_element_id, s.state) for s in by_id] == [
            (9999, "off")
        ]

    def test_a_state_of_an_undeclared_group_survives_the_form(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A group the map does not declare is not shown, so it is kept (#3159).

        It used to be dropped by any edit of the phase -- its name or its
        duration -- because only the declared groups were rebuilt and only the
        groupless states were carried over.
        """
        from autoware_carla_scenario.authoring.models import SignalStateRef

        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")

        draft = _draft(store, draft_id)
        phase = draft.document.map.traffic_signal_controllers[0].phases[0]
        phase.states[0:0] = [SignalStateRef(group="south", state="yellow")]
        phase.states.append(
            SignalStateRef(lanelet2_regulatory_element_id=42, state="red")
        )
        phase.states.append(SignalStateRef(group="west", state="green"))
        store.save(draft)

        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0",
            data={"name": "phase_1", "duration_seconds": "12", "state_ns": "green"},
        )

        phase = self._map(store, draft_id).traffic_signal_controllers[0].phases[0]
        assert phase.duration_seconds == 12.0
        assert [
            (s.group, s.lanelet2_regulatory_element_id, s.state) for s in phase.states
        ] == [
            ("ns", None, "green"),
            ("south", None, "yellow"),
            (None, 42, "red"),
            ("west", None, "green"),
        ]

    def test_the_panel_names_the_undeclared_groups_it_keeps(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The form keeps them (#3159), so the panel says they are there.

        Names match exactly, as everywhere else: ``South`` is not ``south``.
        """
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        self._phase_states_spelled(
            store, draft_id, ns="green", south="yellow", west="red", South="red"
        )

        body = client.get(f"/draft/{draft_id}/inspector/environment").text
        text = " ".join(re.sub(r"<[^>]+>", " ", body).split())
        assert (
            "Also sets groups south, west, South, which map.signal_groups does not "
            "declare. Left untouched by this form."
        ) in text

    def test_the_panel_has_no_undeclared_group_note_when_all_are_declared(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns", "ew")
        client.post(f"/draft/{draft_id}/signal-controller")
        self._phase_states_spelled(store, draft_id, ns="green", ew="red")

        body = client.get(f"/draft/{draft_id}/inspector/environment").text
        assert "map.signal_groups does not declare" not in body

    def test_moving_a_phase_reorders_the_cycle(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Order is semantics here: it is what puts the amber between greens."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        for name in ("second", "third"):
            client.post(f"/draft/{draft_id}/signal-controller/0/phase")
            phases = self._map(store, draft_id).traffic_signal_controllers[0].phases
            client.post(
                f"/draft/{draft_id}/signal-controller/0/phase/{len(phases) - 1}",
                data={"name": name, "duration_seconds": "5", "state_ns": "red"},
            )

        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/2/move", data={"delta": "-1"}
        )

        phases = self._map(store, draft_id).traffic_signal_controllers[0].phases
        assert [p.name for p in phases] == ["phase_1", "third", "second"]

    def test_a_larger_delta_moves_a_phase_one_step(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Only the sign of delta counts, as for a card: a delta of 2 used to
        swap phases 0 and 2, which are not adjacent (#3312)."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        for name in ("second", "third"):
            client.post(f"/draft/{draft_id}/signal-controller/0/phase")
            phases = self._map(store, draft_id).traffic_signal_controllers[0].phases
            client.post(
                f"/draft/{draft_id}/signal-controller/0/phase/{len(phases) - 1}",
                data={"name": name, "duration_seconds": "5", "state_ns": "red"},
            )

        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0/move", data={"delta": "2"}
        )

        phases = self._map(store, draft_id).traffic_signal_controllers[0].phases
        assert [p.name for p in phases] == ["second", "phase_1", "third"]

        # And a larger negative one, one step back (#3312).
        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/2/move", data={"delta": "-5"}
        )

        phases = self._map(store, draft_id).traffic_signal_controllers[0].phases
        assert [p.name for p in phases] == ["second", "third", "phase_1"]

    def test_moving_past_the_end_is_a_no_op(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")

        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0/move", data={"delta": "-1"}
        )

        phases = self._map(store, draft_id).traffic_signal_controllers[0].phases
        assert [p.name for p in phases] == ["phase_1"]

    # -- what a rename or a delete drags with it ---------------------------

    @staticmethod
    def _card(client: TestClient, store: DraftStore, draft_id: str) -> Any:
        """Add a Set Junction Phase card pointed at the first cycle."""
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "traffic_signal_controller", "phase": "init"},
        )
        node = next(
            a
            for a in _document(store, draft_id).actions
            if a.type == "traffic_signal_controller"
        )
        client.post(
            f"/draft/{draft_id}/action/{node.id}",
            data={
                "title": "",
                "controller": "junction_1",
                "signal_phase": "phase_1",
                "phase": "init",
                "once": "on",
            },
        )
        return node.id

    def test_renaming_a_controller_carries_into_the_cards_naming_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        node_id = self._card(client, store, draft_id)

        client.post(f"/draft/{draft_id}/signal-controller/0", data={"name": "crossing"})

        node = _present(_document(store, draft_id).action(node_id), "the card")
        assert node.params["controller"] == "crossing"

    def test_renaming_a_phase_carries_into_the_cards_naming_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        node_id = self._card(client, store, draft_id)

        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0",
            data={"name": "ns_green", "duration_seconds": "20", "state_ns": "green"},
        )

        node = _present(_document(store, draft_id).action(node_id), "the card")
        assert node.params["signal_phase"] == "ns_green"

    def test_renaming_a_group_onto_another_groups_name_is_refused(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A carried rename onto a taken name would merge the two groups."""
        self._groups(client, draft_id, "ns", "ew")
        client.post(
            f"/draft/{draft_id}/signal-group/1",
            data={
                "name": "ew",
                "lanelet2_regulatory_element_ids": "1331",
                "conflicts_with": "ns",
            },
        )
        client.post(f"/draft/{draft_id}/signal-controller")
        before = self._map(store, draft_id).model_dump()

        response = client.post(
            f"/draft/{draft_id}/signal-group/0",
            data={"name": " ew ", "lanelet2_regulatory_element_ids": "1330"},
        )

        assert "There is already a signal group called &#39;ew&#39;" in response.text
        assert self._map(store, draft_id).model_dump() == before

    def test_renaming_onto_a_name_a_phase_already_sets_is_refused(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The carry would leave the phase setting one group twice (#3160).

        ``south`` is not declared, so the taken-name check let it through, and
        the next edit of the phase kept only one of the two colours.
        """
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        self._phase_states_spelled(store, draft_id, ns="green", south="yellow")
        before = self._map(store, draft_id).model_dump()

        response = client.post(
            f"/draft/{draft_id}/signal-group/0",
            data={"name": "south", "lanelet2_regulatory_element_ids": "1330"},
        )

        assert (
            "Phase &#39;phase_1&#39; of &#39;junction_1&#39; already sets signal "
            "group &#39;south&#39;; renaming &#39;ns&#39; to it would set it twice."
        ) in response.text
        assert self._map(store, draft_id).model_dump() == before

    def test_renaming_onto_a_name_only_phases_use_declares_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A phase that does not set the old name has nothing to double.

        Renaming a fresh group onto a name the phases already use is how that
        group gets declared, so it must stay allowed, and its colour with it.
        """
        self._groups(client, draft_id, "ns", "ew")
        client.post(f"/draft/{draft_id}/signal-controller")
        self._phase_states_spelled(store, draft_id, ns="green", south="yellow")

        client.post(
            f"/draft/{draft_id}/signal-group/1",
            data={"name": "south", "lanelet2_regulatory_element_ids": "1331"},
        )
        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0",
            data={"name": "phase_1", "duration_seconds": "9"},
        )

        signal_map = self._map(store, draft_id)
        assert [g.name for g in signal_map.signal_groups] == ["ns", "south"]
        phase = signal_map.traffic_signal_controllers[0].phases[0]
        assert [(s.group, s.state) for s in phase.states] == [
            ("ns", "green"),
            ("south", "yellow"),
        ]

    def test_a_hand_written_doubled_state_survives_the_phase_form(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A declared group set twice is the validator's to report (#3160).

        The form shows the last of the two, so that is the one it sets; the
        other is kept ahead of it rather than merged away unseen.
        """
        from autoware_carla_scenario.authoring.models import SignalStateRef

        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        draft = _draft(store, draft_id)
        phase = draft.document.map.traffic_signal_controllers[0].phases[0]
        phase.states = [
            SignalStateRef(group="ns", state="green"),
            SignalStateRef(group="ns", state="yellow"),
        ]
        store.save(draft)

        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0",
            data={"name": "phase_1", "duration_seconds": "9", "state_ns": "red"},
        )

        phase = self._map(store, draft_id).traffic_signal_controllers[0].phases[0]
        assert [(s.group, s.state) for s in phase.states] == [
            ("ns", "green"),
            ("ns", "red"),
        ]
        ns = self._colour_select(client, draft_id, "ns")
        assert re.search(r'<option value="red"\s+selected>', ns)

    def test_a_blank_group_name_does_not_break_the_phase_form(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A blank group is declarable, and a bare state may carry it as "".

        The doubled-state check must not look such a state up among the named
        ones (#3160 review): the post used to raise ``KeyError: ''``.
        """
        from autoware_carla_scenario.authoring.models import (
            SignalGroupRef,
            SignalStateRef,
        )

        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        draft = _draft(store, draft_id)
        draft.document.map.signal_groups.insert(0, SignalGroupRef(name=""))
        phase = draft.document.map.traffic_signal_controllers[0].phases[0]
        phase.states = [
            SignalStateRef(group="", lanelet2_regulatory_element_id=5, state="green"),
            SignalStateRef(group="ns", state="red"),
        ]
        store.save(draft)

        response = client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0",
            data={"name": "phase_1", "duration_seconds": "9", "state_ns": "yellow"},
        )

        assert response.status_code == 200
        phase = self._map(store, draft_id).traffic_signal_controllers[0].phases[0]
        assert phase.duration_seconds == 9.0
        bare = [s for s in phase.states if s.lanelet2_regulatory_element_id == 5]
        assert [(s.group, s.state) for s in bare] == [("", "green")]
        assert [(s.group, s.state) for s in phase.states if s.group == "ns"] == [
            ("ns", "yellow")
        ]

    def test_a_rename_is_refused_by_a_phase_of_another_controller(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Every controller's phases are checked, not only the first's (#3160)."""
        from autoware_carla_scenario.authoring.models import SignalStateRef

        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(f"/draft/{draft_id}/signal-controller")
        draft = _draft(store, draft_id)
        first, second = draft.document.map.traffic_signal_controllers
        first.phases[0].states = [SignalStateRef(group="ns", state="green")]
        second.phases[0].states = [
            SignalStateRef(group="ns", state="red"),
            SignalStateRef(group="south", state="yellow"),
        ]
        store.save(draft)
        before = self._map(store, draft_id).model_dump()

        response = client.post(
            f"/draft/{draft_id}/signal-group/0",
            data={"name": "south", "lanelet2_regulatory_element_ids": "1330"},
        )

        assert (
            "Phase &#39;phase_1&#39; of &#39;junction_2&#39; already sets signal "
            "group &#39;south&#39;; renaming &#39;ns&#39; to it would set it twice."
        ) in response.text
        assert self._map(store, draft_id).model_dump() == before

    @staticmethod
    def _edit_three_times(
        client: TestClient, store: DraftStore, draft_id: str
    ) -> "list[list[tuple[Any, Any, str]]]":
        """Post the first phase's form three times; return its states after each."""
        seen = []
        for _ in range(3):
            response = client.post(
                f"/draft/{draft_id}/signal-controller/0/phase/0",
                data={"name": "phase_1", "duration_seconds": "9"},
            )
            assert response.status_code == 200
            phase = (
                _document(store, draft_id).map.traffic_signal_controllers[0].phases[0]
            )
            seen.append(
                [
                    (s.group, s.lanelet2_regulatory_element_id, s.state)
                    for s in phase.states
                ]
            )
        return seen

    def test_a_name_declared_twice_does_not_grow_the_phase(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Each edit rebuilt one state per group, so two ``ns`` gave two (#3160).

        The next edit then kept the extra one as a doubled state and rebuilt
        two more: the phase grew by one state per edit.
        """
        from autoware_carla_scenario.authoring.models import (
            SignalGroupRef,
            SignalStateRef,
        )

        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        draft = _draft(store, draft_id)
        draft.document.map.signal_groups.append(SignalGroupRef(name="ns"))
        phase = draft.document.map.traffic_signal_controllers[0].phases[0]
        phase.states = [SignalStateRef(group="ns", state="green")]
        store.save(draft)

        first, _, third = self._edit_three_times(client, store, draft_id)

        assert first == third == [("ns", None, "green")]

    def test_a_blank_declared_group_does_not_grow_the_phase(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A blank group's states are kept as written, so it is not rebuilt.

        It was, as one more ``("", red)`` per edit on top of the kept ones.
        """
        from autoware_carla_scenario.authoring.models import (
            SignalGroupRef,
            SignalStateRef,
        )

        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        draft = _draft(store, draft_id)
        draft.document.map.signal_groups.insert(0, SignalGroupRef(name=""))
        phase = draft.document.map.traffic_signal_controllers[0].phases[0]
        phase.states = [
            SignalStateRef(group="", state="green"),
            SignalStateRef(group="ns", state="red"),
        ]
        store.save(draft)

        first, _, third = self._edit_three_times(client, store, draft_id)

        assert first == third
        assert sorted(first, key=str) == sorted(
            [("", None, "green"), ("ns", None, "red")], key=str
        )
        body = client.get(f"/draft/{draft_id}/inspector/environment")
        assert body.status_code == 200
        assert 'name="state_ns"' in body.text

    def test_renaming_a_group_to_its_own_name_is_no_rename(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns", "ew")

        response = client.post(
            f"/draft/{draft_id}/signal-group/0",
            data={"name": "ns", "lanelet2_regulatory_element_ids": "1339"},
        )

        assert "There is already" not in response.text
        groups = self._map(store, draft_id).signal_groups
        assert [g.name for g in groups] == ["ns", "ew"]
        assert groups[0].lanelet2_regulatory_element_ids == [1339]

    def test_renaming_a_controller_onto_another_controllers_name_is_refused(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(f"/draft/{draft_id}/signal-controller")
        self._card(client, store, draft_id)
        before = _document(store, draft_id).model_dump()

        response = client.post(
            f"/draft/{draft_id}/signal-controller/0", data={"name": "junction_2"}
        )

        assert "There is already a signal controller called" in response.text
        assert _document(store, draft_id).model_dump() == before

    def test_renaming_a_phase_onto_another_phases_name_is_refused(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(f"/draft/{draft_id}/signal-controller/0/phase")
        self._card(client, store, draft_id)
        before = _document(store, draft_id).model_dump()

        response = client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/1",
            data={"name": "phase_1", "duration_seconds": "20", "state_ns": "green"},
        )

        assert "There is already a phase" in response.text
        assert _document(store, draft_id).model_dump() == before

    def test_deleting_a_phase_clears_the_cards_that_named_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Left alone it would point at a phase the cycle no longer has."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        node_id = self._card(client, store, draft_id)

        client.post(f"/draft/{draft_id}/signal-controller/0/phase/0/delete")

        node = _present(_document(store, draft_id).action(node_id), "the card")
        assert node.params["signal_phase"] == ""

    def test_deleting_a_phase_shared_within_its_cycle_keeps_the_cards(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A hand-written duplicate: the other ``phase_1`` is still declared."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(f"/draft/{draft_id}/signal-controller/0/phase")
        node_id = self._card(client, store, draft_id)
        draft = _draft(store, draft_id)
        draft.document.map.traffic_signal_controllers[0].phases[1].name = "phase_1"
        store.save(draft)

        client.post(f"/draft/{draft_id}/signal-controller/0/phase/1/delete")

        document = _document(store, draft_id)
        phases = document.map.traffic_signal_controllers[0].phases
        assert [p.name for p in phases] == ["phase_1"]
        node = _present(document.action(node_id), "the card")
        assert node.params["signal_phase"] == "phase_1"

    def test_deleting_a_phase_of_one_of_two_same_named_controllers_keeps_the_cards(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The other ``junction_1`` still has a ``phase_1`` the card resolves to."""
        node_id = self._same_named_controllers(client, store, draft_id)

        client.post(f"/draft/{draft_id}/signal-controller/1/phase/0/delete")

        node = _present(_document(store, draft_id).action(node_id), "the card")
        assert node.params["controller"] == "junction_1"
        assert node.params["signal_phase"] == "phase_1"

    def test_deleting_a_controller_clears_the_cards_that_named_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Actions and conditions alike, wherever the condition is written."""
        from autoware_carla_scenario.authoring.models import ConditionNode

        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        node_id = self._card(client, store, draft_id)
        draft = _draft(store, draft_id)
        assertion = ConditionNode(
            type="traffic_signal_controller",
            params={"controller": "junction_1", "signal_phase": "phase_1"},
        )
        draft.document.assertions.pass_conditions.append(
            ConditionNode(type="all", children=[assertion])
        )
        store.save(draft)

        client.post(f"/draft/{draft_id}/signal-controller/0/delete")

        document = _document(store, draft_id)
        card = _present(document.action(node_id), "the card")
        condition = _present(document.condition(assertion.id), "the condition")
        for node in (card, condition):
            assert node.params["controller"] == ""
            assert node.params["signal_phase"] == ""

    def test_a_controller_added_after_a_delete_does_not_adopt_its_cards(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The new cycle reuses the freed name; the old cards must not follow it."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        node_id = self._card(client, store, draft_id)

        client.post(f"/draft/{draft_id}/signal-controller/0/delete")
        client.post(f"/draft/{draft_id}/signal-controller")

        document = _document(store, draft_id)
        assert [c.name for c in document.map.traffic_signal_controllers] == [
            "junction_1"
        ]
        node = _present(document.action(node_id), "the card")
        assert node.params["controller"] == ""

    def test_deleting_a_renamed_controller_leaves_no_dangling_name(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A delete must not leave a validation error the user did not cause."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        node_id = self._card(client, store, draft_id)
        client.post(
            f"/draft/{draft_id}/signal-controller/0", data={"name": "main_junction"}
        )

        client.post(f"/draft/{draft_id}/signal-controller/0/delete")

        report = validate_document(_document(store, draft_id))
        assert not [
            issue.message
            for issue in report.issues
            if node_id in (issue.object_id or "")
            and "No signal controller named" in issue.message
        ]

    def test_deleting_one_of_two_same_named_controllers_keeps_the_cards(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A hand-written duplicate: the name the cards use is still declared."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(f"/draft/{draft_id}/signal-controller")
        node_id = self._card(client, store, draft_id)
        draft = _draft(store, draft_id)
        draft.document.map.traffic_signal_controllers[1].name = "junction_1"
        store.save(draft)

        client.post(f"/draft/{draft_id}/signal-controller/0/delete")

        node = _present(_document(store, draft_id).action(node_id), "the card")
        assert node.params["controller"] == "junction_1"
        assert node.params["signal_phase"] == "phase_1"

    def test_renaming_a_controller_carries_into_the_offsets_measuring_from_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(
            f"/draft/{draft_id}/signal-controller/1",
            data={
                "name": "junction_2",
                "reference": "junction_1",
                "delay_seconds": "8",
            },
        )

        client.post(f"/draft/{draft_id}/signal-controller/0", data={"name": "crossing"})

        controllers = self._map(store, draft_id).traffic_signal_controllers
        assert [c.name for c in controllers] == ["crossing", "junction_2"]
        assert controllers[1].reference == "crossing"
        assert controllers[1].delay_seconds == 8.0

    def _same_named_controllers(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> Any:
        """Two cycles called ``junction_1``, a third offset from it, and a card.

        The editor never makes two controllers share a name, so the duplicate
        is written into the draft the way a hand-edited document would hold it.
        """
        self._groups(client, draft_id, "ns")
        for _ in range(3):
            client.post(f"/draft/{draft_id}/signal-controller")
        node_id = self._card(client, store, draft_id)
        draft = _draft(store, draft_id)
        controllers = draft.document.map.traffic_signal_controllers
        controllers[1].name = "junction_1"
        controllers[2].reference = "junction_1"
        controllers[2].delay_seconds = 8.0
        store.save(draft)
        return node_id

    def test_renaming_one_of_two_same_named_controllers_leaves_the_other_its_cards(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The cards and offsets naming ``junction_1`` still mean the one left."""
        node_id = self._same_named_controllers(client, store, draft_id)

        client.post(f"/draft/{draft_id}/signal-controller/1", data={"name": "crossing"})

        document = _document(store, draft_id)
        controllers = document.map.traffic_signal_controllers
        assert [c.name for c in controllers] == ["junction_1", "crossing", "junction_3"]
        assert controllers[2].reference == "junction_1"
        assert controllers[2].delay_seconds == 8.0
        node = _present(document.action(node_id), "the card")
        assert node.params["controller"] == "junction_1"
        assert node.params["signal_phase"] == "phase_1"

    def test_renaming_a_phase_shared_within_its_cycle_leaves_the_cards_alone(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The other ``phase_1`` of the cycle is still what the card names."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(f"/draft/{draft_id}/signal-controller/0/phase")
        node_id = self._card(client, store, draft_id)
        draft = _draft(store, draft_id)
        draft.document.map.traffic_signal_controllers[0].phases[1].name = "phase_1"
        store.save(draft)

        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/1",
            data={"name": "ns_green", "duration_seconds": "20", "state_ns": "green"},
        )

        document = _document(store, draft_id)
        phases = document.map.traffic_signal_controllers[0].phases
        assert [p.name for p in phases] == ["phase_1", "ns_green"]
        node = _present(document.action(node_id), "the card")
        assert node.params["signal_phase"] == "phase_1"

    def test_renaming_a_phase_of_one_of_two_same_named_controllers_keeps_the_cards(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The other ``junction_1`` still has a ``phase_1`` the card resolves to."""
        node_id = self._same_named_controllers(client, store, draft_id)

        client.post(
            f"/draft/{draft_id}/signal-controller/1/phase/0",
            data={"name": "ns_green", "duration_seconds": "20", "state_ns": "green"},
        )

        node = _present(_document(store, draft_id).action(node_id), "the card")
        assert node.params["signal_phase"] == "phase_1"

    def test_deleting_a_controller_drops_the_offsets_that_measured_from_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A delay with nothing to measure from is an error, not a late start."""
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(
            f"/draft/{draft_id}/signal-controller/1",
            data={
                "name": "junction_2",
                "reference": "junction_1",
                "delay_seconds": "8",
            },
        )

        client.post(f"/draft/{draft_id}/signal-controller/0/delete")

        remaining = self._map(store, draft_id).traffic_signal_controllers
        assert len(remaining) == 1
        assert remaining[0].reference is None
        assert remaining[0].delay_seconds == 0.0

    def test_clearing_a_reference_clears_its_delay(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._groups(client, draft_id, "ns")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(
            f"/draft/{draft_id}/signal-controller/1",
            data={
                "name": "junction_2",
                "reference": "junction_1",
                "delay_seconds": "8",
            },
        )

        client.post(
            f"/draft/{draft_id}/signal-controller/1",
            data={"name": "junction_2", "reference": "", "delay_seconds": "8"},
        )

        controller = self._map(store, draft_id).traffic_signal_controllers[1]
        assert controller.reference is None
        assert controller.delay_seconds == 0.0

    def test_a_row_that_is_gone_says_so_instead_of_crashing(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Indices are addresses here, and a stale one must not be a 500."""
        response = client.post(f"/draft/{draft_id}/signal-group/99/delete")
        assert response.status_code == 200
        assert "no longer there" in response.text

    def test_a_junction_built_through_the_routes_validates(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The whole point: a cycle authored in the editor is a runnable one."""
        from autoware_carla_scenario.authoring.validator import validate_document

        self._groups(client, draft_id, "ns", "ew")
        client.post(
            f"/draft/{draft_id}/signal-group/1",
            data={
                "name": "ew",
                "lanelet2_regulatory_element_ids": "1331",
                "conflicts_with": "ns",
            },
        )
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0",
            data={
                "name": "ns_green",
                "duration_seconds": "20",
                "state_ns": "green",
                "state_ew": "red",
            },
        )
        client.post(f"/draft/{draft_id}/signal-controller/0/phase")
        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/1",
            data={
                "name": "ns_amber",
                "duration_seconds": "3",
                "state_ns": "yellow",
                "state_ew": "red",
            },
        )

        report = validate_document(_document(store, draft_id))
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    def test_the_conflict_rule_fires_on_a_cycle_built_here(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The editor can express the mistake; the validator still catches it."""
        from autoware_carla_scenario.authoring.validator import validate_document

        self._groups(client, draft_id, "ns", "ew")
        client.post(
            f"/draft/{draft_id}/signal-group/1",
            data={
                "name": "ew",
                "lanelet2_regulatory_element_ids": "1331",
                "conflicts_with": "ns",
            },
        )
        client.post(f"/draft/{draft_id}/signal-controller")
        client.post(
            f"/draft/{draft_id}/signal-controller/0/phase/0",
            data={
                "name": "both",
                "duration_seconds": "5",
                "state_ns": "green",
                "state_ew": "green",
            },
        )

        report = validate_document(_document(store, draft_id))
        assert any("movements as crossing" in i.message for i in report.errors)


class TestDerivedLanelets:
    """A lanelet worked out from the one the search picks."""

    def test_deriving_starts_from_the_pick_itself(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": "ego.spawn", "mode": "derived"},
        )
        spawn = _entity(store, draft_id, "ego").spawn
        assert spawn.mode == "derived"
        assert spawn.binding is not None and spawn.binding.type == "matched"

    def test_a_derived_lanelet_reaches_the_sweeper_as_a_binding(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The starter searches NPC1's spawn; the ego follows it, one lane over."""
        from autoware_carla_scenario.authoring.hydra_config import (
            build_scenario_config,
        )

        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": "ego.spawn", "mode": "derived"},
        )
        client.post(
            f"/draft/{draft_id}/lanelet-binding",
            data={"slot": "ego.spawn", "binding_type": "adjacent"},
        )
        client.post(
            f"/draft/{draft_id}/lanelet-binding",
            data={
                "slot": "ego.spawn",
                "binding_type": "adjacent",
                "binding_side": "right",
            },
        )
        sweep = build_scenario_config(_document(store, draft_id))["sweep"]
        assert sweep["bindings"]["ego.spawn_lanelet_id"] == {
            "type": "adjacent",
            "side": "right",
        }

    def test_a_binding_that_works_out_an_offset_is_not_offered_for_a_lanelet(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/lanelet-mode",
            data={"slot": "ego.spawn", "mode": "derived"},
        )
        client.post(
            f"/draft/{draft_id}/lanelet-binding",
            data={"slot": "ego.spawn", "binding_type": "stop_line_offset"},
        )
        binding = _entity(store, draft_id, "ego").spawn.binding
        assert binding is not None and binding.type == "matched"

        body = client.get(f"/draft/{draft_id}/inspector/ego").text
        chooser = body.split('name="binding_type"', 1)[1].split("</select>", 1)[0]
        assert 'value="adjacent"' in chooser
        assert 'value="stop_line_offset"' not in chooser

    def test_a_spawn_can_stand_off_the_lane_and_turned(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A pedestrian at the kerb, facing across the road."""
        client.post(
            f"/draft/{draft_id}/entity/npc1",
            data={"spawn_t": "-3", "spawn_heading_deg": "90"},
        )
        spawn = _entity(store, draft_id, "npc1").spawn
        assert spawn.t == -3.0
        assert spawn.heading == pytest.approx(math.pi / 2)
        assert spawn.heading_deg == pytest.approx(90.0)

    def test_the_ego_spawn_stands_off_the_lane_and_turned_too(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The run reads ``ego.spawn_t`` / ``ego.spawn_heading`` from the
        document, so the inspector edits them for the ego as for any entity
        (#2442) -- but offers no hidden spawn, which an ego cannot have."""
        body = client.get(f"/draft/{draft_id}/inspector/ego").text
        assert 'name="spawn_t"' in body
        assert 'name="spawn_heading_deg"' in body
        assert 'name="spawn_hidden"' not in body
        client.post(
            f"/draft/{draft_id}/entity/ego",
            data={"spawn_t": "0.75", "spawn_heading_deg": "-5"},
        )
        document = _document(store, draft_id)
        assert document.ego is not None
        assert document.ego.spawn.t == 0.75
        assert document.ego.spawn.heading_deg == pytest.approx(-5.0)
        from autoware_carla_scenario.authoring.hydra_config import (
            build_scenario_config,
        )

        from ._exported_config import resolved_config

        ego = resolved_config(document, build_scenario_config(document))["ego"]
        assert ego["spawn_t"] == 0.75
        assert ego["spawn_heading"] == pytest.approx(math.radians(-5.0))

    def test_editing_a_spawn_does_not_round_its_heading(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The field shows the heading rounded; posting it back must not round it."""
        client.post(
            f"/draft/{draft_id}/entity/npc1", data={"spawn_heading_deg": "7.0705"}
        )
        stored = _entity(store, draft_id, "npc1").spawn.heading
        client.post(
            f"/draft/{draft_id}/entity/npc1",
            data={"spawn_heading_deg": "7.1", "spawn_t": "-1"},
        )
        assert _entity(store, draft_id, "npc1").spawn.heading == stored

    def test_a_pedestrian_is_offered_no_initial_speed(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A walk card sets how fast a pedestrian goes; the validator refuses
        an initial speed, so the inspector offers none -- unless one is set,
        and has to be cleared."""
        client.post(f"/draft/{draft_id}/entity", data={"kind": "pedestrian"})
        walker = next(
            e for e in _document(store, draft_id).entities if e.kind == "pedestrian"
        )
        field = 'name="initial_speed_kmh"'
        inspector = f"/draft/{draft_id}/inspector/{walker.id}"
        assert field not in client.get(inspector).text
        assert field in client.get(f"/draft/{draft_id}/inspector/npc1").text
        client.post(
            f"/draft/{draft_id}/entity/{walker.id}", data={"initial_speed_kmh": "4"}
        )
        assert field in client.get(inspector).text

    def test_naming_a_blueprint_drops_the_size_that_chose_one(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """The validator refuses a size beside a named blueprint and the
        inspector has no size field, so naming one clears it; ``auto`` keeps it."""
        draft = _draft(store, draft_id)
        npc = _present(draft.document.entity("npc1"), "npc1")
        npc.vehicle_type = "auto"
        npc.size = EntitySize(length=4.5, width=1.8)
        store.save(draft)
        client.post(f"/draft/{draft_id}/entity/npc1", data={"vehicle_type": "auto"})
        assert _entity(store, draft_id, "npc1").size is not None
        client.post(
            f"/draft/{draft_id}/entity/npc1",
            data={"vehicle_type": "vehicle.mini.cooper"},
        )
        assert _entity(store, draft_id, "npc1").size is None
        assert not [
            i
            for i in validate_document(_document(store, draft_id)).errors
            if i.path.endswith(".size")
        ]


class TestDraftsDoNotShareAnExport:
    """The staged wheelhouse belongs to a draft, not to a document id (#678).

    Every draft made from one starter has the same document id -- ``my_cut_in``,
    ``new_scenario`` -- so an archive keyed by it was one archive shared by all
    of them: one draft's link served another's export.
    """

    def test_two_drafts_from_one_starter_are_staged_apart(self, tmp_path: Path) -> None:
        app = create_app(tmp_path / "drafts", tmp_path / "packages")
        service = app.state.service
        a = service.create_draft("cut_in", title="Draft A")
        b = service.create_draft("cut_in", title="Draft B")
        assert a.document.id == b.document.id == "my_cut_in"
        assert service.archive_path(a) != service.archive_path(b)

        archive = service.archive_path(a)
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(b"PK-wheelhouse-of-draft-A")

        client = TestClient(app, base_url="http://127.0.0.1")
        other = client.get(f"/draft/{b.id}/wheelhouse.zip")
        assert other.status_code == 404
        assert "No exported wheelhouse" in other.text
        own = client.get(f"/draft/{a.id}/wheelhouse.zip")
        assert own.status_code == 200
        assert own.content == b"PK-wheelhouse-of-draft-A"
        assert (
            'filename="my_cut_in-wheelhouse.zip"' in own.headers["content-disposition"]
        )

    def test_exporting_one_draft_gives_the_other_nothing_to_download(
        self, client: TestClient, offline_export: None
    ) -> None:
        ids = []
        for title in ("Draft A", "Draft B"):
            response = client.post(
                "/new", data={"kind": "cut_in", "title": title}, follow_redirects=False
            )
            ids.append(response.headers["location"].rsplit("/", 1)[-1])
        a, b = ids
        client.post(f"/draft/{a}/export", data={"dev_mode": "on"})
        assert client.get(f"/draft/{a}/wheelhouse.zip").status_code == 200
        assert client.get(f"/draft/{b}/wheelhouse.zip").status_code == 404

    def test_the_download_is_the_archive_the_export_staged(
        self, client: TestClient, offline_export: None, store: DraftStore, draft_id: str
    ) -> None:
        """Renaming the scenario afterwards does not orphan the archive, and the
        file keeps the name of the package it actually holds."""
        client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
        draft = _draft(store, draft_id)
        draft.document.id = "renamed"
        store.save(draft)
        download = client.get(f"/draft/{draft_id}/wheelhouse.zip")
        assert download.status_code == 200
        assert (
            'filename="my_cut_in-wheelhouse.zip"'
            in download.headers["content-disposition"]
        )

        # A re-export under the new id replaces it rather than leaving both.
        client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
        staged = client.app.state.service.export_dir / draft_id  # type: ignore[attr-defined]
        assert sorted(p.name for p in staged.iterdir()) == ["renamed-wheelhouse.zip"]

    def test_an_export_in_progress_never_exposes_a_partial_archive(
        self,
        client: TestClient,
        offline_export: None,
        monkeypatch: pytest.MonkeyPatch,
        draft_id: str,
    ) -> None:
        """The archive is written aside and renamed into place, so a download
        while a second export is zipping gets the first export, whole."""
        from autoware_carla_scenario.editor import service as service_module

        client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
        first = client.get(f"/draft/{draft_id}/wheelhouse.zip").content
        assert zipfile.ZipFile(io.BytesIO(first)).namelist()

        zipping = threading.Event()
        release = threading.Event()
        real_zip = service_module._zip_directory

        def _slow_zip(source: Path, archive: Path) -> None:
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_bytes(b"PK-half-written")
            zipping.set()
            assert release.wait(_HANG_S)
            real_zip(source, archive)

        monkeypatch.setattr(service_module, "_zip_directory", _slow_zip)
        exporter = threading.Thread(
            target=lambda: client.post(
                f"/draft/{draft_id}/export", data={"dev_mode": "on"}
            )
        )
        exporter.start()
        try:
            assert zipping.wait(_HANG_S)
            during = client.get(f"/draft/{draft_id}/wheelhouse.zip")
        finally:
            release.set()
            exporter.join(_HANG_S)
        assert not exporter.is_alive(), "the export never finished"
        assert during.status_code == 200
        assert during.content == first
        after = client.get(f"/draft/{draft_id}/wheelhouse.zip").content
        assert zipfile.ZipFile(io.BytesIO(after)).namelist()


class TestTheStagedWheelhouseLivesAsLongAsItsDraft:
    """A staged wheelhouse is kept for every download, and goes with its draft (#1702).

    The archive is a few hundred MB.  Nothing removed it, so a deleted draft's
    archive -- which no route can reach any more -- stayed in the export
    directory for good.
    """

    @staticmethod
    def _stage(service: EditorService, draft: Draft, tmp_path: Path) -> Path:
        """Stage a tiny wheelhouse for *draft*, as a finished export does."""
        source = tmp_path / "src" / f"{draft.id}_wheelhouse"
        source.mkdir(parents=True)
        (source / "a-0.1.0-py3-none-any.whl").write_text("x", encoding="utf-8")
        return _present(service._stage_archive(source, draft), "the staged archive")

    def test_deleting_a_draft_removes_its_archive(self, tmp_path: Path) -> None:
        service = EditorService(DraftStore(tmp_path / "drafts"), tmp_path / "exports")
        doomed = service.create_draft()
        kept = service.create_draft()
        doomed_archive = self._stage(service, doomed, tmp_path)
        kept_archive = self._stage(service, kept, tmp_path)
        assert doomed_archive.is_file() and kept_archive.is_file()

        assert service.delete_draft(doomed.id) is True
        assert not (tmp_path / "exports" / doomed.id).exists()
        # Another draft's archive is not the deleted draft's to remove.
        assert kept_archive.is_file()
        assert service.staged_archive(kept) == kept_archive

    def test_deleting_a_missing_draft_touches_no_archive(self, tmp_path: Path) -> None:
        """Nothing was deleted, so nothing staged is removed either."""
        service = EditorService(DraftStore(tmp_path / "drafts"), tmp_path / "exports")
        draft = service.create_draft()
        archive = self._stage(service, draft, tmp_path)
        service.store.path_for(draft.id).unlink()
        assert service.delete_draft(draft.id) is False
        assert archive.is_file()

    def test_the_delete_route_removes_the_archive(
        self, client: TestClient, offline_export: None, draft_id: str
    ) -> None:
        client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
        packages = client.app.state.service.export_dir  # type: ignore[attr-defined]
        assert (packages / draft_id / "my_cut_in-wheelhouse.zip").is_file()

        response = client.post(f"/draft/{draft_id}/delete", follow_redirects=False)
        assert response.status_code == 303
        assert list(packages.iterdir()) == []

    def test_the_download_link_can_be_followed_again(
        self, client: TestClient, offline_export: None, draft_id: str
    ) -> None:
        """The report keeps its link on the page, and an interrupted or
        mislaid download is fetched again rather than re-exported -- an export
        is minutes of resolving and building -- so serving the zip keeps it."""
        client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
        first = client.get(f"/draft/{draft_id}/wheelhouse.zip")
        second = client.get(f"/draft/{draft_id}/wheelhouse.zip")
        assert first.status_code == second.status_code == 200
        assert second.content == first.content
        assert zipfile.ZipFile(io.BytesIO(second.content)).namelist()

    def test_a_draft_deleted_during_its_export_gets_nothing_staged(
        self,
        client: TestClient,
        offline_export: None,
        monkeypatch: pytest.MonkeyPatch,
        draft_id: str,
    ) -> None:
        """An export that finishes after its draft was deleted would otherwise
        stage an archive no route can reach -- the leak this issue is about."""
        from autoware_carla_scenario.editor import service as service_module

        zipping = threading.Event()
        release = threading.Event()
        real_zip = service_module._zip_directory

        def _slow_zip(source: Path, archive: Path) -> None:
            zipping.set()
            assert release.wait(_HANG_S)
            real_zip(source, archive)

        monkeypatch.setattr(service_module, "_zip_directory", _slow_zip)
        answers: list[Any] = []
        exporter = threading.Thread(
            target=lambda: answers.append(
                client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
            )
        )
        exporter.start()
        try:
            assert zipping.wait(_HANG_S)
            deleted = client.post(f"/draft/{draft_id}/delete", follow_redirects=False)
            assert deleted.status_code == 303
        finally:
            release.set()
            exporter.join(_HANG_S)
        assert not exporter.is_alive(), "the export never finished"
        packages = client.app.state.service.export_dir  # type: ignore[attr-defined]
        assert not (packages / draft_id).exists()
        # Nothing was staged, so the answer offers no link to download it but
        # says why (#2559): the link would be a 404.
        [answer] = answers
        assert answer.status_code == 404
        assert "was deleted while it was being exported" in answer.text
        assert "wheelhouse.zip" not in answer.text
        assert "Wheelhouse exported" not in answer.text


class TestTheDownloadOpensTheArchiveUnderItsLock:
    """The download opens the archive before it responds, under the archive lock (#1719).

    The route used to hand ``FileResponse`` a path, which it stats and opens
    only once the response is sent.  A draft deleted, or re-exported under a
    new scenario id, in between removed the file, and Starlette's
    ``RuntimeError`` was a 500 rather than the "No exported wheelhouse" 404 a
    stale link gets.
    """

    _PAYLOAD = b"PK-" + bytes(range(256)) * 9000

    @classmethod
    def _staged(cls, tmp_path: Path) -> tuple[Any, EditorService, Draft, Path]:
        """An app whose one draft has :attr:`_PAYLOAD` staged as its archive."""
        app = create_app(tmp_path / "drafts", tmp_path / "packages")
        service = app.state.service
        draft = service.create_draft("cut_in")
        archive = service.archive_path(draft)
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(cls._PAYLOAD)
        return app, service, draft, archive

    def test_a_download_serves_the_bytes_length_and_name(self, tmp_path: Path) -> None:
        app, _, draft, _ = self._staged(tmp_path)
        download = TestClient(app, base_url="http://127.0.0.1").get(
            f"/draft/{draft.id}/wheelhouse.zip"
        )
        assert download.status_code == 200
        assert download.content == self._PAYLOAD
        assert download.headers["content-length"] == str(len(self._PAYLOAD))
        assert download.headers["content-type"] == "application/zip"
        assert download.headers["content-disposition"] == (
            'attachment; filename="my_cut_in-wheelhouse.zip"'
        )

    def test_an_archive_removed_after_its_lookup_is_a_404_not_a_500(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The archive goes between finding its path and opening it -- as a
        delete or a re-export under a new id removed it before the fix."""
        app, service, draft, archive = self._staged(tmp_path)
        real_lookup = service.staged_archive

        def _lookup_then_lose(staged: Draft) -> Path | None:
            found = real_lookup(staged)
            archive.unlink()
            return found

        monkeypatch.setattr(service, "staged_archive", _lookup_then_lose)
        # raise_server_exceptions stays on: a 500 would raise here.
        download = TestClient(app, base_url="http://127.0.0.1").get(
            f"/draft/{draft.id}/wheelhouse.zip"
        )
        assert download.status_code == 404
        assert "No exported wheelhouse" in download.text

    def test_an_archive_removed_once_opened_still_downloads_whole(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Once opened, the draft deleted mid-download costs it nothing, and the
        handle is closed when the response is done."""
        app, service, draft, _ = self._staged(tmp_path)
        real_open = service.open_staged_archive
        opened: list[Any] = []

        def _open_then_delete(staged: Draft) -> Any:
            result = real_open(staged)
            opened.append(result)
            assert service.delete_draft(staged.id) is True
            return result

        monkeypatch.setattr(service, "open_staged_archive", _open_then_delete)
        download = TestClient(app, base_url="http://127.0.0.1").get(
            f"/draft/{draft.id}/wheelhouse.zip"
        )
        assert download.status_code == 200
        assert download.content == self._PAYLOAD
        assert not (tmp_path / "packages" / draft.id).exists()
        assert opened and opened[0].file.closed

    def test_a_client_that_disconnects_has_the_archive_closed(
        self, tmp_path: Path
    ) -> None:
        import anyio
        from starlette.requests import ClientDisconnect

        from autoware_carla_scenario.editor.routes import _ArchiveResponse

        _, service, draft, _ = self._staged(tmp_path)
        archive = service.open_staged_archive(draft)
        assert archive is not None
        response = _ArchiveResponse(archive)

        async def _receive() -> dict[str, Any]:
            return {"type": "http.disconnect"}

        async def _send(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.body":
                raise OSError("connection reset")

        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}

        async def _serve() -> None:
            await response(scope, _receive, _send)

        with pytest.raises(ClientDisconnect):
            anyio.run(_serve)
        assert archive.file.closed


@pytest.mark.parametrize(
    ("submitted", "expected"),
    [("", None), ("   ", None), (" carla.lan ", "carla.lan")],
)
def test_a_blank_carla_host_is_the_default(
    client: TestClient,
    draft_id: str,
    monkeypatch: pytest.MonkeyPatch,
    submitted: str,
    expected: Optional[str],
) -> None:
    """Whitespace is blank too: stripped before the default applies (#2166)."""
    from autoware_carla_scenario.maps import opendrive

    service = client.app.state.service  # type: ignore[attr-defined]
    hosts: list[str] = []

    def _fetch(document: ScenarioDocument, *, host: str, port: int) -> str:
        hosts.append(host)
        return "fetched"

    monkeypatch.setattr(service, "fetch_opendrive", _fetch)
    response = client.post(
        f"/draft/{draft_id}/map/opendrive",
        data={"carla_host": submitted, "carla_port": "2000"},
    )
    assert response.status_code == 200
    assert hosts == [expected or opendrive.DEFAULT_HOST]


class TestMapActionsKeepConcurrentEdits:
    """A map operation runs for tens of seconds off the event loop (#679).

    It used to load the draft, work on that copy, and save the whole copy back
    -- reverting every edit made to the draft while it ran.
    """

    @staticmethod
    def _blocking_fetch(
        monkeypatch: pytest.MonkeyPatch, client: TestClient, name: str
    ) -> tuple[threading.Event, threading.Event]:
        """Replace ``fetch_map`` by one that waits to be released, as a git
        clone would take its time, and then names the map *name*."""
        service = client.app.state.service  # type: ignore[attr-defined]
        started = threading.Event()
        release = threading.Event()

        def _fetch(document: ScenarioDocument, *, refresh: bool = False) -> str:
            started.set()
            assert release.wait(_HANG_S)
            document.map.name = name
            return f"{name} cached."

        monkeypatch.setattr(service, "fetch_map", _fetch)
        return started, release

    @staticmethod
    def _in_background(call: Any) -> tuple[threading.Thread, list[Any]]:
        results: list[Any] = []
        thread = threading.Thread(target=lambda: results.append(call()))
        thread.start()
        return thread, results

    def test_an_edit_made_during_a_fetch_survives_it(
        self,
        client: TestClient,
        store: DraftStore,
        monkeypatch: pytest.MonkeyPatch,
        draft_id: str,
    ) -> None:
        started, release = self._blocking_fetch(monkeypatch, client, "FetchedTown")
        thread, results = self._in_background(
            lambda: client.post(f"/draft/{draft_id}/map/fetch", data={})
        )
        try:
            assert started.wait(_HANG_S)
            saved = client.post(
                f"/draft/{draft_id}/save", data={"title": "Edited meanwhile"}
            )
            assert saved.status_code == 200
            client.post(f"/draft/{draft_id}/entity", data={"kind": "pedestrian"})
        finally:
            release.set()
            thread.join(_HANG_S)
        assert not thread.is_alive(), "the map fetch never finished"

        assert results and results[0].status_code == 200
        assert "FetchedTown cached." in results[0].text
        document = _document(store, draft_id)
        # The edits made meanwhile are kept ...
        assert document.title == "Edited meanwhile"
        assert any(e.kind == "pedestrian" for e in document.entities)
        # ... and the fetch applied what it computed.
        assert document.map.name == "FetchedTown"

    def test_a_map_edited_during_a_fetch_is_not_overwritten(
        self,
        client: TestClient,
        store: DraftStore,
        monkeypatch: pytest.MonkeyPatch,
        draft_id: str,
    ) -> None:
        """When the user changed the map itself meanwhile, the fetch's result
        is about a map that is no longer the one chosen: it is refused, said
        so, and the user's choice stands."""
        started, release = self._blocking_fetch(monkeypatch, client, "FetchedTown")
        thread, results = self._in_background(
            lambda: client.post(f"/draft/{draft_id}/map/fetch", data={})
        )
        try:
            assert started.wait(_HANG_S)
            client.post(f"/draft/{draft_id}/scenario", data={"map_name": "UserTown"})
        finally:
            release.set()
            thread.join(_HANG_S)
        assert not thread.is_alive(), "the map fetch never finished"

        assert results and "changed while" in results[0].text
        assert _document(store, draft_id).map.name == "UserTown"

    def test_a_draft_lock_lives_only_while_it_is_used(self, tmp_path: Path) -> None:
        """Lock keys come from URLs, so the table must not keep one per id
        ever asked for; two edits of one draft still share one lock."""
        service = create_app(tmp_path / "drafts", tmp_path / "packages").state.service
        with service.editing("draft_a"):
            assert service._lock("draft_a") is service._lock("draft_a")
            assert "draft_a" in service._locks
        for draft_id in ("draft_b", "draft_c"):
            with service.editing(draft_id):
                pass
        assert "draft_a" not in service._locks
        assert len(service._locks) == 0


class TestLaneletPreviewOffTheLoop:
    """The "load map" preview parses a city; it must not stall the loop (#1335)."""

    def test_a_slow_preview_leaves_other_requests_served(
        self,
        tmp_path: Path,
        at_repo_root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """While one preview is parsing, another request is answered.

        The client is entered as a context manager so every request shares one
        event loop, as they do under uvicorn: an evaluation run inline would
        hold that loop, and the second request would wait for the release that
        only comes after it.
        """
        import asyncio

        from autoware_carla_scenario.editor import map_preview

        started = threading.Event()
        release = threading.Event()
        seen: dict[str, Any] = {}
        real = map_preview.evaluate_slot

        def _slow(*args: Any, **kwargs: Any) -> map_preview.PreviewResult:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                seen["on_loop"] = False
            else:
                seen["on_loop"] = True
            seen["load_map"] = kwargs.get("load_map")
            started.set()
            seen["released"] = release.wait(_HANG_S)
            return real(*args, **{**kwargs, "load_map": False})

        monkeypatch.setattr(map_preview, "evaluate_slot", _slow)
        app = create_app(
            draft_dir=tmp_path / "drafts", export_dir=tmp_path / "packages"
        )
        with TestClient(app, base_url="http://127.0.0.1") as client:
            draft_id = (
                client.post("/new", data={"kind": "cut_in"}, follow_redirects=False)
                .headers["location"]
                .rsplit("/", 1)[-1]
            )
            results: list[Any] = []
            previewer = threading.Thread(
                target=lambda: results.append(
                    client.post(
                        f"/draft/{draft_id}/lanelet-preview",
                        data={"slot": "npc1.spawn", "load_map": "1"},
                    )
                )
            )
            previewer.start()
            try:
                assert started.wait(_HANG_S)
                during = client.get(f"/draft/{draft_id}/yaml")
                answered_while_parsing = not release.is_set()
            finally:
                release.set()
                previewer.join(_HANG_S)
        assert not previewer.is_alive(), "the preview never finished"
        assert during.status_code == 200
        assert answered_while_parsing
        assert seen == {"on_loop": False, "load_map": True, "released": True}
        assert results and results[0].status_code == 200


class TestMapCacheConcurrency:
    """The parsed-map cache is shared by worker threads (#1335)."""

    @pytest.fixture(autouse=True)
    def _maps_in_tmp_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.editor import map_preview

        # The maps are in tmp_path; a parse is held to the map roots (#2412).
        monkeypatch.setenv(map_preview.MAP_ROOTS_ENV, str(tmp_path))

    @staticmethod
    def _paths(tmp_path: Path, name: str) -> Any:
        from autoware_carla_scenario.maps import MapPaths

        return MapPaths(lanelet2_path=tmp_path / f"{name}.osm")

    def test_one_map_asked_for_at_once_is_parsed_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.editor import map_preview

        map_preview.clear_cache()
        started = threading.Event()
        release = threading.Event()
        calls: list[Any] = []

        def _parse(paths: Any) -> Any:
            calls.append(paths)
            started.set()
            assert release.wait(_HANG_S)
            return map_preview._LoadedMap(
                lanelet_map=None, routing_graph=None, lanelet_count=1
            )

        monkeypatch.setattr(map_preview, "_parse", _parse)
        document = ScenarioDocument()
        paths = self._paths(tmp_path, "town")
        loaded: list[Any] = []
        threads = [
            threading.Thread(
                target=lambda: loaded.append(map_preview._load(document, paths))
            )
            for _ in range(4)
        ]
        for thread in threads:
            thread.start()
        try:
            # The first parse is under way; the others queue behind it.
            assert started.wait(_HANG_S)
        finally:
            release.set()
            for thread in threads:
                thread.join(_HANG_S)
        assert not any(thread.is_alive() for thread in threads)
        assert len(calls) == 1
        assert len(loaded) == 4
        assert all(item is loaded[0] for item in loaded)
        assert map_preview._LOADING == {}
        map_preview.clear_cache()

    def test_a_parse_does_not_hold_up_another_map(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only the map being parsed waits: the cache lock is not held across
        the parse, so another map loads, and a lookup answers, meanwhile."""
        from autoware_carla_scenario.editor import map_preview

        map_preview.clear_cache()
        slow = self._paths(tmp_path, "slow")
        fast = self._paths(tmp_path, "fast")
        started = threading.Event()
        release = threading.Event()

        def _parse(paths: Any) -> Any:
            if paths is slow:
                started.set()
                assert release.wait(_HANG_S)
            return map_preview._LoadedMap(
                lanelet_map=None, routing_graph=None, lanelet_count=1
            )

        monkeypatch.setattr(map_preview, "_parse", _parse)
        document = ScenarioDocument()
        thread = threading.Thread(target=lambda: map_preview._load(document, slow))
        thread.start()
        try:
            assert started.wait(_HANG_S)
            assert map_preview._load(document, fast).lanelet_count == 1
            assert map_preview.is_map_loaded(document, fast)
            assert not map_preview.is_map_loaded(document, slow)
        finally:
            release.set()
            thread.join(_HANG_S)
        assert not thread.is_alive()
        assert map_preview.is_map_loaded(document, slow)
        map_preview.clear_cache()

    def test_editing_the_map_files_invalidates_the_parse(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A map edited while the editor runs -- its .osm, OpenDRIVE or
        map_projector_info.yaml -- is parsed again, and the stale parse does
        not keep a slot (#2446)."""
        import os

        from autoware_carla_scenario.editor import map_preview
        from autoware_carla_scenario.maps import MapPaths

        map_preview.clear_cache()
        calls: list[Any] = []

        def _parse(paths: Any) -> Any:
            calls.append(paths)
            return map_preview._LoadedMap(
                lanelet_map=None, routing_graph=None, lanelet_count=len(calls)
            )

        monkeypatch.setattr(map_preview, "_parse", _parse)
        osm = tmp_path / "town.osm"
        osm.write_text("<osm/>")
        xodr = tmp_path / "town.xodr"
        xodr.write_text("<OpenDRIVE/>")
        projector = tmp_path / "map_projector_info.yaml"
        paths = MapPaths(lanelet2_path=osm, xodr_path=xodr)
        document = ScenarioDocument()

        def _touch(path: Path, text: str, ns: int) -> None:
            path.write_text(text)
            os.utime(path, ns=(ns, ns))

        first = map_preview._load(document, paths)
        assert map_preview._load(document, paths) is first
        assert len(calls) == 1

        _touch(osm, "<osm><node/></osm>", 2_000_000_000_000_000_000)
        assert not map_preview.is_map_loaded(document, paths)
        second = map_preview._load(document, paths)
        assert second is not first
        assert len(calls) == 2
        # The stale parse went, rather than keep one of the two slots.
        assert list(map_preview._MAP_CACHE.values()) == [second]

        _touch(xodr, "<OpenDRIVE><road/></OpenDRIVE>", 2_000_000_000_000_000_000)
        map_preview._load(document, paths)
        assert len(calls) == 3
        _touch(projector, "projector_type: MGRS\n", 2_000_000_000_000_000_000)
        third = map_preview._load(document, paths)
        assert len(calls) == 4
        assert map_preview._load(document, paths) is third
        map_preview.clear_cache()


class TestMapRootsGuardEveryRead:
    """A map outside SCENARIO_EDITOR_MAP_ROOTS is not parsed for a preview
    either, as it is not drawn (#2412)."""

    @staticmethod
    def _stub_parse(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
        from autoware_carla_scenario.editor import map_preview

        calls: list[Any] = []

        def _parse(paths: Any) -> Any:
            calls.append(paths)
            return map_preview._LoadedMap(
                lanelet_map=None, routing_graph=None, lanelet_count=1
            )

        monkeypatch.setattr(map_preview, "_parse", _parse)
        return calls

    @pytest.mark.parametrize("outside", ["lanelet2", "xodr"])
    def test_a_map_file_outside_the_roots_is_not_parsed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outside: str
    ) -> None:
        from autoware_carla_scenario.editor import map_preview
        from autoware_carla_scenario.maps import MapPaths

        roots = tmp_path / "roots"
        elsewhere = tmp_path / "elsewhere"
        roots.mkdir()
        elsewhere.mkdir()
        monkeypatch.setenv(map_preview.MAP_ROOTS_ENV, str(roots))
        calls = self._stub_parse(monkeypatch)
        map_preview.clear_cache()
        paths = MapPaths(
            lanelet2_path=(elsewhere if outside == "lanelet2" else roots) / "m.osm",
            xodr_path=(elsewhere if outside == "xodr" else roots) / "m.xodr",
        )
        try:
            with pytest.raises(
                FileNotFoundError, match="outside the editor's map roots"
            ):
                map_preview._load(ScenarioDocument(), paths)
            assert calls == []
            # Inside the roots, the same map parses.
            monkeypatch.setenv(map_preview.MAP_ROOTS_ENV, str(tmp_path))
            assert map_preview._load(ScenarioDocument(), paths).lanelet_count == 1
            # A parse cached before the roots narrowed is not answered either.
            monkeypatch.setenv(map_preview.MAP_ROOTS_ENV, str(roots))
            with pytest.raises(
                FileNotFoundError, match="outside the editor's map roots"
            ):
                map_preview._load(ScenarioDocument(), paths)
        finally:
            map_preview.clear_cache()

    def test_an_area_does_not_read_an_opendrive_map_outside_the_roots(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.conditions import map_area
        from autoware_carla_scenario.editor import map_preview
        from autoware_carla_scenario.maps import MapPaths

        roots = tmp_path / "roots"
        roots.mkdir()
        xodr = tmp_path / "m.xodr"
        xodr.write_text("<OpenDRIVE/>")
        monkeypatch.setenv(map_preview.MAP_ROOTS_ENV, str(roots))

        def _never(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("read an OpenDRIVE map outside the roots")

        monkeypatch.setattr(map_area, "surface_regions", _never)
        result = map_preview.evaluate_area(
            ScenarioDocument(),
            {"ground": "SURFACE_RAISED"},
            paths=MapPaths(lanelet2_path=roots / "m.osm", xodr_path=xodr),
        )
        assert "outside the editor's map roots" in result.error
        assert not result.map_loaded

    def test_opendrive_is_not_fetched_into_a_directory_outside_the_roots(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fetching resolves the map directory, a typed path (#2414)."""
        from autoware_carla_scenario.editor import map_preview
        from autoware_carla_scenario.editor import service as service_module

        roots = tmp_path / "roots"
        elsewhere = tmp_path / "elsewhere"
        roots.mkdir()
        elsewhere.mkdir()
        monkeypatch.setenv(map_preview.MAP_ROOTS_ENV, str(roots))
        fetched: list[Any] = []

        def _ensure_xodr(resolved: Any, **kwargs: Any) -> Path:
            fetched.append(resolved)
            return roots / "m.xodr"

        monkeypatch.setattr(service_module, "resolve_directory", lambda d: d)
        monkeypatch.setattr(service_module, "ensure_xodr", _ensure_xodr)
        service = EditorService(DraftStore(tmp_path / "drafts"))
        document = ScenarioDocument()
        document.map.directory = str(elsewhere)
        with pytest.raises(EditorError, match="outside the editor's map roots"):
            service.fetch_opendrive(document, host="localhost", port=2000)
        assert fetched == []
        # Inside the roots, the same fetch writes.
        document.map.directory = str(roots)
        assert service.fetch_opendrive(document, host="localhost", port=2000) == (
            "OpenDRIVE written to m.xodr."
        )
        assert fetched == [str(roots)]
        # A NUL byte, which resolve() raises ValueError for, is refused too.
        document.map.directory = str(roots) + "\x00"
        with pytest.raises(EditorError, match="outside the editor's map roots"):
            service.fetch_opendrive(document, host="localhost", port=2000)


class TestDerivedCachesAreLeastRecentlyUsed:
    """A hit moves the entry to the end, as evaluate_slot's does (#2412)."""

    @staticmethod
    def _loaded(monkeypatch: pytest.MonkeyPatch) -> Any:
        from autoware_carla_scenario.editor import map_preview

        loaded = map_preview._LoadedMap(
            lanelet_map=None, routing_graph=None, lanelet_count=1
        )
        monkeypatch.setattr(map_preview, "_loaded", lambda *a, **k: loaded)
        return loaded

    def test_derive_lanelet(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import json
        from types import SimpleNamespace

        from autoware_carla_scenario.editor import map_preview

        loaded = self._loaded(monkeypatch)
        binding = {"type": "successor"}
        slot: Any = SimpleNamespace(
            key="k",
            choice=SimpleNamespace(
                binding=SimpleNamespace(to_sweep_dict=lambda: binding)
            ),
        )
        asked = (json.dumps(binding, sort_keys=True), 1)
        loaded.derived[asked] = 11
        loaded.derived[("other", 2)] = 22
        assert map_preview.derive_lanelet(ScenarioDocument(), slot, 1) == 11
        assert list(loaded.derived) == [("other", 2), asked]

    def test_resolve_spawn_offset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import json

        from autoware_carla_scenario.editor import map_preview

        loaded = self._loaded(monkeypatch)
        binding = {"type": "stop_line_offset"}
        asked = (json.dumps(["s", binding], sort_keys=True), 1)
        offset = map_preview.SpawnOffset(lanelet_id=1, s=2.0)
        loaded.offsets[asked] = offset
        loaded.offsets[("other", 2)] = map_preview.SpawnOffset(lanelet_id=2)
        found = map_preview.resolve_spawn_offset(ScenarioDocument(), "s", binding, 1)
        assert found is offset
        assert list(loaded.offsets) == [("other", 2), asked]


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "NaN"])
def test_a_form_number_that_is_not_finite_is_refused(raw: str) -> None:
    """A NaN timeout typed into the editor never fires (#934)."""
    from autoware_carla_scenario.editor.service import EditorError, _as_float

    with pytest.raises(EditorError, match="finite"):
        _as_float(raw, "Timeout", 60.0)
    assert _as_float(" 12.5 ", "Timeout", 60.0) == 12.5
    assert _as_float("", "Timeout", 60.0) == 60.0


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "NaN", "1e400"])
def test_a_number_field_that_is_not_finite_is_refused(raw: str) -> None:
    """The inspector's number fields refuse what _as_float refuses (#934,
    #2134): no field means a NaN or an infinity."""
    from autoware_carla_scenario.authoring.registry import FieldSpec
    from autoware_carla_scenario.editor.forms import parse_params, parse_value

    spec = FieldSpec("speed", "Speed", "number", 1.0)
    with pytest.raises(ValueError) as error:
        parse_value(spec, raw, present=True)
    assert str(error.value) == f"must be a finite number, got {raw!r}"
    with pytest.raises(ValueError) as error:
        parse_params((spec,), {"speed": raw})
    assert str(error.value) == f"Speed: must be a finite number, got {raw!r}"
    assert parse_value(spec, " 12.5 ", present=True) == 12.5
    assert parse_value(spec, "-3", present=True) == -3.0
    assert parse_value(spec, "", present=True) == 1.0


class TestTheGate:
    """A logical scenario's gate, edited in the scenario inspector (docs/gate.md).

    A checkbox, a bar and a number per threshold; shares in percent.
    """

    @staticmethod
    def _on(client: TestClient, draft_id: str, **fields: str) -> Any:
        data = {"gate_form": "1", "gate_enabled": "1", **fields}
        return client.post(f"/draft/{draft_id}/scenario", data=data)

    def test_the_inspector_offers_a_gate(
        self, client: TestClient, draft_id: str
    ) -> None:
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'name="gate_enabled"' in body
        assert "add a route search first" in body

    def test_turning_the_gate_on_shows_a_row_per_threshold(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._on(client, draft_id)
        gate = _document(store, draft_id).gate
        assert gate is not None and gate.judged() == ["min_runs"]
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'name="gate_on_min_success_rate"' in body
        assert 'type="range"' in body
        # Unticked: its bar and number are disabled, so they are not sent.
        row = body.split('name="gate_on_min_success_rate"')[1].split(
            "</div>\n  </div>"
        )[0]
        assert "disabled" in row

    def test_a_ticked_threshold_without_a_value_takes_its_default(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._on(client, draft_id, gate_on_min_success_rate="1")
        gate = _document(store, draft_id).gate
        assert gate is not None and gate.min_success_rate == pytest.approx(0.9)

    def test_shares_are_edited_in_percent(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._on(
            client,
            draft_id,
            gate_min_runs="8",
            gate_on_min_success_rate="1",
            gate_min_success_rate="95",
            gate_on_max_lateral_spread_m="1",
            gate_max_lateral_spread_m="0.4",
            # Not ticked: not judged, whatever its number says.
            gate_min_odd_coverage="50",
        )
        gate = _document(store, draft_id).gate
        assert gate is not None
        assert (gate.min_runs, gate.min_success_rate) == (8, pytest.approx(0.95))
        assert gate.max_lateral_spread_m == 0.4
        assert gate.min_odd_coverage is None
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert (
            'name="gate_min_success_rate"\n             min="0" step="1" value="95"'
            in body
        )
        # A spread is judged: how it is measured is shown.
        assert 'name="gate_consistency_stations"' in body

    def test_cover_items_are_added_kept_and_dropped(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._on(client, draft_id, gate_item_new="speed_at_cut_in")
        gate = _document(store, draft_id).gate
        assert gate is not None
        assert [(e.item, e.min) for e in gate.coverage_items] == [
            ("speed_at_cut_in", 1.0)
        ]
        self._on(
            client,
            draft_id,
            gate_item_name_0="speed_at_cut_in",
            gate_item_on_0="1",
            gate_item_min_0="80",
            gate_item_new="gap",
        )
        gate = _document(store, draft_id).gate
        assert gate is not None
        assert [(e.item, e.min) for e in gate.coverage_items] == [
            ("speed_at_cut_in", pytest.approx(0.8)),
            ("gap", 1.0),
        ]
        # Unticked: dropped.
        self._on(
            client,
            draft_id,
            gate_item_name_0="speed_at_cut_in",
            gate_item_min_0="80",
            gate_item_name_1="gap",
            gate_item_on_1="1",
            gate_item_min_1="100",
        )
        gate = _document(store, draft_id).gate
        assert gate is not None
        assert [e.item for e in gate.coverage_items] == ["gap"]

    @pytest.mark.parametrize("unticked", ["0", "off", "false", "no", ""])
    def test_a_checkbox_posted_unticked_is_not_ticked(self, unticked: str) -> None:
        """Read as every checkbox is (registry.is_checked, #2235), not by
        truthiness: a posted "0" or "off" is not ticked."""
        from autoware_carla_scenario.editor.service import parse_gate_form

        assert parse_gate_form({"gate_enabled": unticked}) is None
        gate = parse_gate_form(
            {
                "gate_enabled": "1",
                "gate_on_min_success_rate": unticked,
                "gate_min_success_rate": "95",
                "gate_item_name_0": "gap",
                "gate_item_on_0": unticked,
                "gate_item_min_0": "80",
            }
        )
        assert gate is not None
        assert gate.min_success_rate is None
        assert gate.coverage_items == []
        ticked = parse_gate_form(
            {
                "gate_enabled": "on",
                "gate_on_min_success_rate": "true",
                "gate_min_success_rate": "95",
                "gate_item_name_0": "gap",
                "gate_item_on_0": "yes",
                "gate_item_min_0": "80",
            }
        )
        assert ticked is not None
        assert ticked.min_success_rate == pytest.approx(0.95)
        assert [e.item for e in ticked.coverage_items] == ["gap"]

    def test_every_threshold_of_the_gate_has_a_row(self) -> None:
        """A new GateSpec threshold must reach the editor, as a share in %
        exactly when the model bounds it to 0-1."""
        from annotated_types import Le

        from autoware_carla_scenario.authoring.models import GateSpec
        from autoware_carla_scenario.editor.service import (
            GATE_CONSISTENCY_FIELDS,
            GATE_FIELDS,
        )

        fields = {f.name: f for f in GATE_FIELDS + GATE_CONSISTENCY_FIELDS}
        assert set(fields) | {"coverage_items"} == set(GateSpec.model_fields)
        for name, field in fields.items():
            share = any(
                isinstance(m, Le) and m.le == 1.0
                for m in GateSpec.model_fields[name].metadata
            )
            assert field.percent == share, name

    def test_turning_the_gate_off_drops_it(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._on(client, draft_id)
        client.post(f"/draft/{draft_id}/scenario", data={"gate_form": "1"})
        assert _document(store, draft_id).gate is None

    def test_a_share_over_100_percent_is_refused(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        response = self._on(
            client, draft_id, gate_on_min_success_rate="1", gate_min_success_rate="150"
        )
        assert "Gate:" in response.text
        assert _document(store, draft_id).gate is None

    def test_a_cover_item_name_already_listed_is_refused(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Stored, the second row is only the validator's "named twice"
        error: refused at edit time, as a taken signal group name is (#2707)."""
        self._on(client, draft_id, gate_item_new="gap")
        response = self._on(
            client,
            draft_id,
            gate_item_name_0="gap",
            gate_item_on_0="1",
            gate_item_min_0="80",
            gate_item_new="gap",
        )
        assert "Gate: there is already a cover item called 'gap'." in html.unescape(
            response.text
        )
        gate = _document(store, draft_id).gate
        assert gate is not None
        assert [(e.item, e.min) for e in gate.coverage_items] == [("gap", 1.0)]

    def test_a_cover_item_name_with_a_space_is_refused(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        response = self._on(client, draft_id, gate_item_new="speed at")
        assert "has no spaces" in response.text
        assert _document(store, draft_id).gate is None

    @staticmethod
    def _stored_gate(store: DraftStore, draft_id: str) -> Any:
        """A gate whose thresholds :g used to round, stored as a run reads it."""
        from autoware_carla_scenario.authoring.models import (
            GateCoverageItem,
            GateSpec,
        )

        draft = _draft(store, draft_id)
        draft.document.gate = GateSpec(
            min_runs=1234567,
            min_success_rate=0.1234567,
            min_case_coverage=0.9999999,
            max_lateral_spread_m=0.123456789,
            coverage_items=[GateCoverageItem(item="gap", min=0.9999999)],
        )
        store.save(draft)
        return draft.document.gate

    def test_the_form_shows_every_digit_stored(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """#2442: ``:g`` showed 12.3457 %, 100 % and 1.23457e+06."""
        self._stored_gate(store, draft_id)
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        for name, shown in (
            ("gate_min_runs", "1234567"),
            ("gate_min_success_rate", "12.34567"),
            ("gate_min_case_coverage", "99.99999"),
            ("gate_max_lateral_spread_m", "0.123456789"),
            ("gate_item_min_0", "99.99999"),
        ):
            assert re.search(
                rf'name="{name}"\s+min="0" step="[^"]*" value="{re.escape(shown)}"',
                body,
            ), name
        # A value off the number's step is invalid to the browser, and htmx
        # sends no invalid form: the gate's form skips that check.
        gate_form = re.search(
            r"<form[^>]*>\s*<input[^>]*>\s*<input[^>]*gate_form", body
        )
        assert gate_form is not None
        assert "novalidate" in gate_form.group(0)

    def test_posting_the_form_unchanged_keeps_every_threshold(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """An edit of one row posts every other row as shown; none of them
        may move (#2442)."""
        before = self._stored_gate(store, draft_id)
        response = self._on(
            client,
            draft_id,
            gate_min_runs="1234567",
            gate_on_min_success_rate="1",
            gate_min_success_rate="12.34567",
            gate_on_min_case_coverage="1",
            gate_min_case_coverage="99.99999",
            gate_on_max_lateral_spread_m="1",
            gate_max_lateral_spread_m="0.123456789",
            gate_consistency_stations="20",
            gate_consistency_min_runs="2",
            gate_item_name_0="gap",
            gate_item_on_0="1",
            gate_item_min_0="99.99999",
        )
        assert "Gate:" not in response.text
        assert _document(store, draft_id).gate == before

    def test_a_changed_threshold_is_saved(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        self._stored_gate(store, draft_id)
        self._on(
            client,
            draft_id,
            gate_min_runs="1234568",
            gate_on_min_success_rate="1",
            gate_min_success_rate="12.5",
        )
        gate = _document(store, draft_id).gate
        assert gate is not None
        assert gate.min_runs == 1234568
        assert gate.min_success_rate == pytest.approx(0.125)


class TestAMapOperationThatChangesNothingKeepsTheRevision:
    """A map operation that changed nothing saves nothing (#2559).

    ``run_map_operation`` saved unconditionally, so fetching the OpenDRIVE --
    which never changes the document -- or fetching a map already resolved
    bumped the revision, and another tab's next edit was refused with 409.
    """

    def test_another_tab_s_form_stays_current(self, tmp_path: Path) -> None:
        service = EditorService(DraftStore(tmp_path / "drafts"), tmp_path / "exports")
        draft = service.create_draft()

        saved, result = service.run_map_operation(
            draft.id, lambda document: "OpenDRIVE written.", client="tab-a"
        )

        assert result == "OpenDRIVE written."
        assert saved.revision == draft.revision
        assert service.require_draft(draft.id).revision == draft.revision
        with service.editing(draft.id):
            # Raises StaleDraftError if the no-op made tab B's form stale.
            service.check_revision(
                service.require_draft(draft.id), str(draft.revision), "tab-b"
            )

    def test_an_operation_that_changes_the_map_still_saves(
        self, tmp_path: Path
    ) -> None:
        service = EditorService(DraftStore(tmp_path / "drafts"), tmp_path / "exports")
        draft = service.create_draft()

        def _operation(document: ScenarioDocument) -> None:
            document.map.xodr_path = "elsewhere.xodr"

        saved, _ = service.run_map_operation(draft.id, _operation, client="tab-a")
        assert saved.revision == draft.revision + 1
        stored = service.require_draft(draft.id)
        assert stored.document.map.xodr_path == "elsewhere.xodr"


class TestAnExportDirectoryTheEditorCannotWriteTo:
    """Staging an export into an unusable directory is a page naming it (#2559).

    ``_stage_archive`` and ``_zip_directory`` raised a bare ``OSError``, which
    the export route did not catch, so the browser showed "HTTP 500" -- while
    the drafts directory has had a page naming it since #1747.
    """

    @staticmethod
    def _assert_page(response: Any, exports: Path, status: int) -> None:
        assert response.status_code == status
        assert "Cannot stage the export" in response.text
        text = html.unescape(response.text)
        assert str(exports) in text
        assert "SCENARIO_EDITOR_EXPORT_DIR" in text
        assert "Wheelhouse exported" not in text
        assert "wheelhouse.zip" not in text
        assert "Traceback" not in text

    @pytest.mark.parametrize(
        ("code", "status"), [(errno.ENOSPC, 507), (errno.EACCES, 500)]
    )
    def test_a_refused_archive_is_the_storage_error(
        self,
        client: TestClient,
        offline_export: None,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        draft_id: str,
        code: int,
        status: int,
    ) -> None:
        """507 when the disk is full, as for the drafts directory; 500 for a
        permission the editor lacks."""
        from autoware_carla_scenario.editor import service as service_module

        def _zip(source: Path, archive: Path) -> None:
            raise OSError(code, os.strerror(code), str(archive))

        monkeypatch.setattr(service_module, "_zip_directory", _zip)
        response = client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
        self._assert_page(response, tmp_path / "packages", status)
        assert os.strerror(code) in response.text
        # Nothing is staged, half-written or whole.
        assert not [p for p in (tmp_path / "packages").rglob("*") if p.is_file()]
        download = client.get(f"/draft/{draft_id}/wheelhouse.zip")
        assert download.status_code == 404

    def test_an_export_directory_under_a_file(
        self,
        offline_export: None,
        at_repo_root: Path,
        tmp_path: Path,
    ) -> None:
        """No monkeypatching the failure: the directory cannot be created."""
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        exports = blocker / "exports"
        client = TestClient(
            create_app(draft_dir=tmp_path / "drafts", export_dir=exports),
            base_url="http://127.0.0.1",
        )
        created = client.post("/new", data={"kind": "cut_in"}, follow_redirects=False)
        draft_id = created.headers["location"].rsplit("/", 1)[-1]
        response = client.post(f"/draft/{draft_id}/export", data={"dev_mode": "on"})
        self._assert_page(response, exports, 500)


class TestAMoveIsOneStep:
    """A move's ``delta`` counts by its sign only (#2559).

    ``move_action`` stored ``column + delta``, and the canvas draws a column
    per step, so one post of ``delta=200000`` made every later page of the
    draft tens of megabytes.
    """

    def test_a_huge_delta_moves_one_step(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        action_id = _document(store, draft_id).actions[0].id
        before = _document(store, draft_id).ui.column_of(action_id)
        size = len(client.get(f"/draft/{draft_id}").text)

        response = client.post(
            f"/draft/{draft_id}/action/{action_id}/move", data={"delta": "200000"}
        )
        assert response.status_code == 200
        assert _document(store, draft_id).ui.column_of(action_id) == before + 1
        # One more column at most, not two hundred thousand.
        assert len(client.get(f"/draft/{draft_id}").text) < 2 * size

        client.post(
            f"/draft/{draft_id}/action/{action_id}/move", data={"delta": "-200000"}
        )
        assert _document(store, draft_id).ui.column_of(action_id) == before

    def test_a_zero_delta_moves_nothing(self, tmp_path: Path) -> None:
        service = EditorService(DraftStore(tmp_path / "drafts"), tmp_path / "exports")
        document = service.create_draft().document
        action_id = document.actions[0].id
        before = document.ui.column_of(action_id)
        service.move_action(document, action_id, 0)
        assert document.ui.column_of(action_id) == before


class TestOnceAndOverridesAreReadAsCheckboxes:
    """``once`` and ``overrides`` are read by value, not by presence (#2559).

    ``"once" in form`` counted a posted ``once=0`` or ``once=off`` as ticked;
    the rest of the editor reads a checkbox through ``registry.is_checked``.
    """

    @pytest.mark.parametrize("value", ["0", "off", "false", ""])
    def test_a_falsy_value_is_not_ticked(
        self, client: TestClient, store: DraftStore, draft_id: str, value: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/action", data={"type_id": "turn", "actor": "ego"}
        )
        turn = next(a for a in _document(store, draft_id).actions if a.type == "turn")
        client.post(
            f"/draft/{draft_id}/action/{turn.id}",
            data={"direction": "left", "once": "on", "overrides": "on"},
        )
        stored = _action(store, draft_id, turn.id)
        assert stored.once is True and stored.overrides is True

        client.post(
            f"/draft/{draft_id}/action/{turn.id}",
            data={"direction": "left", "once": value, "overrides": value},
        )
        stored = _action(store, draft_id, turn.id)
        assert stored.once is False
        assert stored.overrides is False


#: Map paths no file can have (#2759): a NUL byte, a ``~user`` naming no
#: user, and one too long for the OS (a component and a whole path).
_UNUSABLE_MAP_PATHS = [
    pytest.param("data/x\x00.osm", id="nul"),
    pytest.param("~nouser2759/x.osm", id="unknown-user"),
    pytest.param("a" * 5000 + ".osm", id="long-component"),
    pytest.param("a/" * 3000 + "x.osm", id="long-path"),
]
_MAP_PATH_LABELS = {
    "lanelet2_path": "Lanelet2 path",
    "xodr_path": "OpenDRIVE path",
    "directory": "Map directory",
}
_MAP_PATH_FIELDS = list(_MAP_PATH_LABELS)


class TestAMapPathNoFileCanHave:
    """A map path no file can have is refused, and a stored one renders (#2759).

    ``update_scenario`` stored the map paths as posted, and every later render
    stats, expands or resolves them: a NUL byte, ``~nouser`` or a path too long
    for the OS made the draft's page, and every later scenario edit, a 500.
    """

    @pytest.mark.parametrize("field", _MAP_PATH_FIELDS)
    @pytest.mark.parametrize("value", _UNUSABLE_MAP_PATHS)
    def test_the_form_refuses_it(
        self,
        client: TestClient,
        store: DraftStore,
        draft_id: str,
        field: str,
        value: str,
    ) -> None:
        before = _draft(store, draft_id)
        response = client.post(
            f"/draft/{draft_id}/scenario",
            data={f"map_{field}": value, "title": "Renamed"},
        )
        assert response.status_code == 200
        assert f"{_MAP_PATH_LABELS[field]}: " in html.unescape(response.text)
        after = _draft(store, draft_id)
        assert getattr(after.document.map, field) == getattr(before.document.map, field)
        assert after.document.title == before.document.title
        assert after.revision == before.revision
        assert client.get(f"/draft/{draft_id}").status_code == 200

    def test_the_refusal_says_why(self, client: TestClient, draft_id: str) -> None:
        for value, reason in (
            ("data/x\x00.osm", "NUL byte"),
            ("~nouser2759/x.osm", "cannot be expanded"),
            ("a" * 5000 + ".osm", "too long"),
        ):
            response = client.post(
                f"/draft/{draft_id}/scenario", data={"map_lanelet2_path": value}
            )
            assert "Lanelet2 path: " in html.unescape(response.text)
            assert reason in html.unescape(response.text)

    def test_a_usable_path_is_still_stored(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        client.post(
            f"/draft/{draft_id}/scenario",
            data={"map_lanelet2_path": "elsewhere/missing.osm"},
        )
        assert _document(store, draft_id).map.lanelet2_path == "elsewhere/missing.osm"

    @pytest.mark.parametrize("field", _MAP_PATH_FIELDS)
    @pytest.mark.parametrize("value", _UNUSABLE_MAP_PATHS)
    def test_a_hand_written_draft_holding_it_renders(
        self,
        client: TestClient,
        store: DraftStore,
        draft_id: str,
        field: str,
        value: str,
    ) -> None:
        draft = _draft(store, draft_id)
        setattr(draft.document.map, field, value)
        store.save(draft)
        assert getattr(_document(store, draft_id).map, field) == value

        assert client.get(f"/draft/{draft_id}").status_code == 200
        assert client.get("/").status_code == 200
        assert (
            client.get(f"/draft/{draft_id}/map-view?load_map=true").status_code == 200
        )
        assert client.get(f"/draft/{draft_id}/map.osm").status_code < 500
        preview = client.post(
            f"/draft/{draft_id}/lanelet-preview",
            data={"slot": "ego.spawn", "load_map": "on"},
        )
        assert preview.status_code == 200
        # What a browser posts: every field of the Scenario form, the bad
        # path among them unchanged.  The title edit goes through.
        target = f"/draft/{draft_id}/scenario"
        form = _FormPost(target)
        form.feed(client.get(f"/draft/{draft_id}/inspector/scenario").text)
        assert form.found, f"no Scenario form posting to {target}"
        posted = dict(form.data)
        assert f"map_{field}" in posted
        posted[f"map_{field}"] = value
        posted["title"] = "Renamed"
        response = client.post(target, data=posted)
        assert response.status_code == 200
        stored = _document(store, draft_id)
        assert stored.title == "Renamed"
        assert getattr(stored.map, field) == value
        # The same value typed into another field is still refused.
        other = next(f for f in _MAP_PATH_FIELDS if f != field)
        before = getattr(stored.map, other)
        response = client.post(target, data={f"map_{other}": value})
        assert f"{_MAP_PATH_LABELS[other]}: " in html.unescape(response.text)
        assert getattr(_document(store, draft_id).map, other) == before
        # And clearing the field repairs the draft from the form.
        client.post(f"/draft/{draft_id}/scenario", data={f"map_{field}": ""})
        assert getattr(_document(store, draft_id).map, field) is None


def _name_not_utf8(directory: Path, name: bytes) -> Path:
    """*directory*/*name*, a name that is not UTF-8, as Python reads it: with
    its bytes that are no UTF-8 as lone surrogates (``os.fsdecode``)."""
    return Path(os.fsdecode(os.fsencode(directory) + b"/" + name))


class TestAFileNameNotUtf8IsShownReplaced:
    """A file name that is not UTF-8 is shown with U+FFFD, not a 500 (#2767).

    The viewer was fixed for it; the editor rendered such a name (the drafts
    directory, a map's file) into a page Starlette could not encode, and
    offered the map's ``.osm`` under a name it could not quote.  Only what is
    shown is replaced: the path stays as read, so the file is still found.
    """

    def test_a_drafts_directory_not_utf8(
        self, tmp_path: Path, at_repo_root: Path
    ) -> None:
        drafts = _name_not_utf8(tmp_path, b"brouillons_\xe9")
        try:
            drafts.mkdir()
        except (OSError, UnicodeEncodeError):
            pytest.skip("the file system refuses a file name that is not UTF-8")
        client = TestClient(
            create_app(draft_dir=drafts, export_dir=tmp_path / "packages"),
            base_url="http://127.0.0.1",
        )
        page = client.get("/")
        assert page.status_code == 200
        assert "brouillons_\ufffd" in html.unescape(page.text)
        made = client.post(
            "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
        )
        assert made.status_code == 303
        draft_id = made.headers["location"].rsplit("/", 1)[-1]
        assert client.get(f"/draft/{draft_id}").status_code == 200
        saved = client.post(f"/draft/{draft_id}/save", data={"title": "Saved"})
        assert saved.status_code == 200
        message = html.unescape(saved.text)
        assert "Draft saved to" in message
        assert "brouillons_\ufffd" in message
        # The draft is written where the directory is, as its name was read.
        assert _document(DraftStore(drafts), draft_id).title == "Saved"
        assert client.get("/").status_code == 200

    def test_a_map_file_not_utf8(
        self,
        client: TestClient,
        store: DraftStore,
        draft_id: str,
        tmp_path: Path,
        at_repo_root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from autoware_carla_scenario.editor import map_preview

        map_dir = tmp_path / "maps" / "mymap"
        map_dir.mkdir(parents=True)
        osm = _name_not_utf8(map_dir, b"carte_\xe9.osm")
        content = (at_repo_root / "data" / "nishishinjuku.osm").read_bytes()
        try:
            osm.write_bytes(content)
        except (OSError, UnicodeEncodeError):
            pytest.skip("the file system refuses a file name that is not UTF-8")
        monkeypatch.setenv(map_preview.MAP_ROOTS_ENV, str(tmp_path / "maps"))
        draft = _draft(store, draft_id)
        draft.document.map.directory = str(map_dir)
        draft.document.map.lanelet2_path = None
        draft.document.map.xodr_path = None
        draft.document.map.source = None
        store.save(draft)

        page = client.get(f"/draft/{draft_id}")
        assert page.status_code == 200
        assert "carte_\ufffd.osm" in html.unescape(page.text)
        assert client.get(f"/draft/{draft_id}/inspector/scenario").status_code == 200
        served = client.get(f"/draft/{draft_id}/map.osm")
        assert served.status_code == 200
        assert served.content == content
        assert "carte_%EF%BF%BD.osm" in served.headers["content-disposition"]


class TestAnEditThatChangesNothingKeepsTheRevision:
    """An edit that leaves the draft as it was saves nothing (#2759).

    ``_apply`` saved unconditionally, so moving a card already in the first
    column left, reordering actors into the order they are in or posting an
    inspector form unchanged bumped the revision, and another tab's next edit
    of the draft was refused with 409 (the #2348 guard ``save_draft`` and
    ``run_map_operation`` already had).
    """

    def test_no_op_edits_keep_the_revision(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        document = _document(store, draft_id)
        action_id = document.actions[0].id
        assert document.ui.column_of(action_id) == 0
        before = _draft(store, draft_id)
        content = EditorService.content(before)
        # What another tab shows: an inspector form at the revision as it is.
        entity = document.entities[0]
        tab_b = _inspector_post(client, draft_id, "entity", entity.id)
        revisions = tab_b["draft_revision"]
        assert set(revisions if isinstance(revisions, list) else [revisions]) == {
            str(before.revision)
        }

        for _ in range(3):
            response = client.post(
                f"/draft/{draft_id}/action/{action_id}/move", data={"delta": "-1"}
            )
            assert response.status_code == 200
            assert f'name="draft_revision" value="{before.revision}"' in response.text
        response = client.post(
            f"/draft/{draft_id}/actors",
            data={"order": [e.id for e in document.entities]},
        )
        assert response.status_code == 200
        unchanged = _inspector_post(client, draft_id, "entity", entity.id)
        assert (
            client.post(f"/draft/{draft_id}/entity/{entity.id}", data=unchanged)
        ).status_code == 200

        after = _draft(store, draft_id)
        assert after.revision == before.revision
        assert EditorService.content(after) == content

        tab_b["title"] = "Renamed in tab B"
        response = client.post(
            f"/draft/{draft_id}/entity/{entity.id}",
            data=tab_b,
            headers={"X-Editor-Client": "tab-b"},
        )
        assert response.status_code == 200
        assert _entity(store, draft_id, entity.id).title == "Renamed in tab B"
        assert _draft(store, draft_id).revision == before.revision + 1

    @staticmethod
    def _post_unchanged(
        client: TestClient, store: DraftStore, draft_id: str, kind: str, node_id: str
    ) -> None:
        """Post *node_id*'s inspector form as rendered; assert nothing is saved."""
        before = _draft(store, draft_id)
        content = EditorService.content(before)
        response = client.post(
            f"/draft/{draft_id}/{kind}/{node_id}",
            data=_inspector_post(client, draft_id, kind, node_id),
            headers={"X-Editor-Client": "tab-a"},
        )
        assert response.status_code == 200, (kind, node_id)
        after = _draft(store, draft_id)
        assert EditorService.content(after) == content, (kind, node_id)
        assert after.revision == before.revision, (kind, node_id)

    @pytest.mark.parametrize("kind", ["cut_in", "blank"])
    def test_a_starters_forms_posted_unchanged_keep_the_revision(
        self, client: TestClient, store: DraftStore, kind: str
    ) -> None:
        """The starter's ``has_adjacent`` holds no ``include_forks``; its form
        posts the default, which is the value it already had (#2816)."""
        response = client.post("/new", data={"kind": kind}, follow_redirects=False)
        draft_id = response.headers["location"].rsplit("/", 1)[-1]
        document = _document(store, draft_id)
        for action in document.actions:
            self._post_unchanged(client, store, draft_id, "action", action.id)
        roots = [
            *document.assertions.pass_conditions,
            *document.assertions.fail_conditions,
        ]
        for root in roots:
            for node in root.walk():
                self._post_unchanged(client, store, draft_id, "condition", node.id)
        for slot in document.lanelet_slots():
            for search_root in slot.choice.constraints:
                for constraint in search_root.walk():
                    self._post_unchanged(
                        client, store, draft_id, "constraint", constraint.id
                    )

    def test_every_new_node_posted_unchanged_keeps_the_revision(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A new node's optional ``[]``/``""`` params, rendered blank, are what
        the form posts back, not ``None`` (#2816)."""
        for spec in action_specs():
            known = {a.id for a in _document(store, draft_id).actions}
            client.post(
                f"/draft/{draft_id}/action",
                data={"type_id": spec.type_id, "actor": "npc1"},
            )
            added = [
                a.id for a in _document(store, draft_id).actions if a.id not in known
            ]
            assert len(added) == 1, spec.type_id
            self._post_unchanged(client, store, draft_id, "action", added[0])
        for condition_spec in condition_specs():
            known = {
                c.id for c in _document(store, draft_id).assertions.pass_conditions
            }
            client.post(
                f"/draft/{draft_id}/condition",
                data={"type_id": condition_spec.type_id, "slot": "pass"},
            )
            added = [
                c.id
                for c in _document(store, draft_id).assertions.pass_conditions
                if c.id not in known
            ]
            assert len(added) == 1, condition_spec.type_id
            self._post_unchanged(client, store, draft_id, "condition", added[0])
        for constraint_spec in constraint_specs():
            slot = _document(store, draft_id).lanelet_slot("npc1.spawn")
            known = {c.id for c in _present(slot, "slot").choice.constraints}
            client.post(
                f"/draft/{draft_id}/constraint",
                data={"slot": "npc1.spawn", "type_id": constraint_spec.type_id},
            )
            slot = _document(store, draft_id).lanelet_slot("npc1.spawn")
            added = [
                c.id
                for c in _present(slot, "slot").choice.constraints
                if c.id not in known
            ]
            assert len(added) == 1, constraint_spec.type_id
            self._post_unchanged(client, store, draft_id, "constraint", added[0])

    def test_a_draft_holding_none_for_a_blank_default_compares_stably(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A draft saved before #2816 holds ``None`` where a new node holds the
        field's ``[]`` default: posting its form unchanged still saves nothing."""
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "traffic_signal", "actor": "npc1"},
        )
        draft = _draft(store, draft_id)
        action = draft.document.actions[-1]
        assert action.params["lanelet2_traffic_light_ids"] == []
        action.params["lanelet2_traffic_light_ids"] = None
        store.save(draft)
        self._post_unchanged(client, store, draft_id, "action", action.id)
        assert (
            _action(store, draft_id, action.id).params["lanelet2_traffic_light_ids"]
            is None
        )

    def test_clearing_a_list_is_saved(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """A list blanked in the form stores its ``[]`` default: a real change."""
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "traffic_signal", "actor": "npc1"},
        )
        draft = _draft(store, draft_id)
        action = draft.document.actions[-1]
        action.params["lanelet2_traffic_light_ids"] = [1, 2]
        before = store.save(draft).revision
        form = _inspector_post(client, draft_id, "action", action.id)
        assert form["lanelet2_traffic_light_ids"].replace(" ", "") == "1,2"
        form["lanelet2_traffic_light_ids"] = ""
        response = client.post(f"/draft/{draft_id}/action/{action.id}", data=form)
        assert response.status_code == 200
        stored = _action(store, draft_id, action.id)
        assert stored.params["lanelet2_traffic_light_ids"] == []
        assert _draft(store, draft_id).revision == before + 1

    def test_typing_the_default_over_a_stored_null_keeps_the_null(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        """Any optional field, not only a blank-default one: a stored ``null``
        and the default typed over it mean one value, so nothing is saved."""
        client.post(
            f"/draft/{draft_id}/action",
            data={"type_id": "traffic_signal", "actor": "npc1"},
        )
        draft = _draft(store, draft_id)
        action = draft.document.actions[-1]
        action.params["route_junction"] = None
        store.save(draft)
        form = _inspector_post(client, draft_id, "action", action.id)
        form["route_junction"] = "0"
        before = _draft(store, draft_id).revision
        response = client.post(f"/draft/{draft_id}/action/{action.id}", data=form)
        assert response.status_code == 200
        assert _action(store, draft_id, action.id).params["route_junction"] is None
        assert _draft(store, draft_id).revision == before

    @staticmethod
    def _scenario_form(client: TestClient, draft_id: str, field: str) -> dict[str, Any]:
        """What the one Scenario inspector form holding *field* posts as
        rendered; the panel has several forms posting to the same URL."""
        target = f"/draft/{draft_id}/scenario"
        page = client.get(f"/draft/{draft_id}/inspector/scenario").text
        chunks = [
            "<form" + chunk.split("</form>")[0] + "</form>"
            for chunk in page.split("<form")[1:]
            if f'name="{field}"' in chunk.split("</form>")[0]
        ]
        assert len(chunks) == 1, f"{len(chunks)} Scenario forms hold {field}"
        form = _FormPost(target)
        form.feed(chunks[0])
        assert form.found, f"the form holding {field} posts elsewhere"
        return form.data

    @pytest.mark.parametrize(
        "sweep",
        [
            pytest.param(
                {
                    "constraints": {
                        "speed_kmh": [{"type": "values", "values": [20, 30, 40]}]
                    }
                },
                id="values",
            ),
            pytest.param(
                {
                    "constraints": {
                        "speed_kmh": [{"type": "uniform", "low": 20, "high": 40}]
                    },
                    "samples": 5,
                },
                id="uniform",
            ),
            pytest.param(
                {
                    "constraints": {
                        "speed_kmh": [
                            {
                                "type": "normal",
                                "mean": 30,
                                "std": 5,
                                "low": 10,
                                "high": 50,
                            }
                        ]
                    },
                    "samples": 7,
                    "seed": 3,
                },
                id="normal",
            ),
        ],
    )
    def test_the_sweep_form_posted_unchanged_keeps_whole_numbers(
        self,
        client: TestClient,
        store: DraftStore,
        draft_id: str,
        sweep: dict[str, Any],
    ) -> None:
        """The tables post every number back as a float; a sweep whose file
        says ``20`` was rewritten as ``20.0`` and saved (#3126)."""
        draft = _draft(store, draft_id)
        draft.document.parameters = [
            DocumentParameter(name="speed_kmh", default=30, min=0, max=120)
        ]
        draft.document.sweep = DocumentSweep.model_validate(sweep)
        store.save(draft)
        before = _draft(store, draft_id)
        content = EditorService.content(before)
        form = self._scenario_form(client, draft_id, "sweep_form")
        response = client.post(f"/draft/{draft_id}/scenario", data=form)
        assert response.status_code == 200
        after = _draft(store, draft_id)
        assert after.revision == before.revision
        assert EditorService.content(after) == content
        assert after.document.to_yaml_dict()["sweep"] == sweep

        # A value changed in the same form is still saved.
        if sweep["constraints"]["speed_kmh"][0]["type"] == "values":
            form["sweep_grid.0.values"] = "20, 30, 50"
        else:
            form["sweep_grid.0.high"] = "45"
        response = client.post(f"/draft/{draft_id}/scenario", data=form)
        assert response.status_code == 200
        changed = _draft(store, draft_id)
        assert changed.revision == before.revision + 1
        (item,) = changed.document.to_yaml_dict()["sweep"]["constraints"]["speed_kmh"]
        if item["type"] == "values":
            assert item["values"] == [20, 30, 50]
        else:
            assert item["high"] == 45

    @pytest.mark.parametrize(
        "description",
        [
            pytest.param("A block scalar.\n", id="trailing-newline"),
            pytest.param("Two\nlines", id="crlf"),
            pytest.param("  padded  ", id="padded"),
        ],
    )
    def test_the_scenario_form_posted_unchanged_keeps_the_description(
        self, client: TestClient, store: DraftStore, draft_id: str, description: str
    ) -> None:
        """The field posts the description stripped, and a browser posts a
        textarea's line breaks as CRLF: neither is an edit (#3126)."""
        draft = _draft(store, draft_id)
        draft.document.description = description
        store.save(draft)
        before = _draft(store, draft_id)
        content = EditorService.content(before)
        form = self._scenario_form(client, draft_id, "description")
        # What a browser sends: CRLF line breaks, no surrounding whitespace
        # once the author's own is trimmed by the field.
        form["description"] = form["description"].replace("\n", "\r\n")
        response = client.post(f"/draft/{draft_id}/scenario", data=form)
        assert response.status_code == 200
        after = _draft(store, draft_id)
        assert after.revision == before.revision
        assert EditorService.content(after) == content

        form["description"] = "Rewritten\r\nby hand"
        response = client.post(f"/draft/{draft_id}/scenario", data=form)
        assert response.status_code == 200
        assert _document(store, draft_id).description == "Rewritten\nby hand"
        assert _draft(store, draft_id).revision == before.revision + 1

    def test_an_edit_that_changes_something_still_saves(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        action_id = _document(store, draft_id).actions[0].id
        before = _draft(store, draft_id).revision
        response = client.post(
            f"/draft/{draft_id}/action/{action_id}/move", data={"delta": "1"}
        )
        assert response.status_code == 200
        assert _draft(store, draft_id).revision == before + 1
        assert f'name="draft_revision" value="{before + 1}"' in response.text


class TestASweepOutlivesItsParameters:
    """Removing a parameter keeps the sweep rows naming it, as an expression
    outlives its parameter: the validator reports them, so the sweep form
    stays to show and remove them -- with no parameter left too (#3476)."""

    @staticmethod
    def _parameters(*rows: tuple[str, float]) -> dict[str, str]:
        form = {"parameters_form": "1", "parameters.__rows": str(len(rows))}
        for index, (name, default) in enumerate(rows):
            form[f"parameters.{index}.name"] = name
            form[f"parameters.{index}.default"] = str(default)
        return form

    @staticmethod
    def _sweep_errors(store: DraftStore, draft_id: str) -> list[str]:
        report = validate_document(_document(store, draft_id))
        return [i.path for i in report.errors if i.path.startswith("sweep")]

    def _round_trip(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> dict[str, Any]:
        """Post the rendered sweep form unchanged: nothing is saved."""
        before = _draft(store, draft_id)
        content = EditorService.content(before)
        form = TestAnEditThatChangesNothingKeepsTheRevision._scenario_form(
            client, draft_id, "sweep_form"
        )
        response = client.post(f"/draft/{draft_id}/scenario", data=form)
        assert response.status_code == 200
        after = _draft(store, draft_id)
        assert after.revision == before.revision
        assert EditorService.content(after) == content
        return form

    def test_the_last_parameter_removed_leaves_the_sweep_clearable(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        url = f"/draft/{draft_id}/scenario"
        client.post(url, data=self._parameters(("v", 5)))
        client.post(
            url,
            data={
                "sweep_form": "1",
                "sweep_grid.__rows": "1",
                "sweep_grid.0.parameter": "v",
                "sweep_grid.0.kind": "values",
                "sweep_grid.0.values": "1, 2",
            },
        )
        client.post(url, data=self._parameters())
        document = _document(store, draft_id)
        assert document.parameters == []
        assert document.sweep is not None
        assert document.sweep.constraints == {
            "v": [{"type": "values", "values": [1.0, 2.0]}]
        }
        assert self._sweep_errors(store, draft_id) == ["sweep.constraints.v"]

        page = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'name="sweep_form"' in page
        assert "v — not an option" in page
        assert "Declare a parameter first" not in page

        form = self._round_trip(client, store, draft_id)
        form["sweep_grid.__op"] = "delete:0"
        response = client.post(url, data=form)
        assert response.status_code == 200
        assert _document(store, draft_id).sweep is None
        assert self._sweep_errors(store, draft_id) == []
        page = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'name="sweep_form"' not in page
        assert "Declare a parameter first" in page

    def test_one_parameter_removed_keeps_its_rows_to_remove(
        self, client: TestClient, store: DraftStore, draft_id: str
    ) -> None:
        url = f"/draft/{draft_id}/scenario"
        client.post(url, data=self._parameters(("a", 1), ("b", 2)))
        client.post(
            url,
            data={
                "sweep_form": "1",
                "sweep_grid.__rows": "2",
                "sweep_grid.0.parameter": "a",
                "sweep_grid.0.kind": "values",
                "sweep_grid.0.values": "1, 2",
                "sweep_grid.1.parameter": "b",
                "sweep_grid.1.kind": "values",
                "sweep_grid.1.values": "3, 4",
            },
        )
        client.post(url, data=self._parameters(("b", 2)))
        assert self._sweep_errors(store, draft_id) == ["sweep.constraints.a"]
        page = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert "a — not an option" in page

        form = self._round_trip(client, store, draft_id)
        form["sweep_grid.__op"] = "delete:0"
        client.post(url, data=form)
        sweep = _document(store, draft_id).sweep
        assert sweep is not None
        assert sweep.constraints == {"b": [{"type": "values", "values": [3.0, 4.0]}]}
        assert self._sweep_errors(store, draft_id) == []
