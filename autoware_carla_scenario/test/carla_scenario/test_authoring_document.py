"""Scenario IR: parsing, layout separation, validation and compilation.

The load-bearing property under test is that ``ui`` is presentation only --
deleting or reshuffling it must never change what a scenario does.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from autoware_carla_scenario.authoring.compiler import (
    EGO_ROLE,
    CompilationError,
    coerce_params,
    compile_document,
)
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    ConditionNode,
    ConstraintNode,
    Entity,
    EntitySelector,
    ScenarioDocument,
    SignalControllerRef,
    SignalGroupRef,
    SignalPhaseRef,
    SignalStateRef,
    SpawnSpec,
)
from autoware_carla_scenario.authoring.persistence import (
    DraftStore,
    dump_document_yaml,
    load_document,
    save_document,
)
from autoware_carla_scenario.authoring.registry import (
    FieldSpec,
    SelectOption,
    action_specs,
    get_action_spec,
)
from autoware_carla_scenario.authoring.starter import blank_document, new_document
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.constants import EGO_ROLE_NAME

from ._searched_starter import searched_cut_in


def _cut_in_only() -> ScenarioDocument:
    """The starter with the cut-in as its only action: NPC1's lane then holds
    one card, which the layout tests move about."""
    document = new_document()
    document.actions = document.actions[:1]
    document.sync_layout()
    return document


class TestStarterDocuments:
    def test_cut_in_example_is_valid(self) -> None:
        report = validate_document(new_document())
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    def test_blank_document_is_valid(self) -> None:
        report = validate_document(blank_document())
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    def test_cut_in_example_is_the_same_run_every_time(self) -> None:
        """The starter is the tutorial, and its cut-in has to happen: both
        vehicles spawn at fixed places, NPC1 in the lane to the ego's right
        (184 beside 183), and the cut-in waits for NPC1 to be ahead."""
        document = new_document()
        npc, ego = document.entity("npc1"), document.ego
        assert npc is not None and ego is not None
        assert (ego.spawn.mode, ego.spawn.lanelet_id, ego.spawn.s.value) == (
            "fixed",
            183,
            20.0,
        )
        assert (npc.spawn.mode, npc.spawn.lanelet_id, npc.spawn.s.value) == (
            "fixed",
            184,
            0.0,
        )
        cut_in = document.actions[0]
        assert (cut_in.type, cut_in.actor) == ("lane_change", "npc1")
        assert cut_in.params["direction"] == "left"
        assert cut_in.trigger is not None
        assert cut_in.trigger.type == "entity_distance"
        assert cut_in.trigger.params["distance"] == -8.0
        assert cut_in.trigger.params["signed"] is True
        holds = {a.actor: a.params["target_speed_kmh"] for a in document.actions[1:]}
        assert holds == {"npc1": 30.0, "ego": 10.0}
        assert validate_document(document).ok

    @pytest.mark.parametrize("make", [new_document, blank_document])
    def test_map_paths_ignore_the_map_config_variables(
        self, make: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The group's relative fallbacks, never this machine's paths (#2340).

        A document travels in scenario packages; a run reads the variables
        through conf/map/nishishinjuku.yaml, composed after the scenario.
        """
        monkeypatch.setenv("NISHISHINJUKU_LANELET2_PATH", "/maps/n.osm")
        monkeypatch.setenv("NISHISHINJUKU_XODR_PATH", "/maps/n.xodr")
        document = make()
        assert document.map.lanelet2_path == "data/nishishinjuku.osm"
        assert document.map.xodr_path == "data/nishishinjuku_carla.xodr"


class TestDocumentTimeout:
    """The document's ``timeout_seconds`` is what ends a run (#3834)."""

    @staticmethod
    def _timeout_card(seconds: float) -> ConditionNode:
        return ConditionNode(type="timeout", params={"timeout_seconds": seconds})

    @staticmethod
    def _timeout_warnings(document: ScenarioDocument) -> list[str]:
        return [
            i.path
            for i in validate_document(document).warnings
            if "Timeout card" in i.message
        ]

    def test_the_starter_has_no_timeout_card(self) -> None:
        """A fixed card would end the run before a raised timeout could."""
        document = new_document()
        assert [c.type for c in document.assertions.fail_conditions] == ["collision"]
        compiled = compile_document(document)
        assert [c.spec.type_id for c in compiled.fail_conditions] == ["collision"]

    def test_no_fail_condition_is_no_warning(self) -> None:
        """The document's own timeout still ends such a run."""
        document = blank_document()
        document.assertions.fail_conditions = []
        report = validate_document(document)
        assert report.ok
        assert not [i for i in report.warnings if i.path == "assertions.fail"]

    def test_a_shorter_timeout_card_is_a_warning(self) -> None:
        document = new_document()
        document.timeout_seconds = 60.0
        card = self._timeout_card(30.0)
        document.assertions.fail_conditions.append(card)
        report = validate_document(document)
        assert report.ok
        (warning,) = [i for i in report.warnings if "Timeout card" in i.message]
        assert warning.path == "assertions.fail[1].timeout_seconds"
        assert warning.object_id == card.id
        assert "30 s" in warning.message and "60 s" in warning.message

    @pytest.mark.parametrize("seconds", [30.0, 45.0])
    def test_a_timeout_card_no_shorter_is_no_warning(self, seconds: float) -> None:
        document = new_document()
        document.assertions.fail_conditions.append(self._timeout_card(seconds))
        document.timeout_seconds = 30.0
        assert not self._timeout_warnings(document)

    @pytest.mark.parametrize("seconds", [10**400, -(10**400)], ids=["huge", "-huge"])
    def test_a_timeout_card_too_large_for_a_float_is_an_error(
        self, seconds: int
    ) -> None:
        """Not an OverflowError out of the validator (#4067): the field
        check reports it as no number, and the card is no shorter."""
        document = new_document()
        document.assertions.fail_conditions.append(
            ConditionNode(type="timeout", params={"timeout_seconds": seconds})
        )
        report = validate_document(document)
        assert [i.path for i in report.errors] == ["assertions.fail[1].timeout_seconds"]
        assert not self._timeout_warnings(document)

    def test_a_nested_timeout_card_is_no_warning(self) -> None:
        """Under a composite it need not end the run by itself."""
        document = new_document()
        document.timeout_seconds = 60.0
        document.assertions.fail_conditions.append(
            ConditionNode(
                type="and",
                children=[self._timeout_card(10.0), ConditionNode(type="collision")],
            )
        )
        assert not self._timeout_warnings(document)


class TestNodeIds:
    """Action and condition node ids are Hydra keys and lookups (#1889)."""

    @staticmethod
    def _id_errors(document: ScenarioDocument) -> list[tuple[str, str]]:
        return [
            (i.path, i.message)
            for i in validate_document(document).errors
            if " id " in i.message
        ]

    @pytest.mark.parametrize("make", [new_document, blank_document])
    def test_starter_documents_have_no_id_errors(self, make: Any) -> None:
        assert self._id_errors(make()) == []

    def test_editor_generated_ids_are_accepted(self) -> None:
        document = new_document()
        document.actions.append(ActionNode(type="set_speed", actor="npc1"))
        document.assertions.fail_conditions.append(
            ConditionNode(type="any", children=[ConditionNode(type="timeout")])
        )
        assert self._id_errors(document) == []

    def test_a_dotted_condition_id_is_an_error(self) -> None:
        document = new_document()
        nested = document.assertions.pass_conditions[0].children[0]
        nested.id = "npc.in_lane"
        errors = self._id_errors(document)
        assert errors == [
            (
                "assertions.pass[0].children[0]",
                "Condition id 'npc.in_lane' must be lower_snake_case starting "
                "with a letter: it names the node's Hydra overrides "
                "(scenario.param_overrides.<id>.<field>).",
            )
        ]
        issue = next(
            i for i in validate_document(document).errors if " id " in i.message
        )
        assert issue.object_id == "npc.in_lane"

    def test_a_dotted_action_id_is_an_error(self) -> None:
        document = new_document()
        document.actions[0].id = "cut.in"
        assert [p for p, m in self._id_errors(document) if "lower_snake" in m] == [
            "actions[0]"
        ]

    def test_duplicate_condition_ids_are_an_error(self) -> None:
        document = new_document()
        trigger = document.actions[0].trigger
        assert trigger is not None
        document.assertions.fail_conditions[0].id = trigger.id
        assert self._id_errors(document) == [
            (
                "assertions.fail[0]",
                f"Duplicate condition id {trigger.id!r}: the condition at "
                "actions[0].trigger has it too.",
            )
        ]

    def test_a_condition_id_equal_to_an_action_id_is_an_error(self) -> None:
        document = new_document()
        document.assertions.pass_conditions[0].id = document.actions[0].id
        assert self._id_errors(document) == [
            (
                "assertions.pass[0]",
                f"Duplicate condition id {document.actions[0].id!r}: the action "
                "at actions[0] has it too.",
            )
        ]

    def test_duplicate_action_ids_are_reported_once(self) -> None:
        document = new_document()
        document.actions.append(
            ActionNode(id=document.actions[0].id, type="set_speed", actor="npc1")
        )
        assert self._id_errors(document) == [
            (
                f"actions[{len(document.actions) - 1}]",
                f"Duplicate action id {document.actions[0].id!r}: the action at "
                "actions[0] has it too.",
            )
        ]

    def test_a_trigger_sharing_its_actions_id_is_an_error(self) -> None:
        document = new_document()
        document.actions[0].id = "a_one"
        assert document.actions[0].trigger is not None
        document.actions[0].trigger.id = "a_one"
        assert [p for p, _ in self._id_errors(document)] == ["actions[0].trigger"]

    def test_a_hand_edited_document_loads_and_reports_the_ids(
        self, tmp_path: Path
    ) -> None:
        """Loading does not validate: the draft opens and shows the errors."""
        document = new_document()
        document.assertions.pass_conditions[0].id = "Pass-1"
        path = save_document(document, tmp_path / "document.yaml")
        loaded = load_document(path)
        assert [p for p, _ in self._id_errors(loaded)] == ["assertions.pass[0]"]


class TestRoundTrip:
    def test_yaml_round_trip_is_lossless(self, tmp_path) -> None:
        document = new_document()
        path = save_document(document, tmp_path / "document.yaml")
        assert load_document(path).to_yaml_dict() == document.to_yaml_dict()

    def test_save_document_replaces_the_file_in_one_rename(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Written as a draft is (#2235): a failed write leaves the old
        document whole, and no scratch file behind."""
        path = save_document(new_document(), tmp_path / "document.yaml")
        before = path.read_text(encoding="utf-8")

        def fail(*_args: object, **_kwargs: object) -> None:
            raise OSError("disk full")

        from autoware_carla_scenario import atomic_file

        monkeypatch.setattr(atomic_file.os, "replace", fail)
        changed = new_document()
        changed.timeout_seconds = 99.0
        with pytest.raises(OSError, match="disk full"):
            save_document(changed, path)
        assert path.read_text(encoding="utf-8") == before
        assert sorted(p.name for p in tmp_path.iterdir()) == ["document.yaml"]

    def test_a_blank_drafts_variable_is_unset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Blank means unset (#2235): ./scenario_drafts, not a directory named
        by the blank."""
        from autoware_carla_scenario.authoring.persistence import (
            DRAFT_DIR_ENV,
            default_draft_dir,
        )

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv(DRAFT_DIR_ENV, "  ")
        assert default_draft_dir() == (tmp_path / "scenario_drafts").resolve()
        monkeypatch.setenv(DRAFT_DIR_ENV, f" {tmp_path / 'mine'} ")
        assert default_draft_dir() == (tmp_path / "mine").resolve()

    def test_assertions_serialise_under_pass_and_fail_keys(self) -> None:
        raw = yaml.safe_load(dump_document_yaml(new_document()))
        assert set(raw["assertions"]) == {"pass", "fail"}

    @staticmethod
    def _non_finite_document() -> ScenarioDocument:
        """The cut-in example with a non-finite number in every kind of params."""
        document = searched_cut_in()
        action = document.actions[0]
        action.params["start_after_m"] = float("nan")
        action.params["lane_change_length_m"] = float("inf")
        npc = next(e for e in document.entities if e.spawn.mode == "constraint_search")
        assert npc.spawn.s.binding is not None
        npc.spawn.s.binding.params["offset"] = float("-inf")
        length = next(
            c for c in npc.spawn.constraints[0].walk() if c.type == "lanelet_length"
        )
        length.params["value"] = float("nan")
        return document

    @staticmethod
    def _non_finite_params(document: ScenarioDocument) -> list[Any]:
        npc = next(e for e in document.entities if e.spawn.mode == "constraint_search")
        assert npc.spawn.s.binding is not None
        length = next(
            c for c in npc.spawn.constraints[0].walk() if c.type == "lanelet_length"
        )
        return [
            document.actions[0].params["start_after_m"],
            document.actions[0].params["lane_change_length_m"],
            npc.spawn.s.binding.params["offset"],
            length.params["value"],
        ]

    def _assert_still_non_finite(self, document: ScenarioDocument) -> None:
        start, length, offset, value = self._non_finite_params(document)
        assert isinstance(start, float) and math.isnan(start)
        assert length == float("inf")
        assert offset == float("-inf")
        assert isinstance(value, float) and math.isnan(value)
        # Still the invalid document it was, not one the compiler fills with
        # the spec defaults (#2733).
        paths = {i.path for i in validate_document(document).errors}
        assert {
            "actions[0].start_after_m",
            "actions[0].lane_change_length_m",
        } <= paths
        assert any(p.endswith("binding.offset") for p in paths)

    def test_a_non_finite_param_survives_a_save(self, tmp_path) -> None:
        text = dump_document_yaml(self._non_finite_document())
        assert ".nan" in text and ".inf" in text and "-.inf" in text
        path = save_document(self._non_finite_document(), tmp_path / "doc.yaml")
        self._assert_still_non_finite(load_document(path))

    def test_a_non_finite_param_survives_a_draft_round_trip(self, tmp_path) -> None:
        store = DraftStore(tmp_path)
        draft = store.create(self._non_finite_document())
        loaded = DraftStore(tmp_path).get(draft.id)
        assert loaded is not None
        self._assert_still_non_finite(loaded.document)

    def test_draft_wrapper_is_accepted_by_load_document(self, tmp_path) -> None:
        store = DraftStore(tmp_path)
        draft = store.create(new_document())
        assert load_document(store.path_for(draft.id)).id == "my_cut_in"

    def test_draft_ids_cannot_escape_the_store(self, tmp_path) -> None:
        store = DraftStore(tmp_path)
        with pytest.raises(ValueError):
            store.path_for("../../etc/passwd")

    @pytest.mark.parametrize("draft_id", ["abc\n", "abc\r", "\nabc", "abc\n\n"])
    def test_draft_ids_with_a_newline_are_refused(self, tmp_path, draft_id) -> None:
        store = DraftStore(tmp_path)
        with pytest.raises(ValueError, match="Invalid draft id"):
            store.path_for(draft_id)

    @pytest.mark.parametrize(
        "text", ["just some text\n", "- a\n- b\n", "42\n", "true\n"]
    )
    def test_non_mapping_yaml_is_not_a_draft(self, tmp_path, text) -> None:
        (tmp_path / "notes.yaml").write_text(text, encoding="utf-8")
        store = DraftStore(tmp_path)
        with pytest.raises(ValueError, match="not a draft"):
            store.get("notes")

    @pytest.mark.parametrize(
        "text", ["{}\n", "name: x\nversion: 3\n", "document: [a, b]\n"]
    )
    def test_a_mapping_without_a_document_is_not_a_draft(self, tmp_path, text) -> None:
        # Other YAML is mostly a mapping too (#820).
        (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
        store = DraftStore(tmp_path)
        with pytest.raises(ValueError, match="not a draft"):
            store.get("config")
        assert store.list() == []

    def test_malformed_yaml_is_not_a_draft(self, tmp_path) -> None:
        (tmp_path / "broken.yaml").write_text("a: [\n", encoding="utf-8")
        store = DraftStore(tmp_path)
        with pytest.raises(ValueError, match="not a draft"):
            store.get("broken")
        assert store.list() == []

    def test_list_skips_non_mapping_yaml(self, tmp_path) -> None:
        store = DraftStore(tmp_path)
        draft = store.create(new_document())
        (tmp_path / "notes.yaml").write_text("just some text\n", encoding="utf-8")
        (tmp_path / "items.yaml").write_text("- a\n- b\n", encoding="utf-8")
        assert [d.id for d in store.list()] == [draft.id]


_AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


def _refuse_reading(monkeypatch: pytest.MonkeyPatch, refused: Path) -> None:
    """Make reading *refused* fail as a missing read permission would.

    A monkeypatch rather than ``chmod``, so it also holds as root, whom no
    permission bit stops.
    """
    read_text = Path.read_text

    def _read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == refused:
            raise PermissionError(13, "Permission denied", str(self))
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _read_text)


class TestUnusableDraftFiles:
    """A drafts directory the server cannot fully read or write (#1747)."""

    def test_get_reports_an_unreadable_file_as_a_value_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = DraftStore(tmp_path)
        draft = store.create(new_document())
        _refuse_reading(monkeypatch, store.path_for(draft.id))
        with pytest.raises(ValueError, match="cannot be read"):
            store.get(draft.id)

    def test_get_reports_a_file_that_is_not_utf8_as_a_value_error(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "binary.yaml").write_bytes(b"\xff\xfe\x00garbage")
        with pytest.raises(ValueError, match="cannot be read"):
            DraftStore(tmp_path).get("binary")

    def test_list_skips_an_unreadable_file_and_lists_the_rest(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        store = DraftStore(tmp_path)
        kept = store.create(new_document())
        locked = store.create(new_document())
        (tmp_path / "binary.yaml").write_bytes(b"\xff\xfe\x00garbage")
        _refuse_reading(monkeypatch, store.path_for(locked.id))
        with caplog.at_level(logging.WARNING):
            assert [d.id for d in store.list()] == [kept.id]
        assert locked.id in caplog.text
        assert "binary.yaml" in caplog.text

    @pytest.mark.skipif(_AS_ROOT, reason="root reads files whatever their mode")
    def test_list_skips_a_file_without_read_permission(self, tmp_path: Path) -> None:
        store = DraftStore(tmp_path)
        kept = store.create(new_document())
        locked = store.create(new_document())
        path = store.path_for(locked.id)
        path.chmod(0)
        try:
            assert [d.id for d in store.list()] == [kept.id]
            with pytest.raises(ValueError, match="cannot be read"):
                store.get(locked.id)
        finally:
            path.chmod(0o644)

    def test_a_failed_write_leaves_the_draft_and_no_partial_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import autoware_carla_scenario.authoring.persistence as persistence

        store = DraftStore(tmp_path)
        draft = store.create(new_document())
        before = store.path_for(draft.id).read_text(encoding="utf-8")

        def _replace(*_: Any) -> None:
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(persistence.os, "replace", _replace)
        draft.document.title = "Changed"
        with pytest.raises(OSError, match="No space left"):
            store.save(draft)
        assert store.path_for(draft.id).read_text(encoding="utf-8") == before
        assert sorted(p.name for p in tmp_path.iterdir()) == [f"{draft.id}.yaml"]

    @pytest.mark.skipif(_AS_ROOT, reason="root writes whatever the mode")
    def test_writing_into_a_read_only_directory_raises_os_error(
        self, tmp_path: Path
    ) -> None:
        tmp_path.chmod(0o555)
        try:
            with pytest.raises(PermissionError):
                DraftStore(tmp_path).create(new_document())
            assert list(tmp_path.iterdir()) == []
        finally:
            tmp_path.chmod(0o755)


class TestLayoutIsPresentationOnly:
    def test_dropping_the_ui_block_does_not_change_compilation(self) -> None:
        document = new_document()
        with_layout = compile_document(document)

        stripped = ScenarioDocument.model_validate(document.to_yaml_dict())
        stripped.ui.actor_order = []
        stripped.ui.nodes = {}
        without_layout = compile_document(stripped)

        assert [a.node.id for a in with_layout.actions] == [
            a.node.id for a in without_layout.actions
        ]
        assert with_layout.roles == without_layout.roles

    def test_column_hints_only_reorder_the_lane(self) -> None:
        document = _cut_in_only()
        action = document.actions[0]
        document.ui.set_column(action.id, 7)
        assert document.actions_for("npc1")[0].id == action.id
        assert compile_document(document).actions[0].node.id == action.id

    def test_action_slots_leave_a_gap_where_a_step_is_empty(self) -> None:
        """A reaction has to be placeable after a cause on another track.

        The ego's own track is empty in between, so the gap has to survive into
        the rendered lane rather than being packed away.
        """
        document = _cut_in_only()
        action = document.actions[0]
        document.ui.set_column(action.id, 2)
        slots = document.action_slots("npc1")
        assert slots == [[], [], [action]]

    def test_the_cut_in_npc_does_not_start_in_the_lane_it_must_reach(self) -> None:
        """Without a sweep the fallback spawn is what runs.

        Starting NPC1 on the lanelet the PASS assertion names would satisfy the
        verdict before the lane change ran -- a reported successful cut-in that
        never happened.
        """
        document = new_document()
        target = document.assertions.pass_conditions[0].children[0].params["lanelet_id"]
        npc, ego = document.entity("npc1"), document.entity("ego")
        assert npc is not None and ego is not None
        assert npc.spawn.lanelet_id != target
        assert ego.spawn.lanelet_id == target

    def test_every_lane_numbers_its_steps_the_same_way(self) -> None:
        """A step number must mean the same column on every track.

        Actor tracks used to carry a leading spawn column the World and verdict
        lanes did not, so "step 3" pointed at different columns depending on
        which row you read.
        """
        document = new_document()
        widest = max(
            [len(document.action_slots(e.id)) for e in document.ordered_entities()]
            + [
                len(document.action_slots(None)),
                len(document.assertions.pass_conditions),
                len(document.assertions.fail_conditions),
            ]
        )
        # One trailing column for the "add" control, and nothing else.
        assert document.step_count() == widest + 1

    def test_a_step_holds_every_action_placed_in_it(self) -> None:
        """A step is a set, not a slot.

        Both are armed from the first tick and neither waits on the other, so
        they really do run alongside each other; spreading them across two
        columns would draw an order the runtime does not have.
        """
        document = _cut_in_only()
        first = document.actions[0]
        second = ActionNode(id="a_second", type="lane_change", actor="npc1")
        document.actions.append(second)
        document.ui.set_column(first.id, 1)
        document.ui.set_column(second.id, 1)
        slots = document.action_slots("npc1")
        assert [[a.id for a in slot] for slot in slots] == [[], [first.id, second.id]]

    def test_a_dependent_action_is_pushed_past_what_it_waits_on(self) -> None:
        """Nothing inside a step is ordered, so a dependency cannot share one."""
        document = new_document()
        cut_in = document.actions[0]
        reaction = ActionNode(
            id="a_reaction",
            type="lane_change",
            actor="ego",
            trigger=ConditionNode(
                type="action_state",
                params={"action": cut_in.id, "state": "completeState"},
            ),
        )
        document.actions.append(reaction)
        document.ui.set_column(cut_in.id, 0)
        document.ui.set_column(reaction.id, 0)

        document.enforce_dependency_order()
        assert document.ui.column_of(reaction.id) > document.ui.column_of(cut_in.id)

    def test_moving_a_dependency_carries_what_waits_on_it(self) -> None:
        document = new_document()
        cut_in = document.actions[0]
        reaction = ActionNode(
            id="a_reaction",
            type="lane_change",
            actor="ego",
            trigger=ConditionNode(
                type="action_state",
                params={"action": cut_in.id, "state": "completeState"},
            ),
        )
        document.actions.append(reaction)
        document.ui.set_column(cut_in.id, 4)
        document.ui.set_column(reaction.id, 1)

        document.enforce_dependency_order()
        assert document.ui.column_of(reaction.id) == 5

    def test_a_cycle_leaves_the_layout_alone(self) -> None:
        """Two actions waiting on each other can never fire, in any layout.

        Pushing them apart forever is not a repair, so the validator is left to
        report it.
        """
        document = new_document()
        first = document.actions[0]
        second = ActionNode(
            id="a_second",
            type="lane_change",
            actor="ego",
            trigger=ConditionNode(
                type="action_state",
                params={"action": first.id, "state": "completeState"},
            ),
        )
        first.trigger = ConditionNode(
            type="action_state",
            params={"action": second.id, "state": "completeState"},
        )
        document.actions.append(second)
        document.ui.set_column(first.id, 0)
        document.ui.set_column(second.id, 0)

        document.enforce_dependency_order()
        assert document.ui.column_of(first.id) == 0
        assert document.ui.column_of(second.id) == 0

    def test_sync_layout_drops_stale_entries(self) -> None:
        document = new_document()
        document.ui.actor_order.append("ghost")
        document.ui.set_column("ghost_action", 3)
        document.sync_layout()
        assert "ghost" not in document.ui.actor_order
        assert "ghost_action" not in document.ui.nodes


class TestValidation:
    def test_missing_ego_is_an_error(self) -> None:
        document = new_document()
        document.entities = [e for e in document.entities if e.kind != "ego"]
        report = validate_document(document)
        assert any("ego" in i.message for i in report.errors)

    @pytest.mark.parametrize("timeout", [float("nan"), float("inf"), 0.0, -1.0])
    def test_a_timeout_that_is_not_positive_and_finite_is_an_error(
        self, timeout: float
    ) -> None:
        """A NaN timeout fails every comparison, so it would never fire (#934)."""
        document = new_document()
        document.timeout_seconds = timeout
        assert any(
            i.path == "timeout_seconds" for i in validate_document(document).errors
        )

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), "nan", "-inf"])
    def test_a_non_finite_number_parameter_is_an_error(self, value: object) -> None:
        document = new_document()
        document.actions.append(
            ActionNode(
                type="set_speed",
                actor="npc1",
                params={"target_speed_kmh": value},
            )
        )
        assert any(
            i.path.endswith(".target_speed_kmh") and "must be a number" in i.message
            for i in validate_document(document).errors
        )

    def test_a_finite_number_parameter_is_not_an_error(self) -> None:
        document = new_document()
        document.actions.append(
            ActionNode(
                type="set_speed", actor="npc1", params={"target_speed_kmh": 30.0}
            )
        )
        assert not [
            i
            for i in validate_document(document).errors
            if i.path.endswith(".target_speed_kmh")
        ]

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    @pytest.mark.parametrize(
        "field", ["initial_speed_kmh", "spawn.s.value", "spawn.t", "spawn.heading"]
    )
    def test_a_non_finite_entity_number_is_an_error(
        self, field: str, value: float
    ) -> None:
        document = new_document()
        npc = next(e for e in document.entities if e.id == "npc1")
        if field == "initial_speed_kmh":
            npc.initial_speed_kmh = value
        elif field == "spawn.s.value":
            npc.spawn.s.value = value
        elif field == "spawn.t":
            npc.spawn.t = value
        else:
            npc.spawn.heading = value
        assert any(
            i.path.endswith(f".{field}") and "finite" in i.message
            for i in validate_document(document).errors
        )

    @pytest.mark.parametrize("entity_id", ["ego", "npc1"])
    def test_a_negative_initial_speed_is_an_error_on_its_path(
        self, entity_id: str
    ) -> None:
        """#1809: the entity's config refuses it at run time, once CARLA runs."""
        document = new_document()
        index, entity = next(
            (i, e) for i, e in enumerate(document.entities) if e.id == entity_id
        )
        entity.initial_speed_kmh = -5.0
        errors = [
            i
            for i in validate_document(document).errors
            if i.path == f"entities[{index}].initial_speed_kmh"
        ]
        assert [i.message for i in errors] == [
            "This must be 0 or more: a speed is never below zero."
        ]

    @pytest.mark.parametrize("speed", [0.0, -0.0, 12.5])
    def test_a_still_or_moving_initial_speed_is_not_an_error(
        self, speed: float
    ) -> None:
        document = new_document()
        npc = next(e for e in document.entities if e.id == "npc1")
        npc.initial_speed_kmh = speed
        assert not [
            i
            for i in validate_document(document).errors
            if i.path.endswith(".initial_speed_kmh")
        ]

    @pytest.mark.parametrize(
        "speed", [-5.0, -0.0, 0.0, 30.0, float("nan"), float("inf"), -float("inf")]
    )
    def test_a_speed_the_validator_accepts_builds_the_vehicle_config(
        self, speed: float
    ) -> None:
        """#1809: every speed the validator accepts on a vehicle is one
        ``VehicleEntityConfig`` (and the configs built on it) accepts, and every
        one it refuses is refused there too -- at run time, too late."""
        import typesafe_carla.carla as carla

        from autoware_carla_scenario import (
            EgoConfig,
            MotorcycleEntityConfig,
            SpawnTransform,
            VehicleEntityConfig,
        )

        document = new_document()
        npc = next(e for e in document.entities if e.id == "npc1")
        npc.initial_speed_kmh = speed
        accepted = not [
            i
            for i in validate_document(document).errors
            if i.path.endswith(".initial_speed_kmh")
        ]
        spawn = SpawnTransform(carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0)))
        for build in (
            lambda: VehicleEntityConfig(
                role_name="npc1", spawn_location=spawn, initial_speed_kmh=speed
            ),
            lambda: MotorcycleEntityConfig(
                role_name="npc1", spawn_location=spawn, initial_speed_kmh=speed
            ),
            lambda: EgoConfig(spawn_location=spawn, initial_speed_kmh=speed),
        ):
            if accepted:
                build()
            else:
                with pytest.raises(ValueError, match="initial_speed_kmh"):
                    build()

    def test_an_override_on_an_action_on_no_entity_is_an_error(self) -> None:
        document = new_document()
        document.actions.append(ActionNode(type="environment", overrides=True))
        assert any(
            "nothing" in i.message or "no running action" in i.message
            for i in validate_document(document).errors
        )

    def test_an_override_on_an_entity_s_action_is_valid(self) -> None:
        document = new_document()
        document.actions[0].overrides = True
        assert not [
            i for i in validate_document(document).errors if "override" in i.message
        ]

    def test_two_egos_is_an_error(self) -> None:
        document = new_document()
        document.entities.append(Entity(id="ego2", kind="ego"))
        assert any(
            "Only one ego" in i.message for i in validate_document(document).errors
        )

    def test_unknown_condition_type_is_an_error(self) -> None:
        document = new_document()
        document.assertions.pass_conditions = [ConditionNode(type="nope")]
        assert any(
            "Unknown condition type" in i.message
            for i in validate_document(document).errors
        )

    def test_condition_referencing_a_missing_entity_is_an_error(self) -> None:
        document = new_document()
        action = document.actions[0]
        assert action.trigger is not None
        action.trigger.params["target"] = "ghost"
        assert any(
            "unknown entity" in i.message for i in validate_document(document).errors
        )

    def test_composition_arity_is_enforced(self) -> None:
        document = new_document()
        document.assertions.pass_conditions = [ConditionNode(type="all", children=[])]
        assert any(
            "at least 2" in i.message for i in validate_document(document).errors
        )

    def test_no_pass_condition_is_an_error(self) -> None:
        document = new_document()
        document.assertions.pass_conditions = []
        assert any(
            "PASS condition" in i.message for i in validate_document(document).errors
        )

    def test_a_childless_composition_is_an_error(self) -> None:
        document = searched_cut_in()
        npc = document.entity("npc1")
        assert npc is not None
        npc.spawn.constraints = [ConstraintNode(type="not")]
        assert any(
            "at least one child constraint" in i.message
            for i in validate_document(document).errors
        )

    def test_an_overfull_wrapper_is_an_error(self) -> None:
        """``not`` takes one child, so a second one is rejected rather than dropped."""
        document = searched_cut_in()
        npc = document.entity("npc1")
        assert npc is not None
        npc.spawn.constraints = [
            ConstraintNode(
                type="not",
                constraints=[
                    ConstraintNode(type="is_junction"),
                    ConstraintNode(type="has_stop_line"),
                ],
            )
        ]
        assert any(
            "at most 1 child constraint" in i.message
            for i in validate_document(document).errors
        )

    def test_a_leaf_constraint_takes_no_children(self) -> None:
        document = searched_cut_in()
        npc = document.entity("npc1")
        assert npc is not None
        npc.spawn.constraints = [
            ConstraintNode(
                type="is_junction",
                constraints=[ConstraintNode(type="has_stop_line")],
            )
        ]
        assert any(
            "does not take child constraints" in i.message
            for i in validate_document(document).errors
        )

    def test_a_wrapper_serialises_its_child_the_way_the_sweeper_reads_it(self) -> None:
        """One child list in the IR; the sweeper's singular ``constraint`` key out."""
        node = ConstraintNode(
            type="not", constraints=[ConstraintNode(type="is_junction")]
        )
        assert node.to_sweep_dict() == {
            "type": "not",
            "constraint": {"type": "is_junction"},
        }

    def test_a_second_constraint_search_warns_about_the_sweeper_limit(self) -> None:
        """The sweeper enumerates one target key; the rest keep their defaults."""
        document = searched_cut_in()
        ego = document.ego
        assert ego is not None
        ego.spawn = SpawnSpec(
            mode="constraint_search",
            lanelet_id=42,
            constraints=[ConstraintNode(type="is_junction")],
        )
        report = validate_document(document)
        assert report.ok
        assert any("searches one lanelet" in i.message for i in report.warnings)


class TestBoolFields:
    """A ``bool`` field holds true or false, never a misspelling of one (#1459).

    The compiler used to read anything outside the truthy spellings as
    ``False`` with nothing said, so ``freeze: ture`` turned a signal's freeze
    off, and ``lane_changes: keep`` stored ``False`` instead of the run's.
    """

    BAD = ["ture", "enabled", "2", "t", "y", "keep", 2, -1, 1.0, [True], {}]
    TRUE = [True, 1, "1", "true", "True", " TRUE ", "on", "On", "yes", "YES"]
    FALSE = [False, 0, "0", "false", "False", " FALSE ", "off", "Off", "no", "NO"]

    @staticmethod
    def _signal(freeze: object) -> ScenarioDocument:
        document = new_document()
        document.actions.append(
            ActionNode(
                id="lights",
                type="traffic_signal",
                params={"state": "red", "target": "all", "freeze": freeze},
            )
        )
        return document

    @staticmethod
    def _freeze_errors(document: ScenarioDocument) -> list[str]:
        return [
            i.message
            for i in validate_document(document).errors
            if i.path.endswith(".freeze")
        ]

    @pytest.mark.parametrize("value", BAD)
    def test_a_misspelt_bool_is_an_error(self, value: object) -> None:
        spec = get_action_spec("traffic_signal")
        assert spec is not None
        label = next(f.label for f in spec.fields if f.name == "freeze")
        assert self._freeze_errors(self._signal(value)) == [
            f"{label} must be true or false, got {value!r}."
        ]

    @pytest.mark.parametrize("value", [*TRUE, *FALSE, None, "", "  "])
    def test_every_bool_spelling_validates(self, value: object) -> None:
        assert self._freeze_errors(self._signal(value)) == []

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(v, True) for v in TRUE] + [(v, False) for v in FALSE],
    )
    def test_the_compiler_reads_what_the_validator_accepts(
        self, value: object, expected: bool
    ) -> None:
        fields = (FieldSpec("flag", "Flag", "bool", not expected),)
        assert coerce_params(fields, {"flag": value}) == {"flag": expected}

    @pytest.mark.parametrize("value", BAD)
    def test_the_compiler_refuses_what_the_validator_refuses(
        self, value: object
    ) -> None:
        """Never the quiet ``False`` it used to be."""
        fields = (FieldSpec("flag", "Flag", "bool", True),)
        with pytest.raises(ValueError, match="must be true or false"):
            coerce_params(fields, {"flag": value})

    def test_a_blank_bool_compiles_to_its_default(self) -> None:
        fields = (
            FieldSpec("freeze", "Freeze", "bool", True),
            FieldSpec("keep", "Keep", "bool", None, required=False),
        )
        assert coerce_params(fields, {"freeze": "", "keep": " "}) == {
            "freeze": True,
            "keep": None,
        }

    def test_a_misspelt_signal_freeze_does_not_compile(self) -> None:
        with pytest.raises(CompilationError, match="must be true or false"):
            compile_document(self._signal("ture"))

    @pytest.mark.parametrize("value", ["keep", "unset", "default"])
    def test_keep_the_run_s_is_written_blank_not_as_a_word(self, value: str) -> None:
        """A nullable bool's unset value is ``None`` or blank, as the editor
        stores it; a word is an error, not the ``False`` it used to compile to."""
        document = new_document()
        document.actions.append(
            ActionNode(
                id="traffic",
                type="traffic_parameters",
                params={"lane_changes": value, "follow_visibility": None},
            )
        )
        errors = [
            i.path
            for i in validate_document(document).errors
            if i.path.endswith((".lane_changes", ".follow_visibility"))
        ]
        assert len(errors) == 1 and errors[0].endswith(".lane_changes")


class TestEgoGoal:
    """The goal is the ego's, and it is stored beside the ego's spawn."""

    @staticmethod
    def _with_goal(lanelet_id: int = 265, s: float = 12.5):
        from autoware_carla_scenario.authoring.models import GoalSpec

        document = new_document()
        ego = document.ego
        assert ego is not None
        ego.goal = GoalSpec(lanelet_id=lanelet_id, s=s)
        return document

    def test_an_ego_with_a_goal_is_valid(self) -> None:
        assert validate_document(self._with_goal()).ok

    def test_an_ego_the_trafficmanager_drives_needs_no_goal(self) -> None:
        # It reads none, and a scenario about what happens on the way -- a
        # cut-in, a red light -- may legitimately name no destination.
        document = new_document()
        ego = document.ego
        assert ego is not None
        ego.goal = None

        assert validate_document(document).ok

    def test_an_autoware_ego_without_a_goal_is_an_error(self) -> None:
        # Autoware plans its route to the goal and will not move without one.
        document = new_document()
        ego = document.ego
        assert ego is not None
        ego.driven_by = "autoware"
        ego.goal = None

        report = validate_document(document)

        assert not report.ok
        assert any("Autoware ego has no goal" in i.message for i in report.errors)

    def test_an_autoware_ego_with_a_goal_is_valid(self) -> None:
        document = self._with_goal()
        ego = document.ego
        assert ego is not None
        ego.driven_by = "autoware"

        assert validate_document(document).ok

    def test_a_goal_on_another_vehicle_is_an_error(self) -> None:
        from autoware_carla_scenario.authoring.models import GoalSpec

        document = new_document()
        npc = document.entity("npc1")
        assert npc is not None
        npc.goal = GoalSpec(lanelet_id=265)

        report = validate_document(document)

        assert not report.ok
        assert any("Only the ego" in issue.message for issue in report.errors)

    def test_a_goal_without_a_lanelet_is_an_error(self) -> None:
        report = validate_document(self._with_goal(lanelet_id=0))
        assert not report.ok
        assert any("positive lanelet ID" in issue.message for issue in report.errors)

    def test_an_init_set_goal_card_for_the_ego_warns(self) -> None:
        """Two goals delivered in one phase is one thing said twice."""
        from autoware_carla_scenario.authoring.models import ActionNode

        document = self._with_goal()
        document.actions.append(
            ActionNode(
                type="routing",
                title="Set Goal",
                actor="ego",
                phase="init",
                params={"goal_lanelet_id": 300, "goal_s": 0.0},
            )
        )

        report = validate_document(document)

        assert report.ok  # a warning, not an error: the run is well defined
        assert any("already delivered" in issue.message for issue in report.warnings)

    def test_the_same_card_on_the_tick_loop_is_fine(self) -> None:
        # Changing the destination mid-run is what the card is for.
        from autoware_carla_scenario.authoring.models import ActionNode

        document = self._with_goal()
        document.actions.append(
            ActionNode(
                type="routing",
                title="Set Goal",
                actor="ego",
                phase="pre_tick",
                params={"goal_lanelet_id": 300, "goal_s": 0.0},
            )
        )

        assert not any(
            "already delivered" in issue.message
            for issue in validate_document(document).warnings
        )

    def test_the_goal_survives_a_yaml_round_trip(self, tmp_path) -> None:
        path = save_document(self._with_goal(), tmp_path / "document.yaml")
        ego = load_document(path).ego

        assert ego is not None
        assert ego.goal is not None
        assert (ego.goal.lanelet_id, ego.goal.s) == (265, 12.5)


class TestCompilation:
    def test_roles_are_assigned_ego_first_then_numbered_npcs(self) -> None:
        compiled = compile_document(new_document())
        assert compiled.roles == {"ego": EGO_ROLE, "npc1": "npc1"}

    def test_ego_role_matches_the_framework_constant(self) -> None:
        assert EGO_ROLE == str(EGO_ROLE_NAME)

    def test_entity_references_are_resolved_to_role_names(self) -> None:
        compiled = compile_document(new_document())
        trigger = compiled.actions[0].trigger
        assert trigger is not None
        distance = trigger
        assert distance.params["source"] == "npc1"
        assert distance.params["target"] == EGO_ROLE

    def test_invalid_documents_do_not_compile(self) -> None:
        document = new_document()
        document.assertions.pass_conditions = []
        with pytest.raises(CompilationError) as excinfo:
            compile_document(document)
        assert excinfo.value.issues

    def test_warnings_survive_compilation(self) -> None:
        document = new_document()
        # A Timeout card shorter than the document's timeout is a warning.
        document.assertions.fail_conditions.append(
            ConditionNode(type="timeout", params={"timeout_seconds": 10.0})
        )
        assert compile_document(document).warnings


class TestParameterCoercion:
    """Form posts arrive as strings; constructors need real types."""

    def test_strings_become_declared_types(self) -> None:
        fields = (
            FieldSpec("count", "Count", "int", 0),
            FieldSpec("ratio", "Ratio", "number", 0.0),
            FieldSpec("flag", "Flag", "bool", False),
            FieldSpec("ids", "IDs", "int_list", []),
        )
        assert coerce_params(
            fields, {"count": "7", "ratio": "1.5", "flag": "on", "ids": ["1", "2"]}
        ) == {"count": 7, "ratio": 1.5, "flag": True, "ids": [1, 2]}

    def test_blank_values_fall_back_to_the_default(self) -> None:
        fields = (
            FieldSpec(
                "rule", "Rule", "select", "less_than", (SelectOption("less_than", "<"),)
            ),
        )
        assert coerce_params(fields, {"rule": "  "}) == {"rule": "less_than"}

    def test_unknown_keys_are_dropped(self) -> None:
        """A stale key must never reach a runtime constructor as a keyword."""
        fields = (FieldSpec("kept", "Kept", "text", ""),)
        assert coerce_params(fields, {"kept": "a", "stale": "b"}) == {"kept": "a"}

    def test_interpolations_pass_through_untouched(self) -> None:
        fields = (FieldSpec("values", "Values", "int_list_or_ref", []),)
        result = coerce_params(fields, {"values": "${map.no_3d_model_lanelet_ids}"})
        assert result["values"] == "${map.no_3d_model_lanelet_ids}"


class TestEnvironmentTrack:
    """Which track an action is drawn in is the action type's business.

    A traffic light is set by the world, not by a car, and nothing in the build
    reads ``actor`` for one. Honouring the field anyway put the card in some
    vehicle's lane and claimed a relationship the run does not have.
    """

    @staticmethod
    def _document() -> ScenarioDocument:
        document = ScenarioDocument(
            title="t",
            id="t",
            entities=[
                Entity(id="ego", kind="ego", spawn=SpawnSpec(lanelet_id=1)),
            ],
            actions=[
                ActionNode(
                    id="swerve",
                    type="lane_change",
                    title="Swerve",
                    actor="ego",
                    params={"direction": "right"},
                ),
                ActionNode(
                    id="lights",
                    type="traffic_signal",
                    title="Lights",
                    actor="ego",  # a lie the editor used to let you tell
                    params={"state": "red", "target": "all"},
                ),
            ],
        )
        document.sync_layout()
        return document

    def test_an_environment_action_leaves_the_actor_track(self) -> None:
        document = self._document()
        assert [a.id for a in document.actions_for("ego")] == ["swerve"]
        assert [a.id for a in document.environment_actions()] == ["lights"]

    def test_a_stale_actor_is_dropped_rather_than_kept(self) -> None:
        """So the saved YAML stops naming a vehicle that does nothing."""
        document = self._document()
        lights = document.action("lights")
        assert lights is not None
        assert lights.actor is None

    def test_an_action_with_no_actor_yet_stays_reachable(self) -> None:
        """It is invalid, and a card nothing draws cannot be corrected."""
        document = self._document()
        document.actions.append(
            ActionNode(id="orphan", type="lane_change", title="?", actor=None)
        )
        document.sync_layout()
        assert "orphan" in [a.id for a in document.environment_actions()]

    def test_the_scope_is_what_actor_required_means(self) -> None:
        """One source of truth: the two cannot drift apart."""
        for spec in action_specs():
            assert spec.actor_required == (
                spec.scope == "actor" and not spec.actor_optional
            )


class TestWaitingOnAnInitAction:
    """An init action sets no column floor for what waits on it (#3477).

    Its phase runs once, before the first step, so an action waiting on it is
    already after it in step 1.  Read as column 0, it pushed the dependent to
    step 2 and kept it there.
    """

    @staticmethod
    def _document():
        from autoware_carla_scenario.authoring.models import ActionNode, Entity

        document = ScenarioDocument(id="s", title="s")
        document.entities.append(Entity(id="ego", kind="ego"))
        document.entities.append(Entity(id="npc1", kind="vehicle"))
        init = ActionNode(type="set_speed", actor="npc1", phase="init")
        waiting = ActionNode(
            type="set_speed",
            actor="ego",
            trigger=ConditionNode(type="action_state", params={"action": init.id}),
        )
        document.actions.extend([init, waiting])
        return document, init, waiting

    def test_the_dependent_stays_in_step_one(self):
        document, _, waiting = self._document()
        document.sync_layout()

        assert document.ui.column_of(waiting.id) == 0
        assert document.ego is not None
        assert document.action_slots(document.ego.id) == [[waiting]]

    def test_a_stored_column_for_the_init_action_sets_no_floor(self):
        """A hand-written file may store a node for an init action."""
        document, init, waiting = self._document()
        document.ui.set_column(init.id, 3)
        document.ui.set_column(waiting.id, 0)

        document.enforce_dependency_order()
        assert document.ui.column_of(waiting.id) == 0
        assert not [
            w
            for w in validate_document(document).warnings
            if w.path.endswith(".column_hint")
        ]

    def test_the_init_action_gets_no_column(self):
        document, init, _ = self._document()
        document.sync_layout()

        assert init.id not in document.ui.nodes

    def test_a_tick_dependency_still_sets_the_floor(self):
        from autoware_carla_scenario.authoring.models import ActionNode

        document, init, waiting = self._document()
        tick = ActionNode(type="set_speed", actor="npc1")
        document.actions.append(tick)
        waiting.trigger = ConditionNode(
            type="all",
            children=[
                ConditionNode(type="action_state", params={"action": init.id}),
                ConditionNode(type="action_state", params={"action": tick.id}),
            ],
        )
        document.sync_layout()

        assert document.ui.column_of(tick.id) == 0
        assert document.ui.column_of(waiting.id) == 1


class TestInitTakesNoCondition:
    """The init phase has nothing to wait for, so it offers nowhere to wait.

    It is one step that begins at once and happens once: `run_init` evaluates a
    trigger a single time, at elapsed 0.0, so an action whose trigger was not
    already true would silently never run.
    """

    def test_a_hand_edited_document_is_rejected(self):
        from autoware_carla_scenario.authoring.models import (
            ActionNode,
            ConditionNode,
            Entity,
        )
        from autoware_carla_scenario.authoring.validator import validate_document

        document = ScenarioDocument(id="s", title="s")
        document.entities.append(Entity(id="npc1", kind="vehicle"))
        action = ActionNode(type="lane_change", actor="npc1", phase="init")
        document.actions.append(action)
        action.trigger = ConditionNode(type="elapsed_time", params={"duration": 1.0})

        report = validate_document(document)
        assert [i for i in report.errors if "initialization phase" in i.message]


class TestSignalControllerValidation:
    """The phase table's own rules.

    A phase table is the one part of a scenario whose mistakes are invisible at
    runtime -- a misspelt phase name leaves the junction cycling normally and
    the scenario waiting for something that never comes -- so the names are
    checked against each other while the document is being written.
    """

    @staticmethod
    def _with_controllers(*controllers: SignalControllerRef) -> ScenarioDocument:
        document = new_document()
        document.map.traffic_signal_controllers = list(controllers)
        return document

    @staticmethod
    def _crossing(name: str = "crossing") -> SignalControllerRef:
        return SignalControllerRef(
            name=name,
            phases=[
                SignalPhaseRef(
                    name="ns_green",
                    duration_seconds=5.0,
                    states=[
                        SignalStateRef(
                            lanelet2_regulatory_element_id=1001, state="green"
                        )
                    ],
                ),
                SignalPhaseRef(
                    name="ns_amber",
                    duration_seconds=2.0,
                    states=[
                        SignalStateRef(
                            lanelet2_regulatory_element_id=1001, state="yellow"
                        )
                    ],
                ),
            ],
        )

    def test_a_declared_cycle_is_valid(self) -> None:
        report = validate_document(self._with_controllers(self._crossing()))
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    def test_two_controllers_of_the_same_name_is_an_error(self) -> None:
        document = self._with_controllers(self._crossing(), self._crossing())
        assert any(
            "Duplicate signal controller name" in i.message
            for i in validate_document(document).errors
        )

    def test_a_controller_with_no_phases_is_an_error(self) -> None:
        document = self._with_controllers(SignalControllerRef(name="empty"))
        assert any(
            "declares no phases" in i.message
            for i in validate_document(document).errors
        )

    def test_two_phases_of_the_same_name_is_an_error(self) -> None:
        """An action naming it could not say which one it meant."""
        controller = self._crossing()
        controller.phases[1].name = "ns_green"
        assert any(
            "two phases named" in i.message
            for i in validate_document(self._with_controllers(controller)).errors
        )

    def test_a_negative_duration_is_an_error(self) -> None:
        controller = self._crossing()
        controller.phases[0].duration_seconds = -1.0
        assert any(
            "duration cannot be negative" in i.message
            for i in validate_document(self._with_controllers(controller)).errors
        )

    def test_an_unknown_state_is_an_error(self) -> None:
        controller = self._crossing()
        controller.phases[0].states[0].state = "chartreuse"
        assert any(
            "Unknown signal state" in i.message
            for i in validate_document(self._with_controllers(controller)).errors
        )

    def test_the_older_cards_spelling_of_a_colour_is_accepted(self) -> None:
        """``Green`` is how the single-signal card spells it."""
        controller = self._crossing()
        controller.phases[0].states[0].state = "Green"
        assert validate_document(self._with_controllers(controller)).ok

    def test_a_phase_that_sets_nothing_is_only_a_warning(self) -> None:
        """Spending time without touching a light is odd but legitimate."""
        controller = self._crossing()
        controller.phases[0].states = []
        report = validate_document(self._with_controllers(controller))
        assert report.ok
        assert any("only spends time" in i.message for i in report.warnings)

    @pytest.mark.parametrize("duration", [float("nan"), float("inf")])
    def test_a_non_finite_duration_is_an_error(self, duration: float) -> None:
        """A NaN duration would hold its phase for ever (#934)."""
        controller = self._crossing()
        controller.phases[0].duration_seconds = duration
        assert any(
            i.path.endswith("phases[0].duration_seconds")
            for i in validate_document(self._with_controllers(controller)).errors
        )

    @pytest.mark.parametrize("delay", [float("nan"), float("inf"), -1.0])
    def test_a_negative_or_non_finite_delay_is_an_error(self, delay: float) -> None:
        """A NaN delay is never over: the controller would never start (#934)."""
        controller = self._crossing()
        controller.delay_seconds = delay
        assert any(
            i.path.endswith(".delay_seconds") and "cannot be negative" in i.message
            for i in validate_document(self._with_controllers(controller)).errors
        )

    def test_a_delay_with_nothing_to_measure_from_is_an_error(self) -> None:
        """Not a controller that starts late: one whose offset silently is not."""
        controller = self._crossing()
        controller.delay_seconds = 3.0
        assert any(
            "no reference controller" in i.message
            for i in validate_document(self._with_controllers(controller)).errors
        )

    def test_a_reference_to_a_controller_this_scenario_lacks_is_an_error(self) -> None:
        controller = self._crossing()
        controller.reference = "nonesuch"
        controller.delay_seconds = 3.0
        assert any(
            "which this scenario does not declare" in i.message
            for i in validate_document(self._with_controllers(controller)).errors
        )

    def test_a_controller_offset_from_itself_is_an_error(self) -> None:
        controller = self._crossing()
        controller.reference = controller.name
        assert any(
            "offset from itself" in i.message
            for i in validate_document(self._with_controllers(controller)).errors
        )

    def test_controllers_offset_from_each_other_in_a_loop_is_an_error(self) -> None:
        """None of them could ever start, and nothing at runtime would say so."""
        first = self._crossing("first")
        first.reference = "second"
        second = self._crossing("second")
        second.reference = "first"
        assert any(
            "in a loop" in i.message
            for i in validate_document(self._with_controllers(first, second)).errors
        )

    def test_a_chain_of_offsets_is_fine(self) -> None:
        first = self._crossing("first")
        second = self._crossing("second")
        second.reference = "first"
        second.delay_seconds = 3.0
        third = self._crossing("third")
        third.reference = "second"
        third.delay_seconds = 3.0
        report = validate_document(self._with_controllers(first, second, third))
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    def test_an_action_naming_an_undeclared_controller_is_an_error(self) -> None:
        document = self._with_controllers(self._crossing())
        document.actions.append(
            ActionNode(
                type="traffic_signal_controller",
                params={"controller": "nonesuch", "signal_phase": "ns_green"},
            )
        )
        assert any(
            "No signal controller named" in i.message
            for i in validate_document(document).errors
        )

    def test_an_action_naming_a_phase_the_controller_lacks_is_an_error(self) -> None:
        document = self._with_controllers(self._crossing())
        document.actions.append(
            ActionNode(
                type="traffic_signal_controller",
                params={"controller": "crossing", "signal_phase": "ew_green"},
            )
        )
        report = validate_document(document)
        assert any("has no phase named" in i.message for i in report.errors)
        # The phases it does have are named, since that is the next question.
        assert any("'ns_amber'" in i.message for i in report.errors)

    def test_a_condition_nested_in_a_trigger_is_checked_too(self) -> None:
        """A phase name is just as wrong wherever it is written."""
        document = self._with_controllers(self._crossing())
        document.actions.append(
            ActionNode(
                type="traffic_signal_controller",
                params={"controller": "crossing", "signal_phase": "ns_green"},
                trigger=ConditionNode(
                    type="all",
                    children=[
                        ConditionNode(
                            type="traffic_signal_controller",
                            params={
                                "controller": "crossing",
                                "signal_phase": "nonesuch",
                            },
                        ),
                        ConditionNode(
                            type="traffic_signal_controller",
                            params={
                                "controller": "crossing",
                                "signal_phase": "ns_amber",
                            },
                        ),
                    ],
                ),
            )
        )
        errors = [
            i
            for i in validate_document(document).errors
            if "no phase named" in i.message
        ]
        assert len(errors) == 1
        assert "nonesuch" in errors[0].message

    def test_a_condition_in_a_selectors_where_is_checked_too(self) -> None:
        """#4664: a selector's where names a phase as a trigger does."""
        document = self._with_controllers(self._crossing())
        document.selectors = [
            EntitySelector.model_validate(
                {
                    "id": "any_car",
                    "pick": {"type": "first"},
                    "where": {
                        "type": "traffic_signal_controller",
                        "params": {
                            "controller": "crossing",
                            "signal_phase": "nonesuch",
                        },
                    },
                }
            )
        ]
        paths = [
            i.path
            for i in validate_document(document).errors
            if "no phase named" in i.message
        ]
        assert paths == ["selectors[0].where.signal_phase"]

    def test_an_assertion_naming_a_good_phase_is_valid(self) -> None:
        document = self._with_controllers(self._crossing())
        document.assertions.pass_conditions = [
            ConditionNode(
                type="traffic_signal_controller",
                params={"controller": "crossing", "signal_phase": "ns_amber"},
            )
        ]
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]


class TestSignalGroupValidation:
    """The map's half: which signals move together, and which movements cross.

    A phase table addressed by group is the only version of this that can be
    checked rather than trusted.  The rule that matters is the last one here --
    two crossing movements let through at once is the state issue #50 named, and
    nothing could catch it while a phase was a list of regulatory element ids.
    """

    @staticmethod
    def _document(
        groups: list[SignalGroupRef], *phases: SignalPhaseRef
    ) -> ScenarioDocument:
        document = new_document()
        document.map.signal_groups = groups
        document.map.traffic_signal_controllers = [
            SignalControllerRef(name="crossing", phases=list(phases))
        ]
        return document

    @staticmethod
    def _crossing_groups() -> list[SignalGroupRef]:
        """North-south over two lanes, east-west over one, the two crossing."""
        return [
            SignalGroupRef(
                name="ns",
                lanelet2_regulatory_element_ids=[1001, 1003],
                conflicts_with=["ew"],
            ),
            SignalGroupRef(name="ew", lanelet2_regulatory_element_ids=[1002]),
        ]

    @staticmethod
    def _phase(name: str, **states: str) -> SignalPhaseRef:
        return SignalPhaseRef(
            name=name,
            duration_seconds=5.0,
            states=[
                SignalStateRef(group=group, state=state)
                for group, state in states.items()
            ],
        )

    @staticmethod
    def _messages(document: ScenarioDocument) -> list[str]:
        return [i.message for i in validate_document(document).errors]

    # -- the whole thing, written the way it is meant to be ----------------

    def test_a_group_addressed_cycle_is_valid(self) -> None:
        document = self._document(
            self._crossing_groups(),
            self._phase("ns_green", ns="green", ew="red"),
            self._phase("ns_amber", ns="yellow", ew="red"),
            self._phase("all_red", ns="red", ew="red"),
            self._phase("ew_green", ns="red", ew="green"),
        )
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    # -- what a phase leaves out keeps its colour (#4257) -------------------

    def test_a_green_carried_into_a_crossing_green_is_an_error(self) -> None:
        """A phase sets only what it states, so ``ns`` is still green from
        ``ns_green`` while ``ew_green`` turns ``ew`` green beside it."""
        document = self._document(
            self._crossing_groups(),
            self._phase("ns_green", ns="green", ew="red"),
            self._phase("ew_green", ew="green"),
        )
        errors = validate_document(document).errors
        carried = [i for i in errors if "movements as crossing" in i.message]
        assert len(carried) == 1, [i.message for i in errors]
        assert carried[0].path == "map.traffic_signal_controllers[0].phases[1].states"
        message = carried[0].message
        assert "Phase 'ew_green' shows green to signal group 'ew'" in message
        assert "green to 'ns'" in message
        assert "'ns' still shows the green phase 'ns_green' set" in message

    def test_the_carry_wraps_round_the_cycle(self) -> None:
        """The last phase's colours carry into the first on the next lap."""
        document = self._document(
            self._crossing_groups(),
            self._phase("ns_green", ns="green"),
            self._phase("ns_red", ns="red", ew="red"),
            self._phase("ew_amber", ns="red", ew="yellow"),
        )
        messages = [m for m in self._messages(document) if "crossing" in m]
        assert len(messages) == 1, messages
        assert "Phase 'ns_green' shows yellow to signal group 'ew'" in messages[0]
        assert "'ew' still shows the yellow phase 'ew_amber' set" in messages[0]

    def test_a_carried_red_is_fine(self) -> None:
        """Writing only what changes is fine while what is carried stops."""
        document = self._document(
            self._crossing_groups(),
            self._phase("ns_green", ns="green", ew="red"),
            self._phase("ns_amber", ns="yellow"),
            self._phase("all_red", ns="red"),
            self._phase("ew_green", ew="green"),
            self._phase("ew_amber", ew="yellow"),
            self._phase("all_red_2", ew="red"),
        )
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    def test_a_group_no_phase_has_stated_yet_conflicts_with_nothing(self) -> None:
        """Before a phase states it, a group shows CARLA's own cycle."""
        document = self._document(
            self._crossing_groups(),
            self._phase("ns_green", ns="green"),
            self._phase("ns_red", ns="red"),
        )
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    def test_a_skipped_zero_second_phase_carries_nothing(self) -> None:
        """A 0 s phase in a cycle that takes time is passed within a tick,
        setting no light, so a green it states is never carried on."""
        document = self._document(
            self._crossing_groups(),
            self._phase("ns_red", ns="red", ew="red"),
            SignalPhaseRef(
                name="flash",
                duration_seconds=0.0,
                states=[SignalStateRef(group="ew", state="green")],
            ),
            self._phase("ew_red", ew="red"),
            self._phase("ns_green", ns="green"),
        )
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    def test_an_element_named_directly_is_not_carried_as_its_group(self) -> None:
        """The escape hatch holds across phases too: an element set on its own
        is the scenario driving that light, not the group's movement."""
        groups = [
            SignalGroupRef(
                name="ns", lanelet2_regulatory_element_ids=[1001], conflicts_with=["ew"]
            ),
            SignalGroupRef(name="ew", lanelet2_regulatory_element_ids=[1002]),
        ]
        document = self._document(
            groups,
            self._phase("ns_green", ns="green", ew="red"),
            SignalPhaseRef(
                name="ew_green",
                duration_seconds=5.0,
                states=[
                    SignalStateRef(lanelet2_regulatory_element_id=1001, state="red"),
                    SignalStateRef(group="ew", state="green"),
                ],
            ),
        )
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    # -- the groups themselves ---------------------------------------------

    def test_a_nameless_group_is_an_error(self) -> None:
        document = self._document(
            [SignalGroupRef(name="  ", lanelet2_regulatory_element_ids=[1001])]
        )
        assert any("A signal group needs a name" in m for m in self._messages(document))

    def test_two_groups_of_the_same_name_is_an_error(self) -> None:
        document = self._document(
            [
                SignalGroupRef(name="ns", lanelet2_regulatory_element_ids=[1001]),
                SignalGroupRef(name="ns", lanelet2_regulatory_element_ids=[1003]),
            ]
        )
        assert any("Duplicate signal group name" in m for m in self._messages(document))

    def test_a_group_that_drives_nothing_is_an_error(self) -> None:
        document = self._document([SignalGroupRef(name="ns")])
        assert any("drives no signal" in m for m in self._messages(document))

    def test_one_signal_in_two_groups_is_an_error(self) -> None:
        """A light shows one colour, so a phase naming both would not say which."""
        document = self._document(
            [
                SignalGroupRef(name="ns", lanelet2_regulatory_element_ids=[1001]),
                SignalGroupRef(name="ew", lanelet2_regulatory_element_ids=[1001]),
            ]
        )
        assert any(
            "is in both signal group 'ns' and 'ew'" in m
            for m in self._messages(document)
        )

    def test_a_repeated_signal_within_one_group_is_only_a_warning(self) -> None:
        document = self._document(
            [SignalGroupRef(name="ns", lanelet2_regulatory_element_ids=[1001, 1001])]
        )
        report = validate_document(document)
        assert any(
            "names the same regulatory element more than once" in i.message
            for i in report.warnings
        )

    def test_a_group_that_conflicts_with_itself_is_an_error(self) -> None:
        document = self._document(
            [
                SignalGroupRef(
                    name="ns",
                    lanelet2_regulatory_element_ids=[1001],
                    conflicts_with=["ns"],
                )
            ]
        )
        assert any("conflicts with itself" in m for m in self._messages(document))

    def test_a_conflict_with_an_undeclared_group_is_an_error(self) -> None:
        document = self._document(
            [
                SignalGroupRef(
                    name="ns",
                    lanelet2_regulatory_element_ids=[1001],
                    conflicts_with=["nowhere"],
                )
            ]
        )
        assert any(
            "conflicts with 'nowhere', which this map does not declare" in m
            for m in self._messages(document)
        )

    # -- how a phase names its subject -------------------------------------

    def test_a_phase_naming_an_undeclared_group_is_an_error(self) -> None:
        document = self._document(
            self._crossing_groups(), self._phase("p", nowhere="green")
        )
        assert any(
            "which map.signal_groups does not declare" in m
            for m in self._messages(document)
        )

    def test_a_state_naming_neither_a_group_nor_an_element_is_an_error(self) -> None:
        document = self._document(
            self._crossing_groups(),
            SignalPhaseRef(
                name="p", duration_seconds=5.0, states=[SignalStateRef(state="red")]
            ),
        )
        assert any("names no signal" in m for m in self._messages(document))

    def test_a_state_naming_both_is_an_error(self) -> None:
        """Refused rather than resolved: a precedence rule nobody would know."""
        document = self._document(
            self._crossing_groups(),
            SignalPhaseRef(
                name="p",
                duration_seconds=5.0,
                states=[
                    SignalStateRef(
                        group="ns", lanelet2_regulatory_element_id=1001, state="green"
                    )
                ],
            ),
        )
        assert any("names both signal group" in m for m in self._messages(document))

    def test_setting_the_same_group_twice_in_one_phase_is_an_error(self) -> None:
        document = self._document(
            self._crossing_groups(),
            SignalPhaseRef(
                name="p",
                duration_seconds=5.0,
                states=[
                    SignalStateRef(group="ns", state="green"),
                    SignalStateRef(group="ns", state="red"),
                ],
            ),
        )
        assert any(
            "sets signal group 'ns' twice" in m for m in self._messages(document)
        )

    def test_setting_the_same_element_twice_in_one_phase_is_an_error(self) -> None:
        document = self._document(
            self._crossing_groups(),
            SignalPhaseRef(
                name="p",
                duration_seconds=5.0,
                states=[
                    SignalStateRef(lanelet2_regulatory_element_id=7, state="green"),
                    SignalStateRef(lanelet2_regulatory_element_id=7, state="red"),
                ],
            ),
        )
        assert any(
            "sets regulatory element 7 twice" in m for m in self._messages(document)
        )

    def test_overriding_one_light_out_of_a_group_is_only_a_warning(self) -> None:
        """Legitimate, but it only works in the order it is written."""
        document = self._document(
            self._crossing_groups(),
            SignalPhaseRef(
                name="p",
                duration_seconds=5.0,
                states=[
                    SignalStateRef(group="ns", state="green"),
                    SignalStateRef(lanelet2_regulatory_element_id=1003, state="red"),
                ],
            ),
        )
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]
        assert any(
            "whichever is written last is what the light shows" in i.message
            for i in report.warnings
        )

    # -- the rule the grouping exists for ----------------------------------

    def test_two_crossing_movements_both_green_is_an_error(self) -> None:
        document = self._document(
            self._crossing_groups(), self._phase("both", ns="green", ew="green")
        )
        assert any(
            "the map declares their movements as crossing" in m
            for m in self._messages(document)
        )

    def test_amber_against_a_crossing_green_is_an_error(self) -> None:
        """Amber is permissive: the junction still has vehicles in it."""
        document = self._document(
            self._crossing_groups(), self._phase("overlap", ns="yellow", ew="green")
        )
        assert any(
            "the map declares their movements as crossing" in m
            for m in self._messages(document)
        )

    def test_the_conflict_is_read_symmetrically(self) -> None:
        """Declaring a crossing on one side says everything there is to say."""
        groups = [
            SignalGroupRef(name="ns", lanelet2_regulatory_element_ids=[1001]),
            SignalGroupRef(
                name="ew",
                lanelet2_regulatory_element_ids=[1002],
                conflicts_with=["ns"],
            ),
        ]
        document = self._document(groups, self._phase("both", ns="green", ew="green"))
        assert any(
            "the map declares their movements as crossing" in m
            for m in self._messages(document)
        )

    def test_the_conflict_is_reported_once_per_pair(self) -> None:
        document = self._document(
            self._crossing_groups(), self._phase("both", ns="green", ew="green")
        )
        assert (
            len([m for m in self._messages(document) if "movements as crossing" in m])
            == 1
        )

    def test_a_red_against_a_crossing_green_is_fine(self) -> None:
        document = self._document(
            self._crossing_groups(), self._phase("ns_green", ns="green", ew="red")
        )
        assert validate_document(document).ok

    def test_naming_the_elements_directly_escapes_the_conflict_rule(self) -> None:
        """A junction in an impossible state is a legitimate thing to test.

        Naming a group is how an author invokes the map's statement about that
        movement, this rule included; naming the elements says the scenario is
        driving individual lights and means it.
        """
        document = self._document(
            self._crossing_groups(),
            SignalPhaseRef(
                name="broken",
                duration_seconds=5.0,
                states=[
                    SignalStateRef(lanelet2_regulatory_element_id=1001, state="green"),
                    SignalStateRef(lanelet2_regulatory_element_id=1002, state="green"),
                ],
            ),
        )
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    def test_a_document_that_declares_no_groups_still_validates(self) -> None:
        """Every phase table written before groups existed keeps working."""
        document = self._document(
            [],
            SignalPhaseRef(
                name="ns_green",
                duration_seconds=5.0,
                states=[
                    SignalStateRef(lanelet2_regulatory_element_id=1001, state="green")
                ],
            ),
        )
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

    def test_a_group_name_on_a_map_with_none_says_so(self) -> None:
        document = self._document([], self._phase("p", ns="green"))
        assert any("This map declares none" in m for m in self._messages(document))

    # -- names are read without surrounding whitespace (issue #1457) --------
    #
    # The validator compares names stripped and the runtime compares them
    # exactly, so a stray space used to pass the one and match nothing in the
    # other.  The document now strips them as it is read, so both see one form.

    @staticmethod
    def _hand_written(
        document: ScenarioDocument, signals: dict[str, object]
    ) -> ScenarioDocument:
        """*document* re-read with a hand-written ``map`` signal section."""
        raw = document.model_dump(mode="json")
        raw["map"].update(signals)
        return ScenarioDocument.model_validate(raw)

    def test_a_group_name_with_surrounding_whitespace_is_read_without_it(
        self,
    ) -> None:
        """A group ``"ns "`` and a phase naming ``ns`` are the same group."""
        document = self._hand_written(
            new_document(),
            {
                "signal_groups": [
                    {
                        "name": "ns ",
                        "lanelet2_regulatory_element_ids": [1001, 1003],
                        "conflicts_with": [" ew"],
                    },
                    {"name": "\tew", "lanelet2_regulatory_element_ids": [1002]},
                ],
                "traffic_signal_controllers": [
                    {
                        "name": " crossing ",
                        "phases": [
                            {
                                "name": "go ",
                                "duration_seconds": 5.0,
                                "states": [
                                    {"group": "ns", "state": "green"},
                                    {"group": " ew ", "state": "red"},
                                ],
                            }
                        ],
                    }
                ],
            },
        )

        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]
        groups = document.map.signal_groups
        assert [g.name for g in groups] == ["ns", "ew"]
        assert groups[0].conflicts_with == ["ew"]
        (controller,) = document.map.traffic_signal_controllers
        assert controller.name == "crossing"
        assert controller.phases[0].name == "go"
        assert [s.group for s in controller.phases[0].states] == ["ns", "ew"]

    def test_a_reference_with_surrounding_whitespace_is_read_without_it(
        self,
    ) -> None:
        controller = SignalControllerRef(
            name="second", reference=" first ", delay_seconds=3.0
        )
        assert controller.reference == "first"

    def test_an_edited_name_is_stripped_too(self) -> None:
        """The editor assigns names, and assignment is validated the same way."""
        group = SignalGroupRef(name="ns", lanelet2_regulatory_element_ids=[1001])
        group.name = " ns "
        assert group.name == "ns"

    def test_a_blank_name_is_still_refused(self) -> None:
        """Stripping does not turn a blank into a name."""
        document = self._document(
            [SignalGroupRef(name=" ", lanelet2_regulatory_element_ids=[1001])],
            SignalPhaseRef(name="  "),
        )
        messages = self._messages(document)
        assert any("A signal group needs a name" in m for m in messages)
        assert any("A phase needs a name" in m for m in messages)

    def test_padded_controller_and_phase_in_a_card_compile_to_the_bare_names(
        self,
    ) -> None:
        """The card's params reach the builder in the form the validator checked."""
        document = self._document(
            self._crossing_groups(), self._phase("go", ns="green", ew="red")
        )
        document.actions.append(
            ActionNode(
                type="traffic_signal_controller",
                params={"controller": "crossing ", "signal_phase": "go "},
            )
        )
        document.assertions.pass_conditions = [
            ConditionNode(
                type="traffic_signal_controller",
                params={"controller": " crossing", "signal_phase": "\tgo"},
            )
        ]
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]

        compiled = compile_document(document)
        expected = {"controller": "crossing", "signal_phase": "go"}
        assert compiled.actions[-1].params == expected
        assert compiled.pass_conditions[0].params == expected


class TestABooleanIsNoNumber:
    """YAML ``true`` / ``false`` in a number field was read as 1 / 0: ego
    spawned on lanelet 1, the run timed out after 1 s (#2914)."""

    @staticmethod
    def _starter() -> dict[str, Any]:
        from autoware_carla_scenario.authoring.starter import new_document

        return yaml.safe_load(dump_document_yaml(new_document()))

    @pytest.mark.parametrize(
        "path",
        [
            ("timeout_seconds",),
            ("entities", 0, "initial_speed_kmh"),
            ("entities", 0, "spawn", "lanelet_id"),
            ("entities", 0, "spawn", "t"),
            ("entities", 0, "spawn", "heading"),
            ("entities", 0, "spawn", "s", "value"),
            ("entities", 0, "goal", "lanelet_id"),
            ("entities", 0, "goal", "s"),
            ("version",),
        ],
    )
    def test_a_document_refuses_a_boolean_for_a_number(
        self, path: tuple[Any, ...]
    ) -> None:
        raw = self._starter()
        node: Any = raw
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = True
        with pytest.raises(ValueError, match="not a boolean"):
            ScenarioDocument.model_validate(raw)

    def test_the_other_number_fields_refuse_one_too(self) -> None:
        from autoware_carla_scenario.authoring.models import (
            EntitySize,
            GateCoverageItem,
            GateSpec,
            JunctionPath,
            MapRef,
            SignalControllerRef,
            SignalGroupRef,
            SignalPhaseRef,
            SignalStateRef,
            VertexCondition,
        )

        for build in (
            lambda: EntitySize(length=True, width=2.0),
            lambda: EntitySize(length=4.0, width=False),
            lambda: SignalPhaseRef(name="p", duration_seconds=True),
            lambda: SignalControllerRef(name="c", delay_seconds=True),
            lambda: VertexCondition.model_validate(
                {"vertex": True, "condition": {"type": "elapsed_time"}}
            ),
            lambda: GateSpec(min_success_rate=True),
            lambda: GateSpec(max_speed_spread_mps=True),
            lambda: GateCoverageItem(item="x", min=True),
            lambda: JunctionPath(approach="same", turn="left", path=True),
            lambda: SignalStateRef(lanelet2_regulatory_element_id=True),
            lambda: SignalGroupRef(name="g", lanelet2_regulatory_element_ids=[3, True]),
            lambda: MapRef(no_3d_model_lanelet_ids=[True]),
        ):
            with pytest.raises(ValueError, match="not a boolean"):
                build()

    def test_the_starter_still_loads(self) -> None:
        assert ScenarioDocument.model_validate(self._starter()).timeout_seconds == 30.0
