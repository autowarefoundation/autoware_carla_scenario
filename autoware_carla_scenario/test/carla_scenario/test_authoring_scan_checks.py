"""What the authoring checks let through and the run then ignored (#2771).

A trigger cycle between actions, a ``searches`` entry on a field the sweep
cannot search, a column hint the canvas cannot draw and ``once: false`` on an
init action all validated without a word.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.authoring.compiler import (
    CompilationError,
    compile_document,
)
from autoware_carla_scenario.authoring.hydra_config import build_scenario_config
from autoware_carla_scenario.authoring.models import (
    MAX_COLUMN_HINT,
    ConstraintNode,
    LaneletChoice,
    ScenarioDocument,
)
from autoware_carla_scenario.authoring.persistence import (
    DraftStore,
    dump_document_yaml,
    dump_yaml,
    load_yaml,
)
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.authoring.validator import Issue, validate_document
from autoware_carla_scenario.editor.service import EditorService


def _waits(action: str, state: str = "completeState") -> dict[str, Any]:
    """An Action State condition on *action* reaching *state*."""
    return {"type": "action_state", "params": {"action": action, "state": state}}


def _document(triggers: dict[str, dict[str, Any] | None]) -> ScenarioDocument:
    """A valid document whose actions (id -> trigger) all drive ``npc1``."""
    return ScenarioDocument.model_validate(
        {
            "id": "cycles",
            "entities": [
                {
                    "id": "ego",
                    "kind": "ego",
                    "spawn": {"lanelet_id": 183},
                    "goal": {"lanelet_id": 141},
                },
                {"id": "npc1", "kind": "vehicle", "spawn": {"lanelet_id": 184}},
            ],
            "actions": [
                {
                    "id": action_id,
                    "type": "set_speed",
                    "actor": "npc1",
                    "params": {"target_speed_kmh": 20},
                    "trigger": trigger,
                }
                for action_id, trigger in triggers.items()
            ],
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 10}}],
                "fail": [{"type": "collision"}],
            },
        }
    )


def _cycle_issues(document: ScenarioDocument) -> list[Issue]:
    return [
        issue
        for issue in validate_document(document).issues
        if "in a cycle" in issue.message
    ]


class TestTriggerCycles:
    def test_the_document_without_a_cycle_is_valid(self) -> None:
        document = _document({"a_one": None, "a_two": _waits("a_one")})
        report = validate_document(document)
        assert report.ok, [i.message for i in report.errors]
        assert not _cycle_issues(document)

    def test_two_actions_waiting_on_each_other_are_an_error(self) -> None:
        document = _document({"a_one": _waits("a_two"), "a_two": _waits("a_one")})
        issues = _cycle_issues(document)
        assert [(i.severity, i.path, i.object_id) for i in issues] == [
            ("error", "actions[0].trigger", "a_one")
        ]
        assert "a_one -> a_two -> a_one" in issues[0].message
        with pytest.raises(CompilationError, match="in a cycle"):
            compile_document(document)

    def test_a_longer_cycle_names_every_action_in_it(self) -> None:
        document = _document(
            {
                "a_one": _waits("a_three"),
                "a_two": _waits("a_one"),
                "a_three": _waits("a_two"),
                "a_four": _waits("a_one"),
            }
        )
        (issue,) = _cycle_issues(document)
        assert issue.severity == "error"
        assert "a_one -> a_three -> a_two -> a_one" in issue.message
        assert "a_four" not in issue.message

    def test_a_cycle_through_all_and_sticky_is_still_needed(self) -> None:
        trigger = {
            "type": "all",
            "children": [
                {"type": "sticky", "children": [_waits("a_two", "runningState")]},
                {"type": "elapsed_time", "params": {"duration_seconds": 1}},
            ],
        }
        document = _document({"a_one": trigger, "a_two": _waits("a_one")})
        assert [i.severity for i in _cycle_issues(document)] == ["error"]

    @pytest.mark.parametrize(
        "trigger",
        [
            {
                "type": "any",
                "children": [
                    _waits("a_two"),
                    {"type": "elapsed_time", "params": {"duration_seconds": 5}},
                ],
            },
            {
                "type": "not",
                "params": {"holds_when_pending": True},
                "children": [_waits("a_two")],
            },
            _waits("a_two", "standbyState"),
        ],
        ids=["any", "not", "standby"],
    )
    def test_a_cycle_with_a_link_that_is_not_needed_is_a_warning(
        self, trigger: dict[str, Any]
    ) -> None:
        document = _document({"a_one": trigger, "a_two": _waits("a_one")})
        issues = _cycle_issues(document)
        assert [(i.severity, i.object_id) for i in issues] == [("warning", "a_one")]
        assert "a_one -> a_two -> a_one" in issues[0].message
        assert validate_document(document).ok

    def test_a_default_not_waits_while_its_child_is_pending(self) -> None:
        """A NOT without holds_when_pending stays pending with its child."""
        trigger = {"type": "not", "children": [_waits("a_two")]}
        document = _document({"a_one": trigger, "a_two": _waits("a_one")})
        issues = _cycle_issues(document)
        assert [(i.severity, i.object_id) for i in issues] == [("error", "a_one")]
        assert not validate_document(document).ok

    def test_an_any_whose_every_branch_waits_in_the_cycle_is_needed(self) -> None:
        trigger = {
            "type": "any",
            "children": [_waits("a_two"), _waits("a_three", "runningState")],
        }
        document = _document(
            {
                "a_one": trigger,
                "a_two": _waits("a_one"),
                "a_three": _waits("a_one"),
            }
        )
        issues = _cycle_issues(document)
        assert [i.severity for i in issues] == ["error"]
        assert "'a_one', 'a_two', 'a_three'" in issues[0].message

    def test_an_any_of_one_child_is_needed(self) -> None:
        trigger = {"type": "any", "children": [_waits("a_two")]}
        document = _document({"a_one": trigger, "a_two": _waits("a_one")})
        assert [i.severity for i in _cycle_issues(document)] == ["error"]

    @staticmethod
    def _a_one_waits_on_a_two_and_maybe_a_three() -> dict[str, Any]:
        return {
            "type": "all",
            "children": [
                _waits("a_two"),
                {
                    "type": "any",
                    "children": [
                        _waits("a_three"),
                        {"type": "elapsed_time", "params": {"duration_seconds": 1}},
                    ],
                },
            ],
        }

    def test_a_deadlock_inside_a_wider_cycle_reports_both(self) -> None:
        """a_one and a_two deadlock; a_three joins them only through Anys."""
        maybe_a_one = {
            "type": "any",
            "children": [
                _waits("a_one"),
                {"type": "elapsed_time", "params": {"duration_seconds": 2}},
            ],
        }
        document = _document(
            {
                "a_one": self._a_one_waits_on_a_two_and_maybe_a_three(),
                "a_two": _waits("a_one"),
                "a_three": maybe_a_one,
            }
        )
        issues = _cycle_issues(document)
        assert [i.severity for i in issues] == ["error", "warning"]
        assert "a_one -> a_two -> a_one" in issues[0].message
        assert "a_three" not in issues[0].message
        assert "a_three -> a_one -> a_three" in issues[1].message

    def test_an_action_waiting_only_on_the_deadlock_is_in_it(self) -> None:
        """a_three's own trigger needs a_one, so it never fires either."""
        document = _document(
            {
                "a_one": self._a_one_waits_on_a_two_and_maybe_a_three(),
                "a_two": _waits("a_one"),
                "a_three": _waits("a_one"),
            }
        )
        issues = _cycle_issues(document)
        assert [i.severity for i in issues] == ["error"]
        assert "'a_one', 'a_two', 'a_three'" in issues[0].message

    def test_the_editor_shows_the_cycle(self, tmp_path: Path) -> None:
        """The layout is left alone and the draft still opens."""
        document = _document({"a_one": _waits("a_two"), "a_two": _waits("a_one")})
        store = DraftStore(tmp_path)
        draft = store.create(document)
        reopened = store.get(draft.id)
        assert reopened is not None
        reopened.document.sync_layout()
        assert _cycle_issues(reopened.document)


class TestSearches:
    def _searched(self, field: str, mode: str = "constraint_search") -> Any:
        document = new_document()
        npc = document.entity("npc1")
        assert npc is not None
        # Nothing else searched, so a sweep would come from this entry alone.
        npc.spawn.mode = "fixed"
        npc.spawn.s.mode = "fixed"
        condition = document.assertions.pass_conditions[0].children[0]
        assert condition.type == "entity_lane_position"
        condition.searches[field] = LaneletChoice(
            mode=mode,  # type: ignore[arg-type]
            constraints=[ConstraintNode(type="is_junction")],
        )
        return document, condition

    def test_a_misspelt_search_is_an_error(self) -> None:
        document, condition = self._searched("lanelet")
        assert build_scenario_config(document).get("sweep") is None
        report = validate_document(document)
        (issue,) = [i for i in report.issues if ".searches." in i.path]
        assert issue.severity == "error"
        assert issue.path == "assertions.pass[0].children[0].searches.lanelet"
        assert issue.object_id == condition.id
        assert "'lanelet'" in issue.message and "lanelet_id" in issue.message

    def test_a_search_on_a_field_that_is_no_lanelet_is_an_error(self) -> None:
        document, _ = self._searched("s_min")
        (issue,) = [
            i for i in validate_document(document).issues if ".searches." in i.path
        ]
        assert issue.severity == "error"
        assert "s_min" in issue.message

    def test_a_derived_entry_is_an_error(self) -> None:
        document, _ = self._searched("lanelet", mode="derived")
        issues = [
            i for i in validate_document(document).issues if ".searches." in i.path
        ]
        assert [i.severity for i in issues] == ["error"]

    def test_a_pinned_entry_is_a_warning(self) -> None:
        document, _ = self._searched("lanelet", mode="fixed")
        issues = [
            i for i in validate_document(document).issues if ".searches." in i.path
        ]
        assert [i.severity for i in issues] == ["warning"]

    def test_the_searchable_field_is_still_accepted(self) -> None:
        document, _ = self._searched("lanelet_id")
        report = validate_document(document)
        assert not [i for i in report.issues if ".searches." in i.path]
        assert build_scenario_config(document).get("sweep") is not None

    def test_an_action_search_is_checked_too(self) -> None:
        document = new_document()
        action = document.actions[0]
        action.searches["no_such_field"] = LaneletChoice(
            mode="constraint_search",
            constraints=[ConstraintNode(type="is_junction")],
        )
        issues = [
            i for i in validate_document(document).issues if ".searches." in i.path
        ]
        assert [(i.severity, i.path) for i in issues] == [
            ("error", "actions[0].searches.no_such_field")
        ]


class TestColumnHint:
    @pytest.mark.parametrize(
        ("written", "read"),
        [("-1", 0), ("1000000000", MAX_COLUMN_HINT), ("abc", 0), ("3", 3)],
    )
    def test_a_stored_hint_is_clamped_and_the_draft_opens(
        self, tmp_path: Path, written: str, read: int
    ) -> None:
        document = new_document()
        action_id = next(iter(document.ui.nodes))
        raw = load_yaml(dump_yaml({"id": "d1", "document": document.to_yaml_dict()}))
        raw["document"]["ui"]["nodes"][action_id]["column_hint"] = load_yaml(written)
        (tmp_path / "d1.yaml").write_text(dump_yaml(raw), encoding="utf-8")
        draft = DraftStore(tmp_path).get("d1")
        assert draft is not None
        assert draft.document.ui.column_of(action_id) == read
        # The canvas reads it: neither an IndexError nor a billion lists.
        assert draft.document.step_count() <= MAX_COLUMN_HINT + 2
        for entity in draft.document.ordered_entities():
            draft.document.action_slots(entity.id)

    def test_set_column_is_clamped(self) -> None:
        document = new_document()
        action_id = next(iter(document.ui.nodes))
        document.ui.set_column(action_id, -5)
        assert document.ui.column_of(action_id) == 0
        document.ui.set_column(action_id, 10**12)
        assert document.ui.column_of(action_id) == MAX_COLUMN_HINT

    def test_a_clamped_hint_round_trips(self) -> None:
        document = new_document()
        action_id = next(iter(document.ui.nodes))
        text = dump_document_yaml(document).replace(
            "column_hint: 0", "column_hint: -1", 1
        )
        reread = ScenarioDocument.model_validate(load_yaml(text))
        again = ScenarioDocument.model_validate(load_yaml(dump_document_yaml(reread)))
        assert again.ui.column_of(action_id) == 0


class TestInitOnce:
    @pytest.mark.parametrize("key", ["phase", "timing"])
    def test_a_stored_once_false_on_an_init_action_reads_as_true(
        self, key: str
    ) -> None:
        """The editor offers no box to clear it, so reading it fixes it."""
        document = _document({"a_one": None})
        raw = document.to_yaml_dict()
        raw["actions"][0].pop("phase")
        raw["actions"][0].update({key: "init", "once": False})
        reread = ScenarioDocument.model_validate(load_yaml(dump_yaml(raw)))
        assert reread.actions[0].phase == "init"
        assert reread.actions[0].once
        assert validate_document(reread).ok

    def _init_action(self, once: bool) -> ScenarioDocument:
        document = _document({"a_one": None})
        document.actions[0].phase = "init"
        document.actions[0].once = once
        return document

    def test_once_false_on_an_init_action_is_an_error(self) -> None:
        document = self._init_action(once=False)
        issues = [
            i for i in validate_document(document).errors if i.path.endswith(".once")
        ]
        assert [(i.path, i.object_id) for i in issues] == [("actions[0].once", "a_one")]
        assert "initialization" in issues[0].message

    def test_once_true_on_an_init_action_is_fine(self) -> None:
        report = validate_document(self._init_action(once=True))
        assert not [i for i in report.issues if i.path.endswith(".once")]

    def test_the_editor_keeps_an_init_action_firing_once(self, tmp_path: Path) -> None:
        """Its inspector offers no checkbox there, so none is posted."""
        document = _document({"a_one": None})
        service = EditorService(DraftStore(tmp_path))
        service.update_action(document, "a_one", {"phase": "init"})
        assert document.actions[0].phase == "init"
        assert document.actions[0].once
        service.update_action(document, "a_one", {"phase": "pre_tick"})
        assert not document.actions[0].once
        service.update_action(document, "a_one", {"phase": "pre_tick", "once": "on"})
        assert document.actions[0].once

    def test_once_false_on_the_tick_loop_is_still_fine(self) -> None:
        document = _document({"a_one": None})
        document.actions[0].once = False
        report = validate_document(document)
        assert not [i for i in report.issues if i.path.endswith(".once")]
