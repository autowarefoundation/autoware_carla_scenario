"""A condition, an action or a constraint written without an id gets one by
its place in the document (#4139): one file reads the same -- the same ids,
``document_digest`` and condition labels -- every time, in every process."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from autoware_carla_scenario.authoring import models, package_upgrade
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.document_migrations import migrate_document
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    ConditionNode,
    ScenarioDocument,
    derived_object_id,
)
from autoware_carla_scenario.authoring.package_export import export_package
from autoware_carla_scenario.authoring.package_upgrade import upgrade_package
from autoware_carla_scenario.authoring.persistence import load_document
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.declarative import document_digest

from ._searched_starter import searched_cut_in

#: An export that needs no network (test_authoring_export's OFFLINE).
OFFLINE: dict[str, Any] = {
    "dev_mode": True,
    "lock": False,
    "verify": False,
    "run_tests": False,
}


def _strip_ids(value: Any) -> Any:
    """*value* with the id of every condition, action and constraint left out
    (each has a ``type``; an entity, which needs its id, has none)."""
    if isinstance(value, dict):
        return {
            key: _strip_ids(item)
            for key, item in value.items()
            if not (key == "id" and "type" in value)
        }
    if isinstance(value, list):
        return [_strip_ids(item) for item in value]
    return value


def _id_less() -> dict[str, Any]:
    """The starter, its NPC found by a constraint search, with no node ids."""
    data = _strip_ids(searched_cut_in().to_yaml_dict())
    data.pop("ui", None)
    return data


def _labels(document: ScenarioDocument) -> list[str]:
    compiled = compile_document(document)
    conditions = [*compiled.pass_conditions, *compiled.fail_conditions]
    conditions.extend(a.trigger for a in compiled.actions if a.trigger is not None)
    return [c.label for c in conditions]


def _ids(document: ScenarioDocument) -> list[str]:
    found = [a.id for a in document.actions]
    found.extend(n.id for root in document.condition_roots() for n in root.walk())
    found.extend(
        c.id
        for entity in document.entities
        for root in entity.spawn.constraints
        for c in root.walk()
    )
    return found


def test_the_fixture_has_id_less_nodes_of_every_kind() -> None:
    text = yaml.safe_dump(_id_less())
    data = yaml.safe_load(text)
    assert all("id" not in a for a in data["actions"])
    assert all("id" not in c for c in data["assertions"]["pass"])
    npc = next(e for e in data["entities"] if e["id"] == "npc1")
    assert npc["spawn"]["constraints"] and "id" not in npc["spawn"]["constraints"][0]


def test_one_file_reads_the_same_twice(tmp_path: Path) -> None:
    path = tmp_path / "document.yaml"
    path.write_text(yaml.safe_dump(_id_less()))
    first, second = load_document(path), load_document(path)
    assert _ids(first) == _ids(second)
    assert document_digest(first) == document_digest(second)
    assert _labels(first) == _labels(second)
    ids = _ids(first)
    assert len(ids) == len(set(ids))
    assert {i.split("_")[0] for i in ids} == {"a", "p", "c"}
    assert first.actions[0].id == derived_object_id("a", "actions[0]")
    assert first.assertions.fail_conditions[0].id == derived_object_id(
        "p", "assertions.fail_conditions[0]"
    )


def test_one_file_reads_the_same_in_another_process(tmp_path: Path) -> None:
    path = tmp_path / "document.yaml"
    path.write_text(yaml.safe_dump(_id_less()))
    script = (
        "import sys\n"
        "from autoware_carla_scenario.authoring.persistence import load_document\n"
        "from autoware_carla_scenario.declarative import document_digest\n"
        "print(document_digest(load_document(sys.argv[1])))\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": "random"}
    digests = {
        subprocess.run(
            [sys.executable, "-c", script, str(path)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        ).stdout.strip()
        for _ in range(2)
    }
    assert digests == {document_digest(load_document(path))}


def test_a_document_with_its_ids_is_read_as_it_is() -> None:
    data = searched_cut_in().to_yaml_dict()
    document = ScenarioDocument.model_validate(data)
    assert document.to_yaml_dict() == data
    assert _labels(document) == _labels(ScenarioDocument.model_validate(data))


def test_the_data_read_is_not_changed() -> None:
    data = _id_less()
    before = yaml.safe_dump(data)
    ScenarioDocument.model_validate(data)
    assert yaml.safe_dump(data) == before


def test_a_derived_id_is_never_one_the_document_has() -> None:
    data = _id_less()
    taken = derived_object_id("p", "assertions.fail_conditions[0]")
    # The pass condition is given, explicitly, the id the fail condition's
    # place would derive.
    data["assertions"]["pass"][0]["id"] = taken
    first = ScenarioDocument.model_validate(data)
    second = ScenarioDocument.model_validate(data)
    assert first.assertions.pass_conditions[0].id == taken
    fail_id = first.assertions.fail_conditions[0].id
    assert fail_id != taken
    assert fail_id == derived_object_id("p", "assertions.fail_conditions[0]", 1)
    assert fail_id == second.assertions.fail_conditions[0].id
    ids = _ids(first)
    assert len(ids) == len(set(ids))


def test_an_alias_and_a_field_name_derive_the_same_id() -> None:
    data = _id_less()
    by_name = {
        **data,
        "assertions": {
            "pass_conditions": data["assertions"]["pass"],
            "fail_conditions": data["assertions"]["fail"],
        },
    }
    assert _ids(ScenarioDocument.model_validate(by_name)) == _ids(
        ScenarioDocument.model_validate(data)
    )


def test_a_node_a_yaml_alias_puts_in_two_places_gets_two_ids() -> None:
    text = yaml.safe_dump(_id_less())
    data = yaml.safe_load(text)
    shared = {"type": "collision", "params": {}}
    data["assertions"]["fail"] = [shared, shared]
    document = ScenarioDocument.model_validate(data)
    first, second = document.assertions.fail_conditions
    assert first.id != second.id
    assert "id" not in shared


def test_a_node_built_in_code_keeps_its_id() -> None:
    action = ActionNode(type="lane_change", actor="npc1")
    collision = ConditionNode(type="collision")
    document = new_document()
    # Instances in the data read: a builder's nodes, not a file's.
    rebuilt = ScenarioDocument.model_validate(
        {
            "id": document.id,
            "map": document.map,
            "entities": document.entities,
            "actions": [action],
            "assertions": {"pass": [], "fail": [collision]},
        }
    )
    assert rebuilt.actions[0].id == action.id
    assert rebuilt.assertions.fail_conditions[0].id == collision.id


def test_upgrade_keeps_the_ids_a_load_gives(tmp_path: Path) -> None:
    package = export_package(new_document(), tmp_path / "exported", **OFFLINE).root
    path = package / "src/my_cut_in_scenario/document.yaml"
    data = _strip_ids(yaml.safe_load(path.read_text()))
    data.pop("ui", None)
    path.write_text(yaml.safe_dump(data))
    written = path.read_bytes()
    loaded = load_document(path)

    upgrade_package(package, **OFFLINE)

    # A current-format document is kept as written (#4142): its ids are
    # still the ones its places derive, the same on every read.
    assert path.read_bytes() == written
    upgraded = load_document(path)
    assert _ids(upgraded) == _ids(loaded)
    assert _labels(upgraded) == _labels(loaded)
    assert document_digest(upgraded) == document_digest(loaded)


def test_upgrade_writes_the_ids_into_a_document_it_migrates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = export_package(new_document(), tmp_path / "exported", **OFFLINE).root
    path = package / "src/my_cut_in_scenario/document.yaml"
    data = _strip_ids(yaml.safe_load(path.read_text()))
    data.pop("ui", None)
    path.write_text(yaml.safe_dump(data))
    # A format 2 that format 1 migrates to unchanged: there is no migration yet.
    monkeypatch.setattr(models, "DOCUMENT_FORMAT_VERSION", 2)
    monkeypatch.setattr(package_upgrade, "DOCUMENT_FORMAT_VERSION", 2)
    monkeypatch.setattr(
        models,
        "migrate_document",
        lambda data, target: migrate_document(data, target, {1: dict}),
    )
    loaded = load_document(path)

    upgrade_package(package, **OFFLINE)

    written = yaml.safe_load(path.read_text())
    assert [a["id"] for a in written["actions"]] == [a.id for a in loaded.actions]
    upgraded = load_document(path)
    assert _ids(upgraded) == _ids(loaded)
    assert _labels(upgraded) == _labels(loaded)
    assert document_digest(upgraded) == document_digest(loaded)


def test_migrate_to_an_output_writes_the_ids_in(tmp_path: Path) -> None:
    from autoware_carla_scenario.authoring.document_cli import main

    path = tmp_path / "document.yaml"
    path.write_text(yaml.safe_dump(_id_less()))
    loaded = load_document(path)
    before = path.read_bytes()

    # In place, a current-format document is left as written ...
    assert main(["migrate", str(path), "-i"]) == 0
    assert path.read_bytes() == before
    # ... and ``-o`` writes the ids its places derive into it.
    assert main(["migrate", str(path), "-o", str(path)]) == 0
    written = yaml.safe_load(path.read_text())
    assert [a["id"] for a in written["actions"]] == [a.id for a in loaded.actions]
    upgraded = load_document(path)
    assert _ids(upgraded) == _ids(loaded)
    assert _labels(upgraded) == _labels(loaded)
    assert document_digest(upgraded) == document_digest(loaded)


def _walks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every call of the walk that derives ids, by path, from now on."""
    calls: list[str] = []
    walk = models._walk_nodes

    def counted(value: Any, path: str, visit: Any) -> None:
        calls.append(path)
        walk(value, path, visit)

    monkeypatch.setattr(models, "_walk_nodes", counted)
    return calls


def _chain(depth: int, ids: bool) -> dict[str, Any]:
    """A document with one fail condition, *depth* ``not`` deep."""
    node: dict[str, Any] = {"type": "collision", "params": {}}
    for _ in range(depth):
        node = {"type": "not", "children": [node]}
    data = searched_cut_in().to_yaml_dict()
    data["assertions"]["fail"] = [node]
    return data if ids else _strip_ids(data)


def test_a_document_with_its_ids_is_not_walked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _walks(monkeypatch)
    data = ScenarioDocument.model_validate(_chain(60, ids=False)).to_yaml_dict()
    calls.clear()
    ScenarioDocument.model_validate(data)
    assert calls == []


def test_the_walk_is_linear_in_the_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _walks(monkeypatch)
    counts = []
    for depth in (10, 60):
        calls.clear()
        document = ScenarioDocument.model_validate(_chain(depth, ids=False))
        counts.append((len(_ids(document)), len(calls)))
    (shallow_nodes, shallow_calls), (deep_nodes, deep_calls) = counts
    # A node more is three calls more -- the node, its children, its
    # searches --, however deep it stands: linear in the nodes.
    assert deep_nodes - shallow_nodes == 50
    assert deep_calls - shallow_calls == 3 * 50


def test_an_assignment_derives_nothing_and_keeps_the_other_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = ScenarioDocument.model_validate(_id_less())
    entities, conditions = document.entities, document.assertions
    calls = _walks(monkeypatch)
    document.title = "Renamed"
    # A mapping, as the agent tools assign one.
    setattr(document, "actions", [{"type": "lane_change"}, *document.actions])
    assert calls == []
    assert document.entities is entities
    assert document.assertions is conditions
    # Random, as a node built in code: a new card is not one the file has.
    assert document.actions[0].id != derived_object_id("a", "actions[0]")
