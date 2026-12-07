"""The editor edits a document's parameters, its sweep and expressions.

Driven as a browser drives it: post the scenario inspector's forms, then check
the stored document and what came back (``docs/scenario_editor.md``,
"Parameters and the sweep").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.persistence import DraftStore
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.editor.app import create_app


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(
        create_app(draft_dir=tmp_path / "drafts", export_dir=tmp_path / "packages"),
        base_url="http://127.0.0.1",
    )


@pytest.fixture
def draft_id(client: TestClient) -> str:
    response = client.post(
        "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
    )
    return response.headers["location"].rsplit("/", 1)[-1]


def _stored(tmp_path: Path, draft_id: str) -> ScenarioDocument:
    draft = DraftStore(tmp_path / "drafts").get(draft_id)
    assert draft is not None
    return draft.document


def _parameters(*rows: dict[str, Any], op: str = "") -> dict[str, str]:
    form = {"parameters_form": "1", "parameters.__rows": str(len(rows))}
    for index, row in enumerate(rows):
        for key, value in row.items():
            form[f"parameters.{index}.{key}"] = str(value)
    if op:
        form["parameters.__op"] = op
    return form


_SPEED = {
    "name": "vut_speed_kmh",
    "default": "50",
    "unit": "km/h",
    "min": "10",
    "max": "80",
}
_OFFSET = {"name": "impact_location_pct", "default": "0", "unit": "%"}


def _declare(client: TestClient, draft_id: str) -> None:
    client.post(f"/draft/{draft_id}/scenario", data=_parameters(_SPEED, _OFFSET))


class TestTheParametersTable:
    def test_rows_are_added_edited_and_removed(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        client.post(f"/draft/{draft_id}/scenario", data=_parameters(op="add"))
        document = _stored(tmp_path, draft_id)
        assert len(document.parameters) == 1
        assert document.parameters[0].name == ""
        _declare(client, draft_id)
        document = _stored(tmp_path, draft_id)
        assert [p.name for p in document.parameters] == [
            "vut_speed_kmh",
            "impact_location_pct",
        ]
        assert document.parameters[0].max == 80.0 and document.parameters[1].min is None
        client.post(
            f"/draft/{draft_id}/scenario",
            data=_parameters(_SPEED, _OFFSET, op="delete:0"),
        )
        assert [p.name for p in _stored(tmp_path, draft_id).parameters] == [
            "impact_location_pct"
        ]

    def test_the_table_is_rendered_with_each_row(
        self, client: TestClient, draft_id: str
    ) -> None:
        _declare(client, draft_id)
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'name="parameters.__rows" value="2"' in body
        assert 'value="vut_speed_kmh"' in body
        assert 'name="parameters_form"' in body

    def test_a_blank_unit_and_description_are_stored_blank(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        """A blank optional text field stores its ``""`` default, not ``None``,
        which ``DocumentParameter``'s ``str`` fields refused (#2816)."""
        response = client.post(
            f"/draft/{draft_id}/scenario",
            data=_parameters(
                {"name": "v", "default": "3", "unit": "", "description": ""}
            ),
        )
        assert response.status_code == 200
        assert "valid string" not in response.text
        (parameter,) = _stored(tmp_path, draft_id).parameters
        assert (parameter.name, parameter.default) == ("v", 3.0)
        assert parameter.unit == "" and parameter.description == ""

    def test_a_word_in_a_number_is_refused_and_nothing_changes(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        response = client.post(
            f"/draft/{draft_id}/scenario",
            data=_parameters({**_SPEED, "default": "fast"}),
        )
        assert "Parameters" in response.text
        assert _stored(tmp_path, draft_id).parameters == []


def _sweep(**sections: list[dict[str, Any]]) -> dict[str, str]:
    form = {"sweep_form": "1"}
    for name in ("sweep_grid", "sweep_derived", "sweep_relations", "sweep_tags"):
        rows = sections.get(name, [])
        form[f"{name}.__rows"] = str(len(rows))
        for index, row in enumerate(rows):
            for key, value in row.items():
                form[f"{name}.{index}.{key}"] = str(value)
    return form


class TestTheSweepTables:
    def test_the_grid_relations_and_tags_are_stored(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare(client, draft_id)
        form = _sweep(
            sweep_grid=[
                {
                    "parameter": "vut_speed_kmh",
                    "kind": "values",
                    "values": "10, 20, 30",
                },
                {
                    "parameter": "impact_location_pct",
                    "kind": "uniform",
                    "low": "-25",
                    "high": "25",
                },
            ],
            sweep_relations=[{"condition": "vut_speed_kmh >= 20"}],
            sweep_tags=[{"tag": "standard", "condition": "impact_location_pct >= 0"}],
        )
        form["sweep_samples"] = "2"
        client.post(f"/draft/{draft_id}/scenario", data=form)
        sweep = _stored(tmp_path, draft_id).sweep
        assert sweep is not None
        assert sweep.constraints == {
            "vut_speed_kmh": [{"type": "values", "values": [10.0, 20.0, 30.0]}],
            "impact_location_pct": [{"type": "uniform", "low": -25.0, "high": 25.0}],
        }
        assert sweep.relations == ["vut_speed_kmh >= 20"]
        assert sweep.tags == {"standard": "impact_location_pct >= 0"}
        assert sweep.samples == 2
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'value="10, 20, 30"' in body
        assert 'name="sweep_grid.__rows" value="2"' in body

    def test_a_derived_row_is_stored_by_its_parameter(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare(client, draft_id)
        client.post(
            f"/draft/{draft_id}/scenario",
            data=_sweep(
                sweep_derived=[
                    {
                        "parameter": "impact_location_pct",
                        "expression": "vut_speed_kmh / 2",
                    }
                ]
            ),
        )
        sweep = _stored(tmp_path, draft_id).sweep
        assert sweep is not None and sweep.derived == {
            "impact_location_pct": "vut_speed_kmh / 2"
        }

    def test_empty_tables_remove_the_sweep(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare(client, draft_id)
        client.post(
            f"/draft/{draft_id}/scenario",
            data=_sweep(sweep_relations=[{"condition": "vut_speed_kmh > 1"}]),
        )
        client.post(f"/draft/{draft_id}/scenario", data=_sweep())
        assert _stored(tmp_path, draft_id).sweep is None

    def test_a_word_among_the_values_is_refused(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare(client, draft_id)
        response = client.post(
            f"/draft/{draft_id}/scenario",
            data=_sweep(
                sweep_grid=[
                    {"parameter": "vut_speed_kmh", "kind": "values", "values": "10, x"}
                ]
            ),
        )
        assert "Values row 1" in response.text
        assert _stored(tmp_path, draft_id).sweep is None

    @pytest.mark.parametrize(
        "table, rows, message",
        [
            (
                "sweep_tags",
                [
                    {"tag": "fast", "condition": "vut_speed_kmh > 30"},
                    {"tag": "fast", "condition": "vut_speed_kmh > 40"},
                ],
                "Tags rows 1 and 2 both name the tag &#39;fast&#39;",
            ),
            (
                "sweep_derived",
                [
                    {"parameter": "impact_location_pct", "expression": "1"},
                    {"parameter": "impact_location_pct", "expression": "2"},
                ],
                "Derived rows 1 and 2 both name the parameter",
            ),
            (
                "sweep_grid",
                [
                    {"parameter": "vut_speed_kmh", "kind": "values", "values": "10"},
                    {"parameter": "vut_speed_kmh", "kind": "values", "values": "20"},
                ],
                "Values rows 1 and 2 both name the parameter",
            ),
        ],
    )
    def test_two_rows_naming_the_same_key_are_refused(
        self,
        client: TestClient,
        draft_id: str,
        tmp_path: Path,
        table: str,
        rows: list[dict[str, Any]],
        message: str,
    ) -> None:
        """The sweep keeps one of each: the second row would replace the
        first without a word (#2877)."""
        _declare(client, draft_id)
        response = client.post(
            f"/draft/{draft_id}/scenario", data=_sweep(**{table: rows})
        )
        assert message in response.text
        assert _stored(tmp_path, draft_id).sweep is None

    def test_adding_a_row_beside_one_naming_no_tag_keeps_it(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        """Add row appends a row naming no tag: beside a half-filled one it
        is refused rather than wiping the row's condition (#2877)."""
        _declare(client, draft_id)
        written = [{"tag": "", "condition": "vut_speed_kmh > 30"}]
        client.post(f"/draft/{draft_id}/scenario", data=_sweep(sweep_tags=written))
        sweep = _stored(tmp_path, draft_id).sweep
        assert sweep is not None and sweep.tags == {"": "vut_speed_kmh > 30"}
        form = _sweep(sweep_tags=written)
        form["sweep_tags.__op"] = "add"
        response = client.post(f"/draft/{draft_id}/scenario", data=form)
        assert (
            "Tags rows 1 and 2 both name no tag: name the tag of each row"
            in response.text
        )
        sweep = _stored(tmp_path, draft_id).sweep
        assert sweep is not None and sweep.tags == {"": "vut_speed_kmh > 30"}

    def test_a_sweep_naming_no_parameter_is_reported_by_the_validator(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare(client, draft_id)
        client.post(
            f"/draft/{draft_id}/scenario",
            data=_sweep(sweep_relations=[{"condition": "ghost > 1"}]),
        )
        report = validate_document(_stored(tmp_path, draft_id))
        assert any(
            i.path == "sweep.relations[0]" and "'ghost'" in i.message
            for i in report.errors
        )


class TestExpressionsInNumberFields:
    def test_the_timeout_and_initial_speed_take_an_expression(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare(client, draft_id)
        client.post(
            f"/draft/{draft_id}/scenario",
            data={"timeout_seconds": "${600 / vut_speed_kmh}"},
        )
        client.post(
            f"/draft/{draft_id}/entity/ego",
            data={"initial_speed_kmh": "${vut_speed_kmh}"},
        )
        document = _stored(tmp_path, draft_id)
        assert document.timeout_seconds == "${600 / vut_speed_kmh}"
        assert document.entity("ego").initial_speed_kmh == "${vut_speed_kmh}"  # type: ignore[union-attr]
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'inputmode="decimal" name="timeout_seconds"' in body
        assert 'value="${600 / vut_speed_kmh}"' in body

    def test_a_card_number_takes_an_expression(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare(client, draft_id)
        document = _stored(tmp_path, draft_id)
        action = next(a for a in document.actions if a.type == "lane_change")
        client.post(
            f"/draft/{draft_id}/action/{action.id}",
            data={"lane_change_length_m": "${vut_speed_kmh / 2}"},
        )
        stored = _stored(tmp_path, draft_id).action(action.id)
        assert stored is not None
        assert stored.params["lane_change_length_m"] == "${vut_speed_kmh / 2}"
        body = client.get(f"/draft/{draft_id}/inspector/{action.id}").text
        assert 'value="${vut_speed_kmh / 2}"' in body
        report = validate_document(_stored(tmp_path, draft_id))
        assert not [i for i in report.errors if "lane_change_length_m" in i.path]

    def test_without_parameters_a_number_field_stays_a_number_input(
        self, client: TestClient, draft_id: str
    ) -> None:
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'type="number" step="any" name="timeout_seconds"' in body


class TestAnExpressionOutlivesItsParameters:
    """An expression stays a text input, and stays stored, once the document
    has no parameters left: a number input would show it blank, and the next
    post of its form would store the blank (0.0, or nothing)."""

    @staticmethod
    def _drop_parameters(client: TestClient, draft_id: str, tmp_path: Path) -> None:
        client.post(f"/draft/{draft_id}/scenario", data=_parameters())
        assert not _stored(tmp_path, draft_id).parameters

    def test_the_timeout(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare(client, draft_id)
        client.post(
            f"/draft/{draft_id}/scenario",
            data={"timeout_seconds": "${600 / vut_speed_kmh}"},
        )
        self._drop_parameters(client, draft_id, tmp_path)
        body = client.get(f"/draft/{draft_id}/inspector/scenario").text
        assert 'inputmode="decimal" name="timeout_seconds"' in body
        assert 'value="${600 / vut_speed_kmh}"' in body
        # Editing the title posts the timeout as the form holds it ...
        client.post(
            f"/draft/{draft_id}/scenario",
            data={"title": "Renamed", "timeout_seconds": "${600 / vut_speed_kmh}"},
        )
        document = _stored(tmp_path, draft_id)
        assert document.title == "Renamed"
        assert document.timeout_seconds == "${600 / vut_speed_kmh}"
        # ... and a blank one, as a number input showed it, keeps it too.
        client.post(
            f"/draft/{draft_id}/scenario",
            data={"title": "Again", "timeout_seconds": ""},
        )
        document = _stored(tmp_path, draft_id)
        assert document.title == "Again"
        assert document.timeout_seconds == "${600 / vut_speed_kmh}"

    def test_the_initial_speed(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare(client, draft_id)
        client.post(
            f"/draft/{draft_id}/entity/ego",
            data={"initial_speed_kmh": "${vut_speed_kmh}"},
        )
        self._drop_parameters(client, draft_id, tmp_path)
        body = client.get(f"/draft/{draft_id}/inspector/ego").text
        assert 'inputmode="decimal" name="initial_speed_kmh"' in body
        assert 'value="${vut_speed_kmh}"' in body
        client.post(f"/draft/{draft_id}/entity/ego", data={"initial_speed_kmh": ""})
        entity = _stored(tmp_path, draft_id).entity("ego")
        assert entity is not None
        assert entity.initial_speed_kmh == "${vut_speed_kmh}"

    def test_a_card_number(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare(client, draft_id)
        document = _stored(tmp_path, draft_id)
        action = next(a for a in document.actions if a.type == "lane_change")
        client.post(
            f"/draft/{draft_id}/action/{action.id}",
            data={"lane_change_length_m": "${vut_speed_kmh / 2}"},
        )
        self._drop_parameters(client, draft_id, tmp_path)
        body = client.get(f"/draft/{draft_id}/inspector/{action.id}").text
        assert (
            '<input type="text" inputmode="decimal" name="lane_change_length_m"' in body
        )
        assert 'value="${vut_speed_kmh / 2}"' in body
        # A plain number field of the same card stays a number input.
        assert 'type="number"' in body
        client.post(
            f"/draft/{draft_id}/action/{action.id}",
            data={"lane_change_length_m": "${vut_speed_kmh / 2}"},
        )
        stored = _stored(tmp_path, draft_id).action(action.id)
        assert stored is not None
        assert stored.params["lane_change_length_m"] == "${vut_speed_kmh / 2}"
