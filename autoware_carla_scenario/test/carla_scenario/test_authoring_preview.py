"""The Scenario Editor's preview run (``authoring/preview.py``, #3570).

The browser runs it on Pyodide (``server.backend=in_process``); here it runs
on mini-carla, as CI's comparison of the two does.
"""

from __future__ import annotations

import json
import logging
import logging.config
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from autoware_carla_scenario import registry
from autoware_carla_scenario.authoring import preview
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.persistence import dump_document_yaml
from autoware_carla_scenario.authoring.models import (
    DocumentParameter,
    Entity,
    ScenarioDocument,
    SpecifiedVehicle,
)
from autoware_carla_scenario.authoring.road_user_bounds import bounds_of_document
from autoware_carla_scenario.authoring.starter import new_document as starter_document
from autoware_carla_scenario.carla_release import CARLA_REF_ENV, MINI_CARLA_CLIENT_REF
from autoware_carla_scenario.examples.run import client_environment
from autoware_carla_scenario.hydra_override import quote_value

REPO = Path(__file__).resolve().parents[3]

#: A made-up ego's turning radius, m (no vehicle's), for numbers the tests
#: can check by hand: the starter's ego is the vehicle it runs as.
MADE_UP_TURNING_RADIUS_M = 5.0


def new_document() -> ScenarioDocument:
    """The editor's starter, its ego the made-up vehicle turning no tighter
    than :data:`MADE_UP_TURNING_RADIUS_M`."""
    doc = starter_document()
    ego = doc.ego
    assert ego is not None
    ego.specified_vehicle = SpecifiedVehicle(
        length_m=3.8, width_m=1.8, minimum_turning_radius_m=MADE_UP_TURNING_RADIUS_M
    )
    return doc


def test_the_run_drives_the_ego_with_the_stl_driver_and_records_it(
    tmp_path: Path,
) -> None:
    doc = new_document()
    overrides = preview.preview_overrides(
        doc,
        tmp_path,
        backend="in_process",
        xodr_path="/maps/a.xodr",
        lanelet2_path="/maps/a.osm",
        extra=["seed=3"],
    )
    assert overrides[0] == f"scenario={doc.id}"
    assert "server.backend=in_process" in overrides
    assert "ego.entity=carla_driver" in overrides
    assert f"driver.policy={preview.PREVIEW_POLICY}" in overrides
    assert "driver.transport=direct" in overrides
    assert "driver.cameras=[]" in overrides
    # The STL driver sees the other road users through the renderer data.
    assert not any(o.startswith("driver.send_renderer_data") for o in overrides)
    assert "rerun.enabled=true" in overrides
    assert f"hydra.run.dir={quote_value(str(tmp_path))}" in overrides
    assert overrides[-3:] == [
        "map.xodr_path=/maps/a.xodr",
        "map.lanelet2_path=/maps/a.osm",
        "seed=3",
    ]


def _override_values(overrides: list[str]) -> dict[str, Any]:
    """What the config Hydra composes holds for each of *overrides*: its key
    and its value, as Hydra parses it and OmegaConf resolves it."""
    from hydra.core.override_parser.overrides_parser import (  # noqa: PLC0415
        OverridesParser,
    )
    from omegaconf import OmegaConf  # noqa: PLC0415

    parsed = OverridesParser.create().parse_overrides(overrides)
    values: dict[str, Any] = {}
    for o in parsed:
        cfg = OmegaConf.create({"value": None})
        OmegaConf.update(cfg, "value", o.value(), merge=True)
        values[o.key_or_group] = cfg.value  # resolved as it is read
    return values


#: Directory and file names to pass through Hydra's override grammar: all but
#: the space break the parse unquoted, or (the comma) make the value a sweep
#: (#3663); the space, which Hydra takes as it is, checks quoting keeps it.
AWKWARD_NAMES = ["O'Neil", "a,b", "x=y", "a#b", "Map (copy)", "two words", "~me"]

#: Names holding a `${`, which OmegaConf would interpolate: escaped in a map
#: path, refused in the run directory (#3665).
INTERPOLATION_NAMES = ["${oc.env:HOME}", "a\\${b", "$${x}", "${", "/${now:%H}"]


@pytest.mark.parametrize("name", AWKWARD_NAMES)
def test_the_run_directory_and_map_paths_reach_hydra_as_they_are(
    tmp_path: Path, name: str
) -> None:
    run_dir = tmp_path / name / "run"
    xodr = f"/maps/{name}/a.xodr"
    osm = f"/maps/{name}/a.osm"
    values = _override_values(
        preview.preview_overrides(
            new_document(),
            run_dir,
            backend="mini_carla",
            xodr_path=xodr,
            lanelet2_path=osm,
        )
    )
    assert values["hydra.run.dir"] == str(run_dir)
    assert values["map.xodr_path"] == xodr
    assert values["map.lanelet2_path"] == osm


@pytest.mark.parametrize("name", INTERPOLATION_NAMES)
def test_a_map_path_holding_an_interpolation_reaches_the_config_as_it_is(
    tmp_path: Path, name: str
) -> None:
    xodr = f"/maps/{name}/a.xodr"
    osm = f"/maps/{name}/a.osm"
    values = _override_values(
        preview.preview_overrides(
            new_document(),
            tmp_path / "run",
            backend="mini_carla",
            xodr_path=xodr,
            lanelet2_path=osm,
        )
    )
    assert values["map.xodr_path"] == xodr
    assert values["map.lanelet2_path"] == osm


@pytest.mark.parametrize("name", INTERPOLATION_NAMES)
def test_a_run_directory_holding_an_interpolation_is_refused(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Hydra re-reads the resolved run directory as hydra.runtime.output_dir,
    # interpolating the `${` again whatever the quoting (#3665).
    from autoware_carla_scenario.hydra_override import (  # noqa: PLC0415
        OutputDirRefused,
    )

    def no_run(argv: list[str]) -> int:
        raise AssertionError("refused before the run")

    monkeypatch.setattr(preview, "_run_scenario", no_run)
    out = tmp_path / "x" / name.lstrip("/")
    with pytest.raises(OutputDirRefused, match=r"holds '\$\{'"):
        preview.preview_overrides(new_document(), out / "run", backend="mini_carla")
    with pytest.raises(OutputDirRefused, match="choose a directory without one"):
        preview.run_preview(new_document(), out)
    # Nothing written: not the directory, nor its conf/ or run/.
    assert list(tmp_path.iterdir()) == []


def test_the_command_refuses_a_run_directory_holding_an_interpolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doc = tmp_path / "doc.yaml"
    doc.write_text(dump_document_yaml(new_document()), encoding="utf-8")
    monkeypatch.setattr(preview, "_run_scenario", lambda argv: 0)
    out = tmp_path / "${oc.env:HOME}"
    assert preview.main([str(doc), "-o", str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "holds '${'" in captured.err
    assert [p.name for p in tmp_path.iterdir()] == ["doc.yaml"]


def test_a_preview_into_a_directory_named_awkwardly_gets_past_hydra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hydra.core.hydra_config import HydraConfig  # noqa: PLC0415

    from autoware_carla_scenario.examples import run  # noqa: PLC0415

    seen: dict[str, Any] = {}

    def fake_case(cfg: Any, marker_dir: Optional[Path]) -> None:
        hydra = HydraConfig.get()
        seen["run_dir"] = hydra.run.dir
        # Where the run writes: examples/run.py's outputs, .hydra, run.log.
        seen["output_dir"] = hydra.runtime.output_dir
        seen["xodr"] = cfg.map.xodr_path
        seen["osm"] = cfg.map.lanelet2_path

    # Hydra parses the overrides and composes the config; the case, which
    # would start mini-carla, is skipped.
    monkeypatch.setattr(run, "_hydra_case", fake_case)
    tmp_path = tmp_path.resolve()
    out = tmp_path / "O'Neil, (copy) #1 x=y"
    # A map path's `${` is escaped, and reaches the config as it is (#3665).
    xodr = str(tmp_path / "Map (copy)" / "a#b ${oc.env:HOME}.xodr")
    osm = str(tmp_path / "x=y" / "a\\${b.osm")
    doc = new_document()
    # Hydra's logging, configured with dictConfig, replaces the root logger's
    # handlers (a console handler, a file handler open on run.log, level
    # INFO) and closes every live handler, pytest's --log-file one too. It is
    # left on, so the run.log handler checks the output directory, and what
    # the run changes is put back after it, or the tests after this one on
    # the worker would log through it.
    root = logging.getLogger()
    saved = (list(root.handlers), root.level)
    try:
        result = preview.run_preview(
            doc,
            out,
            xodr_path=xodr,
            lanelet2_path=osm,
        )
    finally:
        registry.unregister_scenario(doc.id)
        registry.unregister_conf_dir(out / "conf")
        for handler in list(root.handlers):
            if handler not in saved[0]:
                root.removeHandler(handler)
                handler.close()
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])
    assert (root.handlers, root.level) == saved
    assert result.exit_status == 0
    assert seen == {
        "run_dir": str(out / "run"),
        "output_dir": str(out / "run"),
        "xodr": xodr,
        "osm": osm,
    }
    assert (out / "run" / ".hydra" / "config.yaml").is_file()
    # Nothing written anywhere else under tmp_path: no directory named by an
    # interpolation the run resolved.
    assert sorted(p.name for p in tmp_path.iterdir()) == [out.name]


def test_the_driver_turns_the_ego_no_tighter_than_its_specification() -> None:
    """The radius is the outer front wheel's; the driver's bound the rear
    axle's centre's path. Made-up numbers: R 5.0 m, L 2.6 m, T 1.5 m."""
    doc = new_document()
    settings = preview.preview_policy_settings(doc)
    assert settings["config"]["limits"] == {"max_curvature_per_m": 1.0 / 5.0}
    vehicle = doc.ego.specified_vehicle  # type: ignore[union-attr]
    assert vehicle is not None
    vehicle.wheelbase_m, vehicle.wheel_tread_m = 2.6, 1.5
    curvature = preview.preview_policy_settings(doc)["config"]["limits"][
        "max_curvature_per_m"
    ]
    assert curvature == pytest.approx(1.0 / ((5.0**2 - 2.6**2) ** 0.5 - 0.75))
    # A radius no circle of the rear axle's fits is no turning radius.
    vehicle.wheelbase_m, vehicle.wheel_tread_m = 4.9, 3.0
    with pytest.raises(preview.NoEgoTurning, match="turns no circle"):
        preview.preview_policy_settings(doc)


def test_the_starter_gives_its_ego_and_its_vehicle_what_the_driver_needs() -> None:
    """The starter previews as it is: its ego the vehicle it runs as, and
    NPC1's bounds the document's parameters."""
    settings = preview.preview_policy_settings(starter_document())["config"]
    # The rear axle's circle, wheelbase / tan(lock), back from the radius.
    assert settings["limits"]["max_curvature_per_m"] == pytest.approx(
        math.tan(math.radians(70.0)) / 2.996
    )
    assert settings["road_users"] == {
        "vehicle_lateral_speed_max_mps": 1.8,
        "vehicle_lateral_accel_max_mps2": 1.6,
        "vehicle_decel_max_mps2": 9.81,
    }


def test_a_document_lacking_a_road_users_bound_is_refused_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = new_document()
    doc.parameters = [p for p in doc.parameters if p.name != "vehicle_decel_max_mps2"]

    def no_run(argv: list[str]) -> int:
        raise AssertionError("the run must not start")

    monkeypatch.setattr(preview, "_run_scenario", no_run)
    with pytest.raises(preview.NoRoadUserBounds, match="bound for vehicle"):
        preview.run_preview(doc, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "unset",
    [
        ("vehicle_decel_max_mps2", "max"),
        ("vehicle_lateral_speed_max_mps", "max"),
    ],
)
def test_a_bound_with_no_end_is_absent_and_refused(unset: tuple[str, str]) -> None:
    """``max: null`` is no bound, as a missing parameter is (#4489): the
    braking one alone, or both lateral ones, and the preview refuses."""
    doc = new_document()
    names = [unset[0]]
    if unset[0] == "vehicle_lateral_speed_max_mps":
        names.append("vehicle_lateral_accel_max_mps2")
    for param in doc.parameters:
        if param.name in names:
            setattr(param, unset[1], None)
    with pytest.raises(preview.NoRoadUserBounds, match="bound for vehicle"):
        preview.preview_policy_settings(doc)


def test_a_lateral_decel_with_no_min_is_absent() -> None:
    """``<kind>_lateral_decel_mps2`` with ``min: null`` gives no bound
    (#4489): it may be left out, so the preview goes on without it."""
    doc = new_document()
    doc.parameters.append(
        DocumentParameter(name="vehicle_lateral_decel_mps2", default=1.0, max=2.0)
    )
    assert doc.parameters[-1].min is None
    road_users = preview.preview_policy_settings(doc)["config"]["road_users"]
    assert "vehicle_lateral_decel_mps2" not in road_users
    assert road_users["vehicle_decel_max_mps2"] == 9.81


def test_a_disabled_road_user_asks_for_no_bound() -> None:
    """A pedestrian with ``enabled: false`` never spawns (compile_document
    leaves it out), so the preview asks for no pedestrian bound."""
    doc = new_document()
    doc.entities.append(
        Entity.model_validate(
            {
                "id": "walker",
                "kind": "pedestrian",
                "enabled": False,
                "spawn": {"lanelet_id": 184, "s": {"value": 10.0}},
            }
        )
    )
    compiled = compile_document(doc)
    assert compiled.disabled_entities == ("walker",)
    assert [npc.id for npc in compiled.npcs] == ["npc1"]
    settings = preview.preview_policy_settings(doc)["config"]
    assert not any(key.startswith("pedestrian_") for key in settings["road_users"])
    # Enabled, it is a road user the document gives no bound for.
    doc.entities[-1].enabled = True
    with pytest.raises(preview.NoRoadUserBounds, match="bound for pedestrian"):
        preview.preview_policy_settings(doc)


def test_a_card_left_out_lists_no_longitudinal_value() -> None:
    """A braking value of an action with ``enabled: false``, or of an
    action of an entity so, is not listed: neither is compiled."""
    doc = {
        "entities": [
            {"id": "a", "kind": "vehicle"},
            {"id": "b", "kind": "vehicle", "enabled": False},
        ],
        "actions": [
            {"id": "kept", "actor": "a", "params": {"max_deceleration_mps2": 3}},
            {
                "id": "off",
                "actor": "a",
                "enabled": False,
                "params": {"max_deceleration_mps2": 4},
            },
            {"id": "of_b", "actor": "b", "params": {"max_deceleration_mps2": 5}},
            {
                "id": "maybe",
                "actor": "a",
                "enabled": "${on}",
                "params": {"max_deceleration_mps2": 6},
            },
        ],
    }
    listed = bounds_of_document(doc)["longitudinal"]
    assert [entry["action"] for entry in listed] == ["kept", "maybe"]


@pytest.mark.parametrize("given", ["no_vehicle", "no_radius", "no_ego"])
def test_a_document_whose_ego_gives_no_turning_is_refused_before_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    given: str,
) -> None:
    doc = starter_document()
    ego = doc.ego
    assert ego is not None
    if given == "no_vehicle":
        ego.specified_vehicle = None
    if given == "no_radius":
        ego.specified_vehicle = SpecifiedVehicle(length_m=3.8, width_m=1.8)
    if given == "no_ego":
        doc.entities = [e for e in doc.entities if e.kind != "ego"]
    expected = {
        "no_vehicle": "has no specified_vehicle",
        "no_radius": "with no minimum_turning_radius_m",
        "no_ego": "no ego entity",
    }[given]

    def no_run(argv: list[str]) -> int:
        raise AssertionError("the run must not start")

    monkeypatch.setattr(preview, "_run_scenario", no_run)
    with pytest.raises(preview.NoEgoTurning, match=expected):
        preview.run_preview(doc, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    if given == "no_ego":
        return  # no document the command reads has no ego
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(doc), encoding="utf-8")
    assert preview.main([str(doc_path), "-o", str(tmp_path / "out")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Error: ") and expected in captured.err
    assert "max_curvature_per_m" in captured.err
    assert not (tmp_path / "out").exists()


def test_the_run_gives_the_driver_the_egos_turning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.driver.egodriver_client import (  # noqa: PLC0415
        policy_settings,
    )

    seen: dict[str, str] = {}

    def fake_run(argv: list[str]) -> int:
        seen.update(_override_values(argv))
        return 1

    monkeypatch.setattr(preview, "_run_scenario", fake_run)
    doc = new_document()
    try:
        preview.run_preview(doc, tmp_path / "out")
    finally:
        registry.unregister_scenario(doc.id)
        registry.unregister_conf_dir(tmp_path / "out" / "conf")
    path = seen["driver.policy_settings"]
    assert Path(path) == (tmp_path / "out" / "conf" / preview.POLICY_SETTINGS).resolve()
    settings = policy_settings(path)
    assert settings == preview.preview_policy_settings(doc)
    stl_policy = pytest.importorskip("stl_driver.policy")
    policy = stl_policy.EgoPolicy(**settings)
    assert policy.config.limits.max_curvature_per_m == pytest.approx(0.2)
    # The steering is the run's vehicle's, lent as the session starts: none
    # in the settings.
    assert policy.config.steering.missing()


def test_the_policy_is_the_stl_drivers() -> None:
    module, _, name = preview.PREVIEW_POLICY.partition(":")
    pytest.importorskip(module)
    assert hasattr(sys.modules[module], name)


def test_the_document_is_registered_as_an_exported_package_registers_it(
    tmp_path: Path,
) -> None:
    doc = new_document()
    try:
        preview._register(doc, tmp_path / "conf")
        assert (tmp_path / "conf" / "scenario" / f"{doc.id}.yaml").is_file()
        assert registry.get_scenario_builder(doc.id) is not None
        assert registry.get_scenario_document(doc.id) == doc
    finally:
        registry.unregister_scenario(doc.id)
        registry.unregister_conf_dir(tmp_path / "conf")


@pytest.mark.parametrize(
    "named",
    [
        {"group": "no_package_ships_this"},
        {"directory": "/home/someone/maps/mine"},
        {"source": "git+https://example.com/maps.git@main#mine"},
    ],
)
def test_a_map_only_the_given_files_have_is_run_on_the_files(
    tmp_path: Path, named: dict[str, str]
) -> None:
    doc = new_document()
    doc.map = doc.map.model_copy(
        update={**named, "name": "Mine", "no_3d_model_lanelet_ids": [7]}
    )
    before = doc.model_copy(deep=True)
    given = preview._on_given_files(doc, "/m/map.xodr", "/m/map.osm")
    assert doc == before
    group = f"{doc.id}_map"
    assert f"map={group}" in preview.preview_overrides(
        given, tmp_path, backend="in_process"
    )
    try:
        preview._register(given, tmp_path / "conf")
        text = (tmp_path / "conf" / "map" / f"{group}.yaml").read_text("utf-8")
        assert yaml.safe_load(text)["map"] == {
            "name": "Mine",
            "source": None,
            "directory": "/m/map.osm",
            "lanelet2_path": "/m/map.osm",
            "xodr_path": "/m/map.xodr",
            "projector_type": None,
            "overwrite_xodr": False,
            "generate_xodr": False,
            "no_3d_model_lanelet_ids": [7],
        }
    finally:
        registry.unregister_scenario(doc.id)
        registry.unregister_conf_dir(tmp_path / "conf")


def test_the_documents_map_stands_when_it_is_here_or_a_file_is_missing() -> None:
    doc = new_document()
    assert preview._on_given_files(doc, "/m/map.xodr", "/m/map.osm") is doc
    doc.map.group = "no_package_ships_this"
    assert preview._on_given_files(doc, None, "/m/map.osm") is doc
    assert preview._on_given_files(doc, "/m/map.xodr", None) is doc


def test_the_outputs_are_read_from_the_run_directory(tmp_path: Path) -> None:
    (tmp_path / "S.rrd").write_bytes(b"RRD")
    (tmp_path / "S.trajectory.jsonl").write_text("{}\n")
    (tmp_path / "S_result.json").write_text(
        json.dumps({"passed": True, "message": "ok", "condition_statuses": []})
    )
    result = preview._outputs(tmp_path, 0)
    assert result.recording == str(tmp_path / "S.rrd")
    assert result.trajectory == str(tmp_path / "S.trajectory.jsonl")
    assert result.result == {"passed": True, "message": "ok", "condition_statuses": []}
    assert result.files == ["S.rrd", "S.trajectory.jsonl", "S_result.json"]
    assert json.loads(result.to_json())["exit_status"] == 0


def test_a_run_that_wrote_nothing_has_no_result(tmp_path: Path) -> None:
    result = preview._outputs(tmp_path, 1)
    assert (result.recording, result.trajectory, result.result) == (None, None, None)


@pytest.mark.parametrize(("result", "status"), [({"passed": False}, 0), (None, 1)])
def test_the_command_selects_mini_carlas_client_and_fails_without_a_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    result: Optional[dict[str, Any]],
    status: int,
) -> None:
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(new_document()), encoding="utf-8")
    # What importing the package selects (carla_release.select_default_client).
    monkeypatch.setenv(CARLA_REF_ENV, "1.0")
    monkeypatch.delitem(sys.modules, "typesafe_carla.carla", raising=False)
    seen: dict[str, Optional[str]] = {}

    def fake_run(*args: object, **kwargs: object) -> preview.PreviewResult:
        seen["ref"] = os.environ.get(CARLA_REF_ENV)
        return preview.PreviewResult(str(tmp_path), None, None, result, 0, [])

    # main() sets the run directory up (_prepare), then runs (_run).
    monkeypatch.setattr(preview, "_prepare", lambda document, run_dir: run_dir)
    monkeypatch.setattr(preview, "_run", fake_run)
    assert preview.main([str(doc_path), "-o", str(tmp_path / "run")]) == status
    assert seen["ref"] == MINI_CARLA_CLIENT_REF


def test_the_command_takes_overrides_after_the_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(new_document()), encoding="utf-8")
    seen: list[object] = []

    def fake_run(*args: object, **kwargs: object) -> preview.PreviewResult:
        seen.extend([*args, *kwargs.values()])
        return preview.PreviewResult(str(tmp_path), None, None, {"passed": True}, 0, [])

    monkeypatch.setattr(preview, "_prepare", lambda document, run_dir: run_dir)
    monkeypatch.setattr(preview, "_run", fake_run)
    command = [str(doc_path), "-o", str(tmp_path / "run"), "--backend", "mini_carla"]
    assert preview.main([*command, "ego.entity=autopilot"]) == 0
    assert ["ego.entity=autopilot"] in [list(a) for a in seen if isinstance(a, list)]


def _run_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[preview.PreviewResult, preview.PreviewResult]:
    """Two previews into one directory: the first writes outputs, the second
    (a run that failed before running, as on a RunConfigError) none."""
    doc = new_document()
    runs: list[bool] = [True, False]

    def fake_run(argv: list[str]) -> int:
        run_dir = Path(_override_values(argv)["hydra.run.dir"])
        if not runs.pop(0):
            return 1
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "S.rrd").write_bytes(b"RRD")
        (run_dir / "S.trajectory.jsonl").write_text("{}\n")
        (run_dir / "S_result.json").write_text(json.dumps({"passed": True}))
        return 0

    monkeypatch.setattr(preview, "_run_scenario", fake_run)
    try:
        first = preview.run_preview(doc, tmp_path / "out")
        second = preview.run_preview(doc, tmp_path / "out")
    finally:
        registry.unregister_scenario(doc.id)
        registry.unregister_conf_dir(tmp_path / "out" / "conf")
    return first, second


def test_a_preview_reports_only_what_its_own_run_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _run_twice(tmp_path, monkeypatch)
    assert first.result == {"passed": True}
    assert first.recording is not None
    assert (second.result, second.recording, second.trajectory) == (None, None, None)
    assert second.files == []
    assert second.exit_status == 1


def _refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_run(argv: list[str]) -> int:
        raise AssertionError("the run must not start")

    monkeypatch.setattr(preview, "_run_scenario", no_run)
    with pytest.raises(preview.RunDirectoryRefused, match="not a previous preview"):
        preview.run_preview(new_document(), tmp_path / "out")
    assert not (tmp_path / "out" / "conf").exists()


def test_a_run_directory_no_preview_made_is_refused_and_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mine = tmp_path / "out" / "run"
    mine.mkdir(parents=True)
    (mine / "notes.txt").write_text("mine")
    (mine / "S_result.json").write_text("{}")
    _refuses(tmp_path, monkeypatch)
    assert sorted(p.name for p in mine.iterdir()) == ["S_result.json", "notes.txt"]


@pytest.mark.parametrize("marked", [False, True])
def test_a_linked_run_directory_is_refused_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marked: bool
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep_result.json").write_text("{}")
    if marked:
        (elsewhere / preview.RUN_MARKER).write_text("")
    (tmp_path / "out").mkdir()
    link = tmp_path / "out" / "run"
    link.symlink_to(elsewhere, target_is_directory=True)
    _refuses(tmp_path, monkeypatch)
    assert link.is_symlink()
    assert (elsewhere / "keep_result.json").is_file()


def test_a_file_in_place_of_the_run_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "run").write_text("mine")
    _refuses(tmp_path, monkeypatch)
    assert (tmp_path / "out" / "run").read_text() == "mine"


def test_the_command_reports_a_refused_run_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(new_document()), encoding="utf-8")
    (tmp_path / "out" / "run").mkdir(parents=True)
    monkeypatch.setattr(preview, "_run_scenario", lambda argv: 0)
    assert preview.main([str(doc_path), "-o", str(tmp_path / "out")]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "not a previous preview" in err


def test_the_command_does_not_blame_the_run_directory_for_other_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = new_document()
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(doc), encoding="utf-8")

    def clashing_run(argv: list[str]) -> int:
        raise FileExistsError("the scenario's own clash")

    monkeypatch.setattr(preview, "_run_scenario", clashing_run)
    try:
        with pytest.raises(FileExistsError, match="the scenario's own clash"):
            preview.main([str(doc_path), "-o", str(tmp_path / "out")])
    finally:
        # main() registered the document and its conf dir before the run.
        registry.unregister_scenario(doc.id)
        registry.unregister_conf_dir(tmp_path / "out" / "conf")


def test_a_marked_run_directory_is_removed_without_following_its_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep.txt").write_text("keep")
    run = tmp_path / "out" / "run"
    (run / "nested").mkdir(parents=True)
    (run / preview.RUN_MARKER).write_text("")
    (run / "nested" / "old.txt").write_text("old")
    (run / "link").symlink_to(elsewhere, target_is_directory=True)
    monkeypatch.setattr(preview, "_run_scenario", lambda argv: 1)
    doc = new_document()
    try:
        result = preview.run_preview(doc, tmp_path / "out")
    finally:
        registry.unregister_scenario(doc.id)
        registry.unregister_conf_dir(tmp_path / "out" / "conf")
    assert result.result is None
    assert not (run / "nested").exists()
    assert not (run / "link").is_symlink()
    assert (elsewhere / "keep.txt").read_text() == "keep"


def test_the_command_prints_only_the_json_line_on_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(new_document()), encoding="utf-8")
    name = "test_authoring_preview.console"
    log = logging.getLogger(name)
    monkeypatch.setattr(log, "propagate", False)

    def fake_run(*args: object, **kwargs: object) -> preview.PreviewResult:
        # What Hydra's job_logging does: a console handler on
        # ext://sys.stdout, resolved when the run configures logging.
        root = logging.getLogger()
        saved = (list(root.handlers), root.level)
        logging.config.dictConfig(
            {
                "version": 1,
                "incremental": False,
                "disable_existing_loggers": False,
                "handlers": {
                    "console": {
                        "class": "logging.StreamHandler",
                        "stream": "ext://sys.stdout",
                    }
                },
                "loggers": {name: {"handlers": ["console"], "propagate": False}},
            }
        )
        try:
            log.warning("Resolved config: ...")
        finally:
            # Put back the logging dictConfig replaced (pytest's capture).
            for handler in list(log.handlers):
                log.removeHandler(handler)
                handler.close()
            root.handlers[:] = saved[0]
            root.setLevel(saved[1])
        print("chatter")  # noqa: T201
        return preview.PreviewResult(str(tmp_path), None, None, {"passed": True}, 0, [])

    # main() sets the run directory up (_prepare), then runs (_run).
    monkeypatch.setattr(preview, "_prepare", lambda document, run_dir: run_dir)
    monkeypatch.setattr(preview, "_run", fake_run)
    assert preview.main([str(doc_path), "-o", str(tmp_path / "run")]) == 0
    out, err = capsys.readouterr()
    assert out.count("\n") == 1
    assert json.loads(out)["result"] == {"passed": True}
    assert "Resolved config" in err and "chatter" in err


@pytest.mark.slow
@pytest.mark.parametrize("directory", [None, "/no/such/directory"])
def test_the_starter_runs_on_mini_carla_and_leaves_a_recording(
    tmp_path: Path, directory: Optional[str]
) -> None:
    pytest.importorskip("stl_driver")
    pytest.importorskip("autoware_carla_scenario_rerun")
    doc_path = tmp_path / "doc.yaml"
    doc = new_document()
    doc.map.directory = directory
    doc_path.write_text(dump_document_yaml(doc), encoding="utf-8")
    # mini-carla speaks LibCarla ue58-dev's RPC: the client is chosen before
    # typesafe_carla is imported, so the run is a process of its own, without
    # the TYPESAFE_CARLA_LIB this process's import set.
    env = client_environment(MINI_CARLA_CLIENT_REF)
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoware_carla_scenario.authoring.preview",
            str(doc_path),
            "-o",
            str(tmp_path / "run"),
            "--xodr",
            str(REPO / "data" / "nishishinjuku_carla.xodr"),
            "--osm",
            str(REPO / "data" / "nishishinjuku.osm"),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
        check=False,
    )
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["result"] is not None, done.stderr[-4000:]
    assert result["recording"] and Path(result["recording"]).stat().st_size > 0
    assert result["result"]["condition_statuses"]
    # The STL driver saw NPC1 and let it cut in: the starter passes.
    assert result["result"]["passed"] is True, result["result"]["message"]
    plans = [
        json.loads(line)
        for line in Path(result["trajectory"]).read_text().splitlines()
        if '"type": "plan"' in line or '"type":"plan"' in line
    ]
    assert plans and all(p["debug_scalars"]["n_actors"] >= 1 for p in plans)


def _bad_document(tmp_path: Path, kind: str) -> tuple[Path, str]:
    """A document path the command cannot use, and what its error says."""
    if kind == "directory":
        path = tmp_path / "empty"
        path.mkdir()
        return path, f"Error: {path}: cannot be read: [Errno 21] Is a directory"
    if kind == "missing":
        path = tmp_path / "missing.yaml"
        return path, f"Error: {path}: no such file"
    path = tmp_path / "doc.yaml"
    if kind == "invalid":
        data = new_document().to_yaml_dict()
        data["timeout_seconds"] = "abc"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path, f"Error: {path}: not a scenario document:"
    path.write_text("- a\n- list\n", encoding="utf-8")
    return path, f"Error: {path}: "  # then load_document's own ValueError


@pytest.mark.parametrize("kind", ["directory", "missing", "invalid", "list"])
def test_the_command_reports_a_document_it_cannot_read(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One ``Error:`` line, as ``scenario-document`` prints, not a traceback;
    nothing written (#3763)."""
    doc_path, error = _bad_document(tmp_path, kind)
    monkeypatch.setattr(preview, "_run_scenario", lambda argv: 0)
    out = tmp_path / "out"
    assert preview.main([str(doc_path), "-o", str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(error)
    assert "Traceback" not in captured.err
    if kind == "list":
        assert "scenario document mapping" in captured.err
    assert not out.exists()


@pytest.mark.parametrize("where", ["file", "under_file"])
def test_the_command_reports_an_output_directory_it_cannot_make(
    where: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``-o`` naming a file, or a path under one, is one ``Error:`` line and
    exit status 1, and the file is left alone (#3763)."""
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(new_document()), encoding="utf-8")
    occupied = tmp_path / "existing"
    occupied.write_text("mine")
    out = occupied if where == "file" else occupied / "out"
    monkeypatch.setattr(preview, "_run_scenario", lambda argv: 0)
    assert preview.main([str(doc_path), "-o", str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    reason = "File exists" if where == "file" else "Not a directory"
    assert captured.err == f"Error: {out}: cannot be written: {reason}\n"
    assert occupied.read_text() == "mine"


def test_an_unwritable_run_directory_is_an_os_error_naming_it(
    tmp_path: Path,
) -> None:
    """The library raises an ``OSError`` still, one naming the directory."""
    (tmp_path / "out").write_text("mine")
    with pytest.raises(preview.RunDirectoryUnwritable, match="cannot be written"):
        preview.run_preview(new_document(), tmp_path / "out")
    assert issubclass(preview.RunDirectoryUnwritable, OSError)


def test_ctrl_c_in_the_run_is_left_to_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ctrl-C during the run: ``scenario`` prints its one line and re-raises,
    and the preview lets the interrupt through (the process dies by SIGINT)
    without a line of its own (#3763)."""
    import signal  # noqa: PLC0415

    from autoware_carla_scenario.examples import run  # noqa: PLC0415

    doc = new_document()
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(doc), encoding="utf-8")

    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "_main", interrupted)
    # run.main() installs its quiet hook and SIGTERM handler: put them back.
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(KeyboardInterrupt) as raised:
            preview.main([str(doc_path), "-o", str(tmp_path / "out")])
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        registry.unregister_scenario(doc.id)
        registry.unregister_conf_dir(tmp_path / "out" / "conf")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "scenario: interrupted\n"
    # The hook run.main() installed silences this very interrupt.
    assert isinstance(sys.excepthook, run._QuietInterruptHook)
    assert sys.excepthook.exc is raised.value


def test_ctrl_c_while_the_document_is_read_exits_130(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Before the run there is nothing of the run's to stop: one line, 130."""
    from autoware_carla_scenario.authoring import persistence  # noqa: PLC0415

    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(new_document()), encoding="utf-8")

    def interrupted(path: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(persistence, "load_document", interrupted)
    monkeypatch.setattr(preview, "_run_scenario", lambda argv: 0)
    excepthook = sys.excepthook
    assert preview.main([str(doc_path), "-o", str(tmp_path / "out")]) == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "preview: interrupted\n"
    assert sys.excepthook is excepthook
    assert not (tmp_path / "out").exists()


def test_an_unwritable_conf_directory_is_named(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The path that could not be made is named when it is not ``-o``."""
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(new_document()), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / "conf").write_text("mine")
    monkeypatch.setattr(preview, "_run_scenario", lambda argv: 0)
    assert preview.main([str(doc_path), "-o", str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        f"Error: {out}: cannot be written: {out / 'conf' / 'scenario'}: "
        "Not a directory\n"
    )
    assert (out / "conf").read_text() == "mine"


def test_the_ego_brakes_no_harder_than_the_document_s_bound() -> None:
    """``ego_decel_max_mps2``'s max is the driver's comfort bound; without it the
    driver keeps its own."""
    from autoware_carla_scenario.authoring.models import DocumentParameter

    doc = new_document()
    assert (
        "max_decel_mps2" not in preview.preview_policy_settings(doc)["config"]["limits"]
    )
    doc.parameters.append(
        DocumentParameter(
            name="ego_decel_max_mps2", default=2.0, min=0.0, max=2.5, unit="m/s^2"
        )
    )
    limits = preview.preview_policy_settings(doc)["config"]["limits"]
    assert limits["max_decel_mps2"] == 2.5
    doc.parameters.append(
        DocumentParameter(
            name="ego_pace_decel_mps2", default=1.0, min=0.0, max=2.5, unit="m/s^2"
        )
    )
    limits = preview.preview_policy_settings(doc)["config"]["limits"]
    assert limits["pace_decel_mps2"] == 1.0


def test_the_ego_accelerates_no_harder_than_the_document_s_bound() -> None:
    """``ego_accel_max_mps2``'s max and ``ego_pace_accel_mps2``'s value are the
    driver's acceleration bound and pace; without them the driver keeps its own."""
    from autoware_carla_scenario.authoring.models import DocumentParameter

    doc = new_document()
    limits = preview.preview_policy_settings(doc)["config"]["limits"]
    assert "max_accel_mps2" not in limits
    assert "pace_accel_mps2" not in limits
    doc.parameters += [
        DocumentParameter(
            name="ego_accel_max_mps2", default=1.0, min=0.0, max=1.5, unit="m/s^2"
        ),
        DocumentParameter(
            name="ego_pace_accel_mps2", default=1.0, min=0.0, max=1.5, unit="m/s^2"
        ),
    ]
    limits = preview.preview_policy_settings(doc)["config"]["limits"]
    assert limits["max_accel_mps2"] == 1.5
    assert limits["pace_accel_mps2"] == 1.0
