"""The upgrade workflow an export writes into a package pinned to a release
(``.github/workflows/upgrade-scenario-package.yml``): the
``upgrade-scenario-package`` action, pinned to the release, on a schedule.
Exported from a lock template, which pins a release without the network."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from autoware_carla_scenario.authoring.document_cli import main
from autoware_carla_scenario.authoring.framework_pin import _installed_version
from autoware_carla_scenario.authoring.package_export import (
    UPGRADE_WORKFLOW_PATH,
    _upgrade_cron,
    export_package,
)
from autoware_carla_scenario.authoring.package_upgrade import upgrade_package
from autoware_carla_scenario.authoring.starter import new_document

from .test_package_lock import _template

VERSION = _installed_version()

pytestmark = pytest.mark.skipif(
    VERSION is None, reason="the framework's version is not installed metadata"
)


def _export(tmp_path: Path, *, upgrade_workflow: bool = True) -> Path:
    return export_package(
        new_document(),
        tmp_path,
        lock_template=_template(),
        upgrade_workflow=upgrade_workflow,
    ).root


def _manifest(root: Path) -> dict:
    return yaml.safe_load((root / "scenario" / "manifest.yaml").read_text())


def test_an_export_writes_the_workflow_pinned_to_its_release(tmp_path: Path) -> None:
    root = _export(tmp_path)
    path = root / UPGRADE_WORKFLOW_PATH
    workflow = yaml.safe_load(path.read_text())
    (step,) = [s for s in workflow["jobs"]["upgrade"]["steps"] if "with" in s]
    assert step["uses"] == (
        "autowarefoundation/autoware_carla_scenario/.github/actions/"
        f"upgrade-scenario-package@v{VERSION}"
    )
    assert step["with"]["token"] == (
        "${{ secrets.SCENARIO_UPGRADE_TOKEN || github.token }}"
    )
    # PyYAML reads the bare key `on` as True.
    triggers = workflow[True]
    assert "workflow_dispatch" in triggers
    assert triggers["schedule"] == [{"cron": _upgrade_cron("my_cut_in")}]
    assert workflow["permissions"] == {
        "contents": "write",
        "pull-requests": "write",
    }
    manifest = _manifest(root)
    assert manifest["upgrade_workflow"] is True
    assert manifest["files"]["upgrade_workflow"] == UPGRADE_WORKFLOW_PATH
    assert UPGRADE_WORKFLOW_PATH in manifest["generated"]
    assert "SCENARIO_UPGRADE_TOKEN" in (root / "README.md").read_text()


def test_it_can_be_left_out(tmp_path: Path) -> None:
    root = _export(tmp_path, upgrade_workflow=False)
    assert not (root / ".github").exists()
    manifest = _manifest(root)
    assert manifest["upgrade_workflow"] is False
    assert "upgrade_workflow" not in manifest["files"]
    assert "SCENARIO_UPGRADE_TOKEN" not in (root / "README.md").read_text()


def test_a_package_on_no_release_has_none(tmp_path: Path) -> None:
    """A path pin (development) has no release whose action to run."""
    root = export_package(
        new_document(),
        tmp_path,
        dev_mode=True,
        lock=False,
        verify=False,
        run_tests=False,
    ).root
    assert not (root / ".github").exists()
    assert _manifest(root)["upgrade_workflow"] is True


@pytest.mark.parametrize("scenario_id", ["my_cut_in", "a", "zebra_crossing_2"])
def test_the_schedule_is_weekly_off_the_hour(scenario_id: str) -> None:
    cron = _upgrade_cron(scenario_id)
    minute, hour, day, month, weekday = cron.split()
    assert 1 <= int(minute) <= 58
    assert 0 <= int(hour) <= 23
    assert (day, month) == ("*", "*")
    assert 1 <= int(weekday) <= 5
    assert cron == _upgrade_cron(scenario_id)


def test_scenarios_are_spread_over_the_week() -> None:
    crons = {_upgrade_cron(f"scenario_{i}") for i in range(20)}
    assert len(crons) > 15


class TestUpgrade:
    def test_an_upgrade_keeps_the_packages_choice(self, tmp_path: Path) -> None:
        root = _export(tmp_path, upgrade_workflow=False)
        result = upgrade_package(root, lock_template=_template())
        assert UPGRADE_WORKFLOW_PATH not in result.added
        assert not (root / ".github").exists()

    def test_and_adds_it_to_a_package_exported_before_it(self, tmp_path: Path) -> None:
        root = _export(tmp_path)
        manifest_path = root / "scenario" / "manifest.yaml"
        manifest = _manifest(root)
        del manifest["upgrade_workflow"]
        manifest["generated"].remove(UPGRADE_WORKFLOW_PATH)
        del manifest["files"]["upgrade_workflow"]
        manifest_path.write_text(yaml.safe_dump(manifest))
        (root / UPGRADE_WORKFLOW_PATH).unlink()
        result = upgrade_package(root, lock_template=_template())
        assert UPGRADE_WORKFLOW_PATH in result.added
        assert (root / UPGRADE_WORKFLOW_PATH).is_file()

    def test_or_removes_it_when_asked(self, tmp_path: Path) -> None:
        root = _export(tmp_path)
        result = upgrade_package(
            root, lock_template=_template(), upgrade_workflow=False
        )
        assert UPGRADE_WORKFLOW_PATH in result.removed
        assert not (root / UPGRADE_WORKFLOW_PATH).exists()
        assert _manifest(root)["upgrade_workflow"] is False

    def test_the_command_takes_the_choice(self, tmp_path: Path) -> None:
        root = _export(tmp_path, upgrade_workflow=False)
        template = tmp_path / "template.json"
        template.write_text(_template().to_json())
        code = main(
            [
                "upgrade",
                str(root),
                "--lock-template",
                str(template),
                "--upgrade-workflow",
            ]
        )
        assert code == 0
        assert (root / UPGRADE_WORKFLOW_PATH).is_file()


def test_the_export_command_leaves_it_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.authoring import package_export

    seen: dict[str, object] = {}

    def fake_export(document: object, destination: object, **options: object):
        seen.update(options)
        raise package_export.PackageExportError("stop")

    monkeypatch.setattr(package_export, "export_package", fake_export)
    doc = tmp_path / "doc.yaml"
    from autoware_carla_scenario.authoring.persistence import dump_document_yaml

    doc.write_text(dump_document_yaml(new_document()))
    assert main(["export", str(doc), "-o", str(tmp_path), "--no-upgrade-workflow"]) == 1
    assert seen["upgrade_workflow"] is False
    assert main(["export", str(doc), "-o", str(tmp_path)]) == 1
    assert seen["upgrade_workflow"] is True


def test_the_template_names_the_actions_inputs() -> None:
    """The action the workflow runs takes the inputs the workflow gives it."""
    action = yaml.safe_load(
        (
            Path(__file__).resolve().parents[3]
            / ".github/actions/upgrade-scenario-package/action.yml"
        ).read_text()
    )
    template = (
        Path(__file__).resolve().parents[2]
        / "src/autoware_carla_scenario/authoring/templates/upgrade_workflow.yml.jinja"
    ).read_text()
    given = re.findall(r"^          (\w[\w-]*):", template, re.MULTILINE)
    assert given and set(given) <= set(action["inputs"])
