"""The ``upgrade-scenario-package`` action's script
(``.github/actions/upgrade-scenario-package/upgrade.py``), on a fake shell:
what it runs, when it compares, and how it opens the pull request.  The
workflow ``scenario-upgrade.yml`` runs the action itself on a real package.
"""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Optional, Sequence

import pytest
import yaml

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / ".github"
    / "actions"
    / "upgrade-scenario-package"
    / "upgrade.py"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("upgrade_action", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["upgrade_action"] = module
    spec.loader.exec_module(module)
    return module


action = _load()


class FakeShell(action.Shell):  # type: ignore[misc,name-defined]
    """Records the commands; answers them from *answers* (by a word in them)."""

    def __init__(
        self,
        *,
        latest: str = "34.18.0",
        driverless: Sequence[str] = (),
        changed: str = " M uv.lock\n M pyproject.toml\n",
        compare_exit: int = 0,
        preview_exit: int = 0,
        open_prs: Optional[list[dict]] = None,
        refuse_workflows: bool = False,
    ) -> None:
        self.calls: list[list[str]] = []
        self.envs: list[dict[str, str]] = []
        self.latest = latest
        #: Releases of the framework whose stl-driver is not on PyPI.
        self.driverless = set(driverless)
        self.changed = changed
        self.compare_exit = compare_exit
        self.preview_exit = preview_exit
        self.open_prs = open_prs or []
        #: Refuse a push while the commit changes a workflow, as GitHub does
        #: to a GITHUB_TOKEN.
        self.refuse_workflows = refuse_workflows
        self.workflow_held = False

    def releases(self, distribution: str) -> set[str]:
        assert distribution in (action.DISTRIBUTION, action.DRIVER)
        framework = {"34.11.0", "34.12.0", "34.17.0", self.latest}
        if distribution == action.DISTRIBUTION:
            return framework
        return {
            v
            for v in framework - self.driverless
            if action.release_key(v) >= action.release_key("34.12.0")
        }

    def run(
        self,
        cmd: Sequence[str],
        *,
        cwd: Optional[Path] = None,
        env: Optional[dict[str, str]] = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = list(cmd)
        self.calls.append(cmd)
        self.envs.append(env or {})
        out, err, code = "", "", 0
        joined = " ".join(cmd)
        if "authoring.preview" in joined:
            code = self.preview_exit
        elif "compare-runs" in joined:
            code = self.compare_exit
            out = json.dumps(
                {
                    "compatible": code == 0,
                    "breaking": []
                    if code == 0
                    else ["the verdict changed: passed -> failed"],
                    "notes": [],
                    "max_drift_m": {"ego": 0.012},
                }
            )
        elif cmd[:2] == ["git", "restore"]:
            self.workflow_held = True
        elif cmd[:2] == ["git", "diff"]:
            out = ".github/workflows/upgrade-scenario-package.yml\n"
        elif "push" in cmd and self.refuse_workflows and not self.workflow_held:
            code = 1
            err = (
                " ! [remote rejected] HEAD -> scenario-upgrade/34.18.0 (refusing "
                "to allow a GitHub App to create or update workflow "
                "`.github/workflows/upgrade-scenario-package.yml` without "
                "`workflows` permission)\n"
            )
        elif cmd[:2] == ["git", "status"]:
            out = self.changed
        elif cmd[:2] == ["git", "rev-parse"]:
            out = "/repo\n" if "--show-toplevel" in cmd else "main\n"
        elif cmd[:2] == ["gh", "api"]:
            if "pulls?head=" in joined:
                out = json.dumps(self.open_prs)
            elif "/pulls" in joined:
                out = json.dumps(
                    {"number": 7, "html_url": "https://github.com/o/r/pull/7"}
                )
        elif cmd[:1] == ["uvx"] and "upgrade" in cmd:
            err = "warning: Locked with uv 0.14.0\n"
        return subprocess.CompletedProcess(cmd, code, out, err)

    def ran(self, word: str) -> list[list[str]]:
        return [c for c in self.calls if word in " ".join(c)]

    def upgrades(self) -> list[list[str]]:
        return [c for c in self.calls if c[0] == "uvx" and "upgrade" in c]


def _package(tmp_path: Path, version: str = "34.12.0", source: str = "version") -> Path:
    root = tmp_path / "my_cut_in_scenario"
    (root / "scenario").mkdir(parents=True)
    manifest = {
        "format_version": 4,
        "scenario": {
            "id": "my_cut_in",
            "title": "Cut in",
            "package": "my-cut-in-scenario",
        },
        "autoware_carla_scenario": {"source": source, "version": version},
        "files": {"document": "src/my_cut_in_scenario/document.yaml"},
    }
    (root / "scenario" / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    return root


def _argv(root: Path, tmp_path: Path, *more: str, maps: bool = True) -> list[str]:
    argv = ["--package-path", str(root), "--work", str(tmp_path / "work"), *more]
    if maps:
        argv += ["--xodr", str(tmp_path / "m.xodr"), "--osm", str(tmp_path / "m.osm")]
    return argv


@pytest.fixture(autouse=True)
def _github(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("UPGRADE_TOKEN", "secret-token")
    out = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return out


def _outputs(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text().splitlines())


def test_releases_compare_by_their_numbers() -> None:
    assert action.release_key("34.12.0") < action.release_key("34.18.0")
    assert action.release_key("34.9.4") < action.release_key("34.10.0")
    assert action.is_release("34.18.0")
    assert not action.is_release("34.18.0.dev3+gabc")


def test_upgrades_compares_and_opens_a_pull_request(
    tmp_path: Path, _github: Path
) -> None:
    root = _package(tmp_path)
    shell = FakeShell()
    assert action.main(_argv(root, tmp_path), shell) == 0

    before, after = shell.ran("authoring.preview")
    assert "autoware-carla-scenario[mini-carla,rerun]==34.12.0" in before
    assert "stl-driver==34.12.0" in before
    assert "autoware-carla-scenario[mini-carla,rerun]==34.18.0" in after
    (upgrade,) = shell.upgrades()
    assert "autoware-carla-scenario==34.18.0" in upgrade
    assert "--no-tests" not in upgrade
    assert shell.envs[shell.calls.index(upgrade)] == {
        "SCENARIO_EXPORT_FRAMEWORK_VERSION": "34.18.0"
    }

    (push,) = shell.ran(" push ")
    assert "HEAD:refs/heads/scenario-upgrade/34.18.0" in push
    assert "https://x-access-token:secret-token@github.com/o/r.git" in push
    (create,) = [
        c for c in shell.ran("repos/o/r/pulls") if "head=scenario-upgrade/34.18.0" in c
    ]
    assert "base=main" in create
    body = (tmp_path / "work" / "pr-body.md").read_text()
    assert "**34.12.0** to **34.18.0**" in body
    assert "Compatible" in body and "0.012 m" in body
    assert "`uv.lock`" in body and "Locked with uv 0.14.0" in body
    (labels,) = shell.ran("issues/7/labels -f")
    assert "labels[]=scenario-upgrade" in labels
    assert "labels[]=scenario-behavior-changed" not in labels
    assert _outputs(_github) == {
        "upgraded": "true",
        "from": "34.12.0",
        "to": "34.18.0",
        "compatible": "true",
        "branch": "scenario-upgrade/34.18.0",
        "pr-url": "https://github.com/o/r/pull/7",
    }


def test_updates_the_open_pull_request_of_its_branch(tmp_path: Path) -> None:
    shell = FakeShell(open_prs=[{"number": 7}])
    assert action.main(_argv(_package(tmp_path), tmp_path), shell) == 0
    assert [c for c in shell.ran("pulls/7") if "PATCH" in c]
    assert not [
        c for c in shell.ran("repos/o/r/pulls") if any("head=" in a for a in c[3:])
    ]


def test_a_changed_behaviour_labels_the_pull_request(tmp_path: Path) -> None:
    shell = FakeShell(compare_exit=1)
    assert action.main(_argv(_package(tmp_path), tmp_path), shell) == 0
    (labels,) = shell.ran("issues/7/labels -f")
    assert "labels[]=scenario-behavior-changed" in labels
    body = (tmp_path / "work" / "pr-body.md").read_text()
    assert "changed what the scenario does" in body
    assert "the verdict changed" in body


def test_or_fails_without_a_pull_request(tmp_path: Path, _github: Path) -> None:
    shell = FakeShell(compare_exit=1)
    argv = _argv(_package(tmp_path), tmp_path, "--on-behavior-change", "fail")
    assert action.main(argv, shell) == 1
    assert not shell.ran(" push ")
    assert _outputs(_github)["compatible"] == "false"


def test_a_package_on_the_release_is_left_alone(tmp_path: Path, _github: Path) -> None:
    shell = FakeShell()
    argv = _argv(_package(tmp_path, "34.18.0"), tmp_path, "--version", "34.18.0")
    assert action.main(argv, shell) == 0
    assert shell.calls == []
    assert _outputs(_github)["upgraded"] == "false"


def test_an_upgrade_that_changes_nothing_opens_nothing(tmp_path: Path) -> None:
    shell = FakeShell(changed="")
    assert action.main(_argv(_package(tmp_path), tmp_path), shell) == 0
    assert not shell.ran(" push ")
    assert not shell.ran("compare-runs")


@pytest.mark.parametrize(
    ("version", "source", "maps", "reason"),
    [
        ("34.12.0", "version", False, "no maps"),
        ("34.11.0", "version", True, "older than 34.12.0"),
        ("34.12.0", "git", True, "git dependency"),
    ],
)
def test_upgrades_uncompared_when_the_runs_cannot_be_compared(
    tmp_path: Path, version: str, source: str, maps: bool, reason: str
) -> None:
    shell = FakeShell()
    argv = _argv(_package(tmp_path, version, source), tmp_path, maps=maps)
    assert action.main(argv, shell) == 0
    assert not shell.ran("authoring.preview")
    assert shell.upgrades()
    body = (tmp_path / "work" / "pr-body.md").read_text()
    assert "Not compared" in body and reason in body


def test_a_failed_preview_before_leaves_the_upgrade_uncompared(tmp_path: Path) -> None:
    shell = FakeShell(preview_exit=1)
    assert action.main(_argv(_package(tmp_path), tmp_path), shell) == 0
    assert len(shell.ran("authoring.preview")) == 1
    body = (tmp_path / "work" / "pr-body.md").read_text()
    assert "the preview on 34.12.0 failed" in body


def test_a_dry_run_opens_nothing(tmp_path: Path) -> None:
    shell = FakeShell()
    argv = _argv(
        _package(tmp_path), tmp_path, "--create-pr", "false", "--run-tests", "false"
    )
    assert action.main(argv, shell) == 0
    assert not shell.ran("git checkout") and not shell.ran("gh api")
    assert "--no-tests" in shell.upgrades()[0]


def test_the_token_is_not_logged(capsys: pytest.CaptureFixture[str]) -> None:
    action.Shell().run(["true", "https://x-access-token:abc@github.com/o/r.git"])
    assert "abc" not in capsys.readouterr().err


def test_the_action_passes_every_input_to_the_script() -> None:
    spec = yaml.safe_load((_SCRIPT.parent / "action.yml").read_text())
    inputs = set(spec["inputs"]) - {"token"}
    (step,) = [s for s in spec["runs"]["steps"] if s.get("id") == "upgrade"]
    for name in inputs:
        assert f"--{name} " in step["run"], name


def test_labels_are_split_and_stripped(tmp_path: Path) -> None:
    """``labels`` is comma- or newline-separated: spaces around one are not its name."""
    labels = "dependencies, automated\n  scenario ,,\n"
    opts = action.parse(["--labels", labels, "--work", str(tmp_path)])
    assert opts.labels == ["dependencies", "automated", "scenario"]


def _with_document(root: Path, maps: dict[str, str]) -> None:
    document = root / "src" / "my_cut_in_scenario" / "document.yaml"
    document.parent.mkdir(parents=True)
    document.write_text(yaml.safe_dump({"version": 1, "id": "my_cut_in", "map": maps}))


def test_without_maps_given_the_documents_are_used(tmp_path: Path) -> None:
    root = _package(tmp_path)
    _with_document(root, {"xodr_path": "data/m.xodr", "lanelet2_path": "data/m.osm"})
    (root / "data").mkdir()
    (root / "data" / "m.xodr").write_text("<OpenDRIVE/>")
    (root / "data" / "m.osm").write_text("<osm/>")
    shell = FakeShell()
    assert action.main(_argv(root, tmp_path, maps=False), shell) == 0
    before, _after = shell.ran("authoring.preview")
    assert str(root / "data" / "m.xodr") in before
    assert str(root / "data" / "m.osm") in before


def test_maps_the_repository_does_not_hold_leave_it_uncompared(tmp_path: Path) -> None:
    root = _package(tmp_path)
    _with_document(root, {"xodr_path": "data/m.xodr", "lanelet2_path": "data/m.osm"})
    shell = FakeShell()
    assert action.main(_argv(root, tmp_path, maps=False), shell) == 0
    assert not shell.ran("authoring.preview")
    body = (tmp_path / "work" / "pr-body.md").read_text()
    assert "not in the repository" in body


def test_a_map_the_document_fetches_is_previewed_without_files(tmp_path: Path) -> None:
    root = _package(tmp_path)
    _with_document(root, {"source": "git+https://example.com/maps@abc#Town"})
    shell = FakeShell()
    assert action.main(_argv(root, tmp_path, maps=False), shell) == 0
    previews = shell.ran("authoring.preview")
    assert len(previews) == 2
    for preview in previews:
        assert "--xodr" not in preview and "--osm" not in preview
    assert shell.ran("compare-runs")


def _pypi(releases: dict[str, list[dict]]) -> bytes:
    return json.dumps({"info": {"version": "99.0.0"}, "releases": releases}).encode()


def test_releases_are_the_final_unyanked_ones_on_pypi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = {
        "autoware-carla-scenario": _pypi(
            {
                "34.20.0": [{"yanked": False}],
                "34.21.0": [{"yanked": False}, {"yanked": False}],
                "34.22.0": [{"yanked": True}],
                "34.23.0rc1": [{"yanked": False}],
                "34.24.0": [],
            }
        ),
        "stl-driver": _pypi({"34.20.0": [{"yanked": False}]}),
    }
    opened: list[str] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        opened.append(url)
        return io.BytesIO(pages[url.split("/")[-2]])

    monkeypatch.setattr(action.urllib.request, "urlopen", urlopen)
    shell = action.Shell()
    assert shell.releases("autoware-carla-scenario") == {"34.20.0", "34.21.0"}
    # 34.21.0's stl-driver did not publish (#3958): latest is 34.20.0.
    assert action.latest_release(shell) == "34.20.0"
    assert "https://pypi.org/pypi/stl-driver/json" in opened


def test_latest_is_the_newest_release_with_its_stl_driver(
    tmp_path: Path, _github: Path
) -> None:
    shell = FakeShell(latest="34.21.0", driverless=["34.21.0"])
    assert action.main(_argv(_package(tmp_path), tmp_path), shell) == 0
    assert _outputs(_github)["to"] == "34.17.0"
    _before, after = shell.ran("authoring.preview")
    assert "stl-driver==34.17.0" in after
    assert shell.ran("compare-runs")


def test_latest_needs_a_release_with_its_stl_driver(tmp_path: Path) -> None:
    shell = FakeShell(driverless=["34.12.0", "34.17.0", "34.18.0"])
    with pytest.raises(SystemExit, match="no release of autoware-carla-scenario"):
        action.main(_argv(_package(tmp_path, "34.11.0"), tmp_path), shell)


@pytest.mark.parametrize(
    ("version", "target", "missing"),
    [("34.12.0", "34.18.0", "34.18.0"), ("34.17.0", "34.18.0", "34.17.0")],
)
def test_a_release_without_its_stl_driver_is_upgraded_uncompared(
    tmp_path: Path, version: str, target: str, missing: str
) -> None:
    shell = FakeShell(driverless=[missing])
    argv = _argv(_package(tmp_path, version), tmp_path, "--version", target)
    assert action.main(argv, shell) == 0
    assert not shell.ran("authoring.preview")
    (upgrade,) = shell.upgrades()
    assert f"autoware-carla-scenario=={target}" in upgrade
    body = (tmp_path / "work" / "pr-body.md").read_text()
    assert f"Not compared: stl-driver {missing} is not on PyPI" in body


def test_a_token_that_may_not_change_workflows_pushes_the_rest(tmp_path: Path) -> None:
    shell = FakeShell(refuse_workflows=True)
    assert action.main(_argv(_package(tmp_path), tmp_path), shell) == 0
    assert len(shell.ran(" push ")) == 2
    (restore,) = shell.ran("git restore")
    assert restore[-1] == ".github/workflows/upgrade-scenario-package.yml"
    assert len(shell.ran("git commit")) == 2
    body = (tmp_path / "work" / "pr-body.md").read_text()
    assert "Workflows left as they were" in body
    assert "SCENARIO_UPGRADE_TOKEN" in body
    assert shell.ran("/pulls")


def test_another_refused_push_fails(tmp_path: Path) -> None:
    class Refusing(FakeShell):
        def run(self, cmd, **kwargs):  # type: ignore[no-untyped-def,override]
            done = super().run(cmd, **kwargs)
            if "push" in cmd:
                return subprocess.CompletedProcess(cmd, 1, "", "rejected\n")
            return done

    with pytest.raises(SystemExit, match="git push exited 1"):
        action.main(_argv(_package(tmp_path), tmp_path), Refusing())
