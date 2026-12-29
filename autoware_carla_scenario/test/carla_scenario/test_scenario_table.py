"""The table of scenarios in a package's README, whose links open them in the
published Scenario Editor."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml

from autoware_carla_scenario.authoring.document_cli import build_parser
from autoware_carla_scenario.authoring.package_export import (
    PackageExportError,
    export_package,
)
from autoware_carla_scenario.authoring.package_upgrade import (
    MANIFEST_PATH,
    upgrade_package,
)
from autoware_carla_scenario.authoring.scenario_table import (
    EDITOR_URL,
    ScenarioRow,
    detect_repository,
    editor_link,
    nested_scenarios,
    normalize_repository,
    render_table,
    table_of,
)
from autoware_carla_scenario.authoring.starter import new_document

OFFLINE: dict[str, Any] = {
    "dev_mode": True,
    "lock": False,
    "verify": False,
    "run_tests": False,
}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603
        ["git", "-C", str(repo), *args],  # noqa: S607
        check=True,
        capture_output=True,
    )


def _repository(root: Path, origin: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    _git(root, "remote", "add", "origin", origin)


def _export(parent: Path, scenario_id: str, title: str, **options: Any) -> Path:
    document = new_document().model_copy(update={"id": scenario_id, "title": title})
    return export_package(document, parent, **OFFLINE, **options).root


def _packages(readme: Path) -> list[str]:
    """The ``package`` each link of the README's table opens."""
    table = table_of(readme.read_text()) or ""
    links = re.findall(r"\[Open in the editor\]\(([^)]+)\)", table)
    assert all(link.startswith(EDITOR_URL) for link in links)
    return [parse_qs(urlsplit(link).query)["package"][0] for link in links]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("o/r", "https://github.com/o/r"),
        ("https://github.com/o/r.git", "https://github.com/o/r"),
        ("https://github.com/o/r/", "https://github.com/o/r"),
        ("git@github.com:o/r.git", "https://github.com/o/r"),
        ("ssh://git@github.com/o/r.git", "https://github.com/o/r"),
        ("https://user:secret@github.com/o/r", "https://github.com/o/r"),
        (
            "https://github.com/o/r/tree/main/a b/",
            None,
        ),
        (
            "https://github.com/o/r/tree/main/a%20b/",
            "https://github.com/o/r/tree/main/a%20b",
        ),
    ],
)
def test_a_repository_is_normalized(text: str, expected: str | None) -> None:
    if expected is None:
        with pytest.raises(ValueError, match="must be on GitHub"):
            normalize_repository(text)
    else:
        assert normalize_repository(text) == expected


@pytest.mark.parametrize(
    "text", ["", "r", "https://token@example.com/o/r", "o/..", "a/b/c"]
)
def test_anything_else_is_refused_without_repeating_it(text: str) -> None:
    with pytest.raises(ValueError, match="must be on GitHub") as caught:
        normalize_repository(text)
    assert "token" not in str(caught.value)


def test_a_link_names_the_folder_on_the_default_branch() -> None:
    assert editor_link("https://github.com/o/r", "a b/c&d") == (
        f"{EDITOR_URL}?package=https://github.com/o/r/tree/HEAD/a%2520b/c%2526d"
    )
    assert editor_link("https://github.com/o/r/tree/main/x", "y").endswith(
        "/o/r/tree/main/x/y"
    )


def test_a_title_cannot_break_the_table() -> None:
    row = ScenarioRow(title="a|b\n](x) <img>", id="s", folder="f")
    lines = render_table("https://github.com/o/r", [row]).splitlines()
    assert len(lines) == 5
    assert lines[3].startswith(r"| [a\|b \](x) &lt;img&gt;](f/) | `s` |")


def test_an_export_without_a_repository_has_no_table(tmp_path: Path) -> None:
    package = _export(tmp_path, "one", "One")
    readme = (package / "README.md").read_text()
    assert table_of(readme) is None
    assert "--repository" in readme
    assert yaml.safe_load((package / MANIFEST_PATH).read_text())["repository"] is None


def test_an_export_told_the_repository_has_its_table(tmp_path: Path) -> None:
    package = _export(tmp_path, "one", "One", repository="git@github.com:o/r.git")
    assert _packages(package / "README.md") == ["https://github.com/o/r"]
    manifest = yaml.safe_load((package / MANIFEST_PATH).read_text())
    assert manifest["repository"] == "https://github.com/o/r"
    # An upgrade keeps it, with nothing to change.
    assert not upgrade_package(package, **OFFLINE).changed


def test_an_export_refuses_a_repository_elsewhere(tmp_path: Path) -> None:
    with pytest.raises(PackageExportError, match="must be on GitHub"):
        _export(tmp_path, "one", "One", repository="https://example.com/o/r")
    assert not list(tmp_path.iterdir())


def test_an_upgrade_reads_the_checkout_and_lists_the_packages_below(
    tmp_path: Path,
) -> None:
    root = _export(tmp_path, "one", "One")
    two = _export(root, "two", "Two")
    _repository(root, "https://x-access-token:secret@github.com/o/r.git")
    # Not committed yet: nobody could open it.
    assert detect_repository(root) is None
    assert not upgrade_package(root, **OFFLINE).changed

    _git(root, "add", ".")
    result = upgrade_package(root, **OFFLINE)
    assert result.updated == ["README.md", MANIFEST_PATH]
    assert _packages(root / "README.md") == [
        "https://github.com/o/r",
        "https://github.com/o/r/tree/HEAD/two_scenario",
    ]
    assert "secret" not in (root / "README.md").read_text()
    assert "secret" not in (root / MANIFEST_PATH).read_text()

    upgrade_package(two, **OFFLINE)
    assert _packages(two / "README.md") == [
        "https://github.com/o/r/tree/HEAD/two_scenario"
    ]
    assert not upgrade_package(root, **OFFLINE).changed

    # A package added below changes the table alone, which is a change.
    _export(root, "three", "Three")
    assert upgrade_package(root, **OFFLINE).updated == ["README.md"]
    assert len(_packages(root / "README.md")) == 3
    manifest = yaml.safe_load((root / MANIFEST_PATH).read_text())
    generated_at = manifest["generated_by"]["generated_at"]
    assert generated_at in (root / "README.md").read_text()


def test_a_checkout_that_is_not_on_github_gives_no_table(tmp_path: Path) -> None:
    root = _export(tmp_path, "one", "One")
    _repository(root, "https://gitlab.com/o/r.git")
    _git(root, "add", ".")
    assert detect_repository(root) is None


def test_installed_and_unreadable_packages_are_not_listed(tmp_path: Path) -> None:
    def manifest(folder: str, text: str) -> None:
        path = tmp_path / folder / MANIFEST_PATH
        path.parent.mkdir(parents=True)
        path.write_text(text)

    good = "scenario: {id: s, title: S}\n"
    manifest("b/deep", good)
    manifest("a", good)
    manifest(".venv/x", good)
    manifest("env/lib/x", good)
    (tmp_path / "env/pyvenv.cfg").write_text("")
    manifest("broken", "[")
    manifest("other", "scenario: 1\n")
    assert [row.folder for row in nested_scenarios(tmp_path)] == ["a", "b/deep"]


@pytest.mark.parametrize("command", ["export", "upgrade"])
def test_the_commands_take_the_repository(command: str) -> None:
    args = build_parser().parse_args([command, "x", "--repository", "o/r"])
    assert args.repository == "o/r"
