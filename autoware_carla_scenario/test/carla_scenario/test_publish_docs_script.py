"""``.github/scripts/publish-docs.sh`` never deploys docs it prunes at once.

``older`` mode deployed a release and then pruned every unaliased release
outside the newest ``KEEP_RELEASES`` -- the one just deployed included, when
it was old enough -- and still exited 0, so the job was green and the docs
were not online (#2795).  These tests run the script against a fake ``mike``
(behind ``uv run``) and a fake ``git`` on ``PATH``, whose gh-pages is a JSON
list of versions.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[3] / ".github" / "scripts" / "publish-docs.sh"
)

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("jq") is None,
    reason="publish-docs.sh needs bash and jq",
)

# ``uv run mike <command> ... --config-file <config>``, on a JSON state file:
# a list of {"version", "aliases"}.  Every call is appended to the log.
_FAKE_UV = """\
import json, os, sys

state_path = os.environ["FAKE_STATE"]
args = sys.argv[1:]
assert args[:2] == ["run", "mike"], args
args = args[2:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(" ".join(args) + "\\n")
if "--config-file" in args:
    at = args.index("--config-file")
    del args[at : at + 2]
command, rest = args[0], args[1:]
with open(state_path) as f:
    state = json.load(f)
if command == "list":
    if os.environ.get("FAKE_LIST_FAILS"):
        sys.exit("fake mike: list failed")
    print(json.dumps(state))
elif command == "deploy":
    positional = []
    skip = False
    for arg in rest:
        if skip:
            skip = False
        elif arg == "--title":
            skip = True
        elif not arg.startswith("--"):
            positional.append(arg)
    version, aliases = positional[0], positional[1:]
    if "--update-aliases" in rest:
        for entry in state:
            entry["aliases"] = [a for a in entry["aliases"] if a not in aliases]
    for entry in state:
        if entry["version"] == version:
            entry["aliases"] = sorted(set(entry["aliases"]) | set(aliases))
            break
    else:
        state.append({"version": version, "aliases": aliases})
elif command == "delete":
    if rest[:1] == ["-m"]:
        rest = rest[2:]
    state = [entry for entry in state if entry["version"] not in rest]
elif command == "set-default":
    pass
else:
    sys.exit(f"fake mike: unknown command {command}")
with open(state_path, "w") as f:
    json.dump(state, f)
"""

# No remote gh-pages to fetch; every push succeeds.
_FAKE_GIT = """\
#!/bin/sh
case "$1" in fetch) exit 1 ;; *) exit 0 ;; esac
"""


def _run(
    tmp_path: Path,
    state: list[dict[str, Any]],
    *args: str,
    env: dict[str, str] | None = None,
    real_git: bool = False,
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]], list[str]]:
    """Run the script on *state*; return the process, the state and mike's calls."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    uv = bin_dir / "uv"
    uv.write_text(f"#!{sys.executable}\n{_FAKE_UV}")
    uv.chmod(0o755)
    git = bin_dir / "git"
    if not real_git:
        git.write_text(_FAKE_GIT)
        git.chmod(0o755)
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps(state))
    log = tmp_path / "mike.log"
    log.write_text("")
    run_env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GITHUB_")
        and key not in ("KEEP_RELEASES", "TOO_OLD", "CONFIG")
    }
    run_env.update(
        PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        FAKE_STATE=str(state_path),
        FAKE_LOG=str(log),
        **(env or {}),
    )
    process = subprocess.run(  # noqa: S603
        ["bash", str(_SCRIPT), *args],
        cwd=tmp_path,
        env=run_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return (
        process,
        json.loads(state_path.read_text()),
        log.read_text().splitlines(),
    )


def _site(*older: str, latest: str = "30.5.0") -> list[dict[str, Any]]:
    return [
        {"version": "dev", "aliases": []},
        {"version": latest, "aliases": ["latest"]},
        *({"version": version, "aliases": []} for version in older),
    ]


def _versions(state: list[dict[str, Any]]) -> set[str]:
    return {str(entry["version"]) for entry in state}


# The scan's reproduction: latest 30.5.0 and 31 older releases online.
_ONLINE = [f"30.4.{patch}" for patch in range(31)]


def test_a_release_outside_the_kept_ones_fails_before_deploying(
    tmp_path: Path,
) -> None:
    site = _site(*_ONLINE)
    process, state, calls = _run(
        tmp_path, site, "older", "30.3.0", env={"GITHUB_REPOSITORY": "o/r"}
    )
    assert process.returncode == 1, process.stdout + process.stderr
    assert "::error::30.3.0 is not deployed" in process.stdout
    assert "https://github.com/o/r/releases/tag/v30.3.0" in process.stdout
    assert ".zip and .pdf" in process.stdout
    # Nothing was deployed, pruned or pushed.
    assert not [call for call in calls if call.split()[0] != "list"], calls
    assert state == site


def test_too_old_skip_warns_and_succeeds_without_deploying(tmp_path: Path) -> None:
    site = _site(*_ONLINE)
    process, state, calls = _run(
        tmp_path, site, "older", "30.3.0", env={"TOO_OLD": "skip"}
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "::warning::30.3.0 is not deployed" in process.stdout
    assert "::error::" not in process.stdout
    assert not [call for call in calls if call.split()[0] != "list"], calls
    assert state == site


def test_a_release_among_the_kept_ones_is_deployed_and_stays(
    tmp_path: Path,
) -> None:
    online = [version for version in _ONLINE if version != "30.4.25"]
    process, state, _ = _run(tmp_path, _site(*online), "older", "30.4.25")
    assert process.returncode == 0, process.stdout + process.stderr
    kept = sorted(
        (v for v in _versions(state) if v.startswith("30.4.")),
        key=lambda v: int(v.rsplit(".", 1)[1]),
    )
    # The newest 20 unaliased releases, the one just deployed among them.
    assert kept == [f"30.4.{patch}" for patch in range(11, 31)]
    assert {"dev", "30.5.0"} <= _versions(state)


def test_the_oldest_kept_release_is_deployed(tmp_path: Path) -> None:
    """The boundary: the 20th newest stays, so it is deployed."""
    online = [f"30.4.{patch}" for patch in range(1, 20)]
    process, state, _ = _run(tmp_path, _site(*online), "older", "30.4.0")
    assert process.returncode == 0, process.stdout + process.stderr
    assert "30.4.0" in _versions(state)


def test_a_release_holding_an_alias_is_deployed_however_old(tmp_path: Path) -> None:
    site = _site(*_ONLINE, latest="30.3.0")
    process, state, _ = _run(tmp_path, site, "older", "30.3.0")
    assert process.returncode == 0, process.stdout + process.stderr
    assert "30.3.0" in _versions(state)


def test_keep_releases_is_honoured(tmp_path: Path) -> None:
    process, _, _ = _run(
        tmp_path,
        _site("30.4.0", "30.4.1"),
        "older",
        "30.3.0",
        env={"KEEP_RELEASES": "2"},
    )
    assert process.returncode == 1
    assert "newest 2 releases only (the oldest is 30.4.0)" in process.stdout


def test_an_unknown_too_old_is_refused(tmp_path: Path) -> None:
    process, _, calls = _run(
        tmp_path, _site(), "older", "30.3.0", env={"TOO_OLD": "maybe"}
    )
    assert process.returncode == 1
    assert "::error::TOO_OLD must be" in process.stdout
    assert calls == []


def test_latest_mode_is_not_checked(tmp_path: Path) -> None:
    """``latest`` gives the version an alias, so it is never pruned."""
    process, state, _ = _run(tmp_path, _site(*_ONLINE), "latest", "31.0.0")
    assert process.returncode == 0, process.stdout + process.stderr
    latest = [entry for entry in state if "latest" in entry["aliases"]]
    assert [entry["version"] for entry in latest] == ["31.0.0"]


def test_a_failing_mike_list_aborts_rather_than_passing_the_check(
    tmp_path: Path,
) -> None:
    """``mike list`` failing must not read as "no releases online"."""
    site = _site(*_ONLINE)
    process, state, calls = _run(
        tmp_path, site, "older", "30.3.0", env={"FAKE_LIST_FAILS": "1"}
    )
    assert process.returncode != 0, process.stdout + process.stderr
    assert "list failed" in process.stderr
    assert not [call for call in calls if call.split()[0] != "list"], calls
    assert state == site


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", "-C", str(repo), *args],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_the_editors_own_page_forwards_to_the_newest_editor(tmp_path: Path) -> None:
    """``<site>/editor/`` is pushed with the docs, beside what is there."""
    remote = tmp_path / "remote.git"
    subprocess.run(  # noqa: S603
        ["git", "init", "-q", "--bare", str(remote)],  # noqa: S607
        check=True,
    )
    for args in (
        ("init", "-q", "-b", "gh-pages"),
        ("config", "user.name", "t"),
        ("config", "user.email", "t@example.com"),
        ("config", "commit.gpgsign", "false"),
        ("remote", "add", "origin", str(remote)),
    ):
        _git(tmp_path, *args)
    (tmp_path / "versions.json").write_text("[]")
    _git(tmp_path, "add", "versions.json")
    _git(tmp_path, "commit", "-q", "-m", "docs")
    _git(tmp_path, "push", "-q", "origin", "gh-pages")
    _git(tmp_path, "checkout", "-q", "--orphan", "master")

    def deploy(state: list[dict[str, Any]], *args: str) -> tuple[str, int]:
        process, _, _ = _run(tmp_path, state, *args, real_git=True)
        assert process.returncode == 0, process.stdout + process.stderr
        files = _git(remote, "ls-tree", "-r", "--name-only", "gh-pages").split()
        assert files == ["editor/index.html", "versions.json"]
        return (
            _git(remote, "show", "gh-pages:editor/index.html"),
            int(_git(remote, "rev-list", "--count", "gh-pages")),
        )

    page, commits = deploy([], "dev")
    assert '"../dev/editor/" + location.search + location.hash' in page
    page, commits_after = deploy([], "latest", "30.5.0")
    assert '"../latest/editor/" + location.search + location.hash' in page
    assert commits_after == commits + 1
    # The same page is not committed again.
    assert deploy(_site(), "latest", "30.6.0") == (page, commits_after)
