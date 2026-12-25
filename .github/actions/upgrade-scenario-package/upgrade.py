"""Upgrade an exported Scenario Package to a newer autoware-carla-scenario
release, check that the upgrade kept the scenario, and open (or update) a
pull request with the result.  The ``upgrade-scenario-package`` action's
body; see its README.md.

1. The package's release is read from ``scenario/manifest.yaml``.
2. The scenario's preview runs on that release (mini-carla with the STL
   driver, both from PyPI), when the maps are given and the release can
   (34.12.0 or later, and its STL driver on PyPI: the release workflow
   publishes ``stl-driver`` in jobs of its own, which can fail alone).
3. ``scenario-document upgrade`` re-exports the package with the target
   release: it locks it, checks the lock with ``uv sync --locked`` and runs
   the package's own tests.
4. The upgraded scenario's preview runs on the target release, and
   ``compare-runs`` compares the two runs.
5. The changes are committed on a branch of their own and a pull request
   is opened or updated; a change of behaviour labels it (or fails the job).

Runs under ``uv run --with pyyaml``: the standard library and PyYAML only.
Every external command goes through :class:`Shell`, which the tests replace.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import yaml

DISTRIBUTION = "autoware-carla-scenario"
#: The STL driver the preview runs the ego with, released with the framework
#: under its version.
DRIVER = "stl-driver"
MANIFEST = "scenario/manifest.yaml"
#: The first release whose STL driver is on PyPI, so the first whose
#: preview runs from its release alone.
FIRST_PREVIEWABLE = "34.12.0"
#: What GitHub answers a push that changes a workflow file with a token that
#: may not (the workflow's own GITHUB_TOKEN never may).
WORKFLOWS_REFUSAL = "without `workflows` permission"
UPGRADE_LABEL = "scenario-upgrade"
CHANGED_LABEL = "scenario-behavior-changed"


def release_key(version: str) -> tuple[int, ...]:
    """*version*'s release numbers (``34.12.0`` -> ``(34, 12, 0)``)."""
    match = re.match(r"\d+(?:\.\d+)*", version)
    return tuple(int(n) for n in match.group(0).split(".")) if match else (0,)


def is_release(version: str) -> bool:
    return re.fullmatch(r"\d+(?:\.\d+)*", version) is not None


@dataclass
class Package:
    root: Path
    scenario_id: str
    distribution: str
    document: Path
    #: The release the package depends on, when it pins one.
    release: Optional[str]
    #: How it depends on the framework: version, git or path.
    source: Optional[str]


def read_package(root: Path) -> Package:
    manifest_path = root / MANIFEST
    if not manifest_path.is_file():
        raise SystemExit(
            f"{manifest_path} not found: package-path must be the folder of a "
            "package `scenario-document export` wrote"
        )
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    scenario = data.get("scenario") or {}
    pin = data.get("autoware_carla_scenario") or {}
    files = data.get("files") or {}
    scenario_id = scenario.get("id")
    if not scenario_id:
        raise SystemExit(f"{manifest_path} names no scenario id")
    package_dir = f"{scenario_id}_scenario"
    version = pin.get("version") or (data.get("generated_by") or {}).get(
        "editor_version"
    )
    return Package(
        root=root,
        scenario_id=scenario_id,
        distribution=scenario.get("package") or package_dir.replace("_", "-"),
        document=root / (files.get("document") or f"src/{package_dir}/document.yaml"),
        release=version if isinstance(version, str) else None,
        source=pin.get("source"),
    )


def document_maps(package: Package) -> Optional[tuple[Path, Path]]:
    """The maps the package's document names (``map.xodr_path`` and
    ``map.lanelet2_path``), when both are files under the package or the
    working directory (the repository's checkout)."""
    try:
        data = yaml.safe_load(package.document.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    section = data.get("map") if isinstance(data, dict) else None
    if not isinstance(section, dict):
        return None
    found: list[Path] = []
    for key in ("xodr_path", "lanelet2_path"):
        value = section.get(key)
        if not isinstance(value, str) or not value:
            return None
        candidates = (
            [Path(value)]
            if Path(value).is_absolute()
            else [
                package.root / value,
                Path.cwd() / value,
            ]
        )
        hit = next((c for c in candidates if c.is_file()), None)
        if hit is None:
            return None
        found.append(hit.resolve())
    return found[0], found[1]


def document_map_source(package: Package) -> Optional[str]:
    """The repository the package's document fetches its map from
    (``map.source``), which the preview resolves itself, or None."""
    try:
        data = yaml.safe_load(package.document.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    section = data.get("map") if isinstance(data, dict) else None
    source = section.get("source") if isinstance(section, dict) else None
    return source if isinstance(source, str) and source else None


class Shell:
    """Runs the commands; the tests replace it."""

    def run(
        self,
        cmd: Sequence[str],
        *,
        cwd: Optional[Path] = None,
        env: Optional[dict[str, str]] = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        shown = re.sub(r"x-access-token:[^@]*@", "x-access-token:***@", " ".join(cmd))
        print(f"+ {shown}", file=sys.stderr, flush=True)
        done = subprocess.run(
            list(cmd),
            cwd=cwd,
            env={**os.environ, **(env or {})},
            text=True,
            capture_output=True,
        )
        if done.stderr:
            sys.stderr.write(done.stderr)
        if check and done.returncode != 0:
            sys.stderr.write(done.stdout)
            raise SystemExit(f"{cmd[0]} exited {done.returncode}")
        return done

    def releases(self, distribution: str) -> set[str]:
        """*distribution*'s releases on PyPI: final ones with files, not yanked."""
        with urllib.request.urlopen(
            f"https://pypi.org/pypi/{distribution}/json", timeout=60
        ) as response:
            data = json.load(response)
        return {
            version
            for version, files in data["releases"].items()
            if is_release(version) and files and not all(f.get("yanked") for f in files)
        }


def latest_release(shell: Shell) -> str:
    """The newest release published for both the framework and its STL
    driver, so that its preview can run: the release workflow publishes
    ``stl-driver`` in jobs of its own, and a release can lack it."""
    both = shell.releases(DISTRIBUTION) & shell.releases(DRIVER)
    if not both:
        raise SystemExit(f"no release of {DISTRIBUTION} has its {DRIVER} on PyPI")
    return max(both, key=release_key)


@dataclass
class Options:
    package_path: Path
    version: str
    xodr: Optional[Path]
    osm: Optional[Path]
    run_tests: bool
    create_pr: bool
    on_behavior_change: str  # "label" or "fail"
    branch_prefix: str
    base: Optional[str]
    labels: list[str]
    token: Optional[str]
    repository: Optional[str]
    work: Path


@dataclass
class Outcome:
    upgraded: bool = False
    before: Optional[str] = None
    after: Optional[str] = None
    #: True, False, or None when the runs were not compared.
    compatible: Optional[bool] = None
    #: Why they were not compared.
    uncompared: Optional[str] = None
    comparison: Optional[dict] = None
    changed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    branch: Optional[str] = None
    pr_url: Optional[str] = None
    reason: Optional[str] = None
    #: Workflow files the upgrade changed but the token could not push, left
    #: as they were (a GITHUB_TOKEN may not change .github/workflows).
    held_workflows: list[str] = field(default_factory=list)


def uvx(version: str, *, preview: bool = False) -> list[str]:
    if preview:
        return [
            "uvx",
            "--from",
            f"{DISTRIBUTION}[mini-carla,rerun]=={version}",
            "--with",
            f"stl-driver=={version}",
            "python",
            "-m",
            "autoware_carla_scenario.authoring.preview",
        ]
    return ["uvx", "--from", f"{DISTRIBUTION}=={version}", "scenario-document"]


def preview(
    shell: Shell, opts: Options, version: str, document: Path, out: Path
) -> Optional[str]:
    """Run *document*'s preview on *version* into *out*; why it could not, or None.

    Without map files the preview runs on the map the document fetches
    (``map.source``)."""
    maps = (
        ["--xodr", str(opts.xodr), "--osm", str(opts.osm)]
        if opts.xodr is not None and opts.osm is not None
        else []
    )
    done = shell.run(
        [*uvx(version, preview=True), str(document), "-o", str(out), *maps],
        check=False,
    )
    if done.returncode != 0:
        return f"the preview on {version} failed (exit {done.returncode})"
    return None


def warnings_of(stderr: str) -> list[str]:
    return [
        line[len("warning: ") :].strip()
        for line in stderr.splitlines()
        if line.startswith("warning: ")
    ]


def upgrade(shell: Shell, opts: Options) -> Outcome:
    package = read_package(opts.package_path)
    target = latest_release(shell) if opts.version == "latest" else opts.version
    out = Outcome(before=package.release, after=target)
    if not is_release(target):
        raise SystemExit(f"version {target!r} is not a release (e.g. 34.18.0)")
    if package.release and release_key(package.release) >= release_key(target):
        out.reason = f"the package is on {package.release} already"
        return out

    # 1. Before.
    work = opts.work
    if opts.xodr is None and opts.osm is None:
        maps = document_maps(package)
        if maps is not None:
            opts.xodr, opts.osm = maps
    before_dir = work / "before"
    if (opts.xodr is None or opts.osm is None) and document_map_source(package) is None:
        out.uncompared = (
            "no maps: the action's xodr and osm inputs are not set, the "
            "files the document's map section names are not in the repository, "
            "and it names no map.source to fetch"
        )
    elif (
        package.source != "version"
        or not package.release
        or not is_release(package.release)
    ):
        out.uncompared = (
            "the package does not depend on a framework release "
            f"({package.source or 'unrecorded'} dependency)"
        )
    elif release_key(package.release) < release_key(FIRST_PREVIEWABLE):
        out.uncompared = (
            f"its release, {package.release}, is older than {FIRST_PREVIEWABLE}, "
            "the first whose preview runs from PyPI"
        )
    else:
        # Both previews need their release's STL driver: without the
        # target's, the one before would be run for nothing.
        drivers = shell.releases(DRIVER)
        missing = [v for v in (package.release, target) if v not in drivers]
        out.uncompared = (
            f"{DRIVER} {missing[0]} is not on PyPI, so the preview cannot run on "
            f"{missing[0]}"
            if missing
            else preview(shell, opts, package.release, package.document, before_dir)
        )

    # 2. The upgrade.
    cmd = [*uvx(target), "upgrade", str(package.root)]
    if not opts.run_tests:
        cmd.append("--no-tests")
    done = shell.run(cmd, env={"SCENARIO_EXPORT_FRAMEWORK_VERSION": target})
    out.warnings = warnings_of(done.stderr)
    status = shell.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "."],
        cwd=package.root,
    ).stdout
    out.changed = [line[3:] for line in status.splitlines() if line.strip()]
    if not out.changed:
        out.reason = f"upgrading to {target} changes nothing"
        return out
    out.upgraded = True

    # 3-4. After, and the comparison.
    if out.uncompared is None:
        after_dir = work / "after"
        out.uncompared = preview(shell, opts, target, package.document, after_dir)
    if out.uncompared is None:
        done = shell.run(
            [
                *uvx(target),
                "compare-runs",
                str(before_dir / "run"),
                str(work / "after" / "run"),
                "--json",
            ],
            check=False,
        )
        if done.returncode in (0, 1):
            out.comparison = json.loads(done.stdout)
            out.compatible = done.returncode == 0
        else:
            out.uncompared = (
                f"compare-runs could not read the runs (exit {done.returncode})"
            )
    return out


def pr_title(package: Package, out: Outcome) -> str:
    return (
        f"chore: upgrade {package.distribution} to autoware-carla-scenario {out.after}"
    )


def pr_body(package: Package, out: Outcome) -> str:
    lines = [
        f"Upgrades `{package.distribution}` from autoware-carla-scenario "
        f"**{out.before or 'an unrecorded release'}** to **{out.after}** with "
        "`scenario-document upgrade`: the package exported again from its "
        "document, locked, checked with `uv sync --locked` and its own tests.",
        "",
        "### The scenario before and after",
        "",
    ]
    if out.compatible is True:
        drift = max((out.comparison or {}).get("max_drift_m", {}).values(), default=0.0)
        lines.append(
            "✅ **Compatible**: the preview on both releases (mini-carla with the "
            f"STL driver) agrees; the largest drift is {drift:.3f} m."
        )
    elif out.compatible is False:
        lines.append(
            "⚠️ **The upgrade changed what the scenario does** "
            "(`compare-runs` on the preview of both releases):"
        )
        lines.append("")
        lines.extend(f"- {b}" for b in (out.comparison or {}).get("breaking", []))
    else:
        lines.append(f"Not compared: {out.uncompared}.")
    notes = (out.comparison or {}).get("notes", [])
    if notes:
        lines += ["", "Notes:", ""] + [f"- {n}" for n in notes]
    lines += ["", "### Changed files", ""] + [f"- `{p}`" for p in out.changed]
    if out.held_workflows:
        lines += [
            "",
            "### Workflows left as they were",
            "",
            "The upgrade also changes these, but the token that pushed this "
            "branch may not change workflow files (GitHub refuses that to the "
            "workflow's own `GITHUB_TOKEN`), so they are left on the release "
            "they were exported with, which still upgrades the package: ",
            "",
        ]
        lines += [f"- `{p}`" for p in out.held_workflows]
        lines += [
            "",
            "Bring them up to date by hand (`scenario-document upgrade` writes "
            "them), or store a token that may change workflows (a GitHub App's "
            "with the Workflows permission, or a personal access token with the "
            "`workflow` scope) as the `SCENARIO_UPGRADE_TOKEN` secret.",
        ]
    if out.warnings:
        lines += ["", "### Warnings", ""] + [f"- {w}" for w in out.warnings]
    lines += [
        "",
        "The wheelhouse is not rebuilt: run `scenario-document export` for one.",
        "",
        "---",
        "_Opened by the `upgrade-scenario-package` action of "
        "[autoware_carla_scenario](https://github.com/autowarefoundation/autoware_carla_scenario)._",
    ]
    return "\n".join(lines) + "\n"


def open_pull_request(
    shell: Shell, opts: Options, package: Package, out: Outcome
) -> None:
    """Commit the upgrade on its own branch, push it and open or update its PR."""
    repo = opts.repository
    if not repo or not opts.token:
        raise SystemExit("creating the pull request needs the repository and a token")
    root = package.root
    top = Path(
        shell.run(["git", "rev-parse", "--show-toplevel"], cwd=root).stdout.strip()
    )
    base = (
        opts.base
        or shell.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=top
        ).stdout.strip()
    )
    branch = f"{opts.branch_prefix}{out.after}"
    out.branch = branch
    git_env = {
        "GIT_AUTHOR_NAME": "github-actions[bot]",
        "GIT_AUTHOR_EMAIL": "41898282+github-actions[bot]@users.noreply.github.com",
        "GIT_COMMITTER_NAME": "github-actions[bot]",
        "GIT_COMMITTER_EMAIL": "41898282+github-actions[bot]@users.noreply.github.com",
    }
    shell.run(["git", "checkout", "-B", branch], cwd=top)
    shell.run(["git", "add", "-A", "--", str(root)], cwd=top)
    shell.run(
        [
            "git",
            "commit",
            "-m",
            pr_title(package, out),
            "-m",
            f"Generated by `scenario-document upgrade` ({out.before} -> {out.after}).",
        ],
        cwd=top,
        env=git_env,
    )
    # The branch is the action's own: each run replaces it with one commit on
    # the base. The token is passed in the URL, ahead of what actions/checkout
    # persisted (cleared), so a token that triggers workflows can be used.
    push = [
        "git",
        "-c",
        "http.https://github.com/.extraheader=",
        "push",
        "--force",
        f"https://x-access-token:{opts.token}@github.com/{repo}.git",
        f"HEAD:refs/heads/{branch}",
    ]
    done = shell.run(push, cwd=top, check=False)
    if done.returncode != 0 and WORKFLOWS_REFUSAL in done.stderr + done.stdout:
        # The upgrade re-pins the generated workflow, which the workflow's own
        # GITHUB_TOKEN may never push: commit the rest without it.
        held = shell.run(
            ["git", "diff", "--name-only", "HEAD~1", "HEAD", "--", ".github/workflows"],
            cwd=top,
        ).stdout.split()
        if held:
            out.held_workflows = held
            shell.run(["git", "reset", "--soft", "HEAD~1"], cwd=top)
            shell.run(
                [
                    "git",
                    "restore",
                    "--staged",
                    "--worktree",
                    "--source=HEAD",
                    "--",
                    *held,
                ],
                cwd=top,
            )
            shell.run(
                [
                    "git",
                    "commit",
                    "-m",
                    pr_title(package, out),
                    "-m",
                    f"Generated by `scenario-document upgrade` ({out.before} -> "
                    f"{out.after}), but for {', '.join(held)}: the token may not "
                    "change workflows.",
                ],
                cwd=top,
                env=git_env,
            )
            done = shell.run(push, cwd=top, check=False)
    if done.returncode != 0:
        sys.stderr.write(done.stdout)
        raise SystemExit(f"git push exited {done.returncode}")
    gh_env = {"GH_TOKEN": opts.token}
    owner = repo.split("/")[0]
    existing = json.loads(
        shell.run(
            [
                "gh",
                "api",
                f"repos/{repo}/pulls?head={owner}:{branch}&state=open",
            ],
            env=gh_env,
        ).stdout
    )
    body_file = opts.work / "pr-body.md"
    body_file.write_text(pr_body(package, out), encoding="utf-8")
    if existing:
        number = existing[0]["number"]
        pr = json.loads(
            shell.run(
                [
                    "gh",
                    "api",
                    "-X",
                    "PATCH",
                    f"repos/{repo}/pulls/{number}",
                    "-f",
                    f"title={pr_title(package, out)}",
                    "-F",
                    f"body=@{body_file}",
                ],
                env=gh_env,
            ).stdout
        )
    else:
        pr = json.loads(
            shell.run(
                [
                    "gh",
                    "api",
                    f"repos/{repo}/pulls",
                    "-f",
                    f"title={pr_title(package, out)}",
                    "-f",
                    f"head={branch}",
                    "-f",
                    f"base={base}",
                    "-F",
                    f"body=@{body_file}",
                ],
                env=gh_env,
            ).stdout
        )
    out.pr_url = pr["html_url"]
    labels = [UPGRADE_LABEL, *opts.labels]
    if out.compatible is False:
        labels.append(CHANGED_LABEL)
    label_args = [arg for label in labels for arg in ("-f", f"labels[]={label}")]
    shell.run(
        ["gh", "api", f"repos/{repo}/issues/{pr['number']}/labels", *label_args],
        env=gh_env,
    )
    if out.compatible is not False:
        # A label an earlier run put on: this run's upgrade kept the scenario.
        shell.run(
            [
                "gh",
                "api",
                "-X",
                "DELETE",
                f"repos/{repo}/issues/{pr['number']}/labels/{CHANGED_LABEL}",
            ],
            env=gh_env,
            check=False,
        )


def summary(package: Package, out: Outcome) -> str:
    if not out.upgraded:
        return f"### {package.distribution}: nothing to upgrade\n\n{out.reason}.\n"
    head = f"### {package.distribution}: {out.before} → {out.after}\n\n"
    if out.pr_url:
        head += f"Pull request: {out.pr_url}\n\n"
    return head + pr_body(package, out)


def write_outputs(out: Outcome) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    values = {
        "upgraded": str(out.upgraded).lower(),
        "from": out.before or "",
        "to": out.after or "",
        "compatible": "" if out.compatible is None else str(out.compatible).lower(),
        "branch": out.branch or "",
        "pr-url": out.pr_url or "",
    }
    with open(path, "a", encoding="utf-8") as f:
        for key, value in values.items():
            f.write(f"{key}={value}\n")


def parse(argv: Optional[Sequence[str]]) -> Options:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--package-path", default=".")
    p.add_argument("--version", default="latest")
    p.add_argument("--xodr", default="")
    p.add_argument("--osm", default="")
    p.add_argument("--run-tests", default="true")
    p.add_argument("--create-pr", default="true")
    p.add_argument("--on-behavior-change", default="label", choices=("label", "fail"))
    p.add_argument("--branch-prefix", default="scenario-upgrade/")
    p.add_argument("--base", default="")
    p.add_argument("--labels", default="")
    p.add_argument("--work", default="")
    a = p.parse_args(argv)

    def path(value: str) -> Optional[Path]:
        return Path(value).resolve() if value else None

    return Options(
        package_path=Path(a.package_path).resolve(),
        version=a.version.strip() or "latest",
        xodr=path(a.xodr),
        osm=path(a.osm),
        run_tests=a.run_tests == "true",
        create_pr=a.create_pr == "true",
        on_behavior_change=a.on_behavior_change,
        branch_prefix=a.branch_prefix,
        base=a.base or None,
        labels=[s.strip() for s in re.split(r"[,\n]", a.labels) if s.strip()],
        token=os.environ.get("UPGRADE_TOKEN") or None,
        repository=os.environ.get("GITHUB_REPOSITORY") or None,
        work=Path(a.work)
        if a.work
        else Path(tempfile.mkdtemp(prefix="scenario-upgrade-")),
    )


def main(argv: Optional[Sequence[str]] = None, shell: Optional[Shell] = None) -> int:
    opts = parse(argv)
    shell = shell or Shell()
    opts.work.mkdir(parents=True, exist_ok=True)
    out = upgrade(shell, opts)
    package = read_package(opts.package_path)
    fail = out.compatible is False and opts.on_behavior_change == "fail"
    if out.upgraded and opts.create_pr and not fail:
        open_pull_request(shell, opts, package, out)
    text = summary(package, out)
    print(text)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as f:
            f.write(text)
    write_outputs(out)
    if fail:
        print(
            "::error::The upgrade changed what the scenario does; no pull request "
            "was opened (on-behavior-change: fail).",
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
