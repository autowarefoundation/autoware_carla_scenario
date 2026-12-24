# `upgrade-scenario-package`

Keep an exported Scenario Package on the newest autoware-carla-scenario
release. The package is the one `scenario-document export` (or the Scenario
Editor) wrote. The action:

1. reads the package's release from `scenario/manifest.yaml`, and stops if it
   is already on the target release;
2. runs the scenario's preview on that release: mini-carla with the STL
   driver, both from PyPI;
3. upgrades the package with `scenario-document upgrade`, which exports it
   again from its document, locks it, checks the lock with
   `uv sync --locked` and runs the package's own tests;
4. runs the upgraded scenario's preview on the target release and compares
   the two runs with `compare-runs`;
5. commits the upgrade on its own branch, `scenario-upgrade/<release>`, and
   opens a pull request, or updates the open one.

The pull request lists the changed files and whether the scenario still does
what it did. An upgrade that changed the scenario's behaviour is labelled
`scenario-behavior-changed`, or, with `on-behavior-change: fail`, it fails
the step and opens no pull request.

`scenario-document export` writes this workflow into the package
(`.github/workflows/upgrade-scenario-package.yml`, pinned to the exporting
release; every upgrade pins it to the new one). Commit it with the package,
or export with `--no-upgrade-workflow` to leave it out. By hand, in the
package's repository:

```yaml
name: Upgrade the scenario package
on:
  schedule:
    - cron: "17 3 * * 1"   # weekly
  workflow_dispatch:
permissions:
  contents: write
  pull-requests: write
jobs:
  upgrade:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
      - uses: autowarefoundation/autoware_carla_scenario/.github/actions/upgrade-scenario-package@vX.Y.Z
        with:
          # The scenario's map. Optional: by default, the files the
          # document's map section names, if they are in the repository,
          # or else the map it fetches (map.source).
          xodr: maps/my_map.xodr
          osm: maps/my_map.osm
```

What to know before using it:

- **Version.** The action upgrades to `version`, by default `latest`, the
  newest release on PyPI whose STL driver (`stl-driver`, published by jobs
  of its own) is on PyPI too. That is independent of the ref you pin the
  action to.
- **Package location.** If the package is not at the repository's root,
  give its folder as `package-path`.
- **Which runs are compared.** The comparison needs the package's release to
  be 34.12.0 or later, the first whose STL driver is on PyPI, and both
  releases' `stl-driver` to be on PyPI. It also needs a package that depends
  on a release, not on a git commit or a local path.
  Otherwise the upgrade runs uncompared, and the pull request says why.
- **Allow Actions to open pull requests.** By default the workflow's
  `GITHUB_TOKEN` may not open pull requests. Turn on *Settings → Actions →
  General → Allow GitHub Actions to create and approve pull requests* (for an
  organization's repository, the organization may have to allow it first).
  Otherwise the branch is pushed but opening the pull request fails with 403.
  A token passed as `token` does not need the setting.
- **Schedule.** GitHub turns off a public repository's scheduled workflows
  after 60 days without activity; `workflow_dispatch` runs the upgrade by
  hand. Run it by hand once after adding the workflow, to see the first pull
  request open.
- **Token.** A pull request opened with the workflow's own `GITHUB_TOKEN`
  starts no workflows. To have the package's CI run on the pull request,
  pass a GitHub App's or a personal access token (contents and pull-requests
  write) as `token`.
- **Workflow files.** GitHub refuses a `GITHUB_TOKEN` push that changes a
  file under `.github/workflows/`, and the upgrade re-pins the exported
  workflow to its release. When the push is refused for that, the action
  pushes the upgrade without the workflow files, which stay as they were (the
  old pin still upgrades the package), and the pull request lists them. A
  `token` with the `workflow` scope (a GitHub App's Workflows permission)
  pushes them too.
- **Branch.** The branch belongs to the action: each run replaces it with
  one commit on the base.
- **Dry run.** `create-pr: "false"` leaves the upgrade in the working tree.
  Use it for a dry run, or for a workflow that opens the pull request itself.

Inputs and outputs are described in [`action.yml`](action.yml). The
`scenario-upgrade` workflow runs the action on a package exported with
34.12.0. `test_upgrade_action.py` checks the script on a fake shell,
including the pull request it opens.
