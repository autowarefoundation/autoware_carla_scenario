# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository holds `autoware_carla_scenario`, a CARLA scenario-testing framework for Autoware. It was split out of [`autoware_lanelet2_to_opendrive`](https://github.com/hakuturu583/autoware_lanelet2_to_opendrive), the Lanelet2-to-OpenDRIVE converter, but does not depend on it: Lanelet2 and OpenDRIVE maps are loaded as two independent coordinate systems, related only through CARLA world coordinates. Nothing in the package may import the converter (`test_workspace_dependencies.py` checks this). The project uses the modern Python packaging tool `uv` for dependency management and builds.

## Development Environment Setup

This project uses `uv` (version 0.9.7+) for Python package management. Ensure uv is installed before working with this codebase.

### Key Commands

```bash
# Install dependencies
uv pip install -e .

# Sync dependencies from lock file
uv sync

# Add a new dependency
uv add <package_name>

# Add a development dependency
uv add --dev <package_name>

# Run Python scripts
uv run python <script.py>

# Create virtual environment (if needed)
uv venv
```

## Local Test Verification

**IMPORTANT**: Run the tests on the host with `uv`. There is no container.

### Why

Every dependency, including the Lanelet2 Python API, installs from a prebuilt
wheel. `lanelet2` and `autoware_lanelet2_extension_python` come from
[`simple-lanelet2`](https://github.com/hakuturu583/simple_lanelet2), which
replaced `lanelet2-python-api-for-autoware` — that one was built from source
against the system Boost, which is why the repository used to need a pinned
Ubuntu 22.04 image, an apt step in CI, and a Python 3.10 cap.

### How

```bash
# Run the full pytest suite (matches CI's `test` job)
uv run pytest -n auto

# Fast iteration loop: only re-run tests whose executed code changed.
# Opt-in -- testmon never re-selects tests that depend on the set of files
# or on docs text (e.g. the docs-matching tests), or whose constants or
# dataclass defaults changed, so a green --testmon run does not mean CI is green.
uv run pytest --testmon

# Run a single test file
uv run pytest autoware_carla_scenario/test/carla_scenario/test_coordinate.py

# Run pre-commit on all files (matches CI's `lint-and-format` job)
uv run pre-commit run --all-files
```

### Instructions for Claude Code

When the user asks to "run the tests", "verify locally", or otherwise validate a
change end-to-end:

1. Run `uv sync --dev` once, then `uv run pytest -n auto`. No apt packages, no
   Docker; a Rust toolchain (cargo, stable) for the workspace's `stl_driver`
   member, which maturin builds.
2. `uv run pytest` selects every test, as the nightly CI run does. A pull
   request's CI runs only the tests its change can break, by the nightly run's
   testmon record (`autoware_carla_scenario/test/select_tests.py`; the job's
   summary says how many), and every test when a map or another data file
   (the run configuration in `examples/conf/` aside), a `pyproject.toml`, the
   lock or a `conftest.py` changes. Run the whole suite on a branch with the
   CI workflow's "Run workflow".
   Before opening a PR, run what CI runs: `uv run pytest -n auto -o addopts= -m "not slow"`.
3. Prefer a targeted `uv run pytest <file>` while iterating — the `slow`
   tests that build a wheelhouse take minutes.
4. Static checks (`ruff`, `ruff-format`, `mypy --ignore-missing-imports`) are
   still the fastest signal and should be used first. Ruff targets `py310`
   and bans names missing on 3.10 (`typing.Self`, `assert_never`, ...; import
   them from `typing_extensions`). mypy cannot be pinned to 3.10 because
   numpy's stubs use 3.12 syntax, so 3.10 is otherwise only checked in CI.

### Rationale

- **Reproducibility**: CI runs the same commands on `ubuntu-24.04` (and
  `ubuntu-24.04-arm`).
- **Fewer moving parts**: no image to rebuild when a dependency changes.
- **Fast iteration**: the whole environment is one `uv sync` away.

## Pre-commit Hooks and Lint Checking

**CRITICAL**: This project uses pre-commit hooks to ensure code quality and prevent lint errors. All commits must pass these checks before being pushed.

### Installation

Pre-commit hooks must be installed in your local repository before making any commits:

```bash
# Install pre-commit (if not already installed)
pip install pre-commit

# Install the git hook scripts
pre-commit install
```

### Usage

#### Automatic Checking (Recommended)
Once installed, pre-commit hooks run automatically on every `git commit`. The commit will be blocked if any checks fail.

#### Manual Checking
You can manually run pre-commit checks before committing:

```bash
# Run on all files
pre-commit run --all-files

# Run on staged files only
pre-commit run

# Run on specific files
pre-commit run --files <file1> <file2>
```

### Common Lint Errors and Fixes

If pre-commit hooks fail:

1. **Review the error messages** - They usually indicate what needs to be fixed
2. **Let pre-commit auto-fix when possible** - Many formatters (like black, isort) automatically fix issues
3. **Stage the auto-fixed changes**:
   ```bash
   git add -u
   ```
4. **Retry the commit**:
   ```bash
   git commit
   ```

### Important Notes for Claude Code

**MANDATORY**: When working with this repository through Claude Code:

1. **Always install pre-commit hooks** at the start of any work session:
   ```bash
   pre-commit install
   ```

2. **Never bypass pre-commit hooks** with `--no-verify` flag (this is already prohibited in Git Operation Restrictions)

3. **CRITICAL: Auto-format code BEFORE committing** to prevent CI/CD failures:
   ```bash
   # Step 1: Run pre-commit on all files to auto-fix formatting issues
   pre-commit run --all-files

   # Step 2: If files were modified, stage the changes
   git add -u

   # Step 3: Now commit (pre-commit will pass because code is already formatted)
   git commit -m "your message"
   ```

   **Rationale**: GitHub Actions fails when pre-commit hooks modify files (exit code 1). By running `pre-commit run --all-files` before committing, formatters like `ruff-format` will fix issues locally first, preventing CI failures.

4. **Automated workflow for code generation and PR creation**:

   When generating code and creating a PR, **ALWAYS** follow this sequence:

   ```bash
   # 1. Make code changes (via Write/Edit tools)

   # 2. Auto-format all files
   pre-commit run --all-files

   # 3. Stage all changes (including formatter modifications)
   git add -u

   # 4. Commit with proper message
   git commit -m "feat: your feature description

   Co-Authored-By: Claude <noreply@anthropic.com>"

   # 5. Push to remote
   git push -u origin branch-name

   # 6. Create PR using gh CLI
   gh pr create --title "..." --body "..."
   ```

5. **If a commit fails due to lint errors**:
   - Review the error output
   - Run `pre-commit run --all-files` to let formatters auto-fix
   - Stage the fixes with `git add -u`
   - Retry the commit (without `--no-verify`)

   **NEVER** bypass hooks with `--no-verify` even if the commit fails multiple times.

6. **Common pre-commit hooks in this project**:
   - **ruff**: Python linting (checks code style, imports, etc.)
   - **ruff-format**: Python code formatting (auto-fixes formatting issues)
   - **mypy**: Static type checking
   - **trailing-whitespace**: Remove trailing whitespace
   - **end-of-file-fixer**: Ensure files end with newline
   - **check-yaml**: Validate YAML syntax
   - **check-toml**: Validate TOML syntax
   - **debug-statements**: Detect debug statements like `breakpoint()`
   - **mixed-line-ending**: Detect mixed line endings

7. **Understanding pre-commit hook results**:
   - **Passed**: Hook found no issues
   - **Failed (files were modified by this hook)**: Hook auto-fixed issues - you MUST stage changes with `git add -u` and retry
   - **Failed (errors found)**: Manual fixes required - review output and fix issues

### Rationale

- **Prevents CI/CD failures**: Catching lint errors locally before pushing
- **Maintains code quality**: Consistent formatting and style across the codebase
- **Saves time**: Faster feedback than waiting for GitHub Actions
- **Collaborative safety**: Ensures all contributors follow the same standards
- **Professional development**: Industry best practice for Python projects

## Project Structure

- `autoware_carla_scenario/` - The framework package (a uv workspace member, with `stl_driver`)
  - `src/autoware_carla_scenario/` - Package sources
  - `test/` - pytest suite
  - `docs/`, `mkdocs.yml` - Documentation
- `data/` - The nishishinjuku fixture map (Lanelet2 `.osm` and its committed OpenDRIVE `.xodr`) shared by the tests and the example configs
- `examples/scenario_package_template/` - A standalone scenario package to copy
- `stl_driver/` - The STL policy, a simulated ego for tuning scenarios. A workspace member built by maturin from Rust (a PyO3 binding, `stl_driver/python/`, of the core in `stl_driver/core/`), so `uv sync` needs a Rust toolchain; the framework never depends on it (`test_workspace_dependencies.py`), so installing the framework does not. It is in the workspace's environment, so `uv run scenario ... driver.policy=stl_driver.policy:...` finds it; its own suite runs from that directory (`cd stl_driver && uv run pytest`, and `cargo test` for the core). It is published to PyPI as `stl-driver` with the framework, under its version: `release.yml` bumps both (`test_stl_driver_dependencies.py` checks they agree) (`stl_driver/README.md`)
- `commonroad_metrics/` - The CommonRoad worker: CriMe's criticality measures and CommonRoad-Reach's drivable area, behind the framework's CommonRoad metrics (`crime_ttc_s`, `reach_drivable_area_m2`, ...; docs/metrics.md). A project of its own with its own `uv.lock`, excluded from the workspace because commonroad-io pins protobuf 3 and CommonRoad-Reach builds for CPython 3.10-3.11 only; the framework runs it as a process (`autoware_carla_scenario/commonroad/`) and speaks JSON lines to it. Test it from that directory (`uv sync && uv run pytest`)
- The scenario-writing agent skills (`write-scenario`, `review-scenario`, `debug-concrete-scenario` and the `scenario-*` knowledge they build on) ship in the package, `autoware_carla_scenario/src/autoware_carla_scenario/agent/skills/`, one directory per skill, agent-neutral (no Claude Code-only tool names; the framework's source as `<framework>/`, so they work in a scenario package's repository too). `scenario-agent` (the `agent` extra) installs them -- each a bundled skill of agent-skill-installer (`SkillProject` with `bundled_skill_path`), copied from the installed package -- into Claude Code or Codex in the Git repository holding the working directory and starts the agent (`uv run scenario-agent claude "..."`; docs/coding_agents.md). The installer writes a discoverability block per skill at the end of this file and of `AGENTS.md`: those blocks are generated -- edit the skill's `description` and re-run `scenario-agent <agent> --install-only` for both agents (`test_agent_skills.py` checks they match)
- `web_editor/` - The Scenario Editor, a static web app published with the docs at `<site>/<version>/editor/`, with `<site>/editor/` forwarding to the newest (no server; design: `web_editor/DESIGN.md`)
  - `app/` - TypeScript/Preact/Vite SPA (`npm ci && npm run test`, `npm run build:site` builds it into `docs/editor/`). Its forms come from `app/src/generated/editor_schema.json`, generated by `uv run scenario-document schema -o web_editor/app/src/generated/editor_schema.json` (a test checks it is current)
  - `pyodide/` - The preview's Python side: `bundle.py` assembles what the browser's preview worker loads (Pyodide's core and packages, the framework's wheel, `stl_driver`'s Pyodide wheel and the rest of the run's closure; PyPI pins in `pins.json`) into one directory served as `<site>/editor/wheels/`; `run.mjs` runs a document with it under Node, and `compare.py` compares that run with a native one (the Web Editor workflow's `preview` job). The preview is the framework itself (`authoring/preview.py`, `server.backend=in_process`, the STL driver), not a re-implementation (#3570; `web_editor/DESIGN.md`)
- `.github/actions/pack-scenario-image/` - Composite action that packs a scenario package into an image
- `pyproject.toml` - Workspace root: dev dependencies and tool configuration
- `uv.lock` - Locked dependency versions for reproducible builds

## Dependencies

- **simple-lanelet2** (>=1.5) - Provides `lanelet2` and
  `autoware_lanelet2_extension_python` as a single prebuilt wheel
- **typesafe-carla** (==1.8.1, pinned with the `mini-carla` extra's
  **mini-carla**, released with it under the same version: bump the two
  together; `server.backend=mini_carla` runs on it, docs/mini_carla.md) - The CARLA client (CARLA 1.0 by default; Linux
  x86_64 and aarch64), imported as `import typesafe_carla.carla as carla`.
  From 1.0 it is a fully annotated Python package (`py.typed`) over a native
  library its wheel carries, so installing it compiles nothing; its
  compatibility shortcuts are `@deprecated` (ty's `deprecated` rule).
  The official `carla` package is not a dependency and must not be imported.
- **openodd-py** (>=0.49) - Everything OpenODD: the ODD model, the
  OpenODD reader, versions, the bundled default ODD, the sampler, and
  coverage (cover items, the collector, the coverage file, the merged report,
  the COD export) -- `import openodd`, an abi3 wheel on a Rust core. This
  package is its CARLA backend: `odd/backend.py`'s `CarlaBackend` derives
  `openodd.Backend` (the CARLA/Lanelet2 probes, the `measure:` reader, the
  knobs the sampler sets, where the ego is); the `odd/` and `coverage/`
  modules re-export openodd. OpenODD and coverage semantics belong in
  openodd_py, not here. The weather rules -- the distributions of the road's
  grip and of the drivers' visibility -- are the backend's conditional
  distributions (`CarlaBackend.rules`, `weather_rules.yaml`, docs/odd.md
  "Weather rules"), which openodd reads (rules version 3) and a run replaces with
  `environment.rules`. Tune them there, not in code.
- Python 3.10 through 3.14. `autoware_carla_scenario` declares
  `requires-python = ">=3.10,<3.15"` -- the comment on that line is the
  canonical explanation. A pull request runs the suite on the floor and the
  ceiling, 3.10 and 3.14 (on x86_64 and on aarch64); the nightly run on
  master adds 3.11, 3.12 and 3.13 on x86_64 (`.github/workflows/ci.yml`)

## Static Check (ty)

Scenarios are type-checked with [ty](https://github.com/astral-sh/ty) before
they run (`autoware_carla_scenario/typecheck/`, `docs/typecheck.md`). The check
writes a small driver that builds the scenario from its YAML config and runs
ty on it and on the scenario's package; mypy adds the two codes ty does not
report (`comparison-overlap`, `str-format`: `typecheck/mypy_pass.py`). So:

- The framework is checked from its own annotations: there is no model to
  keep in step. Annotate the public API precisely; an `Any` the check meets
  checks nothing.
- The CARLA API is typesafe_carla's (the `typesafe-carla` package): code
  imports it as `import typesafe_carla.carla as carla` (never `import carla`).
  ty reads the package's own annotations: a misspelled CARLA method or a
  wrong argument type is an error, and so (in a scenario,
  `typecheck/ty_scenario.toml`) is a compatibility shortcut ty reports as
  `deprecated`: narrow with `as_vehicle()`, `as_sensor()`, ... first.
- A scenario class declares the attributes it assigns on `self` at class level
  (`_config: MyConfig`): a bare annotation, so nothing changes at run time.
- The framework's own source is checked too (`uv run scenario-check --library`,
  every module of the package but the generated `_proto` code, with
  `typecheck/ty_library.toml`). A new module needs no entry anywhere; it has
  to pass. Silence a diagnostic only where ty is wrong, with
  `# ty: ignore[<rule>]` and a comment saying why.
- `ty` is a pinned run-time dependency (`ty==...` in the package's
  `pyproject.toml`): bump it deliberately, and fix what the new version
  reports in the same change.

## Development Guidelines

1. Type hints should be used throughout the codebase (package includes py.typed marker)
2. Follow Python 3.10 syntax and features
3. The package name uses hyphens externally (`autoware-carla-scenario`) but underscores internally (`autoware_carla_scenario`)
4. Use uv for all dependency management operations rather than pip directly

## Language Policy

**IMPORTANT**: All project content must be written in English.

This applies to:
- **Documentation**: All `.md` files, docstrings, README files, and user-facing documentation
- **Source Code**: All variable names, function names, class names, and code identifiers
- **Comments**: All inline comments, block comments, and code explanations
- **Commit Messages**: All git commit messages and PR descriptions
- **Issue and PR Discussions**: All GitHub issue reports and pull request communications

### Rationale:
- Ensures accessibility for the global open-source community
- Facilitates collaboration among international contributors
- Maintains consistency across the codebase
- Enables better integration with international tools and AI assistants
- Follows industry best practices for open-source projects

### Exceptions:
- Test data or fixtures that specifically require non-English text
- Localization files (if the project supports multiple languages in the UI)
- Citations or references to non-English sources (should include English translation)

## GitHub Issue and Pull Request Templates

**IMPORTANT**: This project uses GitHub issue and pull request templates to maintain consistency and quality in project communications.

### Template Files

- **Pull Request Template**: `.github/PULL_REQUEST_TEMPLATE.md`
- **Bug Report Template**: `.github/ISSUE_TEMPLATE/bug_report.md`
- **Feature Request Template**: `.github/ISSUE_TEMPLATE/feature_request.md`
- **Template Configuration**: `.github/ISSUE_TEMPLATE/config.yml`

### Style Reference

See [tier4/autoware_lanelet2_to_opendrive PR #133](https://github.com/tier4/autoware_lanelet2_to_opendrive/pull/133) as an example of the project's established PR description style with emoji indicators (🐛 ✨ ♻️ 🔍 🛠️ ✅ 📊 ⚠️ 📝) and comprehensive documentation.

### Instructions for Claude Code

**MANDATORY**: When creating PRs or issues through Claude Code:

1. **Read the appropriate template file first**
   - For PRs: Read `.github/PULL_REQUEST_TEMPLATE.md` and use its structure
   - For bug reports: Read `.github/ISSUE_TEMPLATE/bug_report.md` and follow its format
   - For feature requests: Read `.github/ISSUE_TEMPLATE/feature_request.md` and follow its format

2. **Follow template structure exactly**
   - Fill out all required sections in the template
   - Delete optional sections marked as "delete if not applicable"
   - Use emoji indicators as specified in the template
   - Include code examples with syntax highlighting where appropriate
   - Use checkboxes for lists where indicated

3. **Maintain Language Policy**
   - All PR/issue content must be in English
   - Use clear, professional technical writing

4. **Ensure pre-commit compliance**
   - All pre-commit checks must pass before creating the PR
   - Include `Co-Authored-By: Claude <noreply@anthropic.com>` if assisted by Claude

5. **Add version bump label**
   - **MANDATORY**: Every PR must have exactly one version bump label
   - Choose the appropriate label based on semantic versioning:
     - `bump patch`: Bug fixes, documentation updates, minor changes (0.0.X)
     - `bump minor`: New features, non-breaking enhancements (0.X.0)
     - `bump major`: Breaking changes, major refactoring (X.0.0)
   - Add the label when creating the PR using: `gh pr create --label "bump patch"`
   - **Important**: The `Check Version Bump Label` GitHub Action will fail if no version bump label is present
   - **Default recommendation**: Use `bump patch` if uncertain about the appropriate level

### Rationale

- **Consistency**: Standardized format across all PRs and issues
- **Quality**: Ensures all necessary information is provided
- **Efficiency**: Reviewers can quickly understand changes
- **Documentation**: PRs serve as historical record of design decisions
- **Professional standards**: Follows industry best practices for open-source projects

## GitHub Actions and Automated PR Creation

**CRITICAL**: This section describes the mandatory workflow for creating PRs to ensure all GitHub Actions checks pass.

### Problem: Pre-commit Formatting in CI/CD

GitHub Actions runs `pre-commit run --all-files` in the `lint-and-format` job. If any hook modifies files (e.g., `ruff-format` reformats code), the job **fails with exit code 1** even though the formatting is correct. This is because:

1. Pre-commit hooks modify files during CI
2. Modified files indicate the committed code was not properly formatted
3. GitHub Actions interprets this as a failure

**Example failure from PR #160**:
```
ruff-format..............................................................Failed
- hook id: ruff-format
- files were modified by this hook

1 file reformatted, 50 files left unchanged
##[error]Process completed with exit code 1.
```

### Solution: Pre-format Code Before Committing

**MANDATORY**: Claude Code must **ALWAYS** run formatters locally before committing code, ensuring that the code pushed to GitHub is already formatted correctly.

### Automated PR Creation Workflow

When creating a PR (manually or through automation), **STRICTLY FOLLOW** this sequence:

```bash
# 1. Complete all code changes using Write/Edit tools

# 2. Format all files before committing
#    This step is CRITICAL to prevent CI failures
pre-commit run --all-files

# 3. Check if formatters modified any files
#    If "files were modified by this hook" appears, proceed to step 4
#    If all hooks passed, proceed to step 5

# 4. Stage formatter changes
git add -u

# 5. Commit with proper message (hooks will pass now)
git commit -m "feat: your feature description

Co-Authored-By: Claude <noreply@anthropic.com>"

# 6. Push to remote branch
git push -u origin feature-branch-name

# 7. Create PR using gh CLI with template and version bump label
gh pr create --title "..." --body "..." --label "bump patch"
# Note: Choose the appropriate label:
#   - "bump patch" for bug fixes and minor changes
#   - "bump minor" for new features
#   - "bump major" for breaking changes
```

### Detailed Step-by-Step Instructions for Claude Code

When you are asked to create a PR or when you autonomously decide to create a PR:

1. **After writing/editing code files**:
   - Use Write/Edit tools to make all necessary code changes
   - Do NOT commit yet

2. **Run pre-commit formatters**:
   ```bash
   pre-commit run --all-files
   ```
   - This will auto-format code using `ruff-format`, `ruff`, etc.
   - Watch for "files were modified by this hook" messages
   - If any hook reports modifications, proceed to step 3
   - If all hooks pass without modifications, proceed to step 4

3. **Stage formatter modifications** (if any hooks modified files):
   ```bash
   git add -u
   ```
   - This stages all tracked file modifications
   - Includes formatting changes made by pre-commit hooks

4. **Commit with formatted code**:
   ```bash
   git commit -m "feat: implement feature X

   Detailed explanation of changes.

   Co-Authored-By: Claude <noreply@anthropic.com>"
   ```
   - Pre-commit hooks run again but will pass immediately
   - Code is already formatted from step 2

5. **Push to remote**:
   ```bash
   git push -u origin feature-branch-name
   ```

6. **Create PR with version bump label**:
   - Read `.github/PULL_REQUEST_TEMPLATE.md` first
   - Use `gh pr create` with appropriate title, body, and **version bump label**
   - Follow template structure and emoji conventions
   - **MANDATORY**: Add one of the following labels:
     - `--label "bump patch"` for bug fixes and minor changes (default if uncertain)
     - `--label "bump minor"` for new features
     - `--label "bump major"` for breaking changes
   - Example: `gh pr create --title "feat: add new feature" --body "..." --label "bump minor"`

### Common Errors and Solutions

#### Error: "ruff-format failed - files were modified by this hook"

**Cause**: Code was not formatted before committing

**Solution**:
```bash
# Run pre-commit to format
pre-commit run --all-files

# Stage the formatting changes
git add -u

# Create a new commit OR amend if not pushed yet
git commit -m "style: apply ruff formatting"

# Push
git push
```

#### Error: "lint-and-format job failed in GitHub Actions"

**Cause**: Committed code does not pass pre-commit checks

**Solution**:
1. Pull the branch locally
2. Run `pre-commit run --all-files`
3. Fix any remaining errors manually
4. Stage changes with `git add -u`
5. Commit and push
6. CI will re-run automatically

### Rationale

- **Prevents CI failures**: Ensures code is formatted before reaching GitHub Actions
- **Saves time**: Avoids failed CI runs and resubmissions
- **Consistency**: All code follows project formatting standards
- **Professionalism**: Clean commit history without formatting-only commits
- **Automation-friendly**: Works seamlessly with Claude Code's automated workflows

### Integration with Commit Workflow

This formatting requirement is integrated into the commit workflow described in the Bash tool's "Committing changes with git" section. The sequence is:

1. Write/Edit code → 2. **Format with pre-commit** → 3. Stage changes → 4. Commit → 5. Push

**Step 2 is mandatory and must never be skipped.**

## Link Checker

**IMPORTANT**: This project uses automated link checking to ensure all URLs in documentation and code remain valid.

### Workflow Configuration

The link checker workflow is configured in `.github/workflows/link-checker.yml` and runs:

1. **Weekly schedule**: Runs every Sunday at 00:00 UTC to catch external link
   rot, and opens (or updates) an issue when links are broken
2. **Manual trigger**: Can be triggered manually via workflow_dispatch

It does not run on pull requests: there it never failed the job (`fail: false`),
so its report went unread. Run lychee locally (below) to check a change.

### How It Works

The workflow uses [lychee](https://github.com/lycheeverse/lychee), a fast Rust-based link checker:

- **Scans multiple file types**: Markdown (.md), Python (.py), YAML (.yml, .yaml), TOML (.toml), HTML (.html)
- **Caches results**: Uses GitHub Actions cache to avoid rate-limiting (1-day TTL)
- **Creates issues**: Automatically creates a GitHub issue when broken links are found (scheduled runs only), or updates the report issue that is still open
- **Generates reports**: Uploads detailed reports as workflow artifacts (30-day retention)

### Configuration Files

#### `.lycheeignore`
Contains regex patterns for URLs to exclude from checking:
- Localhost and local development URLs
- Example/placeholder domains (example.com, example.org, etc.)
- Authentication-required pages (GitHub settings, notifications, etc.)
- Rate-limited APIs
- Social media platforms with unstable link checking

#### `lychee.toml`
Main configuration file with settings:
- **Cache**: Enabled with 1-day max age
- **Retries**: Max 3 retries with 20s timeout
- **Redirects**: Follows up to 10 redirects
- **User Agent**: Identifies as Lychee link checker
- **Schemes**: Only checks http and https URLs
- **Excluded paths and URLs**: Ignores .git, .github/workflows, node_modules, __pycache__, the test fixtures, etc. -- the workflow passes no excludes of its own, so add new ones here

### Local Usage

You can run link checking locally before committing:

```bash
# Install lychee (if not installed)
# On macOS
brew install lychee

# On Linux
cargo install lychee-cli

# Run link checker on all files
lychee --config lychee.toml .

# Run on specific files or directories
lychee docs/
lychee README.md

# Use verbose mode for debugging
lychee --verbose .
```

### Adding Exclusions

If you encounter false positives or need to exclude specific URLs:

1. **Add to `.lycheeignore`**: For regex patterns (e.g., all LinkedIn URLs)
   ```
   https?://(www\.)?linkedin\.com/.*
   ```

2. **Add to `lychee.toml`**: For exact URLs or path exclusions
   ```toml
   exclude = [
       "https://example.com/api/endpoint",
   ]
   ```

### Troubleshooting

#### Link checker reports false positives

**Solution**: Add the URL pattern to `.lycheeignore` or `lychee.toml` exclusions

#### Rate limiting errors

**Solution**: The workflow uses caching to mitigate rate limiting. For local runs, wait and retry later.

#### Authentication-required URLs

**Solution**: Links that require authentication should be excluded in `.lycheeignore`

### Rationale

- **Prevents broken links**: Catches link rot before it affects users
- **Improves documentation quality**: Ensures all references remain accessible
- **Saves time**: Automated checking is faster than manual verification
- **Professional standards**: Maintains high-quality documentation and references
- **Early detection**: Weekly scans catch external link changes proactively

## DCO Sign-off

Every commit in a pull request needs a `Signed-off-by` line matching its
author (the DCO check). Commit with `git commit -s`.

If a commit was pushed without one, do not amend and force-push (forbidden
below). Push a **remediation commit** instead, allowed by `.github/dco.yml`;
it must be authored by the same person as the commits it covers:

```bash
git commit --allow-empty -s -m "DCO Remediation Commit for Name <email>

I, Name <email>, hereby add my Signed-off-by to this commit: <sha1>
I, Name <email>, hereby add my Signed-off-by to this commit: <sha2>"
```

## Git Operation Restrictions

**IMPORTANT**: The following dangerous git operations are STRICTLY PROHIBITED for safety:

### Forbidden Commands:
- `git push --force` or `git push -f` (destroys history)
- `git push --force-with-lease` (can still overwrite others' work)
- `git push origin master` or `git push origin main` (direct push to protected branches)
- `git commit --no-verify` (bypasses pre-commit hooks and safety checks)
- `git push --no-verify` (bypasses push hooks and safety checks)
- `git rebase` (rewrites history, requires force push, complicates collaboration)
- `git pull --rebase` (same issues as rebase)

### Safe Alternatives:
- Use `git push` (normal push) - will fail safely if there are conflicts
- Use `git merge origin/master` to integrate upstream changes (preserves history)
- Use `git pull` (without --rebase) to fetch and merge
- Create pull requests instead of direct pushes to main/master
- Always let pre-commit hooks run to maintain code quality

### Exception Handling:
If a push is rejected due to conflicts or hook failures:
1. **DO NOT** use --force, --no-verify, or rebase
2. Fix the underlying issue (resolve conflicts, fix formatting, etc.)
3. Use `git merge origin/master` to integrate upstream changes
4. Re-run tests and hooks to ensure everything passes
5. Use normal `git push` after issues are resolved

### Rationale:
- Force pushes can destroy other developers' work
- Bypassing hooks can introduce bugs, formatting issues, or security problems
- Direct pushes to main branches bypass code review processes
- These restrictions ensure code quality and collaborative safety

## Claude Code Settings Configuration

**IMPORTANT**: This CLAUDE.md file should be reflected in the Claude Code settings configuration file to enforce these guidelines automatically.

### Settings File Location:
`.claude/settings.local.json` (if it exists, otherwise create `.claude/settings.json`)

### Required Configuration:
The settings file should include these git operation restrictions using the permissions system to prevent dangerous commands:

```json
{
  "permissions": {
    "allow": [
      "Bash(git add:*)",
      "Bash(git commit:*)",
      "Bash(git push)",
      "Bash(git pull:*)",
      "... other allowed commands ..."
    ],
    "deny": [
      "Bash(git push --force:*)",
      "Bash(git push -f:*)",
      "Bash(git push --force-with-lease:*)",
      "Bash(git push origin master:*)",
      "Bash(git push origin main:*)",
      "Bash(git commit --no-verify:*)",
      "Bash(git push --no-verify:*)"
    ],
    "ask": []
  }
}
```

**Note**: The Claude Code settings schema only supports the `permissions` system. Custom fields like `git.prohibitedCommands` are not supported by the official schema.

### Instructions for Claude:
1. Always check `.claude/settings.local.json` for project-specific configurations
2. The `permissions.deny` list prevents execution of dangerous git commands
3. Only use `git push` (without flags) for safe pushes that respect remote conflicts
4. Suggest safe alternatives when dangerous commands are requested
5. Ensure pre-commit hooks always run (never bypass with --no-verify)
6. Follow the development guidelines specified in this CLAUDE.md file

### Enforcement:
- `.claude/settings.local.json` now contains explicit deny rules for dangerous git operations
- These settings will prevent Claude from executing prohibited commands
- The permissions system provides automatic enforcement without requiring manual checks

<!-- DEBUG-CONCRETE-SCENARIO-DISCOVERABILITY-START -->
## debug-concrete-scenario Discoverability

Execute a CARLA concrete scenario, analyze its results, and iterate until it passes. Use when the user names a scenario/variant to run and debug.

Use `/debug-concrete-scenario` when a prompt explicitly asks for this skill.
<!-- DEBUG-CONCRETE-SCENARIO-DISCOVERABILITY-END -->

<!-- REVIEW-SCENARIO-DISCOVERABILITY-START -->
## review-scenario Discoverability

Review a CARLA scenario's parameter design for orthogonality and sweeper compatibility. Use when the user names an existing scenario (or its YAML config) and asks for its parameters to be reviewed.

Use `/review-scenario` when a prompt explicitly asks for this skill.
<!-- REVIEW-SCENARIO-DISCOVERABILITY-END -->

<!-- SCENARIO-DEBUGGING-DISCOVERABILITY-START -->
## scenario-debugging Discoverability

This skill should be used when the user asks to "debug a scenario", "run a scenario", "fix a scenario", "why does my scenario fail", "scenario timeout", "spawn failure", "analyze scenario output", or discusses troubleshooting CARLA test scenario execution. Provides guidance on log analysis, common failure patterns, and iterative debugging.

Use `/scenario-debugging` when a prompt explicitly asks for this skill.
<!-- SCENARIO-DEBUGGING-DISCOVERABILITY-END -->

<!-- SCENARIO-REVIEW-DISCOVERABILITY-START -->
## scenario-review Discoverability

This skill should be used when reviewing CARLA scenario parameters for orthogonality, analyzing parameter dependencies, deciding which values should be parameters vs. computed, validating the parameter design of a logical scenario, or checking sweep compatibility. Use when "review parameters", "check orthogonality", "parameter design", "review scenario parameters", "parameter independence", or discussing parameter selection for sweeper constraints.

Use `/scenario-review` when a prompt explicitly asks for this skill.
<!-- SCENARIO-REVIEW-DISCOVERABILITY-END -->

<!-- SCENARIO-WRITING-DISCOVERABILITY-START -->
## scenario-writing Discoverability

This skill should be used when the user asks to "write a scenario", "create a CARLA scenario", "add a test scenario", "write a concrete scenario", "create a logical scenario", "add constraints", "run multirun", "spawn NPC", "add condition", "add action", mentions scenario writing for autoware_carla_scenario, or discusses CARLA test scenario creation workflow. Provides comprehensive guidance for the full scenario lifecycle from concrete to logical scenarios.

Use `/scenario-writing` when a prompt explicitly asks for this skill.
<!-- SCENARIO-WRITING-DISCOVERABILITY-END -->

<!-- WRITE-SCENARIO-DISCOVERABILITY-START -->
## write-scenario Discoverability

Interactively create a CARLA test scenario for autoware_carla_scenario step by step, from a natural-language description to a concrete scenario, its review, and a logical scenario with sweep constraints. Use when the user asks to write or create a new scenario end to end.

Use `/write-scenario` when a prompt explicitly asks for this skill.
<!-- WRITE-SCENARIO-DISCOVERABILITY-END -->
