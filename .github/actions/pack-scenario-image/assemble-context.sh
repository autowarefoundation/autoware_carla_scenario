#!/usr/bin/env bash
#
# Assemble the minimal Docker build context for a generated scenario package.
#
# The context carries only what the wheel-building stage of the Dockerfile next
# to this script reads:
#
#     <out>/framework/pyproject.toml        # uv workspace root
#     <out>/framework/uv.lock               # pins every framework dependency
#     <out>/framework/<member>/pyproject.toml
#     <out>/framework/<member>/src/
#     <out>/framework/<member>/README.md    # whatever the member's [project]
#     <out>/framework/<member>/LICENSE      # readme and license-files name
#     <out>/scenario/                       # the generated scenario package,
#                                           # minus VCS, caches and build output
#     <out>/slim-venv.py                    # both run by the venv stage
#     <out>/venv-layer.sh
#
# Members come from `[tool.uv.workspace] members` in the root manifest, globs
# and all, so the set stays in step with the workspace itself -- less those
# built from Rust by maturin (stl_driver): the wheelhouse stage has no native
# toolchain, and they are development tools the framework never depends on.
#
# Used by action.yml next to it, and by anyone building the image by hand
# (see autoware_carla_scenario/docs/docker.md).

set -euo pipefail
# cd searches an exported CDPATH before the current directory, so a relative
# --scenario/--out could resolve to a same-named directory elsewhere -- and
# its framework/ and scenario/ be removed (#3352).
unset CDPATH

# .github/actions/pack-scenario-image -> repository root.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

scenario_dir=""
out_dir=""
framework_dir="${REPO_ROOT}"

usage() {
    cat >&2 <<'USAGE'
Usage: assemble-context.sh --scenario <dir> --out <dir>
                           [--framework <dir>]

  --scenario         Generated scenario package (the directory holding its
                     pyproject.toml). Required.
  --out              Directory to assemble the build context in. Created if
                     missing. Its framework/ and scenario/ subdirectories
                     are replaced and its slim-venv.py and venv-layer.sh
                     overwritten; anything else in it is left alone, and
                     so ends up in the Docker build context too -- use a
                     fresh directory. It must not be the filesystem root
                     or be (or lie inside) --scenario, and neither
                     subdirectory may be or contain --scenario or
                     --framework. Required.
  --framework        uv workspace root providing the framework packages.
                     Defaults to this repository.
USAGE
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --scenario) scenario_dir="${2:?--scenario needs a value}"; shift 2 ;;
        --out) out_dir="${2:?--out needs a value}"; shift 2 ;;
        --framework) framework_dir="${2:?--framework needs a value}"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "assemble-context.sh: unknown argument: $1" >&2; usage ;;
    esac
done

[ -n "${scenario_dir}" ] || { echo "assemble-context.sh: --scenario is required" >&2; usage; }
[ -n "${out_dir}" ] || { echo "assemble-context.sh: --out is required" >&2; usage; }

# Physical paths (symlinks resolved), so the containment checks below compare
# the directories themselves, not two spellings of them.
abspath() {
    (cd "$1" >/dev/null 2>&1 && pwd -P) || { echo "assemble-context.sh: no such directory: $1" >&2; exit 1; }
}

scenario_dir="$(abspath "${scenario_dir}")"
framework_dir="$(abspath "${framework_dir}")"

[ -f "${scenario_dir}/pyproject.toml" ] || {
    echo "assemble-context.sh: ${scenario_dir} has no pyproject.toml -- point it at the directory 'scenario-new' created." >&2
    exit 1
}
[ -f "${framework_dir}/pyproject.toml" ] || {
    echo "assemble-context.sh: ${framework_dir} has no pyproject.toml -- is it the workspace root?" >&2
    exit 1
}

mkdir -p "${out_dir}"
out_dir="$(abspath "${out_dir}")"

# The filesystem root holds every input, and `pwd -P` spells it `/`, so the
# checks below, which append a `/`, would compare against `//...` and match
# nothing: refuse it outright rather than rely on them.
case "${out_dir}" in
    *[!/]*) ;;
    *)
        echo "assemble-context.sh: --out must not be the filesystem root (/); it holds --framework and --scenario. Choose a fresh directory instead." >&2
        exit 1
        ;;
esac

case "${out_dir}/:${scenario_dir}/" in
    "${scenario_dir}/"*|*":${out_dir}/"*)
        echo "assemble-context.sh: --out and --scenario must not contain one another" >&2
        exit 1
        ;;
esac

# `rm -rf` below replaces these two, so neither may be, or hold, an input:
# with the framework at <X>/framework and `--out <X>` (building by hand), it
# would delete the framework checkout before reading it.
# Trailing slashes are stripped so the targets are spelled as the inputs are.
out_base="${out_dir%"${out_dir##*[!/]}"}"
for target in "${out_base}/framework" "${out_base}/scenario"; do
    for input in "${framework_dir}" "${scenario_dir}"; do
        case "${input}/" in
            "${target}/"*)
                echo "assemble-context.sh: --out ${out_dir} would replace ${target}, which holds ${input}; choose an --out outside both --framework and --scenario (e.g. a fresh temporary directory)" >&2
                exit 1
                ;;
        esac
    done
done

rm -rf "${out_dir:?}"/framework "${out_dir:?}"/scenario
mkdir -p "${out_dir}/framework" "${out_dir}/scenario"

# Copy a source tree while dropping everything the build does not read.
#
# Caches and VCS metadata go at any depth. Build output (`dist/`) goes only at
# the top of the tree: tar's --exclude matches a name at any depth, which
# would also drop a package's own `dist` directory -- a scenario config group
# `conf/scenario/dist/`, say. So the top level is listed here, without it,
# and tar is handed that list instead of `.`.
copy_tree() {
    local entry name
    local -a entries=()
    for entry in "$1"/* "$1"/.[!.]* "$1"/..?*; do
        [ -e "${entry}" ] || [ -L "${entry}" ] || continue
        name="${entry##*/}"
        case "${name}" in
            dist) continue ;;
        esac
        entries+=("./${name}")
    done
    [ ${#entries[@]} -gt 0 ] || return 0
    tar -C "$1" \
        --exclude=.git \
        --exclude=.venv \
        --exclude=.mypy_cache \
        --exclude=.pytest_cache \
        --exclude=.ruff_cache \
        --exclude=__pycache__ \
        --exclude='*.pyc' \
        --exclude='*.egg-info' \
        -cf - "${entries[@]}" | tar -C "$2" -xf -
}

# Run a Python snippet (on stdin) with the first interpreter that has tomllib
# (3.11+), returning its status; return NO_TOMLLIB when there is none, so a
# caller can tell "cannot read TOML here" (fall back) from "the snippet
# failed" (stop: a broken manifest must not be papered over by a guess).
readonly NO_TOMLLIB=3
run_tomllib_python() {
    local interpreter
    for interpreter in python3 python3.14 python3.13 python3.12 python3.11; do
        command -v "${interpreter}" >/dev/null 2>&1 || continue
        "${interpreter}" -c 'import tomllib' >/dev/null 2>&1 || continue
        "${interpreter}" - "$@"
        return
    done
    return "${NO_TOMLLIB}"
}

cp "${framework_dir}/pyproject.toml" "${out_dir}/framework/pyproject.toml"
# The wheelhouse stage exports this as a constraints file, so the image pins
# every framework dependency, the CARLA client (typesafe-carla) included.
[ -f "${framework_dir}/uv.lock" ] || {
    echo "assemble-context.sh: ${framework_dir} has no uv.lock -- run 'uv lock' first; the image pins its dependencies from it" >&2
    exit 1
}
cp "${framework_dir}/uv.lock" "${out_dir}/framework/uv.lock"

# The root manifest is the authority on which members exist: its `members`
# entries are globs relative to the workspace root, and may name nested paths
# such as "packages/*". Getting this wrong is not loud -- `uv build
# --all-packages` skips a member that is not on disk without a word -- so a
# member missed here would ship an image quietly lacking that wheel.
resolve_declared_members() {
    run_tomllib_python "${framework_dir}" <<'PY'
import sys
import tomllib
from pathlib import Path

root = Path(sys.argv[1])
with (root / "pyproject.toml").open("rb") as handle:
    workspace = tomllib.load(handle).get("tool", {}).get("uv", {}).get("workspace", {})

excluded = {path for pattern in workspace.get("exclude", []) for path in root.glob(pattern)}


def built_by_maturin(path: Path) -> bool:
    manifest = path / "pyproject.toml"
    if not manifest.is_file():
        return False
    with manifest.open("rb") as handle:
        backend = tomllib.load(handle).get("build-system", {}).get("build-backend", "")
    return backend.split(".")[0] == "maturin"


seen: list[Path] = []
for pattern in workspace.get("members", []):
    for path in sorted(root.glob(pattern)):
        if (
            path.is_dir()
            and path not in excluded
            and path not in seen
            and not built_by_maturin(path)
        ):
            seen.append(path)
for path in seen:
    print(path.relative_to(root))
PY
}

# The files outside src/ that a member's build backend reads: what its
# [project] table names as `readme`, `license = {file = ...}` and
# `license-files` (globs), relative to the member. A file named there but
# missing from the context fails the build (uv_build: "license-files glob
# ... did not match any files"), or, with an older backend, ships a wheel
# without its license. So a named file that does not exist, a glob that
# matches nothing, or a path that leaves the member (PEP 639 forbids `..`
# and absolute license-files patterns) fails here, before the image build.
resolve_member_files() {
    run_tomllib_python "$1" <<'PY'
import os
import sys
import tomllib
from pathlib import Path, PurePosixPath

member = Path(sys.argv[1])


def fail(message: str) -> None:
    print(f"assemble-context.sh: {member}/pyproject.toml: {message}", file=sys.stderr)
    sys.exit(1)


def check_inside(key: str, value: str) -> None:
    # Lexical, so a LICENSE that is a symlink to the repository's still counts.
    if PurePosixPath(value).is_absolute() or os.path.normpath(value).startswith(".."):
        fail(f"{key} {value!r} points outside the member directory")


with (member / "pyproject.toml").open("rb") as handle:
    project = tomllib.load(handle).get("project", {})

named: list[Path] = []
readme = project.get("readme")
if isinstance(readme, dict):
    readme = readme.get("file")
if isinstance(readme, str):
    check_inside("readme", readme)
    if not (member / readme).is_file():
        fail(f"readme {readme!r} does not exist")
    named.append(member / readme)
license = project.get("license")
if isinstance(license, dict) and isinstance(license.get("file"), str):
    check_inside("license.file", license["file"])
    if not (member / license["file"]).is_file():
        fail(f"license.file {license['file']!r} does not exist")
    named.append(member / license["file"])
for pattern in project.get("license-files", []):
    check_inside("license-files glob", pattern)
    matches = sorted(path for path in member.glob(pattern) if path.is_file())
    if not matches:
        fail(f"license-files glob {pattern!r} matches no file")
    named.extend(matches)

seen: set[Path] = set()
for path in named:
    relative = str(path.relative_to(member))
    if "\n" in relative:
        fail(f"cannot carry a file whose name holds a newline: {relative!r}")
    if path not in seen:
        seen.add(path)
        print(relative)
PY
}

declare -a member_paths=()
status=0
declared="$(resolve_declared_members)" || status=$?
if [ "${status}" -eq 0 ]; then
    while IFS= read -r line; do
        [ -n "${line}" ] && member_paths+=("${line}")
    done <<< "${declared}"
elif [ "${status}" -ne "${NO_TOMLLIB}" ]; then
    echo "assemble-context.sh: could not read the workspace members from ${framework_dir}/pyproject.toml" >&2
    exit 1
else
    # No interpreter new enough for tomllib (3.11+). Fall back to the shape a
    # uv workspace has in practice -- a depth-one directory with a pyproject --
    # and say so, because this cannot see a nested member.
    echo "assemble-context.sh: no python3 with tomllib; falling back to a depth-one scan" >&2
    for candidate in "${framework_dir}"/*/; do
        [ -f "${candidate}pyproject.toml" ] || continue
        # Built from Rust by maturin: left out, as above.
        grep -Eq '^build-backend *= *"maturin' "${candidate}pyproject.toml" && continue
        member_paths+=("$(basename "${candidate}")")
    done
fi

[ ${#member_paths[@]} -gt 0 ] || {
    echo "assemble-context.sh: no workspace members found under ${framework_dir}" >&2
    exit 1
}

for member in "${member_paths[@]}"; do
    src="${framework_dir}/${member}"
    [ -f "${src}/pyproject.toml" ] || {
        echo "assemble-context.sh: workspace member '${member}' has no pyproject.toml" >&2
        exit 1
    }
    dst="${out_dir}/framework/${member}"
    mkdir -p "${dst}"
    cp "${src}/pyproject.toml" "${dst}/pyproject.toml"
    declare -a member_files=()
    status=0
    named="$(resolve_member_files "${src}")" || status=$?
    if [ "${status}" -eq 0 ]; then
        while IFS= read -r line; do
            [ -n "${line}" ] && member_files+=("${line}")
        done <<< "${named}"
    elif [ "${status}" -ne "${NO_TOMLLIB}" ]; then
        echo "assemble-context.sh: could not resolve the files workspace member '${member}' declares" >&2
        exit 1
    else
        # No tomllib: take the conventional names when present.
        for candidate in "${src}"/README.md "${src}"/LICENSE*; do
            [ -f "${candidate}" ] && member_files+=("$(basename "${candidate}")")
        done
    fi
    for file in "${member_files[@]+"${member_files[@]}"}"; do
        mkdir -p "$(dirname "${dst}/${file}")"
        cp "${src}/${file}" "${dst}/${file}"
    done
    if [ -d "${src}/src" ]; then
        mkdir -p "${dst}/src"
        copy_tree "${src}/src" "${dst}/src"
    else
        # A member that does not use a src/ layout: take the whole tree, the
        # way the scenario package is taken.
        copy_tree "${src}" "${dst}"
    fi
done

copy_tree "${scenario_dir}" "${out_dir}/scenario"

# The Dockerfile COPYs these, so they have to live in the context.
for helper in slim-venv.py venv-layer.sh; do
    cp "$(dirname "${BASH_SOURCE[0]}")/${helper}" "${out_dir}/${helper}"
done

echo "Assembled build context at ${out_dir} (${#member_paths[@]} workspace member(s): ${member_paths[*]})"
du -sh "${out_dir}" 2>/dev/null || true
