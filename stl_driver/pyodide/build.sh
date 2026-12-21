#!/usr/bin/env bash
# Build stl_driver's Pyodide wheel: the Rust core and its PyO3 binding,
# cross-compiled to wasm32-unknown-emscripten, as an abi3 wheel tagged for
# Pyodide (`cp310-abi3-pyemscripten_<abi>_wasm32`).
#
#   stl_driver/pyodide/build.sh [OUT_DIR]      # default: stl_driver/pyodide/dist
#
# What it needs, and fetches when missing:
#   - `pyodide` (pyodide-build), from PyPI into $WORK/.venv-build with uv;
#   - the Pyodide cross-build environment and its emsdk, into
#     $PYODIDE_XBUILDENV_PATH, from the Pyodide release on GitHub;
#   - the Rust toolchain Pyodide names (`pyodide config get rust_toolchain`)
#     with the wasm32-unknown-emscripten target, via rustup.
#
# Environment:
#   PYODIDE_VERSION        the Pyodide release to build for (default 314.0.8)
#   PYODIDE_BUILD_VERSION  the pyodide-build release (default 0.39.4)
#   WORK                   scratch space: the build venv, cargo's target dir
#                          (default stl_driver/pyodide/.work)
#   PYODIDE_XBUILDENV_PATH where the cross-build environment lives
#                          (default $WORK/xbuildenv)
#
# `smoke.mjs` then loads the wheel under Node and steps the core.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project=$(cd "${here}/.." && pwd)
out=$(mkdir -p "${1:-${here}/dist}" && cd "${1:-${here}/dist}" && pwd)

PYODIDE_VERSION=${PYODIDE_VERSION:-314.0.8}
PYODIDE_BUILD_VERSION=${PYODIDE_BUILD_VERSION:-0.39.4}
WORK=${WORK:-${here}/.work}
mkdir -p "${WORK}"
export PYODIDE_XBUILDENV_PATH=${PYODIDE_XBUILDENV_PATH:-${WORK}/xbuildenv}

# pyodide-build. It runs on CPython 3.12+; the version it builds for comes
# from the cross-build environment, not from this interpreter.
if command -v pyodide >/dev/null 2>&1; then
  pyodide=$(command -v pyodide)
else
  if [ ! -x "${WORK}/.venv-build/bin/pyodide" ]; then
    uv venv --quiet -p 3.14 "${WORK}/.venv-build"
    uv pip install --quiet -p "${WORK}/.venv-build" "pyodide-build==${PYODIDE_BUILD_VERSION}"
  fi
  pyodide=${WORK}/.venv-build/bin/pyodide
fi

# The cross-build environment, by URL: without one, pyodide-build looks the
# version up on pyodide.github.io, which some networks refuse.
release=https://github.com/pyodide/pyodide/releases/download/${PYODIDE_VERSION}
# An environment installed by URL is named after it (314_0_8).
if ! "${pyodide}" xbuildenv versions 2>/dev/null \
    | grep -q -e "${PYODIDE_VERSION}" -e "${PYODIDE_VERSION//./_}"; then
  "${pyodide}" xbuildenv install --url "${release}/xbuildenv-${PYODIDE_VERSION}.tar.bz2"
fi
emsdk_dir=$("${pyodide}" config get emsdk_dir)
if [ ! -f "${emsdk_dir}/emsdk_env.sh" ]; then
  "${pyodide}" xbuildenv install-emscripten
fi
# shellcheck disable=SC1091
source "${emsdk_dir}/emsdk_env.sh" >/dev/null 2>&1

# The Rust toolchain Pyodide was built with: the Emscripten target's ABI
# (wasm exceptions, the sysroot) has to match the one the interpreter uses.
toolchain=$("${pyodide}" config get rust_toolchain)
if ! rustup target list --installed --toolchain "${toolchain}" 2>/dev/null \
    | grep -q wasm32-unknown-emscripten; then
  rustup toolchain install "${toolchain}" --profile minimal \
    --target wasm32-unknown-emscripten
fi
export RUSTUP_TOOLCHAIN=${toolchain}

# Out of the source tree's target/, which holds the host build.
export CARGO_TARGET_DIR=${WORK}/target
cd "${project}"
"${pyodide}" build -o "${out}"
ls -l "${out}"/stl_driver-*-pyemscripten_*_wasm32.whl
