#!/usr/bin/env bash
# Builds the preview to WebAssembly and binds it for the browser:
# ../app/src/wasm/acs_preview{.js,_bg.wasm,.d.ts} (generated, git-ignored).
#
# Needs the wasm32 target and the wasm-bindgen CLI of the version the crate
# pins (Cargo.toml: wasm-bindgen = "=0.2.130"); they must match exactly:
#
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version 0.2.130 --locked
#
# wasm-opt (binaryen), if installed, shrinks the module further; without it
# that step is skipped.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
out="$here/../app/src/wasm"

cd "$here"
cargo build --release --lib --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir "$out" \
    target/wasm32-unknown-unknown/release/acs_preview.wasm
if command -v wasm-opt >/dev/null 2>&1; then
    wasm-opt -O3 --enable-bulk-memory --enable-nontrapping-float-to-int \
        "$out/acs_preview_bg.wasm" -o "$out/acs_preview_bg.wasm"
fi
echo "built $out/acs_preview_bg.wasm ($(wc -c < "$out/acs_preview_bg.wasm") bytes)"
