// Loads the WebAssembly preview (`src/wasm/acs_preview.js`, built by
// `web_editor/preview/build.sh`). A glob import, so the app still builds and
// runs -- without a preview -- when the wasm has not been built.

import type { PreviewEngine } from "./types";

interface WasmModule {
  default?: (input?: unknown) => Promise<unknown>;
  Preview: new (xodr: string) => PreviewEngine;
}

const modules = import.meta.glob<WasmModule>("../wasm/acs_preview.js");

export const WASM_MISSING =
  "The preview engine is not built: run web_editor/preview/build.sh (or npm run build:wasm).";

export async function loadPreviewModule(): Promise<WasmModule> {
  const load = Object.values(modules)[0];
  if (!load) throw new Error(WASM_MISSING);
  const mod = await load();
  if (typeof mod.default === "function") await mod.default();
  return mod;
}
