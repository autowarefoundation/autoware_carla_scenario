import { readFileSync } from "node:fs";
import { defineConfig } from "vitest/config";

// The Rerun web viewer's version, whose wasm a built site loads from the CDN
// that publishes its npm package (src/preview/rerunViewer.ts).
const rerunViewer = JSON.parse(
  readFileSync(new URL("./node_modules/@rerun-io/web-viewer/package.json", import.meta.url), "utf8"),
) as { version: string };

// The framework release the editor is built from: the package manifests it
// reads are compared with it (src/model/packageManifest.ts).
const frameworkVersion = /^version\s*=\s*"([^"]+)"/m.exec(
  readFileSync(new URL("../../autoware_carla_scenario/pyproject.toml", import.meta.url), "utf8"),
)?.[1];
if (!frameworkVersion) throw new Error("no version in autoware_carla_scenario/pyproject.toml");

// `base: "./"`: the site is served from `<site>/<version>/editor/` (mike's
// versioned docs), so every asset URL is relative.
export default defineConfig({
  base: "./",
  define: {
    __RERUN_VIEWER_VERSION__: JSON.stringify(rerunViewer.version),
    __FRAMEWORK_VERSION__: JSON.stringify(frameworkVersion),
  },
  oxc: {
    jsx: { runtime: "automatic", importSource: "preact" },
  },
  worker: { format: "es" },
  build: {
    target: "es2022",
    sourcemap: false,
    chunkSizeWarningLimit: 2000,
  },
  test: {
    include: ["test/**/*.test.ts", "test/**/*.test.tsx"],
    testTimeout: 60000,
  },
});
