// Builds the editor for the documentation site:
//   1. the sample map (scripts/copy-maps.mjs -> public/maps/),
//   2. the app (vite build -> dist/),
//   3. the preview's Python bundle -- Pyodide, the framework and every wheel
//      its run installs, assembled by web_editor/pyodide/bundle.py (with
//      --remote: the lock, and only the wheels PyPI and Pyodide's CDN do not
//      serve) -- copied
//      from $PREVIEW_WHEELS into dist/wheels/,
//   4. dist/ copied to autoware_carla_scenario/docs/editor/ (git-ignored),
//      which mkdocs (and mike) publish as <site>/<version>/editor/.
//
// Without PREVIEW_WHEELS the site is built without the bundle: the editor
// works, and its preview says the bundle is not on the site.

import { execFileSync } from "node:child_process";
import { cpSync, existsSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const app = join(here, "..");
const repo = join(app, "..", "..");
const run = (cmd, args, cwd = app) => execFileSync(cmd, args, { cwd, stdio: "inherit" });

run(process.execPath, [join(here, "copy-maps.mjs")]);
run(process.execPath, [join(app, "node_modules", "vite", "bin", "vite.js"), "build"]);

// Rerun's viewer loads its wasm from the CDN in a built site
// (src/preview/rerunViewer.ts): the copy vite emits is never fetched, so it
// is not published with every version of the docs (#3675).
const assets = join(app, "dist", "assets");
const viewerWasm = readdirSync(assets).filter((n) => /^re_viewer_bg-.*\.wasm$/.test(n));
if (viewerWasm.length !== 1)
  throw new Error(`expected one re_viewer_bg-*.wasm in ${assets}, found ${viewerWasm.length}`);
rmSync(join(assets, viewerWasm[0]));

const wheels = process.env.PREVIEW_WHEELS;
if (wheels) {
  const source = resolve(wheels);
  // A --remote bundle loads Pyodide's core from the CDN its bundle.json names.
  const need = ["bundle.json", "pyodide-lock.json"];
  if (existsSync(join(source, "bundle.json"))) {
    const manifest = JSON.parse(readFileSync(join(source, "bundle.json"), "utf8"));
    if (!manifest.index_url) need.push("pyodide.mjs");
  }
  for (const name of need) {
    if (!existsSync(join(source, name)))
      throw new Error(`PREVIEW_WHEELS=${source} has no ${name}: build it with bundle.py`);
  }
  cpSync(source, join(app, "dist", "wheels"), { recursive: true });
  console.log(`build-site: the preview's bundle from ${source}`);
} else {
  console.log("build-site: PREVIEW_WHEELS is not set: the site has no preview bundle");
}

const target = join(repo, "autoware_carla_scenario", "docs", "editor");
rmSync(target, { recursive: true, force: true });
cpSync(join(app, "dist"), target, { recursive: true });
console.log(`build-site: ${target}`);
