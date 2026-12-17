// Builds the editor for the documentation site:
//   1. the sample map (scripts/copy-maps.mjs -> public/maps/),
//   2. the app (vite build -> dist/),
//   3. the preview's Python bundle -- Pyodide, the framework and every wheel
//      its run installs, assembled by web_editor/pyodide/bundle.py -- copied
//      from $PREVIEW_WHEELS into dist/wheels/,
//   4. dist/ copied to autoware_carla_scenario/docs/editor/ (git-ignored),
//      which mkdocs (and mike) publish as <site>/<version>/editor/.
//
// Without PREVIEW_WHEELS the site is built without the bundle: the editor
// works, and its preview says the bundle is not on the site.

import { execFileSync } from "node:child_process";
import { cpSync, existsSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const app = join(here, "..");
const repo = join(app, "..", "..");
const run = (cmd, args, cwd = app) => execFileSync(cmd, args, { cwd, stdio: "inherit" });

run(process.execPath, [join(here, "copy-maps.mjs")]);
run(process.execPath, [join(app, "node_modules", "vite", "bin", "vite.js"), "build"]);

const wheels = process.env.PREVIEW_WHEELS;
if (wheels) {
  const source = resolve(wheels);
  for (const name of ["bundle.json", "pyodide-lock.json", "pyodide.mjs"]) {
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
