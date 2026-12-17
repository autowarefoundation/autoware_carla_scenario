// Builds the editor for the documentation site:
//   1. the WebAssembly preview (../preview/build.sh -> src/wasm/),
//   2. the sample map (scripts/copy-maps.mjs -> public/maps/),
//   3. the app (vite build -> dist/),
//   4. dist/ copied to autoware_carla_scenario/docs/editor/ (git-ignored),
//      which mkdocs (and mike) publish as <site>/<version>/editor/.
//
// SKIP_WASM=1 skips step 1 (the editor then says the preview is not built).

import { execFileSync } from "node:child_process";
import { cpSync, existsSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const app = join(here, "..");
const repo = join(app, "..", "..");
const run = (cmd, args, cwd = app) => execFileSync(cmd, args, { cwd, stdio: "inherit" });

if (process.env.SKIP_WASM === "1") {
  console.log("build-site: SKIP_WASM=1, not building the preview engine");
} else {
  const script = join(app, "..", "preview", "build.sh");
  if (!existsSync(script)) throw new Error(`${script} is missing`);
  run("bash", [script], join(app, "..", "preview"));
}
run(process.execPath, [join(here, "copy-maps.mjs")]);
run(process.execPath, [join(app, "node_modules", "vite", "bin", "vite.js"), "build"]);

const target = join(repo, "autoware_carla_scenario", "docs", "editor");
rmSync(target, { recursive: true, force: true });
cpSync(join(app, "dist"), target, { recursive: true });
console.log(`build-site: ${target}`);
