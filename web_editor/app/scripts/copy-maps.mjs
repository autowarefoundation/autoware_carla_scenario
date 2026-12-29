// Copies the sample map, and the OpenDRIVE of the CARLA towns whose Lanelet2
// map is published elsewhere (src/map/maps.ts, TOWN_XODR), from the repository's /data into public/maps/,
// gzipped: the site is published once per documentation version, and the
// files are 21 MB raw but about a tenth of that compressed. The app inflates
// them with DecompressionStream. Skips a file whose copy is up to date.
import { mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const here = dirname(fileURLToPath(import.meta.url));
const data = join(here, "..", "..", "..", "data");
const out = join(here, "..", "public", "maps");
const files = ["nishishinjuku.osm", "nishishinjuku_carla.xodr", "Town10HD_Opt.xodr"];

mkdirSync(out, { recursive: true });
for (const name of files) {
  const src = join(data, name);
  const dst = join(out, `${name}.gz`);
  let fresh = false;
  try {
    fresh = statSync(dst).mtimeMs >= statSync(src).mtimeMs;
  } catch {
    fresh = false;
  }
  if (fresh) continue;
  const gz = gzipSync(readFileSync(src), { level: 9 });
  writeFileSync(dst, gz);
  console.log(`maps: ${name} -> public/maps/${name}.gz (${(gz.length / 1e6).toFixed(1)} MB)`);
}
