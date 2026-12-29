// The map a document's `map.source` names, where a browser can read it: a
// folder of a Hugging Face repository, which answers pages of any site (GitHub
// serves a repository's archive to none). The framework clones the repository
// (maps/source.py); the editor only needs the folder's .osm and .xodr.

import type { MapSource } from "./maps";

const HUB = "https://huggingface.co";

export interface HubFolder {
  /** `owner/name`, or `datasets/owner/name`. */
  repo: string;
  ref: string;
  path: string;
}

const encode = (path: string) => path.split("/").map(encodeURIComponent).join("/");

/** *source* (`git+https://huggingface.co/datasets/OWNER/NAME@REF#PATH`) as a
 *  folder on the Hub; null when it is elsewhere. */
export function parseHubSource(source: unknown): HubFolder | null {
  if (typeof source !== "string") return null;
  const m =
    /^git\+https:\/\/huggingface\.co\/((?:datasets\/)?[\w.-]+\/[\w.-]+?)(?:\.git)?(?:@([^#]+))?(?:#(.*))?$/.exec(
      source.trim(),
    );
  if (!m) return null;
  return { repo: m[1], ref: m[2] ?? "main", path: (m[3] ?? "").replace(/^\/+|\/+$/g, "") };
}

/** The folder's Lanelet2 and OpenDRIVE files, chosen as the framework does
 *  (maps/resolver.py): `lanelet2_map.osm` or the only .osm, and the .xodr
 *  named after the folder or the only one. */
export function chooseMapFiles(paths: string[]): { osm: string; xodr: string | null } | null {
  const only = (ext: string, preferred: (path: string) => boolean) => {
    const found = paths.filter((p) => p.endsWith(ext));
    return found.find(preferred) ?? (found.length === 1 ? found[0] : null);
  };
  const osm = only(".osm", (p) => p.endsWith("/lanelet2_map.osm") || p === "lanelet2_map.osm");
  if (!osm) return null;
  const folder = osm.split("/").at(-2);
  return { osm, xodr: only(".xodr", (p) => p.split("/").pop() === `${folder}.xodr`) };
}

/** The map *source* names, by its files' URLs; null when it names none the
 *  browser can read. */
export async function remoteMap(source: unknown): Promise<MapSource | null> {
  const folder = parseHubSource(source);
  if (!folder) return null;
  const { repo, path } = folder;
  const ref = encodeURIComponent(folder.ref);
  const kind = repo.startsWith("datasets/") ? repo : `models/${repo}`;
  let res: Response;
  try {
    res = await fetch(`${HUB}/api/${kind}/tree/${ref}${path && `/${encode(path)}`}`);
  } catch {
    throw new Error("Hugging Face, which holds it, could not be reached");
  }
  if (!res.ok) throw new Error(`Hugging Face, which holds it, answered HTTP ${res.status}`);
  const entries = (await res.json()) as { type: string; path: string }[];
  const files = chooseMapFiles(entries.filter((e) => e.type === "file").map((e) => e.path));
  if (!files) throw new Error(`${path || repo} on Hugging Face has no Lanelet2 .osm file`);
  const url = (file: string) => `${HUB}/${repo}/resolve/${ref}/${encode(file)}`;
  return {
    kind: "url",
    osm: url(files.osm),
    ...(files.xodr ? { xodr: url(files.xodr) } : {}),
  };
}
