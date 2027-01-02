// The map a document's `map.source` names, on Hugging Face.

import { existsSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { otherThanNamed, townXodr } from "../src/map/maps";
import { chooseMapFiles, parseHubSource, remoteMap } from "../src/map/remote";

const SOURCE = "git+https://huggingface.co/datasets/o/maps@abc123#autoware_maps/TownA";

afterEach(() => vi.unstubAllGlobals());

it("reads a source on the Hub, and no other", () => {
  expect(parseHubSource(SOURCE)).toEqual({
    repo: "datasets/o/maps",
    ref: "abc123",
    path: "autoware_maps/TownA",
  });
  expect(parseHubSource("git+https://huggingface.co/o/maps.git")).toEqual({
    repo: "o/maps",
    ref: "main",
    path: "",
  });
  for (const other of ["git+https://github.com/o/maps@v1#m", "/a/dir", "", null])
    expect(parseHubSource(other)).toBeNull();
});

it("chooses the files the framework does", () => {
  expect(chooseMapFiles(["m/T/a.osm", "m/T/lanelet2_map.osm", "m/T/x.xodr", "m/T/T.xodr"])).toEqual(
    {
      osm: "m/T/lanelet2_map.osm",
      xodr: "m/T/T.xodr",
    },
  );
  expect(chooseMapFiles(["m/T/a.osm"])).toEqual({ osm: "m/T/a.osm", xodr: null });
  expect(chooseMapFiles(["m/T/a.osm", "m/T/b.osm"])).toBeNull();
});

it("gives the files' URLs", async () => {
  const fetched: string[] = [];
  let status = 200;
  vi.stubGlobal("fetch", async (url: string) => {
    fetched.push(url);
    const files = ["lanelet2_map.osm", "pointcloud_map.pcd"];
    return new Response(
      JSON.stringify(files.map((f) => ({ type: "file", path: `autoware_maps/TownA/${f}` }))),
      { status },
    );
  });
  expect(await remoteMap(SOURCE)).toEqual({
    kind: "url",
    osm: "https://huggingface.co/datasets/o/maps/resolve/abc123/autoware_maps/TownA/lanelet2_map.osm",
  });
  expect(fetched).toEqual([
    "https://huggingface.co/api/datasets/o/maps/tree/abc123/autoware_maps/TownA",
  ]);
  status = 404;
  await expect(remoteMap(SOURCE)).rejects.toThrow("HTTP 404");
  expect(await remoteMap(undefined)).toBeNull();
});

it("gives CARLA's towns the OpenDRIVE their folder lacks", () => {
  const xodr = townXodr("https://huggingface.co/x/resolve/r/autoware_maps/Town10HD_Opt/a.osm");
  expect(xodr).toBe("maps/Town10HD_Opt.xodr.gz");
  // What copy-maps.mjs copies it from.
  const name = xodr?.replace(/^maps\/|\.gz$/g, "");
  expect(existsSync(new URL(`../maps/${name}`, import.meta.url))).toBe(true);
  expect(townXodr("https://example.com/toString/a.osm")).toBeNull();
  expect(townXodr("a.osm")).toBeNull();
});

describe("the map drawn and the map named", () => {
  const user = (name: string) => ({ source: { kind: "user", key: "k" } as const, name });
  const named = { group: "nishishinjuku", lanelet2_path: "data/nishishinjuku.osm" };

  it("differ when the user's file is another map", () => {
    expect(otherThanNamed(named, user("lanelet2_map (1).osm"))?.key).toBe("nishishinjuku");
  });

  it("agree on the site's map, a copy of it, and a map of the document's own", () => {
    const builtin = { source: { kind: "builtin", key: "nishishinjuku" } as const, name: "x" };
    expect(otherThanNamed(named, builtin)).toBeNull();
    expect(otherThanNamed(named, user("nishishinjuku.osm"))).toBeNull();
    expect(otherThanNamed({ ...named, directory: "/maps/a" }, user("a.osm"))).toBeNull();
    expect(otherThanNamed({ group: "mine" }, user("a.osm"))).toBeNull();
  });
});
