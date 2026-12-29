import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  mapOffset,
  mgrsLocal,
  mgrsOffset,
  parseProj,
  tmercForward,
  xodrGeoReference,
} from "../src/map/coords";
import { laneletsAt, parseLaneletMap, poseAt, readOsm } from "../src/map/osm";

const here = dirname(fileURLToPath(import.meta.url));
const data = join(here, "..", "..", "..", "data");
const vectors = JSON.parse(readFileSync(join(here, "coord_vectors.json"), "utf8"));
const osmText = readFileSync(join(data, "nishishinjuku.osm"), "utf8");
const xodrHead = readFileSync(join(data, "nishishinjuku_carla.xodr"), "utf8").slice(0, 4000);

describe("geoReference", () => {
  it("gives the framework's MGRS offset", () => {
    const geo = xodrGeoReference(xodrHead);
    expect(geo).toContain("+proj=tmerc");
    const off = mgrsOffset(geo);
    expect(off.x).toBeCloseTo(vectors.mgrs_offset[0], 2);
    expect(off.y).toBeCloseTo(vectors.mgrs_offset[1], 2);
  });

  it("is (0, 0) for a Local map, whose tags are in the OpenDRIVE's frame", () => {
    const town = "+proj=tmerc +lat_0=0 +lon_0=0 +k=1 +x_0=0 +y_0=0 +datum=WGS84";
    expect(mapOffset(town, "# CARLA\nprojector_type: Local\n")).toEqual({ x: 0, y: 0 });
    for (const mgrs of [null, "projector_type: MGRS\n", "projector_type: LocalCartesian\n"])
      expect(mapOffset(town, mgrs)).toEqual(mgrsOffset(town));
    expect(mgrsOffset(town).x).toBeCloseTo(66021.44, 1);
  });

  it("is (0, 0) without a geoReference", () => {
    expect(mgrsOffset(null)).toEqual({ x: 0, y: 0 });
  });

  it("agrees with the general tmerc path for a UTM-like frame", () => {
    // Same frame, but with k spelled k_0: the shortcut and the general
    // inverse/forward route must agree to the millimetre.
    const p = parseProj(
      "+proj=tmerc +lat_0=0 +lon_0=141 +k=0.9996 +x_0=118344.27 +y_0=-3950137.43",
    )!;
    const general = mgrsOffset(
      "+proj=tmerc +lat_0=0.0000000001 +lon_0=141 +k=0.9996 +x_0=118344.27 +y_0=-3950137.43",
    );
    expect(general.x).toBeCloseTo(vectors.mgrs_offset[0], 2);
    expect(general.y).toBeCloseTo(vectors.mgrs_offset[1], 2);
    const [x, y] = tmercForward(p, 35.6885, 139.6914);
    expect(Number.isFinite(x) && Number.isFinite(y)).toBe(true);
  });

  it("places a node without local_x/local_y by UTM mod 100 km", () => {
    // Node 4 of the sample map.
    const [x, y] = mgrsLocal(35.68855194431519, 139.69142711058254);
    expect(Math.abs(x - 81596.1357)).toBeLessThan(0.05);
    expect(Math.abs(y - 50194.0803)).toBeLessThan(0.05);
  });
});

describe("lanelet map", () => {
  const offset = { x: vectors.mgrs_offset[0], y: vectors.mgrs_offset[1] };
  const map = parseLaneletMap(osmText, offset);

  it("reads the sample map", () => {
    const { nodes, ways, relations } = readOsm(osmText);
    expect(nodes.size).toBeGreaterThan(30000);
    expect(ways.size).toBeGreaterThan(1000);
    expect(relations.size).toBeGreaterThan(1000);
    expect(Object.keys(map.lanelets).length).toBeGreaterThan(500);
  });

  it("matches the framework's CARLA coordinates at s=0 within 0.05 m", () => {
    const starts = vectors.poses.filter((p: { s: number }) => p.s === 0);
    expect(starts.length).toBeGreaterThan(0);
    for (const pose of starts) {
      const lanelet = map.lanelets[pose.lanelet];
      expect(lanelet, `lanelet ${pose.lanelet}`).toBeDefined();
      const [x, y] = lanelet.centerline[0];
      expect(Math.abs(x - pose.carla_x)).toBeLessThan(0.05);
      expect(Math.abs(y - pose.carla_y)).toBeLessThan(0.05);
    }
  });

  it("is close to the framework's pose further along, heading included", () => {
    for (const pose of vectors.poses) {
      const p = poseAt(map.lanelets[pose.lanelet], pose.s)!;
      expect(Math.hypot(p.x - pose.carla_x, p.y - pose.carla_y)).toBeLessThan(0.5);
      const dyaw = ((p.yaw - pose.carla_yaw_deg + 540) % 360) - 180;
      expect(Math.abs(dyaw)).toBeLessThan(5);
    }
  });

  it("links successors and same-direction neighbours", () => {
    const l183 = map.lanelets[183];
    const l184 = map.lanelets[184];
    // 183 and 184 run side by side (the starter's ego and NPC lanes).
    expect(l183.left_lanelet === 184 || l183.right_lanelet === 184).toBe(true);
    expect(l184.left_lanelet === 183 || l184.right_lanelet === 183).toBe(true);
    const withSuccessors = Object.values(map.lanelets).filter((l) => l.successors.length > 0);
    expect(withSuccessors.length).toBeGreaterThan(Object.keys(map.lanelets).length / 2);
    expect(l183.speed_limit_mps === null || l183.speed_limit_mps > 0).toBe(true);
  });

  it("finds the lanelet under a point", () => {
    const p = poseAt(map.lanelets[183], 5)!;
    expect(laneletsAt(map, p.x, p.y).map((l) => l.id)).toContain(183);
  });
});
