import { describe, expect, it } from "vitest";
import type { Lanelet, LaneletMap } from "../src/map/osm";
import { template } from "../src/model/doc";
import { documentPlaces } from "../src/ui/MapPanel";

// One eastbound lanelet (CARLA yaw 0).
const lanelet = {
  id: 1,
  centerline: [
    [0, 0],
    [10, 0],
  ],
  left: [],
  right: [],
  successors: [],
  left_lanelet: null,
  right_lanelet: null,
  speed_limit_mps: null,
  subtype: "road",
  turn_direction: null,
  length: 10,
  bbox: [0, 0, 10, 0],
} as unknown as Lanelet;
const map = {
  lanelets: { 1: lanelet },
  stopLines: [],
  trafficLights: [],
  bbox: [0, 0, 10, 0],
} as unknown as LaneletMap;

function spawnPinYaw(heading: number): number | undefined {
  const doc = template("starter");
  doc.entities = [doc.entities[0]];
  doc.entities[0].goal = null;
  doc.entities[0].spawn = { ...doc.entities[0].spawn, lanelet_id: 1, s: 5, t: 0, heading };
  const pin = documentPlaces(doc, map, null).pins.find((p) => p.shape === "spawn");
  return pin?.yaw;
}

describe("map pins", () => {
  it("draws a zero heading along the lanelet", () => {
    expect(spawnPinYaw(0)).toBeCloseTo(0);
  });

  it("reads the spawn heading as radians, anticlockwise (CARLA yaw negative)", () => {
    expect(spawnPinYaw(Math.PI / 2)).toBeCloseTo(-90);
    expect(spawnPinYaw(-Math.PI / 4)).toBeCloseTo(45);
  });
});
