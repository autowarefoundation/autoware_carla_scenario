// A document without what the preview's driver needs gets the starter's.

import { describe, expect, it } from "vitest";
import { template } from "../src/model/doc";
import { completeForPreview } from "../src/preview/complete";
import { shortError } from "../src/ui/Preview";

/** The starter as drafts saved before it gave these have it. */
function old() {
  const doc = template("starter");
  delete doc.entities[0].specified_vehicle;
  delete doc.parameters;
  return doc;
}

describe("completeForPreview", () => {
  it("leaves the starter and the blank document alone", () => {
    for (const name of ["starter", "blank"] as const) {
      const doc = template(name);
      expect(completeForPreview(doc)).toEqual([]);
      expect(doc).toEqual(template(name));
    }
  });

  it("gives an old draft the starter's values", () => {
    const doc = old();
    expect(completeForPreview(doc)).toHaveLength(2);
    expect(doc.entities[0].specified_vehicle).toEqual(
      template("starter").entities[0].specified_vehicle,
    );
    expect(doc.parameters).toEqual(template("starter").parameters);
    expect(completeForPreview(doc)).toEqual([]);
  });

  it("changes nothing the document gives", () => {
    const doc = old();
    doc.entities[0].specified_vehicle = { length_m: 7, width_m: 2 };
    doc.parameters = [{ name: "vehicle_lateral_speed_max_mps", default: 1, min: 0, max: 1 }];
    completeForPreview(doc);
    expect(doc.entities[0].specified_vehicle).toEqual({ length_m: 7, width_m: 2 });
    expect(doc.parameters.map((p) => [p.name, p.max])).toEqual([
      ["vehicle_lateral_speed_max_mps", 1],
      ["vehicle_decel_max_mps2", 9.81],
    ]);
  });

  it("gives each kind placed its own, and assumes none for a pedestrian or another ego", () => {
    const doc = old();
    doc.entities[0].vehicle_type = "vehicle.fuso.mitsubishi";
    doc.entities[1].kind = "bicycle";
    doc.entities.push({ ...structuredClone(doc.entities[1]), id: "ped1", kind: "pedestrian" });
    completeForPreview(doc);
    expect(doc.entities[0].specified_vehicle).toBeUndefined();
    expect(doc.parameters?.map((p) => p.name)).toEqual([
      "bicycle_lateral_speed_max_mps",
      "bicycle_lateral_accel_max_mps2",
      "bicycle_decel_max_mps2",
    ]);
  });
});

it("shows a traceback's last exception", () => {
  const text =
    'Traceback (most recent call last):\n  File "/preview/boot.py", line 35, in call\n    x = f()\n' +
    "pkg.preview.NoEgoTurning: my_cut_in: the ego has none\n";
  expect(shortError(text)).toBe("my_cut_in: the ego has none");
  expect(shortError("the preview worker failed")).toBe("the preview worker failed");
});
