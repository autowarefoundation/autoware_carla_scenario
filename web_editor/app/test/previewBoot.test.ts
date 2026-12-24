import { describe, expect, it } from "vitest";
import { callBoot } from "../src/preview/boot";

/** Python that leaves *answer* in the file it is told, and *returned* or not. */
function fake(returned: boolean, answer: string) {
  const files: Record<string, string> = {};
  const calls: unknown[][] = [];
  const boot = {
    call: (path: string, ...args: unknown[]) => {
      files[path] = answer;
      calls.push(args);
      return returned;
    },
  };
  return { py: { FS: { readFile: (path: string) => files[path] } }, boot, calls };
}

describe("callBoot", () => {
  it("reads the answer from the file, not from what Python returns", () => {
    const { py, boot, calls } = fake(true, '{"exit_status": 0}');
    expect(callBoot(py, boot, "run", "a", "b", "c")).toBe('{"exit_status": 0}');
    expect(calls).toEqual([["run", "a", "b", "c"]]);
  });

  it("throws the traceback of a call that raised", () => {
    const { py, boot } = fake(false, "Traceback ...\nValueError: no such map");
    expect(() => callBoot(py, boot, "run")).toThrow("ValueError: no such map");
  });
});
