import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { ANSWER_FILE, callBoot } from "../src/preview/boot";

function fake(returned: boolean, answer: string) {
  const calls: unknown[][] = [];
  const py = { FS: { readFile: (path: string) => (path === ANSWER_FILE ? answer : "") } };
  const boot = {
    call: (...args: unknown[]) => {
      calls.push(args);
      return returned;
    },
  };
  return { py, boot, calls };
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

  it("names the file boot.py writes", () => {
    const source = readFileSync(new URL("../src/preview/python/boot.py", import.meta.url), "utf8");
    const file = /^ANSWER_FILE = ROOT \/ "([^"]+)"$/m.exec(source)?.[1];
    expect(`/preview/${file}`).toBe(ANSWER_FILE);
  });
});
