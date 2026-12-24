// Calls into boot.py, their answers read from Pyodide's file system.
//
// Pyodide hands a long string that Python returns to JavaScript back as
// garbage once the wasm heap has grown past 2 GiB (its address no longer fits
// a signed 32-bit integer), which a city-sized map's run does: the run's JSON
// then did not parse. A file's bytes are not read off the heap that way.

/** What `call` uses of `boot.py`. */
export interface BootModule {
  /** Whether *name* returned; its answer, or its traceback, is in
   *  {@link ANSWER_FILE}. */
  call(name: string, ...args: unknown[]): boolean;
}

interface TextFS {
  readFile(path: string, options: { encoding: "utf8" }): string;
}

/** Where `boot.call` leaves the answer (`boot.ANSWER_FILE`). */
export const ANSWER_FILE = "/preview/answer.txt";

/** What `boot.py`'s function *name* returns for *args*, a string. */
export function callBoot(
  py: { FS: unknown },
  boot: BootModule,
  name: "run" | "relabel" | "upgrade" | "compare" | "prune_derived",
  ...args: unknown[]
): string {
  const returned = boot.call(name, ...args);
  const answer = (py.FS as TextFS).readFile(ANSWER_FILE, { encoding: "utf8" });
  if (!returned) throw new Error(answer);
  return answer;
}
