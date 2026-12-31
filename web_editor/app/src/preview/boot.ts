// Calls into boot.py, their answers read from Pyodide's file system: why is in
// boot.py's `call`. pyodide/run.mjs imports this file under Node, so it holds
// only syntax Node strips, and imports nothing.

/** What `callBoot` uses of `boot.py`. */
export interface BootModule {
  call(answerPath: string, name: string, ...args: unknown[]): boolean;
}

export interface TextFS {
  readFile(path: string, options: { encoding: "utf8" }): string;
}

const ANSWER_FILE = "/preview/answer.txt";

/** What `boot.py`'s function *name* returns for *args*, a string. */
export function callBoot(
  py: { FS: TextFS },
  boot: BootModule,
  name: "run" | "relabel" | "upgrade" | "compare" | "prune_derived" | "import_ssv2",
  ...args: unknown[]
): string {
  const returned = boot.call(ANSWER_FILE, name, ...args);
  const answer = py.FS.readFile(ANSWER_FILE, { encoding: "utf8" });
  if (!returned) throw new Error(answer);
  return answer;
}
