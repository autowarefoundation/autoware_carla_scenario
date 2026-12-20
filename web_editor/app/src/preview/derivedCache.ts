// What the framework derives from a map -- the OpenDRIVE roads pyxodr builds
// (2.7 s on the sample map, 15 s on a large one), the Lanelet2 z offset -- is
// kept in IndexedDB, so the first preview after the page is loaded again
// reads it instead of building it (#3692). The worker mounts Emscripten's
// IDBFS on the framework's derived-data directory (boot.py's derived_dir),
// reads it in once, and saves it after each run, pruned to a budget: the
// least recently used files go first (a road-network entry read is touched).
//
// IndexedDB may be missing or refuse (a private window, a full disk): then
// the directory stays in memory, as it was before, and runs build the roads.

/** The bytes kept across page loads: a few maps' roads (the sample's are
 *  16 MB). */
export const DERIVED_BUDGET_BYTES = 64 * 2 ** 20;

/** The part of Emscripten's FS the cache uses. */
export interface IdbFS {
  mkdirTree(path: string): void;
  mount(type: unknown, options: object, mountpoint: string): void;
  unmount(mountpoint: string): void;
  syncfs(populate: boolean, callback: (error: unknown) => void): void;
  filesystems: { IDBFS?: unknown };
}

/** `FS.syncfs` as a promise: *populate* reads IndexedDB into the file system,
 *  otherwise the file system is written to IndexedDB. */
export function syncfs(fs: IdbFS, populate: boolean): Promise<void> {
  return new Promise((resolve, reject) =>
    fs.syncfs(populate, (error) => (error ? reject(error) : resolve())),
  );
}

export class DerivedCache {
  private saving: Promise<void> = Promise.resolve();

  private constructor(
    private readonly fs: IdbFS,
    private readonly log: (line: string) => void,
  ) {}

  /** Mount IndexedDB on *dir* and read in what it holds; `null`, with the
   *  reason logged, when it cannot be used. */
  static async open(fs: IdbFS, dir: string, log: (line: string) => void) {
    const idbfs = fs.filesystems.IDBFS;
    if (!idbfs || typeof indexedDB === "undefined") {
      log("derived cache: no IndexedDB, kept in memory");
      return null;
    }
    let mounted = false;
    try {
      fs.mkdirTree(dir);
      fs.mount(idbfs, {}, dir);
      mounted = true;
      await syncfs(fs, true);
    } catch (e) {
      log(`derived cache: IndexedDB not used (${String(e)}), kept in memory`);
      if (mounted) {
        try {
          fs.unmount(dir);
        } catch {
          // Left mounted: it still works as memory, only never saved.
        }
      }
      return null;
    }
    log(`derived cache: ${dir} read from IndexedDB`);
    return new DerivedCache(fs, log);
  }

  /** Prune with *prune* (it returns what it did) and write the directory to
   *  IndexedDB, after any save still under way. Never rejects. */
  save(prune: () => string): Promise<void> {
    this.saving = this.saving.then(async () => {
      try {
        this.log(`derived cache: pruned ${prune()}`);
        await syncfs(this.fs, false);
      } catch (e) {
        this.log(`derived cache: not saved (${String(e)})`);
      }
    });
    return this.saving;
  }

  /** Settles when the last save has. */
  settled(): Promise<void> {
    return this.saving;
  }
}
