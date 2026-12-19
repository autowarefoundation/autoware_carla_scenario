// An exported Scenario Package's folder, as the browser can reach it: read
// through the File System Access API where the browser has it (Chromium), so
// the upgrade can be written back in place, or through a directory <input>
// elsewhere, whose changes are then downloaded as a zip to extract over it.

/** The package's files, by path relative to its folder (`/`-separated). */
export interface PackageFolder {
  name: string;
  files: Record<string, Uint8Array>;
  /** The folder itself, when it can be written to. */
  handle: DirectoryHandle | null;
}

// The parts of the File System Access API used here; TypeScript's DOM lib
// does not have them all.
interface FileHandle {
  kind: "file";
  name: string;
  getFile(): Promise<File>;
  createWritable(): Promise<{
    write(data: Uint8Array): Promise<void>;
    close(): Promise<void>;
  }>;
}

export interface DirectoryHandle {
  kind: "directory";
  name: string;
  values(): AsyncIterable<FileHandle | DirectoryHandle>;
  getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<DirectoryHandle>;
  getFileHandle(name: string, options?: { create?: boolean }): Promise<FileHandle>;
  removeEntry(name: string): Promise<void>;
  requestPermission?(options: { mode: "read" | "readwrite" }): Promise<PermissionState>;
}

type DirectoryPicker = (options?: { mode?: "read" | "readwrite" }) => Promise<DirectoryHandle>;

/** Directories the upgrade neither reads nor needs: version control,
 *  environments, caches and what runs and builds write. */
const SKIPPED_DIRS = new Set([
  ".git",
  ".venv",
  "venv",
  "__pycache__",
  "node_modules",
  "dist",
  "build",
  "outputs",
  "multirun",
  ".pytest_cache",
  ".mypy_cache",
  ".ruff_cache",
]);

/** Whether the upgrade skips the file at *path* (relative to the package). */
export function skipped(path: string): boolean {
  return path
    .split("/")
    .slice(0, -1)
    .some(
      (dir) => SKIPPED_DIRS.has(dir) || dir.endsWith("_wheelhouse") || dir.endsWith(".egg-info"),
    );
}

/** Whether this browser can write to a folder it opened. */
export function canWriteFolders(): boolean {
  return (
    typeof (globalThis as { showDirectoryPicker?: unknown }).showDirectoryPicker === "function"
  );
}

/** Ask for the package's folder; null when the user cancels. */
export async function pickPackageFolder(): Promise<PackageFolder | null> {
  const picker = (globalThis as { showDirectoryPicker?: DirectoryPicker }).showDirectoryPicker;
  if (picker) {
    let handle: DirectoryHandle;
    try {
      handle = await picker({ mode: "readwrite" });
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") return null;
      throw e;
    }
    return { name: handle.name, files: await readHandle(handle), handle };
  }
  const files = await pickDirectoryFiles();
  if (!files.length) return null;
  return fromFileList(files);
}

async function readHandle(dir: DirectoryHandle, prefix = ""): Promise<Record<string, Uint8Array>> {
  const out: Record<string, Uint8Array> = {};
  for await (const entry of dir.values()) {
    const path = `${prefix}${entry.name}`;
    if (entry.kind === "directory") {
      if (skipped(`${path}/x`)) continue;
      Object.assign(out, await readHandle(entry, `${path}/`));
    } else {
      out[path] = new Uint8Array(await (await entry.getFile()).arrayBuffer());
    }
  }
  return out;
}

function pickDirectoryFiles(): Promise<File[]> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.webkitdirectory = true;
    input.onchange = () => resolve([...(input.files ?? [])]);
    input.oncancel = () => resolve([]);
    input.click();
  });
}

/** The folder a directory <input> gave: each file's path starts with the
 *  folder's name, which is dropped. */
export async function fromFileList(
  files: { webkitRelativePath: string; arrayBuffer(): Promise<ArrayBuffer> }[],
): Promise<PackageFolder> {
  const out: Record<string, Uint8Array> = {};
  let name = "package";
  for (const f of files) {
    const [top, ...rest] = f.webkitRelativePath.split("/");
    name = top || name;
    const path = rest.join("/");
    if (!path || skipped(path)) continue;
    out[path] = new Uint8Array(await f.arrayBuffer());
  }
  return { name, files: out, handle: null };
}

/** Write *files* (by path) into *dir* and remove *removed* from it. */
export async function writeToFolder(
  dir: DirectoryHandle,
  files: Record<string, Uint8Array>,
  removed: string[],
): Promise<void> {
  if (dir.requestPermission && (await dir.requestPermission({ mode: "readwrite" })) !== "granted")
    throw new Error("The browser was not allowed to write to the package's folder.");
  const parent = async (path: string, create: boolean) => {
    const parts = path.split("/");
    let d = dir;
    for (const part of parts.slice(0, -1)) d = await d.getDirectoryHandle(part, { create });
    return { d, name: parts[parts.length - 1] };
  };
  for (const [path, data] of Object.entries(files)) {
    const { d, name } = await parent(path, true);
    const w = await (await d.getFileHandle(name, { create: true })).createWritable();
    await w.write(data);
    await w.close();
  }
  for (const path of removed) {
    try {
      const { d, name } = await parent(path, false);
      await d.removeEntry(name);
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "NotFoundError")) throw e;
    }
  }
}

// --- A zip of the changed files, for a folder that cannot be written --------

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

export function crc32(data: Uint8Array): number {
  let c = 0xffffffff;
  for (const b of data) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** A zip archive (stored, not compressed) of *files*, by path. */
export function zip(files: Record<string, Uint8Array>): Uint8Array {
  const encoder = new TextEncoder();
  const local: Uint8Array[] = [];
  const central: Uint8Array[] = [];
  let offset = 0;
  const entries = Object.entries(files).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  for (const [path, data] of entries) {
    const name = encoder.encode(path);
    const crc = crc32(data);
    const head = new Uint8Array(30 + name.length);
    const h = new DataView(head.buffer);
    h.setUint32(0, 0x04034b50, true);
    h.setUint16(4, 20, true); // version needed
    h.setUint16(6, 0x0800, true); // UTF-8 names
    h.setUint16(8, 0, true); // stored
    h.setUint16(12, 0x21, true); // 1980-01-01
    h.setUint32(14, crc, true);
    h.setUint32(18, data.length, true);
    h.setUint32(22, data.length, true);
    h.setUint16(26, name.length, true);
    head.set(name, 30);
    const dir = new Uint8Array(46 + name.length);
    const c = new DataView(dir.buffer);
    c.setUint32(0, 0x02014b50, true);
    c.setUint16(4, 20, true);
    c.setUint16(6, 20, true);
    c.setUint16(8, 0x0800, true);
    c.setUint16(14, 0x21, true);
    c.setUint32(16, crc, true);
    c.setUint32(20, data.length, true);
    c.setUint32(24, data.length, true);
    c.setUint16(28, name.length, true);
    c.setUint32(42, offset, true);
    dir.set(name, 46);
    local.push(head, data);
    central.push(dir);
    offset += head.length + data.length;
  }
  const size = central.reduce((n, d) => n + d.length, 0);
  const end = new Uint8Array(22);
  const e = new DataView(end.buffer);
  e.setUint32(0, 0x06054b50, true);
  e.setUint16(8, entries.length, true);
  e.setUint16(10, entries.length, true);
  e.setUint32(12, size, true);
  e.setUint32(16, offset, true);
  const out = new Uint8Array(offset + size + end.length);
  let at = 0;
  for (const part of [...local, ...central, end]) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}
