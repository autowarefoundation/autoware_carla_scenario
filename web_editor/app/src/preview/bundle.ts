// What web_editor/pyodide/bundle.py writes beside the wheels, and where the
// worker loads Pyodide from for it.

/** `bundle.json`. */
export interface BundleManifest {
  pyodide: string;
  roots: string[];
  /** Where Pyodide's core loads from, when not the bundle itself
   *  (`bundle.py --remote`: Pyodide's CDN). */
  index_url?: string;
}

/** `loadPyodide`'s options for a bundle at *base*: its lock and its own
 *  wheels from the bundle, Pyodide's core from `index_url` if it names one. */
export function pyodideLocation(base: string, manifest: BundleManifest) {
  return {
    indexURL: manifest.index_url ?? base,
    lockFileURL: `${base}pyodide-lock.json`,
    packageBaseUrl: base,
  };
}
