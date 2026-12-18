// Where Rerun's web viewer loads its wasm (about 49 MB) from.
//
// A built site takes it from the CDN that publishes the viewer's npm package,
// in the version the app is built with, rather than serving a copy with every
// version of the docs (#3675); `npm run dev` serves the copy in node_modules.

declare const __RERUN_VIEWER_VERSION__: string;

/** The CDN directory holding `re_viewer_bg.wasm` of *version*. */
export function rerunViewerCdn(version: string): string {
  return `https://cdn.jsdelivr.net/npm/@rerun-io/web-viewer@${version}/`;
}

/** `WebViewer.start`'s `base_url`: the CDN in a built site, else none. */
export function rerunViewerBaseUrl(production: boolean = import.meta.env.PROD): string | undefined {
  return production ? rerunViewerCdn(__RERUN_VIEWER_VERSION__) : undefined;
}
