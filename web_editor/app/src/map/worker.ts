// Parses a Lanelet2 .osm off the main thread (the sample map is 10 MB).

/// <reference lib="webworker" />

import { bytesToText } from "./bytes";
import type { Offset } from "./coords";
import { parseLaneletMap } from "./osm";

export interface MapWorkerRequest {
  id: number;
  osm: ArrayBuffer;
  offset: Offset;
}

self.onmessage = async (ev: MessageEvent<MapWorkerRequest>) => {
  const { id, osm, offset } = ev.data;
  try {
    const text = await bytesToText(osm);
    const map = parseLaneletMap(text, offset);
    (self as unknown as Worker).postMessage({ id, map });
  } catch (e) {
    (self as unknown as Worker).postMessage({
      id,
      error: e instanceof Error ? e.message : String(e),
    });
  }
};
