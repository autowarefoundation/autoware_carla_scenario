// Lanelet2 map frame -> CARLA world coordinates (web_editor/DESIGN.md,
// "Coordinates").
//
//   mgrs_offset = MGRS(forward(geo origin of the .xodr geoReference))
//   carla_x =  (local_x - mgrs_offset.x)
//   carla_y = -(local_y - mgrs_offset.y)
//
// A map whose map_projector_info.yaml says `projector_type: Local` has the
// offset (0, 0) (mapOffset).
//
// The transverse Mercator below is Krüger's series to n^4 (sub-millimetre
// within a UTM zone), enough to place the geo origin and to stand in for a
// node's missing local_x/local_y.

/** The file beside a Lanelet2 map that says how to read it (Autoware's). */
export const PROJECTOR_FILE = "map_projector_info.yaml";

export interface Offset {
  x: number;
  y: number;
}

const WGS84_A = 6378137.0;
const WGS84_F = 1 / 298.257223563;
const MGRS_SQUARE = 100000;

export interface TmercParams {
  lat0: number;
  lon0: number;
  k0: number;
  x0: number;
  y0: number;
}

function mod(value: number, m: number): number {
  return ((value % m) + m) % m;
}

/** The parameters of a `+proj=tmerc`/`+proj=utm` string, or null. */
export function parseProj(text: string): TmercParams | null {
  const proj = /\+proj=(\w+)/.exec(text)?.[1];
  const num = (key: string, fallback: number): number => {
    const m = new RegExp(`\\+${key}=([-+0-9.eE]+)`).exec(text);
    return m ? Number(m[1]) : fallback;
  };
  if (proj === "tmerc") {
    return {
      lat0: num("lat_0", 0),
      lon0: num("lon_0", 0),
      k0: num("k_0", num("k", 1)),
      x0: num("x_0", 0),
      y0: num("y_0", 0),
    };
  }
  if (proj === "utm") {
    const zone = num("zone", 0);
    if (!zone) return null;
    const south = /\+south\b/.test(text);
    return { lat0: 0, lon0: zone * 6 - 183, k0: 0.9996, x0: 500000, y0: south ? 10000000 : 0 };
  }
  return null;
}

/** The geoReference text of an OpenDRIVE file (CDATA or plain), or null. */
export function xodrGeoReference(xodr: string): string | null {
  const m = /<geoReference>\s*(?:<!\[CDATA\[)?([\s\S]*?)(?:\]\]>)?\s*<\/geoReference>/.exec(
    xodr.slice(0, 20000),
  );
  return m ? m[1].trim() : null;
}

// --- Krüger series --------------------------------------------------------

const n = WGS84_F / (2 - WGS84_F);
const n2 = n * n;
const n3 = n2 * n;
const n4 = n3 * n;
const A = (WGS84_A / (1 + n)) * (1 + n2 / 4 + n4 / 64);
const alpha = [
  n / 2 - (2 / 3) * n2 + (5 / 16) * n3 + (41 / 180) * n4,
  (13 / 48) * n2 - (3 / 5) * n3 + (557 / 1440) * n4,
  (61 / 240) * n3 - (103 / 140) * n4,
  (49561 / 161280) * n4,
];
const beta = [
  n / 2 - (2 / 3) * n2 + (37 / 96) * n3 - (1 / 360) * n4,
  (1 / 48) * n2 + (1 / 15) * n3 - (437 / 1440) * n4,
  (17 / 480) * n3 - (37 / 840) * n4,
  (4397 / 161280) * n4,
];
const e = Math.sqrt(WGS84_F * (2 - WGS84_F));
const deg = Math.PI / 180;

/** Unscaled, unshifted transverse Mercator: (easting, northing) / k0. */
function tmForward(latDeg: number, lonDeg: number, lon0Deg: number): [number, number] {
  const phi = latDeg * deg;
  const lam = (lonDeg - lon0Deg) * deg;
  const t = Math.sinh(Math.atanh(Math.sin(phi)) - e * Math.atanh(e * Math.sin(phi)));
  const xiP = Math.atan2(t, Math.cos(lam));
  const etaP = Math.atanh(Math.sin(lam) / Math.sqrt(1 + t * t));
  let xi = xiP;
  let eta = etaP;
  for (let j = 1; j <= 4; j++) {
    xi += alpha[j - 1] * Math.sin(2 * j * xiP) * Math.cosh(2 * j * etaP);
    eta += alpha[j - 1] * Math.cos(2 * j * xiP) * Math.sinh(2 * j * etaP);
  }
  return [A * eta, A * xi];
}

function tmInverse(easting: number, northing: number, lon0Deg: number): [number, number] {
  const xi = northing / A;
  const eta = easting / A;
  let xiP = xi;
  let etaP = eta;
  for (let j = 1; j <= 4; j++) {
    xiP -= beta[j - 1] * Math.sin(2 * j * xi) * Math.cosh(2 * j * eta);
    etaP -= beta[j - 1] * Math.cos(2 * j * xi) * Math.sinh(2 * j * eta);
  }
  const chi = Math.asin(Math.sin(xiP) / Math.cosh(etaP));
  // Conformal latitude -> geodetic latitude, by fixed-point iteration.
  let phi = chi;
  for (let i = 0; i < 8; i++) {
    const s = Math.sin(phi);
    phi =
      2 * Math.atan(Math.tan(Math.PI / 4 + chi / 2) * ((1 + e * s) / (1 - e * s)) ** (e / 2)) -
      Math.PI / 2;
  }
  const lam = Math.atan2(Math.sinh(etaP), Math.cos(xiP));
  return [phi / deg, lon0Deg + lam / deg];
}

export function tmercForward(p: TmercParams, lat: number, lon: number): [number, number] {
  const [e0, n0] = tmForward(lat, lon, p.lon0);
  const [, nLat0] = tmForward(p.lat0, p.lon0, p.lon0);
  return [p.k0 * e0 + p.x0, p.k0 * (n0 - nLat0) + p.y0];
}

export function tmercInverse(p: TmercParams, x: number, y: number): [number, number] {
  const [, nLat0] = tmForward(p.lat0, p.lon0, p.lon0);
  return tmInverse((x - p.x0) / p.k0, (y - p.y0) / p.k0 + nLat0, p.lon0);
}

/** UTM easting/northing of (lat, lon) in its own zone (northern hemisphere
 * northing; southern adds 10,000 km). */
export function utmForward(lat: number, lon: number): [number, number] {
  const zone = Math.floor((lon + 180) / 6) + 1;
  const p: TmercParams = {
    lat0: 0,
    lon0: zone * 6 - 183,
    k0: 0.9996,
    x0: 500000,
    y0: lat < 0 ? 10000000 : 0,
  };
  return tmercForward(p, lat, lon);
}

/** UTM(lat, lon) modulo 100 km: what a Lanelet2 node's local_x/local_y are. */
export function mgrsLocal(lat: number, lon: number): [number, number] {
  const [x, y] = utmForward(lat, lon);
  return [mod(x, MGRS_SQUARE), mod(y, MGRS_SQUARE)];
}

/** The MGRS offset of an OpenDRIVE geoReference; (0, 0) without one. */
export function mgrsOffset(geoReference: string | null): Offset {
  if (!geoReference) return { x: 0, y: 0 };
  const p = parseProj(geoReference);
  if (!p) return { x: 0, y: 0 };
  const isUtmLike =
    p.lat0 === 0 &&
    Math.abs(p.k0 - 0.9996) < 1e-12 &&
    Math.abs(mod(p.lon0 + 183, 6)) < 1e-9 &&
    p.lon0 >= -180 &&
    p.lon0 <= 180;
  if (isUtmLike) {
    // The converter's frame: UTM shifted so the origin is the map's corner.
    // The geo origin (projecting to 0,0) is at UTM (x0' , y0') with
    // x0' = 500000 - x0 and y0' = -y0, and 500000 is a multiple of 100 km.
    return { x: mod(-p.x0, MGRS_SQUARE), y: mod(-p.y0, MGRS_SQUARE) };
  }
  const [lat, lon] = tmercInverse(p, 0, 0);
  const [x, y] = mgrsLocal(lat, lon);
  return { x, y };
}

/** Where the OpenDRIVE frame starts in the Lanelet2 map's, for a map with the
 *  descriptor *projector* (its map_projector_info.yaml's text): (0, 0) for a
 *  `Local` map, whose local tags are in the OpenDRIVE's own frame
 *  (coordinate/map_manager.py's _xodr_offset). */
export function mapOffset(geoReference: string | null, projector: string | null): Offset {
  if (projector && /^projector_type:\s*["']?Local["']?\s*(?:#.*)?$/m.test(projector))
    return { x: 0, y: 0 };
  return mgrsOffset(geoReference);
}

/** Lanelet2 map frame -> CARLA (x, y). */
export function toCarla(offset: Offset, localX: number, localY: number): [number, number] {
  return [localX - offset.x, -(localY - offset.y)];
}
