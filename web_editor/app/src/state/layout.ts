// How the left column is shared between the scenario's timeline and the
// preview below it, while the preview is open: the timeline's share of the
// column's height, which the splitter between them sets and this browser
// keeps.

const KEY = "acs-editor.timeline-share";

/** The timeline's share before anyone has moved the splitter. */
export const DEFAULT_SHARE = 0.55;
/** Neither pane gets less than this share of the column. */
export const MIN_SHARE = 0.15;
export const MAX_SHARE = 0.85;

export function clampShare(share: number): number {
  if (!Number.isFinite(share)) return DEFAULT_SHARE;
  return Math.min(MAX_SHARE, Math.max(MIN_SHARE, share));
}

/** The timeline's share for a pointer at *y* in a column from *top* to
 *  *top + height* (client coordinates). */
export function shareAt(y: number, top: number, height: number): number {
  return height > 0 ? clampShare((y - top) / height) : DEFAULT_SHARE;
}

export function loadShare(): number {
  try {
    const saved = globalThis.localStorage?.getItem(KEY);
    return saved === null || saved === undefined ? DEFAULT_SHARE : clampShare(Number(saved));
  } catch {
    return DEFAULT_SHARE;
  }
}

export function saveShare(share: number): void {
  try {
    globalThis.localStorage?.setItem(KEY, String(clampShare(share)));
  } catch {
    /* storage unavailable: the share lasts for this page only */
  }
}
