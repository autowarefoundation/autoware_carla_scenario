// The time the preview's Rerun viewer is at, so that a recording converted
// again (another view of the same run) opens where the last one was.

/** The part of `@rerun-io/web-viewer`'s WebViewer this reads and sets. */
export interface TimedViewer {
  get_active_recording_id(): string | null;
  get_current_time(recording_id: string, timeline: string): number;
  set_current_time(recording_id: string, timeline: string, time: number): void;
  set_playing(recording_id: string, value: boolean): void;
  get_playing(recording_id: string): boolean;
  get_time_range(recording_id: string, timeline: string): { min: number; max: number } | null;
}

/** The timeline the recording opens on (the converter's time panel). */
export const TIMELINE = "sim_time";

let shown: TimedViewer | null = null;

/** The viewer showing the recording now, or `null` once it is gone. */
export function setShownViewer(viewer: TimedViewer | null): void {
  shown = viewer;
}

/** The time the shown viewer is at, or `null` (no viewer, no recording yet). */
export function shownTime(): number | null {
  const v = shown;
  if (!v) return null;
  try {
    const id = v.get_active_recording_id();
    return id ? v.get_current_time(id, TIMELINE) : null;
  } catch {
    return null;
  }
}

/** Put *viewer* at *time*, paused, once its recording has arrived: tries
 *  every 100 ms for *patienceMs*. */
export function seekWhenLoaded(viewer: TimedViewer, time: number, patienceMs = 5000): void {
  const until = Date.now() + patienceMs;
  const attempt = () => {
    try {
      const id = viewer.get_active_recording_id();
      if (id) {
        viewer.set_current_time(id, TIMELINE, time);
        viewer.set_playing(id, false);
        return;
      }
    } catch {
      /* not ready yet */
    }
    if (Date.now() < until) setTimeout(attempt, 100);
  };
  attempt();
}

/** Play a new run's recording from its first moment, once it has arrived:
 *  tries every 100 ms for *patienceMs*. The viewer opens a recording
 *  following its end, so a run of a few seconds would show as finished. */
export function playFromStart(viewer: TimedViewer, patienceMs = 10000): void {
  const until = Date.now() + patienceMs;
  const attempt = () => {
    try {
      const id = viewer.get_active_recording_id();
      const range = id ? viewer.get_time_range(id, TIMELINE) : null;
      if (id && range) {
        viewer.set_current_time(id, TIMELINE, range.min);
        viewer.set_playing(id, true);
        return;
      }
    } catch {
      /* not ready yet */
    }
    if (Date.now() < until) setTimeout(attempt, 100);
  };
  attempt();
}

/** Play the recording in a loop: when the playback reaches the end of the
 *  timeline (the viewer then sits there, still playing), start it again from
 *  the beginning. A paused viewer, at the end or not, is left alone.
 *  Returns the function that stops looping. */
export function loopPlayback(viewer: TimedViewer, everyMs = 200): () => void {
  const timer = setInterval(() => {
    try {
      const id = viewer.get_active_recording_id();
      const range = id ? viewer.get_time_range(id, TIMELINE) : null;
      if (!id || !range || range.max <= range.min || !viewer.get_playing(id)) return;
      if (viewer.get_current_time(id, TIMELINE) >= range.max) {
        viewer.set_current_time(id, TIMELINE, range.min);
        viewer.set_playing(id, true);
      }
    } catch {
      /* the viewer is starting or gone */
    }
  }, everyMs);
  return () => clearInterval(timer);
}
