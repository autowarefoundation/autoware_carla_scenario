// Drafts live in this browser's localStorage: an index, and one entry per
// draft holding its document and the map it is drawn on.

import type { GitHubSource } from "../github/client";
import type { MapSource } from "../map/maps";
import type { ScenarioDocument } from "../model/doc";

export interface DraftMeta {
  id: string;
  name: string;
  updatedAt: string;
  mapSource: MapSource | null;
  /** The repository file it was opened from, when it was. */
  github?: GitHubSource;
  /** The starter as it was made, not edited yet: nothing of the user's, so
   *  the newest starter takes its place. */
  sample?: true;
}

export interface DraftData {
  document: ScenarioDocument;
}

const INDEX = "acs-editor.drafts.v1";
const ENTRY = (id: string) => `acs-editor.draft.v1.${id}`;

function storage(): Storage | null {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

export function listDrafts(): DraftMeta[] {
  const raw = storage()?.getItem(INDEX);
  if (!raw) return [];
  try {
    const list = JSON.parse(raw) as DraftMeta[];
    return Array.isArray(list) ? list : [];
  } catch {
    return [];
  }
}

function writeIndex(list: DraftMeta[]): void {
  storage()?.setItem(INDEX, JSON.stringify(list));
}

export function loadDraft(id: string): DraftData | null {
  const raw = storage()?.getItem(ENTRY(id));
  if (!raw) return null;
  try {
    return JSON.parse(raw) as DraftData;
  } catch {
    return null;
  }
}

export function saveDraft(meta: DraftMeta, data: DraftData): void {
  const s = storage();
  if (!s) return;
  s.setItem(ENTRY(meta.id), JSON.stringify(data));
  const list = listDrafts().filter((d) => d.id !== meta.id);
  list.unshift(meta);
  writeIndex(list);
}

export function deleteDraft(id: string): void {
  storage()?.removeItem(ENTRY(id));
  writeIndex(listDrafts().filter((d) => d.id !== id));
}

export function newDraftId(): string {
  return `d${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
}
