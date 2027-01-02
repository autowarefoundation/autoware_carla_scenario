// The editor's state and the operations on it. One store for the document
// and the UI around it; the preview's run has its own store, so its progress
// re-renders only what shows it.

import { changeStore } from "../agent/changes";
import type { GitHubSource } from "../github/client";
import {
  builtinFor,
  type LoadedMap,
  lacksXodr,
  loadMap,
  type MapSource,
  namedBuiltin,
  sourceKey,
} from "../map/maps";
import { normaliseDocument, type ScenarioDocument, syncLayout, template } from "../model/doc";
import { DocumentFormatError, formatOf } from "../model/migrations";
import { type PackageManifest, readManifest } from "../model/packageManifest";
import { schema } from "../model/schema";
import { type Issue, validateDocument } from "../model/validate";
import { dumpDocumentYaml, loadYaml } from "../model/yaml";
import type { PreviewOutcome } from "../preview/types";
import type { PackageFolder } from "../upgrade/folder";
import { createStore } from "./createStore";
import {
  type DraftMeta,
  deleteDraft,
  listDrafts,
  loadDraft,
  newDraftId,
  saveDraft,
} from "./drafts";
import { decodeShare, encodeShare } from "./share";

export type Selection =
  | { kind: "scenario" }
  | { kind: "entity"; id: string }
  | { kind: "action"; id: string }
  | { kind: "condition"; id: string }
  | { kind: "advanced" };

export interface Picking {
  label: string;
  /** Lanelets already chosen (a list field), highlighted. */
  current: number[];
  onPick: (id: number) => void;
  multiple: boolean;
}

export interface AppState {
  drafts: DraftMeta[];
  draft: DraftMeta | null;
  doc: ScenarioDocument | null;
  past: ScenarioDocument[];
  future: ScenarioDocument[];
  selection: Selection;
  map: LoadedMap | null;
  mapStatus: string | null;
  mapError: string | null;
  picking: Picking | null;
  issues: Issue[] | null;
  previewOpen: boolean;
  draftsOpen: boolean;
  mapDialogOpen: boolean;
  /** An exported package's manifest, read to show how to upgrade it. */
  upgradePackage: PackageManifest | null;
  /** That package's folder, when the user chose it (src/upgrade/). */
  upgradeFolder: PackageFolder | null;
  theme: "light" | "dark";
  toast: { text: string; level: "info" | "error" } | null;
  /** Map focus request: the map view centres on it once. */
  focus: { x: number; y: number; seq: number } | null;
}

function initialTheme(): "light" | "dark" {
  try {
    const saved = localStorage.getItem("acs-editor.theme");
    if (saved === "light" || saved === "dark") return saved;
    return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  } catch {
    return "light";
  }
}

export const app = createStore<AppState>({
  drafts: [],
  draft: null,
  doc: null,
  past: [],
  future: [],
  selection: { kind: "scenario" },
  map: null,
  mapStatus: null,
  mapError: null,
  picking: null,
  issues: null,
  previewOpen: false,
  draftsOpen: false,
  mapDialogOpen: false,
  upgradePackage: null,
  upgradeFolder: null,
  theme: initialTheme(),
  toast: null,
  focus: null,
});

export interface PreviewState {
  /** The last run's outcome. */
  outcome: PreviewOutcome | null;
  status: "idle" | "running" | "ready" | "error";
  /** What a run is doing, or why it failed. */
  message: string | null;
  /** The document or the map changed since the outcome's run. */
  stale: boolean;
  /** Show the traffic lights' labels (ids, states, stop lines) in the
   *  recording's 3D view; hidden by default, as they cover the scene. */
  lightLabels: boolean;
}

export const previewStore = createStore<PreviewState>({
  outcome: null,
  status: "idle",
  message: null,
  stale: false,
  lightLabels: false,
});

// --- Toasts -------------------------------------------------------------------

let toastTimer: ReturnType<typeof setTimeout> | undefined;
export function toast(text: string, level: "info" | "error" = "info", ms?: number): void {
  app.set({ toast: { text, level } });
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => app.set({ toast: null }), ms ?? (level === "error" ? 7000 : 3500));
}

// --- Editing with undo ----------------------------------------------------------

const HISTORY = 200;
let lastCoalesce: { key: string; at: number } | null = null;

/** Apply `fn` to a copy of the document, recording the old one for undo.
 * Edits with the same `coalesce` key within a second are one undo step
 * (typing in a field). */
export function edit(fn: (doc: ScenarioDocument) => void, coalesce?: string): void {
  const { doc, past } = app.get();
  if (!doc) return;
  const next = structuredClone(doc);
  fn(next);
  syncLayout(next);
  const now = Date.now();
  const merge =
    coalesce && lastCoalesce && lastCoalesce.key === coalesce && now - lastCoalesce.at < 1000;
  lastCoalesce = coalesce ? { key: coalesce, at: now } : null;
  app.set({
    doc: next,
    past: merge ? past : [...past.slice(-HISTORY + 1), doc],
    future: [],
  });
  scheduleSave();
}

/** Replace the whole document (a coding agent's edit, #3635): one undo step. */
export function replaceDocument(next: ScenarioDocument): void {
  const { doc, past } = app.get();
  if (!doc) return;
  syncLayout(next);
  lastCoalesce = null;
  app.set({ doc: next, past: [...past.slice(-HISTORY + 1), doc], future: [] });
  scheduleSave();
}

export function undo(): void {
  const { doc, past, future } = app.get();
  if (!doc || past.length === 0) return;
  lastCoalesce = null;
  app.set({ doc: past[past.length - 1], past: past.slice(0, -1), future: [doc, ...future] });
  scheduleSave();
}

export function redo(): void {
  const { doc, past, future } = app.get();
  if (!doc || future.length === 0) return;
  lastCoalesce = null;
  app.set({ doc: future[0], past: [...past, doc], future: future.slice(1) });
  scheduleSave();
}

export function select(selection: Selection): void {
  app.set({ selection, picking: null });
}

// --- Drafts ---------------------------------------------------------------------

let saveTimer: ReturnType<typeof setTimeout> | undefined;
function scheduleSave(): void {
  keepSample();
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveNow, 400);
}

/** The open draft was changed: if it was the untouched starter, it is now a
 *  draft of the user's. */
function keepSample(): void {
  const { draft } = app.get();
  if (!draft?.sample) return;
  const { sample: _, ...mine } = draft;
  app.set({ draft: mine });
}

export function saveNow(): void {
  const { draft, doc } = app.get();
  // An untouched starter has nothing to save, and may have been replaced.
  if (!draft || !doc || draft.sample) return;
  const meta: DraftMeta = {
    ...draft,
    name: doc.title || doc.id || draft.name,
    updatedAt: new Date().toISOString(),
  };
  saveDraft(meta, { document: doc });
  app.set({ draft: meta, drafts: listDrafts() });
}

/** The site's map a document names, as a draft's map. */
export function mapSourceFor(doc: ScenarioDocument): MapSource | null {
  const builtin = builtinFor(doc.map);
  return builtin ? { kind: "builtin", key: builtin.key } : null;
}

/** What else forgets the open draft when another one replaces it (the
 *  preview's controller, which imports this module). */
const draftClosedListeners = new Set<() => void>();

/** Call *fn* whenever another draft is opened in place of the open one;
 *  returns the function that stops it. */
export function onDraftClosed(fn: () => void): () => void {
  draftClosedListeners.add(fn);
  return () => draftClosedListeners.delete(fn);
}

const OPEN_DRAFT = "acs-editor.open";

/** Open draft *id*; whether it could be read. */
export function openDraft(id: string): boolean {
  saveNow();
  const meta = listDrafts().find((d) => d.id === id);
  const data = loadDraft(id);
  if (!meta || !data) {
    toast("That draft could not be read", "error");
    return false;
  }
  let doc: ScenarioDocument;
  try {
    // A draft a newer version of the editor saved may be in a newer format.
    doc = normaliseDocument(data.document);
  } catch (e) {
    toast(`${meta.name}: ${e instanceof Error ? e.message : String(e)}`, "error");
    return false;
  }
  // Nothing of the previous draft carries over: the agent's change marks
  // (its ids are shared between drafts) and the preview's run and outcome.
  // A coding agent's own edit replaces the document with replaceDocument,
  // which keeps its marks.
  changeStore.set({ edit: null, open: false });
  for (const fn of draftClosedListeners) fn();
  app.set({
    draft: meta,
    doc,
    past: [],
    future: [],
    selection: { kind: "scenario" },
    issues: null,
    draftsOpen: false,
    picking: null,
  });
  previewStore.set({ outcome: null, stale: false });
  try {
    // This tab's, so a reload goes on with it and a new visit does not.
    sessionStorage.setItem(OPEN_DRAFT, id);
  } catch {
    /* private mode */
  }
  void openDraftMap(meta, doc);
  const format = formatOf(data.document);
  if (format !== null && format < schema.format_version) {
    toast(
      `${meta.name} was saved in document format ${format}: it is converted to ` +
        `${schema.format_version}, and saved so when you edit it.`,
    );
  }
  return true;
}

export function createDraft(
  doc: ScenarioDocument,
  mapSource?: MapSource | null,
  github?: GitHubSource,
  sample = false,
): void {
  const normal = normaliseDocument(doc);
  syncLayout(normal);
  const meta: DraftMeta = {
    id: newDraftId(),
    name: normal.title || normal.id,
    updatedAt: new Date().toISOString(),
    mapSource: mapSource === undefined ? mapSourceFor(normal) : mapSource,
    ...(github ? { github } : {}),
    ...(sample ? { sample: true as const } : {}),
  };
  saveDraft(meta, { document: normal });
  app.set({ drafts: listDrafts() });
  openDraft(meta.id);
}

/** Change draft *id*'s entry in the index, whether it is open or not. */
export function updateDraftMeta(id: string, patch: Partial<DraftMeta>): void {
  if (app.get().draft?.id === id) {
    keepSample();
    app.set({ draft: { ...app.get().draft!, ...patch } });
    saveNow();
    return;
  }
  const meta = listDrafts().find((d) => d.id === id);
  const data = loadDraft(id);
  if (meta && data) saveDraft({ ...meta, ...patch }, data);
  app.set({ drafts: listDrafts() });
}

export function newFromTemplate(name: "starter" | "blank"): void {
  const sample = name === "starter";
  // Untouched starters would only pile up, each of its own release.
  if (sample) for (const d of listDrafts()) if (d.sample) deleteDraft(d.id);
  createDraft(template(name), undefined, undefined, sample);
}

export function duplicateDraft(id: string): void {
  const data = loadDraft(id);
  const meta = listDrafts().find((d) => d.id === id);
  if (!data) return;
  const doc = structuredClone(data.document);
  doc.title = `${doc.title || doc.id} (copy)`;
  createDraft(doc, meta?.mapSource);
}

export function removeDraft(id: string): void {
  deleteDraft(id);
  const { draft } = app.get();
  const drafts = listDrafts();
  app.set({ drafts });
  if (draft?.id === id) {
    if (drafts.length) openDraft(drafts[0].id);
    else newFromTemplate("starter");
  }
}

/** Say that *fileName*, written in document *format*, was opened as a draft. */
export function reportImported(fileName: string, format: number | null): void {
  const converted = format !== null && format < schema.format_version;
  toast(
    converted
      ? `Imported ${fileName}, converted from document format ${format} to ` +
          `${schema.format_version}. If it is an exported package's document, ` +
          "drop the package's scenario/manifest.yaml here to see how to upgrade the package."
      : `Imported ${fileName}`,
    "info",
    converted ? 9000 : undefined,
  );
}

/** Import *text*: a scenario document, as a new draft, or an exported
 *  package's manifest, whose upgrade the editor then explains. */
export function importYaml(text: string, fileName = "draft.yaml"): void {
  try {
    const data = loadYaml(text);
    const manifest = readManifest(data);
    if (manifest) {
      app.set({ upgradePackage: manifest, upgradeFolder: null, draftsOpen: false });
      return;
    }
    const format = formatOf(data);
    createDraft(normaliseDocument(data));
    reportImported(fileName, format);
  } catch (e) {
    toast(`${fileName}: ${e instanceof Error ? e.message : String(e)}`, "error");
  }
}

export function exportYaml(): { name: string; text: string } | null {
  const { doc } = app.get();
  if (!doc) return null;
  return { name: `${doc.id || "scenario"}.yaml`, text: dumpDocumentYaml(doc) };
}

export async function shareUrl(): Promise<string | null> {
  const { doc } = app.get();
  if (!doc) return null;
  const code = await encodeShare(doc);
  const url = new URL(location.href);
  url.hash = `doc=${code}`;
  return url.toString();
}

/** Open the draft a shared URL carries; after a reload, the draft this tab had
 *  open; else this release's starter, never a copy of an older one: the
 *  user's drafts are in the Drafts menu. */
export async function boot(): Promise<void> {
  app.set({ drafts: listDrafts() });
  const m = /[#&]doc=([\w-]+)/.exec(location.hash);
  if (m) {
    try {
      const doc = normaliseDocument(await decodeShare(m[1]));
      history.replaceState(null, "", location.pathname + location.search);
      createDraft(doc);
      toast("Opened the shared scenario as a new draft");
      return;
    } catch (e) {
      toast(
        e instanceof DocumentFormatError
          ? `The shared scenario: ${e.message}`
          : "The shared link could not be read",
        "error",
      );
    }
  }
  let open: string | null = null;
  try {
    open = sessionStorage.getItem(OPEN_DRAFT);
  } catch {
    /* private mode */
  }
  const drafts = listDrafts().filter((d) => !d.sample);
  if (open && drafts.some((d) => d.id === open) && openDraft(open)) return;
  newFromTemplate("starter");
  if (drafts.length && !app.get().toast)
    toast("This is the sample scenario. Your drafts are in the menu at its name, top left");
}

// --- Map --------------------------------------------------------------------------

let mapLoading: string | null = null;

export async function ensureMap(source: MapSource | null): Promise<void> {
  const { map } = app.get();
  if (!source) {
    app.set({ map: null, mapStatus: null, mapError: "This draft has no map yet: load one." });
    return;
  }
  const key = sourceKey(source);
  if (map && sourceKey(map.source) === key) {
    app.set({ mapError: null });
    return;
  }
  if (mapLoading === key) return;
  mapLoading = key;
  app.set({ mapStatus: "Loading map…", mapError: null });
  try {
    const loaded = await loadMap(source, (text) => app.set({ mapStatus: text }));
    if (mapLoading !== key) return;
    app.set({ map: loaded, mapStatus: null, mapError: null });
  } catch (e) {
    if (mapLoading !== key) return;
    app.set({ mapStatus: null, mapError: e instanceof Error ? e.message : String(e) });
  } finally {
    if (mapLoading === key) mapLoading = null;
  }
}

/** Load the map of the draft just opened. One the user loaded earlier without
 *  its .xodr gives way to the site's map, when the document names that: no
 *  preview runs on it, and the document's lanelet ids are not its. It stays
 *  in the Map dialog, and a map in use in this visit is left alone. */
async function openDraftMap(meta: DraftMeta, doc: ScenarioDocument): Promise<void> {
  const source = meta.mapSource ?? mapSourceFor(doc);
  const named = namedBuiltin(doc.map);
  const { map } = app.get();
  if (source?.kind === "user" && named && !(map && sourceKey(map.source) === sourceKey(source))) {
    app.set({ mapStatus: "Loading map…", mapError: null });
    const incomplete = await lacksXodr(source.key).catch(() => false);
    // Another draft, or another map for this one, was chosen meanwhile.
    const now = app.get().draft;
    if (now?.id !== meta.id || now.mapSource !== meta.mapSource) return;
    if (incomplete) {
      setDraftMap({ kind: "builtin", key: named.key });
      toast(
        `Back on ${named.title}, the map the scenario names: the one loaded before has no .xodr`,
        "info",
        7000,
      );
      return;
    }
  }
  await ensureMap(source);
}

/** Use `source` for the open draft. */
export function setDraftMap(source: MapSource): void {
  const { draft } = app.get();
  if (draft) updateDraftMeta(draft.id, { mapSource: source });
  ensureMap(source);
}

// --- Validation -------------------------------------------------------------------

export function runValidation(): Issue[] {
  const { doc, map } = app.get();
  if (!doc) return [];
  const issues = validateDocument(doc, map?.lanelets ?? null);
  app.set({ issues });
  return issues;
}

export function setTheme(theme: "light" | "dark"): void {
  try {
    localStorage.setItem("acs-editor.theme", theme);
  } catch {
    /* private mode */
  }
  app.set({ theme });
}
