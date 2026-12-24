// Bring a document written in an older format to the current one, as the
// framework does (autoware_carla_scenario/authoring/document_migrations.py):
// the same migrations, written in both, checked against the same cases
// (autoware_carla_scenario/test/data/document_migrations/, migrations.test.ts).
// The current format is the one the editor's schema was generated for.
//
// A document records its format in `version`; one that records none is in
// format 1. A document in a newer format than this editor's is refused: it
// was written by a newer editor, whose version of the site reads it.

import { schema } from "./schema";

/** A document's data in format n to the same document in format n + 1. It is
 *  handed a copy, and need not set `version`. */
export type Migration = (data: Record<string, any>) => Record<string, any>;

/** The migrations, by the format each one reads. Format 1 is the first, so
 *  there is none yet. */
export const MIGRATIONS: Readonly<Record<number, Migration>> = {};

export const FIRST_FORMAT = 1;

export class DocumentFormatError extends Error {
  override name = "DocumentFormatError";
}

/** The format *data* is written in: its `version`, or 1 when it has none. */
export function documentFormat(data: Record<string, unknown>): number {
  // Absent, not null: `version:` with no value is no format.
  const version = "version" in data ? data.version : FIRST_FORMAT;
  if (typeof version !== "number" || !Number.isInteger(version) || version < FIRST_FORMAT) {
    throw new DocumentFormatError(
      `version ${JSON.stringify(version)} is not a document format version (a positive integer)`,
    );
  }
  return version;
}

/** *data* in format *target*: a copy, every migration from its format up
 *  applied in turn, its `version` set to *target*. */
export function migrateDocument(
  data: Record<string, unknown>,
  target: number = schema.format_version,
  migrations: Readonly<Record<number, Migration>> = MIGRATIONS,
): Record<string, any> {
  let version = documentFormat(data);
  if (version > target) {
    throw new DocumentFormatError(
      `the document is in format ${version}, written by a newer editor; this one reads ` +
        `formats up to ${target}: open it in a newer version of the Scenario Editor`,
    );
  }
  let migrated: Record<string, any> = structuredClone(data);
  while (version < target) {
    const step = migrations[version];
    if (!step) {
      throw new DocumentFormatError(
        `no migration from document format ${version} to ${version + 1}`,
      );
    }
    migrated = step(migrated);
    version += 1;
    migrated.version = version;
  }
  migrated.version = target;
  return migrated;
}

/** The document in *data*, which may be a draft wrapper (`{document: {...}}`),
 *  as persistence.load_document reads. */
export function unwrapDocument(data: Record<string, unknown>): Record<string, unknown> {
  const inner = data.document;
  return inner && typeof inner === "object" && !Array.isArray(inner) && !("entities" in data)
    ? (inner as Record<string, unknown>)
    : data;
}

/** The format a document (or a draft wrapping one) records, when it records
 *  a valid one. */
export function formatOf(data: unknown): number | null {
  if (!data || typeof data !== "object" || Array.isArray(data)) return null;
  try {
    return documentFormat(unwrapDocument(data as Record<string, unknown>));
  } catch {
    return null;
  }
}
