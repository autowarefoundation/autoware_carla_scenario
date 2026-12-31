"""Bring a Scenario IR document written in an older format to the current one.

A document records the format it is written in (``version``, the
:data:`~.models.DOCUMENT_FORMAT_VERSION` of the framework that wrote it; a
document without one is in format 1, the first).  When the on-disk shape of a
document changes incompatibly, the format version is bumped and a migration
is registered here: a function from a document in format *n* to the same
document in format *n* + 1, on the plain data (what the YAML holds), before
the model reads it.  Every document is read through :func:`migrate_document`
(:class:`~.models.ScenarioDocument` does it as it validates), so a document
written by any earlier release loads in this one, and saving it writes the
current format -- which is how an exported package is upgraded mechanically
(``scenario-document migrate``).

A document in a format newer than this framework's is refused, naming both:
reading it would drop or misread what this release does not know.

The web editor reads documents too, and carries the same migrations
(``web_editor/app/src/model/migrations.ts``): each migration is written in
both, and the cases under ``test/data/document_migrations/`` -- a document
in an old format and what it becomes -- are checked against both
(``test_document_migrations.py``, ``migrations.test.ts``).

To change the format:

1. bump :data:`~.models.DOCUMENT_FORMAT_VERSION` to *n* + 1;
2. register ``MIGRATIONS[n]`` here and the same function in
   ``migrations.ts``;
3. add a case to ``test/data/document_migrations/`` (``<case>.before.yaml``,
   a document in format *n*, and ``<case>.after.yaml``, what it becomes in the
   current format), and bring the older cases' ``after`` files to the new
   format too, keeping their ``before`` files: they are the documents earlier
   releases wrote, and must keep loading.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Any

__all__ = [
    "MIGRATIONS",
    "DocumentFormatError",
    "Migration",
    "document_format",
    "migrate_document",
    "readable_format",
]

#: A migration: a document's data in format *n* to the same document in
#: format *n* + 1.  It may change its argument (it is handed a copy) and
#: need not set ``version`` (:func:`migrate_document` does).
Migration = Callable[[dict[str, Any]], dict[str, Any]]

#: The migrations, by the format each one reads: ``MIGRATIONS[n]`` turns a
#: format-*n* document into format *n* + 1.  Format 1 is the first, so there
#: is none yet.
MIGRATIONS: Mapping[int, Migration] = {}

#: The format of a document that records none: the first.
FIRST_FORMAT = 1


class DocumentFormatError(ValueError):
    """A document whose format cannot be read: newer than this framework's,
    or not a format version at all."""


def document_format(data: Mapping[str, Any]) -> int:
    """The format *data* is written in: its ``version``, or the first format
    for a document that records none.

    Raises:
        DocumentFormatError: ``version`` is not a positive integer.
    """
    version = data.get("version", FIRST_FORMAT)
    # bool is an int to Python, and YAML's ``true`` is no format; said as
    # every number field of a document says it (models._refuse_bool).
    if isinstance(version, bool):
        raise DocumentFormatError(
            "version must be a number, not a boolean: it is not a document "
            "format version (a positive integer)"
        )
    if not isinstance(version, int):
        raise DocumentFormatError(
            f"version {version!r} is not a document format version "
            "(a positive integer)"
        )
    if version < FIRST_FORMAT:
        raise DocumentFormatError(
            f"version {version} is not a document format version "
            "(a positive integer)"
        )
    return version


def readable_format(data: Mapping[str, Any], target: int) -> int:
    """The format *data* is written in (:func:`document_format`), refused
    when it is newer than *target*, the newest a reader reads.

    Raises:
        DocumentFormatError: The document is in a format newer than *target*
            (written by a newer release), or its ``version`` is no format.
    """
    version = document_format(data)
    if version > target:
        raise DocumentFormatError(
            f"the document is in format {version}, written by a newer "
            "autoware-carla-scenario; this one reads formats up to "
            f"{target}: upgrade autoware-carla-scenario to read it"
        )
    return version


def migrate_document(
    data: Mapping[str, Any],
    target: int,
    migrations: Mapping[int, Migration] = MIGRATIONS,
) -> dict[str, Any]:
    """*data* in format *target*: a copy, every migration from its format up
    applied in turn, and its ``version`` set to *target*.  A document already
    in *target* is copied as it is, its ``version`` recorded where it had
    none.

    Raises:
        DocumentFormatError: The document is in a format newer than *target*
            (written by a newer release), its ``version`` is no format, or a
            migration on the way is missing.
    """
    version = readable_format(data, target)
    migrated = copy.deepcopy(dict(data))
    while version < target:
        step = migrations.get(version)
        if step is None:
            raise DocumentFormatError(
                f"no migration from document format {version} to {version + 1}"
            )
        migrated = step(migrated)
        version += 1
        migrated["version"] = version
    migrated["version"] = target
    return migrated
