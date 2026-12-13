"""Document mutations behind the editor's HTTP routes.

Routes parse a request and render a template; every change to a
:class:`~autoware_carla_scenario.authoring.models.ScenarioDocument` happens
here, so the rules about *what* an edit means live in one place and can be
tested without a web client.

Mutations are metadata-driven: adding a node seeds it from its spec's field
defaults and updating one parses the form through the same spec, so a newly
registered primitive is editable with no change to this module.
"""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import shutil
import stat
import tempfile
import threading
import uuid
import weakref
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    Callable,
    ClassVar,
    Mapping,
    Optional,
    Sequence,
    cast,
    get_args,
)

from ..authoring._builders_generated import ONCE_ACTIONS, OVERRIDING_ACTIONS
from ..authoring.models import (
    AUTO_MODEL,
    ActionNode,
    BindingRef,
    ConditionNode,
    ConstraintNode,
    EgoDriver,
    Entity,
    EntityKind,
    GoalSpec,
    LaneletMode,
    LaneletSlot,
    MapRef,
    ScenarioDocument,
    SpawnSpec,
    VertexCondition,
    action_entity,
    as_action_phase,
    condition_refs,
)
from ..authoring.persistence import Draft, DraftStore, load_yaml
from ..authoring.registry import (
    default_params,
    is_checked,
    field_holders,
    get_action_spec,
    get_binding_spec,
    get_condition_spec,
    get_constraint_spec,
)
from ..authoring.starter import blank_document, new_document
from ..maps import (
    KNOWN_REPOSITORIES,
    MapCacheError,
    MapResolutionError,
    MapRepository,
    MapSource,
    MapSourceError,
    OpenDriveUnavailable,
    ensure_xodr,
    list_maps,
    pin_source,
    resolve_directory,
    resolve_map,
)
from ..authoring.validator import (
    ValidationReport,
    signal_controller_nodes,
    validate_document,
)
from ..serve_bind import check_port
from .forms import (
    field_present,
    merge_params,
    parse_int_list,
    parse_params,
    parse_records,
)
from .parameter_fields import PARAMETERS_FIELD, sweep_fields, sweep_from_rows
from .form_values import float_field, int_field
from .gate_fields import (
    GATE_CONSISTENCY_FIELDS,
    GATE_FIELDS,
    GATE_ITEM_FIELD,
    GateField,
)
from .naming import unique_entity_id
from .naming import unused_name as _unused_name
from .revisions import (
    WRITER_DRAFTS,
    WRITER_HISTORY,
    WriterHistory,
    form_revision,
    is_current,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..authoring.models import GateSpec, RouteSearch
    from ..maps import MapEntry

logger = logging.getLogger(__name__)

__all__ = [
    "EditorError",
    "EditorService",
    "EditorStorageError",
    "StagedArchive",
    "GATE_CONSISTENCY_FIELDS",
    "GATE_FIELDS",
    "GATE_ITEM_FIELD",
    "as_int",
    "SLOT_FAIL",
    "SLOT_PASS",
    "condition_actions",
    "default_export_dir",
    "EXPORT_DIR_ENV",
]

#: Environment variable choosing where an exported package's archive is
#: staged for download (kept until the draft is deleted or exported again).
EXPORT_DIR_ENV = "SCENARIO_EDITOR_EXPORT_DIR"

#: Condition slots that are not attached to an action.
SLOT_PASS = "pass"
SLOT_FAIL = "fail"


def default_export_dir() -> Path:
    """Return the directory exported scenario packages are written to.

    :data:`EXPORT_DIR_ENV` when it is set and not blank, else
    ``scenario_packages`` under the working directory.
    """
    env = (os.environ.get(EXPORT_DIR_ENV) or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / "scenario_packages").resolve()


class EditorError(Exception):
    """Raised when a request asks for something the document cannot do."""


class StaleDraftError(Exception):
    """Raised when a form was rendered from an older copy of the draft.

    Every inspector form posts all of its fields, so applying one rendered
    before another tab (or window) changed the draft would put back what that
    tab changed.  Not an :class:`EditorError`: nothing in the form is wrong,
    the page is out of date, and the fix is to reload it (#2345).

    Attributes:
        draft_id: The draft the form was for.
    """

    def __init__(self, message: str, draft_id: str) -> None:
        super().__init__(message)
        self.draft_id = draft_id


#: How many of a draft's latest saves, and of drafts, the editor remembers the
#: writers of: editor.revisions's (#2355).  _WRITER_DRAFTS is read
#: at each save, _WRITER_HISTORY when the service is built.
_WRITER_HISTORY = WRITER_HISTORY
_WRITER_DRAFTS = WRITER_DRAFTS


class EditorStorageError(Exception):
    """Raised when a directory the editor writes to refused the write.

    The drafts directory, for a draft (#1747), or the export directory, for
    a wheelhouse being staged for download (#2559).

    Not an :class:`EditorError`: that one is the request's problem, shown as
    "not found" or as a notice beside the form, while this one is the
    server's -- a directory it may not write to, a read-only file system, a
    full disk -- and no edit of the request fixes it.

    Attributes:
        directory: The directory the write went to.
        errno: The failed write's ``errno``, if it had one.
        heading: What the error page says could not be done.
    """

    def __init__(
        self,
        message: str,
        directory: Path,
        errno: int | None,
        heading: str = "Cannot save drafts",
    ) -> None:
        super().__init__(message)
        self.directory = directory
        self.errno = errno
        self.heading = heading


@contextmanager
def _storage_errors(store: DraftStore, action: str = "written to") -> "Iterator[None]":
    """Turn a failed write to *store* into an :class:`EditorStorageError`.

    *action* says what was refused, as in "the draft could not be
    *action* the drafts directory".
    """
    try:
        yield
    except OSError as exc:
        raise EditorStorageError(
            f"The draft could not be {action} the drafts directory "
            f"{store.root}: {exc.strerror or exc}. Check that the directory "
            "exists, that the editor may write to it, and that there is space "
            "left on its disk (it is set by --drafts or SCENARIO_EDITOR_DRAFTS).",
            directory=store.root,
            errno=exc.errno,
        ) from exc


@contextmanager
def _export_errors(directory: Path) -> "Iterator[None]":
    """Turn a failed write to the export *directory* into an
    :class:`EditorStorageError`, as :func:`_storage_errors` does for the
    drafts directory.

    Staging writes a wheelhouse of a few hundred MB, so a full disk is a
    realistic way for an export to fail after its build succeeded (#2559).
    """
    try:
        yield
    except OSError as exc:
        raise EditorStorageError(
            "The exported wheelhouse could not be staged for download in the "
            f"export directory {directory}: {exc.strerror or exc}. Check that "
            "the directory exists, that the editor may write to it, and that "
            "there is space left on its disk (it is set by --export-dir or "
            f"{EXPORT_DIR_ENV}).",
            directory=directory,
            errno=exc.errno,
            heading="Cannot stage the export",
        ) from exc


def _zip_directory(source: Path, archive: Path) -> None:
    """Zip *source* to *archive*, keeping the directory itself as the one root.

    Stored rather than deflated. The payload is a wheelhouse -- a couple of
    hundred megabytes of wheels, which are themselves deflate-compressed zips --
    so re-compressing it costs about eight seconds of the request thread to
    shave one percent off the download. ``shutil.make_archive`` has no way to
    say that, hence the explicit loop.
    """
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as bundle:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                bundle.write(path, source.name / path.relative_to(source))


@contextmanager
def _map_errors(prefix: str = "") -> "Iterator[None]":
    """Turn any map problem into something the editor can show.

    Every map operation can fail four ways -- an unusable URI, an unreachable
    repository, a repository with no map in it, no OpenDRIVE to be had -- and
    all four mean the same thing to the person who pressed the button.  Deciding
    that once is what stops a fifth failure mode from escaping as a 500 because
    one method's ``except`` clause was not updated with the others.
    """
    try:
        yield
    except (
        MapSourceError,
        MapCacheError,
        MapResolutionError,
        OpenDriveUnavailable,
    ) as exc:
        raise EditorError(f"{prefix}: {exc}" if prefix else str(exc)) from exc


#: Suffix of a staged wheelhouse archive; the stem is the scenario's id.
_ARCHIVE_SUFFIX = "-wheelhouse.zip"


@dataclass(frozen=True)
class StagedArchive:
    """A staged wheelhouse, opened for a download.

    Opened under the lock that staging and deleting the archive hold, so the
    handle is to the file that was staged at that moment.  It stays readable
    after the archive is unlinked -- a re-export under a new scenario id, or the
    draft deleted -- so a download already under way finishes.  The caller
    closes :attr:`file`.

    Attributes:
        file: The archive, open for binary reading.
        name: The archive's file name, which the download is called.
        size: The archive's size in bytes, from the open handle.
    """

    file: BinaryIO
    name: str
    size: int


#: The :class:`MapRef` fields that say *which* map a scenario is on.  A map
#: operation computes its result from them, so one that changed while the
#: operation ran makes that result stale -- see
#: :meth:`EditorService.run_map_operation`.
_MAP_IDENTITY_FIELDS = frozenset(
    {"group", "name", "source", "directory", "xodr_path", "lanelet2_path"}
)


class EditorService:
    """Draft storage plus every document mutation the editor performs.

    Requests are served concurrently -- sync routes and map operations run in a
    threadpool -- so every read-modify-write of a draft happens inside
    :meth:`editing`, which serialises them per draft.  The lock is held only
    for the edit itself: anything slow (a map download, an export) works on a
    snapshot outside it.  It is a lock in this process, which is all the
    editor's one-process server needs.
    """

    def __init__(self, store: DraftStore, export_dir: Path | None = None) -> None:
        """
        Args:
            store: Where drafts are read and written.
            export_dir: Where a finished export's wheelhouse ``.zip`` is staged
                for download, and kept until the draft is deleted or exported
                again, so its link can be followed more than once.  The editor
                hands packages to
                whoever is using it rather than leaving them on the machine it
                happens to run on -- over a LAN those are not the same machine
                -- so this is a holding area, not a destination anyone browses.
                Defaults to :func:`default_export_dir`, which reads
                :data:`EXPORT_DIR_ENV`.
        """
        self.store = store
        self.export_dir = (
            Path(export_dir) if export_dir is not None else default_export_dir()
        )
        # Weak, so a lock lives only while someone holds or waits on it: the
        # keys come from URLs, and a table of every id ever asked for would
        # grow for as long as the server runs.
        self._locks: weakref.WeakValueDictionary[str, threading.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._locks_guard = threading.Lock()
        # Who wrote each of a draft's latest revisions: see check_revision().
        # In memory only, so after a restart a form one save behind is refused
        # rather than trusted.  Most recently saved last, and bounded by
        # _WRITER_DRAFTS, so it does not grow with every draft ever touched.
        self._writers = WriterHistory(_WRITER_HISTORY)

    def _lock(self, key: str) -> threading.Lock:
        """Return the lock for *key*, creating it on first use.

        The caller must keep the returned lock referenced for as long as it
        holds it, which ``with self._lock(key):`` does.
        """
        with self._locks_guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock

    @contextmanager
    def editing(self, draft_id: str) -> "Iterator[None]":
        """Hold *draft_id* for one read-modify-write.

        Read the draft, change it and save it inside the block; another edit of
        the same draft waits until this one is saved, so neither writes back a
        copy that misses the other.  Keep the block short -- it is waited on by
        every other edit of the draft.
        """
        with self._lock(draft_id):
            yield

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _archive_dir(self, draft_id: str) -> Path:
        """Return the directory holding *draft_id*'s staged archive.

        Keyed by the draft, not the document: every draft made from one starter
        shares a document id (``my_cut_in``, ``new_scenario``), and an archive
        keyed by that was served by every one of them.
        """
        return self.export_dir / draft_id

    def _archive_lock(self, draft_id: str) -> threading.Lock:
        """Return the lock that staging and removing *draft_id*'s archive hold."""
        return self._lock(f"{draft_id}/archive")

    def archive_path(self, draft: Draft) -> Path:
        """Return where an export of *draft* stages its wheelhouse now.

        A directory per draft, and a file named after the scenario id (the
        package inside it is the id's package, ``<id>_scenario``).
        """
        return self._archive_dir(draft.id) / f"{draft.document.id}{_ARCHIVE_SUFFIX}"

    def staged_archive(self, draft: Draft) -> Optional[Path]:
        """Return the wheelhouse the last export of *draft* staged, if any.

        Found by the draft alone, so renaming the scenario afterwards does not
        orphan it, and it keeps the name of the package it actually holds.
        """
        directory = self._archive_dir(draft.id)
        if not directory.is_dir():
            return None
        staged: list[tuple[int, Path]] = []
        for path in directory.glob(f"*{_ARCHIVE_SUFFIX}"):
            try:
                status = path.stat()
            except OSError:
                # Removed by an export staging under a new scenario id
                # between the listing and the stat.
                continue
            if stat.S_ISREG(status.st_mode):
                staged.append((status.st_mtime_ns, path))
        return max(staged)[1] if staged else None

    def open_staged_archive(self, draft: Draft) -> Optional[StagedArchive]:
        """Open the wheelhouse the last export of *draft* staged, if any.

        Looked up and opened under the archive lock, so neither a re-export
        under a new scenario id nor :meth:`delete_draft` can remove it in
        between: what a path from :meth:`staged_archive` alone could not
        promise by the time a response came to open it (#1719).

        Returns:
            The opened archive, or ``None`` if nothing is staged.  The caller
            closes its file.
        """
        with self._archive_lock(draft.id):
            archive = self.staged_archive(draft)
            if archive is None:
                return None
            try:
                handle = archive.open("rb")
            except FileNotFoundError:
                return None
        try:
            size = os.fstat(handle.fileno()).st_size
        except BaseException:
            handle.close()
            raise
        return StagedArchive(file=handle, name=archive.name, size=size)

    def _stage_archive(self, source: Path, draft: Draft) -> Optional[Path]:
        """Zip *source* and move it into place as *draft*'s archive.

        Zipped under a name of its own and renamed in, so a download never sees
        a half-written archive, and two exports running at once each write
        their own file: whichever renames last is staged, whole.  An archive
        staged under an earlier scenario id is removed in the same step.

        A draft deleted while its export ran gets nothing staged: the rename
        is made under the lock :meth:`delete_draft` removes the archive under,
        and only if the draft is still stored, so a late export cannot leave
        behind an archive no route can reach any more.

        Returns:
            The staged archive, or ``None`` when the draft was deleted
            meanwhile and nothing was staged.

        Raises:
            EditorStorageError: If the export directory refused the write.
                Nothing is staged in that case.
        """
        archive = self.archive_path(draft)
        partial = archive.parent / f".{uuid.uuid4().hex}.zip.partial"
        with _export_errors(self.export_dir):
            try:
                archive.parent.mkdir(parents=True, exist_ok=True)
                _zip_directory(source, partial)
                with self._archive_lock(draft.id):
                    if not self.store.path_for(draft.id).is_file():
                        shutil.rmtree(archive.parent, ignore_errors=True)
                        return None
                    os.replace(partial, archive)
                    for stale in archive.parent.glob(f"*{_ARCHIVE_SUFFIX}"):
                        if stale != archive:
                            stale.unlink(missing_ok=True)
            finally:
                partial.unlink(missing_ok=True)
        return archive

    def export_archive(self, draft: Draft, **options: Any) -> Any:
        """Export *draft* and zip its wheelhouse for download.

        What comes back is the **wheelhouse**, not the uv project it was built
        from.  The project needs `uv`, `git` and a network to install; the
        wheelhouse needs pip and none of them, which is all the environment a
        scenario actually runs in is guaranteed to have.  The project is a build
        input, so it stays in the temporary directory and is removed with it.

        Only the archive outlives the request, so an export never leaves a
        half-written tree behind and re-exporting needs no ``force`` flag to
        overwrite one.

        Args:
            draft: The draft to export.
            **options: Forwarded to
                :func:`~autoware_carla_scenario.authoring.package_export.export_package`.

        Returns:
            The :class:`ExportResult`.  The archive itself is what
            :meth:`staged_archive` returns, which the download route serves.

        Raises:
            PackageExportError: If the export itself failed, or produced no
                wheelhouse.  Nothing is staged in that case.
            EditorStorageError: If the export directory refused the archive.
            EditorError: If the draft was deleted while it was exported, so
                nothing was staged and there is nothing to download.
        """
        from ..authoring.package_export import (  # noqa: PLC0415
            PackageExportError,
            export_package,
        )

        build_dir = Path(tempfile.mkdtemp(prefix="scenario-export-"))
        try:
            result = export_package(draft.document, build_dir, **options)
            if result.wheelhouse is None:
                # Only reachable by asking for an unlocked export, which this
                # form cannot; the log is carried anyway, since it is the only
                # thing that would explain it.
                raise PackageExportError(
                    "The export produced no wheelhouse, so there is nothing "
                    "that can be installed without uv and a network.",
                    log=result.log,
                )
            if self._stage_archive(result.wheelhouse.root, draft) is None:
                raise EditorError(
                    f"Draft {draft.id!r} was deleted while it was being "
                    "exported, so nothing was staged and there is nothing to "
                    "download."
                )
            return result
        finally:
            shutil.rmtree(build_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Draft lifecycle
    # ------------------------------------------------------------------

    def list_drafts(self) -> list[Draft]:
        """Return every stored draft, newest first."""
        return self.store.list()

    def create_draft(self, kind: str = "cut_in", title: str = "") -> Draft:
        """Create a draft from a starter document.

        Args:
            kind: ``"cut_in"`` for the worked example, anything else for the
                minimal document.
            title: Optional title override.

        Raises:
            EditorStorageError: If the drafts directory refused the write.
        """
        document = (
            new_document() if kind == "cut_in" else blank_document(title=title or "")
        )
        if title:
            document.title = title
        with _storage_errors(self.store):
            return self.store.create(document, title=document.title)

    def require_draft(self, draft_id: str) -> Draft:
        """Return the draft, or raise.

        Raises:
            EditorError: If no draft with that id is stored.
        """
        try:
            draft = self.store.get(draft_id)
        except ValueError as exc:
            raise EditorError(str(exc)) from exc
        if draft is None:
            raise EditorError(f"No draft named {draft_id!r}.")
        return draft

    @staticmethod
    def content(draft: Draft) -> tuple[str, str]:
        """What a save of *draft* stores, less its stamp and revision.

        The document as canonical JSON text rather than a dict: a document
        keeps a NaN in its params (#2733), and a NaN is not equal to itself,
        so two dicts of one unchanged document would compare different.
        """
        document = json.dumps(draft.document.to_yaml_dict(), sort_keys=True)
        return draft.document.title or draft.title, document

    def save(
        self,
        draft: Draft,
        client: str = "",
        *,
        unless_same_as: Optional[tuple[str, str]] = None,
    ) -> Draft:
        """Normalise the layout and persist *draft*.

        Args:
            draft: The draft to write.
            client: The page that asked for the write (the ``X-Editor-Client``
                header ``editor.js`` sends), or ``""`` when unknown; remembered
                as the writer of the new revision for :meth:`check_revision`.
            unless_same_as: The :meth:`content` of *draft* as it was read.
                When the write would store exactly that, nothing is written
                and the revision stays: a save that changes nothing must not
                make the forms showing the draft stale (#2348).

        Raises:
            EditorStorageError: If the drafts directory refused the write.  The
                stored draft is untouched.
        """
        draft.document.sync_layout()
        if unless_same_as is not None and self.content(draft) == unless_same_as:
            return draft
        with _storage_errors(self.store):
            saved = self.store.save(draft)
        with self._locks_guard:
            self._writers.record(draft.id, saved.revision, client, _WRITER_DRAFTS)
        return saved

    def check_revision(
        self, draft: Draft, revision: Any, client: str = "", *, strict: bool = False
    ) -> None:
        """Refuse a form rendered from a revision of *draft* that is stale.

        *revision* is the ``draft_revision`` the form was rendered with.  It
        is current when it is the draft's revision.  It is also current when
        every save since it was made by *client*, the page posting the form:
        that page has a post in flight while it is still rendering the answer
        to the one before -- an edit lands before the swap that would number
        the form afresh -- and its own forms hold its own latest values.  Any
        save in between by another page, or by one that is not known, makes
        it stale.

        With *strict*, only the draft's revision is current, whoever made the
        saves since.  That is for a button that names a row by its index or
        posts a whole order -- delete a phase, move it, reorder the actors:
        any save since it was rendered may have moved the rows, its own
        page's included, so a second quick click acts on what the first one
        left, not on what it shows (#2348).

        Call it inside :meth:`editing`, on the draft read there.

        Raises:
            StaleDraftError: If the form is out of date.
        """
        base = form_revision(str(revision))
        writers: list[tuple[int, str]] = []
        if not strict and 0 <= base < draft.revision and client:
            with self._locks_guard:
                writers = self._writers.writers(draft.id)
        if is_current(base, draft.revision, writers, client, strict):
            return
        if strict:
            raise StaleDraftError(
                "This draft was changed since this button was shown -- in another "
                "tab, or by an edit of this page's own still on its way -- so it "
                "was not applied: the rows it points at may have moved. Reload "
                "the page to see the draft as it is now, then try again.",
                draft.id,
            )
        raise StaleDraftError(
            "This draft was changed elsewhere -- in another tab or window -- "
            "since this page was shown, so this edit was not applied: it would "
            "have put back what was changed there. Reload the page to see the "
            "draft as it is now, then make the edit again.",
            draft.id,
        )

    def delete_draft(self, draft_id: str) -> bool:
        """Delete a draft and its staged wheelhouse.  Returns whether anything
        was removed.

        The archive is a few hundred MB, and once the draft is gone no route
        can reach it, so it goes with the draft.  Both are removed under the
        lock staging holds, so an export finishing meanwhile either staged
        before this (and is removed) or sees the draft gone (and stages
        nothing).

        Raises:
            EditorError: If *draft_id* is not a valid draft id, or names a
                file that is not a draft.
            EditorStorageError: If the drafts directory refused the removal.
        """
        with self.editing(draft_id):
            try:
                with self._archive_lock(draft_id):
                    with _storage_errors(self.store, "removed from"):
                        deleted = self.store.delete(draft_id)
                    if deleted:
                        shutil.rmtree(self._archive_dir(draft_id), ignore_errors=True)
                        with self._locks_guard:
                            self._writers.forget(draft_id)
                    return deleted
            except ValueError as exc:
                raise EditorError(str(exc)) from exc

    def run_map_operation(
        self,
        draft_id: str,
        operation: Callable[[ScenarioDocument], Any],
        client: str = "",
    ) -> tuple[Draft, Any]:
        """Run a slow map *operation* without losing edits made while it runs.

        A map operation can clone a repository or load a CARLA town: tens of
        seconds, during which the draft stays editable.  So *operation* runs
        on a snapshot, outside :meth:`editing`, and what it changed in
        ``document.map`` -- the only part of the document a map operation
        may change -- is then applied to the draft as it is *now*, re-read
        under the lock.  Saving the snapshot instead would revert every edit
        made meanwhile.

        If the map itself was changed meanwhile -- a field saying which map
        this is, or one the operation also set -- the result describes a map
        that is no longer the one chosen, so nothing is applied and the
        operation is refused, for the user to run again.

        *client* is the page that asked, as for :meth:`save`.

        An operation that changed nothing saves nothing, so the revision stays
        and the forms showing the draft stay current.

        Returns:
            The saved draft and whatever *operation* returned.

        Raises:
            EditorError: If the operation failed, or the map changed while it
                ran.  The stored draft is untouched either way.
        """
        snapshot = self.require_draft(draft_id)
        before = snapshot.document.map.model_copy(deep=True)
        result = operation(snapshot.document)
        after = snapshot.document.map
        fields = type(after).model_fields
        changed = {f for f in fields if getattr(after, f) != getattr(before, f)}
        with self.editing(draft_id):
            draft = self.require_draft(draft_id)
            stored = self.content(draft)
            current = draft.document.map
            contested = sorted(
                f
                for f in _MAP_IDENTITY_FIELDS | changed
                if getattr(current, f) != getattr(before, f)
            )
            if contested:
                raise EditorError(
                    "The map settings changed while this ran "
                    f"({', '.join(contested)}), so its result was not applied. "
                    "Run it again."
                )
            for f in changed:
                setattr(current, f, getattr(after, f))
            # An operation that changed nothing -- fetching the OpenDRIVE, or
            # fetching a map already resolved -- keeps the revision, so it
            # does not make another tab's forms stale (#2559).
            return self.save(draft, client, unless_same_as=stored), result

    def validate(self, draft: Draft) -> ValidationReport:
        """Return the validation report for a draft's document."""
        return validate_document(draft.document)

    # ------------------------------------------------------------------
    # Scenario metadata
    # ------------------------------------------------------------------

    def update_scenario(
        self, document: ScenarioDocument, form: Mapping[str, Any]
    ) -> None:
        """Apply the scenario-level inspector form.

        Raises:
            EditorError: If a submitted value is not usable.
        """
        # The fields show a text as stored, and post it back stripped -- and a
        # browser posts a textarea's line breaks as CRLF -- so a text whose
        # stripped form is what was posted is kept as stored: posting the form
        # unchanged must not rewrite it (#3126).
        if "title" in form:
            title = str(form["title"]).strip()
            if title and title != document.title.strip():
                document.title = title
        if "description" in form:
            description = str(form["description"]).replace("\r\n", "\n").strip()
            if description != document.description.replace("\r\n", "\n").strip():
                document.description = description
        if "scenario_id" in form:
            new_id = str(form["scenario_id"]).strip()
            if new_id and new_id != document.id:
                try:
                    document.id = new_id
                except Exception as exc:  # pydantic validation
                    raise EditorError(f"Scenario id: {exc}") from exc
        if "timeout_seconds" in form:
            document.timeout_seconds = _as_number_or_expression(
                form["timeout_seconds"], "Timeout", document.timeout_seconds
            )
        if "parameters_form" in form:
            document.parameters = _parse_parameters(form)
        if "sweep_form" in form:
            sweep = _parse_sweep(document, form)
            # The tables show every number as a float, so the sweep a form
            # posts back unchanged holds 20.0 where the file says 20: equal,
            # and kept, so the save stores nothing new (#3126, as #2759).
            if sweep != document.sweep:
                document.sweep = sweep
        if "route_yaml" in form:
            document.route = parse_route_yaml(str(form["route_yaml"]))
        if "gate_form" in form:
            document.gate = parse_gate_form(form, document.gate)
        before = document.map.model_copy()
        # ``group`` and ``name`` are required strings: a blank one is refused,
        # not filled in.  A fallback would be some other map's name or group
        # beside this map's paths -- a mixed map that resolves to neither --
        # and the refusal leaves the draft exactly as it was.
        for attribute, label in (("group", "Map group"), ("name", "CARLA map name")):
            key = f"map_{attribute}"
            if key in form:
                value = str(form[key]).strip()
                if not value:
                    raise EditorError(f"{label} cannot be blank.")
                setattr(document.map, attribute, value)
        for attribute in (
            "source",
            "directory",
            "xodr_path",
            "lanelet2_path",
        ):
            key = f"map_{attribute}"
            if key in form:
                typed = str(form[key]).strip() or None
                if (
                    typed is not None
                    and attribute != "source"
                    and typed != getattr(before, attribute)
                ):
                    # The whole submission is refused, so the draft keeps
                    # the path it had (#2759).  Only a path newly typed: the
                    # browser posts every map field, so a bad one a draft
                    # written by hand holds must not block editing the rest.
                    _check_map_path(typed, _MAP_PATH_LABELS[attribute])
                setattr(document.map, attribute, typed)
        if document.map.directory and document.map.directory != before.directory:
            self._adopt_directory(document, before)
        if document.map.source:
            # Normalise whatever was pasted -- a browser URL, most likely --
            # into the canonical form, so the field shows what will be stored
            # and two spellings of one map are one string.
            document.map.source = self._canonical_source(document.map.source)
        if "map_no_3d_model_lanelet_ids" in form:
            parsed = _as_int_list(
                form["map_no_3d_model_lanelet_ids"], "Excluded lanelet IDs"
            )
            document.map.no_3d_model_lanelet_ids = (
                parsed if isinstance(parsed, list) else []
            )
        if (
            not self._same_map(document.map, before)
            and document.map.no_3d_model_lanelet_ids == before.no_3d_model_lanelet_ids
        ):
            # Lanelet ids of the map just left mean nothing on the new one, so
            # the list the form sent back unchanged goes with it, as the file
            # paths do in _adopt_directory; one typed in alongside stays.
            document.map.no_3d_model_lanelet_ids = []

    # ------------------------------------------------------------------
    # Traffic signals
    # ------------------------------------------------------------------
    #
    # Groups and controllers are addressed by their index in the document's
    # list, not by name.  A name is the obvious key and the wrong one: it is
    # editable in the same form, and a document mid-edit may legitimately hold
    # two groups called the same thing for as long as it takes to rename the
    # second.  Every mutation re-renders the panel, so an index is never stale
    # by the time the next one is posted.

    @staticmethod
    def _signal_group(document: ScenarioDocument, index: int) -> Any:
        groups = document.map.signal_groups
        if not 0 <= index < len(groups):
            raise EditorError("That signal group is no longer there.")
        return groups[index]

    @staticmethod
    def _signal_controller(document: ScenarioDocument, index: int) -> Any:
        controllers = document.map.traffic_signal_controllers
        if not 0 <= index < len(controllers):
            raise EditorError("That signal controller is no longer there.")
        return controllers[index]

    @staticmethod
    def _signal_phase(document: ScenarioDocument, index: int, phase_index: int) -> Any:
        controller = EditorService._signal_controller(document, index)
        if not 0 <= phase_index < len(controller.phases):
            raise EditorError("That phase is no longer there.")
        return controller.phases[phase_index]

    def add_signal_group(self, document: ScenarioDocument) -> None:
        """Declare one more movement on this map."""
        from ..authoring.models import SignalGroupRef  # noqa: PLC0415

        document.map.signal_groups.append(
            SignalGroupRef(name=_unused_name("group", _signal_group_names(document)))
        )

    def update_signal_group(
        self, document: ScenarioDocument, index: int, form: Mapping[str, Any]
    ) -> None:
        """Apply one signal group's form.

        A rename carries: every phase state naming the old name is rewritten,
        as is every ``conflicts_with`` entry pointing at it -- the renamed
        group's own included, so a self-reference stays one for the validator
        to report, also when the form, which has no box for the group itself,
        posts its conflicts.  Leaving them to the validator would turn a rename into a
        screenful of errors about edits nobody made.  While another group is
        still called the old name, the references still resolve to it, so they
        are left alone: the editor never makes two groups share a name, but a
        document written by hand may, and renaming one of them must not carry
        off what the other was driving.
        """
        group = self._signal_group(document, index)
        # The form has no box for the group itself, so a self-reference is
        # kept on purpose, under the group's new name, for the validator to
        # report rather than dropped unseen (#2279).  While another group
        # shares the name, the entry may mean that one, and is no self-reference.
        self_conflict = group.name in group.conflicts_with and not any(
            other is not group and other.name == group.name
            for other in document.map.signal_groups
        )
        if "name" in form:
            new_name = str(form["name"]).strip()
            if new_name and new_name != group.name:
                _refuse_taken_name(
                    "signal group", new_name, document.map.signal_groups, group
                )
                old_name = group.name
                if not any(
                    other is not group and other.name == old_name
                    for other in document.map.signal_groups
                ):
                    _refuse_doubled_phase_state(document, old_name, new_name)
                    self._rename_signal_group(document, old_name, new_name)
                group.name = new_name
        if "lanelet2_regulatory_element_ids" in form:
            parsed = _as_int_list(
                form["lanelet2_regulatory_element_ids"], "Regulatory element IDs"
            )
            group.lanelet2_regulatory_element_ids = (
                parsed if isinstance(parsed, list) else []
            )
        if "conflicts_with" in form:
            names = set(_signal_group_names(document)) - {group.name}
            chosen = form["conflicts_with"]
            values = chosen if isinstance(chosen, list) else [chosen]
            group.conflicts_with = [
                str(value) for value in values if str(value) in names
            ]
            if self_conflict and group.name not in group.conflicts_with:
                group.conflicts_with.append(group.name)
            self._drop_unticked_conflicts(document, group)

    @staticmethod
    def _drop_unticked_conflicts(document: ScenarioDocument, group: Any) -> None:
        """Take *group* out of the conflicts of every group its form left unticked.

        The form ticks a box when either side lists the other, so a box left
        unticked means "these two do not cross" -- which only holds once the
        other side stops listing this group too.  Otherwise the untick would
        be ignored: the box comes back ticked and the validator still reads
        the two as crossing.  While another group shares this group's name (a
        hand-written duplicate), an entry naming it may mean that other group,
        so the references are left alone, as a rename or a delete leaves them.
        """
        if any(
            other is not group and other.name == group.name
            for other in document.map.signal_groups
        ):
            return
        ticked = set(group.conflicts_with)
        for other in document.map.signal_groups:
            if other is group or other.name in ticked:
                continue
            if group.name in other.conflicts_with:
                other.conflicts_with = [
                    name for name in other.conflicts_with if name != group.name
                ]

    @staticmethod
    def _rename_signal_group(document: ScenarioDocument, old: str, new: str) -> None:
        """Point every reference to *old* at *new*."""
        for other in document.map.signal_groups:
            other.conflicts_with = [
                new if name == old else name for name in other.conflicts_with
            ]
        for controller in document.map.traffic_signal_controllers:
            for phase in controller.phases:
                for state in phase.states:
                    if state.group == old:
                        state.group = new

    def delete_signal_group(self, document: ScenarioDocument, index: int) -> None:
        """Remove a group, and every phase state and conflict naming it.

        The states go with it because a state whose group is gone sets nothing:
        leaving them behind would be a phase that reads as driving a movement
        this map no longer has.  While another group is still called the same
        thing, the name still resolves, so its states and conflicts are kept:
        as with a controller, a hand-written duplicate is the validator's to
        report, not this delete's to guess which of the two they meant.
        """
        group = self._signal_group(document, index)
        name = group.name
        document.map.signal_groups.pop(index)
        if any(other.name == name for other in document.map.signal_groups):
            return
        for other in document.map.signal_groups:
            other.conflicts_with = [n for n in other.conflicts_with if n != name]
        for controller in document.map.traffic_signal_controllers:
            for phase in controller.phases:
                phase.states = [s for s in phase.states if s.group != name]

    def add_signal_controller(self, document: ScenarioDocument) -> None:
        """Declare one more junction cycle, with a phase to start from.

        A controller with no phases is a validation error the moment it exists,
        so it is born with one rather than with a complaint attached.
        """
        from ..authoring.models import (  # noqa: PLC0415
            SignalControllerRef,
            SignalPhaseRef,
        )

        names = [c.name for c in document.map.traffic_signal_controllers]
        controller = SignalControllerRef(
            name=_unused_name("junction", names),
            phases=[SignalPhaseRef(name="phase_1")],
        )
        _fill_phase_states(document, controller.phases[0])
        document.map.traffic_signal_controllers.append(controller)

    def update_signal_controller(
        self, document: ScenarioDocument, index: int, form: Mapping[str, Any]
    ) -> None:
        """Apply one controller's own form -- its name and its offset.

        A rename carries: every ``reference`` offsetting from the old name is
        rewritten, as is every card naming it -- the renamed controller's own
        reference included, so a self-reference stays one for the validator to
        report.  While another controller is still called the
        old name, the references still resolve to it, so they are left alone:
        the editor never makes two controllers share a name, but a document
        written by hand may, and renaming one of them must not carry off the
        cards and offsets that meant the other.
        """
        controller = self._signal_controller(document, index)
        if "name" in form:
            new_name = str(form["name"]).strip()
            if new_name and new_name != controller.name:
                _refuse_taken_name(
                    "signal controller",
                    new_name,
                    document.map.traffic_signal_controllers,
                    controller,
                )
                old = controller.name
                if not any(
                    other is not controller and other.name == old
                    for other in document.map.traffic_signal_controllers
                ):
                    for other in document.map.traffic_signal_controllers:
                        if other.reference == old:
                            other.reference = new_name
                    for path, node in signal_controller_nodes(document):
                        if str(node.params.get("controller") or "") == old:
                            node.params["controller"] = new_name
                controller.name = new_name
        if "reference" in form:
            reference = str(form["reference"]).strip()
            controller.reference = reference or None
        if "delay_seconds" in form:
            controller.delay_seconds = _as_float(
                form["delay_seconds"], "Start delay", controller.delay_seconds
            )
        if not controller.reference:
            # A delay measures from a reference; without one it is a number
            # that does nothing, and keeping it would be a validation error
            # about a field the author had just cleared.
            controller.delay_seconds = 0.0

    def delete_signal_controller(self, document: ScenarioDocument, index: int) -> None:
        """Remove a controller, and every offset and card that named it.

        The cards are cleared as a deleted phase's are, not left naming a
        controller that is gone: that would be a validation error the user did
        not cause, and worse, the next "add controller" takes the first unused
        name -- this one -- and the card would silently drive that new,
        unrelated cycle.  While another controller is still called the same
        thing, the name still resolves, so its cards and offsets are kept.  The
        editor never makes two (adding takes an unused name, renaming refuses a
        taken one), but a document written by hand may hold them, and the
        validator reports the duplicate rather than this delete guessing which
        of the two the cards meant.
        """
        controller = self._signal_controller(document, index)
        name = controller.name
        document.map.traffic_signal_controllers.pop(index)
        if any(c.name == name for c in document.map.traffic_signal_controllers):
            return
        for other in document.map.traffic_signal_controllers:
            if other.reference == name:
                other.reference = None
                other.delay_seconds = 0.0
        for path, node in signal_controller_nodes(document):
            if str(node.params.get("controller") or "") == name:
                node.params["controller"] = ""
                node.params["signal_phase"] = ""

    def add_signal_phase(self, document: ScenarioDocument, index: int) -> None:
        """Add a step to a cycle, already naming every group it drives."""
        from ..authoring.models import SignalPhaseRef  # noqa: PLC0415

        controller = self._signal_controller(document, index)
        phase = SignalPhaseRef(
            name=_unused_name("phase", [p.name for p in controller.phases])
        )
        _fill_phase_states(document, phase)
        controller.phases.append(phase)

    def update_signal_phase(
        self,
        document: ScenarioDocument,
        index: int,
        phase_index: int,
        form: Mapping[str, Any],
    ) -> None:
        """Apply one phase's form: its name, its duration, and its colours.

        The colours arrive one per declared group, under ``state_<group>``.
        States naming a bare regulatory element are left exactly as they are:
        they are the escape hatch for a junction the groups cannot describe,
        they are written by hand, and a form that does not show them must not
        be able to delete them either.  States naming a group the map does not
        declare are kept as written for the same reason: the form shows only
        the declared groups, and the state may be for a group not declared
        yet, or one the validator is reporting (#3159).

        A rename carries into every card naming this controller and the old
        phase name.  A card names a phase by the pair, so while another phase
        still answers to it -- a sibling in this cycle, or a phase of a
        same-named controller -- the cards still resolve to that one and are
        left alone: the editor never makes two phases of a cycle share a name,
        but a document written by hand may.
        """
        from ..authoring.models import SignalStateRef  # noqa: PLC0415

        controller = self._signal_controller(document, index)
        phase = self._signal_phase(document, index, phase_index)

        if "name" in form:
            new_name = str(form["name"]).strip()
            if new_name and new_name != phase.name:
                _refuse_taken_name(
                    f"phase of {controller.name!r}", new_name, controller.phases, phase
                )
                old = phase.name
                if not any(
                    other is not phase and other.name == old
                    for cycle in document.map.traffic_signal_controllers
                    if cycle.name == controller.name
                    for other in cycle.phases
                ):
                    for path, node in signal_controller_nodes(document):
                        if (
                            str(node.params.get("controller") or "") == controller.name
                            and str(node.params.get("signal_phase") or "") == old
                        ):
                            node.params["signal_phase"] = new_name
                phase.name = new_name
        if "duration_seconds" in form:
            phase.duration_seconds = _as_float(
                form["duration_seconds"], "Duration", phase.duration_seconds
            )

        declared = set(_signal_group_names(document))
        kept = [
            state
            for state in phase.states
            if not state.group or state.group not in declared
        ]
        by_group = {state.group: state for state in phase.states if state.group}
        # A declared group set twice -- written by hand, or left by an earlier
        # version of this form while two declared groups shared the name; the
        # editor refuses the rename that would do it (#3160) -- is shown by its
        # last state, as ``by_group`` reads it.  The earlier ones are kept,
        # ahead of the rebuilt states so the shown one stays last, for the
        # validator to report rather than merged away unseen.
        doubled = [
            state
            for state in phase.states
            if state.group
            and state.group in declared
            and by_group[state.group] is not state
        ]
        # One state per distinct declared name, in first-seen order: a name
        # declared twice must not be rebuilt twice, or ``doubled`` would keep
        # the extra one on the next edit and the phase would grow with every
        # edit.  A blank name has no form field to speak of, and its states
        # are already in ``kept`` as written, so rebuilding it would add one
        # more state per edit as well.
        names = list(
            dict.fromkeys(name for name in _signal_group_names(document) if name)
        )
        rebuilt: list[Any] = []
        for name in names:
            key = f"state_{name}"
            if key in form:
                colour = str(form[key]).strip().lower()
            else:
                existing = by_group.get(name)
                colour = existing.state if existing is not None else "red"
            rebuilt.append(SignalStateRef(group=name, state=colour))
        phase.states = doubled + rebuilt + kept

    def delete_signal_phase(
        self, document: ScenarioDocument, index: int, phase_index: int
    ) -> None:
        """Remove one step of a cycle, and any card that named it.

        A card names a phase by its controller's name and the phase's, so while
        another phase still answers to that pair -- a sibling in this cycle, or
        a phase of a same-named controller -- the cards still resolve to it and
        are kept, as a rename leaves them: a hand-written duplicate is the
        validator's to report, not this delete's to guess which one they meant.
        """
        controller = self._signal_controller(document, index)
        phase = self._signal_phase(document, index, phase_index)
        name = phase.name
        controller.phases.pop(phase_index)
        if any(
            other is not phase and other.name == name
            for cycle in document.map.traffic_signal_controllers
            if cycle.name == controller.name
            for other in cycle.phases
        ):
            return
        for path, node in signal_controller_nodes(document):
            if (
                str(node.params.get("controller") or "") == controller.name
                and str(node.params.get("signal_phase") or "") == name
            ):
                node.params["signal_phase"] = ""

    def move_signal_phase(
        self, document: ScenarioDocument, index: int, phase_index: int, delta: int
    ) -> None:
        """Shift a phase along its cycle.

        Order is semantics here, unlike the canvas's own move: a cycle is
        walked in the order it is written, so this is what puts the amber
        between the two greens.

        Only the sign of *delta* counts: a move is one step, as the canvas's
        buttons send and as :meth:`move_action` reads it.  A larger one would
        swap two phases that are not adjacent and reorder the cycle (#3312).
        """
        controller = self._signal_controller(document, index)
        self._signal_phase(document, index, phase_index)
        step = (delta > 0) - (delta < 0)  # one step whatever its size (#3312)
        target = phase_index + step
        if target == phase_index or not 0 <= target < len(controller.phases):
            return
        phases = controller.phases
        phases[phase_index], phases[target] = phases[target], phases[phase_index]

    # ------------------------------------------------------------------
    # Maps
    # ------------------------------------------------------------------

    @staticmethod
    def _canonical_source(uri: str) -> str:
        """Return *uri* in canonical form, or raise a message worth showing.

        Raises:
            EditorError: If it names no repository.
        """
        with _map_errors("Map source"):
            return MapSource.parse(uri).uri

    def map_repositories(self) -> tuple[MapRepository, ...]:
        """Return the map repositories the library offers before anyone types one."""
        return KNOWN_REPOSITORIES

    @staticmethod
    def _same_map(after: MapRef, before: MapRef) -> bool:
        """Whether *after* still names the map *before* did.

        What decides it is what the map resolves from: a local directory,
        which wins over a source, else a source -- two spellings of one source
        being the same map -- else the built-in group.  An explicit Lanelet2
        file overrides any of them, so it counts too.  The excluded lanelet
        ids belong to that map: they are lanelet ids, and another map numbers
        its lanelets its own way.
        """

        def source(ref: MapRef) -> object:
            if not ref.source:
                return None
            try:
                return MapSource.parse(ref.source)
            except MapSourceError:
                # Unparsable, it is compared as text: the same map only as
                # the very same string.
                return ref.source

        def origin(ref: MapRef) -> tuple[object, ...]:
            if ref.directory:
                return ("directory", ref.directory, ref.lanelet2_path)
            if ref.source:
                return ("source", source(ref), ref.lanelet2_path)
            return ("group", ref.group, ref.lanelet2_path)

        return origin(after) == origin(before)

    @staticmethod
    def _adopt_directory(document: ScenarioDocument, before: MapRef) -> None:
        """Make a newly named map directory the map *document* resolves to.

        The same rule :meth:`use_map` follows for a source: the new map
        supersedes the files the document named before, so a file path the
        form sent back unchanged is cleared rather than left to keep resolving
        to the old map.  One typed in alongside the directory is an override
        and stays.  The CARLA map name is taken from the directory, as it is
        from a downloaded map, unless it was edited in the same submission.
        """
        if document.map.lanelet2_path == before.lanelet2_path:
            document.map.lanelet2_path = None
        if document.map.xodr_path == before.xodr_path:
            document.map.xodr_path = None
        if document.map.name == before.name and document.map.directory:
            from . import map_preview  # noqa: PLC0415 -- imports this module back

            # Resolving reads the directory, which is typed: held to the map
            # roots, so the name of a directory outside them is not taken
            # from it -- the inspector says why the map is missing (#2707).
            if map_preview._inside_map_roots(Path(document.map.directory)) is None:
                return
            try:
                document.map.name = resolve_directory(document.map.directory).name
            except MapResolutionError:
                # Not a map (yet); the inspector says so where it would be drawn.
                logger.debug("Map directory not resolvable", exc_info=True)

    def use_map(self, document: ScenarioDocument, uri: str) -> None:
        """Point *document* at the map *uri* names, and download it.

        Naming a map and having it are one action here: a scenario cannot be
        edited against a map that is not on the machine, so choosing one from
        the library that left it undownloaded would only defer the same wait to
        the first thing that needed it.

        Raises:
            EditorError: If the map could not be fetched.
        """
        before = document.map.model_copy()
        document.map.source = self._canonical_source(uri)
        # A source supersedes whatever map the document named before it --
        # files or a local directory, which would otherwise win over it --
        # and leaving them would silently keep resolving to the old map.
        document.map.directory = None
        document.map.lanelet2_path = None
        document.map.xodr_path = None
        # So do the lanelets excluded from 3D models: they are the old map's
        # lanelet ids, and the export's own map group would ship them with
        # this one.  Choosing the same map again keeps them.
        if not self._same_map(document.map, before):
            document.map.no_3d_model_lanelet_ids = []
        self.fetch_map(document)

    def fetch_map(self, document: ScenarioDocument, *, refresh: bool = False) -> str:
        """Download *document*'s map, and return a line saying what happened.

        Args:
            document: The scenario being edited.
            refresh: Fetch the repository again rather than trusting the cache.

        Raises:
            EditorError: If the document names no source, or it could not be
                resolved.
        """
        source = self._require_source(document)
        with _map_errors():
            resolved = resolve_map(source, refresh=refresh)

        # The directory name is the CARLA world name -- that is the convention
        # a published Autoware map follows -- so taking it saves the one piece
        # of the map config a source cannot otherwise supply.  Not while a
        # local directory is the map in use: the name is that map's.
        if not document.map.directory:
            document.map.name = resolved.name
        where = "already on disk" if resolved.provisioned else "cached"
        commit = f" at {resolved.commit[:10]}" if resolved.commit else ""
        return f"{resolved.name} {where}{commit}."

    def pin_map(self, document: ScenarioDocument) -> str:
        """Rewrite the map source to the exact commit it resolves to.

        Raises:
            EditorError: If the document names no source, or the commit behind
                it could not be established.
        """
        source = self._require_source(document)
        with _map_errors():
            # Refreshed, so the pin names the repository's current tip rather
            # than whichever revision this machine happens to have cached.
            pinned = pin_source(source, refresh=True)
        document.map.source = pinned
        # The cache is keyed by ref, so the pinned URI addresses an entry the
        # branch's own checkout is not in.  Resolving it now means pinning
        # leaves the map ready rather than apparently un-downloaded -- and it
        # costs no network, because the cache adopts the entry already at that
        # commit.
        self.fetch_map(document)
        return f"Pinned to {MapSource.parse(pinned).ref[:10]}."

    def fetch_opendrive(
        self, document: ScenarioDocument, *, host: str, port: int
    ) -> str:
        """Read the map's OpenDRIVE from a CARLA server and cache it.

        Raises:
            EditorError: If the map is not downloaded yet, its directory is
                outside the editor's map roots, or CARLA could not be reached.
        """
        from . import map_preview  # noqa: PLC0415 -- imports this module back

        directory = document.map.directory
        # The map directory is typed, and resolving it reads its files: held
        # to the roots every map read is held to (#2414).
        if directory and map_preview._inside_map_roots(Path(directory)) is None:
            raise EditorError(
                f"The map directory {directory} is outside the editor's map "
                f"roots: add it to {map_preview.MAP_ROOTS_ENV} (the working "
                "directory unless set) to fetch its OpenDRIVE."
            )
        with _map_errors():
            # The map in use, which is the local directory when one is set:
            # resolving the source instead would file this map's OpenDRIVE in
            # the source map's cache, where that map would later pick it up.
            resolved = (
                resolve_directory(document.map.directory)
                if document.map.directory
                else resolve_map(
                    self._require_source(
                        document,
                        "OpenDRIVE is fetched for a map named by a source or a "
                        "directory. This scenario names its files directly, so "
                        "set the .xodr path.",
                    )
                )
            )
            path = ensure_xodr(
                resolved,
                map_name=document.map.name or None,
                host=host,
                port=port,
                refresh=True,
            )

        # The preview keys its parsed maps on the file paths, and the map just
        # gained one it did not have; without this the next preview would be
        # answered from a parse made when there was no OpenDRIVE.
        map_preview.clear_cache()
        return f"OpenDRIVE written to {path.name}."

    def browse_maps(self, uri: str, *, refresh: bool = False) -> list[MapEntry]:
        """Return the maps the repository *uri* names offers.

        Raises:
            EditorError: If the repository could not be read.
        """
        with _map_errors():
            return list(list_maps(uri, refresh=refresh))

    @staticmethod
    def _require_source(document: ScenarioDocument, message: str = "") -> str:
        """Return the document's map source, or say it has none.

        Raises:
            EditorError: If the document names no map source.
        """
        if not document.map.source:
            raise EditorError(message or "This scenario names no map source.")
        return document.map.source

    def create_draft_for_map(self, uri: str, title: str = "") -> Draft:
        """Create a draft whose map is the one *uri* names.

        The map is fetched before anything is stored, so a URI that names no
        map, or a repository that cannot be reached, leaves no blank draft
        behind (#1429).

        Raises:
            EditorError: If the map could not be fetched.  No draft is created.
            EditorStorageError: If the drafts directory refused the write.
        """
        document = blank_document(title=title)
        if title:
            document.title = title
        self.use_map(document, uri)
        if not title:
            document.title = f"New scenario on {document.map.name}"
        document.sync_layout()
        with _storage_errors(self.store):
            return self.store.create(document, title=document.title)

    # ------------------------------------------------------------------
    # Entities
    # ------------------------------------------------------------------

    #: Id prefix per entity kind.  A walker called ``npc3`` reads as a vehicle
    #: in every log line and every condition that names it, so the kinds are
    #: told apart by their names as well as by their field.
    _ID_PREFIXES: ClassVar[dict[str, str]] = {
        "ego": "ego",
        "vehicle": "npc",
        "motorcycle": "moto",
        "bicycle": "bike",
        "pedestrian": "walker",
    }

    def add_entity(self, document: ScenarioDocument, kind: str = "vehicle") -> Entity:
        """Append a new entity and return it."""
        if kind not in self._ID_PREFIXES:
            raise EditorError(f"Unknown entity kind {kind!r}.")
        if kind == "ego" and document.ego is not None:
            raise EditorError("The scenario already has an ego entity.")
        entity_id = _unique_entity_id(document, self._ID_PREFIXES[kind])
        entity = Entity(
            id=entity_id,
            # The blueprint follows from the kind; `Entity` fills it in.
            kind=cast(EntityKind, kind),
            title="Ego" if kind == "ego" else entity_id.upper(),
            spawn=SpawnSpec(lanelet_id=document.entities[0].spawn.lanelet_id)
            if document.entities
            else SpawnSpec(),
        )
        document.entities.append(entity)
        document.sync_layout()
        return entity

    def delete_entity(self, document: ScenarioDocument, entity_id: str) -> None:
        """Remove an entity, its actions, and every condition that referenced it.

        Leaving a dangling reference behind would turn a delete into a
        validation error the user did not cause, so the references go too.
        """
        entity = document.entity(entity_id)
        if entity is None:
            raise EditorError(f"No entity named {entity_id!r}.")
        document.entities.remove(entity)
        # Through delete_action, so the conditions that waited on the entity's
        # actions go too -- dropping the actions alone would leave references
        # to ids that no longer exist.  An environment action that merely names
        # the entity is no one's and stays; sync_layout clears its actor (#3473).
        for owned in [a for a in document.actions if action_entity(a) == entity_id]:
            self.delete_action(document, owned.id)
        # A card that cannot be without the entity (a Set Relative Speed
        # card's relative_to) goes as the entity's own do: cleared, its
        # required field would be the validation error (#2876).
        for bound in [a for a in document.actions if _requires_entity(a, entity_id)]:
            self.delete_action(document, bound.id)
        _purge_references(document, "entity", entity_id)
        _clear_action_entity_refs(document, entity_id)
        document.sync_layout()

    def update_entity(
        self, document: ScenarioDocument, entity_id: str, form: Mapping[str, Any]
    ) -> None:
        """Apply the entity inspector form, including its spawn and its goal."""
        entity = document.entity(entity_id)
        if entity is None:
            raise EditorError(f"No entity named {entity_id!r}.")

        if "title" in form:
            entity.title = str(form["title"]).strip()
        if "vehicle_type" in form:
            entity.vehicle_type = (
                str(form["vehicle_type"]).strip() or entity.vehicle_type
            )
            if entity.vehicle_type != AUTO_MODEL:
                # A size only chooses an ``auto`` vehicle, and the validator
                # refuses one beside a named blueprint; the inspector has no
                # size field to clear it from, so naming the blueprint does.
                entity.size = None
        if "color" in form:
            # Stored as written -- the validator says what a colour is --
            # and blank for the blueprint's own.
            entity.color = str(form["color"]).strip() or None
        if "initial_speed_kmh" in form:
            entity.initial_speed_kmh = _as_number_or_expression(
                form["initial_speed_kmh"], "Initial speed", entity.initial_speed_kmh
            )

        if entity.kind != "ego":
            # The ego is in every run: its card offers no switch.
            _apply_enabled(entity, form)

        if entity.kind == "ego" and "driven_by" in form:
            driven_by = str(form["driven_by"])
            if driven_by in get_args(EgoDriver):
                entity.driven_by = cast(EgoDriver, driven_by)

        self._update_goal(entity, form)

        spawn = entity.spawn
        # Fixed or searched is not asked here: it is the same question every
        # lanelet field asks, and `set_lanelet_mode` is the one place that
        # answers it -- see `/draft/<id>/lanelet-mode`.
        if "spawn_lanelet_id" in form:
            spawn.lanelet_id = as_int(
                form["spawn_lanelet_id"], "Lanelet ID", spawn.lanelet_id
            )
        if "spawn_s_mode" in form:
            s_mode = str(form["spawn_s_mode"])
            if s_mode in ("fixed", "derived"):
                spawn.s.mode = s_mode  # type: ignore[assignment]
        if "spawn_s" in form:
            spawn.s.value = _as_float(form["spawn_s"], "Offset", spawn.s.value)
        if "spawn_t" in form:
            spawn.t = _as_float(form["spawn_t"], "Lateral offset", spawn.t)
        if "spawn_hidden_shown" in form:
            # A checkbox submits nothing when cleared, so the form says it
            # showed one.
            spawn.hidden = is_checked(form, "spawn_hidden")
        if "spawn_heading_deg" in form:
            heading_deg = _as_float(
                form["spawn_heading_deg"], "Heading", spawn.heading_deg
            )
            # The field shows the heading rounded; posting that back unchanged
            # alongside some other edit must not round the stored value.
            if heading_deg != round(spawn.heading_deg, 1):
                spawn.heading = math.radians(heading_deg)

        # Only a derived offset needs a binding, and switching back to Fixed
        # leaves the old one in place: it is inert (nothing emits it) and it
        # means flipping the radio back does not lose what was configured.
        if spawn.s.mode == "derived":
            spawn.s.binding = _merge_binding(
                spawn.s.binding, form, produces="s", default="stop_line_offset"
            )

    @staticmethod
    def _update_goal(entity: Entity, form: Mapping[str, Any]) -> None:
        """Apply the goal fields of the entity form.

        The stored goal is whatever the field says, including nothing: an ego
        the TrafficManager drives may have no destination, and blanking the
        lanelet is how it goes back to having none.  An ``autoware`` ego cleared
        that way is reported by
        :func:`~autoware_carla_scenario.authoring.validator.validate_document`
        rather than refused here -- an incomplete draft stays saveable.

        Only the ego carries a goal, so no other entity's form is read for one:
        the inspector does not offer the controls, and a goal stored elsewhere
        is a validation error.

        Raises:
            EditorError: If the goal offset is not a number.
        """
        if entity.kind != "ego" or "goal_lanelet_id" not in form:
            return
        raw = str(form["goal_lanelet_id"]).strip()
        if not raw:
            entity.goal = None
            return
        if entity.goal is None:
            entity.goal = GoalSpec()
        entity.goal.lanelet_id = as_int(raw, "Goal lanelet ID", entity.goal.lanelet_id)
        if "goal_s" in form:
            entity.goal.s = _as_float(form["goal_s"], "Goal offset", entity.goal.s)

    # ------------------------------------------------------------------
    # Lanelet searches
    # ------------------------------------------------------------------

    @staticmethod
    def require_slot(document: ScenarioDocument, slot_key: str) -> LaneletSlot:
        """Return the lanelet slot *slot_key* addresses, ready to be written to.

        Always with ``create=True``: every caller here is about to change the
        document, and the read-only view a missing goal otherwise answers with
        would swallow the change silently.

        Raises:
            EditorError: If nothing in the document is at that address.
        """
        slot = document.lanelet_slot(slot_key, create=True)
        if slot is None:
            raise EditorError(f"No lanelet field named {slot_key!r}.")
        return slot

    def set_lanelet_mode(
        self, document: ScenarioDocument, slot_key: str, mode: str
    ) -> str:
        """Pin a lanelet slot or hand it to the constraint sweeper.

        The constraint tree survives a flip back to Fixed: it is inert there --
        nothing emits it -- and keeping it means changing one's mind twice does
        not cost the search that was already written.

        Returns:
            The id of the object the inspector should show, so the picker
            re-opens on the thing that was just edited.
        """
        if mode not in get_args(LaneletMode):
            raise EditorError(f"Unknown lanelet mode {mode!r}.")
        slot = self.require_slot(document, slot_key)
        choice = slot.attach()
        choice.mode = cast(LaneletMode, mode)
        if mode == "derived" and choice.binding is None:
            choice.binding = BindingRef(type="matched")
        return slot.owner_id

    def set_lanelet_binding(
        self, document: ScenarioDocument, slot_key: str, form: Mapping[str, Any]
    ) -> str:
        """Say how a derived lanelet slot follows the search's pick.

        A change of type starts from the new type's defaults; the same type
        keeps what was set and takes the form's fields over it.

        Returns:
            The id of the object the inspector should show.

        Raises:
            EditorError: If the type is unknown or does not produce a lanelet.
        """
        slot = self.require_slot(document, slot_key)
        choice = slot.attach()
        choice.binding = _merge_binding(
            choice.binding, form, produces="lanelet", default="matched"
        )
        return slot.owner_id

    def add_constraint(
        self,
        document: ScenarioDocument,
        slot_key: str,
        type_id: str,
        parent_id: str | None = None,
    ) -> ConstraintNode:
        """Add a constraint to the search that chooses one lanelet."""
        slot = self.require_slot(document, slot_key)
        spec = get_constraint_spec(type_id)
        if spec is None:
            raise EditorError(f"Unknown constraint type {type_id!r}.")

        node = ConstraintNode(type=type_id, params=default_params(spec.fields))
        if parent_id:
            _, parent = find_constraint(document, parent_id)
            if parent is None:
                raise EditorError(f"No constraint named {parent_id!r}.")
            parent_spec = get_constraint_spec(parent.type)
            if parent_spec is None or not parent_spec.accepts_children:
                raise EditorError(f"{parent.type!r} does not take child constraints.")
            if (
                parent_spec.max_children is not None
                and len(parent.constraints) >= parent_spec.max_children
            ):
                raise EditorError(
                    f"{parent_spec.title} takes at most "
                    f"{parent_spec.max_children} child constraint(s)."
                )
            parent.constraints.append(node)
        else:
            slot.attach().constraints.append(node)
        return node

    def update_constraint(
        self, document: ScenarioDocument, node_id: str, form: Mapping[str, Any]
    ) -> None:
        """Apply the constraint inspector form."""
        _, node = find_constraint(document, node_id)
        if node is None:
            raise EditorError(f"No constraint named {node_id!r}.")
        spec = get_constraint_spec(node.type)
        if spec is None:
            raise EditorError(f"Unknown constraint type {node.type!r}.")
        merge_params(spec.fields, node.params, _parse(spec.fields, form))

    def delete_constraint(self, document: ScenarioDocument, node_id: str) -> None:
        """Remove a constraint subtree from whichever search holds it."""
        for slot in document.lanelet_slots():
            roots = slot.choice.constraints
            for index, root in enumerate(roots):
                if root.id == node_id:
                    del roots[index]
                    return
                if root.remove(node_id):
                    return
        raise EditorError(f"No constraint named {node_id!r}.")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def add_action(
        self,
        document: ScenarioDocument,
        type_id: str,
        actor: str | None,
        phase: str | None = None,
    ) -> ActionNode:
        """Append an action to an actor's lane, in *phase* or the spec's default.

        The phase comes from the control that was used: the add button inside a
        lane's init cell asks for ``init``, because a card added there that
        landed on the tick loop would simply not appear where it was put.
        """
        spec = get_action_spec(type_id)
        if spec is None:
            raise EditorError(f"Unknown action type {type_id!r}.")
        if spec.actor_required and not actor:
            raise EditorError(f"{spec.title} needs an actor.")
        if actor and document.entity(actor) is None:
            raise EditorError(f"No entity named {actor!r}.")

        action = ActionNode(
            type=type_id,
            title=spec.title,
            # Refused rather than stored: an environment action is performed by
            # the world, and the track it is drawn in has to be the one the
            # runtime actually acts on.
            actor=None if spec.scope == "environment" else (actor or None),
            params=default_params(spec.fields),
            phase=as_action_phase(phase) or spec.default_phase,
        )
        document.actions.append(action)
        document.sync_layout()
        return action

    def update_action(
        self, document: ScenarioDocument, action_id: str, form: Mapping[str, Any]
    ) -> None:
        """Apply the action inspector form."""
        action = document.action(action_id)
        if action is None:
            raise EditorError(f"No action named {action_id!r}.")
        spec = get_action_spec(action.type)
        if spec is None:
            raise EditorError(f"Unknown action type {action.type!r}.")

        if "title" in form:
            action.title = str(form["title"]).strip()
        if "actor" in form and spec.scope != "environment":
            actor = str(form["actor"]).strip()
            if actor and document.entity(actor) is None:
                raise EditorError(f"No entity named {actor!r}.")
            action.actor = actor or None
        if "phase" in form:
            requested = as_action_phase(str(form["phase"]))
            if requested is not None:
                # Refused rather than dropped: the trigger is something the
                # author wrote, and deleting it to satisfy a phase change would
                # be a silent edit they did not ask for.
                if requested == "init" and action.trigger is not None:
                    raise EditorError(
                        f"{action.title or action.type} has a trigger, and the "
                        "initialization phase runs once and begins immediately, "
                        "so nothing there can wait. Remove the trigger first."
                    )
                action.phase = requested
        # Only an action whose constructor takes ``once`` can fire again; any
        # other offers no checkbox and always fires once.
        action.once = action.type not in ONCE_ACTIONS or is_checked(form, "once")
        # Only an action that commands an entity's control domains can take
        # one over; for any other, there is nothing to override.
        action.overrides = action.type in OVERRIDING_ACTIONS and is_checked(
            form, "overrides"
        )
        _apply_enabled(action, form)
        merge_params(spec.fields, action.params, _parse(spec.fields, form))

    def delete_action(self, document: ScenarioDocument, action_id: str) -> None:
        """Remove an action, its trigger, and every condition that waited on it.

        Leaving a dangling reference behind would turn a delete into a
        validation error the user did not cause -- and one that blocks
        compilation and export until they hunt down each dependent condition by
        hand.  Entity deletion already drops its references; an action
        reference is no different.
        """
        action = document.action(action_id)
        if action is None:
            raise EditorError(f"No action named {action_id!r}.")
        document.actions.remove(action)
        document.ui.nodes.pop(action_id, None)

        _purge_references(document, "action", action_id)
        document.sync_layout()

    def move_action(
        self, document: ScenarioDocument, action_id: str, delta: int
    ) -> None:
        """Shift an action one step along its lane.

        This writes ``ui.column_hint`` only -- what an action does and when it
        fires are its own type and trigger, so moving a card never changes what
        the scenario does.

        A card moves into any step, empty or occupied.  A step is a *set* of
        actions rather than a slot for one: everything is armed from the first
        tick, so actions that nothing sequences really do run alongside each
        other, and they are drawn stacked to say so.

        The one thing a move may not do is put an action level with, or ahead
        of, something its trigger waits on -- within a step nothing is ordered,
        so that would draw a dependency the runtime cannot honour.  The layout
        is repaired afterwards rather than the move refused, so a card lands as
        close to where it was aimed as its dependencies allow.

        Only the sign of *delta* counts: a move is one step, as the canvas's
        buttons send.  A larger one would be stored as a column hint the
        canvas then draws a column per step for, on every later page of the
        draft (#2559).

        An init action has no step to move along -- its phase runs once,
        before the first one -- so moving it changes nothing: a column hint
        stored for it would only be read as a floor for what waits on it
        (#3477).
        """
        action = document.action(action_id)
        if action is None:
            raise EditorError(f"No action named {action_id!r}.")
        if action.phase == "init":
            return
        column = document.ui.column_of(action.id)
        step = (delta > 0) - (delta < 0)
        target = max(0, column + step)
        if target == column:
            return
        document.ui.set_column(action.id, target)
        document.enforce_dependency_order()

    def reorder_actors(self, document: ScenarioDocument, order: list[str]) -> None:
        """Set the swimlane order.  Presentation only."""
        known = [e.id for e in document.entities]
        document.ui.actor_order = [e for e in order if e in known]
        document.sync_layout()

    # ------------------------------------------------------------------
    # Conditions
    # ------------------------------------------------------------------

    def add_condition(
        self, document: ScenarioDocument, slot: str, type_id: str
    ) -> ConditionNode:
        """Add a condition into *slot*.

        Slots are ``trigger:<action_id>`` (the action's trigger),
        ``advance:<action_id>:<vertex>`` (the waypoint condition on a vertex of
        the action's trajectory, counted from 1), ``node:<node_id>`` (a child
        of a composition), ``pass`` or ``fail``.  Attaching a second condition
        to an action whose trigger -- or a vertex whose waypoint condition --
        is a single leaf wraps both in an ``ALL``, the reading the swimlane
        already implies.
        """
        spec = get_condition_spec(type_id)
        if spec is None:
            raise EditorError(f"Unknown condition type {type_id!r}.")
        node = ConditionNode(type=type_id, params=default_params(spec.fields))

        if slot == SLOT_PASS:
            document.assertions.pass_conditions.append(node)
            return node
        if slot == SLOT_FAIL:
            document.assertions.fail_conditions.append(node)
            return node

        target, _, identifier = slot.partition(":")
        if target == "trigger":
            action = document.action(identifier)
            if action is None:
                raise EditorError(f"No action named {identifier!r}.")
            if not action.takes_trigger:
                raise EditorError(
                    f"{action.title or action.type} is in the initialization "
                    "phase, which runs once and begins immediately, so there is "
                    "nothing for a condition to wait for. Move it onto the tick "
                    "loop to give it a trigger."
                )
            action.trigger = _attach_trigger(action.trigger, node)
            return node
        if target == "advance":
            action_id, _, raw_vertex = identifier.partition(":")
            action = self._vertex_condition_action(document, action_id)
            vertex = as_int(raw_vertex, "Vertex", 0)
            if vertex < 1:
                raise EditorError("Vertices are counted from 1.")
            gate = action.vertex_condition(vertex)
            if gate is None:
                action.advance_conditions.append(
                    VertexCondition(vertex=vertex, condition=node)
                )
                action.advance_conditions.sort(key=lambda g: g.vertex)
            else:
                gate.condition = _attach_trigger(gate.condition, node)
            return node
        if target == "node":
            parent = document.condition(identifier)
            if parent is None:
                raise EditorError(f"No condition named {identifier!r}.")
            parent_spec = get_condition_spec(parent.type)
            if parent_spec is None or not parent_spec.accepts_children:
                raise EditorError(f"{parent.type!r} does not take child conditions.")
            if (
                parent_spec.max_children is not None
                and len(parent.children) >= parent_spec.max_children
            ):
                raise EditorError(
                    f"{parent_spec.title} already has its "
                    f"{parent_spec.max_children} child condition(s)."
                )
            parent.children.append(node)
            return node

        raise EditorError(f"Unknown condition slot {slot!r}.")

    def update_condition(
        self, document: ScenarioDocument, node_id: str, form: Mapping[str, Any]
    ) -> None:
        """Apply the condition inspector form."""
        node = document.condition(node_id)
        if node is None:
            raise EditorError(f"No condition named {node_id!r}.")
        spec = get_condition_spec(node.type)
        if spec is None:
            raise EditorError(f"Unknown condition type {node.type!r}.")
        merge_params(spec.fields, node.params, _parse(spec.fields, form))

    def delete_condition(self, document: ScenarioDocument, node_id: str) -> None:
        """Remove a condition subtree from wherever it sits.

        Removing the whole condition of a waypoint removes the waypoint
        condition: a vertex with nothing to wait for is an ungated vertex.
        """
        for action in document.actions:
            for index, gate in enumerate(action.advance_conditions):
                if gate.condition.id == node_id:
                    del action.advance_conditions[index]
                    return
                if gate.condition.remove(node_id):
                    return
            trigger = action.trigger
            if trigger is None:
                continue
            if trigger.id == node_id:
                action.trigger = None
                return
            if trigger.remove(node_id):
                return
        for bucket in (
            document.assertions.pass_conditions,
            document.assertions.fail_conditions,
        ):
            for index, root in enumerate(bucket):
                if root.id == node_id:
                    del bucket[index]
                    return
                if root.remove(node_id):
                    return
        raise EditorError(f"No condition named {node_id!r}.")

    # ------------------------------------------------------------------
    # Waypoint conditions
    # ------------------------------------------------------------------

    @staticmethod
    def _vertex_condition_action(
        document: ScenarioDocument, action_id: str
    ) -> ActionNode:
        """The action *action_id*, if it takes waypoint conditions."""
        action = document.action(action_id)
        if action is None:
            raise EditorError(f"No action named {action_id!r}.")
        spec = get_action_spec(action.type)
        if spec is None or not spec.vertex_conditions:
            raise EditorError(
                f"{action.title or action.type} follows no vertices, so it takes "
                "no waypoint conditions."
            )
        return action

    def move_vertex_condition(
        self, document: ScenarioDocument, action_id: str, index: int, vertex: Any
    ) -> None:
        """Put the action's *index*-th waypoint condition on another vertex.

        Refused onto a vertex that already has one: merging two condition
        trees is a decision about how they combine, which is the author's.
        """
        action = self._vertex_condition_action(document, action_id)
        if not 0 <= index < len(action.advance_conditions):
            raise EditorError(f"No waypoint condition {index} on {action_id!r}.")
        number = as_int(vertex, "Vertex", 0)
        if number < 1:
            raise EditorError("Vertices are counted from 1.")
        gate = action.advance_conditions[index]
        other = action.vertex_condition(number)
        if other is not None and other is not gate:
            raise EditorError(
                f"Vertex {number} already has a waypoint condition; add to that "
                "one instead."
            )
        gate.vertex = number
        action.advance_conditions.sort(key=lambda g: g.vertex)

    def delete_vertex_condition(
        self, document: ScenarioDocument, action_id: str, index: int
    ) -> None:
        """Remove the action's *index*-th waypoint condition, tree and all."""
        action = self._vertex_condition_action(document, action_id)
        if not 0 <= index < len(action.advance_conditions):
            raise EditorError(f"No waypoint condition {index} on {action_id!r}.")
        del action.advance_conditions[index]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse(fields: Any, form: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Parse the subset of *form* that names fields, honouring an optional prefix.

    Raises:
        EditorError: If a value cannot be parsed into its declared type.
    """
    if prefix:
        stripped = {
            key[len(prefix) :]: value
            for key, value in form.items()
            if key.startswith(prefix)
        }
    else:
        stripped = dict(form)
    present = [f for f in fields if field_present(f, stripped)]
    try:
        return parse_params(present, stripped)
    except ValueError as exc:
        raise EditorError(str(exc)) from exc


def _signal_group_names(document: ScenarioDocument) -> "list[str]":
    """Every declared group name, in declaration order."""
    return [group.name for group in document.map.signal_groups]


def _refuse_taken_name(what: str, name: str, rows: "Sequence[Any]", row: Any) -> None:
    """Raise when a row other than *row* is already called *name*.

    A rename carries into every reference to the old name, so renaming onto a
    name in use would merge the two rows' references -- and renaming back
    would then take both.  Names compare stripped, as the validator reads them.

    Raises:
        EditorError: If another row in *rows* already has the name.
    """
    if any(other is not row and (other.name or "").strip() == name for other in rows):
        raise EditorError(f"There is already a {what} called {name!r}.")


def _refuse_doubled_phase_state(document: ScenarioDocument, old: str, new: str) -> None:
    """Raise when renaming group *old* to *new* would set a group twice in a phase.

    A rename carries into every phase state naming *old*, so a phase that
    already sets *new* -- a group the map does not declare (yet) -- would end
    up with two states for it, and the next edit of that phase could keep
    only one (#3160).  A phase that sets only *new* is fine: renaming onto it
    is how a group the phases already use gets declared.

    Raises:
        EditorError: If some phase holds a state for both names.
    """
    for controller in document.map.traffic_signal_controllers:
        for phase in controller.phases:
            groups = {state.group for state in phase.states}
            if old in groups and new in groups:
                raise EditorError(
                    f"Phase {phase.name!r} of {controller.name!r} already sets "
                    f"signal group {new!r}; renaming {old!r} to it would set it "
                    "twice."
                )


def _fill_phase_states(document: ScenarioDocument, phase: Any) -> None:
    """Give *phase* one state per declared group, all red.

    A phase states every group its controller drives, which is what makes
    applying it put the junction into a known whole.  Starting from all-red
    means a half-filled cycle is a junction stopped rather than one letting
    two crossing movements through.
    """
    from ..authoring.models import SignalStateRef  # noqa: PLC0415

    phase.states = [
        SignalStateRef(group=name, state="red")
        for name in _signal_group_names(document)
    ]


#: What the Scenario inspector calls each map path field, for its errors.
_MAP_PATH_LABELS = {
    "directory": "Map directory",
    "xodr_path": "OpenDRIVE path",
    "lanelet2_path": "Lanelet2 path",
}


def _check_map_path(value: str, label: str) -> None:
    """Refuse a typed map path no file can have, with a user-facing error.

    Stored, such a path made every later render of the draft a 500 -- each
    one stats, expands or resolves it -- so the editor page never loaded again
    (#2759): a NUL byte (``os.stat`` raises ``ValueError``), a ``~user`` that
    names no user (``Path.expanduser`` raises ``RuntimeError``) and a path too
    long for the OS (``is_file()`` raises ``OSError`` on Python 3.10-3.13).
    The readers tolerate them too, for a draft written by hand; this says what
    is wrong where the path was typed.

    Raises:
        EditorError: If *value* is one of those.
    """
    if "\x00" in value:
        raise EditorError(f"{label}: a path cannot contain a NUL byte.")
    try:
        path = Path(value).expanduser()
    except RuntimeError as exc:
        raise EditorError(f"{label}: {value!r} cannot be expanded: {exc}.") from exc
    try:
        os.stat(path)
    except OSError as exc:
        # Only the length is judged here: a path that does not exist (yet), or
        # is outside the map roots, is the inspector's to explain.
        if exc.errno == errno.ENAMETOOLONG:
            raise EditorError(
                f"{label}: the path is too long for this system "
                f"({len(value)} characters)."
            ) from exc
    except ValueError as exc:
        raise EditorError(f"{label}: {exc}.") from exc


def _as_number_or_expression(raw: Any, label: str, fallback: Any) -> Any:
    """*raw* as a number field that may hold an expression over the
    document's parameters takes it: a ``${...}`` kept as written (the
    validator checks it), anything else a number (:func:`_as_float`).

    Left blank, the field keeps what it holds, as a number does
    (:func:`_as_float`'s *fallback*) -- an expression too, so a form that
    showed one blank (a number input refuses to hold it) does not drop it.
    """
    from ..authoring.parameters import is_expression  # noqa: PLC0415

    if is_expression(raw):
        return str(raw).strip()
    if is_expression(fallback) and not str(raw).strip():
        return fallback
    return _as_float(raw, label, fallback if isinstance(fallback, float) else 0.0)


def _apply_enabled(node: "Entity | ActionNode", form: Mapping[str, Any]) -> None:
    """Apply the *Enabled* control of an entity's or an action's form.

    The form says it showed one (``enabled_shown``), since a cleared checkbox
    submits nothing.  An expression in ``enabled_when`` (``${obstructed ==
    1}``) is stored as written -- the validator checks it -- and takes the
    checkbox's place; with none, the checkbox decides.

    Raises:
        EditorError: When ``enabled_when`` holds something other than one
            ``${...}`` expression.
    """
    from ..authoring.parameters import is_expression  # noqa: PLC0415

    if "enabled_shown" not in form:
        return
    when = str(form.get("enabled_when") or "").strip()
    if when:
        if not is_expression(when):
            raise EditorError(
                f"Enabled when: {when!r} is not an expression; write it ${{...}}, "
                "e.g. ${obstructed == 1}, or clear it and use the checkbox."
            )
        node.enabled = when
        return
    node.enabled = is_checked(form, "enabled")


def _parse_parameters(form: Mapping[str, Any]) -> list[Any]:
    """The Parameters table the inspector posts, its row button applied.

    Raises:
        EditorError: For a value the table cannot hold (a word in a number).
    """
    from ..authoring.models import DocumentParameter  # noqa: PLC0415

    try:
        rows = parse_records(PARAMETERS_FIELD, form)
        return [DocumentParameter.model_validate(row) for row in rows]
    except ValueError as exc:
        raise EditorError(f"Parameters: {exc}") from exc


def _parse_sweep(document: ScenarioDocument, form: Mapping[str, Any]) -> Any:
    """The sweep the inspector's tables post, their row buttons applied;
    ``None`` when they say nothing.

    Raises:
        EditorError: For a value a table cannot hold.
    """
    try:
        rows = {
            name: parse_records(spec, form) if field_present(spec, form) else []
            for name, spec in sweep_fields(document).items()
        }
        samples = _optional_int(form.get("sweep_samples"), "Samples")
        seed = _optional_int(form.get("sweep_seed"), "Seed")
        return sweep_from_rows(rows, samples, seed)
    except ValueError as exc:
        raise EditorError(f"Sweep: {exc}") from exc


def _optional_int(raw: Any, label: str) -> Optional[int]:
    text = "" if raw is None else str(raw).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"{label} must be a whole number, got {text!r}") from None


def _as_float(raw: Any, label: str, fallback: float) -> float:
    """Return *raw* as a float, or raise a user-facing error.

    The parsing and its messages are editor.form_values' (#2386).
    """
    try:
        return float_field(str(raw).strip(), repr(raw), label, fallback)
    except ValueError as exc:
        raise EditorError(str(exc)) from exc


def as_int(raw: Any, label: str, fallback: int) -> int:
    """Return *raw* as an int, or raise a user-facing error.

    The parsing and its message are editor.form_values' (#2386).
    """
    try:
        return int_field(str(raw).strip(), repr(raw), label, fallback)
    except ValueError as exc:
        raise EditorError(str(exc)) from exc


def as_port(raw: Any, label: str, fallback: int) -> int:
    """Return *raw* as a TCP port number (1-65535), or raise a user-facing error.

    Checked here, before anything connects: out of range, the system resolver
    wraps the port or refuses it with a message that names neither (#1781).
    """
    number = as_int(raw, label, fallback)
    try:
        return check_port(number)
    except ValueError as exc:
        raise EditorError(f"{label} {exc}.") from exc


def _as_int_list(raw: Any, label: str) -> Any:
    """Return *raw* as a list of ints, or raise a user-facing error naming
    *label* (an interpolation too: no field read through here takes one).

    The form parser (:func:`_parse`) turns the same ``ValueError`` into an
    :class:`EditorError`; a handler that reads an id list itself goes through
    here, so a typo is shown beside the form instead of escaping as a 500.
    """
    try:
        return parse_int_list(raw)
    except ValueError as exc:
        raise EditorError(f"{label}: {exc}.") from exc


def _unique_entity_id(document: ScenarioDocument, stem: str) -> str:
    """Return an entity id based on *stem* that nothing else uses (the checked
    :func:`.naming.unique_entity_id`)."""
    return unique_entity_id({e.id for e in document.entities}, stem)


def route_yaml(document: ScenarioDocument) -> str:
    """The document's route search as the YAML the inspector edits ("" for none)."""
    if document.route is None:
        return ""
    from ..authoring.persistence import dump_yaml  # noqa: PLC0415

    return dump_yaml(document.route.to_sweep_dict())


def parse_route_yaml(text: str) -> Optional["RouteSearch"]:
    """The route search the inspector's YAML states; ``None`` for an empty box.

    Raises:
        EditorError: If the text is not YAML, or not a route search.
    """
    import yaml  # noqa: PLC0415

    from ..authoring.models import RouteSearch  # noqa: PLC0415

    if not text.strip():
        return None
    try:
        # Read as a document is read, so a route written here and the same
        # route in a document mean the same thing (#1946).
        raw = load_yaml(text)
    except yaml.YAMLError as exc:
        raise EditorError(f"Route search: not YAML ({exc})") from exc
    if not isinstance(raw, dict):
        raise EditorError("Route search: expected a mapping with 'segments'.")
    try:
        return RouteSearch.model_validate(raw)
    except Exception as exc:  # pydantic validation
        raise EditorError(f"Route search: {exc}") from exc


def _gate_number(
    form: Mapping[str, Any],
    field: GateField,
    key: str = "",
    label: str = "",
    stored: Any = None,
) -> Any:
    """*field*'s value in *form* (``gate_<name>``, or *key*), in the unit
    stored; its default when blank.

    *stored* is the value the gate holds: posted back as the form shows it
    (:meth:`~.gate_fields.GateField.shown`), it is kept as it is, so an edit
    of another row does not turn a share shown in percent into the nearest
    float of that percentage over 100 (#2442).
    """
    label = f"Gate: {label or field.label}"
    text = str(form.get(key or f"gate_{field.name}", "")).strip()
    if stored is not None and text == field.shown(stored):
        return stored
    if field.unit == "":
        return as_int(text, label, int(field.default))
    value = _as_float(text, label, field.default)
    return value / 100.0 if field.percent else value


def parse_gate_form(
    form: Mapping[str, Any], current: Optional["GateSpec"] = None
) -> Optional["GateSpec"]:
    """The gate the inspector's Gate form states; ``None`` when it is off.

    *current* is the gate the document holds, whose thresholds a number
    posted back unchanged keeps exactly (:func:`_gate_number`).

    Each optional threshold is judged while its checkbox (``gate_on_<name>``)
    is ticked, at its number (``gate_<name>``; a share in percent), or at its
    default when it has none -- a threshold just ticked on.  A cover item is
    a row (``gate_item_name_<i>``, ``gate_item_min_<i>`` in percent) kept
    while its checkbox (``gate_item_on_<i>``) is ticked; ``gate_item_new``
    adds one at 100 %.  Every checkbox is read by
    :func:`~autoware_carla_scenario.authoring.registry.is_checked`, so a
    posted ``"0"`` or ``"off"`` is not ticked.

    Raises:
        EditorError: If a value is not a number, or the gate refuses it.
    """
    from ..authoring.models import GateSpec  # noqa: PLC0415

    if not is_checked(form, "gate_enabled"):
        return None
    raw: dict[str, Any] = {}
    for field in GATE_FIELDS + GATE_CONSISTENCY_FIELDS:
        if field.optional and not is_checked(form, f"gate_on_{field.name}"):
            continue
        if not field.optional and f"gate_{field.name}" not in form:
            continue  # not on the form yet: the model's default
        stored = None if current is None else getattr(current, field.name)
        raw[field.name] = _gate_number(form, field, stored=stored)
    stored_grades = (
        {}
        if current is None
        else {entry.item: entry.min for entry in current.coverage_items}
    )
    items: list[dict[str, Any]] = []
    index = 0
    while f"gate_item_name_{index}" in form:
        name = str(form[f"gate_item_name_{index}"]).strip()
        if name and is_checked(form, f"gate_item_on_{index}"):
            grade = _gate_number(
                form,
                GATE_ITEM_FIELD,
                f"gate_item_min_{index}",
                f"coverage of {name}",
                stored_grades.get(name),
            )
            items.append({"item": name, "min": grade})
        index += 1
    added = str(form.get("gate_item_new", "")).strip()
    if added:
        if " " in added:
            raise EditorError(
                f"Gate: a cover item's name has no spaces, got {added!r}."
            )
        # Refused here, as a taken signal group name is (_refuse_taken_name):
        # stored, the second row is only the validator's "named twice" error.
        if any(item["item"] == added for item in items):
            raise EditorError(f"Gate: there is already a cover item called {added!r}.")
        items.append({"item": added, "min": GATE_ITEM_FIELD.default / 100.0})
    raw["coverage_items"] = items
    try:
        return GateSpec.model_validate(raw)
    except Exception as exc:  # pydantic validation
        raise EditorError(f"Gate: {exc}") from exc


def condition_actions(node: ConditionNode) -> list[str]:
    """Return the action ids *node* waits on, for the canvas's causal links.

    A thin name over :func:`~autoware_carla_scenario.authoring.models.condition_refs`
    so the template global reads as what the canvas wants.  The link data is the
    document's own reference: card positions are ``ui.column_hint``, which the
    compiler never reads, so inferring causality from them would draw a line
    that moving a card could invent or erase.
    """
    return condition_refs(node, "action")


def _merge_binding(
    existing: Optional[BindingRef],
    form: Mapping[str, Any],
    *,
    produces: str,
    default: str,
) -> BindingRef:
    """Return the binding a form asks for, from the one already there.

    The form's ``binding_type`` picks the type -- the existing one, else
    *default*, when it says none.  The same type keeps what was set and takes
    the form's fields over it; a change of type starts from the new type's
    defaults, since the fields the form carries are the old type's.

    Raises:
        EditorError: If the type is unknown or does not work out a *produces*.
    """
    binding_type = str(form.get("binding_type") or "").strip() or (
        existing.type if existing is not None else default
    )
    spec = get_binding_spec(binding_type)
    if spec is None or spec.produces != produces:
        raise EditorError(f"{binding_type!r} does not work out a {produces}.")
    if existing is not None and existing.type == binding_type:
        params = {**existing.params, **_parse(spec.fields, form, prefix="binding_")}
    elif existing is None and binding_type == default:
        # The picker showed this type's defaults, so the form's fields are its.
        params = {
            **default_params(spec.fields),
            **_parse(spec.fields, form, prefix="binding_"),
        }
    else:
        params = default_params(spec.fields)
    return BindingRef(type=binding_type, params=params)


def _purge_references(document: ScenarioDocument, kind: str, target: str) -> None:
    """Drop every condition that names *target* through a *kind* field.

    Only the subtrees naming *target* go (:func:`_prune_condition`): an ``ANY``
    with a collision against the deleted NPC and another against a surviving
    one keeps the second, and a trigger that also waits on elapsed time stays
    gated on it (#3475).  A trigger, waypoint condition or assertion goes
    whole only when nothing of it is left.

    One purge for both delete paths: an entity and an action are referenced the
    same way, so a third kind of reference cannot be remembered in one deletion
    and forgotten in the other.
    """

    def prune(root: ConditionNode) -> Optional[ConditionNode]:
        return _prune_condition(root, lambda node: target in condition_refs(node, kind))

    for action in document.actions:
        if action.trigger is not None:
            action.trigger = prune(action.trigger)
        # A waypoint condition that names what is gone could never be
        # evaluated; the gate goes with it, as a trigger does.
        gates = []
        for gate in action.advance_conditions:
            pruned = prune(gate.condition)
            if pruned is not None:
                gate.condition = pruned
                gates.append(gate)
        action.advance_conditions = gates
    assertions = document.assertions
    assertions.pass_conditions = [
        pruned
        for pruned in map(prune, assertions.pass_conditions)
        if pruned is not None
    ]
    assertions.fail_conditions = [
        pruned
        for pruned in map(prune, assertions.fail_conditions)
        if pruned is not None
    ]


def _prune_condition(
    node: ConditionNode, doomed: Callable[[ConditionNode], bool]
) -> Optional[ConditionNode]:
    """Return *node* without the subtrees whose root is *doomed*, or ``None``.

    A node that is *doomed* goes with everything under it.  A composition
    that loses children to the prune and is left with fewer than its spec's
    ``min_children`` collapses: an ``ALL`` or ``ANY`` of one child is that
    child, so it is replaced by it (the inverse of :func:`_attach_trigger`
    wrapping a second condition in an ``ALL``); with none left, or a wrapper
    (``NOT``, ``Sticky``, ``Persistent``) that lost its only child, it goes
    too, and the collapse carries on upward.  Only a node that lost a child
    collapses: one already short of children in the draft is kept as it is,
    with whatever changed further down, and a node the prune did not touch
    is returned as it was.
    """
    if doomed(node):
        return None
    if not node.children:
        return node
    kept = [
        pruned
        for pruned in (_prune_condition(child, doomed) for child in node.children)
        if pruned is not None
    ]
    lost_children = len(kept) < len(node.children)
    node.children = kept
    if not lost_children:
        return node
    spec = get_condition_spec(node.type)
    if spec is None or len(kept) >= spec.min_children:
        return node
    if spec.kind == "composite" and len(kept) == 1:
        return kept[0]
    return None


def _requires_entity(action: ActionNode, entity_id: str) -> bool:
    """Whether a required entity field of *action* names *entity_id*: one
    in a record list's row too, which takes the whole card (no card has
    such a field yet)."""
    spec = get_action_spec(action.type)
    if spec is None:
        return False
    return any(
        field_spec.kind == "entity"
        and field_spec.required
        and holder.get(field_spec.name) == entity_id
        for field_spec, holder in field_holders(spec.fields, action.params)
    )


def _clear_action_entity_refs(document: ScenarioDocument, entity_id: str) -> None:
    """Unset every action parameter that names *entity_id* through an entity field.

    The entity fields left by then are optional references -- the entity a
    *Set Goal* card's relative vertices are measured from -- whose
    absence has a meaning of its own (the card's own actor), so the action is
    kept and the reference cleared, rather than the card being deleted with
    everything written on it.  A card whose required field names the entity
    was deleted before (:func:`_requires_entity`, #2876).
    """
    for action in document.actions:
        spec = get_action_spec(action.type)
        if spec is None:
            continue
        for field_spec, holder in field_holders(spec.fields, action.params):
            if field_spec.kind == "entity" and holder.get(field_spec.name) == entity_id:
                holder[field_spec.name] = None


def _attach_trigger(
    existing: ConditionNode | None, node: ConditionNode
) -> ConditionNode:
    """Return the action's new trigger after adding *node* to *existing*."""
    if existing is None:
        return node
    spec = get_condition_spec(existing.type)
    if spec is not None and spec.kind == "composite":
        existing.children.append(node)
        return existing
    return ConditionNode(type="all", children=[existing, node])


def find_constraint(
    document: ScenarioDocument, node_id: str
) -> tuple[str | None, ConstraintNode | None]:
    """Find a constraint by id, with the id of the object whose search holds it.

    Every lanelet in a document may be searched for, not just a spawn, so the
    owner is whatever the inspector selects to get back to the search: an
    entity, an action, or a condition.
    """
    for slot in document.lanelet_slots():
        for root in slot.choice.constraints:
            for candidate in root.walk():
                if candidate.id == node_id:
                    return slot.owner_id, candidate
    return None, None
