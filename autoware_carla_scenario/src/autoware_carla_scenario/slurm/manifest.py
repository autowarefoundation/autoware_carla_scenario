"""What a SLURM batch leaves in its output directory, and reads back.

A batch submitted with ``launcher=slurm`` writes its cases' outputs where a
local batch does (``outputs/<date>/<time>/``), under the same names, and keeps
what the launcher itself needs in ``slurm/`` beside them::

    slurm/manifest.json         every case: its config, overrides, file stem;
                                which cases decide the batch-level settings
    slurm/submissions/<k>.json  submission k: its job, which cases each task runs
                                (created exclusively: its index is reserved)
    slurm/jobs/<k>.sh           the job script submission k runs
    slurm/tasks/<k>-<t>.json    task t of submission k: host, ports, progress
    slurm/results/<i>.json      case i's outcome, written as soon as it ran
    slurm/logs/                 each task's stdout and stderr
    slurm/start.lock            when the last task started (start_stagger_seconds)

Plain JSON, written atomically (a reader never sees half a file), and free of
heavy imports: the ``scenario-slurm`` commands only read these.

The records are written as ``dict[str, Any]``, and read as ``json.loads()``
reads them into a :class:`Manifest` (its cases each a :class:`ManifestCase`),
a :class:`SubmissionRecord`, a :class:`CaseOutcome` and a :class:`TaskStatus`:
the parsed document, read as the ``dict`` it is (``get()``, ``record[key]``)
and through typed accessors that read a member as the code that read the
``dict`` did.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..nesting import NestedTooDeep, loads_json
from ..failure import Failure
from ..regular_file import read_regular_text
from ..run_outputs import RUN_FILE_SUFFIXES
from .scripts import BatchPaths, file_sha256
from .stems import config_key, sequential_stems

__all__ = [
    "MANIFEST_VERSION",
    "MANIFEST_VERSIONS",
    "RUN_FILE_SUFFIXES",
    "SBATCH_IN_FLIGHT_SECONDS",
    "VERDICT_FAILED",
    "VERDICT_INVALID",
    "VERDICT_PASSED",
    "BatchLayout",
    "CaseOutcome",
    "Manifest",
    "ManifestCase",
    "SubmissionRecord",
    "TaskStatus",
    "config_files",
    "config_key",
    "file_sha256",
    "manifest_of_text",
    "resubmit_target",
    "read_json",
    "read_submission_record",
    "readable_result",
    "recorded_outcome",
    "recorded_verdict",
    "no_job_note",
    "sbatch_in_flight",
    "sbatch_timed_out",
    "sequential_stems",
    "verdict_of_document",
    "write_json",
]

logger = logging.getLogger(__name__)

#: How the JSON files are written what UTF-8 cannot encode: a lone surrogate
#: (a file name or a variable that is not UTF-8), which sits in a JSON string,
#: as the JSON escape json.loads reads back as the same string (#3482).
_ERRORS = "backslashreplace"

#: Bumped when the manifest changes in a way an older worker cannot read.
#: Version 2 is a batch submitted with ``launcher.remote_cwd``: its jobs find
#: the batch at ``batch_dir_relative`` under their working directory, not at
#: ``batch_dir`` (the submit host's path), which an older framework would use.
#: A batch without ``remote_cwd`` is still written as version 1.
#:
#: ``batch_settings`` (which cases decide the batch's queue, Rerun converter,
#: canvas and metrics, #1225) needs no new version: a worker that predates it
#: ignores it, and one reading a manifest without it decides from the cases of
#: its own task, as workers did before.
MANIFEST_VERSION = 2

#: The versions this framework reads.
MANIFEST_VERSIONS: tuple[int, ...] = (1, 2)


def config_files(
    config: Any, cache: dict[str, str] | None = None, prefix: str = ""
) -> dict[str, str]:
    """Every string of the resolved *config* that is the absolute path of a
    file here, by its key: the file's SHA-256.

    A task on a node whose paths differ from this host's (another mount,
    another home, the package installed elsewhere) resolves such a value to
    another path; it is the same config when the file there has the same
    content (``worker._check_same_config``).  *cache* holds the digests of
    the paths already read, across cases.
    """
    cache = {} if cache is None else cache
    found: dict[str, str] = {}
    if isinstance(config, dict):
        items: Any = config.items()
    elif isinstance(config, list):
        items = enumerate(config)
    else:
        if (
            isinstance(config, str)
            and config.startswith("/")
            and len(config) < 4096
            and "\n" not in config
            and "\0" not in config
        ):
            if config not in cache:
                try:
                    path = Path(config)
                    cache[config] = file_sha256(path) if path.is_file() else ""
                except OSError:
                    cache[config] = ""
            if cache[config]:
                found[prefix or "<root>"] = cache[config]
        return found
    for key, value in items:
        found.update(config_files(value, cache, config_key(prefix, key)))
    return found


def resubmit_target(layout: "BatchLayout", manifest: "Manifest") -> str:
    """The batch's directory as ``scenario-slurm`` on the submit host takes
    it: a ``remote_cwd`` batch collected on a node names the submit host's
    path (the manifest's ``batch_dir``), not the node's."""
    if manifest.is_true("batch_dir_relative") and manifest.is_true("batch_dir"):
        return manifest.text("batch_dir")
    return str(layout.batch_dir)


def write_json(path: Path, data: Any) -> None:
    """Write *data* to *path* as JSON, atomically (rename over the old file).

    The file is the user's alone (``0600``, as ``mkstemp`` creates it): the
    manifest holds the environment the batch was submitted with.

    Strict JSON only: a float that is not finite raises :class:`ValueError`
    (nothing is written) rather than be written as ``NaN`` or ``Infinity``,
    which strict parsers (jq, ``JSON.parse``) refuse.  A caller with such
    values writes them through
    :func:`~autoware_carla_scenario.json_finite.finite_json` (#2819).

    Text is written as it reads, but for a lone surrogate (an error naming a
    file whose name is not UTF-8, a variable of the environment that is
    not), which no UTF-8 file can hold: it is written as its JSON escape
    (``"\\udce9"``), which reads back as the same string (#3482).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors=_ERRORS) as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_json(path: Path) -> Any:
    """Read the JSON file *path*: only a regular file (a symbolic link to one
    followed), so that one that is a FIFO is an ``OSError``, not an open()
    that waits for a writer (:func:`~autoware_carla_scenario.regular_file.read_regular_text`,
    #3603)."""
    return loads_json(read_regular_text(path))


def read_submission_record(path: Path) -> SubmissionRecord | None:
    """The submission record *path*, or ``None`` when there is none to read.

    A record that cannot be read as one -- empty, not JSON, JSON nested too
    deep to read, or JSON that is not an object (outside corruption, or an
    ``O_CREAT | O_EXCL`` submitter that died mid-write,
    :func:`_create_exclusive`) -- is ``None`` with a
    warning naming the file (#1356).  A missing one (removed since it was
    listed: its sbatch failed) is ``None`` without one.
    """
    try:
        data = loads_json(read_regular_text(path))
    except FileNotFoundError:
        return None
    except (RecursionError, NestedTooDeep):
        logger.warning(
            "Ignoring %s: it cannot be read as a submission record "
            "(it nests too deep to read)",
            path,
        )
        return None
    except (OSError, ValueError) as exc:
        logger.warning(
            "Ignoring %s: it cannot be read as a submission record (%s)", path, exc
        )
        return None
    if not isinstance(data, dict):
        logger.warning(
            "Ignoring %s: it cannot be read as a submission record "
            "(it holds JSON that is not an object)",
            path,
        )
        return None
    return SubmissionRecord(data)


#: How long a submission record whose ``job_id`` is still ``None`` counts as
#: in flight (its submitter running sbatch) from its ``submitted_at``.  Past
#: this, it is taken for one a crashed or killed submitter left behind, which
#: would otherwise refuse every resubmit of the batch (#1352).
SBATCH_IN_FLIGHT_SECONDS = 600.0


def sbatch_in_flight(submission: SubmissionRecord, now: float | None = None) -> bool:
    """Whether *submission* is being submitted: its index is reserved, its
    sbatch has not returned yet (no ``job_id``), and it was reserved less than
    :data:`SBATCH_IN_FLIGHT_SECONDS` ago.

    The clock is read only for a record with no job id and a number as its
    ``submitted_at``; an integer no float holds raises
    :class:`OverflowError`, after it is read."""
    if submission.has_job:
        return False
    if not submission.started_is_number():
        return False
    clock = time.time() if now is None else now
    return clock - submission.started_seconds() < SBATCH_IN_FLIGHT_SECONDS


def sbatch_timed_out(submission: SubmissionRecord) -> bool:
    """Whether *submission* has no job id because its sbatch timed out
    (``sbatch_timed_out``, which ``submit_cases`` records, #1791): SLURM may
    have taken the job all the same, under a job id nobody was told.  An
    sbatch interrupted while it ran is recorded so too (#3379; the record
    also says ``sbatch_interrupted``).

    Such a record still counts as in flight (:func:`sbatch_in_flight`) for
    :data:`SBATCH_IN_FLIGHT_SECONDS`, as one whose sbatch has not returned."""
    return not submission.has_job and submission.says_timed_out


def no_job_note(submission: SubmissionRecord, now: float | None = None) -> str:
    """Why *submission*, which has no ``job_id``, has none (#1791), as
    ``status``, ``wait`` and ``resubmit`` say it: its sbatch timed
    out (the job may exist), it is still in flight, or the record is stale (its
    submitter stopped before sbatch returned)."""
    if sbatch_timed_out(submission):
        at = submission.timed_out_at_text()
        return (
            "no job id: sbatch "
            + ("was interrupted" if submission.says_interrupted else "timed out")
            + ("" if at is None else f" at {at}")
            + "; the job may exist all the same: check `squeue --me`"
        )
    if sbatch_in_flight(submission, now):
        return "no job id yet (sbatch in flight)"
    return (
        "no job id: its submitter stopped before sbatch returned, more than "
        f"{SBATCH_IN_FLIGHT_SECONDS:.0f} s ago (a stale record)"
    )


def _create_exclusive(path: Path, data: Any) -> bool:
    """Create *path* holding *data* as JSON, unless it exists; whether it was
    created.

    The JSON is written to a temporary file first and hard-linked to *path*:
    ``link()`` fails if *path* exists, also on NFS (where ``flock()`` may not
    work and ``O_EXCL`` did not before NFSv3), and a reader never sees the
    file empty.  On NFS a link whose reply was lost is retried by the client
    and reports EEXIST although it was made: the temporary file's link count
    tells.  On a file system without hard links, ``O_CREAT | O_EXCL``.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    return _link_exclusive(path, fd, tmp, text)


def _link_exclusive(path: Path, fd: int, tmp: str, text: str) -> bool:
    """Create *path* holding *text*, unless it exists, through the temporary
    file *tmp* (open as *fd*), which is removed; whether it was created
    (:func:`_create_exclusive`)."""
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors=_ERRORS) as stream:
            stream.write(text)
        link = getattr(os, "link", None)
        try:
            if link is None:  # a platform without hard links
                raise OSError(errno.ENOSYS, "no os.link on this platform")
            link(tmp, path)
        except FileExistsError:
            return os.stat(tmp).st_nlink == 2
        except OSError as exc:
            # EMLINK: Emscripten's (Pyodide's) link(), which never links.
            if exc.errno not in (
                errno.EPERM,
                errno.ENOTSUP,
                errno.EOPNOTSUPP,
                errno.EMLINK,
                errno.ENOSYS,
            ):
                raise
            try:
                created = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                return False
            with os.fdopen(created, "w", encoding="utf-8", errors=_ERRORS) as stream:
                stream.write(text)
        return True
    finally:
        Path(tmp).unlink(missing_ok=True)


#: A JSON object as ``json.loads()`` reads it.
JsonObject = dict[str, Any]


class _Record:
    """A batch's JSON record as ``json.loads()`` read it (*document*), read
    as the ``dict`` it is: :meth:`get`, ``record[key]``, ``key in record``.

    The record is what its writer wrote, or anything a hand or another
    version left there: a typed accessor reads a member as the code that
    read the record as a ``dict`` did, and raises what that raised for a
    value of the wrong type."""

    document: JsonObject

    def __init__(self, document: JsonObject) -> None:
        self.document = document

    def keys(self) -> list[str]:
        """The record's keys, in their order."""
        return list(self.document)

    def has(self, key: str) -> bool:
        """Whether the record has the member *key*."""
        return key in self.document

    def __contains__(self, key: str) -> bool:
        """``key in record``: whether it has the member *key*."""
        return key in self.document

    def get(self, key: str, default: Any = None) -> Any:
        """The value of the member *key*, *default* when there is none: the
        record's ``dict.get(key, default)``."""
        return self.document.get(key, default)

    def __getitem__(self, key: str) -> Any:
        """The value of the member *key*: the record's ``dict[key]``, a
        :class:`KeyError` when there is none."""
        return self.document[key]

    def is_true(self, key: str) -> bool:
        """Whether the member *key* is true, as ``bool()`` reads its value
        (false when there is none): ``bool(record.get(key))``."""
        return bool(self.document.get(key))

    def text(self, key: str) -> str:
        """The member *key* as text: ``str(record[key])``, a
        :class:`KeyError` when there is none."""
        return str(self.document[key])

    def size_of(self, key: str) -> int:
        """``len(record.get(key) or [])``: 0 when the record has no true
        *key*, the :class:`TypeError` CPython raises for a true value with
        no length (a number, ``true``)."""
        return len(self.document.get(key) or [])

    def true_text(self, key: str) -> str | None:
        """The member *key* as text when it is true (``f"{value}"``), else
        ``None``."""
        value = self.document.get(key)
        return str(value) if value else None


class SubmissionRecord(_Record):
    """A submission's record (``submissions/<k>.json``,
    :meth:`BatchLayout.submission_record`).

    The record is what its submitter wrote (``slurm/submit.py``'s
    ``submit_cases``): the submission's ``index``, when it was ``created``
    and ``submitted_at`` (``time.time()``, missing from a record older than
    #1352), its ``cases`` and the ``chunks`` its tasks run, its ``launcher``
    settings, its ``job_id`` and ``collect_job_id`` (``null`` until sbatch
    returns; with the ``cluster`` and ``collect_cluster`` sbatch queued them
    on when that was not the default one, #3673), its ``sbatch`` command
    line, and either that its sbatch timed out (``sbatch_timed_out``,
    ``sbatch_timed_out_at``, #1791; with ``sbatch_interrupted`` when it was
    interrupted instead, #3379) or the ``collect_sbatch`` of the job
    collecting it and why that failed (``collect_error``) -- or anything a
    hand or another version left there.
    """

    @property
    def has_job(self) -> bool:
        """Whether the record has a job id: a true ``job_id`` (of any type,
        as ``bool()`` reads it)."""
        return bool(self.document.get("job_id"))

    def job_text(self) -> str:
        """The record's ``job_id`` as text: ``f"{record.get('job_id')}"``
        (``"None"`` when it has none)."""
        return str(self.document.get("job_id"))

    def chunk_list(self) -> list[list[int]]:
        """The record's ``chunks``, as ``enumerate(record.get("chunks") or
        [])`` gave them: none when they are false, the :class:`TypeError`
        CPython raises for chunks that cannot be iterated (a number,
        ``true``).  Each chunk is the value the record holds (a list of the
        cases its task runs in a record its submitter wrote; an object's key
        or a string's character in place of one), handed on as it is."""
        return list(self.document.get("chunks") or [])

    def chunk_cases(self) -> list[int]:
        """The cases of the record's ``chunks``, chunk after chunk, as
        ``[case for chunk in record["chunks"] for case in chunk]`` gives
        them: a :class:`KeyError` when it has none, the :class:`TypeError`
        CPython raises for chunks, or a chunk, that cannot be iterated (a
        number, ``true`` or ``null``).  Each case is the value the record
        holds, handed on as it is."""
        return [case for chunk in self.document["chunks"] for case in chunk]

    def started_is_number(self) -> bool:
        """Whether the record's ``submitted_at`` is a number: an int (a
        boolean among them) or a float."""
        return isinstance(self.document.get("submitted_at"), (int, float))

    def started_seconds(self) -> float:
        """The record's ``submitted_at`` as ``float()`` reads it (an
        :class:`OverflowError` for an integer no float holds), when it is a
        number (:meth:`started_is_number`)."""
        started: Any = self.document.get("submitted_at")
        return float(started)

    @property
    def says_timed_out(self) -> bool:
        """Whether the record says its sbatch timed out: its
        ``sbatch_timed_out`` is ``true`` (``is True``: no other true value)."""
        return self.document.get("sbatch_timed_out") is True

    @property
    def says_interrupted(self) -> bool:
        """Whether the record says its sbatch was interrupted while it ran
        (#3379): its ``sbatch_interrupted`` is ``true`` (``is True``)."""
        return self.document.get("sbatch_interrupted") is True

    def timed_out_at_text(self) -> str | None:
        """When the record says its sbatch timed out, as text: a true
        ``sbatch_timed_out_at`` (of any type, as ``bool()`` reads it), as
        an f-string gives it."""
        return self.true_text("sbatch_timed_out_at")

    def task_of(self, case: int) -> int | None:
        """The first of the record's tasks that runs *case*: the index in its
        ``chunks`` (none when they are false) of the first chunk holding it
        (``case in chunk``: a number equal to it, ``1.0`` and ``true`` for
        1), or ``None``.  Raises what that raises: a :class:`TypeError` for
        ``chunks`` that cannot be iterated or a chunk that cannot hold a
        number (a string, a number, ``null``)."""
        for task, chunk in enumerate(self.document.get("chunks") or []):
            if case in chunk:
                return task
        return None


class ManifestCase:
    """A case of a batch's manifest (:meth:`Manifest.cases`): the case as
    ``json.loads()`` read it (*document*), read as the code that read it as
    a ``dict`` did.

    The case is what its submitter wrote (``slurm/submit.py``): its
    ``index``, ``label``, file ``stem`` (missing from a manifest older than
    #1957), ``case_overrides``, resolved ``config``, the ``files`` it names,
    ... -- or anything a hand or another version left there.  A case that
    is not an object (a hand's, another version's) raises, for a member
    read of it, what CPython raises for its type (``'int' object is not
    subscriptable``).
    """

    document: Any

    def __init__(self, document: Any) -> None:
        self.document = document

    def get(self, key: str) -> Any:
        """The value of the member *key*, ``None`` when there is none: the
        case's ``case.get(key)`` (an :class:`AttributeError` for a case
        that is not an object)."""
        return self.document.get(key)

    def index(self) -> int:
        """The case's ``index`` as ``int(case["index"])`` reads it: a
        :class:`KeyError` when it has none, a :class:`TypeError` or a
        :class:`ValueError` (an :class:`OverflowError` for an infinity) for
        a value ``int()`` cannot read."""
        return int(self.document["index"])

    def index_value(self) -> int:
        """The case's ``index`` as the manifest holds it: ``case["index"]``,
        an int in a manifest its submitter wrote (and any value a hand left,
        which is handed on as it is)."""
        return self.document["index"]

    def label(self) -> str:
        """The case's ``label`` as text: ``str(case["label"])``."""
        return str(self.document["label"])

    def stem(self) -> str:
        """The case's file stem as text, empty when it has none (a manifest
        older than #1957): ``str(case.get("stem") or "")``."""
        return str(self.document.get("stem") or "")

    def string_stem(self) -> str | None:
        """The case's file stem when it is a string, ``None`` when it has
        none or one of another type: ``case.get("stem")`` as
        ``gate.unrecorded._recorded_at_stem()`` reads it (where
        :meth:`stem` reads ``str(case.get("stem") or "")``, an empty string
        for a missing one and the text of a number) -- an
        :class:`AttributeError` for a case that is not an object."""
        stem = self.document.get("stem")
        return stem if isinstance(stem, str) else None

    def name(self, index: int) -> str:
        """What the gate names the case by: its ``label``, else its
        ``scenario``, when true, else *index* (its index), as text --
        ``str(case.get("label") or case.get("scenario") or index)`` (an
        :class:`AttributeError` for a case that is not an object)."""
        case = self.document
        return str(case.get("label") or case.get("scenario") or index)

    def case_repr(self) -> str:
        """``repr(case)``, all of its members (the gate's error of a case
        without an index names it)."""
        return repr(self.document)

    def case_overrides(self) -> list[str]:
        """The overrides that make the case, as ``list(case["case_overrides"])``
        reads them: a list's items (the strings its submitter wrote, and
        any value a hand left, which is handed on as it is), an object's
        keys, a string's characters; a :class:`TypeError` for a number or
        ``null``."""
        return list(self.document["case_overrides"])


def manifest_of_text(text: str) -> Manifest | None:
    """The manifest of the JSON text *text*, as ``json.loads()`` reads it
    (a key named twice keeps its first place and its last value), or
    ``None`` when *text* is JSON that is not an object.

    Raises what ``json.loads()`` raises for text that is not JSON (a
    :class:`ValueError`, a :class:`RecursionError` for text nested too deep
    for it), and nothing else."""
    data = loads_json(text)
    if not isinstance(data, dict):
        return None
    return Manifest(data)


class Manifest(_Record):
    """A batch's manifest (``slurm/manifest.json``,
    :meth:`BatchLayout.read_manifest`), and its cases
    (:class:`ManifestCase`).

    The manifest is what its submitter wrote (``slurm/submit.py``): its
    ``version``, when it was ``created``, its ``batch_dir`` (and, with
    ``launcher.remote_cwd``, its ``batch_dir_relative``), the ``cwd``,
    ``python`` and ``argv`` that submitted it, its ``scenario_names``,
    ``overrides`` and whether it expands them (``expand``), its
    ``build_scenario_fn``, whether it was ``typechecked``, its ``launcher``
    settings, the ``env`` its jobs set again, which cases decide its
    ``batch_settings`` (missing from a manifest older than #1225), and its
    ``cases`` -- or anything a hand or another version left there.
    """

    def is_flyte(self) -> bool:
        """Whether the manifest is a ``launcher=flyte`` batch's: its
        ``scheduler`` is ``"flyte"`` (docs/flyte.md).  A SLURM batch's names
        none."""
        scheduler = self.document.get("scheduler")
        return isinstance(scheduler, str) and scheduler == "flyte"

    def is_local(self) -> bool:
        """Whether the manifest is that of a batch run here in several jobs
        (``launcher.jobs``): its ``scheduler`` is ``"local"``."""
        scheduler = self.document.get("scheduler")
        return isinstance(scheduler, str) and scheduler == "local"

    def cases(self) -> list[ManifestCase]:
        """The manifest's cases, as ``for case in manifest["cases"]`` gives
        them (a list's items, an object's keys, a string's characters): a
        :class:`KeyError` when it has none, the :class:`TypeError` CPython
        raises for ``cases`` it cannot iterate (a number, ``true`` or
        ``null``)."""
        return [ManifestCase(case) for case in self.document["cases"]]


class CaseOutcome(_Record):
    """A case's outcome as its task recorded it (``results/<i>.json``,
    :meth:`BatchLayout.read_result`).

    The record is what the task wrote (``slurm/worker.py``): the case's
    ``index``, ``label`` and ``stem``, its ``result``
    (``ScenarioResult.to_dict()``), whether it ``errored``, the
    ``submission``, ``task``, ``job_id`` and ``host`` that ran it, its
    ``wall_seconds`` and when it ``finished``, and why its Rerun recording
    failed (``rerun_error``), if it did -- or anything a hand or another
    version left there.
    """

    @property
    def errored(self) -> bool:
        """Whether the record says the case raised rather than ran: a true
        ``errored`` (of any type, as ``bool()`` reads it)."""
        return bool(self.document.get("errored"))

    def names_submission(self, submission: int) -> bool:
        """Whether the record's ``submission`` is *submission*: the
        record's ``get("submission") == submission``, which a number equal
        to it (``1.0``, ``true`` for 1) is too; never another value."""
        return bool(self.document.get("submission") == submission)

    @property
    def rerun_error(self) -> str | None:
        """Why the case's Rerun recording failed, if the record says: a true
        ``rerun_error`` (of any type, as ``bool()`` reads it), as ``str()``
        gives it."""
        return self.true_text("rerun_error")

    def result(self) -> JsonObject | None:
        """The record's ``result``, or ``None`` when it has none or one that
        is not an object."""
        result = self.document.get("result")
        return result if isinstance(result, dict) else None


class TaskStatus(_Record):
    """A task's status as it last wrote it (``tasks/<k>-<t>.json``,
    :meth:`BatchLayout.read_task`).

    The record is what the task writes (``slurm/worker.py``'s ``_Task``):
    its ``submission``, ``task``, ``job_id``, ``array_job_id``, ``host`` and
    ``pid``, its ``state``, when it ``started``, its ``cases``, those
    ``done`` and the ``current`` one, and, as its run adds them, when it was
    ``updated``, its ``ros_domains`` and ``ports``, when it ``finished``, its
    ``error`` and ``traceback`` and its ``peak_*_rss_mb`` -- or anything a
    hand or another version left there.  An empty record
    (``TaskStatus({})``) is what its readers take for a task that has none.
    """

    def state_text(self, default: str) -> str:
        """The task's ``state`` as text, *default* when the record has none:
        ``f"{status.get('state', default)}"``."""
        return str(self.document.get("state", default))

    def joined(self, prefix: str, key: str) -> str:
        """*prefix* and the member *key* when it is true, else empty:
        ``prefix + status.get(key) if status.get(key) else ""``, the
        :class:`TypeError` CPython raises for a true value that is not a
        string."""
        value = self.document.get(key)
        return prefix + value if value else ""

    def port_text(self) -> str:
        """The task's RPC port as ``status`` shows it: ``" port " +
        str(ports["rpc"])`` when ``ports = status.get("ports") or {}`` has a
        true ``rpc``, else empty; the :class:`AttributeError` CPython raises
        for true ``ports`` that are not an object."""
        ports = self.document.get("ports") or {}
        return " port " + str(ports["rpc"]) if ports.get("rpc") else ""

    @property
    def error(self) -> str | None:
        """Why the task failed, if the record says: a true ``error`` (of any
        type, as ``bool()`` reads it), as ``str()`` gives it."""
        return self.true_text("error")

    def state_in(self, states: frozenset[str]) -> bool:
        """Whether the task's ``state`` is one of *states*: the record's
        ``get("state") in states``, which raises the :class:`TypeError`
        CPython raises for a ``state`` no set holds (a list, an object)."""
        return self.document.get("state") in states

    def is_at(self, case: int) -> bool:
        """Whether the task's ``current`` case is *case*: the record's
        ``get("current") == case``, which a number equal to it (``1.0``,
        ``true`` for 1) is too."""
        return bool(self.document.get("current") == case)


def _real_number(value: Any) -> bool:
    """Whether *value* is a number of seconds."""
    # ``True`` is an int, but no number of seconds; nor is an integer
    # literal too long for a float (``float()`` overflows on it).
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        float(value)
    except OverflowError:
        return False
    return True


def _readable_status(status: Any) -> bool:
    """Whether *status* is a condition's status that can be reported: an
    object with a string ``label`` and ``message`` and a boolean
    ``satisfied``."""
    return (
        isinstance(status, dict)
        and isinstance(status.get("label"), str)
        and isinstance(status.get("satisfied"), bool)
        and isinstance(status.get("message"), str)
    )


def readable_result(result: JsonObject) -> bool:
    """Whether *result*, a recorded ``result`` (``ScenarioResult.to_dict()``),
    can be reported (#1726): its ``message`` is a string, its
    ``elapsed_seconds`` a number (not a boolean), its
    ``condition_statuses``, if any, a list of objects each with a string
    ``label`` and ``message`` and a boolean ``satisfied``, and its
    ``failure``, if any, an object.  What ``to_dict()`` leaves out
    (``rerun_recording``, ``failure``) may be missing; ``passed`` is
    :func:`recorded_verdict`'s to check."""
    if not isinstance(result.get("message"), str):
        return False
    if not _real_number(result.get("elapsed_seconds")):
        return False
    statuses = result.get("condition_statuses")
    if statuses is not None:
        if not isinstance(statuses, list):
            return False
        if not all(_readable_status(status) for status in statuses):
            return False
    failure = result.get("failure")
    if failure is None:
        return True
    if not isinstance(failure, dict):
        return False
    try:
        Failure.from_dict(failure)
    except (TypeError, ValueError, AttributeError, OverflowError):
        return False
    return True


def recorded_verdict(record: CaseOutcome | None) -> bool | None:
    """Whether the outcome a task recorded for a case (``results/<i>.json``,
    read by :meth:`BatchLayout.read_result`) passed: its ``result``'s
    ``passed`` when ``result`` is an object and ``passed`` a boolean, else
    ``None`` -- a record that holds no verdict, which every reader takes as
    not passed (#1718), never ``"false"`` or ``1`` as a pass.

    A ``result`` that cannot be reported (:func:`readable_result`: its
    ``message``, ``elapsed_seconds``, ``condition_statuses`` or ``failure``
    missing or of the wrong type) holds no verdict either (#1726), so that the counts of
    ``scenario-slurm status`` and ``wait``, ``collect`` and
    ``resubmit`` all agree that it did not pass."""
    if record is None:
        return None
    result = record.result()
    if result is None:
        return None
    return _verdict_of_result(result)


#: The verdicts :func:`recorded_outcome` reads (``ScenarioResult.verdict``,
#: not imported: ``conditions`` imports every condition).
VERDICT_PASSED = "passed"
VERDICT_FAILED = "failed"
VERDICT_INVALID = "invalid"


def recorded_outcome(record: CaseOutcome | None) -> str | None:
    """The verdict of the outcome a task recorded for a case --
    ``passed``, ``failed`` or ``invalid`` -- or ``None`` for a record that
    holds none (:func:`recorded_verdict`).

    A run an invalid condition ended did not test its scenario (#4216): its
    ``passed`` is ``False``, but it neither passed nor failed.  It is read,
    as ``collect``'s summary reads it (``batch_report``), by the ``invalid``
    object ``ScenarioResult.to_dict`` writes beside ``"verdict":
    "invalid"``, so that ``status``, ``wait``, ``collect`` and ``resubmit
    --failed`` agree on it (#4446).  A record of a version before invalid
    conditions has no ``invalid``, and is ``passed`` or ``failed`` as its
    ``passed`` says."""
    verdict = recorded_verdict(record)
    if verdict is None or record is None:
        return None
    result = record.result()
    if result is not None and isinstance(result.get("invalid"), dict):
        return VERDICT_INVALID
    return VERDICT_PASSED if verdict else VERDICT_FAILED


def _verdict_of_result(result: JsonObject) -> bool | None:
    """:func:`recorded_verdict` of a recorded ``result``."""
    passed = result.get("passed")
    if not isinstance(passed, bool):
        return None
    return passed if readable_result(result) else None


def verdict_of_document(document: Any) -> bool | None:
    """:func:`recorded_verdict` of a case's outcome as ``json.loads()``
    reads it (``run_results.cases`` reads the file itself): ``None`` for a document
    that is not an object, or whose ``result`` is not one."""
    if not isinstance(document, dict):
        return None
    result = document.get("result")
    if not isinstance(result, dict):
        return None
    return _verdict_of_result(result)


@dataclass(frozen=True)
class BatchLayout(BatchPaths):
    """Where the launcher's files of the batch in *batch_dir* are, and what
    they hold.

    The paths, and which submissions the batch holds (:meth:`submissions`,
    :meth:`next_submission`), are :class:`~.scripts.BatchPaths`' (#732,
    #1648); this reads the files.
    """

    def reserve_submission(self, record: dict[str, Any]) -> int:
        """Create the batch's next submission record from *record* (its
        ``index`` set), atomically; that index.

        Two submitters of one batch at once -- two ``scenario-slurm
        resubmit`` runs -- each get an index of their own
        (#1352): the record is created exclusively, and an index another
        submitter took is passed over.  :func:`write_json` then fills it in.
        """
        (self.root / "submissions").mkdir(parents=True, exist_ok=True)
        index = self.next_submission()
        while True:
            record["index"] = index
            if _create_exclusive(self.submission(index), record):
                return index
            index = max(index + 1, self.next_submission())

    def require_manifest(self) -> None:
        """Refuse a *batch_dir* that holds no SLURM batch, as
        :meth:`read_manifest` does, without reading the manifest: for
        ``scenario-slurm cancel``, which cancels what the submission records
        name even when the manifest cannot be read (#3782).

        Raises:
            FileNotFoundError: *batch_dir* has no manifest (it is missing,
                empty, or no directory), or the manifest is no regular file,
                or not the batch's own (:meth:`~.scripts.BatchPaths.own`).
        """
        if not self.manifest.is_file() or not self.own(self.manifest):
            raise FileNotFoundError(
                f"{self.batch_dir} holds no SLURM batch (no {self.manifest})"
            )

    def read_manifest(self) -> Manifest:
        """The batch's manifest (:class:`Manifest`).

        Raises:
            FileNotFoundError: *batch_dir* holds no SLURM batch.
            ValueError: The manifest is not JSON, not a JSON object, or of a
                version this framework cannot read (#1630).
            OSError: The manifest cannot be read, or is no regular file (a FIFO
                put there since it was looked at is not opened:
                :func:`~autoware_carla_scenario.regular_file.read_regular_text`).
        """
        self.require_manifest()
        manifest = manifest_of_text(read_regular_text(self.manifest))
        if manifest is None:
            raise ValueError(
                f"{self.manifest} is not a SLURM batch manifest "
                "(it holds JSON that is not an object)"
            )
        self._check_version(manifest.get("version"))
        return manifest

    def _check_version(self, version: Any) -> None:
        """Refuse a manifest whose *version* (``None`` when it has none) is
        not one this framework reads (:meth:`read_manifest`).

        Raises:
            ValueError: That version is not one of :data:`MANIFEST_VERSIONS`.
        """
        # ``True == 1``: a bool is no version, though ``in`` would match it.
        # A value read from JSON equals a version only as a number: an int
        # (as itself) or a float (as the float of the version).
        known = False
        if isinstance(version, bool):
            known = False
        elif isinstance(version, int):
            known = int(version) in MANIFEST_VERSIONS
        elif isinstance(version, float):
            known = float(version) in [float(v) for v in MANIFEST_VERSIONS]
        if not known:
            raise ValueError(
                f"{self.manifest} is a version {str(version)} manifest; this "
                "autoware_carla_scenario reads version(s) "
                + ", ".join(str(v) for v in MANIFEST_VERSIONS)
            )

    def read_submission(self, index: int) -> SubmissionRecord | None:
        """Submission *index*'s record, or ``None`` when it holds JSON that
        is not an object; raises what reading it as JSON raises
        (:class:`FileNotFoundError` when it is missing, another
        :class:`OSError`, a :class:`ValueError` for what is not JSON, a
        :class:`RecursionError` for JSON nested too deep to read).

        One that is not the batch's own (:meth:`~.scripts.BatchPaths.own`) is missing;
        one that is no regular file (a FIFO, say) is an :class:`OSError`, and
        is not opened (:func:`~autoware_carla_scenario.regular_file.read_regular_text`, #3603)."""
        path = self.submission(index)
        if not self.own(path):
            raise FileNotFoundError(f"{path} is reached through a symbolic link")
        data = loads_json(read_regular_text(path))
        if not isinstance(data, dict):
            return None
        return SubmissionRecord(data)

    def submission_record(self, index: int) -> SubmissionRecord | None:
        """Submission *index*'s record, or ``None`` when it is missing or
        cannot be read as one (:func:`read_submission_record`), or is not
        the batch's own (:meth:`~.scripts.BatchPaths.own`)."""
        path = self.submission(index)
        if not self.own(path):
            return None
        return read_submission_record(path)

    def read_result(self, case: int) -> CaseOutcome | None:
        """Case *case*'s outcome, or ``None`` when there is none to read:
        missing, cannot be read, not JSON (not UTF-8 among them), JSON nested
        too deep to read (#2963), or JSON that is not an object (#1630), or
        not the batch's own (:meth:`~.scripts.BatchPaths.own`); or no regular file
        (:func:`~autoware_carla_scenario.regular_file.read_regular_text`:
        a FIFO, even one put there since it was looked at, is not opened)."""
        path = self.result(case)
        if not path.is_file() or not self.own(path):
            return None
        try:
            data = loads_json(read_regular_text(path))
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(data, dict):
            return None
        return CaseOutcome(data)

    def read_task(self, submission: int, task: int) -> TaskStatus | None:
        """Task *task* of submission *submission*'s status, or ``None`` when
        there is none to read: missing, cannot be read, not JSON (not UTF-8
        among them), JSON nested too deep to read, or JSON that is not an
        object (#1630), or not the batch's own
        (:meth:`~.scripts.BatchPaths.own`); or no regular file
        (:func:`~autoware_carla_scenario.regular_file.read_regular_text`:
        a FIFO, even one put there since it was looked at, is not opened)."""
        path = self.task(submission, task)
        if not path.is_file() or not self.own(path):
            return None
        try:
            data = loads_json(read_regular_text(path))
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(data, dict):
            return None
        return TaskStatus(data)
