"""Reading, writing and drafting :class:`ScenarioDocument` files.

Drafts are plain YAML files in a directory -- there is no database.  A draft
wraps the document with a little bookkeeping (title, timestamps) so the editor
can list them; the document itself is stored verbatim under a ``document`` key,
so a draft file and an exported package's ``src/<package>/document.yaml`` hold
the same shape.
"""

from __future__ import annotations

import builtins
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import ValidationError

try:  # The C parser when PyYAML was built with libyaml -- ~10x on a draft.
    from yaml import CSafeDumper as _SafeDumper
except ImportError:  # pragma: no cover -- depends on the installed PyYAML
    from yaml import SafeDumper as _SafeDumper  # type: ignore[assignment]

from ..atomic_file import write_text_atomically
from ..utils.yaml12 import Yaml12Loader
from .models import ScenarioDocument, new_object_id

#: The tags PyYAML resolves a plain integer and float scalar to.
_INT_TAG = "tag:yaml.org,2002:int"
_FLOAT_TAG = "tag:yaml.org,2002:float"
#: The tag of a ``<<`` merge key: no key of the mapping it sits in, so not one
#: a repeat is looked for among.
_MERGE_TAG = "tag:yaml.org,2002:merge"

#: YAML 1.2's core-schema integers: decimal (a leading zero is still decimal),
#: ``0o`` octal and ``0x`` hexadecimal.  No underscores, no ``0b``, no YAML 1.1
#: octal (``010`` is 8 there) and no sexagesimal (``1:30`` is 90 there).
_INT_PATTERN = re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$")
#: YAML 1.2's core-schema floats: a dot, an exponent or both, the exponent's
#: sign optional (``1e3``, ``2e-3``, ``5E2``, ``1.0e+3``, ``.5``, ``1.``), as
#: OmegaConf reads them, so a sweep value reads the same in a document as in a
#: Hydra config -- except with underscores (``1_0e3``), which OmegaConf reads
#: as a number and this pattern leaves text.  No sexagesimal form
#: (``1:30.5``) and no underscores, which YAML 1.1 has and YAML 1.2 does not.  A plain integer matches too, but
#: :data:`_INT_PATTERN` is tried first.
_FLOAT_PATTERN = re.compile(
    r"""^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?
    |[-+]?\.(?:inf|Inf|INF)
    |\.(?:nan|NaN|NAN))$""",
    re.X,
)


class DuplicateKeyError(yaml.constructor.ConstructorError):
    """A YAML mapping gives the same key twice (:class:`DocumentLoader`)."""


class DocumentLoader(Yaml12Loader):  # type: ignore[misc]
    """PyYAML's safe loader with YAML 1.2's booleans and integers, refusing a
    repeated key.

    YAML 1.1, which PyYAML implements, also reads a plain ``yes`` / ``no`` /
    ``on`` / ``off`` (in any of three casings) as a boolean, and several
    documented options are exactly those words: a ``traffic_signal`` state
    ``Off``, a ``turn_indicator`` ``OFF``, a signal phase's ``off``, a route
    segment's ``yes`` / ``no``.  Unquoted, they were loaded as ``False`` /
    ``True`` and refused (#1946).  Here they stay text, and a ``bool`` field
    still reads them: a parameter through
    :func:`~autoware_carla_scenario.authoring.registry.read_bool`, a model
    field through pydantic, both of which take ``yes`` / ``no`` / ``on`` /
    ``off``.  An explicit ``!!bool`` tag still makes a boolean.

    Integers are YAML 1.2's core schema too (#2771): decimal, ``0o17`` and
    ``0x1F``.  YAML 1.1 read a leading zero as octal and colons as base 60,
    so ``road_id: 010`` reached the run as ``"8"``, ``lanelet_id: 0123`` as
    83 and ``1:30`` as 90; here ``010`` is 10 and ``1:30`` is text, and so is
    a sexagesimal float (``1:30.5``) and a number written with underscores or
    ``0b``.  Floats are YAML 1.2's as well: an exponent needs neither a dot
    nor a sign, so ``1e1`` is 10.0, as OmegaConf reads it, where YAML 1.1 read
    it as text -- which reached a sweep's ``values`` unconverted.  Underscores
    are the exception: OmegaConf reads ``1_0e3`` as a number, this loader as
    text.  Nulls and timestamps resolve as before.

    A mapping that names a key twice is refused (#2771) with a
    :class:`DuplicateKeyError` that gives both places' lines and columns: PyYAML
    would keep the last value and drop the first without a word -- a second
    ``trigger:``, or a second ``fail:`` list taking the first's conditions
    with it.  Keys are compared as values, so a key repeated through an alias
    (``{&k port: 2000, *k: 3000}``) is refused too (#3346), although the alias
    is its anchor's very node; the error gives the alias's place, not the
    anchor's.

    Writing needs no counterpart: :func:`dump_yaml` quotes a string either
    YAML 1.1 or this loader would read as something else, so what this
    package writes reads the same here, in PyYAML's own loader and in
    OmegaConf's.  The booleans are :class:`~..utils.yaml12.Yaml12Loader`'s,
    which a Compose file is read with too; the integers, floats and the
    refusal of a repeated key are this loader's own.
    """

    def __init__(self, stream: Any) -> None:
        super().__init__(stream)
        # What to read again for where an alias key was written (#3346):
        # the text itself, or a file stream and the offset it started at.
        self._source: Any = stream
        self._source_offset: Optional[int] = None
        if hasattr(stream, "read"):
            try:
                self._source_offset = stream.tell()
            except (AttributeError, OSError, ValueError):
                self._source = None
        self._unique_key_nodes: set[int] = set()

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        """Refuse a repeated key in *node*, then merge ``<<`` keys as PyYAML does.

        Here rather than in ``construct_mapping`` because this is where every
        mapping is first read with its own keys only -- a merge source as
        well as a mapping being built -- and before its ``<<`` merges are
        spliced in, after which a merged key and the one overriding it
        legitimately sit side by side.  A node is checked once: a source
        merged into two mappings is flattened twice.
        """
        if id(node) not in self._unique_key_nodes:
            self._unique_key_nodes.add(id(node))
            self._refuse_duplicate_keys(node)
        super().flatten_mapping(node)

    def _refuse_duplicate_keys(self, node: yaml.MappingNode) -> None:
        """Raise a :class:`DuplicateKeyError` naming a key *node* gives twice.

        Keys are compared by value, not by node: a key given as an alias
        (``*k``) is the very node of its anchor (#3346), and so is a second
        one.  The places given are where the two keys were written
        (:meth:`_written_key_marks`), not where their nodes were.
        """
        seen: dict[Any, int] = {}
        for index, (key_node, _) in enumerate(node.value):
            if not isinstance(key_node, yaml.ScalarNode) or key_node.tag == _MERGE_TAG:
                continue
            key = self.construct_object(key_node)
            try:
                first = seen.get(key)
            except TypeError:  # unhashable; construct_mapping says so
                continue
            if first is None:
                seen[key] = index
                continue
            marks = self._written_key_marks(node)
            if marks is None:
                marks = [given.start_mark for given, _ in node.value]
            raise DuplicateKeyError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r} (first given on line "
                f"{marks[first].line + 1}, column "
                f"{marks[first].column + 1}); a key may be given once",
                marks[index],
            )

    def _written_key_marks(self, node: yaml.MappingNode) -> Optional[list[Any]]:
        """Where each key of *node* was written, in the order of its pairs,
        or ``None`` when the text cannot be read again.

        A node's own mark will not do for a key given as an alias: the alias
        is its anchor's node, and its mark is the anchor's (#3346).  The C
        composer, which builds the nodes, records no more than that, so the
        text's events are read again -- only to report a repeated key, and
        without recursing, however deep the document nests.
        """
        source = self._source
        if source is None:
            return None
        if self._source_offset is not None:
            try:
                source.seek(self._source_offset)
                source = source.read()
            except (AttributeError, OSError, ValueError):
                return None
        start: Any = node.start_mark
        marks: list[Any] = []
        depth = -1
        try:
            for event in yaml.parse(source, Loader=Yaml12Loader):
                if depth < 0:
                    if (
                        isinstance(event, yaml.MappingStartEvent)
                        and getattr(event.start_mark, "index", None) == start.index
                    ):
                        depth = 0
                    continue
                if depth == 0:
                    if isinstance(event, yaml.MappingEndEvent):
                        break
                    marks.append(event.start_mark)  # a key or a value
                if isinstance(event, (yaml.SequenceStartEvent, yaml.MappingStartEvent)):
                    depth += 1
                elif isinstance(event, (yaml.SequenceEndEvent, yaml.MappingEndEvent)):
                    depth -= 1
        except yaml.YAMLError:
            return None
        # A pair is two items, the key first; the marks name the stream as
        # the loader's own do.
        name = start.name
        keys = [
            yaml.Mark(name, mark.index, mark.line, mark.column, None, 0)
            for mark in marks[::2]
        ]
        return keys if len(keys) == len(node.value) else None

    def construct_yaml_int(self, node: yaml.ScalarNode) -> int:
        """Read a YAML 1.2 integer; another ``!!int`` spelling as PyYAML does."""
        text = str(self.construct_scalar(node))
        if not _INT_PATTERN.match(text):
            # Only an explicit ``!!int`` gets here: the implicit resolver
            # matches nothing else.
            return int(super().construct_yaml_int(node))
        if text.startswith("0o"):
            return int(text[2:], 8)
        if text.startswith("0x"):
            return int(text[2:], 16)
        return int(text, 10)


DocumentLoader.yaml_implicit_resolvers = {
    first: [
        (tag, regexp) for tag, regexp in resolvers if tag not in (_INT_TAG, _FLOAT_TAG)
    ]
    for first, resolvers in Yaml12Loader.yaml_implicit_resolvers.items()
}
DocumentLoader.add_implicit_resolver(_INT_TAG, _INT_PATTERN, list("-+0123456789"))
DocumentLoader.add_implicit_resolver(_FLOAT_TAG, _FLOAT_PATTERN, list("-+0123456789."))
DocumentLoader.add_constructor(_INT_TAG, DocumentLoader.construct_yaml_int)


class DocumentDumper(_SafeDumper):  # type: ignore[misc,valid-type]
    """PyYAML's safe dumper, quoting the strings :class:`DocumentLoader` reads
    as integers or floats.

    The dumper quotes a string its resolvers -- YAML 1.1's -- would read as
    something else, but YAML 1.2 reads a few strings 1.1 does not as numbers:
    ``09``, ``0o17`` and ``1e3``.  Written plain, they would come back as 9,
    15 and 1000.0.  A float is written as PyYAML writes it, with a dot before
    any exponent (``1.0e-07``), which both rule sets read as a float.
    """


DocumentDumper.add_implicit_resolver(_INT_TAG, _INT_PATTERN, list("-+0123456789"))
DocumentDumper.add_implicit_resolver(_FLOAT_TAG, _FLOAT_PATTERN, list("-+0123456789."))


#: How deep a document read by :func:`load_yaml` may nest its mappings and
#: sequences.  PyYAML's C composer recurses on the C stack without a limit,
#: and crashes the process (a segmentation fault) some ten thousand levels
#: down on the main thread, and below this limit on a thread with less than
#: some 400 KiB of stack (glibc gives a thread 8 MiB); no document nests
#: more than a few dozen.
MAX_YAML_NESTING = 1000


def _nests_too_deep(text: str) -> bool:
    """Whether the YAML *text* nests deeper than :data:`MAX_YAML_NESTING`,
    told from the parser's events, which do not recurse, before the composer
    that does reads it (#2957)."""
    depth = 0
    for event in yaml.parse(text, Loader=DocumentLoader):
        if isinstance(event, (yaml.SequenceStartEvent, yaml.MappingStartEvent)):
            depth += 1
            if depth > MAX_YAML_NESTING:
                return True
        elif isinstance(event, (yaml.SequenceEndEvent, yaml.MappingEndEvent)):
            depth -= 1
    return False


def load_yaml(text: str) -> Any:
    """Return the YAML *text* as Python data, read as a document is read.

    See :class:`DocumentLoader`: only ``true`` / ``false`` are booleans,
    integers and floats are YAML 1.2's, and a mapping may not repeat a key.

    Raises:
        yaml.YAMLError: If *text* is not YAML, repeats a key in a mapping
            (#2771), or holds a value Python cannot build: an integer longer
            than ``sys.get_int_max_str_digits()`` allows, a date that is no
            date, an explicit tag its value does not fit (``!!bool maybe``,
            ``!!int ''``, a bare ``!!float``, ``!!timestamp foo``), nesting
            deeper than the recursion limit, or than
            :data:`MAX_YAML_NESTING` (#2957).  The constructors raise
            ``ValueError``, ``LookupError``, ``AttributeError``,
            ``TypeError`` (or ``RecursionError``) for those, which every
            caller here -- the editor's forms, the draft store -- would
            otherwise let escape as a 500 (#1963, #3112).
    """
    try:
        too_deep = _nests_too_deep(text)
        if not too_deep:
            # yaml.load()'s steps, so that only building the values -- not
            # the parser or the composer -- has its lookup, attribute and
            # type errors read as the document's fault.
            loader = DocumentLoader(text)
            try:
                node = loader.get_single_node()
                if node is None:
                    return None
                try:
                    return loader.construct_document(node)
                except (LookupError, AttributeError, TypeError) as exc:
                    # An explicit tag its value does not fit: PyYAML's
                    # constructors index, look up and call on the text
                    # without checking it (#3112).
                    raise yaml.YAMLError(
                        f"cannot be read: a tagged value cannot be built ({exc!r})"
                    ) from exc
            finally:
                loader.dispose()
    except (ValueError, RecursionError) as exc:
        raise yaml.YAMLError(f"cannot be read: {exc}") from exc
    raise yaml.YAMLError(
        f"cannot be read: it nests deeper than {MAX_YAML_NESTING} levels"
    )


logger = logging.getLogger(__name__)

__all__ = [
    "DocumentDumper",
    "DocumentLoader",
    "DuplicateKeyError",
    "Draft",
    "DraftStore",
    "default_draft_dir",
    "dump_document_yaml",
    "dump_yaml",
    "load_document",
    "load_yaml",
    "save_document",
    "utc_timestamp",
]

#: Environment variable that relocates the draft directory.
DRAFT_DIR_ENV = "SCENARIO_EDITOR_DRAFTS"

#: Matched with ``fullmatch``: ``$`` would also match before a trailing newline.
_DRAFT_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


def default_draft_dir() -> Path:
    """Return the directory drafts are stored in.

    ``$SCENARIO_EDITOR_DRAFTS`` when it is set and not blank (a blank one is
    unset), else ``./scenario_drafts``.
    """
    env = (os.environ.get(DRAFT_DIR_ENV) or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / "scenario_drafts").resolve()


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dump_yaml(data: Any) -> str:
    """Return *data* as YAML the way every file this package writes is written.

    Key order is the order the writer chose, because a document, a Hydra config
    and a manifest all read top-down; wrapping is wide enough that a path or an
    interpolation stays on one line.
    """
    return yaml.dump(
        data, Dumper=DocumentDumper, sort_keys=False, allow_unicode=True, width=100
    )


def dump_document_yaml(document: ScenarioDocument) -> str:
    """Return *document* as a YAML string with stable key order."""
    return dump_yaml(document.to_yaml_dict())


def load_document(path: str | Path) -> ScenarioDocument:
    """Load a :class:`ScenarioDocument` from a YAML file.

    Accepts both a bare document and a draft wrapper (``{document: {...}}``),
    so an exported package can read the same file the editor wrote.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file is empty or not a mapping.
    """
    file_path = Path(path)
    raw = load_yaml(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{file_path} does not contain a scenario document mapping.")
    if "document" in raw and isinstance(raw["document"], dict):
        raw = raw["document"]
    return ScenarioDocument.model_validate(raw)


def save_document(document: ScenarioDocument, path: str | Path) -> Path:
    """Write *document* to *path* as YAML, creating parent directories.

    In one rename (:func:`~autoware_carla_scenario.atomic_file.write_text_atomically`),
    as a draft is saved: a reader sees the old document or the new one, whole,
    and a write that fails leaves the old one in place.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomically(file_path, dump_document_yaml(document))
    return file_path


def _revision(value: Any) -> int:
    """A stored revision, or 0 for a draft written before there was one.

    A hand-edited value that is not a whole number reads as 0 rather than
    failing the read: the revision only tells saves apart, and the next save
    numbers the draft afresh from there.
    """
    if isinstance(value, bool):
        return 0
    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 0


@dataclass
class Draft:
    """A scenario document plus the editor's bookkeeping."""

    id: str
    title: str
    created_at: str
    updated_at: str
    document: ScenarioDocument
    #: How many times the draft has been saved.  ``updated_at`` is stamped to
    #: the second, so two saves in one second share it; this tells every save
    #: apart, which is what lets the editor refuse a form rendered from an
    #: older copy of the draft (#2345).
    revision: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the on-disk representation."""
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "revision": self.revision,
            "document": self.document.to_yaml_dict(),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Draft":
        """Rebuild a draft from its on-disk representation."""
        document = ScenarioDocument.model_validate(raw.get("document") or {})
        return cls(
            id=str(raw.get("id") or new_object_id("draft")),
            title=str(raw.get("title") or document.title),
            created_at=str(raw.get("created_at") or utc_timestamp()),
            updated_at=str(raw.get("updated_at") or utc_timestamp()),
            document=document,
            revision=_revision(raw.get("revision")),
        )


class DraftStore:
    """A directory of draft YAML files.

    Args:
        root: Directory holding the drafts.  Created on first write.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_draft_dir()

    # -- paths ----------------------------------------------------------

    def path_for(self, draft_id: str) -> Path:
        """Return the file backing *draft_id*.

        Raises:
            ValueError: If *draft_id* is not a safe file-name fragment.  Draft
                ids arrive from the URL, so this is the boundary that keeps a
                request from reaching outside the store.
        """
        if not _DRAFT_ID_PATTERN.fullmatch(draft_id):
            raise ValueError(f"Invalid draft id: {draft_id!r}")
        return self.root / f"{draft_id}.yaml"

    # -- reads ----------------------------------------------------------

    def get(self, draft_id: str) -> Optional[Draft]:
        """Return the draft, or ``None`` when it does not exist.

        The draft's id is *draft_id*, the file's name, whatever id the file
        stores: a draft saves back to the file it was read from, and a stored
        id that differs (or is not a valid id at all) would otherwise send the
        save to another file, or fail it.

        Raises:
            ValueError: If the file cannot be read (no permission, not UTF-8,
                an I/O error), is not YAML, or is not a mapping with a
                ``document`` mapping (what :meth:`save` writes), so is not a
                draft (the drafts directory may hold other YAML; :meth:`list`
                skips such files).
        """
        path = self.path_for(draft_id)
        if not path.is_file():
            return None
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            # A ValueError for the same reason as below: one unreadable file
            # (a permission the server lacks, a binary file) is that file's
            # problem, not a 500 for the request that named it (#1747).
            raise ValueError(f"{path}: cannot be read ({exc})") from exc
        try:
            raw = load_yaml(text) or {}
        except yaml.YAMLError as exc:
            # A ValueError like the rest, so the editor answers a draft id
            # naming a broken file with "not found" rather than a 500.
            raise ValueError(f"{path}: not a draft ({exc})") from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("document"), dict):
            # Other YAML is mostly a mapping too (a config, notes): without a
            # document it is not a draft, so not the store's to show or delete.
            raise ValueError(f"{path}: not a draft")
        raw["id"] = draft_id
        return Draft.from_dict(raw)

    def list(self) -> builtins.list[Draft]:
        """Return every stored draft, most recently updated first.

        A file that is not a draft is skipped, and so is one that cannot be
        read -- with a warning, since that one may well be a draft the server
        lacks the permission to open -- so one bad file never hides the rest
        (#1747).  A file that repeats a key is skipped with a warning too: it
        is most likely a draft edited by hand, which would otherwise vanish
        from the list without a word (#2771), and so is one whose document
        fails validation (a typo'd key) or holds a value Python cannot build
        (a tag its value does not fit, #3112).
        """
        if not self.root.is_dir():
            return []
        drafts: list[Draft] = []
        for path in sorted(self.root.glob("*.yaml")):
            try:
                draft = self.get(path.stem)
            except (OSError, UnicodeDecodeError) as exc:
                # get() turns a failed read into a ValueError; is_file() and
                # anything below it can still raise for a file that vanishes
                # or turns unreadable mid-listing.
                logger.warning("Skipping %s: cannot be read (%s)", path, exc)
                continue
            except ValidationError as exc:
                # A document the models refuse -- a typo'd key, a value of the
                # wrong type -- is most likely a draft edited by hand, too.
                logger.warning("Skipping %s: not a valid document (%s)", path, exc)
                continue
            except (ValueError, yaml.YAMLError) as exc:
                cause = exc.__cause__
                if isinstance(
                    cause, (OSError, UnicodeDecodeError, DuplicateKeyError)
                ) or (
                    # A value Python cannot build (an impossible date, a tag
                    # its value does not fit): load_yaml chains the original
                    # error.  Other YAML errors (bad syntax, a tag PyYAML
                    # refuses itself) are skipped silently, as before.
                    isinstance(cause, yaml.YAMLError) and cause.__cause__ is not None
                ):
                    logger.warning("Skipping %s", exc)
                continue
            if draft is not None:
                drafts.append(draft)
        return sorted(drafts, key=lambda d: d.updated_at, reverse=True)

    # -- writes ---------------------------------------------------------

    def create(self, document: ScenarioDocument, title: str | None = None) -> Draft:
        """Store *document* as a new draft and return it."""
        stamp = utc_timestamp()
        draft = Draft(
            id=new_object_id("draft"),
            title=title or document.title,
            created_at=stamp,
            updated_at=stamp,
            document=document,
        )
        self._write(draft)
        return draft

    def save(self, draft: Draft) -> Draft:
        """Persist *draft*, stamping ``updated_at`` and bumping ``revision``."""
        draft.updated_at = utc_timestamp()
        draft.revision += 1
        draft.title = draft.document.title or draft.title
        self._write(draft)
        return draft

    def delete(self, draft_id: str) -> bool:
        """Remove a draft.  Returns whether anything was deleted.

        Raises:
            ValueError: If *draft_id* is not a valid id, or its file is not a
                draft (:meth:`get` refuses it): the drafts directory may hold
                other YAML, which is not the store's to delete.
        """
        if self.get(draft_id) is None:
            return False
        self.path_for(draft_id).unlink()
        return True

    def _write(self, draft: Draft) -> None:
        """Write *draft* whole or not at all.

        Written aside and renamed into place
        (:func:`~autoware_carla_scenario.atomic_file.write_text_atomically`),
        so a request reading the draft while another saves it -- the editor
        serves both at once -- never parses half a file.  The temporary name
        ends in ``.tmp``, not ``.yaml``, so :meth:`list` never mistakes it for
        a draft.

        Raises:
            OSError: If the drafts directory cannot be created or written to
                (no permission, a read-only file system, a full disk).  The
                stored draft, if any, is untouched, and the temporary file is
                removed.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        write_text_atomically(self.path_for(draft.id), dump_yaml(draft.to_dict()))
