"""A local cache of HD map repositories, filled by ``git``.

The cache is the point of the feature, not an optimisation: a map is edited,
previewed and swept over and over, and none of that should touch the network.
:meth:`GitMapCache.checkout` answers from disk whenever the files it was asked
for are already there; ``refresh=True`` is the one way to make it look again.

The one thing that *is* asked over the network before anything is fetched is
what a branch points at -- :meth:`GitMapCache.at_tip`, one ``ls-remote``.  That
turns every entry into a commit's, which is what makes an entry immutable:
without it a branch names a directory whose bytes change under a path that does
not, and everything downstream keyed on that path goes on believing the map it
read before.

Two details make this workable against a real HD map repository. **LFS is
skipped** (``GIT_LFS_SKIP_SMUDGE=1``) so a checkout materialises pointer files,
and only the patterns asked for are pulled -- the repository this was written
against keeps a 22 MB point cloud and a 466 MB ``.usdz`` beside a 2 MB ``.osm``.
And **blobs are fetched lazily** (``--filter=blob:none``) into a **sparse**
checkout, which is also what makes :meth:`GitMapCache.list_files` cheap enough
to browse a repository with.

The root is ``~/autoware_data/maps``, where Autoware's own ``demo_artifacts``
role downloads map datasets to, unpacked at their repository-relative paths.
That is not a coincidence to be tidied away: a machine that has run the Autoware
setup already has the map, and :meth:`GitMapCache.provisioned` finds it there --
for a source naming the repository that was unpacked there, and no other.
(:func:`~autoware_carla_scenario.maps.resolver.resolve_map` does not ask it for
a source that pins a commit: an unpacked copy records no revision.)
A map this cache cloned itself lands under ``.repos/`` in the same root.

One entry -- one repository at one commit -- serves every directory in it, and
the sparse checkout only ever **grows**: a directory, once checked out, stays on
disk for the life of the entry, so a :class:`CachedRepo` handed out for one map
of a repository keeps pointing at real files while another map of the same
repository is resolved.  The repository root (``path == ""``) is the pattern
``/*``, which checks the whole tree out.

Several processes share one root -- a sweep, a SLURM array, the editor beside a
run -- so every change to an entry is made holding its **lock file**
(``<entry>.lock`` beside it, ``flock``-ed) as well as a lock of this process's
threads.  An entry is born a sparse checkout of nothing, before it is renamed
into place, and directories are only ever added to it: the one command that
can take a directory away (``git sparse-checkout set``) is never run.
"""

from __future__ import annotations

import hashlib
import errno
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Sequence

from ..atomic_file import make_staging_dir, write_text_atomically
from ..git_env import git_environment
from .source import (
    MapSource,
    MapSourceError,
    looks_like_commit,
    redacted_url,
    url_cache_key,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AUTOWARE_DATA_DIR_ENV",
    "CACHE_ROOT_ENV",
    "CachedRepo",
    "GitMapCache",
    "MapCacheError",
    "checkout_files",
    "is_lfs_pointer",
    "map_root",
    "LISTED_SUFFIX",
    "TIP_SUFFIX",
]

#: Environment variable overriding where maps are kept, cloned or downloaded.
CACHE_ROOT_ENV = "AUTOWARE_CARLA_SCENARIO_MAP_CACHE"

#: Environment variable naming Autoware's data directory, whose ``maps``
#: subdirectory is where its ``demo_artifacts`` role downloads map datasets.
AUTOWARE_DATA_DIR_ENV = "AUTOWARE_DATA_DIR"

#: Autoware's own default for that directory.
DEFAULT_AUTOWARE_DATA_DIR = "~/autoware_data"

#: Repositories this cache cloned, kept apart from the downloaded map trees
#: that share the root.  Dot-prefixed so it does not read as a map.
REPOS_SUBDIR = ".repos"

#: Artefacts generated from a map -- an OpenDRIVE fetched from CARLA -- kept
#: out of both the downloaded trees and the git checkouts.
DERIVED_SUBDIR = ".derived"

#: Suffix of the note recording which commit a branch's map was last checked
#: out at -- one per map directory (:meth:`GitMapCache.tip_file`), and one per
#: ref for an abbreviation's expansion.  It sits *beside* that ref's cache
#: entry rather than inside it, because a resolve made while the remote was
#: unreachable clones under the branch's own name and replaces that directory
#: wholesale.
TIP_SUFFIX = ".tip.json"

#: Suffix of the note recording which commit a branch was last *listed* at
#: (:meth:`GitMapCache.remember_listed`).  Apart from :data:`TIP_SUFFIX`'s,
#: because a listing checks no map out: that note is what a resolve and
#: ``cached_map`` look a branch up through, and must name a commit whose map
#: is on disk (#2792).
LISTED_SUFFIX = ".listed.json"

#: How many times a sparse checkout is attempted while another git process
#: holds the entry's index or sparse-checkout file (``*.lock``), and the pause
#: before the first retry (doubled each time).
_LOCKED_ATTEMPTS = 5
_LOCKED_BACKOFF_SECONDS = 0.2

#: One lock per cache entry (by its path), held while that entry is cloned,
#: fetched or has its sparse checkout changed, so that two threads of one
#: process (the editor serves requests on several) neither race git's lock
#: files nor drop each other's directory from ``meta.json``.  Per entry, so
#: that a long LFS pull of one repository does not hold up a resolve from
#: another.  Another process is kept apart by the entry's lock file
#: (:data:`LOCK_SUFFIX`), always taken *after* this lock, so the two never
#: wait on each other in opposite orders.
_ENTRY_LOCKS: dict[str, threading.Lock] = {}
_ENTRY_LOCKS_GUARD = threading.Lock()

#: Suffix of the file beside an entry that processes ``flock`` while they
#: change it (#2058).  Beside rather than inside, because the entry itself
#: appears in one rename and the lock has to be held before it exists.
LOCK_SUFFIX = ".lock"

#: Lock files that could not be taken -- a read-only root, a filesystem with
#: no ``flock`` -- by path, so a cache used that way says so once.
_UNLOCKED: dict[str, int] = {}

#: The descriptors of the lock files this process has open (as keys), which a
#: child forked while one is held closes at once (:func:`_forget_locks`): an
#: ``flock`` belongs to the open file, which a fork shares, so the child
#: would otherwise hold the entry until it exits.  :data:`_FORK_GUARD` is
#: held while one is opened and registered, or unregistered and closed, and
#: across a fork, so a child never gets a descriptor that is not listed.
_HELD_LOCK_FDS: dict[int, int] = {}
_FORK_GUARD = threading.Lock()

#: Map directories found unpacked under the root for a repository not listed
#: as unpacked there, so the log says why each was passed over once.
_UNLISTED: dict[str, int] = {}

#: The repositories Autoware's ``demo_artifacts`` role unpacks under the map
#: root, which :meth:`GitMapCache.provisioned` takes a directory there to be
#: a copy of when the root names none itself (:data:`PROVISIONED_FROM`).
PROVISIONED_REPOSITORIES: tuple[str, ...] = (
    "https://huggingface.co/datasets/AutowareFoundation/carla-ue5-maps",
)

#: A file in the map root naming the repositories unpacked there, one URL per
#: line (blank lines and ``#`` comments ignored).  Where it exists, it
#: replaces :data:`PROVISIONED_REPOSITORIES`: a root holding another dataset
#: says which.
PROVISIONED_FROM = ".provisioned_from"

#: The sparse-checkout pattern of the repository root: every path.
_WHOLE_TREE = "/*"

#: How long a git call may take before it is abandoned.  A clone of a map
#: repository is seconds; anything approaching this is a hung transport.
_GIT_TIMEOUT_SECONDS = 600.0
_SLUG_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


class MapCacheError(RuntimeError):
    """A repository could not be cloned, updated or read."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


def map_root() -> Path:
    """Return the directory HD maps are kept in.

    ``$AUTOWARE_DATA_DIR/maps``, defaulting to ``~/autoware_data/maps`` exactly
    as Autoware's ``demo_artifacts`` role does, so that a map its setup already
    downloaded is a map this framework already has.
    :data:`CACHE_ROOT_ENV` overrides the whole path for a project that keeps its
    maps somewhere else.
    """
    configured = os.environ.get(CACHE_ROOT_ENV, "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    data_dir = (
        os.environ.get(AUTOWARE_DATA_DIR_ENV, "").strip() or DEFAULT_AUTOWARE_DATA_DIR
    )
    return (Path(data_dir).expanduser() / "maps").resolve()


@dataclass(frozen=True)
class _EntryMeta:
    """What an entry's ``meta.json`` records; ``None`` where it holds no value.

    The file is a JSON object of these five keys, which is all this module ever
    wrote to it: ``repo_url``, ``ref`` and ``commit`` strings, ``fetched_at`` a
    Unix time, and ``materialised`` the list of checked-out directories (``""``
    for the whole repository), or ``null`` when there are none.  An entry
    written before the checkout grew records a single directory as a string,
    which reads as a list of that one.
    """

    repo_url: Optional[str] = None
    ref: Optional[str] = None
    commit: Optional[str] = None
    fetched_at: Optional[float] = None
    materialised: tuple[str, ...] = ()


@dataclass(frozen=True)
class CachedRepo:
    """One cloned repository in the cache.

    Attributes:
        source: What was asked for.  Its ``path`` is not part of the identity:
            one clone serves every map directory in the repository.
        root: The cache entry holding the checkout.
        worktree: The sparse checkout itself.
        commit: The commit the checkout is at, or ``""`` when not recorded.
        materialised: Every repository-relative directory checked out in the
            entry, sorted; ``""`` stands for the whole repository, and the
            tuple is empty when nothing has been.  The checkout only grows, so
            each of them stays on disk.
    """

    source: MapSource
    root: Path
    worktree: Path
    commit: str = ""
    materialised: tuple[str, ...] = ()


def _nameable(path: str) -> bool:
    """Whether a tree path *path* is one a map source can name: UTF-8 (no
    U+FFFD from decoding it) and free of control characters (#4049)."""
    return not any(
        character == "\ufffd" or ord(character) < 0x20 or ord(character) == 0x7F
        for character in path
    )


class GitMapCache:
    """Clones map repositories into a local directory, and reuses them."""

    root: Path

    def __init__(self, root: Optional[Path] = None) -> None:
        """Store maps under *root*, defaulting to :func:`map_root`."""
        self.root = Path(root) if root is not None else map_root()

    # -- addressing -----------------------------------------------------

    def entry_dir(self, source: MapSource) -> Path:
        """Return the cache entry for *source*'s repository and ref.

        The slug is readable so that a person can find a map in the cache by
        eye; the digest after it is what actually keeps two repositories apart,
        since sanitising a URL is not injective.  The digest is of the URL
        without its password, or the http(s) user name that is a token
        (:func:`~...maps.source.url_cache_key`): the same repository reached
        with another token is the same entry.
        """
        identity = f"{url_cache_key(source.repo_url)}\n{source.ref}"
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
        slug = _SLUG_UNSAFE.sub("-", f"{source.repo_name}-{source.ref or 'HEAD'}")
        return self.root / REPOS_SUBDIR / f"{slug.strip('-').lower()}-{digest}"

    def derived_dir(self, source: MapSource) -> Path:
        """Return where artefacts generated from *source*'s map are kept.

        Keyed on the repository as well as the map's path inside it, the way
        :meth:`entry_dir` is: two repositories that both keep their map at
        ``map/`` must not share an OpenDRIVE, or the second is handed the
        first one's town.  The slug is for a person; the digest of the URL is
        what keeps repositories apart.

        The ref is deliberately *not* part of the key.  What lands here is read
        back out of CARLA (:func:`~...maps.opendrive.ensure_xodr`,
        ``ScenarioQueue._capture_opendrive``), so it is a function of the CARLA
        town the map was recorded on, not of the repository's revision.  Keying
        it on the commit would capture the town again every time a branch
        moves, and would split a map Autoware's setup unpacked (no commit) from
        the same map cloned here.  A stale file is replaced the way it always
        was, by fetching again with ``refresh``.
        """
        url = url_cache_key(source.repo_url)
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
        slug = _SLUG_UNSAFE.sub("-", source.repo_name).strip("-").lower() or "repo"
        return self.root / DERIVED_SUBDIR / f"{slug}-{digest}" / (source.path or "root")

    def provisioned(self, source: MapSource) -> Optional[Path]:
        """Return *source*'s map directory if it is already on disk, unpacked.

        A downloader that keeps repository-relative paths -- ``hf download
        --local-dir``, which is what Autoware's setup runs -- leaves a map at
        exactly ``<root>/<path>``.  Finding one there means no git command runs
        and the ref is not consulted: what the machine has is what gets used.

        Only for a source naming a repository that was unpacked there: the
        directory records no origin, and any repository can have a map at
        the same path (#2058).  Those are the ones :data:`PROVISIONED_FROM`
        lists in the root, or, without that file,
        :data:`PROVISIONED_REPOSITORIES`, the dataset Autoware's setup
        downloads.
        """
        if not source.path:
            return None
        if not self._is_provisioned_repository(source.repo_url):
            self._note_unlisted(source)
            return None
        directory = self.root / source.path
        if directory.is_file():
            directory = directory.parent
        if not directory.is_dir():
            return None
        return directory if any(True for _ in directory.glob("*.osm")) else None

    def _note_unlisted(self, source: MapSource) -> None:
        """Say, once, that a map unpacked at *source*'s path is not its map.

        A person who unpacked a dataset under the root and sees it cloned
        again is told what to add to :data:`PROVISIONED_FROM`.  Looking
        never fails the resolve: a path that cannot be looked at is simply
        not reported.
        """
        directory = self.root / source.path
        key = str(directory)
        if key in _UNLISTED:
            return
        try:
            if directory.is_file():
                directory = directory.parent
            found = directory.is_dir() and any(True for _ in directory.glob("*.osm"))
        except (OSError, RuntimeError):
            return
        if not found:
            return
        _UNLISTED[key] = 1
        logger.info(
            "Not using the map unpacked at %s for %s: that repository is not "
            "listed as unpacked under %s (add it to %s there if it is)",
            key,
            source.redacted_uri,
            str(self.root),
            PROVISIONED_FROM,
        )

    def _is_provisioned_repository(self, repo_url: str) -> bool:
        """Whether *repo_url* is a repository unpacked under the root."""
        origins: list[str] = list(PROVISIONED_REPOSITORIES)
        try:
            raw = (self.root / PROVISIONED_FROM).read_text(encoding="utf-8")
        except OSError:
            raw = ""
        else:
            origins = []
            for line in raw.splitlines():
                text = line.split("#", 1)[0].strip()
                if text:
                    origins.append(text)
        wanted = _repository_key(repo_url)
        return any(_repository_key(origin) == wanted for origin in origins)

    def tip_file(self, source: MapSource) -> Path:
        """Return where the note of the commit *source*'s map was last
        checked out at is kept.

        One note per ref *and map directory* (``source.path``): a sparse
        checkout holds only the directories resolved in it, so the commit
        one map of a branch was checked out at says nothing about another
        map of it -- resolving ``#maps/U`` after the branch moved must not
        send an offline ``#maps/T`` to a commit with no ``maps/T`` on disk
        (#2792).  Named ``<entry>.<digest of the path><TIP_SUFFIX>``,
        beside the entry.
        """
        entry = self.entry_dir(source)
        digest = hashlib.sha256(source.path.encode("utf-8")).hexdigest()[:10]
        return entry.parent / f"{entry.name}.{digest}{TIP_SUFFIX}"

    def _ref_tip_file(self, source: MapSource) -> Path:
        """Where *source*'s per-ref note is kept: an abbreviation's expansion,
        or the note of a cache written before notes were per map directory."""
        entry = self.entry_dir(source)
        return entry.parent / f"{entry.name}{TIP_SUFFIX}"

    def at_tip(self, source: MapSource) -> MapSource:
        """Return *source* pinned to the commit its ref names on the remote now.

        A branch is not a revision, and a cache entry named after one is a
        directory whose contents change under it.  Asking the remote what the
        branch points at *before* anything is fetched turns the rest of the
        resolve into the pinned case: the entry is named after a commit, so it
        is immutable, and anything downstream keyed on the file paths inside it
        -- the editor's parsed-map cache, most of all -- sees a new path when
        the branch moves rather than the same path with different bytes.

        This is the one place the resolver touches the network without being
        asked to fetch, so it fails soft: a machine with no route to the remote
        gets the commit the ref was last *materialised* at (:meth:`last_tip`),
        or the source back unchanged, and carries on with whatever it cached,
        which is what it would have done before.

        Asking records nothing for a branch (#2792): the commit the remote
        names may never be cloned -- the clone fails, or the caller only lists
        the repository -- and a note naming it would send the next offline
        resolve, and :func:`~...maps.resolver.cached_map`, to a commit this
        machine does not have.  The resolver records it with
        :meth:`remember_tip` once that commit's map is checked out.

        A ref the remote has no branch or tag of, but that is spelled like an
        abbreviated commit hash, is expanded to the full one
        (:meth:`_expand_commit`), and that *is* remembered at once, so it
        resolves offline afterwards too.

        An expansion is remembered for good, and used from then on without
        asking the remote again: unlike a branch's, the commit an abbreviation
        names never moves, and expanding one fetches every commit of the
        remote -- once per resolve of a sweep over it would be one fetch per
        case.

        Raises:
            MapCacheError: If the ref is an abbreviated hash that matches no
                commit of the remote's branches and tags, or more than one.
        """
        return self._at_tip(source, False)

    def listing_tip(self, source: MapSource) -> MapSource:
        """:meth:`at_tip` for browsing *source*'s repository.

        The same question, asked the same way, and as with :meth:`at_tip`
        nothing is recorded for a branch: what a listing clones is the
        repository's commit and tree objects, with no map checked out, so it
        must not move the note a resolve falls back on (#2792).  Offline it
        falls back to the commit the ref was last listed or resolved at
        (:meth:`remember_listed`, which a resolve writes too), whose commit
        and tree objects are on disk.
        """
        return self._at_tip(source, True)

    def _at_tip(self, source: MapSource, listing: bool) -> MapSource:
        """:meth:`at_tip`, or with *listing* :meth:`listing_tip`."""
        if source.pinned:
            return source
        expanded = self._expanded_tip(source)
        if expanded:
            return source.at(expanded)
        ref = source.ref or "HEAD"
        try:
            # `<ref>^{}` as well: ls-remote lists an annotated tag's peeled
            # line only when a pattern names it.  `--` ends the options before
            # the URL; ls-remote stops parsing them at the URL, so the
            # patterns after it are never read as options either (#1848).
            listing_text = self._git(
                None,
                "ls-remote",
                "--",
                source.repo_url,
                ref,
                ref + "^{}",
                capture=True,
            )
        except MapCacheError:
            # Falling back to the *note* rather than to the branch: the entry
            # this cache holds is named after the commit the ref last resolved
            # to, so handing the branch back would look under a name nothing
            # was ever filed under and re-clone from a remote that is not
            # answering.
            remembered = self._last_listed(source) if listing else self.last_tip(source)
            logger.warning(
                "Could not ask %s which commit %s is at; using %s.",
                redacted_url(source.repo_url),
                ref,
                f"the cached {remembered[:10]}" if remembered else "what is cached",
            )
            return source.at(remembered) if remembered else source
        commit = _exact_tip(listing_text, ref)
        expansion = False
        if not commit and source.ref and looks_like_commit(source.ref):
            # No branch or tag of that name: the commit it abbreviates.
            commit = self._expand_commit(source)
            expansion = True
        at_commit = source.at(commit) if commit else source
        if not at_commit.pinned:
            logger.warning("%s names no ref in %s.", ref, redacted_url(source.repo_url))
            return source
        if expansion:
            # The commit an abbreviation names never moves, so it is recorded
            # now: whether or not it is ever cloned, it is the commit meant.
            try:
                self._write_tip(self._ref_tip_file(source), source, at_commit.ref, True)
            except OSError as exc:
                # A root this process cannot write (another user's, read-only)
                # still serves what it holds: without the note the commit is
                # asked for again next time, as it was before notes existed.
                logger.warning(
                    "Could not record which commit %s of %s is at in %s (%s); "
                    "using it without the note.",
                    ref,
                    redacted_url(source.repo_url),
                    self._ref_tip_file(source),
                    exc,
                )
        return at_commit

    def remember_tip(self, source: MapSource, commit: str) -> None:
        """Write the note that *source*'s map is checked out at *commit*.

        The note :meth:`last_tip` reads back, which :meth:`at_tip` falls back
        on when the remote does not answer and
        :func:`~...maps.resolver.cached_map` looks a branch up through.  It is
        per ref and map directory (:meth:`tip_file`), and the resolver writes
        it once a resolve has *commit*'s map checked out (#2792), so it only
        ever names a commit whose entry holds that map.  It is never an
        abbreviation's expansion, which is noted per ref by :meth:`at_tip`.
        A note that already records *commit* is left as it is.  *commit* is
        not checked: a note that names no commit is written, and
        :meth:`last_tip` ignores it.

        Written in one rename (:func:`_write_atomically`), so a reader --
        another process, :func:`~...maps.resolver.cached_map` on an editor
        thread -- sees the old note or the new one, whole.

        Raises:
            OSError: If the note cannot be written.
        """
        if commit and self._read_note(self.tip_file(source), source) == commit:
            return
        self._write_tip(self.tip_file(source), source, commit, False)

    def listed_file(self, source: MapSource) -> Path:
        """Return where the commit *source*'s ref was last listed at is noted."""
        entry = self.entry_dir(source)
        return entry.parent / f"{entry.name}{LISTED_SUFFIX}"

    def remember_listed(self, source: MapSource, commit: str) -> None:
        """Note that *source*'s repository was listed at *commit*.

        :func:`~...maps.catalogue.list_maps` writes it once the listing at
        *commit* succeeded, so an offline listing finds that commit's entry
        again (:meth:`listing_tip`).  Kept apart from :meth:`remember_tip`'s
        note: a listing checks no map out, so it must not decide where a
        resolve, or :func:`~...maps.resolver.cached_map`, looks (#2792).

        The resolver writes it too, for the commit it checked a map out at.
        A note that already records *commit* is left as it is, as
        :meth:`remember_tip` leaves its own.

        Raises:
            OSError: If the note cannot be written.
        """
        if commit and self._read_note(self.listed_file(source), source) == commit:
            return
        self._write_tip(self.listed_file(source), source, commit, False)

    def _last_listed(self, source: MapSource) -> str:
        """The commit *source*'s ref was last listed or resolved at, or ``""``.

        Failing a listing note, the per-ref note an older cache wrote, if
        that commit's entry was cloned: a listing needs its trees only.
        """
        listed = self._read_note(self.listed_file(source), source)
        if listed:
            return listed
        tip = self.last_tip(source)
        if tip:
            return tip
        old = self._read_note(self._ref_tip_file(source), source)
        if old and self.peek(source.at(old)) is not None:
            return old
        return ""

    def _expanded_tip(self, source: MapSource) -> str:
        """The commit *source*'s abbreviated ref was expanded to, or ``""``.

        Only a note :meth:`at_tip` wrote when it expanded the abbreviation
        counts -- not one recording where a branch spelled like a hash
        (``cafe``) pointed, which moves -- and only a commit that does
        begin with the abbreviation.
        """
        if not source.ref or not looks_like_commit(source.ref):
            return ""
        path = self._ref_tip_file(source)
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return ""
        if _json_field(raw, "expanded") != "True":
            return ""
        commit = self._read_note(path, source)
        return commit if commit.startswith(source.ref.lower()) else ""

    def _write_tip(
        self, path: Path, source: MapSource, commit: str, expanded: bool
    ) -> None:
        """Write a ref-to-commit note of *source* at *path*; *expanded* for an
        abbreviation."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fields: list[tuple[str, str]] = [
            ("repo_url", json.dumps(redacted_url(source.repo_url))),
            ("ref", json.dumps(source.ref)),
            ("commit", json.dumps(commit)),
            ("resolved_at", json.dumps(time.time())),
        ]
        if expanded:
            fields.append(("expanded", "true"))
        _write_atomically(path, _json_object(fields))

    def _expand_commit(self, source: MapSource) -> str:
        """Return the full commit hash *source*'s abbreviated ref names.

        A remote serves no object by an abbreviation, so the commits of every
        branch and tag are fetched -- commits only (``--filter=tree:0``)
        where the server can filter -- into a scratch repository beside the
        entries, the abbreviation is looked up among them, and the scratch
        repository is removed.  A commit only reachable from elsewhere (a
        pull request's ref) is not found; its full hash is.

        Raises:
            MapCacheError: If no commit, or more than one, starts with it.
        """
        prefix = source.ref.lower()
        where = redacted_url(source.repo_url)
        parent = self.root / REPOS_SUBDIR
        parent.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix=".expand.", dir=str(parent)))
        try:
            self._git(scratch, "init", "--quiet", "--bare", ".")
            self._git(scratch, "remote", "add", "--", "origin", source.repo_url)
            self._git(scratch, "config", "remote.origin.promisor", "true")
            self._git(scratch, "config", "remote.origin.partialclonefilter", "tree:0")
            # No maintenance after the fetch: git >= 2.47 runs it detached,
            # and it would write into the scratch repository while it is
            # being removed, leaving it behind.
            self._git(scratch, "config", "maintenance.auto", "false")
            self._git(scratch, "config", "gc.auto", "0")
            self._git(
                scratch,
                "fetch",
                "--quiet",
                "--filter=tree:0",
                "--no-tags",
                "--",
                "origin",
                "+refs/heads/*:refs/heads/*",
                "+refs/tags/*:refs/tags/*",
            )
            try:
                listed = self._git(
                    scratch, "rev-parse", f"--disambiguate={prefix}", capture=True
                )
            except MapCacheError:
                listed = ""
            commits: list[str] = []
            for name in listed.split():
                kind = self._git(scratch, "cat-file", "-t", name, capture=True)
                if kind.strip() == "commit":
                    commits.append(name.strip().lower())
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        if not commits:
            raise MapCacheError(
                f"{source.ref} names no branch, tag or commit in {where}. An "
                "abbreviated commit hash is looked up among the commits of its "
                "branches and tags; write the full 40-character hash for any "
                "other."
            )
        if len(commits) > 1:
            raise MapCacheError(
                f"{source.ref} is ambiguous in {where}: it abbreviates "
                f"{', '.join(sorted(commits))}. Write more of the hash, or all "
                "40 characters."
            )
        logger.info("%s in %s is commit %s", source.ref, where, commits[0])
        return commits[0]

    def last_tip(self, source: MapSource) -> str:
        """Return the commit *source*'s map was last checked out at, or ``""``.

        That is the commit of the last resolve that checked the map in
        *source*'s directory out at that ref (:meth:`remember_tip`).  Without
        such a note, the per-ref note -- an abbreviation's expansion, or one
        a cache written before notes were per map directory -- answers, but
        only when that commit's entry has the directory checked out: an older
        version noted a branch's commit before cloning it, and for any map
        of the repository.  Empty for a pinned source, which is already the
        commit, and for a ref this cache has never resolved there.
        """
        commit = self._read_note(self.tip_file(source), source)
        if commit:
            return commit
        old = self._read_note(self._ref_tip_file(source), source)
        if not old:
            return ""
        cached = self.peek(source.at(old))
        if cached is None:
            return ""
        if "" in cached.materialised or source.path in cached.materialised:
            return old
        return ""

    @staticmethod
    def _read_note(path: Path, source: MapSource) -> str:
        """The commit the note at *path* records for *source*, or ``""``.

        ``""`` for a pinned source, a missing note and a note naming no
        commit.
        """
        if source.pinned:
            return ""
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return ""
        commit = ""
        field = _json_field(raw, "commit")
        if field is not None:
            commit = field
        try:
            if not source.at(commit).pinned:
                return ""
        except MapSourceError:
            # A note that is not a ref at all (#1848) is as good as none.
            return ""
        return commit

    # -- reading --------------------------------------------------------

    def peek(self, source: MapSource) -> Optional[CachedRepo]:
        """Return the cache entry for *source* if it has been cloned."""
        entry = self.entry_dir(source)
        worktree = entry / "repo"
        if not (worktree / ".git").exists():
            return None
        meta = self._read_meta(entry)
        return CachedRepo(
            source=source,
            root=entry,
            worktree=worktree,
            commit=meta.commit or "",
            materialised=meta.materialised,
        )

    def list_files(self, source: MapSource, *, refresh: bool = False) -> list[str]:
        """Return every file path in *source*'s repository, at its ref.

        Reads the tree rather than the working directory, so it sees the whole
        repository without materialising any of it -- which is what makes
        browsing a repository cost one clone of its commit and tree objects.

        The paths are read NUL-separated (``-z``): line by line, git quotes a
        path holding a non-ASCII byte, a ``"``, a ``\\`` or a control character
        (``core.quotePath``), and the map under it was not listed (#4049).
        Left out, as they were when quoted: a path that is not UTF-8 (decoded,
        it names no file) and one holding a control character, which no
        :class:`~.source.MapSource` can name.
        """
        repo = self.checkout(source, materialise=False, refresh=refresh)
        out = self._git(
            repo.worktree,
            "ls-tree",
            "-r",
            "-z",
            "--name-only",
            "HEAD",
            capture=True,
        )
        return [path for path in out.split("\0") if path and _nameable(path)]

    # -- writing --------------------------------------------------------

    def checkout(
        self,
        source: MapSource,
        *,
        include: Optional[Sequence[str]] = None,
        materialise: bool = True,
        refresh: bool = False,
    ) -> CachedRepo:
        """Return *source*'s repository on disk, cloning it if needed.

        Args:
            source: The repository and ref to have locally.
            include: Gitignore-style patterns, relative to the repository root,
                whose LFS content is needed.  Everything else stays a pointer.
                ``None`` (the default) and an empty sequence both mean none.
            materialise: Check the files out.  Left off, only the commit and
                tree objects are needed, which is enough to list what it holds.
            refresh: Fetch the ref again even when the cache already has it.

        Raises:
            MapCacheError: If git is unavailable, or the clone or fetch failed.
        """
        # Held from the first look to the last write: another thread or
        # process cloning, fetching or checking out the same entry finishes
        # first, and what it left is what is looked at (#2058).
        with _EntryLock(self.entry_dir(source)):
            cached = self.peek(source)
            if cached is None:
                cached = self._clone(source)
            elif refresh:
                self._fetch(cached)
                # Re-read: the fetch moved the checkout, and `cached` still
                # describes the commit it was at before.
                cached = self.peek(source) or cached

            if materialise:
                cached = self._materialise(cached, include=include, refresh=refresh)
            return cached

    def checkout_files(self, worktree: Path, paths: Sequence[str]) -> None:
        """Check the files *paths* of the cached *worktree* out, with their
        LFS content.

        For what a map's directory does not hold but a use of it needs: the
        pack around a content pack's Autoware map (its ``carla-pack.json``
        and ``Content/Config/roadgen_asset.json``) and its point cloud map,
        which only a sight distance or ``driver.actor_occlusion`` reads
        (:func:`~autoware_carla_scenario.route.sight.pack_background`).  Like
        :meth:`_materialise`, the sparse checkout only grows, and
        ``meta.json`` records the files checked out.

        Args:
            worktree: A checkout of this cache (``<entry>/repo``).
            paths: Files, relative to the repository root.

        Raises:
            MapCacheError: If git or git-lfs fails.
        """
        wanted = [path for path in paths if path]
        if not wanted:
            return
        entry = worktree.parent
        with _EntryLock(entry):
            self._check_out(
                entry,
                worktree,
                [path for path in wanted if not (worktree / path).exists()],
                ["/" + _literal_pattern(path) for path in wanted],
                f"{', '.join(wanted)} in {worktree} hold git-lfs pointers",
                restore=wanted,
            )

    # -- git ------------------------------------------------------------

    def _clone(self, source: MapSource) -> CachedRepo:
        """Clone *source* into a staging directory and move it into place."""
        entry = self.entry_dir(source)
        entry.parent.mkdir(parents=True, exist_ok=True)
        # Not mkdtemp: its 0700 would become the entry's, which the other
        # users of a shared map root could then not open (#4199).
        staging = make_staging_dir(entry.parent, f".{entry.name}.")
        worktree = staging / "repo"
        try:
            if source.ref:
                self._fetch_ref(worktree, source.repo_url, source.ref)
            else:
                self._git(
                    None,
                    "clone",
                    "--filter=blob:none",
                    "--no-checkout",
                    "--depth",
                    "1",
                    "--",
                    source.repo_url,
                    str(worktree),
                )
                self._sparse_nothing(worktree)

            commit = self._git(worktree, "rev-parse", "HEAD", capture=True).strip()
            self._write_meta(staging, source, commit)
            # The entry lock is held, so whatever is at the entry's name but
            # holds no repository -- a checkout someone deleted, a clone
            # interrupted by a full disk -- is no other resolve's work: it is
            # moved aside, or the rename below could never succeed (#2541).
            _discard_stale_entry(entry, source)
            try:
                staging.replace(entry)
            except OSError:
                # Another process cloned the same repository while we did; its
                # copy is as good as ours, so keep whichever landed first.
                if not (entry / "repo" / ".git").exists():
                    raise
                logger.debug(
                    "Discarding a concurrent clone of %s", redacted_url(source.repo_url)
                )
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        cached = self.peek(source)
        if cached is None:
            raise MapCacheError(f"Could not clone {redacted_url(source.repo_url)}.")
        logger.info(
            "Cloned %s@%s into %s",
            redacted_url(source.repo_url),
            source.ref or "HEAD",
            cached.root,
        )
        return cached

    def _fetch_ref(self, worktree: Path, repo_url: str, ref: str) -> None:
        """Create a repository at *worktree* holding exactly *ref*.

        Fetching a named ref into an empty repository, rather than cloning with
        ``--branch``, is what lets a map be pinned: ``--branch`` takes a branch
        or a tag and refuses a commit hash, and a commit hash is the only ref
        that fixes what a scenario runs against.  One fetch of one ref also
        transfers less than a clone does, so the pinned path is the cheap one.
        """
        worktree.mkdir(parents=True, exist_ok=True)
        self._git(worktree, "init", "--quiet", ".")
        # `--` before every user-supplied argument: one beginning with '-'
        # would otherwise be read as an option (#1848).
        self._git(worktree, "remote", "add", "--", "origin", repo_url)
        # What `clone --filter` would have configured for us.  Without it git
        # does not know the missing blobs can be fetched on demand.
        self._git(worktree, "config", "remote.origin.promisor", "true")
        self._git(worktree, "config", "remote.origin.partialclonefilter", "blob:none")
        self._git(
            worktree,
            "fetch",
            "--depth",
            "1",
            "--filter=blob:none",
            "--",
            "origin",
            ref,
        )
        # Before the checkout, so it checks nothing out (and fetches no blob).
        self._sparse_nothing(worktree)
        self._git(worktree, "checkout", "--detach", "FETCH_HEAD")

    def _sparse_nothing(self, worktree: Path) -> None:
        """Make the repository at *worktree* a sparse checkout of nothing.

        Run in the staging directory, before the entry is renamed into place:
        every directory is then *added* to the checkout, and ``set`` -- which
        replaces the patterns, and deletes every directory another resolve
        checked out -- never runs on an entry this framework uses (#2058).

        Written directly -- an empty ``info/sparse-checkout``, then
        ``core.sparseCheckout`` on and cone mode off -- rather than with
        ``git sparse-checkout set --no-cone``, whose ``--no-cone`` git 2.34
        (Ubuntu 22.04's) does not take, and which with no pattern checks the
        top-level files out.  Every git from 2.27 reads it the same way; the
        files leave the working tree with the next command that updates it
        (a ``checkout``, or ``add``).

        The two settings go where ``git sparse-checkout`` itself reads them:
        the worktree's own configuration (``config --worktree``), which is
        where it keeps them once worktree configuration is on (``disable``
        turns it on, and an entry an older version made with ``set`` has it
        on), and otherwise the repository's.  With linked worktrees and
        worktree configuration off, ``--worktree`` is refused; there is no
        ``config.worktree`` to override anything then, so the repository's
        configuration is written instead.
        """
        git_dir = worktree / ".git"
        if not git_dir.is_dir():
            # Nothing was cloned; what comes next says so, and no `.git`
            # made here should make it look as if something had been.
            return
        info = git_dir / "info"
        info.mkdir(exist_ok=True)
        _write_atomically(info / "sparse-checkout", "")
        for key, value in (
            ("core.sparseCheckoutCone", "false"),
            ("core.sparseCheckout", "true"),
        ):
            try:
                self._git(worktree, "config", "--worktree", key, value)
            except MapCacheError:
                # Linked worktrees, and no worktree configuration to win.
                self._git(worktree, "config", key, value)

    def _fetch(self, cached: CachedRepo) -> None:
        """Update an existing checkout to the tip of its ref.

        A pinned source has no tip to move to, so refreshing one re-checks that
        the checkout is the commit it claims rather than fetching again.

        The sparse checkout carries over to the new commit, so the directories
        it holds are still recorded as checked out.
        """
        source = cached.source
        if source.pinned and cached.commit == source.ref:
            return
        ref = source.ref or "HEAD"
        # The URL as written now: a token in it may have been replaced since
        # the entry was cloned, and the entry is keyed without it.
        self._git(cached.worktree, "remote", "set-url", "--", "origin", source.repo_url)
        self._git(cached.worktree, "fetch", "--depth", "1", "--", "origin", ref)
        self._git(cached.worktree, "checkout", "--detach", "FETCH_HEAD")
        commit = self._git(cached.worktree, "rev-parse", "HEAD", capture=True).strip()
        self._write_meta(cached.root, source, commit)
        if cached.materialised:
            self._write_entry_meta(
                cached.root,
                replace(self._read_meta(cached.root), materialised=cached.materialised),
            )
        logger.info(
            "Refreshed %s@%s to %s", redacted_url(source.repo_url), ref, commit[:10]
        )

    def _materialise(
        self, cached: CachedRepo, *, include: Optional[Sequence[str]], refresh: bool
    ) -> CachedRepo:
        """Check out *source*'s directory and pull the LFS content asked for.

        The sparse checkout only grows: every directory is ``add``-ed, as a
        pattern anchored at the repository root (:func:`_sparse_pattern`),
        and the root (``""``) is the pattern ``/*``, which checks the whole
        tree out.  A directory checked out for one map therefore stays on
        disk while another map of the same repository is resolved, and the
        entry's ``meta.json`` records all of them.

        ``set`` -- the one command that drops directories -- is never run.
        Whether the checkout is sparse yet is read from git, not from
        ``meta.json``, so a lost record never makes it start over.  The
        record only decides whether anything has to run at all.  An entry
        this version cloned is a sparse checkout from birth
        (:meth:`_sparse_nothing`); one an older version left without is made
        one here, under the entry's lock, which :meth:`checkout` holds
        around this, and the directory is then added to it like any other.

        Nothing runs when the directory is already checked out and its content
        is real rather than pointers.  That matters because this is on the
        path of every resolve -- every Download click, every sweep, every run
        -- and ``git checkout`` re-stats the whole index each time it is
        called, for a working tree that has not moved.

        Returns:
            *cached*, with what is now checked out.
        """
        source = cached.source
        path = source.path
        worktree = cached.worktree
        wanted: list[str] = []
        if include is not None:
            wanted = [pattern for pattern in include if pattern]

        # Re-read rather than trust *cached*: another thread or process may
        # have checked a directory out since it was peeked.
        done = self._read_meta(cached.root).materialised
        whole = "" in done
        present = (whole or path in done) and (worktree / path).exists()
        if not refresh and present:
            if not wanted or self._content_present(worktree, wanted):
                return replace(cached, materialised=done)

        materialised = self._check_out(
            cached.root,
            worktree,
            [path],
            wanted,
            f"{source.redacted_uri} holds git-lfs pointers in place of its map files",
        )
        return replace(cached, materialised=materialised)

    def _check_out(
        self,
        entry: Path,
        worktree: Path,
        paths: Sequence[str],
        lfs: Sequence[str],
        what: str,
        restore: Optional[Sequence[str]] = None,
    ) -> tuple[str, ...]:
        """Add *paths* (repository-relative) to the sparse checkout of the
        entry's *worktree* and check them out, restore what differs from
        ``HEAD`` under *restore* (*paths* when ``None``,
        :meth:`_restore_changed`), pull the LFS content of the patterns *lfs*
        that is still pointers, and record *paths* in the entry's
        ``meta.json``.  Under the entry's lock.

        *what* says, for :meth:`_require_lfs`, which pointers git-lfs is
        missing for.

        Returns:
            Every path now recorded as checked out.
        """
        if paths:
            if not self._is_sparse(worktree):
                self._sparse_nothing(worktree)
            # A path may begin with '-' (a directory may be named so); `--`
            # keeps it a pattern (#1848).
            self._git_waiting(
                worktree,
                "sparse-checkout",
                "add",
                "--",
                *[_sparse_pattern(path) for path in paths],
            )
            self._git_waiting(worktree, "checkout")
        # Neither command above rewrites a file already on disk, so one a
        # failed checkout left half written would be served from here on
        # (#4244).  Before the LFS pull: a file restored to its pointer is
        # then pulled again.
        self._restore_changed(worktree, paths if restore is None else restore)

        # Only for content that is still a pointer, refreshed or not: a fetch
        # that changed a file leaves it a pointer again, and one it did not
        # change has nothing to pull -- nor does a repository with no LFS.
        if lfs and not self._content_present(worktree, lfs):
            self._require_lfs(worktree, what)
            self._git(worktree, "lfs", "pull", f"--include={_lfs_include(lfs)}")
        # Re-read again: what was recorded is still checked out, whoever
        # recorded it, since nothing here takes a directory away.
        recorded = self._read_meta(entry)
        materialised = _sorted_paths(list(recorded.materialised) + list(paths))
        if paths:
            self._write_entry_meta(entry, replace(recorded, materialised=materialised))
        return materialised

    def _restore_changed(self, worktree: Path, paths: Sequence[str]) -> None:
        """Check the files under *paths* that differ from ``HEAD`` out again.

        ``git sparse-checkout add`` and ``git checkout`` keep a file already
        on disk at a path they bring into the checkout, so one a checkout
        left half written -- a full disk, Ctrl-C, an OOM kill -- or that
        someone edited or deleted in the cache stays as it is (#4244).  Only
        *paths* are looked at, and a clean checkout costs one ``git diff``,
        which reads no file whose stat git already has.

        Pulled LFS content reads as unchanged: git-lfs checks content out
        only with its filter configured, whose ``clean`` turns the content
        back into the pointer ``HEAD`` holds.  A file that still differs and
        is LFS content of the size its pointer names is kept all the same,
        should the filter have gone since, rather than put back to a pointer
        that pull would then refuse to replace.  Anything else -- a truncated
        pull among it -- is restored, and :meth:`_check_out` pulls it again.
        """
        if not paths:
            return
        # Literal: a directory may be named `Town[1]` or `T*` (#2233).
        specs = [":(literal)" + path if path else "." for path in paths]
        out = self._git(
            worktree,
            "diff",
            "--no-renames",
            "--no-ext-diff",
            "--name-only",
            "-z",
            "HEAD",
            "--",
            *specs,
            capture=True,
        )
        changed = [
            path
            for path in out.split("\0")
            if path and not self._pulled_content(worktree, path)
        ]
        if not changed:
            return
        logger.info(
            "Restoring %d file(s) in %s that differ from the commit: %s",
            len(changed),
            worktree,
            ", ".join(changed[:5]) + (", ..." if len(changed) > 5 else ""),
        )
        self._git_waiting(
            worktree,
            "checkout",
            "HEAD",
            "--",
            *[":(literal)" + path for path in changed],
        )

    def _pulled_content(self, worktree: Path, path: str) -> bool:
        """Whether *path* holds LFS content of the size its pointer at
        ``HEAD`` names, rather than the pointer or other bytes."""
        file = worktree / path
        if not file.is_file() or is_lfs_pointer(file):
            return False
        blob = f"HEAD:{path}"
        try:
            # The size first: a pointer is a few hundred bytes, and the blob
            # of a big file that is not one need not be read to say so.
            if int(self._git(worktree, "cat-file", "-s", blob, capture=True)) > 1024:
                return False
            pointer = self._git(worktree, "cat-file", "blob", blob, capture=True)
        except (MapCacheError, ValueError):
            return False
        if not pointer.startswith(_LFS_POINTER_PREFIX.decode()):
            return False
        size = re.search(r"^size (\d+)$", pointer, re.MULTILINE)
        return size is not None and file.stat().st_size == int(size.group(1))

    def _is_sparse(self, worktree: Path) -> bool:
        """Whether the checkout at *worktree* has sparse checkout turned on."""
        try:
            value = self._git(
                worktree, "config", "--bool", "core.sparseCheckout", capture=True
            )
        except MapCacheError:
            # `git config` exits 1 for a key that is not set.
            return False
        return value.strip() == "true"

    def _git_waiting(self, worktree: Path, *args: str) -> None:
        """Run one git command in *worktree*, waiting out another git process.

        The entry's lock keeps this framework's own processes apart, but not
        one on a host whose filesystem has no ``flock``, nor a person's
        ``git`` in the checkout: either holds the index, the sparse-checkout
        file or ``config.worktree`` while it runs, and git refuses to touch
        them then.  The checkout only grows, so going after it is safe.
        """
        delay = _LOCKED_BACKOFF_SECONDS
        for attempt in range(_LOCKED_ATTEMPTS):
            try:
                self._git(worktree, *args)
                return
            except MapCacheError as exc:
                if attempt + 1 >= _LOCKED_ATTEMPTS or not _git_locked(
                    worktree, str(exc)
                ):
                    raise
            time.sleep(delay)
            delay *= 2

    def _require_lfs(self, worktree: Path, what: str) -> None:
        """Say plainly that git-lfs is missing, if it is, for the pointers
        *what* names (``<what>, and git-lfs is not installed ...``).

        Without it ``git lfs pull`` fails with git's "not a git command" and a
        list of commands it might have meant.

        Raises:
            MapCacheError: If ``git lfs`` does not run.
        """
        try:
            self._git(worktree, "lfs", "version", capture=True)
        except MapCacheError as exc:
            raise MapCacheError(
                f"{what}, and git-lfs is not installed (or not on PATH) to "
                "fetch them: install git-lfs (https://git-lfs.com)."
            ) from exc

    @staticmethod
    def _content_present(worktree: Path, wanted: Sequence[str]) -> bool:
        """Whether every matched file holds real content rather than a pointer.

        *wanted* are gitignore-style patterns, read as git-lfs reads them: a
        ``\\`` escapes the character after it (:func:`_literal_pattern`), so
        a map directory named ``Town[1]`` is looked for as itself rather than
        as a character class that matches nothing, which would report its
        pointers present and skip the pull (#2233).  A leading ``/`` anchors
        a pattern at the repository root, as it does for git-lfs (#3486).
        """
        return all(
            not is_lfs_pointer(path)
            for pattern in wanted
            for path in worktree.glob(_glob_pattern(pattern.lstrip("/")))
        )

    def _git(self, cwd: Optional[Path], *args: str, capture: bool = False) -> str:
        """Run one git command, with LFS smudging off.

        Raises:
            MapCacheError: If git is missing, timed out, or exited non-zero.
        """
        # Not a hook's repository (git_env, #2729).
        env = git_environment()
        # Every checkout in this cache is deliberately pointer-only; the content
        # that is actually wanted is pulled by pattern afterwards.
        env["GIT_LFS_SKIP_SMUDGE"] = "1"
        env["GIT_TERMINAL_PROMPT"] = "0"
        try:
            completed = subprocess.run(  # noqa: S603 -- fixed program, argv list
                ["git", *args],
                cwd=str(cwd) if cwd is not None else None,
                env=env,
                # Nothing is ever typed into git; `--stdin` reads no input.
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=_GIT_TIMEOUT_SECONDS,
                check=False,
            )
        except FileNotFoundError as exc:
            raise MapCacheError(
                "git is not installed (or not on PATH), so a map repository "
                "cannot be cloned: install git and git-lfs, or name a local "
                "copy of the map with map.directory (docs/maps.md)."
            ) from exc
        except subprocess.TimeoutExpired:
            # Not chained: the timeout's message is the whole command line,
            # whose URL may carry a token.
            raise MapCacheError(f"git {args[0]} timed out.") from None
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise MapCacheError(
                f"git {args[0]} failed: {redacted_url(_git_error_line(detail))}"
            )
        return completed.stdout if capture else ""

    # -- metadata -------------------------------------------------------

    @staticmethod
    def _read_meta(entry: Path) -> _EntryMeta:
        """Return the entry's recorded metadata, empty where there is none."""
        try:
            raw = (entry / "meta.json").read_text(encoding="utf-8")
        except OSError:
            return _EntryMeta()
        return _EntryMeta(
            repo_url=_json_field(raw, "repo_url"),
            ref=_json_field(raw, "ref"),
            commit=_json_field(raw, "commit"),
            fetched_at=_json_number(raw, "fetched_at"),
            materialised=_json_paths(raw, "materialised"),
        )

    @classmethod
    def _write_meta(cls, entry: Path, source: MapSource, commit: str) -> None:
        """Record what the entry holds, so a cache hit can describe itself."""
        cls._write_entry_meta(
            entry,
            _EntryMeta(
                # Redacted: the file is read by people, and by nothing that
                # clones (the entry's own git config has the URL).
                repo_url=redacted_url(source.repo_url),
                ref=source.ref,
                commit=commit,
                fetched_at=time.time(),
                materialised=(),
            ),
        )

    @staticmethod
    def _write_entry_meta(entry: Path, meta: _EntryMeta) -> None:
        """Write *meta* as the entry's ``meta.json``.

        A field that was never recorded is left out, as it was when the file
        was a dict that only held the keys it had been given;
        ``materialised`` is always written, a list of the checked-out
        directories or ``null`` when nothing is checked out.
        """
        fields: list[tuple[str, str]] = []
        if meta.repo_url is not None:
            fields.append(("repo_url", json.dumps(meta.repo_url)))
        if meta.ref is not None:
            fields.append(("ref", json.dumps(meta.ref)))
        if meta.commit is not None:
            fields.append(("commit", json.dumps(meta.commit)))
        if meta.fetched_at is not None:
            fields.append(("fetched_at", json.dumps(meta.fetched_at)))
        materialised = "null"
        if meta.materialised:
            # Laid out as `json.dumps(..., indent=2)` lays out a list nested
            # one level down, so the whole file still reads as that.
            items = ",\n".join(
                f"    {json.dumps(path)}"
                for path in _sorted_paths(list(meta.materialised))
            )
            materialised = "[\n" + items + "\n  ]"
        fields.append(("materialised", materialised))
        _write_atomically(entry / "meta.json", _json_object(fields))


#: The full ref names a short ref can stand for, in the order git tries them
#: (``ref_rev_parse_rules`` in git's refs.c, used by ``git rev-parse`` and by
#: the ``git fetch origin <ref>`` the checkout runs): an exact name first, then
#: a tag, then a branch.  ``%s`` is the ref as written.
_REF_RULES = (
    "%s",
    "refs/%s",
    "refs/tags/%s",
    "refs/heads/%s",
    "refs/remotes/%s",
    "refs/remotes/%s/HEAD",
)


def _exact_tip(listing: str, ref: str) -> str:
    """Return the commit *ref* names in a ``git ls-remote`` *listing*.

    ``ls-remote <url> <ref>`` matches every ref whose name *ends* in
    ``/<ref>``, so its first line can be ``refs/heads/archive/main`` for
    ``main``, or an annotated tag's own object rather than the commit it tags.
    The ref is resolved the way git itself resolves it, so that the commit
    named here is the one the checkout's ``git fetch origin <ref>`` gets: the
    first of :data:`_REF_RULES` the remote has wins -- a tag before a branch of
    the same name, as ``git rev-parse`` would choose -- and a tag is peeled to
    its commit (``<name>^{}``) when the listing carries the peeled line.

    Returns ``""`` when no ref in the listing is *ref* exactly.
    """
    shas: dict[str, str] = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) == 2:
            shas[fields[1]] = fields[0]
    for rule in _REF_RULES:
        name = rule.replace("%s", ref)
        peeled = shas.get(name + "^{}", "")
        if peeled:
            return peeled
        direct = shas.get(name, "")
        if direct:
            return direct
    return ""


def _literal_pattern(path: str) -> str:
    """A gitignore-style pattern, as ``git lfs pull --include`` reads one,
    that matches the path *path* itself.

    The characters a pattern reads as glob or escape (``\\``, ``*``, ``?``,
    ``[``) are escaped with ``\\``.  git-lfs splits its ``--include`` list
    at every ``,``, with no escape for one, and trims the whitespace around
    each item, so a ``,`` and the whitespace at either end become ``?``: the
    pattern then matches the path and only paths that differ from it in
    those characters (#2233).
    """
    out: list[str] = []
    for character in path:
        if character in "\\*?[":
            out.append("\\" + character)
        elif character == ",":
            out.append("?")
        else:
            out.append(character)
    start = 0
    while start < len(out) and out[start].isspace():
        out[start] = "?"
        start += 1
    end = len(out) - 1
    while end >= start and out[end].isspace():
        out[end] = "?"
        end -= 1
    return "".join(out)


def _lfs_include(patterns: Sequence[str]) -> str:
    """*patterns* as one ``git lfs pull --include`` value: joined by ``,``,
    each ``,`` inside a pattern a ``?`` (git-lfs has no escape for one)."""
    return ",".join([pattern.replace(",", "?") for pattern in patterns])


def _glob_pattern(pattern: str) -> str:
    """The gitignore-style *pattern* (a ``\\`` escapes the character after
    it) as a :meth:`pathlib.Path.glob` pattern, which has no escape: a
    character escaped there is a one-character class here (``[[]``)."""
    out: list[str] = []
    escaped = False
    for character in pattern:
        if escaped:
            out.append(f"[{character}]" if character in "*?[" else character)
            escaped = False
        elif character == "\\":
            escaped = True
        else:
            out.append(character)
    if escaped:
        out.append("\\")
    return "".join(out)


def _sparse_pattern(path: str) -> str:
    """The sparse-checkout pattern that checks the directory *path* out.

    Anchored at the repository root with a leading ``/``: a non-cone pattern
    is a gitignore pattern, and one with no ``/`` but at its end
    (``Town10HD_Opt``) matches that name at any depth, so a map's checkout
    would bring every directory of the same name elsewhere in the tree.  The
    characters a pattern reads as glob or escape (``\\``, ``*``, ``?``,
    ``[``) are escaped, and so is a trailing space, which gitignore drops; a
    leading ``!`` or ``#`` is harmless behind the ``/``.  The root is
    :data:`_WHOLE_TREE`.
    """
    if not path:
        return _WHOLE_TREE
    escaped = "".join(
        f"\\{character}" if character in "\\*?[" else character for character in path
    )
    if escaped.endswith(" "):
        escaped = escaped[:-1] + "\\ "
    return "/" + escaped


def _git_error_line(detail: str) -> str:
    """The line of git's *detail* (its stderr) that says what went wrong.

    The first ``fatal:`` or ``error:`` line, which is git's own; otherwise
    the last line -- not the first, which is often progress, nor a hint.
    """
    lines = [line.strip() for line in detail.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("fatal:") or line.startswith("error:"):
            return line
    return lines[-1] if lines else "no output"


def _json_field(raw: str, key: str) -> Optional[str]:
    """Return ``str(value)`` of *key* in the JSON object *raw*, else ``None``.

    ``None`` for text that is not JSON, JSON that is not an object, a missing
    key and a ``null`` value alike: a file this module did not write reads as
    one that records nothing.
    """
    try:
        document = json.loads(raw)
        if key in document and document[key] is not None:
            return str(document[key])
    except (TypeError, ValueError):
        pass
    return None


def _json_paths(raw: str, key: str) -> tuple[str, ...]:
    """Return the directories listed at *key* in the JSON object *raw*, sorted.

    A list of strings is what this module writes; a single string is what it
    wrote before an entry could hold more than one directory, and reads as a
    list of that one.  Anything else -- ``null``, a missing key, a file that
    is not JSON -- reads as no directory at all, so the next resolve checks
    its directory out again rather than trusting a record it cannot read.
    """
    found: list[str] = []
    try:
        document = json.loads(raw)
        if key in document and document[key] is not None:
            value = document[key]
            if isinstance(value, str):
                found.append(str(value))
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, str):
                        found.append(str(item))
    except (TypeError, ValueError):
        pass
    return _sorted_paths(found)


def _sorted_paths(paths: list[str]) -> tuple[str, ...]:
    """Return *paths* without repeats, sorted."""
    return tuple(sorted(set(paths)))


def _entry_lock(entry: Path) -> threading.Lock:
    """Return the lock that serialises changes to *entry*'s sparse checkout."""
    key = str(entry)
    with _ENTRY_LOCKS_GUARD:
        if key not in _ENTRY_LOCKS:
            _ENTRY_LOCKS[key] = threading.Lock()
        return _ENTRY_LOCKS[key]


def _git_locked(worktree: Path, message: str) -> bool:
    """Whether a git command failed because another held a lock in *worktree*.

    Read from git's message (``Unable to create '.../index.lock': File
    exists``, whose last line is ``remove the file manually to continue``;
    ``could not lock config file .git/config.worktree: File exists``, which
    ``sparse-checkout set`` says) or, when the message says none of them,
    from a lock file still being there.
    """
    if (
        ".lock" in message
        or "remove the file manually" in message
        or "could not lock" in message
    ):
        return True
    git_dir = worktree / ".git"
    for name in ("index.lock", "config.lock", "config.worktree.lock"):
        if (git_dir / name).exists():
            return True
    return (git_dir / "info" / "sparse-checkout.lock").exists()


class _EntryLock:
    """Holds one cache entry against other threads and other processes.

    The thread lock first, then the lock file, released the other way round:
    one order everywhere, so two holders never wait on each other.  Not
    re-entrant -- :meth:`GitMapCache.checkout` takes it once, around
    everything that changes the entry.
    """

    _thread_lock: threading.Lock
    _path: Path
    _fd: int

    def __init__(self, entry: Path) -> None:
        self._thread_lock = _entry_lock(entry)
        self._path = entry.parent / f"{entry.name}{LOCK_SUFFIX}"
        self._fd = -1

    def __enter__(self) -> "_EntryLock":
        self._thread_lock.acquire()
        try:
            self._fd = _lock_file(self._path)
        except BaseException:
            self._thread_lock.release()
            raise
        return self

    def __exit__(self, *args: object) -> None:
        fd = self._fd
        self._fd = -1
        try:
            if fd >= 0:
                with _FORK_GUARD:
                    _HELD_LOCK_FDS.pop(fd, 0)
                    # Closing the descriptor is what lets the flock go.
                    os.close(fd)
        finally:
            self._thread_lock.release()


def _lock_file(path: Path) -> int:
    """``flock`` *path* (created if missing); its descriptor, or -1 if unlocked.

    Waits for another process holding it.  Where it cannot be taken at all --
    no ``fcntl`` (not Linux or macOS), a root that is not writable, a
    filesystem that refuses ``flock`` -- the entry is changed without it, as
    before the lock existed, and git's own lock files are what is left to
    keep processes apart (:meth:`GitMapCache._git_waiting`).

    ``flock`` rather than ``lockf``: a POSIX record lock is not inherited by a
    fork, but any ``close()`` of any descriptor of the file in the process
    drops it, which a second resolve of the same entry through another
    spelling of the root would do.  What a fork inherits is dealt with
    instead: the descriptor is close-on-exec, so a process git or anything
    else ``exec``-s never holds it, and a plain fork closes it at once
    (:func:`_forget_locks`).
    """
    try:
        import fcntl  # noqa: PLC0415 -- POSIX only; unlocked without it
    except ImportError:
        return -1
    key = str(path)
    # Past the import, this is POSIX, where os has O_CLOEXEC (and CPython
    # opens a descriptor not inheritable anyway, PEP 446).
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _FORK_GUARD:
            fd = os.open(key, flags, 0o644)
            _HELD_LOCK_FDS[fd] = 1
    except OSError as exc:
        _warn_unlocked(key, exc)
        return -1
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info("Waiting for another process to finish with %s", key)
            fcntl.flock(fd, fcntl.LOCK_EX)
    # Two handlers, each closing the file first.
    except OSError as exc:
        with _FORK_GUARD:
            _HELD_LOCK_FDS.pop(fd, 0)
            os.close(fd)
        _warn_unlocked(key, exc)
        return -1
    except BaseException:
        with _FORK_GUARD:
            _HELD_LOCK_FDS.pop(fd, 0)
            os.close(fd)
        raise
    return fd


def _hold_fork_guard() -> None:
    """Before a fork: no lock file is half opened or half closed."""
    _FORK_GUARD.acquire()


def _release_fork_guard() -> None:
    """After a fork, in the parent."""
    _FORK_GUARD.release()


def _forget_locks() -> None:
    """After a fork, in the child: let go of every lock the parent holds.

    The child shares each locked open file with the parent; closing its own
    descriptors leaves the parent the only holder, and its ``__exit__`` the
    one that lets go.  The thread locks are copied as they were, held by
    threads that do not exist in the child, so the child starts with fresh
    ones: without that, a child resolving a map the parent was resolving at
    the fork would wait for ever.
    """
    global _ENTRY_LOCKS_GUARD
    for fd in list(_HELD_LOCK_FDS):
        try:
            os.close(fd)
        except OSError:
            pass
    _HELD_LOCK_FDS.clear()
    _ENTRY_LOCKS.clear()
    _ENTRY_LOCKS_GUARD = threading.Lock()
    _FORK_GUARD.release()


# os.register_at_fork() is POSIX only, like the lock.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_hold_fork_guard,
        after_in_parent=_release_fork_guard,
        after_in_child=_forget_locks,
    )


def _discard_stale_entry(entry: Path, source: MapSource) -> None:
    """Move *entry* aside and remove it if it is there without ``repo/.git``.

    Called holding the entry's lock, just before a fresh clone is renamed
    into place: :meth:`GitMapCache.peek` reports such an entry as not cloned,
    and a non-empty directory in the way would fail every later clone of it.

    Raises:
        MapCacheError: If it cannot be moved aside.
    """
    if not os.path.lexists(entry) or (entry / "repo" / ".git").exists():
        return
    logger.warning(
        "Replacing the map cache entry %s of %s: it holds no repository.",
        entry,
        redacted_url(source.repo_url),
    )
    try:
        if entry.is_dir() and not entry.is_symlink():
            aside = Path(
                tempfile.mkdtemp(prefix=f".{entry.name}.stale.", dir=str(entry.parent))
            )
            # Onto the empty directory just made: a rename, so the entry's
            # name is free at once, and removing the rest can fail harmlessly.
            entry.replace(aside)
            if (aside / "repo" / ".git").exists():
                # Where the lock could not be taken (`_lock_file`), another
                # process's clone may have landed between the look and the
                # move: it is a good entry, so it goes back, unless yet
                # another one took the name meanwhile.
                try:
                    aside.replace(entry)
                except OSError:
                    pass
            shutil.rmtree(aside, ignore_errors=True)
        else:
            entry.unlink()
    except OSError as exc:
        raise MapCacheError(
            f"The map cache entry {entry} of {redacted_url(source.repo_url)} holds "
            f"no repository and could not be removed ({exc}); remove it by hand."
        ) from exc


def _warn_unlocked(key: str, exc: OSError) -> None:
    """Say, once per lock file, that an entry is changed without its lock."""
    if key in _UNLOCKED:
        return
    _UNLOCKED[key] = 1
    logger.warning(
        "Changing the map cache entry beside %s without its lock (%s): another "
        "process changing it at the same time may race it",
        key,
        exc,
    )


def _repository_key(url: str) -> str:
    """*url* reduced to what names the repository, for comparing two spellings.

    ``git+``, the user name and password, a trailing ``/`` and ``.git`` are
    dropped, and the scheme and host are compared in lower case:
    ``https://user@HuggingFace.co/datasets/o/n.git/`` is
    ``https://huggingface.co/datasets/o/n``.  The path keeps its case.
    """
    text = url.strip()
    if text.startswith("git+"):
        text = text[len("git+") :]
    text = text.rstrip("/")
    if text.endswith(".git"):
        text = text[: -len(".git")]
    scheme_end = text.find("://")
    if scheme_end == -1:
        return text
    authority_start = scheme_end + 3
    slash = text.find("/", authority_start)
    authority_end = len(text) if slash == -1 else slash
    authority = text[authority_start:authority_end]
    host = authority[authority.rfind("@") + 1 :]
    return text[:scheme_end].lower() + "://" + host.lower() + text[authority_end:]


def _json_number(raw: str, key: str) -> Optional[float]:
    """Return the number at *key* in the JSON object *raw*, else ``None``."""
    try:
        document = json.loads(raw)
        if key in document and document[key] is not None:
            return float(document[key])
    except (TypeError, ValueError):
        pass
    return None


def _write_atomically(path: Path, text: str) -> None:
    """Replace *path* with a file holding *text*, in one rename.

    ``meta.json`` and the ``.tip.json`` notes are read without a lock -- by
    :meth:`GitMapCache.peek`, at the start of every checkout, and by other
    processes -- while a resolve rewrites them.  ``write_text`` truncates
    before it writes, so a reader could find the file empty or half written
    and take the entry for one that records no commit.  The text goes to a
    scratch file in the same directory instead, closed (so flushed) and then
    renamed over *path*: a reader sees the old file or the new one, whole.

    The scratch name is random and the file created exclusively (``O_EXCL``),
    so it is unique whichever thread, process or host (the cache may be
    shared) writes; it starts with a dot and ends in ``.tmp``, and is removed
    when the write fails, so nothing that looks for entries or notes finds
    one.

    :mod:`~autoware_carla_scenario.maps.opendrive` writes the ``.xodr`` files
    of the ``derived`` directory through it too, for the same reason.

    The write is :func:`~autoware_carla_scenario.atomic_file.write_text_atomically`'s,
    which ``batch_results.json`` shares.
    """
    write_text_atomically(path, text)


def _copy_atomically(source: Path, path: Path, keep_existing: bool = False) -> bool:
    """Replace *path* with a copy of *source*, in one rename; whether *path*
    was written.

    :func:`_write_atomically` for a file rather than a text: ``shutil.copy2``
    copies the bytes, mode and modification time exactly, whatever the
    encoding and line endings, into a scratch file in *path*'s directory that
    is then renamed over *path*.  The scratch file is removed when the copy
    fails.

    With *keep_existing*, a *path* that exists is left as it is and ``False``
    returned: the copy is hard-linked into place, which fails, atomically,
    when *path* is there -- so of two processes saving the same file once
    (:func:`~autoware_carla_scenario.maps.opendrive.install_xodr` keeping the
    CARLA installation's original), the first one's copy stays.  Where there
    are no hard links -- a file system without them, or a platform without
    ``os.link`` (Pyodide's, whose ``link()`` fails with ``EMLINK``) -- *path*
    is claimed with ``O_CREAT | O_EXCL``, which fails the same way when it is
    there, and the copy then renamed over the empty claim.
    """
    fd, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    written = True
    try:
        shutil.copy2(str(source), name)
        if keep_existing:
            link = getattr(os, "link", None)
            try:
                if link is None:
                    raise OSError(errno.ENOSYS, "no os.link on this platform")
                link(name, str(path))
            except FileExistsError:
                written = False
            except OSError:  # no hard links: claim *path*, then rename over it
                written = _claim_and_replace(name, path)
            Path(name).unlink(missing_ok=True)
        else:
            os.replace(name, str(path))
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return written


def _claim_and_replace(name: str, path: Path) -> bool:
    """Rename the file *name* over *path* unless *path* exists; whether it was.

    *path* is created with ``O_CREAT | O_EXCL`` first, so of two writers only
    one gets it, as with a hard link; a reader can see it empty until the
    rename.
    """
    try:
        os.close(os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        return False
    os.replace(name, str(path))
    return True


def _json_object(fields: list[tuple[str, str]]) -> str:
    """Return a JSON object of the *fields* (key, JSON text of the value).

    Laid out as ``json.dumps(..., indent=2)`` lays out a flat object, which is
    how both files of this module were written when they were dicts.
    """
    if not fields:
        return "{}"
    body = ",\n".join(f"  {json.dumps(key)}: {value}" for key, value in fields)
    return "{\n" + body + "\n}"


#: The first bytes of a git-lfs pointer file, which is what a checkout made with
#: ``GIT_LFS_SKIP_SMUDGE=1`` leaves in place of tracked content.
_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def checkout_files(paths: Sequence[Path]) -> bool:
    """Check *paths* out of the cached repository they lie in, with their LFS
    content (:meth:`GitMapCache.checkout_files`).

    The repository is the one whose checkout holds the first path -- one this
    cache cloned, under any cache root: ``<root>/.repos/<entry>/repo``.  The
    paths need not exist yet.

    Returns:
        Whether they lie in such a checkout; ``False`` (and nothing is done)
        for a map directory that is not one, such as a local directory.

    Raises:
        MapCacheError: If git or git-lfs fails.
    """
    if not paths:
        return False
    worktree = _cached_worktree(Path(paths[0]).absolute())
    if worktree is None:
        return False
    relative: list[str] = []
    for path in paths:
        try:
            relative.append(Path(path).absolute().relative_to(worktree).as_posix())
        except ValueError:
            return False
    GitMapCache(worktree.parent.parent.parent).checkout_files(worktree, relative)
    return True


def _cached_worktree(path: Path) -> Optional[Path]:
    """The cache checkout (``<root>/.repos/<entry>/repo``) holding *path*."""
    for parent in path.parents:
        if (
            parent.name == "repo"
            and parent.parent.parent.name == REPOS_SUBDIR
            and (parent / ".git").exists()
        ):
            return parent
    return None


def is_lfs_pointer(path: Path) -> bool:
    """Whether *path* holds an LFS pointer rather than the real content."""
    try:
        with path.open("rb") as handle:
            return handle.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX
    except OSError:
        return False
