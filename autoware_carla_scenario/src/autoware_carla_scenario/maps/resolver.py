"""From a map source to the files on disk a scenario actually reads.

Everything upstream talks about a repository; everything downstream -- the
Lanelet2 loader, the sweeper, the preview, the runtime -- takes paths.  This is
the seam, and deliberately the only one.

A map directory is expected to hold what Autoware writes beside a map: a
``.osm``, optionally ``map_projector_info.yaml``, and optionally an OpenDRIVE
``.xodr``.  Most maps ship no OpenDRIVE, because the roads CARLA simulates come
from the CARLA asset; :mod:`~autoware_carla_scenario.maps.opendrive` fetches
that one and leaves it in the map root's ``derived`` directory.

A map already unpacked under the map root -- what Autoware's setup leaves behind
-- is used as it stands, for a source naming the repository unpacked there
(:meth:`~...maps.cache.GitMapCache.provisioned`).  That shortcut is off for a
source naming a commit, *pinned* or abbreviated: a directory carries no record
of which revision it was downloaded at, so honouring it would answer a question
about one revision with the bytes of another.

Past that shortcut, every source is pinned.  A branch is replaced by the commit
it names right now -- :meth:`~...maps.cache.GitMapCache.at_tip` -- so a ref
means what it says instead of meaning "whatever this machine cloned first", and
the checkout it lands in is immutable.  :func:`cached_map` cannot ask, because
it runs on every editor render, so it follows the note that resolve left behind.

A map that is on this machine and in no repository at all -- a directory a
colleague copied over, a map still being edited -- is read by
:func:`resolve_directory`.  It goes through the same file discovery as a
checkout, so the ``.osm``, ``map_projector_info.yaml`` and any ``.xodr`` are
found the same way, but no git command runs and no revision is recorded.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .cache import (
    DERIVED_SUBDIR,
    CachedRepo,
    GitMapCache,
    _SLUG_UNSAFE,
    is_lfs_pointer,
    _literal_pattern,
)
from .source import MapSource

logger = logging.getLogger(__name__)

__all__ = [
    "MAP_FILE_PATTERNS",
    "MapResolutionError",
    "ResolvedMap",
    "cached_map",
    "pin_source",
    "projector_info_path",
    "resolve_directory",
    "resolve_map",
]

#: Which files in a map directory are worth pulling out of LFS.  Deliberately
#: not everything: the map directory this was written against also holds a 22 MB
#: point cloud that nothing in this framework reads.
MAP_FILE_PATTERNS = ("*.osm", "*.xodr", "*.yaml", "*.yml")

#: What Autoware names a Lanelet2 map, preferred when a directory holds several.
PREFERRED_LANELET2_NAME = "lanelet2_map.osm"

#: Where artefacts derived from a local map directory are kept, under the
#: map root's derived directory.  Apart from the repository-relative paths
#: beside it, so a local directory never shares a cache entry with a published
#: map that happens to have the same name.
LOCAL_DERIVED_SUBDIR = "local"

#: Autoware's projection descriptor, written next to the Lanelet2 map.
PROJECTOR_INFO_FILENAME = "map_projector_info.yaml"

#: What a git-lfs pointer standing for a map's ``.xodr`` or projection
#: descriptor is said not to be (:func:`_refuse_lfs_pointer`).
_POINTER_CONTENT = "the file's content"

#: Projection descriptors :func:`projector_info_path` has warned about, by
#: path, so a map read many times a run says so once.
_IGNORED_PROJECTOR_INFO: dict[str, int] = {}


class MapResolutionError(RuntimeError):
    """A map source was cloned but does not hold a usable map."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


@dataclass(frozen=True)
class ResolvedMap:
    """One map, as local paths.

    Attributes:
        source: The source that was resolved, or ``None`` for a map read
            straight out of a local directory by :func:`resolve_directory`.
        name: What to call the map -- its directory name, e.g.
            ``Town10HD_Opt``, or for a map at the repository root the
            repository's name (:func:`_map_name`).
        directory: The map directory inside the checkout.
        lanelet2_path: The Lanelet2 ``.osm``.
        xodr_path: The OpenDRIVE file, if the repository ships one or one has
            been fetched from CARLA into :attr:`derived`.
        xodr_is_derived: Whether that file was fetched from CARLA rather than
            shipped by the repository.
        projector_info_path: ``map_projector_info.yaml``, if present.
        derived: Where artefacts generated from this map are written.
        commit: The commit the checkout is at, or ``""`` when the map was
            already unpacked under the map root rather than cloned.
        provisioned: Whether the map was found already on disk -- downloaded by
            Autoware's own setup -- rather than cloned by this framework.
    """

    source: Optional[MapSource]
    name: str
    directory: Path
    lanelet2_path: Path
    xodr_path: Optional[Path]
    projector_info_path: Optional[Path]
    derived: Path
    xodr_is_derived: bool = False
    commit: str = ""
    provisioned: bool = False

    def derived_xodr(self, name: str = "") -> Path:
        """Return where an OpenDRIVE taken from CARLA for this map is written.

        The one place the derived file's name is decided: if the run and the
        editor disagreed, one would cache a file the other failed to find.

        A full CARLA asset path (``/Game/Carla/Maps/Town10HD_Opt``) is named by
        its town, as a plain name is: joined whole, its directories would nest
        under :attr:`derived`, or a leading ``/`` would discard it (#1559).
        """
        return self.derived / f"{_short_map_name(name) or self.name}.xodr"

    def cached_derived_xodr(self, name: str = "") -> Optional[Path]:
        """Return the OpenDRIVE already taken from CARLA as *name*, if any.

        A map is resolved before anyone says which CARLA map it runs on, so
        :attr:`xodr_path` only looks for one named after the map directory.
        A scenario whose ``map.name`` differs captures it under that name;
        this is how it is found again.
        """
        return _derived_file(self.derived, _short_map_name(name) or self.name)

    @property
    def local(self) -> bool:
        """Whether this map was read from a local directory, not a source."""
        return self.source is None


def _include_patterns(path: str) -> tuple[str, ...]:
    """Return the LFS include patterns covering the map directory *path*.

    The directory is matched as itself (:func:`~.cache._literal_pattern`): a
    ``,`` or a glob character in its name neither splits the list git-lfs
    reads nor makes a pattern of it (#2233).  A map at the repository root
    is anchored there with a leading ``/``: git-lfs matches a pattern with no
    ``/`` in it (``*.osm``) at any depth, which would pull every map of the
    repository out of LFS (#3486).
    """
    prefix = f"{_literal_pattern(path)}/" if path else "/"
    return tuple(f"{prefix}{pattern}" for pattern in MAP_FILE_PATTERNS)


def _is_within(root: Path, path: Path) -> bool:
    """Whether *path*, with every symlink followed, is *root* or lies under it.

    Both sides are resolved, so a link anywhere along *path* -- the file itself,
    or a directory it sits in -- is judged by where it lands, and a ``..`` is
    judged by what it climbs to.  A link that loops is outside everything:
    before Python 3.13 resolving one raises ``RuntimeError``, not ``OSError``.
    """
    try:
        top = root.resolve()
        real = path.resolve()
    except (OSError, RuntimeError):
        return False
    return real == top or top in real.parents


def _is_map_file(directory: Path, candidate: Path) -> bool:
    """Whether *candidate* is a real file belonging to the map in *directory*.

    A checkout's contents are the repository's, and git carries symlinks, so a
    file in a map directory is not necessarily that map's: the ``.osm``, the
    ``.xodr`` or ``map_projector_info.yaml`` can each be a link to any readable
    file on the host.  ``is_file()`` follows one without saying so, which made a
    repository able to name a file outside the cache and have this framework
    read it -- through the editor's map route, serve it; through
    ``map.overwrite_xodr``, copy it into the CARLA installation.  Every file the
    resolver hands out passes through here, because this is where every
    consumer arrives.  A link that stays inside *directory* is followed; one
    that leaves it, dangles, or names a directory is not a map file.
    """
    if not _is_within(directory, candidate):
        return False
    try:
        return candidate.resolve().is_file()
    except (OSError, RuntimeError):
        return False


def projector_info_path(directory: Path) -> Optional[Path]:
    """Return the ``map_projector_info.yaml`` of the map in *directory*, if any.

    The one test every reader of the descriptor goes through -- the resolver,
    the projection and origin a run and a sweep read the map with
    (:mod:`~autoware_carla_scenario.coordinate.projection`), the trajectory
    log's header and the copies a T4 dataset and a driver's map set carry --
    so none of them reads a descriptor the others ignore.  It is
    :func:`_is_map_file`'s: a link that stays in *directory* is followed; one
    that leads out of it, dangles or names a directory is not this map's file,
    and the map is read as if it had none.

    That includes a link into a repository's object store -- a git-annex
    checkout keeps every file as a link into ``.git/annex/objects`` -- exactly
    as it does for the ``.osm`` itself, which the resolver refuses the same
    way.  Because ignoring the descriptor changes the projection and the
    origin, and so every coordinate on the map, it is logged as a warning, once
    per path.

    A descriptor that is a git-lfs pointer -- checked out without ``git lfs
    pull`` -- is refused as the ``.osm`` is, rather than read as a YAML that
    is not a mapping and replaced by the default projection and origin
    without a word (#2792).

    Raises:
        MapResolutionError: If the descriptor is a git-lfs pointer.
    """
    candidate = directory / PROJECTOR_INFO_FILENAME
    if _is_map_file(directory, candidate):
        _refuse_lfs_pointer(candidate, _POINTER_CONTENT)
        found: Optional[Path] = candidate
        return found
    try:
        present = candidate.is_symlink() or candidate.exists()
    except OSError:
        present = False
    key = str(candidate)
    if present and key not in _IGNORED_PROJECTOR_INFO:
        _IGNORED_PROJECTOR_INFO[key] = 1
        logger.warning(
            "Ignoring %s: it is a link out of %s, a dangling link or a "
            "directory, so the map is read as if it had no projection "
            "descriptor (docs/maps.md).",
            key,
            str(directory),
        )
    return None


def _find_lanelet2(
    directory: Path, *, named: str = "", label: str = "", where: str = ""
) -> Path:
    """Return the Lanelet2 map in *directory*.

    Args:
        directory: The map directory.
        named: The ``.osm`` the caller asked for by name.  It is the one used:
            a named file that is missing, or is not a map file, is an error,
            never a fallback to another ``.osm`` beside it.
        label: What to call the map in an error -- its source URI, or its
            directory.
        where: Which directory to name in an error, when *label* does not.

    Raises:
        MapResolutionError: If the ``.osm`` *named* is not a map file in
            *directory*, if there is no ``.osm`` that belongs to the map, or
            more than one and none of them is named the way Autoware names it.
    """
    label = label or str(directory)
    if named.endswith(".osm"):
        candidate = directory / Path(named).name
        if _is_map_file(directory, candidate):
            return candidate
        # A file named outright is the one meant, as resolve_directory holds
        # it: falling back to another .osm beside it would run a typo, or a
        # file renamed upstream, against the wrong map (#2598).
        if candidate.is_symlink() or candidate.exists():
            raise MapResolutionError(
                f"{label}: {candidate.name} is a link out of its directory, a "
                "dangling link or a directory, so it is not that map's file."
            )
        raise MapResolutionError(f"{label}: {candidate.name} does not exist.")

    candidates = sorted(
        p for p in directory.glob("*.osm") if _is_map_file(directory, p)
    )
    if not candidates:
        suffix = f" in {where}" if where else ""
        raise MapResolutionError(f"{label} has no Lanelet2 (.osm) file{suffix}.")
    if len(candidates) == 1:
        return candidates[0]
    preferred = directory / PREFERRED_LANELET2_NAME
    if _is_map_file(directory, preferred):
        return preferred
    names = ", ".join(p.name for p in candidates)
    raise MapResolutionError(
        f"{label} holds several Lanelet2 files ({names}) and none is named "
        f"{PREFERRED_LANELET2_NAME}. Point the source at one of them."
    )


def _lanelet2_of(directory: Path, source: MapSource) -> Path:
    """Return the Lanelet2 map *source* names in *directory*."""
    return _find_lanelet2(
        directory,
        named=source.path,
        label=source.redacted_uri,
        where=source.path or "/",
    )


def _find_xodr(
    directory: Path, derived: Path, name: str, *, label: str = ""
) -> tuple[Optional[Path], bool]:
    """Return the map's OpenDRIVE and whether it was derived rather than shipped.

    The difference decides what CARLA is asked to do with it.  An OpenDRIVE the
    repository ships describes roads CARLA does not have -- it is installed into
    the simulator, which is what
    :meth:`~...scenario_runner.ScenarioRunner.load_map_by_overwriting_xodr` is
    for.  One derived into the cache came *out* of CARLA in the first place, so
    installing it back would be a no-op that also demands an environment
    variable pointing into the CARLA installation.

    Of the derived directory only ``<name>.xodr`` -- what
    :meth:`ResolvedMap.derived_xodr` names -- is taken, never any ``*.xodr``
    that happens to be there: a file left by something else, or one a map
    sharing the directory was captured as, is not this map's OpenDRIVE.

    Of the map directory, its one ``.xodr`` is taken, or of several the one
    named after the map (``<name>.xodr``: the directory's name, or the
    repository's for a map at its root): the file is what
    ``map.overwrite_xodr`` installs into CARLA, so it is never picked by
    the alphabet (#2269).  A shipped file that is a git-lfs pointer is
    refused, as the ``.osm`` is: handed out as the map's OpenDRIVE, it would
    be installed into CARLA or fail in pyxodr as a broken file (#2792).

    Args:
        directory: The map directory.
        derived: The map's derived directory in the cache.
        name: The map's name (:attr:`ResolvedMap.name`), or CARLA's for a
            derived file.
        label: What to call the map in an error, by default *directory*.

    Raises:
        MapResolutionError: If *directory* holds several ``.xodr`` and none
            of them is ``<name>.xodr``, or the one chosen is a git-lfs
            pointer.
    """
    candidates = sorted(
        p for p in directory.glob("*.xodr") if _is_map_file(directory, p)
    )
    if len(candidates) == 1:
        _refuse_lfs_pointer(candidates[0], _POINTER_CONTENT)
        shipped: Optional[Path] = candidates[0]
        return shipped, False
    if candidates:
        preferred = directory / f"{_short_map_name(name)}.xodr"
        for candidate in candidates:
            if candidate.name == preferred.name:
                _refuse_lfs_pointer(candidate, _POINTER_CONTENT)
                named: Optional[Path] = candidate
                return named, False
        names = ", ".join(p.name for p in candidates)
        raise MapResolutionError(
            f"{label or str(directory)} holds several OpenDRIVE files "
            f"({names}) and none is named {preferred.name}. Keep the map's "
            f"own and name it {preferred.name}."
        )
    fetched: Optional[Path] = _derived_file(derived, name)
    if fetched is not None:
        return fetched, True
    return None, False


def _short_map_name(name: str) -> str:
    """Return the bare town name from whatever CARLA calls a map.

    ``/Game/Carla/Maps/Town10HD_Opt``, ``Carla/Maps/Town10HD_Opt`` and
    ``Town10HD_Opt`` all name ``Town10HD_Opt``.  Wherever a map name becomes a
    file name or an environment variable it goes through here, so a full asset
    path never becomes a path of its own (#1559).  A plain name is unchanged.
    """
    return name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _derived_file(derived: Path, name: str) -> Optional[Path]:
    """Return ``<name>.xodr`` in *derived* if it is a map file there.

    *name* may be a full CARLA asset path; its town names the file.
    """
    candidate = derived / f"{_short_map_name(name)}.xodr"
    if _is_map_file(derived, candidate):
        found: Optional[Path] = candidate
        return found
    return None


def resolve_map(
    source: str | MapSource,
    *,
    cache: Optional[GitMapCache] = None,
    refresh: bool = False,
) -> ResolvedMap:
    """Return the local files for *source*, cloning it only if needed.

    Args:
        source: A map source URI, or an already-parsed :class:`MapSource`.
        cache: The cache to read and fill.  Defaults to the shared one.
        refresh: Fetch the repository again even when it is already cached.

    Returns:
        The resolved map.

    Raises:
        MapSourceError: If *source* is not a usable URI.
        MapCacheError: If the repository could not be cloned or updated.
        MapResolutionError: If the repository holds no Lanelet2 map there, or
            the map directory cannot be read (a name too long, a permission
            the process lacks).
    """
    # MapSource refuses a path with a `..` component, which would reach out
    # of the checkout, the map root and the derived directory (#2269).
    parsed = source if isinstance(source, MapSource) else MapSource.parse(source)
    store = cache or GitMapCache()
    at_directory = parsed.with_path(parsed.directory)
    derived = store.derived_dir(at_directory)

    try:
        directory = (
            None
            if (refresh or parsed.names_commit)
            else store.provisioned(at_directory)
        )
        if directory is not None:
            # A map unpacked without ``git lfs pull`` is refused here as
            # resolve_directory and cached_map refuse it (#2165).
            lanelet2_path = _lanelet2_of(directory, parsed)
            _refuse_lfs_pointer(lanelet2_path)
            return _describe(
                parsed,
                directory,
                derived,
                provisioned=True,
                lanelet2_path=lanelet2_path,
            )
    except OSError as exc:
        # Before Python 3.14 ``is_file()`` / ``is_dir()`` / ``glob()`` raise
        # for a name too long, a permission the process lacks or an I/O error
        # instead of answering False: said as this map's problem, the way
        # resolve_directory says it (#1963, #1974).
        raise _unreadable(parsed, exc) from exc

    # Below this line every source is pinned: a branch is replaced by the commit
    # it names right now.  A branch ref reads as "the latest" but never behaved
    # that way -- a cached entry was answered from without the remote being
    # consulted at all -- and the entry it was answered from was a directory
    # whose bytes changed under a path that did not, which is what left the
    # editor drawing a map it had parsed before the branch moved.  Asking first
    # makes the ref mean what it says, and makes the checkout immutable.
    #
    # It is deliberately *after* the shortcut above: a map Autoware's own setup
    # unpacked under the map root is still used as it sits, which is the whole
    # reason the cache lives where it does.
    asked = at_directory
    # What the note said before asking: a commit the remote did not name
    # (an offline fallback, or a branch that has not moved) is not newly
    # listable, and must not replace a newer listing's note.
    noted = store.last_tip(asked)
    at_directory = store.at_tip(asked)

    repo = store.checkout(
        at_directory,
        include=_include_patterns(parsed.directory),
        refresh=refresh,
    )
    directory = _in_worktree(repo, parsed.directory)
    try:
        if not directory.is_dir():
            raise MapResolutionError(
                f"{parsed.redacted_uri} does not name a directory in the repository."
            )
        if not _is_within(repo.worktree, directory):
            # A map directory that is a symlink out of the checkout would make
            # every file check below pass against the link's target.
            raise MapResolutionError(
                f"{parsed.redacted_uri} names a link to a directory outside the "
                "repository."
            )
        resolved = _describe(parsed, directory, derived, commit=repo.commit)
    except OSError as exc:
        raise _unreadable(parsed, exc) from exc
    # Only now, with the map checked out at that commit, is the branch noted
    # as being there: the note is what an offline resolve and cached_map
    # look the branch up through, so it must never name a commit whose map
    # this machine does not have (#2792).
    _remember_tip(store, asked, at_directory, repo.commit, noted)
    return resolved


def _remember_tip(
    store: GitMapCache,
    asked: MapSource,
    at_commit: MapSource,
    commit: str,
    noted: str,
) -> None:
    """Note that *asked*'s ref is at *commit*, whose map is now checked out.

    The note is per map directory (*asked*'s path): another map of the
    branch, resolved after it moved, does not move this one's.

    Only for a ref :meth:`~...maps.cache.GitMapCache.at_tip` pinned
    (*at_commit*) to the commit the checkout is at: a pinned source needs no
    note, and one resolved offline under its own name has no commit entry a
    note could send the next resolve to.  A note that cannot be written is a
    warning, not a failure: the map is resolved, and without the note the
    commit is asked for again next time.

    The repository's listing note is moved too, to a commit the remote
    named just now -- not to *noted*, what the map's note named before.
    """
    if asked.pinned or not at_commit.pinned or not commit or commit != at_commit.ref:
        return
    try:
        store.remember_tip(asked, commit)
        if commit != noted:
            # A commit the remote named just now: its entry holds the trees,
            # so an offline listing of the repository can be answered from
            # it too.  Not one the note already named (*noted*) -- offline,
            # that is an older commit than one a listing may have noted.
            store.remember_listed(asked, commit)
    except OSError as exc:
        logger.warning(
            "Could not record which commit %s of %s is at (%s); using it "
            "without the note.",
            asked.ref or "HEAD",
            asked.redacted_uri,
            str(exc),
        )


def _unreadable(source: MapSource, exc: OSError) -> MapResolutionError:
    """The error for *source*'s map directory raising *exc* when looked at."""
    return MapResolutionError(
        f"{source.redacted_uri}: map directory cannot be read: {exc}"
    )


def resolve_directory(
    directory: str | Path, *, cache: Optional[GitMapCache] = None
) -> ResolvedMap:
    """Return the map held in the local *directory*, touching no network.

    The directory is read exactly as a checked-out map directory is: its
    ``.osm`` (``lanelet2_map.osm`` when there are several), its
    ``map_projector_info.yaml`` and any ``.xodr`` it ships.  *directory* may
    also name the ``.osm`` itself, which picks that file out of a directory
    holding several.  That file is the one used, whatever the case of its
    suffix (``Edited.OSM``): it is never swapped for another ``.osm`` beside
    it.  A directory, on the other hand, is searched for ``*.osm`` (and
    ``*.xodr``) exactly as a checkout is, case and all, so a stray ``.OSM``
    beside a map's one ``.osm`` never turns that one match into an ambiguous
    one.

    An OpenDRIVE fetched from CARLA for this map is kept under the map root
    rather than written into *directory*, which is the user's and may well be
    read-only.  The entry is named after the directory's absolute path, so two
    directories that share a name never share an OpenDRIVE.

    Args:
        directory: The map directory, or the ``.osm`` inside it.  ``~`` is
            expanded and a relative path is taken from the working directory.
        cache: The map root to keep derived artefacts in.  Defaults to the
            shared one.

    Raises:
        MapResolutionError: If *directory* does not exist, cannot be read or
            holds no Lanelet2 map.
    """
    try:
        return _resolve_directory(directory, cache)
    except OSError as exc:
        # Before Python 3.14 ``is_file()`` / ``is_dir()`` raise for a name too
        # long (ENAMETOOLONG), a permission the process lacks (EACCES), an
        # I/O error or a stale NFS handle instead of answering False.  That is
        # this directory's problem, said as one: the editor renders a draft
        # naming it with a map error rather than a 500 (#1963).
        raise MapResolutionError(
            f"Map directory {Path(directory).expanduser()} cannot be read: {exc}"
        ) from exc


def _resolve_directory(
    directory: str | Path, cache: Optional[GitMapCache]
) -> ResolvedMap:
    """:func:`resolve_directory`, letting an ``OSError`` escape."""
    path = Path(directory).expanduser().absolute()
    if ".." in path.parts:
        # absolute() keeps ``..``, which then named the map ``..`` (#3273).
        # What ``..`` climbs to is resolved, as the kernel reads it (the
        # parent of a link's target); what follows it is kept as written, so
        # a named .osm's own link is still told from its directory.
        # The prefix ends in ``..``, so resolve() never follows the named
        # file itself.
        parts = path.parts
        last = len(parts) - 1 - parts[::-1].index("..")
        try:
            climbed = Path(*parts[: last + 1]).resolve(strict=True)
        except (OSError, RuntimeError):
            # A missing directory before ``..`` (a typo), or a symlink loop
            # (RuntimeError before Python 3.13): left as written, so it is
            # reported as a directory that does not exist, as before, rather
            # than climbed past.
            pass
        else:
            path = climbed.joinpath(*parts[last + 1 :])
    named = ""
    if path.suffix.lower() == ".osm":
        # A file named outright is the one meant; falling back to another
        # .osm beside it would run a typo against the wrong map.
        if not path.is_file():
            raise MapResolutionError(f"Lanelet2 map {path} does not exist.")
        named = path.name
        path = path.parent
    if not path.is_dir():
        raise MapResolutionError(f"Map directory {path} does not exist.")

    store = cache or GitMapCache()
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:10]
    slug = _SLUG_UNSAFE.sub("-", path.name).strip("-").lower() or "root"
    derived = store.root / DERIVED_SUBDIR / LOCAL_DERIVED_SUBDIR / f"{slug}-{digest}"

    if named:
        # The file named outright is used as it is, never looked up again: the
        # suffix test above ignores case (``Edited.OSM`` is a Lanelet2 map),
        # and handing the name to _find_lanelet2 -- whose ``named`` and glob
        # match ``.osm`` exactly, as a repository path is matched -- ran the
        # ``lanelet2_map.osm`` beside it instead, or reported no map at all.
        lanelet2_path = path / named
        if not _is_map_file(path, lanelet2_path):
            raise MapResolutionError(
                f"Lanelet2 map {lanelet2_path} is a link out of {path}, so it "
                "is not that map's file."
            )
    else:
        lanelet2_path = _find_lanelet2(path)
    _refuse_lfs_pointer(lanelet2_path)
    return _describe(None, path, derived, lanelet2_path=lanelet2_path)


def _refuse_lfs_pointer(path: Path, what: str = "a map") -> None:
    """Refuse a map file that is a git-lfs pointer rather than its content.

    The ``.osm``, the shipped ``.xodr`` and ``map_projector_info.yaml`` alike:
    handed to its reader, a pointer reports a broken file -- or, for the
    descriptor, silently changes the projection -- rather than a missing
    ``git lfs pull``.

    *what* is what the error says the file is not: ``a map`` for the
    ``.osm``, the file's content for the others.

    Raises:
        MapResolutionError: If *path* is a git-lfs pointer.
    """
    if is_lfs_pointer(path):
        raise MapResolutionError(
            f"{path} is a git-lfs pointer, not {what}. Run "
            "`git lfs pull` in the repository it was copied from."
        )


def _peek_ref(store: GitMapCache, source: MapSource) -> Optional[CachedRepo]:
    """Return the cache entry holding *source*'s ref, without fetching anything.

    A branch is filed under the commit it resolved to, so that is looked for
    first -- looking under the branch's own name would report a map that is on
    the machine as missing.  The branch's own entry is still checked, because a
    resolve made while the remote was unreachable clones under that name.
    """
    tip = store.last_tip(source)
    if tip:
        at_commit = store.peek(source.at(tip))
        if at_commit is not None:
            return at_commit
    return store.peek(source)


def cached_map(
    source: str | MapSource, *, cache: Optional[GitMapCache] = None
) -> Optional[ResolvedMap]:
    """Return *source*'s map if it is already on disk, without fetching it.

    The editor re-renders on every keystroke and cannot spend a clone on each
    one, so this is what it asks: describe the map if the machine already has
    it, and otherwise say nothing.  Fetching stays an explicit action -- and so
    is asking a remote what a branch points at, which is why a branch is looked
    up through the commit a previous resolve recorded for it.

    Returns:
        The resolved map, or ``None`` if it is not cached, not downloaded,
        cached only as a git-lfs pointer (its ``.osm``, its ``.xodr`` or its
        ``map_projector_info.yaml``), or its directory cannot be read.

    Raises:
        MapSourceError: If *source* is not a usable URI.
    """
    parsed = source if isinstance(source, MapSource) else MapSource.parse(source)
    try:
        return _cached_map(parsed, cache)
    except OSError:
        # Before Python 3.14 ``is_file()`` / ``is_dir()`` / ``glob()`` raise
        # for a name too long (ENAMETOOLONG), a permission the process lacks
        # (EACCES) or an I/O error instead of answering False.  A map that
        # cannot be looked at is not one the machine has; resolve_map, which
        # the caller is sent to next, says why (#1974).
        logger.warning("Map %s cannot be looked up", parsed.redacted_uri, exc_info=True)
        return None


def _cached_map(
    parsed: MapSource, cache: Optional[GitMapCache]
) -> Optional[ResolvedMap]:
    """:func:`cached_map`, letting an ``OSError`` escape."""
    store = cache or GitMapCache()
    at_directory = parsed.with_path(parsed.directory)
    derived = store.derived_dir(at_directory)

    directory = None if parsed.names_commit else store.provisioned(at_directory)
    provisioned = directory is not None
    commit = ""
    if directory is None:
        repo = _peek_ref(store, at_directory)
        if repo is None:
            return None
        if parsed.pinned and repo.commit != parsed.ref:
            # The cache holds this repository, but at another revision. Saying
            # "not cached" sends the caller to resolve_map, which checks it out.
            return None
        commit = repo.commit
        directory = _in_worktree(repo, parsed.directory)
        if not _is_within(repo.worktree, directory):
            return None
    if not directory.is_dir():
        return None

    try:
        lanelet2_path = _lanelet2_of(directory, parsed)
    except MapResolutionError:
        return None
    if is_lfs_pointer(lanelet2_path):
        # Checked out but never pulled: the file is a pointer, and handing it to
        # a Lanelet2 parser reports a broken map rather than a missing fetch.
        return None
    try:
        return _describe(
            parsed,
            directory,
            derived,
            commit=commit,
            provisioned=provisioned,
            lanelet2_path=lanelet2_path,
        )
    except MapResolutionError:
        # Several .xodr and none named after the map: ambiguous, as several
        # .osm are above (#2269); or the .xodr or the projection descriptor
        # is a git-lfs pointer, as the .osm can be (#2792).  resolve_map
        # says why.
        return None


def pin_source(
    source: str | MapSource,
    *,
    cache: Optional[GitMapCache] = None,
    refresh: bool = False,
) -> str:
    """Return *source* rewritten to name the exact commit it resolves to now.

    A scenario that says ``@main`` runs against whatever that branch holds
    on the day it runs; the same scenario pinned to the commit behind that
    branch runs against the same map for as long as the repository exists.
    Pinning is therefore what makes a result comparable to an older one, and
    this is the operation the editor's "Pin" button and a release script both
    call.

    Args:
        source: A map source URI, or an already-parsed :class:`MapSource`.
        cache: The cache to read and fill.  Defaults to the shared one.
        refresh: Fetch the repository first, so the pin names the current tip
            rather than whatever revision happens to be cached.

    Returns:
        The canonical URI, with the ref replaced by a full commit hash.

    Raises:
        MapResolutionError: If the map resolved to a copy with no known commit
            -- one already unpacked on disk, which records no revision.
    """
    parsed = source if isinstance(source, MapSource) else MapSource.parse(source)
    if parsed.pinned and not refresh:
        return parsed.uri
    resolved = resolve_map(parsed, cache=cache, refresh=refresh)
    if not resolved.commit:
        raise MapResolutionError(
            f"{parsed.redacted_uri} resolved to a copy already on disk, which "
            "records no revision, so it cannot be pinned. Refresh it to clone the "
            "repository and read the commit from git."
        )
    return parsed.at(resolved.commit).uri


def _map_name(source: MapSource) -> str:
    """Return what to call the map *source* names, as the catalogue does.

    The last component of its directory, or for a map at the repository root
    the repository's own name -- never the name of the directory it was
    checked out into, which for the root is the cache entry's ``repo``
    worktree (#2681).  A source naming the ``.osm`` itself is named by the
    directory holding it.  The resolver (:attr:`ResolvedMap.name`, the
    derived ``<name>.xodr``) and :func:`~.catalogue.list_maps` both name a
    map through here, so the editor and a run agree on it.
    """
    return source.with_path(source.directory).name


def _in_worktree(repo: CachedRepo, directory_path: str) -> Path:
    """Where the map sits inside *repo*'s checkout."""
    return repo.worktree / directory_path if directory_path else repo.worktree


def _describe(
    source: Optional[MapSource],
    directory: Path,
    derived: Path,
    *,
    commit: str = "",
    provisioned: bool = False,
    lanelet2_path: Optional[Path] = None,
) -> ResolvedMap:
    """Return the map held in *directory*.

    *lanelet2_path* lets a caller that has already found the ``.osm`` say so,
    rather than have the directory scanned for it twice.
    """
    if lanelet2_path is None:
        lanelet2_path = (
            _find_lanelet2(directory)
            if source is None
            else _lanelet2_of(directory, source)
        )
    name = directory.name if source is None else _map_name(source)
    xodr_path, xodr_is_derived = _find_xodr(
        directory,
        derived,
        name,
        label="" if source is None else source.redacted_uri,
    )
    return ResolvedMap(
        source=source,
        name=name,
        directory=directory,
        lanelet2_path=lanelet2_path,
        xodr_path=xodr_path,
        projector_info_path=projector_info_path(directory),
        derived=derived,
        xodr_is_derived=xodr_is_derived,
        commit=commit,
        provisioned=provisioned,
    )
