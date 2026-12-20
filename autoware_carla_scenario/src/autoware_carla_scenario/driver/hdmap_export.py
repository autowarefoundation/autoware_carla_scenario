"""Write a world's map as files, once, for driver policies to read.

alpasim's services read a scene's vector map from its artifact, never off the
wire; this is the CARLA counterpart. :class:`CarlaDriverEntity` takes the
world's OpenDRIVE (``carla.Map.to_opendrive()``), has roadgen convert it into
whatever format the policy reads, and writes the result under
``<map_dir>/<map_id>/`` (``driver.map_dir``; unset, the user cache's
:func:`default_map_dir`). Each policy step then carries only
what changes -- the traffic lights -- which ``carla_driver_interface.hdmap``
resolves against these files.

Every set also holds the OpenDRIVE itself, roadgen's IR and two kinds of
roadgen trace: the read trace says which IR element each OpenDRIVE road, lane
and signal became, and each format's trace which element of the format each IR
element became. Chained, they are how a light named by OpenDRIVE finds its
stop line in, say, a Lanelet2 map.

A Lanelet2 map can be given instead of converted (``driver.lanelet2_path``):
the file (and the ``map_projector_info.yaml`` beside it, if any) is copied into
the set as it is, with an empty trace; ``carla_driver_interface.hdmap`` (2.3
and later) then finds each light on the map itself, as the first traffic-light
element on or ahead of its stop point. A set whose every format
is given that way is written without roadgen, its IR and read trace empty too:
every set has the same shape, so any reader of these files opens it.

Needs roadgen, a dependency of the package on Linux (x86_64 and aarch64, where
the CARLA client is), imported only when a map is converted: a policy reading
the files does not need it.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
    Union,
)

from ..maps.resolver import projector_info_path
from ..utils.opendrive import sanitize_opendrive
from .hdmap_files import (
    IR_FILE,
    MANIFEST_FILE,
    MAP_FORMATS,
    PROJECTOR_FILE,
    READ_FILE,
    READ_TRACE_FILE,
    SOURCE_FILE,
    STOP_LINES_FILE,  # noqa: F401 -- every name of hdmap_files is here too
    converted_by_another_roadgen,
    default_map_dir,
    map_id_for,
)

__all__ = [
    "MANIFEST_FILE",
    "MAP_FORMATS",
    "default_map_dir",
    "export_map",
    "map_id_for",
]

logger = logging.getLogger(__name__)


def export_map(
    opendrive: str,
    map_name: str,
    map_dir: Union[str, Path],
    formats: Iterable[str] = ("lanelet2",),
    lanelet2_path: Union[str, Path, None] = None,
    t4_map: Optional[bytes] = None,
) -> str:
    """Write ``opendrive`` as ``formats`` under ``<map_dir>/<map_id>/``; returns the id.

    With ``lanelet2_path``, that file is the set's Lanelet2 map, copied as it
    is rather than converted by roadgen (and ``lanelet2`` is written even if
    ``formats`` leaves it out), together with the ``map_projector_info.yaml``
    beside it, if any; both files' content is in the id. With ``t4_map``, a serialized ``MapResource`` of the
    run's Lanelet2 map, the set holds it as its ``t4`` format (and ``t4`` is
    written even if ``formats`` leaves it out); without, ``t4`` cannot be
    written. A complete set already holding every format is reused
    as it is -- unless the installed roadgen is not the one that converted
    it (its manifest's ``roadgen_version``), or the framework's
    ``sanitize_opendrive`` now gives roadgen other text than it read (its
    manifest's ``sanitized_sha256``): its converted formats then count
    as missing, and are converted again (#2446, #3375). One lacking some is built again holding the formats it has and
    those asked for, its id unchanged: a set only grows, except by a format
    this version or its roadgen cannot write, which is dropped with a warning. A set is built in
    a scratch directory beside its destination and moved into place whole, so
    a reader never sees one half written.

    Raises:
        MapResolutionError: If the ``map_projector_info.yaml`` beside
            ``lanelet2_path`` is a git-lfs pointer: refused, naming the file
            and saying to run ``git lfs pull``, before anything is written --
            never hashed and copied into the set as the map's projection
            (``maps.resolver.projector_info_path``, #2792).
    """
    provided: Dict[str, Path] = {}
    if lanelet2_path is not None:
        provided["lanelet2"] = Path(lanelet2_path).expanduser()
    given: Dict[str, bytes] = {} if t4_map is None else {"t4": t4_map}
    formats = tuple(dict.fromkeys((*formats, *provided, *given)))
    if "t4" in formats and "t4" not in given:
        raise ValueError(
            "the t4 map format is the run's Lanelet2 map as the T4Scenes reference "
            "it; it is written with driver.t4_scene, not converted"
        )
    unknown = sorted(set(formats) - set(MAP_FORMATS))
    if unknown:
        raise ValueError(
            f"unknown map format(s) {unknown}; known: {sorted(MAP_FORMATS)}"
        )
    for name, path in provided.items():
        if not path.is_file():
            raise FileNotFoundError(f"the {name} map {path} is not a file")
    map_id = map_id_for(map_name, opendrive, _provided_digests(provided, given))
    root = Path(map_dir)
    target = root / map_id
    present = _current_formats(target, opendrive)
    if set(formats) <= set(present):
        logger.info("map %s already written to %s", map_id, target)
        return map_id

    # The id names the content, not the formats, so a set grows by the formats
    # a run asks for and never loses one an earlier run wrote -- nor one an
    # old set kept aside holds (``.<map_id>.*/old``: below, or a run killed
    # while replacing the set; only read, as it may be a live run's). Every
    # run of one id gives the same files (they are in the id): whatever the
    # set holds that this run does not give was converted, and is converted
    # again, so that every format's trace leads into the same IR. A format
    # this version cannot write (a newer version's, or one the installed
    # roadgen lacks an exporter for) is dropped, with a warning.
    dropped: Set[str] = set()
    present = _known(_held(root, target), dropped, map_id)
    root.mkdir(parents=True, exist_ok=True)
    last_error: Optional[OSError] = None
    requested = set(formats)
    kept: List[Path] = []
    for _ in range(len(MAP_FORMATS) + 2):
        formats = tuple(dict.fromkeys((*formats, *present)))
        with tempfile.TemporaryDirectory(dir=root, prefix=f".{map_id}.") as scratch:
            out = Path(scratch) / "set"
            formats = _build(
                out, map_id, map_name, opendrive, formats, requested, provided, given
            )
            dropped |= set(present) - set(formats)

            # Runs in other processes may write the same set meanwhile (the
            # tasks of a SLURM batch, docs/slurm.md). Theirs is kept if it
            # holds every format this one does -- the id is the content's;
            # one holding formats this one lacks is built again with them.
            present = _known(_formats_in(target), dropped, map_id)
            # Not the set a run is replacing because an older roadgen wrote
            # it: only one converted by the installed roadgen is taken.
            current = _known(_current_formats(target, opendrive), dropped, map_id)
            if set(formats) <= set(current):
                logger.info("map %s written to %s meanwhile", map_id, target)
                _discard(kept, formats)
                return map_id
            if set(present) <= set(formats):
                # Each rename moves a complete set: a reader never sees one half
                # written (only, between the two, none). The old set is moved
                # into a directory of its own, which nothing removes on its
                # own: if it can be neither replaced nor put back, whatever
                # goes wrong, it stays there for later runs to read.
                hold = Path(tempfile.mkdtemp(dir=root, prefix=f".{map_id}."))
                aside = hold / "old"
                replaced = False
                try:
                    if target.exists():
                        target.rename(aside)
                    if set(_known(_formats_in(aside), dropped, map_id)) <= set(formats):
                        out.rename(target)
                        replaced = True
                    else:
                        aside.rename(target)  # grown meanwhile: put it back
                except OSError as error:
                    # Only another run taking or filling the set's place is
                    # retried; anything else (permissions, a read-only file
                    # system) would fail again.
                    if error.errno not in _RACES:
                        raise
                    last_error = error
                finally:
                    if replaced:
                        shutil.rmtree(hold, ignore_errors=True)
                    else:
                        _put_back(aside, target)
                        if aside.exists():
                            logger.warning(
                                "map %s: kept the set it replaced in %s", map_id, hold
                            )
                            kept.append(hold)
                        else:
                            _remove_empty(hold)
                if replaced:
                    logger.info(
                        "wrote map %s (%s) to %s", map_id, ", ".join(formats), target
                    )
                    _discard(kept, formats)
                    return map_id
            present = _known(_held(root, target), dropped, map_id)
    raise RuntimeError(
        f"map {map_id} kept changing in {target} while written"
    ) from last_error


def _held(root: Path, target: Path) -> Dict[str, Any]:
    """The formats of the set at ``target`` and of every old set kept aside."""
    held = _formats_in(target)
    for leftover in sorted(root.glob(f".{target.name}.*/old")):
        held = {**held, **_formats_in(leftover)}
    return held


def _put_back(aside: Path, target: Path) -> None:
    """Return the old set at ``aside`` to ``target`` if it is still there and
    ``target`` is free; otherwise it stays, kept, where it is."""
    if aside.exists():
        try:
            aside.rename(target)
        except OSError:
            pass


def _remove_empty(directory: Path) -> None:
    try:
        directory.rmdir()
    except OSError:
        pass


def _discard(kept: List[Path], formats: Tuple[str, ...]) -> None:
    """Remove the old sets this run kept aside whose formats ``formats`` holds.

    Only this run's: another run's leftover may be a live run's scratch.
    """
    for keep in kept:
        if set(_formats_in(keep / "old")) <= set(formats):
            shutil.rmtree(keep, ignore_errors=True)


#: What a rename fails with when another run moved the set or put one in place.
_RACES = frozenset({errno.ENOENT, errno.EEXIST, errno.ENOTEMPTY})


def _known(
    formats: Mapping[str, Any], dropped: Set[str], map_id: str
) -> Dict[str, Any]:
    """``formats`` without those this version cannot write, warning of each."""
    unknown = sorted(n for n in formats if n not in MAP_FORMATS or n in dropped)
    for name in unknown:
        if name not in dropped:
            logger.warning(
                "map %s holds the format %r, which this version cannot write; "
                "it is dropped when the set is written again",
                map_id,
                name,
            )
            dropped.add(name)
    return {n: e for n, e in formats.items() if n in MAP_FORMATS and n not in dropped}


def _build(
    out: Path,
    map_id: str,
    map_name: str,
    opendrive: str,
    formats: Tuple[str, ...],
    required: Set[str],
    provided: Mapping[str, Path],
    given: Mapping[str, bytes],
) -> Tuple[str, ...]:
    """Write the set holding ``formats`` to the new directory ``out``.

    Returns the formats written: those the installed roadgen has no exporter
    for are left out with a warning, unless ``required``. The manifest is
    written last, so a set without it is incomplete.
    """
    converted = [name for name in formats if name not in provided and name not in given]
    roadgen = _import_roadgen(converted) if converted else None
    out.mkdir()
    (out / SOURCE_FILE).write_text(opendrive, encoding="utf-8")
    manifest: Dict[str, Any] = {
        "map_id": map_id,
        "map_name": map_name,
        "roadgen_version": "",
        "sanitized_sha256": "",
        "source": SOURCE_FILE,
        "ir": IR_FILE,
        "read_trace": READ_TRACE_FILE,
    }
    written: Dict[str, Dict[str, Any]] = {}
    if roadgen is not None:
        sanitized = out / READ_FILE
        text = sanitize_opendrive(opendrive)
        sanitized.write_text(text, encoding="utf-8")
        manifest["sanitized_sha256"] = _remember_sanitized_digest(opendrive, text)
        world_map = roadgen.read_opendrive(str(sanitized))
        for warning in world_map.read_warnings():
            logger.info("roadgen read %s: %s", map_name, warning)

        world_map.export_ir(str(out / IR_FILE))
        world_map.write_read_trace(str(out / READ_TRACE_FILE))
        manifest["roadgen_version"] = getattr(roadgen, "__version__", "")
        for name in converted:
            if name in required or _can_export(world_map, name):
                written[name] = _export(world_map, name, out)
            else:
                logger.warning(
                    "map %s holds the format %r, which the installed roadgen "
                    "cannot write; it is dropped",
                    map_id,
                    name,
                )
    else:
        _write_json(out / IR_FILE, {})
        _write_json(out / READ_TRACE_FILE, _EMPTY_TRACE)
    for name, path in provided.items():
        written[name] = _copy_provided(path, out / MAP_FORMATS[name])
    for name, data in given.items():
        written[name] = _write_given(data, out / MAP_FORMATS[name])
    formats = tuple(name for name in formats if name in written)
    manifest["formats"] = {name: written[name] for name in formats}
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return formats


def _can_export(world_map: Any, name: str) -> bool:
    return hasattr(world_map, f"export_{name}")


_EMPTY_TRACE: Dict[str, Any] = {"links": []}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _file_digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.digest()


def _provided_digests(
    provided: Mapping[str, Path], given: Mapping[str, bytes]
) -> Dict[str, bytes]:
    """The digests of what a set holds as given, for ``map_id_for``.

    A given file's projector is copied in beside it (``_copy_provided``) and
    changes how the map is read, so it is in the id too, under
    ``<format>:projector`` (no format name holds a colon). A file without one
    adds nothing, which keeps the ids of those sets as they were.
    """
    digests: Dict[str, bytes] = {}
    for name, path in provided.items():
        digests[name] = _file_digest(path)
        # Raises MapResolutionError for a git-lfs pointer, before any set is
        # built: left to propagate, it names the file and `git lfs pull`.
        projector = projector_info_path(path.parent)
        if projector is not None:
            digests[f"{name}:projector"] = _file_digest(projector)
    for name, data in given.items():
        digests[name] = hashlib.sha256(data).digest()
    return digests


def _copy_provided(source: Path, destination: Path) -> Dict[str, Any]:
    """Copy a given map file, and the projector beside it; its manifest entry.

    The trace is empty: nothing relates a given file to the OpenDRIVE.
    """
    shutil.copyfile(source, destination)
    trace = f"{destination.name}.trace.json"
    _write_json(destination.parent / trace, _EMPTY_TRACE)
    entry: Dict[str, Any] = {
        "path": destination.name,
        "trace": trace,
        "provided": True,
    }
    # Only the descriptor the run reads the map with: a link out of the map
    # directory is ignored there (maps.resolver.projector_info_path).
    projector = projector_info_path(source.parent)
    if projector is not None:
        shutil.copyfile(projector, destination.parent / PROJECTOR_FILE)
        entry["projector"] = PROJECTOR_FILE
    return entry


def _write_given(data: bytes, destination: Path) -> Dict[str, Any]:
    """Write a format given as bytes; its manifest entry, with an empty trace."""
    destination.write_bytes(data)
    trace = f"{destination.name}.trace.json"
    _write_json(destination.parent / trace, _EMPTY_TRACE)
    return {"path": destination.name, "trace": trace, "provided": True}


def _import_roadgen(converted: Iterable[str]) -> Any:
    try:
        import roadgen  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ImportError(
            f"converting the map to {sorted(converted)} needs roadgen, a "
            "dependency of autoware-carla-scenario on Linux x86_64 and aarch64, "
            "which is not installed here (pip install roadgen)"
        ) from exc
    return roadgen


def _export(world_map: Any, name: str, out: Path) -> Dict[str, Optional[str]]:
    """Write one format; returns its file and trace, relative to ``out``."""
    path = MAP_FORMATS[name]
    if name == "clipgt":
        clip_id = world_map.export_clipgt(str(out / path))
        return {"path": path, "trace": f"{path}/{clip_id}.clipgt.trace.json"}
    getattr(world_map, f"export_{name}")(str(out / path))
    return {"path": path, "trace": f"{path}.trace.json"}


def _formats_in(directory: Path) -> Dict[str, Any]:
    """The formats a complete set in ``directory`` holds; none if there is none."""
    formats = _read_manifest(directory).get("formats")
    return dict(formats) if isinstance(formats, dict) else {}


def _read_manifest(directory: Path) -> Dict[str, Any]:
    """The manifest of the complete set in ``directory``; empty if there is none."""
    try:
        manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return manifest if isinstance(manifest, dict) else {}


def _current_formats(directory: Path, opendrive: str) -> Dict[str, Any]:
    """:func:`_formats_in`, without the formats a roadgen other than the
    installed one converted (#2446), or converted from other text than
    ``sanitize_opendrive(opendrive)`` now gives (#3375).

    Those count as missing, so the set is written again -- its id unchanged,
    as the id digests the inputs -- with every converted format converted by
    the installed roadgen from what the installed sanitizer gives. A set whose
    manifest records no ``sanitized_sha256`` (one written before #3375) is
    converted again once, as one recording no ``roadgen_version`` is. The
    formats given rather than converted (``provided``) count as held whatever
    roadgen wrote the set, from whatever text. With no roadgen installed
    nothing can be converted again, and the set is taken as it is.
    """
    manifest = _read_manifest(directory)
    held = manifest.get("formats")
    formats: Dict[str, Any] = dict(held) if isinstance(held, dict) else {}
    converted = [
        name
        for name, entry in formats.items()
        if not (isinstance(entry, dict) and entry.get("provided"))
    ]
    if not converted:
        return formats
    installed = _installed_roadgen_version()
    if installed is None:
        return formats
    set_version = str(manifest.get("roadgen_version") or "")
    if not converted_by_another_roadgen(set_version, installed):
        set_digest = str(manifest.get("sanitized_sha256") or "")
        if set_digest == _sanitized_digest(opendrive):
            return formats
        logger.info(
            "map %s: the set records %s sanitized_sha256 than the installed "
            "sanitizer produces; converting %s again",
            directory.name,
            "another" if set_digest else "no",
            ", ".join(sorted(converted)),
        )
        return {name: entry for name, entry in formats.items() if name not in converted}
    logger.info(
        "map %s: %s converted by roadgen %s, not the installed %s; converting "
        "them again",
        directory.name,
        ", ".join(sorted(converted)),
        set_version or "(unknown)",
        installed or "(unknown)",
    )
    return {name: entry for name, entry in formats.items() if name not in converted}


#: ``sha256(sanitize_opendrive(opendrive))`` by the sanitizer and the raw
#: OpenDRIVE's SHA-256: sanitizing a large map takes a while (~0.4 s for the
#: 9 MB nishishinjuku fixture, against ~5 ms to hash it), and every export call
#: checks the set it would reuse against it. The sanitizer is in the key, so a
#: replaced one is never answered for by the other. Only the top-level
#: ``sanitize_opendrive`` object is: patching one of its helpers leaves stale
#: entries, so a test doing that clears this cache. Kept small: a process sees
#: few maps.
_SANITIZED_DIGESTS: Dict[Tuple[Callable[[str], str], str], str] = {}
_SANITIZED_DIGESTS_MAX = 8


def _sanitized_key(opendrive: str) -> Tuple[Callable[[str], str], str]:
    raw = hashlib.sha256(opendrive.encode()).hexdigest()
    return (sanitize_opendrive, raw)


def _store_sanitized_digest(key: Tuple[Callable[[str], str], str], digest: str) -> None:
    if len(_SANITIZED_DIGESTS) >= _SANITIZED_DIGESTS_MAX:
        _SANITIZED_DIGESTS.clear()
    _SANITIZED_DIGESTS[key] = digest


def _sanitized_digest(opendrive: str) -> str:
    """The SHA-256 (hex) of what roadgen reads of ``opendrive``: the text
    ``sanitize_opendrive`` gives, as a set's manifest records it
    (``sanitized_sha256``)."""
    key = _sanitized_key(opendrive)
    digest = _SANITIZED_DIGESTS.get(key)
    if digest is None:
        digest = hashlib.sha256(sanitize_opendrive(opendrive).encode()).hexdigest()
        _store_sanitized_digest(key, digest)
    return digest


def _remember_sanitized_digest(opendrive: str, sanitized: str) -> str:
    """The SHA-256 (hex) of ``sanitized``, ``sanitize_opendrive(opendrive)``
    just computed, remembered for :func:`_sanitized_digest`."""
    digest = hashlib.sha256(sanitized.encode()).hexdigest()
    _store_sanitized_digest(_sanitized_key(opendrive), digest)
    return digest


def _installed_roadgen_version() -> Optional[str]:
    """The installed roadgen's ``__version__``, as a set's manifest records it
    (``""`` when it states none); ``None`` when roadgen is not installed."""
    try:
        import roadgen  # noqa: PLC0415
    except ImportError:
        return None
    return str(getattr(roadgen, "__version__", "") or "")
