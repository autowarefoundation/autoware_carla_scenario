"""The Scenario Editor's ssv2 import: scenarios converted in one call, on a
Lanelet2 map kept between calls.

The editor's preview worker (``web_editor/app/src/preview/python/boot.py``)
calls :func:`import_scenarios` with every scenario of a drop or a folder and
the map the open draft is on.  Reading a city's Lanelet2 map and building its
routing graph is most of an import's time, so the worker keeps the last map
read (:class:`EditorMaps`) and the next import on it -- in the same call or a
later one -- converts on it without reading it again.

* A map is held by the editor's key for it (``sourceKey`` in
  ``web_editor/app/src/map/maps.ts``) and the SHA-256 of its files: the
  ``.osm``, the ``.xodr`` and the ``map_projector_info.yaml`` beside the
  ``.osm``.  A map stored again under its name, or a file changed in place,
  is read anew.
* Only the last map is held: a city's, with its routing graph, is hundreds of
  megabytes of a wasm heap that cannot pass 4 GiB.  The one held is let go
  before another is read.
* What a conversion keeps is its own.  A :class:`~.convert.LoadedMap` holds
  the map, its routing graph and the traffic rules, which a conversion only
  reads; catalogs, parameters, diagnostics and the rest are made anew for
  each scenario (:func:`~.convert.convert_source`).  So a scenario converts
  to the same document and diagnostics, byte for byte, on a map kept or on
  one read for it (``test_ssv2_editor_import.py``).

Pure Python, so it is tested natively; the worker adds only the files.
"""

from __future__ import annotations

import hashlib
import json
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from ..coordinate.projection import PROJECTOR_INFO_FILENAME
from .convert import Conversion, LoadedMap, MapFiles, convert_text
from .tree import Ssv2Error

__all__ = [
    "EditorMaps",
    "ImportJob",
    "ImportResult",
    "import_scenarios",
    "map_digest",
    "results_json",
]

_CHUNK = 1 << 20


def map_digest(lanelet2: Union[str, Path], xodr: Optional[Union[str, Path]]) -> str:
    """The SHA-256 of the map's files, as the converter reads them: the
    ``.osm``, the ``.xodr`` (if any) and the ``map_projector_info.yaml``
    beside the ``.osm`` (if any), each told from the next by its length.

    Raises:
        OSError: If the ``.osm`` or a given ``.xodr`` cannot be read.
    """
    osm = Path(lanelet2)
    digest = hashlib.sha256()
    projector = osm.parent / PROJECTOR_INFO_FILENAME
    for path in (osm, None if xodr is None else Path(xodr), projector):
        if path is None or (path is projector and not path.is_file()):
            digest.update(b"-")
            continue
        digest.update(b"+%d:" % path.stat().st_size)
        with path.open("rb") as f:
            while chunk := f.read(_CHUNK):
                digest.update(chunk)
    return digest.hexdigest()


class EditorMaps:
    """The last map the editor imported on, by its key and content; see the
    module docstring."""

    def __init__(self) -> None:
        self._key: Optional[tuple[str, str]] = None
        self._held: Optional[LoadedMap] = None

    @property
    def held(self) -> Optional[tuple[str, str]]:
        """The editor's key and the digest of the map held, if one is."""
        return self._key if self._held is not None else None

    def get(
        self,
        map_key: str,
        lanelet2: Union[str, Path],
        xodr: Optional[Union[str, Path]] = None,
    ) -> LoadedMap:
        """The map of these files: the one held when it is the map of
        *map_key* with these files' content and has been read, else a new one
        (read when a conversion first needs it), held from now on."""
        key = (map_key, map_digest(lanelet2, xodr))
        if self._key == key and self._held is not None and self._held.loaded:
            return self._held
        # Let the last map go before another is read.
        self._key = self._held = None
        # Not the process's shared maps (``coordinate.map_cache``): the worker
        # writes the files anew for each import, so the map would be held
        # there under a key no later import has.
        # A map that fails to load fails once per call, not once per scenario;
        # it is not loaded, so the next call reads it again.
        held = LoadedMap.of_files(lanelet2, xodr, cached=False, keep_failure=True)
        self._key, self._held = key, held
        return held

    def clear(self) -> None:
        """Let the map held go."""
        self._key = self._held = None


@dataclass(frozen=True)
class ImportJob:
    """One scenario to convert: its file name, and the names of the files it
    may name besides itself (its catalogs, a distribution's scenario)."""

    scenario: str
    others: Sequence[str] = ()


@dataclass
class ImportResult:
    """What one scenario converted to, or why it did not."""

    scenario: str
    conversions: list[Conversion] = field(default_factory=list)
    #: Why the scenario was not converted; ``None`` when it was.
    error: Optional[str] = None


def import_scenarios(
    files_dir: Union[str, Path],
    jobs: Sequence[ImportJob],
    *,
    lanelet2: Union[str, Path],
    xodr: Optional[Union[str, Path]],
    map_block: Mapping[str, str],
    map_key: str,
    maps: Optional[EditorMaps] = None,
) -> list[ImportResult]:
    """Convert each of *jobs*, whose files are in *files_dir*, on the map
    files given; one :class:`ImportResult` per job, in order.

    *map_block* is the documents' map block as the editor names the map
    (``group`` / ``name``, or the ``lanelet2_path`` / ``xodr_path`` it knows
    the user's own files by); *map_key* the editor's key for the map, by
    which *maps* keeps it (a new :class:`EditorMaps` by default: the map is
    read once for this call).  A scenario that cannot be converted is one
    result with its :attr:`~ImportResult.error`; the others convert.
    """
    maps = maps if maps is not None else EditorMaps()
    directory = Path(files_dir)
    try:
        loaded: Optional[LoadedMap] = maps.get(map_key, lanelet2, xodr)
        unread: Optional[str] = None
    except Exception:  # the map's files cannot be read: every job says so
        loaded, unread = None, traceback.format_exc()
    map_files = MapFiles(
        group=map_block.get("group"),
        name=map_block.get("name"),
        lanelet2=str(lanelet2),
        xodr=None if xodr is None else str(xodr),
        write_paths=False,
    )
    out = []
    for job in jobs:
        if loaded is None:
            out.append(ImportResult(job.scenario, error=unread))
            continue
        try:
            conversions = _convert(directory, job, map_files, loaded)
        except Ssv2Error as e:
            out.append(ImportResult(job.scenario, error=str(e)))
        except Exception:  # one scenario's failure is its own
            out.append(ImportResult(job.scenario, error=traceback.format_exc()))
        else:
            out.append(ImportResult(job.scenario, conversions))
    return out


def _convert(
    directory: Path, job: ImportJob, map_files: MapFiles, loaded: LoadedMap
) -> list[Conversion]:
    for name in (job.scenario, *job.others):
        if Path(name).name != name or name in ("", ".", ".."):
            raise Ssv2Error(f"not a file name: {name}")
    others = [directory / name for name in sorted(set(job.others))]
    path = directory / job.scenario
    return convert_text(
        path.read_text(encoding="utf-8"),
        path.name,
        referenced={p.name: p.read_text(encoding="utf-8") for p in others},
        map_files=map_files,
        catalog_files=[
            str(p) for p in others if p.suffix in (".xosc", ".yaml", ".yml")
        ],
        loaded_map=loaded,
    )


def results_json(results: Sequence[ImportResult], map_block: Mapping[str, str]) -> str:
    """*results* as the editor reads them: per scenario, its documents as the
    Scenario IR's YAML with what was said of each, or its error.

    A map of the user's own is named in each document by the file names in
    *map_block*, as the editor writes it."""
    from ..authoring.persistence import dump_document_yaml  # noqa: PLC0415

    paths = {
        k: map_block[k] for k in ("lanelet2_path", "xodr_path") if map_block.get(k)
    }

    def named_map(document: Any) -> Any:
        if not paths:
            return document
        return document.model_copy(
            update={"map": document.map.model_copy(update=paths)}
        )

    def one(result: ImportResult) -> dict[str, Any]:
        if result.error is not None:
            return {"scenario": result.scenario, "error": result.error}
        return {
            "scenario": result.scenario,
            "conversions": [
                {
                    "document": dump_document_yaml(named_map(c.document)),
                    "diagnostics": [
                        {"severity": d.severity, "path": d.path, "message": d.message}
                        for d in c.diagnostics
                    ],
                }
                for c in result.conversions
            ],
        }

    return json.dumps([one(r) for r in results])
