"""Merge coverage files and grade them (openodd's merge).

A bucket is covered when its hits -- or the seconds, metres or entries the
item's ``cover_by`` names -- reach its ``target``; an item's grade is its
covered buckets over those inside the ODD; a group's grade is the mean of its
items'. An item defined differently in different runs is reported once per
definition (``name#2``). See ``docs/coverage.md``.

``scenario-coverage`` is openodd's ``openodd-coverage``: the report, and with
``--export-cod`` each run's ODD samples as an OpenODD COD (:mod:`.cod`).

The files are read as this framework writes them now
(:func:`~.collector.with_measure_versions`): one written before #2800 named a
versioned measure's item for its version but left its attribute bare in the
cells, samples and case, and is read with the attribute named for its
version too, so it joins the files written since (docs/odd.md, "Measure
versions").  :func:`load_coverage_files` and :func:`load_and_merge` here do
that, and ``scenario-coverage`` reads its files through them.  They read
one file at a time, so that a file nested too deep for the JSON decoder is
skipped with a warning, as openodd skips other unreadable files, instead of
ending the whole read (#3745).
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Optional, Sequence

import openodd.report as _report
from openodd.cod import export_cods
from openodd.report import load_coverage_files as _load_coverage_files
from openodd.report import main as _main
from openodd.report import (
    COVERAGE_FILE_GLOB,
    COVERAGE_SCHEMAS,
    CoverageReport,
    MergedEntry,
    find_coverage_files,
    merge_coverage,
)

from .collector import with_measure_versions

__all__ = [
    "COVERAGE_FILE_GLOB",
    "COVERAGE_SCHEMAS",
    "CoverageReport",
    "MergedEntry",
    "export_cods",
    "find_coverage_files",
    "load_and_merge",
    "load_coverage_files",
    "main",
    "merge_coverage",
]

# openodd's: its warnings for the files it skips, and the one here.
_logger = logging.getLogger(_report.__name__)


def load_coverage_files(paths: Iterable[Path]) -> list[tuple[Path, dict[str, Any]]]:
    """openodd's :func:`~openodd.report.load_coverage_files`, each document
    read with its measures' versions (:func:`~.collector.with_measure_versions`).

    A file found twice -- under a directory and named on its own, or under
    a directory given twice (``coverage_from: [outputs, outputs/run0]``) --
    is read once: counted twice, its run inflated the hits and the grade
    (#3247).

    The files are read one at a time: openodd's loader skips a file it
    cannot read with a warning, but lets a ``RecursionError`` (JSON nested
    too deep for the decoder) through, which ended the whole read.  Such a
    file is as unreadable as a corrupt one, and skipped as one (#2955,
    #3745); the others are still read."""
    seen: set[str] = set()
    loaded: list[tuple[Path, dict[str, Any]]] = []
    for found in find_coverage_files(paths):
        # realpath(), not resolve(): a symlink loop named like a coverage
        # file made resolve() raise RuntimeError on Python 3.10-3.12.
        key = os.path.realpath(found)
        if key in seen:
            continue
        seen.add(key)
        if not Path(found).is_file():
            # A directory the glob matched (``d_coverage.json/``), or a
            # symlink loop: openodd's loader, given a directory on its own,
            # would search it again and read what is inside twice; its
            # single call found either unreadable.
            _logger.warning("coverage: skipping unreadable %s", found)
            continue
        try:
            documents = _load_coverage_files([found])
        except RecursionError:
            _logger.warning("coverage: skipping unreadable %s", found, exc_info=True)
            continue
        loaded.extend((path, with_measure_versions(doc)) for path, doc in documents)
    return loaded


def load_and_merge(paths: Iterable[Path]) -> CoverageReport:
    """Find the coverage files under *paths*, read them as
    :func:`load_coverage_files` does, and merge them."""
    return merge_coverage([doc for _, doc in load_coverage_files(paths)])


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``scenario-coverage``: openodd's ``openodd-coverage``, under this name.

    Ctrl-C prints one line, not a traceback, and exits 130 (#2778).  Its
    files are read by :func:`load_coverage_files` here: openodd's command
    reads them through its module's ``load_coverage_files``, which is set to
    this one while it runs (openodd has no hook for it).
    """
    # Its own function's type, not this one's: set by name.
    setattr(_report, "load_coverage_files", load_coverage_files)  # noqa: B010
    try:
        return _main(argv, prog="scenario-coverage")
    except KeyboardInterrupt:
        print("scenario-coverage: interrupted", file=sys.stderr)  # noqa: T201
        return 130
    finally:
        _report.load_coverage_files = _load_coverage_files


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
