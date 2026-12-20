#!/usr/bin/env python3
"""Shrink an installed virtualenv down to what running the code needs.

Two passes, both aimed at third-party manylinux wheels rather than at anything
this repository controls:

* delete what only a test runner or compiler reads -- byte-code caches,
  vendored test suites, C headers and Cython sources.  Configuration files
  stay wherever they are (:data:`PRUNE_KEEP_SUFFIXES`): a scenario package's
  Hydra config groups can be called ``tests`` or ``include`` too.  Type stubs
  stay: the
  image runs the scenario check, whose ty reads every ``.pyi`` in the
  virtualenv (some packages ship their API only as stubs) and whose mypy reads
  the standard library from its bundled typeshed (:data:`PRUNE_KEEP_TREES`);
* run ``strip --strip-unneeded`` over the bundled shared objects, which the
  wheels for scipy, numpy and OpenCV ship unstripped.

Stripping is verified rather than trusted.  GNU binutils up to and including
2.40 (the version in Debian bookworm) rewrites some shared objects into a
layout the kernel's ELF loader rejects with

    ELF load command address/offset not page-aligned

-- scipy's bundled OpenBLAS, whose LOAD segments leave large gaps between file
offset and virtual address, is one such object.  So every stripped file is
re-read and restored from a backup unless its LOAD segments still satisfy the
loader's requirement.  A newer binutils simply strips everything and restores
nothing.

The argument is a virtualenv, or -- as the Dockerfile uses it -- one layer's
worth of one: the tree that ``venv-layer.sh capture`` exported.  Slimming each
layer separately is what keeps a stripped shared object in the layer that
installed it instead of duplicating it into a later one.

Usage: slim-venv.py <venv-dir>
"""

from __future__ import annotations

import shutil
import struct
import subprocess
import sys
from pathlib import Path

#: Directories that only a test runner, compiler or type checker reads.
PRUNE_DIRS = frozenset({"__pycache__", "tests", "include"})
#: Files that only a compiler reads.  Not ``.pyi``: the image runs the scenario
#: check, and ty resolves imports from stubs.  simple-lanelet2 ships
#: ``lanelet2.core``, ``lanelet2.geometry`` and the rest only as ``.pyi``
#: beside its extension module, and OpenCV's API is only in
#: ``cv2/__init__.pyi`` -- without them ``import lanelet2.geometry`` is
#: ``import-not-found`` and the runner refuses the built-in ``cut_in`` (#3139).
#: Nor only the stub-only ones: where a ``.pyi`` sits beside a ``.py``, ty reads
#: the stub, not the source (numpy's), so dropping it would change what the
#: check reports.  All of them together are a few MB.
PRUNE_SUFFIXES = (".pyx", ".pxd", ".a")
#: Files inside a pruned directory that run-time code imports, relative to
#: site-packages.  numpy 2 moved part of ``numpy.testing`` into its own test
#: suite -- ``numpy/testing/_private/utils.py`` imports ``pd_NA`` from
#: ``numpy._core.tests._natype`` -- so pruning that file breaks every package
#: that imports ``numpy.testing``, scipy among them.  The directory has no
#: ``__init__.py``; the one file is enough for the import to resolve.
PRUNE_KEEP = frozenset({"numpy/_core/tests/_natype.py"})
#: Files that the directory pass keeps, with their parents, wherever they are.
#: A directory's name does not say whose it is: a scenario package's Hydra
#: config groups are directories of YAML, and ``scenario-new`` with the
#: scenario name ``tests`` makes ``conf/scenario/tests/default.yaml`` (a
#: ``conf/include`` group is no different).  Run-time code reads configuration,
#: while test runners and compilers read code, so the configuration formats are
#: kept and the code around them still goes -- a vendored test suite's one JSON
#: fixture (scipy.stats has one) costs nothing next to the suite (#3846).
PRUNE_KEEP_SUFFIXES = (".yaml", ".yml", ".json")
#: Directories, relative to site-packages, that neither pass touches.  The
#: image runs mypy (the scenario check's always-false comparisons and failing
#: ``%`` formats), and mypy reads the standard library from the typeshed it
#: bundles -- ``.pyi`` stubs plus the ``stdlib/VERSIONS`` table.  Without the
#: stubs every mypy run stops with "Failed to find builtin module 'typing',
#: perhaps typeshed is broken?", which the check reports only as a warning
#: rather than a failure (#1542, #3136).
PRUNE_KEEP_TREES = frozenset({"mypy/typeshed"})
#: The page sizes a Linux kernel maps segments at, smallest first: x86-64 has
#: 4 KiB pages, while an aarch64 kernel may be built for 4, 16 or 64 KiB, and
#: an image runs under whichever its host has.
PAGE_SIZES = (4096, 16384, 65536)

_PT_LOAD = 1


def load_segments(path: Path) -> list[tuple[int, int]] | None:
    """Return ``(p_offset, p_vaddr)`` for each PT_LOAD segment.

    ``None`` means the file could not be read as a 64-bit ELF object, in which
    case the caller should leave it alone rather than guess.
    """
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2:
        return None  # not ELF, or not ELFCLASS64

    endian = "<" if data[5] == 1 else ">"
    (e_phoff,) = struct.unpack_from(f"{endian}Q", data, 0x20)
    e_phentsize, e_phnum = struct.unpack_from(f"{endian}HH", data, 0x36)
    if e_phentsize < 56 or e_phoff + e_phnum * e_phentsize > len(data):
        return None

    segments = []
    for index in range(e_phnum):
        offset = e_phoff + index * e_phentsize
        p_type = struct.unpack_from(f"{endian}I", data, offset)[0]
        if p_type != _PT_LOAD:
            continue
        p_offset, p_vaddr = struct.unpack_from(f"{endian}QQ", data, offset + 8)
        segments.append((p_offset, p_vaddr))
    return segments


def page_alignment(path: Path) -> int:
    """The largest of :data:`PAGE_SIZES` *path*'s segments are congruent at.

    Each PT_LOAD segment's offset and address have to agree modulo the page
    size for the loader to map it.  0 means not even at 4 KiB -- or not an
    object to judge at all.
    """
    segments = load_segments(path)
    if not segments:
        return 0
    aligned = 0
    for page in PAGE_SIZES:
        if all(offset % page == vaddr % page for offset, vaddr in segments):
            aligned = page
    return aligned


def is_loadable(path: Path) -> bool:
    """Whether the ELF loader will accept *path*'s segment layout (4 KiB pages)."""
    return page_alignment(path) > 0


def prune_directory(directory: Path, keep: set[Path]) -> None:
    """Delete *directory*, except the paths in *keep* and their parents."""
    if not any(directory in path.parents for path in keep):
        shutil.rmtree(directory, ignore_errors=True)
        return
    for child in list(directory.iterdir()):
        if child in keep:
            continue
        if child.is_dir() and not child.is_symlink():
            prune_directory(child, keep)
        else:
            child.unlink(missing_ok=True)


def prune(site: Path) -> None:
    """Delete the build-time-only files under *site*."""
    trees = {site / relative for relative in PRUNE_KEEP_TREES}
    trees = {tree for tree in trees if tree.is_dir() and not tree.is_symlink()}

    def kept_tree(path: Path) -> bool:
        return path in trees or any(tree in path.parents for tree in trees)

    # A kept tree is kept whole: prune_directory spares a kept directory, and
    # neither pass descends into one.
    keep = {site / relative for relative in PRUNE_KEEP if (site / relative).is_file()}
    keep |= {
        path
        for path in site.rglob("*")
        if path.name.endswith(PRUNE_KEEP_SUFFIXES)
        and path.is_file()
        and PRUNE_DIRS.intersection(path.relative_to(site).parts[:-1])
    }
    keep |= trees
    for directory in sorted(
        (
            p
            for p in site.rglob("*")
            if p.is_dir() and p.name in PRUNE_DIRS and not kept_tree(p)
        ),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        prune_directory(directory, keep)
    # Materialised before deleting: unlinking while the walk is still open is
    # asking the directory iterator to cope with entries vanishing under it.
    for path in list(site.rglob("*")):
        if (
            path.is_file()
            and path.name.endswith(PRUNE_SUFFIXES)
            and not kept_tree(path)
        ):
            path.unlink(missing_ok=True)


def shared_objects(site: Path) -> list[Path]:
    """Every shared object under *site*, in a stable order."""
    return sorted(
        path
        for path in site.rglob("*")
        if path.is_file() and not path.is_symlink() and ".so" in path.suffixes
    )


def strip_all(site: Path) -> list[Path]:
    """Strip every shared object, restoring any that strip made unloadable.

    Returns the objects that were restored.
    """
    restored = []
    for path in shared_objects(site):
        # Stripping must keep the object loadable on every kernel it already
        # was: an aarch64 object linked for 64 KiB pages has to stay congruent
        # at 64 KiB, not merely at 4 KiB. Judged from the object itself, not
        # from the machine running this script.
        alignment = page_alignment(path)
        if not alignment:
            continue  # not ours to judge -- leave it exactly as it came
        backup = path.with_name(path.name + ".prestrip")
        shutil.copy2(path, backup)
        result = subprocess.run(
            ["strip", "--strip-unneeded", str(path)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or page_alignment(path) < alignment:
            backup.replace(path)
            restored.append(path)
        else:
            backup.unlink()
    return restored


def directory_size(path: Path) -> int:
    """Total size of every regular file under *path*."""
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main(argv: list[str]) -> int:
    """Slim the virtualenv named on the command line."""
    if len(argv) != 2:
        print(f"usage: {argv[0]} <venv-dir>", file=sys.stderr)
        return 2

    venv = Path(argv[1])
    sites = sorted(venv.glob("lib/python*/site-packages"))
    if len(sites) != 1:
        # Every layer installs something importable, so an empty tree here means
        # the capture went wrong -- the characteristic failure of the split, and
        # not something to slim quietly past.
        print(
            f"{venv}: expected one lib/python*/site-packages, found {len(sites)}",
            file=sys.stderr,
        )
        return 1
    (site,) = sites

    before = directory_size(site)
    prune(site)
    after_prune = directory_size(site)
    restored = strip_all(site)
    after_strip = directory_size(site)

    mib = 1024 * 1024
    print(f"site-packages: {before / mib:.0f} MiB")
    print(f"  after pruning build-time files: {after_prune / mib:.0f} MiB")
    print(f"  after stripping shared objects: {after_strip / mib:.0f} MiB")
    for path in restored:
        print(f"  kept unstripped (strip produced an unloadable object): {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
