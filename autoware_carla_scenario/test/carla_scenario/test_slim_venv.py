"""Unit tests for the image-slimming helper shipped with the packing action.

The helper strips the bundled shared objects of third-party manylinux wheels,
which is only safe because it checks the result: GNU binutils up to 2.40 (the
version in Debian bookworm, the image's base) rewrites some objects -- scipy's
bundled OpenBLAS among them -- into a layout the kernel's ELF loader rejects
with "ELF load command address/offset not page-aligned".  These tests cover the
check that spots that, since a false negative silently ships a broken image.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / ".github"
    / "actions"
    / "pack-scenario-image"
    / "slim-venv.py"
)

_PT_LOAD = 1
_PT_NOTE = 4
_EHDR_SIZE = 64
_PHDR_SIZE = 56


@pytest.fixture(scope="module")
def slim() -> ModuleType:
    """Import the helper by path -- it ships with the action, not the package."""
    spec = importlib.util.spec_from_file_location("slim_venv", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _elf64(segments: list[tuple[int, int, int]]) -> bytes:
    """Build a minimal little-endian ELF64 object with the given program headers.

    Each segment is ``(p_type, p_offset, p_vaddr)``; nothing else is filled in,
    because nothing else is read.
    """
    header = bytearray(_EHDR_SIZE)
    header[0:4] = b"\x7fELF"
    header[4] = 2  # ELFCLASS64
    header[5] = 1  # ELFDATA2LSB
    struct.pack_into("<Q", header, 0x20, _EHDR_SIZE)  # e_phoff
    struct.pack_into("<HH", header, 0x36, _PHDR_SIZE, len(segments))

    body = bytearray()
    for p_type, p_offset, p_vaddr in segments:
        phdr = bytearray(_PHDR_SIZE)
        struct.pack_into("<I", phdr, 0, p_type)
        struct.pack_into("<QQ", phdr, 8, p_offset, p_vaddr)
        body += phdr
    return bytes(header + body)


def test_congruent_segments_are_loadable(slim: ModuleType, tmp_path: Path) -> None:
    """Offset and address agreeing modulo the page size is what the loader wants."""
    path = tmp_path / "good.so"
    path.write_bytes(_elf64([(_PT_LOAD, 0x1000, 0x1000), (_PT_LOAD, 0x2AE0, 0x3AE0)]))
    assert slim.is_loadable(path)


def test_alignment_is_the_largest_page_size_that_fits(
    slim: ModuleType, tmp_path: Path
) -> None:
    """aarch64 kernels may use 16 or 64 KiB pages, so the coarsest fit counts."""
    cases = {
        0x3AE0: 4096,  # 0x2AE0 vs 0x3AE0: congruent at 4 KiB only
        0x12AE0: 65536,  # 0x10000 apart: every page size
        0x6AE0: 16384,  # 0x4000 apart: 4 and 16 KiB
    }
    for vaddr, expected in cases.items():
        path = tmp_path / f"{vaddr:x}.so"
        path.write_bytes(_elf64([(_PT_LOAD, 0x0, 0x0), (_PT_LOAD, 0x2AE0, vaddr)]))
        assert slim.page_alignment(path) == expected


def test_misaligned_segment_is_rejected(slim: ModuleType, tmp_path: Path) -> None:
    """This is exactly what a bad strip produces, and what the loader refuses."""
    path = tmp_path / "bad.so"
    path.write_bytes(_elf64([(_PT_LOAD, 0x1000, 0x1000), (_PT_LOAD, 0x2AE0, 0x3B00)]))
    assert not slim.is_loadable(path)


def test_non_load_segments_are_ignored(slim: ModuleType, tmp_path: Path) -> None:
    """Only PT_LOAD is mapped, so only PT_LOAD has to be congruent."""
    path = tmp_path / "note.so"
    path.write_bytes(_elf64([(_PT_LOAD, 0x1000, 0x1000), (_PT_NOTE, 0x2AE0, 0x3B00)]))
    assert slim.is_loadable(path)


def test_non_elf_file_is_left_alone(slim: ModuleType, tmp_path: Path) -> None:
    """An unreadable layout means "do not touch", not "assume it is fine"."""
    path = tmp_path / "not-an-object.so"
    path.write_bytes(b"#!/bin/sh\necho hello\n")
    assert slim.load_segments(path) is None
    assert not slim.is_loadable(path)


def test_object_without_load_segments_is_left_alone(
    slim: ModuleType, tmp_path: Path
) -> None:
    """Nothing to verify means nothing to strip."""
    path = tmp_path / "empty.so"
    path.write_bytes(_elf64([(_PT_NOTE, 0x1000, 0x1000)]))
    assert not slim.is_loadable(path)


def test_prune_removes_test_suites(slim: ModuleType, tmp_path: Path) -> None:
    suite = tmp_path / "pkg" / "tests"
    suite.mkdir(parents=True)
    (suite / "test_pkg.py").write_text("")
    (tmp_path / "pkg" / "_speedups.pyx").write_text("")
    slim.prune(tmp_path)
    assert not suite.exists()
    assert not (tmp_path / "pkg" / "_speedups.pyx").exists()


def test_prune_keeps_config_groups_named_like_pruned_dirs(
    slim: ModuleType, tmp_path: Path
) -> None:
    """A Hydra config group called ``tests`` or ``include`` is not a test suite.

    The directory pass used to delete them with the rest, so a slim image lost
    the scenario's configs (#3846).  The code beside a kept file still goes.
    """
    conf = tmp_path / "scenario_pkg" / "conf"
    kept = [
        conf / "scenario" / "tests" / "default.yaml",
        conf / "scenario" / "cut_in" / "tests" / "fast.yml",
        conf / "include" / "weather.yaml",
        conf / "include" / "nested" / "values.json",
    ]
    pruned = [
        tmp_path / "pkg" / "tests" / "test_pkg.py",
        tmp_path / "pkg" / "include" / "pkg.h",
        tmp_path / "scipy" / "stats" / "tests" / "test_stats.py",
        tmp_path / "scipy" / "stats" / "tests" / "data" / "ref.csv",
    ]
    fixture = tmp_path / "scipy" / "stats" / "tests" / "data" / "ref.json"
    for path in kept + pruned + [fixture]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    slim.prune(tmp_path)
    assert [path for path in kept if not path.is_file()] == []
    assert [path for path in pruned if path.exists()] == []
    assert not (tmp_path / "pkg" / "tests").exists()
    assert not (tmp_path / "pkg" / "include").exists()
    assert fixture.is_file()


def test_prune_keeps_a_scaffolded_tests_scenario(
    slim: ModuleType, tmp_path: Path
) -> None:
    """``scenario-new`` with the scenario name ``tests``, as in #3846."""
    from autoware_carla_scenario.scaffold import (  # noqa: PLC0415
        create_scenario_package,
    )

    create_scenario_package(
        "unit_checks_pkg", scenario_name="tests", output_dir=tmp_path / "out"
    )
    sources = next((tmp_path / "out").rglob("unit_checks_pkg/conf")).parent
    site = tmp_path / "site"
    shutil.copytree(sources, site / "unit_checks_pkg")
    configs = sorted(
        path.relative_to(site) for path in (site / "unit_checks_pkg").rglob("*.yaml")
    )
    assert Path("unit_checks_pkg/conf/scenario/tests/default.yaml") in configs
    slim.prune(site)
    assert (
        sorted(
            path.relative_to(site)
            for path in (site / "unit_checks_pkg").rglob("*.yaml")
        )
        == configs
    )


def test_prune_keeps_what_numpy_testing_imports(
    slim: ModuleType, tmp_path: Path
) -> None:
    """numpy 2's ``numpy.testing`` imports ``numpy._core.tests._natype``."""
    suite = tmp_path / "numpy" / "_core" / "tests"
    (suite / "data").mkdir(parents=True)
    (suite / "_natype.py").write_text("pd_NA = None\n")
    (suite / "test_core.py").write_text("")
    (suite / "data" / "fixture.csv").write_text("")
    (suite / "__pycache__").mkdir()
    slim.prune(tmp_path)
    assert sorted(p.name for p in suite.iterdir()) == ["_natype.py"]


def test_prune_keeps_mypys_typeshed(slim: ModuleType, tmp_path: Path) -> None:
    """The image runs mypy, which reads the standard library from its typeshed.

    Pruning those stubs leaves mypy stopping with "Failed to find builtin
    module 'typing', perhaps typeshed is broken?", and the scenario check's
    mypy codes unchecked, with only a warning (#1542, #3136).  The whole tree stays -- stubs, the
    ``VERSIONS`` table, and directories with pruned names alike -- while the
    rest of mypy is pruned like any other package.
    """
    typeshed = tmp_path / "mypy" / "typeshed"
    kept = [
        typeshed / "stdlib" / "typing.pyi",
        typeshed / "stdlib" / "VERSIONS",
        typeshed / "stdlib" / "collections" / "abc.pyi",
        typeshed / "stubs" / "mypy-extensions" / "mypy_extensions.pyi",
        typeshed / "stdlib" / "include" / "kept.pyi",
    ]
    pruned = [
        tmp_path / "mypy" / "nodes.pyx",
        tmp_path / "mypy" / "__pycache__" / "nodes.cpython-312.pyc",
        tmp_path / "pkg" / "__init__.pxd",
    ]
    for path in kept + pruned:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    slim.prune(tmp_path)
    assert [path for path in kept if not path.is_file()] == []
    assert [path for path in pruned if path.exists()] == []


def test_kept_tree_survives_a_pruned_parent(
    slim: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kept tree inside a directory the directory pass removes stays whole."""
    monkeypatch.setattr(slim, "PRUNE_KEEP_TREES", frozenset({"pkg/tests/typeshed"}))
    stub = tmp_path / "pkg" / "tests" / "typeshed" / "stdlib" / "typing.pyi"
    stub.parent.mkdir(parents=True)
    stub.write_text("")
    (tmp_path / "pkg" / "tests" / "test_pkg.py").write_text("")
    slim.prune(tmp_path)
    assert stub.is_file()
    assert not (tmp_path / "pkg" / "tests" / "test_pkg.py").exists()


def test_prune_keeps_stub_only_modules(slim: ModuleType, tmp_path: Path) -> None:
    """ty resolves a module from its stub; some packages ship nothing else.

    simple-lanelet2 ships ``lanelet2.core``, ``lanelet2.geometry`` and the rest
    only as ``.pyi`` beside its one extension module.  Pruning them made the scenario check refuse the
    built-in ``cut_in`` in a slim image with "Cannot resolve imported module
    `lanelet2.geometry`" (#3139).
    """
    kept = [
        tmp_path / "lanelet2" / "__init__.py",
        tmp_path / "lanelet2" / "__init__.pyi",
        tmp_path / "lanelet2" / "_lanelet2.abi3.so",
        tmp_path / "lanelet2" / "core.pyi",
        tmp_path / "lanelet2" / "geometry.pyi",
        # A subpackage that is a stub alone, with no source beside it.
        tmp_path / "stubbed" / "__init__.py",
        tmp_path / "stubbed" / "__init__.pyi",
        tmp_path / "stubbed" / "sub" / "__init__.pyi",
    ]
    for path in kept:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    slim.prune(tmp_path)
    assert [path for path in kept if not path.is_file()] == []


def test_prune_keeps_stubs_beside_their_sources(
    slim: ModuleType, tmp_path: Path
) -> None:
    """A stub beside its ``.py`` stays too: ty reads the stub, not the source.

    numpy ships both, and its stubs say more than its sources do, so dropping
    them would change what the scenario check reports.  The compiler-only
    files beside them still go.
    """
    kept = [
        tmp_path / "numpy" / "__init__.py",
        tmp_path / "numpy" / "__init__.pyi",
        tmp_path / "numpy" / "linalg" / "linalg.py",
        tmp_path / "numpy" / "linalg" / "linalg.pyi",
    ]
    pruned = [
        tmp_path / "numpy" / "random" / "_generator.pyx",
        tmp_path / "numpy" / "random" / "c_distributions.pxd",
        tmp_path / "numpy" / "random" / "lib" / "libnpyrandom.a",
    ]
    for path in kept + pruned:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    slim.prune(tmp_path)
    assert [path for path in kept if not path.is_file()] == []
    assert [path for path in pruned if path.exists()] == []


def test_ty_resolves_lanelet2_after_pruning(slim: ModuleType, tmp_path: Path) -> None:
    """The installed lanelet2, pruned as the image prunes it, still type-checks.

    The same program the image build checks with ty (the Dockerfile's last
    check), run on a pruned copy of the real package put ahead of the
    environment's own.
    """
    import lanelet2  # noqa: PLC0415 - only to find the installed package

    from autoware_carla_scenario.typecheck.check import ty_binary  # noqa: PLC0415

    binary = ty_binary()
    assert binary is not None, "ty is a dependency of the framework"
    site = tmp_path / "site"
    shutil.copytree(Path(lanelet2.__file__).parent, site / "lanelet2")
    slim.prune(site)
    program = tmp_path / "program.py"
    program.write_text("import lanelet2.geometry\n\nlanelet2.geometry.distance\n")
    done = subprocess.run(
        [
            binary,
            "check",
            "--python",
            sys.executable,
            "--config-file",
            os.devnull,
            "--extra-search-path",
            str(site),
            "--no-progress",
            "--output-format",
            "concise",
            str(program),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_image_build_checks_ty_on_stub_only_modules() -> None:
    """The image build runs ty on the stub-only modules, and fails if it reports.

    The unit tests above only cover the rule; the build is where a rule that
    drops a stub ty needs would be caught for the packages the image holds.
    """
    dockerfile = (_SCRIPT.parent / "Dockerfile").read_text()
    check = dockerfile[dockerfile.index("RUN --mount=type=tmpfs,target=/opt/venv") :]
    check = check[: check.index("\n\n")]
    assert "/opt/venv/bin/ty check --python /opt/venv/bin/python" in check
    assert "import lanelet2.geometry" in check
    assert "lanelet2.geometry.distance" in check
    assert "exit 1" in check.split("/opt/venv/bin/ty check", 1)[1]
