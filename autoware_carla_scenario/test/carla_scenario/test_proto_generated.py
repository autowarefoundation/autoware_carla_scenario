"""The generated ``AutowareBridge`` protobuf modules match their proto.

The alpasim ``egodriver`` contract is checked by carla-driver-interface, which
vendors and generates it.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest


_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_COMPILE_SCRIPT = _PACKAGE_ROOT / "scripts" / "compile_protos.py"


def _load_compiler():
    """Import ``scripts/compile_protos.py`` as a module."""
    spec = importlib.util.spec_from_file_location("_compile_protos", _COMPILE_SCRIPT)
    assert spec is not None and spec.loader is not None  # noqa: S101
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_generated_modules_are_up_to_date() -> None:
    """Regenerating from the protos must not change the committed output."""
    pytest.importorskip(
        "grpc_tools", reason="grpcio-tools is only installed with the dev dependencies"
    )
    compiler = _load_compiler()
    assert compiler._check() == 0, (  # noqa: SLF001
        "Generated protobuf modules are stale. Run: "
        "uv run python autoware_carla_scenario/scripts/compile_protos.py"
    )


def _group(compiler, tmp_path: Path, name: str, proto: str):
    """A one-proto group under *tmp_path*, its output holding a stale module."""
    root = tmp_path / f"{name}_protos"
    root.mkdir()
    (root / f"{name}.proto").write_text(proto)
    output = tmp_path / "pkg" / name / "_proto"
    output.mkdir(parents=True)
    (output / "stale_pb2.py").write_text("# committed\n")
    return compiler.ProtoGroup(
        proto_files=(f"{name}.proto",),
        grpc_service_proto=None,
        output_dir=output,
        header="# test header\n",
        contract_label="a test contract",
        proto_root=root,
    )


_GOOD = 'syntax = "proto3";\npackage good;\nmessage Ok { int32 x = 1; }\n'
_BAD = 'syntax = "proto3";\npackage bad;\nmessage Broken { int32 x = ; }\n'


def test_a_failed_regeneration_leaves_every_output_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """protoc failing on a later group deletes no output, the earlier groups'
    included, and leaves no staging directory behind (#2795)."""
    pytest.importorskip(
        "grpc_tools", reason="grpcio-tools is only installed with the dev dependencies"
    )
    compiler = _load_compiler()
    good = _group(compiler, tmp_path, "good", _GOOD)
    bad = _group(compiler, tmp_path, "bad", _BAD)
    monkeypatch.setattr(compiler, "GROUPS", (good, bad))

    with pytest.raises(SystemExit, match="protoc failed"):
        compiler.main([])

    for group in (good, bad):
        assert sorted(p.name for p in group.output_dir.iterdir()) == ["stale_pb2.py"]
        assert sorted(p.name for p in group.output_dir.parent.iterdir()) == ["_proto"]


def test_a_regeneration_replaces_the_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip(
        "grpc_tools", reason="grpcio-tools is only installed with the dev dependencies"
    )
    compiler = _load_compiler()
    good = _group(compiler, tmp_path, "good", _GOOD)
    monkeypatch.setattr(compiler, "GROUPS", (good,))

    assert compiler.main([]) == 0

    assert sorted(p.name for p in good.output_dir.iterdir()) == [
        "__init__.py",
        "good_pb2.py",
        "good_pb2.pyi",
    ]
    assert sorted(p.name for p in good.output_dir.parent.iterdir()) == ["_proto"]
    assert (good.output_dir / "good_pb2.py").read_text().startswith("# test header\n")


def test_a_regeneration_keeps_the_outputs_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The staging directory is made 0700; the swapped-in output must have the
    old output's mode, or a new directory's when there was none."""
    pytest.importorskip(
        "grpc_tools", reason="grpcio-tools is only installed with the dev dependencies"
    )
    compiler = _load_compiler()
    kept = _group(compiler, tmp_path, "kept", _GOOD.replace("good", "kept"))
    kept.output_dir.chmod(0o750)
    new = _group(compiler, tmp_path, "new", _GOOD.replace("good", "new"))
    shutil.rmtree(new.output_dir)
    monkeypatch.setattr(compiler, "GROUPS", (kept, new))

    assert compiler.main([]) == 0

    mask = os.umask(0o022)
    os.umask(mask)
    assert stat.S_IMODE(kept.output_dir.stat().st_mode) == 0o750
    assert stat.S_IMODE(new.output_dir.stat().st_mode) == 0o777 & ~mask
