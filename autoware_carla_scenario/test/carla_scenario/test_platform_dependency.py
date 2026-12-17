"""The dependencies Pyodide lacks are imported where they are used (#3570).

grpcio, OpenCV, Z3, ty and mypy are marked out of the dependencies on
``sys_platform == 'emscripten'``: importing the framework and its run module
must not import them, and the code that needs one fails naming it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import autoware_carla_scenario
from autoware_carla_scenario import platform_dependency
from autoware_carla_scenario.platform_dependency import (
    MissingPlatformDependency,
    import_dependency,
    missing_dependency,
)

#: Blocks the marked-out modules where the framework's own code imports them.
#: carla-driver-interface < 2.9 imports grpc itself (its protocol module);
#: that is its own fix, so only the framework's imports are blocked here.
_BLOCKER = textwrap.dedent(
    """
    import importlib.abc
    import sys
    import traceback

    BLOCKED = {"grpc", "cv2", "z3", "ty", "mypy"}
    SEEN = []

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name.split(".")[0] not in BLOCKED:
                return None
            frames = [
                f
                for f in traceback.extract_stack()
                if "<frozen" not in f.filename and "importlib" not in f.filename
            ]
            caller = frames[-2].filename
            if caller.startswith(PACKAGE_DIR):
                SEEN.append(f"{name} from {caller}:{frames[-2].lineno}")
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, Blocker())
    """
)


#: The framework's own source directory, with a trailing separator: a caller
#: is the framework's when its file is under it. (Matching a path component
#: instead would also catch the virtual environment of a checkout that happens
#: to be named `autoware_carla_scenario`.)
_PACKAGE_DIR = str(Path(autoware_carla_scenario.__file__).resolve().parent) + os.sep


def _run(body: str) -> None:
    code = f"PACKAGE_DIR = {_PACKAGE_DIR!r}\n" + _BLOCKER + textwrap.dedent(body)
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_run_imports_without_the_marked_out_dependencies() -> None:
    _run(
        """
        import autoware_carla_scenario
        import autoware_carla_scenario.autoware_bridge
        import autoware_carla_scenario.driver
        import autoware_carla_scenario.entity
        import autoware_carla_scenario.examples.run
        import autoware_carla_scenario.sweeper.relations
        assert not SEEN, SEEN
        """
    )


def test_the_egodriver_client_names_grpcio() -> None:
    _run(
        """
        import autoware_carla_scenario.driver as driver
        from autoware_carla_scenario.platform_dependency import (
            MissingPlatformDependency,
        )
        try:
            driver.EgoDriverGrpcClient
        except MissingPlatformDependency as error:
            assert "grpcio" in str(error), error
            assert "egodriver client" in str(error), error
        else:
            raise AssertionError("imported without grpc")
        """
    )


def test_the_relations_name_z3_solver() -> None:
    _run(
        """
        from autoware_carla_scenario.platform_dependency import (
            MissingPlatformDependency,
        )
        from autoware_carla_scenario.sweeper import relations
        try:
            relations._z3()
        except MissingPlatformDependency as error:
            assert "z3-solver" in str(error), error
            assert "sweep.relations" in str(error), error
        else:
            raise AssertionError("imported without z3")
        """
    )


def test_import_dependency_returns_the_module() -> None:
    assert import_dependency("json", "json", "a test").__name__ == "json"


def test_a_missing_dependency_names_the_distribution_and_the_feature() -> None:
    with pytest.raises(MissingPlatformDependency) as info:
        import_dependency("no_such_module_3570", "no-such-dist", "the feature")
    assert str(info.value) == "the feature needs no-such-dist, which is not installed"
    assert info.value.name == "no_such_module_3570"
    assert isinstance(info.value, ImportError)


def test_on_emscripten_the_error_says_there_is_no_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform_dependency.sys, "platform", "emscripten")
    error = missing_dependency("grpcio", "the gRPC transport")
    assert str(error) == (
        "the gRPC transport needs grpcio, which is not installed"
        " (there is no build of it for emscripten)"
    )
