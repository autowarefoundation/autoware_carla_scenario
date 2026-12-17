"""First-party projects this package imports have to be declared, and found.

``uv sync`` installs every member of a workspace, so a sibling lands on
``sys.path`` whether or not anything asked for it.  The omission only surfaces
once the package is resolved on its own -- which is what
``authoring.wheelhouse`` does: it resolves the lockfile into wheels, an
undeclared dependency is not in the resolution, its wheel is never downloaded,
and the scenario runner started from the resulting venv dies on a
``ModuleNotFoundError``.

The converter, ``autoware_lanelet2_to_opendrive``, was such a dependency once.
It is not any more: Lanelet2 and OpenDRIVE are loaded as two independent
coordinate systems, and nothing the package ships may import it again.  With it
gone, the workspace's members are this package and ``stl_driver``, the STL
policy (built by maturin from Rust).  This package never depends on it, so
installing the framework needs no Rust toolchain, and every module
``stl_driver`` ships imports only the standard library, itself, or a
distribution it declares.  ``commonroad_metrics`` is a project of its own,
excluded from the workspace (it runs as a process).  The member list is pinned
below: adding a member is a deliberate change that has to bring the same
checks for its imports.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

# tomllib landed in 3.11, and 3.10 is still the floor of the supported range.
# Branching on sys.version_info rather than catching ImportError keeps mypy from
# reading the fallback as a redefinition when it checks against 3.11+.
if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - only taken on 3.10
    import tomli as tomllib

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_WORKSPACE_ROOT = _PACKAGE_ROOT.parent
_SRC = _PACKAGE_ROOT / "src"
_STL_DRIVER_ROOT = _WORKSPACE_ROOT / "stl_driver"
_STL_DRIVER_SRC = _STL_DRIVER_ROOT / "src"


def _canonical(name: str) -> str:
    """Normalise a distribution name the way PEP 503 does."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _manifest(directory: Path) -> dict:
    return tomllib.loads((directory / "pyproject.toml").read_text())


#: The converter's top-level module and distribution.
_CONVERTER_MODULE = "autoware_lanelet2_to_opendrive"
_CONVERTER_DISTRIBUTION = "autoware-lanelet2-to-opendrive"


def _sources() -> dict:
    """The `[tool.uv.sources]` that apply here: the root's, overridden by ours."""

    def table(directory: Path) -> dict:
        return _manifest(directory).get("tool", {}).get("uv", {}).get("sources", {})

    return {**table(_WORKSPACE_ROOT), **table(_PACKAGE_ROOT)}


def _declared(directory: Path = _PACKAGE_ROOT) -> set[str]:
    """Every distribution the project in *directory* requires, canonicalised."""
    project = _manifest(directory)["project"]
    requirements = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        requirements.extend(extra)
    # A requirement starts with the name and ends at the first version
    # specifier, extras bracket, marker or space.
    return {
        _canonical(re.split(r"[\[<>=!~;\s]", text, maxsplit=1)[0])
        for text in requirements
    }


def _imported_top_level_modules(src: Path = _SRC) -> dict[str, set[Path]]:
    """Map each top-level module the shipped sources under *src* import to where from."""
    found: dict[str, set[Path]] = {}

    def record(name: str, path: Path) -> None:
        found.setdefault(name.split(".")[0], set()).add(path.relative_to(src))

    for path in sorted(src.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    record(alias.name, path)
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                record(node.module, path)
    return found


def test_the_workspace_members_are_pinned() -> None:
    """A new member needs its imports declared, as ``stl_driver``'s are below."""
    members = _manifest(_WORKSPACE_ROOT)["tool"]["uv"]["workspace"]["members"]
    assert members == [_PACKAGE_ROOT.name, _STL_DRIVER_ROOT.name]


def test_the_framework_does_not_depend_on_stl_driver() -> None:
    """Installing the framework must not need the Rust toolchain stl_driver's
    build does."""
    assert "stl-driver" not in _declared()


#: Top-level modules of stl_driver's declared distributions, by distribution.
_STL_DRIVER_MODULES = {
    "carla-driver-interface": "carla_driver_interface",
    "numpy": "numpy",
}


def test_stl_driver_imports_only_what_it_declares() -> None:
    declared = _declared(_STL_DRIVER_ROOT)
    assert declared == set(
        _STL_DRIVER_MODULES
    ), "map each new stl_driver dependency to its top-level module here"
    allowed = set(sys.stdlib_module_names) | {"stl_driver", "__future__"}
    allowed |= set(_STL_DRIVER_MODULES.values())
    stray = {
        name: sorted(map(str, paths))
        for name, paths in _imported_top_level_modules(_STL_DRIVER_SRC).items()
        if name not in allowed
    }
    assert not stray, f"stl_driver imports undeclared modules: {stray}"


def test_the_converter_is_not_imported() -> None:
    """Lanelet2 and OpenDRIVE are two frames of their own; no mapping is shared."""
    importers = _imported_top_level_modules().get(_CONVERTER_MODULE)
    assert (
        not importers
    ), f"{_CONVERTER_MODULE} is imported by {sorted(map(str, importers))}"


def test_the_converter_is_not_a_dependency() -> None:
    assert _canonical(_CONVERTER_DISTRIBUTION) not in _declared()
    assert not any(
        _canonical(name) == _canonical(_CONVERTER_DISTRIBUTION) for name in _sources()
    ), f"{_CONVERTER_DISTRIBUTION} still has a [tool.uv.sources] entry"
