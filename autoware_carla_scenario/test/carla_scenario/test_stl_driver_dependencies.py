"""stl_driver must not require an older carla-driver-interface than the framework,
and is released under the framework's version.

``stl_driver`` is a member of the workspace, and its policy also loads in the scenario's own process (``driver.transport=direct``), and its
out-of-process server talks to the framework over the same contract.  Its
``carla-driver-interface`` range is meant to be the framework's; this test keeps
the lower bound from falling behind when the framework's is raised.

It also keeps torch out of it.  The policy runs on a Rust core through a PyO3
binding built by maturin, in the workspace's environment, and a torch
dependency coming back would bring gigabytes with it.
"""

from __future__ import annotations

import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

# tomllib landed in 3.11, and 3.10 is still the floor of the supported range.
if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - only taken on 3.10
    import tomli as tomllib

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_WORKSPACE_ROOT = _PACKAGE_ROOT.parent
_STL_DRIVER_ROOT = _WORKSPACE_ROOT / "stl_driver"

_DISTRIBUTION = "carla-driver-interface"


def _requirement(directory: Path) -> Requirement:
    """The project's own requirement on carla-driver-interface."""
    manifest = tomllib.loads((directory / "pyproject.toml").read_text())
    matches = [
        requirement
        for requirement in map(Requirement, manifest["project"]["dependencies"])
        if requirement.name.lower().replace("_", "-") == _DISTRIBUTION
    ]
    assert (
        len(matches) == 1
    ), f"{directory.name} declares {_DISTRIBUTION} {len(matches)} times"
    return matches[0]


def _lower_bound(requirement: Requirement) -> Version:
    bounds = [
        Version(specifier.version)
        for specifier in requirement.specifier
        if specifier.operator in (">=", "==", "~=")
    ]
    assert bounds, f"{requirement} has no lower bound"
    return max(bounds)


def test_stl_driver_lower_bound_is_at_least_the_frameworks() -> None:
    framework = _requirement(_PACKAGE_ROOT)
    stl_driver = _requirement(_STL_DRIVER_ROOT)
    assert _lower_bound(stl_driver) >= _lower_bound(framework), (
        f"stl_driver requires {stl_driver}, older than the framework's {framework}; "
        "raise it in stl_driver/pyproject.toml and re-lock with `uv lock`"
    )


def test_stl_driver_lower_bound_is_inside_the_frameworks_range() -> None:
    """So a version satisfying both ranges exists."""
    framework = _requirement(_PACKAGE_ROOT)
    stl_driver = _requirement(_STL_DRIVER_ROOT)
    assert stl_driver.specifier.contains(_lower_bound(stl_driver)), stl_driver
    assert framework.specifier.contains(
        _lower_bound(stl_driver)
    ), f"stl_driver's {stl_driver} lower bound is outside the framework's {framework}"


#: Distributions the policy ran on before its Rust core, and must not again.
_RETIRED = ("torch", "stlcgpp")


def test_stl_driver_does_not_depend_on_torch() -> None:
    manifest = tomllib.loads((_STL_DRIVER_ROOT / "pyproject.toml").read_text())
    names = {
        Requirement(text).name.lower().replace("_", "-")
        for text in manifest["project"]["dependencies"]
    }
    assert not names & set(_RETIRED), names & set(_RETIRED)


def test_stl_driver_is_a_workspace_member_built_by_maturin() -> None:
    manifest = tomllib.loads((_STL_DRIVER_ROOT / "pyproject.toml").read_text())
    assert manifest["build-system"]["build-backend"] == "maturin"
    root = tomllib.loads((_WORKSPACE_ROOT / "pyproject.toml").read_text())
    assert "stl_driver" in root["tool"]["uv"]["workspace"]["members"]
    assert not (
        _STL_DRIVER_ROOT / "uv.lock"
    ).exists(), "the workspace's uv.lock is the one lock"


def _version(directory: Path) -> str:
    version: str = tomllib.loads((directory / "pyproject.toml").read_text())["project"][
        "version"
    ]
    return version


def test_stl_driver_is_released_under_the_frameworks_version() -> None:
    """stl-driver is published with the framework, under its version: the
    release workflow bumps both (``.github/workflows/release.yml``), and its
    stl-driver jobs refuse a release whose versions differ."""
    assert _version(_STL_DRIVER_ROOT) == _version(_PACKAGE_ROOT)


def test_the_release_bumps_stl_drivers_version_too() -> None:
    workflow = (_WORKSPACE_ROOT / ".github" / "workflows" / "release.yml").read_text()
    assert "stl_driver/pyproject.toml" in workflow
    assert (
        "git add autoware_carla_scenario/pyproject.toml stl_driver/pyproject.toml uv.lock"
        in workflow
    )
