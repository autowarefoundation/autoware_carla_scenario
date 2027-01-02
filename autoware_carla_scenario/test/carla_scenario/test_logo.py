"""The Scenario Editor serves copies of the docs' logo files: they must match."""

from __future__ import annotations

from pathlib import Path

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_LOGO = _REPOSITORY_ROOT / "autoware_carla_scenario" / "docs" / "assets" / "logo"
_EDITOR_PUBLIC = _REPOSITORY_ROOT / "web_editor" / "app" / "public"


@pytest.mark.parametrize("name", ["favicon.svg", "icon-light.svg", "icon-dark.svg"])
def test_editor_logo_matches_the_docs(name: str) -> None:
    assert (_EDITOR_PUBLIC / name).read_bytes() == (_LOGO / name).read_bytes()
