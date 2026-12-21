"""The CARLA release the framework targets, and the client it selects for it."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from autoware_carla_scenario import carla_release
from autoware_carla_scenario.carla_release import (
    CARLA_REF_ENV,
    client_server_mismatch,
    version_family,
)


@pytest.mark.parametrize(
    ("version", "family"),
    [
        ("1.0", "1"),
        ("1.0-82c52a7c2", "1"),
        ("1.0-82c52a7c2-dirty", "1"),
        ("1.1", "1"),
        ("0.10.0", "0.10"),
        ("0.10.0-185-g0a5ce0d5b", "0.10"),
        ("0.9.16", "0.9"),
        (" 1.0 ", "1"),
    ],
)
def test_version_family(version: str, family: str) -> None:
    assert version_family(version) == family


def test_one_family_matches() -> None:
    assert client_server_mismatch("1.0", "1.0-82c52a7c2") is None
    assert client_server_mismatch("0.10.0", "0.10.0-185-g0a5ce0d5b") is None


def test_a_mismatch_names_the_client_to_select(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CARLA_REF_ENV, "1.0")
    problem = client_server_mismatch("1.0", "0.10.0")
    assert problem is not None
    assert f"{CARLA_REF_ENV}=1.0" in problem  # what is selected
    assert f"{CARLA_REF_ENV}=ue5-dev" in problem  # what the server wants
    problem = client_server_mismatch("0.10.0", "1.0")
    assert problem is not None
    assert f"{CARLA_REF_ENV}=1.0" in problem


def test_an_unknown_family_asks_for_the_servers_branch() -> None:
    problem = client_server_mismatch("1.0", "2.0")
    assert problem is not None
    assert "branch the server was built from" in problem


def test_the_default_is_left_to_a_choice_made(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CARLA_REF_ENV, "ue58-dev")
    carla_release.select_default_client()
    assert os.environ[CARLA_REF_ENV] == "ue58-dev"
    monkeypatch.delenv(CARLA_REF_ENV)
    carla_release.select_default_client()
    assert os.environ[CARLA_REF_ENV] == carla_release.DEFAULT_CARLA_REF


@pytest.mark.parametrize("value", ["", " ", "\t\n"])
def test_an_empty_choice_is_no_choice(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """typesafe_carla reads an empty value as its own default, ue5-dev (#2778)."""
    monkeypatch.setenv(CARLA_REF_ENV, value)
    carla_release.select_default_client()
    assert os.environ[CARLA_REF_ENV] == carla_release.DEFAULT_CARLA_REF


def test_importing_the_package_selects_the_10_client() -> None:
    """Before typesafe_carla is imported, so its LibCarla is the 1.0 one."""
    env = {k: v for k, v in os.environ.items() if k != CARLA_REF_ENV}
    code = (
        "import os, sys, autoware_carla_scenario.server;"
        f"print(os.environ['{CARLA_REF_ENV}'])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.strip().splitlines()[-1] == "1.0"


@pytest.mark.parametrize(
    ("ref", "family", "steer", "lock", "scale", "most"),
    [
        ("1.0", "1", 1.0, 53.0, 1.0, 10.0),
        ("ue58-dev", "1", 1.0, 53.0, 1.0, 10.0),
        ("ue5-dev", "0.10", 2.0, 56.0, 20.5, 2.0),
        ("0.10.0", "0.10", 2.0, 56.0, 20.5, 2.0),
        ("", "0.10", 2.0, 56.0, 20.5, 2.0),  # typesafe_carla's own default
    ],
)
def test_the_servers_physics_follow_the_selected_client(
    monkeypatch: pytest.MonkeyPatch,
    ref: str,
    family: str,
    steer: float,
    lock: float,
    scale: float,
    most: float,
) -> None:
    monkeypatch.setenv(CARLA_REF_ENV, ref)
    assert carla_release.server_family() == family
    assert carla_release.default_steer_exponent() == steer
    assert carla_release.default_max_steer_angle_deg() == lock
    assert carla_release.walker_speed_scale() == scale
    assert carla_release.walker_max_speed_mps() == most


def test_mini_carla_is_told_by_its_server_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mini-carla speaks ue58-dev's RPC, so its family is CARLA 1.0's; its
    version string tells it apart (#3522)."""
    monkeypatch.setattr(carla_release, "_server_version", None)
    assert not carla_release.server_is_mini_carla()
    carla_release.note_server_version("1.0.0-mini-carla")
    assert carla_release.server_is_mini_carla()
    carla_release.note_server_version("1.0-82c52a7c2")
    assert not carla_release.server_is_mini_carla()
    carla_release.note_server_version(None)
    assert not carla_release.server_is_mini_carla()


def test_a_batch_selects_the_client_its_cases_agree_on() -> None:
    mini = {"config": {"server": {"backend": "mini_carla"}}}
    carla = {"config": {"server": {"backend": "carla"}}}
    ref = carla_release.batch_client_ref
    assert ref([mini, mini]) == carla_release.MINI_CARLA_CLIENT_REF
    assert ref([mini], {"OTHER": "1"}) == carla_release.MINI_CARLA_CLIENT_REF
    # CARLA's client is the environment's.
    assert ref([carla]) is None
    assert ref([{"config": {}}, {"config": {"server": None}}]) is None
    # Cases that need different clients: none selected for them.
    assert ref([mini, carla]) is None
    assert ref([]) is None
    # A case without a resolved config says nothing of its backend.
    assert ref([mini, {"config": None}, {}]) == carla_release.MINI_CARLA_CLIENT_REF
    assert ref([{"config": None}]) is None
    # launcher.env's choice wins.
    assert ref([mini], {CARLA_REF_ENV: "1.0"}) is None


def test_selecting_a_client_forgets_the_loaded_library(tmp_path: Path) -> None:
    import typesafe_carla

    shipped = str(Path(typesafe_carla.__file__).parent / "_native" / "lib.so")
    env = {carla_release.CARLA_LIB_ENV: shipped}
    carla_release.select_client("ue58-dev", env)
    assert env == {CARLA_REF_ENV: "ue58-dev"}
    own = str(tmp_path / "lib.so")
    env = {carla_release.CARLA_LIB_ENV: own}
    carla_release.select_client("ue58-dev", env)
    assert env == {CARLA_REF_ENV: "ue58-dev", carla_release.CARLA_LIB_ENV: own}
