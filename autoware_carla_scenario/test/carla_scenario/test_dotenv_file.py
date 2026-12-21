"""The run's ``.env``: a file that cannot be read is skipped, named (#3921)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from autoware_carla_scenario import dotenv_file
from autoware_carla_scenario.dotenv_file import load_run_dotenv

VAR = "ACS_TEST_DOTENV_FILE"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run from the test's own directory, with *VAR* unset and restored
    after the test whatever the .env sets it to (``delenv`` alone records
    nothing for an absent variable)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setenv(VAR, "")
    monkeypatch.delenv(VAR)


def test_a_valid_dotenv_is_loaded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".env").write_text(f"{VAR}=/opt/café/CarlaUnreal.sh\n")
    assert load_run_dotenv() == str(tmp_path / ".env")
    assert os.environ[VAR] == "/opt/café/CarlaUnreal.sh"
    assert capsys.readouterr().err == ""


def test_a_dotenv_that_is_not_utf8_is_skipped_with_a_warning_naming_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_bytes(
        f"ACS_TEST_DOTENV_FIRST=1\n{VAR}=/opt/café/CarlaUnreal.sh\n".encode("latin-1")
    )
    assert load_run_dotenv() == str(dotenv)
    # Nothing of it is loaded, not even the lines before the bad byte.
    assert "ACS_TEST_DOTENV_FIRST" not in os.environ
    assert VAR not in os.environ
    err = capsys.readouterr().err
    assert err.startswith(f"Warning: ignoring {dotenv}: not UTF-8")
    assert err.count("\n") == 1


def test_a_dotenv_in_a_parent_directory_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".env").write_bytes(b"X=\xe9\n")
    run_dir = tmp_path / "a" / "b"
    run_dir.mkdir(parents=True)
    monkeypatch.chdir(run_dir)
    load_run_dotenv()
    assert f"Warning: ignoring {tmp_path / '.env'}: " in capsys.readouterr().err


def test_an_unreadable_dotenv_is_skipped_with_a_warning_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(f"{VAR}=x\n")

    # chmod 000 does not stop root, so the read fails the way it would.
    def unreadable(path: str, **_: object) -> bool:
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(dotenv_file, "load_dotenv", unreadable)
    assert load_run_dotenv() == str(dotenv)
    assert VAR not in os.environ
    assert capsys.readouterr().err == (
        f"Warning: ignoring {dotenv}: cannot read it (Permission denied)\n"
    )


def test_a_directory_named_dotenv_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".env").mkdir()
    load_run_dotenv()  # find_dotenv passes over a directory
    # Even handed one, nothing is raised or loaded.
    monkeypatch.setattr(dotenv_file, "run_dotenv_path", lambda: str(tmp_path / ".env"))
    assert load_run_dotenv() == str(tmp_path / ".env")
    assert capsys.readouterr().err == ""


def test_no_dotenv_loads_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    # tmp_path is under the basetemp, which may sit in a tree with a .env;
    # only the absence of an error is asserted then.
    load_run_dotenv()
    assert "Warning" not in capsys.readouterr().err
