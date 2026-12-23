"""The run's ``.env``: a file that cannot be read is skipped, named (#3921)."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pytest
from dotenv import dotenv_values

from autoware_carla_scenario import dotenv_file
from autoware_carla_scenario.dotenv_file import load_run_dotenv

VAR = "ACS_TEST_DOTENV_FILE"
#: Every variable a test's .env defines.
DEFINED = (
    VAR,
    "ACS_TEST_DOTENV_FIRST",
    "ACS_TEST_DOTENV_NUL",
    "ACS_TEST_DOTENV_BARE",
    "ACS_TEST_DOTENV_EXPORTED",
    "X",
)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run from the test's own directory, with every variable a test's .env
    defines unset and restored after the test whatever the .env sets it to
    (``delenv`` alone records nothing for an absent variable)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    for name in DEFINED:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def _search_only_below(monkeypatch: pytest.MonkeyPatch, top: Path) -> None:
    """Have the .env search stop at *top*: a test that finds no .env of its
    own must not find one the basetemp's parents hold."""

    def bounded() -> str:
        here = Path.cwd()
        for directory in (here, *here.parents):
            if (directory / ".env").is_file():
                return str(directory / ".env")
            if directory == top:
                break
        return ""

    monkeypatch.setattr(dotenv_file, "run_dotenv_path", bounded)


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
    def unreadable(path: str) -> dict[str, str]:
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(dotenv_file, "_dotenv_values", unreadable)
    assert load_run_dotenv() == str(dotenv)
    assert VAR not in os.environ
    assert capsys.readouterr().err == (
        f"Warning: ignoring {dotenv}: cannot read it (Permission denied)\n"
    )


def test_a_directory_named_dotenv_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".env").mkdir()
    _search_only_below(monkeypatch, tmp_path)
    assert load_run_dotenv() == ""  # the search passes over a directory
    # Even handed one, nothing is raised, loaded or warned about.
    monkeypatch.setattr(dotenv_file, "run_dotenv_path", lambda: str(tmp_path / ".env"))
    assert load_run_dotenv() == str(tmp_path / ".env")
    assert capsys.readouterr().err == ""


def test_no_dotenv_loads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _search_only_below(monkeypatch, tmp_path)
    assert load_run_dotenv() == ""
    assert capsys.readouterr().err == ""


@pytest.mark.skipif(sys.platform == "win32", reason="a cwd cannot be removed")
def test_a_removed_working_directory_loads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """os.getcwd() fails in a removed directory: no ``.env``, nothing raised."""
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    with pytest.raises(FileNotFoundError):
        os.getcwd()
    assert dotenv_file.run_dotenv_path() == ""
    assert load_run_dotenv() == ""
    assert capsys.readouterr().err == ""


def test_a_value_with_a_nul_byte_skips_the_whole_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """putenv() refuses a NUL byte; the variables before it are not set
    either, rather than half the file."""
    dotenv = tmp_path / ".env"
    dotenv.write_bytes(b'ACS_TEST_DOTENV_FIRST=1\nACS_TEST_DOTENV_NUL="a\x00b"\n')
    assert load_run_dotenv() == str(dotenv)
    assert "ACS_TEST_DOTENV_FIRST" not in os.environ
    assert "ACS_TEST_DOTENV_NUL" not in os.environ
    assert capsys.readouterr().err == (
        f"Warning: ignoring {dotenv}: the value of ACS_TEST_DOTENV_NUL "
        "holds a NUL byte\n"
    )


def test_a_name_with_an_equals_sign_skips_the_whole_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """python-dotenv takes a quoted name as it is, ``=`` included, which
    putenv() refuses."""
    dotenv = tmp_path / ".env"
    dotenv.write_text("ACS_TEST_DOTENV_FIRST=1\n'X=Y'=2\n")
    assert load_run_dotenv() == str(dotenv)
    assert "ACS_TEST_DOTENV_FIRST" not in os.environ
    assert capsys.readouterr().err == (
        f"Warning: ignoring {dotenv}: 'X=Y' is not a variable name\n"
    )


def test_an_exported_variable_wins_and_is_not_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """As load_dotenv(override=False): an exported variable is left as it is
    (so a value the file gives it that putenv() would refuse does not matter),
    and the file's ${VAR} expands to the exported value."""
    monkeypatch.setenv("X", "exported")
    (tmp_path / ".env").write_bytes(b'X="a\x00b"\n' + f"{VAR}=${{X}}\n".encode())
    load_run_dotenv()
    assert os.environ["X"] == "exported"
    assert os.environ[VAR] == "exported"
    assert capsys.readouterr().err == ""


def test_python_dotenv_disabled_loads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "True")
    (tmp_path / ".env").write_text(f"{VAR}=x\n")
    assert load_run_dotenv() == str(tmp_path / ".env")
    assert VAR not in os.environ


def test_the_warning_reaches_a_strict_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path that is not UTF-8 (a lone surrogate) is escaped for a stderr
    that cannot write it, not a UnicodeEncodeError in the handler."""
    run_dir = tmp_path / os.fsdecode(b"caf\xe9")
    run_dir.mkdir()
    (run_dir / ".env").write_bytes(b"X=\xe9\n")
    monkeypatch.chdir(run_dir)
    raw = io.BytesIO()
    stderr = io.TextIOWrapper(raw, encoding="utf-8", errors="strict")
    monkeypatch.setattr(sys, "stderr", stderr)
    load_run_dotenv()
    stderr.flush()
    assert raw.getvalue().decode() == (
        f"Warning: ignoring {tmp_path}/caf\\udce9/.env: "
        "not UTF-8 (invalid continuation byte at byte 2)\n"
    )


def test_a_value_the_file_system_encoding_cannot_hold_skips_the_whole_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """os.environ encodes in the file system encoding, which need not be
    UTF-8; one it cannot encode in is not set half way through the file."""

    def ascii_only(text: str) -> bytes:
        return text.encode("ascii")

    monkeypatch.setattr(os, "fsencode", ascii_only)
    monkeypatch.setattr(sys, "getfilesystemencoding", lambda: "ascii")
    dotenv = tmp_path / ".env"
    dotenv.write_text(f"ACS_TEST_DOTENV_FIRST=1\n{VAR}=\u65e5\n", encoding="utf-8")
    assert load_run_dotenv() == str(dotenv)
    assert "ACS_TEST_DOTENV_FIRST" not in os.environ
    assert VAR not in os.environ
    assert capsys.readouterr().err == (
        f"Warning: ignoring {dotenv}: {VAR} cannot be encoded for the "
        "environment (ascii)\n"
    )


def test_a_name_alone_sets_nothing(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(f"ACS_TEST_DOTENV_BARE\n{VAR}=x\n")
    load_run_dotenv()
    assert "ACS_TEST_DOTENV_BARE" not in os.environ
    assert os.environ[VAR] == "x"


def test_an_export_line_is_loaded(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("export ACS_TEST_DOTENV_EXPORTED=v\n")
    load_run_dotenv()
    assert os.environ["ACS_TEST_DOTENV_EXPORTED"] == "v"


#: The example .env the docs tell a checkout to copy to its root.
EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"


def test_the_example_dotenv_sets_nothing() -> None:
    """Copied as it is, the example overrides neither the CARLA
    ``scenario-setup`` installed nor a map's path with a placeholder (#3972)."""
    assert dotenv_values(EXAMPLE) == {}
    text = EXAMPLE.read_text(encoding="utf-8")
    assert "# CARLA_EXECUTABLE=" in text
    assert "CarlaUnreal.sh" in text
    assert "CarlaUE5" not in text
