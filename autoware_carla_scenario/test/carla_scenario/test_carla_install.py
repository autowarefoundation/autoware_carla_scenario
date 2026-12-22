"""Unit tests for ``scenario-setup``, against small packages shaped like CARLA's."""

from __future__ import annotations

import datetime
import errno
import fcntl
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import zlib
from collections.abc import Iterator
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
import urllib.error

import pytest

from autoware_carla_scenario import carla_install
from autoware_carla_scenario.carla_install import (
    HOME_ENV,
    LAUNCHER,
    install,
    install_dir,
    installed_executable,
)

_TOP = "Carla-0.10.0-Linux-Shipping"


def _package(path: Path, files: dict[str, bytes]) -> str:
    """A gzipped tar of *files* (names inside the archive) and its file:// URL."""
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755
            archive.addfile(info, io.BytesIO(data))
    return path.as_uri()


def _carla(path: Path, version: bytes = b"nightly") -> str:
    return _package(
        path,
        {f"{_TOP}/{LAUNCHER}": b"#!/bin/sh\n", f"{_TOP}/VERSION": version},
    )


@pytest.fixture(autouse=True)
def _no_developer_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run from a directory of the test's own: scenario-setup loads the
    nearest .env from the working directory up (#2851), and a developer's
    one at the repository root must not reach the tests."""
    monkeypatch.chdir(tmp_path)


def _restored_env(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Delete *name* from the environment and have it restored after the
    test -- to what it was, absent included -- whatever a .env sets it to.
    ``delenv(raising=False)`` records nothing when it is absent."""
    monkeypatch.setenv(name, "placeholder")
    monkeypatch.delenv(name)


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv(HOME_ENV, str(tmp_path / "home"))
    return tmp_path / "home"


def _carla_10(path: Path) -> str:
    """A package laid out as CARLA 1.0's: the launcher at the package's top."""
    return _package(
        path,
        {
            "Carla-1.0-Linux-Shipping/CarlaUnreal.sh": b"#!/bin/sh\n",
            "Carla-1.0-Linux-Shipping/CarlaUnreal/Binaries/Linux/CarlaUnreal-Linux-Shipping": b"",
            "Carla-1.0-Linux-Shipping/VERSION": b"1.0",
        },
    )


def test_a_carla_10_package_installs_with_its_launcher_at_the_top(
    home: Path, tmp_path: Path
) -> None:
    launcher = install(_carla_10(tmp_path / "CARLA_1.0.tar.gz"))
    assert launcher == install_dir() / "CarlaUnreal.sh"
    assert installed_executable() == launcher
    # Current: installed again from the same file, it is kept.
    assert install(_carla_10(tmp_path / "CARLA_1.0.tar.gz")) == launcher


def test_scenario_setup_installs_carla_10_by_default(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    real_install = carla_install.install

    def recorded(url: str, target: Optional[Path] = None, force: bool = False) -> Path:
        asked.append(url)
        return real_install(_carla_10(tmp_path / "CARLA_1.0.tar.gz"), target, force)

    monkeypatch.setattr(carla_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(carla_install.sys, "platform", "linux")
    monkeypatch.setattr(carla_install, "install", recorded)
    assert carla_install.main([]) == 0
    assert carla_install.main(["--nightly"]) == 0
    assert asked == [carla_install.RELEASE_URL, carla_install.NIGHTLY_URL]
    assert "CARLA_1.0" in carla_install.RELEASE_URL


def test_scenario_setup_reads_the_framework_home_from_the_dotenv_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A .env setting AUTOWARE_CARLA_SCENARIO_HOME, the variable not exported:
    # scenario-setup installs where the runner, which loads the .env, looks
    # (#2851), and --help names that directory as --dir's default.
    acs_home = tmp_path / "acs_home"
    run_dir = tmp_path / "run" / "nested"
    run_dir.mkdir(parents=True)
    (tmp_path / "run" / ".env").write_text(f"{HOME_ENV}={acs_home}\n")
    _restored_env(monkeypatch, HOME_ENV)  # also undoes what .env sets
    monkeypatch.chdir(run_dir)
    monkeypatch.setenv("COLUMNS", "1000")
    with pytest.raises(SystemExit):
        carla_install.main(["--help"])
    assert f"(default: {acs_home / 'bin' / 'carla'})" in capsys.readouterr().out

    monkeypatch.delenv(HOME_ENV)
    unpacked: list[Path] = []

    def recorded(url: str, target: Optional[Path] = None, force: bool = False) -> Path:
        unpacked.append(install_dir() if target is None else target)
        return unpacked[-1] / LAUNCHER

    monkeypatch.setattr(carla_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(carla_install.sys, "platform", "linux")
    monkeypatch.setattr(carla_install, "install", recorded)
    assert carla_install.main([]) == 0
    assert unpacked == [acs_home / "bin" / "carla"]
    monkeypatch.undo()
    assert os.environ.get(HOME_ENV) != str(acs_home)  # nothing leaks out


def test_an_exported_framework_home_wins_over_the_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(f"{HOME_ENV}={tmp_path / 'from_dotenv'}\n")
    monkeypatch.setenv(HOME_ENV, str(tmp_path / "exported"))
    monkeypatch.chdir(tmp_path)
    unpacked: list[Path] = []

    def recorded(url: str, target: Optional[Path] = None, force: bool = False) -> Path:
        unpacked.append(install_dir())
        return install_dir() / LAUNCHER

    monkeypatch.setattr(carla_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(carla_install.sys, "platform", "linux")
    monkeypatch.setattr(carla_install, "install", recorded)
    assert carla_install.main([]) == 0
    assert unpacked == [tmp_path / "exported" / "bin" / "carla"]


def test_it_installs_under_the_framework_home(home: Path, tmp_path: Path) -> None:
    assert install_dir() == home / "bin" / "carla"
    assert installed_executable() is None
    launcher = install(_carla(tmp_path / "carla.tar.gz"))
    assert launcher == install_dir() / LAUNCHER
    assert installed_executable() == launcher
    assert launcher.stat().st_mode & 0o111, "the launcher stays executable"
    assert (install_dir() / "VERSION").read_bytes() == b"nightly"


def test_a_current_install_is_kept(home: Path, tmp_path: Path) -> None:
    url = _carla(tmp_path / "carla.tar.gz")
    install(url)
    (install_dir() / "VERSION").write_bytes(b"touched")
    install(url)
    assert (install_dir() / "VERSION").read_bytes() == b"touched"
    install(url, force=True)
    assert (install_dir() / "VERSION").read_bytes() == b"nightly"


def test_a_newer_download_replaces_the_install(home: Path, tmp_path: Path) -> None:
    archive = tmp_path / "carla.tar.gz"
    install(_carla(archive))
    _carla(archive, b"a later night" * 10)  # another size: another download
    install(archive.as_uri())
    assert (install_dir() / "VERSION").read_bytes() == b"a later night" * 10


def test_a_package_without_a_launcher_leaves_the_install_alone(
    home: Path, tmp_path: Path
) -> None:
    install(_carla(tmp_path / "carla.tar.gz"))
    other = _package(tmp_path / "other.tar.gz", {f"{_TOP}/README": b"not CARLA"})
    with pytest.raises(RuntimeError, match="CarlaUnreal.sh"):
        install(other)
    assert installed_executable() is not None
    assert not install_dir().with_name("carla.partial").exists()


def test_members_escaping_the_install_are_refused(home: Path, tmp_path: Path) -> None:
    evil = _package(tmp_path / "evil.tar.gz", {f"{_TOP}/../../outside": b"x"})
    with pytest.raises(tarfile.TarError):
        install(evil)
    assert not (home / "outside").exists()


@pytest.mark.parametrize(
    "files, message",
    [
        # Two top directories would be merged into one install (#2233).
        (
            {f"{_TOP}/{LAUNCHER}": b"#!/bin/sh\n", "Other/VERSION": b"x"},
            rf"two top directories, '{_TOP}' and 'Other'",
        ),
        # No wrapper: Linux/ would be stripped, then "has no CarlaUnreal.sh".
        (
            {f"{LAUNCHER}": b"#!/bin/sh\n", "VERSION": b"x"},
            r"top directory is 'Linux', the one holding CarlaUnreal\.sh, with "
            r"no directory around it",
        ),
        (
            {"VERSION": b"x", f"{LAUNCHER}": b"#!/bin/sh\n"},
            r"'VERSION' at its top, not in a single top directory",
        ),
    ],
)
def test_a_package_not_in_one_top_directory_is_refused(
    home: Path, tmp_path: Path, files: dict[str, bytes], message: str
) -> None:
    install(_carla(tmp_path / "carla.tar.gz"))
    other = _package(tmp_path / "other.tar.gz", files)
    with pytest.raises(tarfile.TarError, match=message):
        install(other)
    assert installed_executable() is not None
    assert not install_dir().with_name("carla.partial").exists()


def test_a_dot_slash_top_directory_is_one_top_directory(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in ("./", f"./{_TOP}/", f"./{_TOP}/{LAUNCHER}"):
            info = tarfile.TarInfo(name)
            if name.endswith("/"):
                info.type = tarfile.DIRTYPE
            archive.addfile(info, io.BytesIO(b""))
    carla_install._unpack(io.BytesIO(buffer.getvalue()), tmp_path / "out")
    assert (tmp_path / "out" / LAUNCHER).is_file()


def _linked_package(links: dict[str, tuple[bytes, str]]) -> bytes:
    """A gzipped tar of ``Top/Linux/a`` plus *links*: ``name -> (type, linkname)``."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        target = tarfile.TarInfo(f"{_TOP}/Linux/a")
        target.size = 1
        archive.addfile(target, io.BytesIO(b"x"))
        for name, (kind, linkname) in links.items():
            link = tarfile.TarInfo(name)
            link.type = kind
            link.linkname = linkname
            archive.addfile(link)
    return buffer.getvalue()


def _unpack_as(mode: str, data: bytes, destination: Path) -> None:
    """Unpack *data* as ``scenario-setup`` does (``stream``) or from a seekable file."""
    if mode == "stream":
        carla_install._unpack(io.BytesIO(data), destination)
        return
    destination.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        archive.extractall(destination, filter=carla_install._StripTop())


_MODES = pytest.mark.parametrize("mode", ["stream", "seekable"])


@_MODES
def test_hard_links_lose_the_top_directory_too(mode: str, tmp_path: Path) -> None:
    data = _linked_package(
        {
            f"{_TOP}/Linux/b": (tarfile.LNKTYPE, f"{_TOP}/Linux/a"),
            f"{_TOP}/c": (tarfile.LNKTYPE, f"./{_TOP}/Linux/./a"),
        }
    )
    _unpack_as(mode, data, tmp_path / "out")
    a = tmp_path / "out" / "Linux" / "a"
    for link in (tmp_path / "out" / "Linux" / "b", tmp_path / "out" / "c"):
        assert link.read_bytes() == b"x"
        assert os.path.samefile(link, a), "a hard link, not a copy"


@_MODES
def test_symbolic_links_keep_their_relative_target(mode: str, tmp_path: Path) -> None:
    data = _linked_package(
        {
            f"{_TOP}/Linux/b": (tarfile.SYMTYPE, "a"),
            f"{_TOP}/c": (tarfile.SYMTYPE, "Linux/a"),
        }
    )
    _unpack_as(mode, data, tmp_path / "out")
    out = tmp_path / "out"
    # Relative to the link's own directory, which moved with it: not rewritten.
    assert os.readlink(out / "Linux" / "b") == "a"
    assert os.readlink(out / "c") == "Linux/a"
    assert (out / "Linux" / "b").read_bytes() == (out / "c").read_bytes() == b"x"


@_MODES
@pytest.mark.parametrize(
    "link",
    [
        (tarfile.LNKTYPE, "Elsewhere/Linux/a"),  # another top directory
        (tarfile.LNKTYPE, "a"),  # a top-level member
        (tarfile.LNKTYPE, _TOP),  # the top directory itself
        (tarfile.LNKTYPE, f"{_TOP}/../secret"),  # outside the destination
        (tarfile.LNKTYPE, f"{_TOP}/Linux/../../secret"),
        (tarfile.LNKTYPE, "/etc/passwd"),
        (tarfile.SYMTYPE, "../../secret"),
        (tarfile.SYMTYPE, "/etc/passwd"),
    ],
)
def test_links_escaping_the_tree_are_refused(
    mode: str, link: tuple[bytes, str], tmp_path: Path
) -> None:
    secret = tmp_path / "secret"
    secret.write_bytes(b"secret")
    data = _linked_package({f"{_TOP}/Linux/b": link})
    with pytest.raises(tarfile.FilterError):
        _unpack_as(mode, data, tmp_path / "out")
    assert not os.path.lexists(tmp_path / "out" / "Linux" / "b")
    assert secret.stat().st_nlink == 1


def test_a_hard_link_to_a_missing_member_is_reported(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "carla.tar.gz"
    archive.write_bytes(
        _linked_package({f"{_TOP}/Linux/b": (tarfile.LNKTYPE, f"{_TOP}/missing")})
    )
    assert carla_install.main(["--url", archive.as_uri()]) == 1
    assert "hard link's target is not in the archive" in capsys.readouterr().err
    assert not install_dir().exists()


def test_it_installs_a_package_with_hard_links(home: Path, tmp_path: Path) -> None:
    archive = tmp_path / "carla.tar.gz"
    with tarfile.open(archive, "w:gz") as packed:
        launcher = tarfile.TarInfo(f"{_TOP}/{LAUNCHER}")
        launcher.size = 10
        launcher.mode = 0o755
        packed.addfile(launcher, io.BytesIO(b"#!/bin/sh\n"))
        link = tarfile.TarInfo(f"{_TOP}/Linux/CarlaUnreal-Linux-Shipping.sh")
        link.type = tarfile.LNKTYPE
        link.linkname = f"{_TOP}/{LAUNCHER}"
        packed.addfile(link)
    assert carla_install.main(["--url", archive.as_uri()]) == 0
    installed = install_dir() / "Linux" / "CarlaUnreal-Linux-Shipping.sh"
    assert os.path.samefile(installed, install_dir() / LAUNCHER)


def test_it_refuses_a_disk_too_small(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(carla_install, "_UNPACKED_PER_PACKED", 1e12)
    with pytest.raises(RuntimeError, match="GiB"):
        install(_carla(tmp_path / "carla.tar.gz"))
    assert installed_executable() is None


def test_the_room_checked_covers_the_documented_unpacked_size(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2669: at 2.0 to one, the ~14 GB 1.0 release was checked for 28 GB,
    short of its ~30 GB unpacked: a disk with 28-30 GB free passed the check
    and ran out late in the unpack."""
    packed = 14 * 10**9
    free = 30 * 10**9
    monkeypatch.setattr(
        carla_install.shutil, "disk_usage", lambda _: SimpleNamespace(free=free)
    )
    with pytest.raises(RuntimeError, match="GiB"):
        carla_install._check_room(tmp_path, packed)


def test_the_cli_reports_failures(home: Path, tmp_path: Path) -> None:
    assert carla_install.main(["--url", (tmp_path / "missing.tar.gz").as_uri()]) == 1
    assert carla_install.main(["--url", _carla(tmp_path / "carla.tar.gz")]) == 0
    assert installed_executable() is not None


@pytest.fixture
def no_extraction_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``tarfile`` as Python 3.10.0-3.10.11 and 3.11.0-3.11.3 have it."""
    monkeypatch.delattr(tarfile, "data_filter")
    monkeypatch.setattr(carla_install.platform, "python_version", lambda: "3.10.4")


@pytest.mark.usefixtures("no_extraction_filters")
def test_a_python_without_extraction_filters_is_reported_on_one_line(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert carla_install.main(["--url", _carla(tmp_path / "carla.tar.gz")]) == 1
    captured = capsys.readouterr()
    assert captured.err == (
        "scenario-setup: scenario-setup needs tarfile's extraction filters, which "
        "Python 3.10.4 lacks: upgrade Python to 3.10.12, 3.11.4, 3.12 or later\n"
    )
    assert "Downloading" not in captured.out  # refused before anything is fetched
    assert installed_executable() is None
    assert not install_dir().with_name("carla.partial").exists()


@pytest.mark.usefixtures("no_extraction_filters")
def test_unpacking_without_extraction_filters_extracts_nothing(
    tmp_path: Path,
) -> None:
    _carla(tmp_path / "carla.tar.gz")
    data = (tmp_path / "carla.tar.gz").read_bytes()
    with pytest.raises(RuntimeError, match=r"upgrade Python to 3\.10\.12"):
        carla_install._unpack(io.BytesIO(data), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_missing_local_path_is_reported_on_one_line(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.tar.gz"
    assert carla_install.main(["--url", str(missing)]) == 1
    err = capsys.readouterr().err
    assert err == f"scenario-setup: {missing}: no such file\n"
    assert installed_executable() is None


def test_an_unknown_url_type_is_reported_on_one_line(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert carla_install.main(["--url", "nosuch://host/carla.tar.gz"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("scenario-setup: ") and err.count("\n") == 1
    assert "nosuch" in err
    # A malformed URL is a ValueError, not urllib's URLError.
    assert carla_install.main(["--url", "http://[::1/carla.tar.gz"]) == 1
    err = capsys.readouterr().err
    assert err == "scenario-setup: Invalid IPv6 URL\n"


def _local_carla(path: Path) -> None:
    _package(path, {f"top/{LAUNCHER}": b"#!/bin/sh\n", "top/VERSION": b"local"})


def test_it_installs_from_an_absolute_local_path(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "CARLA.tar.gz"
    _local_carla(archive)
    assert carla_install.main(["--url", str(archive)]) == 0
    assert installed_executable() == install_dir() / LAUNCHER
    assert (install_dir() / "VERSION").read_bytes() == b"local"
    stamp = json.loads((install_dir() / ".download.json").read_text())
    assert stamp["url"] == archive.as_uri()
    assert stamp["size"] == str(archive.stat().st_size)
    # The same path again is the same download: kept, not unpacked anew.
    (install_dir() / "VERSION").write_bytes(b"touched")
    assert carla_install.main(["--url", str(archive)]) == 0
    assert "up to date" in capsys.readouterr().out
    assert (install_dir() / "VERSION").read_bytes() == b"touched"


def test_it_installs_from_a_relative_local_path(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "downloads").mkdir()
    _local_carla(tmp_path / "downloads" / "CARLA.tar.gz")
    monkeypatch.chdir(tmp_path)
    assert install("./downloads/CARLA.tar.gz") == install_dir() / LAUNCHER
    assert (install_dir() / "VERSION").read_bytes() == b"local"
    monkeypatch.chdir(tmp_path / "downloads")
    assert carla_install.main(["--url", "CARLA.tar.gz", "--force"]) == 0
    assert installed_executable() is not None


def test_a_local_path_expands_the_home_directory(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _local_carla(tmp_path / "CARLA.tar.gz")
    assert carla_install.package_url("~/CARLA.tar.gz") == (
        (tmp_path / "CARLA.tar.gz").resolve().as_uri()
    )
    assert install("~/CARLA.tar.gz") == install_dir() / LAUNCHER


def test_a_url_is_passed_on_unchanged(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    url = "http://downloads.invalid/Carla/CARLA.tar.gz?token=a b"
    assert carla_install.package_url(url) == url
    assert carla_install.package_url("HTTPS://x.invalid/c.tar.gz") == (
        "HTTPS://x.invalid/c.tar.gz"
    )
    # urllib opens file: without the //; it is not a relative path "file:".
    assert carla_install.package_url("file:/tmp/c.tar.gz") == "file:/tmp/c.tar.gz"
    assert carla_install.package_url("C:/c.tar.gz").startswith("file:///")
    assert carla_install.package_url("host:c.tar.gz").startswith("file:///")
    asked: list[str] = []

    def refused(request: urllib.request.Request, **_: object) -> None:
        asked.append(request.full_url)
        raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)

    monkeypatch.setattr(urllib.request, "urlopen", refused)
    with pytest.raises(urllib.error.HTTPError):
        install(url)
    assert asked == [url]


def test_the_nightly_is_refused_where_it_cannot_run(
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(carla_install.platform, "machine", lambda: "aarch64")
    assert carla_install.main([]) == 1
    assert "server.host" in capsys.readouterr().err
    assert installed_executable() is None
    # A package of one's own choosing is still installed.
    assert carla_install.main(["--url", _carla(tmp_path / "carla.tar.gz")]) == 0
    assert installed_executable() is not None


def test_an_unchanged_download_is_not_fetched(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stamp makes the request conditional; a 304 leaves the install alone."""
    import urllib.error
    import urllib.request

    url = _carla(tmp_path / "carla.tar.gz")
    install(url)
    stamp = json.loads((install_dir() / ".download.json").read_text())
    asked: list[urllib.request.Request] = []

    def not_modified(request: urllib.request.Request, **_: object) -> None:
        asked.append(request)
        raise urllib.error.HTTPError(url, 304, "Not Modified", Message(), None)

    monkeypatch.setattr(urllib.request, "urlopen", not_modified)
    assert install(url) == install_dir() / LAUNCHER
    assert asked[0].get_header("If-modified-since") == stamp["last_modified"]


def test_a_directory_it_did_not_install_is_left_alone(
    home: Path, tmp_path: Path
) -> None:
    mine = tmp_path / "simulators"
    mine.mkdir()
    (mine / "notes.txt").write_text("keep me")
    with pytest.raises(RuntimeError, match="not empty"):
        install(_carla(tmp_path / "carla.tar.gz"), mine)
    assert (mine / "notes.txt").read_text() == "keep me"


def _mounted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *points: Path) -> None:
    """Make *points* the mount points ``carla_install`` reads, besides ``/``."""
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_bytes(
        b"".join(
            b"%d 1 0:%d / %s rw - ext4 /dev/sda1 rw\n"
            % (n, n, os.fsencode(str(p)).replace(b" ", b"\\040"))
            for n, p in enumerate((Path("/"), *points), 20)
        )
    )
    monkeypatch.setattr(carla_install, "_MOUNTINFO", mountinfo)


def test_mount_points_are_read_from_mountinfo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3950: a bind mount on the same filesystem, which ``os.path.ismount``
    misses, and a mount point with a space, escaped as ``\\040``."""
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_bytes(
        b"22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
        # docker run -v /data:/data -v /data/carla:/data/carla
        b"36 22 8:1 /data/carla /data/carla rw,relatime - ext4 /dev/sda1 rw\n"
        b"37 22 0:52 / /mnt/my\\040volume rw shared:30 - tmpfs tmpfs rw\n"
    )
    monkeypatch.setattr(carla_install, "_MOUNTINFO", mountinfo)
    monkeypatch.setattr(os.path, "ismount", lambda p: pytest.fail("ismount"))
    assert carla_install._is_mount_point(Path("/data/carla"))
    assert carla_install._is_mount_point(Path("/mnt/my volume"))
    assert not carla_install._is_mount_point(Path("/data"))
    assert not carla_install._is_mount_point(Path("/data/carla/carla"))
    assert not carla_install._is_mount_point(Path("/mnt/my\\040volume"))


def test_mount_points_fall_back_to_ismount_without_mountinfo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(carla_install, "_MOUNTINFO", tmp_path / "missing")
    monkeypatch.setattr(os.path, "ismount", lambda p: Path(p) == Path("/vol"))
    assert carla_install._is_mount_point(Path("/vol"))
    assert not carla_install._is_mount_point(Path("/vol/carla"))


def test_a_mount_point_the_check_misses_fails_the_swap_plainly(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3950: EBUSY from renaming *target* aside is reported as a mount point."""
    volume = (tmp_path / "volume").resolve()
    url = _carla(tmp_path / "carla.tar.gz")
    launcher = install(url, volume)
    _mounted(monkeypatch, tmp_path)  # the check finds no mount point
    real_rename = Path.rename

    def rename(self: Path, to: Any) -> Path:
        if self == volume:
            raise OSError(errno.EBUSY, "Device or resource busy", str(self))
        return real_rename(self, to)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(RuntimeError, match="is probably a mount point") as refused:
        install(url, volume, force=True)
    assert isinstance(refused.value.__cause__, OSError)
    assert not carla_install._staging(volume).exists()
    assert not carla_install._replaced(volume).exists()
    assert launcher.is_file()


def test_a_mount_point_is_refused_before_any_download(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3950: the swap's rename of a mount point fails (EBUSY) after the download."""
    import urllib.request

    volume = (tmp_path / "volume").resolve()
    volume.mkdir()
    _mounted(monkeypatch, tmp_path, volume)
    opened: list[object] = []

    def download(request: object, **_: object) -> None:
        opened.append(request)
        raise AssertionError("downloaded")

    monkeypatch.setattr(urllib.request, "urlopen", download)
    with pytest.raises(RuntimeError, match="mount point") as refused:
        install(_carla(tmp_path / "carla.tar.gz"), volume)
    assert str(volume / "carla") in str(refused.value)
    assert opened == []
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "carla.tar.gz",
        "mountinfo",
        "volume",
    ]
    assert list(volume.iterdir()) == []


def test_a_new_volume_gets_the_mount_point_hint_not_the_not_empty_one(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3950: a freshly formatted ext4 volume holds lost+found."""
    volume = (tmp_path / "volume").resolve()
    (volume / "lost+found").mkdir(parents=True)
    _mounted(monkeypatch, tmp_path, volume)
    with pytest.raises(RuntimeError, match="is a mount point") as refused:
        install(_carla(tmp_path / "carla.tar.gz"), volume)
    assert str(volume / "carla") in str(refused.value)
    assert not carla_install._lock_path(volume).exists()
    assert [p.name for p in volume.iterdir()] == ["lost+found"]


def test_a_mount_point_holding_a_current_install_is_kept(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3950: a volume already holding the install passes the up-to-date check;
    one that would have to be replaced is refused before the download."""
    volume = (tmp_path / "volume").resolve()
    url = _carla(tmp_path / "carla.tar.gz")
    launcher = install(url, volume)
    _mounted(monkeypatch, tmp_path, volume)
    unpacked: list[Path] = []

    def unpack(stream: object, destination: Path) -> None:
        unpacked.append(destination)
        raise AssertionError("downloaded")

    monkeypatch.setattr(carla_install, "_unpack", unpack)
    assert install(url, volume) == launcher
    with pytest.raises(RuntimeError, match="mount point"):
        install(url, volume, force=True)
    assert unpacked == []
    assert not carla_install._staging(volume).exists()
    assert launcher.is_file()


def test_an_interrupted_download_leaves_nothing_behind(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(stream: object, destination: Path) -> None:
        destination.mkdir(parents=True)
        (destination / "half").write_bytes(b"x")
        raise KeyboardInterrupt

    monkeypatch.setattr(carla_install, "_unpack", interrupted)
    with pytest.raises(KeyboardInterrupt):
        install(_carla(tmp_path / "carla.tar.gz"))
    assert not install_dir().with_name("carla.partial").exists()


def test_ctrl_c_prints_one_line_and_exits_130_after_the_clean_up(
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Not a traceback (#2333); the partial unpack is still removed.
    def interrupted(stream: object, destination: Path) -> None:
        destination.mkdir(parents=True)
        (destination / "half").write_bytes(b"x")
        raise KeyboardInterrupt

    monkeypatch.setattr(carla_install, "_unpack", interrupted)
    assert carla_install.main(["--url", _carla(tmp_path / "carla.tar.gz")]) == 130
    err = capsys.readouterr().err  # after the progress bar
    assert err.endswith("\nscenario-setup: interrupted\n")
    assert "Traceback" not in err
    assert not install_dir().with_name("carla.partial").exists()


class _Origin:
    """A local server for one archive that answers range requests like CARLA's.

    ``cut`` lists, per request, after how many bytes of the body the connection
    drops (``None``: it does not); ``etag`` can change mid-download, and
    ``None`` sends none, which makes the download not resumable.
    """

    def __init__(self, body: bytes) -> None:
        self.body = body
        self.etag: Optional[str] = '"nightly-1"'
        self.cut: list[Optional[int]] = []
        self.ranges: list[Optional[str]] = []
        self.agents: list[Optional[str]] = []
        self.refuses_urllib = False  # 403 for urllib's own User-Agent, as CARLA's CDN
        self.honours_if_range = True
        self.gone = False  # resumes answer 404
        origin = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802
                wanted = self.headers.get("Range")
                origin.ranges.append(wanted)
                agent = self.headers.get("User-Agent")
                origin.agents.append(agent)
                if origin.refuses_urllib and (agent or "").startswith("Python-urllib"):
                    self.send_error(403)
                    return
                if wanted and origin.gone:
                    self.send_error(404)
                    return
                start = 0
                matches = self.headers.get("If-Range") in (None, origin.etag)
                if wanted and (matches or not origin.honours_if_range):
                    start = int(wanted.removeprefix("bytes=").rstrip("-"))
                part = origin.body[start:]
                self.send_response(206 if start else 200)
                if start:
                    last = len(origin.body) - 1
                    self.send_header(
                        "Content-Range", f"bytes {start}-{last}/{len(origin.body)}"
                    )
                self.send_header("Accept-Ranges", "bytes")
                if origin.etag is not None:
                    self.send_header("ETag", origin.etag)
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                cut = origin.cut.pop(0) if origin.cut else None
                self.wfile.write(part if cut is None else part[:cut])
                self.wfile.flush()
                self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/carla.tar.gz"


@pytest.fixture
def origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Origin]:
    for proxy in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.delenv(proxy, raising=False)
    monkeypatch.setattr(carla_install, "_RETRY_DELAY", 0.0)
    # Incompressible, so the archive is big enough to cut in the middle.
    noise = os.urandom(256 * 1024)
    archive = tmp_path / "served.tar.gz"
    _package(
        archive,
        {f"{_TOP}/{LAUNCHER}": b"#!/bin/sh\n", f"{_TOP}/noise": noise},
    )
    served = _Origin(archive.read_bytes())
    thread = threading.Thread(target=served.server.serve_forever, daemon=True)
    thread.start()
    yield served
    served.server.shutdown()
    served.server.server_close()


def test_a_dropped_download_resumes_where_it_stopped(
    home: Path, origin: _Origin
) -> None:
    half = len(origin.body) // 2
    origin.cut = [half, 1000]
    install(origin.url)
    assert installed_executable() is not None
    assert len((install_dir() / "noise").read_bytes()) == 256 * 1024
    assert origin.ranges == [None, f"bytes={half}-", f"bytes={half + 1000}-"]


def test_every_request_names_the_framework_not_urllib(
    home: Path, origin: _Origin
) -> None:
    """downloads.carlasim.com refuses urllib's User-Agent with 403."""
    origin.refuses_urllib = True
    origin.cut = [len(origin.body) // 2]
    install(origin.url)
    assert installed_executable() is not None
    assert len(origin.agents) == 2  # the first request and the resume
    assert all(agent == carla_install.USER_AGENT for agent in origin.agents)


def test_a_download_replaced_midway_is_not_spliced(home: Path, origin: _Origin) -> None:
    origin.cut = [len(origin.body) // 2]
    real_read = carla_install._ResumingStream.read

    def read(stream: carla_install._ResumingStream, amount: int = -1) -> bytes:
        origin.etag = '"nightly-2"'  # a new nightly is published meanwhile
        return real_read(stream, amount)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(carla_install._ResumingStream, "read", read)
        with pytest.raises(RuntimeError, match="changed during the download"):
            install(origin.url)
    assert installed_executable() is None
    assert not install_dir().with_name("carla.partial").exists()


def test_a_dead_link_gives_up(
    home: Path, origin: _Origin, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(carla_install, "_RETRIES", 3)
    origin.cut = [100, *[0] * 10]
    with pytest.raises(RuntimeError, match="gave up after 3"):
        install(origin.url)
    assert len(origin.ranges) == 4
    assert not install_dir().with_name("carla.partial").exists()


def test_a_server_ignoring_if_range_is_not_spliced(home: Path, origin: _Origin) -> None:
    origin.honours_if_range = False
    test_a_download_replaced_midway_is_not_spliced(home, origin)


def test_a_permanent_http_error_is_not_retried(home: Path, origin: _Origin) -> None:
    origin.cut = [100]
    origin.gone = True
    with pytest.raises(urllib.error.HTTPError, match="404"):
        install(origin.url)
    assert len(origin.ranges) == 2
    assert not install_dir().with_name("carla.partial").exists()


def test_an_interrupted_swap_never_passes_for_a_current_install(
    home: Path,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ctrl-C while the old tree is deleted: the next run ends complete (#1567)."""
    install(origin.url)
    real_rmtree = shutil.rmtree

    def interrupted(path: Path, ignore_errors: bool = False) -> None:
        tree = Path(path)
        if (tree / "noise").is_file():  # an install, old or new, being deleted
            (tree / "noise").unlink()  # part way through: launcher and stamp remain
            raise KeyboardInterrupt
        real_rmtree(tree, ignore_errors)

    monkeypatch.setattr(shutil, "rmtree", interrupted)
    with pytest.raises(KeyboardInterrupt):
        install(origin.url, force=True)  # a reinstall, Ctrl-C mid-swap
    monkeypatch.setattr(shutil, "rmtree", real_rmtree)
    capsys.readouterr()

    install(origin.url)  # the next run
    assert installed_executable() is not None
    assert len((install_dir() / "noise").read_bytes()) == 256 * 1024
    assert (install_dir() / ".download.json").is_file()
    assert sorted(p.name for p in install_dir().parent.iterdir()) == [
        "carla",
        "carla.lock",
    ]


def test_an_interrupt_between_the_renames_leaves_no_install_to_trust(
    home: Path, origin: _Origin, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(origin.url)
    real_rename = Path.rename

    def interrupted(self: Path, target: Path) -> Path:
        if self.name == "carla.partial":
            raise KeyboardInterrupt
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", interrupted)
    with pytest.raises(KeyboardInterrupt):
        install(origin.url, force=True)
    monkeypatch.setattr(Path, "rename", real_rename)
    assert installed_executable() is None  # moved aside, not half there

    install(origin.url)
    assert len((install_dir() / "noise").read_bytes()) == 256 * 1024
    assert sorted(p.name for p in install_dir().parent.iterdir()) == [
        "carla",
        "carla.lock",
    ]


def test_a_failed_swap_puts_the_previous_install_back(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "carla.tar.gz"
    install(_carla(archive))
    real_rename = Path.rename

    def failing(self: Path, target: Path) -> Path:
        if self.name == "carla.partial":
            raise OSError("rename failed")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", failing)
    _carla(archive, b"a later night" * 10)
    with pytest.raises(OSError, match="rename failed"):
        install(archive.as_uri())
    assert (install_dir() / "VERSION").read_bytes() == b"nightly"
    assert (install_dir() / ".download.json").is_file()
    assert not install_dir().with_name("carla.partial").exists()  # #2474


def test_an_old_install_that_cannot_be_deleted_is_reported_before_downloading(
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A ``carla.replaced`` the clean-up cannot delete (root-owned files, NFS
    ``.nfsXXXX`` files held open) stops the run before the download, not
    after unpacking 14 GB only to fail at the swap (#2474)."""
    archive = tmp_path / "carla.tar.gz"
    install(_carla(archive))
    stuck = install_dir().with_name("carla.replaced")
    (stuck / "Saved").mkdir(parents=True)
    (stuck / "Saved" / "x").write_text("root-owned")
    real_rmtree = shutil.rmtree

    def rmtree(path: Path, ignore_errors: bool = False, **kwargs: Any) -> None:
        if Path(path) == stuck:
            if ignore_errors:
                return
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        real_rmtree(path, ignore_errors=ignore_errors, **kwargs)

    def no_download(*args: object, **kwargs: object) -> None:
        raise AssertionError("downloaded despite the stuck leftover")

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    monkeypatch.setattr(carla_install, "_unpack", no_download)
    capsys.readouterr()
    # A current install is kept, which needs no swap: the leftover does not
    # stop that run.
    assert carla_install.main(["--url", archive.as_uri()]) == 0
    assert "up to date" in capsys.readouterr().out
    _carla(archive, b"a later night")
    assert carla_install.main(["--url", archive.as_uri(), "--force"]) == 1
    captured = capsys.readouterr()
    assert captured.err == (
        f"scenario-setup: {stuck}, a previous install moved aside, cannot be "
        "deleted (files held open by a CARLA server, perhaps on another node, or "
        "owned by another user such as root); delete it and run scenario-setup "
        "again\n"
    )
    assert "Downloading" not in captured.out
    assert (install_dir() / "VERSION").read_bytes() == b"nightly"
    assert not install_dir().with_name("carla.partial").exists()


def test_concurrent_installs_wait_for_each_other(
    home: Path,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A second run waits for the first instead of deleting its download (#1570)."""
    downloading = threading.Event()  # the first run is mid-download
    waiting = threading.Event()  # the second run blocks on the lock
    real_flock = fcntl.flock
    real_read = carla_install._ResumingStream.read
    staged: list[bool] = []

    def flock(fd: int, operation: int) -> None:
        if operation == fcntl.LOCK_EX:  # the blocking wait, after LOCK_NB failed
            waiting.set()
        real_flock(fd, operation)

    def read(stream: carla_install._ResumingStream, amount: int = -1) -> bytes:
        if not downloading.is_set():
            downloading.set()
            assert waiting.wait(10), "the second run never waited"
            time.sleep(0.2)  # time for it to be blocked in flock, not just about to be
        staged.append(install_dir().with_name("carla.partial").is_dir())
        return real_read(stream, amount)

    monkeypatch.setattr(fcntl, "flock", flock)
    monkeypatch.setattr(carla_install._ResumingStream, "read", read)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            install(origin.url)
        except BaseException as exc:  # noqa: BLE001 -- reported by the test
            errors.append(exc)

    first = threading.Thread(target=run)
    first.start()
    assert downloading.wait(10)
    second = threading.Thread(target=run)
    second.start()
    first.join(30)
    second.join(30)
    assert not first.is_alive() and not second.is_alive()
    assert errors == []
    assert all(staged), "the first run's download was deleted under it"
    out = capsys.readouterr().out
    assert "Waiting for another scenario-setup" in out
    assert "up to date" in out  # the second found the first one's install
    assert origin.ranges == [None, None]  # one download, one check
    assert len((install_dir() / "noise").read_bytes()) == 256 * 1024
    assert sorted(p.name for p in install_dir().parent.iterdir()) == [
        "carla",
        "carla.lock",
    ]


def test_ctrl_c_while_waiting_for_the_lock_stops_the_run(
    home: Path, tmp_path: Path
) -> None:
    url = _carla(tmp_path / "carla.tar.gz")
    lock = install_dir().with_name("carla.lock")
    lock.parent.mkdir(parents=True)

    def interrupt(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        with open(lock, "a") as held:
            fcntl.flock(held.fileno(), fcntl.LOCK_EX)  # another run's install
            signal.setitimer(signal.ITIMER_REAL, 0.3)
            with pytest.raises(KeyboardInterrupt):
                install(url)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert installed_executable() is None
    assert install(url) == install_dir() / LAUNCHER  # the lock is free again


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_a_read_only_install_is_still_checked(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    url = _carla(tmp_path / "carla.tar.gz")
    install(url)
    parent = install_dir().parent
    parent.chmod(0o555)
    try:
        for lock_left in (True, False):
            if not lock_left:
                parent.chmod(0o755)
                install_dir().with_name("carla.lock").unlink()
                parent.chmod(0o555)
            capsys.readouterr()
            assert install(url) == install_dir() / LAUNCHER
            assert "up to date" in capsys.readouterr().out
    finally:
        parent.chmod(0o755)


@pytest.mark.parametrize("lock_left", [True, False])
def test_an_unwritable_lock_file_does_not_stop_a_check(
    lock_left: bool,
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """As the test above, for root too: opening the lock for writing is refused."""
    url = _carla(tmp_path / "carla.tar.gz")
    install(url)
    lock = install_dir().with_name("carla.lock")
    if not lock_left:
        lock.unlink()
    opened: list[str] = []
    _read_only(monkeypatch, opened)
    capsys.readouterr()
    assert install(url) == install_dir() / LAUNCHER
    captured = capsys.readouterr()
    assert "up to date" in captured.out
    assert opened == ["a", "r"]
    assert ("going ahead unlocked" in captured.err) is not lock_left
    assert lock.exists() is lock_left


def _read_only(
    monkeypatch: pytest.MonkeyPatch, opened: Optional[list[str]] = None
) -> None:
    """The lock file can be opened read-only only, as in another user's install.

    The lock is opened with ``Path.open()`` (``carla_install_paths._open_lock``,
    #2144): the modes it is opened in are appended to *opened*.
    """
    real = Path.open

    def read_only_open(file: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if file.name != "carla.lock":
            return real(file, mode, *args, **kwargs)
        if opened is not None:
            opened.append(mode)
        if mode != "r":
            raise PermissionError(errno.EACCES, "Permission denied", str(file))
        return real(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", read_only_open)


def _nfs_flock(monkeypatch: pytest.MonkeyPatch) -> None:
    """``flock`` as an NFS client has it: byte-range locks (``lockf``), whose
    exclusive lock needs a descriptor open for writing (``EBADF`` otherwise)."""
    monkeypatch.setattr(fcntl, "flock", fcntl.lockf)


def test_a_read_only_check_on_nfs_takes_a_shared_lock(
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """#1577: an exclusive lock on the read-only lock file failed with EBADF."""
    url = _carla(tmp_path / "carla.tar.gz")
    install(url)
    _read_only(monkeypatch)
    _nfs_flock(monkeypatch)
    capsys.readouterr()
    assert carla_install.main(["--url", url]) == 0
    captured = capsys.readouterr()
    assert "up to date" in captured.out
    assert captured.err == ""  # locked, not "going ahead unlocked"


def test_a_read_only_lock_without_byte_range_locks_goes_ahead_unlocked(
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = _carla(tmp_path / "carla.tar.gz")
    install(url)
    _read_only(monkeypatch)

    def flock(fd: int, operation: int) -> None:
        raise OSError(errno.EBADF, "Bad file descriptor")

    monkeypatch.setattr(fcntl, "flock", flock)
    capsys.readouterr()
    assert carla_install.main(["--url", url]) == 0
    captured = capsys.readouterr()
    assert "up to date" in captured.out
    assert "installing unlocked" in captured.err


@pytest.mark.parametrize("nfs", [False, True], ids=["flock", "nfs"])
def test_a_read_only_check_waits_for_a_writer(
    nfs: bool,
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = _carla(tmp_path / "carla.tar.gz")
    install(url)
    lock = install_dir().with_name("carla.lock")
    # Another process: byte-range locks do not conflict within one.
    writer = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, sys\n"
            f"f = open(sys.argv[1], 'a'); fcntl.{'lockf' if nfs else 'flock'}"
            "(f.fileno(), fcntl.LOCK_EX); print('locked', flush=True)\n"
            "sys.stdin.read()",
            str(lock),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert writer.stdin is not None and writer.stdout is not None
    try:
        assert writer.stdout.readline() == "locked\n"
        _read_only(monkeypatch)
        if nfs:
            _nfs_flock(monkeypatch)
        real_flock = fcntl.flock
        waiting = threading.Event()
        events: list[str] = []

        def flock(fd: int, operation: int) -> None:
            if operation == fcntl.LOCK_SH:  # the blocking wait, after LOCK_NB failed
                waiting.set()
            real_flock(fd, operation)
            events.append(f"locked {operation}")

        monkeypatch.setattr(fcntl, "flock", flock)

        def release() -> None:
            # Released even if the check never waited, so a regression fails
            # (on the events) rather than hanging the test on the writer's lock.
            if waiting.wait(10):
                time.sleep(
                    0.2
                )  # time for the check to be blocked, not just about to be
            events.append("released")
            assert writer.stdin is not None
            writer.stdin.close()

        releaser = threading.Thread(target=release)
        releaser.start()
        capsys.readouterr()
        assert carla_install.main(["--url", url]) == 0
        releaser.join(10)
        assert events == ["released", f"locked {fcntl.LOCK_SH}"]
        out = capsys.readouterr().out
        assert "Waiting for another scenario-setup" in out
        assert "up to date" in out
    finally:
        if writer.stdin is not None and not writer.stdin.closed:
            writer.stdin.close()
        writer.wait(10)


@pytest.mark.parametrize("state", ["out of date", "not installed", "forced"])
def test_a_read_only_run_does_not_install(
    state: str,
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = _carla(tmp_path / "carla.tar.gz")
    install(url)
    if state == "out of date":
        url = _carla(tmp_path / "new.tar.gz", b"newer")
    elif state == "not installed":
        shutil.rmtree(install_dir())
    _read_only(monkeypatch)
    _nfs_flock(monkeypatch)

    def no_download(*args: object, **kwargs: object) -> None:
        raise AssertionError("a read-only run downloaded")

    monkeypatch.setattr(carla_install, "_unpack", no_download)
    capsys.readouterr()
    argv = ["--url", url] + (["--force"] if state == "forced" else [])
    assert carla_install.main(argv) == 1
    err = capsys.readouterr().err
    if state == "forced":  # whatever the install's state (#2474)
        expected = "--force reinstalls CARLA at"
        assert "out of date" not in err
    else:
        expected = f"CARLA at {install_dir()} is {state}"
    assert expected in err
    assert "and this run cannot write there" in err
    if state != "not installed":
        assert (install_dir() / "VERSION").read_bytes() == b"nightly"


def test_a_content_range_of_non_ascii_digits_is_unknown() -> None:
    """#1612: ``"²".isdigit()`` is true but ``int("²")`` raises."""
    assert carla_install._content_range("bytes 5-9/10") == (5, 10)
    assert carla_install._content_range("bytes ²-9/10") == (None, None)
    assert carla_install._content_range("bytes 5-9/²") == (None, None)


def _tar(members: int) -> bytes:
    """An uncompressed CARLA-shaped tar: the launcher, then *members* files."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        for name, data in [
            ("Carla-1.0-Linux-Shipping/CarlaUnreal.sh", b"#!/bin/sh\n"),
            *(
                (f"Carla-1.0-Linux-Shipping/f{i}", os.urandom(700))
                for i in range(members)
            ),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755
            archive.addfile(info, io.BytesIO(data))
    return raw.getvalue()


def _flushed_gzip(data: bytes, cut_at: int) -> tuple[bytes, int]:
    """*data* gzipped with a full flush every 512 bytes, and the compressed
    length whose prefix unpacks to exactly *data*[:*cut_at*].

    A body cut there ends at a tar member boundary, which ``tarfile`` alone
    takes for the end of the archive.
    """
    compressor = zlib.compressobj(9, zlib.DEFLATED, 31)
    body = b""
    cuts = {}
    for offset in range(0, len(data), 512):
        body += compressor.compress(data[offset : offset + 512])
        body += compressor.flush(zlib.Z_FULL_FLUSH)
        cuts[offset + 512] = len(body)
    return body + compressor.flush(), cuts[cut_at]


# The tar offset just after the launcher (1024 bytes) and ten 700-byte files
# (1536 each): a member boundary.
_AFTER_TEN_MEMBERS = 1024 + 1536 * 10


def _corrupt(kind: str) -> bytes:
    data = _tar(30)
    whole, cut = _flushed_gzip(data, _AFTER_TEN_MEMBERS)
    if kind == "cut at a member boundary":
        return whole[:cut]
    if kind == "cut in the trailer":
        return whole[:-4]
    bad = bytearray(whole)
    bad[-8] ^= 0xFF  # the CRC
    return bytes(bad)


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("cut at a member boundary", EOFError),
        ("cut in the trailer", EOFError),
        ("a wrong CRC", carla_install.gzip.BadGzipFile),
    ],
)
def test_a_truncated_or_corrupt_archive_is_refused(
    kind: str, error: type[Exception], tmp_path: Path
) -> None:
    """``tarfile``'s ``r|gz`` accepted all three, with 11 of 31 files (#2474)."""
    with pytest.raises(error):
        carla_install._unpack(io.BytesIO(_corrupt(kind)), tmp_path / "out")


def test_a_whole_flushed_archive_unpacks(tmp_path: Path) -> None:
    whole, _ = _flushed_gzip(_tar(30), _AFTER_TEN_MEMBERS)
    carla_install._unpack(io.BytesIO(whole), tmp_path / "out")
    assert len(list((tmp_path / "out").iterdir())) == 31


@pytest.mark.parametrize(
    "kind", ["cut at a member boundary", "cut in the trailer", "a wrong CRC"]
)
def test_the_cli_reports_a_corrupt_archive_and_installs_nothing(
    kind: str, home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "carla.tar.gz"
    archive.write_bytes(_corrupt(kind))
    assert carla_install.main(["--url", archive.as_uri()]) == 1
    err = capsys.readouterr().err
    assert err.splitlines()[-1].startswith("scenario-setup: ")
    assert "Traceback" not in err
    assert installed_executable() is None
    assert not install_dir().with_name("carla.partial").exists()


def test_a_download_cut_short_that_cannot_resume_is_refused(
    home: Path, origin: _Origin, capsys: pytest.CaptureFixture[str]
) -> None:
    """No ETag nor Last-Modified: not resumable. The body ends at a member
    boundary, short of its Content-Length (#2474)."""
    origin.body, cut = _flushed_gzip(_tar(200), _AFTER_TEN_MEMBERS)
    origin.etag = None
    origin.cut = [cut]
    assert carla_install.main(["--url", origin.url]) == 1
    err = capsys.readouterr().err
    assert err.endswith(
        f"scenario-setup: the download of {origin.url} ended at {cut} of "
        f"{len(origin.body)} bytes and cannot be resumed; run scenario-setup "
        "again\n"
    )
    assert origin.ranges == [None]  # not retried
    assert installed_executable() is None
    assert not install_dir().with_name("carla.partial").exists()


def test_a_flushed_download_cut_at_a_member_boundary_resumes(
    home: Path, origin: _Origin
) -> None:
    origin.body, cut = _flushed_gzip(_tar(200), _AFTER_TEN_MEMBERS)
    origin.cut = [cut]
    install(origin.url)
    assert len(list(install_dir().iterdir())) == 202  # 201 files and the stamp
    assert origin.ranges == [None, f"bytes={cut}-"]


@pytest.mark.parametrize(
    ("version", "warned"),
    [
        ((3, 10, 17), True),
        ((3, 10, 18), False),
        ((3, 11, 12), True),
        ((3, 11, 13), False),
        ((3, 12, 3), True),  # Ubuntu 24.04's: warned, not refused
        ((3, 12, 11), False),
        ((3, 13, 3), True),
        ((3, 13, 4), False),
        ((3, 14, 0), False),
    ],
)
def test_pythons_with_filter_bypasses_are_warned_of(
    version: tuple[int, int, int],
    warned: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    carla_install._warn_of_filter_bypasses.cache_clear()
    monkeypatch.setattr(sys, "version_info", (*version, "final", 0))
    with caplog.at_level("WARNING", logger=carla_install.__name__):
        carla_install._require_extraction_filters()  # never raises for these
        carla_install._require_extraction_filters()
    carla_install._warn_of_filter_bypasses.cache_clear()
    messages = [record.getMessage() for record in caplog.records]
    if not warned:
        assert messages == []
        return
    assert len(messages) == 1  # once per run
    assert "CVE-2025-4517" in messages[0]
    assert "only a --url you trust" in messages[0]


# -- scenario-setup --nightly BUILD ------------------------------------------------

_DEV = carla_install.NIGHTLY_DIR_URL
_NEW = "23d487e36e0a065b69f0afdc52987988925f0bbd"  # 2026-11-24, built
_MID = "782c4b3a9046fddcf1d844483f67d66042698db1"  # 2026-11-24, not built
_OLD = "c49571da2014f8c6ab6e187f3e432b5bdec83fff"  # 2026-11-20, built
_BUILT = {f"{_DEV}20261124_{_NEW[:8]}.tar.gz", f"{_DEV}20261120_{_OLD[:8]}.tar.gz"}


@pytest.fixture
def nightlies(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A fake download server holding :data:`_BUILT` and a fake GitHub API."""
    asked: list[str] = []
    commits = {
        _NEW: "2026-11-24T21:00:00Z",
        _MID: "2026-11-24T08:00:00Z",
        _OLD: "2026-11-20T10:00:00Z",
    }

    def github(url: str) -> object:
        asked.append(url)
        if "?" in url:
            query = dict(part.split("=", 1) for part in url.split("?", 1)[1].split("&"))
            since, until = query["since"][:10], query["until"][:10]
            return [
                {"sha": sha, "commit": {"committer": {"date": date}}}
                for sha, date in commits.items()
                if since <= date[:10] < until
            ]
        ref = url.rsplit("/", 1)[1]
        for sha, date in commits.items():
            if sha.startswith(ref):
                return {"sha": sha, "commit": {"committer": {"date": date}}}
        raise ValueError(f"{url}: not found on GitHub")

    monkeypatch.setattr(carla_install, "_github", github)
    monkeypatch.setattr(carla_install, "_exists", lambda url: url in _BUILT)
    return asked


def test_nightly_latest_needs_no_lookup(nightlies: list[str]) -> None:
    assert carla_install.nightly_url() == carla_install.NIGHTLY_URL
    assert carla_install.nightly_url("latest") == carla_install.NIGHTLY_URL
    assert nightlies == []


def test_a_nightly_by_name_is_used_as_it_is(nightlies: list[str]) -> None:
    assert carla_install.nightly_url("20261124_23D487E3.tar.gz") == (
        f"{_DEV}20261124_23d487e3.tar.gz"
    )
    assert nightlies == []
    with pytest.raises(ValueError, match="not a date"):
        carla_install.nightly_url("20261399_23d487e3")


@pytest.mark.parametrize("day", ["20261124", "2026-11-24"])
def test_a_nightly_by_date_is_the_last_one_built_that_day(
    nightlies: list[str], day: str
) -> None:
    assert carla_install.nightly_url(day) == f"{_DEV}20261124_{_NEW[:8]}.tar.gz"


@pytest.mark.parametrize(
    ("name", "day"),
    [
        ("20241203", datetime.date(2024, 12, 3)),
        ("2024-12-03", datetime.date(2024, 12, 3)),
        ("2024123", None),
        ("1234512", None),
        ("2026-1-24", None),
        ("202611240", None),
    ],
)
def test_only_a_date_of_the_documented_shape_is_a_day(
    name: str, day: Optional[datetime.date]
) -> None:
    """A seven-digit commit is no date, though strptime() reads one (#2943)."""
    assert carla_install._maybe_day(name) == day


def test_a_seven_digit_nightly_commit_is_looked_up_as_a_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []

    def commit(ref: str) -> tuple[str, datetime.date]:
        asked.append(ref)
        return "2024123" + "a" * 33, datetime.date(2026, 11, 20)

    monkeypatch.setattr(carla_install, "_commit", commit)
    monkeypatch.setattr(carla_install, "_exists", lambda url: True)
    assert carla_install.nightly_url("2024123") == f"{_DEV}20261120_2024123a.tar.gz"
    assert asked == ["2024123"]


def test_a_nightly_by_commit(nightlies: list[str]) -> None:
    assert carla_install.nightly_url(_OLD[:8]) == f"{_DEV}20261120_{_OLD[:8]}.tar.gz"


def test_a_nightly_that_was_not_built_is_reported(nightlies: list[str]) -> None:
    with pytest.raises(ValueError, match="no CARLA nightly built from commit"):
        carla_install.nightly_url(_MID[:10])
    with pytest.raises(ValueError, match="no CARLA nightly of 2026-11-22"):
        carla_install.nightly_url("20261122")
    with pytest.raises(ValueError, match="expected 'latest'"):
        carla_install.nightly_url("yesterday")


def test_setup_installs_the_nightly_asked_for(
    nightlies: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asked: list[str] = []

    def recorded(url: str, target: Optional[Path] = None, force: bool = False) -> Path:
        asked.append(url)
        return Path("/carla/CarlaUnreal.sh")

    monkeypatch.setattr(carla_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(carla_install.sys, "platform", "linux")
    monkeypatch.setattr(carla_install, "install", recorded)
    assert carla_install.main(["--nightly", "20261120"]) == 0
    assert asked == [f"{_DEV}20261120_{_OLD[:8]}.tar.gz"]
    assert "CARLA nightly:" in capsys.readouterr().out
    assert carla_install.main(["--nightly", "20261122"]) == 1
    assert "no CARLA nightly" in capsys.readouterr().err
    assert asked == [f"{_DEV}20261120_{_OLD[:8]}.tar.gz"]


def test_a_dated_nightly_is_refused_where_it_cannot_run(
    nightlies: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(carla_install.platform, "machine", lambda: "aarch64")
    assert carla_install.main(["--nightly", "20261120"]) == 1
    assert "nightly build is for Linux x86_64" in capsys.readouterr().err
    assert nightlies == []


# -- scenario-setup --auto ---------------------------------------------------------


def _client(monkeypatch: pytest.MonkeyPatch, builds: dict[str, str]) -> None:
    """Fake typesafe-carla clients: {ref: the CARLA commit it was built from},
    selected by TYPESAFE_CARLA_CARLA_REF as typesafe-carla selects them."""
    import typesafe_carla.paths as paths

    def build_info() -> dict[str, str]:
        ref = os.environ["TYPESAFE_CARLA_CARLA_REF"]
        if ref not in builds:
            raise paths.PathError(f"no client for CARLA {ref}")
        return {"carla_git_ref": ref, "carla_git_commit": builds[ref]}

    monkeypatch.setattr(paths, "build_info", build_info)


def test_auto_reads_the_selected_clients_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _client(monkeypatch, {"1.0": "e" * 40, "ue58-dev": _OLD, "mock": ""})
    monkeypatch.delenv("TYPESAFE_CARLA_CARLA_REF", raising=False)
    assert carla_install.client_build() == ("1.0", "e" * 40)
    monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "ue58-dev")
    assert carla_install.client_build() == ("ue58-dev", _OLD)
    monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "ue5-dev")
    with pytest.raises(ValueError, match="no client for CARLA ue5-dev"):
        carla_install.client_build()
    monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "mock")
    with pytest.raises(ValueError, match="does not record the CARLA ref and commit"):
        carla_install.client_build()


def test_auto_installs_the_release_for_the_release_client(nightlies: list[str]) -> None:
    url, why = carla_install.auto_url("1.0", "e" * 40)
    assert url == carla_install.RELEASE_URL
    assert "1.0 release" in why
    assert nightlies == []


def test_auto_installs_a_later_release_for_its_client(nightlies: list[str]) -> None:
    """A typesafe-carla that adds a client for a later CARLA release needs no
    change to the framework: the release's package is where CARLA uploads it."""
    url, why = carla_install.auto_url("1.1", "e" * 40)
    assert url == "https://downloads.carlasim.com/Linux/CARLA_1.1.tar.gz"
    assert "1.1 release" in why
    assert carla_install.release_url("1.0") == carla_install.RELEASE_URL
    assert nightlies == []


def test_auto_installs_the_nightly_built_from_the_clients_commit(
    nightlies: list[str],
) -> None:
    url, why = carla_install.auto_url("ue58-dev", _OLD)
    assert url == f"{_DEV}20261120_{_OLD[:8]}.tar.gz"
    assert "built from the client's commit" in why


def test_auto_falls_back_to_the_closest_nightly(nightlies: list[str]) -> None:
    # _MID was not built; _NEW, of the same day, was.
    url, why = carla_install.auto_url("ue58-dev", _MID)
    assert url == f"{_DEV}20261124_{_NEW[:8]}.tar.gz"
    assert "closest" in why and _NEW[:12] in why


def test_auto_refuses_a_branch_without_packages(nightlies: list[str]) -> None:
    with pytest.raises(ValueError, match="publishes no Linux package"):
        carla_install.auto_url("ue5-dev", "1" * 40)
    assert nightlies == []


def test_setup_auto_installs_what_the_client_matches(
    nightlies: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asked: list[str] = []

    def recorded(url: str, target: Optional[Path] = None, force: bool = False) -> Path:
        asked.append(url)
        return Path("/carla/CarlaUnreal.sh")

    _client(monkeypatch, {"1.0": "e" * 40, "ue58-dev": _MID})
    monkeypatch.setattr(carla_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(carla_install.sys, "platform", "linux")
    monkeypatch.setattr(carla_install, "install", recorded)
    monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "1.0")
    assert carla_install.main(["--auto"]) == 0
    monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "ue58-dev")
    assert carla_install.main(["--auto"]) == 0
    assert asked == [carla_install.RELEASE_URL, f"{_DEV}20261124_{_NEW[:8]}.tar.gz"]
    assert "typesafe-carla's ue58-dev client" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        carla_install.main(["--auto", "--nightly"])
    monkeypatch.setattr(carla_install.platform, "machine", lambda: "aarch64")
    assert carla_install.main(["--auto"]) == 1
    assert "is for Linux x86_64" in capsys.readouterr().err
