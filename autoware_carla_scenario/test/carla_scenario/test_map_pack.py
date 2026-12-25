"""CARLA maps from content packs (``map.pack``, maps/pack.py).

carla-pack-registry is replaced by a fake here: what is tested is how the
framework asks it for a pack's map files and has it mount the pack, not the
registry itself (which has its own suite, against mock GitHub and S3).
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf

from autoware_carla_scenario import ScenarioQueue, ScenarioRunner
from autoware_carla_scenario.examples import run
from autoware_carla_scenario.maps import pack as pack_module
from autoware_carla_scenario.maps import MapPaths, resolve_map_paths
from autoware_carla_scenario.maps.pack import (
    PACKS_DIR_ENV,
    MapPack,
    MapPackError,
    PackAccessError,
    STORAGE_REFUSALS,
    packs_dir,
)

SHA = "a" * 64
REF = "acme/carla-packs/TownPack"


class FakeCarlaPackError(Exception):
    """carla-pack's error: args = (message, code)."""


class FakeClient:
    """A carla_pack_registry.Client serving one pack whose data is in *root*."""

    def __init__(self, root: Path, formats: dict[str, dict[str, Any]], maps: list[str]):
        self.root = root
        self._formats = formats
        self.maps = maps
        self.calls: list[tuple[Any, ...]] = []
        self.token_source: Optional[str] = "gh auth token"
        self.login: Optional[str] = "alice"
        #: (message, code) every request raises, to stand in for a refusal.
        self.refusal: Optional[tuple[str, str]] = None

    def whoami(self) -> dict[str, Any]:
        if self.login is None:
            raise FakeCarlaPackError("GitHub rejected the token", "unauthenticated")
        return {"login": self.login}

    def _release(self) -> dict[str, Any]:
        return {
            "ref": f"{REF}@1.2.0",
            "sha256": SHA,
            "name": "TownPack",
            "maps": self.maps,
        }

    def resolve(
        self, reference: str, sha256: Optional[str] = None, **_: Any
    ) -> dict[str, Any]:
        self.calls.append(("resolve", reference, sha256))
        if self.refusal is not None and self.refusal[1] in (
            "unauthenticated",
            "no_access",
        ):
            raise FakeCarlaPackError(*self.refusal)
        if not reference.startswith(REF):
            raise FakeCarlaPackError(f"{reference}: not found", "not_found")
        return self._release()

    def find_map(
        self, map_name: str, repos: list[str], sha256: Optional[str] = None, **_: Any
    ) -> dict[str, Any]:
        self.calls.append(("find_map", map_name, tuple(repos), sha256))
        if self.refusal is not None and self.refusal[1] == "not_found":
            raise FakeCarlaPackError(*self.refusal)
        return self._release()

    def formats(self, release: dict[str, Any]) -> dict[str, dict[str, Any]]:
        self.calls.append(("formats", release["ref"]))
        if self.refusal is not None and self.refusal[1] in (
            "storage_error",
            "credentials_unavailable",
            *STORAGE_REFUSALS,
        ):
            raise FakeCarlaPackError(*self.refusal)
        return self._formats

    def map_data(self, release: dict[str, Any], map_name: str, fmt: str) -> Path:
        self.calls.append(("map_data", map_name, fmt))
        return self.root / str(self._formats[map_name][fmt]["path"])


def _registry(client: Any, **extra: Any) -> SimpleNamespace:
    return SimpleNamespace(
        Client=lambda: client, CarlaPackError=FakeCarlaPackError, **extra
    )


def _town(
    tmp_path: Path, *, autoware: bool = True, lanelet2: bool = True
) -> FakeClient:
    """A pack carrying Town with the given formats, unpacked in *tmp_path*."""
    formats: dict[str, Any] = {
        "opendrive": {"type": "file", "path": "Content/Town.xodr", "origin": "carla"}
    }
    (tmp_path / "Content").mkdir(parents=True)
    (tmp_path / "Content" / "Town.xodr").write_text("<OpenDRIVE/>")
    if autoware:
        folder = tmp_path / "autoware" / "Town"
        folder.mkdir(parents=True)
        (folder / "lanelet2_map.osm").write_text("<osm/>")
        formats["autoware"] = {
            "type": "folder",
            "path": "autoware/Town",
            "origin": "asset",
        }
    if lanelet2:
        (tmp_path / "lanelet2").mkdir()
        (tmp_path / "lanelet2" / "Town.osm").write_text("<osm/>")
        formats["lanelet2"] = {
            "type": "file",
            "path": "lanelet2/Town.osm",
            "origin": "asset",
        }
    return FakeClient(tmp_path, {"Town": formats}, ["/TownPack/Maps/Town"])


@pytest.fixture
def town(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    client = _town(tmp_path / "pack")
    monkeypatch.setattr(pack_module, "_registry", lambda: _registry(client))
    return client


# ---------------------------------------------------------------------------
# The reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reference",
    [
        "acme/packs",
        "acme/packs/TownPack",
        "acme/packs/TownPack@1.2.0-rc.1",
        "hf:acme/packs",
        "hf:acme/packs/TownPack",
        "hf:acme/packs/TownPack@1.2.0-rc.1",
    ],
)
def test_a_pack_or_a_repository_is_a_reference(reference: str) -> None:
    assert MapPack(reference).is_repository == (reference.count("/") == 1)


@pytest.mark.parametrize(
    "reference",
    [
        "TownPack",
        "acme/packs/TownPack/extra",
        "https://github.com/a/b",
        "",
        "hf:",
        "hf:TownPack",
        "hf:acme/packs/TownPack/extra",
        "HF:acme/packs",
        "hf:hf:acme/packs",
        "gl:acme/packs",
    ],
)
def test_a_malformed_reference_is_refused(reference: str) -> None:
    with pytest.raises(ValueError, match="map.pack"):
        MapPack(reference)


@pytest.mark.parametrize(
    "reference",
    [
        "../..",
        "./r",
        "o/..",
        "o/r/..",
        "o/r/.",
        "o/r/p@..",
        "o/r/p@.",
        "../r/p@1",
        "hf:../r",
        "hf:./r/p",
        "hf:o/../p",
        "hf:o/r/..",
    ],
)
def test_a_dot_or_dot_dot_component_is_refused(reference: str) -> None:
    """GitHub never allows "." or ".." as a name, and carla-pack would build
    a path out of the packs directory from one (#2233)."""
    with pytest.raises(
        ValueError,
        match=rf"^map\.pack must be OWNER/REPO/PACK\[@VERSION\] or OWNER/REPO, "
        rf"with hf: before it for a pack repository on Hugging Face, "
        rf"got {re.escape(repr(reference))}$",
    ):
        MapPack(reference)


@pytest.mark.parametrize("reference", ["o.x/r..y/p.z@1.0", ".o/r/p", "o/r/p@..1"])
def test_names_with_dots_are_kept(reference: str) -> None:
    assert MapPack(reference).reference == reference


def test_a_malformed_sha256_is_refused() -> None:
    with pytest.raises(ValueError, match="map.pack_sha256"):
        MapPack(REF, sha256="ABC")


def test_a_trailing_newline_is_refused() -> None:
    """``$`` matched before a final newline (#2414)."""
    with pytest.raises(ValueError, match="map.pack must be"):
        MapPack(REF + "\n")
    with pytest.raises(ValueError, match="map.pack_sha256"):
        MapPack(REF, sha256=SHA + "\n")


def test_the_packs_dir_is_configured_then_the_environment_then_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PACKS_DIR_ENV, raising=False)
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_HOME", str(tmp_path / "home"))
    assert packs_dir() == tmp_path / "home" / "packs"
    monkeypatch.setenv(PACKS_DIR_ENV, str(tmp_path / "env"))
    assert packs_dir() == tmp_path / "env"
    assert packs_dir(str(tmp_path / "cfg")) == tmp_path / "cfg"


def test_a_relative_packs_dir_is_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The server reads the path from its own working directory (#2198).
    monkeypatch.chdir(tmp_path)
    assert packs_dir("packs") == tmp_path / "packs"
    monkeypatch.setenv(PACKS_DIR_ENV, "env-packs")
    assert packs_dir() == tmp_path / "env-packs"
    monkeypatch.delenv(PACKS_DIR_ENV)
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_HOME", "home")
    assert packs_dir() == tmp_path / "home" / "packs"


def test_a_symlinked_packs_dir_is_handed_over_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The server (or its container) may mount the path as written, not the
    # directory a symlink on this machine points at.
    (tmp_path / "real").mkdir()
    (tmp_path / "home").symlink_to(tmp_path / "real")
    monkeypatch.delenv(PACKS_DIR_ENV, raising=False)
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_HOME", str(tmp_path / "home"))
    assert packs_dir() == tmp_path / "home" / "packs"
    assert packs_dir(str(tmp_path / "home")) == tmp_path / "home"


@pytest.mark.parametrize("configured", ["", "  "])
def test_a_blank_packs_dir_is_refused(configured: str) -> None:
    # null is the default; a blank string was read as it (#2143, #2198).
    with pytest.raises(ValueError, match=rf"server\.packs_dir.*{configured!r}"):
        packs_dir(configured)
    cfg = OmegaConf.create({"map": {"pack": REF}, "server": {"packs_dir": configured}})
    with pytest.raises(ValueError, match=r"server\.packs_dir"):
        run.build_map_pack(cfg, MapPaths(pack=f"{REF}@1.2.0", pack_sha256=SHA))


def test_a_pack_sha256_without_a_pack_is_refused() -> None:
    # Nothing would be pinned, and the run went ahead unpinned (#2198).
    with pytest.raises(ValueError, match=rf"map\.pack_sha256='{SHA}'"):
        resolve_map_paths({"name": "Town", "pack_sha256": SHA}, allow_fetch=False)
    # Blank or null is unset, as for every map setting.
    for unset in ("", None):
        assert resolve_map_paths({"name": "Town", "pack_sha256": unset}).pack is None


def test_without_carla_pack_the_error_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(__import__("sys").modules, "carla_pack_registry", None)
    with pytest.raises(MapPackError, match=r"autoware-carla-scenario\[pack\]"):
        MapPack(REF).files("Town")


# ---------------------------------------------------------------------------
# The map files
# ---------------------------------------------------------------------------


def test_the_autoware_map_and_the_opendrive_are_read(town: FakeClient) -> None:
    files = MapPack(REF).files("Town")
    assert files.map_name == "Town"
    assert files.directory == town.root / "autoware" / "Town"
    assert files.xodr_path == town.root / "Content" / "Town.xodr"
    assert (files.reference, files.sha256) == (f"{REF}@1.2.0", SHA)
    assert ("map_data", "Town", "lanelet2") not in town.calls


def test_a_bare_lanelet2_map_is_read_without_an_autoware_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _town(tmp_path, autoware=False)
    monkeypatch.setattr(pack_module, "_registry", lambda: _registry(client))
    assert MapPack(REF).files("Town").directory == tmp_path / "lanelet2" / "Town.osm"


def test_a_pack_without_a_lanelet2_map_still_gives_its_opendrive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _town(tmp_path, autoware=False, lanelet2=False)
    monkeypatch.setattr(pack_module, "_registry", lambda: _registry(client))
    files = MapPack(REF).files("Town")
    assert files.directory is None
    assert files.xodr_path == tmp_path / "Content" / "Town.xodr"


def test_the_map_is_found_by_its_short_name(town: FakeClient) -> None:
    assert MapPack(REF).files("/Game/Maps/Town").map_name == "Town"


def test_the_only_map_of_a_pack_needs_no_name(town: FakeClient) -> None:
    assert MapPack(REF).files("").map_name == "Town"


def test_a_map_the_pack_does_not_carry_is_refused(town: FakeClient) -> None:
    with pytest.raises(MapPackError, match="does not carry the map Odaiba"):
        MapPack(REF).files("Odaiba")


def test_a_repository_is_searched_for_the_map(town: FakeClient) -> None:
    MapPack("acme/carla-packs", sha256=SHA).files("Town")
    assert ("find_map", "Town", ("acme/carla-packs",), SHA) in town.calls


def test_a_repository_needs_the_map_name(town: FakeClient) -> None:
    with pytest.raises(MapPackError, match="set map.name"):
        MapPack("acme/carla-packs").files("")


def test_a_pack_missing_from_a_readable_repository_is_not_an_access_error(
    town: FakeClient,
) -> None:
    with pytest.raises(MapPackError, match="Other: not found") as raised:
        MapPack("acme/carla-packs/Other").files("Town")
    assert not isinstance(raised.value, PackAccessError)


# ---------------------------------------------------------------------------
# Access refused: what went wrong and how to fix it
# ---------------------------------------------------------------------------


def _refused(town: FakeClient, message: str, code: str) -> PackAccessError:
    town.refusal = (message, code)
    with pytest.raises(PackAccessError) as raised:
        MapPack(REF).files("Town")
    assert raised.value.code == code
    return raised.value


def test_no_token_says_where_one_is_looked_for(town: FakeClient) -> None:
    town.token_source = None
    error = str(
        _refused(
            town,
            "acme/carla-packs is not public and no GitHub token was found",
            "unauthenticated",
        )
    )
    assert "GitHub authentication failed" in error
    assert "No GitHub token was found" in error
    assert "gh auth login" in error and "CARLA_PACK_TOKEN" in error


@pytest.mark.parametrize(
    ("source", "fix"),
    [
        ("gh auth token", "gh auth login"),
        ("carla-pack login", "carla-pack login` again"),
        ("CARLA_PACK_TOKEN", "set CARLA_PACK_TOKEN"),
        ("GITHUB_TOKEN", "cannot read another repository"),
    ],
)
def test_a_rejected_token_names_where_it_came_from_and_how_to_renew_it(
    town: FakeClient, source: str, fix: str
) -> None:
    town.token_source = source
    error = str(
        _refused(town, "GitHub rejected the token (Bad credentials)", "unauthenticated")
    )
    assert f"GitHub rejected the token from {source}" in error
    assert "expired or been revoked" in error
    assert fix in error


def test_the_anonymous_rate_limit_asks_for_a_token(town: FakeClient) -> None:
    town.token_source = None
    error = str(
        _refused(town, "anonymous GitHub API rate limit reached", "unauthenticated")
    )
    assert "limit on requests without a token" in error


def test_no_read_access_names_the_user_and_the_repository(town: FakeClient) -> None:
    error = str(_refused(town, "acme/carla-packs: not found", "no_access"))
    assert "access denied" in error
    assert "the GitHub user alice (token from gh auth token)" in error
    assert "Ask the owner of acme/carla-packs for Read access" in error
    assert "carla-pack ls acme/carla-packs" in error


def test_a_search_of_unreadable_repositories_is_an_access_error(
    town: FakeClient,
) -> None:
    town.refusal = (
        "no pack provides map Town; not readable: acme/carla-packs (no_access)",
        "not_found",
    )
    with pytest.raises(PackAccessError, match="cannot read it"):
        MapPack("acme/carla-packs").files("Town")


def test_expired_storage_credentials_are_the_owners_to_fix(town: FakeClient) -> None:
    town.refusal = (
        "the storage credentials of acme/carla-packs expired",
        "credentials_unavailable",
    )
    with pytest.raises(PackAccessError, match="Your GitHub access is fine") as raised:
        MapPack(REF).files("Town")
    assert raised.value.code == "credentials_unavailable"


def test_refused_storage_says_to_retry(town: FakeClient) -> None:
    town.refusal = (
        "x.tar.gz: AccessDenied (the storage credentials were refused: ...)",
        "storage_error",
    )
    with pytest.raises(PackAccessError, match="storage refused the download"):
        MapPack(REF).files("Town")


@pytest.mark.parametrize("code", STORAGE_REFUSALS)
def test_google_drive_refusals_are_access_errors(town: FakeClient, code: str) -> None:
    error = str(_refused(town, "run `carla-pack drive login`", code))
    assert (
        "storage refused access. Your GitHub access to acme/carla-packs is fine"
        in error
    )
    assert error.endswith("run `carla-pack drive login`")


@pytest.mark.parametrize(
    ("reference", "message", "code"),
    [
        ("hf:acme/maps/TownPack", "cannot read carla-packs.toml", "storage_no_access"),
        ("hf:acme/maps", "not readable: hf:acme/maps (storage_no_access)", "not_found"),
    ],
)
def test_an_unreadable_hugging_face_repository_blames_no_github_access(
    monkeypatch: pytest.MonkeyPatch, reference: str, message: str, code: str
) -> None:
    """carla-pack reads Hugging Face without a token: no GitHub user or token
    is what was refused."""

    def refuse(*_: Any, **__: Any) -> Any:
        raise FakeCarlaPackError(message, code)

    whoami = MagicMock()
    client = SimpleNamespace(
        token_source="gh auth token", whoami=whoami, resolve=refuse, find_map=refuse
    )
    monkeypatch.setattr(pack_module, "_registry", lambda: _registry(client))
    with pytest.raises(PackAccessError) as raised:
        MapPack(reference).files("Town")
    error = str(raised.value)
    assert raised.value.code == code
    assert "hf:acme/maps does not exist on Hugging Face" in error
    assert message in error
    assert "GitHub" not in error
    whoami.assert_not_called()


def test_a_pack_missing_from_hugging_face_is_not_an_access_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(*_: Any, **__: Any) -> Any:
        raise FakeCarlaPackError("no release of hf:acme/maps/X matches", "not_found")

    client = SimpleNamespace(token_source=None, resolve=missing)
    monkeypatch.setattr(pack_module, "_registry", lambda: _registry(client))
    with pytest.raises(MapPackError, match="no release of hf:acme/maps/X") as raised:
        MapPack("hf:acme/maps/X").files("Town")
    assert not isinstance(raised.value, PackAccessError)


def test_a_rejected_token_while_mounting_is_an_access_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def deploy_pack(*_: Any, **__: Any) -> Any:
        raise FakeCarlaPackError(
            "GitHub rejected the token (Bad credentials)", "unauthenticated"
        )

    _deploying(monkeypatch, deploy_pack=deploy_pack)
    with pytest.raises(
        PackAccessError,
        match="Could not deploy .*GitHub rejected the token from gh auth token",
    ):
        MapPack(REF, packs_dir=tmp_path).deploy("localhost", 2000, "Town")


# ---------------------------------------------------------------------------
# resolve_map_paths
# ---------------------------------------------------------------------------


def test_a_pack_gives_the_run_its_lanelet2_map_and_opendrive(town: FakeClient) -> None:
    paths = resolve_map_paths({"pack": REF})
    assert paths.name == "Town"
    assert paths.lanelet2_path == town.root / "autoware" / "Town" / "lanelet2_map.osm"
    assert paths.xodr_path == town.root / "Content" / "Town.xodr"
    assert not paths.xodr_is_derived and not paths.overwrite_xodr
    # Pinned to the artifact the files came from.
    assert (paths.pack, paths.pack_sha256) == (f"{REF}@1.2.0", SHA)


def test_a_pack_wins_over_a_source(town: FakeClient) -> None:
    paths = resolve_map_paths(
        {
            "name": "Town",
            "pack": REF,
            "source": "git+https://example.com/maps@main#Town",
        }
    )
    assert paths.lanelet2_path == town.root / "autoware" / "Town" / "lanelet2_map.osm"


def test_a_directory_and_explicit_files_win_over_the_pack(
    town: FakeClient, tmp_path: Path
) -> None:
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "lanelet2_map.osm").write_text("<osm/>")
    xodr = tmp_path / "patched.xodr"
    xodr.write_text("<OpenDRIVE/>")
    paths = resolve_map_paths({"name": "Town", "pack": REF, "directory": str(mine)})
    assert paths.lanelet2_path == mine / "lanelet2_map.osm"
    assert paths.xodr_path == town.root / "Content" / "Town.xodr"
    paths = resolve_map_paths({"name": "Town", "pack": REF, "xodr_path": str(xodr)})
    assert paths.xodr_path == xodr
    assert paths.pack == f"{REF}@1.2.0"


def test_a_repository_is_kept_next_to_the_pack_it_resolved_to(
    town: FakeClient,
) -> None:
    # The log names the pack resolved (#2198); the deploy, the repository
    # (#3149).
    paths = resolve_map_paths({"name": "Town", "pack": "acme/carla-packs"})
    assert (paths.pack, paths.pack_sha256) == (f"{REF}@1.2.0", SHA)
    assert paths.pack_repository == "acme/carla-packs"
    assert paths.deploy_reference == "acme/carla-packs"
    named = resolve_map_paths({"name": "Town", "pack": REF})
    assert named.pack_repository is None
    assert named.deploy_reference == f"{REF}@1.2.0"
    unfetched = resolve_map_paths(
        {"name": "Town", "pack": "acme/carla-packs"}, allow_fetch=False
    )
    assert unfetched.deploy_reference == "acme/carla-packs"


def test_without_fetching_only_the_reference_is_kept(town: FakeClient) -> None:
    paths = resolve_map_paths(
        {"name": "Town", "pack": REF, "pack_sha256": SHA}, allow_fetch=False
    )
    assert (paths.pack, paths.pack_sha256) == (REF, SHA)
    assert paths.lanelet2_path is None
    assert town.calls == []


# ---------------------------------------------------------------------------
# Mounting it
# ---------------------------------------------------------------------------


class _FakeCarlaClient:
    def __init__(self, host: str, port: int) -> None:
        self.address = (host, port)
        self.timeout: Optional[float] = None

    def set_timeout(self, seconds: float) -> None:
        self.timeout = seconds


def _deploying(
    monkeypatch: pytest.MonkeyPatch, **registry: Any
) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr("typesafe_carla.carla.Client", _FakeCarlaClient)
    fake = FakeClient(Path("/nonexistent"), {}, [])
    namespace = SimpleNamespace(
        CarlaPackError=FakeCarlaPackError, Client=lambda: fake, **registry
    )
    monkeypatch.setattr(pack_module, "_registry", lambda: namespace)
    return calls


def test_a_pack_is_installed_and_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def deploy_pack(
        release: Any, target: str, *, carla_client: Any, sha256: Any, client: Any
    ) -> Any:
        seen.append(
            (release["ref"], target, carla_client.address, carla_client.timeout, sha256)
        )
        return {"name": "TownPack", "mounted": True, "maps": ["Town"], "path": target}

    _deploying(monkeypatch, deploy_pack=deploy_pack)
    target = tmp_path / "packs"
    MapPack(REF, sha256=SHA, packs_dir=target).deploy(
        "carla", 2000, "Town", timeout=9.0
    )
    # Resolved once, by the framework, and handed over as the release.
    assert seen == [(f"{REF}@1.2.0", str(target), ("carla", 2000), 9.0, SHA)]
    assert target.is_dir()


def test_a_pack_the_server_did_not_mount_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _deploying(
        monkeypatch,
        deploy_pack=lambda *a, **k: {"name": "TownPack", "mounted": False, "path": "x"},
    )
    with pytest.raises(MapPackError, match="did not mount"):
        MapPack(REF, packs_dir=tmp_path).deploy("localhost", 2000, "Town")


def test_a_repository_mounts_nothing_when_the_server_has_the_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def ensure_map(carla: Any, map_name: str, target: str, **kw: Any) -> None:
        seen.append((map_name, target, kw))
        return None

    _deploying(monkeypatch, ensure_map=ensure_map)
    MapPack("acme/carla-packs", packs_dir=tmp_path).deploy("localhost", 2000, "Town")
    assert seen[0][:2] == ("Town", str(tmp_path))
    assert seen[0][2]["repos"] == ["acme/carla-packs"]
    assert seen[0][2]["sha256"] is None


class _ServerWithPacks(_FakeCarlaClient):
    """A CARLA client whose server lists *packs* (``ContentPackInfo``s), or
    cannot list any when *packs* is ``None``."""

    packs: Optional[list[Any]] = []

    def get_content_packs(self) -> list[Any]:
        if self.packs is None:
            raise RuntimeError("Client.get_content_packs needs CARLA 0.10.0")
        return list(self.packs)


def _pack_info(name: str, version: str, mounted: bool = True) -> Any:
    return SimpleNamespace(
        name=name, version=version, mounted=mounted, maps=[f"/{name}/Maps/Town"]
    )


@pytest.mark.parametrize(
    "packs",
    [
        [_pack_info("TownPack", "1.2.0"), _pack_info("OtherPack", "2.0.0")],
        [_pack_info("OtherPack", "2.0.0"), _pack_info("TownPack", "1.2.0")],
    ],
    ids=["resolved-first", "resolved-last"],
)
def test_two_mounted_packs_providing_the_map_are_refused_in_any_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, packs: list[Any]
) -> None:
    # The map is loaded by its short name: whose world loads is not known.
    with pytest.raises(MapPackError, match="ambiguous") as excinfo:
        _deploy_on_a_server_with_the_map(tmp_path, monkeypatch, packs)
    assert "TownPack@1.2.0" in str(excinfo.value)
    assert "OtherPack@2.0.0" in str(excinfo.value)


def _deploy_on_a_server_with_the_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, packs: Optional[list[Any]]
) -> None:
    """Deploy ``acme/carla-packs``, resolved to TownPack 1.2.0, on a server
    that already has Town (ensure_map mounts nothing) and lists *packs*."""
    _deploying(monkeypatch, ensure_map=lambda *a, **k: None)
    monkeypatch.setattr(_ServerWithPacks, "packs", packs)
    monkeypatch.setattr("typesafe_carla.carla.Client", _ServerWithPacks)
    MapPack(
        "acme/carla-packs", sha256=SHA, packs_dir=tmp_path, resolved=f"{REF}@1.2.0"
    ).deploy("localhost", 2000, "Town")


@pytest.mark.parametrize(
    "mounted", [_pack_info("TownPack", "1.1.0"), _pack_info("OtherPack", "1.2.0")]
)
def test_a_repository_refuses_the_map_from_another_mounted_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mounted: Any
) -> None:
    # The run would read TownPack 1.2.0's map files on another world (#3149).
    with pytest.raises(MapPackError) as excinfo:
        _deploy_on_a_server_with_the_map(tmp_path, monkeypatch, [mounted])
    message = str(excinfo.value)
    assert f"{mounted.name}@{mounted.version}" in message
    assert f"{REF}@1.2.0" in message
    assert "restart the server" in message
    assert f"acme/carla-packs/{mounted.name}@{mounted.version}" in message


@pytest.mark.parametrize(
    "packs",
    [
        pytest.param([_pack_info("TownPack", "1.2.0")], id="the-resolved-pack"),
        pytest.param([], id="a-built-in-map"),
        pytest.param([_pack_info("TownPack", "1.1.0", mounted=False)], id="unmounted"),
        pytest.param(None, id="no-content-pack-api"),
    ],
)
def test_a_repository_uses_the_servers_map_when_it_is_the_resolved_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, packs: Optional[list[Any]]
) -> None:
    _deploy_on_a_server_with_the_map(tmp_path, monkeypatch, packs)


class _InstallingClient(FakeClient):
    """A FakeClient that installs, as carla-pack's Rust core does: into
    ``<packs_dir>/<name>``, a no-op when that version is installed there."""

    def __init__(self) -> None:
        super().__init__(Path("/nonexistent"), {}, ["/TownPack/Maps/Town"])
        self.installs: list[tuple[str, str]] = []

    def _release(self) -> dict[str, Any]:
        return {**super()._release(), "version": "1.2.0"}

    def install(
        self, release: dict[str, Any], packs_dir: str, **_: Any
    ) -> dict[str, Any]:
        self.installs.append((release["ref"], packs_dir))
        return {
            "name": release["name"],
            "version": release["version"],
            "maps": list(release["maps"]),
            "path": str(Path(packs_dir) / release["name"]),
            "already_installed": False,
        }


class _MountingServer(_ServerWithPacks):
    """A server listing *packs* that mounts what it is asked to."""

    mounts: list[str] = []

    def mount_content_pack(self, path: str) -> Any:
        self.mounts.append(path)
        return SimpleNamespace(mounted=True, maps=["/TownPack/Maps/Town"])


def _named_pack_server(
    monkeypatch: pytest.MonkeyPatch, packs: list[Any]
) -> tuple[_InstallingClient, list[str]]:
    """carla-pack's own deploy_pack, with a registry client that installs and
    a server listing *packs*; the client and what the server mounts."""
    registry = pytest.importorskip("carla_pack_registry")
    client = _InstallingClient()
    mounts: list[str] = []
    monkeypatch.setattr(_MountingServer, "packs", packs)
    monkeypatch.setattr(_MountingServer, "mounts", mounts)
    monkeypatch.setattr("typesafe_carla.carla.Client", _MountingServer)
    namespace = SimpleNamespace(
        CarlaPackError=FakeCarlaPackError,
        Client=lambda: client,
        deploy_pack=registry.deploy_pack,
    )
    monkeypatch.setattr(pack_module, "_registry", lambda: namespace)
    return client, mounts


def _deploy_a_named_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, packs: list[Any]
) -> tuple[_InstallingClient, list[str]]:
    """Deploy ``TownPack@1.2.0`` on a :func:`_named_pack_server`."""
    client, mounts = _named_pack_server(monkeypatch, packs)
    MapPack(f"{REF}@1.2.0", packs_dir=tmp_path).deploy("localhost", 2000, "Town")
    return client, mounts


@pytest.mark.parametrize(
    "mounted",
    [
        pytest.param(_pack_info("TownPack", "1.1.0"), id="providing-the-map"),
        pytest.param(
            SimpleNamespace(
                name="TownPack", version="1.1.0", mounted=True, maps=["/TownPack/X"]
            ),
            id="not-providing-the-map",
        ),
    ],
)
def test_a_named_pack_refuses_another_version_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mounted: Any
) -> None:
    # carla-pack compares the mounted pack's name only: 1.1.0 mounted from
    # another directory ran the run on 1.1.0's world with 1.2.0's files (#4173).
    with pytest.raises(MapPackError) as excinfo:
        _deploy_a_named_pack(tmp_path, monkeypatch, [mounted])
    message = str(excinfo.value)
    assert "TownPack@1.1.0" in message
    assert f"{REF}@1.2.0" in message
    assert "restart the server" in message


def test_a_named_pack_refused_installs_and_mounts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, mounts = _named_pack_server(monkeypatch, [_pack_info("TownPack", "1.1.0")])
    with pytest.raises(MapPackError, match="TownPack@1.1.0"):
        MapPack(f"{REF}@1.2.0", packs_dir=tmp_path).deploy("localhost", 2000, "Town")
    assert client.installs == []
    assert mounts == []


def test_a_named_pack_refuses_another_pack_providing_the_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(MapPackError) as excinfo:
        _deploy_a_named_pack(tmp_path, monkeypatch, [_pack_info("OtherPack", "2.0.0")])
    message = str(excinfo.value)
    assert "OtherPack@2.0.0" in message
    assert f"map.pack names {REF}@1.2.0" in message
    assert "acme/carla-packs/OtherPack@2.0.0" in message


def test_a_named_pack_already_mounted_is_left_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, mounts = _deploy_a_named_pack(
        tmp_path, monkeypatch, [_pack_info("TownPack", "1.2.0")]
    )
    # deploy_pack's fast path: the one install is carla-pack's no-op check of
    # the installed version, and nothing is mounted again; resolved once.
    assert client.installs == [(f"{REF}@1.2.0", str(tmp_path))]
    assert mounts == []
    assert [c[0] for c in client.calls] == ["resolve"]


def test_a_named_pack_on_a_server_without_it_is_installed_and_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, mounts = _deploy_a_named_pack(
        tmp_path, monkeypatch, [_pack_info("OtherPack", "2.0.0", mounted=False)]
    )
    assert client.installs == [(f"{REF}@1.2.0", str(tmp_path))]
    assert mounts == [str(tmp_path / "TownPack")]
    assert [c[0] for c in client.calls] == ["resolve"]


def _malformed_repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """carla-pack itself, offline, with a malformed ``CARLA_PACK_REPOS``."""
    registry = pytest.importorskip("carla_pack_registry")
    monkeypatch.setenv("CARLA_PACK_OFFLINE", "1")
    monkeypatch.setenv("CARLA_PACK_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CARLA_PACK_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("CARLA_PACK_TOKEN", "unused")
    monkeypatch.setenv("CARLA_PACK_REPOS", "tier4/carla-packs,typo")
    monkeypatch.setattr("typesafe_carla.carla.Client", _FakeCarlaClient)
    return registry


@pytest.mark.parametrize("call", ["release", "files", "deploy"])
def test_a_malformed_carla_pack_repos_is_a_map_pack_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    # Building the client escaped as carla-pack's raw error (#4173).
    registry = _malformed_repos(tmp_path, monkeypatch)
    pack = MapPack(REF, packs_dir=tmp_path / "packs")
    with pytest.raises(MapPackError, match="typo") as excinfo:
        if call == "release":
            pack.release("Town")
        elif call == "files":
            pack.files("Town")
        else:
            pack.deploy("localhost", 2000, "Town")
    assert not isinstance(excinfo.value, registry.CarlaPackError)
    assert isinstance(excinfo.value.__cause__, registry.CarlaPackError)


def test_a_malformed_carla_pack_repos_is_an_invalid_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.sweeper.expand import load_sweep_map

    _malformed_repos(tmp_path, monkeypatch)
    map_cfg = OmegaConf.create({"name": "Town", "pack": REF})
    with pytest.raises(ValueError, match=r"^sweep: .*map\.pack=.*typo") as excinfo:
        load_sweep_map(map_cfg, prefix="sweep: ")
    assert isinstance(excinfo.value.__cause__, MapPackError)


def test_a_failed_deploy_is_a_map_pack_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def deploy_pack(*_: Any, **__: Any) -> Any:
        raise FakeCarlaPackError("checksum mismatch", "checksum_mismatch")

    _deploying(monkeypatch, deploy_pack=deploy_pack)
    with pytest.raises(MapPackError, match="checksum mismatch"):
        MapPack(REF, packs_dir=tmp_path).deploy("localhost", 2000, "Town")


def test_the_queue_mounts_the_pack_before_it_loads_the_map() -> None:
    order = MagicMock()
    map_pack = MagicMock(spec=MapPack)
    order.attach_mock(map_pack.deploy, "deploy")
    with (
        patch("autoware_carla_scenario.scenario_queue.CarlaServerManager") as server,
        patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner_cls,
    ):
        server.return_value = MagicMock(timeout=120.0)
        runner = MagicMock(spec=ScenarioRunner)
        order.attach_mock(runner.load_map_by_name, "load_map_by_name")
        runner_cls.return_value = runner
        queue = ScenarioQueue(map_name="Town", map_pack=map_pack)
        queue.start()
    assert [c[0] for c in order.mock_calls] == ["deploy", "load_map_by_name"]
    assert map_pack.deploy.call_args.args == ("localhost", 2000, "Town")


# ---------------------------------------------------------------------------
# The runner's config
# ---------------------------------------------------------------------------


def test_the_run_builds_the_pack_the_files_came_from(tmp_path: Path) -> None:
    cfg = OmegaConf.create(
        {"map": {"pack": REF}, "server": {"packs_dir": str(tmp_path)}}
    )
    paths = MapPaths(pack=f"{REF}@1.2.0", pack_sha256=SHA)
    assert run.build_map_pack(cfg, paths) == MapPack(
        f"{REF}@1.2.0", sha256=SHA, packs_dir=tmp_path
    )
    assert run.build_map_pack(cfg, MapPaths()) is None


def test_the_run_deploys_a_repository_as_a_repository(tmp_path: Path) -> None:
    # Pinned to the artifact resolved, but deployed through ensure_map so a
    # server that already has the map is used as it is (#3149).
    cfg = OmegaConf.create(
        {"map": {"pack": "acme/carla-packs"}, "server": {"packs_dir": str(tmp_path)}}
    )
    paths = MapPaths(
        pack=f"{REF}@1.2.0", pack_sha256=SHA, pack_repository="acme/carla-packs"
    )
    map_pack = run.build_map_pack(cfg, paths)
    assert map_pack == MapPack(
        "acme/carla-packs", sha256=SHA, packs_dir=tmp_path, resolved=f"{REF}@1.2.0"
    )
    assert map_pack is not None and map_pack.is_repository
    # Not fetched: nothing resolved to check a mounted pack against.
    unfetched = MapPaths(
        pack="acme/carla-packs", pack_sha256=None, pack_repository="acme/carla-packs"
    )
    assert run.build_map_pack(cfg, unfetched) == MapPack(
        "acme/carla-packs", packs_dir=tmp_path
    )


@pytest.mark.parametrize("server_has_map", [True, False])
def test_a_run_on_a_repository_asks_the_server_for_the_map_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server_has_map: bool
) -> None:
    # resolve_map_paths, build_map_pack, then deploy, as a run does (#3149).
    client = _town(tmp_path / "pack")
    calls: list[tuple[Any, ...]] = []

    def ensure_map(carla: Any, map_name: str, target: str, **kw: Any) -> Any:
        calls.append(("ensure_map", map_name, kw["repos"], kw["sha256"]))
        if server_has_map:
            return None
        return {"name": "TownPack", "mounted": True, "maps": ["Town"], "path": target}

    def deploy_pack(ref: str, *_: Any, **__: Any) -> Any:
        calls.append(("deploy_pack", ref))
        return {"name": "TownPack", "mounted": True, "maps": ["Town"], "path": ""}

    monkeypatch.setattr("typesafe_carla.carla.Client", _FakeCarlaClient)
    monkeypatch.setattr(
        pack_module,
        "_registry",
        lambda: _registry(client, ensure_map=ensure_map, deploy_pack=deploy_pack),
    )
    cfg = OmegaConf.create(
        {
            "map": {"name": "Town", "pack": "acme/carla-packs"},
            "server": {"packs_dir": str(tmp_path / "packs")},
        }
    )
    paths = resolve_map_paths(cfg.map)
    map_pack = run.build_map_pack(cfg, paths)
    assert map_pack is not None
    map_pack.deploy("localhost", 2000, "Town")
    assert calls == [("ensure_map", "Town", ["acme/carla-packs"], SHA)]
    # The log still names the pack the search resolved (#2198).
    assert run._map_source(cfg, paths) == f"carla-pack:{REF}@1.2.0"


def test_the_trajectory_log_names_the_pack_as_resolved() -> None:
    # map.pack names a repository (searched) or a pack without a version: the
    # log names the pack and version the run read, as resolved (#2198).
    resolved = SimpleNamespace(source=None)
    paths = SimpleNamespace(pack=f"{REF}@1.2.0", resolved=resolved)
    for configured in ("acme/carla-packs", REF):
        cfg = OmegaConf.create({"map": {"pack": configured}})
        assert run._map_source(cfg, paths) == f"carla-pack:{REF}@1.2.0"
    # The pack's Lanelet2 map wins over map.source (resolve_map_paths).
    cfg = OmegaConf.create(
        {"map": {"pack": REF, "source": "git+https://example.com/o/maps@v1#T"}}
    )
    assert run._map_source(cfg, paths) == f"carla-pack:{REF}@1.2.0"
    assert (
        run._map_source(
            OmegaConf.create({"map": {"pack": REF, "directory": "/maps/T"}}), paths
        )
        == "/maps/T"
    )


def test_a_pack_without_lanelet2_leaves_the_map_source_to_map_source() -> None:
    # The Lanelet2 map was map.source's, so the log names map.source (#2198).
    source = "git+https://example.com/o/maps@v1#T"
    paths = SimpleNamespace(
        pack=f"{REF}@1.2.0", resolved=SimpleNamespace(source=object())
    )
    cfg = OmegaConf.create({"map": {"pack": REF, "source": source}})
    assert run._map_source(cfg, paths) == source
    # Without map.source the pack is still where the CARLA map came from.
    no_lanelet2 = SimpleNamespace(pack=f"{REF}@1.2.0", resolved=None)
    cfg = OmegaConf.create({"map": {"pack": REF}})
    assert run._map_source(cfg, no_lanelet2) == f"carla-pack:{REF}@1.2.0"


def test_a_blank_directory_or_source_does_not_hide_the_pack() -> None:
    # Blank is unset, as resolve_map_paths reads it (#2198).
    paths = SimpleNamespace(pack=f"{REF}@1.2.0", resolved=None)
    cfg = OmegaConf.create({"map": {"pack": REF, "directory": " ", "source": ""}})
    assert run._map_source(cfg, paths) == f"carla-pack:{REF}@1.2.0"


def test_the_logged_pack_is_the_one_resolve_map_paths_resolved(
    town: FakeClient,
) -> None:
    for configured in ("acme/carla-packs", REF):
        cfg = OmegaConf.create({"map": {"name": "Town", "pack": configured}})
        paths = resolve_map_paths(cfg.map)
        assert run._map_source(cfg, paths) == f"carla-pack:{REF}@1.2.0"


def test_a_batch_must_share_its_pack() -> None:
    a = OmegaConf.create({"map": {"name": "Town", "pack": REF}})
    b = OmegaConf.create({"map": {"name": "Town", "pack": f"{REF}@2.0.0"}})
    with pytest.raises(run.RunConfigError, match="map.pack"):
        run.check_batch_map([a, b])


def test_the_real_carla_pack_takes_a_hugging_face_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline with an empty cache nothing is found, but the reference itself
    is one carla-pack knows (its ``usage`` error is a malformed one)."""
    registry = pytest.importorskip("carla_pack_registry")
    monkeypatch.setenv("CARLA_PACK_OFFLINE", "1")
    monkeypatch.setenv("CARLA_PACK_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CARLA_PACK_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("CARLA_PACK_TOKEN", "unused")
    with pytest.raises(registry.CarlaPackError) as raised:
        registry.Client().resolve("hf:acme/maps/TownPack@1.0.0")
    assert raised.value.args[1] == "offline"


def test_the_real_carla_pack_takes_the_arguments_the_fakes_do() -> None:
    """The fakes above stand in for carla-pack-registry: its API must take
    what maps/pack.py passes them."""
    import inspect

    registry = pytest.importorskip("carla_pack_registry")
    for method, names in {
        "resolve": ("reference", "sha256"),
        "find_map": ("map_name", "repos", "sha256"),
        "formats": ("release",),
        "map_data": ("release", "map_name", "format"),
    }.items():
        signature = getattr(registry.Client, method).__text_signature__
        assert all(name in signature for name in names), (method, signature)
    assert {"carla_client", "sha256"} <= set(
        inspect.signature(registry.deploy_pack).parameters
    )
    assert {"repos", "sha256"} <= set(inspect.signature(registry.ensure_map).parameters)
    assert issubclass(registry.CarlaPackError, Exception)


# ---------------------------------------------------------------------------
# The sweeper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reference", "refusal", "error"),
    [
        (REF, ("Bad credentials", "unauthenticated"), PackAccessError),
        ("acme/carla-packs", ("Town: not found", "not_found"), MapPackError),
    ],
)
def test_a_pack_the_sweeper_cannot_fetch_is_an_invalid_sweep(
    town: FakeClient, reference: str, refusal: tuple[str, str], error: type[Exception]
) -> None:
    # A RuntimeError escaped scenario-expand, a --multirun batch and the
    # sweeper raw; it is a ValueError naming the map, as a source is (#2198).
    from autoware_carla_scenario.sweeper.expand import load_sweep_map

    town.refusal = refusal
    map_cfg = OmegaConf.create({"name": "Town", "pack": reference})
    with pytest.raises(ValueError, match=rf"^sweep: .*map\.pack={reference}") as e:
        load_sweep_map(map_cfg, prefix="sweep: ")
    assert isinstance(e.value.__cause__, error)
