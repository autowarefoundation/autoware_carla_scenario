"""HD maps that live in a git repository.

Everything here runs against a repository created in ``tmp_path``, so the tests
say nothing about HuggingFace being reachable and never wait on it.  That is
also what lets them assert the thing that matters most about the cache: after
the first checkout, the map resolves with the *origin deleted*, which no
mock-based test could establish.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import multiprocessing
import os
import re
import shutil
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import pytest

if TYPE_CHECKING:
    from autoware_carla_scenario.authoring.persistence import DraftStore

from autoware_carla_scenario.maps import (
    GitMapCache,
    MapCacheError,
    MapSource,
    MapSourceError,
    cached_map,
    list_maps,
    map_root,
    pin_source,
    resolve_directory,
    resolve_map,
    resolve_map_paths,
)
from autoware_carla_scenario.maps.cache import (
    AUTOWARE_DATA_DIR_ENV,
    CACHE_ROOT_ENV,
    _copy_atomically,
    is_lfs_pointer,
)
from autoware_carla_scenario.maps.opendrive import (
    OpenDriveUnavailable,
    capture_opendrive,
    ensure_xodr,
    install_xodr,
    installed_xodr,
    map_asset_env_var,
    map_asset_path,
    original_xodr_path,
)
from autoware_carla_scenario.maps.resolver import MapResolutionError

# A Lanelet2 map small enough to inline and real enough to be recognised as one.
_OSM = """<?xml version='1.0' encoding='UTF-8'?>
<osm version="0.6">
  <node id="1" lat="0.0" lon="0.0" version="1"/>
</osm>
"""


def _git(cwd: Path, *args: str) -> None:
    """Run a git command in *cwd*, failing the test on a non-zero exit."""
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        },
    )


@pytest.fixture
def origin_repo(tmp_path: Path) -> Path:
    """A git repository laid out the way a published map repository is."""
    repo = tmp_path / "origin"
    (repo / "autoware_maps" / "TownA").mkdir(parents=True)
    (repo / "autoware_maps" / "TownB").mkdir(parents=True)
    (repo / "docs").mkdir()

    (repo / "autoware_maps" / "TownA" / "lanelet2_map.osm").write_text(_OSM)
    (repo / "autoware_maps" / "TownA" / "map_projector_info.yaml").write_text(
        "projector_type: Local\n"
    )
    (repo / "autoware_maps" / "TownB" / "lanelet2_map.osm").write_text(_OSM)
    (repo / "autoware_maps" / "TownB" / "TownB.xodr").write_text("<OpenDRIVE/>")
    (repo / "docs" / "README.md").write_text("not a map\n")

    _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
    _git(repo, "add", "-A")
    _git(repo, "commit", "--quiet", "-m", "Publish TownA and TownB")
    return repo


@pytest.fixture
def cache(tmp_path: Path) -> GitMapCache:
    """A map cache rooted somewhere this test owns."""
    return GitMapCache(tmp_path / "map_root")


def _uri(repo: Path, path: str = "autoware_maps/TownA", ref: str = "main") -> str:
    """Return a source URI naming *path* in the local *repo*."""
    return f"git+file://{repo}@{ref}#{path}"


def _git_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the git subcommand of every git invocation the cache makes."""
    seen: list[str] = []
    original = GitMapCache._git

    def _spy(self: Any, cwd: Any, *args: str, **kwargs: Any) -> str:
        seen.append(args[0])
        return str(original(self, cwd, *args, **kwargs))

    monkeypatch.setattr(GitMapCache, "_git", _spy)
    return seen


def _head(repo: Path) -> str:
    """Return the repository's current commit."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _resolve_in_child(root: str, uri: str, barrier: Any, results: Any) -> None:
    """Resolve *uri* in a process of its own, once every sibling is ready."""
    barrier.wait(60)
    try:
        resolved = resolve_map(uri, cache=GitMapCache(Path(root)))
    except Exception as exc:  # noqa: BLE001 -- reported to the parent
        results.put((uri, "", repr(exc)))
    else:
        results.put((uri, str(resolved.lanelet2_path), ""))


# ---------------------------------------------------------------------------
# Source URIs
# ---------------------------------------------------------------------------


class TestMapSource:
    """Parsing what a person has: a URL out of a repository browser."""

    @pytest.mark.parametrize(
        ("uri", "repo_url", "ref", "path"),
        [
            (
                "https://huggingface.co/datasets/OWNER/NAME/tree/splatsim/maps/T",
                "https://huggingface.co/datasets/OWNER/NAME",
                "splatsim",
                "maps/T",
            ),
            (
                "https://github.com/OWNER/NAME/tree/main/maps/T",
                "https://github.com/OWNER/NAME",
                "main",
                "maps/T",
            ),
            (
                "https://huggingface.co/datasets/O/N/resolve/dev/m/lanelet2_map.osm",
                "https://huggingface.co/datasets/O/N",
                "dev",
                "m/lanelet2_map.osm",
            ),
            (
                "git+https://example.com/o/n@v1.2#maps/T",
                "https://example.com/o/n",
                "v1.2",
                "maps/T",
            ),
            ("https://example.com/o/n", "https://example.com/o/n", "", ""),
            # A ref may contain '/': everything after the last '@' of the
            # repository path is the ref (#671).
            (
                "git+https://github.com/o/r@feature/x#maps",
                "https://github.com/o/r",
                "feature/x",
                "maps",
            ),
            (
                "https://user@example.com/o/n@release/1.0",
                "https://user@example.com/o/n",
                "release/1.0",
                "",
            ),
            (
                "git@github.com:o/r.git@feature/x#maps/T",
                "git@github.com:o/r.git",
                "feature/x",
                "maps/T",
            ),
            (
                "https://github.com/o/n/tree/dev/maps/T@feature/x",
                "https://github.com/o/n",
                "feature/x",
                "maps/T",
            ),
            # An scp-like URL with no '/' at all is still a repository (#671).
            ("git@example.com:maps.git@v1", "git@example.com:maps.git", "v1", ""),
            ("git@example.com:maps.git", "git@example.com:maps.git", "", ""),
            ("git@github.com:o/r", "git@github.com:o/r", "", ""),
            ("git@github.com:o/r@main", "git@github.com:o/r", "main", ""),
            (
                "ssh://git@github.com/o/r.git@v2",
                "ssh://git@github.com/o/r.git",
                "v2",
                "",
            ),
            ("file:///srv/maps@main#T", "file:///srv/maps", "main", "T"),
            (
                "ssh://git@example.com:2222/o/r.git@feature/x",
                "ssh://git@example.com:2222/o/r.git",
                "feature/x",
                "",
            ),
            (
                "git+ssh://git@example.com/o/r@release/1.0#maps",
                "ssh://git@example.com/o/r",
                "release/1.0",
                "maps",
            ),
            # A remote path's own '@' is written '%40' and is then no split.
            (
                "https://example.com/o/a%40b@v1",
                "https://example.com/o/a%40b",
                "v1",
                "",
            ),
            ("/srv/maps@main", "/srv/maps", "main", ""),
            ("/srv/maps", "/srv/maps", "", ""),
            # GitLab's views sit behind a '-' segment (#1046).
            (
                "https://gitlab.com/o/maps/-/tree/main/nishishinjuku",
                "https://gitlab.com/o/maps",
                "main",
                "nishishinjuku",
            ),
            (
                "https://gitlab.com/o/maps/-/blob/v1.0/m/lanelet2_map.osm",
                "https://gitlab.com/o/maps",
                "v1.0",
                "m/lanelet2_map.osm",
            ),
            (
                "https://gitlab.com/o/maps/-/raw/dev/m/lanelet2_map.osm",
                "https://gitlab.com/o/maps",
                "dev",
                "m/lanelet2_map.osm",
            ),
            (
                "https://gitlab.com/o/maps/-/tree/main",
                "https://gitlab.com/o/maps",
                "main",
                "",
            ),
            # The '-' ends the repository, so a subgroup path is unambiguous.
            (
                "https://gitlab.com/group/sub/maps/-/tree/main/maps/T",
                "https://gitlab.com/group/sub/maps",
                "main",
                "maps/T",
            ),
            (
                "https://gitlab.com/group/sub/maps/-/tree/main/maps/T@v2",
                "https://gitlab.com/group/sub/maps",
                "v2",
                "maps/T",
            ),
            # GitHub's form is unchanged.
            (
                "https://github.com/o/maps/blob/main/m/lanelet2_map.osm",
                "https://github.com/o/maps",
                "main",
                "m/lanelet2_map.osm",
            ),
            # A self-hosted GitLab, subgroups included.
            (
                "https://git.example.com/g/s/maps/-/raw/main/m/lanelet2_map.osm",
                "https://git.example.com/g/s/maps",
                "main",
                "m/lanelet2_map.osm",
            ),
            # A host in any case, with a port or a user, is still that host
            # (#2729).
            (
                "https://HuggingFace.co/datasets/o/n/tree/main/maps/T",
                "https://HuggingFace.co/datasets/o/n",
                "main",
                "maps/T",
            ),
            (
                "https://huggingface.co:443/datasets/o/n/tree/main/maps/T",
                "https://huggingface.co:443/datasets/o/n",
                "main",
                "maps/T",
            ),
            (
                "https://TOKEN@HUGGINGFACE.CO:443/datasets/o/n/tree/main/maps/T",
                "https://TOKEN@HUGGINGFACE.CO:443/datasets/o/n",
                "main",
                "maps/T",
            ),
            (
                "https://huggingface.co./datasets/o/n/tree/main/maps/T",
                "https://huggingface.co./datasets/o/n",
                "main",
                "maps/T",
            ),
            (
                "https://GitHub.com:443/o/maps/tree/main/-/tree/x",
                "https://GitHub.com:443/o/maps",
                "main",
                "-/tree/x",
            ),
            # On GitHub and HuggingFace a '-' is a directory in the path.
            (
                "https://github.com/o/maps/tree/main/-/tree/x",
                "https://github.com/o/maps",
                "main",
                "-/tree/x",
            ),
            (
                "https://huggingface.co/datasets/o/maps/tree/main/-/raw/x",
                "https://huggingface.co/datasets/o/maps",
                "main",
                "-/raw/x",
            ),
            # A GitHub-style view ahead of the '-' wins on any host.
            (
                "https://git.example.com/o/maps/tree/main/-/x",
                "https://git.example.com/o/maps",
                "main",
                "-/x",
            ),
        ],
    )
    def test_parses_the_urls_people_actually_have(
        self, uri: str, repo_url: str, ref: str, path: str
    ) -> None:
        source = MapSource.parse(uri)
        assert (source.repo_url, source.ref, source.path) == (repo_url, ref, path)

    @pytest.mark.parametrize(
        ("uri", "repo_url", "ref", "path"),
        [
            # A HuggingFace PR ref is percent-encoded in the page URL (#1052).
            (
                "https://huggingface.co/datasets/o/maps/tree/refs%2Fpr%2F3/m/T",
                "https://huggingface.co/datasets/o/maps",
                "refs/pr/3",
                "m/T",
            ),
            # A space in the path.
            (
                "https://github.com/o/maps/tree/main/maps/My%20Town",
                "https://github.com/o/maps",
                "main",
                "maps/My Town",
            ),
            # An encoded '/' in a ref stays in the ref: the split comes first.
            (
                "https://github.com/o/maps/tree/feature%2Fx/maps/T",
                "https://github.com/o/maps",
                "feature/x",
                "maps/T",
            ),
            # GitLab page URLs are decoded the same way, split first.
            (
                "https://gitlab.com/g/sub/maps/-/tree/feature%2Fx/maps/My%20Town",
                "https://gitlab.com/g/sub/maps",
                "feature/x",
                "maps/My Town",
            ),
            # An already-decoded space is left as it is.
            (
                "https://github.com/o/maps/tree/main/maps/My Town",
                "https://github.com/o/maps",
                "main",
                "maps/My Town",
            ),
            # Plain GitHub and GitLab page URLs are unchanged.
            (
                "https://github.com/o/maps/tree/main/maps/T",
                "https://github.com/o/maps",
                "main",
                "maps/T",
            ),
            (
                "https://gitlab.com/o/maps/-/tree/main/maps/T",
                "https://gitlab.com/o/maps",
                "main",
                "maps/T",
            ),
        ],
    )
    def test_decodes_the_ref_and_path_of_a_page_url(
        self, uri: str, repo_url: str, ref: str, path: str
    ) -> None:
        source = MapSource.parse(uri)
        assert (source.repo_url, source.ref, source.path) == (repo_url, ref, path)
        assert MapSource.parse(source.uri) == source

    def test_an_explicit_ref_and_a_plain_url_are_not_decoded(self) -> None:
        source = MapSource.parse("https://example.com/o/a%20b@v%201#m%20T")
        assert (source.repo_url, source.ref, source.path) == (
            "https://example.com/o/a%20b",
            "v%201",
            "m%20T",
        )

    def test_canonical_form_round_trips(self) -> None:
        uri = "https://huggingface.co/datasets/O/N/tree/dev/maps/T"
        assert MapSource.parse(MapSource.parse(uri).uri) == MapSource.parse(uri)

    def test_an_explicit_ref_wins_over_the_one_in_a_page_url(self) -> None:
        source = MapSource.parse("https://github.com/o/n/tree/dev/maps/T@v9")
        assert source.ref == "v9"

    def test_userinfo_is_not_mistaken_for_a_ref(self) -> None:
        assert MapSource.parse("https://user@example.com/o/n").ref == ""

    @pytest.mark.parametrize("scheme", ["", "file://"])
    def test_an_at_in_an_existing_local_directory_is_not_a_ref(
        self, tmp_path: Path, scheme: str
    ) -> None:
        # Nix store paths and user@domain home directories are real: a local
        # path that exists is the repository, '@' and all (#671).
        repo = tmp_path / "maps@2" / "repo"
        repo.mkdir(parents=True)
        source = MapSource.parse(f"{scheme}{repo}#T")
        assert (source.repo_url, source.ref, source.path) == (
            f"{scheme}{repo}",
            "",
            "T",
        )

    @pytest.mark.parametrize("scheme", ["", "file://"])
    def test_a_local_ref_follows_the_last_at_that_leaves_a_directory(
        self, tmp_path: Path, scheme: str
    ) -> None:
        repo = tmp_path / "maps@2" / "repo"
        repo.mkdir(parents=True)
        source = MapSource.parse(f"{scheme}{repo}@feature/x#T")
        assert (source.repo_url, source.ref) == (f"{scheme}{repo}", "feature/x")
        assert MapSource.parse(source.uri) == source

    def test_a_missing_local_path_falls_back_to_the_last_at(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "maps@2" / "repo"
        source = MapSource.parse(f"file://{missing}")
        assert (source.repo_url, source.ref) == (f"file://{tmp_path}/maps", "2/repo")

    def test_a_percent_encoded_at_is_never_a_split(self, tmp_path: Path) -> None:
        source = MapSource.parse(f"file://{tmp_path}/maps%402/repo@main")
        assert (source.repo_url, source.ref) == (
            f"file://{tmp_path}/maps%402/repo",
            "main",
        )

    def test_a_ref_with_a_slash_round_trips(self) -> None:
        source = MapSource(repo_url="https://github.com/o/r", ref="feature/x", path="m")
        assert MapSource.parse(source.uri) == source

    def test_only_a_full_commit_counts_as_pinned(self) -> None:
        base = "https://example.com/o/n"
        assert not MapSource.parse(f"{base}@main").pinned
        assert not MapSource.parse(f"{base}@1a2b3c4").pinned
        assert MapSource.parse(f"{base}@{'a1' * 20}").pinned

    def test_a_trailing_newline_is_no_commit(self) -> None:
        """``$`` matched before a final newline (#2414)."""
        from autoware_carla_scenario.maps import source

        full = "A1" * 20
        assert source.looks_like_commit(full) and source.looks_like_commit("1a2b")
        assert not source.looks_like_commit(full + "\n")
        assert not source.looks_like_commit("1a2b\n")
        assert source._canonical_ref(full + "\n") == full + "\n"

    def test_a_repositoryless_uri_is_refused(self) -> None:
        with pytest.raises(MapSourceError):
            MapSource.parse("   ")
        with pytest.raises(MapSourceError):
            MapSource.parse("not a url")

    @pytest.mark.parametrize(
        "ref",
        [
            "main",
            "feature/x",
            "release/1.0",
            "v1.0",
            "v%201",
            "HEAD",
            "refs/heads/main",
            "refs/pr/3",
            "1a2b3c4",
            "a1" * 20,
            "my-branch_2",
        ],
    )
    def test_accepts_the_refs_git_accepts(self, ref: str) -> None:
        source = MapSource.parse(f"git+https://example.com/o/n@{ref}#m")
        assert source.ref == ref
        assert MapSource.parse(source.uri) == source

    @pytest.mark.parametrize(
        "ref",
        [
            # Read by git as an option of the command it is handed to (#1848).
            "-x",
            "--foo=bar",
            "-",
            # What `git check-ref-format` refuses.
            "a..b",
            "a b",
            "a\tb",
            "a~1",
            "a^",
            "a:b",
            "a?",
            "a*",
            "a[b",
            "a\\b",
            "/a",
            "a/",
            "a//b",
            "a.",
            "a.lock",
            "refs/heads/x.lock",
            ".hidden",
            "refs/.hidden",
        ],
    )
    def test_refuses_a_ref_git_would_not_take_as_one(self, ref: str) -> None:
        with pytest.raises(MapSourceError, match="not a usable git ref"):
            MapSource.parse(f"git+https://example.com/o/n@{ref}#m")
        with pytest.raises(MapSourceError):
            MapSource(repo_url="https://example.com/o/n", ref=ref)

    @pytest.mark.parametrize("ref", ["a@{1}", "@"])
    def test_refuses_an_at_ref_built_directly(self, ref: str) -> None:
        # parse() never yields these -- the last '@' splits the ref off -- but
        # a MapSource can be built from its fields.
        with pytest.raises(MapSourceError, match="not a usable git ref"):
            MapSource(repo_url="https://example.com/o/n", ref=ref)

    @pytest.mark.parametrize(
        "path", ["maps/T\n/*", "maps\tT", "m\x00", "m\x7f", "m\rn"]
    )
    def test_refuses_a_path_with_a_control_character(self, path: str) -> None:
        """A newline would add a sparse-checkout pattern of its own (#2233)."""
        with pytest.raises(
            MapSourceError,
            match="not a usable map path: it contains a control character",
        ):
            MapSource.parse(f"git+https://example.com/o/n@main#{path}")
        with pytest.raises(MapSourceError, match="not a usable map path"):
            MapSource(repo_url="https://example.com/o/n", path=path)

    @pytest.mark.parametrize("path", ["maps/Town[1]", "a,b", "maps/T 1", "-m"])
    def test_keeps_a_path_with_other_characters(self, path: str) -> None:
        assert MapSource(repo_url="https://example.com/o/n", path=path).path == path

    @pytest.mark.parametrize(
        ("path", "component"),
        [
            ("./maps/T", "a '.'"),
            ("maps/./T", "a '.'"),
            ("maps/T/.", "a '.'"),
            (".", "a '.'"),
            ("maps//T", "an empty"),
            ("..", "a '..'"),
            ("../outside", "a '..'"),
            ("maps/../T", "a '..'"),
        ],
    )
    def test_refuses_a_path_with_a_dot_or_empty_component(
        self, path: str, component: str
    ) -> None:
        """git's sparse checkout matches the path literally (#2269)."""
        message = (
            f"^{re.escape(repr(path))} is not a usable map path: it has "
            f"{re.escape(component)} component"
        )
        with pytest.raises(MapSourceError, match=message):
            MapSource.parse(f"git+https://example.com/o/n@main#{path}")
        with pytest.raises(MapSourceError, match=message):
            MapSource(repo_url="https://example.com/o/n", path=path)
        with pytest.raises(MapSourceError, match=message):
            MapSource(repo_url="https://example.com/o/n").with_path(path)

    @pytest.mark.parametrize("path", ["/maps/T", "maps/T/", "/maps/T/"])
    def test_drops_a_leading_or_trailing_slash_when_parsing(self, path: str) -> None:
        assert MapSource.parse(f"https://example.com/o/n#{path}").path == "maps/T"

    @pytest.mark.parametrize("path", ["/maps/T", "maps/T/"])
    def test_refuses_a_leading_or_trailing_slash_built_directly(
        self, path: str
    ) -> None:
        with pytest.raises(MapSourceError, match="an empty component"):
            MapSource(repo_url="https://example.com/o/n", path=path)

    @pytest.mark.parametrize("path", ["maps/.hidden", "maps/T..", "...", "a.b/c"])
    def test_keeps_a_component_that_only_holds_dots(self, path: str) -> None:
        assert MapSource(repo_url="https://example.com/o/n", path=path).path == path

    @pytest.mark.parametrize(
        ("uri", "name"),
        [
            ("git@example.com:maps.git", "maps"),
            ("git@example.com:maps.git@v1", "maps"),
            ("git@example.com:maps", "maps"),
            ("git@github.com:o/r.git", "r"),
            ("https://user@example.com/o/r", "r"),
            ("https://example.com/o/r.git", "r"),
            ("file:///srv/maps", "maps"),
        ],
    )
    def test_the_repository_name_leaves_out_the_host(self, uri: str, name: str) -> None:
        """An scp-like URL's ``user@host:`` is no part of it (#2269)."""
        source = MapSource.parse(uri)
        assert source.repo_name == name
        assert source.name == name

    def test_refuses_a_ref_read_out_of_a_page_url(self) -> None:
        with pytest.raises(MapSourceError, match="begins with '-'"):
            MapSource.parse("https://github.com/o/n/tree/--foo=bar/maps/T")

    @pytest.mark.parametrize(
        "uri, character",
        [
            ("https://github.com/o/r/tree/a%40b/maps/T", "@"),
            ("https://github.com/o/r/tree/feat%231/maps/T", "#"),
        ],
    )
    def test_refuses_a_ref_its_uri_cannot_hold(self, uri: str, character: str) -> None:
        """Accepted, it was written as ``git+REPO@a@b#...``, which reads back
        as another repository or ref (#2930)."""
        with pytest.raises(MapSourceError, match=f"contains '{character}'"):
            MapSource.parse(uri)
        with pytest.raises(MapSourceError, match=f"contains '{character}'"):
            MapSource(repo_url="https://github.com/o/r", ref=f"a{character}b")

    @pytest.mark.parametrize(
        "uri",
        [
            "https://github.com/o/r/tree/a@b/maps/T",
            "https://github.com/o/r/tree/main@v1",
            "https://gitlab.com/g/r/-/tree/a@b/maps/T",
            "https://github.com/o/r/blob/a@b/maps/T/map.osm",
            "https://huggingface.co/datasets/o/r/resolve/a@b/maps/T",
            "https://bitbucket.org/o/r/src/a@b/maps/T",
            "https://codeberg.org/o/r/src/branch/a@b/maps/T",
            "git+https://github.com/o/r/tree/main@v1#maps/T",
        ],
    )
    def test_refuses_an_at_inside_a_page_url_s_ref(self, uri: str) -> None:
        """Read as ``@ref``, ``/tree/a@b/maps/T`` named the ref ``b/maps/T``
        at the repository root (#2932)."""
        with pytest.raises(MapSourceError, match="has an '@' inside the ref it names"):
            MapSource.parse(uri)

    def test_an_explicit_ref_after_a_page_url_s_path_or_slash_is_kept(self) -> None:
        assert MapSource.parse("https://github.com/o/r/tree/main/@v1").ref == "v1"
        source = MapSource.parse("https://github.com/o/r/tree/dev/maps/T@v9")
        assert (source.ref, source.path) == ("v9", "maps/T")

    def test_refuses_an_at_with_no_ref_after_it(self) -> None:
        with pytest.raises(MapSourceError, match="names no ref"):
            MapSource.parse("https://example.com/o/n@")

    @pytest.mark.parametrize(
        "uri",
        [
            "https://[x/y",
            "https://[github.com/x/y",
            "git+http://[::1/x@main#maps",
        ],
    )
    def test_refuses_an_unclosed_bracket_as_a_map_source_error(self, uri: str) -> None:
        """urlsplit's own ValueError is no bare ValueError out of parse (#2279)."""
        with pytest.raises(MapSourceError, match="is not a URL a repository can be "):
            MapSource.parse(uri)

    def test_an_unclosed_bracket_is_refused_with_its_credentials_redacted(
        self,
    ) -> None:
        with pytest.raises(MapSourceError) as caught:
            MapSource.parse("https://oauth2:TOKEN@[github.com/x/y")
        assert "TOKEN" not in str(caught.value)
        assert isinstance(caught.value.__cause__, ValueError)

    def test_refuses_a_repository_that_begins_with_a_dash(self) -> None:
        with pytest.raises(MapSourceError, match="begins with '-'"):
            MapSource.parse("-oProxyCommand@host:repo.git")
        with pytest.raises(MapSourceError):
            MapSource(repo_url="--upload-pack=x")


class TestGitArguments:
    """Every user-supplied argument reaches git after ``--`` (#1848).

    git is never run: ``subprocess.run`` is replaced by a recorder, so these
    tests execute nothing whatever the cache hands it.
    """

    _COMMIT = "a1" * 20

    @pytest.fixture
    def argv(self, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
        from autoware_carla_scenario.maps import cache as cache_module

        seen: list[list[str]] = []

        def _record(args: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
            seen.append(list(args))
            out = ""
            if "ls-remote" in args:
                out = f"{self._COMMIT}\trefs/heads/main\n"
            elif "rev-parse" in args:
                out = f"{self._COMMIT}\n"
            return subprocess.CompletedProcess(args, 0, out, "")

        monkeypatch.setattr(cache_module.subprocess, "run", _record)
        return seen

    @staticmethod
    def _after_end_of_options(argv: list[str], *values: str) -> None:
        assert "--" in argv, argv
        end = argv.index("--")
        for value in values:
            assert argv.index(value) > end, argv

    def test_at_tip(self, argv: list[list[str]], cache: GitMapCache) -> None:
        source = MapSource(repo_url="https://example.invalid/o/n", ref="main")
        assert cache.at_tip(source).ref == self._COMMIT
        (call,) = argv
        assert call[:2] == ["git", "ls-remote"]
        self._after_end_of_options(call, source.repo_url, "main", "main^{}")

    def test_fetch_ref(
        self, argv: list[list[str]], cache: GitMapCache, tmp_path: Path
    ) -> None:
        # Handed straight to the method, past MapSource's own check: the
        # option-shaped ref still lands where git reads it as a ref.
        cache._fetch_ref(tmp_path / "w", "https://example.invalid/o/n", "-x")
        (remote,) = [call for call in argv if call[1:3] == ["remote", "add"]]
        self._after_end_of_options(remote, "origin", "https://example.invalid/o/n")
        (fetch,) = [call for call in argv if call[1] == "fetch"]
        self._after_end_of_options(fetch, "origin", "-x")

    def test_fetch(
        self, argv: list[list[str]], cache: GitMapCache, tmp_path: Path
    ) -> None:
        from autoware_carla_scenario.maps.cache import CachedRepo

        source = MapSource(repo_url="https://example.invalid/o/n", ref="main")
        (tmp_path / "entry").mkdir()
        cache._fetch(
            CachedRepo(source=source, root=tmp_path / "entry", worktree=tmp_path / "w")
        )
        (fetch,) = [call for call in argv if call[1] == "fetch"]
        self._after_end_of_options(fetch, "origin", "main")

    def test_clone(self, argv: list[list[str]], cache: GitMapCache) -> None:
        source = MapSource(repo_url="https://example.invalid/o/n")
        with pytest.raises(MapCacheError):
            # Nothing is cloned, so there is no entry to find afterwards.
            cache._clone(source)
        (clone,) = [call for call in argv if call[1] == "clone"]
        self._after_end_of_options(clone, source.repo_url)

    def test_a_tip_note_that_is_not_a_ref_is_ignored(self, cache: GitMapCache) -> None:
        source = MapSource(repo_url="https://example.invalid/o/n", ref="main")
        cache.remember_tip(source, "--not-a-commit")
        assert cache.last_tip(source) == ""


# ---------------------------------------------------------------------------
# Where the cache lives
# ---------------------------------------------------------------------------


class TestMapRoot:
    """The default has to match what Autoware's own setup downloads into."""

    def test_defaults_under_the_autoware_data_directory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(CACHE_ROOT_ENV, raising=False)
        monkeypatch.setenv(AUTOWARE_DATA_DIR_ENV, "/somewhere/autoware_data")
        assert map_root() == Path("/somewhere/autoware_data/maps")

    def test_falls_back_to_the_conventional_home_directory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(CACHE_ROOT_ENV, raising=False)
        monkeypatch.delenv(AUTOWARE_DATA_DIR_ENV, raising=False)
        assert map_root() == (Path.home() / "autoware_data" / "maps").resolve()

    def test_an_explicit_override_wins(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv(CACHE_ROOT_ENV, str(tmp_path))
        monkeypatch.setenv(AUTOWARE_DATA_DIR_ENV, "/ignored")
        assert map_root() == tmp_path.resolve()


# ---------------------------------------------------------------------------
# Cloning and caching
# ---------------------------------------------------------------------------


class TestResolveMap:
    """Turning a source into files."""

    def test_clones_the_named_map(self, origin_repo: Path, cache: GitMapCache) -> None:
        resolved = resolve_map(_uri(origin_repo), cache=cache)

        assert resolved.name == "TownA"
        assert resolved.lanelet2_path.read_text() == _OSM
        assert resolved.projector_info_path is not None
        assert resolved.commit == _head(origin_repo)
        assert not resolved.provisioned

    @pytest.mark.parametrize(
        "path",
        ["./autoware_maps/TownA", "autoware_maps/./TownA", "autoware_maps//TownA"],
    )
    def test_a_path_spelled_with_a_dot_or_an_empty_component_is_refused(
        self, origin_repo: Path, cache: GitMapCache, path: str
    ) -> None:
        """Refused on a fresh cache and on one that has the map alike (#2269).

        git's sparse checkout matches such a path literally, so it checked
        nothing out on a fresh cache, yet resolved once ``autoware_maps/TownA``
        was checked out, as a cache entry of its own."""
        with pytest.raises(MapSourceError, match="not a usable map path"):
            resolve_map(_uri(origin_repo, path), cache=cache)
        resolved = resolve_map(_uri(origin_repo), cache=cache)
        assert resolved.lanelet2_path.read_text() == _OSM
        with pytest.raises(MapSourceError, match="not a usable map path"):
            resolve_map(_uri(origin_repo, path), cache=cache)
        with pytest.raises(MapSourceError, match="not a usable map path"):
            cached_map(_uri(origin_repo, path), cache=cache)

    def test_reads_the_cache_without_the_origin(
        self, origin_repo: Path, cache: GitMapCache, tmp_path: Path
    ) -> None:
        # The cache is the point of the feature, so prove it is one: resolve
        # once, take the repository away, and resolve again.
        first = resolve_map(_uri(origin_repo), cache=cache)
        (origin_repo / ".git").rename(tmp_path / "moved-away")

        again = resolve_map(_uri(origin_repo), cache=cache)
        assert again.lanelet2_path == first.lanelet2_path
        assert again.lanelet2_path.read_text() == _OSM

    def test_a_repository_under_a_directory_with_an_at_resolves(
        self, origin_repo: Path, cache: GitMapCache, tmp_path: Path
    ) -> None:
        moved = tmp_path / "maps@2" / "origin"
        moved.parent.mkdir()
        origin_repo.rename(moved)
        resolved = resolve_map(_uri(moved), cache=cache)
        assert resolved.lanelet2_path.read_text() == _OSM
        assert resolved.commit == _head(moved)

    def test_a_map_the_repository_does_not_have_is_reported(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        with pytest.raises(MapResolutionError):
            resolve_map(_uri(origin_repo, "docs"), cache=cache)

    def test_a_source_pointing_at_the_osm_resolves_its_directory(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        resolved = resolve_map(
            _uri(origin_repo, "autoware_maps/TownA/lanelet2_map.osm"), cache=cache
        )
        # The whole directory comes with it, or the projection beside the map
        # would be missing.
        assert resolved.projector_info_path is not None
        assert resolved.name == "TownA"

    def test_a_named_osm_that_is_missing_is_an_error_not_a_fallback(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """Not the directory's one other .osm, as resolve_directory holds a
        file named outright (#2598): an upstream rename would otherwise run
        the scenario against another map."""
        missing = _uri(origin_repo, "autoware_maps/TownA/lanelet2_map_v2.osm")
        with pytest.raises(MapResolutionError, match="lanelet2_map_v2.osm does not"):
            resolve_map(missing, cache=cache)
        # The directory is on disk now: still not a fallback, and cached_map
        # says "not here", which sends the caller to resolve_map's error.
        assert resolve_map(_uri(origin_repo), cache=cache).name == "TownA"
        assert cached_map(_uri(origin_repo), cache=cache) is not None
        assert cached_map(missing, cache=cache) is None
        with pytest.raises(MapResolutionError, match="lanelet2_map_v2.osm does not"):
            resolve_map(missing, cache=cache)

    def test_an_unreachable_repository_is_reported(self, cache: GitMapCache) -> None:
        with pytest.raises(MapCacheError):
            resolve_map("git+file:///nonexistent/repo@main#maps/T", cache=cache)

    def test_a_shipped_opendrive_is_found_and_not_derived(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        resolved = resolve_map(_uri(origin_repo, "autoware_maps/TownB"), cache=cache)
        assert resolved.xodr_path is not None
        assert not resolved.xodr_is_derived


class TestOneEntryManyMaps:
    """One repository at one commit holds several maps (#769).

    They share a cache entry, so the checkout of one must not take another's
    files away: a ``ResolvedMap`` handed out earlier -- to the editor's parsed
    map cache, a running case, a sweep over both -- keeps pointing at files.
    """

    @pytest.fixture
    def rooted_repo(self, origin_repo: Path) -> Path:
        """The origin repository with a map at its root as well."""
        (origin_repo / "lanelet2_map.osm").write_text(_OSM)
        _git(origin_repo, "add", "-A")
        _git(origin_repo, "commit", "--quiet", "-m", "A map at the root")
        return origin_repo

    @staticmethod
    def _root_uri(repo: Path) -> str:
        return f"git+file://{repo}@main"

    def test_a_second_map_leaves_the_first_on_disk(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        town_a = resolve_map(_uri(origin_repo, "autoware_maps/TownA"), cache=cache)
        town_b = resolve_map(_uri(origin_repo, "autoware_maps/TownB"), cache=cache)

        assert town_a.directory.parent == town_b.directory.parent
        assert town_a.lanelet2_path.read_text() == _OSM
        assert town_a.projector_info_path is not None
        assert town_a.projector_info_path.is_file()
        assert town_b.lanelet2_path.read_text() == _OSM
        peeked = cache.peek(MapSource.parse(_uri(origin_repo, ref=town_a.commit)))
        assert peeked is not None
        assert peeked.materialised == ("autoware_maps/TownA", "autoware_maps/TownB")

    def test_the_root_after_a_directory_checks_the_whole_tree_out(
        self, rooted_repo: Path, cache: GitMapCache
    ) -> None:
        town_a = resolve_map(_uri(rooted_repo, "autoware_maps/TownA"), cache=cache)
        root = resolve_map(self._root_uri(rooted_repo), cache=cache)

        assert root.lanelet2_path.read_text() == _OSM
        assert root.directory / "autoware_maps" / "TownA" == town_a.directory
        assert town_a.lanelet2_path.read_text() == _OSM
        assert (root.directory / "docs" / "README.md").is_file()

    def test_a_directory_after_the_root_keeps_the_whole_tree(
        self, rooted_repo: Path, cache: GitMapCache
    ) -> None:
        root = resolve_map(self._root_uri(rooted_repo), cache=cache)
        town_b = resolve_map(_uri(rooted_repo, "autoware_maps/TownB"), cache=cache)

        assert root.lanelet2_path.read_text() == _OSM
        assert town_b.lanelet2_path.read_text() == _OSM
        assert (root.directory / "autoware_maps" / "TownA").is_dir()
        assert (root.directory / "docs" / "README.md").is_file()

    def test_going_back_to_the_first_map_is_a_cache_hit(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first = resolve_map(_uri(origin_repo, "autoware_maps/TownA"), cache=cache)
        resolve_map(_uri(origin_repo, "autoware_maps/TownB"), cache=cache)

        calls = _git_calls(monkeypatch)
        again = resolve_map(_uri(origin_repo, "autoware_maps/TownA"), cache=cache)

        assert again.lanelet2_path == first.lanelet2_path
        assert again.lanelet2_path.read_text() == _OSM
        # The branch is asked where it is, and nothing is checked out again.
        assert calls == ["ls-remote"]

    def test_an_entry_recording_one_directory_gains_a_second(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """An entry an older version left on disk: ``materialised`` a string."""
        town_a = resolve_map(_uri(origin_repo, "autoware_maps/TownA"), cache=cache)
        source = MapSource.parse(_uri(origin_repo, ref=town_a.commit))
        meta = cache.entry_dir(source) / "meta.json"
        document = json.loads(meta.read_text(encoding="utf-8"))
        document["materialised"] = "autoware_maps/TownA"
        meta.write_text(json.dumps(document, indent=2), encoding="utf-8")

        resolve_map(_uri(origin_repo, "autoware_maps/TownB"), cache=cache)

        assert town_a.lanelet2_path.read_text() == _OSM
        peeked = cache.peek(source)
        assert peeked is not None
        assert peeked.materialised == ("autoware_maps/TownA", "autoware_maps/TownB")

    def test_a_lost_record_does_not_trim_the_checkout(
        self, rooted_repo: Path, cache: GitMapCache
    ) -> None:
        """Another process's record lost in a race: git, not meta.json, decides."""
        root = resolve_map(self._root_uri(rooted_repo), cache=cache)
        source = MapSource.parse(self._root_uri(rooted_repo)).at(root.commit)
        meta = cache.entry_dir(source) / "meta.json"
        document = json.loads(meta.read_text(encoding="utf-8"))
        document["materialised"] = None
        meta.write_text(json.dumps(document, indent=2), encoding="utf-8")

        town_a = resolve_map(_uri(rooted_repo, "autoware_maps/TownA"), cache=cache)

        assert town_a.lanelet2_path.read_text() == _OSM
        assert root.lanelet2_path.read_text() == _OSM
        assert (root.directory / "docs" / "README.md").is_file()
        assert (root.directory / "autoware_maps" / "TownB").is_dir()

    def test_concurrent_resolves_of_two_maps_keep_both(
        self, rooted_repo: Path, cache: GitMapCache
    ) -> None:
        uris = [
            _uri(rooted_repo, "autoware_maps/TownA"),
            _uri(rooted_repo, "autoware_maps/TownB"),
        ] * 3
        with ThreadPoolExecutor(max_workers=len(uris)) as pool:
            resolved = list(pool.map(lambda uri: resolve_map(uri, cache=cache), uris))

        for each in resolved:
            assert each.lanelet2_path.read_text() == _OSM
        source = MapSource.parse(_uri(rooted_repo, ref=resolved[0].commit))
        peeked = cache.peek(source)
        assert peeked is not None
        assert peeked.materialised == ("autoware_maps/TownA", "autoware_maps/TownB")

    def test_a_map_whose_path_git_quotes_is_listed(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        """A non-ASCII name, a ``"`` or a blank: listed as resolved (#4049)."""
        names = ["Town 1", "Tö", "西新宿", 'T"q']
        repo = tmp_path / "quoted"
        for name in names:
            (repo / "maps" / name).mkdir(parents=True)
            (repo / "maps" / name / "lanelet2_map.osm").write_text(_OSM)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "Quoted maps")
        uri = f"git+file://{repo}@main"
        assert sorted(e.name for e in list_maps(uri, cache=cache)) == sorted(names)
        assert sorted(cache.list_files(MapSource.parse(uri))) == sorted(
            f"maps/{name}/lanelet2_map.osm" for name in names
        )

    @pytest.mark.parametrize("bad", ["T\tx", "T\nx", b"T\xf6"])
    def test_a_map_no_source_can_name_is_left_out_of_the_listing(
        self, tmp_path: Path, cache: GitMapCache, bad: "str | bytes"
    ) -> None:
        """A control character or a name that is not UTF-8: that map is left
        out, the others are listed (#4049)."""
        repo = tmp_path / "bad"
        for name in (
            os.fsencode("Good"),
            os.fsencode(bad) if isinstance(bad, str) else bad,
        ):
            directory = os.path.join(os.fsencode(repo), b"maps", name)
            os.makedirs(directory)
            with open(os.path.join(directory, b"lanelet2_map.osm"), "w") as osm:
                osm.write(_OSM)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "A bad name")
        entries = list_maps(f"git+file://{repo}@main", cache=cache)
        assert [e.name for e in entries] == ["Good"]

    def test_a_file_no_source_can_name_is_not_the_one_a_map_advertises(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        """A control character sorts first: in a directory of several `.osm`
        it is not the file chosen, nor does it refuse the listing (#4049)."""
        repo = tmp_path / "ambiguous"
        for path in ("maps/A/\tA.osm", "maps/A/B.osm", "maps/Good/lanelet2_map.osm"):
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text(_OSM)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "An ambiguous map")
        entries = list_maps(f"git+file://{repo}@main", cache=cache)
        assert [(e.name, e.lanelet2_name) for e in entries] == [
            ("A", "B.osm"),
            ("Good", "lanelet2_map.osm"),
        ]

    @pytest.mark.parametrize("older_entry", [False, True])
    def test_processes_resolving_different_maps_keep_every_one(
        self, tmp_path: Path, cache: GitMapCache, older_entry: bool
    ) -> None:
        """Twelve processes, twelve maps, one freshly listed entry (#2058).

        ``list_maps`` leaves the entry cloned with nothing checked out, which
        is where every process used to run ``sparse-checkout set`` with its
        own directory and so delete the others'.  An entry an older version
        listed is not a sparse checkout yet, so the first of them makes it one
        (an empty one, never ``set`` with its directory): the entry's lock is
        what keeps the others after it.
        """
        names = [chr(ord("A") + index) for index in range(12)]
        repo = tmp_path / "many"
        for name in names:
            (repo / "maps" / name).mkdir(parents=True)
            (repo / "maps" / name / "lanelet2_map.osm").write_text(_OSM)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "Twelve maps")
        assert len(list_maps(f"git+file://{repo}@main", cache=cache)) == len(names)
        if older_entry:
            listed = cache.peek(MapSource.parse(_uri(repo, ref=_head(repo))))
            assert listed is not None
            _git(listed.worktree, "sparse-checkout", "disable")

        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(len(names))
        results = context.Queue()
        children = [
            context.Process(
                target=_resolve_in_child,
                args=(str(cache.root), _uri(repo, f"maps/{name}"), barrier, results),
            )
            for name in names
        ]
        for child in children:
            child.start()
        try:
            outcomes = [results.get(timeout=120) for _ in children]
        finally:
            for child in children:
                child.join(30)

        assert [error for _, _, error in outcomes if error] == []
        for _, lanelet2_path, _ in outcomes:
            assert Path(lanelet2_path).read_text() == _OSM
        peeked = cache.peek(MapSource.parse(_uri(repo, ref=_head(repo))))
        assert peeked is not None
        assert peeked.materialised == tuple(f"maps/{name}" for name in names)
        for directory in peeked.materialised:
            assert (peeked.worktree / directory / "lanelet2_map.osm").is_file()


class TestCachedMap:
    """What the editor asks on every render: is it here already?"""

    def test_says_nothing_before_anything_is_cached(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        assert cached_map(_uri(origin_repo), cache=cache) is None

    def test_describes_the_map_once_it_is_cached(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        resolve_map(_uri(origin_repo), cache=cache)
        assert cached_map(_uri(origin_repo), cache=cache) is not None

    def test_a_branch_is_found_under_the_commit_it_resolved_to(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The render path never asks the network, so it follows the note.

        A branch is filed under the commit it resolved to. Looking under the
        branch's own name would report a map that is on the machine as missing
        -- and this is what the editor's "downloaded" badge reads.
        """
        resolve_map(_uri(origin_repo), cache=cache)

        seen = _git_calls(monkeypatch)
        found = cached_map(_uri(origin_repo), cache=cache)

        assert found is not None
        assert found.commit == _head(origin_repo)
        assert seen == [], "the render path went to the network"

    def test_an_unpulled_lfs_pointer_does_not_count_as_cached(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        resolved = resolve_map(_uri(origin_repo), cache=cache)
        resolved.lanelet2_path.write_text(
            "version https://git-lfs.github.com/spec/v1\n" "oid sha256:0000\nsize 1\n"
        )
        assert is_lfs_pointer(resolved.lanelet2_path)
        assert cached_map(_uri(origin_repo), cache=cache) is None


class TestAMapThatIsNotAMap:
    """A checkout's contents are the repository's, and git carries symlinks.

    Pointing a scenario at a repository is not the same as trusting it, and the
    editor binds ``0.0.0.0`` with no authentication -- so a ``.osm`` that is a
    link to any readable file on the host has to be refused rather than read.
    """

    @pytest.fixture
    def hostile_repo(self, tmp_path: Path) -> Path:
        """A repository whose map is a symlink to a file outside it."""
        secret = tmp_path / "secret.txt"
        secret.write_text("CANARY")

        repo = tmp_path / "hostile"
        (repo / "autoware_maps" / "EvilTown").mkdir(parents=True)
        (repo / "autoware_maps" / "EvilTown" / "lanelet2_map.osm").symlink_to(secret)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "A map that is a link")
        return repo

    def test_the_resolver_refuses_it(
        self, hostile_repo: Path, cache: GitMapCache
    ) -> None:
        """Refused where every consumer arrives, not at each of them."""
        with pytest.raises(MapResolutionError):
            resolve_map(_uri(hostile_repo, "autoware_maps/EvilTown"), cache=cache)


#: How each file the resolver hands out is read back off a ResolvedMap.
_MAP_FILES = {
    "lanelet2_map.osm": "lanelet2_path",
    "TownL.xodr": "xodr_path",
    "map_projector_info.yaml": "projector_info_path",
}


class TestLinksInAMapDirectory:
    """Every file the resolver hands out is held to the ``.osm``'s rule (#760).

    A link that stays inside the map directory is followed; one that leaves it,
    dangles, or names a directory is not a map file.  The ``.xodr`` matters
    most: ``map.overwrite_xodr`` copies it into the CARLA installation.
    """

    @pytest.fixture
    def outside(self, tmp_path: Path) -> Path:
        """A directory outside every repository, holding a canary and a map."""
        directory = tmp_path / "outside"
        directory.mkdir()
        (directory / "secret.txt").write_text("CANARY")
        (directory / "lanelet2_map.osm").write_text(_OSM)
        return directory

    def _repo(self, tmp_path: Path, build: Any) -> Path:
        """A repository with ``maps/TownL``, laid out by *build*."""
        repo = tmp_path / "linked"
        directory = repo / "maps" / "TownL"
        directory.mkdir(parents=True)
        build(directory)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "A map with links")
        return repo

    def _resolve_with(
        self, tmp_path: Path, cache: GitMapCache, name: str, target: Any
    ) -> Any:
        """Resolve a map whose *name* is a link to ``target(directory)``.

        Every other map file is a real one, so only *name* is in question.
        """

        def build(directory: Path) -> None:
            for other in _MAP_FILES:
                if other != name:
                    (directory / other).write_text(_OSM)
            (directory / name).symlink_to(target(directory))

        repo = self._repo(tmp_path, build)
        return resolve_map(_uri(repo, "maps/TownL"), cache=cache)

    @pytest.mark.parametrize("name", sorted(_MAP_FILES))
    def test_a_link_inside_the_directory_is_followed(
        self, tmp_path: Path, cache: GitMapCache, name: str
    ) -> None:
        def inside(directory: Path) -> Path:
            (directory / "real").mkdir()
            (directory / "real" / "file").write_text(_OSM)
            return Path("real") / "file"

        resolved = self._resolve_with(tmp_path, cache, name, inside)
        found = getattr(resolved, _MAP_FILES[name])
        assert found == resolved.directory / name
        assert found.read_text() == _OSM

    @pytest.mark.parametrize("name", sorted(_MAP_FILES))
    @pytest.mark.parametrize("kind", ["outside", "dangling", "directory"])
    def test_a_link_that_is_not_a_map_file_is_refused(
        self,
        tmp_path: Path,
        cache: GitMapCache,
        outside: Path,
        name: str,
        kind: str,
    ) -> None:
        targets = {
            "outside": lambda directory: outside / "secret.txt",
            "dangling": lambda directory: directory / "missing",
            "directory": lambda directory: outside,
        }
        if name.endswith(".osm"):
            # The only .osm there: refusing it leaves no map at all.
            with pytest.raises(MapResolutionError):
                self._resolve_with(tmp_path, cache, name, targets[kind])
            return
        resolved = self._resolve_with(tmp_path, cache, name, targets[kind])
        assert getattr(resolved, _MAP_FILES[name]) is None

    @pytest.mark.parametrize("name", ["TownL.xodr", "map_projector_info.yaml"])
    def test_a_link_that_loops_is_ignored(
        self, tmp_path: Path, cache: GitMapCache, name: str
    ) -> None:
        """Resolving a loop raises RuntimeError before Python 3.13."""
        resolved = self._resolve_with(
            tmp_path, cache, name, lambda directory: directory / name
        )
        assert getattr(resolved, _MAP_FILES[name]) is None

    def test_a_named_osm_linked_out_is_an_error_not_a_fallback(
        self, tmp_path: Path, cache: GitMapCache, outside: Path
    ) -> None:
        """Not the real lanelet2_map.osm beside it (#2598)."""

        def build(directory: Path) -> None:
            (directory / "lanelet2_map.osm").write_text(_OSM)
            (directory / "edited.osm").symlink_to(outside / "lanelet2_map.osm")

        repo = self._repo(tmp_path, build)
        with pytest.raises(MapResolutionError, match="edited.osm is a link out"):
            resolve_map(_uri(repo, "maps/TownL/edited.osm"), cache=cache)
        assert cached_map(_uri(repo, "maps/TownL/edited.osm"), cache=cache) is None

    def test_a_derived_xodr_linked_out_of_the_cache_is_refused(
        self, origin_repo: Path, cache: GitMapCache, outside: Path
    ) -> None:
        derived = resolve_map(_uri(origin_repo), cache=cache).derived
        derived.mkdir(parents=True, exist_ok=True)
        (derived / "TownA.xodr").symlink_to(outside / "secret.txt")

        resolved = resolve_map(_uri(origin_repo), cache=cache)
        assert resolved.xodr_path is None

    def test_a_derived_xodr_is_still_found(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        derived = resolve_map(_uri(origin_repo), cache=cache).derived
        derived.mkdir(parents=True, exist_ok=True)
        (derived / "TownA.xodr").write_text("<OpenDRIVE/>")

        resolved = resolve_map(_uri(origin_repo), cache=cache)
        assert resolved.xodr_path == derived / "TownA.xodr"
        assert resolved.xodr_is_derived

    def test_a_stray_xodr_in_the_derived_directory_is_ignored(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """Only the file :meth:`ResolvedMap.derived_xodr` names is the map's (#1050)."""
        derived = resolve_map(_uri(origin_repo), cache=cache).derived
        derived.mkdir(parents=True, exist_ok=True)
        (derived / "Town01.xodr").write_text("<OpenDRIVE town='Town01'/>")

        resolved = resolve_map(_uri(origin_repo), cache=cache)
        assert resolved.xodr_path is None
        assert not resolved.xodr_is_derived
        assert resolved.cached_derived_xodr("Town01") == derived / "Town01.xodr"

    def test_a_map_directory_linked_out_of_the_checkout_is_refused(
        self, tmp_path: Path, cache: GitMapCache, outside: Path
    ) -> None:
        """Otherwise every file check passes against the link's target."""
        repo = self._repo(tmp_path, lambda d: (d / "lanelet2_map.osm").write_text(_OSM))
        (repo / "maps" / "Evil").symlink_to(outside, target_is_directory=True)
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "A map directory that is a link")

        with pytest.raises(MapResolutionError, match="outside the repository"):
            resolve_map(_uri(repo, "maps/Evil"), cache=cache)
        assert cached_map(_uri(repo, "maps/Evil"), cache=cache) is None

    @pytest.mark.parametrize(
        "path", ["../outside", "../../../../outside", "maps/../../outside"]
    )
    def test_a_path_that_climbs_out_is_refused(
        self, origin_repo: Path, cache: GitMapCache, outside: Path, path: str
    ) -> None:
        """Joined onto the checkout, the map root and the derived directory."""
        # ``../outside`` from the map root is where ``outside`` really is, and
        # it holds an .osm: without the check it is taken as a provisioned map.
        # The source itself refuses it, before anything is read (#2269).
        with pytest.raises(MapSourceError, match=r"a '\.\.' component"):
            resolve_map(_uri(origin_repo, path), cache=cache)
        with pytest.raises(MapSourceError, match=r"a '\.\.' component"):
            cached_map(_uri(origin_repo, path), cache=cache)
        assert not list(cache.root.glob("**/*.osm"))

    def test_a_local_directory_is_held_to_the_same_rule(
        self, tmp_path: Path, outside: Path
    ) -> None:
        """As its ``.osm`` already was: discovery is shared with a checkout."""
        directory = tmp_path / "local"
        directory.mkdir()
        (directory / "lanelet2_map.osm").write_text(_OSM)
        (directory / "TownL.xodr").symlink_to(outside / "secret.txt")
        (directory / "map_projector_info.yaml").symlink_to(outside / "secret.txt")

        resolved = resolve_directory(directory, cache=GitMapCache(tmp_path / "root"))
        assert resolved.xodr_path is None
        assert resolved.projector_info_path is None


class TestProvisionedMaps:
    """A map Autoware's own setup already downloaded is a map we have."""

    def _provision(
        self, cache: GitMapCache, path: str, origin: Path | None = None
    ) -> Path:
        directory = cache.root / path
        directory.mkdir(parents=True)
        (directory / "lanelet2_map.osm").write_text(_OSM)
        if origin is not None:
            (cache.root / ".provisioned_from").write_text(
                f"# what the setup unpacked here\n\nfile://{origin}.git/\n"
            )
        return directory

    def test_is_used_without_cloning_anything(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        directory = self._provision(cache, "autoware_maps/TownA", origin_repo)
        (origin_repo / ".git").rename(origin_repo.parent / "gone")

        resolved = resolve_map(_uri(origin_repo), cache=cache)
        assert resolved.provisioned
        assert resolved.lanelet2_path == directory / "lanelet2_map.osm"
        cached = cached_map(_uri(origin_repo), cache=cache)
        assert cached is not None and cached.provisioned

    def test_a_named_osm_it_lacks_is_an_error_not_a_fallback(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """Not the provisioned lanelet2_map.osm beside it (#2598)."""
        self._provision(cache, "autoware_maps/TownA", origin_repo)
        (origin_repo / ".git").rename(origin_repo.parent / "gone")
        missing = _uri(origin_repo, "autoware_maps/TownA/lanelet2_map_v2.osm")
        with pytest.raises(MapResolutionError, match="lanelet2_map_v2.osm does not"):
            resolve_map(missing, cache=cache)
        assert cached_map(missing, cache=cache) is None

    def test_an_unpulled_lfs_pointer_is_reported(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """Unpacked without ``git lfs pull``: refused as resolve_directory
        refuses it, not handed to Lanelet2 as a broken map (#2165)."""
        directory = self._provision(cache, "autoware_maps/TownA", origin_repo)
        (directory / "lanelet2_map.osm").write_text(
            "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 1\n"
        )
        with pytest.raises(MapResolutionError) as refused:
            resolve_map(_uri(origin_repo), cache=cache)
        assert str(refused.value) == (
            f"{directory / 'lanelet2_map.osm'} is a git-lfs pointer, not a map. "
            "Run `git lfs pull` in the repository it was copied from."
        )
        assert cached_map(_uri(origin_repo), cache=cache) is None

    def test_another_repository_never_resolves_to_it(
        self, origin_repo: Path, tmp_path: Path, cache: GitMapCache
    ) -> None:
        """Only the repository unpacked there owns the path (#2058)."""
        other = tmp_path / "other"
        (other / "autoware_maps" / "TownA").mkdir(parents=True)
        (other / "autoware_maps" / "TownA" / "lanelet2_map.osm").write_text(
            _OSM.replace('lat="0.0"', 'lat="2.0"')
        )
        _git(other, "init", "--quiet", "--initial-branch", "main", ".")
        _git(other, "add", "-A")
        _git(other, "commit", "--quiet", "-m", "Another dataset")
        directory = self._provision(cache, "autoware_maps/TownA", origin_repo)

        assert cached_map(_uri(other), cache=cache) is None
        resolved = resolve_map(_uri(other), cache=cache)
        assert not resolved.provisioned
        assert resolved.directory != directory
        assert 'lat="2.0"' in resolved.lanelet2_path.read_text()
        # Offline, a remote that is not the one unpacked there is no map.
        unknown = "https://example.invalid/other@main#autoware_maps/TownA"
        assert cached_map(unknown, cache=cache) is None
        with pytest.raises(MapCacheError):
            resolve_map(unknown, cache=cache)

    def test_without_a_record_only_autowares_dataset_is_provisioned(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        directory = self._provision(cache, "autoware_maps/TownA")
        dataset = "https://huggingface.co/datasets/AutowareFoundation/carla-ue5-maps"
        for spelling in (
            f"{dataset}@main#autoware_maps/TownA",
            f"git+{dataset}.git#autoware_maps/TownA",
            "https://user@huggingface.co/datasets/AutowareFoundation/"
            "carla-ue5-maps/tree/main/autoware_maps/TownA",
            "git+HTTPS://HuggingFace.co/datasets/AutowareFoundation/"
            "carla-ue5-maps/#autoware_maps/TownA",
        ):
            assert cache.provisioned(MapSource.parse(spelling)) == directory
        assert cache.provisioned(MapSource.parse(_uri(origin_repo))) is None
        assert (
            cache.provisioned(
                MapSource.parse(
                    "https://huggingface.co/datasets/someone/carla-ue5-maps"
                    "#autoware_maps/TownA"
                )
            )
            is None
        )

    def test_a_pinned_source_ignores_it(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        # An unpacked directory records no revision, so honouring it for a
        # pinned source would answer a question about one commit with the bytes
        # of an unknown other.
        self._provision(cache, "autoware_maps/TownA", origin_repo)

        resolved = resolve_map(_uri(origin_repo, ref=_head(origin_repo)), cache=cache)
        assert not resolved.provisioned
        assert resolved.commit == _head(origin_repo)

    def test_a_path_too_long_to_look_up_is_a_map_error(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        # Before Python 3.14 is_file() raises ENAMETOOLONG for a component
        # this long rather than answering False.  The editor asks cached_map on
        # every render and catches only the map errors, so an OSError here was
        # a 500 on every page of the draft (#1974).
        (origin_repo / ".git").rename(origin_repo.parent / "gone")
        # The root has to exist: a lookup under a missing one stops at ENOENT.
        cache.root.mkdir(parents=True, exist_ok=True)
        # And the repository has to be the one unpacked there, or the map
        # root is never looked in.
        (cache.root / ".provisioned_from").write_text(f"file://{origin_repo}\n")
        try:
            (cache.root / ("a" * 300)).is_file()
        except OSError:
            pass
        else:
            pytest.skip("this Python answers False for a name too long")
        uri = _uri(origin_repo, "a" * 300)
        assert cached_map(uri, cache=cache) is None
        with pytest.raises(MapResolutionError, match="cannot be read") as caught:
            resolve_map(uri, cache=cache)
        assert isinstance(caught.value.__cause__, OSError)
        assert caught.value.__cause__.errno == errno.ENAMETOOLONG

    def test_a_map_root_that_cannot_be_read_is_a_map_error(
        self,
        origin_repo: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        directory = self._provision(cache, "autoware_maps/TownA", origin_repo)
        error = PermissionError(errno.EACCES, "Permission denied")
        is_file = Path.is_file

        def _refuse(self: Path) -> bool:
            if self == directory:
                raise error
            return is_file(self)

        monkeypatch.setattr(Path, "is_file", _refuse)
        # "Is it already here?" -- not that the caller can tell: no.
        assert cached_map(_uri(origin_repo), cache=cache) is None
        # Asked for the map, it is this map's error, saying why.
        with pytest.raises(MapResolutionError, match="cannot be read") as caught:
            resolve_map(_uri(origin_repo), cache=cache)
        assert "Permission denied" in str(caught.value)
        assert caught.value.__cause__ is error


class TestPinning:
    """Fixing a scenario's map so two runs are two runs on the same map."""

    def test_replaces_a_branch_with_the_commit_behind_it(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        pinned = pin_source(_uri(origin_repo), cache=cache)
        assert MapSource.parse(pinned).ref == _head(origin_repo)
        assert MapSource.parse(pinned).path == "autoware_maps/TownA"

    def test_is_idempotent(self, origin_repo: Path, cache: GitMapCache) -> None:
        pinned = pin_source(_uri(origin_repo), cache=cache)
        assert pin_source(pinned, cache=cache) == pinned

    def test_a_pin_keeps_resolving_after_the_branch_moves(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        pinned = pin_source(_uri(origin_repo), cache=cache)
        first = _head(origin_repo)

        (origin_repo / "autoware_maps" / "TownA" / "lanelet2_map.osm").write_text(
            _OSM.replace('lat="0.0"', 'lat="1.0"')
        )
        _git(origin_repo, "commit", "--quiet", "-am", "Move the map")

        assert resolve_map(pinned, cache=cache, refresh=True).commit == first
        assert resolve_map(_uri(origin_repo), cache=cache, refresh=True).commit != first


class TestAtTip:
    """Asking the remote which commit a ref names, exactly (#1044)."""

    @pytest.fixture
    def remote(self, origin_repo: Path, tmp_path: Path) -> Path:
        """A bare remote whose refs share names and tails.

        ``archive/main`` and the annotated ``v1.0`` are at the first commit,
        ``main`` has moved on; ``dup`` is both a tag (first commit) and a
        branch (second commit), and ``light`` a lightweight tag.
        """
        _git(origin_repo, "branch", "archive/main")
        _git(origin_repo, "tag", "-a", "v1.0", "-m", "Release")
        _git(origin_repo, "tag", "light")
        _git(origin_repo, "tag", "-a", "dup", "-m", "Tag named like a branch")
        _git(origin_repo, "commit", "--quiet", "--allow-empty", "-m", "Second")
        _git(origin_repo, "branch", "dup")
        bare = tmp_path / "remote.git"
        _git(tmp_path, "clone", "--quiet", "--bare", str(origin_repo), str(bare))
        return bare

    @staticmethod
    def _rev(repo: Path, rev: str) -> str:
        return subprocess.run(
            ["git", "rev-parse", rev],
            cwd=str(repo),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def _tip(self, cache: GitMapCache, remote: Path, ref: str) -> str:
        return cache.at_tip(MapSource(repo_url=f"file://{remote}", ref=ref)).ref

    def test_a_branch_is_not_another_ending_in_its_name(
        self, remote: Path, cache: GitMapCache
    ) -> None:
        assert self._rev(remote, "archive/main") != self._rev(remote, "main")
        assert self._tip(cache, remote, "main") == self._rev(remote, "refs/heads/main")

    def test_an_annotated_tag_is_peeled_to_its_commit(
        self, remote: Path, cache: GitMapCache
    ) -> None:
        tip = self._tip(cache, remote, "v1.0")
        assert tip == self._rev(remote, "v1.0^{commit}")
        assert tip != self._rev(remote, "refs/tags/v1.0")

    def test_a_lightweight_tag(self, remote: Path, cache: GitMapCache) -> None:
        assert self._tip(cache, remote, "light") == self._rev(remote, "light")

    def test_a_tag_wins_over_a_branch_of_the_same_name_as_in_git(
        self, remote: Path, cache: GitMapCache, tmp_path: Path
    ) -> None:
        tip = self._tip(cache, remote, "dup")
        assert tip == self._rev(remote, "refs/tags/dup^{commit}")
        assert tip != self._rev(remote, "refs/heads/dup")
        # The same commit the checkout's `git fetch origin <ref>` gets.
        scratch = tmp_path / "scratch"
        _git(tmp_path, "init", "--quiet", str(scratch))
        _git(scratch, "fetch", "--quiet", str(remote), "dup")
        assert tip == self._rev(scratch, "FETCH_HEAD^{commit}")

    def test_a_full_ref_names_itself(self, remote: Path, cache: GitMapCache) -> None:
        assert self._tip(cache, remote, "refs/heads/dup") == self._rev(
            remote, "refs/heads/dup"
        )

    def test_head(self, remote: Path, cache: GitMapCache) -> None:
        assert self._tip(cache, remote, "HEAD") == self._rev(remote, "HEAD")

    def test_a_ref_only_matching_a_tail_is_not_found(
        self, remote: Path, cache: GitMapCache
    ) -> None:
        source = MapSource(repo_url=f"file://{remote}", ref="archive")
        assert cache.at_tip(source) == source
        tail = MapSource(repo_url=f"file://{remote}", ref="ain")
        assert cache.at_tip(tail) == tail
        # `only` is the tail of `refs/heads/nested/only`, which ls-remote's
        # pattern matches but git's own resolution (and the fetch) does not.
        _git(remote, "branch", "nested/only", "main")
        nested = MapSource(repo_url=f"file://{remote}", ref="only")
        assert cache.at_tip(nested) == nested


# ---------------------------------------------------------------------------
# Browsing
# ---------------------------------------------------------------------------


class TestListMaps:
    """A map is a directory with a Lanelet2 file in it."""

    def test_lists_every_map_and_nothing_else(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        entries = list_maps(f"git+file://{origin_repo}@main", cache=cache)
        assert [entry.name for entry in entries] == ["TownA", "TownB"]
        assert [entry.has_xodr for entry in entries] == [False, True]
        assert entries[0].has_projector_info

    def test_an_entry_names_the_map_it_found(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        entry = list_maps(f"git+file://{origin_repo}@main", cache=cache)[0]
        assert resolve_map(entry.uri, cache=cache).name == "TownA"

    def test_a_path_narrows_the_search(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        entries = list_maps(
            f"git+file://{origin_repo}@main#autoware_maps/TownB", cache=cache
        )
        assert [entry.name for entry in entries] == ["TownB"]


class TestListMapsAtTip:
    """Listing a branch lists what it names now, from resolving's entry (#1051)."""

    @pytest.fixture
    def remote(self, origin_repo: Path, tmp_path: Path) -> Path:
        """A bare clone of the map repository, pushed to like a real remote."""
        bare = tmp_path / "remote.git"
        _git(tmp_path, "clone", "--quiet", "--bare", str(origin_repo), str(bare))
        return bare

    @staticmethod
    def _push_town_c(remote: Path, tmp_path: Path) -> None:
        work = tmp_path / "work"
        _git(tmp_path, "clone", "--quiet", str(remote), str(work))
        (work / "autoware_maps" / "TownC").mkdir()
        (work / "autoware_maps" / "TownC" / "lanelet2_map.osm").write_text(_OSM)
        _git(work, "add", "-A")
        _git(work, "commit", "--quiet", "-m", "Publish TownC")
        _git(work, "push", "--quiet", "origin", "main")

    @staticmethod
    def _entries(cache: GitMapCache) -> list[str]:
        return sorted(
            path.name
            for path in (cache.root / ".repos").iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )

    def test_a_new_commit_on_the_branch_is_listed(
        self, remote: Path, cache: GitMapCache, tmp_path: Path
    ) -> None:
        uri = f"git+file://{remote}@main"
        assert [e.name for e in list_maps(uri, cache=cache)] == ["TownA", "TownB"]

        self._push_town_c(remote, tmp_path)

        names = [e.name for e in list_maps(uri, cache=cache)]
        assert names == ["TownA", "TownB", "TownC"]

    def test_listing_and_resolving_share_one_entry(
        self, remote: Path, cache: GitMapCache
    ) -> None:
        uri = f"git+file://{remote}@main"
        entry = list_maps(uri, cache=cache)[0]
        listed = self._entries(cache)
        resolved = resolve_map(entry.uri, cache=cache)

        assert len(listed) == 1
        assert self._entries(cache) == listed
        assert resolved.lanelet2_path.is_relative_to(cache.root / ".repos" / listed[0])

    def test_an_unreachable_remote_still_lists_what_was_cached(
        self, remote: Path, cache: GitMapCache, tmp_path: Path
    ) -> None:
        uri = f"git+file://{remote}@main"
        first = [e.name for e in list_maps(uri, cache=cache)]
        remote.rename(tmp_path / "moved-away")

        assert [e.name for e in list_maps(uri, cache=cache)] == first

    def test_an_unreachable_remote_lists_an_entry_filed_under_the_branch(
        self, remote: Path, cache: GitMapCache, tmp_path: Path
    ) -> None:
        # A cache filled before listing asked for the tip: the entry is named
        # after the branch and no tip was ever recorded.
        uri = f"git+file://{remote}@main"
        cache.list_files(MapSource.parse(uri))
        remote.rename(tmp_path / "moved-away")

        assert [e.name for e in list_maps(uri, cache=cache)] == ["TownA", "TownB"]


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


class TestResolveMapPaths:
    """What the sweeper, the runner and the editor all ask of a ``map`` group."""

    def test_a_config_naming_nothing_resolves_to_nothing(self) -> None:
        paths = resolve_map_paths({"name": "TownA"})
        assert paths.lanelet2_path is None and paths.xodr_path is None

    def test_explicit_paths_are_used_as_given(self) -> None:
        paths = resolve_map_paths(
            {"lanelet2_path": "a.osm", "xodr_path": "a.xodr", "name": "TownA"}
        )
        assert paths.lanelet2_path == Path("a.osm")
        assert paths.install_xodr == Path("a.xodr")

    def test_a_source_supplies_the_paths_and_the_name(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        paths = resolve_map_paths({"source": _uri(origin_repo)})
        assert paths.name == "TownA"
        assert paths.lanelet2_path is not None

    @pytest.mark.parametrize("name", ["", " ", None])
    def test_a_blank_name_is_the_sources_and_otherwise_stays_blank(
        self,
        name: str | None,
        origin_repo: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """What the run's pre-run check (_check_map_name, #4163) relies on: a
        blank map.name is filled by the map map.source names, and by nothing
        else -- the files alone leave it blank, which the run refuses."""
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        assert resolve_map_paths({"source": _uri(origin_repo), "name": name}).name == (
            "TownA"
        )
        files = {"lanelet2_path": "a.osm", "xodr_path": "a.xodr", "name": name}
        assert resolve_map_paths(files).name == ""

    def test_an_explicit_path_overrides_the_source(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        paths = resolve_map_paths(
            {"source": _uri(origin_repo), "lanelet2_path": "/tmp/other.osm"}
        )
        assert paths.lanelet2_path == Path("/tmp/other.osm")

    def test_an_uncached_source_stays_unfetched_when_asked_to(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        paths = resolve_map_paths({"source": _uri(origin_repo)}, allow_fetch=False)
        assert paths.lanelet2_path is None

    def test_a_shipped_opendrive_is_installed_a_derived_one_is_not(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))

        shipped = resolve_map_paths(
            {"source": _uri(origin_repo, "autoware_maps/TownB")}
        )
        assert shipped.install_xodr is not None

        # TownA has none, so a run has to write one from the loaded world.
        town_a = resolve_map_paths({"source": _uri(origin_repo)})
        assert town_a.install_xodr is None
        assert town_a.opendrive_path is not None
        assert town_a.opendrive_path.name == "TownA.xodr"

    def test_an_opendrive_captured_under_the_carla_map_name_is_found(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run on ``map.name`` writes ``<map.name>.xodr``; the next read finds it."""
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        config = {"source": _uri(origin_repo), "name": "Town01"}
        destination = resolve_map_paths(config).opendrive_path
        assert destination is not None and destination.name == "Town01.xodr"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("<OpenDRIVE/>")

        again = resolve_map_paths(config)
        assert again.xodr_path == destination
        assert again.xodr_is_derived and again.install_xodr is None

    def test_an_opendrive_captured_under_another_name_is_not_used(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The directory's ``TownA.xodr`` is not the town ``map.name`` loads (#1050)."""
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        default = resolve_map_paths({"source": _uri(origin_repo)}).opendrive_path
        assert default is not None and default.name == "TownA.xodr"
        default.parent.mkdir(parents=True, exist_ok=True)
        default.write_text("<OpenDRIVE town='TownA'/>")

        renamed = resolve_map_paths({"source": _uri(origin_repo), "name": "Town01"})
        assert renamed.xodr_path is None and not renamed.xodr_is_derived
        assert renamed.opendrive_path == default.parent / "Town01.xodr"

    def test_the_opendrive_is_not_installed_into_carla_unless_asked(self) -> None:
        config = {"lanelet2_path": "a.osm", "xodr_path": "a.xodr", "name": "TownA"}

        assert resolve_map_paths(config).overwrite_xodr is False
        assert resolve_map_paths({**config, "overwrite_xodr": True}).overwrite_xodr
        off = resolve_map_paths({**config, "overwrite_xodr": False})
        assert off.overwrite_xodr is False

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, False),
            (True, True),
            (False, False),
            ("true", True),
            (" Yes ", True),
            ("on", True),
            ("1", True),
            ("false", False),
            ("off", False),
            ("0", False),
            (1, True),
            (0, False),
        ],
    )
    def test_overwrite_xodr_reads_a_switch_as_before(
        self, value: Any, expected: bool
    ) -> None:
        config = {"lanelet2_path": "a.osm", "xodr_path": "a.xodr", "name": "TownA"}
        paths = resolve_map_paths({**config, "overwrite_xodr": value})
        assert paths.overwrite_xodr is expected

    @pytest.mark.parametrize(
        ("value", "shown"),
        [
            # Each read as off before #2143.
            ("ture", "'ture'"),
            ("enabled", "'enabled'"),
            ("", "''"),
            (2, "2"),
            (0.0, "0.0"),
            ([], "[]"),
        ],
    )
    def test_overwrite_xodr_refuses_what_is_no_switch(
        self, value: Any, shown: str
    ) -> None:
        config = {"lanelet2_path": "a.osm", "xodr_path": "a.xodr", "name": "TownA"}
        with pytest.raises(ValueError) as refused:
            resolve_map_paths({**config, "overwrite_xodr": value})
        assert str(refused.value) == (
            f"map.overwrite_xodr must be true or false, got {shown}"
        )

    def test_the_batch_check_reads_overwrite_xodr_alike(self) -> None:
        """``check_batch_map`` compares the switch as resolve_map_paths reads
        it: ``"yes"`` and ``true`` are one setting, and a typo is refused."""
        from omegaconf import OmegaConf

        from autoware_carla_scenario.examples import run

        def case(value: Any) -> Any:
            return OmegaConf.create({"map": {"name": "A", "overwrite_xodr": value}})

        run.check_batch_map([case("yes"), case(True)])
        run.check_batch_map([case(None), case(False)])
        with pytest.raises(ValueError, match=r"^map\.overwrite_xodr must be true or"):
            run.check_batch_map([case("ture"), case(False)])

    @pytest.mark.parametrize(
        "key",
        ["directory", "source", "lanelet2_path", "xodr_path", "name", "projector_type"],
    )
    @pytest.mark.parametrize(
        ("value", "shown"),
        [(False, "False"), (True, "True"), ([], "[]"), ({"a": 1}, "{'a': 1}")],
    )
    def test_a_path_setting_refuses_a_bool_or_what_is_not_text(
        self, key: str, value: Any, shown: str
    ) -> None:
        """``map.xodr_path=false`` is not a file named ``False``, nor
        ``map.source=false`` a repository: refused naming the key (#2165)."""
        with pytest.raises(ValueError) as refused:
            resolve_map_paths({key: value})
        assert str(refused.value) == f"map.{key} must be text, got {shown}"

    def test_a_path_setting_reads_a_number_as_text_and_a_blank_as_unset(
        self,
    ) -> None:
        paths = resolve_map_paths(
            {"name": 2024, "lanelet2_path": " ", "xodr_path": "", "source": None}
        )
        assert paths.name == "2024"
        assert paths.lanelet2_path is None
        assert paths.xodr_path is None
        assert paths.resolved is None

    def test_the_editors_map_ref_still_resolves(self) -> None:
        """The editor's MapRef holds the settings as Optional[str] fields,
        cleared to ``""`` (#2165)."""
        from autoware_carla_scenario.authoring.models import MapRef

        paths = resolve_map_paths(
            MapRef(name="TownA", lanelet2_path="a.osm", xodr_path="", source="")
        )
        assert paths.name == "TownA"
        assert paths.lanelet2_path == Path("a.osm")
        assert paths.xodr_path is None

    def test_the_batch_check_refuses_a_bool_path_alike(self) -> None:
        from omegaconf import OmegaConf

        from autoware_carla_scenario.examples import run

        def case(value: Any) -> Any:
            return OmegaConf.create({"map": {"name": "A", "xodr_path": value}})

        run.check_batch_map([case(None), case("")])
        with pytest.raises(
            ValueError, match=r"^map\.xodr_path must be text, got False"
        ):
            run.check_batch_map([case(False), case(None)])

    def test_a_sweep_says_who_refuses_a_bool_path(self) -> None:
        """load_sweep_map puts its prefix before a refused setting, as before
        a map it cannot resolve (#2165)."""
        from autoware_carla_scenario.sweeper.expand import load_sweep_map

        with pytest.raises(ValueError) as refused:
            load_sweep_map({"name": "A", "xodr_path": False}, prefix="sweep: ")
        assert str(refused.value) == "sweep: map.xodr_path must be text, got False"

    def test_a_sweep_says_who_refuses_a_bad_map_origin(self, tmp_path: Path) -> None:
        """A map_origin that is no coordinate is refused with the prefix and
        the descriptor's name, as a map that cannot be read is (#3311)."""
        from autoware_carla_scenario.sweeper.expand import load_sweep_map

        (tmp_path / "lanelet2_map.osm").write_text(_OSM)
        (tmp_path / "map_projector_info.yaml").write_text(
            "projector_type: LocalCartesianUTM\n"
            "map_origin: {latitude: .nan, longitude: 139.7}\n"
        )
        with pytest.raises(ValueError) as refused:
            load_sweep_map(
                {"lanelet2_path": str(tmp_path / "lanelet2_map.osm")},
                prefix="sweep: ",
            )
        message = str(refused.value)
        assert message.startswith("sweep: ")
        assert "map_projector_info.yaml" in message
        assert "map_origin.latitude" in message


def _map_repo(path: Path) -> Path:
    """A repository holding one map at ``map/``, as many single-map repos do."""
    (path / "map").mkdir(parents=True)
    (path / "map" / "lanelet2_map.osm").write_text(_OSM)
    _git(path, "init", "--quiet", "--initial-branch", "main", ".")
    _git(path, "add", "-A")
    _git(path, "commit", "--quiet", "-m", "Publish the map")
    return path


class TestDerivedDirectory:
    """Where an OpenDRIVE taken from CARLA is kept, per repository (#1050)."""

    def test_two_repositories_at_the_same_path_do_not_share_one(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        first = _map_repo(tmp_path / "town01_map")
        second = _map_repo(tmp_path / "town10_map")

        a = resolve_map(_uri(first, "map"), cache=cache)
        captured = a.derived_xodr()
        captured.parent.mkdir(parents=True, exist_ok=True)
        captured.write_text("<OpenDRIVE town='Town01'/>")

        b = resolve_map(_uri(second, "map"), cache=cache)
        assert a.derived != b.derived
        assert b.xodr_path is None and not b.xodr_is_derived
        # The first repository still finds its own.
        assert resolve_map(_uri(first, "map"), cache=cache).xodr_path == captured

    def test_the_ref_is_not_part_of_the_key(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """The OpenDRIVE comes out of CARLA, so a new commit need not refetch it."""
        on_branch = resolve_map(_uri(origin_repo), cache=cache)
        pinned = resolve_map(_uri(origin_repo, ref=on_branch.commit), cache=cache)
        assert on_branch.derived == pinned.derived

    def test_two_maps_of_one_repository_do_not_share_one(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        town_a = cache.derived_dir(MapSource.parse(_uri(origin_repo)))
        town_b = cache.derived_dir(
            MapSource.parse(_uri(origin_repo, "autoware_maps/TownB"))
        )
        assert town_a != town_b
        # Both under the one repository's directory.
        assert town_a.parent == town_b.parent


# ---------------------------------------------------------------------------
# A local map directory
# ---------------------------------------------------------------------------


@pytest.fixture
def local_map(tmp_path: Path) -> Path:
    """A map directory on this machine, in no git repository."""
    directory = tmp_path / "somewhere" / "TownL"
    directory.mkdir(parents=True)
    (directory / "lanelet2_map.osm").write_text(_OSM)
    (directory / "map_projector_info.yaml").write_text("projector_type: Local\n")
    (directory / "pointcloud_map.pcd").write_text("not read\n")
    return directory


class TestResolveDirectory:
    """``map.directory``: a map read in place, with no repository behind it."""

    def test_finds_the_map_files_the_way_a_checkout_is_searched(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        resolved = resolve_directory(local_map, cache=cache)

        assert resolved.local and resolved.source is None
        assert resolved.name == "TownL"
        assert resolved.lanelet2_path == local_map / "lanelet2_map.osm"
        assert resolved.projector_info_path == local_map / "map_projector_info.yaml"
        assert resolved.xodr_path is None
        assert resolved.commit == "" and not resolved.provisioned

    @pytest.mark.parametrize("spelling", ["..", "../", "../../TownL", "../sub/.."])
    def test_a_directory_named_through_dot_dot_is_named_as_itself(
        self,
        local_map: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
        spelling: str,
    ) -> None:
        """#3273: ``map.directory=..`` named the map ``..``, its derived
        OpenDRIVE ``...xodr``."""
        inside = local_map / "sub"
        inside.mkdir()
        monkeypatch.chdir(inside)
        resolved = resolve_directory(spelling, cache=cache)
        assert resolved.name == "TownL"
        assert resolved.lanelet2_path == local_map.resolve() / "lanelet2_map.osm"
        assert resolved.derived.name.startswith("townl-")
        assert resolved.derived == resolve_directory(local_map, cache=cache).derived

    def test_a_named_osm_through_dot_dot_keeps_its_own_link(
        self, local_map: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only what ``..`` climbs to is resolved: the named map's link to a
        version beside it does not move the map to that version's directory
        (#3273)."""
        versions = local_map / "versions"
        versions.mkdir()
        (local_map / "lanelet2_map.osm").rename(versions / "v3.osm")
        (local_map / "lanelet2_map.osm").symlink_to(Path("versions") / "v3.osm")
        inside = local_map / "sub"
        inside.mkdir()
        monkeypatch.chdir(inside)
        resolved = resolve_directory("../lanelet2_map.osm", cache=cache)
        assert resolved.name == "TownL"
        assert resolved.projector_info_path == (
            local_map.resolve() / "map_projector_info.yaml"
        )

    def test_a_named_osm_linked_out_through_dot_dot_is_still_refused(
        self,
        local_map: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Guards the whole-path resolve() first tried for #3273, which
        followed the link out and took its directory."""
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        (outside / "outside.osm").write_text("<osm/>")
        (local_map / "linked.osm").symlink_to(outside / "outside.osm")
        inside = local_map / "sub"
        inside.mkdir()
        monkeypatch.chdir(inside)
        with pytest.raises(MapResolutionError, match="is a link out of"):
            resolve_directory("../linked.osm", cache=cache)

    @pytest.mark.parametrize("spelling", ["loop/x/..", "loop/x/../a.osm"])
    def test_a_symlink_loop_through_dot_dot_is_a_map_error(
        self,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        spelling: str,
    ) -> None:
        """resolve() raises RuntimeError on a loop before Python 3.13."""
        (tmp_path / "loop").symlink_to("loop")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(MapResolutionError, match="does not exist"):
            resolve_directory(spelling, cache=cache)

    def test_a_typo_before_dot_dot_is_not_climbed_past(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        """``TownL/nonexist/..`` is what the kernel refuses, not ``TownL``."""
        with pytest.raises(MapResolutionError, match="does not exist"):
            resolve_directory(local_map / "nonexist" / "..", cache=cache)

    def test_runs_no_git_command(
        self, local_map: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _git_calls(monkeypatch)
        resolve_directory(local_map, cache=cache)
        assert calls == []

    def test_a_shipped_opendrive_is_found_and_is_not_derived(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        (local_map / "TownL.xodr").write_text("<OpenDRIVE/>")
        resolved = resolve_directory(local_map, cache=cache)
        assert resolved.xodr_path == local_map / "TownL.xodr"
        assert not resolved.xodr_is_derived

    def test_of_several_opendrives_the_one_named_after_the_directory_is_taken(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        """Not the alphabetically first: it is what CARLA is given (#2269)."""
        (local_map / "Old.xodr").write_text("<OpenDRIVE/>")
        (local_map / "TownL.xodr").write_text("<OpenDRIVE/>")
        resolved = resolve_directory(local_map, cache=cache)
        assert resolved.xodr_path == local_map / "TownL.xodr"
        assert not resolved.xodr_is_derived

    def test_several_opendrives_none_named_after_the_directory_are_refused(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        """As several ``.osm`` are, naming the files (#2269)."""
        (local_map / "A.xodr").write_text("<OpenDRIVE/>")
        (local_map / "B.xodr").write_text("<OpenDRIVE/>")
        with pytest.raises(
            MapResolutionError,
            match=(
                rf"^{re.escape(str(local_map))} holds several OpenDRIVE files "
                r"\(A\.xodr, B\.xodr\) and none is named TownL\.xodr\."
            ),
        ):
            resolve_directory(local_map, cache=cache)

    def test_one_opendrive_is_taken_whatever_its_name(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        (local_map / "Other.xodr").write_text("<OpenDRIVE/>")
        resolved = resolve_directory(local_map, cache=cache)
        assert resolved.xodr_path == local_map / "Other.xodr"

    def test_several_opendrives_in_a_repository_are_refused_naming_the_source(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        town_b = origin_repo / "autoware_maps" / "TownB"
        (town_b / "Draft.xodr").write_text("<OpenDRIVE/>")
        _git(origin_repo, "add", "-A")
        _git(origin_repo, "commit", "--quiet", "-m", "A second OpenDRIVE")
        # The one named after the directory is taken.
        resolved = resolve_map(_uri(origin_repo, "autoware_maps/TownB"), cache=cache)
        assert resolved.xodr_path is not None
        assert resolved.xodr_path.name == "TownB.xodr"

        (town_b / "TownB.xodr").rename(town_b / "Final.xodr")
        _git(origin_repo, "add", "-A")
        _git(origin_repo, "commit", "--quiet", "-m", "Neither named after it")
        uri = _uri(origin_repo, "autoware_maps/TownB")
        with pytest.raises(
            MapResolutionError,
            match=r"TownB holds several OpenDRIVE files \(Draft\.xodr, Final\.xodr\)",
        ):
            resolve_map(uri, cache=cache)
        # The editor's cached look at that commit is as undecided as a
        # resolve is; the branch's note still names the commit whose map
        # last resolved, as an offline resolve would use (#2792).
        at_head = MapSource.parse(uri).at(_head(origin_repo))
        assert cached_map(at_head, cache=cache) is None
        cached = cached_map(uri, cache=cache)
        assert cached is not None and cached.commit == resolved.commit

    def test_accepts_the_osm_itself(self, local_map: Path, cache: GitMapCache) -> None:
        (local_map / "other.osm").write_text(_OSM)
        resolved = resolve_directory(local_map / "other.osm", cache=cache)
        assert resolved.directory == local_map
        assert resolved.lanelet2_path == local_map / "other.osm"

    def test_a_named_osm_with_an_upper_case_suffix_is_the_one_used(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        # Not the lanelet2_map.osm beside it (#1266).
        (local_map / "Edited.OSM").write_text(_OSM)
        resolved = resolve_directory(local_map / "Edited.OSM", cache=cache)
        assert resolved.directory == local_map
        assert resolved.lanelet2_path == local_map / "Edited.OSM"

    def test_a_lone_named_osm_with_an_upper_case_suffix_resolves(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        directory = tmp_path / "TownU"
        directory.mkdir()
        (directory / "only.OSM").write_text(_OSM)
        resolved = resolve_directory(directory / "only.OSM", cache=cache)
        assert resolved.lanelet2_path == directory / "only.OSM"

    def test_an_unnamed_directory_still_matches_the_suffix_exactly(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        # A stray .OSM does not make the directory's one .osm ambiguous ...
        (local_map / "notes.OSM").write_text(_OSM)
        resolved = resolve_directory(local_map, cache=cache)
        assert resolved.lanelet2_path == local_map / "lanelet2_map.osm"
        # ... and a directory holding only one is still one with no map.
        lone = local_map.parent / "UpperOnly"
        lone.mkdir()
        (lone / "map.OSM").write_text(_OSM)
        with pytest.raises(MapResolutionError, match=r"no Lanelet2 \(\.osm\)"):
            resolve_directory(lone, cache=cache)

    def test_a_named_osm_linked_out_of_its_directory_is_an_error_not_a_fallback(
        self, local_map: Path, cache: GitMapCache, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside.osm"
        outside.write_text(_OSM)
        (local_map / "linked.osm").symlink_to(outside)
        with pytest.raises(MapResolutionError, match="is a link out of"):
            resolve_directory(local_map / "linked.osm", cache=cache)

    def test_a_named_osm_that_is_missing_is_an_error_not_a_fallback(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        with pytest.raises(MapResolutionError, match="wrong.osm does not exist"):
            resolve_directory(local_map / "wrong.osm", cache=cache)

    def test_expands_the_home_directory(
        self, local_map: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(local_map.parent))
        resolved = resolve_directory("~/TownL", cache=cache)
        assert resolved.lanelet2_path == local_map / "lanelet2_map.osm"

    def test_a_missing_directory_is_reported(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        with pytest.raises(MapResolutionError, match="does not exist"):
            resolve_directory(tmp_path / "nowhere", cache=cache)

    def test_a_name_too_long_to_stat_is_a_map_error(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        # Before Python 3.14 is_dir() raises ENAMETOOLONG for this rather than
        # answering False; either way it is the map's error, not an OSError
        # escaping to the editor as a 500 (#1963).
        with pytest.raises(MapResolutionError, match="9" * 300):
            resolve_directory(tmp_path / ("9" * 300), cache=cache)
        with pytest.raises(MapResolutionError, match="9" * 300):
            resolve_directory(tmp_path / ("9" * 300 + ".osm"), cache=cache)

    @pytest.mark.parametrize(
        "error",
        [
            PermissionError(errno.EACCES, "Permission denied"),
            OSError(errno.ESTALE, "Stale file handle"),
        ],
    )
    def test_a_directory_that_cannot_be_read_is_a_map_error(
        self,
        local_map: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
        error: OSError,
    ) -> None:
        def _refuse(self: Path) -> bool:
            raise error

        monkeypatch.setattr(Path, "is_dir", _refuse)
        with pytest.raises(MapResolutionError, match="cannot be read") as caught:
            resolve_directory(local_map, cache=cache)
        assert str(local_map) in str(caught.value)
        assert str(error.strerror) in str(caught.value)
        assert caught.value.__cause__ is error

    def test_a_directory_with_no_map_is_reported(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        with pytest.raises(MapResolutionError, match=r"no Lanelet2 \(\.osm\)"):
            resolve_directory(tmp_path, cache=cache)

    def test_an_unpulled_lfs_pointer_is_reported(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        (local_map / "lanelet2_map.osm").write_text(
            "version https://git-lfs.github.com/spec/v1\n"
            "oid sha256:" + "0" * 64 + "\nsize 123\n"
        )
        with pytest.raises(MapResolutionError, match="git-lfs pointer"):
            resolve_directory(local_map, cache=cache)

    def test_a_derived_opendrive_goes_to_the_map_root_not_the_directory(
        self,
        local_map: Path,
        cache: GitMapCache,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        asset = tmp_path / "TownL.xodr"
        asset.write_text("<OpenDRIVE/>")
        monkeypatch.setenv(map_asset_env_var("TownL"), str(asset))

        written = ensure_xodr(
            resolve_directory(local_map, cache=cache), allow_server=False
        )

        assert cache.root in written.parents
        assert not any(local_map.glob("*.xodr"))
        # Read back on the next resolve, as a derived file.
        again = resolve_directory(local_map, cache=cache)
        assert again.xodr_path == written and again.xodr_is_derived

    def test_two_directories_with_one_name_do_not_share_an_opendrive(
        self, local_map: Path, cache: GitMapCache, tmp_path: Path
    ) -> None:
        twin = tmp_path / "elsewhere" / "TownL"
        twin.mkdir(parents=True)
        (twin / "lanelet2_map.osm").write_text(_OSM)
        assert (
            resolve_directory(local_map, cache=cache).derived
            != resolve_directory(twin, cache=cache).derived
        )

    def test_a_config_names_it_as_map_directory(
        self, local_map: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        paths = resolve_map_paths({"directory": str(local_map)})

        assert paths.name == "TownL"
        assert paths.lanelet2_path == local_map / "lanelet2_map.osm"
        assert paths.resolved is not None and paths.resolved.local
        # No OpenDRIVE shipped, so a run writes one from the loaded world.
        assert paths.install_xodr is None
        assert paths.opendrive_path is not None
        assert cache.root in paths.opendrive_path.parents

    @pytest.mark.parametrize(
        "name",
        [
            "/Game/Carla/Maps/Town10HD_Opt",
            "Carla/Maps/Town10HD_Opt",
            "/Game/Carla/Maps/Town10HD_Opt/",
        ],
    )
    def test_a_full_asset_path_names_the_opendrive_by_its_town(
        self,
        name: str,
        local_map: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Joined whole, ``/Game/...`` escaped the cache, ``Carla/...`` nested (#1559)."""
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        plain = resolve_map_paths({"directory": str(local_map), "name": "Town10HD_Opt"})
        paths = resolve_map_paths({"directory": str(local_map), "name": name})

        assert paths.resolved is not None
        destination = paths.opendrive_path
        assert destination == plain.opendrive_path
        assert destination == paths.resolved.derived / "Town10HD_Opt.xodr"
        assert cache.root in destination.parents

        # Captured there by a run, it is found again under either spelling.
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("<OpenDRIVE/>")
        again = resolve_map_paths({"directory": str(local_map), "name": name})
        assert again.xodr_path == destination and again.xodr_is_derived
        assert paths.resolved.cached_derived_xodr(name) == destination

    def test_a_full_asset_path_of_the_directorys_town_is_that_town(
        self, local_map: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``/Game/Carla/Maps/TownL`` reads the same derived file as ``TownL``."""
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        resolved = resolve_directory(local_map, cache=cache)
        resolved.derived.mkdir(parents=True, exist_ok=True)
        resolved.derived_xodr().write_text("<OpenDRIVE/>")

        paths = resolve_map_paths(
            {"directory": str(local_map), "name": "/Game/Carla/Maps/TownL"}
        )
        assert paths.xodr_path == resolved.derived / "TownL.xodr"
        assert paths.xodr_is_derived

    def test_a_full_asset_path_takes_the_installed_opendrive_by_its_town(
        self,
        local_map: Path,
        cache: GitMapCache,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        asset = tmp_path / "Town10HD_Opt.xodr"
        asset.write_text("<OpenDRIVE/>")
        monkeypatch.setenv("TOWN10_HD_OPT_PATH", str(asset))
        resolved = resolve_directory(local_map, cache=cache)

        written = ensure_xodr(
            resolved, map_name="/Game/Carla/Maps/Town10HD_Opt", allow_server=False
        )

        assert written == resolved.derived / "Town10HD_Opt.xodr"
        assert written.read_text() == "<OpenDRIVE/>"

    def test_it_wins_over_a_source_and_fetches_nothing(
        self,
        local_map: Path,
        origin_repo: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        calls = _git_calls(monkeypatch)
        paths = resolve_map_paths(
            {"source": _uri(origin_repo), "directory": str(local_map)}
        )
        assert paths.lanelet2_path == local_map / "lanelet2_map.osm"
        assert calls == []

    def test_explicit_paths_still_override_it(
        self, local_map: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        paths = resolve_map_paths(
            {
                "directory": str(local_map),
                "lanelet2_path": "/tmp/other.osm",
                "xodr_path": "/tmp/other.xodr",
                "name": "Town10HD_Opt",
            }
        )
        assert paths.name == "Town10HD_Opt"
        assert paths.lanelet2_path == Path("/tmp/other.osm")
        assert paths.install_xodr == Path("/tmp/other.xodr")

    def test_an_unusable_directory_is_an_error_for_a_run(
        self, tmp_path: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        with pytest.raises(MapResolutionError):
            resolve_map_paths({"directory": str(tmp_path / "nowhere")})


# ---------------------------------------------------------------------------
# OpenDRIVE
# ---------------------------------------------------------------------------


class TestOpenDrive:
    """The one part of a map that comes from CARLA rather than the repository."""

    def test_derives_the_environment_variable_autoware_uses(self) -> None:
        assert map_asset_env_var("NishishinjukuMap") == "NISHISHINJUKU_MAP_PATH"
        assert map_asset_env_var("Town01") == "TOWN01_PATH"
        assert map_asset_env_var("Town10HD_Opt") == "TOWN10_HD_OPT_PATH"

    @pytest.mark.parametrize(
        "name",
        [
            "/Game/Carla/Maps/Town10HD_Opt",
            "Carla/Maps/Town10HD_Opt",
            "/Game/Carla/Maps/Town10HD_Opt/",
            "Game\\Carla\\Maps\\Town10HD_Opt",
        ],
    )
    def test_a_full_asset_path_names_its_towns_variable(self, name: str) -> None:
        """Not ``/GAME/CARLA/MAPS/TOWN10_HD_OPT_PATH`` (#1559)."""
        assert map_asset_env_var(name) == "TOWN10_HD_OPT_PATH"

    def test_a_full_asset_path_reads_its_towns_variable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asset = tmp_path / "Town10HD_Opt.xodr"
        asset.write_text("<OpenDRIVE/>")
        monkeypatch.setenv("TOWN10_HD_OPT_PATH", str(asset))
        assert installed_xodr("/Game/Carla/Maps/Town10HD_Opt") == asset

    def test_an_unset_variable_names_no_file(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(map_asset_env_var("TownA"), raising=False)
        assert installed_xodr("TownA") is None

    def test_a_blank_variable_names_no_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(map_asset_env_var("TownA"), "   ")
        assert map_asset_path("TownA") is None
        assert installed_xodr("TownA") is None

    def test_the_variable_is_stripped_and_its_tilde_expanded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Issue #1031: every reader of the variable resolves it the same way."""
        monkeypatch.setenv("HOME", str(tmp_path))
        asset = tmp_path / "TownA.xodr"
        asset.write_text("<OpenDRIVE/>")
        monkeypatch.setenv(map_asset_env_var("TownA"), " ~/TownA.xodr \n")
        assert map_asset_path("TownA") == asset
        assert installed_xodr("TownA") == asset

    def test_takes_the_file_from_a_carla_installation_when_there_is_one(
        self,
        origin_repo: Path,
        cache: GitMapCache,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        asset = tmp_path / "TownA.xodr"
        asset.write_text("<OpenDRIVE/>")
        monkeypatch.setenv(map_asset_env_var("TownA"), str(asset))

        resolved = resolve_map(_uri(origin_repo), cache=cache)
        written = ensure_xodr(resolved, allow_server=False)

        assert written.read_text() == "<OpenDRIVE/>"
        # In the cache, not in the checkout: generating one must not dirty the
        # working tree it was generated beside.
        assert written.parent == resolved.derived

    def test_a_cached_file_is_reused(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        resolved = resolve_map(_uri(origin_repo, "autoware_maps/TownB"), cache=cache)
        assert ensure_xodr(resolved, allow_server=False) == resolved.xodr_path

    def test_another_carla_maps_cached_file_is_not_reused(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One captured under the directory's name is not ``map_name``'s (#1050)."""
        resolved = resolve_map(_uri(origin_repo), cache=cache)
        resolved.derived.mkdir(parents=True, exist_ok=True)
        resolved.derived_xodr().write_text("<OpenDRIVE town='TownA'/>")
        resolved = resolve_map(_uri(origin_repo), cache=cache)
        assert resolved.xodr_is_derived

        monkeypatch.delenv(map_asset_env_var("Town01"), raising=False)
        with pytest.raises(OpenDriveUnavailable, match=map_asset_env_var("Town01")):
            ensure_xodr(resolved, map_name="Town01", allow_server=False)

        resolved.derived_xodr("Town01").write_text("<OpenDRIVE town='Town01'/>")
        assert ensure_xodr(
            resolved, map_name="Town01", allow_server=False
        ) == resolved.derived_xodr("Town01")

    def test_says_what_is_missing_when_there_is_nowhere_to_get_one(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(map_asset_env_var("TownA"), raising=False)
        resolved = resolve_map(_uri(origin_repo), cache=cache)
        with pytest.raises(OpenDriveUnavailable, match=map_asset_env_var("TownA")):
            ensure_xodr(resolved, allow_server=False)

    def test_a_port_nothing_listens_on_is_refused_before_the_carla_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The CARLA client is not asked: on arm64 its get_world() on a refused
        connection can abort the process instead of raising."""
        carla = pytest.importorskip("typesafe_carla.carla")
        from autoware_carla_scenario.maps import opendrive

        def no_client(*_args: object) -> None:
            raise AssertionError("the CARLA client was made for a closed port")

        monkeypatch.setattr(carla, "Client", no_client)
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        with pytest.raises(OpenDriveUnavailable, match="nothing accepts a connection"):
            opendrive._from_server("TownA", host="127.0.0.1", port=port, timeout=1.0)


# ---------------------------------------------------------------------------
# The editor
# ---------------------------------------------------------------------------


@pytest.fixture
def drafts(tmp_path: Path) -> "DraftStore":
    """Where the editor under test keeps its drafts."""
    from autoware_carla_scenario.authoring.persistence import DraftStore

    return DraftStore(tmp_path / "drafts")


def _stored(store: "DraftStore", draft_id: str) -> Any:
    """Return the stored document, failing the test when it is gone."""
    draft = store.get(draft_id)
    assert draft is not None, f"draft {draft_id} is gone"
    return draft.document


#: Two maps of one (never fetched) repository, for the service-level tests.
_A = "git+https://github.com/example/maps@main#autoware_maps/TownA"
_B = "git+https://github.com/example/maps@main#autoware_maps/TownB"


class TestEditorMapLibrary:
    """Browsing what a repository publishes, from the editor."""

    def test_an_ambiguous_directory_is_offered_as_the_file_it_advertises(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """The library must not offer a map the resolver then refuses.

        A directory with several `.osm` and none named the way Autoware names
        one is ambiguous. The entry already chose which file to show, so the
        source names it -- otherwise picking the advertised map fails.
        """
        town = origin_repo / "autoware_maps" / "TownC"
        town.mkdir()
        (town / "alpha.osm").write_text(_OSM)
        (town / "beta.osm").write_text(_OSM)
        _git(origin_repo, "add", "-A")
        _git(origin_repo, "commit", "--quiet", "-m", "A directory with two maps")

        entry = next(
            e
            for e in list_maps(f"file://{origin_repo}@main", cache=cache)
            if e.path == "autoware_maps/TownC"
        )
        assert entry.lanelet2_name == "alpha.osm"
        # The advertised entry resolves rather than raising "several ... and
        # none is named lanelet2_map.osm".
        assert resolve_map(entry.uri, cache=cache).lanelet2_path.name == "alpha.osm"


class TestCacheEconomy:
    """What the cache is for: not doing the work again."""

    def test_a_warm_pinned_resolve_runs_no_git_at_all(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A commit cannot have moved, so nothing is worth asking anyone."""
        pinned = _uri(origin_repo, ref=_head(origin_repo))
        resolve_map(pinned, cache=cache)

        calls = _git_calls(monkeypatch)
        again = resolve_map(pinned, cache=cache)

        assert again.lanelet2_path.read_text() == _OSM
        assert calls == []

    def test_a_warm_branch_resolve_costs_one_ls_remote_and_nothing_else(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A branch can have moved, so it is asked -- and only asked.

        The question is one ``ls-remote``, and the answer being the commit
        already checked out is what stops everything after it: no fetch, no
        clone, no re-checkout of a working tree that has not moved.
        """
        resolve_map(_uri(origin_repo), cache=cache)

        calls = _git_calls(monkeypatch)
        again = resolve_map(_uri(origin_repo), cache=cache)

        assert again.lanelet2_path.read_text() == _OSM
        assert calls == ["ls-remote"]

    def test_a_branch_that_moved_is_resolved_to_the_new_commit(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """The point of asking: the ref means what it says.

        And the new commit lands at a *new path*, which is what anything
        downstream keyed on the file -- the editor's parsed-map cache above all
        -- needs in order to notice at all.
        """
        first = resolve_map(_uri(origin_repo), cache=cache)

        (origin_repo / "autoware_maps" / "TownA" / "lanelet2_map.osm").write_text(
            _OSM.replace("<osm", "<!--moved--><osm", 1)
        )
        _git(origin_repo, "add", "-A")
        _git(origin_repo, "commit", "--quiet", "-m", "Move the branch on")

        again = resolve_map(_uri(origin_repo), cache=cache)
        assert again.commit == _head(origin_repo) != first.commit
        assert again.lanelet2_path != first.lanelet2_path
        assert "<!--moved-->" in again.lanelet2_path.read_text()

    def test_an_unreachable_remote_falls_back_to_the_commit_it_last_named(
        self, origin_repo: Path, cache: GitMapCache, tmp_path: Path
    ) -> None:
        """Asking is best-effort: a machine with no route still runs.

        The fallback is the *note*, not the branch: the checkout is filed under
        the commit, so handing the branch back would look under a name nothing
        was ever filed under and try to clone from the remote that just failed.
        """
        first = resolve_map(_uri(origin_repo), cache=cache)
        (origin_repo / ".git").rename(tmp_path / "moved-away")

        again = resolve_map(_uri(origin_repo), cache=cache)
        assert again.lanelet2_path == first.lanelet2_path
        assert again.commit == first.commit


def test_a_captured_opendrive_replaces_the_file_whole(tmp_path: Path) -> None:
    """Tasks of a SLURM batch capture one map at once: no half-written file."""
    from types import SimpleNamespace

    world = SimpleNamespace(
        get_map=lambda: SimpleNamespace(to_opendrive=lambda: "<OpenDRIVE/>")
    )
    destination = tmp_path / "maps" / "Town10HD_Opt.xodr"
    destination.parent.mkdir()
    destination.write_text("<old/>", encoding="utf-8")

    assert capture_opendrive(world, destination) == destination  # type: ignore[arg-type]
    assert destination.read_text(encoding="utf-8") == "<OpenDRIVE/>"
    assert [p.name for p in destination.parent.iterdir()] == [destination.name]


@pytest.mark.usefixtures("umask_022")
def test_a_captured_opendrive_takes_a_scratch_name_of_its_own(tmp_path: Path) -> None:
    """The scratch file is unique whichever host and pid: one another process
    left (here, in the way as a directory) is not the one written."""
    import os
    import stat
    from types import SimpleNamespace

    destination = tmp_path / "Town10HD_Opt.xodr"
    (tmp_path / f".{destination.name}.{os.getpid()}.tmp").mkdir()
    world = SimpleNamespace(
        get_map=lambda: SimpleNamespace(to_opendrive=lambda: "<OpenDRIVE/>")
    )
    assert capture_opendrive(world, destination) == destination  # type: ignore[arg-type]
    assert destination.read_text(encoding="utf-8") == "<OpenDRIVE/>"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o644
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [destination.name, f".{destination.name}.{os.getpid()}.tmp"]
    )

    def broken() -> str:
        raise RuntimeError("lost the server")

    failing = SimpleNamespace(get_map=lambda: SimpleNamespace(to_opendrive=broken))
    with pytest.raises(RuntimeError, match="lost the server"):
        capture_opendrive(failing, destination)  # type: ignore[arg-type]
    # Nothing half written is left, and the old file stands.
    assert destination.read_text(encoding="utf-8") == "<OpenDRIVE/>"
    assert len(list(tmp_path.iterdir())) == 2


def test_a_captured_opendrive_is_the_installations_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3485: once an overwrite_xodr run has installed another map over the
    town, the world serves that map; the town's capture is the ``.orig``."""
    from types import SimpleNamespace

    asset = tmp_path / "carla" / "TownA.xodr"
    asset.parent.mkdir()
    asset.write_text("<OpenDRIVE>carla</OpenDRIVE>")
    monkeypatch.setenv(map_asset_env_var("TownA"), str(asset))
    custom = tmp_path / "custom.xodr"
    custom.write_text("<OpenDRIVE>last run</OpenDRIVE>")
    install_xodr(custom, asset)
    world = SimpleNamespace(
        get_map=lambda: SimpleNamespace(to_opendrive=asset.read_text)
    )
    destination = tmp_path / "derived" / "TownA.xodr"

    assert capture_opendrive(world, destination, "TownA") == destination  # type: ignore[arg-type]

    assert destination.read_text() == "<OpenDRIVE>carla</OpenDRIVE>"
    assert asset.read_text() == "<OpenDRIVE>last run</OpenDRIVE>", "left as is"


def test_a_captured_opendrive_reads_the_world_over_an_untouched_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3485: with no ``.orig`` the installed file was never overwritten, and
    the world the run loaded (a remote server, another CARLA) is read."""
    from types import SimpleNamespace

    asset = tmp_path / "TownA.xodr"
    asset.write_text("<OpenDRIVE>local install</OpenDRIVE>")
    monkeypatch.setenv(map_asset_env_var("TownA"), str(asset))
    world = SimpleNamespace(
        get_map=lambda: SimpleNamespace(
            to_opendrive=lambda: "<OpenDRIVE>world</OpenDRIVE>"
        )
    )
    destination = tmp_path / "derived" / "TownA.xodr"

    assert capture_opendrive(world, destination, "TownA") == destination  # type: ignore[arg-type]
    assert destination.read_text() == "<OpenDRIVE>world</OpenDRIVE>"


def test_a_captured_opendrive_reads_the_world_with_no_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No ``<MAP_NAME>_PATH`` (a remote server): the world is read, as before."""
    from types import SimpleNamespace

    monkeypatch.delenv(map_asset_env_var("TownA"), raising=False)
    world = SimpleNamespace(
        get_map=lambda: SimpleNamespace(to_opendrive=lambda: "<OpenDRIVE/>")
    )
    destination = tmp_path / "TownA.xodr"

    assert capture_opendrive(world, destination, "TownA") == destination  # type: ignore[arg-type]
    assert destination.read_text() == "<OpenDRIVE/>"


# -- ensure_xodr replaces the file whole (#1264) ------------------------------


def _xodr_source(
    source: str,
    origin_repo: Path,
    cache: GitMapCache,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """Resolve TownA and make *source* ("server" or "installed") hand
    ``ensure_xodr`` a new OpenDRIVE."""
    import autoware_carla_scenario.maps.opendrive as opendrive

    new = "<OpenDRIVE>" + "<road/>" * 64 + "</OpenDRIVE>"
    if source == "server":
        monkeypatch.delenv(map_asset_env_var("TownA"), raising=False)
        monkeypatch.setattr(opendrive, "_from_server", lambda *_a, **_k: new)
    else:
        asset = tmp_path / "TownA.xodr"
        asset.write_text(new, encoding="utf-8")
        monkeypatch.setenv(map_asset_env_var("TownA"), str(asset))
    resolved = resolve_map(_uri(origin_repo), cache=cache)
    resolved.derived.mkdir(parents=True, exist_ok=True)
    return resolved, new


def _hook_xodr_write(
    source: str,
    monkeypatch: pytest.MonkeyPatch,
    halfway: Callable[[], None],
) -> None:
    """Make the call that writes *source*'s file stop halfway into it and run
    *halfway*: ``Path.write_text`` for a fetched text, ``shutil.copy2`` for an
    installed file."""
    import shutil

    if source == "server":

        def write_text(self: Path, data: str, *_args: Any, **_kwargs: Any) -> int:
            with self.open("w", encoding="utf-8") as f:
                f.write(data[: len(data) // 2])
                f.flush()
                halfway()
                f.write(data[len(data) // 2 :])
            return len(data)

        monkeypatch.setattr(Path, "write_text", write_text)
    else:

        def copy2(src: Any, dst: Any, *_args: Any, **_kwargs: Any) -> Any:
            data = Path(src).read_bytes()
            with open(dst, "wb") as f:
                f.write(data[: len(data) // 2])
                f.flush()
                halfway()
                f.write(data[len(data) // 2 :])
            return dst

        monkeypatch.setattr(shutil, "copy2", copy2)


@pytest.mark.parametrize("source", ["server", "installed"])
@pytest.mark.parametrize("old", ["<OpenDRIVE town='old'/>", None])
def test_an_xodr_being_written_reads_as_the_old_one_or_none(
    origin_repo: Path,
    cache: GitMapCache,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    old: Any,
) -> None:
    """Two processes resolving one map: neither reads a partial OpenDRIVE."""
    resolved, new = _xodr_source(source, origin_repo, cache, tmp_path, monkeypatch)
    destination = resolved.derived_xodr()
    if old is not None:
        destination.write_text(old, encoding="utf-8")

    seen: list[Any] = []
    _hook_xodr_write(
        source,
        monkeypatch,
        lambda: seen.append(
            destination.read_text(encoding="utf-8") if destination.exists() else None
        ),
    )
    assert ensure_xodr(resolved, refresh=True) == destination

    assert seen == [old]  # the reader ran, once, and saw no part of the new file
    assert destination.read_text(encoding="utf-8") == new
    assert [p.name for p in resolved.derived.iterdir()] == [destination.name]


@pytest.mark.parametrize("source", ["server", "installed"])
@pytest.mark.parametrize("failing", ["write", "replace"])
def test_a_failed_xodr_write_leaves_no_partial_file_and_no_scratch_file(
    origin_repo: Path,
    cache: GitMapCache,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    failing: str,
) -> None:
    resolved, _new = _xodr_source(source, origin_repo, cache, tmp_path, monkeypatch)

    def disk_full(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    if failing == "write":
        # Fail partway through, as a full disk does.
        _hook_xodr_write(source, monkeypatch, disk_full)
    else:
        monkeypatch.setattr(os, "replace", disk_full)

    with pytest.raises(OSError, match="disk full"):
        ensure_xodr(resolved, refresh=True)
    monkeypatch.undo()

    assert list(resolved.derived.iterdir()) == []
    assert resolve_map(_uri(origin_repo), cache=cache).xodr_path is None


def test_an_installed_xodr_is_copied_byte_for_byte(
    origin_repo: Path,
    cache: GitMapCache,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whatever its encoding and line endings, with its mode and mtime:
    ``load_map_by_overwriting_xodr`` may copy it back over the installation."""
    import stat

    asset = tmp_path / "TownA.xodr"
    data = (
        b"<?xml version='1.0' encoding='ISO-8859-1'?>\r\n"
        b"<OpenDRIVE><header name='Stra\xdfe'/></OpenDRIVE>\r\n"
    )
    asset.write_bytes(data)
    asset.chmod(0o640)
    os.utime(asset, ns=(1_000_000_000_123_456_789, 1_000_000_000_123_456_789))
    monkeypatch.setenv(map_asset_env_var("TownA"), str(asset))

    written = ensure_xodr(resolve_map(_uri(origin_repo), cache=cache), refresh=True)

    assert written.read_bytes() == data
    assert written.stat().st_mtime_ns == asset.stat().st_mtime_ns
    assert stat.S_IMODE(written.stat().st_mode) == 0o640
    assert [p.name for p in written.parent.iterdir()] == [written.name]


def test_refresh_returns_the_xodr_a_map_directory_ships(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3839: ``refresh`` re-derives a copy taken from CARLA; a shipped
    OpenDRIVE still comes first (docs/maps.md, "OpenDRIVE comes from CARLA")."""
    installed = tmp_path / "carla" / "MyTown.xodr"
    installed.parent.mkdir()
    installed.write_text("<OpenDRIVE name='CARLA_INSTALL'/>", encoding="utf-8")
    monkeypatch.setenv(map_asset_env_var("MyTown"), str(installed))
    cache = GitMapCache(tmp_path / "root")

    shipping = tmp_path / "m" / "MyTown"
    shipping.mkdir(parents=True)
    (shipping / "lanelet2_map.osm").write_text(
        "<?xml version='1.0'?><osm/>", encoding="utf-8"
    )
    shipped = shipping / "MyTown.xodr"
    shipped.write_text("<OpenDRIVE name='SHIPPED'/>", encoding="utf-8")
    resolved = resolve_directory(shipping, cache=cache)
    assert resolved.xodr_path == shipped and not resolved.xodr_is_derived

    for refresh in (False, True):
        assert ensure_xodr(resolved, refresh=refresh, allow_server=False) == shipped
    assert shipped.read_text(encoding="utf-8") == "<OpenDRIVE name='SHIPPED'/>"
    assert not resolved.derived_xodr().exists()

    # A map shipping none: its derived copy is still taken from CARLA again.
    bare = tmp_path / "n" / "MyTown"
    bare.mkdir(parents=True)
    (bare / "lanelet2_map.osm").write_text(
        "<?xml version='1.0'?><osm/>", encoding="utf-8"
    )
    stale = resolve_directory(bare, cache=cache).derived_xodr()
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("<OpenDRIVE name='STALE'/>", encoding="utf-8")
    derived = resolve_directory(bare, cache=cache)
    assert derived.xodr_path == stale and derived.xodr_is_derived
    assert ensure_xodr(derived, allow_server=False) == stale
    assert stale.read_text(encoding="utf-8") == "<OpenDRIVE name='STALE'/>"
    assert ensure_xodr(derived, refresh=True, allow_server=False) == stale
    assert stale.read_text(encoding="utf-8") == "<OpenDRIVE name='CARLA_INSTALL'/>"


class TestInstallingAnOpenDrive:
    """#2446: overwrite_xodr keeps the installation's original, once, and
    installs in one rename."""

    def test_the_original_is_kept_once_before_the_first_overwrite(
        self, tmp_path: Path
    ) -> None:
        installed = tmp_path / "TownA.xodr"
        installed.write_bytes(b"<OpenDRIVE>carla</OpenDRIVE>")
        os.utime(installed, ns=(1_000_000_000_000_000_000,) * 2)
        first = tmp_path / "a.xodr"
        first.write_text("<OpenDRIVE>a</OpenDRIVE>")
        second = tmp_path / "b.xodr"
        second.write_text("<OpenDRIVE>b</OpenDRIVE>")

        assert install_xodr(first, installed)
        original = original_xodr_path(installed)
        assert original == tmp_path / "TownA.xodr.orig"
        assert original.read_bytes() == b"<OpenDRIVE>carla</OpenDRIVE>"
        assert original.stat().st_mtime_ns == 1_000_000_000_000_000_000
        assert installed.read_text() == "<OpenDRIVE>a</OpenDRIVE>"

        # A later install never replaces the original.
        assert install_xodr(second, installed)
        assert installed.read_text() == "<OpenDRIVE>b</OpenDRIVE>"
        assert original.read_bytes() == b"<OpenDRIVE>carla</OpenDRIVE>"
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "TownA.xodr",
            "TownA.xodr.orig",
            "a.xodr",
            "b.xodr",
        ], "left scratch behind"

    def test_the_same_bytes_are_not_written_again(self, tmp_path: Path) -> None:
        installed = tmp_path / "TownA.xodr"
        installed.write_text("<OpenDRIVE>a</OpenDRIVE>")
        xodr = tmp_path / "a.xodr"
        xodr.write_text("<OpenDRIVE>a</OpenDRIVE>")
        before = installed.stat()

        assert not install_xodr(xodr, installed)

        assert installed.stat().st_ino == before.st_ino
        assert installed.stat().st_mtime_ns == before.st_mtime_ns
        assert not original_xodr_path(installed).exists(), "nothing overwritten"

    def test_the_install_is_one_rename(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The installed file is never truncated in place: a reader on the
        same installation sees the old file or the new one."""
        installed = tmp_path / "TownA.xodr"
        installed.write_text("<OpenDRIVE>carla</OpenDRIVE>")
        held = installed.open("rb")  # a loader reading the old file
        xodr = tmp_path / "a.xodr"
        xodr.write_text("<OpenDRIVE>a</OpenDRIVE>")
        renamed: list[str] = []
        real_replace = os.replace

        def replace(src: Any, dst: Any) -> None:
            renamed.append(Path(dst).name)
            real_replace(src, dst)

        monkeypatch.setattr(os, "replace", replace)
        try:
            install_xodr(xodr, installed)
            assert held.read() == b"<OpenDRIVE>carla</OpenDRIVE>"
        finally:
            held.close()
        assert "TownA.xodr" in renamed
        assert installed.read_text() == "<OpenDRIVE>a</OpenDRIVE>"

    def test_an_existing_original_is_never_replaced(self, tmp_path: Path) -> None:
        """Another process saved it first (or an earlier run did)."""
        installed = tmp_path / "TownA.xodr"
        installed.write_text("<OpenDRIVE>someone else's</OpenDRIVE>")
        original = original_xodr_path(installed)
        original.write_text("<OpenDRIVE>carla</OpenDRIVE>")
        xodr = tmp_path / "a.xodr"
        xodr.write_text("<OpenDRIVE>a</OpenDRIVE>")

        install_xodr(xodr, installed)

        assert original.read_text() == "<OpenDRIVE>carla</OpenDRIVE>"

    def test_a_missing_installed_file_keeps_no_original(self, tmp_path: Path) -> None:
        installed = tmp_path / "TownA.xodr"
        xodr = tmp_path / "a.xodr"
        xodr.write_text("<OpenDRIVE>a</OpenDRIVE>")

        assert install_xodr(xodr, installed)

        assert installed.read_text() == "<OpenDRIVE>a</OpenDRIVE>"
        assert not original_xodr_path(installed).exists()

    def test_a_missing_opendrive_is_an_error(self, tmp_path: Path) -> None:
        installed = tmp_path / "TownA.xodr"
        installed.write_text("<OpenDRIVE>carla</OpenDRIVE>")
        with pytest.raises(FileNotFoundError):
            install_xodr(tmp_path / "missing.xodr", installed)
        assert installed.read_text() == "<OpenDRIVE>carla</OpenDRIVE>"

    def test_the_installed_xodr_is_the_original(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        installed = tmp_path / "TownA.xodr"
        installed.write_text("<OpenDRIVE>carla</OpenDRIVE>")
        monkeypatch.setenv(map_asset_env_var("TownA"), str(installed))
        assert installed_xodr("TownA") == installed

        xodr = tmp_path / "a.xodr"
        xodr.write_text("<OpenDRIVE>repo A</OpenDRIVE>")
        install_xodr(xodr, installed)

        assert installed_xodr("TownA") == original_xodr_path(installed)


def _no_link(monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """Take hard links away: no ``os.link``, or Emscripten's, which fails."""
    if how == "missing":
        monkeypatch.delattr(os, "link")
        return

    def link(src: Any, dst: Any) -> None:
        raise OSError(errno.EMLINK, os.strerror(errno.EMLINK))

    monkeypatch.setattr(os, "link", link)


@pytest.mark.parametrize("how", ["missing", "emlink"])
def test_keeping_a_copy_without_hard_links_keeps_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    # #3570: Pyodide has no hard links; the first copy is kept all the same.
    _no_link(monkeypatch, how)
    first = tmp_path / "first.xodr"
    first.write_text("first")
    second = tmp_path / "second.xodr"
    second.write_text("second")
    kept = tmp_path / "kept.xodr"

    assert _copy_atomically(first, kept, keep_existing=True)
    assert not _copy_atomically(second, kept, keep_existing=True)

    assert kept.read_text() == "first"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "first.xodr",
        "kept.xodr",
        "second.xodr",
    ], "left scratch behind"


@pytest.mark.parametrize("how", ["missing", "emlink"])
def test_installing_an_opendrive_without_hard_links_keeps_the_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    _no_link(monkeypatch, how)
    installed = tmp_path / "TownA.xodr"
    installed.write_text("<OpenDRIVE>carla</OpenDRIVE>")
    xodr = tmp_path / "a.xodr"
    xodr.write_text("<OpenDRIVE>a</OpenDRIVE>")

    assert install_xodr(xodr, installed)

    assert installed.read_text() == "<OpenDRIVE>a</OpenDRIVE>"
    original = original_xodr_path(installed)
    assert original.read_text() == "<OpenDRIVE>carla</OpenDRIVE>"


def test_a_derived_xodr_is_the_installations_original(
    origin_repo: Path,
    cache: GitMapCache,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2446: after repo A's overwrite_xodr run, repo B's derived copy of the
    same CARLA map is CARLA's road network, not A's."""
    asset = tmp_path / "TownA.xodr"
    asset.write_text("<OpenDRIVE>carla</OpenDRIVE>")
    monkeypatch.setenv(map_asset_env_var("TownA"), str(asset))
    repo_a = tmp_path / "repo_a.xodr"
    repo_a.write_text("<OpenDRIVE>repo A</OpenDRIVE>")
    install_xodr(repo_a, asset)

    written = ensure_xodr(resolve_map(_uri(origin_repo), cache=cache), refresh=True)

    assert written.read_text() == "<OpenDRIVE>carla</OpenDRIVE>"
    assert asset.read_text() == "<OpenDRIVE>repo A</OpenDRIVE>", "stays overwritten"


# ---------------------------------------------------------------------------
# Commit spellings, git-lfs, credentials, page anchors (#2059)
# ---------------------------------------------------------------------------


def _many_commits(repo: Path, count: int) -> list[str]:
    """Add *count* commits to *repo*'s ``main``, deterministically; their hashes.

    One ``git fast-import`` with fixed dates, so the same hashes every time.
    """
    lines: list[str] = []
    for index in range(count):
        message = f"commit {index}\n"
        lines.append("commit refs/heads/main")
        lines.append(f"committer Test <test@example.com> {1700000000 + index} +0000")
        lines.append(f"data {len(message)}")
        lines.append(message)
        if index == 0:
            lines.append("from refs/heads/main^0")
    subprocess.run(
        ["git", "fast-import", "--quiet"],
        cwd=str(repo),
        input="\n".join(lines) + "\n",
        text=True,
        check=True,
        capture_output=True,
    )
    listed = subprocess.run(
        ["git", "rev-list", "main"],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    return listed


class TestCommitSpellings:
    """A commit hash however it is written: abbreviated, in upper case."""

    def test_an_abbreviated_hash_resolves_to_its_commit(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        head = _head(origin_repo)
        uri = _uri(origin_repo, ref=head[:7])
        assert MapSource.parse(uri).names_commit
        assert not MapSource.parse(uri).pinned

        resolved = resolve_map(uri, cache=cache)
        assert resolved.commit == head
        assert resolved.lanelet2_path.read_text() == _OSM
        assert pin_source(uri, cache=cache) == MapSource.parse(uri).at(head).uri

        # Remembered: offline, and on the editor's render path, it is found.
        (origin_repo / ".git").rename(origin_repo.parent / "gone")
        cached = cached_map(uri, cache=cache)
        assert cached is not None and cached.commit == head
        assert resolve_map(uri, cache=cache).commit == head

    def test_an_abbreviated_hash_never_takes_the_provisioned_copy(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        directory = cache.root / "autoware_maps" / "TownA"
        directory.mkdir(parents=True)
        (directory / "lanelet2_map.osm").write_text(_OSM)
        (cache.root / ".provisioned_from").write_text(f"file://{origin_repo}\n")
        uri = _uri(origin_repo, ref=_head(origin_repo)[:8])

        assert cached_map(uri, cache=cache) is None
        resolved = resolve_map(uri, cache=cache)
        assert not resolved.provisioned
        assert resolved.commit == _head(origin_repo)

    def test_a_branch_spelled_like_a_hash_is_the_branch(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        _git(origin_repo, "branch", "cafe")
        resolved = resolve_map(_uri(origin_repo, ref="cafe"), cache=cache)
        assert resolved.commit == _head(origin_repo)

    def test_an_ambiguous_or_unknown_abbreviation_says_so(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        commits = _many_commits(origin_repo, 2000)
        prefixes: dict[str, int] = {}
        for commit in commits:
            prefixes[commit[:4]] = prefixes.get(commit[:4], 0) + 1
        ambiguous = next(prefix for prefix, seen in prefixes.items() if seen > 1)
        unknown = next(
            f"{number:04x}"
            for number in range(65536)
            if f"{number:04x}" not in prefixes
        )

        with pytest.raises(MapCacheError, match=f"{ambiguous} is ambiguous"):
            resolve_map(_uri(origin_repo, ref=ambiguous), cache=cache)
        with pytest.raises(MapCacheError, match="names no branch, tag or commit"):
            resolve_map(_uri(origin_repo, ref=unknown), cache=cache)
        # A longer, unique spelling of one of them still resolves.
        target = next(commit for commit in commits if commit.startswith(ambiguous))
        unique = MapSource.parse(_uri(origin_repo, "", ref=target[:12]))
        assert cache.at_tip(unique).ref == target
        # Nothing is left behind by the lookups.
        assert not list((cache.root / ".repos").glob(".expand.*"))

    def test_an_upper_case_hash_is_the_lower_case_one(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        head = _head(origin_repo)
        upper = _uri(origin_repo, ref=head.upper())
        lower = _uri(origin_repo, ref=head)
        assert MapSource.parse(upper) == MapSource.parse(lower)
        assert MapSource.parse(lower).at(head.upper()).ref == head
        assert cache.entry_dir(MapSource.parse(upper)) == cache.entry_dir(
            MapSource.parse(lower)
        )

        resolved = resolve_map(upper, cache=cache)
        assert resolved.commit == head
        assert MapSource.parse(pin_source(upper, cache=cache)).ref == head
        cached = cached_map(upper, cache=cache)
        assert cached is not None and cached.commit == head
        # A refresh of the pin it already is fetches nothing.
        calls = _git_calls(monkeypatch)
        resolve_map(upper, cache=cache, refresh=True)
        assert "fetch" not in calls


def _git_only_path(tmp_path: Path) -> str:
    """A ``PATH`` holding git (and a shell for it) but no git-lfs."""
    import shutil  # noqa: PLC0415

    bin_dir = tmp_path / "git-only-bin"
    bin_dir.mkdir()
    for tool in ("git", "sh"):
        found = shutil.which(tool)
        assert found is not None
        (bin_dir / tool).symlink_to(found)
    return str(bin_dir)


def test_without_git_a_cold_map_says_what_to_do_and_a_warm_one_resolves(
    origin_repo: Path,
    cache: GitMapCache,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A packed scenario image has no git (#4152): a map not yet cached is
    refused naming the fixes, and one already in the cache still resolves."""
    pinned = _uri(origin_repo, ref=_head(origin_repo))
    with_git = os.environ["PATH"]
    no_git = tmp_path / "no-git-bin"
    no_git.mkdir()
    monkeypatch.setenv("PATH", str(no_git))
    with pytest.raises(MapCacheError, match="git is not installed") as caught:
        resolve_map(pinned, cache=cache)
    assert "map.directory" in str(caught.value)

    monkeypatch.setenv("PATH", with_git)  # To fill the cache.
    resolve_map(pinned, cache=cache)
    monkeypatch.setenv("PATH", str(no_git))
    resolved = resolve_map(pinned, cache=cache)
    assert resolved.lanelet2_path.read_text() == _OSM


class TestGitLfs:
    """git-lfs is needed for the maps that keep their files in it, and no others."""

    def test_refresh_and_pin_need_no_git_lfs_without_pointers(
        self,
        origin_repo: Path,
        cache: GitMapCache,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        resolve_map(_uri(origin_repo), cache=cache)
        monkeypatch.setenv("PATH", _git_only_path(tmp_path))
        calls = _git_calls(monkeypatch)

        resolved = resolve_map(_uri(origin_repo), cache=cache, refresh=True)
        assert resolved.lanelet2_path.read_text() == _OSM
        pinned = pin_source(_uri(origin_repo), cache=cache, refresh=True)
        assert MapSource.parse(pinned).ref == _head(origin_repo)
        assert "lfs" not in calls

    def test_pointers_without_git_lfs_say_to_install_it(
        self,
        tmp_path: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        repo = tmp_path / "lfs"
        (repo / "maps" / "T").mkdir(parents=True)
        (repo / "maps" / "T" / "lanelet2_map.osm").write_text(
            "version https://git-lfs.github.com/spec/v1\n"
            "oid sha256:" + "0" * 64 + "\nsize 1\n"
        )
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "A map in LFS")
        monkeypatch.setenv("PATH", _git_only_path(tmp_path))

        with pytest.raises(MapCacheError, match="install git-lfs") as caught:
            resolve_map(_uri(repo, "maps/T"), cache=cache)
        assert "not a git command" not in str(caught.value)

    @pytest.mark.parametrize("directory", ["Town[1]", "T*", "T?"])
    def test_pointers_in_a_directory_with_glob_characters_are_pulled(
        self,
        tmp_path: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
        directory: str,
    ) -> None:
        """A directory name is not read as a glob: its pointers are found and
        pulled rather than reported present (#2233)."""
        repo = tmp_path / "lfs"
        (repo / "maps" / directory).mkdir(parents=True)
        (repo / "maps" / directory / "lanelet2_map.osm").write_text(
            "version https://git-lfs.github.com/spec/v1\n"
            "oid sha256:" + "0" * 64 + "\nsize 1\n"
        )
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "A map in LFS")
        monkeypatch.setenv("PATH", _git_only_path(tmp_path))

        with pytest.raises(MapCacheError, match="install git-lfs"):
            resolve_map(_uri(repo, f"maps/{directory}"), cache=cache)

    def test_a_directory_is_included_as_itself(self, tmp_path: Path) -> None:
        """git-lfs splits --include at every ',' and reads glob characters;
        a map directory's name is neither split nor a glob (#2233)."""
        from autoware_carla_scenario.maps import cache as cache_module
        from autoware_carla_scenario.maps.resolver import _include_patterns

        literal = cache_module._literal_pattern
        assert literal("maps/Town10") == "maps/Town10"
        assert literal("maps/Town[1]") == "maps/Town\\[1]"
        assert literal("a*b?c\\d") == "a\\*b\\?c\\\\d"
        assert literal("a,b") == "a?b"
        assert literal(" a b ") == "?a b?"
        patterns = _include_patterns("maps/a,b[1]")
        assert patterns[0] == "maps/a?b\\[1]/*.osm"
        include = cache_module._lfs_include(patterns)
        assert include.split(",") == list(patterns)
        assert cache_module._lfs_include(["x,y/*.osm"]) == "x?y/*.osm"
        # Read back as a glob, each pattern finds the directory itself.
        for name in ("Town[1]", "a,b", "T*", "T?", "back\\slash", " lead"):
            found = tmp_path / name
            found.mkdir()
            (found / "m.osm").write_text("real")
            (tmp_path / f"{name}x").mkdir()
            (tmp_path / f"{name}x" / "m.osm").write_text("other")
            glob = cache_module._glob_pattern(f"{literal(name)}/*.osm")
            assert found / "m.osm" in list(tmp_path.glob(glob)), (name, glob)

    def test_a_root_map_is_included_at_the_root_only(self, tmp_path: Path) -> None:
        """A map at the repository root pulls its own files, not every
        repository file of the same kind: an unanchored ``*.osm`` matches at
        any depth for git-lfs, so the patterns are anchored with ``/`` and
        read back the same way (#3486)."""
        from autoware_carla_scenario.maps import cache as cache_module
        from autoware_carla_scenario.maps.resolver import _include_patterns

        patterns = _include_patterns("")
        assert patterns == ("/*.osm", "/*.xodr", "/*.yaml", "/*.yml")
        (tmp_path / "root.osm").write_text("real")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "deep.osm").write_text(
            "version https://git-lfs.github.com/spec/v1\n"
            "oid sha256:" + "0" * 64 + "\nsize 1\n"
        )
        assert cache_module.GitMapCache._content_present(tmp_path, patterns)
        (tmp_path / "root.osm").write_text(
            "version https://git-lfs.github.com/spec/v1\n"
            "oid sha256:" + "0" * 64 + "\nsize 1\n"
        )
        assert not cache_module.GitMapCache._content_present(tmp_path, patterns)

    @pytest.mark.skipif(shutil.which("git-lfs") is None, reason="needs git-lfs")
    def test_a_root_map_pulls_only_its_own_files(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        """Only the root map's files leave LFS, not another map's in a
        subdirectory (#3486)."""
        repo = tmp_path / "remote"
        (repo / "sub" / "T").mkdir(parents=True)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "lfs", "install", "--local")
        _git(repo, "lfs", "track", "*.osm", "*.yaml")
        projector = "projector_type: Local\n"
        for directory in (repo, repo / "sub" / "T"):
            (directory / "lanelet2_map.osm").write_text(_OSM)
            (directory / "map_projector_info.yaml").write_text(projector)
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "Two maps in LFS")

        resolved = resolve_map(_uri(repo, ""), cache=cache)
        assert resolved.lanelet2_path.read_text() == _OSM
        assert resolved.projector_info_path is not None
        assert resolved.projector_info_path.read_text() == projector
        nested = resolved.directory / "sub" / "T"
        for name in ("lanelet2_map.osm", "map_projector_info.yaml"):
            assert is_lfs_pointer(nested / name), name

    def test_a_git_error_names_gits_own_line(self) -> None:
        from autoware_carla_scenario.maps.cache import _git_error_line

        assert (
            _git_error_line(
                "remote: Enumerating objects\n"
                "fatal: couldn't find remote ref nope\n"
                "hint: something\n"
            )
            == "fatal: couldn't find remote ref nope"
        )
        assert _git_error_line("first\nerror: it broke\nlast\n") == "error: it broke"
        assert _git_error_line("first\n\tlast\n\n") == "last"
        assert _git_error_line("") == "no output"


class TestCredentials:
    """A token in a source URL is used, and never written down or logged."""

    _SECRET = "s3cr3t-T0KEN"

    @pytest.fixture
    def token_uri(self, origin_repo: Path, tmp_path: Path, monkeypatch: Any) -> str:
        """An https URL with a token that git rewrites to the local origin."""
        remote = f"https://oauth2:{self._SECRET}@maps.example.invalid/o/maps"
        config = tmp_path / "gitconfig"
        config.write_text(f'[url "file://{origin_repo}"]\n\tinsteadOf = {remote}\n')
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
        return f"git+{remote}@main#autoware_maps/TownA"

    def test_no_token_in_logs_metadata_or_errors(
        self,
        token_uri: str,
        cache: GitMapCache,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.DEBUG, logger="autoware_carla_scenario")
        resolved = resolve_map(token_uri, cache=cache)
        assert resolved.lanelet2_path.read_text() == _OSM
        resolve_map(token_uri, cache=cache, refresh=True)
        assert list_maps(token_uri, cache=cache)

        errors: list[str] = []
        for bad in (
            token_uri.replace("#autoware_maps/TownA", "#autoware_maps/Nowhere"),
            token_uri.replace("@main", "@no-such-branch"),
            token_uri.replace("@main", "@abcd"),
            token_uri.replace("@main", "@"),
        ):
            with pytest.raises(
                (MapCacheError, MapResolutionError, MapSourceError)
            ) as e:
                resolve_map(bad, cache=cache)
            errors.append(str(e.value))

        assert caplog.text
        assert self._SECRET not in caplog.text
        assert all(self._SECRET not in error for error in errors), errors
        assert any("oauth2:***@maps.example.invalid" in error for error in errors)
        written = list(cache.root.rglob("meta.json")) + list(
            cache.root.rglob("*.tip.json")
        )
        assert written
        for path in written:
            text = path.read_text(encoding="utf-8")
            assert self._SECRET not in text
            assert "oauth2:***@maps.example.invalid" in text

    def test_the_entry_is_keyed_without_the_password(
        self, token_uri: str, cache: GitMapCache
    ) -> None:
        source = MapSource.parse(token_uri)
        other_token = MapSource.parse(token_uri.replace(self._SECRET, "rotated"))
        assert cache.entry_dir(source) == cache.entry_dir(other_token)
        assert cache.derived_dir(source) == cache.derived_dir(other_token)
        assert self._SECRET not in str(cache.entry_dir(source))

    def test_a_url_without_credentials_keeps_its_entry(
        self, cache: GitMapCache
    ) -> None:
        """Entries cached before the key dropped passwords are still found.

        Not an http(s) user name with no password: that is how a token is
        passed, and is dropped from the key (#2541).
        """
        for url in ("https://example.com/o/maps", "ssh://git@example.com/o/maps"):
            source = MapSource(repo_url=url, ref="main", path="m")
            digest = hashlib.sha256(f"{url}\nmain".encode()).hexdigest()[:10]
            assert cache.entry_dir(source).name == f"maps-main-{digest}"
            derived = hashlib.sha256(url.encode()).hexdigest()[:10]
            assert cache.derived_dir(source).parent.name == f"maps-{derived}"

    @pytest.mark.parametrize(
        ("url", "redacted"),
        [
            ("https://oauth2:TOKEN@host/o/r", "https://oauth2:***@host/o/r"),
            ("https://TOKEN@github.com/o/r", "https://***@github.com/o/r"),
            ("git+https://u:p@h/o/r@main#m", "git+https://u:***@h/o/r@main#m"),
            ("ssh://git@host/o/r", "ssh://git@host/o/r"),
            ("ssh://git:pw@host/o/r", "ssh://git:***@host/o/r"),
            ("git@github.com:o/r.git", "git@github.com:o/r.git"),
            ("https://host/o/a@v1", "https://host/o/a@v1"),
            ("file:///srv/maps@main#T", "file:///srv/maps@main#T"),
            (
                "fatal: unable to access 'https://u:p@h/o/r/': 403",
                "fatal: unable to access 'https://u:***@h/o/r/': 403",
            ),
            # Letters glued before the scheme: a repr()'s escape or a word
            # (#4038).
            ("clone\\thttps://TOKEN@h/o/r", "clone\\thttps://***@h/o/r"),
            ("a\\ngit+https://TOKEN@h/o/r", "a\\ngit+https://***@h/o/r"),
            ("bazhttps://TOKEN@h/o/r", "bazhttps://***@h/o/r"),
            ("x2HTTP://TOKEN@h/o/r", "x2HTTP://***@h/o/r"),
            ("\\tftps://TOKEN@h/o/r", "\\tftps://***@h/o/r"),
            ("\\thttps://u:pw@h/o/r", "\\thttps://u:***@h/o/r"),
            ("sftp://git@h/o/r", "sftp://git@h/o/r"),
            ("\\tssh://git@h/o/r", "\\tssh://git@h/o/r"),
            # A password holding a raw `/` or `://` (#4042).
            ("https://u:SEC://x@h/o", "https://u:***@h/o"),
            ("https://u:p/q@h/o", "https://u:***@h/o"),
            ("https://:p/q@h/o", "https://:***@h/o"),
            ("git+https://u:a/b@h/o/r@main#m", "git+https://u:***@h/o/r@main#m"),
            ("'https://u:p/q@h/o'", "'https://u:***@h/o'"),
            # A port, an IPv6 host, a path with an `@`: kept (#4042).
            ("https://host:8080/path@v2", "https://host:8080/path@v2"),
            ("https://h:80/o/r@main#m", "https://h:80/o/r@main#m"),
            ("https://[::1]/a:b@c", "https://[::1]/a:b@c"),
            ("https://[::1]:80/o/r@main", "https://[::1]:80/o/r@main"),
            ("https://h/u:me@example.com", "https://h/u:me@example.com"),
            ("http://h:8080,https://g/o/r@main", "http://h:8080,https://g/o/r@main"),
            ("http://h:https://g/o/r@main", "http://h:https://g/o/r@main"),
            # A template in the host or the port: kept (#4042).
            (
                "git+https://${oc.env:MAP_MIRROR,huggingface.co}/datasets/A/B@main#m",
                "git+https://${oc.env:MAP_MIRROR,huggingface.co}/datasets/A/B@main#m",
            ),
            ("http://localhost:${PORT}/api/u@x", "http://localhost:${PORT}/api/u@x"),
            ("http://h:{port}/o/r@main", "http://h:{port}/o/r@main"),
            ("http://h:$PORT/o/r@main", "http://h:$PORT/o/r@main"),
            ("https://h:p/q x@y", "https://h:p/q x@y"),
        ],
    )
    def test_redacted_url(self, url: str, redacted: str) -> None:
        from autoware_carla_scenario.maps.source import redacted_url

        assert redacted_url(url) == redacted

    def test_url_without_password(self) -> None:
        from autoware_carla_scenario.maps.source import url_without_password

        assert url_without_password("https://u:p@h/o/r") == "https://u@h/o/r"
        assert url_without_password("https://u@h/o/r") == "https://u@h/o/r"
        assert url_without_password("https://h/o/r") == "https://h/o/r"
        # What redacting reads past a `/` keys the entry it always did (#4042).
        assert url_without_password("https://u:p/q@h/o") == "https://u:p/q@h/o"

    def test_a_source_error_redacts_the_uri(self) -> None:
        with pytest.raises(MapSourceError) as caught:
            MapSource.parse("https://oauth2:TOKEN@example.com/o/r@")
        assert "TOKEN" not in str(caught.value)


class TestPageAnchors:
    """The ``#...`` of a pasted browser URL is the page's, not a path."""

    @pytest.mark.parametrize(
        ("uri", "path"),
        [
            (
                "https://github.com/o/n/blob/main/maps/town/lanelet2_map.osm#L10",
                "maps/town/lanelet2_map.osm",
            ),
            (
                "https://github.com/o/n/blob/main/maps/town/lanelet2_map.osm"
                "#L10-L20",
                "maps/town/lanelet2_map.osm",
            ),
            ("https://github.com/o/n/tree/main/maps/town#readme", "maps/town"),
            ("https://github.com/o/n/tree/main#maps", ""),
            ("https://github.com/o/n#readme", ""),
            ("https://github.com/o/n#readme-ov-file", ""),
            ("https://github.com/o/n#L3", ""),
            ("https://github.com/o/n#user-content-maps", ""),
            ("https://huggingface.co/datasets/o/n/tree/main/m#x", "m"),
            # A path, not an anchor: kept.
            ("https://example.com/maps.git#town", "town"),
            ("https://github.com/o/n@main#maps/T", "maps/T"),
            # Written as a source: the path is what was written.
            ("git+https://github.com/o/n#readme", "readme"),
            ("git+https://github.com/o/n@main#L10", "L10"),
            ("file:///srv/maps@main#readme", "readme"),
        ],
    )
    def test_the_path(self, uri: str, path: str) -> None:
        assert MapSource.parse(uri).path == path


class TestPageQueries:
    """The ``?...`` of a pasted http(s) URL is the page's: git cannot clone it
    (#3971)."""

    @pytest.mark.parametrize(
        "uri",
        [
            "https://github.com/o/n?tab=readme-ov-file",
            "https://github.com/o/n/?tab=readme-ov-file",
            "https://github.com/o/n?tab=readme-ov-file#readme-ov-file",
            "git+https://github.com/o/n?tab=readme-ov-file",
            "https://github.com/o/n?",
        ],
    )
    def test_a_repository_url_drops_its_query(self, uri: str) -> None:
        from autoware_carla_scenario.maps.source import url_cache_key

        source = MapSource.parse(uri)
        plain = MapSource.parse("https://github.com/o/n")
        assert source == plain
        assert source.repo_url == "https://github.com/o/n"
        assert url_cache_key(source.repo_url) == url_cache_key(plain.repo_url)

    def test_with_a_ref_and_a_path(self) -> None:
        source = MapSource.parse("https://github.com/o/n?tab=readme-ov-file@v1#maps/T")
        assert source == MapSource(
            repo_url="https://github.com/o/n", ref="v1", path="maps/T"
        )

    def test_with_credentials(self) -> None:
        from autoware_carla_scenario.maps.source import url_cache_key

        source = MapSource.parse("https://TOKEN@github.com/o/n?tab=readme-ov-file")
        assert source.repo_url == "https://TOKEN@github.com/o/n"
        assert url_cache_key(source.repo_url) == "https://github.com/o/n"

    @pytest.mark.parametrize(
        ("uri", "expected"),
        [
            (
                "https://github.com/o/n/tree/main/maps/T?plain=1",
                MapSource(repo_url="https://github.com/o/n", ref="main", path="maps/T"),
            ),
            (
                "https://gitlab.com/g/s/n/-/tree/main/maps/T?ref_type=heads",
                MapSource(
                    repo_url="https://gitlab.com/g/s/n", ref="main", path="maps/T"
                ),
            ),
            (
                "https://huggingface.co/datasets/o/n/tree/main/m?x=1",
                MapSource(
                    repo_url="https://huggingface.co/datasets/o/n",
                    ref="main",
                    path="m",
                ),
            ),
        ],
    )
    def test_a_web_view_with_a_query(self, uri: str, expected: MapSource) -> None:
        assert MapSource.parse(uri) == expected

    @pytest.mark.parametrize(
        "uri",
        [
            # Not a page: what was written reaches git as written.
            "ssh://git@example.com/o/n?x=1",
            "file:///srv/maps?x",
        ],
    )
    def test_other_schemes_keep_it(self, uri: str) -> None:
        assert MapSource.parse(uri).repo_url == uri


class TestListMapsOfAFile:
    def test_a_source_naming_an_osm_lists_its_directory(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        entries = list_maps(
            _uri(origin_repo, "autoware_maps/TownA/lanelet2_map.osm"), cache=cache
        )
        assert [entry.path for entry in entries] == ["autoware_maps/TownA"]
        entries = list_maps(_uri(origin_repo, "autoware_maps"), cache=cache)
        assert [entry.path for entry in entries] == [
            "autoware_maps/TownA",
            "autoware_maps/TownB",
        ]


# ---------------------------------------------------------------------------
# Review follow-ups (#2058, #2059)
# ---------------------------------------------------------------------------


class TestReviewFollowUps:
    def test_an_abbreviation_is_expanded_once(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A sweep over ``@<abbreviation>`` fetches the remote's commits once."""
        head = _head(origin_repo)
        expansions: list[str] = []
        original = GitMapCache._expand_commit

        def _counted(self: GitMapCache, source: MapSource) -> str:
            expansions.append(source.ref)
            return original(self, source)

        monkeypatch.setattr(GitMapCache, "_expand_commit", _counted)
        uri = _uri(origin_repo, ref=head[:7])
        for _ in range(3):
            assert resolve_map(uri, cache=cache).commit == head
        assert expansions == [head[:7]]

    def test_a_branch_spelled_like_a_hash_still_moves(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """Its note is a branch's, not an expansion, so it is asked again."""
        _git(origin_repo, "branch", "cafe")
        first = resolve_map(_uri(origin_repo, ref="cafe"), cache=cache).commit
        (origin_repo / "autoware_maps" / "TownA" / "lanelet2_map.osm").write_text(
            _OSM.replace('lat="0.0"', 'lat="3.0"')
        )
        _git(origin_repo, "commit", "--quiet", "-am", "Move")
        _git(origin_repo, "branch", "-f", "cafe", "main")
        second = resolve_map(_uri(origin_repo, ref="cafe"), cache=cache).commit
        assert second != first and second == _head(origin_repo)

    def test_no_git_command_needs_cone_mode_options(
        self, origin_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``--no-cone`` is git 2.35's; Ubuntu 22.04 ships 2.34."""
        seen: list[tuple[str, ...]] = []
        original = GitMapCache._git

        def _spy(self: Any, cwd: Any, *args: str, **kwargs: Any) -> str:
            seen.append(args)
            return str(original(self, cwd, *args, **kwargs))

        monkeypatch.setattr(GitMapCache, "_git", _spy)
        list_maps(f"git+file://{origin_repo}", cache=cache)
        list_maps(f"git+file://{origin_repo}@main", cache=cache)
        town_a = resolve_map(_uri(origin_repo, "autoware_maps/TownA"), cache=cache)
        town_b = resolve_map(_uri(origin_repo, "autoware_maps/TownB"), cache=cache)
        unpinned = resolve_map(
            f"git+file://{origin_repo}#autoware_maps/TownB", cache=cache
        )

        assert not [args for args in seen if "--no-cone" in args or "set" in args]
        assert town_a.lanelet2_path.read_text() == _OSM
        assert town_b.lanelet2_path.read_text() == _OSM
        assert unpinned.lanelet2_path.read_text() == _OSM
        # Nothing but what was asked for is checked out.
        assert not (town_a.directory.parent.parent / "docs").exists()

    def test_an_entry_an_older_version_left_gains_its_directories(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """Fully checked out, not sparse: made sparse, then added to."""
        list_maps(f"git+file://{origin_repo}@main", cache=cache)
        listed = cache.peek(MapSource.parse(_uri(origin_repo, ref=_head(origin_repo))))
        assert listed is not None
        _git(listed.worktree, "sparse-checkout", "disable")
        assert (listed.worktree / "docs" / "README.md").is_file()

        town_a = resolve_map(_uri(origin_repo, "autoware_maps/TownA"), cache=cache)
        town_b = resolve_map(_uri(origin_repo, "autoware_maps/TownB"), cache=cache)
        assert town_a.lanelet2_path.read_text() == _OSM
        assert town_b.lanelet2_path.read_text() == _OSM
        assert not (listed.worktree / "docs").exists()

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
    def test_a_forked_child_does_not_keep_the_entry_locked(
        self, tmp_path: Path
    ) -> None:
        import fcntl
        import time
        import warnings

        from autoware_carla_scenario.maps.cache import _EntryLock

        entry = tmp_path / ".repos" / "entry"
        forked, ready = os.pipe()
        with _EntryLock(entry):
            with warnings.catch_warnings():
                # Python 3.12+ warns about forking a process with threads.
                warnings.simplefilter("ignore", DeprecationWarning)
                child = os.fork()
            if child == 0:  # pragma: no cover -- the child
                # Past fork(): the child's at-fork handlers have run.
                os.write(ready, b"x")
                time.sleep(10)
                os._exit(0)
        os.close(ready)
        try:
            assert os.read(forked, 1) == b"x"
            fd = os.open(str(tmp_path / ".repos" / "entry.lock"), os.O_RDWR)
            try:
                # Fails with BlockingIOError while the child shares the lock.
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
        finally:
            os.close(forked)
            os.kill(child, 9)
            os.waitpid(child, 0)

    def test_the_lock_file_is_not_inherited_by_what_is_executed(
        self, tmp_path: Path
    ) -> None:
        from autoware_carla_scenario.maps.cache import _EntryLock, _HELD_LOCK_FDS

        with _EntryLock(tmp_path / ".repos" / "entry"):
            [fd] = list(_HELD_LOCK_FDS)
            assert not os.get_inheritable(fd)
        assert not _HELD_LOCK_FDS

    def test_an_empty_record_turns_the_shortcut_off(
        self, origin_repo: Path, cache: GitMapCache, caplog: pytest.LogCaptureFixture
    ) -> None:
        directory = cache.root / "autoware_maps" / "TownA"
        directory.mkdir(parents=True)
        (directory / "lanelet2_map.osm").write_text(_OSM)
        (cache.root / ".provisioned_from").write_text("# nothing unpacked here\n")
        dataset = (
            "https://huggingface.co/datasets/AutowareFoundation/carla-ue5-maps"
            "#autoware_maps/TownA"
        )
        caplog.set_level(logging.INFO, logger="autoware_carla_scenario")

        assert cache.provisioned(MapSource.parse(dataset)) is None
        assert "not listed as unpacked" in caplog.text
        assert ".provisioned_from" in caplog.text

    def test_a_sources_repr_hides_its_token(self) -> None:
        source = MapSource.parse("https://oauth2:TOKEN@example.com/o/r@main#m")
        assert "TOKEN" not in repr(source)
        assert repr(source) == (
            "MapSource(repo_url='https://oauth2:***@example.com/o/r', "
            "ref='main', path='m')"
        )
        assert repr(MapSource.parse("https://example.com/o/r")) == (
            "MapSource(repo_url='https://example.com/o/r', ref='', path='')"
        )


class TestSecondReviewFollowUps:
    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
    def test_a_child_forked_while_a_thread_holds_an_entry_can_take_it(
        self, tmp_path: Path
    ) -> None:
        import signal
        import threading
        import warnings

        from autoware_carla_scenario.maps.cache import _EntryLock

        entry = tmp_path / ".repos" / "entry"
        held, done = threading.Event(), threading.Event()

        def _hold() -> None:
            with _EntryLock(entry):
                held.set()
                done.wait(30)

        thread = threading.Thread(target=_hold)
        thread.start()
        try:
            assert held.wait(30)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                child = os.fork()
            if child == 0:  # pragma: no cover -- the child
                # Killed by the alarm if it waits on the parent's thread.
                signal.alarm(10)
                with _EntryLock(entry):
                    pass
                os._exit(0)
            # The parent's thread lets go, as the repro's does; the child then
            # takes the lock file after it, and its own fresh thread lock.
            done.set()
            _, status = os.waitpid(child, 0)
        finally:
            done.set()
            thread.join(30)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0

    def test_a_timed_out_git_does_not_chain_its_command_line(
        self, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import traceback

        from autoware_carla_scenario.maps import cache as cache_module

        url = "https://oauth2:TOKEN@example.invalid/o/r"

        def _hang(args: list[str], **kwargs: Any) -> Any:
            raise subprocess.TimeoutExpired(args, kwargs.get("timeout") or 1.0)

        monkeypatch.setattr(cache_module.subprocess, "run", _hang)
        with pytest.raises(MapCacheError, match="timed out") as caught:
            cache._git(None, "ls-remote", "--", url, "main")
        assert caught.value.__cause__ is None
        assert caught.value.__suppress_context__
        shown = "".join(traceback.format_exception(caught.value))
        assert "TOKEN" not in shown

    def test_a_linked_worktree_does_not_stop_a_sparse_checkout(
        self, origin_repo: Path, tmp_path: Path, cache: GitMapCache
    ) -> None:
        _git(origin_repo, "worktree", "add", "--quiet", str(tmp_path / "linked"))
        cache._sparse_nothing(origin_repo)
        value = subprocess.run(
            ["git", "config", "--bool", "core.sparseCheckout"],
            cwd=str(origin_repo),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert value == "true"

    def test_a_directory_does_not_bring_its_namesakes_deeper_down(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = tmp_path / "nested"
        for directory in ("TownA", "archive/TownA", "maps/TownA"):
            (repo / directory).mkdir(parents=True)
            (repo / directory / "lanelet2_map.osm").write_text(_OSM)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "Namesakes")

        resolved = resolve_map(_uri(repo, "TownA"), cache=cache)
        worktree = resolved.directory.parent
        assert resolved.lanelet2_path.read_text() == _OSM
        assert not (worktree / "archive").exists()
        assert not (worktree / "maps").exists()

    def test_an_entry_with_unanchored_patterns_still_grows(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """What an older version wrote is kept, and added to."""
        town_a = resolve_map(_uri(origin_repo, "autoware_maps/TownA"), cache=cache)
        listed = cache.peek(MapSource.parse(_uri(origin_repo, ref=town_a.commit)))
        assert listed is not None
        patterns = listed.worktree / ".git" / "info" / "sparse-checkout"
        assert patterns.read_text().split() == ["/autoware_maps/TownA"]
        patterns.write_text("autoware_maps/TownA\n")

        town_b = resolve_map(_uri(origin_repo, "autoware_maps/TownB"), cache=cache)
        assert town_a.lanelet2_path.read_text() == _OSM
        assert town_b.lanelet2_path.read_text() == _OSM
        assert patterns.read_text().split() == [
            "autoware_maps/TownA",
            "/autoware_maps/TownB",
        ]

    @pytest.mark.parametrize(
        ("path", "pattern"),
        [
            ("", "/*"),
            ("Town10HD_Opt", "/Town10HD_Opt"),
            ("maps/T", "/maps/T"),
            ("!odd", "/!odd"),
            ("#odd", "/#odd"),
            ("a*b?c[d]", "/a\\*b\\?c\\[d]"),
            ("back\\slash", "/back\\\\slash"),
            ("trailing ", "/trailing\\ "),
        ],
    )
    def test_sparse_pattern(self, path: str, pattern: str) -> None:
        from autoware_carla_scenario.maps.cache import _sparse_pattern

        assert _sparse_pattern(path) == pattern


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fcntl (POSIX)")
class TestLockFile:
    """What ``_lock_file`` opens, and what it does when it cannot lock."""

    def _flock_raising(
        self, monkeypatch: pytest.MonkeyPatch, *errors: BaseException
    ) -> list[int]:
        """Make ``fcntl.flock`` raise *errors* in turn (then lock); its calls."""
        import fcntl

        operations: list[int] = []
        pending = list(errors)

        def _flock(fd: int, operation: int) -> None:
            operations.append(operation)
            if pending:
                raise pending.pop(0)

        monkeypatch.setattr(fcntl, "flock", _flock)
        return operations

    def test_it_opens_read_write_created_close_on_exec_mode_644(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.maps import cache as cache_module

        opened: list[tuple[Any, ...]] = []
        real_open = os.open

        def _open(path: Any, flags: int, mode: int = 0o777) -> int:
            opened.append((path, flags, mode))
            return real_open(path, flags, mode)

        monkeypatch.setattr(cache_module.os, "open", _open)
        old = os.umask(0)
        try:
            path = tmp_path / "new" / "entry.lock"
            fd = cache_module._lock_file(path)
        finally:
            os.umask(old)
        try:
            assert fd >= 0
            assert cache_module._HELD_LOCK_FDS[fd] == 1
            assert opened == [(str(path), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)]
            assert path.stat().st_mode & 0o777 == 0o644
        finally:
            cache_module._HELD_LOCK_FDS.pop(fd, 0)
            os.close(fd)

    def test_it_takes_the_lock_without_waiting_when_it_is_free(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import fcntl

        from autoware_carla_scenario.maps import cache as cache_module

        operations = self._flock_raising(monkeypatch)
        caplog.set_level(logging.INFO, logger="autoware_carla_scenario")
        fd = cache_module._lock_file(tmp_path / "entry.lock")
        try:
            assert operations == [fcntl.LOCK_EX | fcntl.LOCK_NB]
            assert "Waiting" not in caplog.text
        finally:
            cache_module._HELD_LOCK_FDS.pop(fd, 0)
            os.close(fd)

    def test_it_waits_when_another_process_holds_it(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import fcntl

        from autoware_carla_scenario.maps import cache as cache_module

        operations = self._flock_raising(monkeypatch, BlockingIOError())
        caplog.set_level(logging.INFO, logger="autoware_carla_scenario")
        path = tmp_path / "entry.lock"
        fd = cache_module._lock_file(path)
        try:
            assert fd >= 0
            assert operations == [fcntl.LOCK_EX | fcntl.LOCK_NB, fcntl.LOCK_EX]
            assert f"Waiting for another process to finish with {path}" in (caplog.text)
            assert cache_module._HELD_LOCK_FDS[fd] == 1
        finally:
            cache_module._HELD_LOCK_FDS.pop(fd, 0)
            os.close(fd)

    @pytest.mark.parametrize("waiting", [False, True], ids=["at-once", "waiting"])
    def test_a_flock_error_closes_the_file_and_goes_on_unlocked(
        self,
        waiting: bool,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from autoware_carla_scenario.maps import cache as cache_module

        errors: list[BaseException] = [OSError(errno.ENOLCK, "no locks")]
        if waiting:
            errors.insert(0, BlockingIOError())
        self._flock_raising(monkeypatch, *errors)
        closed: list[int] = []
        real_close = os.close

        def _close(fd: int) -> None:
            closed.append(fd)
            real_close(fd)

        monkeypatch.setattr(cache_module.os, "close", _close)
        held = dict(cache_module._HELD_LOCK_FDS)
        path = tmp_path / "entry.lock"
        assert cache_module._lock_file(path) == -1
        assert len(closed) == 1
        assert cache_module._HELD_LOCK_FDS == held
        assert f"beside {path} without its lock" in caplog.text
        assert "no locks" in caplog.text

    @pytest.mark.parametrize(
        "error", [KeyboardInterrupt(), RuntimeError("boom")], ids=["interrupt", "bug"]
    )
    def test_any_other_flock_error_closes_the_file_and_is_raised(
        self,
        error: BaseException,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from autoware_carla_scenario.maps import cache as cache_module

        self._flock_raising(monkeypatch, BlockingIOError(), error)
        closed: list[int] = []
        real_close = os.close

        def _close(fd: int) -> None:
            closed.append(fd)
            real_close(fd)

        monkeypatch.setattr(cache_module.os, "close", _close)
        held = dict(cache_module._HELD_LOCK_FDS)
        with pytest.raises(type(error)) as raised:
            cache_module._lock_file(tmp_path / "entry.lock")
        assert raised.value is error
        assert len(closed) == 1
        assert cache_module._HELD_LOCK_FDS == held
        assert "without its lock" not in caplog.text

    def test_a_file_it_cannot_open_goes_on_unlocked(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from autoware_carla_scenario.maps import cache as cache_module

        def _open(*args: Any) -> int:
            raise PermissionError(errno.EACCES, "denied")

        monkeypatch.setattr(cache_module.os, "open", _open)
        held = dict(cache_module._HELD_LOCK_FDS)
        path = tmp_path / "entry.lock"
        assert cache_module._lock_file(path) == -1
        assert cache_module._HELD_LOCK_FDS == held
        assert f"beside {path} without its lock" in caplog.text
        assert "denied" in caplog.text

    def test_a_directory_it_cannot_make_goes_on_unlocked(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from autoware_carla_scenario.maps import cache as cache_module

        (tmp_path / "file").write_text("")
        path = tmp_path / "file" / "entry.lock"
        assert cache_module._lock_file(path) == -1
        assert f"beside {path} without its lock" in caplog.text

    def test_it_warns_once_per_lock_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from autoware_carla_scenario.maps import cache as cache_module

        self._flock_raising(monkeypatch, OSError("a"), OSError("b"))
        path = tmp_path / "entry.lock"
        assert cache_module._lock_file(path) == -1
        assert cache_module._lock_file(path) == -1
        assert caplog.text.count("without its lock") == 1

    def test_without_fcntl_nothing_is_locked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys

        from autoware_carla_scenario.maps import cache as cache_module

        monkeypatch.setitem(sys.modules, "fcntl", None)
        # Where there is no fcntl (Windows), os may have no O_CLOEXEC either:
        # it is not read before the import has succeeded.
        monkeypatch.delattr(os, "O_CLOEXEC", raising=False)
        path = tmp_path / "entry.lock"
        assert cache_module._lock_file(path) == -1
        assert not path.exists()


class TestMapsScanFollowUps:
    """The periodic scan of ``maps/`` (#2541)."""

    def test_a_tip_note_it_cannot_write_still_resolves_the_cached_map(
        self,
        origin_repo: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from autoware_carla_scenario.maps import cache as cache_module

        first = resolve_map(_uri(origin_repo), cache=cache)
        # A note that already names the commit is not written again (#2792).
        cache.tip_file(MapSource.parse(_uri(origin_repo))).unlink()
        write = cache_module._write_atomically

        def _refuse(path: Path, text: str) -> None:
            if path.name.endswith(cache_module.TIP_SUFFIX):
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            write(path, text)

        monkeypatch.setattr(cache_module, "_write_atomically", _refuse)
        again = resolve_map(_uri(origin_repo), cache=cache)
        assert again.commit == first.commit
        assert again.lanelet2_path == first.lanelet2_path
        assert "Could not record which commit main" in caplog.text
        assert "Permission denied" in caplog.text

    def test_an_entry_without_a_repository_is_replaced(
        self,
        origin_repo: Path,
        cache: GitMapCache,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import shutil

        first = resolve_map(_uri(origin_repo), cache=cache)
        entry = first.directory.parents[2]
        assert (entry / "repo" / ".git").is_dir()
        # A checkout someone removed by hand, or a clone a full disk cut short.
        shutil.rmtree(entry / "repo")
        again = resolve_map(_uri(origin_repo), cache=cache)
        assert again.lanelet2_path.read_text() == _OSM
        assert again.commit == first.commit
        assert f"Replacing the map cache entry {entry}" in caplog.text
        assert not [p for p in entry.parent.iterdir() if ".stale." in p.name]

    def test_a_clone_landing_while_the_stale_entry_is_moved_aside_is_kept(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Without the lock file (`_lock_file` returned -1), another process
        # can rename its clone into place between the look and the move.
        from autoware_carla_scenario.maps import cache as cache_module

        entry = tmp_path / "repos" / "r-main-0123456789"
        (entry / "leftover").mkdir(parents=True)
        warning = cache_module.logger.warning

        def _clone_lands(message: str, *args: object) -> None:
            warning(message, *args)
            if message.startswith("Replacing the map cache entry"):
                import shutil

                shutil.rmtree(entry)
                (entry / "repo" / ".git").mkdir(parents=True)

        monkeypatch.setattr(cache_module.logger, "warning", _clone_lands)
        cache_module._discard_stale_entry(
            entry, MapSource.parse("https://github.com/o/r@main#m")
        )
        assert (entry / "repo" / ".git").is_dir()
        assert [p.name for p in entry.parent.iterdir()] == [entry.name]

    def test_an_entry_that_cannot_be_moved_aside_is_named(
        self,
        origin_repo: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import shutil

        first = resolve_map(_uri(origin_repo), cache=cache)
        entry = first.directory.parents[2]
        shutil.rmtree(entry / "repo")
        replace = Path.replace

        def _refuse(self: Path, target: Any) -> Path:
            if self == entry:
                raise PermissionError(errno.EACCES, "Permission denied")
            return replace(self, target)

        monkeypatch.setattr(Path, "replace", _refuse)
        with pytest.raises(MapCacheError, match="holds no repository") as caught:
            resolve_map(_uri(origin_repo), cache=cache)
        assert str(entry) in str(caught.value)

    def test_a_token_as_the_user_name_keys_one_entry(self, cache: GitMapCache) -> None:
        one = MapSource.parse("https://TOK1@github.com/o/r@main#m")
        two = MapSource.parse("https://TOK2@github.com/o/r@main#m")
        bare = MapSource.parse("https://github.com/o/r@main#m")
        for source in (two, bare):
            assert cache.entry_dir(source) == cache.entry_dir(one)
            assert cache.derived_dir(source) == cache.derived_dir(one)
        assert "TOK1" not in str(cache.entry_dir(one))
        # The token is still what git is handed.
        assert one.repo_url == "https://TOK1@github.com/o/r"
        # An ssh user name is not a token: it keys the entry it always did.
        ssh = MapSource.parse("ssh://git@github.com/o/r@main#m")
        assert cache.entry_dir(ssh) != cache.entry_dir(
            MapSource.parse("ssh://github.com/o/r@main#m")
        )

    def test_url_cache_key(self) -> None:
        from autoware_carla_scenario.maps.source import url_cache_key

        assert url_cache_key("https://TOK@h/o/r") == "https://h/o/r"
        assert url_cache_key("git+https://TOK@h/o/r") == "git+https://h/o/r"
        assert url_cache_key("https://u:p@h/o/r") == "https://u@h/o/r"
        assert url_cache_key("ssh://git@h/o/r") == "ssh://git@h/o/r"
        assert url_cache_key("https://h/o/r") == "https://h/o/r"
        # The scheme as it is: what redacting reads more widely keys the
        # entry it always did (#4038).
        assert url_cache_key("bazhttps://u@h/o/r") == "bazhttps://u@h/o/r"
        assert url_cache_key("https://u:p/q@h/o") == "https://u:p/q@h/o"

    def test_url_without_credentials(self) -> None:
        """All of a token scheme's userinfo goes, whoever's token it is; an
        ssh user name stays, its password not (#4050)."""
        from autoware_carla_scenario.maps.source import url_without_credentials

        for userinfo in ("TOK", "u:p", "oauth2:PAT", "gitlab-ci-token:JOB"):
            for scheme in ("http", "https", "git+https", "ftp", "ftps"):
                assert (
                    url_without_credentials(f"{scheme}://{userinfo}@h/o/r@v#m")
                    == f"{scheme}://h/o/r@v#m"
                ), (scheme, userinfo)
        assert url_without_credentials("ssh://git@h/o/r") == "ssh://git@h/o/r"
        assert url_without_credentials("ssh://git:pw@h/o/r") == "ssh://git@h/o/r"
        assert url_without_credentials("sftp://u:pw@h/o") == "sftp://u@h/o"
        for plain in (
            "https://h/o/r@main#m",
            "git@h:o/r@v1#m",
            "/home/a/maps@x/repo#m",
            "file:///srv/repo@abc#m",
        ):
            assert url_without_credentials(plain) == plain

    @pytest.mark.parametrize(
        ("text", "redacted"),
        [
            ("https://h,https://TOKEN@g/o/r", "https://h,https://***@g/o/r"),
            ("see https://a.b;https://u:PW@g/x", "see https://a.b;https://u:***@g/x"),
            (
                repr("a https://h\thttps://u:PW@g/o/r"),
                repr("a https://h\thttps://u:***@g/o/r"),
            ),
            # A token user after a repr()'s tab: the scheme reads "thttps",
            # a token scheme as well (#4038).
            (
                repr("a https://h\thttps://TOKEN@g/o/r"),
                repr("a https://h\thttps://***@g/o/r"),
            ),
            ("https://h.https://TOKEN@g", "https://h.https://***@g"),
            ("https://h:80|ftp://TOKEN@g", "https://h:80|ftp://***@g"),
            (
                "https://u:p@[::1]:8,https://T@g,https://v:q@k/p",
                "https://u:***@[::1]:8,https://***@g,https://v:***@k/p",
            ),
            ("https://h,ssh://git@g/o/r", "https://h,ssh://git@g/o/r"),
            ("https://h,https://g/o/r", "https://h,https://g/o/r"),
        ],
    )
    def test_redacted_url_of_a_url_glued_to_the_one_before(
        self, text: str, redacted: str
    ) -> None:
        """A ``://`` inside the authority before it starts another URL, whose
        userinfo is redacted too; the hosts and paths are kept (#4040)."""
        from autoware_carla_scenario.maps.source import redacted_url

        assert redacted_url(text) == redacted

    def test_a_glued_url_keeps_the_cache_key(self) -> None:
        """Only redacting reads a glued URL: cache keys do not move (#4040)."""
        from autoware_carla_scenario.maps.source import (
            url_cache_key,
            url_without_password,
        )

        text = "https://h,https://TOKEN@g/o/r"
        assert url_cache_key(text) == text
        assert url_without_password("https://h,https://u:p@g") == (
            "https://h,https://u:p@g"
        )

    @pytest.mark.parametrize(
        ("uri", "repo_url", "ref", "path"),
        [
            (
                "https://codeberg.org/o/r/src/branch/main/maps/T",
                "https://codeberg.org/o/r",
                "main",
                "maps/T",
            ),
            (
                "https://gitea.example.com/o/r/src/tag/v1.0/maps/T/lanelet2_map.osm",
                "https://gitea.example.com/o/r",
                "v1.0",
                "maps/T/lanelet2_map.osm",
            ),
            (
                "https://codeberg.org/o/r/src/commit/" + "a" * 40,
                "https://codeberg.org/o/r",
                "a" * 40,
                "",
            ),
            (
                "https://bitbucket.org/o/r/src/main/maps/T",
                "https://bitbucket.org/o/r",
                "main",
                "maps/T",
            ),
            # Bitbucket names the ref straight after `src`, whatever it is.
            (
                "https://bitbucket.org/o/r/src/branch/maps",
                "https://bitbucket.org/o/r",
                "branch",
                "maps",
            ),
        ],
    )
    def test_a_src_page_url(self, uri: str, repo_url: str, ref: str, path: str) -> None:
        source = MapSource.parse(uri)
        assert (source.repo_url, source.ref, source.path) == (repo_url, ref, path)

    @pytest.mark.parametrize(
        ("uri", "repo_url", "ref"),
        [
            (
                "https://github.com/o/r/commit/abc1234",
                "https://github.com/o/r",
                "abc1234",
            ),
            (
                "https://github.com/o/r/commit/" + "A" * 40 + "#diff-1",
                "https://github.com/o/r",
                "a" * 40,
            ),
            (
                "https://www.github.com/o/r/commit/abc1234/",
                "https://www.github.com/o/r",
                "abc1234",
            ),
            ("https://github.com/o/r/releases/tag/v1", "https://github.com/o/r", "v1"),
            (
                "https://github.com/o/r/releases/tag/release/v1.0",
                "https://github.com/o/r",
                "release/v1.0",
            ),
            (
                "https://huggingface.co/datasets/o/r/commit/abc1234",
                "https://huggingface.co/datasets/o/r",
                "abc1234",
            ),
            (
                "https://huggingface.co/o/r/commit/abc1234",
                "https://huggingface.co/o/r",
                "abc1234",
            ),
            (
                "https://codeberg.org/o/r/commit/abc1234",
                "https://codeberg.org/o/r",
                "abc1234",
            ),
            (
                "https://codeberg.org/o/r/releases/tag/v1",
                "https://codeberg.org/o/r",
                "v1",
            ),
            (
                "https://bitbucket.org/o/r/commits/abc1234",
                "https://bitbucket.org/o/r",
                "abc1234",
            ),
            (
                "https://gitlab.com/g/r/-/commit/abc1234",
                "https://gitlab.com/g/r",
                "abc1234",
            ),
            (
                "https://gitlab.example.com/g/sub/r/-/commit/abc1234",
                "https://gitlab.example.com/g/sub/r",
                "abc1234",
            ),
            ("https://gitlab.com/g/r/-/tags/v1", "https://gitlab.com/g/r", "v1"),
            (
                "https://oauth2:TOKEN@gitlab.com/g/r/-/commit/abc1234",
                "https://oauth2:TOKEN@gitlab.com/g/r",
                "abc1234",
            ),
        ],
    )
    def test_a_revision_page_names_the_ref_at_the_root(
        self, uri: str, repo_url: str, ref: str
    ) -> None:
        """A commit's or a release's page names its ref, not a repository
        at the page's URL (#4051)."""
        source = MapSource.parse(uri)
        assert (source.repo_url, source.ref, source.path) == (repo_url, ref, "")

    @pytest.mark.parametrize(
        "uri",
        [
            "https://github.com/o/r/commits/main",
            "https://github.com/o/r/commits",
            "https://github.com/o/r/commit",
            "https://github.com/o/r/commit/abc1234/extra",
            "https://github.com/o/r/compare/main...dev",
            "https://github.com/o/r/pull/12",
            "https://github.com/o/r/issues",
            "https://github.com/o/r/releases",
            "https://github.com/o/r/releases/latest",
            "https://huggingface.co/datasets/o/r/commits/main",
            "https://huggingface.co/datasets/o/r/discussions/3",
            "https://codeberg.org/o/r/commits/branch/main",
            "https://codeberg.org/o/r/pulls/4",
            "https://bitbucket.org/o/r/commits/branch/main",
            "https://bitbucket.org/o/r/commits",
            "https://gitlab.com/g/r/-/commits/main",
            "https://gitlab.com/g/r/-/merge_requests/5",
            "https://gitlab.com/g/r/-/compare/main...dev",
            "https://gitlab.com/g/r/-/commit",
        ],
    )
    def test_a_page_naming_no_revision_is_refused(self, uri: str) -> None:
        """Rather than handed to git as a repository URL (#4051)."""
        with pytest.raises(MapSourceError, match=r"/tree/<ref>/<path>.*REPO@REF#PATH"):
            MapSource.parse(uri)

    def test_a_refused_page_redacts_its_credentials(self) -> None:
        with pytest.raises(MapSourceError) as caught:
            MapSource.parse("https://oauth2:SECRET@gitlab.com/g/r/-/commits/main")
        assert "SECRET" not in str(caught.value)

    @pytest.mark.parametrize(
        ("uri", "repo_url", "ref", "path"),
        [
            # A repository named like a page is still a repository.
            ("https://github.com/o/commit", "https://github.com/o/commit", "", ""),
            (
                "https://github.com/o/releases@v1",
                "https://github.com/o/releases",
                "v1",
                "",
            ),
            (
                "https://github.com/o/commits/tree/main/maps/T",
                "https://github.com/o/commits",
                "main",
                "maps/T",
            ),
            # A host whose pages are not known may serve a clone URL there.
            (
                "https://git.example.com/o/r/commit/abc1234",
                "https://git.example.com/o/r/commit/abc1234",
                "",
                "",
            ),
            # GitLab's other views are as before.
            (
                "https://gitlab.com/g/r/-/tree/main/maps/T",
                "https://gitlab.com/g/r",
                "main",
                "maps/T",
            ),
            (
                "https://gitlab.com/g/r/-/wikis/home",
                "https://gitlab.com/g/r/-/wikis/home",
                "",
                "",
            ),
        ],
    )
    def test_other_urls_are_unchanged(
        self, uri: str, repo_url: str, ref: str, path: str
    ) -> None:
        source = MapSource.parse(uri)
        assert (source.repo_url, source.ref, source.path) == (repo_url, ref, path)


def _root_map_repo(path: Path, *xodr: str) -> Path:
    """A repository holding one map at its root, with the ``.xodr`` *xodr*."""
    path.mkdir(parents=True)
    (path / "lanelet2_map.osm").write_text(_OSM)
    for name in xodr:
        (path / name).write_text(f"<OpenDRIVE name='{name}'/>")
    _git(path, "init", "--quiet", "--initial-branch", "main", ".")
    _git(path, "add", "-A")
    _git(path, "commit", "--quiet", "-m", "Publish the map at the root")
    return path


class TestARepositoryRootMap:
    """A map at the root of its repository is named after it (#2681).

    The root is checked out into the cache entry's ``repo`` directory, whose
    name is the cache's, not the map's: the resolver named the map ``repo``,
    asked CARLA for a map of that name and kept its OpenDRIVE as
    ``repo.xodr``, while the catalogue named it after the repository.
    """

    def test_resolve_map_names_it_after_the_repository(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = _root_map_repo(tmp_path / "town01-map")
        resolved = resolve_map(f"git+file://{repo}@main", cache=cache)
        assert resolved.directory.name == "repo"
        assert resolved.name == "town01-map"
        assert resolved.derived_xodr().name == "town01-map.xodr"
        assert [
            entry.name for entry in list_maps(f"git+file://{repo}@main", cache=cache)
        ] == [resolved.name]

    def test_the_catalogue_and_the_resolver_agree(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = _root_map_repo(tmp_path / "town01-map")
        (entry,) = list_maps(f"git+file://{repo}@main", cache=cache)
        assert entry.name == "town01-map"
        assert resolve_map(entry.source, cache=cache).name == entry.name

    def test_cached_map_names_it_after_the_repository(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = _root_map_repo(tmp_path / "town01-map")
        uri = f"git+file://{repo}@main"
        resolve_map(uri, cache=cache)
        cached = cached_map(uri, cache=cache)
        assert cached is not None
        assert cached.name == "town01-map"
        assert cached.derived_xodr().name == "town01-map.xodr"

    def test_a_source_naming_the_osm_at_the_root(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = _root_map_repo(tmp_path / "town01-map")
        resolved = resolve_map(f"git+file://{repo}@main#lanelet2_map.osm", cache=cache)
        assert resolved.name == "town01-map"

    def test_of_several_opendrive_files_the_one_named_after_the_repository(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = _root_map_repo(tmp_path / "town01-map", "other.xodr", "town01-map.xodr")
        uri = f"git+file://{repo}@main"
        resolved = resolve_map(uri, cache=cache)
        assert resolved.xodr_path is not None
        assert resolved.xodr_path.name == "town01-map.xodr"
        assert not resolved.xodr_is_derived
        cached = cached_map(uri, cache=cache)
        assert cached is not None and cached.xodr_path == resolved.xodr_path

    def test_one_named_repo_is_not_taken_for_the_map(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = _root_map_repo(tmp_path / "town01-map", "other.xodr", "repo.xodr")
        with pytest.raises(MapResolutionError, match="none is named town01-map"):
            resolve_map(f"git+file://{repo}@main", cache=cache)

    def test_the_derived_opendrive_is_found_under_the_repository_name(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = _root_map_repo(tmp_path / "town01-map")
        uri = f"git+file://{repo}@main"
        first = resolve_map(uri, cache=cache)
        first.derived.mkdir(parents=True, exist_ok=True)
        (first.derived / "repo.xodr").write_text("<OpenDRIVE/>")
        assert resolve_map(uri, cache=cache).xodr_path is None
        first.derived_xodr().write_text("<OpenDRIVE/>")
        again = resolve_map(uri, cache=cache)
        assert again.xodr_path == first.derived / "town01-map.xodr"
        assert again.xodr_is_derived

    def test_map_paths_take_the_repository_name_and_map_name_still_wins(
        self, tmp_path: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CACHE_ROOT_ENV, str(cache.root))
        repo = _root_map_repo(tmp_path / "town01-map")
        uri = f"git+file://{repo}@main"
        assert resolve_map_paths({"source": uri}).name == "town01-map"
        named = resolve_map_paths({"source": uri, "name": "Town01"})
        assert named.name == "Town01"
        assert named.derived_xodr is not None
        assert named.derived_xodr.name == "Town01.xodr"

    def test_a_map_in_a_directory_is_still_named_after_it(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        assert resolve_map(_uri(origin_repo), cache=cache).name == "TownA"
        assert (
            resolve_map(
                _uri(origin_repo, "autoware_maps/TownA/lanelet2_map.osm"), cache=cache
            ).name
            == "TownA"
        )


_LFS_POINTER = (
    "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\n"
    "size 123\n"
)


class TestMapTipNoteScan:
    """The periodic scan of ``maps/`` (#2792)."""

    @staticmethod
    def _move_branch(repo: Path, path: str) -> None:
        """Commit a new file at *path* in *repo*, moving ``main`` on."""
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(_OSM if path.endswith(".osm") else "moved\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", f"Add {path}")

    @staticmethod
    def _offline(repo: Path) -> None:
        """Make *repo* unreachable, as a remote with no route to it is."""
        (repo / ".git").rename(repo.parent / "unreachable.git")

    # -- the branch note moves only with a checkout ---------------------------

    def test_a_clone_cut_off_after_ls_remote_keeps_the_offline_fallback(
        self,
        origin_repo: Path,
        cache: GitMapCache,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        uri = _uri(origin_repo)
        first = resolve_map(uri, cache=cache)
        self._move_branch(origin_repo, "autoware_maps/TownA/README")

        def _cut_off(self: GitMapCache, source: MapSource) -> Any:
            raise MapCacheError("git fetch failed: connection reset")

        with monkeypatch.context() as patch:
            patch.setattr(GitMapCache, "_clone", _cut_off)
            with pytest.raises(MapCacheError, match="connection reset"):
                resolve_map(uri, cache=cache)

        # The note still names the commit whose map is on disk.
        assert cache.last_tip(MapSource.parse(uri)) == first.commit
        self._offline(origin_repo)
        cached = cached_map(uri, cache=cache)
        assert cached is not None and cached.commit == first.commit
        again = resolve_map(uri, cache=cache)
        assert again.commit == first.commit
        assert again.lanelet2_path == first.lanelet2_path

    def test_a_resolve_moves_the_note_once_the_map_is_checked_out(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        uri = _uri(origin_repo)
        resolve_map(uri, cache=cache)
        self._move_branch(origin_repo, "autoware_maps/TownA/README")

        moved = resolve_map(uri, cache=cache)
        assert moved.commit == _head(origin_repo)
        assert cache.last_tip(MapSource.parse(uri)) == moved.commit
        cached = cached_map(uri, cache=cache)
        assert cached is not None and cached.commit == moved.commit

    def test_a_map_that_fails_to_resolve_does_not_move_the_note(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        uri = _uri(origin_repo)
        first = resolve_map(uri, cache=cache)
        (origin_repo / "autoware_maps" / "TownA" / "lanelet2_map.osm").unlink()
        _git(origin_repo, "add", "-A")
        _git(origin_repo, "commit", "--quiet", "-m", "Lose TownA's map")

        with pytest.raises(MapResolutionError, match="no Lanelet2"):
            resolve_map(uri, cache=cache)
        assert cache.last_tip(MapSource.parse(uri)) == first.commit

    def test_browsing_the_library_does_not_move_the_note(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        uri = _uri(origin_repo)
        first = resolve_map(uri, cache=cache)
        self._move_branch(origin_repo, "autoware_maps/TownC/lanelet2_map.osm")

        listed = list_maps(f"git+file://{origin_repo}@main", cache=cache)
        assert [entry.name for entry in listed] == ["TownA", "TownB", "TownC"]

        assert cache.last_tip(MapSource.parse(uri)) == first.commit
        cached = cached_map(uri, cache=cache)
        assert cached is not None and cached.commit == first.commit
        self._offline(origin_repo)
        assert resolve_map(uri, cache=cache).commit == first.commit
        # An offline listing still lists the commit it was last listed at.
        assert [
            entry.name
            for entry in list_maps(f"git+file://{origin_repo}@main", cache=cache)
        ] == ["TownA", "TownB", "TownC"]

    def test_an_offline_listing_takes_the_newer_of_listed_and_resolved(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        repository = f"git+file://{origin_repo}@main"
        list_maps(repository, cache=cache)
        self._move_branch(origin_repo, "autoware_maps/TownC/lanelet2_map.osm")
        resolve_map(_uri(origin_repo, "autoware_maps/TownC"), cache=cache)

        self._offline(origin_repo)
        names = [entry.name for entry in list_maps(repository, cache=cache)]
        assert names == ["TownA", "TownB", "TownC"]

    def test_an_expansion_is_noted_at_once_and_kept(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """An abbreviation still resolves offline, and a resolve does not
        turn its note into a branch's (which would ask the remote again)."""
        head = _head(origin_repo)
        source = MapSource.parse(_uri(origin_repo, ref=head[:10]))
        assert cache.at_tip(source).ref == head
        note = cache._ref_tip_file(source).read_text(encoding="utf-8")
        assert json.loads(note)["expanded"] is True

        resolve_map(source, cache=cache)
        assert json.loads(cache._ref_tip_file(source).read_text(encoding="utf-8"))[
            "expanded"
        ]
        self._offline(origin_repo)
        assert resolve_map(source, cache=cache).commit == head

    # -- git-lfs pointers other than the .osm ---------------------------------

    def test_a_pointer_opendrive_is_refused(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        (local_map / "TownL.xodr").write_text(_LFS_POINTER)
        with pytest.raises(MapResolutionError) as refused:
            resolve_directory(local_map, cache=cache)
        assert str(refused.value) == (
            f"{local_map / 'TownL.xodr'} is a git-lfs pointer, not the file's "
            "content. Run `git lfs pull` in the repository it was copied from."
        )

    def test_a_pointer_opendrive_among_several_is_refused(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        (local_map / "TownL.xodr").write_text(_LFS_POINTER)
        (local_map / "other.xodr").write_text("<OpenDRIVE/>")
        with pytest.raises(MapResolutionError, match="TownL.xodr is a git-lfs"):
            resolve_directory(local_map, cache=cache)

    def test_a_pointer_projection_descriptor_is_refused(
        self, local_map: Path, cache: GitMapCache
    ) -> None:
        from autoware_carla_scenario.maps.resolver import projector_info_path

        descriptor = local_map / "map_projector_info.yaml"
        descriptor.write_text(_LFS_POINTER)
        with pytest.raises(MapResolutionError) as refused:
            resolve_directory(local_map, cache=cache)
        assert str(refused.value) == (
            f"{descriptor} is a git-lfs pointer, not the file's content. Run "
            "`git lfs pull` in the repository it was copied from."
        )
        with pytest.raises(MapResolutionError, match="git-lfs pointer"):
            projector_info_path(local_map)

    @pytest.mark.parametrize(
        "name", ["TownA.xodr", "map_projector_info.yaml"], ids=["xodr", "projector"]
    )
    def test_cached_map_reports_a_pointer_as_not_downloaded(
        self, origin_repo: Path, cache: GitMapCache, name: str
    ) -> None:
        """As for a pointer .osm: the map is not there until it is pulled."""
        directory = cache.root / "autoware_maps" / "TownA"
        directory.mkdir(parents=True)
        (directory / "lanelet2_map.osm").write_text(_OSM)
        (directory / name).write_text(_LFS_POINTER)
        (cache.root / ".provisioned_from").write_text(f"file://{origin_repo}\n")

        assert cached_map(_uri(origin_repo), cache=cache) is None
        with pytest.raises(MapResolutionError, match="git lfs pull"):
            resolve_map(_uri(origin_repo), cache=cache)

    # -- the library flags what the resolver refuses ---------------------------

    def test_several_opendrive_files_none_named_after_the_map_are_flagged(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = _root_map_repo(tmp_path / "town01-map", "a.xodr", "b.xodr")
        (entry,) = list_maps(f"git+file://{repo}@main", cache=cache)
        assert entry.problem == (
            "Holds several OpenDRIVE files (a.xodr, b.xodr) and none is named "
            "town01-map.xodr. Keep the map's own and name it town01-map.xodr."
        )
        with pytest.raises(MapResolutionError, match="several OpenDRIVE"):
            resolve_map(entry.source, cache=cache)

    def test_several_opendrive_files_one_named_after_the_map_are_offered(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = _root_map_repo(tmp_path / "town01-map", "a.xodr", "town01-map.xodr")
        (entry,) = list_maps(f"git+file://{repo}@main", cache=cache)
        assert entry.problem == "" and entry.has_xodr
        resolved = resolve_map(entry.source, cache=cache)
        assert resolved.xodr_path is not None
        assert resolved.xodr_path.name == "town01-map.xodr"

    # -- the note is per map directory ----------------------------------------

    @staticmethod
    def _filtering_remote(origin_repo: Path) -> None:
        """Serve partial clones over file:// as GitHub does: ``--filter=blob:
        none`` is honoured, so a blob not checked out is not on disk."""
        _git(origin_repo, "config", "uploadpack.allowfilter", "true")

    def test_another_map_of_a_moved_branch_does_not_move_this_ones_note(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        self._filtering_remote(origin_repo)
        town_a, town_b = _uri(origin_repo), _uri(origin_repo, "autoware_maps/TownB")
        first = resolve_map(town_a, cache=cache)
        # Both maps change, so TownA's blob at the new commit is one the
        # checkout of TownB alone never fetches.
        for town in ("TownA", "TownB"):
            path = origin_repo / "autoware_maps" / town / "lanelet2_map.osm"
            path.write_text(_OSM + f"<!-- {town} moved -->\n")
        _git(origin_repo, "commit", "--quiet", "-am", "Move both maps")
        moved = resolve_map(town_b, cache=cache)
        assert moved.commit != first.commit

        assert cache.last_tip(MapSource.parse(town_a)) == first.commit
        assert cache.last_tip(MapSource.parse(town_b)) == moved.commit
        self._offline(origin_repo)
        cached = cached_map(town_a, cache=cache)
        assert cached is not None and cached.commit == first.commit
        assert resolve_map(town_a, cache=cache).commit == first.commit
        assert resolve_map(town_b, cache=cache).commit == moved.commit

    def test_an_old_per_ref_note_is_read_where_its_map_is_checked_out(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """A cache an older version wrote: one note per ref."""
        uri = _uri(origin_repo)
        source = MapSource.parse(uri)
        first = resolve_map(uri, cache=cache)
        cache.tip_file(source).rename(cache._ref_tip_file(source))

        assert cache.last_tip(source) == first.commit
        self._offline(origin_repo)
        cached = cached_map(uri, cache=cache)
        assert cached is not None and cached.commit == first.commit
        assert resolve_map(uri, cache=cache).commit == first.commit

    def test_an_old_per_ref_note_naming_a_commit_without_the_map_is_ignored(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        """An older version noted the branch before cloning, and for any map:
        a commit whose entry lacks this map is not where it is."""
        uri = _uri(origin_repo)
        source = MapSource.parse(uri)
        resolve_map(_uri(origin_repo, "autoware_maps/TownB"), cache=cache)
        cache.tip_file(source.with_path("autoware_maps/TownB")).rename(
            cache._ref_tip_file(source)
        )
        assert cache.last_tip(source) == ""
        assert cached_map(uri, cache=cache) is None
        # Online, the next resolve recovers and writes the map's own note.
        resolved = resolve_map(uri, cache=cache)
        assert cache.last_tip(source) == resolved.commit

    def test_a_resolve_alone_lets_the_repository_be_listed_offline(
        self, origin_repo: Path, cache: GitMapCache
    ) -> None:
        resolve_map(_uri(origin_repo), cache=cache)
        self._offline(origin_repo)
        names = [
            entry.name
            for entry in list_maps(f"git+file://{origin_repo}@main", cache=cache)
        ]
        assert names == ["TownA", "TownB"]

    def test_a_linked_out_opendrive_does_not_count_once_checked_out(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        """As the resolver counts them: a link out of the directory is not one
        of the map's files, so the one left is the map's."""
        outside = tmp_path / "outside.xodr"
        outside.write_text("<OpenDRIVE/>")
        repo = _root_map_repo(tmp_path / "town01-map", "a.xodr")
        (repo / "b.xodr").symlink_to(outside)
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "Link an OpenDRIVE from outside")
        uri = f"git+file://{repo}@main"
        assert resolve_map(uri, cache=cache).xodr_path is not None

        (entry,) = list_maps(uri, cache=cache)
        assert entry.problem == ""


class TestEntryMode:
    """A cache entry is as readable as any directory its owner makes, not
    mkdtemp's 0700: the other users of a shared map root open it (#4199)."""

    @pytest.fixture(params=[(0o002, 0o775), (0o022, 0o755)], ids=["002", "022"])
    def umask(self, request: pytest.FixtureRequest) -> Any:
        mask, mode = request.param
        previous = os.umask(mask)
        try:
            yield mode
        finally:
            os.umask(previous)

    @pytest.fixture
    def bare(self, tmp_path: Path, origin_repo: Path) -> Path:
        bare = tmp_path / "bare.git"
        _git(tmp_path, "clone", "--quiet", "--bare", str(origin_repo), str(bare))
        return bare

    @pytest.mark.parametrize("ref", ["main", ""], ids=["ref", "default-branch"])
    def test_a_resolved_entry_has_the_umasks_mode(
        self, bare: Path, cache: GitMapCache, umask: int, ref: str
    ) -> None:
        uri = f"git+file://{bare}{'@' + ref if ref else ''}#autoware_maps/TownA"
        resolved = resolve_map(uri, cache=cache)
        repo = next(p for p in resolved.lanelet2_path.parents if p.name == "repo")
        entry = repo.parent
        assert entry.parent.name == ".repos"
        assert entry.stat().st_mode & 0o777 == umask
        # As everything around it already was.
        assert entry.parent.stat().st_mode & 0o777 == umask
        assert repo.stat().st_mode & 0o777 == umask
        # And any other entry the resolve made.
        modes = {
            p.name: p.stat().st_mode & 0o777
            for p in entry.parent.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        }
        assert modes == dict.fromkeys(modes, umask)


# ---------------------------------------------------------------------------
# A checkout that failed half way (#4244)
# ---------------------------------------------------------------------------

#: A Lanelet2 map well past the 20 KiB a full-disk ``git`` below may write.
_BIG_OSM = (
    "<?xml version='1.0' encoding='UTF-8'?>\n<osm version=\"0.6\">\n"
    + "".join(
        f'  <node id="{i}" lat="0.0" lon="0.0" version="1"/>\n' for i in range(1, 1500)
    )
    + "</osm>\n"
)


def _full_disk_path(tmp_path: Path) -> str:
    """A ``PATH`` whose ``git`` cannot write a file past 20 KiB, as on a
    full disk: the write fails (EFBIG) rather than the process being killed."""
    real = shutil.which("git")
    assert real is not None
    bin_dir = tmp_path / "full-disk-bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "git"
    wrapper.write_text(f"#!/bin/sh\ntrap '' XFSZ\nulimit -f 40\nexec {real} \"$@\"\n")
    wrapper.chmod(0o755)
    return f"{bin_dir}{os.pathsep}{os.environ['PATH']}"


def _git_argv(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Record every git command line the cache runs."""
    seen: list[tuple[str, ...]] = []
    original = GitMapCache._git

    def _spy(self: Any, cwd: Any, *args: str, **kwargs: Any) -> str:
        seen.append(args)
        return str(original(self, cwd, *args, **kwargs))

    monkeypatch.setattr(GitMapCache, "_git", _spy)
    return seen


def _restores(calls: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    return [args for args in calls if "checkout" in args and "HEAD" in args]


class TestAPartialCheckout:
    """A file a failed checkout left half written is checked out again, not
    served -- and recorded -- as the map (#4244)."""

    @pytest.fixture
    def big_repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / "big"
        for town in ("T", "U", "T[1]"):
            (repo / "maps" / town).mkdir(parents=True)
            (repo / "maps" / town / "lanelet2_map.osm").write_text(_BIG_OSM)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "Two big maps")
        return repo

    def test_a_file_a_full_disk_cut_short_is_restored_on_the_next_resolve(
        self,
        big_repo: Path,
        cache: GitMapCache,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The issue's reproduction: the directory was never recorded."""
        assert len(_BIG_OSM) > 40 * 1024
        resolve_map(_uri(big_repo, "maps/U"), cache=cache)
        with monkeypatch.context() as full:
            full.setenv("PATH", _full_disk_path(tmp_path))
            with pytest.raises(MapCacheError, match="unable to write"):
                resolve_map(_uri(big_repo, "maps/T"), cache=cache)

        resolved = resolve_map(_uri(big_repo, "maps/T"), cache=cache)
        assert resolved.lanelet2_path.read_text() == _BIG_OSM
        peeked = cache.peek(MapSource.parse(_uri(big_repo, "maps/T", resolved.commit)))
        assert peeked is not None
        assert peeked.materialised == ("maps/T", "maps/U")

    def test_a_half_written_file_at_an_unrecorded_path_is_restored(
        self, big_repo: Path, cache: GitMapCache
    ) -> None:
        """What a hard kill leaves: the bytes on disk, nothing recorded."""
        first = resolve_map(_uri(big_repo, "maps/U"), cache=cache)
        partial = first.directory.parent / "T" / "lanelet2_map.osm"
        partial.parent.mkdir()
        partial.write_text(_BIG_OSM[:20480])

        resolved = resolve_map(_uri(big_repo, "maps/T"), cache=cache)
        assert resolved.lanelet2_path == partial
        assert partial.read_text() == _BIG_OSM
        # And only the paths asked for: another map's edit is left alone.
        first.lanelet2_path.write_text("edited")
        resolve_map(_uri(big_repo, "maps/T"), cache=cache, refresh=True)
        assert first.lanelet2_path.read_text() == "edited"

    @pytest.mark.parametrize("damage", ["truncated", "deleted"])
    @pytest.mark.parametrize("town", ["T", "T[1]"])
    def test_refresh_restores_a_recorded_path(
        self, big_repo: Path, cache: GitMapCache, damage: str, town: str
    ) -> None:
        """Named as itself, not as a glob (#2233)."""
        resolved = resolve_map(_uri(big_repo, f"maps/{town}"), cache=cache)
        if damage == "truncated":
            resolved.lanelet2_path.write_text(_BIG_OSM[:20480])
        else:
            resolved.lanelet2_path.unlink()

        again = resolve_map(_uri(big_repo, f"maps/{town}"), cache=cache, refresh=True)
        assert again.lanelet2_path == resolved.lanelet2_path
        assert again.lanelet2_path.read_text() == _BIG_OSM

    def test_a_clean_checkout_is_not_checked_out_again(
        self, big_repo: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        resolve_map(_uri(big_repo, "maps/T"), cache=cache)
        calls = _git_argv(monkeypatch)
        resolve_map(_uri(big_repo, "maps/U"), cache=cache)
        resolve_map(_uri(big_repo, "maps/T"), cache=cache, refresh=True)
        assert sum("diff" in args for args in calls) == 2
        assert _restores(calls) == []

    def test_checking_files_out_restores_a_half_written_one(
        self, big_repo: Path, cache: GitMapCache
    ) -> None:
        resolved = resolve_map(_uri(big_repo, "maps/U"), cache=cache)
        worktree = next(p for p in resolved.directory.parents if p.name == "repo")
        partial = worktree / "maps" / "T" / "lanelet2_map.osm"
        partial.parent.mkdir()
        partial.write_text(_BIG_OSM[:20480])

        cache.checkout_files(worktree, ["maps/T/lanelet2_map.osm"])
        assert partial.read_text() == _BIG_OSM

    @pytest.mark.skipif(shutil.which("git-lfs") is None, reason="needs git-lfs")
    def test_pulled_lfs_content_is_neither_reverted_nor_pulled_again(
        self, tmp_path: Path, cache: GitMapCache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "lfs"
        (repo / "maps" / "T").mkdir(parents=True)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "lfs", "install", "--local")
        _git(repo, "lfs", "track", "*.osm")
        (repo / "maps" / "T" / "lanelet2_map.osm").write_text(_BIG_OSM)
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "A map in LFS")
        resolved = resolve_map(_uri(repo, "maps/T"), cache=cache)
        assert resolved.lanelet2_path.read_text() == _BIG_OSM

        calls = _git_argv(monkeypatch)
        again = resolve_map(_uri(repo, "maps/T"), cache=cache, refresh=True)
        assert again.lanelet2_path.read_text() == _BIG_OSM
        assert _restores(calls) == []
        assert not [args for args in calls if args[:2] == ("lfs", "pull")]

        # Without git-lfs's filter configured any more, git reads the
        # content as a change; it is still not put back to a pointer.
        monkeypatch.setenv("HOME", str(tmp_path / "no-lfs-home"))
        monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        again = resolve_map(_uri(repo, "maps/T"), cache=cache, refresh=True)
        assert again.lanelet2_path.read_text() == _BIG_OSM

    @pytest.mark.skipif(shutil.which("git-lfs") is None, reason="needs git-lfs")
    def test_cut_short_lfs_content_is_pulled_again(
        self, tmp_path: Path, cache: GitMapCache
    ) -> None:
        repo = tmp_path / "lfs"
        (repo / "maps" / "T").mkdir(parents=True)
        _git(repo, "init", "--quiet", "--initial-branch", "main", ".")
        _git(repo, "lfs", "install", "--local")
        _git(repo, "lfs", "track", "*.osm")
        (repo / "maps" / "T" / "lanelet2_map.osm").write_text(_BIG_OSM)
        _git(repo, "add", "-A")
        _git(repo, "commit", "--quiet", "-m", "A map in LFS")
        resolved = resolve_map(_uri(repo, "maps/T"), cache=cache)
        resolved.lanelet2_path.write_text(_BIG_OSM[:20480])

        again = resolve_map(_uri(repo, "maps/T"), cache=cache, refresh=True)
        assert again.lanelet2_path.read_text() == _BIG_OSM
