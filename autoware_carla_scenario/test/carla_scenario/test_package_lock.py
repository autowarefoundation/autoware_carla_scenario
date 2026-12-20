"""A release's lock template: locking an exported package without uv."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from packaging.version import Version

from autoware_carla_scenario.authoring import package_lock
from autoware_carla_scenario.authoring.document_cli import main
from autoware_carla_scenario.authoring.framework_pin import _installed_version
from autoware_carla_scenario.authoring.package_export import (
    PackageExportError,
    export_package,
)
from autoware_carla_scenario.authoring.package_lock import (
    LockTemplate,
    LockTemplateError,
    make_lock_template,
    relock,
)
from autoware_carla_scenario.authoring.package_upgrade import upgrade_package
from autoware_carla_scenario.authoring.starter import new_document

HEADER = 'version = 1\nrevision = 3\nrequires-python = ">=3.10, <3.15"\n'


def _entry(name: str, body: str = 'version = "1.0"') -> str:
    return f'name = "{name}"\n{body}\n'


def _lock(*entries: str) -> str:
    return "\n[[package]]\n".join([HEADER, *entries])


OWN = _entry(
    "lock-template-scenario",
    'version = "0.1.0"\nsource = { editable = "." }\ndependencies = [\n'
    '    { name = "autoware-carla-scenario" },\n]',
)


def _template(**changes: object) -> LockTemplate:
    template = LockTemplate(
        framework_version=_installed_version() or "0",
        distribution="lock-template-scenario",
        pin={"source": "version", "version": _installed_version()},
        python="3.12.3",
        uv="0.14.0",
        lock=_lock(
            _entry("autoware-carla-scenario"),
            OWN,
            _entry("numpy"),
        ),
    )
    return replace(template, **changes)  # type: ignore[arg-type]


class TestRelock:
    def test_the_own_entry_is_renamed_and_sorted_in(self) -> None:
        locked = relock(_template(), "my-cut-in-scenario")
        names = [
            line.split('"')[1]
            for line in locked.splitlines()
            if line.startswith("name = ")
        ]
        assert names == ["autoware-carla-scenario", "my-cut-in-scenario", "numpy"]
        assert locked.startswith(HEADER)
        assert 'source = { editable = "." }' in locked
        assert "lock-template-scenario" not in locked

    def test_a_name_sorting_last_goes_last(self) -> None:
        locked = relock(_template(), "zz-scenario")
        assert locked.endswith(OWN.replace("lock-template-scenario", "zz-scenario"))

    def test_the_template_itself_is_unchanged(self) -> None:
        assert relock(_template(), "lock-template-scenario") == _template().lock

    def test_a_template_without_its_entry_is_refused(self) -> None:
        template = _template(lock=_lock(_entry("numpy")))
        with pytest.raises(LockTemplateError, match="no entry"):
            relock(template, "my-cut-in-scenario")

    def test_a_dependency_cannot_name_the_package(self) -> None:
        with pytest.raises(LockTemplateError, match="dependencies"):
            relock(_template(), "numpy")


class TestTheTemplateFile:
    def test_it_round_trips(self) -> None:
        template = _template()
        assert LockTemplate.from_json(template.to_json()) == template

    @pytest.mark.parametrize(
        ("text", "match"),
        [
            ("[", "not a lock template"),
            ("[]", "not a JSON object"),
            ('{"format_version": 99}', "format 99"),
            ('{"format_version": 1, "bogus": 1}', "not a lock template"),
            # Nested too deep for the parser: no RecursionError (#3855).
            pytest.param("[" * 100_000, "not a lock template", id="too-deep"),
        ],
    )
    def test_a_bad_one_is_refused(self, text: str, match: str) -> None:
        with pytest.raises(LockTemplateError, match=match):
            LockTemplate.from_json(text)


class TestExportingFromATemplate:
    def test_the_package_is_locked_and_records_the_templates_machine(
        self, tmp_path: Path
    ) -> None:
        result = export_package(new_document(), tmp_path, lock_template=_template())
        root = result.root
        assert result.locked and not result.verified and result.wheelhouse is None
        lock = (root / "uv.lock").read_text()
        assert lock == relock(_template(), "my-cut-in-scenario")
        assert (root / ".python-version").read_text() == "3.12.3\n"
        pyproject = (root / "pyproject.toml").read_text()
        assert f"autoware-carla-scenario=={_installed_version()}" in pyproject
        assert 'required-version = "==0.14.0"' in pyproject
        manifest = yaml.safe_load((root / "scenario/manifest.yaml").read_text())
        assert manifest["runtime"]["python"] == "3.12.3"
        assert manifest["runtime"]["uv"] == "0.14.0"
        assert manifest["files"]["lockfile"] == "uv.lock"
        assert "uv.lock" in manifest["generated"]
        assert manifest["wheelhouse"] is None
        assert any("lock template" in note for note in manifest["notes"])
        assert not (tmp_path / "my_cut_in_scenario_wheelhouse").exists()
        # The interpreter is the template's for this export only.
        offline = export_package(
            new_document(), tmp_path / "other", dev_mode=True, lock=False
        )
        assert (offline.root / ".python-version").read_text() == (
            f"{platform.python_version()}\n"
        )

    def test_another_releases_template_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(PackageExportError, match="its own release's template"):
            export_package(
                new_document(),
                tmp_path,
                lock_template=_template(framework_version="1.0.0"),
            )

    def test_a_path_pin_is_refused(self, tmp_path: Path) -> None:
        template = _template(pin={"source": "path", "path": "/somewhere"})
        with pytest.raises(PackageExportError, match="does not travel"):
            export_package(new_document(), tmp_path, lock_template=template)

    def test_an_upgrade_locks_from_it(self, tmp_path: Path) -> None:
        package = export_package(
            new_document(), tmp_path, dev_mode=True, lock=False
        ).root
        result = upgrade_package(package, lock_template=_template())
        assert "uv.lock" in result.added
        assert (package / "uv.lock").read_text() == relock(
            _template(), "my-cut-in-scenario"
        )
        # Upgraded again from the same template: nothing to change.
        assert not upgrade_package(package, lock_template=_template()).changed

    def test_the_command_reads_a_template_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        package = export_package(
            new_document(), tmp_path, dev_mode=True, lock=False
        ).root
        template = tmp_path / "template.json"
        template.write_text(_template().to_json())
        assert main(["upgrade", str(package), "--lock-template", str(template)]) == 0
        assert "added: uv.lock" in capsys.readouterr().out
        template.write_text("{}")
        assert main(["upgrade", str(package), "--lock-template", str(template)]) == 1
        assert "lock template format" in capsys.readouterr().err

    def test_the_command_expands_a_tilde(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """``~`` in ``--lock-template`` is the home directory, as in every
        other path option of the command (#3855)."""
        package = export_package(
            new_document(), tmp_path, dev_mode=True, lock=False
        ).root
        home = tmp_path / "home"
        home.mkdir()
        (home / "template.json").write_text(_template().to_json())
        monkeypatch.setenv("HOME", str(home))
        argv = ["upgrade", str(package), "--lock-template", "~/template.json"]
        assert main(argv) == 0
        assert "added: uv.lock" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("content", "match"),
        [
            (b"\xff\xfe\x00", "codec can't decode"),
            (b"[" * 100_000, "not a lock template"),
        ],
        ids=["not-utf8", "nested-too-deep"],
    )
    def test_the_command_reports_an_unreadable_template(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        content: bytes,
        match: str,
    ) -> None:
        """A template that is not UTF-8 or nests too deep is a one-line
        error, not a traceback (#3855)."""
        template = tmp_path / "template.json"
        template.write_bytes(content)
        argv = ["upgrade", str(tmp_path / "nonexistent_pkg")]
        assert main([*argv, "--lock-template", str(template)]) == 1
        err = capsys.readouterr().err
        assert err.startswith(f"Error: {template}: ")
        assert match in err


class TestATemplateExportReplacesTheTarget:
    """With *force*, a template export replaces what is at the target as the
    uv path does (#3847): through ``_put_in_place``, not ``rmtree``."""

    NAME = "my_cut_in_scenario"

    def test_without_force_an_occupied_target_is_refused(self, tmp_path: Path) -> None:
        package = tmp_path / self.NAME
        package.mkdir()
        (package / "PREVIOUS").write_text("old", encoding="utf-8")
        with pytest.raises(PackageExportError, match="already exists"):
            export_package(new_document(), tmp_path, lock_template=_template())
        assert sorted(p.name for p in package.iterdir()) == ["PREVIOUS"]
        assert [p.name for p in tmp_path.iterdir()] == [self.NAME]

    def test_force_replaces_a_dangling_link(self, tmp_path: Path) -> None:
        package = tmp_path / self.NAME
        package.symlink_to(tmp_path / "missing")
        result = export_package(
            new_document(), tmp_path, force=True, lock_template=_template()
        )
        assert result.root == package
        assert not package.is_symlink() and package.is_dir()
        assert (package / "uv.lock").is_file()
        assert [p.name for p in tmp_path.iterdir()] == [self.NAME]

    def test_force_replaces_a_link_to_a_directory_not_the_directory(
        self, tmp_path: Path
    ) -> None:
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "KEEP").write_text("keep", encoding="utf-8")
        destination = tmp_path / "out"
        destination.mkdir()
        package = destination / self.NAME
        package.symlink_to(elsewhere, target_is_directory=True)

        with pytest.raises(PackageExportError, match="already exists"):
            export_package(new_document(), destination, lock_template=_template())
        assert package.is_symlink()

        export_package(
            new_document(), destination, force=True, lock_template=_template()
        )
        assert not package.is_symlink()
        assert (package / "uv.lock").is_file()
        assert sorted(p.name for p in elsewhere.iterdir()) == ["KEEP"]
        assert [p.name for p in destination.iterdir()] == [self.NAME]

    def test_force_removes_a_stale_wheelhouse(self, tmp_path: Path) -> None:
        package = tmp_path / self.NAME
        wheelhouse = tmp_path / f"{self.NAME}_wheelhouse"
        package.mkdir()
        (package / "PREVIOUS").write_text("old", encoding="utf-8")
        wheelhouse.mkdir()
        (wheelhouse / "old-0.1.0-py3-none-any.whl").write_text("", encoding="utf-8")

        result = export_package(
            new_document(), tmp_path, force=True, lock_template=_template()
        )
        assert result.manifest["wheelhouse"] is None
        assert not (package / "PREVIOUS").exists()
        assert (package / "uv.lock").is_file()
        assert not wheelhouse.exists() and not wheelhouse.is_symlink()
        assert [p.name for p in tmp_path.iterdir()] == [self.NAME]

    def test_a_failed_replace_leaves_the_previous_export(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        package = tmp_path / self.NAME
        wheelhouse = tmp_path / f"{self.NAME}_wheelhouse"
        package.mkdir()
        (package / "PREVIOUS").write_text("old", encoding="utf-8")
        wheelhouse.mkdir()
        (wheelhouse / "old-0.1.0-py3-none-any.whl").write_text("", encoding="utf-8")

        def _fail(src: str, dst: str) -> str:
            raise OSError("disk full")

        monkeypatch.setattr(shutil, "move", _fail)
        with pytest.raises(OSError, match="disk full"):
            export_package(
                new_document(), tmp_path, force=True, lock_template=_template()
            )
        assert sorted(p.name for p in package.iterdir()) == ["PREVIOUS"]
        assert sorted(p.name for p in wheelhouse.iterdir()) == [
            "old-0.1.0-py3-none-any.whl"
        ]
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
            [package.name, wheelhouse.name]
        )


def test_the_command_writes_a_template(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(package_lock, "make_lock_template", lambda scratch: _template())
    out = tmp_path / "t" / "template.json"
    assert main(["lock-template", "-o", str(out)]) == 0
    assert LockTemplate.from_json(out.read_text()) == _template()
    assert "lock-template-scenario" in capsys.readouterr().out


def _published_release_before(installed: str) -> str:
    """Return the newest fully published release on PyPI older than *installed*.

    Older, not merely no newer: the release of the installed version may still
    be publishing, or uv's index cache may not know of it yet.  Fully
    published: releases can overlap (``release.yml`` has no concurrency group),
    so the one before may be mid-upload too, and only a release whose
    non-yanked files include both a wheel and an sdist is taken.  That is all
    that is guaranteed: the release had finished uploading when PyPI was asked,
    so uv locks it the same way for the template and for the real package.
    The test's premise holds for any release.  Pre-releases are passed over,
    as uv would pass them over.
    """
    url = "https://pypi.org/pypi/autoware-carla-scenario/json"
    with urllib.request.urlopen(url, timeout=60) as response:
        releases: dict[str, list[dict[str, object]]] = json.load(response)["releases"]
    ceiling = Version(installed).release
    published = [
        Version(version)
        for version, files in releases.items()
        if {"sdist", "bdist_wheel"}
        <= {file.get("packagetype") for file in files if not file.get("yanked")}
    ]
    older = [
        version
        for version in published
        if not version.is_prerelease and version.release < ceiling
    ]
    assert older, f"PyPI has no release of autoware-carla-scenario before {installed}"
    return str(max(older))


@pytest.mark.slow
def test_a_relocked_template_is_what_uv_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The premise: two packages of a release lock alike but for their own
    entry, so the template renamed is the other package's lock, byte for
    byte."""
    if shutil.which("uv") is None:
        pytest.skip("uv is required to lock")
    # Pinned to a release, as the release workflow makes the template: the
    # checkout's commit may not be on GitHub.  Not to the installed version,
    # which a pull request's merge ref takes from master's newest bump while
    # its release may still be publishing (#3755).  This lags a release: a
    # change that makes the previous release's dependencies unlockable (to
    # `requires-python`, or to package_export's `_REQUIRED_MACHINES`) fails
    # this test with "Dependency locking failed" until the next release is
    # out.  That is expected, and recognisable by the version pinned here.
    monkeypatch.setenv(
        "SCENARIO_EXPORT_FRAMEWORK_VERSION",
        _published_release_before(
            importlib.metadata.version("autoware-carla-scenario")
        ),
    )
    template = make_lock_template(str(tmp_path / "template"))
    document = new_document()
    document.id = "zebra_crossing"
    exported = export_package(
        document, tmp_path / "real", verify=False, run_tests=False
    )
    real = (exported.root / "uv.lock").read_text()
    assert relock(template, "zebra-crossing-scenario") == real
    assert relock(template, "my-cut-in-scenario") != real
