"""mini-carla as the simulator (``server.backend: mini_carla``, docs/mini_carla.md).

The pins of typesafe-carla and mini-carla agree (they are released together
and tested against each other only), mini-carla is a core dependency (rosdep
installs the framework with no extras) and its extra still resolves, the
backend setting is read and checked, the queue serves the map's OpenDRIVE to
mini-carla rather than installing it into CARLA, the CLI starts itself again
with the ue58-dev client, and a mini-carla the server manager launches loads
the served map.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from omegaconf import OmegaConf
from packaging.requirements import Requirement

from autoware_carla_scenario import server
from autoware_carla_scenario.carla_release import (
    CARLA_LIB_ENV,
    CARLA_REF_ENV,
    MINI_CARLA_CLIENT_REF,
    backend_client_problem,
    client_ref_for_backend,
)
from autoware_carla_scenario.examples import run
from autoware_carla_scenario.examples.run import client_environment
from autoware_carla_scenario.maps.pack import MapPack
from autoware_carla_scenario.scenario_queue import _mini_carla_xodr
from autoware_carla_scenario.server import (
    BACKEND_CARLA,
    BACKEND_MINI_CARLA,
    CarlaServerManager,
    mini_carla_executable,
    mini_carla_version_problem,
)

# tomllib landed in 3.11, and 3.10 is still the floor of the supported range.
if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - only taken on 3.10
    import tomli as tomllib

_PACKAGE = Path(__file__).resolve().parents[2]
_REPO = _PACKAGE.parent
_XODR = _REPO / "data" / "nishishinjuku_carla.xodr"


class _FakePack:
    """A stand-in for a MapPack."""

    def deploy(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("not deployed here")


#: A MapPack as far as the queue is concerned.
_PACK = cast(MapPack, _FakePack())


def _pins(text: str, name: str) -> set[str]:
    return set(re.findall(rf'"{re.escape(name)}==([^;"]+)', text))


# --- versions ---------------------------------------------------------------


def _requirements(names: list[str], name: str) -> list[Requirement]:
    return [r for r in map(Requirement, names) if r.name == name]


def _project() -> dict[str, Any]:
    text = (_PACKAGE / "pyproject.toml").read_text(encoding="utf-8")
    return cast("dict[str, Any]", tomllib.loads(text)["project"])


def test_typesafe_carla_and_mini_carla_are_pinned_to_one_version() -> None:
    package = (_PACKAGE / "pyproject.toml").read_text(encoding="utf-8")
    workspace = (_REPO / "pyproject.toml").read_text(encoding="utf-8")
    client = _pins(package, "typesafe-carla")
    simulator = _pins(package, "mini-carla") | _pins(workspace, "mini-carla")
    assert len(client) == 1, client
    assert simulator == client


def test_mini_carla_is_a_core_dependency_pinned_with_typesafe_carla() -> None:
    """rosdep's ``python3-autoware-carla-scenario-pip`` key installs the
    framework with no extras, so mini-carla is one of its dependencies, at
    typesafe-carla's version and on typesafe-carla's platforms."""
    dependencies = _project()["dependencies"]
    (client,) = _requirements(dependencies, "typesafe-carla")
    (simulator,) = _requirements(dependencies, "mini-carla")
    assert str(simulator.specifier) == str(client.specifier)
    assert str(simulator.marker) == str(client.marker)


def test_the_mini_carla_extra_still_resolves_to_the_same_requirement() -> None:
    """``autoware-carla-scenario[mini-carla]`` keeps working, and asks for
    nothing the core dependency does not."""
    project = _project()
    (core,) = _requirements(project["dependencies"], "mini-carla")
    extra = project["optional-dependencies"]["mini-carla"]
    assert [str(r) for r in map(Requirement, extra)] == [str(core)]


def test_the_lock_holds_both_at_the_pinned_version() -> None:
    lock = (_REPO / "uv.lock").read_text(encoding="utf-8")
    (pinned,) = _pins((_PACKAGE / "pyproject.toml").read_text(), "typesafe-carla")
    for name in ("typesafe-carla", "mini-carla"):
        found = re.search(rf'name = "{name}"\nversion = "([^"]+)"', lock)
        assert found is not None, name
        assert found.group(1) == pinned, name


def test_the_installed_versions_agree() -> None:
    assert importlib.metadata.version("mini-carla") == importlib.metadata.version(
        "typesafe-carla"
    )
    assert mini_carla_version_problem() is None


def test_a_mini_carla_of_another_version_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(server.MINI_CARLA_BIN_ENV, raising=False)
    versions = {"mini-carla": "0.9.1", "typesafe-carla": "0.9.2"}
    monkeypatch.setattr(importlib.metadata, "version", versions.__getitem__)
    problem = mini_carla_version_problem()
    assert problem is not None
    assert "mini-carla 0.9.1" in problem and "mini-carla==0.9.2" in problem


def test_a_missing_mini_carla_says_how_to_get_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(server.MINI_CARLA_BIN_ENV, raising=False)

    def version(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    problem = mini_carla_version_problem()
    assert problem is not None
    assert "reinstall autoware-carla-scenario" in problem
    assert server.MINI_CARLA_BIN_ENV in problem


def test_an_explicit_executable_is_not_version_checked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = tmp_path / "mini-carla"
    monkeypatch.setenv(server.MINI_CARLA_BIN_ENV, str(binary))
    assert mini_carla_version_problem() is None
    assert mini_carla_executable() == binary


def test_the_installed_executable_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(server.MINI_CARLA_BIN_ENV, raising=False)
    found = mini_carla_executable()
    assert found is not None and found.name == "mini-carla" and found.is_file()


# --- the setting ------------------------------------------------------------


@pytest.mark.parametrize(
    ("server_cfg", "expected"),
    [
        ({}, BACKEND_CARLA),
        ({"backend": None}, BACKEND_CARLA),
        ({"backend": "carla"}, BACKEND_CARLA),
        ({"backend": "mini_carla"}, BACKEND_MINI_CARLA),
    ],
)
def test_the_backend_setting(server_cfg: dict[str, object], expected: str) -> None:
    assert run.server_backend(OmegaConf.create({"server": server_cfg})) == expected


@pytest.mark.parametrize("value", ["mini-carla", "CARLA", 1, True])
def test_an_unknown_backend_is_refused(value: object) -> None:
    cfg = OmegaConf.create({"server": {"backend": value}})
    with pytest.raises(ValueError, match="server.backend must be one of"):
        run.server_backend(cfg)


def test_the_manager_refuses_an_unknown_backend() -> None:
    with pytest.raises(ValueError, match="server.backend"):
        CarlaServerManager(backend="unreal")


@pytest.mark.parametrize(("value", "expected"), [(None, None), ("  ", None)])
def test_the_maps_dir_setting(value: object, expected: str | None) -> None:
    cfg = OmegaConf.create({"server": {"mini_carla_maps_dir": value}})
    assert run._mini_carla_maps_dir(cfg) == expected


def test_the_maps_dir_setting_names_a_directory(tmp_path: Path) -> None:
    cfg = OmegaConf.create({"server": {"mini_carla_maps_dir": f" {tmp_path} "}})
    assert run._mini_carla_maps_dir(cfg) == str(tmp_path)
    # Its type alone: the directory is read where mini-carla runs, which for
    # a remote launcher is not where the batch is checked (#3556).
    cfg = OmegaConf.create({"server": {"mini_carla_maps_dir": "/no/such/maps"}})
    assert run._mini_carla_maps_dir(cfg) == "/no/such/maps"


def _maps_dir_cfg(maps_dir: object, **server: object) -> Any:
    return OmegaConf.create(
        {
            "server": {
                "backend": BACKEND_MINI_CARLA,
                "mini_carla_maps_dir": maps_dir,
                **server,
            }
        }
    )


def test_a_missing_maps_dir_setting_is_refused(tmp_path: Path) -> None:
    # It was accepted, and mini-carla started without its maps (#3556).
    missing = tmp_path / "no" / "maps"
    with pytest.raises(
        ValueError, match="server.mini_carla_maps_dir must be a directory"
    ) as raised:
        run._check_mini_carla_maps_dir(_maps_dir_cfg(str(missing)))
    assert f"{missing.resolve()} does not exist" in str(raised.value)
    # A file is no directory either.
    xodr = tmp_path / "Map.xodr"
    xodr.write_text("<OpenDRIVE/>")
    with pytest.raises(ValueError, match="server.mini_carla_maps_dir") as raised:
        run._check_mini_carla_maps_dir(_maps_dir_cfg(str(xodr)))
    assert f"{xodr.resolve()} is not a directory" in str(raised.value)
    # An existing one, and none, pass.
    run._check_mini_carla_maps_dir(_maps_dir_cfg(str(tmp_path)))
    run._check_mini_carla_maps_dir(_maps_dir_cfg(None))


def test_a_maps_dir_no_local_mini_carla_reads_is_not_checked() -> None:
    # CARLA reads no maps directory, and a mini-carla at another host is used
    # as it is: neither is refused for a directory missing here.
    run._check_mini_carla_maps_dir(_maps_dir_cfg("/no/such/maps", backend="carla"))
    run._check_mini_carla_maps_dir(_maps_dir_cfg("/no/such/maps", host="192.0.2.1"))
    CarlaServerManager(backend=BACKEND_CARLA, mini_carla_maps_dir="/no/such/maps")
    CarlaServerManager(
        host="192.0.2.1",
        backend=BACKEND_MINI_CARLA,
        mini_carla_maps_dir="/no/such/maps",
    )
    with pytest.raises(ValueError, match="mini_carla_maps_dir"):
        run._check_mini_carla_maps_dir(_maps_dir_cfg("/no/such/maps", host="[::1]"))


def test_an_unreadable_maps_dir_is_refused_naming_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refused(_path: Path) -> bool:
        raise PermissionError("Permission denied")

    monkeypatch.setattr(Path, "is_dir", refused)
    with pytest.raises(
        ValueError, match=r"server\.mini_carla_maps_dir must be a directory: "
    ) as raised:
        run._check_mini_carla_maps_dir(_maps_dir_cfg("/maps"))
    assert "/maps cannot be read (Permission denied)" in str(raised.value)


def test_a_home_relative_maps_dir_setting_is_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "maps").mkdir()
    cfg = _maps_dir_cfg("~/maps")
    assert run._mini_carla_maps_dir(cfg) == "~/maps"
    run._check_mini_carla_maps_dir(cfg)
    with pytest.raises(ValueError) as raised:
        run._check_mini_carla_maps_dir(_maps_dir_cfg("~/missing"))
    assert str((tmp_path / "missing").resolve()) in str(raised.value)


def test_the_manager_refuses_a_missing_maps_dir(tmp_path: Path) -> None:
    # For API users: the maps directory was globbed and found empty (#3556).
    missing = tmp_path / "missing"
    with pytest.raises(
        ValueError, match="mini_carla_maps_dir must be a directory"
    ) as raised:
        CarlaServerManager(backend=BACKEND_MINI_CARLA, mini_carla_maps_dir=str(missing))
    assert f"{missing.resolve()} does not exist" in str(raised.value)
    xodr = tmp_path / "Map.xodr"
    xodr.write_text("<OpenDRIVE/>")
    with pytest.raises(ValueError, match="is not a directory"):
        CarlaServerManager(backend=BACKEND_MINI_CARLA, mini_carla_maps_dir=str(xodr))


def test_server_group_selects_mini_carla() -> None:
    assert run._configured_backend("cut_in/left", ["server=mini_carla"]) == (
        BACKEND_MINI_CARLA
    )
    assert run._configured_backend("cut_in/left", []) == BACKEND_CARLA
    assert (
        run._configured_backend("cut_in/left", ["server.backend=mini_carla"])
        == BACKEND_MINI_CARLA
    )


def test_a_sweep_that_does_not_compose_reads_the_command_line() -> None:
    # seed=1,2 is a sweep: compose() refuses it.
    assert (
        run._configured_backend(
            "cut_in/left", ["seed=1,2", "server.backend=mini_carla"]
        )
        == BACKEND_MINI_CARLA
    )


@pytest.fixture
def mini_conf(tmp_path: Path) -> Iterator[Path]:
    """A package's conf dir: a server group of its own on mini-carla, and a
    scenario whose YAML selects mini-carla (#3114)."""
    from autoware_carla_scenario.registry import (
        register_conf_dir,
        unregister_conf_dir,
    )

    conf = tmp_path / "conf"
    (conf / "server").mkdir(parents=True)
    (conf / "server" / "my_mini.yaml").write_text(
        "# @package _global_\ndefaults:\n  - mini_carla\nserver:\n  port: 2010\n"
    )
    (conf / "scenario" / "probe").mkdir(parents=True)
    (conf / "scenario" / "probe" / "mini.yaml").write_text(
        "# @package _global_\ndefaults:\n  - /scenario/cut_in/left@_here_\n"
        "  - override /server: mini_carla\n"
    )
    register_conf_dir(conf)
    try:
        yield conf
    finally:
        unregister_conf_dir(conf)


@pytest.mark.parametrize("sweep", ["seed=1,2", "seed=range(0,32)"])
def test_a_sweep_keeps_the_backend_of_a_server_group_of_its_own(
    mini_conf: Path, sweep: str
) -> None:
    # server=my_mini (defaults: [mini_carla]) names no backend itself: the
    # sweep is left out of the composed config, not read off the text (#3114).
    assert run._configured_backend(None, ["server=my_mini"]) == BACKEND_MINI_CARLA
    assert (
        run._configured_backend(None, ["server=my_mini", sweep]) == BACKEND_MINI_CARLA
    )


@pytest.mark.parametrize("sweep", ["seed=1,2", "seed=range(0,32)"])
def test_a_sweep_keeps_the_backend_of_the_scenario_yaml(
    mini_conf: Path, sweep: str
) -> None:
    assert run._configured_backend("probe/mini", []) == BACKEND_MINI_CARLA
    assert run._configured_backend("probe/mini", [sweep]) == BACKEND_MINI_CARLA


@pytest.mark.parametrize(
    ("scenario", "overrides", "expected"),
    [
        # Every case agrees: that backend.
        (None, ["server=mini_carla,my_mini", "seed=1,2"], BACKEND_MINI_CARLA),
        ("probe/mini,cut_in/left", ["server=my_mini"], BACKEND_MINI_CARLA),
        ("cut_in/left", ["server.backend=mini_carla,mini_carla"], BACKEND_MINI_CARLA),
        # Cases on different backends: what the command line says itself.
        (None, ["server=localhost,my_mini", "seed=1,2"], BACKEND_CARLA),
        ("probe/mini,cut_in/left", ["seed=1,2"], BACKEND_CARLA),
        ("cut_in/left", ["server.backend=carla,mini_carla"], BACKEND_CARLA),
        (
            "probe/mini,cut_in/left",
            ["seed=1,2", "server.backend=mini_carla"],
            BACKEND_MINI_CARLA,
        ),
    ],
)
def test_a_sweep_over_the_backend_composes_each_of_its_values(
    mini_conf: Path, scenario: str | None, overrides: list[str], expected: str
) -> None:
    assert run._configured_backend(scenario, overrides) == expected


def test_a_sweep_that_does_not_parse_reads_the_command_line() -> None:
    assert (
        run._configured_backend("cut_in/left", ["seed=[1,", "server=mini_carla"])
        == BACKEND_MINI_CARLA
    )


def test_a_sweep_of_the_scenario_yaml_starts_again_with_the_client(
    mini_conf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CARLA_REF_ENV, "1.0")
    monkeypatch.delenv(run._BACKEND_CLIENT_ENV, raising=False)
    argv = ["scenario", "--multirun", "scenario=probe/mini", "seed=1,2"]
    monkeypatch.setattr(run, "_process_argv", argv)
    monkeypatch.setattr(
        sys, "orig_argv", ["/venv/bin/python3", "/venv/bin/scenario", *argv[1:]]
    )
    calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(os, "execve", lambda *args: calls.append(args))
    run._select_backend_client("probe/mini", ["--multirun", "seed=1,2"])
    ((_, _, env),) = calls
    assert env[CARLA_REF_ENV] == MINI_CARLA_CLIENT_REF


# --- the client -------------------------------------------------------------


def test_mini_carla_needs_the_ue58_dev_client(monkeypatch: pytest.MonkeyPatch) -> None:
    assert client_ref_for_backend(BACKEND_MINI_CARLA) == MINI_CARLA_CLIENT_REF
    assert client_ref_for_backend(BACKEND_CARLA) is None
    monkeypatch.setenv(CARLA_REF_ENV, "1.0")
    problem = backend_client_problem(BACKEND_MINI_CARLA)
    assert problem is not None and f"{CARLA_REF_ENV}=ue58-dev" in problem
    assert backend_client_problem(BACKEND_CARLA) is None
    monkeypatch.setenv(CARLA_REF_ENV, MINI_CARLA_CLIENT_REF)
    assert backend_client_problem(BACKEND_MINI_CARLA) is None


def test_the_client_environment_forgets_the_loaded_library(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Importing typesafe_carla.carla sets TYPESAFE_CARLA_LIB to the library
    # of its installation it loaded: a process started with it would load
    # that one again, whatever TYPESAFE_CARLA_CARLA_REF says.
    import typesafe_carla

    shipped = (
        Path(typesafe_carla.__file__).parent / "_native" / "libtypesafe_carla_ffi.so"
    )
    monkeypatch.setenv(CARLA_LIB_ENV, str(shipped))
    env = client_environment("ue58-dev")
    assert env[CARLA_REF_ENV] == "ue58-dev"
    assert CARLA_LIB_ENV not in env
    # A build of the user's own is theirs to keep.
    own = tmp_path / "libtypesafe_carla_ffi.so"
    monkeypatch.setenv(CARLA_LIB_ENV, str(own))
    assert client_environment("ue58-dev")[CARLA_LIB_ENV] == str(own)


def test_the_cli_is_not_started_again_from_another_programs_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # main() called with an argv of its own (a test, an embedding program)
    # is not the process's command line: nothing is exec'd.
    monkeypatch.setenv(CARLA_REF_ENV, "1.0")
    monkeypatch.delenv(run._BACKEND_CLIENT_ENV, raising=False)
    monkeypatch.setattr(run, "_process_argv", ["scenario", "server=mini_carla"])
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "pytest"])

    def execve(*args: object) -> None:
        raise AssertionError(f"exec'd {args}")

    monkeypatch.setattr(os, "execve", execve)
    run._select_backend_client("cut_in/left", ["server=mini_carla"])


def test_the_cli_starts_again_with_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CARLA_REF_ENV, "1.0")
    monkeypatch.delenv(run._BACKEND_CLIENT_ENV, raising=False)
    argv = ["scenario", "scenario=cut_in/left", "server=mini_carla"]
    monkeypatch.setattr(run, "_process_argv", argv)
    monkeypatch.setattr(
        sys, "orig_argv", ["/venv/bin/python3", "/venv/bin/scenario", *argv[1:]]
    )
    calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(os, "execve", lambda *args: calls.append(args))
    run._select_backend_client("cut_in/left", ["server=mini_carla"])
    ((executable, exec_argv, env),) = calls
    assert executable == sys.executable
    assert exec_argv == sys.orig_argv
    assert env[CARLA_REF_ENV] == MINI_CARLA_CLIENT_REF
    assert env[run._BACKEND_CLIENT_ENV] == "1"
    # Once only: a process started again goes on.
    monkeypatch.setenv(run._BACKEND_CLIENT_ENV, "1")
    run._select_backend_client("cut_in/left", ["server=mini_carla"])
    assert len(calls) == 1


# --- the map ----------------------------------------------------------------


def test_the_xodr_path_is_served(tmp_path: Path) -> None:
    xodr = tmp_path / "Map.xodr"
    xodr.write_text("<OpenDRIVE/>")
    assert _mini_carla_xodr(BACKEND_MINI_CARLA, "Map", xodr, None) == xodr


def test_a_missing_xodr_path_is_refused(tmp_path: Path) -> None:
    # Served as is, it became a dangling link mini-carla listed as the map
    # and then said was "not found" (#3163).
    missing = tmp_path / "data" / "nishishinjuku_carla.xodr"
    with pytest.raises(FileNotFoundError, match="xodr_path") as raised:
        _mini_carla_xodr(BACKEND_MINI_CARLA, "NishishinjukuMap", missing, None)
    assert str(missing.resolve()) in str(raised.value)
    # A directory is no map either.
    with pytest.raises(FileNotFoundError, match="xodr_path"):
        _mini_carla_xodr(BACKEND_MINI_CARLA, "NishishinjukuMap", tmp_path, None)


def test_a_missing_relative_xodr_path_names_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    relative = Path("data/nishishinjuku_carla.xodr")
    with pytest.raises(FileNotFoundError) as raised:
        _mini_carla_xodr(BACKEND_MINI_CARLA, "NishishinjukuMap", relative, None)
    message = str(raised.value)
    assert str(tmp_path.resolve() / relative) in message
    assert "relative path" in message


def test_a_home_relative_xodr_path_is_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "~" is expanded, as serve_map and the served maps directory expand it.
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "m.xodr").write_text("<OpenDRIVE/>")
    served = _mini_carla_xodr(BACKEND_MINI_CARLA, "Map", Path("~/m.xodr"), None)
    assert served == tmp_path / "m.xodr"
    with pytest.raises(FileNotFoundError, match="xodr_path") as raised:
        _mini_carla_xodr(BACKEND_MINI_CARLA, "Map", Path("~/missing.xodr"), None)
    assert str((tmp_path / "missing.xodr").resolve()) in str(raised.value)


def test_the_queue_refuses_a_missing_xodr_path(tmp_path: Path) -> None:
    from autoware_carla_scenario.scenario_queue import ScenarioQueue

    missing = tmp_path / "missing.xodr"
    with pytest.raises(FileNotFoundError, match="xodr_path"):
        ScenarioQueue(
            xodr_path=missing,
            overwrite_xodr=True,
            map_name="NishishinjukuMap",
            server_backend=BACKEND_MINI_CARLA,
        )


def test_a_missing_xodr_path_is_not_checked_where_it_is_not_served(
    tmp_path: Path,
) -> None:
    # CARLA reads it only to install it; a pack's map is mounted instead.
    missing = tmp_path / "missing.xodr"
    assert _mini_carla_xodr(BACKEND_CARLA, "Map", missing, None) is None
    assert _mini_carla_xodr(BACKEND_MINI_CARLA, "PackMap", missing, _PACK) is None


def test_serve_map_refuses_a_missing_file(tmp_path: Path) -> None:
    manager = CarlaServerManager(backend=BACKEND_MINI_CARLA)
    missing = tmp_path / "missing.xodr"
    with pytest.raises(FileNotFoundError, match="xodr_path") as raised:
        manager.serve_map("NishishinjukuMap", str(missing))
    assert str(missing.resolve()) in str(raised.value)
    assert manager._maps == {}


def test_a_map_by_name_is_not_served() -> None:
    # GridTown, CARLA's towns: mini-carla loads them by name.
    assert _mini_carla_xodr(BACKEND_MINI_CARLA, "Town10HD_Opt", None, None) is None
    assert _mini_carla_xodr(BACKEND_MINI_CARLA, "GridTown", None, None) is None


def test_a_content_packs_map_is_not_served(tmp_path: Path) -> None:
    # resolve_map_paths() gives the OpenDRIVE a pack carries as xodr_path,
    # but the pack is mounted on mini-carla as on CARLA.
    pack_xodr = tmp_path / "NishishinjukuMap.xodr"
    assert (
        _mini_carla_xodr(BACKEND_MINI_CARLA, "NishishinjukuMap", pack_xodr, _PACK)
        is None
    )


def test_carla_serves_nothing(tmp_path: Path) -> None:
    assert _mini_carla_xodr(BACKEND_CARLA, "Map", tmp_path / "x.xodr", None) is None


def test_the_queue_serves_the_map_instead_of_installing_it() -> None:
    from autoware_carla_scenario.scenario_queue import ScenarioQueue

    queue = ScenarioQueue(
        xodr_path=_XODR,
        overwrite_xodr=True,
        map_name="NishishinjukuMap",
        server_backend=BACKEND_MINI_CARLA,
    )
    assert queue._server.backend == BACKEND_MINI_CARLA
    assert queue._server._maps == {"NishishinjukuMap": str(_XODR)}
    assert queue._overwrite_xodr is False


def test_a_borrowed_mini_carla_serves_the_map() -> None:
    # The borrowed server's backend decides, not server_backend's default
    # (#3555): the map is served and overwrite_xodr turned off.
    from autoware_carla_scenario.scenario_queue import ScenarioQueue

    manager = CarlaServerManager(backend=BACKEND_MINI_CARLA)
    queue = ScenarioQueue(
        server=manager,
        xodr_path=_XODR,
        overwrite_xodr=True,
        map_name="NishishinjukuMap",
    )
    assert queue._server is manager
    assert manager._maps == {"NishishinjukuMap": str(_XODR)}
    assert queue._overwrite_xodr is False
    # Naming the server's own backend is no conflict.
    again = ScenarioQueue(
        server=CarlaServerManager(backend=BACKEND_MINI_CARLA),
        xodr_path=_XODR,
        map_name="NishishinjukuMap",
        server_backend=BACKEND_MINI_CARLA,
    )
    assert again._server._maps == {"NishishinjukuMap": str(_XODR)}


def test_a_borrowed_carla_installs_the_map() -> None:
    from autoware_carla_scenario.scenario_queue import ScenarioQueue

    manager = CarlaServerManager(backend=BACKEND_CARLA)
    queue = ScenarioQueue(
        server=manager,
        xodr_path=_XODR,
        overwrite_xodr=True,
        map_name="NishishinjukuMap",
    )
    assert manager._maps == {}
    assert queue._overwrite_xodr is True


@pytest.mark.parametrize(
    ("server_backend", "given"),
    [(BACKEND_CARLA, BACKEND_MINI_CARLA), (BACKEND_MINI_CARLA, BACKEND_CARLA)],
)
def test_the_queue_refuses_a_backend_other_than_the_borrowed_servers(
    server_backend: str, given: str
) -> None:
    from autoware_carla_scenario.scenario_queue import ScenarioQueue

    manager = CarlaServerManager(backend=given)
    with pytest.raises(ValueError, match="server_backend") as raised:
        ScenarioQueue(
            server=manager,
            xodr_path=_XODR,
            map_name="NishishinjukuMap",
            server_backend=server_backend,
        )
    assert repr(given) in str(raised.value)
    assert manager._maps == {}


def test_the_queue_refuses_an_unknown_server_backend_with_a_server() -> None:
    from autoware_carla_scenario.scenario_queue import ScenarioQueue

    with pytest.raises(ValueError, match="server.backend must be one of"):
        ScenarioQueue(
            server=CarlaServerManager(backend=BACKEND_MINI_CARLA),
            server_backend="unreal",
        )


class _Running:
    """A launched process that has not exited."""

    pid = 0

    def poll(self) -> None:
        return None


def test_a_running_mini_carla_given_the_map_at_launch_is_started_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Served before the launch, as a queue serves an unstarted manager's map,
    # then borrowed again by another queue while it runs: nothing to launch.
    from autoware_carla_scenario.scenario_queue import ScenarioQueue

    manager = CarlaServerManager(backend=BACKEND_MINI_CARLA)
    manager.serve_map("NishishinjukuMap", str(_XODR))
    try:
        manager._mini_carla_maps()  # As the launch writes them.
        manager._process = cast(Any, _Running())
        ScenarioQueue(server=manager, xodr_path=_XODR, map_name="NishishinjukuMap")

        def no_ping() -> bool:
            raise AssertionError("a running server of its own is not pinged")

        monkeypatch.setattr(manager, "_ping", no_ping)
        manager.start()
        assert not manager.reused
    finally:
        manager._process = None
        manager.stop()


def test_a_running_mini_carla_is_given_a_map_served_since() -> None:
    # The documented pattern, `with CarlaServerManager(...) as server:
    # ScenarioQueue(server=server, ...)`, serves the map once the server has
    # started: it is linked into the running server's maps directory, which
    # mini-carla reads at each load_world (#3555).
    from autoware_carla_scenario.scenario_queue import ScenarioQueue

    manager = CarlaServerManager(backend=BACKEND_MINI_CARLA)
    try:
        maps = Path(manager._mini_carla_maps())
        assert list(maps.iterdir()) == []
        manager._process = cast(Any, _Running())
        ScenarioQueue(server=manager, xodr_path=_XODR, map_name="NishishinjukuMap")
        assert [p.name for p in maps.iterdir()] == ["NishishinjukuMap.xodr"]
        assert (maps / "NishishinjukuMap.xodr").resolve() == _XODR.resolve()
        manager.start()  # Its own server, running with the map: nothing to do.
    finally:
        manager._process = None
        manager.stop()


def test_a_map_served_again_on_a_running_mini_carla_is_relinked(
    tmp_path: Path,
) -> None:
    other = tmp_path / "other.xodr"
    other.write_text("<OpenDRIVE/>")
    manager = CarlaServerManager(backend=BACKEND_MINI_CARLA)
    manager.serve_map("NishishinjukuMap", str(_XODR))
    try:
        maps = Path(manager._mini_carla_maps())
        manager._process = cast(Any, _Running())
        manager.serve_map("NishishinjukuMap", str(other))
        assert [p.name for p in maps.iterdir()] == ["NishishinjukuMap.xodr"]
        assert (maps / "NishishinjukuMap.xodr").resolve() == other.resolve()
        manager.start()
    finally:
        manager._process = None
        manager.stop()


def test_a_map_the_running_mini_carla_cannot_be_given_is_refused(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from autoware_carla_scenario.scenario_queue import ScenarioQueue

    def unwritable(src: str, dst: str) -> None:
        raise PermissionError(13, "Permission denied", dst)

    manager = CarlaServerManager(backend=BACKEND_MINI_CARLA)
    try:
        maps = Path(manager._mini_carla_maps())
        manager._process = cast(Any, _Running())
        monkeypatch.setattr(server.os, "replace", unwritable)
        ScenarioQueue(server=manager, xodr_path=_XODR, map_name="NishishinjukuMap")
        assert "Could not offer" in caplog.text
        assert not (maps / "NishishinjukuMap.xodr").exists()
        with pytest.raises(RuntimeError, match="NishishinjukuMap") as raised:
            manager.start()
        assert "ScenarioQueue(server=...)" in str(raised.value)
    finally:
        manager._process = None
        manager.stop()


def test_serve_map_records_the_resolved_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "m.xodr").write_text("<OpenDRIVE/>")
    monkeypatch.chdir(tmp_path)
    manager = CarlaServerManager(backend=BACKEND_MINI_CARLA)
    manager.serve_map("/Game/Carla/Maps/Map", "m.xodr")
    assert manager._maps == {"Map": str((tmp_path / "m.xodr").resolve())}


def test_the_served_maps_directory(tmp_path: Path) -> None:
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "Other.xodr").write_text("<OpenDRIVE/>")
    manager = CarlaServerManager(
        backend=BACKEND_MINI_CARLA, mini_carla_maps_dir=str(extra)
    )
    manager.serve_map("/Game/Carla/Maps/NishishinjukuMap", str(_XODR))
    maps = Path(manager._mini_carla_maps())
    try:
        assert sorted(p.name for p in maps.iterdir()) == [
            "NishishinjukuMap.xodr",
            "Other.xodr",
        ]
        assert (maps / "NishishinjukuMap.xodr").resolve() == _XODR.resolve()
        command = manager._launch_command(Path("/bin/mini-carla"))
        assert command[:5] == [
            "/bin/mini-carla",
            "--host",
            "127.0.0.1",
            "--port",
            "2000",
        ]
        assert command[-2:] == ["--maps-dir", str(maps)]
    finally:
        manager.stop()
    assert not maps.exists()


def test_the_manager_refuses_the_wrong_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CARLA_REF_ENV, "1.0")
    manager = CarlaServerManager(backend=BACKEND_MINI_CARLA, port=1)
    with pytest.raises(RuntimeError, match="ue58-dev"):
        manager._launcher_path()


# --- on the simulator -------------------------------------------------------

_ON_MINI_CARLA = textwrap.dedent(
    """
    import sys
    from pathlib import Path

    import typesafe_carla.carla as carla
    from mini_carla import free_port

    from autoware_carla_scenario.actions.construction_zone import DEFAULT_PROP_BLUEPRINTS
    from autoware_carla_scenario.scenario_queue import ScenarioQueue
    from autoware_carla_scenario.server import CarlaServerManager


    class Pack:
        # MapPack.deploy mounts the installed pack through the server's
        # content pack API; mini-carla mounts it as CARLA does.
        def __init__(self, path):
            self.path = path
            self.deployed = False

        def deploy(self, host, port, map_name, timeout=60.0):
            client = carla.Client(host, port)
            client.set_timeout(timeout)
            info = client.mount_content_pack(str(self.path))
            assert info.mounted and map_name in list(info.maps), list(info.maps)
            self.deployed = True


    xodr, out = sys.argv[1:]
    # A content pack carrying the map, as carla-pack-registry installs it.
    pack_dir = Path(out) / "packs" / "NishiPack"
    (pack_dir / "Content" / "Maps" / "OpenDrive").mkdir(parents=True)
    (pack_dir / "Content" / "Maps" / "OpenDrive" / "PackMap.xodr").write_bytes(
        Path(xodr).read_bytes()
    )
    (pack_dir / "carla-pack.json").write_text(
        '{"name": "NishiPack", "version": "1.0.0", "maps": '
        '[{"name": "PackMap", "xodr": "Maps/OpenDrive/PackMap.xodr"}]}'
    )
    manager = CarlaServerManager(port=free_port(), backend="mini_carla", timeout=30)
    manager.serve_map("NishishinjukuMap", xodr)
    with manager:
        assert not manager.reused
        client = carla.Client(manager.host, manager.port)
        client.set_timeout(20.0)
        world = client.load_world("NishishinjukuMap")
        assert world.get_map().name.endswith("NishishinjukuMap"), world.get_map().name
        assert len(world.get_map().get_spawn_points()) > 0
        # A construction zone's props are there (docs/mini_carla.md).
        library = world.get_blueprint_library()
        for prop in DEFAULT_PROP_BLUEPRINTS.values():
            assert library.filter(prop), prop
    assert not manager.is_alive()

    # A started manager handed to a queue (#3555): the map it serves is given
    # to the running mini-carla.
    with CarlaServerManager(port=free_port(), backend="mini_carla", timeout=30) as server:
        queue = ScenarioQueue(
            server=server,
            tm_port=free_port(),
            xodr_path=Path(xodr),
            map_name="NishishinjukuMap",
            output_dir=Path(out) / "borrowed",
        )
        with queue:
            world = queue._runner._world
            assert world.get_map().name.endswith("NishishinjukuMap"), (
                world.get_map().name
            )
        assert server.is_alive()

    # A map given as an .xodr: served as map_name.
    queue = ScenarioQueue(
        host="127.0.0.1",
        port=free_port(),
        tm_port=free_port(),
        xodr_path=Path(xodr),
        overwrite_xodr=True,
        map_name="NishishinjukuMap",
        output_dir=Path(out) / "xodr",
        server_backend="mini_carla",
    )
    with queue:
        world = queue._runner._world
        assert world.get_map().name.endswith("NishishinjukuMap"), world.get_map().name

    # A content pack's map: the pack is deployed (mounted), then loaded by name.
    pack = Pack(pack_dir)
    queue = ScenarioQueue(
        host="127.0.0.1",
        port=free_port(),
        tm_port=free_port(),
        xodr_path=pack_dir / "Content" / "Maps" / "OpenDrive" / "PackMap.xodr",
        map_name="PackMap",
        map_pack=pack,
        output_dir=Path(out) / "pack",
        server_backend="mini_carla",
    )
    with queue:
        assert pack.deployed
        world = queue._runner._world
        assert world.get_map().name == "NishiPack/Maps/PackMap", world.get_map().name
    print("OK")
    """
)


def test_a_launched_mini_carla_serves_the_map(tmp_path: Path) -> None:
    env = client_environment(MINI_CARLA_CLIENT_REF)
    script = tmp_path / "on_mini_carla.py"
    script.write_text(_ON_MINI_CARLA)
    done = subprocess.run(
        [sys.executable, str(script), str(_XODR), str(tmp_path / "out")],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "OK" in done.stdout


class _MapsClient:
    """A fake client of a running mini-carla that offers :attr:`maps`."""

    maps: list[str] = ["Carla/Maps/GridTown", "Carla/Maps/Town10HD_Opt"]

    def __init__(self, host: str, port: int) -> None:
        pass

    def set_timeout(self, seconds: float) -> None:
        pass

    def get_available_maps(self) -> list[str]:
        return list(self.maps)


def _reusing(
    monkeypatch: pytest.MonkeyPatch, client: type, **kwargs: Any
) -> CarlaServerManager:
    """A manager that finds *client*'s server running on its port."""
    monkeypatch.setattr(server.carla, "Client", client)
    monkeypatch.setattr(CarlaServerManager, "_check_client_matches", lambda self: None)
    monkeypatch.setattr(CarlaServerManager, "_check_snapshot_layout", lambda self: None)
    manager = CarlaServerManager(host="127.0.0.1", port=2631, **kwargs)
    monkeypatch.setattr(manager, "_ping", lambda: True)
    return manager


def test_a_reused_mini_carla_without_the_served_map_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#3497: it was reused silently, and load_world then failed with a bare
    "not found"."""
    manager = _reusing(monkeypatch, _MapsClient, backend=BACKEND_MINI_CARLA)
    manager.serve_map("NishishinjukuMap", str(_XODR))
    with pytest.raises(RuntimeError, match="NishishinjukuMap") as raised:
        manager.start()
    message = str(raised.value)
    assert ".xodr" in message and "server.port" in message
    assert "127.0.0.1:2631" in message
    assert not manager.reused


def test_a_reused_mini_carla_without_a_map_of_the_maps_dir_is_reused_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The maps dir's maps are offered, not needed: a run of a built-in town
    keeps working on a mini-carla started without that directory."""
    (tmp_path / "Other.xodr").write_text("<OpenDRIVE/>")
    (tmp_path / "GridTown.xodr").write_text("<OpenDRIVE/>")
    manager = _reusing(
        monkeypatch,
        _MapsClient,
        backend=BACKEND_MINI_CARLA,
        mini_carla_maps_dir=str(tmp_path),
    )
    with caplog.at_level("WARNING"):
        manager.start()
    assert manager.reused
    assert "Other" in caplog.text and "mini_carla_maps_dir" in caplog.text
    assert "GridTown" not in caplog.text


def test_a_served_map_is_needed_though_the_maps_dir_has_it_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "NishishinjukuMap.xodr").write_text("<OpenDRIVE/>")
    manager = _reusing(
        monkeypatch,
        _MapsClient,
        backend=BACKEND_MINI_CARLA,
        mini_carla_maps_dir=str(tmp_path),
    )
    manager.serve_map("NishishinjukuMap", str(_XODR))
    with pytest.raises(RuntimeError, match="NishishinjukuMap"):
        manager.start()


def test_a_reused_mini_carla_that_offers_the_served_map_is_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Offers(_MapsClient):
        maps = ["Carla/Maps/GridTown", "NishishinjukuMap"]

    manager = _reusing(monkeypatch, _Offers, backend=BACKEND_MINI_CARLA)
    manager.serve_map("/Game/Carla/Maps/NishishinjukuMap", str(_XODR))
    manager.start()
    assert manager.reused


def test_a_reused_mini_carla_that_does_not_list_its_maps_is_reused_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _Silent(_MapsClient):
        def get_available_maps(self) -> list[str]:
            raise RuntimeError("time-out of 10000ms")

    manager = _reusing(monkeypatch, _Silent, backend=BACKEND_MINI_CARLA)
    manager.serve_map("NishishinjukuMap", str(_XODR))
    with caplog.at_level("WARNING"):
        manager.start()
    assert manager.reused
    assert "NishishinjukuMap" in caplog.text and "time-out" in caplog.text


def test_a_reused_mini_carla_serving_no_map_is_not_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Unasked(_MapsClient):
        def get_available_maps(self) -> list[str]:
            raise AssertionError("asked for maps though none is served")

    manager = _reusing(monkeypatch, _Unasked, backend=BACKEND_MINI_CARLA)
    manager.start()
    assert manager.reused


def test_a_reused_carla_is_not_asked_for_served_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Unasked(_MapsClient):
        def get_available_maps(self) -> list[str]:
            raise AssertionError("a CARLA server was asked for served maps")

    manager = _reusing(monkeypatch, _Unasked, backend=BACKEND_CARLA)
    manager._maps["NishishinjukuMap"] = str(_XODR)
    manager.start()
    assert manager.reused


class _Snapshot:
    def __init__(self, frame: int, ids: list[int], episode: int = 7) -> None:
        self.frame = frame
        self._ids = ids
        self.id = episode

    def has_actor(self, actor_id: int) -> bool:
        return actor_id in self._ids


class _Spectator:
    id = 1


class _LayoutClient:
    """A fake client of a running mini-carla whose snapshot (as the client
    reads it) is at :attr:`frame` and holds :attr:`ids`."""

    frame = 21
    ids: list[int] = [1, 18]
    id = 7  # the world's episode

    def __init__(self, host: str, port: int) -> None:
        pass

    def set_timeout(self, seconds: float) -> None:
        pass

    def get_world(self) -> "_LayoutClient":
        return self

    def get_snapshot(self) -> _Snapshot:
        return _Snapshot(self.frame, list(self.ids))

    def get_spectator(self) -> _Spectator:
        return _Spectator()


def _reusing_layout(
    monkeypatch: pytest.MonkeyPatch, client: type, **kwargs: Any
) -> CarlaServerManager:
    """A manager that finds *client*'s server running, checking only its
    snapshot layout."""
    monkeypatch.setattr(server.carla, "Client", client)
    monkeypatch.setattr(CarlaServerManager, "_check_client_matches", lambda self: None)
    monkeypatch.setattr(CarlaServerManager, "_check_served_maps", lambda self: None)
    monkeypatch.setattr(CarlaServerManager, "SNAPSHOT_WAIT_S", 0.0)
    manager = CarlaServerManager(host="127.0.0.1", port=2631, **kwargs)
    monkeypatch.setattr(manager, "_ping", lambda: True)
    return manager


def test_a_reused_mini_carla_of_another_carla_ref_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#3499: a mini-carla started without --carla-ref ue58-dev sends the 1.0
    snapshot, which the ue58-dev client reads without its actors."""

    class _OtherRef(_LayoutClient):
        ids: list[int] = []

    manager = _reusing_layout(monkeypatch, _OtherRef, backend=BACKEND_MINI_CARLA)
    with pytest.raises(RuntimeError, match="--carla-ref ue58-dev") as raised:
        manager.start()
    message = str(raised.value)
    assert "127.0.0.1:2631" in message and "let the run start" in message
    assert "does not match the ue58-dev client" in message
    assert not manager.reused


def test_a_reused_mini_carla_of_the_client_s_carla_ref_is_reused(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    manager = _reusing_layout(monkeypatch, _LayoutClient, backend=BACKEND_MINI_CARLA)
    with caplog.at_level("WARNING"):
        manager.start()
    assert manager.reused
    assert "carla-ref" not in caplog.text


def test_the_first_snapshot_of_a_reused_mini_carla_is_waited_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A synchronous mini-carla sends its first snapshot shortly after the
    client subscribes: the one read before it is frame 0."""

    class _Late(_LayoutClient):
        reads = 0
        ids: list[int] = []

        def get_snapshot(self) -> _Snapshot:
            _Late.reads += 1
            return _Snapshot(0 if _Late.reads < 3 else 1, [])

    manager = _reusing_layout(monkeypatch, _Late, backend=BACKEND_MINI_CARLA)
    monkeypatch.setattr(CarlaServerManager, "SNAPSHOT_WAIT_S", 5.0)
    with pytest.raises(RuntimeError, match="--carla-ref ue58-dev"):
        manager.start()
    assert _Late.reads == 3


def test_a_reused_mini_carla_that_sent_no_snapshot_is_reused_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A snapshot not arrived yet (frame 0) cannot tell, whatever its
    --carla-ref."""

    class _Unticked(_LayoutClient):
        frame = 0
        ids: list[int] = []

    manager = _reusing_layout(monkeypatch, _Unticked, backend=BACKEND_MINI_CARLA)
    with caplog.at_level("WARNING"):
        manager.start()
    assert manager.reused
    assert "--carla-ref ue58-dev" in caplog.text and "no world snapshot" in caplog.text


class _Reloading(_LayoutClient):
    """A mini-carla whose world another client reloads :attr:`reloads`
    times, each time between the read of a world (and its spectator) and of
    its snapshot, which is then the next world's."""

    reloads = 1
    worlds = 0

    def get_world(self) -> "_LayoutClient":
        cls = type(self)
        cls.worlds += 1
        reloaded = cls.worlds <= cls.reloads

        class _World(_LayoutClient):
            id = cls.worlds

            def get_snapshot(self) -> _Snapshot:
                if reloaded:  # the next world's spectator, not this one's
                    return _Snapshot(21, [5], episode=self.id + 1)
                return _Snapshot(21, [1], episode=self.id)

        return _World(self.host, self.port)

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port


def test_a_world_changed_between_the_reads_is_read_again(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Another client's load_world between get_spectator and the snapshot
    replaces the spectator: the miss is not the layout's."""

    class _Once(_Reloading):
        reloads = 1
        worlds = 0

    manager = _reusing_layout(monkeypatch, _Once, backend=BACKEND_MINI_CARLA)
    with caplog.at_level("WARNING"):
        manager.start()
    assert manager.reused
    assert "carla-ref" not in caplog.text


def test_a_spectator_changed_between_the_reads_is_read_again(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The world's id is the client's cached episode, which can lag the
    server's: a server already on a new episode names a new spectator while
    the id and the snapshot still say the old one."""

    class _Lagging(_LayoutClient):
        spectators = 0

        def get_snapshot(self) -> _Snapshot:
            # The old episode's snapshot, without the first spectator.
            return _Snapshot(21, [2], episode=self.id)

        def get_spectator(self) -> _Spectator:
            _Lagging.spectators += 1
            spectator = _Spectator()
            spectator.id = 1 if _Lagging.spectators == 1 else 2
            return spectator

    manager = _reusing_layout(monkeypatch, _Lagging, backend=BACKEND_MINI_CARLA)
    with caplog.at_level("WARNING"):
        manager.start()
    assert manager.reused
    assert "carla-ref" not in caplog.text
    # Read before the snapshot, then again after it, then for the retry.
    assert _Lagging.spectators == 3


def test_a_world_that_keeps_changing_is_reused_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _Always(_Reloading):
        reloads = 100
        worlds = 0

    manager = _reusing_layout(monkeypatch, _Always, backend=BACKEND_MINI_CARLA)
    with caplog.at_level("WARNING"):
        manager.start()
    assert manager.reused
    assert "kept changing" in caplog.text and "--carla-ref ue58-dev" in caplog.text


def test_a_reused_mini_carla_that_cannot_be_checked_is_reused_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _Silent(_LayoutClient):
        def get_world(self) -> "_LayoutClient":
            raise RuntimeError("time-out of 10000ms")

    manager = _reusing_layout(monkeypatch, _Silent, backend=BACKEND_MINI_CARLA)
    with caplog.at_level("WARNING"):
        manager.start()
    assert manager.reused
    assert "--carla-ref ue58-dev" in caplog.text and "time-out" in caplog.text


def test_a_reused_carla_is_not_checked_for_its_snapshot_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Unasked(_LayoutClient):
        def get_world(self) -> "_LayoutClient":
            raise AssertionError("a CARLA server was checked for its layout")

    manager = _reusing_layout(monkeypatch, _Unasked, backend=BACKEND_CARLA)
    manager.start()
    assert manager.reused
