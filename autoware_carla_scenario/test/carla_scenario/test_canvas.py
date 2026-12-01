"""Sensors rendered by carla_canvas (``canvas.config``): the run points
typesafe_carla's sensor plugin at carla_canvas before anything listens."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from autoware_carla_scenario.canvas import (
    CONFIG_ENV,
    INSTALL_HINT,
    PLUGIN_ENV,
    CanvasUnavailableError,
    use_canvas,
)
from autoware_carla_scenario.examples.run import apply_canvas, canvas_config


@pytest.fixture(autouse=True)
def _nothing_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test a process of its own, as far as use_canvas tells."""
    from autoware_carla_scenario import canvas as canvas_module

    monkeypatch.setattr(canvas_module, "_APPLIED", [])


@pytest.fixture
def canvas(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """carla_canvas installed, its plugin at a known path; the environment clean."""
    plugin = tmp_path / "libcarla_canvas_plugin.so"
    plugin.write_bytes(b"")
    module = types.ModuleType("carla_canvas.plugin")
    module.plugin_path = lambda: plugin  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "carla_canvas", types.ModuleType("carla_canvas"))
    monkeypatch.setitem(sys.modules, "carla_canvas.plugin", module)
    # Set, then removed: delenv on an unset variable records no undo, and
    # use_canvas writes os.environ itself -- without one, what it wrote would
    # outlive the test.
    for name in (CONFIG_ENV, PLUGIN_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return plugin


def test_no_config_leaves_the_sensors_to_carla(canvas: Path) -> None:
    import os

    assert use_canvas(None) is None
    assert use_canvas("") is None
    assert CONFIG_ENV not in os.environ
    assert PLUGIN_ENV not in os.environ


def test_a_config_points_typesafe_carla_at_carla_canvas(
    canvas: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    config = tmp_path / "lidarverse.yaml"
    config.write_text("renderer: {}\n")
    monkeypatch.chdir(tmp_path)
    assert use_canvas("lidarverse.yaml") == config
    assert os.environ[CONFIG_ENV] == str(config)
    assert os.environ[PLUGIN_ENV] == str(canvas)


def test_a_missing_file_or_client_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(CanvasUnavailableError, match="not a file"):
        use_canvas(tmp_path / "nowhere.yaml")
    config = tmp_path / "c.yaml"
    config.write_text("")
    monkeypatch.setitem(sys.modules, "carla_canvas.plugin", None)
    with pytest.raises(CanvasUnavailableError) as raised:
        use_canvas(config)
    assert INSTALL_HINT in str(raised.value)


def test_a_batch_names_one_config(canvas: Path, tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("")

    def cfg(path: object) -> Any:
        return OmegaConf.create({"canvas": {"config": path}})

    assert canvas_config(cfg(None), OmegaConf.create({})) is None
    assert canvas_config(cfg(str(config)), cfg(str(config))) == str(config)
    with pytest.raises(ValueError, match="2 canvas.config"):
        canvas_config(cfg(str(config)), cfg("other.yaml"))
    assert apply_canvas(cfg(str(config))) == config


def test_two_spellings_of_one_config_are_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compared by the file they resolve to, as use_canvas() does (#2703)."""
    (tmp_path / "a.yaml").write_text("")
    monkeypatch.chdir(tmp_path)

    def cfg(path: object) -> Any:
        return OmegaConf.create({"canvas": {"config": path}})

    assert (
        canvas_config(cfg("a.yaml"), cfg("./a.yaml"), cfg(str(tmp_path / "a.yaml")))
        == "a.yaml"
    )


def test_a_process_applies_one_config(canvas: Path, tmp_path: Path) -> None:
    """A Hydra basic sweeper's jobs run in one process, which loads the plugin
    once: ``canvas.config=a.yaml,null`` ran its second job with a.yaml's
    renderer (#2612).  The same file again, and none again, still run."""
    first = tmp_path / "a.yaml"
    first.write_text("")
    other = tmp_path / "b.yaml"
    other.write_text("")
    assert use_canvas(None) is None
    assert use_canvas(None) is None
    assert use_canvas(first) == first
    assert use_canvas(str(first)) == first
    with pytest.raises(CanvasUnavailableError, match="already applied"):
        use_canvas(other)
    with pytest.raises(CanvasUnavailableError, match="canvas.config is null"):
        use_canvas(None)


def test_a_config_under_an_unknown_home_is_refused_as_a_config_error() -> None:
    """A ValueError the run reports, not a RuntimeError traceback (#2703)."""
    with pytest.raises(ValueError, match="canvas.config"):
        canvas_config(
            OmegaConf.create({"canvas": {"config": "~no-such-user-2703/a.yaml"}})
        )
