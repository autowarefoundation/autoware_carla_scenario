"""``rerun.lidar`` and ``rerun.cameras`` are refused before anything runs
when the case's ego cannot record them (#3580): only a driver entity writes
sensors into the recording, its LiDARs only with ``driver.send_renderer_data``
and its cameras only when it has some."""

from __future__ import annotations

import re
from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf

from .test_scenario_registry import _DummyScenario, _make_ego
from .test_video_removed import _shipped

_LIDAR_TOP = {"logical_id": "lidar_top"}

_LIDAR = ["rerun.enabled=true", "rerun.lidar=true"]
_CAMERAS = ["rerun.enabled=true", "rerun.cameras=true"]
_BOTH = ["rerun.enabled=true", "rerun.lidar=true", "rerun.cameras=true"]


def _cfg(overrides: list[str], **merged: Any) -> DictConfig:
    cfg = _shipped(overrides)
    if merged:
        cfg = OmegaConf.merge(cfg, merged)
    return cfg  # type: ignore[no-any-return]


def _driver(lidars: bool = True) -> dict[str, Any]:
    return {"driver": {"lidars": [_LIDAR_TOP] if lidars else []}}


@pytest.mark.parametrize("entity", ["autoware", "ros2", "hils"])
@pytest.mark.parametrize(
    ("switches", "keys"),
    [
        (_LIDAR, "rerun.lidar records"),
        (_CAMERAS, "rerun.cameras records"),
        (_BOTH, "rerun.lidar and rerun.cameras record"),
    ],
)
def test_an_ego_that_sends_no_sensors_records_none(
    entity: str, switches: list[str], keys: str
) -> None:
    """Whatever the driver settings: the ego is no driver entity."""
    from autoware_carla_scenario.examples import run

    cfg = _cfg([f"ego.entity={entity}", *switches], **_driver())
    off = " ".join(
        f"{key}=false"
        for key in ("rerun.lidar", "rerun.cameras")
        if f"{key}=true" in switches
    )
    message = (
        f"^{re.escape(keys)} the sensors an ego.entity=carla_driver sends its "
        rf"policy \(driver\.lidars, driver\.cameras\): ego\.entity={entity} "
        rf"sends none, so the recording would hold none; set {re.escape(off)}$"
    )
    with pytest.raises(run.RunConfigError, match=message):
        run.check_run_config(cfg)


@pytest.mark.parametrize(
    ("overrides", "merged", "message"),
    [
        # The shipped driver has no LiDAR.
        (
            [],
            {},
            r"^rerun\.lidar records the sweeps of the driver's LiDARs, and "
            r"driver\.lidars is empty: set driver\.lidars, or rerun\.lidar=false$",
        ),
        # LiDARs, attached only for the policy's renderer_data.
        (
            ["driver.send_renderer_data=false"],
            _driver(),
            r"^rerun\.lidar records the LiDAR sweeps of an ego\.entity=carla_driver "
            r"from its renderer_data: driver\.lidars needs "
            r"driver\.send_renderer_data$",
        ),
    ],
)
def test_a_driver_ego_without_its_lidars_records_no_sweep(
    overrides: list[str], merged: dict[str, Any], message: str
) -> None:
    from autoware_carla_scenario.examples import run

    cfg = _cfg(["ego.entity=carla_driver", *_LIDAR, *overrides], **merged)
    with pytest.raises(run.RunConfigError, match=message):
        run.check_run_config(cfg)
    # A batch names the case refused, whichever it is, even when another case
    # records the sweeps: each case is checked against its own switches, as
    # t4.enabled is.
    fine = _cfg(["ego.entity=carla_driver", *_LIDAR], **_driver())
    with pytest.raises(run.RunConfigError, match=r"^Bad: rerun\.lidar records"):
        run.check_batch_configs([fine, cfg], ["Fine", "Bad"])


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        [
            "server.fixed_delta_seconds=0.01",
            "driver.output_mode=control",
            "driver.policy_timestep_s=0.03",
        ],
    ],
)
def test_a_driver_ego_without_cameras_records_no_frame(overrides: list[str]) -> None:
    from autoware_carla_scenario.examples import run

    cfg = _cfg(["ego.entity=carla_driver", *_CAMERAS, "driver.cameras=[]", *overrides])
    message = (
        r"^rerun\.cameras records the frames of the driver's cameras, and "
        r"driver\.cameras is empty: set driver\.cameras, or rerun\.cameras=false$"
    )
    with pytest.raises(run.RunConfigError, match=message):
        run.check_run_config(cfg)


@pytest.mark.parametrize(
    ("overrides", "merged"),
    [
        # A driver ego with LiDARs and renderer data, and its default camera.
        (["ego.entity=carla_driver", *_BOTH], _driver()),
        (["ego.entity=carla_driver", *_LIDAR], _driver()),
        (["ego.entity=carla_driver", *_CAMERAS], {}),
        # Cameras need no renderer data.
        (["ego.entity=carla_driver", *_CAMERAS, "driver.send_renderer_data=false"], {}),
        # Nothing recorded asked for.
        (["ego.entity=carla_driver", "rerun.enabled=true"], {}),
        (["ego.entity=ros2", "rerun.enabled=true"], {}),
        # The switches of a case asking for no recording are not read.
        (["ego.entity=ros2", "rerun.lidar=true", "rerun.cameras=true"], {}),
        (["ego.entity=carla_driver", "rerun.lidar=true", "driver.cameras=[]"], {}),
        # Autopilot: checked once its scenario is built (below).
        (_BOTH, {}),
    ],
)
def test_what_records_or_asks_nothing_is_accepted(
    overrides: list[str], merged: dict[str, Any]
) -> None:
    from autoware_carla_scenario.examples import run

    cfg = _cfg(overrides, **merged)
    run.check_run_config(cfg)
    run.check_batch_configs([cfg, _shipped([])], ["a", "b"])


def _refused() -> type[Exception]:
    """What a refusal at build time is: a config error, as the checks'."""
    from autoware_carla_scenario.examples import run

    return run.RunConfigError


def _built(
    cfg: DictConfig,
    entity: Any = None,
    ego_type: Any = None,
    scenario_class: type[_DummyScenario] = _DummyScenario,
) -> Any:
    """Build *cfg* with an injected scenario whose own ego is *entity*, and
    its ``ego_type`` *ego_type* (the default ``EgoVehicle`` when ``None``)."""
    from autoware_carla_scenario.examples import run

    ego = _make_ego()
    scenario = scenario_class(ego)
    scenario.ego_entity = entity
    if ego_type is not None:
        scenario.ego_type = ego_type
    return run.build_scenario(cfg, build_scenario_fn=lambda _cfg: (ego, scenario))


def _driver_entity(**config: Any) -> Any:
    from autoware_carla_scenario import CarlaDriverEntity
    from autoware_carla_scenario.driver import DriverClientConfig

    return CarlaDriverEntity(DriverClientConfig.from_mapping(config))


@pytest.mark.parametrize(
    ("switches", "keys"),
    [(_LIDAR, "rerun.lidar records"), (_BOTH, "rerun.lidar and rerun.cameras record")],
)
def test_an_autopilot_scenario_without_a_driver_entity_is_refused_when_built(
    switches: list[str], keys: str
) -> None:
    cfg = _cfg(switches)
    with pytest.raises(
        _refused(),
        match=rf"^{re.escape(keys)} the sensors .*: ego\.entity=autopilot sends none",
    ):
        _built(cfg)
    # Nor does an entity the scenario builds that is no driver entity.
    from autoware_carla_scenario.entity.externally_driven import ExternallyDrivenEgo

    with pytest.raises(
        _refused(),
        match=r"ego\.entity=autopilot \(the scenario's ExternallyDrivenEgo\) sends none",
    ):
        _built(cfg, ExternallyDrivenEgo())


def test_an_autopilot_scenario_is_checked_against_its_own_driver_entity() -> None:
    """A scenario may bring its own driver entity: its config decides."""
    cfg = _cfg(_BOTH)
    _built(cfg, _driver_entity(lidars=[_LIDAR_TOP]))
    with pytest.raises(_refused(), match=r"^rerun\.lidar records the sweeps"):
        _built(cfg, _driver_entity())
    with pytest.raises(_refused(), match=r"driver\.lidars needs"):
        _built(cfg, _driver_entity(lidars=[_LIDAR_TOP], send_renderer_data=False))
    with pytest.raises(_refused(), match=r"^rerun\.cameras records the frames"):
        _built(cfg, _driver_entity(lidars=[_LIDAR_TOP], cameras=[]))
    # Asking for nothing: none is needed.
    _built(_cfg(["rerun.enabled=true"]))
    _built(_cfg(["rerun.lidar=true"]))


def test_a_driver_ego_replaces_the_scenarios_own_when_built() -> None:
    """``ego.entity=carla_driver``'s entity is the one checked."""
    cfg = _cfg(["ego.entity=carla_driver", *_LIDAR], **_driver())
    scenario = _built(cfg)[1]
    from autoware_carla_scenario import CarlaDriverEntity

    assert isinstance(scenario.ego_entity, CarlaDriverEntity)


def test_a_registered_autopilot_scenario_is_refused_when_built() -> None:
    """The issue's first case: the default ego of a registered scenario."""
    from autoware_carla_scenario.examples import run

    with pytest.raises(_refused(), match=r"ego\.entity=autopilot sends none"):
        run.build_scenario(_cfg(["typecheck=off", *_LIDAR]))
    run.build_scenario(_cfg(["typecheck=off", "rerun.enabled=true"]))


def test_an_autopilot_scenario_is_checked_against_its_ego_type() -> None:
    """With no ``ego_entity``, ``create_ego()`` builds ``ego_type``: a
    ``CarlaDriverEntity`` itself gets the default driver config, its one
    camera and no LiDAR."""
    from autoware_carla_scenario import CarlaDriverEntity
    from autoware_carla_scenario.entity.externally_driven import ExternallyDrivenEgo

    _built(_cfg(_CAMERAS), ego_type=CarlaDriverEntity)
    with pytest.raises(_refused(), match=r"^rerun\.lidar records the sweeps"):
        _built(_cfg(_BOTH), ego_type=CarlaDriverEntity)

    class _Configured(CarlaDriverEntity):
        """A subclass picks its own config: not known without building it."""

    _built(_cfg(_BOTH), ego_type=_Configured)
    with pytest.raises(
        _refused(),
        match=r"ego\.entity=autopilot \(the scenario's ExternallyDrivenEgo\) sends",
    ):
        _built(_cfg(_CAMERAS), ego_type=ExternallyDrivenEgo)


class _OwnEgo(_DummyScenario):
    """A scenario that spawns an ego of its own making."""

    def create_ego(self) -> Any:
        return super().create_ego()


def test_a_scenario_overriding_create_ego_is_not_checked() -> None:
    _built(_cfg(_BOTH), scenario_class=_OwnEgo)


def test_a_batch_names_the_case_refused_when_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal at build time reads as the checks': ``<case>: ...``."""
    from autoware_carla_scenario.examples import run

    calls: list[str] = []
    build_scenario = run.build_scenario

    def build(cfg: DictConfig, **_: Any) -> Any:
        calls.append("built")
        ego = _make_ego()
        scenario = _DummyScenario(ego)
        return build_scenario(cfg, build_scenario_fn=lambda _cfg: (ego, scenario))

    monkeypatch.setattr(run, "build_scenario", build)
    fine = _cfg(["rerun.enabled=true"])
    bad = _cfg(_LIDAR)
    with pytest.raises(
        run.RunConfigError, match=r"^Bad: rerun\.lidar records the sensors"
    ):
        run._build_batch_scenarios([fine, bad], ["Fine", "Bad"])
    assert calls == ["built", "built"]
