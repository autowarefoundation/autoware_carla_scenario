"""Unit tests for Autoware's lateral chain (driver/autoware_lateral.py): the config,
the MPC, the TSO, the publish delay and the localization lag."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from autoware_carla_scenario.driver.autoware_lateral import (
    DEFAULT_MPC_PARAM_FILE,
    DEFAULT_TSO_PARAM_FILE,
    AutowareLateralChain,
    LateralChainConfig,
    MpcLateralController,
    MpcReference,
    load_mpc_params,
    load_tso_params,
    tso_optimized_points,
)
from autoware_carla_scenario.driver.base import DriverClientConfig
from autoware_carla_scenario.driver.control import (
    ControlConfig,
    TrajectoryFollower,
    VehicleCommand,
)
from autoware_carla_scenario.driver.geometry import Pose, Trajectory
from autoware_carla_scenario.scenario_config import DriverLateralSpec

from ._vehicle_physics import mkz_powertrain

_L = 2.75


def _straight(speed: float = 5.0, seconds: float = 6.0, dt: float = 0.1) -> np.ndarray:
    """A node trajectory along +x: x, y, yaw, v, a, t, steer, yaw rate."""
    t = dt * np.arange(round(seconds / dt) + 1)
    pts = np.zeros((len(t), 8))
    pts[:, 0] = speed * t
    pts[:, 3] = speed
    pts[:, 5] = t
    return pts


def _arc(
    radius: float, speed: float = 5.0, seconds: float = 6.0, dt: float = 0.1
) -> np.ndarray:
    """A node trajectory turning left on a circle of *radius* from the origin, heading +x."""
    t = dt * np.arange(round(seconds / dt) + 1)
    phi = speed * t / radius
    pts = np.zeros((len(t), 8))
    pts[:, 0] = radius * np.sin(phi)
    pts[:, 1] = radius * (1.0 - np.cos(phi))
    pts[:, 2] = phi
    pts[:, 3] = speed
    pts[:, 5] = t
    return pts


def _plan(pts: np.ndarray, stamp_us: int) -> Trajectory:
    """*pts* as a policy's plan stamped *stamp_us*, the anchor at the stamp first."""
    plan = Trajectory.empty()
    for row in pts:
        plan.append(
            stamp_us + int(round(row[5] * 1e6)),
            Pose.from_xyz_yaw(float(row[0]), float(row[1]), 0.0, float(row[2])),
        )
    return plan


# -- config -----------------------------------------------------------------------


def test_the_default_is_pure_pursuit() -> None:
    config = LateralChainConfig.from_mapping({})
    assert config == LateralChainConfig()
    assert not config.enabled


def test_the_schema_mirrors_the_config() -> None:
    spec = {f.name: f.default for f in dataclasses.fields(DriverLateralSpec)}
    runtime = {f.name: f.default for f in dataclasses.fields(LateralChainConfig)}
    assert spec == runtime


def test_the_config_names_the_key_it_refuses() -> None:
    with pytest.raises(ValueError, match="^controller must be one of"):
        LateralChainConfig.from_mapping({"controller": "stanley"})
    with pytest.raises(ValueError, match="^publish_delay_s must be zero or more"):
        LateralChainConfig.from_mapping({"publish_delay_s": -0.1})
    with pytest.raises(ValueError, match="^wheelbase_m must be a number"):
        LateralChainConfig.from_mapping({"wheelbase_m": True})
    with pytest.raises(ValueError, match="^lookahead: Unknown LateralChainConfig"):
        LateralChainConfig.from_mapping({"lookahead": 1.0})
    with pytest.raises(ValueError, match="^tso_bounds must be true or false"):
        LateralChainConfig.from_mapping({"tso_bounds": "yes"})


def test_a_null_value_is_the_default() -> None:
    config = LateralChainConfig.from_mapping(
        {"mpc_param_file": None, "publish_delay_s": None}
    )
    assert config == LateralChainConfig()


def test_run_names_the_lateral_section() -> None:
    from autoware_carla_scenario.examples.run import _lateral_config

    assert _lateral_config({"lateral": None}) == LateralChainConfig()
    with pytest.raises(ValueError, match="^driver.lateral must be a mapping"):
        _lateral_config({"lateral": "mpc"})
    with pytest.raises(ValueError, match="^driver.lateral.controller must be one of"):
        _lateral_config({"lateral": {"controller": "stanley"}})


def test_an_int_is_taken_as_a_float() -> None:
    config = LateralChainConfig.from_mapping(
        {"controller": "mpc", "publish_delay_s": 0}
    )
    assert config.enabled
    assert config.publish_delay_s == 0.0
    assert isinstance(config.publish_delay_s, float)


def test_the_driver_client_ignores_the_lateral_section() -> None:
    DriverClientConfig.from_mapping({"lateral": {"controller": "mpc"}})


def test_the_bundled_parameter_files_load() -> None:
    mpc, stop = load_mpc_params(DEFAULT_MPC_PARAM_FILE)
    assert (mpc.N, mpc.dt, mpc.input_delay) == (30, 0.1, 0.3)
    assert mpc.low_k == 0.03
    assert stop.slew
    tso = load_tso_params(DEFAULT_TSO_PARAM_FILE)
    assert (tso.w_lon, tso.w_dr, tso.a_lat_max) == (0.1, 1.0, 1.0)
    assert tso.tc is not None and tso.tc["lat"] == 2.0


# -- MPC --------------------------------------------------------------------------


def test_the_mpc_steers_back_onto_the_path() -> None:
    params, _ = load_mpc_params(DEFAULT_MPC_PARAM_FILE)
    reference = MpcReference(_straight(), 0.0, params)
    left = MpcLateralController(params)
    left.reset(0.0)
    right = MpcLateralController(params)
    right.reset(0.0)
    # 0.5 m left of the path steers right, 0.5 m right steers left.
    assert left.step(reference, 0.1, (0.5, 0.5, 0.0), 0.0) < 0.0
    assert right.step(reference, 0.1, (0.5, -0.5, 0.0), 0.0) > 0.0
    assert left.last["lat"] == pytest.approx(0.5)


def test_the_mpc_feeds_forward_a_curve() -> None:
    params, _ = load_mpc_params(DEFAULT_MPC_PARAM_FILE)
    radius = 20.0
    reference = MpcReference(_arc(radius), 0.0, params)
    mpc = MpcLateralController(params)
    steer = math.atan(_L / radius)
    mpc.reset(steer)
    command = steer
    for _ in range(20):
        command = mpc.step(reference, 0.0, (0.0, 0.0, 0.0), steer)
    assert command == pytest.approx(steer, abs=0.03)


# -- TSO --------------------------------------------------------------------------


def test_the_tso_puts_the_curve_s_steering_on_the_plan() -> None:
    q = load_tso_params(DEFAULT_TSO_PARAM_FILE)
    q.bounds = True
    q.upstream_short = True
    q.v0_from_ego = True
    radius = 30.0  # 5 m/s: 0.83 m/s^2, inside the 1.0 m/s^2 bound
    steer = math.atan(_L / radius)
    out, _, _, status = tso_optimized_points(q, _arc(radius), 5.0, steer, 0.0, _L)
    assert status > 0
    assert out.shape[1] == 8
    assert out[0, 5] == pytest.approx(0.1)
    assert np.allclose(out[5:40, 6], steer, atol=0.01)
    assert np.allclose(out[:, 3], 5.0, atol=0.2)


def _braking(v0: float = 10.0, a: float = -3.0, seconds: float = 6.0) -> np.ndarray:
    """A node trajectory along +x braking from *v0* at *a* to a stop."""
    t = 0.1 * np.arange(round(seconds / 0.1) + 1)
    stop = min(-v0 / a, seconds)
    tt = np.minimum(t, stop)
    pts = np.zeros((len(t), 8))
    pts[:, 0] = v0 * tt + 0.5 * a * tt**2
    pts[:, 3] = v0 + a * tt
    pts[:, 4] = np.where(t < stop, a, 0.0)
    pts[:, 5] = t
    return pts


def _tso_file(tmp_path: Path, min_jerk: Optional[str]) -> Path:
    """The bundled TSO file with *min_jerk* as its min_jerk_mps3 line (None: none)."""
    lines = DEFAULT_TSO_PARAM_FILE.read_text(encoding="utf-8").splitlines()
    (i,) = [k for k, line in enumerate(lines) if "min_jerk_mps3:" in line]
    if min_jerk is None:
        del lines[i]
    else:
        lines[i] = lines[i].split(":")[0] + ": " + min_jerk
    path = tmp_path / "tso.param.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_the_tso_honours_an_asymmetric_jerk_bound(tmp_path: Path) -> None:
    q = load_tso_params(_tso_file(tmp_path, "-1.0"))
    assert (q.j_min, q.j_max) == (-1.0, 5.0)
    symmetric = dataclasses.replace(q, j_min=-q.j_max)
    for params in (q, symmetric):
        params.bounds = True
        params.upstream_short = True
        params.v0_from_ego = True
    # Braking at 3 m/s^2 from 10 m/s and no acceleration yet: the symmetric bound
    # lets the jerk reach below -1 m/s^3, the file's minimum does not.
    _, u_free, _, _ = tso_optimized_points(
        symmetric, _braking(seconds=3.0), 10.0, 0.0, 0.0, _L
    )
    assert u_free[:, 0].min() < -1.5
    _, u, _, _ = tso_optimized_points(q, _braking(seconds=3.0), 10.0, 0.0, 0.0, _L)
    assert u[:, 0].min() >= -1.0 - 1e-9
    assert u[:, 0].max() <= 5.0 + 1e-9


def test_a_tso_file_without_a_minimum_jerk_keeps_the_symmetric_bound(
    tmp_path: Path,
) -> None:
    q = load_tso_params(_tso_file(tmp_path, None))
    assert (q.j_min, q.j_max) == (-5.0, 5.0)


@pytest.mark.parametrize("min_jerk", ["1.0", "6.0"])
def test_a_tso_file_s_minimum_jerk_must_be_below_zero_and_the_maximum(
    tmp_path: Path, min_jerk: str
) -> None:
    with pytest.raises(ValueError, match="min_jerk_mps3"):
        load_tso_params(_tso_file(tmp_path, min_jerk))


# -- the chain --------------------------------------------------------------------


@pytest.mark.parametrize("optimizer", ["none", "tso"])
def test_a_plan_is_steered_once_it_is_published(optimizer: str) -> None:
    config = LateralChainConfig(controller="mpc", trajectory_optimizer=optimizer)
    chain = AutowareLateralChain(config)
    stamp = 1_000_000
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    chain.submit(_plan(_arc(20.0), stamp), stamp, pose, 5.0, 0.0, 0.0)
    # Published 78 ms after its stamp: not at the next 50 ms tick, at the one after.
    assert chain.step(stamp + 50_000, pose, 5.0, 0.0) is None
    assert chain.published(stamp + 50_000) is None
    command = chain.step(stamp + 100_000, pose, 5.0, 0.0)
    assert command is not None and command > 0.0
    published = chain.published(stamp + 100_000)
    assert published is not None
    assert published.trajectory.timestamps_us[0] == stamp
    if optimizer == "tso":
        assert published.velocities is not None
        assert published.points.shape[1] == 8
        assert np.any(published.points[:, 6] > 0.05)
    else:
        assert published.velocities is None


def test_the_mpc_ticks_on_its_own_clock() -> None:
    config = LateralChainConfig(
        controller="mpc", trajectory_optimizer="none", publish_delay_s=0.0
    )
    chain = AutowareLateralChain(config)
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    chain.submit(_plan(_straight(), 0), 0, pose, 5.0, 0.0, 0.0)
    for k in range(21):  # 1 s of 50 ms ticks
        chain.step(k * 50_000, pose, 5.0, 0.0)
    # 0, 0.03, ..., 0.99: 34 MPC ticks in a second of CARLA's 21.
    assert chain.tick_count == 34


def test_the_localization_trails_the_vehicle() -> None:
    config = LateralChainConfig(controller="mpc", localization_lag_s=0.03)
    chain = AutowareLateralChain(config)
    chain._localization(0.0, Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0))
    x, y, yaw = chain._localization(0.05, Pose.from_xyz_yaw(1.0, 0.5, 0.0, 0.1))
    assert (x, y, yaw) == pytest.approx((0.4, 0.2, 0.04))


def _plan_with_a_nan(pts: np.ndarray, stamp_us: int) -> Trajectory:
    """*pts* as a plan, its fifth point's y not a number."""
    plan = Trajectory.empty()
    for i, row in enumerate(pts):
        plan.append(
            stamp_us + int(round(row[5] * 1e6)),
            Pose.from_xyz_yaw(
                float(row[0]), math.nan if i == 4 else float(row[1]), 0.0, 0.0
            ),
        )
    return plan


def test_a_non_finite_first_plan_is_refused(caplog: pytest.LogCaptureFixture) -> None:
    """#2744: with nothing to fall back on, a NaN plan used to reach the MPC and
    leave every later command NaN, even after good plans."""
    chain = AutowareLateralChain(LateralChainConfig(controller="mpc"))
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    with caplog.at_level("WARNING"):
        chain.submit(_plan_with_a_nan(_straight(), 0), 0, pose, 5.0, 0.0, 0.0)
        chain.submit(_plan_with_a_nan(_straight(), 50_000), 50_000, pose, 5.0, 0.0, 0.0)
    assert caplog.text.count("refused a plan") == 1  # once a run, not per plan
    assert chain.step(200_000, pose, 5.0, 0.0) is None  # nothing was published
    chain.submit(_plan(_straight(), 100_000), 100_000, pose, 5.0, 0.0, 0.0)
    for now in range(200_000, 600_000, 50_000):
        command = chain.step(now, pose, 5.0, 0.0)
        assert command is not None and math.isfinite(command)


def _plan_reaching(x_m: float, stamp_us: int) -> Trajectory:
    """:func:`_straight` as a plan, a last point added 0.1 s on at ``x = x_m``."""
    plan = _plan(_straight(), stamp_us)
    plan.append(plan.timestamps_us[-1] + 100_000, Pose.from_xyz_yaw(x_m, 0.0, 0.0, 0.0))
    return plan


@pytest.mark.parametrize("far", [1e303, -1e160, math.nextafter(1e8, math.inf)])
def test_a_plan_beyond_the_position_limit_keeps_the_previous_one(
    far: float, caplog: pytest.LogCaptureFixture
) -> None:
    """#4088: finite, but beyond any map: refused as a non-finite plan is, with a
    warning of its own once a run, and the previous plan kept."""
    config = LateralChainConfig(controller="mpc", trajectory_optimizer="none")
    chain = AutowareLateralChain(config)
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    chain.submit(_plan(_straight(), 0), 0, pose, 5.0, 0.0, 0.0)
    good = chain.published(100_000)
    assert good is not None
    with caplog.at_level("WARNING"):
        for stamp in (100_000, 150_000):
            chain.submit(_plan_reaching(far, stamp), stamp, pose, 5.0, 0.0, 0.0)
    assert [record.getMessage() for record in caplog.records] == [
        "Autoware's lateral chain refused a plan with a position beyond 1e+08 m "
        "(asked for at 100000 us); it keeps the previous one (warned once a run)"
    ]
    for now in range(150_000, 400_000, 50_000):
        command = chain.step(now, pose, 5.0, 0.0)
        assert command is not None and math.isfinite(command)
    assert chain.published(400_000) is good


def test_a_first_plan_beyond_the_position_limit_publishes_nothing() -> None:
    chain = AutowareLateralChain(LateralChainConfig(controller="mpc"))
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    chain.submit(_plan_reaching(1e303, 0), 0, pose, 5.0, 0.0, 0.0)
    assert chain.step(200_000, pose, 5.0, 0.0) is None


def test_a_plan_at_the_position_limit_is_not_refused_by_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The limit itself (1e8 m) is kept.  Only the submit is checked, with the
    TSO: a path that long has a cost of its own, which the limit does not bound
    (without the TSO, the MPC's reference resamples all of it every 0.1 m;
    #4089)."""
    chain = AutowareLateralChain(LateralChainConfig(controller="mpc"))
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    with caplog.at_level("WARNING"):
        chain.submit(_plan_reaching(1e8, 0), 0, pose, 5.0, 0.0, 0.0)
    assert "position beyond" not in caplog.text


def test_a_non_finite_plan_keeps_the_previous_one() -> None:
    config = LateralChainConfig(controller="mpc", trajectory_optimizer="none")
    chain = AutowareLateralChain(config)
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    chain.submit(_plan(_straight(), 0), 0, pose, 5.0, 0.0, 0.0)
    good = chain.published(100_000)
    chain.submit(_plan_with_a_nan(_straight(), 100_000), 100_000, pose, 5.0, 0.0, 0.0)
    for now in range(100_000, 400_000, 50_000):
        command = chain.step(now, pose, 5.0, 0.0)
        assert command is not None and math.isfinite(command)
    assert chain.published(400_000) is good
    chain.submit(_plan(_straight(), 400_000), 400_000, pose, 5.0, 0.0, 0.0)
    for now in range(400_000, 800_000, 50_000):
        command = chain.step(now, pose, 5.0, 0.0)
        assert command is not None and math.isfinite(command)


@pytest.mark.parametrize("how", ["equal", "decreasing"])
def test_a_plan_whose_timestamps_do_not_increase_keeps_the_previous_one(
    how: str, caplog: pytest.LogCaptureFixture
) -> None:
    """#2839: equal or decreasing stamps were read as 1e6 m/s speeds."""
    config = LateralChainConfig(controller="mpc", trajectory_optimizer="none")
    chain = AutowareLateralChain(config)
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    chain.submit(_plan(_straight(), 0), 0, pose, 5.0, 0.0, 0.0)
    good = chain.published(100_000)
    assert good is not None
    pts = _straight()
    count = len(pts)
    if how == "equal":
        pts[1:, 5] = 0.1
    else:
        pts[1:, 5] = 0.1 * (count - np.arange(1, count))
    with caplog.at_level("WARNING"):
        chain.submit(_plan(pts, 100_000), 100_000, pose, 5.0, 0.0, 0.0)
        chain.submit(_plan(pts, 150_000), 150_000, pose, 5.0, 0.0, 0.0)
    assert caplog.text.count("timestamps do not strictly increase") == 1
    for now in range(100_000, 400_000, 50_000):
        command = chain.step(now, pose, 5.0, 0.0)
        assert command is not None and math.isfinite(command)
    assert chain.published(400_000) is good


def _track_published(chain: AutowareLateralChain, now_us: int) -> VehicleCommand:
    """What the follower does with *chain*'s published plan at *now_us*, as the
    driver entity hands it over, the ego at 10 m/s."""
    published = chain.published(now_us)
    assert published is not None
    stamps = published.trajectory.timestamps_us
    assert all(later > earlier for earlier, later in zip(stamps, stamps[1:]))
    follower = TrajectoryFollower(ControlConfig(), mkz_powertrain())
    return follower.step(
        published.trajectory,
        Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0),
        10.0,
        0.05,
        yaw_rate_rps=0.0,
        now_us=now_us,
        plan_velocities_mps=published.velocities,
        plan_accelerations_mps2=published.accelerations,
    )


@pytest.mark.parametrize("failure", ["too_short", "failed_solve"])
def test_the_tso_s_unchanged_input_is_tracked_not_held(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2839 review: a TSO fallback to its input, which already leads with the ego
    point at t = 0, used to prepend a second one: the stamp published twice, which
    the follower's timestamp check would refuse, holding the ego."""
    import autoware_carla_scenario.driver.autoware_lateral as lateral  # noqa: PLC0415

    chain = AutowareLateralChain(
        LateralChainConfig(controller="mpc", trajectory_optimizer="tso")
    )
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    stamp = 1_000_000
    if failure == "too_short":
        pts = _straight(speed=10.0, seconds=0.05, dt=0.05)  # shorter than a stage
    else:
        pts = _straight(speed=10.0)

        def fail(*args: object, **kwargs: object) -> tuple:
            raise np.linalg.LinAlgError("no solution")

        monkeypatch.setattr(lateral, "tso_optimized_points", fail)
    chain.submit(_plan(pts, stamp), stamp, pose, 10.0, 0.0, 0.0)
    command = _track_published(chain, stamp + 100_000)
    assert command.target_speed_mps == pytest.approx(10.0, rel=0.05)
    assert command.throttle > 0.0


def test_a_non_finite_mpc_command_is_not_kept(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A NaN out of the MPC keeps the previous command and resets the MPC's memory
    to it, so the next tick's command is finite again."""
    config = LateralChainConfig(
        controller="mpc", trajectory_optimizer="none", publish_delay_s=0.0
    )
    chain = AutowareLateralChain(config)
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    chain.submit(_plan(_arc(20.0), 0), 0, pose, 5.0, 0.0, 0.0)
    before = chain.step(0, pose, 5.0, 0.0)
    assert before is not None and math.isfinite(before)
    solve = chain.mpc.step

    def poisoned(*args: object, **kwargs: object) -> float:
        solve(*args, **kwargs)  # type: ignore[arg-type]
        chain.mpc.lpf = math.nan
        chain.mpc.prev = math.nan
        return math.nan

    monkeypatch.setattr(chain.mpc, "step", poisoned)
    with caplog.at_level("WARNING"):
        assert chain.step(30_000, pose, 5.0, 0.0) == before
        assert chain.step(60_000, pose, 5.0, 0.0) == before
    assert caplog.text.count("non-finite steering command") == 1
    assert chain.mpc.lpf == before and chain.mpc.prev == before
    assert all(u == before for u in chain.mpc.buf)
    monkeypatch.undo()
    after = chain.step(90_000, pose, 5.0, 0.0)
    assert after is not None and math.isfinite(after)


def test_a_non_finite_tso_solution_is_a_failed_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A NaN solution is not kept to warm-start the next solve, nor to stand in
    for a failed one: the good plans after it are published."""
    import autoware_carla_scenario.driver.autoware_lateral as lateral  # noqa: PLC0415

    chain = AutowareLateralChain(LateralChainConfig(controller="mpc"))
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    chain.submit(_plan(_straight(), 0), 0, pose, 5.0, 0.0, 0.0)
    solve = lateral.tso_optimized_points

    def poisoned(*args: object, **kwargs: object) -> tuple:
        pts, u, X, status = solve(*args, **kwargs)  # type: ignore[arg-type]
        return pts * np.nan, u * np.nan, X * np.nan, status

    monkeypatch.setattr(lateral, "tso_optimized_points", poisoned)
    chain.submit(_plan(_straight(), 50_000), 50_000, pose, 5.0, 0.0, 0.0)
    monkeypatch.undo()
    assert chain.tso is not None
    assert chain.tso._u_prev is not None and np.isfinite(chain.tso._u_prev).all()
    before = chain.published(10**7)
    for k in range(2, 5):
        chain.submit(_plan(_straight(), k * 50_000), k * 50_000, pose, 5.0, 0.0, 0.0)
    after = chain.published(10**7)
    assert after is not before and after is not None
    assert after.trajectory.timestamps_us[0] == 4 * 50_000
    assert np.isfinite(after.points).all()


def test_a_non_finite_measured_steer_does_not_start_the_mpc_at_nan() -> None:
    config = LateralChainConfig(
        controller="mpc", trajectory_optimizer="none", publish_delay_s=0.0
    )
    chain = AutowareLateralChain(config)
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    chain.submit(_plan(_arc(20.0), 0), 0, pose, 5.0, 0.0, 0.0)
    chain.step(0, pose, 5.0, math.nan)
    assert math.isfinite(chain._cmd_prev)
    assert chain.mpc.lpf is not None and math.isfinite(chain.mpc.lpf)
    command = chain.step(100_000, pose, 5.0, 0.0)
    assert command is not None and math.isfinite(command)


def test_reset_forgets_the_plans() -> None:
    chain = AutowareLateralChain(LateralChainConfig(controller="mpc"))
    pose = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    chain.submit(_plan(_straight(), 0), 0, pose, 5.0, 0.0, 0.0)
    chain.reset()
    assert chain.step(500_000, pose, 5.0, 0.0) is None
