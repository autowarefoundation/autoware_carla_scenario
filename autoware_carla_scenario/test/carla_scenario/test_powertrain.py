"""Unit tests for the Chaos powertrain model.

The expected values come from CARLA 0.10.0 runs with a Lincoln MKZ on Town10, carried
to a speed and then left on a pedal (``vehicle.lincoln.mkz``, 20 Hz synchronous).
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from autoware_carla_scenario.carla_release import CARLA_REF_ENV, MINI_CARLA_CLIENT_REF
from autoware_carla_scenario.utils.powertrain import (
    CREEP_THROTTLE,
    ENGINE_SPEED_RATE_PER_S,
    ChaosPowertrain,
)

from ._vehicle_physics import mkz_physics, mkz_powertrain

_KMH30 = 8.33


def test_the_torque_curve_is_read_as_chaos_samples_it() -> None:
    """21 samples over [0, max_rpm], each normalised by the curve's largest key;
    CARLA's MKZ curve is stored unsorted and searched as if it were not."""
    graph = mkz_powertrain().torque_graph
    assert len(graph) == 21
    assert graph[0] == pytest.approx(500.0 / 677.0)
    assert max(graph) == pytest.approx(0.999, abs=1e-3)


@pytest.mark.parametrize("max_rpm", [6500.0, 5920.351, 3729.927, 2568.895])
def test_the_torque_curve_steps_and_compares_in_float32(max_rpm: float) -> None:
    """UE steps a float32 up to ``max_rpm``, compared in float32 as numpy 2 does.

    At these top rpms the last float32 step lands just above ``max_rpm`` and at
    its float32: compared in float64 the curve would lose its last sample.
    """
    physics = mkz_physics()
    physics.max_rpm = max_rpm
    graph = ChaosPowertrain.from_physics_control(physics).torque_graph
    assert len(graph) == 21
    step, x, float64_samples = np.float32(max_rpm / 20), np.float32(0.0), 0
    while float(x) <= max_rpm:
        float64_samples += 1
        x = np.float32(x + step)
    assert max_rpm == 6500.0 or float64_samples == 20


@pytest.mark.parametrize("max_rpm", [0.0, 1e-45, -100.0])
def test_an_engine_without_a_top_rpm_gives_no_torque(max_rpm: float) -> None:
    """A step of 0 never reached max_rpm: the constructor hung (#3208).  A
    negative max_rpm, which steps away from it, is held to the same."""
    physics = mkz_physics()
    physics.max_rpm = max_rpm
    powertrain = ChaosPowertrain.from_physics_control(physics)
    assert powertrain.engine_torque(0.0) == 0.0
    assert powertrain.engine_torque(3000.0) == 0.0


@pytest.mark.parametrize(
    "max_rpm", [float("nan"), float("inf"), float("-inf"), 1e39, 1e40, -1e39]
)
def test_a_top_rpm_that_is_not_finite_is_refused(max_rpm: float) -> None:
    physics = mkz_physics()
    physics.max_rpm = max_rpm
    with pytest.raises(ValueError, match="finite max_rpm"):
        ChaosPowertrain.from_physics_control(physics)


def test_released_pedals_engine_brake_in_gear() -> None:
    """Measured: 8.33 -> 7.83 m/s over a second in first, throttle and brake at zero."""
    assert mkz_powertrain().acceleration(_KMH30, 0.0, 0.0, 1) == pytest.approx(
        -0.50, abs=0.03
    )


def test_any_throttle_takes_the_engine_braking_off() -> None:
    """Chaos engine-brakes only at a throttle of exactly zero; the creep is left to drag."""
    powertrain = mkz_powertrain()
    creep = powertrain.acceleration(_KMH30, CREEP_THROTTLE, 0.0, 1)
    assert -0.05 < creep < 0.0


@pytest.mark.parametrize(
    ("throttle", "measured"), [(0.2, 0.37), (0.4, 1.60), (0.7, 4.6)]
)
def test_throttle_goes_with_its_square(throttle: float, measured: float) -> None:
    """At 30 km/h in first, settled (the measured 0.7 still slewing in)."""
    got = mkz_powertrain().acceleration(_KMH30, throttle, 0.0, 1)
    assert got == pytest.approx(measured, rel=0.15)


def test_brakes_are_linear_in_the_pedal() -> None:
    powertrain = mkz_powertrain()
    a1 = powertrain.acceleration(_KMH30, CREEP_THROTTLE, 0.2, 1)
    a2 = powertrain.acceleration(_KMH30, CREEP_THROTTLE, 0.6, 1)
    assert a1 == pytest.approx(
        -1.35, abs=0.05
    )  # 4 x 1000 N·m x 0.2 / 0.355 m / 1696 kg, plus drag
    assert a2 - a1 == pytest.approx(2.0 * (a1 + 0.02), rel=0.02)


def test_traction_control_caps_a_full_throttle_pull_away() -> None:
    """Measured: an MKZ pulls at about 6.9 m/s² flat out in first, not the engine's 10."""
    assert mkz_powertrain().acceleration(_KMH30, 1.0, 0.0, 1) == pytest.approx(
        6.9, abs=0.3
    )


def test_a_higher_gear_pulls_less() -> None:
    powertrain = mkz_powertrain()
    first = powertrain.acceleration(_KMH30, 0.4, 0.0, 1)
    second = powertrain.acceleration(_KMH30, 0.4, 0.0, 2)
    assert 0.0 < second < first


def test_neutral_counts_as_first() -> None:
    """A throttle on a car in neutral puts it straight into first."""
    powertrain = mkz_powertrain()
    assert powertrain.pedals(1.0, _KMH30, 0) == powertrain.pedals(1.0, _KMH30, 1)


@pytest.mark.parametrize("acceleration", [-4.0, -1.0, -0.01, 0.0, 0.3, 1.5, 4.0])
@pytest.mark.parametrize("gear", [1, 2])
def test_pedals_settle_at_the_asked_acceleration(
    acceleration: float, gear: int
) -> None:
    powertrain = mkz_powertrain()
    throttle, brake = powertrain.pedals(acceleration, _KMH30, gear)
    assert powertrain.acceleration(_KMH30, throttle, brake, gear) == pytest.approx(
        acceleration, abs=1e-6
    )


def test_slowing_down_is_left_to_the_brakes() -> None:
    """Below coasting, the throttle stays at the creep: in gear, engine braking off."""
    throttle, brake = mkz_powertrain().pedals(-0.3, _KMH30, 1)
    assert throttle == CREEP_THROTTLE
    assert 0.0 < brake < 0.1


def test_beyond_the_powertrain_the_pedals_saturate() -> None:
    powertrain = mkz_powertrain()
    assert powertrain.pedals(20.0, _KMH30, 1) == (1.0, 0.0)
    assert powertrain.pedals(-20.0, _KMH30, 1) == (CREEP_THROTTLE, 1.0)


def test_holding_a_speed_takes_a_light_throttle() -> None:
    """Holding 30 km/h is a matter of drag: a few percent of throttle, no brake."""
    throttle, brake = mkz_powertrain().pedals(0.0, _KMH30, 1)
    assert CREEP_THROTTLE < throttle < 0.1
    assert brake == 0.0


def test_the_gear_after_pulling_away() -> None:
    """First up to 4000 rpm in first -- 11.6 m/s -- then second."""
    powertrain = mkz_powertrain()
    assert [powertrain.gear_for(v) for v in (0.0, 8.33, 11.5, 11.7, 18.0)] == [
        1,
        1,
        1,
        2,
        2,
    ]


def test_the_physics_control_is_read_live() -> None:
    """A physics control changed through CARLA's API changes the model."""
    physics = mkz_physics()
    heavier = mkz_physics()
    heavier.mass = 2 * physics.mass
    base = ChaosPowertrain.from_physics_control(physics)
    loaded = ChaosPowertrain.from_physics_control(heavier)
    assert loaded.acceleration(_KMH30, 0.3, 0.0, 1) < base.acceleration(
        _KMH30, 0.3, 0.0, 1
    )


def test_the_differential_picks_the_driven_wheels() -> None:
    physics = mkz_physics()
    assert ChaosPowertrain.from_physics_control(physics).driven_wheels == (0, 1)
    physics.differential_type = 3
    assert ChaosPowertrain.from_physics_control(physics).driven_wheels == (2, 3)
    physics.differential_type = 1
    assert ChaosPowertrain.from_physics_control(physics).driven_wheels == (0, 1, 2, 3)


def test_autoware_maps_have_its_layout() -> None:
    """Rows per pedal, columns per speed; more pedal, more acceleration (or less)."""
    powertrain = mkz_powertrain()
    speeds = [0.0, 2.78, 5.56, 8.33, 11.11, 13.89]
    accel = powertrain.accel_map(speeds, [0.0, 0.2, 0.5, 1.0])
    brake = powertrain.brake_map(speeds, [0.0, 0.3, 1.0])
    assert accel.shape == (4, 6) and brake.shape == (3, 6)
    assert np.all(np.diff(accel[:, 1:], axis=0) > 0.0)
    assert np.all(np.diff(brake[:, 1:], axis=0) < 0.0)


def test_a_vehicle_without_a_drivetrain_is_refused() -> None:
    physics = mkz_physics()
    physics.forward_gear_ratios = []
    with pytest.raises(ValueError):
        ChaosPowertrain.from_physics_control(physics)


def test_the_model_is_a_value() -> None:
    assert dataclasses.is_dataclass(mkz_powertrain())
    assert mkz_powertrain() == mkz_powertrain()


class _Follower:
    """A vehicle a follower drives, its wheels' friction as CARLA holds it."""

    def __init__(self) -> None:
        self.physics = mkz_physics()
        self.reads = 0

    def get_physics_control(self) -> object:
        self.reads += 1
        return self.physics


def test_a_powertrain_follows_the_wheel_grip_once_it_changes() -> None:
    """A follower built once keeps the grip the weather leaves (#2458)."""
    from autoware_carla_scenario.utils.powertrain import (
        follow_wheel_grip,
        note_wheel_friction_change,
    )

    actor = _Follower()
    powertrain = ChaosPowertrain.from_physics_control(actor.physics)
    # Nothing changed: the same powertrain, nothing asked of the server.
    assert follow_wheel_grip(powertrain, actor) is powertrain  # type: ignore[arg-type]
    assert actor.reads == 0
    for wheel in actor.physics.wheels:
        wheel.friction_force_multiplier = 3.5 * 0.5
    note_wheel_friction_change()
    followed = follow_wheel_grip(powertrain, actor)  # type: ignore[arg-type]
    assert followed.wheel_grip_n == pytest.approx(powertrain.wheel_grip_n * 0.5)
    assert followed.road_friction == powertrain.road_friction
    assert actor.reads == 1
    # Read once per change.
    assert follow_wheel_grip(followed, actor) is followed  # type: ignore[arg-type]
    assert actor.reads == 1


def test_an_unreadable_vehicle_keeps_its_powertrain() -> None:
    from autoware_carla_scenario.utils.powertrain import (
        follow_wheel_grip,
        note_wheel_friction_change,
    )

    powertrain = mkz_powertrain()
    note_wheel_friction_change()
    assert follow_wheel_grip(powertrain, object()) is powertrain  # type: ignore[arg-type]


def test_a_trajectory_follower_follows_its_vehicles_grip() -> None:
    from autoware_carla_scenario.driver.control import TrajectoryFollower
    from autoware_carla_scenario.utils.powertrain import note_wheel_friction_change

    actor = _Follower()
    follower = TrajectoryFollower(
        powertrain=ChaosPowertrain.from_physics_control(actor.physics)
    )
    before = follower.powertrain
    assert before is not None
    for wheel in actor.physics.wheels:
        wheel.friction_force_multiplier = 3.5 * 0.75
    note_wheel_friction_change()
    follower.follow_wheel_grip(actor)  # type: ignore[arg-type]
    assert follower.powertrain is not None
    assert follower.powertrain.wheel_grip_n == pytest.approx(before.wheel_grip_n * 0.75)
    TrajectoryFollower().follow_wheel_grip(actor)  # type: ignore[arg-type]


def test_carla_0_10_bodies_are_not_damped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The MKZ's coasting on CARLA 0.10 is engine braking and drag alone."""
    monkeypatch.setenv(CARLA_REF_ENV, "ue5-dev")
    powertrain = ChaosPowertrain.from_physics_control(mkz_physics())
    assert powertrain.linear_damping_per_s == 0.0


@pytest.mark.parametrize("ref", ["1.0", MINI_CARLA_CLIENT_REF])
def test_carla_1_bodies_are_damped_as_ue_damps_a_rigid_body(
    monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    """CARLA 1.0 (and mini-carla) damp a vehicle's body by UE's default, 0.01 per second."""
    monkeypatch.setenv(CARLA_REF_ENV, ref)
    damped = ChaosPowertrain.from_physics_control(mkz_physics())
    assert damped.linear_damping_per_s == pytest.approx(0.01)
    bare = dataclasses.replace(damped, linear_damping_per_s=0.0)
    # The body slows the car by 0.01 per second of its speed, whatever the pedals.
    for throttle, brake in ((0.0, 0.0), (CREEP_THROTTLE, 0.4), (0.4, 0.0)):
        assert damped.acceleration(_KMH30, throttle, brake, 1) == pytest.approx(
            bare.acceleration(_KMH30, throttle, brake, 1) - 0.01 * _KMH30
        )


@pytest.mark.parametrize("acceleration", [-2.45, -1.0, 0.0, 0.98])
def test_pedals_settle_at_the_asked_acceleration_on_a_damped_body(
    acceleration: float,
) -> None:
    """A model that leaves the damping out brakes a car harder than asked."""
    damped = dataclasses.replace(mkz_powertrain(), linear_damping_per_s=0.01)
    throttle, brake = damped.pedals(acceleration, _KMH30, 1)
    assert damped.acceleration(_KMH30, throttle, brake, 1) == pytest.approx(
        acceleration, abs=1e-6
    )
    if acceleration < 0.0:
        _, undamped_brake = mkz_powertrain().pedals(acceleration, _KMH30, 1)
        assert brake < undamped_brake


def test_a_powertrain_keeps_its_damping_when_it_follows_the_wheel_grip() -> None:
    from autoware_carla_scenario.utils.powertrain import (
        follow_wheel_grip,
        note_wheel_friction_change,
    )

    damped = dataclasses.replace(mkz_powertrain(), linear_damping_per_s=0.01)
    note_wheel_friction_change()
    assert follow_wheel_grip(damped, _Follower()).linear_damping_per_s == 0.01  # type: ignore[arg-type]


# -- the engine lagging the wheels -------------------------------------------------


def _falling_powertrain() -> ChaosPowertrain:
    """A made-up single-gear vehicle whose torque falls with rpm past 1000 rpm, as an
    electric motor's does past its base speed."""
    physics = mkz_physics()
    physics.torque_curve = [
        SimpleNamespace(x=x, y=y) for x, y in [(0.0, 1.0), (1000.0, 1.0), (5000.0, 0.2)]
    ]
    physics.max_torque = 400.0
    physics.max_rpm = 5000.0
    physics.idle_rpm = 100.0
    physics.forward_gear_ratios = [1.0]
    physics.final_ratio = 8.0
    return ChaosPowertrain.from_physics_control(physics, linear_damping_per_s=0.0)


def test_the_engine_closes_on_the_wheels_rpm_as_chaos_steps_it() -> None:
    """``FSimpleEngineSim::Simulate``, in gear: the engine's speed closes on the
    wheels' at 4 per second; one not known yet is taken as settled."""
    powertrain = _falling_powertrain()
    speed = 6.0
    settled = powertrain.engine_rpm_after(None, speed, 1, 0.05)
    assert settled == pytest.approx(speed / 0.355 * 60.0 / (2.0 * np.pi) * 8.0)
    after = powertrain.engine_rpm_after(1000.0, speed, 1, 0.05)
    assert settled - after == pytest.approx(
        (settled - 1000.0) * np.exp(-ENGINE_SPEED_RATE_PER_S * 0.05)
    )
    assert powertrain.engine_rpm_after(1000.0, speed, 1, 0.0) == 1000.0
    assert powertrain.engine_rpm_after(0.0, 0.0, 1, 10.0) == pytest.approx(100.0)


def test_pedals_push_from_where_the_engine_lags() -> None:
    """Speeding up, the engine turns slower than the wheels would have it; where its
    torque falls with rpm a lighter throttle gives the acceleration asked."""
    powertrain = _falling_powertrain()
    speed, asked = 6.0, 1.5
    settled = powertrain.engine_rpm_after(None, speed, 1, 0.05)
    lagging = settled - 150.0
    settled_throttle, _ = powertrain.pedals(asked, speed, 1)
    throttle, brake = powertrain.pedals(asked, speed, 1, lagging)
    assert throttle < settled_throttle
    assert powertrain.acceleration(speed, throttle, brake, 1, lagging) == pytest.approx(
        asked, abs=1e-9
    )
    # The settled engine is the one asked for without an rpm.
    assert powertrain.pedals(asked, speed, 1, settled) == powertrain.pedals(
        asked, speed, 1
    )


def test_a_trajectory_follower_pedals_from_where_the_engine_lags() -> None:
    """Speeding up along a plan, the follower's throttle is the one for the engine
    lagging the wheels, lighter where the torque falls with rpm than the settled
    engine's."""
    from autoware_carla_scenario.driver.control import ControlConfig, TrajectoryFollower
    from autoware_carla_scenario.driver.geometry import Pose, Trajectory

    powertrain = _falling_powertrain()
    follower = TrajectoryFollower(
        ControlConfig(longitudinal_controller="time_indexed"), powertrain
    )
    v0, accel, dt = 5.0, 1.5, 0.05

    def at(t: float) -> float:
        return v0 * t + 0.5 * accel * t * t

    command = None
    for k in range(40):
        now = k * dt
        plan = Trajectory.empty()
        for j in range(40):
            t = now + 0.1 * j
            plan.append(int(round(t * 1e6)), Pose.from_xyz_yaw(at(t), 0.0, 0.0, 0.0))
        speed = v0 + accel * now
        command = follower.step(
            plan,
            Pose.from_xyz_yaw(at(now), 0.0, 0.0, 0.0),
            speed,
            dt,
            now_us=int(round(now * 1e6)),
            gear=1,
        )
    assert command is not None
    settled, _ = powertrain.pedals(command.acceleration_mps2, speed, 1)
    assert command.throttle < settled - 0.005
    # Lagging the wheels as a ramp is lagged at the engine's rate.
    behind = powertrain.engine_rpm_after(
        None, speed, 1, dt
    ) - powertrain.engine_rpm_after(
        None, speed - accel / ENGINE_SPEED_RATE_PER_S, 1, dt
    )
    lagging, _ = powertrain.pedals(
        command.acceleration_mps2,
        speed,
        1,
        powertrain.engine_rpm_after(None, speed, 1, dt) - behind,
    )
    assert command.throttle == pytest.approx(lagging, abs=0.01)


def test_the_full_brake_s_least_deceleration_is_its_brakes_alone() -> None:
    """What a full brake gives with nothing else slowing the car: its
    brakes' force over its mass, which drag only adds to at speed."""
    from autoware_carla_scenario.utils.powertrain import CREEP_THROTTLE

    model = mkz_powertrain()
    least = model.full_brake_deceleration()
    assert least == pytest.approx(
        sum(model.wheel_brake_torques_nm) / model.wheel_radius_m / model.mass_kg
    )
    crawling = -model.acceleration(1e-3, CREEP_THROTTLE, 1.0, 1)
    assert crawling == pytest.approx(least, rel=1e-3)
    assert -model.acceleration(20.0, CREEP_THROTTLE, 1.0, 1) > least
