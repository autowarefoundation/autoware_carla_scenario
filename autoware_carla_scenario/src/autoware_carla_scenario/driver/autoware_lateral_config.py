"""The settings of Autoware's lateral control chain (driver.autoware_lateral).

What of the chain needs neither NumPy nor SciPy, so the library check compiles
it (docs/typecheck.md): ``driver.lateral``'s config (:class:`LateralChainConfig`,
the controllers and optimizers it names), the MPC's and its stop handling's
parameters (:class:`MpcParams`, :class:`MpcStopParams`) with the weights the MPC
takes at a curvature and its short-segment test, and the TSO's
(:class:`TsoParams`).  :mod:`~autoware_carla_scenario.driver.autoware_lateral`
re-exports every name, where they have always been imported from, and reads
the parameter files into them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = [
    "LATERAL_CONTROLLERS",
    "TRAJECTORY_OPTIMIZERS",
    "LateralChainConfig",
    "MpcParams",
    "MpcStopParams",
    "TsoParams",
]

#: The lateral controllers :attr:`LateralChainConfig.controller` names.
LATERAL_CONTROLLERS: Tuple[str, ...] = ("pure_pursuit", "mpc")
#: The optimizers :attr:`LateralChainConfig.trajectory_optimizer` names.
TRAJECTORY_OPTIMIZERS: Tuple[str, ...] = ("none", "tso")


@dataclass(frozen=True)
class LateralChainConfig:
    """``driver.lateral``: which lateral chain steers the driver policy's plan.

    The defaults past :attr:`controller` are the X2's, as OnePlanner's closed-loop
    replay runs them (its README's command line): ``OPT=tso TSO_V0=ego OPT_T0=1
    TSO_SEMANTICS=upstream TSO_BOUNDS=1 MPC_COMPANION=1 PLANT_PUB_S=0.078
    PLANT_EKF_LAG_S=0.03``, the MPC on ``params/mpc.param.yaml`` with a 2.75 m
    wheelbase and the TSO on ``params/tso.param.yaml``.

    Raises:
        ValueError: If a field is out of its domain.
    """

    controller: str = "pure_pursuit"
    """``"pure_pursuit"``: :class:`~.control.TrajectoryFollower`'s own steering, and
    nothing else of this config is read.  ``"mpc"``: :mod:`.autoware_lateral`'s chain."""

    trajectory_optimizer: str = "tso"
    """``"tso"``: the plan goes through the TrajectoryTimeSequenceRawOptimizer before it
    is published (``OPT=tso``).  ``"none"``: the plan is published as the e2e node
    publishes it, an ego point at its stamp first."""

    mpc_param_file: str = ""
    """The MPC's ROS parameter file; empty: the bundled X2 file."""

    tso_param_file: str = ""
    """The TSO's ROS parameter file; empty: the bundled X2 file (``TSO_PARAM``)."""

    wheelbase_m: float = 2.75
    """The wheelbase the MPC and the TSO model the vehicle with (the JPNTAXI
    vehicle_info the node checks), not CARLA's vehicle's."""

    publish_delay_s: float = 0.078
    """From the plan's stamp to the MPC taking it (``PLANT_PUB_S``; 78 ms on the bags)."""

    localization_lag_s: float = 0.03
    """How far the pose the MPC reads trails the vehicle (``PLANT_EKF_LAG_S``; the EKF's
    30 ms).  The policy is told the vehicle's own pose, as before."""

    ctrl_period_s: float = 0.03
    """The MPC's period.  It ticks on its own clock; CARLA steps every 0.05 s, so a
    step runs the ticks that fell due within it, on the pose at the step."""

    mpc_companion: bool = True
    """The MPC stop handling the TSO's parameter file says must go with enabling it
    (``MPC_COMPANION=1``: no steer hold on stop, no confidence slew limit)."""

    tso_v0_from_ego: bool = True
    """The OCP's initial speed is the ego's measured speed (``TSO_V0=ego``); off, the
    mean chord speed of the plan's first stages."""

    tso_upstream_semantics: bool = True
    """A short plan's last stage solved as upstream #3641 solves it (``TSO_SEMANTICS``)."""

    tso_bounds: bool = True
    """The OCP's lateral-acceleration soft bound and state bounds (``TSO_BOUNDS=1``)."""

    tso_t0_point: bool = True
    """The TSO's output gets the ego's state at the stamp as a ``t = 0`` point
    (``OPT_T0=1``)."""

    def __post_init__(self) -> None:
        from ..value_text import shown  # noqa: PLC0415

        if self.controller not in LATERAL_CONTROLLERS:
            raise ValueError(
                f"controller must be one of {list(LATERAL_CONTROLLERS)}, "
                f"got {shown(self.controller)}"
            )
        if self.trajectory_optimizer not in TRAJECTORY_OPTIMIZERS:
            raise ValueError(
                f"trajectory_optimizer must be one of {list(TRAJECTORY_OPTIMIZERS)}, "
                f"got {shown(self.trajectory_optimizer)}"
            )
        # wheelbase_m and ctrl_period_s divide; the delays only shift a clock.
        # Each field's value beside its name, not getattr() by the name, which
        # Codon cannot compile.
        for name, value, positive in (
            ("wheelbase_m", self.wheelbase_m, True),
            ("ctrl_period_s", self.ctrl_period_s, True),
            ("publish_delay_s", self.publish_delay_s, False),
            ("localization_lag_s", self.localization_lag_s, False),
        ):
            if not (value > 0.0 if positive else value >= 0.0):
                domain = "positive" if positive else "zero or more"
                raise ValueError(f"{name} must be {domain}, got {value}")

    @property
    def enabled(self) -> bool:
        """Whether this chain steers (``controller: mpc``)."""
        return self.controller == "mpc"

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "LateralChainConfig":
        """The config of a ``driver.lateral`` mapping, as
        :meth:`~.control.ControlConfig.from_mapping` reads ``driver.control``: a
        null value is the key's default, and each value is checked as its
        field's default says (a number, true or false, a path).

        Raises:
            ValueError: naming the key, for a key this config does not define or a
                value outside its domain.
        """
        from dataclasses import fields  # noqa: PLC0415

        from ..utils.config import null_as_default  # noqa: PLC0415
        from ..value_text import shown  # noqa: PLC0415
        from .control import _config_number  # noqa: PLC0415

        known = {f.name for f in fields(cls)}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(
                f"{unknown[0]}: Unknown LateralChainConfig key(s) {unknown}. "
                f"Known keys: {sorted(known)}"
            )
        values = null_as_default(cls, mapping)
        for name, value in values.items():
            field_default = getattr(cls, name)
            if isinstance(field_default, bool):
                if not isinstance(value, bool):
                    raise ValueError(
                        f"{name} must be true or false, got {shown(value)}"
                    )
            elif isinstance(field_default, float):
                values[name] = _config_number(name, value)
            elif not isinstance(value, str):
                raise ValueError(f"{name} must be a string, got {shown(value)}")
        return cls(**values)


@dataclass
class MpcParams:
    """autoware_mpc_lateral_controller's parameters the emulation reads."""

    wheelbase: float = 2.75
    N: int = 50
    dt: float = 0.1
    ctrl_period: float = 0.03
    input_delay: float = 0.25
    steer_tau: float = 0.25
    w_lat: float = 0.2
    w_head: float = 0.0
    w_head_v2: float = 0.03
    w_steer: float = 1.0
    w_steer_v2: float = 0.25
    w_lat_jerk: float = 0.1
    w_steer_rate: float = 0.0
    w_steer_acc: float = 1e-6
    w_term_lat: float = 1.0
    w_term_head: float = 0.1
    zero_ff_deg: float = 0.5
    curv_num: int = 15
    resample: float = 0.1
    lpf_hz: float = 10.0
    steer_lim: float = 0.64
    #: getWeight's low-curvature weights (|k| < low_k): lat, head, head_v2, steer,
    #: steer_v2, lat_jerk.
    low_k: float = 0.0
    low: Tuple[float, ...] = (0.1, 0.0, 0.3, 1.0, 0.25, 0.0)
    #: Steering rate limits (deg/s) by curvature (signed, as the code reads it) and
    #: by velocity.
    rate_k: Tuple[Tuple[float, float], ...] = (
        (0.001, 40.0),
        (0.002, 50.0),
        (0.01, 60.0),
    )
    rate_v: Tuple[Tuple[float, float], ...] = ((10.0, 60.0), (15.0, 50.0), (20.0, 40.0))
    constrained: bool = True
    #: generateMPCMatrix: with a temporal trajectory that carries
    #: front_wheel_angle_rad, Uref is that steering (resampled in time) instead of
    #: atan(L * smoothed geometric curvature).
    ff_from_traj_steer: bool = True


@dataclass(frozen=True)
class MpcStopParams:
    """MpcLateralController's stop handling (updateStopStateHoldTimer,
    isStoppedState, applyConfidenceSteerSlewLimit)."""

    entry_ego: float = 0.2
    entry_target: float = 0.5
    hold: float = 2.0
    slew: bool = True
    l_min: float = 0.5
    l_ref: float = 1.0
    rate_min: float = 0.02


def _weights(p: MpcParams, k: float) -> Tuple[float, ...]:
    if abs(k) < p.low_k:
        return p.low
    # tuple() of a list: the check reads it as a list, as it reads p.low, so
    # both returns have one type (docs/typecheck.md).
    return tuple(
        [p.w_lat, p.w_head, p.w_head_v2, p.w_steer, p.w_steer_v2, p.w_lat_jerk]
    )


def _short_segment(ds: float, dt: float, vx: float) -> bool:
    """isTemporalShortSegment."""
    return (ds < 2e-2 and abs(vx) < 0.1) or ds < 0.5 * max(abs(vx), 0.1) * max(dt, 1e-3)


@dataclass
class TsoParams:
    """The OCP's weights and bounds (the package defaults; :func:`load_tso_params`
    reads a parameter file's)."""

    dt: float = 0.1
    horizon: int = 80
    w_lon: float = 0.5
    w_lat: float = 0.5
    w_yaw: float = 0.05
    w_jerk: float = 0.1
    w_dr: float = 10.0
    term: float = 2.5
    j_max: float = 5.0
    #: The jerk's lower bound (``min_jerk_mps3``; ``-j_max`` when a file omits it).
    j_min: float = -5.0
    dr_max: float = 1.0
    a_min: float = -4.0
    a_max: float = 3.0
    a_lat_max: float = 3.0
    v_min: float = 0.0
    v_max: float = 30.0
    delta_max: float = 0.7
    #: Temporal consistency: each stage also tracks the previous solution at the same
    #: absolute time, weight ``far + (1 - far) exp(-t / tau)`` times these; ``None``: off.
    tc: Optional[Dict[str, float]] = None
    #: x0's speed: the ego's measured speed (True) or the plan's first chord speeds.
    v0_from_ego: bool = False
    #: A short input's last stage as upstream #3641 solves it.
    upstream_short: bool = False
    #: The soft lateral-acceleration bound and the hard v / delta / a state bounds.
    bounds: bool = False
    z_lin: float = 0.0
    z_slack: float = 1.0e3
    w_hard: float = 1.0e3
    #: 1 / (m/s^2): softplus width of the slack (acados' slack is exact; the kink
    #: stalls least_squares).
    beta: float = 50.0
    #: TrajectoryTimeSequenceRawOptimizer::resolve_steer_stop_mode.
    stopped_velocity: float = 0.15
    stopped_length: float = 1.5
