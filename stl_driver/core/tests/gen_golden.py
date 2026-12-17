# SPDX-License-Identifier: Apache-2.0
"""Write the golden fixtures the Rust core (``stl_driver/core``) is tested against.

Run from ``stl_driver/``::

    uv run python core/tests/gen_golden.py

Every fixture is produced by the Python package itself -- ``stl_driver`` on
torch and STLCG++ -- and read by ``core/tests/golden.rs``. Most of it is
evaluated in float64 (the rollout, the robustness, the gradients, the whole
optimizer), so the Rust port is held to rounding rather than to float32's
seven digits; the policy sequences go through ``EgoPolicy`` as it runs, in
float32, and are compared more loosely. Tolerances are stated in
``golden.rs``.

The optimizer is the one place the two cannot agree on their own: torch's
scrambled Sobol sequence is not reproduced bit for bit (``core/src/sobol.rs``).
So this script carries a transcription of the Rust sequence, gives the Python
optimizer the Rust seeds, and records them, and ``golden.rs`` checks the Rust
generator still produces exactly those.

Infinities are written as the strings ``"inf"`` and ``"-inf"``, which is how
the Rust side reads them (``core/src/jsonf.rs``).
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from carla_driver_interface.driver import DriveContext, SessionState, TurnIndicator
from carla_driver_interface.geometry import Pose, Trajectory
from carla_driver_interface.protocol import (
    AABB,
    CarlaActorState,
    CarlaRendererData,
    DynamicState,
    TrafficLightState,
    Vec3,
)
from carla_driver_interface.protocol import Pose as PoseProto
from carla_driver_interface.protocol import Quat as QuatProto

import stl_driver.optimizer as optimizer_module
from stl_driver import passing as passing_module
from stl_driver import perception, signalling
from stl_driver.config import STLDriverConfig, config_from_mapping
from stl_driver.fallback import emergency_brake_plan, hold_plan
from stl_driver.frenet import (
    build_route_table,
    distance_behind_start,
    project_to_frenet,
    shift_route,
)
from stl_driver.optimizer import RobustnessOptimizer
from stl_driver.policy import EgoPolicy
from stl_driver.road import offsets_on_road
from stl_driver.rollout import RolloutInputs, plan_xy, rollout
from stl_driver.rules import build_passing_rules, build_rules, build_signalling_rules
from stl_driver.ruleset import RuleSet
from stl_driver.signals import column
from stl_driver.stl_backend import (
    EXACT,
    Always,
    And,
    Eventually,
    Implies,
    Negation,
    Or,
    scalar_robustness,
    smooth,
)

OUT = Path(__file__).resolve().parent / "fixtures"
CONFIG = STLDriverConfig()
F64 = torch.float64
#: Temperatures the smoothed robustness is recorded at: the optimizer's two
#: ends and one between.
TEMPERATURES = (2.0, 5.0, 8.0)


# -- JSON ----------------------------------------------------------------------


def clean(value: Any) -> Any:
    """Plain JSON: arrays to lists, infinities to strings."""
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().double().numpy())
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple | deque):
        return [clean(v) for v in value]
    if dataclasses.is_dataclass(value):
        return clean(dataclasses.asdict(value))
    raise TypeError(f"cannot write {type(value).__name__}")


def write(name: str, data: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(clean(data), separators=(",", ":")) + "\n")
    print(f"{path.relative_to(OUT.parent.parent.parent)}: {path.stat().st_size / 1024:.0f} KiB")


# -- routes --------------------------------------------------------------------


def straight_route(length_m: float = 300.0, spacing_m: float = 2.0) -> np.ndarray:
    stations = np.arange(0.0, length_m + spacing_m, spacing_m)
    return np.stack([stations, np.zeros_like(stations), np.zeros_like(stations)], axis=1)


def curved_route(radius_m: float = 60.0, sweep_rad: float = 1.2, n: int = 120) -> np.ndarray:
    """A constant-radius turn from the rig origin; negative radius turns right."""
    angles = np.linspace(0.0, sweep_rad, n)
    r = abs(radius_m)
    x = r * np.sin(angles)
    y = math.copysign(1.0, radius_m) * r * (1.0 - np.cos(angles))
    return np.stack([x, y, np.zeros_like(x)], axis=1)


def straight_then_turn(
    straight_m: float, radius_m: float, sweep_rad: float, spacing_m: float = 2.0
) -> np.ndarray:
    points = [[s, 0.0, 0.0] for s in np.arange(0.0, straight_m, spacing_m)]
    side = math.copysign(1.0, radius_m)
    r = abs(radius_m)
    n = max(2, int(round(r * sweep_rad / spacing_m)))
    for i in range(n + 1):
        theta = sweep_rad * i / n
        points.append([straight_m + r * math.sin(theta), side * r * (1.0 - math.cos(theta)), 0.0])
    return np.asarray(points, dtype=np.float64)


def s_curve(n: int = 90) -> np.ndarray:
    """Uneven spacing and a change of curvature sign."""
    rng = np.random.default_rng(5)
    x = np.cumsum(rng.uniform(0.8, 2.6, n)) - 1.0
    y = 4.0 * np.sin(x / 18.0)
    return np.stack([x, y, np.zeros_like(x)], axis=1)


# -- config, rules and STL -----------------------------------------------------


def gen_config() -> None:
    errors = []
    for mapping in [
        {"cruise_speed": 3.0},
        {"limits": {"max_acel_mps2": 1.0}},
        {"horizon": 3},
        {"limits": 2.0},
        {"optimizer": {"compile_search": 1}},
        {"limits": {"frenet_prediction": "yes"}},
        {"cruise_speed_mps": "fast"},
        {"horizon": {"n_steps": 40.5}},
        {"horizon": {"n_steps": 0}},
        {"cruise_speed_mps": -1.0},
        {"passing": {"wait_s": -1.0}},
        {"limits": {"max_accel_mps2": True}},
    ]:
        try:
            config_from_mapping(mapping)
        except (ValueError, TypeError) as error:
            errors.append({"mapping": mapping, "message": str(error)})
        else:
            raise AssertionError(f"{mapping} was accepted")
    merged = []
    for mapping in [
        {},
        {"cruise_speed_mps": 11, "limits": {"max_accel_mps2": 1.0, "frenet_prediction": False}},
        {
            "horizon": {"n_steps": 30, "step_s": 0.12},
            "optimizer": {"time_budget_s": 0.05, "n_samples": 32},
        },
        {"signalling": {"on_deg": 30.0}, "passing": {"wait_s": 2.0}},
    ]:
        merged.append({"mapping": mapping, "config": config_from_mapping(mapping)})
    write("config", {"defaults": CONFIG, "errors": errors, "merged": merged})


def formula_ast(formula: Any) -> dict[str, Any]:
    """An STLCG++ formula as the Rust core's `Formula` JSON."""
    name = type(formula).__name__
    if name in ("LessThan", "GreaterThan", "Equal"):
        position = formula.lhs.predicate_function.__defaults__[0]
        cmp = {"LessThan": "<", "GreaterThan": ">", "Equal": "=="}[name]
        return {"op": "predicate", "column": int(position), "cmp": cmp, "value": float(formula.rhs)}
    if name == "Negation":
        return {"op": "not", "arg": formula_ast(formula.subformula)}
    if name in ("And", "Or"):
        args: list[Any] = []

        def flatten(f: Any) -> None:
            if type(f).__name__ == name:
                flatten(f.subformula1)
                flatten(f.subformula2)
            else:
                args.append(formula_ast(f))

        flatten(formula)
        return {"op": name.lower(), "args": args}
    if name == "Implies":
        return {
            "op": "implies",
            "lhs": formula_ast(formula.subformula1),
            "rhs": formula_ast(formula.subformula2),
        }
    if name in ("Always", "Eventually"):
        interval = formula.interval
        if interval is None:
            window = None
        else:
            upper = interval[1]
            window = [int(interval[0]), None if upper == torch.inf else int(upper)]
        return {"op": name.lower(), "arg": formula_ast(formula.subformula), "interval": window}
    raise TypeError(f"no Rust form for {name}")


def build_formula(ast: dict[str, Any]) -> Any:
    """The inverse of `formula_ast`, with this package's operators."""
    op = ast["op"]
    if op == "predicate":
        pred = column(f"c{ast['column']}", ast["column"])
        if ast["cmp"] == ">":
            return pred > ast["value"]
        if ast["cmp"] == "<":
            return pred < ast["value"]
        return pred == ast["value"]
    if op == "not":
        return Negation(build_formula(ast["arg"]))
    if op in ("and", "or"):
        parts = [build_formula(a) for a in ast["args"]]
        result = parts[0]
        for part in parts[1:]:
            result = And(result, part) if op == "and" else Or(result, part)
        return result
    if op == "implies":
        return Implies(build_formula(ast["lhs"]), build_formula(ast["rhs"]))
    interval = ast["interval"]
    window = (
        None
        if interval is None
        else [interval[0], torch.inf if interval[1] is None else interval[1]]
    )
    cls = Always if op == "always" else Eventually
    return cls(build_formula(ast["arg"]), interval=window)


def rules_json(rules: tuple[Any, ...]) -> list[dict[str, Any]]:
    return [
        {
            "name": r.name,
            "weight": float(r.weight),
            "margin": float(r.margin),
            "hard": bool(r.hard),
            "description": r.description,
            "formula": formula_ast(r.formula),
        }
        for r in rules
    ]


def gen_rules() -> None:
    other = config_from_mapping({"horizon": {"n_steps": 30}, "limits": {"lane_half_width_m": 0.9}})
    write(
        "rules",
        {
            "default": {
                "driving": rules_json(build_rules(CONFIG)),
                "signalling": rules_json(build_signalling_rules(CONFIG)),
                "passing": rules_json(build_passing_rules(CONFIG)),
            },
            "other": {
                "mapping": {"horizon": {"n_steps": 30}, "limits": {"lane_half_width_m": 0.9}},
                "driving": rules_json(build_rules(other)),
            },
        },
    )


def gen_stl() -> None:
    p = lambda c, cmp, v: {"op": "predicate", "column": c, "cmp": cmp, "value": v}  # noqa: E731
    always = lambda a, i=None: {"op": "always", "arg": a, "interval": i}  # noqa: E731
    eventually = lambda a, i=None: {"op": "eventually", "arg": a, "interval": i}  # noqa: E731
    formulas = [
        p(0, ">", 0.3),
        p(1, "<", -0.2),
        p(2, "==", 0.5),
        always(p(0, ">", -1.0)),
        always(p(0, ">", -1.0), [5, None]),
        always(p(1, "<", 1.0), [3, 39]),
        always(p(1, "<", 1.0), [2, 10]),
        eventually(p(2, ">", 0.5), [0, 5]),
        eventually(p(2, ">", 0.5), [4, None]),
        eventually(p(3, "<", 0.0), [0, 39]),
        {
            "op": "and",
            "args": [p(0, ">", 0.0), always(p(1, "<", 2.0), [1, None]), eventually(p(2, ">", 0.0))],
        },
        {"op": "or", "args": [p(0, ">", 2.0), p(1, ">", 2.0), always(p(3, ">", -2.0), [0, 20])]},
        {
            "op": "implies",
            "lhs": always(p(0, ">", 0.0), [0, 10]),
            "rhs": eventually(p(1, ">", 0.5)),
        },
        {"op": "not", "arg": eventually(p(3, ">", 1.0), [2, 7])},
        always(eventually(p(0, ">", 0.5), [0, 4]), [0, 30]),
        eventually(always(p(1, "<", 0.5), [2, None]), [1, 12]),
        always({"op": "implies", "lhs": p(2, ">", 0.0), "rhs": p(3, "<", 0.5)}),
        always(p(0, ">", 0.0), [38, 39]),
        eventually(p(0, ">", 0.0), [45, None]),
    ]
    rng = np.random.default_rng(11)
    signals = [rng.normal(size=(40, 4)), np.cumsum(rng.normal(size=(40, 4)) * 0.3, axis=0)]
    # A spread wide enough that a suffix's softmax weights underflow.
    wide = rng.normal(size=(40, 4))
    wide[:, 0] = np.linspace(-120.0, 3.0, 40)
    wide[:, 1] = np.linspace(80.0, -40.0, 40)
    signals.append(wide)
    cases = []
    for ast in formulas:
        formula = build_formula(ast)
        results = []
        for signal in signals:
            x = torch.as_tensor(signal, dtype=F64)
            results.append(
                {
                    "exact": float(scalar_robustness(formula, x, **EXACT)),
                    "smooth": [
                        float(scalar_robustness(formula, x, **smooth(t)))
                        for t in (0.5, *TEMPERATURES)
                    ],
                    "trace": formula(x, **EXACT),
                    "trace_smooth": formula(x, **smooth(2.0)),
                }
            )
        cases.append({"formula": ast, "results": results})
    write("stl", {"signals": signals, "temperatures": [0.5, *TEMPERATURES], "cases": cases})


# -- rollout -------------------------------------------------------------------


def make_inputs(
    config: STLDriverConfig,
    *,
    route: np.ndarray | None = None,
    speed0_mps: float = 6.0,
    accel0_mps2: float = 0.0,
    actors: list[tuple[np.ndarray, float]] | None = None,
    excused: list[float] | None = None,
    lead: tuple[float, float] | None = None,
    stop_station_m: float = math.inf,
    light_active: bool = False,
    speed_limit_mps: float | None = None,
    published_length_m: float | None = None,
    route_end_station_m: float | None = None,
    pad_to: int = 0,
) -> RolloutInputs:
    """Rollout inputs for a described scene, in float64 (as `tests/conftest.py`)."""
    route = straight_route() if route is None else route
    table = build_route_table(
        route, ds=config.route_table_ds_m, length_m=config.route_table_length_m()
    )
    station, offset = project_to_frenet(table, np.zeros((1, 2)))
    n_steps = config.horizon.n_steps
    centres = np.zeros((n_steps, 0, 2))
    radii = np.zeros(0)
    if actors:
        centres = np.stack([c for c, _ in actors], axis=1)
        radii = np.array([r for _, r in actors])
    n_forecast = len(radii)
    if pad_to:
        centres, radii = perception.pad_actor_discs(centres, radii, pad_to)
    limit = config.limits.default_speed_limit_mps if speed_limit_mps is None else speed_limit_mps
    gate = config.limits.gate_magnitude_m
    target = config.target_speed_mps(limit)
    ego_offsets, ego_radius = config.ego_footprint()

    def t(values: Any) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values, dtype=np.float64), dtype=F64)

    return RolloutInputs(
        route_xy=t(table.xy),
        route_tangent=t(table.tangent),
        route_curvature=t(table.curvature),
        route_ds=table.ds,
        published_length_m=t(
            table.published_length_m if published_length_m is None else published_length_m
        ),
        station0_m=t(station[0]),
        offset0_m=t(offset[0]),
        speed0_mps=t(speed0_mps),
        accel0_mps2=t(accel0_mps2),
        actor_centres=t(centres),
        actor_radii=t(radii),
        n_actors=max(1, n_forecast // 2) if n_forecast else 0,
        n_forecast_discs=n_forecast,
        ego_disc_offsets=t(ego_offsets),
        ego_disc_radius=ego_radius,
        lead_station_m=t(np.full(n_steps, math.inf if lead is None else lead[0])),
        lead_speed_mps=t(np.full(n_steps, 0.0 if lead is None else lead[1])),
        stop_station_m=t(stop_station_m),
        light_gate=t(gate if light_active else -gate),
        speed_limit_mps=t(limit),
        progress_target_m=t(config.progress_target_m(target, speed0_mps)),
        actor_excused=None if excused is None else t(excused),
        route_end_station_m=None if route_end_station_m is None else t(route_end_station_m),
    )


def inputs_json(inputs: RolloutInputs) -> dict[str, Any]:
    def f(value: Any) -> Any:
        return float(value) if isinstance(value, torch.Tensor) and value.dim() == 0 else value

    return {
        "route_xy": inputs.route_xy,
        "route_tangent": inputs.route_tangent,
        "route_curvature": inputs.route_curvature,
        "route_ds": float(inputs.route_ds),
        "published_length_m": f(inputs.published_length_m),
        "station0_m": f(inputs.station0_m),
        "offset0_m": f(inputs.offset0_m),
        "speed0_mps": f(inputs.speed0_mps),
        "accel0_mps2": f(inputs.accel0_mps2),
        "actor_centres": inputs.actor_centres,
        "actor_radii": inputs.actor_radii,
        "n_actors": int(inputs.n_actors),
        "n_forecast_discs": int(inputs.n_forecast_discs),
        "ego_disc_offsets": inputs.ego_disc_offsets,
        "ego_disc_radius": float(inputs.ego_disc_radius),
        "lead_station_m": inputs.lead_station_m,
        "lead_speed_mps": inputs.lead_speed_mps,
        "stop_station_m": f(inputs.stop_station_m),
        "light_gate": f(inputs.light_gate),
        "speed_limit_mps": f(inputs.speed_limit_mps),
        "progress_target_m": f(inputs.progress_target_m),
        "actor_excused": inputs.actor_excused,
        "route_end_station_m": None
        if inputs.route_end_station_m is None
        else f(inputs.route_end_station_m),
    }


def accel_params64(
    accel_mps2: float, limits: Any, accel0_mps2: float, horizon: Any
) -> torch.Tensor:
    """`optimizer._accel_params`, built in float64 rather than float32."""
    from stl_driver.rollout import knot_step_limit

    step = knot_step_limit(limits, horizon)
    lowest, highest = limits.plan_accel_envelope()
    current = float(np.clip(accel0_mps2, lowest, highest))
    target = float(np.clip(accel_mps2, lowest, highest))
    logits = []
    for _ in range(4):
        delta = float(np.clip(target - current, -step, step))
        current += delta
        fraction = float(np.clip(delta / step, -0.999, 0.999))
        logits.append(0.5 * math.log((1.0 + fraction) / (1.0 - fraction)))
    return torch.tensor(logits + [0.0, 0.0], dtype=F64)


def moving_actor(
    x0: float, y0: float, vx: float, vy: float, radius: float
) -> tuple[np.ndarray, float]:
    times = np.arange(1, CONFIG.horizon.n_steps + 1) * CONFIG.horizon.step_s
    return np.stack([x0 + vx * times, y0 + vy * times], axis=1), radius


def rollout_cases() -> dict[str, RolloutInputs]:
    c = CONFIG
    return {
        "straight": make_inputs(c),
        "curve_actors": make_inputs(
            c,
            route=curved_route(45.0, 1.4),
            speed0_mps=7.0,
            accel0_mps2=0.6,
            actors=[
                moving_actor(25.0, 6.0, 0.0, 0.0, 1.2),
                moving_actor(14.0, 1.0, 3.0, 0.4, 1.3),
                moving_actor(9.0, -3.5, 4.0, 0.0, 1.1),
            ],
        ),
        "red_light": make_inputs(c, speed0_mps=5.0, stop_station_m=22.0, light_active=True),
        "lead": make_inputs(c, route=curved_route(-70.0, 0.8), speed0_mps=7.5, lead=(18.0, 3.0)),
        "route_end": make_inputs(
            c,
            route=straight_route(30.0),
            speed0_mps=4.0,
            published_length_m=30.0,
            route_end_station_m=30.0,
        ),
        "excused_padded": make_inputs(
            c,
            route=s_curve(),
            speed0_mps=3.0,
            actors=[moving_actor(12.0, 2.5, 0.0, 0.0, 1.2), moving_actor(30.0, 0.2, 2.0, 0.0, 1.2)],
            excused=[1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            pad_to=6,
        ),
        "all_excused": make_inputs(
            c,
            speed0_mps=2.0,
            actors=[moving_actor(15.0, 3.0, 0.0, 0.0, 1.2)],
            excused=[1.0, 1.0, 1.0],
            pad_to=3,
        ),
        "from_rest": make_inputs(
            c, route=straight_then_turn(10.0, 25.0, 1.2), speed0_mps=0.0, accel0_mps2=-1.5
        ),
    }


def gen_rollout() -> None:
    rules = RuleSet(build_rules(CONFIG))
    rng = np.random.default_rng(3)
    for name, inputs in rollout_cases().items():
        params = [torch.as_tensor(rng.normal(size=6) * 1.5, dtype=F64) for _ in range(5)]
        params.append(torch.zeros(6, dtype=F64))
        accel0 = float(inputs.accel0_mps2)
        params.append(accel_params64(0.0, CONFIG.limits, accel0, CONFIG.horizon))
        params.append(
            accel_params64(
                -CONFIG.limits.max_decel_mps2 * 0.9, CONFIG.limits, accel0, CONFIG.horizon
            )
        )
        results = []
        for p in params:
            signal = rollout(p, inputs, CONFIG)
            positions, headings = plan_xy(p, inputs, CONFIG)
            merit, robustness = rules.merit_and_robustness(signal)
            gradients = []
            for temperature in (TEMPERATURES[0], TEMPERATURES[-1]):
                leaf = p.clone().requires_grad_(True)
                rules.objective(rollout(leaf, inputs, CONFIG), **smooth(temperature)).backward()
                gradients.append(leaf.grad)
            results.append(
                {
                    "params": p,
                    "signal": signal,
                    "positions": positions,
                    "headings": headings,
                    "per_rule": {k: float(v) for k, v in rules.per_rule(signal).items()},
                    "per_rule_smooth": [
                        {k: float(v) for k, v in rules.per_rule(signal, **smooth(t)).items()}
                        for t in TEMPERATURES
                    ],
                    "objective_exact": float(rules.objective(signal, **EXACT)),
                    "objective_smooth": [
                        float(rules.objective(signal, **smooth(t))) for t in TEMPERATURES
                    ],
                    "merit": float(merit),
                    "robustness": float(robustness),
                    "spec_robustness": float(rules.spec_robustness(signal)),
                    "hard_window": float(rules.hard_window_robustness(signal, 12)),
                    "imminent": rules.imminent_hard_violation(signal, 12),
                    "worst": rules.worst_violated(rules.per_rule(signal)),
                    "gradients": gradients,
                }
            )
        write(
            f"rollout_{name}",
            {
                "temperatures": TEMPERATURES,
                "gradient_temperatures": [TEMPERATURES[0], TEMPERATURES[-1]],
                "inputs": inputs_json(inputs),
                "results": results,
            },
        )


# -- optimizer -----------------------------------------------------------------

_MASK = (1 << 64) - 1
_BITS = 30
_DIRECTIONS = [
    (1, 0, [1]),
    (2, 1, [1, 3]),
    (3, 1, [1, 3, 1]),
    (3, 2, [1, 1, 1]),
    (4, 1, [1, 1, 3, 3]),
]


def _splitmix(state: list[int]) -> int:
    state[0] = (state[0] + 0x9E3779B97F4A7C15) & _MASK
    z = state[0]
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


def _direction_numbers(dim: int) -> list[int]:
    if dim == 0:
        return [1 << (_BITS - 1 - k) for k in range(_BITS)]
    s, a, m = _DIRECTIONS[dim - 1]
    v = [0] * _BITS
    for k in range(_BITS):
        if k < s:
            v[k] = m[k] << (_BITS - 1 - k)
        else:
            x = v[k - s] ^ (v[k - s] >> s)
            for i in range(1, s):
                if (a >> (s - 1 - i)) & 1:
                    x ^= v[k - i]
            v[k] = x
    return v


def rust_sobol(n: int, seed: int) -> np.ndarray:
    """A transcription of `core/src/sobol.rs`'s `draw`."""
    state = [(seed ^ 0x5DEECE66D1CE5EED) & _MASK]
    directions = []
    for d in range(6):
        plain = _direction_numbers(d)
        rows = []
        for r in range(_BITS):
            below = 0 if r == 0 else (_splitmix(state) & 0xFFFFFFFF) & ((1 << r) - 1)
            rows.append(below | (1 << r))
        scrambled = []
        for v in plain:
            out = 0
            for r, row in enumerate(rows):
                bit = 0
                for q in range(r + 1):
                    if (row >> q) & 1:
                        bit ^= (v >> (_BITS - 1 - q)) & 1
                out |= bit << (_BITS - 1 - r)
            scrambled.append(out)
        directions.append(scrambled)
    x = [(_splitmix(state) >> 34) for _ in range(6)]
    points = []
    for i in range(n):
        points.append([value / float(1 << _BITS) for value in x])
        c = min(((~i) & (i + 1)).bit_length() - 1, _BITS - 1)
        for d in range(6):
            x[d] ^= directions[d][c]
    return np.asarray(points)


def rust_seeds(config: STLDriverConfig) -> np.ndarray:
    """`optimizer.rs`'s `build_seeds`, from the transcribed sequence."""
    unit = rust_sobol(config.optimizer.n_samples, config.optimizer.seed)
    logits = (unit * 2.0 - 1.0) * 3.0
    signed = unit[:, 5] * 2.0 - 1.0
    target = signed * np.abs(signed)
    control = target * (0.5 + 0.5 * unit[:, 4])
    logits[:, 4] = np.arctanh(np.clip(control, -0.999, 0.999))
    logits[:, 5] = np.arctanh(np.clip(target, -0.999, 0.999))
    return logits


def solution_json(solution: Any) -> dict[str, Any]:
    return {
        "params": solution.params,
        "signal": solution.signal,
        "robustness": float(solution.robustness),
        "per_rule": solution.per_rule,
        "alternatives": [a for a in solution.alternatives],
        "n_refine_steps": int(solution.n_refine_steps),
        "needs_fallback": bool(solution.needs_fallback),
        "imminent_rule": solution.imminent_rule,
        "worst_rule": solution.worst_rule,
    }


def gen_optimizer() -> None:
    config = config_from_mapping({"optimizer": {"compile_search": False}})
    seeds = rust_seeds(config)
    optimizer_module._accel_params = accel_params64
    optimizer = RobustnessOptimizer(RuleSet(build_rules(config)), config)
    optimizer._seeds = torch.as_tensor(seeds, dtype=F64)
    cases = rollout_cases()
    # One no plan escapes: a stopped vehicle a few metres ahead at speed.
    cases["imminent"] = make_inputs(
        config, speed0_mps=9.0, actors=[moving_actor(7.0, 0.0, -1.0, 0.0, 1.3)]
    )
    cases["imminent_at_rest"] = make_inputs(
        config, speed0_mps=0.0, actors=[moving_actor(5.0, 0.0, -2.0, 0.0, 1.3)]
    )
    out = []
    warm = torch.as_tensor([0.3, 0.1, -0.2, 0.0, 0.05, 0.1], dtype=F64)
    for name, inputs in cases.items():
        for warm_start in (None, warm):
            solution = optimizer.solve(inputs, warm_start=warm_start, honour_budget=False)
            out.append(
                {
                    "case": name,
                    "inputs": inputs_json(inputs),
                    "warm_start": warm_start,
                    "solution": solution_json(solution),
                }
            )
    accel = [
        {"accel": a, "accel0": a0, "params": accel_params64(a, config.limits, a0, config.horizon)}
        for a in (-4.0, -1.0, 0.0, 0.7, 3.0)
        for a0 in (-2.5, 0.0, 1.2)
    ]
    write(
        "optimizer",
        {"seeds": seeds, "sobol": rust_sobol(16, 0), "accel_params": accel, "cases": out},
    )


# -- frenet, signalling, passing, fallback, road -------------------------------


def gen_frenet() -> None:
    rng = np.random.default_rng(8)
    routes = {
        "straight": straight_route(80.0),
        "curve": curved_route(40.0, 1.5),
        "s_curve": s_curve(),
        "starts_ahead": straight_then_turn(30.0, 20.0, 1.0) + np.array([3.5, 0.4, 0.0]),
        "right_turn": straight_then_turn(12.0, -15.0, 1.6, 1.0),
    }
    out = []
    for name, route in routes.items():
        behind = distance_behind_start(route, np.zeros(2))
        table = build_route_table(route, ds=1.0, length_m=60.0, behind_m=behind)
        points = rng.uniform([-10.0, -15.0], [70.0, 25.0], size=(40, 2))
        stations, offsets = project_to_frenet(table, points)
        query_s = np.concatenate(
            [np.linspace(-5.0, table.table_length_m + 5.0, 23), [0.0, table.table_length_m]]
        )
        query_d = rng.uniform(-2.0, 2.0, size=len(query_s))
        xy, tangents = table.frenet_to_xy_many(query_s, query_d)
        shift_offsets = np.linspace(-1.0, 1.5, len(route))
        out.append(
            {
                "name": name,
                "route": route,
                "behind_m": behind,
                "table": {
                    "ds": table.ds,
                    "xy": table.xy,
                    "tangent": table.tangent,
                    "curvature": table.curvature,
                    "published_length_m": table.published_length_m,
                    "route_start_m": getattr(table, "route_start_m", 0.0),
                },
                "points": points,
                "stations": stations,
                "offsets": offsets,
                "query_s": query_s,
                "query_d": query_d,
                "query_xy": xy,
                "query_tangent": tangents,
                "shift_scalar": shift_route(route, 1.25),
                "shift_offsets": shift_offsets,
                "shift_array": shift_route(route, shift_offsets),
            }
        )
    write("frenet", {"routes": out})


def gen_signalling() -> None:
    rules = RuleSet(build_signalling_rules(CONFIG))
    routes = {
        "straight": straight_route(80.0),
        "left": straight_then_turn(15.0, 12.0, math.pi / 2),
        "right": straight_then_turn(8.0, -10.0, math.pi / 2),
        "far_left": straight_then_turn(42.0, 12.0, math.pi / 2),
        "gentle": curved_route(150.0, 0.4),
        "u_turn": straight_then_turn(5.0, 6.0, math.pi),
        "short": straight_route(3.0, 1.0),
        "behind_start": straight_then_turn(20.0, 10.0, 1.4) + np.array([-6.0, 0.3, 0.0]),
    }
    out = []
    for name, route in routes.items():
        swing = signalling.swing_ahead_deg(route, CONFIG.signalling)
        for lit in (TurnIndicator.DISABLE, TurnIndicator.ENABLE_LEFT, TurnIndicator.ENABLE_RIGHT):
            wanted, scores = signalling.choose_indicator(rules, route, lit, CONFIG.signalling)
            out.append(
                {
                    "name": name,
                    "route": route,
                    "swing_deg": swing,
                    "lit": lit.name,
                    "wanted": wanted.name,
                    "command": signalling.indicator_command(wanted, lit).name,
                    "scores": {c.name: float(s) for c, s in scores.items()},
                }
            )
    write("signalling", {"cases": out})


def vehicle(
    cx: float, cy: float, yaw: float, speed: float = 0.0, length: float = 4.5, width: float = 2.0
):
    return (np.array([cx, cy]), np.array([math.cos(yaw), math.sin(yaw)]), speed, length, width)


def gen_passing() -> None:
    p = CONFIG.passing
    limits = CONFIG.limits
    half = limits.ego_width_m / 2.0
    rules = RuleSet(build_passing_rules(CONFIG))
    scenes = {
        "parked_right": (straight_route(80.0), [vehicle(14.0, -1.6, 0.0)]),
        "blocking_centre": (
            straight_route(80.0),
            [vehicle(9.0, 0.2, 0.05), vehicle(20.0, -1.5, 0.0)],
        ),
        "moving": (straight_route(80.0), [vehicle(10.0, -1.4, 0.0, speed=3.0)]),
        "beside_road": (straight_route(80.0), [vehicle(12.0, 3.8, 0.0)]),
        "angled_on_curve": (
            curved_route(40.0, 1.2),
            [vehicle(16.0, 2.4, 0.6, length=5.0, width=2.1)],
        ),
        "behind": (straight_route(80.0), [vehicle(-9.0, 0.0, 0.0)]),
        "far": (straight_route(80.0), [vehicle(45.0, -1.0, 0.0)]),
        "crossing": (straight_route(80.0), [vehicle(15.0, 0.0, math.pi / 2, length=4.8)]),
    }
    obstacles = []
    for name, (route, actors) in scenes.items():
        table = build_route_table(route, ds=1.0, length_m=60.0)
        station0, _ = project_to_frenet(table, np.zeros((1, 2)))
        obstacle = passing_module.find_stopped_obstacle(
            actors,
            table,
            float(station0[0]),
            ego_front_m=limits.ego_front_m(),
            ego_rear_m=limits.ego_rear_m(),
            ego_half_width_m=half,
            passing=p,
        )
        entry: dict[str, Any] = {
            "name": name,
            "route": route,
            "actors": [
                {"centre": c, "heading": h, "speed_mps": s, "length_m": length, "width_m": w}
                for c, h, s, length, w in actors
            ],
            "station0_m": float(station0[0]),
            "obstacle": None,
        }
        if obstacle is not None:
            stations, _ = project_to_frenet(table, route[:, :2])
            entry["obstacle"] = obstacle
            entry["parked"] = passing_module.is_parked(obstacle, ego_half_width_m=half, passing=p)
            entry["shift"] = passing_module.pass_shift(obstacle, ego_half_width_m=half, passing=p)
            entry["waypoint_stations"] = stations
            entry["offsets"] = passing_module.pass_offsets(
                stations,
                -2.0,
                obstacle,
                ego_half_width_m=half,
                ego_front_m=limits.ego_front_m(),
                ego_rear_m=limits.ego_rear_m(),
                passing=p,
            )
        obstacles.append(entry)

    histories = []
    patterns = {
        "waited": lambda t: (True, True, False),
        "brief": lambda t: (t > 2.2, True, False),
        "red": lambda t: (True, True, t < 1.5),
        "not_parked": lambda t: (True, False, False),
        "clear": lambda t: (False, False, False),
        "gap": lambda t: (not (1.0 < t < 1.4), True, False),
    }
    for name, pattern in patterns.items():
        for passing_now in (False, True):
            history = passing_module.PassingHistory()
            choices = []
            for k in range(40):
                now = 100.0 + k * 0.1
                blocked, parked, red = pattern(k * 0.1)
                history.record(now, blocked, parked, red, p.wait_s)
                go, scores = passing_module.choose_pass(rules, history, now, passing_now, p)
                choices.append(
                    {
                        "now": now,
                        "entry": [blocked, parked, red],
                        "go": go,
                        "stay_score": scores[False],
                        "go_score": scores[True],
                    }
                )
            histories.append({"name": name, "passing_now": passing_now, "steps": choices})
    write("passing", {"obstacles": obstacles, "histories": histories})


def trajectory_json(trajectory: Trajectory) -> list[list[float]]:
    return [
        [int(t), float(pose.position[0]), float(pose.position[1]), float(pose.yaw)]
        for t, pose in zip(trajectory.timestamps_us, trajectory.poses, strict=True)
    ]


def gen_fallback() -> None:
    table = build_route_table(curved_route(30.0, 1.4), ds=1.0, length_m=60.0)
    out = {
        "hold": [
            {"speed": s, "plan": trajectory_json(hold_plan(1_000_000, s, CONFIG))}
            for s in (0.0, 3.0, 12.0)
        ],
        "brake_straight": [
            {"speed": s, "plan": trajectory_json(emergency_brake_plan(5, s, CONFIG))}
            for s in (0.0, 8.0)
        ],
        "brake_route": [
            {
                "speed": s,
                "station0": st,
                "offset0": d,
                "plan": trajectory_json(
                    emergency_brake_plan(5, s, CONFIG, route=table, station0_m=st, offset0_m=d)
                ),
            }
            for s, st, d in ((9.0, 0.0, 0.0), (6.0, 2.3, -0.4), (0.5, 1.0, 0.8))
        ],
        "table": {
            "ds": table.ds,
            "xy": table.xy,
            "tangent": table.tangent,
            "curvature": table.curvature,
            "published_length_m": table.published_length_m,
            "route_start_m": getattr(table, "route_start_m", 0.0),
        },
    }
    write("fallback", out)


class FakeMap:
    """Extents that depend only on the waypoint's index."""

    def __init__(self, left: np.ndarray, right: np.ndarray) -> None:
        self.left = left
        self.right = right

    def drivable_extent(self, points: np.ndarray, headings: np.ndarray, reach_m: float = 20.0):
        return self.left[: len(points)], self.right[: len(points)]


def extents(n: int) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(n)
    left = 1.6 + 0.08 * i
    right = 2.4 - 0.05 * i
    left[n // 3] = 0.0
    right[n // 3] = 0.0
    return left, right


def gen_road() -> None:
    out = []
    anchor = Pose.from_xyz_yaw(20.0, -5.0, 0.0, 0.7)
    for route in (straight_route(30.0), curved_route(25.0, 1.0, 20)):
        left, right = extents(len(route))
        road = FakeMap(left, right)
        for offset in (2.5, -3.0, 0.0):
            out.append(
                {
                    "route": route,
                    "anchor": pose_json(anchor),
                    "asked": np.full(len(route), offset),
                    "left": left,
                    "right": right,
                    "offsets": offsets_on_road(
                        route, anchor, offset, road, half_width_m=1.0, margin_m=0.15
                    ),
                }
            )
    write("road", {"cases": out})


# -- perception ----------------------------------------------------------------


def pose_json(pose: Pose) -> dict[str, Any]:
    return {"position": pose.position, "quat_xyzw": pose.quat_xyzw}


def quat_from_yaw(yaw: float, roll: float = 0.0) -> list[float]:
    """x, y, z, w of a yaw after a roll (yaw times roll)."""
    cz, sz = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cx, sx = math.cos(roll / 2.0), math.sin(roll / 2.0)
    return [cz * sx, sz * sx, sz * cx, cz * cx]


def actor_state(
    x: float,
    y: float,
    yaw: float = 0.0,
    vx: float = 0.0,
    vy: float = 0.0,
    length: float = 4.5,
    width: float = 2.0,
    roll: float = 0.0,
    track: str = "a",
) -> CarlaActorState:
    q = quat_from_yaw(yaw, roll)
    return CarlaActorState(
        track_id=track,
        type_id="vehicle.test",
        pose_local_to_aabb=PoseProto(
            vec=Vec3(x=x, y=y, z=0.4), quat=QuatProto(x=q[0], y=q[1], z=q[2], w=q[3])
        ),
        aabb=AABB(size_x=length, size_y=width, size_z=1.6),
        dynamic_state=DynamicState(linear_velocity=Vec3(x=vx, y=vy, z=0.0)),
    )


def actor_json(state: CarlaActorState) -> dict[str, Any]:
    pose = state.pose_local_to_aabb
    v = state.dynamic_state.linear_velocity
    return {
        "pose": {
            "position": [pose.vec.x, pose.vec.y, pose.vec.z],
            "quat_xyzw": [pose.quat.x, pose.quat.y, pose.quat.z, pose.quat.w],
        },
        "velocity_mps": [v.x, v.y, v.z],
        "size_m": [state.aabb.size_x, state.aabb.size_y],
    }


def to_local(anchor: Pose, x: float, y: float) -> tuple[float, float]:
    p = anchor.transform_points(np.array([[x, y, 0.0]]))[0]
    return float(p[0]), float(p[1])


def gen_perception() -> None:
    config = CONFIG
    cases = []
    scenes = []
    a1 = Pose.from_xyz_yaw(100.0, 50.0, 0.0, 0.4)

    # In the rig frame first, then carried into the local frame.
    def scene(
        anchor: Pose,
        route: np.ndarray,
        rig_actors: list[dict[str, Any]],
        velocity_limit: float | None = None,
    ):
        states = []
        for i, a in enumerate(rig_actors):
            x, y = to_local(anchor, a["x"], a["y"])
            yaw = a.get("yaw", 0.0) + anchor.yaw
            v = np.array([a.get("vx", 0.0), a.get("vy", 0.0), 0.0])
            v_local = anchor.rotation_matrix @ v
            states.append(
                actor_state(
                    x,
                    y,
                    yaw,
                    float(v_local[0]),
                    float(v_local[1]),
                    a.get("length", 4.5),
                    a.get("width", 2.0),
                    a.get("roll", 0.0),
                    track=str(i),
                )
            )
        scenes.append((anchor, route, states, velocity_limit))

    scene(
        a1,
        straight_route(80.0),
        [
            dict(x=20.0, y=0.2, vx=3.0),
            dict(x=12.0, y=3.6, vx=-5.0, yaw=math.pi),
            dict(x=-8.0, y=0.0, vx=6.0),
        ],
    )
    scene(
        a1,
        curved_route(40.0, 1.4),
        [
            dict(x=15.0, y=2.5, vx=4.0, vy=1.0, yaw=0.3),
            dict(x=30.0, y=12.0, vx=0.0, length=12.0, width=2.5),
        ],
    )
    scene(
        Pose.from_xyz_yaw(-3.0, 7.0, 0.0, -2.0),
        straight_then_turn(10.0, 15.0, 1.5),
        [
            dict(x=6.0, y=-12.0, vx=0.0, vy=5.0, yaw=math.pi / 2),
            dict(x=8.0, y=0.0, vx=1.0, roll=0.1),
            dict(x=90.0, y=0.0, vx=0.0),
        ],
        15.0,
    )
    scene(
        a1,
        straight_route(80.0),
        [dict(x=7.0 + 4.0 * k, y=(-1.0) ** k * 1.0, vx=0.5 * k) for k in range(12)],
    )
    scene(a1, straight_route(80.0), [])
    for anchor, route, states, velocity_limit in scenes:
        behind = distance_behind_start(route, np.zeros(2))
        table = build_route_table(
            route,
            ds=config.route_table_ds_m,
            length_m=config.route_table_length_m(velocity_limit),
            behind_m=behind,
        )
        station0, offset0 = project_to_frenet(table, np.zeros((1, 2)))
        data = CarlaRendererData(
            actors=states,
            ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_NONE,
            ego_traffic_light_distance_m=-1.0,
        )
        # Recomputed in float64: `forecast_actors` hands back float32.
        forecast = _forecast64(data, anchor, table, float(station0[0]), config, velocity_limit)
        centres = np.asarray(forecast["centres"], dtype=np.float64)
        radii = np.asarray(forecast["radii"], dtype=np.float64)
        padded_c, padded_r = perception.pad_actor_discs(centres, radii, 8)
        cases.append(
            {
                "anchor": pose_json(anchor),
                "route": route,
                "velocity_limit_mps": velocity_limit,
                "actors": [actor_json(s) for s in states],
                "station0_m": float(station0[0]),
                "offset0_m": float(offset0[0]),
                "forecast": forecast,
                "padded_centres": padded_c,
                "padded_radii": padded_r,
                "standing_aside": _standing_aside(padded_c, padded_r, table, float(station0[0])),
            }
        )
    footprints = [
        {
            "length": length,
            "width": width,
            "inflation": inflation,
            "offsets": perception.footprint_discs(length, width, inflation)[0],
            "radius": perception.footprint_discs(length, width, inflation)[1],
        }
        for length, width, inflation in (
            (4.5, 2.0, 0.15),
            (14.0, 2.5, 0.15),
            (0.2, 0.2, 0.0),
            (4.8, 1.9, 1.0),
            (100.0, 2.0, 0.01),
        )
    ]
    lights = []
    anchor = Pose.from_xyz_yaw(10.0, 4.0, 0.0, 0.3)
    previous = None
    sequence = [
        (TrafficLightState.TRAFFIC_LIGHT_STATE_RED, 30.0, 6.0, 0.0, anchor),
        (TrafficLightState.TRAFFIC_LIGHT_STATE_RED, 5.0, 5.0, -1.0, anchor),
        (
            TrafficLightState.TRAFFIC_LIGHT_STATE_RED,
            4.4,
            4.0,
            -3.0,
            Pose.from_xyz_yaw(10.6, 4.2, 0.0, 0.31),
        ),
        (
            TrafficLightState.TRAFFIC_LIGHT_STATE_YELLOW,
            3.8,
            2.5,
            -3.0,
            Pose.from_xyz_yaw(11.2, 4.4, 0.0, 0.32),
        ),
        (
            TrafficLightState.TRAFFIC_LIGHT_STATE_RED,
            40.0,
            4.0,
            0.0,
            Pose.from_xyz_yaw(60.0, 4.4, 0.0, 0.32),
        ),
        (TrafficLightState.TRAFFIC_LIGHT_STATE_GREEN, 20.0, 4.0, 0.0, anchor),
        (TrafficLightState.TRAFFIC_LIGHT_STATE_RED, -1.0, 4.0, 0.0, anchor),
        (TrafficLightState.TRAFFIC_LIGHT_STATE_RED, 0.0, 0.0, 0.0, None),
    ]
    for state, distance, speed, accel, pose in sequence:
        data = CarlaRendererData(ego_traffic_light=state, ego_traffic_light_distance_m=distance)
        light = perception.read_traffic_light(
            data, 3.0, config, speed, accel, anchor=pose, previous=previous
        )
        lights.append(
            {
                "state": TrafficLightState.Name(state).removeprefix("TRAFFIC_LIGHT_STATE_"),
                "distance_m": distance,
                "speed_mps": speed,
                "accel_mps2": accel,
                "anchor": None if pose is None else pose_json(pose),
                "requires_stop": perception.light_requires_stop(data),
                "light": {
                    "stop_station_m": light.stop_station_m,
                    "active": light.active,
                    "margin_m": light.margin_m,
                    "line_xy": light.line_xy,
                },
            }
        )
        previous = light
    write(
        "perception",
        {"cases": cases, "footprints": footprints, "lights": lights, "station0_m": 3.0},
    )


def _forecast64(data, anchor, table, station0, config, velocity_limit):
    """`forecast_actors` without its final cast to float32."""

    # The module's `np` is swapped for one whose float32 is float64 for the
    # length of the call.
    class Float64Numpy:
        def __getattr__(self, name: str) -> Any:
            if name == "float32":
                return np.float64
            return getattr(np, name)

    saved = perception.np
    perception.np = Float64Numpy()
    try:
        forecast = perception.forecast_actors(data, anchor, table, station0, config, velocity_limit)
    finally:
        perception.np = saved
    return {
        "centres": forecast.centres,
        "radii": forecast.radii,
        "lead_station_m": forecast.lead_station_m,
        "lead_speed_mps": forecast.lead_speed_mps,
        "n_actors": forecast.n_actors,
    }


def _standing_aside(centres, radii, table, station0):
    policy = EgoPolicy.__new__(EgoPolicy)
    policy.config = CONFIG
    return EgoPolicy._standing_aside(policy, centres, radii, table, station0)


# -- policy sequences ----------------------------------------------------------

TIME0_US = 1_700_000_000_000_000


def drive_context(step: dict[str, Any], uuid: str, road: FakeMap | None) -> DriveContext:
    session = SessionState(uuid=uuid, seed=0, scene_id="golden", cameras={})
    if step["route"] is not None:
        session.route_waypoints_in_rig = np.asarray(step["route"], dtype=np.float64)
    anchor = step["anchor"]
    if anchor is not None:
        session.ego_trajectory = Trajectory([step["time_us"]], [anchor])
    session.dynamic_states = [
        DynamicState(
            linear_velocity=Vec3(x=step["speed"], y=0.0, z=0.0),
            linear_acceleration=Vec3(x=step["accel"], y=0.0, z=0.0),
        )
    ]
    data = CarlaRendererData(
        ego_traffic_light=step.get("light", TrafficLightState.TRAFFIC_LIGHT_STATE_NONE),
        ego_traffic_light_distance_m=step.get("light_distance", -1.0),
        speed_limit_mps=step.get("speed_limit", 0.0),
        actors=step.get("actors", []),
    )
    if step.get("velocity_limit") is not None:
        data.velocity_limit_mps = step["velocity_limit"]
    if step.get("lateral_offset"):
        data.lateral_offset_m = step["lateral_offset"]
    return DriveContext(
        session=session,
        time_now_us=step["time_us"],
        time_query_us=step["time_us"] + 100_000,
        renderer_data=None if step.get("no_renderer") else data,
        map=road,
    )


#: Debug scalars that do not depend on which plan the search found.
PLAN_INDEPENDENT = (
    "stl_no_route",
    "stl_bad_route",
    "current_speed_mps",
    "route_length_m",
    "n_actor_discs",
    "n_actor_discs_dropped",
    "n_actors",
    "light_active",
    "target_speed_mps",
    "turn_indicator",
    "stl_signal_disable",
    "stl_signal_enable_left",
    "stl_signal_enable_right",
    "passing",
    "stl_pass_stay",
    "stl_pass_go",
    "pass_obstacle_offset_m",
    "pass_obstacle_half_width_m",
    "pass_obstacle_ahead_m",
    "pass_obstacle_alignment",
    "pass_obstacle_parked",
    "pass_shift_m",
    "lateral_offset_asked_m",
    "lateral_offset_on_road_m",
)


def step_input_json(step: dict[str, Any], road: FakeMap | None) -> dict[str, Any]:
    light = None
    if not step.get("no_renderer"):
        state = step.get("light", TrafficLightState.TRAFFIC_LIGHT_STATE_NONE)
        light = {
            "state": TrafficLightState.Name(state).removeprefix("TRAFFIC_LIGHT_STATE_"),
            "distance_m": step.get("light_distance", -1.0),
        }
    route = step["route"]
    out = {
        "time_now_us": step["time_us"],
        "route": [] if route is None else route,
        "anchor": None if step["anchor"] is None else pose_json(step["anchor"]),
        "speed_mps": step["speed"],
        "accel_mps2": step["accel"],
        "actors": [actor_json(a) for a in step.get("actors", [])],
        "traffic_light": light,
        "speed_limit_mps": step.get("speed_limit", 0.0),
        "velocity_limit_mps": step.get("velocity_limit"),
        "lateral_offset_m": step.get("lateral_offset", 0.0),
        "road_extents": None,
    }
    if road is not None and route is not None:
        out["road_extents"] = {
            "left_m": road.left[: len(route)],
            "right_m": road.right[: len(route)],
        }
    return out


def sequence_steps(name: str) -> tuple[list[dict[str, Any]], FakeMap | None]:
    """A scripted run: the ego's state is set by the script, not by the plan."""
    steps = []
    road = None
    if name == "turn":
        # Along a route that turns left 30 m on, then right.
        world = straight_then_turn(30.0, 12.0, math.pi / 2)
        for k in range(12):
            x = 3.0 * k
            route = world - np.array([x, 0.0, 0.0])
            route = route[route[:, 0] >= -0.5] if x < 30.0 else route
            steps.append(
                {
                    "time_us": TIME0_US + k * 250_000,
                    "route": route,
                    "anchor": Pose.from_xyz_yaw(x, 0.0, 0.0, 0.0),
                    "speed": 6.0,
                    "accel": 0.4 * math.sin(k),
                    "speed_limit": 9.0,
                }
            )
    elif name == "light":
        for k in range(10):
            x = 2.0 * k
            distance = 30.0 - x
            state = (
                TrafficLightState.TRAFFIC_LIGHT_STATE_RED
                if k < 7
                else TrafficLightState.TRAFFIC_LIGHT_STATE_GREEN
            )
            if k == 2:
                state = TrafficLightState.TRAFFIC_LIGHT_STATE_YELLOW
            steps.append(
                {
                    "time_us": TIME0_US + k * 100_000 + (300_000 if k == 5 else 0),
                    "route": straight_route(80.0),
                    "anchor": Pose.from_xyz_yaw(x, 1.0, 0.0, 0.05),
                    "speed": max(0.0, 7.0 - k),
                    "accel": -3.5 if k > 1 else 8.0,
                    "light": state,
                    "light_distance": distance,
                    "speed_limit": 12.0,
                    "actors": [
                        actor_state(
                            *to_local(Pose.from_xyz_yaw(x, 1.0, 0.0, 0.05), 40.0 - x, 0.0),
                            0.05,
                            2.0,
                        )
                    ],
                }
            )
    elif name == "parked":
        anchor = Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
        parked = actor_state(13.0, -1.3, 0.0)
        for k in range(42):
            steps.append(
                {
                    "time_us": TIME0_US + k * 100_000,
                    "route": straight_route(80.0),
                    "anchor": anchor,
                    "speed": 0.0,
                    "accel": 0.0,
                    "speed_limit": 8.0,
                    "actors": [parked],
                }
            )
        # Then it rolls on alongside it.
        for k in range(1, 6):
            a = Pose.from_xyz_yaw(2.0 * k, 0.6, 0.0, 0.0)
            steps.append(
                {
                    "time_us": TIME0_US + (41 + k) * 100_000,
                    "route": straight_route(80.0) + np.array([0.0, -0.6, 0.0]),
                    "anchor": a,
                    "speed": 2.0,
                    "accel": 0.3,
                    "speed_limit": 8.0,
                    "actors": [parked],
                }
            )
    elif name == "offset":
        route = curved_route(50.0, 0.9, 30)
        left, right = extents(len(route))
        road = FakeMap(left, right)
        for k in range(4):
            steps.append(
                {
                    "time_us": TIME0_US + k * 100_000,
                    "route": route,
                    "anchor": Pose.from_xyz_yaw(5.0, 2.0, 0.0, 0.2),
                    "speed": 5.0,
                    "accel": 0.0,
                    "speed_limit": 10.0,
                    "lateral_offset": (2.0, -2.5, 0.8, 0.0)[k],
                    "velocity_limit": (None, 3.0, 3.0, 12.0)[k],
                }
            )
    elif name == "degenerate":
        steps = [
            {
                "time_us": TIME0_US,
                "route": None,
                "anchor": Pose.identity(),
                "speed": 2.0,
                "accel": 0.0,
            },
            {
                "time_us": TIME0_US + 100_000,
                "route": np.zeros((6, 3)),
                "anchor": Pose.identity(),
                "speed": 2.0,
                "accel": 0.0,
            },
            {
                "time_us": TIME0_US + 200_000,
                "route": straight_route(60.0),
                "anchor": None,
                "speed": 2.0,
                "accel": float("nan"),
            },
            {
                "time_us": TIME0_US + 300_000,
                "route": straight_route(60.0),
                "anchor": Pose.identity(),
                "speed": 2.0,
                "accel": 0.0,
                "no_renderer": True,
            },
        ]
    return steps, road


def gen_policy() -> None:
    sequences = []
    for name in ("turn", "light", "parked", "offset", "degenerate"):
        policy = EgoPolicy(config={"optimizer": {"compile_search": False}})
        captured: list[RolloutInputs] = []
        solve = policy.optimizer.solve

        def capture(
            inputs: RolloutInputs,
            *args: Any,
            captured: list[RolloutInputs] = captured,
            solve: Any = solve,
            **kwargs: Any,
        ) -> Any:
            captured.append(inputs)
            return solve(inputs, *args, **kwargs)

        policy.optimizer.solve = capture
        steps, road = sequence_steps(name)
        out = []
        for index, step in enumerate(steps):
            before = len(captured)
            result = policy.drive(drive_context(step, name, road))
            inputs = captured[-1] if len(captured) > before else None
            scalars = {
                k: float(v)
                for k, v in result.debug_scalars.items()
                if k in PLAN_INDEPENDENT or k.startswith("stl_rule_")
            }
            record: dict[str, Any] = {
                "input": step_input_json(step, road),
                "scalars": {k: v for k, v in scalars.items() if not k.startswith("stl_rule_")},
                "scalar_names": list(result.debug_scalars),
                "turn_indicator": TurnIndicator(result.turn_indicator).name,
                "solved": inputs is not None,
            }
            if inputs is not None:
                n = inputs.n_forecast_discs
                full = inputs_json(inputs)
                full["actor_centres"] = inputs.actor_centres[:, :n]
                full["actor_radii"] = inputs.actor_radii[:n]
                full["actor_excused"] = inputs.actor_excused[:n]
                if index % 4 and name not in ("offset", "light"):
                    for key in ("route_xy", "route_tangent", "route_curvature", "actor_centres"):
                        full.pop(key)
                record["inputs"] = full
            out.append(record)
        sequences.append({"name": name, "steps": out})
    write("policy", {"sequences": sequences})


def main() -> None:
    """Write every fixture, or only those named on the command line."""
    torch.manual_seed(0)
    # Upstream's general temporal path builds its window matrix in the default
    # dtype; float64 throughout keeps the reference at float64.
    torch.set_default_dtype(F64)
    generators = {
        "config": gen_config,
        "rules": gen_rules,
        "stl": gen_stl,
        "rollout": gen_rollout,
        "optimizer": gen_optimizer,
        "frenet": gen_frenet,
        "signalling": gen_signalling,
        "passing": gen_passing,
        "fallback": gen_fallback,
        "road": gen_road,
        "perception": gen_perception,
        "policy": gen_policy,
    }
    for name in sys.argv[1:] or list(generators):
        generators[name]()


if __name__ == "__main__":
    main()
