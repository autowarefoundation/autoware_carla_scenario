# `stl` -- the STL driver, ported

A Rust port of `stl_driver` (`/stl_driver`, the policy the framework's
`driver=stl` runs) for the preview's ego. It is not the policy itself: it
has no torch, and its search is cheaper. What it keeps, and where it parts
from upstream, is below. `tests/keeping_in_step.rs` holds the rules to a
frozen golden of the Python ones (see the crate README, "Keeping in step").

## Kept

- **The rules and their thresholds** (`rules.rs`, `config.rs`): the ten rules
  of `stl_driver.rules.build_rules` in its order -- `speed_limit`,
  `no_reverse`, `stop_on_red`, `stop_at_route_end`, `collision_free`,
  `safe_headway`, `stay_on_route`, `lane_keeping`, `comfort`,
  `makes_progress` -- with the same weights, margins and hard/soft split, and
  every `Limits` / `Horizon` default of `config.py` under the same name.
- **Exact robustness**: each rule is written out as its quantitative STL
  semantics at `t = 0` (`Always` a minimum over its window, `Eventually` a
  maximum, `And` a minimum, `Implies(a, b)` `max(-a, b)`). That is STLCG++'s
  `approx_method="true"`, the evaluation upstream ranks and reports with; the
  golden test checks it to 1e-4 against the Python rules on fixed traces.
- **The objective**: `margin * tanh(rho / margin)` per soft rule,
  `min(rho, margin * tanh(rho / margin))` per hard rule, weighted and summed.
- **The plan** (`rollout.rs`): the same six parameters (four acceleration
  knots, the lateral control and target), the same knot interpolation, jerk
  and acceleration bounds, Frenet rollout along the route table (`route.rs`,
  `numpy.gradient` semantics) and the same fourteen signal columns.
- **Perception** (`perception.rs`): actor forecasts (Frenet along the route,
  else straight lines), the lead vehicle, discs, the traffic light's stop
  station with its margin held between steps, actors standing aside.
- **The ranking**: the three tiers (2: satisfies the specification; 1: keeps
  the hard rules over the fallback window, 1.2 s; 0: neither), merit within a
  tier, the continuity margin (0.3) before leaving the previous plan.
- **The fallback** (`fallback.rs`): the emergency stop at 7 m/s^2 along the
  route when a hard rule is violated within the window and the ego is moving
  faster than 1 m/s.

## Different

- **No gradient stage.** Upstream refines its best samples with Adam on the
  smoothed objective through torch. Here the 64 Sobol samples (plus the warm
  start, a hold and a brake candidate) are ranked exactly, and the best four
  by merit are refined by a coordinate search: each parameter is tried at
  plus and minus a step (0.6, halved each of four rounds), a move kept when it
  ranks better. Upstream's refined plan is therefore usually a little better
  on the soft rules; the hard-rule behaviour (tiers, fallback) is the same.
- **Refinement seeds by exact merit**, not by the smoothed objective (there
  is no smoothed evaluation).
- **Sobol scrambling**: a seeded digital shift (XOR) of the Joe-Kuo
  sequence instead of torch's Owen scrambling. Same stratification, other
  points.
- **f64 throughout**, where upstream computes in float32.
- **Left out**: the signalling rules (turn indicators), the passing rules
  (going round a stopped vehicle), the road-offset features and torch's
  batching, padding and compilation.
- **The world it is told about** (`policy.rs` is the step; `scenario/sim.rs`
  feeds it): the route is the lanelet path to the goal, 80 m of it ahead of
  the ego as the runtime publishes it; the traffic light is the first red (or
  stoppable amber) light on that path, its stop line from mini-carla's
  trigger boxes (or the lanelet's Lanelet2 stop line near one); the speed
  limit is the lanelet's. The plan is driven by pure pursuit on its path and
  by its speed read 0.67 s ahead (what mini-carla's Ackermann speed loop
  turns into the plan's acceleration), replanned every 0.1 s of simulated
  time.
