# The specification

This is what the policy aims at.  It is the same set of rules that
`src/stl_driver/rules.py` builds and that `stl-driver explain` prints -- this
document explains *why* each one is phrased the way it is.

`src/stl_driver/rules.py` is nothing but the specification, so it can be
edited or replaced outright; `stl.py` holds what a formula and a rule *are*
(a small DSL whose formulas the Rust core in `core/` evaluates), and knows
nothing about driving.  `EgoPolicy(rules=...)` takes a rule set directly, so a
different specification needs no edits here at all.  The core carries the same
rules as built-ins (`core/src/rules.rs`), and `tests/test_binding.py` checks the
two agree.

## It aims; it does not guarantee

Nothing in this design proves the rules will hold.  Worth being plain about,
because "specification" invites the opposite assumption:

* The search **maximises** robustness over 64 sampled plans plus a few
  gradient steps, a fixed amount of work each step.  It is not a constraint
  solver and issues no feasibility certificate -- even where a satisfying
  plan exists, it may not be found.
* Some situations admit no satisfying plan at all.  Another vehicle driving at
  a stationary ego violates `collision_free` whatever we do.
* The rules are evaluated against a *forecast* of the other traffic.  Being
  satisfied means the plan is safe against what we predicted, which is not the
  same as being safe.

What the design does give is that the shortfall is **stated rather than
hidden**.  `spec_robustness` is reported every step and is negative exactly
when some rule fails; the per-rule breakdown names which.  Measured over 500
steps of Town10HD with 30 vehicles: every rule held on 65.8% of steps, and the
violations were mostly `safe_headway`, `comfort` and the two liveness rules.
`collision_free` went negative on 11% of steps against the forecast -- and the
rollout ended with zero actual collisions.

The one place a violation changes what is driven is a `hard` rule breached
within the next 1.2 s, when braking could still help; then the emergency plan
replaces the optimizer's.  That fired on 0.6% of steps, measured before the
ranking below was added.  Where no plan satisfies every rule, one that keeps
the `hard` rules over those 1.2 s is now ranked above the rest before the
objective decides, so the emergency plan is summoned only when no plan the
search found avoids the breach.  A rule with a `priority` is ranked next,
after the `hard` rules and before the objective: a plan keeping it comes
before one that does not, and between two that do not, the one breaking it
least -- so no rule without one can buy its breach, and it cannot buy a
breach of a `hard` rule.  `speed_zone`
(below, `speed_limit`) and `time_headway` (below) are the ones, each on a
level of its own, `time_headway`'s ranked first.  Everywhere else the best
plan found is driven, violations and all.

Before any rule, a filter: a plan whose path turns tighter than the ego may
at its speed (`StlDriverConfig::max_curvature_at`: the specification's
`limits.max_curvature_per_m` and the wheels' at the speed), or bends faster
than its wheels turn, is one it cannot drive, and ranks below every plan it
can.  It is a physical limit, as the acceleration envelope is, not a rule:
no rule's robustness carries it.  A plan's lateral path settles over the
shortest span that keeps both (`rollout::bounded_span_m`); where no span of
the offsets it asks for does, it does not set out across but holds the
offset the ego is at, and is drivable only if that is -- a plan slower, or
stopping short of a bend, may be.  With none it can drive, a moving ego
stops (`stl_fallback_rule_unturnable`).  A path may set out as tight as the
ego is already steering (the last plan's curvature, carried), but no
tighter than that and the limit: let set out a turn of the wheels tighter
each step, the plans of an ego that lagged them ratcheted past the limit.
The path's curvature is bounded signed (`rollout::path_curvature_reach`):
where the offset curves against the route's bend the two take from each
other.  And a path sets out as its span needs, not as the shortest span
would: from rest, heading off its way, a longer span starts gentler.
The emergency stop is laid out as the search lays out its own
(`Optimizer::emergency_stop_params`), setting out along the ego's heading.

Every rule is an STL formula over a signal of twenty-one columns, sampled at
0.1 s over a 4 s horizon.  Each column is a **slack**: a quantity that should
stay positive.  Speed limits, stop-line positions and route lengths change
every step, so they are folded into the column rather than written into the
formula, which leaves every rule comparing against the constant `0` and lets
the formula tree be built once instead of at 10 Hz.

Read `Always(clearance > 0)` as "there is always clearance to spare", not as
"the gap is always a positive number".

## Reading a rule

```python
Rule("collision_free", Always(clearance > 0.0), weight=10.0, margin=0.5, hard=True)
```

| field | meaning |
|---|---|
| `weight` | its pull in the objective the optimizer ascends |
| `margin` | how much slack is *enough*; the objective saturates around it |
| `hard` | whether a violation abandons the plan for an emergency stop |
| `unbounded_penalty` | a soft rule whose violation is scored as a hard rule's is (below) |
| `priority` | above 0, ranks keeping the rule ahead of the objective (see above) |

`margin` is what lets the search trade off.  A safety rule satisfied with room
to spare stops competing with the liveness rules, so the vehicle does not buy
clearance it does not need at the cost of ever getting anywhere.

`hard` decides one more thing: a violation summons the emergency plan, but
only if that plan could actually help.  Braking harder always helps when we
are *moving* -- even for an obstacle too close to avoid.  It helps not at all
when we are stopped and something is moving towards us, because our speed was
never what caused the conflict.  Standing on the brakes there buys no safety
and costs everything else: no progress, and a vehicle stopped dead in traffic
that did not expect it, which is how a stall turns into being rear-ended.  The
violation is still reported either way; what the test decides is whether the
emergency plan is a *remedy* for it.

`hard` also changes how a violation is scored.  Soft rules saturate in *both*
directions -- they express preferences, so their influence is bounded either
way.  Hard rules saturate only above: surplus safety levels off, but the
penalty for violating one grows without limit.  That asymmetry is the safety
argument, and it is load-bearing: with an unbounded progress reward, a plan
that clips an obstacle at good speed outscores one that stops safely.

The price of a bounded penalty is a bounded gradient: a soft rule violated by
more than a couple of margins reads as flat, and stops pulling the plan back.
A soft rule with `unbounded_penalty` is scored like a hard one -- linear below
zero, saturated above -- without summoning the emergency plan.  Only
`speed_limit` has it: all it ever asks for is less speed.  That is not free
of safety trades -- braking can shrink the clearance to an actor behind or
crossing -- but to a lower target it never asks for more braking than a
comfortable slow-down: `limits.pace_decel_mps2` (1.5 m/s^2 by default), eased
in and out at the plan's jerk limit (the speed reference, below).  It is its
own setting, apart from `limits.pace_accel_mps2`, the pace speeding up is held
to: requirements often allow far more braking than speeding up (a campaign's
0.8 m/s^2 of acceleration, pace 0.64, against 2.0 m/s^2 of braking), and
braking towards a lower speed ahead at the pace started too late.  From
8.5-10.7 m/s 40 m short of a turn capped at 2.778 m/s, the ego took the turn
at about 3.1 m/s, or braked at 2.6 m/s^2 at the end.  A plan
that slows down at least that fast meets it, and braking harder earns it
nothing, so the rule never pays for braking beyond that rate at the cost of a
safety rule.  Two cases ask for more: a stop request, and a speed zone ahead
that the comfortable rate no longer reaches in time (below).

## Legality

### `speed_limit` — soft (unbounded penalty), weight 2, margin 1.0
```
□ (speed_headroom > -0.5)
```
Never exceed the *target speed* by more than 0.5 m/s.  `speed_headroom` is
`target - speed` (saturated, `0.75 * tanh(... / 0.75)`, where it is positive;
the target no lower than the speed reference, below), and the target is not
the posted limit but the lower of the cruise speed and the posted limit:
`min(cruise, posted)`, where the posted limit comes from CARLA when available
and falls back to 13.9 m/s (50 km/h) when it does not
(`STLDriverConfig.target_speed_mps`).  Despite its name the rule caps the
speed at the target, so a speed more than 0.5 m/s above the cruise speed is
reported as a `speed_limit` violation even while it is under the posted limit.

When the runtime sets the ego a velocity limit (`velocity_limit_mps`: a
scenario's `set_speed` on it), the target is that limit, in place of both the
cruise speed and the posted one -- the run chose the speed, and on a test track
what is "posted" is the simulator's default.

The limit a row is judged against is never lower than the *speed
reference* there (`rollout::speed_reference`, computed once a step): a
comfortable slow-down from the measured speed and acceleration to the
target, braking at no more than `limits.pace_decel_mps2`, its acceleration
changing no faster than the plan's jerk limit, and easing off to arrive at
the target rather than at full braking.  From under
the limit with no positive measured acceleration the reference is never
above the speed now, so it changes nothing and every row counts, the first
ones too.  A positive measured acceleration has to ramp off first, and the
reference rises by up to `accel0^2 / (2 * jerk limit)` meanwhile (about
0.5 m/s from 2 m/s^2): what no plan can avoid either is excused.

Over a limit that just dropped below the current speed -- a lower posted
limit, a lower velocity limit, a stop request (`velocity_limit_mps = 0`) --
a plan slowing down as the reference does is not blamed for the speed it has
not shed yet; one slowing down less is, and more so every row.  Its violation
is scored without limit (`unbounded_penalty`).  Both matter there.  Judged
against the limit itself, the worst row was the first one whatever the plan
did, so braking scored no better than holding the speed; and saturated, the
rule's pull died a couple of m/s over the target while `makes_progress` still
paid for distance.  The vehicle sped up instead of slowing down (#3625).
(`makes_progress` no longer pays for distance past what the target allows
either, #3631.)  The
rule is not simply judged from a second in instead: the plan's first second
would then go unjudged, and a speed zone ending within it would let the plan
speed up early.  Nor is the reference the hardest braking the plan could
make: asked to brake that hard right down to the limit, the vehicle stopped
abruptly.

A stop request is held to more.  The reference brakes at three fifths of the
plan's envelope (about 2.4 m/s^2; stopped from 12 m/s in 5.7 s, the ramps in)
and eases off at half the jerk limit, so it comes to rest gently.  The
tolerance shrinks with the reference, to nothing at rest, and
`makes_progress` asks for the distance the reference covers and pays for
nothing beyond it.  A stopped vehicle is held stopped: with the full
tolerance, and distance on offer, the plan crept on at about 0.3 m/s.

**Speed zones; turning at a junction.** A speed zone lowers the target over
a stretch of the route, row by row where the plan reaches it: to the zone's
speed from its start to its end, and before its start to the speed from
which braking at the zone's rate reaches that at the start -- a braking
curve, so the plan starts slowing early enough. A hard zone is held
`speed_tolerance_mps` under its speed (no lower than half of it), so the
overshoot this rule allows still keeps to it. `makes_progress` then asks for
no more than the zones leave (`progress_margin_m` less than speeding up at
`limits.pace_accel_mps2` and never over them covers), so the plan is not
drawn up against one.

For `speed_limit`, a zone, a hard one especially, may need more braking
than the comfortable reference.  The reference does not slow down to a zone
comfortably; the zone's braking curve is the target.  Where the vehicle is above the curve
already -- a zone seen late, or a vehicle that lagged -- the reference is
held to braking as hard as meeting the zone's speed at its start needs,
the braking ramped in at the plan's jerk limit and then held, up to the
envelope's braking (as hard as the envelope allows once inside the zone).
Slowing down at the comfortable rate there, the plan reached a turn's
2.5 m/s cap at over 5 m/s; braking at `(v^2 - v_zone^2) / (2 * distance)`,
which leaves the ramp out, a turn seen 26 m short at 12 m/s was entered at
3.7 m/s for its 2.

A hard zone is also a rule of its own, `speed_zone`, with a `priority`: as a
term of the objective alone other rules could outbid it -- a road user closing
from behind, or plain progress, used to buy a pass through a turn well over
its cap.  It reads `zone_headroom`, the hard zones' limit as this rule holds
it (the tolerance under their speed, which is the tracking's and not the
plan's) less the planned speed; where the ego is over that already, the speed
of the plan braking at `limits.pace_decel_mps2` as soon as its jerk allows
stands in for the limit, so slowing at least that fast keeps to it.  Where
that rate no longer meets a zone's speed at its start (a zone seen late),
the stand-in brakes as hard as meeting it needs, ramped in at the jerk
limit, up to the envelope's braking, as the speed reference does:
let off at the comfortable rate, an ego at 10.7 m/s 36 m short of a turn
capped at 2.778 m/s turned at 2.8 m/s.  A plan
that settles at the zone's limit is added to the sampled ones while a hard
zone binds, since few random plans hold a speed exactly.  The rule is there
only with `turning.speed_mps` set.

Traffic law in several countries has a vehicle turn at an intersection slowly
enough to stop at once (often read as about 10 km/h). With
`turning.speed_mps` set (off by default), a turn through a junction on the
route is a hard zone at that speed, braked into at `limits.pace_decel_mps2`,
from where the ego's front enters the junction until its rear axle leaves it.
Where the junction starts and ends comes from the Lanelet2 map (its junction
lanelets: those with a `turn_direction`, but for the approach lanes tagged
for the blinker -- a turn pocket beside an untagged lane and the flare
leading only into it -- as the framework's `lanelet_junction` has it):
without a map there is no zone. The junction is a
turn when the route's heading swings by at least `signalling.on_deg` (the
swing that lights an indicator) between its entry and its exit, or when the
map tags the route's way through it a left or a right turn (below,
*Signalling*), and stays one while the ego is in it, though what is left of
the swing shrinks; one the route goes straight through is not capped. The swing is read off the
route as published, not the plan's route table (which runs only as far as
the plan reaches, some 80 m): a junction longer than that is still a turn.
The published route has to reach the junction's exit for the turn to be seen
(`driver.route_horizon_m`, 80 m by default; Odaiba's junctions run 100 m and
more). The debug scalar
`zone_speed_limit_mps` is the limit at the ego while a zone is ahead.

A requirement may ask the ego to keep a gap beside a kind of road user while
abreast of it, or else to go slowly (`keep_lateral`, none by default: the
values are the scenario's, never the driver's). Japan's Road Traffic Act
art. 18(3) asks a vehicle passing a cyclist to keep a sufficient interval or
else go at a safe speed for the interval it has; the National Police
Agency's guidance puts that at about 1 m, or else 20 to 30 km/h. Each rule is
`<kind>_<from>_gap_m` with `<kind>_<from>_or_speed_mps`, for `vehicle`,
`bicycle`, `motorcycle` and `pedestrian`, `from` being `behind` (coming up
faster along the route than the ego) or `ahead` (one the ego catches up);
given both, either way. Where a road user of such a kind is less than the gap
from the ego's side now -- edge to edge across the route -- and comes abreast
of the ego's box within the horizon, the route ahead is a hard zone at the
rule's speed from where the ego would be when it comes abreast, braking to
that speed at `limits.pace_decel_mps2` (`keep_lateral::zone`), on to the end
of the plan; laid again every step, it goes once the road user is past or
the gap is kept. The ego does not move away to make the gap; a pass round a
stopped one keeps `passing.side_margin_m`.

### `no_reverse` — hard, weight 4, margin 0.5
```
□ (speed > -0.05)
```
Currently guaranteed by the model — the rollout floors the speed at zero — so
it reads as a tautology today.  It is kept because it states the requirement
rather than leaving it as an unwritten property of the kinematics.  If the
model ever gains a reverse gear, or the floor is relaxed to recover gradient,
this is the line that notices.

### `stop_on_red` — hard, weight 6, margin 0.5
```
□ ((light_gate > 0) ⇒ (stop_slack > 0))
```
While a red or amber light governs us, never cross its stop line.

A green arrow lamp lit beside it for the route's way through the junction
the light governs (`green_arrows`, the turn the map tags that way with,
`junction_turn`) lets us go whatever the round lamp shows: the light does
not govern us. A turn the map does not tag goes on no arrow.

`light_gate` is a signed constant of ±20 m rather than a boolean, and the
magnitude is chosen, not arbitrary.  `Implies(a, b)` evaluates to
`max(-ρ_a, ρ_b)`, so one number controls two things: an inactive light makes
the rule vacuously true at no less than `+gate`, and an active one cannot read
below `-gate`.  Too small a gate -- ±1, say -- would clip any overshoot worse
than a metre and starve the optimizer of the gradient it needs to fix it.
Twenty metres brackets both concerns, and the objective's `margin` is what
keeps a vacuous reading from dominating.

In practice an inactive light reads more than `+gate`: whenever no light
governs us -- none seen, a green one, or a line already crossed -- perception
sets the stop station to `+inf`, so `stop_slack` sits at its cap,
`saturation_m` (100 m), and the `max` takes that.  The objective is unaffected -- the margin
saturates both readings to the same 0.5 -- but the reported per-rule
robustness is 100, not 20.

The margin is small for the same reason `collision_free`'s is.  At 2.0 the
rule paid the vehicle to stay away from the line: decomposed at a settled stop
7.2 m short of a line it had every right to reach, closing three of those
metres would have cost 7.9 of `stop_on_red` to gain 5.0 of `makes_progress`.
At 0.5 the same three metres cost 0.5.  The rule is hard, so below zero the
penalty stays linear and unbounded; only the reward for surplus is capped.

`stop_slack` is the room left before the *stop station*, less what stopping
from the plan's speed takes (`v²/2b + v·b/2j`, `Limits.stopping_distance_m`).
The stop station is the reported distance to the line less the ego's
front, `Limits.ego_front_m`: both are measured at the rig origin, the rear
axle, and the front bumper is that far ahead of it (`ego_rear_axle_to_centre_m
+ ego_length_m / 2`; 3.75 m by default, 5.80 m on a vehicle.fuso.mitsubishi,
from the box and rear axle the session declares).  So the margin stops the
front at the line, whatever the vehicle; nothing else is added.  (It was a
fixed `stop_line_margin_m`, 4 m, which kept a car's front 0.25 m short and a
bus's 1.8 m over a crosswalk, #4337.)  `gate_magnitude_m` must exceed it.
Amber is treated as red while the line can still be stopped short of, that
is while the distance to it is no less than `Limits.stop_room_m` (below).
Past that, an amber light does not govern us and is driven through: it
forbids passing the stop position except where the vehicle is too close to
it to stop safely when the light shows (Japan's Road Traffic Act
Enforcement Order, Article 2), and a stop there is one no plan within the
limits can make.  A red light governs us however close it is.

The margin gives way only to what can no longer be stopped short of: it is
never more than the distance less `Limits.stop_room_m`, the most room this
rule asks for while the hardest stop a plan can make is under way.  That is
more than the stopping distance from a cruise -- the rule charges the ramp to
full braking at every instant, so a second into it, the ground covered plus
what is still asked for peaks 1.2 m above it at 4 m/s and 3.1 m above at
8 m/s -- and equal to it once braking at the bound.  So a light first seen,
or turning red, too close for the full margin still leaves a stop some plan
satisfies; only where the line itself is out of reach is the rule violated,
and the emergency fallback then is right.  A stopped vehicle keeps the whole
margin, and one already inside it is held where it stands.

A margin that gave way stays given way while the same line governs us.  Read
afresh each step it grows back once the brakes are on -- the room to stop
shrinks faster than the distance -- and every step it put the stop station at
the very edge of what could still be reached, so the first plan short of the
hardest allowed stop violated the rule: closed loop, a light turning red with
2 m of the margin left handed a step to the fallback that way.

This replaced `min(margin, 0.5 · distance)` of the live distance, which within
two margins of the line put the stop station halfway to it, so it slid
forward as the vehicle crept: a red light 30 m ahead stopped the rear axle at
28.1 m rather than 26 m (the 4 m margin then).  Now it stopped at 25.5 m --
short of 26 by less than `liveness_stop_gap_m`, the room `makes_progress`
lets a stopped vehicle leave (#1147).

### `stop_at_stop_line` — hard, weight 6, margin 0.5
```
□ ((sign_gate > 0) ⇒ (sign_slack > 0))
```
At a stop line no traffic light governs -- a stop sign's, or one painted on
the road -- come to a full stop before it, stand there, then go on.  It is `stop_on_red` for a line that turns "green" by itself
once the vehicle has stood at it for `stop_sign.dwell_s` (1 s).

`sign_slack` and `sign_gate` are `stop_slack` and `light_gate` for that
line: the room left before its stop station, less what stopping from the
plan's speed takes, and the same ±20 m gate.  The stop station is the line
less `ego_front_m`, and the margin gives way as it does for a light, so the
front bumper stops at the line, not over it.  `makes_progress` asks for
ground only up to the nearer of the two stop stations.

Where the line is comes from the map, not from the wire, which carries
traffic lights only (`carla_driver.v0` has no field for a stop sign): the
policy reads the lines off the map set's Lanelet2 map (`ctx.map`) itself,
in its `local` frame, once per map (`stl_driver.stop_lines`), as it reads
the junctions, the barrier lines and the crosswalks.  Each line comes with
its kind and the lanelets it lies across -- their outlines and the way each
runs there.  The policy passes the core every crossing of its route with a
line that lies on a lanelet the route runs along (within 45° of the
lanelet's own way: junction lanelets overlap), in order along the route, at
every step.  The core stops at the first ahead of the ego.

Which lines count is the runtime's stop-line index's answer, the one its
route search reads (autoware_carla_scenario's
`route.geometry.unsignalled_stop_lines`), ported here as this package cannot
depend on the framework; a test there checks the two agree on its maps.  It
is the line of a regulatory element a lanelet refers to -- `traffic_sign`
(its `ref_line`, for a stop sign), `road_marking` (a `stop_line` it refers
to) -- on the lanelets naming the element, or those before or after one when
the line lies before its start or past its end, and, on a junction lanelet,
only one at its entry (before the way through meets another approach's, and
always within 2 m of the junction's start).  A traffic light's line is not
one (a line a light shares with a sign is the light's).  A detection area's
line is not one: Autoware stops there only for an obstacle in the area, which
`collision_free` and `safe_headway` keep clear of already.  The core refuses
a kind it does not know.  A `stop_line` line string nothing refers to is not
one: Autoware does not stop there either.  The map is read as Lanelet2 reads
it, as far as the answer depends on it: the bounds oriented, the centreline
Lanelet2 computes (or the map's own), the elements Lanelet2 would refuse
left out, and a German routing graph's successors, predecessors and
conflicts.  A map that cannot be read is warned about once; with no line
ahead, or none read, the rule is silent.

The gate closes once the vehicle has stood still (at or below
`stop_sign.standstill_mps`, 0.1 m/s) within `stop_sign.at_line_m` (2 m) of
the stop station for the dwell: the line is then remembered (the last one
stood at; any before it is behind) and not stopped at again, however long the vehicle then waits for traffic
crossing it -- giving way there is `collision_free`'s and `safe_headway`'s,
as at a green light.  The dwell and the standstill speed are those of the
`temporary_stop_at_stop_lines` condition (its `stop_duration`, 1 s, and
`speed_threshold`, 0.1 m/s), so a stop that satisfies the rule satisfies
that check.

### `yield_at_crosswalk` — hard, weight 6, margin 0.5
```
□ ((crosswalk_gate > 0) ⇒ (crosswalk_slack > 0))
```
While a pedestrian is on a crosswalk ahead, or waits at one of its ends to
cross, stop before it; go on once no pedestrian is at it.  It is
`stop_on_red` for a crosswalk that is "red" while a pedestrian is at it, as
the Japanese road law asks of a driver at a pedestrian crossing: stop before
it for a pedestrian crossing or about to cross, and wait until they are
across -- not only out of the ego's own lane.

`crosswalk_slack` and `crosswalk_gate` are `stop_slack` and `light_gate`
for the crosswalk: the room left before its stop station, less what stopping
from the plan's speed takes, and the same ±20 m gate.  The stop station is
the crosswalk's near edge -- where the ego's front, `ego_width_m` wide
across the route, first touches it -- less `ego_front_m`, and the margin
gives way as it does for a light, so the front bumper stops at the near
edge, not over the crosswalk.  A crosswalk the route crosses askew (at a junction's far
side, often by 20 degrees and more) is reached by a front corner before the
route itself enters it, by half the ego's width times the tangent of the
skew: where the route enters it, a front corner would stand over it.  `makes_progress` asks for ground
only up to the nearest of the stop stations.

Where the crosswalks are comes from the map: the wire carries no
crosswalk, and the protocol is carla-driver-interface's, a superset of
alpasim's, which is not extended for this.  The policy reads the map set's
Lanelet2 map (`ctx.map`) as it does for the junctions and the barrier lines,
in its `local` frame (`local_x`/`local_y`), once per map: every
`subtype=crosswalk` lanelet, its id and its two bounds, and every road
lanelet.  The bounds run the way a pedestrian walks across, so the
crosswalk's two ends, where one steps onto it from the kerb, join their
first points and their last.  At every step it passes the core every
crosswalk its route crosses, where the ego's front first touches it, in
order along the route.  The pedestrians are the runtime's actors whose `type_id` starts
`walker.`, and its cyclists -- CARLA's bicycle blueprints
(`vehicle.bh.crossbike`, `vehicle.diamondback.century`,
`vehicle.gazelle.omafiets`), whom the Japanese road law puts with
pedestrians at a crosswalk (Road Traffic Act art. 38) -- with the positions
and velocities the collision rules read.

The crosswalk is its stretch over the road.  A map often draws the
crosswalk onto the pavement past the kerb, and a pedestrian standing there,
still in its outline, is waiting -- or has crossed -- not on it.  The stretch
runs from the first to the last point of the crosswalk's centreline over any
road lanelet of the map -- every lanelet but a `crosswalk`, `walkway`,
`stairs`, `bicycle_lane`, `road_shoulder` or `parking` one, as the
framework's route search counts roads: every lane it spans, a junction's
lanelets and those off the route included, and a median between them.  The
policy passes the core where those edges cross it (`road_ends`), beside the
outline's own ends; a crosswalk over no road lanelet is all road.  A map
that cannot be read is warned about once, and no crosswalk is yielded at.

A pedestrian is *at* a crosswalk when

* their centre is on it -- in its outline, between its two ends -- anywhere
  along it: the far half too, so the ego waits until they are off it, not
  only out of its lane; or
* they stand or walk beyond one of its ends -- on the outline's stretch over
  the pavement, or within `crosswalk.kerb_zone_m` (2 m) beyond the outline's
  end -- and
  are not walking away from it: not moving away along the crosswalk faster
  than `crosswalk.walking_mps` (0.3 m/s).  That is someone waiting at the
  kerb, or walking up to cross.

The rule is active for the first crosswalk along the route, its near edge
not yet reached by the rear axle, that a pedestrian is at and that the ego
can still stop before: its front bumper short of the near edge with
`Limits.stop_room_m` to spare from its speed, as for a light first seen.
One it can no longer stop before is left to `collision_free` -- stopping on
it would leave the ego standing on the crosswalk in the pedestrian's way,
and freezing there would never end -- and the rule looks to the next.  Once
the ego is stopping for a crosswalk it keeps stopping for it, the margin
held as for a light, while a pedestrian is still at it.

Two things say a pedestrian beyond an end is no longer waiting:

* they came off the crosswalk.  The core remembers, from one step to the
  next, where the pedestrians on it were, and one beyond an end within
  0.5 m plus 2.5 m/s of travel since the last step of where one of those
  was has crossed (or turned back): standing there, they are not waited for.
  Without that, a pedestrian who crossed and stands at the far kerb would
  hold the ego for good;
* the ego's patience ran out.  Once it has stood at the crosswalk -- at or
  under `crosswalk.standstill_mps` (0.1 m/s), within `crosswalk.at_stop_m`
  (2 m) of its stop station -- for `crosswalk.kerb_patience_s` (5 s) while
  the only pedestrians at it stand beyond its ends, it takes them for not
  crossing and goes on.  They are not waited for again while they stay
  where they are; one who steps onto the crosswalk is.

Going on a green arrow, a junction's pedestrians are held at a red while
the arrow is lit. With `crosswalk.waiting_on_green_arrow` `proceed`, the
ego does not wait for pedestrians only waiting beyond the ends of the
crosswalks it crosses in that junction -- those whose near edge is before
the junction's end, taken as it sets out on the arrow and kept while they
are ahead -- and still gives way to any on them. `yield`, the default,
waits for them as at any crosswalk.

No Lanelet2 map, no crosswalk on the route or no pedestrian at one, and
the rule is silent.  The debug scalars say which crosswalk is yielded at
(`crosswalk_id`), how many pedestrians are on it, walking at its ends or
standing there, and how long the patience has run (`crosswalk_waited_s`).

| setting | default | meaning |
|---|---|---|
| `crosswalk.kerb_zone_m` | 2.0 | how far beyond either end a pedestrian is still at the crosswalk, m |
| `crosswalk.walking_mps` | 0.3 | how fast a pedestrian beyond an end walks away to no longer be at it; slower is standing, m/s |
| `crosswalk.kerb_patience_s` | 5.0 | how long the ego stands for pedestrians who only stand beyond the ends, s |
| `crosswalk.standstill_mps` | 0.1 | the speed at or under which the ego stands, m/s |
| `crosswalk.at_stop_m` | 2.0 | how far short of its stop station a standstill still counts as at the crosswalk, m |
| `crosswalk.waiting_on_green_arrow` | `yield` | going on a green arrow, whether to wait for pedestrians only waiting at the crosswalks of that junction (`yield`) or go on (`proceed`) |

**A hook.**  The same stop gives way to a pedestrian or two-wheeler coming up
from behind on the side of a turn the ego is about to make through a
junction (`core/src/hook.rs`): a vehicle turning left (right, on the right)
must not cut across one going straight on from behind on that side (Japan's
Road Traffic Act, arts. 34 and 37).  Without it the plan, which keeps clear
of such a road user only once it is beside the turning ego or ahead of it
(`collision_free`'s followers), could keep it behind by speeding up through
the turn, over `turning.speed_mps`.  One is given way to while it is

* one of the actors marked as pedestrians (walkers and cyclists, as above)
  or as two-wheelers (`two_wheeler`: CARLA's bicycle and motorcycle
  blueprints, #4325 -- a motorcyclist, whom the crosswalk does not give way
  to, kept behind by speeding up through the turn as a cyclist was), on the
  turn's side of the route and not yet clear ahead of the ego's front;
* moving on along the route, faster than `crosswalk.walking_mps` (slower,
  it stands); and
* going to reach the ego's way before the ego could be past: going straight
  on as it goes now, it enters the band the ego's body sweeps through the
  junction -- where it drives along the route, out to half the ego's width
  either side -- its body reaching it (below) -- or is in it already, sooner than the ego's rear
  could pass where it leaves the band, speeding up from its speed at
  `limits.pace_accel_mps2` to the speed the turn's cap is held at (or the
  target speed).

The turn is the junction ahead's (above, `speed_limit`: by the map's tag or
the route's swing), with its side.  The ego stops with its front short of
the junction's entry while it has not reached it, else short of where the
road user's way enters that band, placed and given way as a crosswalk's
stop; the nearer of the two when both hold.  Too near to stop short of
that from its state (`limits.stop_room_m`), it stops as soon as it can: the
road user is still behind it, and is let by, rather than kept behind by
speeding on ahead of it.  Once it stops for one, it keeps stopping for it
-- whenever it would now reach the ego's way -- until it is clear ahead, has
left that side, or stands: a road user slowing as the ego stops for it is
let by, not cut off.
The debug scalars `hook_yielding_to` (how many) and `hook_arrives_s` (when
the first reaches the ego's way) are set while it stops for one.

**Oncoming traffic.**  The same stop gives way to oncoming traffic at a turn
across its way (`core/src/oncoming.rs`): a vehicle turning right (left, on
the right) at a junction must not hinder one coming the other way going
straight on or turning left (Japan's Road Traffic Act, art. 37; the Vienna
Convention, art. 18.4).  Only that turn gives way: the left where traffic
keeps right, the right where it keeps left, by `driving_side` -- the side
the settings say, else the side the map says (the road `rule` of the
OpenDRIVE its map set was converted from, `LHT` or `RHT`), else the right,
as in CARLA's towns.  Without it, `collision_free` alone, which the plan
may trade, kept an oncoming vehicle that came into view late behind by
speeding up through the turn over `turning.speed_mps`, then stopped in its
way.  A road user is given way to while it is

* a vehicle or a two-wheeler (not a pedestrian), its heading known;
* coming the other way -- its velocity against the route where the junction
  starts -- faster than `crosswalk.walking_mps`; and
* going to reach the ego's way before the ego could be past, as a hook's road
  user (above), along its lanes: one of its ways (`actor_lanes`, the lanelet
  it is on and every lanelet that follows, through the first junction they go
  through, which the policy reads off the map, `lane_paths.py`), driven at
  the speed it has now, enters the band the ego's body sweeps through the
  junction, out to half the ego's width either side -- its body reaching it
  -- sooner than the ego's rear could pass where that way leaves the band.
  It comes when its body is first over the band anywhere between where its
  way enters the band and where it leaves it: a way running in across the
  turn reaches that stretch's far end, where the ego is last, first.  Read
  where the way enters the band, a slow van coming in so was taken to come
  after the ego had gone through, when it came before.

A road user's body reaches the band as its box does, centred on its way and
headed along it, swept along the way (`hook::Band`): at each station, the
stretch across the route the ego's body covers there is met where a straight
run of the way brings the box over it, read exactly in the box's axes.  On a
straight way this is the strip its width sweeps, `W / cos θ` across a route
at θ to it; on a bend the box's outer front corner runs on along its heading
while the way turns off it, beyond that strip.  Its centre, with half its
width either side, missed that: a truck on an oncoming lane that curved in
and then ran on alongside the ego's flank, its centre within a few
centimetres of the lane's centreline throughout, swept its width's strip
clear of an ego standing beside it, and its front corner, round the bend,
reached into the ego.  The station the way's body first reaches
the band at is found between the route table's stations (the last it does
not reach and the first it does, halved until the halves no longer shrink),
not at the first station reached, which stood up to a station's step into
its way.  A road user whose heading is unknown (`heading_unknown`) is the
square its size is, which covers it at any heading.

Its way is its lane's, not a straight line from its velocity: a truck on a
curved oncoming lane turns into the ego's way off its line, and ran into an
ego stopped beside the line.  A road user on no lane of the map (or with no
map) is not read by this rule.

The kerb-side turn (a left turn where traffic keeps left) reads no oncoming
road user: there it is the oncoming one, turning across, that gives way.  The
geometry alone cannot tell the two turns apart.  Where an oncoming lane turns
across the ego's way into the lane the ego turns into, its way enters the
ego's band where the two converge: read by the geometry, a kerb-side turn
gave way to an oncoming car's possible turn across, even to one going
straight on, as every branch of its lanes is read, and once stopped held for
every oncoming user whose way crossed (#4413; on the nishishinjuku fixture
map, 45 of its 103 left-turn lanelets share an exit with a right-turn one).
Inside a junction, such a merger into a kerb-side turn's exit and an oncoming
car turning into the exit of a turn across it with right of way look alike;
the driving side tells them apart.  A U-turn is a turn across.

The ego stops with its front where its route meets the band of the nearest
such way: the stop station is that station less `ego_front_m`, with no
margin (the band is the bodies' own, the road user's swept along its way).  The stop is given way as a
crosswalk's (the nearest of the crosswalk's, the hook's and this one).
Unlike a hook's road user, an oncoming one the ego can no longer stop short
of (`limits.stop_room_m`), or whose band the ego's front is already in, is
not stopped for: stopped there the ego would stand where the road user is to
go, so it goes on through and `collision_free` keeps clear -- of the road
user's way, too, past the horizon (`collision_free`, *a plan that ends in a
way*).  Once it stops
for one, it keeps stopping for every road user whose way still crosses its
own while it is to come: one slowing for the stopped ego is let by, not cut
off.  The debug scalars `oncoming_yielding_to` and `oncoming_arrives_s` are
set while it stops for one.

### `stop_at_route_end` — hard, weight 6, margin 0.5
```
□ (route_end_slack > 0)
```
Where the route ends, always have room to stop before its end.  The runtime
publishes a fixed length of road ahead (80 m) wherever the road goes on, so
a route published shorter than `route_ends_within_m` (60 m) is one that
stops: a place the vehicle was sent to stop on its way (a bus stop,
`route.ego_stops`, where the runtime shows the road ending at the stop), or
the end of the road.  `route_end_slack` is the distance to that end less what
stopping from the plan's speed takes, as `stop_slack` is for a stop line, so
the end is arrived at rather than crept up on; while the route goes on it
sits at its cap and the rule is silent, which is why it needs no gate.  The
rig, the rear axle, is stopped at the end itself: the end is where the
vehicle is to be.

A pass round a parked vehicle that is waited out ends the route too, where
the ego is to wait for it (see *Passing a stopped vehicle*), once it is
seen with room to stop there comfortably; seen later, the end is where a
comfortable stop from the ego's speed brings it, short of the vehicle.

`makes_progress` asks for ground up to the route's end as it does up to a
red light's line, and `stay_on_route` stands aside where the route ends.
Its margin is sized for a road ahead that rolls on; on a route that ends it
paid a vehicle at rest 10 m short of its stop more for staying there than
`makes_progress` paid for moving up, and keeping room to stop before the end
already keeps the plan from passing it.

`route_ends_within_m: 0` turns the rule off: no route is then read as
ending, and the vehicle drives on past the end of the road it is shown, as it
did before.

## Safety

### `collision_free` — hard, weight 10, margin 0.5
```
□ (clearance > 0)
```
Keep clearance from every predicted actor at all times.  The clearance is
measured between **boxes**: the ego's own (`ego_length_m` x `ego_width_m`,
its centre `ego_rear_axle_to_centre_m` ahead of the *rear axle*, where the
rig frame is anchored, pointing the way the plan moves it -- the path's own
heading, `t (1 - k d) + n d'` for the offset `d` it rides at and the rate
`d'` it moves across at, so a long ego's corners swing out as it moves
across, as they do on the road) and each actor's, as the
runtime reports its size -- the exact signed distance between the two
rectangles, less the clearance (`Limits::clearance_m`): apart, the least
distance from a corner of either to the other; overlapping, minus the least
overlap along their sides' normals.  Nothing is added round either box, so
a pass sized to `side_margin_m` between the boxes (below) is one this rule
accepts at exactly that gap.

The clearance is measured, not chosen: `ego_tracking_error_m`, how far the
vehicle's box strays outside the box its plan put it in -- the most a
corner of the box as driven stood outside the plan's box, at the plan's pose
and heading at that time, over every tick of every run
(`tools/measure_errors.py position`; per vehicle,
`stl_driver.config.EGO_TRACKING_ERROR_M`: 0.124 m for
`vehicle.mini.cooper`, 0.187 m for `vehicle.fuso.mitsubishi`, 0.340 m for
`vehicle.lincoln.mkz`).  It has no default: one vehicle's is no other's.
A session takes the ego's from that table by its blueprint, which the run
lends (`EgoPolicy.lend_vehicle_type`); a vehicle not in it is driven only
with `limits.ego_tracking_error_m` given, and is refused otherwise
(`STLDriverConfig.check_ego`, which names the command that measures it).
One number, not one
across and one along: the box as driven lies inside the planned box grown
by it (both are convex), so no gap to another box is less than the planned
gap less it, whichever way the box strayed.  A requirement's gap
(`collision_margin_m`, 0 by default) is a floor
on it.  What other road users may do is not in it: they are planned against
on their nominal prediction, and the worst they may do within the
scenario's ranges is answered by RSS -- along the route the following
distance (`headway`), across it the lateral safe distance below.

**RSS lateral.**  From a road user whose kind has a lateral bound given
(`road_users`, for vehicle, bicycle, motorcycle, pedestrian -- a static
obstacle's speed is 0, below:
`<kind>_lateral_speed_max_mps` or `<kind>_lateral_accel_max_mps2`, and
optionally `<kind>_lateral_decel_mps2`) and that is beside the ego on a
row -- the two boxes overlapping along the ego's heading, where no
longitudinal distance keeps them apart -- the rule keeps the clearance and
the RSS lateral safe distance (Shalev-Shwartz, Shammah & Shashua 2017,
Definition 4) on top:

    d_lat = [ T_ego + T_other ]_+
    T_ego   = u rho + a rho^2 / 2 + w |w| / 2 a,   w = u + rho a,  a = max_lat_accel_mps2
    T_other = the way it comes towards the ego in rho, then braking out

`u` each side's sideways speed towards the other in the road's frame (the
ego's as the plan moves it, the other's as its prediction moves it between
rows), `rho` the response time (`Limits::rss_response`, below).  Through the response the other speeds up
towards the ego at its `lateral_accel_max_mps2` -- with only a speed bound,
it is at `lateral_speed_max_mps` at once -- never past
`lateral_speed_max_mps`; then it brakes that out at `lateral_decel_mps2`
or, with none given, goes on at the speed it has reached for as long as the
ego takes to brake out its own sideways speed (`w / a`), the span of the
check.  For a vehicle at R157's 1.8 m/s beside an ego at rest across:
`1.8 * 2 rho`.  The clearance stands for the paper's fluctuation margin
`mu`.  A pass's shift keeps the distance from a road user at rest beside an
ego moving straight on (`PassGeometry::rss_abreast_m`, the largest of the
kinds given).

The bounds are the scenario's -- its specification's ODD, overridden where
the document gives a value -- never the driver's: there are none by default,
and a session refuses a road user of a kind with no lateral bound or no
`decel_max_mps2` (`RoadUsers.check`, `EgoPolicy.drive`;
`tools/road_user_bounds.py` refuses such a document beforehand).  The core,
asked to plan against one all the same, keeps it the clearance alone.

A static obstacle -- a prop the runtime places, whose `type_id` starts with
`static.` (a cone, a barrier) -- is a road user of its own kind, `static`,
that moves nowhere: its lateral speed bound is 0 (and it has no
acceleration bound, so it is at that speed at once), so `T_other` is 0 and the distance from it is the ego's own `T_ego` and the
clearance.  It needs no bounds from the scenario and is never refused for
lacking them; it is never a vehicle, which would ask for a vehicle's.

Perception still lays each actor out as discs along its body -- as many as a
stated bound on how much wider they would make it (0.15 m) asks for, shared
by every actor in view -- and drops, forecasts and assigns roles disc by
disc; each disc carries the slice of its actor's box it stands for, the
slices tiling the box end to end (`perception::slice_layout`), and the rule
measures the ego's box to those slices.  Measured to the discs themselves,
which reach past the box's sides, the ego's discs past its own, a bus
passing a pedestrian kept 0.31 m more than the gap asked
for, and the wider shift's taper no longer fitted the room it had
(NBS-NEAR-1).

Other vehicles are predicted **along the road**, not in a straight line:
their velocity is resolved into the route's own frame and advanced there, so a
car we are following stays in its lane however the road bends.  A straight
line leaves the lane tangentially within a second or two, which is exactly
when it matters.  Frenet coordinates only describe the space the route
parameterises, though: behind the route table's start -- which is at the
ego, reaching back over it when the route is published from ahead of it --
projection only extends the first segment backward, which is not the road a
follower is on.  The two models are therefore chosen per vehicle.  A
*prediction* that leaves the table is extrapolated along its first or last
segment, so a lead driving past the end keeps moving and an oncoming car
passes behind the ego, rather than either stopping at the end it reached.

**Across the road, a vehicle's lateral rate decays** (time constant
`limits.prediction_lateral_decay_s`, 1.5 s): it is the least persistent
part of its motion, and integrated unchanged it manufactures conflicts from a
road that bends away from ours and from a car weaving in its lane.  Decayed
alone, though, a car that has only just set out across into our lane -- its
lateral rate still near 0, speeding up across at its bound -- is predicted
to stay in its own: in a cut-in from the next lane at a short gap, the ego
sped up for 0.7 s before the prediction reached its lane, then braked harder
than comfort allows.  So a road user seen **setting out across into our
lane** is predicted on at the lateral acceleration it is seen with
(`perception::ActorTracks`, `LateralShift`): `d0 + v t + a t^2 / 2`, `a`
within its kind's `lateral_accel_max_mps2`, `|v|` never above its
`lateral_speed_max_mps`, and stopping on our lane's centre, never past it.
The driver keeps each road user's last three sightings from step to step
(matched by where its last one's velocity carries it, within the crosswalk
tracking's gap and position noise, `crosswalk::MAX_TRACK_INTERVAL_S` and
`TRACK_SLOP_M`, plus what its kind's acceleration bounds let it stray by
over the gap; the runtime sends no identity the core reads).  Three are the
fewest that fit a slope to its lateral rate and check the rate changed the
same way at both steps: two plan periods.  It carries an acceleration on
only when all of these hold -- no threshold of its own in any:

- **persistent**: its lateral rate changed the same way at both steps; the
  acceleration is the rates' least-squares slope;
- **towards our lane**: from the side it is on.  One moving away keeps the
  decay, which keeps it in our lane longer, not shorter;
- **speeding up**: not moving against the way it accelerates.  One braking
  its lateral motion keeps the decay;
- **setting out, not weaving**: it is out from its own lane's centre -- as
  the map has it (the first two centreline points of its way,
  `StepInput::actor_lanes`) -- the way it accelerates, and no faster
  sideways than setting out from rest there at its kind's
  `lateral_accel_max_mps2` could have made it (`v^2 <= 2 a_max (d -
  centre)`).  A car weaving in its lane accelerates back towards its lane's
  centre: on the far side that is towards us, but it is not out from the
  centre our way; on ours it is away from us; crossing the centre it moves
  across faster than it could have from rest there.  It never reads as
  setting out (tested for weaves of 0.15 to 0.5 m at periods of 2 to 8 s).
  Without a map nothing is read: from its sightings alone a slow weave and a
  shift setting out look alike over the horizon.

A kind with no `lateral_accel_max_mps2` given keeps the decay alone: the
bound is what the acceleration seen is trusted to, and no magnitude is asked
of it otherwise.  In the cut-in above
(`closed_loop::brakes_early_and_within_comfort_for_a_car_cutting_in`) the
ego then brakes from 0.3 s into the shift, not 0.7 s, and at most at 2.9
m/s^2 against 7.0 m/s^2.  `tools/measure_errors.py prediction` predicts
each plan's actors afresh, with no sightings before, so it measures the
decay alone.

**A plan that ends in a way.**  The forecast reaches 4 s.  A road user
coming along its way across the ego's turn (the oncoming road users the
oncoming yield reads, above `yield_at_crosswalk`, whether it yields to them
or not) may reach the ego only after that, or the forecast -- along the
ego's route, not the road user's lane -- may not meet it there: a plan that
stops inside the turn, in its way, then reads as clear as going on, or
clearer.  Going first across a slow oncoming van (2.2 m/s), the ego's plans
swung between going on and stopping: the stop inside the turn never met
the van within the horizon, 2.87 m clear, against 0.6 m going on; the ego
stood with its front corner past the van's centreline and was hit.  So the
policy passes the rollout every such way the ego's body is still to sweep
(`RolloutInputs::crossing_ways`, from `oncoming::read_oncoming`): the
ego's stations from where its front reaches the way to where its rear is
past it (the road user's box swept along its way, as the yield reads it),
and the soonest the road user's body is over it.  A plan's last row that
is in a way -- its front past where it reaches it, its rear not past it by
the time the road user comes, going on at the speed it ends at (from the
horizon's end, if it comes sooner) -- is a breach, and the row's clearance
reads it: how far the rear is short of being past, saturated at the
clearance (`limits.clearance_m()`), as a touch within it, never an
overlap, so a plan that runs into something within the horizon never ranks
above one that stands in a way a road user is yet to come along.  A plan
ending short of every way, or past it in time, reads as before; no margin
is added.  A road user standing (at or under `crosswalk.walking_mps`) has
no way read, and one gone past has none left.  Only the last row reads it,
which is within the fallback window only where a comfortable stop from the
ego's speed takes the whole horizon: otherwise it changes which plan is
driven, and does not summon the emergency stop.

**Road users coming up from behind keep their own gap.** A road user moving
on along the route faster than the ego is going that is not yet clear ahead
of the ego -- behind it, beside it, or still within reach of its front (a
`Follower`, `perception::coming_from_behind`) -- answers for its own gap to
the ego, as
the follower does in traffic law: the ego only ever moves forward, and
speeding up to stay ahead of it is never the answer. Its discs count for this
rule (and for what obstructs the ego) only once, along the plan, it is clear
ahead of the ego's front, so that the ego must not then run into it; or where
the ego moves across into its path -- sideways towards it by more than half a
lane's half-width, or while turning through a junction (as the turn speed cap
finds the turn, `turning::turn_span`, capped or not) with it beside the ego's
path, its centre out past the ego's side when first seen.  One slower than the
ego, which the ego is catching up -- a cyclist the bus overtakes -- is not a
follower: the ego is the one coming up, and keeps its gap to it as to any
obstacle.  There the ego
turns across the path of whatever rides straight on beside it -- a cyclist on
the inside of a turn, the classic left hook (right hook where traffic drives
on the right) -- so it yields: it stays out of the junction until that road
user has gone by.  One following right behind it follows it through the turn
and is not waited for.

The margin is half a metre, which saturates by about a metre and a half of
clearance -- as much air as any plan needs to be judged safe.  At 2.0 the
objective still paid about 9.4 per metre of clearance at the half-metre a car
in the next lane leaves, against 2.0 per metre of progress, so backing off
outscored getting on whenever traffic came past: on a 400-step drive, 44 steps
braked below -1 m/s² with every rule satisfied by simply holding speed.

The clearance is an exact minimum over the actors' slices, not a soft one.  A soft
minimum would spread gradient more widely, but its error scales with
`log(N)/β` where `N` is the traffic density: unnormalised it manufactures
phantom collisions in traffic, normalised it silently spends 0.46 m of the
0.6 m collision margin at twenty vehicles.  Neither is acceptable for the one
rule whose job is to keep the vehicle out of other vehicles.

### `safe_headway` — soft, weight 5, margin 3.0
```
□ (headway_slack > 0)
```
Stay at least the RSS safe longitudinal distance behind the vehicle ahead
(Shalev-Shwartz et al., 2017): far enough that, if it braked as hard as it can
right now, we could still stop behind it after a response delay,

```
d = v·ρ + a·ρ²/2 + (v + ρ·a)² / 2·b_min − v_lead² / 2·b_max ,   d ≥ standstill_gap_m
```

with `ρ` the ego's response time (`Limits::rss_response`): `rss_response_s`
where a run gives it, else reckoned at run time as the longest a plan waits
for the next (`replan_period_s`) plus the lag of the vehicle's response
(`actuation_lag_s`, not less than 0) plus the tick a hazard waits to be seen
(`tick_s`).  The period and the tick are the session's, which the runtime
lends as it starts (`EgoPolicy.lend_session_timing`); the lag is the
vehicle's, measured (`tools/measure_errors.py latency`, its `lag_s`; per
vehicle, `stl_driver.config.ACTUATION_LAG_S`), and has no default: a
vehicle neither the table nor the run gives is refused --
`a = rss_response_accel_mps2` (2 m/s²), `b_min` the braking the ego commits
to, the plans' own bound `max_decel_mps2` (a requirement's, where a
campaign sets it), `b_max` the hardest the lead may brake, its kind's
`road_users.<kind>_decel_max_mps2` -- the scenario's; not given, the lead
may stop at once and the last term is 0 -- and `standstill_gap_m` 2.5 m.
The last term credits the lead for its own braking: at 8 m/s, with
`ρ = 0.5 s`, `b_min = 4` and `b_max = 8 m/s²`, a lead at the same speed asks
for 10.4 m and a stopped one 14.4 m.
`headway_slack` is the bumper-to-bumper gap less `d`: from the ego's front
bumper (`ego_rear_axle_to_centre_m + ego_length_m / 2`, 3.75 m ahead of the
rear axle the rig frame is anchored at) to the lead's rear edge.

The rear edge is the lead's *box*, from its own length and width: the nearest
station any of its corners projects to, so a vehicle at an angle reaches back
by its corner.  The discs perception lays it out with are not used for
this.  Their radius is mostly half the vehicle's width and their count is
shared with the largest vehicle in the scene, so the rear disc's centre less
its radius put a car's rear 0.6–0.8 m behind its bumper, and the ego queued
that much further back than `standstill_gap_m` (#1151).

The lead is chosen in route coordinates rather than by heading, so a vehicle on
a parallel road does not become our lead just because it points the same way;
one of an actor's disc centres has to be within `lead_capture_half_width_m`
of the route.
And it is not one coming the other way: moving against the route where it
is, faster than a pedestrian walks (`crosswalk.walking_mps`), as the
oncoming yield and a pass read it.  An oncoming vehicle whose lane bends in
towards the route ahead -- through a turn across it, or round an S-bend
beside it -- reaches within that half width of the route without being in
the ego's lane going its way.  Followed, it was taken as standing (its speed
along the route, negative, floored at 0), and the ego kept a following
distance behind it: on a turn across an oncoming truck's curved lane it
stopped short of where the oncoming yield had it wait, in the truck's sweep.
The oncoming yield and `collision_free` keep clear of such a vehicle; one
standing, or creeping no faster than a pedestrian walks, is still followed.
An actor whose heading could not be read lays its discs along a stand-in
heading, so which of them come within that half width would depend on how the
map lies (#3651).  It is in the lane instead when the circle that covers it at
any heading -- half its square's side `s` in radius -- reaches within
`lead_capture_half_width_m` of the route: when its centre is within about
`lead_capture_half_width_m + s/2` of it, wherever its discs could be.
For a typical car (3.9 × 1.8 m, `s` ≈ 4.3 m) that is out to about 3.85 m, so
one centred in the adjacent lane is followed too.  Since #3652 such an actor
is never passed either, so one stopped there holds the ego until its heading
can be read again.
It is chosen once, at t = 0, and followed over the horizon, so a car
overtaking from behind is never adopted half way through it.  "Ahead" starts
at the middle of the ego's body rather than at its bumper, and it is the
front of the other vehicle's box -- the same box its rear is taken from --
that has to be past it: a vehicle cutting in level with our front half is
followed, its gap reads negative and the policy drops back to let it in.

### `time_headway` — soft, priority 2, weight 1, margin 0.5 (`STOP_MARGIN`)
```
□ (time_headway_slack > 0)
```
Only with a requirement to keep to: `limits.time_headway_s`, the scenario's,
`None` (no rule) by default.  A requirement often reads "keep at least `T_h`
s of time headway to the vehicle ahead", and the framework checks it as
`TimeHeadwayCondition` does: the distance from the ego's location to the
other's, projected on the ego's direction of travel, over the ego's speed --
CARLA's actor locations, so centre to centre, not bumper to bumper.  The
column measures the gap the same way, along the route: from the ego's centre
(`ego_rear_axle_to_centre_m` ahead of the rear axle) to the lead's box
centre (where it projects onto the route, `lead_centre_station_m`),

```
time_headway_slack = (s_lead_centre − s_ego − ego_rear_axle_to_centre_m) − T_h · v
```

for the lead `safe_headway` follows: the same vehicle, chosen at t = 0 in
route coordinates (`lead_capture_half_width_m` of the route), and none --
the saturation, `saturation_m` -- on a row it is out of the lane.  A vehicle
the requirement counts in the ego's lane (its centre within 1.5 m of the
ego's, say) is within that half width of the route; one at an angle, cutting
in, is followed a little earlier than that.

`safe_headway` does not stand in for it.  The RSS distance is bumper to
bumper and credits the lead for its own braking, so it can ask for less
than a long headway; and it is soft, saturated both ways, so a violation
deeper than a few margins stops pulling.  Right after a cut-in its distance
was out of reach (`min_headway_slack_m` −15.8), the search traded it off,
and the ego, barely braking, stayed faster than the lead at 0.89 s of
headway for 2 s -- a failed run, where braking comfortably would have
recovered it.

So the rule has a `priority`, as `speed_zone` has: keeping it ranks above
the objective, and no comfort or progress term can buy its breach.  Its
level is its own, above `speed_zone`'s, since its robustness is in metres
and `speed_zone`'s in m/s, and both only ever ask for less speed.  It is
not `hard`: short of the headway the emergency stop is no remedy a
requirement asks for.

And a priority alone would ask the impossible right after a cut-in: no plan
has the headway at once.  The column is shaped the way `speed_zone`'s is
where the zone is out of reach: on a row where the plan braking as hard as
a comfortable plan may -- the floor of `Limits::plan_accel_envelope`,
`max_decel_mps2` less the acceleration tracking band -- from the measured
state, ramped in at the plan's jerk bound, still falls short of the
headway, the row asks only that the plan fall no further short than that
one (`rollout::time_headway_allowance_m`):

```
time_headway_slack = raw(plan) − min(0, raw(braking at the envelope's floor))
```

Where that plan has the headway, the headway itself is asked for.

Why the envelope's floor, and not the comfortable `pace_decel_mps2` that
`speed_zone` slows at: the requirement is broken for as long as the
headway is short, and the scenario's grace -- how long it may be -- is
not the driver's to know.  The quickest recovery a lawful ego can make is
the one that meets every grace that can be met; a scenario generator that
draws only cut-ins such an ego recovers from in time is then always met.
Against the pace, after a cut-in at 0.9 s (11 m/s behind a lead at
10 m/s), the ego was back at 1.5 s only after 2.3 s, past a 2 s grace; against
the floor, after 1.4 s, braking at up to 3.95 m/s^2.  The price is that any
shortfall, however small, is recovered at that braking: a small one is back
within a fraction of a second.  While the stand-in is short, the braking a
comfortable plan may make is the envelope's (`braking_need_mps2`), or no
plan could follow it.

The ramp is the plan's own: its jerk bound (`Limits::plan_jerk_limit`,
`max_jerk_mps3` less `plan_bound_inset`), as far of it as a plan's knots
are laid out at (`rollout::MAX_PARAM_FRACTION`).  The search is seeded with
that very plan while the stand-in is short (`Optimizer::headway_params`):
every knot a whole step down from the last, the profile clamped at the
floor.  The sweep's knots, like `knot_params`', stop at the floor, so a
knot a quarter of the horizon in ramped in more slowly than the jerk
bound, and no plan kept the rule.  Ramped in at the whole of the bound,
which no seed reaches, the plan braking hardest still broke it by 5 mm.

The margin is the stop rules' (`STOP_MARGIN`, 0.5 m), for their reason: a
distance to keep, where a larger margin pays the vehicle to hang back
further than asked.  Its weight is `speed_zone`'s, the other rule its
priority, not its weight, keeps.

### `stay_on_route` — hard, weight 4, margin 5.0
```
□ (route_slack > 0)
```
Never plan past the end of the published route.  The runtime publishes 80 m of
route ahead, and four seconds at 20 m/s is exactly 80 m, so this binds on
ordinary steps rather than only at the true end of a journey.

## Lane keeping

### `lane_keeping` — soft, weight 3, margin 1.02
```
□[0.5s, 4.0s] ((lateral_offset < 1.2) ∧ (lateral_offset > -1.2))
```
Stay within 1.2 m of the route centreline.

The route is the one the runtime asked for, shifted by any lateral offset it
asked for too. With the map, that shift is first kept on the road
(`stl_driver.road`), so the corridor never reaches past the road edge more
than this 1.2 m does. The offset itself is a request, not a rule: there is no
road-edge term for the search to trade against the others.

While a pass round a stopped road user is under way, the corridor reaches as
far as the road the pass was sized on: the room the map leaves either side
of the shifted route (`passing::ShiftRoom`, an adjacent or oncoming lane
included, less the ego's half width and its tracking error), never less than
the 1.2 m. Within 1.2 m the offset reads as itself. Past it but within the
room, it reads as 1.2 m, so the rule holds with nothing to spare. Past the
room it reads as 1.2 m plus the metres past it
(`rollout::lane_offset`, through `RolloutInputs::lane_room_m`). The
quartic a plan sets out on overshoots its end offset when it starts out
heading away from it. Read against the 1.2 m alone, a bus standing at the
edge of that band beside a pass, heading out of it, failed the rule with
every plan that moved. The rule then outweighed `makes_progress`, which is
saturated at rest, and the bus stood behind the pedestrian it was going
round, on road the pass had been given (NBD-NEAR-1 #6, Odaiba). Outside a
pass, waiting for one, or while a lane change is held, nothing changes.

Two details are deliberate.  The window starts half a second in, not at zero:
the plan begins at the *measured* lateral offset, so over the full horizon the
worst value is whatever the vehicle inherited and no choice of parameters can
change it.  An `Always` from `t = 0` is not merely uninformative -- its
gradient to the lateral parameters is identically zero, and a car nudged out
of lane would have no reason to come back.

And the margin is nearly the full half-width, which is what makes this rule
*centre* the vehicle rather than merely keep it legal.  A small margin would
saturate as soon as the plan was inside the corridor.

## Comfort

### `comfort` — soft, weight 1, margin 0.5
```
□ (-4 < accel < 2 ∧ |jerk| < 4 ∧ |lateral_accel| < 2.5)
```
All in SI units.  A plan's own envelope is tighter
(`Limits::plan_accel_envelope`): its acceleration and braking keep
`limits.accel_tracking_error_mps2` inside the bounds, how far the vehicle's
acceleration strays from the plan's, and its jerk `limits.plan_bound_inset`
of the bound.  The vehicle's acceleration, not the plan's, is what a
requirement measures: a plan pinned at 0.98 of a 1.0 m/s^2 bound was driven
past it for 0.5 s on end in 46 of 60 runs (#4293).  The value is the
vehicle's, with no default: `stl_driver.config.ACCEL_TRACKING_ERROR_MPS2`
holds each public vehicle measured, by blueprint (`vehicle.mini.cooper`:
0.047 m/s^2, on mini-carla under the ACS `time_indexed` tracker;
`vehicle.fuso.mitsubishi`: 0.037, `vehicle.lincoln.mkz`: 0.032), a session takes the ego's from it as it
takes its tracking error, and a run driving another vehicle sets the value
measured on that vehicle in `limits.accel_tracking_error_mps2` (#4321), or
is refused: the excess of its acceleration over
the plan's own ceiling (not over the requirement's bound), largest over runs
that reach that ceiling.  `tools/measure_errors.py accel` reads each tick's
acceleration at the far end of what the trajectory log's rounding allows
(the log keeps the components and the yaw to the thousandth): a band
measured finer than the log can be cleared in the log by less than the
rounding while the unrounded acceleration a requirement checks broke it.

A plan keeps inside them unless no plan that does keeps
the hard rules over the horizon: the search then tries plans braking down to
`emergency_decel_mps2` (`Envelope::Emergency`), and drives one if it keeps
the hard rules for longer -- the rule is soft, so it is broken, and reported,
rather than a hard one.  The emergency fallback exceeds them too.

A comfortable plan also brakes no harder than the situation asks for
(`rollout::braking_need_mps2`, computed once a step): the greatest of
`limits.pace_decel_mps2`, the speed reference's own braking, the braking
the `speed_zone` stand-in asks for, stopping at a stop line, crosswalk or
route end that is to be stopped at, and slowing to the lead's speed at the
standstill gap behind it -- the last two as `stopping_distance` counts the
room a stop takes, `v^2 / (2 * (distance - v * ramp))`.  It is a bound of the
plan, not a rule: the acceleration profile between the knots is clamped to
it, as it is to the envelope, so there is no weight to set.  No rule paid
for braking gently, so the search braked as hard as the envelope let it
whenever that cost nothing else.  Where the need is the envelope's braking
or more nothing is held back, and the emergency envelope is not bound by
it: what `collision_free` and the other hard rules need is searched for
there.

The knots walk from the measured acceleration at no more than the jerk
limit, and the profile between them, not the knots themselves, is clamped
to the envelope: a walk past the envelope reaches it at the walk's own
jerk.  Clamping the knots made every ramp into the envelope a straight line
to the next knot, a quarter of the horizon away; replanned every step, the
braking crept up towards the envelope instead of ramping in at the jerk
limit.

Lateral acceleration is the curvature the plan follows times the speed
squared, read in the road's own frame rather than by differencing the planned
positions twice, which aliased the route polyline's vertices into the answer:

```
a_lat = v² · (κ / (1 − κ·d) + d″(s))
```

`κ` is the route's curvature at the plan's station, looked up from the route
table rather than differentiated; riding at offset `d` on a bend tightens the
radius to `κ / (1 − κ·d)` (the denominator floored at 0.1); and steering
across the road adds the offset profile's own curvature `d″(s)`.  Cross terms
in `d′` are dropped -- the offset moves about a metre over thirty, so `d′²` is
under a percent.

The offset profile's own curvature changes no faster than the ego's wheels
can turn, by construction rather than by a rule.  The steering is the
vehicle's, read off its physics control as the session starts (`steering`:
its lock, wheelbase and steering curve, and the rates the simulator follows
the steer input at -- mini-carla's, as Chaos's, 2.5 /s while the input
grows or leaves 0 and 5.0 /s while it falls back); a session without it is
refused.  The wheels are at the input times the lock times the curve at the
speed, so the curvature changes no faster than
`rate · lock · curve(v) / wheelbase`: the rising rate while `|κ|` grows,
the falling one while it shrinks.

With the ego's heading given, the offset is a sextic Bezier in station:

- its first three control points set out at the ego's offset and heading,
  and at a curvature `d″(0)`;
- its free control point is the plan's own;
- its last three sit at the offset it settles at, so it settles with no
  heading and no curvature left.

`d″(0)` is the free path's, held to what the wheels can reach in one plan
interval from the curvature the previous plan had where this one starts --
away from 0 at the rising rate, back towards it at the falling one -- at
rest as under way.

The span it settles over is the shortest from the usual one on over which
`v · |d‴|` stays within the rate along the plan's speed profile.  On each
row interval, `|d‴|` is bounded by the cubic's control points on that piece,
`v` by the faster row and the curve by its least between the two rows'
speeds, so the bound holds between the rows too; the falling rate is taken
only where the quartic `d″` is sure to be shrinking on the piece.  The
route's own curvature is not in it.

## Liveness

Standing still satisfies every rule above.  `makes_progress` is what stops
the optimizer from discovering that and parking forever.  Stating it as logic
rather than as a progress bonus in the cost keeps the whole specification in
one language -- and means a stopped vehicle reports *which* requirement it is
failing.

### `makes_progress` — soft, weight 2, margin 5.0
```
□ ((headway_slack > standstill_gap_m) ∧ (obstruction > liveness_clearance_m))
    ⇒ ◇[0, 4.0s] (progress_slack > 0)
```
Cover a reasonable distance over the horizon: half of what travelling at the
average of the current and target speeds would cover.

Under a velocity limit the runtime set, it asks instead for `pace_fraction`
(0.98) of what reaching that speed at `pace_accel_mps2` (1.5 m/s²) and holding
it would cover (`STLDriverConfig.paced_progress_target_m`): a run that sets a
test speed means it to be driven, not half of it.  Above the limit it asks for
that fraction of holding the limit, no more than `speed_limit` allows; the
distance of slowing down at the pace lies over the limit, and asking for it
paid the vehicle to keep its speed under a limit set below it.  Half was a
floor on effort, and with `speed_limit` saturated and nothing else paying for
speed, the vehicle settled wherever that floor was met -- 13.5 m/s under a
19.4 m/s limit.  Paced, it holds 98-100 % of the limit; the gate below still
lets it give way.

Nor does it pay for distance past what the target speed allows
(`rollout::progress_ceiling_m`): holding the target over the horizon, or,
above it, slowing down to it as `speed_limit`'s speed reference does.  A
plan that covers more reads no more progress, so only `speed_limit` has a
say in the speed over the target.  Paying up to the margin past it, the rule
was worth up to about 8 per m/s over a low limit, against `speed_limit`'s 2:
under a velocity limit of 2 m/s the vehicle settled at about 3 m/s from
12 m/s, and about 3.1 from rest, where the distance asked for (98 % of the
limit's) left nearly all of the margin to be earned over it (#3631).  With
the ceiling it holds 2.1-2.4, inside the tolerance, from either side.  The
ceiling reads the scalar target, not the speed zones: the distance asked for
keeps short of them already.  Where the surplus saturates well within what
the target allows -- half of it asked for, on an empty road with no limit
set -- nothing changes.

Scaling by the *current* speed matters.  A target of "half the cruise speed
for four seconds" is simply unreachable from a standstill -- the acceleration
limit caps a four-second pull-away well below it -- so the rule would be
violated by every plan and the specification would be asking for the
impossible.

The rule is gated on *no traffic stopping us*, so that waiting for a
legitimate reason is not reported as a failure to make progress.  Two things
count: a vehicle close ahead (`headway_slack` no more than `standstill_gap_m`,
2.5 m, above the RSS distance) and anything else close enough to be worth
waiting for (`clearance` within `liveness_clearance_m`, 2 m).  Gating on the
lead vehicle alone ignored crossing traffic and vehicles alongside at
junctions, which is most of what actually stops a car in a city: of 165
reported violations over 500 steps, 90 had no lead vehicle at all but
something within two metres, and only 15 were genuine.

A red light is deliberately *not* in the gate, nor is a stop line or a
crosswalk.  What the
rule demands is capped by the room the nearer stop line leaves -- the distance to the stop station
less the stopping distance from the current speed and `liveness_stop_gap_m`
(1 m), floored at `-liveness_stop_gap_m` -- so approaching a red light
satisfies the rule rather than being excused from it, a rule that is
satisfied still has a gradient towards the line, and a vehicle at rest within
`liveness_stop_gap_m` of the stop station satisfies it.

`makes_progress` wraps that condition in `Always`, so it reads "if nothing
obstructs us at any point in the horizon".  Asking only about the present
instant is the wrong question for a rule about distance covered *over* the
horizon: a road clear now and blocked in two seconds is not one to accelerate
down, and demanding progress there demands a plan the safety rules forbid.
There was a second liveness rule, `keep_moving`, asking pointwise for speed
above a crawl.  It was removed.  It is not a traffic rule -- no road code asks
a driver not to go slowly -- and it existed only to help `makes_progress` stop
the search discovering that standing still satisfies every safety rule.
Measured, it was not needed for that: on fixed situations the plans chosen
with and without it agreed to two decimal places, neither parked from any of
seven starting speeds, and a drive covered 192.3 m against 191.2 m.

What it did cost was a gate.  Any approach to a red light ends at rest, so a
rule demanding speed has to be excused near a stop line, and that excuse is
what made the vehicle stop 18.7 m short of a line it could see from 26 m and
wait there -- a rule made vacuous contributes a constant, and a constant has
no gradient towards the line.  `makes_progress` needs no such excuse, because
what it demands is already capped by the room the stop line leaves.

`obstruction` is `clearance` without two kinds of thing that are close but no
reason to wait: a vehicle that stands still off our path, beside the lane or
behind the ego's rear (one that stopped at the end of its route alongside us
held the ego there for good), and the vehicle the ego is passing (see
below), whose side it is meant to pass within a metre of.  `collision_free`
still reads the full `clearance`, so neither is excused from being avoided.

## Decisions taken by STL

Two things the policy decides are not plans but choices among a few
candidates: which turn indicator to show, and whether to go round a stopped
vehicle.  They are written as rule sets of their own, over a signal of their
own, and the candidate the rules are more robustly satisfied by is taken; a
tie keeps what the policy was doing, so a choice does not flicker.  Each can
be replaced the way `build_rules` can (`EgoPolicy(signalling_rules=...,
passing_rules=...)`), and `stl-driver explain` prints them.

### Turn indicator — `build_signalling_rules`

The indicators are shown at the usual traffic-law timings: from 30 m before
a turn, and for 3 s before a lane change.

The signal is the route ahead, one row per metre over `lookahead_m` (45 m):
how far it swings left and right from the ego's heading, the candidate
indicator, the indicator lit now, and, read at the ego, how far ahead the
next turn to each side starts (`<side>_turn_lead`) and whether the ego has to
move across to one side (`<side>_lane_change`, `<side>_across`).  A turn is a
swing of more than `on_deg` (40°); a gentle bend is not one.
```
signal_left_turn         ◇[0, last](left_swing > on_deg) ∨ left_turn_lead > 0 ⇒ indicate_left > 0
keep_left_lit            lit_left ∧ ◇(left_swing > off_deg) ⇒ indicate_left > 0
no_needless_left         indicate_left > 0 ⇒ ◇(left_swing > off_deg) ∨ left_turn_lead > 0
                                              ∨ left_lane_change > 0 ∨ (lit_left ∧ left_across > 0)
signal_left_lane_change  left_lane_change > 0 ∧ right_turn_lead < 0 ⇒ indicate_left > 0
keep_left_lit_across     lit_left ∧ left_across > 0 ∧ right_turn_lead < 0 ⇒ indicate_left > 0
```
and the same for the right.

**Turns.**  The swing alone lights an indicator late at a large junction:
the route reaches 40° well inside it.  `left_turn_lead` is `turn_lead_m`
(30 m) less how far the ego's front is from where the next left turn starts,
so the indicator is on from when the front reaches 30 m before the start (the
Road Traffic Act Enforcement Order, art. 21: from when the vehicle reaches the
point 30 m before it); it is `-gate_deg` when no turn starts that close.  The
distances ahead are read from the rig origin, at the rear axle: the front is
`ego_front_m` ahead of it, and reaches the point first.  Counted from the rear
axle, the indicator of a long vehicle came on only once its centre, and most of
its length, was past the point.
A turn -- a swing of `on_deg` reached within `lookahead_m` of its start --
starts at the entry of the junction it is made in: the first junction
lanelet (above) the route enters, when the policy has a Lanelet2 map
(`ctx.map`: the runtime lends it by default, `driver.map_dir`), or the stop line of a traffic
light that governs the ego.  Without either, the route says nothing about
junctions, and the turn starts where the route has swung `turn_start_deg`
(3°) towards it -- where the turning lane begins to bend, which across a wide
junction is well past its entry.  A curve that does not swing `on_deg` within
`lookahead_m` of its start is still no turn.  A junction whose span the map
gives (`junction_ahead_m`, `junction_exit_m`) and across which the route
swings `on_deg` or more, between its entry and its exit, is a turn starting
at its entry whatever its length: one straight for most of its length before
it bends would otherwise be seen only once the bend came within
`lookahead_m`, well inside it.  So is one whose way through the map tags a
left or a right turn (`junction_turn`), however little the route swings:
the `turn_direction` of the junction lanelets the route runs along -- crosses
into over the edge between their bounds' first points (or starts in) and
out of over the edge between their last -- `straight` when every one is,
else the one other tag they carry, as Autoware signals from the tag.  A lane
tagged `right` that only bears off to the lane beside, a few degrees across
a junction (Odaiba has such), is a right turn; lanelets tagged both ways, or
a route that ends in the junction, say nothing, and the swing alone decides.
The two swing thresholds are
hysteresis: an indicator goes on for a turn and stays on until the turn is
all but done (`off_deg`, 12°), rather than going out half-way round the
corner.

**Lane changes.**  The policy measures how far the ego has to move across:
from its place on the route to where it is asked to drive -- the route
itself, or the route shifted by the runtime's `lateral_offset_m` -- or,
round a parked vehicle, where the pass takes it beside the vehicle (below),
from the moment the vehicle counts as parked (from the ego's own lane while
the pass is waited out): moving out into the next lane
is signalled like any other move across, and the indicator is on while the
pass is waited out, so the move is not held back again once it may go.
`left_lane_change` is
`+gate_deg` while that is `lane_change_min_m` (1.5 m) or more to the left;
`left_across` while it is still more than `lane_change_settled_m` (0.5 m).
So the indicator goes on for a lane's worth of move, not for a wobble about
the route, and stays on until the ego has settled on the target lane.  The
rules decide when the indicator is lit; the policy holds the move back --
it plans on the route shifted to the ego's own lane (where it last kept to
one, not where it is: held where it is, a little drift each step went
unchecked, and a move held after it had set out stayed part way across),
reporting `lane_change_held` -- until that side's indicator has been lit for
`lane_change_lead_s` (3 s).  Within `turn_lead_m` of a turn the other way,
the turn's indicator is the one shown: the law asks for it from 30 m before
the turn, and the two cannot both be lit.  A move across away from that turn
is then not signalled.  It is still held back -- a lane change the route or
the runtime asks for waits behind the turn -- except for the ego going round
something, out or back: held, it would stand behind what it goes round, or
in the oncoming lane, for good.  That move goes unsignalled, and
`lane_change_unsignalled` is 1 in `debug_scalars` while it does.  A pass is
not put off until its way back could be signalled instead: it needs the
whole of `offset_settle_m` (32 m or more) past the vehicle to get back, so a
vehicle parked anywhere within some 80 m of a turn the other way would be
waited behind for good.  (The way back was signalled, the turn's indicator
going out a few metres before the junction.)  An ego the runtime starts beside its route
(`route.ego_spawn_d_lane`) is shown the route's own lane, so it signals and
then moves across the same way.  The hold is for the move the ego makes
now, so it holds while a pass is waited out too: the ego then drives the
route as published, and a lane change the route asks for -- measured, as
the pass's move is, from the ego's own lane -- waits for its side's
indicator however the stopped thing ahead is judged (a wall at the kerb
reads as a parked vehicle).

A route that itself changes lanes further on -- drawn moving across from
its lanelet onto the one beside it, as a route made with lane changes is --
is one the ego tracks, so it never finds itself off it: measured, the move
is never there, and the route's swing alone (a few degrees) signals
nothing. An ego whose route changed lanes so drove across unsignalled. With
a Lanelet2 map the policy reads the route along the map's lanes
(`stl_driver.lane_paths`, `LanePaths.route_lanes`): each waypoint's offset
from the lane the route's first waypoint is on -- from the middle between a
lane's bounds, not Lanelet2's centreline, which runs straight on past where
a lane tapers -- measured on along the lanes it goes through however they
are cut into lanelets
(`lane_change_offsets_m`), and the waypoints where it moves onto the lane
beside -- a lanelet sharing a bound with it, the same way round, as the
routing graph relates the two sides of a lane change, not a lanelet
following it, as a lane that bends or a turn is (`lane_changes_at`). The
core takes the first of those lane changes that moves a lane's worth
(`lane_change_min_m`; less, lanelets overlapping at a junction's mouth, is
none) and that the ego has not yet settled on the far side of, measured
from the centre of the lane it leaves to the centre of the lane it moves
onto (`lane_centres_m`, read off the lanes, not the route: a route drawn off
a map's points wobbles about them by millimetres, and a waypoint may come
twice): a second one, back or on, is the next lane change, not part of this
one, and one the other way within the lead comes first (the route gave the
first up, before it settled on the new lane; after, it is the next). The
move sets out where the route has moved `ROUTE_LANE_CHANGE_START_M` (0.1 m)
towards the new lane from where it ran along the old one (the median of its
offsets there), so a route running off its lane's centre is lit no earlier.
Of lanelets that leave one edge and overlap -- a junction's
straight way and a turn off it -- the route is read along the one it keeps
to the centre of. From `turn_lead_m` before the
route's move across begins, or as far as the ego goes in
`lane_change_lead_s` when that is farther, what the route still moves
across ahead of the ego counts in the move (`route_lane_change_m` and
`route_lane_change_ahead_m` in `debug_scalars`): its side's indicator goes
on, the move is held on the lane the route sets out on until the indicator
has been lit for `lane_change_lead_s` -- only while the ego is still on that
lane -- and the indicator stays on until the ego has settled on the new one,
as for any lane change. The route starts level with the ego, so once the
ego is past where it crosses onto the new lane the map no longer says it
changes lanes: the lane change under way is remembered, and read on the
centre of the lane the route is on there, until the ego is within
`lane_change_settled_m` of it, a pass starts, or the route no longer
changes lanes that way. Within `turn_lead_m` of a turn
the other way the turn's indicator is lit instead, and the route's lane
change is not held for its own (it would wait behind the turn for good).
Going round something, the pass's move is measured instead. The way across
is not yet looked over for traffic coming up behind for the route's own
lane change (below): `collision_free` still keeps the ego off what is there.

A lane change -- the route's, or to an offset the runtime asks for --
that the indicator no longer holds still waits, the indicator on, while
traffic coming up behind in the lane it moves into would be alongside the
ego before it is across (#3563; `lane_change_way_blocked` is 1 in
`debug_scalars` while it does).  `collision_free` leaves such a road user
out until a plan moves towards it (above), and a plan's lateral offset,
once it does, is too slow to get back: the ego moved out in front of a car
closing at 8 m/s from 10 m back and was struck in its side.  The check is
the pass's (`way_round_is_clear`, below) with two differences.  Only road
users not yet clear ahead of the ego's front count: one ahead is followed,
and `collision_free` keeps the ego off it.  And the band's back end keeps
up with the ego, moving on at its speed now, where a pass's stays where
the ego is, since a pass may stop out in the next lane: a road user slower
than the ego falls back from it and is no reason to wait, so one that
yields is let by.  The move is looked over until the ego is across -- its
offset settled, `offset_settle_m` on -- and a plan horizon after.  Once
the ego has left its lane (by `lane_change_settled_m`) the move is not
held again, and the way back from going round something is not held at
all: either would leave the ego standing out of its lane.

The command changes only when the choice does; the runtime holds the last
one.

### Passing a stopped vehicle — `build_passing_rules`

The rules above keep the ego in a corridor round its route, so a vehicle
stopped in that corridor is something it would queue behind for ever, and
`makes_progress` would excuse it.  The passing rules decide when to go round
instead; the route is then shifted sideways round the vehicle and the
driving rules plan on the shifted route, so `collision_free` still keeps
clear of traffic in the lane the shift moves into.

Until the ego has left its lane (moved `lane_change_settled_m` off where it
last kept to it), the route is shifted only while the way round is clear:
no road user is forecast, at constant velocity until the ego is back in
its lane, on the far side of the ego's own footprint and within the
clearance of the band the ego sweeps moving out, anywhere from beside the
ego to as far as it can have got by then -- a car coming up behind in that
lane, one coming the other way, or one standing in it (`pass_way_blocked`).
What the pass goes round is not traffic.  A road user standing still, or
creeping slower than `stopped_speed_mps`, counts as much as one moving:
the stopped vehicles a pass gathers are only those in the ego's own lane,
so, looking only at road users faster than that, nothing looked at a car
standing in the lane the pass moves into.  The ego went round into that
lane, stopped head on to the car 5 m off, and the car, creeping on at
0.08 m/s, drove into it.  One moving against the route, however slowly,
is coming the other way, and counts within the gap below.  One coming the other way counts within
`passing.oncoming_gap_m` (3 m, about a lane's width) further of the band
as well: it is in the lane the pass moves into, and a stack goes round only
into a lane clear of oncoming traffic, not into one where a metre would be
left abreast of it.  Judged on the clearance alone, an ego waiting behind a
parked car on a road whose lanes left a little more than a metre beside an
oncoming car set out each time the forecast put that car just outside the
band -- on a bend, it moves across the band's edge as it comes -- and
stopped again when it was back inside: it crept up on the parked car
while the oncoming car went by.

How long the ego is out of its lane follows from the pass itself
(`PassSweep`), not from a fixed time.  The pass lets go of the vehicle once
the ego's rear is past its front, and the plans then bring the ego back onto
the route over as far as a plan's lateral offset takes to settle at the
speed the ego can have there, speeding up as fast as a plan may go:
`max(8 m, speed x horizon)`, and no more than `cruise_speed_mps x horizon`
(32 m by default).  The time to cover that from
where the ego is, at the pace `makes_progress` expects (speeding up at
`pace_accel_mps2` to the target speed, never reckoned below
`creep_speed_mps`), is the time looked over, plus one plan horizon: until
then the plans see whatever comes within that horizon, and an ego still
out of its lane stops for it there rather than get back.  Reckoned at
the cruise speed whatever the speed, a pass from rest round a pedestrian --
let go of at little more than walking pace, back in its lane a few metres
on -- was taken to keep the ego out of it seconds longer than it does, and
waited for good for a sight of the road beyond what the runtime reports
(below).  How far the ego
can have got by a time is reckoned as fast as a plan may go (the envelope's
highest acceleration, to `speed_tolerance_mps` over the target).  With the
default settings, from rest just behind a parked car, the time is about
12.3 s and the band reaches about 50 m ahead, so an oncoming car holds the
pass while its centre is within about `53 m + 12.3 s x its speed`: 151 m at
8 m/s, 225 m at 13.9 m/s (`the_way_round_is_looked_over_until_the_ego_is_back_in_its_lane`
asserts these).  A blocked pass reports the time as `pass_horizon_s` and
how far ahead the ego is back in its lane as `pass_back_m`.

The check sees only the road users the runtime reports, so road it cannot
see is not taken for empty (#3721).  The runtime says how far it reports
them (`actor_range_m`: its `actor_horizon_m`, 300 m by default, or, with
`actor_sensors`, the longest range of a sensor whose view takes in the
forward axis, capped by `actor_horizon_m`), and the road beyond may hold a
car coming the other way that nothing reports.  So the pass also waits
while the way round needs to see farther than that: while a car just beyond
the range -- its centre there, 5 m long -- coming at the posted speed limit
would come within the clearance of the band's far end before the time
looked over is up.  That is the band's reach, the clearance and half the
car, plus the time looked over times the limit: from rest just behind a
parked car, with the default settings, about `53 m + 12.3 s x limit`, 225 m
at 13.9 m/s and 156 m at 8.33 m/s.  Where the road gives no limit (0,
unknown), unseen traffic is reckoned at the fastest the driver would itself
go without one, its cruise speed or `default_speed_limit_mps` (13.9 m/s),
whichever is faster: it gives traffic no less than it gives itself, and
reckoning a slower car would let an unseen one at the usual urban limit
meet the ego.  A blocked pass then reports how far the way round has to be
seen as `pass_sight_needed_m` and how far road users are reported as
`pass_sight_range_m`.  The distance is along the route from the ego's rig,
where the range is a radius from the ego: on a bend the road beyond bends
nearer, so the check errs towards waiting.

No one may lawfully come the other way in a lane that runs the route's way
(Japan's Road Traffic Act, arts. 17 and 20: a vehicle keeps to the lanes of
its own direction; a Lanelet2 lane beside in one's own direction is a
one-way lanelet sharing the bound the same way round).  A pass into such a
lane reckoning a car coming the other way held for sight of road no one
could come along: a pass round two parked cars into a lane beside in the
route's own direction needed 400.6 m of sight against a 400 m range and
waited for good, where passes a metre shorter set out.  So where the map
says the lane the pass moves into runs the route's way all along the band
-- every route waypoint from the last one at or behind the ego's rear to the
first one at or past the band's far end (`lanes_beside`: `same` on that
side, from `stl_driver.lane_paths`: a lanelet sharing the bound the same way
round) -- the unseen car it reckons with is one coming up behind in that
lane at the same speed: it must not come within the clearance of the band's
back end, the ego's rear where it is now, before the time looked over is
up.  The back end stays put, as the check holds it (a pass may stop out in
the next lane), so the car closes at its whole speed: the ego's own speed
is not taken off.  That is the ego's rear overhang, the clearance and half
the car, plus the time looked over times the limit -- from rest just behind
a parked car, with the default settings, about 176 m at 13.9 m/s, where the
other way it is about 225 m (the band's reach ahead, less the overhang,
shorter).  Ahead, a car going the route's way moves on at a speed of 0 or
more, so comes no nearer the band than one standing: the band's reach, the
clearance and half a car.  The farther of the two is what has to be seen,
and is what `pass_sight_needed_m` reports.  Where the map says the lane
runs the other way (`opposite`: a lanelet sharing the bound turned round,
or one that may be driven either way), says nothing of some waypoint on
the band, or gives no `lanes_beside` at all, the car coming the other way
is reckoned with, as before.

With the default settings the reach needed, against the 300 m default
range (and the 150 m it was):

| Where the ego sets out from | 13.9 m/s | 8.33 m/s |
|---|---|---|
| At rest just behind the parked car | 225 m | 156 m |
| Rolling up at the cruise speed | 231 m | -- |
| At rest where it waits (`hold_back_m`, about 24 m behind the car's rear) | 268 m | 189 m |

Every one is within 300 m, so a pass can set out on a 50 km/h road from
wherever the ego waits for it; none is within 150 m.  A 250 m range would
leave an ego that has stopped where it waits on a 50 km/h road behind the
parked car for good.  A runtime that gives no range (a policy served in a process of
its own, which the framework lends nothing) keeps the old behaviour: road
no reported actor covers counts as empty.  Two gaps remain: the range is
the runtime's reach, not what the parked car itself hides of the oncoming
lane (`actor_occlusion` leaves such a car unreported, but the road behind
it still counts as seen), and into a lane not known to run the route's
way unseen traffic coming up behind is not reckoned with (the sensors'
reduction looks forward; with the default all-round range, the band's
reach ahead, with a car coming the other way, is always the longer).  A narrower
range set by the scenario (`actor_horizon_m`, or `actor_sensors`) holds the
passes whose reach it does not cover.
Meanwhile the ego keeps to its lane, the indicator on, behind the vehicle as
far back as it follows a lead; and the shift ramps out from where the ego
is, not from where the pass was first called for.  The plans alone did not
keep the ego back: a plan's lateral offset is bounded and settles slowly,
so on a route already shifted it could only stand still or move out, a
little at a time.  A car coming up behind is left out of `collision_free`
until a plan moves half `lane_half_width_m` towards it, and a slow plan
never did; the ego crept out in front of it.  Held up by oncoming traffic, the
ego crept on along its lane instead, leaving the move out behind it, until
it stood so close behind the vehicle that no plan could get round.

The signal is the ego's recent past, one row per 0.1 s back to `wait_s`
(3 s): whether a stopped vehicle blocks the corridor, whether it is parked,
whether a red light governs us, the candidate, and whether a pass is under
way.  "Red" is a red (or still stoppable amber) light that bears on the
pass: one what is gone round may be queued at -- it is, or is joined with,
a vehicle, a motorcycle or a bicycle, a road user that keeps to the lights
-- or one whose line the ego, gone round, would stop at before its rear is
past the obstacle.  A pedestrian or a prop standing in the lane is held by
no light, and one short of a red light further on is gone round as with
no light: held back for the light, the ego stood behind a pedestrian at the
lane's edge for as long as the light further on stayed red.  The same reading
tells a stalled pass (below) whether the light is what holds it.
```
pass_a_parked_vehicle   □[0, last](blocked ∧ parked ∧ ¬red) ⇒ pass
finish_the_pass         passing ∧ blocked ⇒ pass
pass_only_what_blocks   pass ⇒ blocked
```
"Parked" is three things.  The vehicle sits off the centre of the lane: one
stopped in the middle is traffic, and the queue it heads is not the ego's to
jump.  It lies along the lane, within `aligned_deg` (30°): one stopped across
the path in a junction is waiting to go, not parked -- going round one
oncoming vehicle that had stopped mid-turn put the ego into it.  A vehicle
whose heading the runtime could not report (a non-finite quaternion, read as
the identity with a square footprint) never counts as along the lane, so
never as parked: the stand-in heading would otherwise decide by how the map
happens to lie.  And going round it leaves the ego's box, the shift cut back
to the room the road leaves beside it, at least the clearance from it: the
road is the drivable extent the map gives (an adjacent or opposite lane
included) less the ego's half width and its tracking error
(`ego_tracking_error_m`, `ShiftRoom`);
with no map there is no bound.  Beyond that floor the road may cut a pass
back -- the side margin, the RSS distance abreast -- and `collision_free`
judges the plans that drive it; but what is gone round is excused from
`collision_free`, so a pass the road leaves less than the clearance beside
is not set out on at all: on a road 2.8 m to the left, a pass cut back to it
went by 0.55 m from a car the clearance asked 0.94 m of.

"Blocks" is anything that would hold the ego up on its route: its box
reaches across the ego's side, or -- though the boxes clear -- beside it
`collision_free` could not hold, or perception takes it for a vehicle to
follow (the same per-disc test as lead capture: a disc's centre within
`lead_capture_half_width_m`).  Either way
the ego would otherwise queue behind it for ever.

Parked vehicles one after another on the same side are one obstacle when
each is less than a taper off the one and a taper on to the next (below),
at the ego's speed, plus the ego's reach ahead of and behind its rig
(about 29 m from rest by default) on from the last: from the first one's rear
to the last one's front, shifted as far as whichever needs the widest
shift, and held until the ego's rear is past the last one's front.  That is
too little room for a pass round one to give its shift back and a pass
round the next to take it on again.  Gone round one at a time, a pass
round the first gave its shift back into the second, and the ego stood
beside the first for ever.  A vehicle stopped in the middle of the lane, or
on the other side, is not joined to the one before it.  Every vehicle of
the group is what the pass goes round, and none of them is something the
ego waits for: excusing only the first, the ego counted as held up beside
the next whenever the shift, kept on the road, passed it close, and a pass
that stalled there never widened.  A vehicle the ego is already past
starts a group only while a pass round it is under way: a route that
starts beside one would otherwise size the pass round the next by both.

Joined, a group's way round is longer than the way round its first car,
and may need more sight than the runtime gives (below) where the way
round the first alone needs less.  From rest behind two cars parked 36 m
apart on a 50 km/h road whose road users are reported to 300 m, the way
round both needed about 340 m of sight: the ego waited behind them for
good, with no road user in sight at all.  So where the way round the
group is not seen that far, it is gone round in stages where it can be
(`passing::stage_wait_m`, `pass_stage_wait_m` in `debug_scalars`): round
as many of its first cars as the sight covers, if, after them, the ego
can be back in its lane -- the pass's shift given all back, its taper and
the ego's box clear of the last of them -- with its box clear of the next
car, and a pass round the next setting out from rest there clears it all
the way round.  It waits there, or farther back where a pass round the
next would wait (`hold_back_m`).  That stage is a pass of its own: its
way round is looked over, sight included, only as far as the ego is back
in its lane after the cars it goes round; they are let go of as a lone
car is; and the pass round the next sets out from the ego's lane, once
the way round it is clear, as any pass does -- it is not carried on from
out of the lane.  The way round each stage is still seen as far as it
needs to be, so nothing in the argument below changes.  Where the gap
is too short for that, the group is gone round as one, as before, and,
where its way round is not seen, waited for: a long ego, whose taper and
reach need more of the gap than two car lengths, may still wait behind
cars that a car would get round.

While a pass is waited out, the move across that the indicator signals is
measured from the ego's lane (where it last kept to one), not from where
it is: an ego still on its way back in from going round one vehicle
signalled for going round the next only once it was nearly back, was held
for the indicator's lead once it might go, and by then stood too close
behind the vehicle to get round it.

The shift is sized on the same boxes `collision_free` judges a plan by: the
ego's centreline keeps `ego_half_width + obstacle_half_width +
max(side_margin_m, clearance + rss_abreast_m)` from the
obstacle's centre (its half width across the route from its box's corners,
at its angle to the route; `rss_abreast_m` the RSS lateral distance from a
road user of the obstacle's own kind).  Where the route bends beside the
obstacle the ego's turned box reaches further than abreast of a straight:
the pass is then widened to the least shift that clears all the way round
(`least_clearing_widen`), as far as the road beside it allows and the
turned box can reach past the ego's half width.  So `side_margin_m` (0 by default: no
requirement) is a requirement's least edge-to-edge gap of a pass -- set it
to 1.0 for a metre -- and the shifted route never leaves the
ego beside the obstacle with every plan forward breaking `collision_free`
(sized on the side margin alone, short of the rule's margin, a pedestrian
at the lane's edge was passed 0.2 m short of the rule, and the ego stopped
behind it for good).  It is no wider than that either: sized on the discs
round the boxes, it took 0.3–0.4 m more than either margin asks for.

A plan's lateral offset settles over `max(8 m, cruise × horizon)`, so an
ego already close behind its obstacle may still find no plan that gets by.
When a pass stalls -- the ego and its plan standing still for longer than
1 s, with no light holding it and no traffic (`ActorRole::Obstacle`) in
view -- the shift widens at 0.5 m/s (`pass_widen_m`), as far as
the road beside the obstacle (the tracking error inside its drivable
extent, an opposite lane included) allows, until a plan gets by; it keeps that width
until the pass ends, and starts again from none when the obstacle changes.
Vehicles gone round as one stay the same obstacle while any of them is
still in the group: the first dropping out -- pulling away, or unseen for a
step -- does not start the widening again beside the next.
This is a last resort, for a shift the plans cannot follow in the room
left.

The shift is taken on, and given back, along the path the plans drive
(`rollout::kinematics`) set out from the lane and settled at the shift: the
sextic `shift x S(s / L)`, `S(u) = sum_{i=3}^{6} C(6,i) u^i (1-u)^(6-i)`,
whose curvature is 0 where it starts and ends and peaks at `K shift / L^2`,
`K = 8.13` (`passing::taper_share`). (Laid as half a cosine wave, its
curvature stepped to its peak where it began, which no wheels turning at a
finite rate follow: on mini-carla a bus set out from rest 12.9 m short of a
child, its plans could not take the shift on in time, and it stopped 0.3 m
short of the child.) The taper `L` follows from the ego's limits and the
speed the pass is set out on, not from a fixed length: no tighter than the
ego may turn at the speed reached by its end -- the less of the
specification's `limits.max_curvature_per_m` (its smallest turning radius;
none by default, and a session without it is refused) and the wheels'
`tan(lock · curve(v)) / wheelbase` -- speeding up at `pace_accel_mps2`
along it, within `limits.max_lat_accel_mps2` at that speed --
`L >= sqrt(shift K / k)` and `shift K (v^2 + 2 pace L) <= a_lat L^2` --
and, the wheels given, its curvature changing no faster than they turn at
the speed reached at each point of it (`v shift |S'''| / L^3`), the
shortest that meets all three.
The taper ends a little before the obstacle's rear, where the ego's box
comes within the clearance of it (`ego_ahead`: the ego's front
bumper and that margin), and starts no sooner than where the ego is.  The
pass is held until the ego's rear is past the obstacle's front, and the
shift is given back over the same taper at the speed the pass set out at.

From its lane a pass sets out only with room for that taper at the speed
the ego has (`PassGeometry::set_out`, `AtSpeed`); with less it waits, and
stops first -- where a comfortable stop still leaves the shift room to be
taken on from rest at full lock (`StopFirst`), or, if no such stop fits
(`Neither`), as soon as it comfortably can.  Either way -- at speed or from
rest -- it sets out only if the ego's box, turned the way the pass moves it,
keeps the clearance clear of the vehicle's box all the way round and
back (`pass_clears`, looked at every `creep_speed_mps x step_s` along the
route): a car 6.44 m behind a parked truck, going round from rest over the
tightest taper, swings its front corner to within 0.577 m of the truck's,
and, set out on, stood half out in the next lane for good.  While a pass is pending (the wait, or a
way round not yet clear), the route ends where the ego is to wait: the
whole taper from rest, plus `ego_ahead`, behind the obstacle's rear
(`stop_at_route_end`, braking at the comfortable rate), so a pass set out
on from rest takes its whole shift on before it is beside the obstacle.
A stopped vehicle counts as blocking from far enough off for that stop:
`passing.reach_m` (20 m) ahead of the ego's front, or the comfortable
stopping distance from the ego's speed plus that hold, if farther (about
25 m at 8 m/s).  An ego already closer than that, or than its stopping
distance, stops as soon as it comfortably can and sets out from rest over
what room is left, as slowly as `comfort` holds it to on a move that
short -- never over less than it can turn across in at full lock,
`pi sqrt(shift / 2 k)`, so too little room leaves it behind.  Committed
a few metres before a truck at 2.2 m/s over a ramp squeezed to 6 m, the ego
arrived yawed against a route-aligned footprint and crept by short of the
side margin (#4193).

Too close from rest, no pass gets by, and the driver has no reverse gear to
make more room (`no_reverse`). The ego's and the obstacle's discs
(`collision_free`; 0.6 m of `collision_margin_m` in #4208) asked for some 0.3
m more than their boxes, and from rest too close behind the obstacle no move a
car can steer forward, even at full lock, keeps them apart: every moving plan
breaks `collision_free`, the standing plan wins, and the ego stands behind the
obstacle for good, the stall widening its shift as far as
`passing.max_shift_m` to no avail (a wider shift only needs a longer move).
Behind an 8.0 x 2.9 m truck parked 0.65 m off the lane centre, a 4.55 x 2.10 m
car gets round from rest with its rig 7.6 m behind the truck's rear and stands
from 7.4 m or less; coming up at 6.85 m/s, the core's plan stops it 7.75 m
back, but a CARLA car braking at some 4.5 m/s^2 stopped at 6.44 m and timed
out (#4208). A scenario that stops its ego behind a stopped vehicle -- or sets
the vehicle down close ahead of it -- should leave the stopping distance from
the ego's speed plus that room from rest between them: for this truck at 6.85
m/s, its rear some 13 m or more ahead of the ego's rig.

The road a pass is kept on goes on across an unmapped painted area between
lanelets, up to `road_bridge_m` (2.5 m) wide, to the road beyond it: where
the road as read cuts a shift back, the policy asks the map again past that
edge, and takes the road to the far side of whatever road it finds there --
unless a barrier line (`road_border`, `curbstone`, `fence`, `guard_rail` or
`wall`) lies across the area, which parts the road beyond from the ego's.
A map leaves such an area between two solid lines where a painted median
widens towards a junction, between a lane and the oncoming one, or where a
turn pocket splits off; a lane is wider than 2.5 m, so none lies in one.
Only a Lanelet2 map says where its barrier lines are; on any other the road
is never carried across.  (A car parked at the kerb's side
of a lane the map left 1.7 m short of the oncoming lane was never gone
round: the shift was cut back to the ego's own lane, too narrow to get by
in, and the ego stood behind the car for good, its indicator on.)

## Two evaluations, deliberately different

`RuleSet.spec_robustness` is the plain conjunction of every rule under exact
min/max semantics.  That is the specification: what gets reported, and what
decides whether a plan is acceptable.  It equals the minimum over the
individual rules, which is what makes the per-rule breakdown in
`debug_scalars` a genuine decomposition rather than a parallel calculation.

The objective (`core/src/ruleset.rs`) is the weighted, saturated sum described above, evaluated
with a smooth approximation so it has useful gradients.  That is what the
optimizer ascends.

They are not the same function on purpose.  A min of mins is flat in every
rule except the currently-worst one, so a gradient step improves exactly one
rule at a time and the others are invisible.  Keeping the scoring function
separate from the specification is what makes the search tractable without
weakening what "satisfied" means.

## Intervals are indices

The STL semantics (STLCG++'s, which the Rust core reimplements) measure
temporal intervals in timesteps, not seconds.  Every rule
that wants a wall-clock window goes through `Horizon.index_at`, so changing
the step size cannot silently reinterpret a rule.  Row `k` of the signal is the
state at `(k + 1) × step_s` -- now is not a row -- so `index_at(0.5)` is row 4
at the default 0.1 s step, and `lane_keeping`'s window really does open at
0.5 s.  A count of rows, such as the emergency plan's 1.2 s window, goes
through `Horizon.rows_within` instead.  A bounded interval must
also fit inside the horizon: STLCG++ pads a robustness trace beyond its
bounds with `-1e9`, which would read as a catastrophic violation.
The core refuses such a rule when the policy is built.
