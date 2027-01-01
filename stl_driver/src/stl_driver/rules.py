# SPDX-License-Identifier: Apache-2.0
"""**The driving specification.** This is the file to edit.

Eleven formulas in Signal Temporal Logic (one more with the turn speed cap, one
more with a time headway to keep) that say what the vehicle may and may not do,
ten more (:func:`build_signalling_rules`) that say when it signals a turn or a
lane change, and three
(:func:`build_passing_rules`) that say when it goes round a stopped vehicle.
Everything else in the package -- the rollout, the search, the gRPC plumbing
-- exists so that these can be evaluated on a candidate plan and maximised.
Change the behaviour here, not in the planner.

The file is deliberately nothing but the specification, written in the small
STL language of :mod:`stl_driver.stl`. The policy builds its rules from the
functions here and hands them to the Rust core, which evaluates and optimises
them: editing this file changes how the car drives, with no Rust to rebuild.

The core carries the same rules built in (``core/src/rules.rs``) for the
callers that have no Python -- the Rust tests -- and
``tests/test_binding.py`` checks that the two say the same thing, formula for
formula. An edit here that is meant to stay is made there too; one that is
an experiment fails that test as a reminder, and drives as edited.

Replacing it wholesale
----------------------
:func:`build_rules` is the only thing anyone outside this file calls, so an
alternative specification is a module that offers the same function::

    from stl_driver.policy import EgoPolicy
    from stl_driver.rules import RuleSet
    from my_rules import build_rules

    policy = EgoPolicy(rules=RuleSet(build_rules(config)))

``EgoPolicy`` takes the rule set directly, so nothing needs editing or
monkey-patching to drive by a different set of rules.

How a rule takes part
---------------------
``weight``
    Its pull in the objective the optimizer ascends.

``margin``
    How much slack is enough.  The objective saturates each rule's
    contribution around its margin, so a safety rule that already holds with
    room to spare stops competing with the liveness rules.  Without this, a
    plan would keep buying more clearance it does not need at the cost of ever
    getting anywhere.

``hard``
    Whether a violation may summon the emergency plan, and how the objective
    treats a violation.  See :meth:`RuleSet.objective`.

``unbounded_penalty``
    Score a soft rule's violation as a hard rule's is: linearly and without
    limit, so that however deep the violation, the rule still pulls the plan
    back.  It does not summon the emergency plan.

``priority``
    Above 0, where the search ranks the rule ahead of the objective: a plan
    keeping it (or breaking it least) comes first, after one satisfying every
    rule.

Every rule reads the ``[T, D]`` signal described by :class:`stl_driver.stl.Col`,
whose columns are all *slacks* -- quantities that should stay positive -- so
each rule compares against the constant ``0``.  Speed limits, stop-line
positions and route lengths change every step; folding them into the column
rather than the formula is what lets the formula tree be built once instead of
at 10 Hz.
"""

from __future__ import annotations

from stl_driver.config import STLDriverConfig
from stl_driver.stl import (
    Always,
    And,
    Col,
    Eventually,
    Formula,
    Implies,
    Or,
    PCol,
    Rule,
    RuleSet,
    SCol,
    column,
    validate_rules,
)

# Re-exported so that `from stl_driver.rules import RuleSet` keeps working and
# a replacement specification can import everything it needs from one place.
__all__ = ["Rule", "RuleSet", "build_passing_rules", "build_rules", "build_signalling_rules"]

#: The weight of the rules that stop the vehicle short of a line,
#: `stop_on_red`, `stop_at_stop_line` and `yield_at_crosswalk`: one stop is
#: worth what another is.
_STOP_WEIGHT = 6.0
#: Their margin (`stop_on_red` says why it is small), and `time_headway`'s.
_STOP_MARGIN = 0.5


def build_rules(config: STLDriverConfig) -> tuple[Rule, ...]:
    """Construct the specification.

    Called once, when the policy is built.  Nothing scenario-dependent appears
    here -- speed limits, stop-line positions and route lengths reach the
    formulas through the signal's columns, not through these constants.
    """
    limits = config.limits
    horizon = config.horizon
    last = horizon.n_steps - 1

    speed = column("speed", Col.SPEED)
    accel = column("accel", Col.ACCEL)
    jerk = column("jerk", Col.JERK)
    offset = column("lateral_offset", Col.LATERAL_OFFSET)
    lateral_accel = column("lateral_accel", Col.LATERAL_ACCEL)
    clearance = column("clearance", Col.CLEARANCE)
    headway = column("headway_slack", Col.HEADWAY_SLACK)
    lead_room = column("lead_room", Col.LEAD_ROOM)
    stop_slack = column("stop_slack", Col.STOP_SLACK)
    light = column("light_gate", Col.LIGHT_GATE)
    route = column("route_slack", Col.ROUTE_SLACK)
    progress = column("progress_slack", Col.PROGRESS_SLACK)
    headroom = column("speed_headroom", Col.SPEED_HEADROOM)
    obstruction = column("obstruction", Col.OBSTRUCTION)
    route_end = column("route_end_slack", Col.ROUTE_END_SLACK)
    zone_headroom = column("zone_headroom", Col.ZONE_HEADROOM)
    sign_slack = column("sign_slack", Col.SIGN_SLACK)
    sign = column("sign_gate", Col.SIGN_GATE)
    crosswalk_slack = column("crosswalk_slack", Col.CROSSWALK_SLACK)
    crosswalk = column("crosswalk_gate", Col.CROSSWALK_GATE)
    time_headway = column("time_headway_slack", Col.TIME_HEADWAY_SLACK)

    # "Nothing is stopping us" -- what the liveness rules are gated on, so that
    # waiting for a legitimate reason is not reported as a failure to make
    # progress. The two of them need different answers, and used to share one.
    #
    # Three things count as a reason, and the third was missing: a red light,
    # a vehicle close ahead, and *anything else* close enough to be worth
    # waiting for. Gating on the lead vehicle alone ignored crossing traffic
    # and vehicles alongside at junctions, which is most of what actually
    # stops a car in a city.
    #
    # Traffic only. A red light needs no gate here, because what
    # `makes_progress` asks for already accounts for the stop line: the
    # distance demanded is capped by the room the line leaves, so approaching
    # one satisfies the rule rather than being excused from it -- and a rule
    # that is satisfied still has a gradient, which is what carries the
    # vehicle up to the line instead of leaving it stopped short of it.
    #
    # Clearance to what can obstruct us, not to everything: a stopped vehicle
    # the policy is going round (`stl_driver.passing`) is passed close by on
    # purpose, and counted here it would excuse standing behind it for ever.
    # The lead obstructs a plan nearer it than following it takes at the
    # lead's speed, not the plan's (`lead_room`): read at the plan's own
    # speed, a plan could make itself obstructed by heading at a stopped
    # vehicle fast, and be asked for no progress at all.
    unobstructed_now = And(
        lead_room > limits.standstill_gap_m,
        obstruction > limits.liveness_clearance_m,
    )

    rules: tuple[Rule, ...] = (
        # -- legality ------------------------------------------------------
        Rule(
            "speed_limit",
            # Every row is judged, against a limit no lower than the speed
            # reference there (the rollout's `speed_headroom`,
            # `rollout::speed_reference`): a comfortable slow-down to the
            # limit. Over a limit that just dropped below the speed, slowing
            # down as the reference does is not a violation; slowing down
            # less is. Judged from t = 0
            # against the limit itself, the worst row was the first one
            # whatever the plan did, so braking scored no better than holding
            # the speed, and the search held it.
            Always(headroom > -limits.speed_tolerance_mps),
            weight=2.0,
            margin=1.0,
            # Soft -- being over the limit is no emergency -- but a violation
            # is scored without limit. Saturated like any soft rule's, the
            # rule's pull died once the vehicle was a couple of m/s over:
            # under a limit that dropped below its speed, or a stop request,
            # `makes_progress` still paid for distance, and the vehicle sped
            # up. All the rule ever asks for is less speed. Braking can still
            # trade against safety -- less clearance to an actor behind or
            # crossing -- but to a lower target it never asks for more
            # braking than the reference's `pace_decel_mps2`, and braking
            # harder earns it nothing; a stop request, and a speed zone the
            # comfortable rate no longer reaches in time, ask for more
            # (`rollout::speed_reference`, docs/RULES.md).
            unbounded_penalty=True,
            # Checked against the target speed, not the posted limit
            # (`STLDriverConfig.target_speed_mps`): a legal speed more than
            # the tolerance above the cruise speed violates it too.
            description=(
                "Never exceed the target speed -- min(cruise speed, posted limit"
                f" or the {limits.default_speed_limit_mps:g} m/s fallback) -- by"
                " more than the tolerance."
            ),
        ),
        Rule(
            "no_reverse",
            # Currently guaranteed by the model -- `rollout` floors the speed
            # at zero -- so this reads as a tautology today. It is kept
            # because it states the requirement rather than leaving it as an
            # unwritten property of the kinematics: if the model ever gains a
            # reverse gear, or the floor is relaxed to recover gradient, this
            # is the line that notices.
            Always(speed > -0.05),
            weight=4.0,
            margin=0.5,
            hard=True,
            description="Never plan to travel backwards along the route.",
        ),
        Rule(
            "stop_on_red",
            # The gate is a signed constant, not a distance, so an inactive
            # light makes this vacuously true at exactly +gate_magnitude
            # instead of at whatever the stop slack happens to be.
            Always(Implies(light > 0.0, stop_slack > 0.0)),
            weight=_STOP_WEIGHT,
            # Where having room to spare stops being worth more, and it has to
            # be small for the same reason `collision_free`'s does: at 2.0 the
            # rule paid the vehicle to stay away from the line.
            #
            # Decomposed at a settled stop 7.2 m short of a line it had every
            # right to reach: `stop_on_red` contributed +11.36 and
            # `makes_progress` -6.17, and closing three of those metres would
            # have cost 7.9 of the first to gain 5.0 of the second. So it sat
            # there, and the objective was right to keep it there -- given
            # what it had been told a metre of distance from a stop line is
            # worth.
            #
            # At 0.5 the same three metres cost 0.5. Nothing about the safety
            # argument changes: the rule is hard, so below zero the penalty
            # stays linear and unbounded, and only the reward for surplus is
            # capped.
            margin=_STOP_MARGIN,
            hard=True,
            description="While a red or amber light governs us, never cross its stop line.",
        ),
        Rule(
            "stop_at_stop_line",
            # A stop line no light governs -- a stop sign's or a road
            # marking's -- read off the map. The gate is up from the
            # moment the route is seen to cross the line until the ego has
            # stood at it for `stop_sign.dwell_s`; the line is then done with
            # (`core/src/stop_sign.rs`). Weighted, margined and hard as
            # `stop_on_red`, for the same reasons.
            Always(Implies(sign > 0.0, sign_slack > 0.0)),
            weight=_STOP_WEIGHT,
            margin=_STOP_MARGIN,
            hard=True,
            description=(
                "At a stop line no light governs, stop before it and stand there before going on."
            ),
        ),
        Rule(
            "yield_at_crosswalk",
            # A crosswalk the route crosses, read off the map, while a
            # pedestrian is on it or waits beyond one of its ends: stop before
            # its near edge until no pedestrian is at it -- off the crosswalk,
            # not only out of the ego's lane (`core/src/crosswalk.rs`). One the
            # ego can no longer stop before is left to `collision_free`.
            # Weighted, margined and hard as `stop_on_red`, for the same
            # reasons.
            Always(Implies(crosswalk > 0.0, crosswalk_slack > 0.0)),
            weight=_STOP_WEIGHT,
            margin=_STOP_MARGIN,
            hard=True,
            description=(
                "While a pedestrian is on a crosswalk ahead, or waits at its end to cross, stop "
                "before it."
            ),
        ),
        Rule(
            "stop_at_route_end",
            # Where a route ends -- one published shorter than
            # `Limits.route_ends_within_m`, a stop the runtime sends the
            # vehicle to -- always have room to stop before its end. The
            # column is the room left at the cap while the route goes on, so
            # the rule is satisfied and silent there; no gate is needed.
            Always(route_end > 0.0),
            weight=6.0,
            # Small for the reason `stop_on_red`'s is: a larger margin pays
            # the vehicle to stop short of where it was sent.
            margin=0.5,
            hard=True,
            description="Where the route ends, stop before its end.",
        ),
        # -- safety --------------------------------------------------------
        Rule(
            "collision_free",
            # The margin is already folded into the column, so the threshold
            # stays 0 like every other rule's.
            Always(clearance > 0.0),
            weight=10.0,
            # Where surplus clearance stops being worth anything, and it has to
            # be small, because this rule outweighs every other by design.
            #
            # At 2.0 the objective still paid about 9.4 per metre of clearance
            # at the half-metre a car passing in the next lane leaves, against
            # 2.0 per metre of progress from `makes_progress` -- so backing off
            # scored nearly five times what getting on did, and the search
            # took that trade whenever traffic came past. Measured, on a
            # 400-step drive: 44 steps braked below -1 m/s^2 with every rule
            # satisfied by simply holding speed, and on 33 of them the
            # objective preferred the braking plan outright.
            #
            # Half a metre saturates by about a metre and a half of clearance,
            # which is as much air as any plan needs to be judged safe. Nothing
            # about the safety argument changes: this is a hard rule, so the
            # penalty *below* zero stays linear and unbounded, and only the
            # reward for surplus is capped.
            margin=0.5,
            hard=True,
            description="Keep clearance from every predicted actor at all times.",
        ),
        Rule(
            "safe_headway",
            Always(headway > 0.0),
            weight=5.0,
            margin=3.0,
            description="Keep the RSS safe distance, bumper to bumper, behind the vehicle ahead.",
        ),
        Rule(
            "stay_on_route",
            Always(route > 0.0),
            weight=4.0,
            margin=5.0,
            hard=True,
            description="Never plan past the end of the published route.",
        ),
        # -- lane keeping --------------------------------------------------
        Rule(
            "lane_keeping",
            # Judged from half a second in, not from now.
            #
            # The plan starts at the *measured* lateral offset, so over the
            # full horizon the worst value is whatever the vehicle inherited
            # and no choice of parameters can change it. An `Always` from t=0
            # is therefore not merely uninformative -- its gradient to the
            # lateral parameters is identically zero, and a car nudged out of
            # lane would have no reason to come back. Excluding the opening
            # moments asks the plan about the part of the future it controls.
            Always(
                (offset < limits.lane_half_width_m) & (offset > -limits.lane_half_width_m),
                interval=[horizon.index_at(0.5), last],
            ),
            weight=3.0,
            # The margin is nearly the full half-width, which is what makes
            # this rule *centre* the vehicle rather than merely keep it inside
            # the corridor. A small margin would saturate as soon as the plan
            # was legal, and a car sitting 0.9 m off centre in a 1.2 m corridor
            # would have no reason to come back.
            margin=limits.lane_half_width_m * 0.85,
            description="Stay within the corridor around the route centreline.",
        ),
        # -- comfort -------------------------------------------------------
        Rule(
            "comfort",
            Always(
                (accel < limits.max_accel_mps2)
                & (accel > -limits.max_decel_mps2)
                & (jerk < limits.max_jerk_mps3)
                & (jerk > -limits.max_jerk_mps3)
                & (lateral_accel < limits.max_lat_accel_mps2)
                & (lateral_accel > -limits.max_lat_accel_mps2)
            ),
            weight=1.0,
            margin=0.5,
            description="Keep acceleration, jerk and lateral acceleration within comfort bounds.",
        ),
        # -- liveness ------------------------------------------------------
        # Standing still satisfies every rule above. These are what stop the
        # optimizer from discovering that and parking forever. Stating them as
        # logic rather than as a progress bonus in the cost keeps the whole
        # specification in one language -- and means a stopped car reports
        # *which* requirement it is failing.
        Rule(
            "makes_progress",
            # Gated so that queueing behind a stopped vehicle is not reported
            # as a failure to make progress. Without the gate, every correct
            # stop would drive the specification's robustness negative and the
            # reported value would stop being a useful health signal.
            #
            # Progress is monotone, so `Eventually` reduces to its value at the
            # end of the horizon: a linear reward with a clean gradient.
            #
            # The antecedent is wrapped in `Always`, so it reads "if nothing
            # obstructs us at any point in the horizon". The pointwise version
            # asked only about this instant, which is the wrong question for a
            # rule about distance covered *over* the horizon: a road that is
            # clear now and blocked in two seconds is not one to accelerate
            # down, and demanding progress there is demanding a plan the
            # specification elsewhere forbids.
            Implies(
                Always(unobstructed_now),
                Eventually(progress > 0.0, interval=[0, last]),
            ),
            weight=2.0,
            # Finite, and that matters: an unbounded progress reward can
            # outbid a hard safety violation outright. Surplus distance beyond
            # this buys nothing -- `speed_limit` is what caps the top end.
            margin=limits.progress_margin_m,
            description="Cover a reasonable distance over the planning horizon.",
        ),
    )
    # -- a law's cap, kept to whatever else it costs ----------------------
    # Only with one to keep to: the turn speed cap is off by default. Its
    # priority ranks keeping it above everything but satisfying every rule
    # (docs/RULES.md, `speed_zone`); the small margin keeps the objective from
    # paying to stay further under it.
    if config.turning.speed_mps is not None:
        rules += (
            Rule(
                "speed_zone",
                Always(zone_headroom > 0.0),
                weight=1.0,
                margin=0.05,
                priority=1,
                description=(
                    "Keep under a hard speed zone's limit (a turn through a junction under"
                    " turning.speed_mps), or slow towards it at limits.pace_decel_mps2."
                ),
            ),
        )

    # -- a requirement's time headway, kept to whatever else it costs -----
    # Only with one to keep to: none by default. Its own priority level, above
    # `speed_zone`'s: its robustness is in metres, not m/s, and the two only
    # ever ask for less speed. Where the headway is out of reach (a cut-in),
    # the column excuses the shortfall the plan braking as hard as the
    # comfort envelope allows still has, so braking that hard keeps to it
    # (docs/RULES.md, `time_headway`). Weighted as `speed_zone`, the other
    # rule its priority keeps; its margin the stop rules', for their reason: a
    # distance to keep, where a larger margin pays the vehicle to hang back.
    if limits.time_headway_s is not None:
        rules += (
            Rule(
                "time_headway",
                Always(time_headway > 0.0),
                weight=1.0,
                margin=_STOP_MARGIN,
                priority=2,
                description=(
                    f"Keep at least {limits.time_headway_s:g} s of time headway, centre to"
                    " centre, behind the vehicle ahead, or brake towards it as hard as the"
                    " comfort bounds allow."
                ),
            ),
        )

    validate_rules(rules, horizon.n_steps)
    return rules


def build_signalling_rules(config: STLDriverConfig) -> tuple[Rule, ...]:
    """When to show the turn indicators.

    These read a different signal from the driving rules: the route ahead,
    sampled every `Signalling.sample_m` metres from the ego (:class:`SCol`),
    so a window such as ``[0, last]`` counts metres of route, not steps of
    plan. Each is judged at the ego's own point, where the signal also says how
    far ahead a turn starts and whether the ego has to move across to where it
    is asked to drive -- the usual traffic-law timings: the indicator from
    `Signalling.turn_lead_m` (30 m) before a turn, and for
    `Signalling.lane_change_lead_s` (3 s) before a lane change, which the
    policy holds the move back for. The policy evaluates the three things it
    can show -- nothing, left, right -- against them and shows whichever
    satisfies them best.

    Replace it as :func:`build_rules` is replaced::

        EgoPolicy(signalling_rules=RuleSet(my_build_signalling_rules(config)))
    """
    signalling = config.signalling
    ahead = [0, signalling.last]

    sides = {
        "left": (
            SCol.LEFT_SWING,
            SCol.INDICATE_LEFT,
            SCol.LIT_LEFT,
            SCol.LEFT_TURN_LEAD,
            SCol.LEFT_LANE_CHANGE,
            SCol.LEFT_ACROSS,
        ),
        "right": (
            SCol.RIGHT_SWING,
            SCol.INDICATE_RIGHT,
            SCol.LIT_RIGHT,
            SCol.RIGHT_TURN_LEAD,
            SCol.RIGHT_LANE_CHANGE,
            SCol.RIGHT_ACROSS,
        ),
    }
    swing = {side: column(f"{side}_swing", cols[0]) for side, cols in sides.items()}
    indicate = {side: column(f"indicate_{side}", cols[1]) for side, cols in sides.items()}
    lit = {side: column(f"lit_{side}", cols[2]) for side, cols in sides.items()}
    lead = {side: column(f"{side}_turn_lead", cols[3]) for side, cols in sides.items()}
    change = {side: column(f"{side}_lane_change", cols[4]) for side, cols in sides.items()}
    across = {side: column(f"{side}_across", cols[5]) for side, cols in sides.items()}
    other = {"left": "right", "right": "left"}

    def turn(side: str, degrees: float) -> Formula:
        return Eventually(swing[side] > degrees, interval=ahead)

    def still_across(side: str) -> Formula:
        return And(lit[side] > 0.0, across[side] > 0.0)

    def rule(name: str, formula: Formula, description: str) -> Rule:
        return Rule(name, formula, weight=1.0, margin=1.0, description=description)

    rules = (
        # -- signal before turning ----------------------------------------
        # From `turn_lead_m` before the turn starts -- at a junction, about
        # its entry -- and whenever the route swings `on_deg` within
        # `lookahead_m`, which is where a turn whose start was not seen (the
        # ego set down on it) is still caught.
        *(
            rule(
                f"signal_{side}_turn",
                Implies(Or(turn(side, signalling.on_deg), lead[side] > 0.0), indicate[side] > 0.0),
                f"If a {side} turn starts within {signalling.turn_lead_m:g} m, or the route swings"
                f" {signalling.on_deg:g} deg or more to the {side} within"
                f" {signalling.lookahead_m:g} m, show the {side} indicator.",
            )
            for side in sides
        ),
        # -- keep it on round the corner ----------------------------------
        # Without these the indicator would go out as soon as the swing left
        # ahead fell below the threshold that lit it -- about halfway round a
        # right-angle turn -- and flicker wherever the swing hovers there.
        *(
            rule(
                f"keep_{side}_lit",
                Implies(And(lit[side] > 0.0, turn(side, signalling.off_deg)), indicate[side] > 0.0),
                f"Once the {side} indicator is lit, keep it lit while the route still"
                f" swings {signalling.off_deg:g} deg or more to the {side} ahead.",
            )
            for side in sides
        ),
        # -- and not otherwise ---------------------------------------------
        *(
            rule(
                f"no_needless_{side}",
                Implies(
                    indicate[side] > 0.0,
                    Or(
                        turn(side, signalling.off_deg),
                        lead[side] > 0.0,
                        change[side] > 0.0,
                        still_across(side),
                    ),
                ),
                f"Show the {side} indicator only while a {side} turn or lane change is ahead.",
            )
            for side in sides
        ),
        # -- signal a lane change, and keep it on until across -------------
        # The policy holds the move back until the indicator has been lit for
        # `lane_change_lead_s`; these say when it is lit -- unless a turn the
        # other way starts within `turn_lead_m`: that turn's indicator is the
        # one the law asks for then, and the two cannot both be lit.
        *(
            rule(
                f"signal_{side}_lane_change",
                Implies(And(change[side] > 0.0, lead[other[side]] < 0.0), indicate[side] > 0.0),
                f"If the ego has to move {signalling.lane_change_min_m:g} m or more to the {side}"
                f" to where it is asked to drive, and no {other[side]} turn starts within"
                f" {signalling.turn_lead_m:g} m, show the {side} indicator.",
            )
            for side in sides
        ),
        *(
            rule(
                f"keep_{side}_lit_across",
                Implies(And(still_across(side), lead[other[side]] < 0.0), indicate[side] > 0.0),
                f"Once the {side} indicator is lit, keep it lit until the ego is within"
                f" {signalling.lane_change_settled_m:g} m of where it is asked to drive,"
                f" unless a {other[side]} turn starts within {signalling.turn_lead_m:g} m.",
            )
            for side in sides
        ),
    )

    validate_rules(rules, signalling.n_samples)
    return rules


def build_passing_rules(config: STLDriverConfig) -> tuple[Rule, ...]:
    """When to go round a stopped vehicle in our lane.

    These read the ego's recent past, sampled every `Passing.sample_s` from
    now backwards (:mod:`stl_driver.passing`): index 0 is now, so
    ``□[0, last]`` reads "for the whole of the last `Passing.wait_s`". The
    policy evaluates staying and passing against them and does whichever
    satisfies them better; passing shifts the route round the vehicle, and
    the driving rules -- `collision_free` above all -- plan the manoeuvre.

    Replace it as :func:`build_rules` is replaced::

        EgoPolicy(passing_rules=RuleSet(my_build_passing_rules(config)))
    """
    passing = config.passing
    waited = [0, passing.last]

    blocked = column("blocked", PCol.BLOCKED)
    parked = column("parked", PCol.PARKED)
    red = column("red", PCol.RED)
    do_pass = column("pass", PCol.PASS)
    passing_now = column("passing", PCol.PASSING)

    rules = (
        Rule(
            "pass_a_parked_vehicle",
            Implies(
                Always(And(And(blocked > 0.0, parked > 0.0), red < 0.0), interval=waited),
                do_pass > 0.0,
            ),
            weight=1.0,
            margin=1.0,
            description=(
                "If a parked vehicle -- off the lane's centre, along the lane, passable --"
                f" has blocked us for {passing.wait_s:g} s with no red light, go round it."
            ),
        ),
        Rule(
            "finish_the_pass",
            Implies(And(passing_now > 0.0, blocked > 0.0), do_pass > 0.0),
            weight=1.0,
            margin=1.0,
            description="Once going round a vehicle, keep going round it until it is behind us.",
        ),
        Rule(
            "pass_only_what_blocks",
            Implies(do_pass > 0.0, blocked > 0.0),
            weight=1.0,
            margin=1.0,
            description="Leave the lane only while a stopped vehicle blocks it.",
        ),
    )

    validate_rules(rules, passing.n_samples)
    return rules
