"""Why the run's arguments that set what a case drawn from the ODD sets are refused.

The pure half of :mod:`.expand`'s refusal of such arguments (#1995): given
each argument's key with the drawn keys it sets, and what draws each key
(``(kind, name)``, as :func:`~autoware_carla_scenario.odd.sampler.case_settings`
gives it), the error's text -- for each argument, what draws the keys it sets
and how to hold them instead of overriding them.  Nothing here reads the
sampler, the ODD or a config, so the library check compiles it
(docs/typecheck.md); :mod:`.expand` finds the clashes and raises the error.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

__all__ = [
    "OVERRIDDEN_KINDS",
    "overridden_message",
    "overridden_reason",
]


#: What draws a key of each kind of :func:`~.sampler.case_settings`, and how
#: to hold it instead of overriding it: :func:`overridden_message`'s words
#: for an argument that sets more than the key it names.  ``{name}`` in the
#: first stands for what draws the key.
OVERRIDDEN_KINDS: Dict[str, Tuple[str, str]] = {
    "attribute": (
        "drawn by the ODD's {name}",
        "pin an attribute with a knob for it in sweep.odd_sample.knobs, or "
        "narrow the ODD",
    ),
    "control": (
        "drawn by the scenario's control {name}",
        "change the control's node (scenario_rules)",
    ),
    "weather": (
        "following the weather rules' {name}",
        "change the rules (environment.rules) or the conditions drawn",
    ),
}


def overridden_reason(key: str, settings: Dict[str, Tuple[str, str]]) -> str:
    """Why an argument of the drawn *key* itself is refused, and how to hold
    it instead (:func:`overridden_message`)."""
    kind, name = settings.get(key, ("", ""))
    if kind == "attribute":
        return (
            f"{key} is drawn by the ODD's {name}; pin it in the sweep "
            "instead of overriding it, with a knob for that attribute "
            f"in sweep.odd_sample.knobs ({{key: {key}, values: "
            "{<label>: <value>}} to draw one label, a narrower range for "
            "a number), or narrow the ODD, so that the case records, its "
            "weather follows and coverage counts what runs"
        )
    if kind == "control":
        return (
            f"{key} is drawn with each case by the scenario's control "
            f"{name}, from its node of the rules; change that node "
            "(scenario_rules) instead of overriding it"
        )
    if kind == "weather":
        return (
            f"{key} follows from the conditions each case draws, by the "
            f"weather rules' {name}; change the rules (environment.rules) "
            "or the conditions drawn instead of overriding it"
        )
    return f"{key} is set by each case drawn from the ODD"


def overridden_message(
    clashes: Dict[str, List[str]], settings: Dict[str, Tuple[str, str]]
) -> str:
    """The error refusing the run's arguments that set drawn keys: *clashes*
    maps each argument's key, in order, to the drawn keys it sets (sorted),
    and *settings* each drawn key to what draws it, ``(kind, name)``.

    An argument of one drawn key, that key itself, is refused with
    :func:`overridden_reason`; one that sets more, with the keys it sets,
    what draws each and how to hold each kind of them
    (:data:`OVERRIDDEN_KINDS`)."""
    reasons: List[str] = []
    for set_key, keys in clashes.items():
        if keys == [set_key]:
            reasons.append(overridden_reason(set_key, settings))
            continue
        # One line for the argument: the keys drawn it sets, then how to
        # hold each kind of them.
        drawn_by: List[str] = []
        advice: List[str] = []
        for key in keys:
            kind, name = settings.get(key, ("", ""))
            what, how = OVERRIDDEN_KINDS.get(
                kind, ("set by each case drawn from the ODD", "")
            )
            # str.replace(), not str.format(name=...): each template holds
            # no brace but ``{name}``, so the two agree.
            drawer = what.replace("{name}", name)
            drawn_by.append(f"{key} ({drawer})")
            if how and how not in advice:
                advice.append(how)
        reasons.append(
            f"{set_key} sets {', '.join(drawn_by)}, which each case draws"
            + (f": {', or '.join(advice)} instead of overriding it" if advice else "")
        )
    return (
        "sweep.odd_sample: the run's overrides set what a drawn case sets, "
        "and the run would follow them while the case records the value "
        "drawn: " + "; ".join(reasons)
    )
