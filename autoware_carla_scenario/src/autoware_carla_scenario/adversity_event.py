"""What an action reports for the run's log, beside its lifecycle (#397).

A module of its own at the package's top, importing nothing, so the
trajectory recorder, the runner and every action read it without pulling
in the actions or the adversity package.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["AdversityEvent"]


@dataclass(frozen=True)
class AdversityEvent:
    """An adversity NADE sampled, as the trajectory log records it.

    Attributes:
        agent: Who carries it out.
        kind: Its kind (an ``AdversityKind`` value).
        location: Where it may fire (an ``AdversityLocation`` value).
        probability: Its naturalistic probability ``p``, as sampled (cut for
            an unavoidable one).
        is_probability: The importance-sampling probability ``q``.
        weight: The importance-sampling weight of the action that sampled
            it (``AdversarialTrafficAction.weight``) once it was sampled: a
            factor of the run's (``BaseScenario.importance_sampling_weight``,
            the product over its actions), the whole of it only when no
            other action samples importance-sampled.  The trajectory log
            writes the run's weight so far beside it, as ``run_weight``
            (every action's sampling up to and including that tick); the
            run's final weight, to reweight a run with, is the
            ``importance_sampling_weight`` metric (or the coverage file's
            ``outcome.weight``) (#2815).
        avoidable: Whether its victims could brake out of it.
        victims: The NPCs that respond to it.
        response: Theirs: ``"avoid"``, ``"accept"``, or ``""`` (none).
    """

    agent: str
    kind: str
    location: str
    probability: float
    is_probability: float
    weight: float
    avoidable: bool
    victims: list[str]
    response: str
