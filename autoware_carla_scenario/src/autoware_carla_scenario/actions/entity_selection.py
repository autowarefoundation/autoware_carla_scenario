"""Entity selectors, picked each tick: a document's ``selectors``.

A field of an action or a condition that names an entity may name a selector
(:class:`~autoware_carla_scenario.authoring.models.EntitySelector`) instead;
the compiler gives it the selector's role name (``selector:<id>``), and the
entity lookups read that as whichever entity the selector picked this tick
(:func:`~autoware_carla_scenario.entity_role.resolve_selected`).  So every
action and condition reads a selector as it reads an entity, through the
lookups it already uses: an entity it picked is found, and none picked is an
entity not in the scene.

:class:`EntitySelectionAction` does the picking.  The document's scenario
registers it first among the pre-tick actions, so it runs at the start of
every tick, before any action reads a pick, and the post-tick conditions read
the picks of the tick they observe.  Nothing is picked before the first tick:
the initialization phase cannot read a selector (the validator refuses one
there).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from ..conditions.always_true import NeverCondition
from ..conditions.base import BaseCondition
from ..conditions.entity_existence import find_present_actor_by_role_name
from ..control_domain import ControlDomain
from ..entity_role import clear_selected, selected, set_selected
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SelectorCandidate:
    """An entity a selector may pick (its role name), and the condition it
    has to meet (``None``: none)."""

    role: str
    where: Optional[BaseCondition] = None


@dataclass(frozen=True)
class Selector:
    """One selector, built: its role name, its candidates in the document's
    order, and its pick (:class:`~autoware_carla_scenario.authoring.models.SelectorPick`):
    ``nearest_ahead`` / ``nearest`` measured from *of* (a role name),
    ``first``.  *within_m* leaves out a candidate farther than that from
    *of* (``first`` measures nothing; the validator refuses it there)."""

    role: str
    candidates: "tuple[SelectorCandidate, ...]"
    pick: str = "nearest_ahead"
    of: Optional[str] = None
    within_m: Optional[float] = None
    same_lane: bool = True


class EntitySelectionAction(BaseAction):
    """Pick each selector's entity, every tick, from the first.

    For each selector: every candidate's condition is checked -- whether or
    not the candidate is in the scene, so one that counts time counts every
    tick --, and of the candidates in the scene that meet theirs the pick's
    measure chooses: the smallest gap ahead of *of*
    (:func:`~autoware_carla_scenario.measures.gap_ahead_m`), the smallest
    centre distance to *of*, or the first.  A tie goes to the earlier
    candidate.  With *of* not in the scene, or no candidate left, the
    selector picks none.  A change of pick is logged.

    It runs until the scenario ends and takes no control of any entity.
    """

    _selectors: "tuple[Selector, ...]"
    _elapsed: float
    _picked: dict[str, Optional[str]]
    _picks: dict[str, dict[Optional[str], int]]

    def __init__(
        self, selectors: "tuple[Selector, ...]", *, label: str = "entity selectors"
    ) -> None:
        super().__init__(
            label=label,
            timing=TickTiming.PRE_TICK,
            until=NeverCondition(label=f"{label}_runs"),
            reissue=True,
        )
        self._selectors = selectors
        self._elapsed = 0.0
        self._picked = {}
        self._picks = {}

    @property
    def selectors(self) -> "tuple[Selector, ...]":
        """The selectors it picks for."""
        return self._selectors

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """None: it only reads the world."""
        return []

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """:meth:`BaseAction.tick`, keeping *elapsed* for the conditions."""
        self._elapsed = elapsed
        super().tick(world, elapsed)

    def execute(self, world: "carla.World") -> None:
        """Pick every selector's entity for this tick."""
        for selector in self._selectors:
            picked = self._pick(world, selector)
            set_selected(selector.role, picked)
            ticks = self._picks.setdefault(selector.role, {})
            ticks[picked] = ticks.get(picked, 0) + 1
            if (
                selector.role not in self._picked
                or self._picked[selector.role] != picked
            ):
                # A pick at the edge of a where flips from tick to tick:
                # each change is the debug log's, the run's summary the
                # info log's (close).
                self._picked[selector.role] = picked
                logger.debug(
                    "Selector '%s' picks %s at %.2f s",
                    selector.role,
                    f"'{picked}'" if picked is not None else "nothing",
                    self._elapsed,
                )

    def _pick(self, world: "carla.World", selector: Selector) -> Optional[str]:
        kept = [
            c
            for c in selector.candidates
            if c.where is None or c.where.check(world, self._elapsed) is not None
        ]
        of: Optional["carla.Actor"] = None
        if selector.pick != "first":
            if selector.of is None:
                return None
            of = find_present_actor_by_role_name(world, selector.of)
            if of is None:
                return None
        best: Optional[str] = None
        best_key = math.inf
        for candidate in kept:
            actor = find_present_actor_by_role_name(world, candidate.role)
            if actor is None:
                continue
            if of is None:
                return candidate.role
            key = _measure(selector, of, actor)
            if key is None:
                continue
            if selector.within_m is not None and key > selector.within_m:
                continue
            if key < best_key:
                best, best_key = candidate.role, key
        return best

    def picks(self) -> dict[str, dict[Optional[str], int]]:
        """Selector role name -> how many ticks of the run it picked each
        role name (``None``: nothing)."""
        return {role: dict(ticks) for role, ticks in self._picks.items()}

    def close(self) -> None:
        """Log what each selector picked over the run, close the candidates'
        conditions too, and forget the picks."""
        for role, ticks in self._picks.items():
            logger.info(
                "Selector '%s' picked %s",
                role,
                ", ".join(
                    f"{'nothing' if name is None else repr(name)} for {count} tick(s)"
                    for name, count in sorted(
                        ticks.items(), key=lambda item: (-item[1], str(item[0]))
                    )
                ),
            )
        super().close()
        for selector in self._selectors:
            for candidate in selector.candidates:
                if candidate.where is not None:
                    candidate.where.close()
        clear_selected()

    def reset(self) -> None:
        """Reset the candidates' conditions too, and forget the picks."""
        super().reset()
        for selector in self._selectors:
            for candidate in selector.candidates:
                if candidate.where is not None:
                    candidate.where.reset()
        self._picked = {}
        self._picks = {}
        self._elapsed = 0.0
        clear_selected()


def _measure(
    selector: Selector, of: "carla.Actor", actor: "carla.Actor"
) -> Optional[float]:
    """The pick's measure of *actor* from *of*; ``None``: not a candidate."""
    if selector.pick == "nearest_ahead":
        from ..measures import gap_ahead_m  # noqa: PLC0415 -- heavy, and cyclic

        return gap_ahead_m(of, actor, same_lane=selector.same_lane)
    here, there = of.get_location(), actor.get_location()
    return math.dist(
        (float(here.x), float(here.y), float(here.z)),
        (float(there.x), float(there.y), float(there.z)),
    )


def selected_role(selector_role: str) -> Optional[str]:
    """The role name *selector_role* picked this tick (``None``: none)."""
    return selected(selector_role)
