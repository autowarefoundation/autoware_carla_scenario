"""An entity declared but not spawned yet: in the scenario, with no place and
no actor in CARLA until a spawn action brings it in (``spawn.hidden``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = ["Deferrable"]


class Deferrable:
    """What :class:`~.vehicle_entity.VehicleEntity` and
    :class:`~.pedestrian_entity.PedestrianEntity` share to be declared
    without being spawned (:meth:`defer`) and spawned later, after the
    warm-up too (:meth:`spawn_deferred`).  Mixed in last: the entity's own
    ``spawn`` and ``destroy`` come first."""

    #: Declared but not spawned yet: from :meth:`defer` until it spawns.
    _pending: bool = False
    #: Where :meth:`spawn_deferred` is spawning it, while it does: the
    #: entity's ``spawn`` spawns it there, after the warm-up too, unretried.
    _late_at: Optional["carla.Transform"] = None
    #: Its box's ``(length, width)`` (m) while pending, read before the clock
    #: started (:func:`~.fit.blueprint_sizes`); ``None`` unknown.
    deferred_size: Optional[tuple[float, float]] = None
    #: Where its box's centre is off its origin, ``(x, y)`` (m, its own
    #: frame: ``bounding_box.location``), read with :attr:`deferred_size`
    #: (:func:`~.fit.blueprint_centres`); ``None`` unknown.
    deferred_centre: Optional[tuple[float, float]] = None

    @property
    def pending(self) -> bool:
        """Whether it is declared but not spawned yet (:meth:`defer`)."""
        return self._pending

    def spawn(self, world: "carla.World") -> "carla.Actor":
        raise NotImplementedError

    def destroy(self) -> None:
        raise NotImplementedError

    def _choose_blueprint(self, world: "carla.World") -> str:
        """The blueprint it will spawn as on *world*, chosen now and kept."""
        raise NotImplementedError

    def defer(self, world: "carla.World") -> str:
        """Declare it without spawning it: it has no place and no actor until
        :meth:`spawn_deferred` (a spawn action) puts one in the world.  An
        actor it holds is destroyed.

        Returns:
            The blueprint it will spawn as, chosen now, so its box can be
            read before the clock starts (:func:`~.fit.blueprint_sizes`).

        Raises:
            ValueError: If the world has no blueprint of its kind, or not
                the one it names -- what its ``spawn`` would raise, raised
                now so that it is refused at setup, as a visible one is,
                and not when it is brought in mid-run (#4297).
        """
        self.destroy()
        blueprint = self._choose_blueprint(world)
        self._pending = True
        return blueprint

    def spawn_deferred(
        self, world: "carla.World", transform: "carla.Transform"
    ) -> Optional["carla.Actor"]:
        """Spawn it at *transform*, now -- after the warm-up too -- as its
        ``spawn`` spawns it, with no retry; ``None`` when CARLA refuses the
        place (it stays pending)."""
        self._late_at = transform
        try:
            return self.spawn(world)
        except RuntimeError:
            return None
        finally:
            self._late_at = None
