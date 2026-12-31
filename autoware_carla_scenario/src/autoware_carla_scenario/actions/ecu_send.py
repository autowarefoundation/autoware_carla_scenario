"""ECU send action: send an ECU a message, or set a virtual ECU's inputs."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Mapping, Optional, Union

from ..conditions.base import BaseCondition
from ..constants import EGO_ROLE_NAME
from ..entity.hils_entity import find_hils_entity
from ..entity_role import EntityRole
from ..hils.values import EcuValue, ecu_fields
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["EcuSendAction"]


class EcuSendAction(BaseAction):
    """Send an ECU of the HILS ego (``ego.entity=hils``, docs/hils.md) a message.

    For a **virtual ECU** the message is the ECU and its fields are inputs and
    parameters of its model, which it keeps until they are set again: press the
    ignition, switch the cruise control on, inject a fault.  For a real one it
    is a message of the device's codec (a DBC's), sent once.

    A message, field or device there is none of ends the run with the bridge's
    error.  On any other ego the action only logs a warning, so one scenario
    serves HILS and simulation runs alike.

    Args:
        message: The virtual ECU, or the message, by name.
        fields: Its fields: a mapping, or one string of comma-separated
            ``name=value`` (an editor's text field), whose ``true``, ``false``
            and numbers are read as such and anything else as text.
        device: The bridge configuration's device; ``None`` for the one whose
            virtual ECU *message* is.
        entity_name: ``role_name`` of the HILS ego.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (``PRE_TICK`` or ``POST_TICK``).
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.

    Raises:
        ValueError: *message* names nothing, or *fields* is empty or holds
            what is no field.
    """

    # Declared for the static check (docs/typecheck.md).
    _message: str
    _fields: dict[str, EcuValue]
    _device: Optional[str]
    _entity_name: str

    def __init__(
        self,
        message: str,
        fields: Union[Mapping[str, EcuValue], str],
        device: Optional[str] = None,
        entity_name: Union[EntityRole, str] = EGO_ROLE_NAME,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "ecu_send",
        once: bool = True,
    ) -> None:
        super().__init__(label=label, condition=condition, timing=timing, once=once)
        if not str(message).strip():
            raise ValueError("EcuSendAction: message names no ECU or message")
        self._message = str(message).strip()
        self._fields = ecu_fields(fields, "EcuSendAction: fields")
        # An editor's empty field means the virtual ECU's own.
        self._device = device if device else None
        self._entity_name = str(entity_name)

    @property
    def message(self) -> str:
        """The virtual ECU, or the message, sent to."""
        return self._message

    @property
    def fields(self) -> dict[str, EcuValue]:
        """The fields sent."""
        return dict(self._fields)

    @property
    def device(self) -> Optional[str]:
        """The device, or ``None`` for the virtual ECU's own."""
        return self._device

    @property
    def needs_tick_loop(self) -> bool:
        """Always: the bridge is reached only once the ego has started, after
        the initialization phase."""
        return True

    def execute(self, world: "carla.World") -> None:
        """Have the HILS bridge send the message."""
        entity = find_hils_entity(self._entity_name)
        if entity is None:
            if self._report_unfit():
                logger.warning(
                    "EcuSendAction: '%s' is not driven through the HILS bridge "
                    "(ego.entity=hils); there is no ECU to send to",
                    self._entity_name,
                )
            return
        entity.send_message(self._message, self._fields, self._device)
