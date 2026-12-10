"""``docker run`` options binding a host path into a container.

The Autoware stack (:mod:`..autoware_stack.docker`) and the backends the
preparer starts (:mod:`..prepare.docker`) both mount host paths, and a host
path may hold a colon, which ``--volume`` splits on (#3255, #3260).
"""

from __future__ import annotations

__all__ = ["MOUNT_OPTIONS", "mount_field", "split_volume", "volume_args"]

#: The options of a ``--volume`` target a bind ``--mount`` can say.
MOUNT_OPTIONS = {"ro": "readonly", "readonly": "readonly", "rw": None}


def mount_field(text: str) -> str:
    """*text* as one field of ``--mount``'s comma-separated value, quoted as
    CSV (which Docker reads it as) when it holds a comma or a quote."""
    if any(c in text for c in ',"\n\r'):
        return '"' + text.replace('"', '""') + '"'
    return text


def volume_args(host: str, target: str) -> list[str]:
    """``docker run`` options binding *host* at *target* (``container[:options]``).

    ``--volume host:container``, unless *host* holds a colon: ``--volume``
    splits on each one, so Docker took ``/run 12:30/ws:/ws`` for an invalid
    mode and refused the container (#3255).  That one is ``--mount``, which
    names its fields, so a colon in a path is the path's.

    Raises:
        ValueError: naming *host*, for an option ``--mount`` cannot say.
    """
    if ":" not in host:
        return ["--volume", f"{host}:{target}"]
    container, sep, options = target.partition(":")
    fields = ["type=bind", f"source={host}", f"target={container}"]
    for option in options.split(",") if sep else []:
        if option not in MOUNT_OPTIONS:
            raise ValueError(
                f"cannot mount {host}: its path holds a ':', which --volume "
                f"splits on, and --mount has no {option!r} option"
            )
        if MOUNT_OPTIONS[option] is not None and "readonly" not in fields:
            fields.append("readonly")
    return ["--mount", ",".join(mount_field(f) for f in fields)]


def split_volume(volume: str) -> tuple[str, str]:
    """A ``host:container[:options]`` volume as its host path and its target
    (``container[:options]``), read from the right: a container path is
    absolute and holds no colon, so every colon before it is the host
    path's (#3260)."""
    head, _, last = volume.rpartition(":")
    if last.startswith("/") or ":" not in head:
        return head, last
    host, _, container = head.rpartition(":")
    return host, f"{container}:{last}"
