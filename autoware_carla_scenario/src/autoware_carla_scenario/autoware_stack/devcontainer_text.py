"""The text a dev container's configuration is written in.

JSONC's comments and trailing commas (:func:`_strip_jsonc`), Compose's
``${VAR}`` interpolation (:func:`_interpolate`), a ``devcontainer.json``
value's, which adds ``${localEnv:VAR}`` (:func:`_interpolate_devcontainer`),
and the ``target`` of a devcontainer ``workspaceMount`` (:func:`_mount_target`).

Split out of ``autoware_stack.devcontainer``, which re-exports every name here
and keeps what needs yaml and the ``Any``-typed documents.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Optional

__all__ = [
    "_DEVCONTAINER_VARIABLE",
    "_VARIABLE",
    "_interpolate",
    "_interpolate_devcontainer",
    "_mount_target",
    "_strip_jsonc",
]


def _strip_jsonc(text: str) -> str:
    """Drop ``//`` and ``/* */`` comments and trailing commas from JSONC."""
    out: list[str] = []
    i, n = 0, len(text)
    in_string = False
    while i < n:
        c = text[i]
        if in_string:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_string = False
            i += 1
        elif c == '"':
            in_string = True
            out.append(c)
            i += 1
        elif text.startswith("//", i):
            end = text.find("\n", i)
            i = n if end == -1 else end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
        else:
            out.append(c)
            i += 1
    return _drop_trailing_commas("".join(out))


def _drop_trailing_commas(text: str) -> str:
    """*text*, JSON with no comments left, without the commas that close an
    object or an array (``[1, 2,]``).  A comma inside a string is kept: a
    regular expression over the whole text would take ``"echo {a,}"`` for
    one (#2217)."""
    out: list[str] = []
    i, n = 0, len(text)
    in_string = False
    while i < n:
        c = text[i]
        if in_string:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_string = False
        elif c == '"':
            in_string = True
            out.append(c)
        elif c == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            # Kept unless an object or an array closes after it.
            if j == n or text[j] not in "}]":
                out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out)


#: A Compose variable -- ``${VAR}``, ``${VAR:-default}``, ``${VAR-default}``,
#: ``${VAR:?error}``, ``${VAR?error}``, ``${VAR:+alternative}``,
#: ``${VAR+alternative}`` -- or ``$$``, Compose's escape for a literal ``$``.
_VARIABLE = re.compile(
    r"\$\$|\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?:(?P<op>:?[-?+])(?P<default>[^}]*))?\}"
)

#: What a dev container's ``devcontainer.json`` may name, in the order tried:
#: ``${localEnv:VAR}`` / ``${localEnv:VAR:default}`` (``env`` is the dev
#: container CLI's other name for ``localEnv``), which resolve against the
#: host -- the CLI splits the variable on ``:``, so *VAR* is any text up to
#: the next ``:`` and the default the text from there up to the one after,
#: the rest ignored --; the variables only a dev container tool resolves, or
#: a ``localEnv`` with no ``:`` at all, which the CLI refuses
#: (``unresolved``); and Compose's ``${VAR}``, ``${VAR:-default}`` and
#: ``${VAR-default}``, as :data:`_VARIABLE` reads them, without its ``$$``
#: escape, which ``devcontainer.json`` does not have.
_DEVCONTAINER_VARIABLE = re.compile(
    r"\$\{(?:localEnv|env):(?P<local>[^}:]*)"
    r"(?P<colon>:(?P<fallback>[^}:]*)[^}]*)?\}"
    r"|\$\{(?P<unresolved>containerEnv(?::[^}]*)?|localEnv|env"
    r"|localWorkspaceFolder|localWorkspaceFolderBasename"
    r"|containerWorkspaceFolder|containerWorkspaceFolderBasename"
    r"|devcontainerId)\}"
    r"|\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:(?P<op>:?-)(?P<default>[^}]*))?\}"
)


def _compose_value(
    whole: str, name: str, op: str, default: str, env: Mapping[str, str]
) -> str:
    """What a :data:`_VARIABLE` match stands for in *env*: *whole* is the
    match, the rest its groups ("" for one that did not take part).

    *default* is the text after the operator: the default of ``-``, the
    error of ``?``, the alternative of ``+``; with ``:`` before the operator,
    an empty variable counts as unset, as in Compose (and the shell).

    Raises:
        ValueError: ``required variable VAR is missing a value: error``, for a
            ``${VAR:?error}`` whose *VAR* is unset or empty, or a
            ``${VAR?error}`` whose *VAR* is unset -- where ``docker compose``
            refuses the file (#2736).
    """
    if whole == "$$":
        return "$"
    if op == ":-":
        return env.get(name) or default
    if op == "-":
        return env[name] if name in env else default
    if op == ":+":
        return default if env.get(name) else ""
    if op == "+":
        return default if name in env else ""
    if op == ":?" or op == "?":
        if name in env and (op == "?" or env[name]):
            return env[name]
        message = f"required variable {name} is missing a value"
        raise ValueError(f"{message}: {default}" if default else message)
    return env.get(name, "")


#: A variable's name, as Compose reads it after ``$`` or ``${``.
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

#: What ``${`` and its matching ``}`` hold: a name, and an operator and the
#: text after it.
_BRACED = re.compile(
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:(?P<op>:?[-?+])(?P<rest>.*))?", re.S
)


def _uses_its_text(name: str, op: str, env: Mapping[str, str]) -> bool:
    """Whether ``${name<op>text}`` stands for its *text* in *env*: the
    default, the alternative, or the error it raises."""
    if op == ":-" or op == ":?":
        return not env.get(name)
    if op == "-" or op == "?":
        return name not in env
    if op == ":+":
        return bool(env.get(name))
    if op == "+":
        return name in env
    return False


def _closing_brace(value: str, start: int) -> int:
    """Where the ``}`` closing the ``${`` before *start* is, or -1: a ``${``
    inside opens another, which a ``}`` closes first."""
    depth = 1
    i = start
    while i < len(value):
        if value.startswith("$$", i):
            i += 2
            continue
        if value.startswith("${", i):
            depth += 1
            i += 2
            continue
        if value[i] == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _interpolate(value: str, env: Mapping[str, str]) -> str:
    """Resolve Compose's ``$VAR`` and ``${VAR}``, ``${VAR:-default}``,
    ``${VAR-default}``, ``${VAR:?error}``, ``${VAR?error}``,
    ``${VAR:+alternative}`` and ``${VAR+alternative}`` (#2736), and its
    ``$$`` escape, which stands for a literal ``$`` (#2664), as
    ``docker compose`` does.  A default, alternative or error holds
    variables of its own, resolved when it is used
    (``${IMAGE:-repo:${TAG:-humble}}``, #3218); a value taken from *env* is
    not resolved again.  Text that is no variable (``${1A}``, ``${A``,
    ``${A:=d}``, a ``$`` before no name) is kept as it is.

    Raises:
        ValueError: For a required variable that is missing
            (:func:`_compose_value`).
    """
    out: list[str] = []
    i = 0
    n = len(value)
    while i < n:
        dollar = value.find("$", i)
        if dollar == -1:
            out.append(value[i:])
            break
        out.append(value[i:dollar])
        if value.startswith("$$", dollar):
            out.append("$")
            i = dollar + 2
            continue
        if value.startswith("${", dollar):
            close = _closing_brace(value, dollar + 2)
            inside = (
                _BRACED.fullmatch(value, dollar + 2, close) if close != -1 else None
            )
            if inside is None:
                out.append("${")
                i = dollar + 2
                continue
            name = inside.group("name") or ""
            op = inside.group("op") or ""
            text = inside.group("rest") or ""
            if _uses_its_text(name, op, env):
                text = _interpolate(text, env)
            out.append(_compose_value(value[dollar : close + 1], name, op, text, env))
            i = close + 1
            continue
        bare = _NAME.match(value, dollar + 1)
        if bare is None:
            out.append("$")
            i = dollar + 1
            continue
        out.append(env.get(bare.group(0), ""))
        i = bare.end()
    return "".join(out)


def _interpolate_devcontainer(value: str, env: Mapping[str, str]) -> Optional[str]:
    """Resolve a ``devcontainer.json`` value; None when it names a variable
    that cannot be resolved here, or a malformed one.

    ``${localEnv:VAR}`` is the host's *VAR*, empty when unset, and
    ``${localEnv:VAR:default}`` *default* when unset, as the dev container
    CLI resolves them (#2664): *VAR* and *default* each end at the next
    ``:``, so ``${localEnv:A:b:c}`` defaults to ``b``, and a name no
    variable can have (``${localEnv:}``, ``${localEnv:A-B}``) is unset.
    Compose's variables resolve as :func:`_interpolate` resolves them, but
    ``$$`` is kept: it is no escape in ``devcontainer.json``.
    ``${containerEnv:VAR}``, ``${localWorkspaceFolder}`` and the like name
    what only exists once a dev container tool runs the container, and a
    ``${localEnv}`` with no name is refused by the CLI, so the value is None
    rather than text holding them.  One pass: a host value holding ``${X}``
    is kept as it is.
    """
    out: list[str] = []
    pos = 0
    for match in _DEVCONTAINER_VARIABLE.finditer(value):
        if match.start("unresolved") != -1:
            return None
        out.append(value[pos : match.start()])
        if match.start("local") != -1:
            name = match.group("local") or ""
            if name in env:
                out.append(env[name])
            elif match.start("colon") != -1:
                out.append(match.group("fallback") or "")
        else:
            out.append(
                _compose_value(
                    match.group(0) or "",
                    match.group("name") or "",
                    match.group("op") or "",
                    match.group("default") or "",
                    env,
                )
            )
        pos = match.end()
    out.append(value[pos:])
    return "".join(out)


def _mount_target(spec: str) -> Optional[str]:
    """``target`` of a devcontainer ``workspaceMount`` (``source=…,target=…``)."""
    if not spec:
        return None
    for part in spec.split(","):
        key, _, value = part.partition("=")
        if key.strip() in ("target", "dst", "destination") and "${" not in value:
            return value.strip()
    return None
