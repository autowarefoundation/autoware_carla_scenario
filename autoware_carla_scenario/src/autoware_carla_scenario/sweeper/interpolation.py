"""A config key the config interpolates, read as a case's run resolves it (#4481).

A sweep reads keys of the scenario's config for its relations, tags,
derived terms and route expressions.  When the config interpolates one from
another (``lead_speed_kmh: ${ego_speed_kmh}``) and a case sets that other
key, the case's run resolves the key from the case's value.  So does
:meth:`Interpolations.resolve`, without copying the config: it follows the
key's interpolations -- through intermediate keys, and into a resolver's
arguments (``${oc.select:a.b,0}`` reads ``a.b``) -- down to the keys they
read (:meth:`Interpolations.reads`), builds a config of those alone, applies
the case's overrides that set one of them, and resolves the key there.  Two
cases that set those keys alike share the result.

The keys an interpolation reads are what :meth:`Interpolations.sources` checks
a key against: whether its value moves with a key the sweep sets only after
it is read (a drawn one, for a relation).

This module reads only the config and the cases' overrides.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf

from .case_choice import override_key

__all__ = [
    "DynamicInterpolation",
    "Interpolations",
    "ParsedOverride",
    "dotted_key",
    "override_parser",
    "parsed_override",
    "reads_interpolation",
]

#: The resolvers whose first argument is a key they read, as
#: ``${oc.select:key,default}`` reads ``key`` (relative with a leading dot).
_KEY_RESOLVERS = frozenset({"oc.select", "oc.dict.keys", "oc.dict.values"})


class DynamicInterpolation(ValueError):
    """An interpolation that names its key by another interpolation
    (``${${which}}``, ``${oc.select:${which}}``): which key it reads is not
    known until it resolves."""


@lru_cache(maxsize=1)
def override_parser() -> Any:
    """Hydra's override parser, created once: it holds no state between
    overrides."""
    from hydra.core.override_parser.overrides_parser import (  # noqa: PLC0415
        OverridesParser,
    )

    return OverridesParser.create()


@dataclass(frozen=True)
class ParsedOverride:
    """A Hydra override as Hydra parses it (:func:`parsed_override`)."""

    key: str
    """The key or config group it names."""
    value: Any
    """Its value; ``None`` for a delete without one."""
    delete: bool
    """``~key``."""
    sweep: bool
    """A sweep of values (``a=1,2``), which no case holds."""
    package: str | None
    """A config group's package (``group@pkg=...``)."""


@lru_cache(maxsize=65536)
def _parsed(override: str) -> ParsedOverride:
    parsed = override_parser().parse_override(override)
    return ParsedOverride(
        key=parsed.key_or_group,
        value=None if parsed.is_sweep_override() else parsed.value(),
        delete=parsed.is_delete(),
        sweep=parsed.is_sweep_override(),
        package=parsed.package,
    )


def parsed_override(override: str) -> ParsedOverride:
    """*override* parsed as Hydra parses it, once per text: a sweep's cases
    share most of their overrides, and Hydra's parser is the slowest step of
    reading one.

    Raises:
        Exception: Hydra's, for an override that does not parse.
    """
    parsed = _parsed(override)
    if isinstance(parsed.value, (list, dict)):
        # The caller's own copy of a container value.
        return replace(parsed, value=copy.deepcopy(parsed.value))
    return parsed


#: An element of a list: ``[i]``, a whole number *i*.
_ELEMENT = re.compile(r"\[(\d+)\]")


def _key_parts(key: str) -> list[tuple[str, bool]]:
    """The parts of the dotted *key*, each with whether it is an element
    index (``a.b[0]`` is ``a``, ``b``, then the element ``0``)."""
    parts: list[tuple[str, bool]] = []
    for part in key.split("."):
        name, bracket, rest = part.partition("[")
        parts.append((name, False))
        if bracket:
            parts.extend((i, True) for i in _ELEMENT.findall(f"[{rest}"))
    return parts


def dotted_key(key: str) -> str:
    """*key* with each element index (``a.b[0]``, how a relation names a
    list element, #4552) spelled as a dotted part (``a.b.0``), as OmegaConf
    and the keys an interpolation reads spell it."""
    return key if "[" not in key else ".".join(p for p, _ in _key_parts(key))


def reads_interpolation(cfg: Any, key: str) -> bool:
    """Whether reading the dotted *key* of *cfg* goes through an
    interpolation: the key's own value, or a node it lies under, is one.
    An element index (``a.b[0]``) reads an element of a list (#4567)."""
    node = cfg
    for part, element in _key_parts(key):
        index: int | str = part
        if isinstance(node, ListConfig):
            if not part.lstrip("-").isdigit():
                return False
            index = int(part)
        elif element or not isinstance(node, DictConfig) or part not in node:
            return False
        try:
            if OmegaConf.is_interpolation(node, index):
                return True
            node = node[index]
        except Exception:  # noqa: BLE001 -- a key it cannot read
            return False
    return False


def _join(base: str, key: str) -> str:
    return f"{base}.{key}" if base else key


def _parent(path: str, levels: int = 1) -> str:
    parts = path.split(".") if path else []
    return ".".join(parts[: max(len(parts) - levels, 0)])


def _absolute(key: str, at: str) -> str:
    """The absolute key a reference *key* in the value at *at* names:
    ``${a.b}`` is absolute, ``${.x}`` the sibling ``x`` and each further dot
    one level up (OmegaConf's relative interpolation)."""
    dots = len(key) - len(key.lstrip("."))
    if not dots:
        return key
    return _join(_parent(at, dots), key[dots:])


def _string_references(text: str, at: str) -> set[str]:
    """The absolute keys the interpolations in *text*, the value at *at*,
    read (nested ones and a key resolver's key too).

    Raises:
        DynamicInterpolation: If one names its key by an interpolation.
    """
    from antlr4.tree.Tree import TerminalNode  # noqa: PLC0415
    from omegaconf import grammar_parser  # noqa: PLC0415
    from omegaconf.grammar.gen.OmegaConfGrammarParser import (  # noqa: PLC0415
        OmegaConfGrammarParser as Grammar,
    )

    if "${" not in text:
        return set()
    try:
        tree = grammar_parser.parse(text)
    except Exception:  # noqa: BLE001 -- not an interpolation OmegaConf reads
        return set()
    found: set[str] = set()

    def dynamic(node: Any) -> bool:
        return any(
            isinstance(child, Grammar.InterpolationContext)
            for child in node.getChildren()
        )

    def walk(node: Any) -> None:
        if isinstance(node, TerminalNode):
            return
        if isinstance(node, Grammar.InterpolationNodeContext):
            keys = node.getTypedRuleContexts(Grammar.ConfigKeyContext)
            if any(dynamic(k) for k in keys):
                raise DynamicInterpolation(node.getText())
            body = node.getText()[2:-1]
            dots = len(body) - len(body.lstrip("."))
            found.add(_absolute("." * dots + ".".join(k.getText() for k in keys), at))
            return
        if isinstance(node, Grammar.InterpolationResolverContext):
            name = node.getTypedRuleContext(Grammar.ResolverNameContext, 0)
            if name is not None and dynamic(name):
                raise DynamicInterpolation(node.getText())
            sequence = node.getTypedRuleContext(Grammar.SequenceContext, 0)
            if name is not None and name.getText() in _KEY_RESOLVERS:
                first = (
                    sequence.getTypedRuleContext(Grammar.ElementContext, 0)
                    if sequence is not None
                    else None
                )
                if first is not None:
                    text_of = first.getText()
                    if "${" in text_of:
                        raise DynamicInterpolation(node.getText())
                    key = text_of.strip("'\"").strip()
                    if key:
                        # A key resolver's key is relative to the node's parent.
                        found.add(_absolute(key, at))
        for child in node.getChildren():
            walk(child)

    walk(tree)
    return found


def _strings(value: Any, at: str) -> Iterator[tuple[str, str]]:
    """Each string in the raw *value* at *at*, with its path."""
    if isinstance(value, str):
        yield value, at
    elif isinstance(value, Mapping):
        for k, v in value.items():
            yield from _strings(v, _join(at, str(k)))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from _strings(v, _join(at, str(i)))


#: A raw value the config does not hold.
_ABSENT = object()


def _raw_at(cfg: Any, path: str) -> tuple[str, Any]:
    """The node that holds *path* in *cfg* and its raw (unresolved) value:
    the path itself, or the first node above it that is an interpolation or
    a list (held whole); :data:`_ABSENT` for a path *cfg* does not hold."""
    node = cfg
    walked = ""
    parts = path.split(".")
    for at, part in enumerate(parts):
        if isinstance(node, ListConfig):
            return walked, OmegaConf.to_container(node, resolve=False)
        if not isinstance(node, DictConfig) or part not in node:
            return path, _ABSENT
        here = _join(walked, part)
        try:
            child: Any = node._get_node(part)  # noqa: SLF001
            if OmegaConf.is_interpolation(node, part):
                return here, child._value()  # noqa: SLF001
        except Exception:  # noqa: BLE001 -- a node it cannot read
            return path, _ABSENT
        if at == len(parts) - 1 or not isinstance(child, (DictConfig, ListConfig)):
            if isinstance(child, (DictConfig, ListConfig)):
                return here, OmegaConf.to_container(child, resolve=False)
            return here, child._value()  # noqa: SLF001
        node, walked = child, here
    return path, _ABSENT


def _covered(path: str, paths: Mapping[str, Any]) -> bool:
    """Whether *path* or a node above it is one of *paths*."""
    parts = path.split(".")
    return any(".".join(parts[: n + 1]) in paths for n in range(len(parts)))


def _related(a: str, b: str) -> bool:
    """Whether one of the dotted keys is the other or lies under it."""
    return a == b or a.startswith(f"{b}.") or b.startswith(f"{a}.")


@dataclass(frozen=True)
class _Reads:
    """What an interpolated key's value is made of (:meth:`Interpolations.reads`)."""

    nodes: dict[str, Any]
    """Each node it is resolved from, by path, with its raw value."""
    prefixes: frozenset[str]
    """Every node path and every key above one: what an override that sets
    one of them names (or lies under)."""


class Interpolations:
    """The interpolations of a config, followed to the keys they read."""

    def __init__(self, cfg: Any) -> None:
        self._cfg = cfg
        self._reads: dict[str, _Reads] = {}
        self._resolved: dict[tuple[str, tuple[str, ...]], Any] = {}
        self._chains: dict[str, tuple[str, ...] | None] = {}

    def _closure(self, keys: Iterable[str], nodes: dict[str, Any]) -> None:
        """Add to *nodes* the nodes *keys* are resolved from, transitively."""
        work = list(keys)
        while work:
            key = work.pop()
            if _covered(key, nodes):
                continue
            path, raw = _raw_at(self._cfg, key)
            nodes[path] = raw
            if raw is _ABSENT:
                continue
            for text, at in _strings(raw, path):
                work.extend(_string_references(text, at))

    def reads(self, key: str) -> _Reads:
        """The nodes *key*'s value is resolved from, through every
        interpolation on the way.

        Raises:
            DynamicInterpolation: If one names its key by an interpolation.
        """
        held = self._reads.get(key)
        if held is None:
            nodes: dict[str, Any] = {}
            self._closure([key], nodes)
            prefixes = {
                ".".join(p.split(".")[: n + 1])
                for p in nodes
                for n in range(len(p.split(".")))
            }
            held = self._reads[key] = _Reads(nodes, frozenset(prefixes))
        return held

    def sources(self, key: str, candidates: Iterable[str]) -> list[str]:
        """The keys of *candidates* *key*'s value is interpolated from,
        directly or through other keys (an empty list when it reads none).

        Raises:
            DynamicInterpolation: If an interpolation on the way names its
                key by another.
        """
        nodes = self.reads(key).nodes
        return sorted(
            c for c in candidates if c != key and any(_related(c, p) for p in nodes)
        )

    def _setting(self, reads: _Reads, overrides: Sequence[str]) -> tuple[str, ...]:
        """The overrides of *overrides* that set a node *reads* holds, one
        above it or one under it."""
        out: list[str] = []
        for override in overrides:
            key = override_key(override)
            if key in reads.prefixes or _covered(key, reads.nodes):
                out.append(override)
        return tuple(out)

    def _chain(self, key: str) -> tuple[str, ...] | None:
        """The keys *key* reads in turn when each interpolation on the way is
        a plain ``${other.key}`` (a node above one too), down to one the
        config holds a plain value at or none; ``None`` when one is not, or
        a node on the way is typed (its value converted), which only
        resolving can tell the value of."""
        held = self._chains.get(key, False)
        if held is not False:
            return held  # type: ignore[return-value]
        chain: list[str] = []
        path: str | None = key
        while path is not None:
            if path in chain or len(chain) > 64:
                path = None
                break
            chain.append(path)
            anchor, raw = _raw_at(self._cfg, path)
            if raw is _ABSENT and anchor == path:
                break
            if not _untyped(self._cfg, anchor):
                path = None
            elif anchor == path and not (isinstance(raw, str) and "${" in raw):
                if isinstance(raw, (dict, list)):
                    path = None
                break
            else:
                match = _PLAIN.fullmatch(raw) if isinstance(raw, str) else None
                if match is None:
                    path = None
                else:
                    path = _absolute(match[1], anchor) + path[len(anchor) :]
        result = tuple(chain) if path is not None else None
        self._chains[key] = result
        return result

    def _plain(self, key: str, setting: Sequence[str]) -> tuple[bool, Any]:
        """``(True, value)`` when *key*'s value under the overrides
        *setting* follows from its plain chain (:meth:`_chain`): the last
        override that sets a key of the chain exactly, the first such key
        on the way; ``(False, None)`` when only resolving can tell."""
        chain = self._chain(key)
        if chain is None:
            return False, None
        by_key: dict[str, ParsedOverride] = {}
        for override in setting:
            try:
                parsed = parsed_override(override)
            except Exception:  # noqa: BLE001 -- resolved, which skips it
                return False, None
            if (
                parsed.key not in chain
                or parsed.delete
                or parsed.sweep
                or parsed.package is not None
                or isinstance(parsed.value, (Mapping, list))
                or (isinstance(parsed.value, str) and "${" in parsed.value)
            ):
                return False, None
            by_key[parsed.key] = parsed
        for path in chain:
            if path in by_key:
                return True, by_key[path].value
        return False, None

    def resolve(self, key: str, overrides: Sequence[str]) -> Any:
        """*key*'s value as a case with *overrides* resolves it: on a config
        of the nodes it is resolved from, the case's overrides that set one
        applied as Hydra applies them (:func:`_apply`).  ``None`` for a
        value that does not resolve or is missing.

        Raises:
            DynamicInterpolation: If an interpolation on the way names its
                key by another.
        """
        reads = self.reads(key)
        setting = self._setting(reads, overrides)
        if not setting:
            # The case sets nothing it reads: the config's own value.
            return _select(self._cfg, key)
        plain, value = self._plain(key, setting)
        if plain:
            return value
        # An override writing an interpolation may read keys of its own:
        # resolved afresh, with every override.
        fresh = any("${" in o for o in setting)
        cached = (key, setting)
        if not fresh and cached in self._resolved:
            return self._resolved[cached]
        nodes = dict(reads.nodes)
        while True:
            small = self._build(nodes, overrides if fresh else setting)
            later: set[str] = set()
            if fresh:
                raw = OmegaConf.to_container(small, resolve=False)
                for text, at in _strings(raw, ""):
                    later.update(
                        r
                        for r in _string_references(text, at)
                        if not _covered(r, nodes)
                    )
            if not later:
                break
            self._closure(later, nodes)
        try:
            value = OmegaConf.select(small, key, default=None, throw_on_missing=False)
        except Exception:  # noqa: BLE001 -- an interpolation that does not resolve
            value = None
        if isinstance(value, (DictConfig, ListConfig)):
            value = OmegaConf.to_container(value, resolve=True)
        if not fresh:
            self._resolved[cached] = value
        return value

    def _build(self, nodes: Mapping[str, Any], overrides: Sequence[str]) -> Any:
        """A config holding *nodes* at their paths, *overrides* applied."""
        tree: dict[str, Any] = {}
        for path in sorted(nodes, key=lambda p: p.count(".")):
            raw = nodes[path]
            # A node above it holds it already (or reads it, interpolated).
            if raw is _ABSENT or not path or _covered(_parent(path), nodes):
                continue
            *parents, leaf = path.split(".")
            place: Any = tree
            for part in parents:
                nxt = place.get(part)
                if not isinstance(nxt, dict):
                    nxt = place[part] = {}
                place = nxt
            place[leaf] = raw
        small = OmegaConf.create(tree)
        _apply(small, self._cfg, overrides)
        return small


#: A plain interpolation of one key, nothing else: ``${a.b}``, ``${..c}``.
_PLAIN = re.compile(r"\$\{(\.*[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)*)\}")


def _select(cfg: Any, key: str) -> Any:
    """*cfg*'s value at the dotted *key*: ``None`` for a key it does not
    have, a missing value or an interpolation that does not resolve."""
    try:
        return OmegaConf.select(cfg, key, default=None, throw_on_missing=False)
    except Exception:  # noqa: BLE001 -- an interpolation that does not resolve
        return None


def _untyped(cfg: Any, path: str) -> bool:
    """Whether the node at *path* of *cfg* takes any value as it is (an
    untyped node, a missing one): a typed one converts what it is set to."""
    from omegaconf.nodes import AnyNode  # noqa: PLC0415

    node = cfg
    for part in path.split(".") if path else []:
        if not isinstance(node, DictConfig) or part not in node:
            return True
        try:
            node = node._get_node(part)  # noqa: SLF001
        except Exception:  # noqa: BLE001 -- a node it cannot read
            return False
    if isinstance(node, (DictConfig, ListConfig)):
        return node._metadata.object_type in (None, dict, list)  # noqa: SLF001
    return isinstance(node, AnyNode)


def _apply(small: Any, cfg: Any, overrides: Sequence[str]) -> None:
    """Apply *overrides* to *small* as Hydra applies a run's (``key=value``,
    ``+``/``++``, ``~key`` and null) -- leniently: one that does not parse or
    apply, a sweep of values, or a config group's selection (a value that is
    no mapping at a key *cfg* holds a mapping at, ``traffic=sumo``, which
    sets none of its keys) is skipped."""
    for override in overrides:
        try:
            parsed = parsed_override(override)
        except Exception:  # noqa: BLE001 -- not applied
            continue
        if parsed.sweep or parsed.package is not None:
            continue
        key = parsed.key
        try:
            if parsed.delete:
                parent, _, leaf = key.rpartition(".")
                node = OmegaConf.select(small, parent) if parent else small
                if isinstance(node, DictConfig) and leaf in node:
                    del node[leaf]
                continue
            value = parsed.value
            if value is not None and not isinstance(value, Mapping):
                path, raw = _raw_at(cfg, key)
                if path == key and isinstance(raw, dict):
                    continue
            OmegaConf.update(small, key, value, merge=True, force_add=True)
        except Exception:  # noqa: BLE001 -- not applied
            continue
