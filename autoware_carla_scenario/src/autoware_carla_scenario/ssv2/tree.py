"""Read a scenario_simulator_v2 scenario into one tree, whatever it was written in.

scenario_simulator_v2's ``scenario_test_runner`` runs two syntaxes:

* **TIER IV scenario format 2.0**: OpenSCENARIO 1.x written as YAML, with a
  ``ScenarioModifiers`` block beside the ``OpenSCENARIO`` one.  Its own
  converter (``openscenario_utility.conversion``) turns it into XML by one
  rule: a key starting with a lower-case letter is an attribute (its value
  written with ``str()``, a bool as ``true`` / ``false``), any other key an
  element, and an empty list nothing at all.  The modifiers are then
  substituted into the XML's text, the longest name first.
* **OpenSCENARIO XML** (``.xosc``), a ``ParameterValueDistribution`` file
  among them, which names the scenario it varies.

Both are read into the same tree here: an element is a ``dict`` whose
attribute keys map to text (as XML would have it) and whose element keys map
to a child element, or to a list of them where it repeats.  :func:`children`,
:func:`child` and :func:`choice` read it without caring which.

Variations -- the modifiers and a distribution's parameter sets -- are read
as :class:`Axis` lists: the product of the axes, the first slowest, is every
case, as both of ssv2's expanders enumerate them.
"""

from __future__ import annotations

import itertools
import math
import os
import re
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence, Union

import yaml

#: An element of the tree: attributes to text, elements to an element or a list.
Node = dict[str, Any]


class Ssv2Error(ValueError):
    """The file is not a scenario this reader can read; the message says why."""


# ---------------------------------------------------------------- the tree


def is_element_key(key: str) -> bool:
    """Whether *key* names an element (``Storyboard``) rather than an
    attribute (``name``): the YAML syntax's rule, which XML's names keep."""
    return bool(key) and not key[0].islower()


def children(node: Optional[Node], name: str) -> list[Node]:
    """Every child element *name* of *node*, in order (none: ``[]``)."""
    if not node:
        return []
    value = node.get(name)
    if value is None:
        return []
    if isinstance(value, list):
        return [v if isinstance(v, dict) else {} for v in value]
    return [value if isinstance(value, dict) else {}]


def child(node: Optional[Node], name: str) -> Optional[Node]:
    """The first child element *name* of *node*, or ``None``."""
    found = children(node, name)
    return found[0] if found else None


def choice(node: Optional[Node]) -> tuple[str, Node]:
    """The one child element of a choice element (a ``Position``'s
    ``LanePosition``); ``("", {})`` when it has none."""
    if node:
        for key, value in node.items():
            if is_element_key(key):
                if isinstance(value, list):
                    value = value[0] if value else {}
                return key, value if isinstance(value, dict) else {}
    return "", {}


def attr(
    node: Optional[Node], name: str, default: Optional[str] = None
) -> Optional[str]:
    """The text of attribute *name* of *node*, or *default*."""
    if not node:
        return default
    value = node.get(name)
    if value is None or isinstance(value, (dict, list)):
        return default
    return str(value)


def _yaml_text(value: Any) -> Optional[str]:
    """A YAML scalar as ``openscenario_utility`` writes it into the XML."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return None
    return str(value)


def _from_yaml(node: Any) -> Any:
    """The YAML document as the tree: attributes stringified, empty lists
    dropped (``openscenario_utility.conversion.from_yaml``)."""
    if isinstance(node, dict):
        out: Node = {}
        for key, value in node.items():
            key = str(key)
            if isinstance(value, list) and not value:
                continue
            if is_element_key(key):
                out[key] = _from_yaml(value) if value is not None else {}
            else:
                text = _yaml_text(value)
                if text is not None:
                    out[key] = text
        return out
    if isinstance(node, list):
        return [_from_yaml(item) for item in node]
    return {} if node is None else node


def _from_xml(element: ElementTree.Element) -> Node:
    out: Node = dict(element.attrib)
    for sub in element:
        if not isinstance(sub.tag, str):
            continue  # a comment or a processing instruction
        tag = sub.tag.rsplit("}", 1)[-1]
        value = _from_xml(sub)
        if tag in out:
            existing = out[tag]
            if isinstance(existing, list):
                existing.append(value)
            else:
                out[tag] = [existing, value]
        else:
            out[tag] = value
    return out


# ---------------------------------------------------------------- variations


@dataclass(frozen=True)
class Axis:
    """One axis of a scenario's variations: *names* vary together, one row
    of *rows* (a value for each name) per step."""

    names: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    #: ``modifier`` (text substituted wherever it appears, TIER IV
    #: ``ScenarioModifiers``) or ``parameter`` (a declaration's value).
    binding: str = "modifier"


def _iota(start: float, step: float, stop: float) -> Iterator[float]:
    """``openscenario_utility.conversion.iota``: *start* to *stop*
    inclusive, by *step*."""
    tolerance = 1e-10
    if math.isclose(step, 0.0, abs_tol=tolerance):
        yield start
        return
    while (start < stop if step > 0 else start > stop) or math.isclose(
        start, stop, abs_tol=tolerance
    ):
        yield start
        start = start + step


def _modifier_axes(block: Any) -> list[Axis]:
    if not isinstance(block, dict):
        return []
    rules = block.get("ScenarioModifier") or []
    if isinstance(rules, dict):
        rules = [rules]
    axes = []
    for rule in rules:
        name = str(rule["name"])
        if "list" in rule:
            values = [_yaml_text(v) or "" for v in rule["list"]]
        else:
            values = [
                str(v)
                for v in _iota(
                    float(rule["start"]), float(rule["step"]), float(rule["stop"])
                )
            ]
        axes.append(Axis((name,), tuple((v,) for v in values)))
    return axes


def substitute_modifiers(node: Any, binding: Mapping[str, str]) -> Any:
    """*node* with every modifier name replaced by its value, in every
    attribute's text, the longest name first ("maximal munch", as
    ``MacroExpander`` does it)."""
    if not binding:
        return node
    order = sorted(binding, key=len, reverse=True)

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, str):
            for name in order:
                value = re.sub(name, binding[name], value)
            return value
        return value

    return walk(node)


def _distribution_axes(distribution: Node) -> list[Axis]:
    """A ``ParameterValueDistribution``'s deterministic part as axes."""
    deterministic = child(distribution, "Deterministic")
    if deterministic is None:
        raise Ssv2Error(
            "a stochastic parameter distribution is drawn by its simulator: "
            "only a deterministic one is read"
        )
    axes: list[Axis] = []
    for single in children(deterministic, "DeterministicSingleParameterDistribution"):
        name = attr(single, "parameterName") or ""
        kind, body = choice(single)
        if kind == "DistributionSet":
            values = tuple((attr(e, "value") or "",) for e in children(body, "Element"))
        elif kind == "DistributionRange":
            limits = child(body, "Range") or {}
            low = float(attr(limits, "lowerLimit") or 0.0)
            high = float(attr(limits, "upperLimit") or 0.0)
            step = float(attr(body, "stepWidth") or 0.0)
            values = tuple((repr(v),) for v in _iota(low, step, high))
        else:
            raise Ssv2Error(f"a {kind or 'missing'} distribution of {name}")
        axes.append(Axis((name,), values, binding="parameter"))
    for multi in children(deterministic, "DeterministicMultiParameterDistribution"):
        sets = children(child(multi, "ValueSetDistribution"), "ParameterValueSet")
        names: list[str] = []
        for each in sets:
            for a in children(each, "ParameterAssignment"):
                ref = attr(a, "parameterRef") or ""
                if ref not in names:
                    names.append(ref)
        rows = []
        for each in sets:
            given = {
                attr(a, "parameterRef") or "": attr(a, "value") or ""
                for a in children(each, "ParameterAssignment")
            }
            missing = [n for n in names if n not in given]
            if missing:
                raise Ssv2Error(
                    f"a parameter value set that leaves {', '.join(missing)} unset"
                )
            rows.append(tuple(given[n] for n in names))
        axes.append(Axis(tuple(names), tuple(rows), binding="parameter"))
    return axes


def cases(axes: Sequence[Axis]) -> list[tuple[dict[str, str], dict[str, str]]]:
    """Every case of *axes*: (modifier values, parameter values) by name."""
    out = []
    for steps in itertools.product(*(range(len(a.rows)) for a in axes)):
        modifiers: dict[str, str] = {}
        parameters: dict[str, str] = {}
        for axis, step in zip(axes, steps):
            target = modifiers if axis.binding == "modifier" else parameters
            target.update(zip(axis.names, axis.rows[step]))
        out.append((modifiers, parameters))
    return out or [({}, {})]


# ---------------------------------------------------------------- packages


#: ``$(ros2 pkg prefix --share NAME)`` and ``$(find-pkg-share NAME)``: where a
#: ROS package's share directory is, which ssv2 finds with ament.
_PACKAGE_PATTERN = re.compile(
    r"\$\(\s*(?:ros2\s+pkg\s+prefix\s+--share|find-pkg-share)\s+([A-Za-z0-9_]+)\s*\)"
)


@dataclass
class Packages:
    """Where the ROS packages a scenario names are on this machine.

    *explicit* maps a package name to its share directory; any other is
    looked up under ``share/<name>`` of each prefix of ``AMENT_PREFIX_PATH``,
    as ssv2's own lookup would."""

    explicit: dict[str, Path] = field(default_factory=dict)
    search_ament: bool = True

    def share(self, name: str) -> Optional[Path]:
        if name in self.explicit:
            return self.explicit[name]
        if self.search_ament:
            for prefix in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
                if prefix and (Path(prefix) / "share" / name).is_dir():
                    return Path(prefix) / "share" / name
        return None

    def resolve(
        self, text: str, relative_to: Optional[Path]
    ) -> tuple[Optional[Path], list[str]]:
        """*text* as a path on this machine, and the packages it named that
        could not be found (then the path is ``None``)."""
        missing: list[str] = []

        def replace(match: re.Match[str]) -> str:
            found = self.share(match.group(1))
            if found is None:
                missing.append(match.group(1))
                return match.group(0)
            return str(found)

        resolved = _PACKAGE_PATTERN.sub(replace, text)
        if missing:
            return None, missing
        path = Path(os.path.expanduser(resolved))
        named_a_package = resolved != text
        if not path.is_absolute() and relative_to is not None and not named_a_package:
            path = relative_to / path
        return path, []


def package_names(text: str) -> list[str]:
    """The ROS packages *text* names with ``$(find-pkg-share ...)``."""
    return _PACKAGE_PATTERN.findall(text)


# ---------------------------------------------------------------- catalogs


@dataclass
class CatalogEntry:
    """An entry of a catalog: its element name (``Vehicle``) and element."""

    kind: str
    node: Node
    source: str


@dataclass
class Catalogs:
    """The catalog entries a scenario may reference, by catalog and entry name."""

    entries: dict[tuple[str, str], CatalogEntry] = field(default_factory=dict)
    read: list[str] = field(default_factory=list)

    def add_tree(self, root: Node, source: str) -> int:
        """Add the entries of a catalog file's tree; how many it had."""
        catalog = child(child(root, "OpenSCENARIO") or root, "Catalog")
        if catalog is None:
            return 0
        name = attr(catalog, "name") or ""
        added = 0
        for key, value in catalog.items():
            if not is_element_key(key):
                continue
            for entry in value if isinstance(value, list) else [value]:
                if isinstance(entry, dict):
                    entry_name = attr(entry, "name") or ""
                    self.entries.setdefault(
                        (name, entry_name), CatalogEntry(key, entry, source)
                    )
                    added += 1
        if added:
            self.read.append(source)
        return added

    def add_file(self, path: Path) -> int:
        try:
            root = parse_text(path.read_text(encoding="utf-8"), path.name)
        except (OSError, Ssv2Error, yaml.YAMLError, ElementTree.ParseError):
            return 0
        return self.add_tree(root, str(path))

    def add_directory(self, directory: Path) -> int:
        added = 0
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if path.suffix.lower() in (".yaml", ".yml", ".xosc"):
                    added += self.add_file(path)
        return added

    def find(self, catalog: str, entry: str) -> Optional[CatalogEntry]:
        found = self.entries.get((catalog, entry))
        if found is None:
            # ssv2 finds an entry by its name in a catalog of that name; a
            # catalog read from a file whose Catalog has another name is still
            # the scenario's, so fall back to the entry name alone.
            matches = [e for (c, n), e in self.entries.items() if n == entry]
            if len(matches) == 1:
                return matches[0]
        return found

    def kinds(self, catalog: str) -> set[str]:
        """The kinds of entry (``Vehicle``, ``Pedestrian``, ...) that the
        catalog named *catalog* holds, from whichever file or directory it
        was read; empty when no catalog of that name was read."""
        return {e.kind for (c, _), e in self.entries.items() if c == catalog}


# ---------------------------------------------------------------- files


def parse_text(text: str, name: str = "") -> Node:
    """The tree of a scenario or catalog file's text (YAML or XML by its
    name, or by its first character); its root holds ``OpenSCENARIO`` and,
    for the YAML syntax, ``ScenarioModifiers``."""
    stripped = text.lstrip()
    xml = (
        name.lower().endswith(".xosc")
        or name.lower().endswith(".xml")
        or (not name and stripped.startswith("<"))
    )
    if xml:
        try:
            root = ElementTree.fromstring(text)
        except ElementTree.ParseError as error:
            raise Ssv2Error(f"not XML: {error}") from None
        return {root.tag.rsplit("}", 1)[-1]: _from_xml(root)}
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise Ssv2Error(f"not YAML: {error}") from None
    if not isinstance(data, dict):
        raise Ssv2Error("not a scenario: the file is not a mapping")
    out: Node = {}
    for key, value in data.items():
        if key == "ScenarioModifiers":
            out[key] = value  # read raw: its values keep their YAML types
        else:
            out[str(key)] = _from_yaml(value) if value is not None else {}
    return out


@dataclass
class SourceScenario:
    """A scenario as read, before its variations are applied.

    *root* is the ``OpenSCENARIO`` element; *axes* its variations (the
    modifiers of the YAML syntax, or the distribution that named it)."""

    root: Node
    axes: list[Axis]
    path: Optional[Path]
    #: The text the scenario was read from, for a ``ParameterValueDistribution``
    #: the scenario it names.
    name: str = ""

    def case(self, modifiers: Mapping[str, str], parameters: Mapping[str, str]) -> Node:
        """The ``OpenSCENARIO`` element of one case: the modifiers
        substituted and the parameter declarations given their values."""
        root = substitute_modifiers(self.root, dict(modifiers))
        if parameters:
            root = _override_declarations(root, parameters)
        return root


def _override_declarations(root: Node, values: Mapping[str, str]) -> Node:
    import copy  # noqa: PLC0415

    out = copy.deepcopy(root)
    declarations = children(child(out, "ParameterDeclarations"), "ParameterDeclaration")
    for d in declarations:
        if attr(d, "name") in values:
            d["value"] = values[attr(d, "name") or ""]
    return out


def read_text(
    text: str,
    name: str = "",
    *,
    path: Optional[Path] = None,
    referenced: Optional[Mapping[str, str]] = None,
) -> SourceScenario:
    """Read a scenario from its *text*.

    *name* is its file name (``.xosc`` reads XML).  A
    ``ParameterValueDistribution`` names the scenario it varies by a path:
    that file is read from *referenced* (file name -> text) or, given the
    distribution's *path*, from beside it.
    """
    tree = parse_text(text, name)
    if "OpenSCENARIO" not in tree:
        raise Ssv2Error("not a scenario: it has no OpenSCENARIO element")
    root = tree["OpenSCENARIO"]
    distribution = child(root, "ParameterValueDistribution")
    if distribution is not None:
        scenario_file = attr(child(distribution, "ScenarioFile"), "filepath") or ""
        file_name = scenario_file.rsplit("/", 1)[-1]
        if referenced and (scenario_file in referenced or file_name in referenced):
            base_text = referenced.get(scenario_file) or referenced[file_name]
            base_path = None
        else:
            if path is None:
                raise Ssv2Error(
                    f"the distribution varies {scenario_file!r}: give that file too"
                )
            base_path = (path.parent / scenario_file).resolve()
            try:
                base_text = base_path.read_text(encoding="utf-8")
            except OSError as error:
                raise Ssv2Error(f"cannot read {scenario_file!r}: {error}") from None
        base = read_text(base_text, file_name, path=base_path)
        if base.axes and any(a.binding == "modifier" for a in base.axes):
            raise Ssv2Error(
                "a distribution over a scenario that has modifiers of its own"
            )
        return SourceScenario(
            base.root,
            _distribution_axes(distribution),
            base.path,
            name=base.name,
        )
    if child(root, "Catalog") is not None:
        raise Ssv2Error("a catalog, not a scenario")
    return SourceScenario(
        root,
        _modifier_axes(tree.get("ScenarioModifiers")),
        path,
        name=name,
    )


def read_file(path: Union[str, Path]) -> SourceScenario:
    """Read the scenario file at *path*."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise Ssv2Error(f"cannot read {path}: {error}") from None
    return read_text(text, path.name, path=path.resolve())
