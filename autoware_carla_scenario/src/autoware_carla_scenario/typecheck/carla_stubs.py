"""Type stubs of ``typesafe_carla.carla`` for the static check (docs/typecheck.md).

typesafe_carla's CPython package is a prebuilt extension with no ``.pyi`` and
no ``py.typed``, so a type checker reads ``typesafe_carla.carla`` as unknown.
This module writes stubs for it from typesafe_carla's own inventory of its
Codon library (``typesafe_carla.pycarla.Inventory``, which the CPython
package is generated from), and the check puts them on ty's search path (and
mypy's, :mod:`.mypy_pass`):

* every public class, with its bases, and every public method and property,
  own and inherited, with its parameters and its return type as the library
  types them, so a misspelt method, an argument of the wrong type and an
  ``Optional[...]`` result (``Map.get_waypoint``, ``World.get_actor``, ...)
  are reported; a parameter the library leaves unannotated (a generic one),
  and a type that is not Python's (a ``Ptr``, a type parameter), is ``Any``;
  a member with several definitions is an ``@overload`` of each;
* the enumerations as the CPython package defines them (``IntEnum`` and
  ``IntFlag`` members, and what the library adds, such as ``names()``);
* the subclass methods typesafe_carla lets a plain ``Actor`` call, as the
  CARLA Python API does (``world.get_actor(i).apply_control(...)``), with the
  subclasses' signatures: accepted as typesafe_carla accepts them outside its
  strict mode;
* ``Map.get_waypoint()`` as a ``Waypoint`` where it projects onto the road
  (its default), ``Optional`` where it may not (:data:`_HAND_WRITTEN`);
* every other name the CPython package exports, as ``Any``, so a misspelt
  name of the module is reported too; ``carla.command``'s batch commands
  are ``Any``.

The stubs are written once per library: under the user's cache directory,
named by a digest of the library's Codon sources and of this module.
"""

from __future__ import annotations

import ast
import hashlib
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..utils.cache_dir import user_cache_dir

__all__ = ["carla_stub_root", "mypy_stub_root", "render_carla_stub"]

#: Codon's types that are a Python type.
_SCALARS = {
    "int": "int",
    "float": "float",
    "str": "str",
    "bool": "bool",
    "float32": "float",
    "byte": "int",
    "i8": "int",
    "i16": "int",
    "i32": "int",
    "i64": "int",
    "u8": "int",
    "u16": "int",
    "u32": "int",
    "u64": "int",
}
_GENERICS = {
    "List": "list",
    "Dict": "dict",
    "Set": "set",
    "Generator": "Iterator",
    "Iterator": "Iterator",
}
#: The dunders written: Python's own protocols (arithmetic, comparison,
#: containers, iteration), not Codon's (``__to_py__``, ``__raw__``, ...).
_DUNDERS = {
    f"__{name}__"
    for name in (
        "abs add sub mul truediv floordiv mod neg pos radd rsub rmul rtruediv "
        "iadd isub imul itruediv eq ne lt le gt ge hash bool len iter next "
        "getitem setitem contains enter exit str repr float int init"
    ).split()
}
#: Members written by hand: ``Map.get_waypoint()`` projected onto the road
#: (``project_to_road=True``, its default) is ``None`` only on a map with no
#: lane of ``lane_type`` at all, so it is a ``Waypoint`` to mypy, and
#: ``Optional`` only where it may not project (``project_to_road=False``, or
#: a flag mypy cannot read as ``True``).  The framework itself uses the
#: projected one unguarded.
_HAND_WRITTEN = {
    ("Map", "get_waypoint"): [
        "@overload",
        "def get_waypoint(self, location: Any, project_to_road: Literal[True] = ...,"
        " lane_type: Any = ...) -> Waypoint: ...",
        "@overload",
        "def get_waypoint(self, location: Any, project_to_road: bool = ...,"
        " lane_type: Any = ...) -> Optional[Waypoint]: ...",
    ],
}


def _stub_type(node: ast.expr | None, known: set[str]) -> str:
    """The stub's spelling of the Codon annotation *node*: ``Any`` if none."""
    if node is None:
        return "Any"
    if isinstance(node, ast.Constant) and node.value is None:
        return "None"
    if isinstance(node, ast.Name):
        if node.id in _SCALARS:
            return _SCALARS[node.id]
        if node.id in known:
            return node.id
        if node.id == "NoneType":
            return "None"
        return "Any"
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        head = node.value.id
        items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if head == "Optional" and len(items) == 1:
            return f"Optional[{_stub_type(items[0], known)}]"
        if head == "Tuple":
            return f"tuple[{', '.join(_stub_type(i, known) for i in items)}]"
        if head in _GENERICS:
            return (
                f"{_GENERICS[head]}[{', '.join(_stub_type(i, known) for i in items)}]"
            )
    return "Any"


def _base_name(base: str) -> str:
    """``Static[B]`` / ``B[T]`` -> ``B``: the name of a base class."""
    if base.startswith("Static[") and base.endswith("]"):
        base = base[len("Static[") : -1]
    return base.split("[", 1)[0]


def _parse(text: str | None) -> ast.expr | None:
    if text is None:
        return None
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError:
        return None


def _returns(funcs: list[Any], known: set[str]) -> str:
    """The return type of a member with the definitions *funcs*, where one
    type is wanted (a property): ``Any`` when they differ."""
    types = {_stub_type(_parse(f.ret), known) for f in funcs}
    return types.pop() if len(types) == 1 else "Any"


def _params(func: Any, known: set[str]) -> str:
    """The parameters of *func* after ``self``, typed as the library types
    them: a parameter it leaves unannotated (a generic one) is ``Any``."""
    out = []
    for param in func.params:
        text = f"{param.name}: {_stub_type(_parse(param.ann), known)}"
        if param.default is not None:
            text += " = ..."
        out.append(text)
    if func.varargs:
        out += ["*args: Any", "**kwargs: Any"]
    return ", ".join(out)


def _signatures(member: str, funcs: list[Any], known: set[str], kind: str) -> list[str]:
    """The stub lines of a method or static method: one ``def``, or an
    ``@overload`` of each distinct signature."""
    self_ = "" if kind in ("static", "function") else "self"
    lines: list[str] = []
    for func in funcs:
        params = _params(func, known)
        joined = ", ".join(p for p in (self_, params) if p)
        if member in ("__eq__", "__ne__"):  # object's own signature
            joined = ", ".join(p for p in (self_, "other: object") if p)
        returns = _stub_type(_parse(func.ret), known)
        line = f"def {member}({joined}) -> {returns}: ..."
        if line not in lines:
            lines.append(line)
    decorator = ["@staticmethod"] if kind == "static" else []
    if len(lines) == 1:
        return decorator + lines
    return [x for line in lines for x in (*decorator, "@overload", line)]


def _class_lines(name: str, inventory: Any, known: set[str]) -> list[str]:
    cls = inventory.classes[name]
    bases = [b for b in map(_base_name, cls.bases) if b in known and b != name]
    lines = [f"class {name}({', '.join(bases)}):" if bases else f"class {name}:"]
    body: list[str] = []
    members = inventory.all_members(name)
    for field, annotation, _module in inventory.all_fields(name):
        if not field.startswith("_") and field not in members:
            body.append(f"{field}: {_stub_type(_parse(annotation), known)}")
    for constant in cls.classvars:
        if not constant.startswith("_"):
            body.append(f"{constant}: ClassVar[Any]")
    for member, funcs in sorted(members.items()):
        if member.endswith(".setter"):
            continue
        if member.startswith("_") and member not in _DUNDERS:
            continue
        if (name, member) in _HAND_WRITTEN:
            body += _HAND_WRITTEN[name, member]
            continue
        kind = funcs[0].kind
        if kind == "property":
            returns = _returns(funcs, known)
            if f"{member}.setter" in members:
                body.append(f"{member}: {returns}")
            else:
                body += ["@property", f"def {member}(self) -> {returns}: ..."]
        else:
            body += _signatures(member, funcs, known, kind)
    if name == "Actor":
        body += _actor_compat_lines(inventory, known, set(members))
    if not body:
        body = ["pass"]
    return lines + [f"    {line}" for line in body]


def _actor_compat_names() -> list[str]:
    """The subclass methods typesafe_carla lets a plain ``Actor`` call, as the
    CARLA Python API does (its ``_actor_compat.codon``)."""
    import re

    text = (_library_dir() / "_actor_compat.codon").read_text(encoding="utf-8")
    body = text.split("\nclass Actor", 1)[-1]
    return sorted(set(re.findall(r"^    def ([a-z]\w*)\(", body, re.MULTILINE)))


def _actor_compat_lines(inventory: Any, known: set[str], own: set[str]) -> list[str]:
    """The compatibility shortcuts of ``Actor``, each with the signatures of
    the subclasses that define it: the scenario check accepts them as
    typesafe_carla does outside its strict mode (docs/typecheck.md)."""
    try:
        names = _actor_compat_names()
    except OSError:  # an incomplete installation: none
        return []
    subclasses = [
        n
        for n in (
            "Vehicle",
            "Walker",
            "WalkerAIController",
            "Sensor",
            "TrafficLight",
            "TrafficSign",
        )
        if n in inventory.classes
    ]
    lines: list[str] = []
    for member in names:
        if member in own:
            continue
        funcs = [
            f
            for sub in subclasses
            for f in inventory.all_members(sub).get(member, [])
            if f.kind in ("method", "property")
        ]
        if not funcs:
            lines.append(f"def {member}(self, *args: Any, **kwargs: Any) -> Any: ...")
        elif funcs[0].kind == "property":
            lines += [
                "@property",
                f"def {member}(self) -> {_returns(funcs, known)}: ...",
            ]
        else:
            lines += _signatures(
                member, [f for f in funcs if f.kind == "method"], known, "method"
            )
    return lines


def _enum_lines(name: str, value: Any) -> list[str]:
    """The stub of a runtime enumeration of the CPython package."""
    import enum

    base = next(
        (
            b.__name__
            for b in value.__mro__[1:]
            if b in (enum.IntFlag, enum.Flag, enum.IntEnum, enum.Enum)
        ),
        "Enum",
    )
    members = [f"    {alias} = {m.value!r}" for alias, m in value.__members__.items()]
    # What the library's enumerations add to Python's (``names()``).
    plain = set(dir(getattr(enum, base)))
    own = {
        attr
        for cls in value.__mro__
        if cls.__module__ not in ("enum", "builtins")
        for attr in vars(cls)
    }
    extra = [
        f"    {attr}: ClassVar[Any]"
        for attr in sorted(own)
        if not attr.startswith("_")
        and attr not in plain
        and attr not in value.__members__
    ]
    return [f"class {name}({base}):", *(members + extra or ["    pass"])]


def _ordered(names: Iterable[str], inventory: Any, known: set[str]) -> list[str]:
    """*names*, each class after the classes it derives from."""
    out: list[str] = []

    def add(name: str) -> None:
        if name in out:
            return
        for base in map(_base_name, inventory.classes[name].bases):
            if base in known and base != name:
                add(base)
        out.append(name)

    for name in sorted(names):
        add(name)
    return out


def render_carla_stub(inventory: Any) -> str:
    """The ``typesafe_carla/carla/__init__.pyi`` of the library *inventory*.

    *inventory* is a ``typesafe_carla.pycarla.Inventory``: the library's
    classes, functions and aliases, read from its Codon sources.
    """
    public = [inventory.resolve(n) for n in inventory.public]
    known = {
        n
        for n in public
        if n in inventory.classes
        and not n.startswith("_")
        and not inventory.is_typed_enum(n)
    }
    # The classes the public ones derive from and return are the package's
    # too (Waypoint's Junction, Lane, Road).
    pending = list(known)
    while pending:
        cls = inventory.classes[pending.pop()]
        names = [_base_name(b) for b in cls.bases]
        for member, funcs in cls.members.items():
            if not member.startswith("_") or member in _DUNDERS:
                for f in funcs:
                    tree = _parse(f.ret)
                    if tree is not None:
                        names += [
                            n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
                        ]
        for name in names:
            if (
                name in inventory.classes
                and name not in known
                and not name.startswith("_")
                and not inventory.is_typed_enum(name)
            ):
                known.add(name)
                pending.append(name)
    import enum

    runtime = _runtime_names()
    lines = [
        "# Generated by autoware_carla_scenario.typecheck.carla_stubs from",
        "# typesafe_carla's Codon library, for the scenario check.",
        "from enum import Enum, Flag, IntEnum, IntFlag",
        "from typing import Any, ClassVar, Iterator, Literal, Optional, Union, overload",
        "",
        "from . import command as command",
        "",
    ]
    enums = {
        n: v
        for n, v in runtime.items()
        if isinstance(v, type) and issubclass(v, enum.Enum) and n not in known
    }
    for name, value in sorted(enums.items()):
        lines += _enum_lines(name, value)
        lines.append("")
    known |= set(enums)
    for name in _ordered(known - set(enums), inventory, known):
        lines += _class_lines(name, inventory, known)
        lines.append("")
    written = set(known)
    for alias in sorted(inventory.public):
        target = inventory.resolve(alias)
        if alias != target and target in known and alias not in written:
            lines.append(f"{alias} = {target}")
            written.add(alias)
    for alias, members in sorted(inventory.unions.items()):
        names = [m for m in members if m in known]
        if alias in runtime and alias not in written and names:
            lines.append(f"{alias} = Union[{', '.join(names)}]")
            written.add(alias)
    for name, funcs in sorted(inventory.functions.items()):
        if name in inventory.public and name not in written and name in runtime:
            lines += _signatures(name, funcs, known, "function")
            written.add(name)
    # Whatever else the CPython package exports (a class the library does
    # not declare publicly): untyped, but there, so a misspelt name is not.
    for name in sorted(set(runtime) - written - {"command"}):
        lines.append(f"{name}: Any")
    return "\n".join(lines) + "\n"


def _runtime_names() -> dict[str, Any]:
    """The public names of the CPython package ``typesafe_carla.carla``."""
    import typesafe_carla.carla as carla

    return {n: getattr(carla, n) for n in dir(carla) if not n.startswith("_")}


def render_command_stub() -> str:
    """``typesafe_carla/carla/command.pyi``: the batch commands, untyped."""
    import typesafe_carla.carla as carla

    names = sorted(n for n in dir(carla.command) if not n.startswith("_"))
    return (
        "# Generated by autoware_carla_scenario.typecheck.carla_stubs.\n"
        "from typing import Any\n\n" + "".join(f"{n}: Any\n" for n in names)
    )


def _library_dir() -> Path:
    from typesafe_carla import paths

    return Path(paths.codon_modules_dir()) / "typesafe_carla"


def _digest(library: Path) -> str:
    """This module, typesafe_carla's version (its ``Inventory`` reads the
    library) and the library's Codon sources."""
    from importlib.metadata import version

    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(f"\0typesafe-carla {version('typesafe-carla')}\0".encode())
    for path in sorted(library.glob("*.codon")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


#: The marker file of a written stub root.
_MARKER = Path("typesafe_carla-stubs") / "carla" / "__init__.pyi"


def mypy_stub_root(root: Path) -> Path:
    """The directory under *root* to put on mypy's ``MYPYPATH``."""
    return root / "mypy"


def _write(root: Path) -> None:
    """Write the stubs under *root*: a partial stub package
    ``typesafe_carla-stubs`` for ty (its other modules, ``paths`` and
    ``pycarla``, stay the runtime package's), and a plain package under
    ``mypy/`` for mypy's ``MYPYPATH``."""
    from typesafe_carla.pycarla import Inventory

    carla = render_carla_stub(Inventory())
    command = render_command_stub()
    stubs = root / "typesafe_carla-stubs"
    (stubs / "carla").mkdir(parents=True, exist_ok=True)
    (stubs / "py.typed").write_text("partial\n", encoding="utf-8")
    (stubs / "carla" / "__init__.pyi").write_text(carla, encoding="utf-8")
    (stubs / "carla" / "command.pyi").write_text(command, encoding="utf-8")
    package = mypy_stub_root(root) / "typesafe_carla"
    (package / "carla").mkdir(parents=True, exist_ok=True)
    (package / "__init__.pyi").write_text(
        "from typing import Any\n\ndef __getattr__(name: str) -> Any: ...\n",
        encoding="utf-8",
    )
    (package / "carla" / "__init__.pyi").write_text(carla, encoding="utf-8")
    (package / "carla" / "command.pyi").write_text(command, encoding="utf-8")


def carla_stub_root(scratch: Path | None = None) -> Path | None:
    """A directory holding the stubs of ``typesafe_carla`` (:func:`_write`):
    ty's extra search path, and with :func:`mypy_stub_root` mypy's.

    Written once per library under the user's cache directory; where that
    cannot be written, into *scratch* (a temporary directory of the caller's).
    ``None`` where typesafe_carla's library or inventory cannot be read: the
    None check then runs with CARLA untyped, as before.
    """
    try:
        library = _library_dir()
        key = _digest(library)
    except Exception:  # an incomplete installation: no stubs
        return None
    try:
        base = user_cache_dir()
        cached = base / "autoware_carla_scenario" / "carla-stubs" / key
        if (cached / _MARKER).is_file():
            return cached
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=cached.parent, prefix=f".{key}-"))
        try:
            _write(tmp)
            try:
                tmp.rename(cached)
            except OSError:  # a concurrent check wrote it first
                pass
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if (cached / _MARKER).is_file():
            return cached
    except (OSError, RuntimeError):  # RuntimeError: no home directory
        pass
    except Exception:  # the inventory could not be read: no stubs
        return None
    if scratch is None:
        return None
    try:
        _write(scratch)
    except Exception:
        return None
    return scratch
