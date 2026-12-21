"""Type-check a scenario with ty before it runs (docs/typecheck.md).

:func:`typecheck_scenario` runs `ty <https://github.com/astral-sh/ty>`_ on the
scenario's own modules (the module defining the scenario class, its config
class, and every module of the same package they import) and on a small
program that builds the scenario from its config the way the runner does
(:mod:`.driver`), so a YAML value of the wrong type is reported at the
``scenario.<key>`` it came from.  ty checks every function and method of
those modules, whether anything calls it or not, against the framework's own
annotations and against the CARLA API's (typesafe_carla, a typed package:
a compatibility shortcut it marks ``@deprecated`` is an error too).  Nothing
is run: a scenario with an error is refused
before the runner touches CARLA.

Three passes add what ty does not see: the class rules (:mod:`.class_rules`:
a framework base's ``__init__`` skipped, a declared attribute nothing
assigns), the calls Python raises for whatever the types
(:mod:`.static_raises`), and mypy's always-``False`` comparisons and
failing ``%`` formats (:mod:`.mypy_pass`).

:func:`typecheck_library` runs ty on the framework's own modules.
"""

from __future__ import annotations

import ast
import importlib
import importlib.machinery
import importlib.util
import inspect
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .class_rules import skipped_base_inits, unassigned_attributes
from .driver import DRIVER_MODULE, Driver, render_driver, render_odd_driver
from .mypy_pass import MypyFailed, MypyFinding, mypy_findings
from .static_raises import (
    literal_argument_refusals,
    str_sums,
    subscripted_isinstances,
)

__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "Diagnostic",
    "LIBRARY_TY_CONFIG",
    "SCENARIO_TY_CONFIG",
    "ScenarioTypeError",
    "TypeCheckResult",
    "package_root",
    "ty_binary",
    "typecheck_library",
    "typecheck_odd",
    "typecheck_scenario",
]

#: Seconds ty (and mypy after it) may take on one check.
DEFAULT_TIMEOUT_SECONDS = 300.0

_PACKAGE = "autoware_carla_scenario"

#: ty's rules for a scenario, an ODD and the framework (docs/typecheck.md).
SCENARIO_TY_CONFIG = Path(__file__).with_name("ty_scenario.toml")
LIBRARY_TY_CONFIG = Path(__file__).with_name("ty_library.toml")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Diagnostic:
    """One error (or warning), located in the file the author wrote."""

    message: str
    path: str | None = None
    line: int | None = None
    column: int | None = None
    #: A warning does not fail the check (:attr:`TypeCheckResult.warnings`).
    severity: Literal["error", "warning"] = "error"

    def format(self) -> str:
        where = ""
        if self.path is not None:
            where = self.path
            if self.line is not None:
                where += f":{self.line}"
                if self.column is not None:
                    where += f":{self.column}"
            where += ": "
        return f"{where}{self.severity}: {self.message}"


@dataclass
class TypeCheckResult:
    """The outcome of :func:`typecheck_scenario`."""

    scenario: str
    ok: bool
    diagnostics: list[Diagnostic] = field(default_factory=list)
    #: Why the scenario was not checked at all (no ty, no source file).
    skipped: str | None = None
    output: str = ""
    seconds: float = 0.0
    #: What the check left unchecked and why, and ty's warnings; none fails it.
    warnings: list[Diagnostic] = field(default_factory=list)

    def format(self) -> str:
        if self.skipped is not None:
            return f"{self.scenario}: static check skipped: {self.skipped}"
        if self.ok:
            head = f"{self.scenario}: static check passed ({self.seconds:.1f}s)"
            shown = self.warnings
        else:
            head = f"{self.scenario}: static check failed"
            shown = [*self.diagnostics, *self.warnings]
        if not shown:
            return head
        lines = [head + ":"]
        lines += ["  " + d.format().replace("\n", "\n  ") for d in shown]
        return "\n".join(lines)


class ScenarioTypeError(Exception):
    """A scenario failed its static check, so it is not run."""

    def __init__(self, result: TypeCheckResult) -> None:
        super().__init__(result.format())
        self.result = result


# ---------------------------------------------------------------------------
# ty
# ---------------------------------------------------------------------------


def ty_binary() -> str | None:
    """The ``ty`` executable: the one the ``ty`` package installed, else the
    first on ``PATH``; ``None`` when there is none."""
    try:
        from ty import find_ty_bin  # noqa: PLC0415 - an optional lookup

        return str(find_ty_bin())
    except Exception:  # noqa: BLE001 - not installed as a package: PATH
        return shutil.which("ty")


def package_root() -> Path:
    """The directory of the framework's package."""
    return Path(__file__).resolve().parent.parent


def _import_root(
    spec: importlib.machinery.ModuleSpec, entries: Collection[Path]
) -> Path | None:
    """The directory of *entries* (``sys.path``, resolved) the module of
    *spec* was found in, or ``None`` for a namespace package, a module
    without a file, or one a loader found elsewhere (an editable finder)."""
    if not spec.has_location or spec.origin is None:
        return None
    origin = Path(spec.origin).resolve()
    # A package's origin is its __init__.py, one level below the module's.
    root = origin.parent.parent if spec.submodule_search_locations else origin.parent
    return root if root in entries else None


def _loaded_from(entries: Collection[Path]) -> set[Path]:
    """The directories of *entries* an imported top-level module was loaded
    from: Python uses them, so the check needs them too."""
    roots: set[Path] = set()
    for name, module in list(sys.modules.items()):
        if "." in name:
            continue
        try:
            spec = module.__spec__
            root = None if spec is None else _import_root(spec, entries)
        except Exception:  # noqa: BLE001, S112 - an odd module: not one of these
            continue
        if root is not None:
            roots.add(root)
    return roots


def _shadows_a_module(path: Path, entries: Collection[Path]) -> bool:
    """Whether *path* holds a namespace portion (a directory without
    ``__init__.py``) of an imported top-level name Python found elsewhere.

    Python ignores such a portion: a regular package or a module of the same
    name anywhere on ``sys.path`` wins over it, whatever the order (#3954).
    ty does not: given *path* as a search path, it resolves the name to the
    namespace directory, and the real package's modules go unresolved. The
    working directory is ``sys.path[0]`` under ``python -m``, and at the
    repository's root it holds ``autoware_carla_scenario/`` -- the workspace
    member, not the package.

    Only names already imported count: the framework and the scenario's own
    package are imported before the check runs, so a name the checked code
    depends on is one of them, and a stray directory of another name
    (``site/``, ``html/``) does not cost the scenario its search path. A
    standard library name (``test/``) does not count either: ty and mypy
    read the standard library from typeshed, not from a search path.
    """
    try:
        children = list(path.iterdir())
    except OSError:
        return False
    for child in children:
        name = child.name
        if (
            not name.isidentifier()
            or name in sys.stdlib_module_names
            or name not in sys.modules
            or not child.is_dir()
            or (child / "__init__.py").exists()
            or (child / "__init__.pyi").exists()
        ):
            continue
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            continue
        root = None if spec is None else _import_root(spec, entries)
        if root is not None and root != path:
            return True
    return False


def search_paths() -> list[Path]:
    """The directories of ``sys.path`` the interpreter's own layout lacks.

    ty and mypy find what is installed in the environment of
    ``sys.executable``, but not a directory added at run time -- by
    ``PYTHONPATH``, a test, or a scenario plugin loaded from a path -- which
    the scenario may import from. A directory that would make them resolve a
    name differently from Python -- to a namespace portion Python ignores
    (:func:`_shadows_a_module`) -- is left out, unless an imported module was
    loaded from it.
    """
    prefixes = {
        Path(p).resolve() for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)
    }
    entries = {Path(e).resolve() for e in sys.path if e}
    loaded = _loaded_from(entries)
    found: list[Path] = []
    for entry in sys.path:
        if not entry:
            continue
        path = Path(entry).resolve()
        if not path.is_dir() or path in found:
            continue
        if any(path == p or p in path.parents for p in prefixes):
            continue
        if path not in loaded and _shadows_a_module(path, entries):
            continue
        found.append(path)
    return found


def _run_ty(
    targets: list[Path],
    *,
    config: Path,
    cwd: Path,
    timeout: float,
) -> list[dict[str, Any]]:
    """ty's diagnostics on *targets*, as its GitLab report lists them.

    Raises:
        RuntimeError: ty did not run, or wrote no report.
        subprocess.TimeoutExpired: ty took longer than *timeout* seconds.
    """
    binary = ty_binary()
    if binary is None:
        raise RuntimeError("ty is not installed")
    command = [
        binary,
        "check",
        "--python",
        sys.executable,
        "--config-file",
        str(config),
        "--output-format",
        "gitlab",
        "--exit-zero",
        "--no-progress",
        *(arg for p in search_paths() for arg in ("--extra-search-path", str(p))),
        *(str(t) for t in targets),
    ]
    done = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False
    )
    try:
        report = json.loads(done.stdout or "[]")
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"ty wrote no report (exit status {done.returncode}): "
            f"{(done.stderr or done.stdout).strip()[:2000]}"
        ) from exc
    if done.returncode != 0 and not report:
        raise RuntimeError(
            f"ty failed (exit status {done.returncode}): {done.stderr.strip()[:2000]}"
        )
    return list(report)


def _severity(entry: dict[str, Any]) -> Literal["error", "warning"]:
    return "warning" if entry.get("severity") in ("info", "minor") else "error"


def _message(entry: dict[str, Any]) -> str:
    code = str(entry.get("check_name", ""))
    text = str(entry.get("description", ""))
    if code and text.startswith(f"{code}: "):
        text = text[len(code) + 2 :]
    return f"{text} [{code}]" if code else text


def _located(
    entry: dict[str, Any],
    driver_path: Path | None,
    driver: Driver | None,
    cwd: Path,
) -> Diagnostic:
    """*entry* as a :class:`Diagnostic`, a driver line as the config path
    whose value is on it.  A relative path is relative to *cwd*, where the
    tool ran."""
    location = entry.get("location", {})
    begin = location.get("positions", {}).get("begin", {})
    path = location.get("path")
    if path is not None and not Path(path).is_absolute():
        path = str((cwd / path).resolve())
    line = begin.get("line")
    column = begin.get("column")
    message = _message(entry)
    severity = _severity(entry)
    if driver is not None and driver_path is not None and path is not None:
        if Path(path).resolve() == driver_path.resolve():
            where = driver.config_lines.get(int(line)) if line is not None else None
            if where is not None:
                return Diagnostic(message, where, severity=severity)
            return Diagnostic(f"{driver.reaches}: {message}", None, severity=severity)
    return Diagnostic(message, path, line, column, severity)


# ---------------------------------------------------------------------------
# Collecting the scenario's own modules
# ---------------------------------------------------------------------------


def _module_file(name: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError, AttributeError):
        return None
    if spec is None or spec.origin is None or not spec.origin.endswith(".py"):
        return None
    return Path(spec.origin)


def _user_prefix(module: str) -> str:
    """Modules under this prefix are the scenario's own and are compiled as written."""
    parts = module.split(".")
    if parts[0] == _PACKAGE:
        # A scenario inside the framework (the built-in examples): its own
        # package, not the framework, which the model stands for.
        return ".".join(parts[:-1]) if len(parts) > 2 else module
    return parts[0]


def _imports(
    tree: ast.Module,
    module: str,
    is_package: bool,
    *,
    skip: Collection[int] = (),
) -> list[tuple[str, list[str], int]]:
    """(absolute module, imported names, line) for every import in *tree*.

    *skip* holds the ``id()`` of import nodes to leave out.
    """
    package = module if is_package else module.rpartition(".")[0]
    out: list[tuple[str, list[str], int]] = []
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.Import):
            out += [(alias.name, [], node.lineno) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - node.level + 1]
                name = ".".join(base + ([node.module] if node.module else []))
            else:
                name = node.module or ""
            out.append((name, [alias.name for alias in node.names], node.lineno))
    return out


@dataclass(frozen=True)
class _Module:
    path: Path
    tree: ast.Module


@dataclass
class _Sources:
    modules: dict[str, _Module] = field(default_factory=dict)


def _collect(roots: Collection[str]) -> _Sources:
    """The modules *roots* are and those of the same package they import."""
    prefixes = {_user_prefix(root) for root in roots}
    out = _Sources()
    queue = list(roots)
    while queue:
        name = queue.pop()
        if name in out.modules:
            continue
        path = _module_file(name)
        if path is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        out.modules[name] = _Module(path, tree)
        for imported, names, _line in _imports(tree, name, path.name == "__init__.py"):
            if not any(imported == p or imported.startswith(p + ".") for p in prefixes):
                continue
            submodules = [
                f"{imported}.{n}" for n in names if _module_file(f"{imported}.{n}")
            ]
            queue += submodules
            if not names or [n for n in names if f"{imported}.{n}" not in submodules]:
                queue.append(imported)
    return out


def _abstract_classes_built(sources: _Sources, scenario_cls: type) -> list[Diagnostic]:
    """Each class of the scenario's modules that is built but still abstract (#215).

    ty reports a call of an abstract class too (``abstract-class-instantiation``);
    this pass asks Python itself, so a scenario, condition or action that
    leaves ``is_done()``, ``check()`` or ``execute()`` undefined is refused
    whatever ty infers of the call.  Python says which
    classes are abstract (:func:`inspect.isabstract`); a class counts as built
    when it is the scenario class, which the runner builds, or when the
    scenario's modules call it by name (``GapCondition(...)``,
    ``conditions.GapCondition(...)``).  A class only derived from, such as an
    abstract base of the scenario's own conditions, is never called, so it
    may stay abstract.
    """
    calls: dict[str, tuple[Path, int]] = {}
    for module in sources.modules.values():
        for node in ast.walk(module.tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            called = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            if called is not None:
                calls.setdefault(called, (module.path, node.lineno))
    problems: list[Diagnostic] = []
    for name, module in sorted(sources.modules.items()):
        loaded = sys.modules.get(name)
        if loaded is None:
            continue  # imported nowhere yet, so none of its classes is built yet
        for node in module.tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            cls = getattr(loaded, node.name, None)
            if not (inspect.isclass(cls) and inspect.isabstract(cls)):
                continue
            if cls is scenario_cls:
                where = "by the runner"
            elif node.name in calls:
                path, line = calls[node.name]
                where = f"at {path.name}:{line}"
            else:
                continue
            missing = sorted(getattr(cls, "__abstractmethods__", ()))
            them = "them" if len(missing) > 1 else "it"
            problems.append(
                Diagnostic(
                    f"{node.name} is built ({where}) but leaves abstract "
                    f"{', '.join(missing)} undefined: define {them} in "
                    f"{node.name}, or Python refuses to build it (TypeError: "
                    "Can't instantiate abstract class)",
                    str(module.path),
                    node.lineno,
                )
            )
    return problems


def _of_package(cls: type) -> bool:
    return cls.__module__ == _PACKAGE or cls.__module__.startswith(_PACKAGE + ".")


def _static_problems(
    sources: _Sources, *, framework: Callable[[type], bool] | None = None
) -> list[Diagnostic]:
    """What Python raises for that ty does not report: the class rules
    (:mod:`.class_rules`, #587, #588) and the calls decided from the syntax
    (:mod:`.static_raises`, #602, #603, #625)."""
    modules = {
        name: (str(module.path), module.tree)
        for name, module in sources.modules.items()
    }
    problems = [
        Diagnostic(p.message, p.path, p.line)
        for p in [
            *skipped_base_inits(modules, framework=framework),
            *unassigned_attributes(modules),
        ]
    ]
    for module in sources.modules.values():
        problems += [
            Diagnostic(r.message, str(module.path), r.line, r.column)
            for r in [
                *subscripted_isinstances(module.tree),
                *literal_argument_refusals(module.tree),
                *str_sums(module.tree),
            ]
        ]
    return problems


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------


def _check(
    name: str,
    targets: list[Path],
    driver: Driver | None,
    problems: list[Diagnostic],
    *,
    modules: dict[Path, str],
    config: Path,
    timeout: float,
    started: float,
) -> TypeCheckResult:
    """Run ty, then mypy's two codes, on *targets* (and *driver*).

    *modules* names the module of each of *targets*: mypy checks copies laid
    out by those names (:mod:`.mypy_pass`).
    """
    if ty_binary() is None:
        return TypeCheckResult(name, ok=True, skipped="ty is not installed")
    with tempfile.TemporaryDirectory(prefix="acs-typecheck-") as tmp:
        scratch = Path(tmp)
        files = list(targets)
        driver_path: Path | None = None
        if driver is not None:
            driver_path = scratch / DRIVER_MODULE
            driver_path.write_text(driver.source, encoding="utf-8")
            files.append(driver_path)
        try:
            entries = _run_ty(files, config=config, cwd=scratch, timeout=timeout)
        except subprocess.TimeoutExpired:
            return TypeCheckResult(
                name,
                ok=False,
                diagnostics=[Diagnostic(f"ty did not finish within {timeout:.0f}s")],
                seconds=time.monotonic() - started,
            )
        found = [
            *problems,
            *(_located(e, driver_path, driver, scratch) for e in entries),
        ]
        warnings: list[Diagnostic] = []
        try:
            for f in mypy_findings(
                files,
                cwd=scratch,
                timeout=timeout,
                modules=modules,
            ):
                found.append(_located_mypy(f, driver_path, driver, scratch))
        except subprocess.TimeoutExpired:
            warnings.append(
                Diagnostic(
                    f"mypy did not finish within {timeout:.0f}s, so an always-False "
                    "comparison or a failing % format is not reported",
                    severity="warning",
                )
            )
        except MypyFailed as exc:
            # Like the timeout: mypy's two codes are unchecked, not clean.
            warnings.append(
                Diagnostic(
                    "an always-False comparison or a failing % format is not "
                    f"reported: {exc}",
                    severity="warning",
                )
            )
    errors = [d for d in found if d.severity == "error"]
    warnings += [d for d in found if d.severity == "warning"]
    return TypeCheckResult(
        name,
        ok=not errors,
        diagnostics=errors,
        warnings=warnings,
        seconds=time.monotonic() - started,
    )


def _located_mypy(
    finding: MypyFinding,
    driver_path: Path | None,
    driver: Driver | None,
    cwd: Path,
) -> Diagnostic:
    entry = {
        "check_name": finding.code,
        "description": finding.message,
        "severity": "major",
        "location": {
            "path": finding.path,
            "positions": {"begin": {"line": finding.line, "column": finding.column}},
        },
    }
    return _located(entry, driver_path, driver, cwd)


def typecheck_scenario(
    scenario_cls: type,
    config_cls: type,
    scenario_dict: dict[str, Any] | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> TypeCheckResult:
    """Check *scenario_cls* built with ``config_cls(**scenario_dict)``.

    Args:
        scenario_cls: The scenario class, as given to ``register_scenario``.
        config_cls: Its config class.
        scenario_dict: The ``scenario`` section of the resolved config, as the
            runner passes it to *config_cls*; ``None`` checks the defaults.
        timeout: Seconds ty, and mypy after it, may each take.

    Returns:
        The result; ``result.ok`` is ``False`` when the scenario must not run.
        A result with ``skipped`` set made no check at all (no ty, or a
        scenario class without a source file).
    """
    started = time.monotonic()
    name = f"{scenario_cls.__module__}.{scenario_cls.__qualname__}"
    sources = _collect(sorted({scenario_cls.__module__, config_cls.__module__}))
    if scenario_cls.__module__ not in sources.modules:
        return TypeCheckResult(
            name, ok=True, skipped="the scenario class has no Python source file"
        )
    driver = render_driver(scenario_cls, config_cls, dict(scenario_dict or {}))
    problems = [
        *_abstract_classes_built(sources, scenario_cls),
        *_static_problems(sources),
    ]
    if driver.build_error:
        # The runner builds the config as the driver does, so a constructor
        # or __post_init__ that raises stops the run (#531).
        problems.append(
            Diagnostic(
                f"building {config_cls.__qualname__}(**scenario) raised "
                f"{driver.build_error}: the runner builds the config the same way",
                "scenario",
            )
        )
    return _check(
        name,
        [m.path for m in sources.modules.values()],
        driver,
        problems,
        modules={m.path: name for name, m in sources.modules.items()},
        config=SCENARIO_TY_CONFIG,
        timeout=timeout,
        started=started,
    )


def typecheck_odd(
    builder: Any,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> TypeCheckResult:
    """Check the ODD *builder* returns, as :func:`typecheck_scenario` checks a scenario.

    *builder* is a module-level function that takes nothing and returns an
    :class:`~autoware_carla_scenario.OddDefinition`: the driver calls it and
    keeps its result as one, and ty checks the builder's modules.

    Returns:
        The result; ``result.ok`` is ``False`` when the ODD must not be used.
    """
    started = time.monotonic()
    module = getattr(builder, "__module__", "") or ""
    qualname = getattr(builder, "__qualname__", "<callable>")
    name = f"{module}.{qualname}"
    if "." in qualname or "<" in qualname:
        return TypeCheckResult(
            name, ok=True, skipped="only a module-level function can be checked"
        )
    sources = _collect([module])
    if module not in sources.modules:
        return TypeCheckResult(
            name, ok=True, skipped="the ODD's builder has no Python source file"
        )
    return _check(
        name,
        [m.path for m in sources.modules.values()],
        render_odd_driver(module, qualname),
        _static_problems(sources),
        modules={m.path: name for name, m in sources.modules.items()},
        config=SCENARIO_TY_CONFIG,
        timeout=timeout,
        started=started,
    )


def _package_module(path: Path, root: Path) -> str:
    relative = path.relative_to(root.parent).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _library_sources(files: Iterable[Path]) -> _Sources:
    """The framework's modules *files*, each imported where it imports: the
    class rules read the classes Python built (an optional dependency that
    is missing leaves its module's classes alone).

    Raises:
        SyntaxError: A file does not parse.
    """
    root = package_root()
    sources = _Sources()
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        name = _package_module(path, root)
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001, S112 - an optional dependency is missing
            continue
        sources.modules[name] = _Module(path, tree)
    return sources


def typecheck_library(
    modules: Iterable[str] | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> TypeCheckResult:
    """Check the framework's own modules: *modules*, or the whole package.

    Raises:
        ValueError: A name of *modules* is not a module of the package.
    """
    started = time.monotonic()
    root = package_root()
    if modules is None:
        # Not the code protoc generated from the vendored .proto files.
        files = sorted(p for p in root.rglob("*.py") if "_proto" not in p.parts)
        targets = files
        names_of = {p: _package_module(p, root) for p in files}
        title = f"{_PACKAGE} (every module)"
    else:
        names = list(modules)
        files = []
        for module in names:
            path = _module_file(module)
            if path is None or not (
                module == _PACKAGE or module.startswith(_PACKAGE + ".")
            ):
                raise ValueError(f"{module} is not a module of {_PACKAGE}")
            files.append(path)
        targets = files
        names_of = dict(zip(files, names))
        title = ", ".join(names)
    try:
        sources = _library_sources(files)
    except SyntaxError as exc:
        return TypeCheckResult(
            title,
            ok=False,
            diagnostics=[Diagnostic(f"{exc.msg}", exc.filename, exc.lineno)],
        )
    return _check(
        title,
        targets,
        None,
        _static_problems(sources, framework=_of_package),
        modules=names_of,
        config=LIBRARY_TY_CONFIG,
        timeout=timeout,
        started=started,
    )
