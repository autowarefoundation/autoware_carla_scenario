"""The naming rules of ``scenario-new``: package, scenario and class names.

How :mod:`scaffold.generator` turns the raw name it is given into the import,
distribution, scenario and class names of the package it writes, what it
refuses as an identifier, and which names it refuses for clashing once the
package is installed (:func:`check_package_name`) or with the package around
the scenario (:func:`check_scenario_name`, over the names the generator reads
off its templates and the framework's conf tree, #2364).  Kept apart from the
generator, which imports argparse, ast, importlib.metadata and jinja2
(#1654); the generator re-exports them.  The rule that a package
must not take the framework's own name is shared with the Scenario Editor's
export (:mod:`authoring.package_names`, #1695), so the two paths agree.
"""

from __future__ import annotations

import keyword
import re
import sys


def _split_camel_case(raw: str) -> str:
    """Return *raw* with ``_`` between an ASCII lower-case letter or digit and
    the ASCII upper-case letter that follows it (``fooBar9Baz`` ->
    ``foo_Bar9_Baz``).

    What ``re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", raw)`` would do.  The ranges
    are ASCII-only, as the pattern's are: ``EteScenario`` gets a ``_`` before ``S``, but
    ``ÉtéScenario`` none, ``é`` being no ASCII lower-case letter.
    """
    parts: list[str] = []
    previous = ""
    for char in raw:
        if ("a" <= previous <= "z" or "0" <= previous <= "9") and "A" <= char <= "Z":
            parts.append("_")
        parts.append(char)
        previous = char
    return "".join(parts)


def _to_snake(raw: str) -> str:
    """Normalise *raw* to a ``snake_case`` Python identifier fragment."""
    # Split camelCase / PascalCase boundaries, then unify separators.
    spaced = _split_camel_case(raw)
    snake = re.sub(r"[\s\-.]+", "_", spaced).strip("_").lower()
    return re.sub(r"__+", "_", snake)


def _to_pascal(snake: str) -> str:
    """Convert a ``snake_case`` name to ``PascalCase``."""
    return "".join(part.capitalize() for part in snake.split("_") if part)


def _to_hyphen(snake: str) -> str:
    """Convert a ``snake_case`` name to a ``hyphen-case`` distribution name."""
    return snake.replace("_", "-")


def _normalise_distribution(name: str) -> str:
    """Return *name* normalised as PEP 503 does (``A_b.c`` -> ``a-b-c``)."""
    return re.sub(r"[-_.]+", "-", name).lower()


#: The scenarios the framework registers itself (``examples.run`` does, at
#: import), which a generated package may not take (#1802).  A plugin that
#: registers one of these names replaces the built-in builder, while Hydra
#: still finds the built-in's configs first: ``scenario=lane_change/left``
#: then hands ``LaneChangeConfig``'s keys to the plugin's scenario.  A plain
#: constant, so ``scenario-new`` need not import the runner (and CARLA) to
#: read it; ``test_scaffold.py`` checks it against the registry the runner
#: fills, so it cannot go stale.
BUILTIN_SCENARIO_NAMES = (
    "adversity",
    "cut_in",
    "intersection_passing",
    "lane_change",
    "pedestrian_dart_out",
    "temporary_stop",
    "traffic_light_compliance",
)


#: The framework's distribution name, which a generated package depends on.
_FRAMEWORK_DISTRIBUTION = "autoware-carla-scenario"


def _is_framework_name(name: str) -> bool:
    """Return whether *name* is the framework's own package or distribution name.

    Compared as PEP 503 normalises names, so ``autoware_carla_scenario``,
    ``autoware-carla-scenario`` and ``Autoware.Carla_Scenario`` all count.  A
    package of that name depends on itself and replaces the installed
    framework (#1451, #1695).
    """
    return _normalise_distribution(name) == _normalise_distribution(
        _FRAMEWORK_DISTRIBUTION
    )


def _validate_identifier(name: str, *, kind: str) -> str:
    """Return *name* if it is a valid, non-keyword Python identifier, else raise."""
    if not name:
        msg = f"{kind} is empty after normalisation; please pass an explicit value."
        raise ValueError(msg)
    if not name.isidentifier() or keyword.iskeyword(name):
        msg = f"{kind} {name!r} is not a valid Python identifier."
        raise ValueError(msg)
    return name


#: The scenario names ``scenario-new`` accepts, and the ids the Scenario
#: Editor gives a scenario and its objects (:mod:`authoring.models`, #1858):
#: a lower-case ASCII letter, then lower-case ASCII letters, digits and
#: ``_``.  Hydra's override grammar allows only ASCII letters in an id, so
#: ``scenario=café/default`` fails to parse; a Python identifier
#: (``str.isidentifier``) may be any Unicode word.  :func:`_is_scenario_name`
#: is the same rule without :mod:`re`.
SCENARIO_NAME_PATTERN = r"^[a-z][a-z0-9_]*$"


def _is_scenario_name(name: str) -> bool:
    """Return whether *name* matches :data:`SCENARIO_NAME_PATTERN`.

    A character loop rather than :mod:`re`, so a trailing newline, which
    ``$`` would let through, is refused too.
    """
    if not name or not "a" <= name[0] <= "z":
        return False
    for char in name:
        if not ("a" <= char <= "z" or "0" <= char <= "9" or char == "_"):
            return False
    return True


def _validate_scenario_name(name: str) -> str:
    """Return *name* if Hydra's override grammar can select it, else raise.

    *name* is a scenario name after :func:`_to_snake` (and
    :func:`_validate_identifier`); see :data:`SCENARIO_NAME_PATTERN`.
    """
    if not _is_scenario_name(name):
        msg = (
            f"scenario name {name!r} must match {SCENARIO_NAME_PATTERN} (a "
            f"lower-case ASCII letter, then lower-case ASCII letters, digits "
            f"and '_'): Hydra's override grammar could not select it as "
            f"scenario={name}/default. Pass a different --scenario."
        )
        raise ValueError(msg)
    return name


def _default_scenario_name(package_name: str) -> str:
    """Return the scenario name ``scenario-new`` derives from *package_name*.

    A trailing package-ish suffix is stripped, so ``my_scenario_package``
    yields the scenario ``my_scenario``; a name that is nothing but the
    suffix is kept whole.
    """
    stripped = re.sub(r"_(package|pkg|scenarios?)$", "", package_name)
    return stripped or package_name


#: The top-level modules the framework's wheel ships besides
#: ``autoware_carla_scenario`` (``[tool.uv.build-backend] module-name`` in its
#: ``pyproject.toml``; ``test_scaffold.py`` checks the two agree).
#: ``hydra_plugins`` is a PEP 420 namespace package the framework shares with
#: Hydra: a generated package of that name is a regular package, which Python
#: prefers over every namespace portion, so installing it hides the
#: framework's searchpath plugin and sweeper (#2031).  A plain constant, as an
#: editable install maps ``hydra_plugins`` to no distribution.
_FRAMEWORK_TOP_LEVEL_MODULES: tuple[str, ...] = ("hydra_plugins",)


#: Import names of the framework's direct run-time dependencies, kept as a
#: floor under what ``scaffold.generator._dependency_import_names()`` reads
#: off the installed metadata (which is absent when the framework runs from a
#: bare source tree).  A scaffolded package of one of these names would shadow
#: it once installed.
_DEPENDENCY_IMPORT_NAMES: frozenset[str] = frozenset(
    {
        "autoware_lanelet2_extension_python",  # simple-lanelet2
        "carla_driver_interface",
        "cv2",  # opencv-python-headless
        "dotenv",  # python-dotenv
        "fastapi",
        "google",  # protobuf
        "grpc",  # grpcio
        "hydra",  # hydra-core
        "jinja2",
        "lanelet2",  # simple-lanelet2
        "lxml",
        "mini_carla",  # mini-carla
        "multipart",  # python-multipart
        "mypy",
        "numpy",
        "omegaconf",
        "openodd",  # openodd-py
        "orjson",
        "packaging",
        "pydantic",
        "pytest",
        "pyxodr",
        "starlette",
        "t4scene",
        "tomli",
        "tqdm",
        "typesafe_carla",
        "uvicorn",
        "yaml",  # pyyaml
    }
)


#: Distribution names (PEP 503-normalised) of the framework's direct run-time
#: dependencies (``[project] dependencies`` in its ``pyproject.toml``;
#: ``test_scaffold.py`` checks the two agree), of the framework's own
#: companion distributions its extras pull in (``autoware-carla-scenario-rerun``
#: of ``rerun``/``rerun-lidar``/``viewer``, ``autoware-carla-scenario-t4`` of
#: ``t4``) and of ``typesafe-carla-toolchain`` (the Codon compiler
#: ``typesafe-carla`` pulls in), kept as a floor under what
#: ``scaffold.generator._dependency_distribution_names()`` reads off the
#: installed metadata.  A scaffolded package whose distribution name is one of
#: these replaces that distribution on ``uv pip install -e`` (or cannot be
#: resolved beside it), although its import name may differ
#: (``simple_lanelet2`` installs ``lanelet2``, #2711).
_DEPENDENCY_DISTRIBUTION_NAMES: frozenset[str] = frozenset(
    {
        "autoware-carla-scenario-rerun",
        "autoware-carla-scenario-t4",
        "carla-driver-interface",
        "fastapi",
        "grpcio",
        "hydra-core",
        "jinja2",
        "lxml",
        "mini-carla",
        "mypy",
        "numpy",
        "omegaconf",
        "opencv-python-headless",
        "openodd-py",
        "orjson",
        "packaging",
        "protobuf",
        "pydantic",
        "pytest",
        "python-dotenv",
        "python-multipart",
        "pyxodr",
        "pyyaml",
        "scipy",
        "sentry-sdk",
        "simple-lanelet2",
        "starlette",
        "t4scene",
        "tomli",
        "tqdm",
        "ty",
        "typesafe-carla",
        "typesafe-carla-toolchain",
        "uvicorn",
        "z3-solver",
    }
)


def generated_module_names(
    manifest: dict[str, str], package_dir: str
) -> frozenset[str]:
    """Return the top-level modules the generated package has outside its
    import package.

    Every entry of *manifest* (``template name -> output path template``)
    that writes a Python file outside *package_dir* (``tests/test_typecheck.py``)
    claims its file's stem: pytest imports a test file as a top-level module
    of that name (its prepend import mode), so an import package of the same
    name is shadowed by the test, whose ``from <package>.configs import ...``
    then imports itself (#2711).  One named after a template variable
    (``{...}``) cannot collide.
    """
    reserved: set[str] = set()
    for out_template in manifest.values():
        if out_template.startswith(package_dir) or not out_template.endswith(".py"):
            continue
        stem = out_template.rsplit("/", 1)[-1]
        stem = stem.removesuffix(".py")
        if "{" not in stem:
            reserved.add(stem)
    return frozenset(reserved)


#: The top-level standard-library modules each minor version of the Pythons a
#: generated package supports added and removed, against the version before
#: it: ``"3.11": (added, removed)``.  A generated package declares the
#: framework's ``requires-python`` (``>=3.10,<3.15``), so it must not take the
#: name of a stdlib module of *any* of them, not only of the interpreter
#: ``scenario-new`` runs on (``sys.stdlib_module_names``): ``annotationlib``,
#: accepted on 3.12, is a 3.14 stdlib module that the package's entry point
#: then cannot load, and that would hijack ``dataclasses``' own import of it
#: placed ahead of the stdlib; ``telnetlib``, accepted on 3.13, shadows the
#: stdlib module on 3.12 and older (#3151).  Read off ``sys.stdlib_module_names``
#: of each interpreter (CPython's ``Python/stdlib_module_names.h`` for 3.10).
#: One entry per supported minor version after the floor, up to the ceiling:
#: raise the ceiling and add one (``test_scaffold_names.py`` checks the keys
#: against ``requires-python``, and the entries against the running
#: interpreter).  An entry is the latest patch release's list: 3.12 lists
#: ``_wmi`` from 3.12.7 on (``STDLIB_PATCH_ADDITIONS``).
STDLIB_MODULE_CHANGES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "3.11": (
        frozenset({"_tokenize", "_typing", "tomllib"}),
        frozenset({"binhex"}),
    ),
    "3.12": (
        frozenset({"_pydatetime", "_pylong", "_sha2", "_wmi"}),
        frozenset(
            {
                "_bootsubprocess",
                "_sha256",
                "_sha512",
                "asynchat",
                "asyncore",
                "distutils",
                "imp",
                "smtpd",
            }
        ),
    ),
    "3.13": (
        frozenset(
            {
                "_android_support",
                "_apple_support",
                "_colorize",
                "_interpchannels",
                "_interpqueues",
                "_interpreters",
                "_ios_support",
                "_opcode_metadata",
                "_pyrepl",
                "_suggestions",
                "_sysconfig",
            }
        ),
        frozenset(
            {
                "_crypt",
                "_msi",
                "aifc",
                "audioop",
                "cgi",
                "cgitb",
                "chunk",
                "crypt",
                "imghdr",
                "lib2to3",
                "mailcap",
                "msilib",
                "nis",
                "nntplib",
                "ossaudiodev",
                "pipes",
                "sndhdr",
                "spwd",
                "sunau",
                "telnetlib",
                "uu",
                "xdrlib",
            }
        ),
    ),
    "3.14": (
        frozenset(
            {
                "_ast_unparse",
                "_hmac",
                "_py_warnings",
                "_remote_debugging",
                "_types",
                "_zstd",
                "annotationlib",
                "compression",
            }
        ),
        frozenset({"_compression"}),
    ),
}

#: The modules a minor version's list gained in a patch release rather than
#: its first one, with that release: an older interpreter of that minor
#: version does not list them (``test_scaffold_names.py`` allows for that).
STDLIB_PATCH_ADDITIONS: dict[str, tuple[int, int, int]] = {"_wmi": (3, 12, 7)}


def supported_stdlib_module_names() -> frozenset[str]:
    """Return the top-level stdlib modules of every supported Python.

    The running interpreter's ``sys.stdlib_module_names`` joined with every
    module :data:`STDLIB_MODULE_CHANGES` adds or removes in the supported
    range, so a package name is refused for shadowing a stdlib module of any
    Python the generated package's ``requires-python`` admits, whichever of
    them runs ``scenario-new`` (#3151).
    """
    names = set(sys.stdlib_module_names)
    for added, removed in STDLIB_MODULE_CHANGES.values():
        names |= added
        names |= removed
    return frozenset(names)


def check_package_name(
    package_name: str,
    *,
    stdlib_names: frozenset[str],
    dependency_names: frozenset[str],
    dependency_distributions: frozenset[str],
    generated_modules: frozenset[str],
) -> None:
    """Refuse a package name that would clash once the package is installed.

    A package named after the framework depends on itself and replaces the
    installed framework on ``uv pip install -e``; one named after another
    top-level module the framework ships (``hydra_plugins``, #2031), a stdlib
    module (one of *stdlib_names*, :func:`supported_stdlib_module_names`:
    of any supported Python, #3151) or a
    dependency of the framework (one of *dependency_names*, the import names
    the generator reads off the installed metadata) shadows it (#1451).  One
    whose distribution name, PEP 503-normalised, is a dependency's (one of
    *dependency_distributions*, normalised) replaces that dependency on
    ``uv pip install -e``, and one named after a Python file the generated
    package has outside its import package (one of *generated_modules*,
    :func:`generated_module_names`) is shadowed by it under pytest (#2711).

    Raises:
        ValueError: The name is reserved, saying why.
    """
    framework_import = _FRAMEWORK_DISTRIBUTION.replace("-", "_")
    if _is_framework_name(package_name):
        msg = (
            f"package name {package_name!r} is reserved: it is the framework's "
            f"own ({framework_import!r} / {_FRAMEWORK_DISTRIBUTION!r}), so the "
            f"package would depend on itself and replace the installed "
            f"framework. Pass a different name."
        )
        raise ValueError(msg)
    if package_name in _FRAMEWORK_TOP_LEVEL_MODULES:
        msg = (
            f"package name {package_name!r} is reserved: {framework_import} "
            f"ships a {package_name!r} namespace package, which a package of "
            f"that name would hide once installed (framework top-level "
            f"modules: {', '.join(_FRAMEWORK_TOP_LEVEL_MODULES)}). Pass a "
            f"different name."
        )
        raise ValueError(msg)
    if package_name in generated_modules:
        msg = (
            f"package name {package_name!r} is reserved: the generated package "
            f"already has a top-level module {package_name!r} outside its import "
            f"package (a test pytest imports by that name, which would shadow "
            f"the package; generated modules: "
            f"{', '.join(sorted(generated_modules))}). Pass a different name."
        )
        raise ValueError(msg)
    if package_name in stdlib_names:
        msg = (
            f"package name {package_name!r} is reserved: it would shadow the "
            f"standard library module {package_name!r}. Pass a different name."
        )
        raise ValueError(msg)
    if package_name in dependency_names:
        msg = (
            f"package name {package_name!r} is reserved: it would shadow "
            f"{package_name!r}, which {framework_import} depends on. Pass a "
            f"different name."
        )
        raise ValueError(msg)
    distribution = _normalise_distribution(package_name)
    if distribution in dependency_distributions:
        msg = (
            f"package name {package_name!r} is reserved: its distribution name "
            f"{distribution!r} is that of a distribution {framework_import} "
            f"or one of its extras depends on, which installing the package "
            f"would replace. Pass a "
            f"different name."
        )
        raise ValueError(msg)


def reserved_scenario_names(
    manifest: dict[str, str],
    scenario_template: str,
    package_dir: str,
    init_globals: set[str],
) -> frozenset[str]:
    """Return the names the scenario module may not take.

    Every entry of *manifest* (``template name -> output path template``)
    but *scenario_template* that writes inside the import package (under
    *package_dir*) claims its top-level name there: ``configs.py`` claims
    ``configs``, ``__init__.py`` claims ``__init__`` and ``conf/...`` claims
    ``conf``; one named after the scenario itself (``{scenario_name}``)
    cannot collide.  The globals of the generated ``__init__.py``
    (*init_globals*) are claimed too.  Only lower-case names are kept: a
    scenario name is lower case once normalised.
    """
    reserved: set[str] = set()
    for template_name, out_template in manifest.items():
        if template_name == scenario_template or not out_template.startswith(
            package_dir
        ):
            continue
        top = out_template[len(package_dir) :].split("/", 1)[0]
        if "{" in top:
            # Named after the scenario itself, so it cannot collide.
            continue
        top = top.removesuffix(".py")
        reserved.add(top)
    reserved |= init_globals
    # A scenario name is lower case once normalised (``CONF_DIR`` and the
    # config class cannot clash), so only lower-case names are listed.
    return frozenset(name for name in reserved if name == name.lower())


def scenario_class_names(scenario: str) -> tuple[str, str]:
    """Return the scenario and config class names of *scenario*.

    ``PascalCase`` of the scenario name, ``Scenario`` appended unless it
    already ends in it (no awkward doubling) and ``Config`` appended: the
    scenario ``reach_goal`` gets ``ReachGoalScenario`` and
    ``ReachGoalConfig``.
    """
    pascal = _to_pascal(scenario)
    scenario_class = pascal if pascal.endswith("Scenario") else f"{pascal}Scenario"
    return scenario_class, f"{pascal}Config"


def check_scenario_name(
    scenario: str,
    *,
    reserved: frozenset[str],
    imported: frozenset[str],
    groups: tuple[str, ...],
    module_globals: frozenset[str],
) -> None:
    """Refuse a scenario name that clashes with the package around it.

    *scenario* is a valid scenario name (:func:`_validate_scenario_name`).
    It is refused when it is one of *reserved* (a module, directory or global
    the generated package already has, :func:`reserved_scenario_names`), one
    of *imported* (a module the generated package imports, which a scenario
    module beside it would replace in the static check, #2031), a built-in
    scenario (:data:`BUILTIN_SCENARIO_NAMES`, #1802), one of *groups* (the
    framework's own scenario config groups, #1976), or when one of its
    classes (:func:`scenario_class_names`) is one of *module_globals*, a name
    the scenario module already binds.

    Raises:
        ValueError: The name is reserved, saying why.
    """
    if scenario in reserved:
        msg = (
            f"scenario name {scenario!r} is reserved: the generated package "
            f"already has a {scenario!r} module, directory or global (reserved "
            f"names: "
            f"{', '.join(sorted(reserved))}). Pass a different --scenario."
        )
        raise ValueError(msg)
    if scenario in imported:
        msg = (
            f"scenario name {scenario!r} is reserved: the generated package "
            f"imports the module {scenario!r}, which a scenario module "
            f"{scenario}.py beside it would replace in the static check "
            f"(imported modules: {', '.join(sorted(imported))}). Pass a "
            f"different --scenario."
        )
        raise ValueError(msg)
    if scenario in BUILTIN_SCENARIO_NAMES:
        msg = (
            f"scenario name {scenario!r} is reserved: it names a built-in "
            f"scenario, which the installed package would replace while the "
            f"built-in configs (scenario={scenario}/...) still select it "
            f"(built-in scenarios: {', '.join(BUILTIN_SCENARIO_NAMES)}). Pass a "
            f"different --scenario."
        )
        raise ValueError(msg)
    if scenario in groups:
        msg = (
            f"scenario name {scenario!r} is reserved: it names a built-in "
            f"scenario config group (conf/scenario/{scenario}/), which the "
            f"generated package's configs would share: scenario={scenario}/* "
            f"would also run the built-in configs, and a built-in config would "
            f"shadow the package's config of the same name (built-in groups: "
            f"{', '.join(groups)}). Pass a different --scenario."
        )
        raise ValueError(msg)
    scenario_class, config_class = scenario_class_names(scenario)
    for generated in (scenario_class, config_class):
        if generated in module_globals:
            msg = (
                f"scenario name {scenario!r} is reserved: its class "
                f"{generated!r} would replace the {generated!r} the scenario "
                f"module already binds (an import from the framework). Pass a "
                f"different --scenario."
            )
            raise ValueError(msg)
