# Static Check (ty)

Before a scenario runs, the runner type-checks it with
[ty](https://github.com/astral-sh/ty), Astral's type checker for Python, and
refuses it when the check fails. A misspelled method, a `str` where a `float`
belongs, a condition missing its `label`, a turn direction passed where a
lane-change direction is expected, or a YAML value of the wrong type is
reported with the file and line it is on, before CARLA is started:

```text
$ uv run scenario-check scenario=intersection_passing/straight scenario.timeout_seconds=fast
[FAILED] intersection_passing/straight: autoware_carla_scenario.examples.intersection_passing.IntersectionPassingScenario: static check failed:
  scenario: error: building IntersectionPassingConfig(**scenario) raised ValueError: scenario.timeout_seconds must be a number, got 'fast': the runner builds the config the same way
  scenario.timeout_seconds: error: Object of type `Literal["fast"]` is not assignable to attribute `timeout_seconds` of type `float` [invalid-assignment]
1 of 1 scenario config(s) failed the static check
```

The check reads the source and never runs the scenario: it changes nothing at
run time. The CARLA API a scenario calls is
[typesafe_carla](https://github.com/hakuturu583/typesafe_carla), the
statically typed CARLA client this framework runs on, imported as
`import typesafe_carla.carla as carla`, a fully annotated package that ty
reads as it is (see [The CARLA API](#the-carla-api)), so a misspelled CARLA
method or a wrong argument type is an error too.

## Running it

The runner checks every scenario registered with `register_scenario()` when
it builds it, so a run, a batch (`scenario='lane_change/*'`) and every job of a
sweep are checked before anything starts. To check without running anything:

```bash
uv run scenario-check                                   # every scenario config
uv run scenario-check scenario=intersection_passing/straight
uv run scenario-check scenario='lane_change/*' scenario.timeout_seconds=20
```

`scenario-check` composes each config exactly as the runner does, so the same
overrides apply. `scenario='*'` is every config, like no `scenario=`. A check
takes about a second a config once ty's and mypy's caches are warm, a few
seconds the first time.

The exit status is:

- **0** when every config passed;
- **1** when one failed:
  - the type check;
  - its `controls:` (#546): invalid (`[FAILED] <config>: <path>: <message>`),
    or an interpolation in them does not resolve
    (`[FAILED] <config>: controls: <message>`, the message `scenario-expand`
    prints for that config as `Error: <config>: <message>`);
  - its `scenario.name`: no scenario is registered under it
    (`[FAILED] <config>: unknown scenario name '<name>'`, with the known
    names), or it is not set or does not resolve
    (`[FAILED] <config>: scenario.name: <message>`);
  - another key of its `scenario:` does not resolve
    (`[FAILED] <config>: scenario: <message>`).

  All but the type check are found before ty is looked for, and each fails
  that config only: the other configs are still checked (#3458);
- **2** when it could not check: ty is not installed, no config matches
  `scenario=` (the message lists the configs), `scenario=` is given more
  than once with different values (only one would be checked: name them
  with one glob, `scenario='**/left'`; #3144), or an override names a key the
  config does not have (`scenario.timout_seconds=3` is reported with the
  closest key; `+key=value` adds a new one; `HYDRA_FULL_ERROR=1` shows the
  traceback). A config the check could not check at all
  (`[SKIPPED] <config>: ...`) is no pass either: with none failed, the exit
  status is 2.

A check that raises (an error of the checker, not a verdict on the scenario)
fails that config only: `[FAILED] <config>: checker error: <exception>`, its
traceback on stderr, the other configs still checked. The flags are
`-h`/`--help` and `--library` ([Checking the framework
itself](#checking-the-framework-itself)); any other argument that starts with
`-` is refused (`Error: scenario-check does not take <flag>`, exit 2) rather
than read as an override. Ctrl-C prints `scenario-check: interrupted` and exits
130.

A scenario package makes the same check in its own tests, with no simulator
(the template and `scenario-new` packages have one in
`tests/test_typecheck.py`):

```python
from autoware_carla_scenario.typecheck import typecheck_scenario

def test_my_scenario_type_checks() -> None:
    result = typecheck_scenario(MyScenario, MyScenarioConfig, {"timeout_seconds": 10.0})
    assert result.ok, result.format()
```

### When it runs: the `typecheck` key

| Value | Effect |
|---|---|
| `auto` (default) | Check when ty is installed (it is a dependency of the package); warn and run unchecked when it is not. |
| `required` | Refuse to run without ty. |
| `off` | Do not check. |

Set it like any other key (`uv run scenario ... typecheck=required`) or with
`AUTOWARE_CARLA_SCENARIO_TYPECHECK`, which takes precedence. A scenario
registered with `register_scenario_builder()` (a custom builder, such as the
packages the Scenario Editor exports) is not checked: only its builder knows
how it is constructed.

## How it works

For each config the check writes a small driver, `_acs_check_main.py`, that
does what the runner does with the config's values:

```python
def _acs_check_scenario() -> None:
    config = IntersectionPassingConfig()
    config.timeout_seconds = "fast"        # the YAML value, as written
    scenario: BaseScenario = IntersectionPassingScenario(
        EgoConfig(SpawnTransform(carla.Transform())),
        config=config,
        spawn_pose=Lanelet2Pose(0, 0.0),
        ground_projection=GroundProjectionConfig(),
    )
    scenario.setup()
```

It then runs ty on the driver and on every module of the scenario's package
that the scenario and its config import, with the configuration in
`typecheck/ty_scenario.toml`. A diagnostic on a line of the driver that sets a
config value is reported under the value's key (`scenario.timeout_seconds`); a
diagnostic in the scenario's own source is reported at its file and line. The
framework is checked from its own annotations: there is no separate model of
its API.

Before ty, the config is built from the values as the runner builds it
(`IntersectionPassingConfig(**scenario)`): a value its `__post_init__` refuses
is reported in the config's own words, as above.

### What ty adds and what it does not

ty reports what a type checker reports: an unknown attribute or method, an
argument of the wrong type, a missing or unknown keyword argument, an
`Optional` used without a check for `None`, a hook (`setup()`, `is_done()`,
a condition's `check()`, ...) whose return type is not its base's, an
assignment of the wrong type, an unresolved import. It checks every function
of the scenario's modules, whether or not `setup()` reaches it.

Two mistakes Python only finds when it runs are left out by ty, and the check
takes them from [mypy](https://mypy-lang.org/) (`typecheck/mypy_pass.py`),
keeping mypy's diagnostics of these two codes only:

- **A comparison that is always false** (#575): `speed == "3"` with
  `speed: float`, or an `in` that cannot hold (mypy's `--strict-equality`,
  `comparison-overlap`).
- **A `%` format Python fails on** (#589): `"%d %d" % (x,)`, `"%d" % "s"`
  (`str-format`).

mypy checks copies of the scenario's modules (or, for the library check, of
the package), laid out by module name in the check's scratch directory, and
the findings name the original files. Given a file in site-packages -- an
installed scenario package or framework, as in the packed scenario image --
mypy would take site-packages for the user's own code and stop on its
`typing_extensions.py` and `mypy_extensions.py` ("shadows library module").
mypy names each copy after the search path it lies under
(`--explicit-package-bases`), as Python imports it, so a scenario package
without `__init__.py` (a namespace package) is checked like a regular one.

mypy keeps one cache for every check, under
`$XDG_CACHE_HOME/autoware_carla_scenario/mypy` (`~/.cache/...`), so a check
of a scenario whose modules have not changed takes a fraction of a second
instead of several seconds (it follows the framework's imports). The cache is
keyed by module name, and mypy replays an unchanged module's findings with
the path as it printed it when they were cached: relative to its cwd (the
check's scratch directory) if the file was under it, otherwise absolute --
another check's scratch directory, removed since, or the same package in
another checkout (#3137). So the named modules are checked as copies under
`acs-mypy-src` and a reported path is read relative to that directory, which
the module's name alone decides; the generated driver lies in mypy's cwd, so
its cached relative path is the same in every check. A finding names this
check's file whichever check cached it.

When mypy stops without checking anyway -- it exits with a status other than
0 or 1, or with 1 and no located error -- the check says so with a warning
that carries mypy's message, trimmed, instead of reading the silence as "nothing found"
(#3136). Causes left are a directory the check adds as a search path (one on
`PYTHONPATH`, a plugin's) that holds its own `typing_extensions.py` or
`mypy_extensions.py`, or a mypy that cannot read its bundled typeshed
("perhaps typeshed is broken?"). Like a mypy that runs out of time, it is a
warning, not an error: these two codes are what mypy adds to ty, and ty's own
findings still decide the check.

Two syntactic passes of the framework's own run on the scenario's modules
too:

- **The class rules** (`typecheck/class_rules.py`): a class that derives from
  a framework class whose `__init__` sets attributes and defines its own
  `__init__` without calling the base's (#587), and an attribute declared at
  class level that nothing assigns but a method reads (#588). Both raise
  `AttributeError` at run time.
- **Calls that raise, decided from the syntax** (`typecheck/static_raises.py`):
  `isinstance` with a subscripted generic (`isinstance(v, list[int])`, #603),
  a framework class built with literal arguments its constructor refuses
  (`MetricCondition("no_such_metric", label="m")`, #602), and `sum(xs, "")`
  (#625).

### The CARLA API

typesafe_carla (1.0 and later) is an ordinary Python package with complete
annotations (`py.typed`), so ty and mypy read its own types: there are no
stubs to write. A class, method or argument the API does not have is an
error, and so is a result that may be `None` used without a check.

typesafe_carla keeps the CARLA Python API's compatibility shortcuts -- the
methods of `Actor`'s subclasses called on the `Actor` the world returns
(`world.get_actor(i).apply_control(...)`) -- but marks them `@deprecated`.
The scenario check makes ty's `deprecated` rule an error
(`typecheck/ty_scenario.toml`): narrow the actor to its kind first
(`actor.as_vehicle().apply_control(...)`, `as_sensor()`,
`as_traffic_light()`, ...), which also fails at once, with a clear message,
on an actor of the wrong kind.

### Search paths

ty and mypy find what is installed in the environment of the running
interpreter (`sys.executable`). A directory added to `sys.path` at run time
(`PYTHONPATH`, a scenario plugin loaded from a path) is passed to both too, so
a package the scenario imports from there resolves.

A directory is left out only when nothing imported was loaded from it and it
holds a directory without `__init__.py` (a namespace portion) of an
already-imported package or module, not in the standard library, that Python
found in another directory of `sys.path`. Python ignores such a portion, but
ty would resolve the name to it (#3954). A directory an imported module was
loaded from -- the one holding the scenario's own package, say -- is always
kept, whatever else it holds. A directory left out takes the rest of its
contents with it. The case this is for is the working directory under
`python -m` at the repository's root, which holds `autoware_carla_scenario/`,
the workspace member, not the package, and from which nothing is imported.

## ODDs

`scenario-odd check` checks an ODD defined in Python the same way: the driver
calls the function that builds it (`odd: OddDefinition = build()`), and ty
checks that function's module. An OpenODD YAML ODD is validated by openodd and
needs no type check.

## Writing a scenario that type-checks

- Annotate what the scenario assigns on `self` at class level
  (`_config: MyConfig`): a bare annotation changes nothing at run time, and
  ty then knows the attribute's type in every method.
- Annotate the parameters and return type of every helper. An unannotated
  parameter is `Unknown` to ty, which checks nothing that flows through it.
- Check an `Optional` before using it (`if cfg.min_speed_kmh is not None:`).
  CARLA results that may be `None` (`Map.get_waypoint`,
  `World.try_spawn_actor`, ...) are `Optional` in typesafe_carla.
- Silence a diagnostic only where ty is wrong, with
  `# ty: ignore[<rule>]` on the line and a comment saying why.

## What the check does not catch

The check reads the code and never runs it, so it says nothing of what a
value is at run time: a division by zero, a missing key, an actor that is not
spawned yet. The known gaps:

- **A value that is `Any`.** ty checks nothing that flows through an `Any` or
  an unannotated parameter: a result from a package with no type information
  (`lanelet2`), a `dict[str, Any]` lookup, a function with no annotations.
- **An attribute set on some paths only.** The class rules follow no paths:
  an `__init__` that calls `super().__init__(...)` in one branch only, or an
  attribute assigned in a method that may run after its first read, passes.
- **A value a framework constructor refuses**, unless every argument of the
  call is a literal and the class is one of those
  [built with literal arguments](#what-ty-adds-and-what-it-does-not) (#602):
  `MetricCondition(cfg.metric, label="m")` with an unknown metric raises at
  `setup()`.
- **A `sum()` whose `str` start is a variable** (`sum(parts, sep)`): only a
  start written as a string, an f-string or `str(...)` is decided from the
  syntax (#625).
- **A scenario registered with `register_scenario_builder()`** is not checked
  at all.

## Checking the framework itself

The library check runs ty (and mypy's two codes) on every module of the
framework, but the code protoc generated from the vendored `.proto` files, with
`typecheck/ty_library.toml`, and gives the framework's classes the class rules
and the syntactic passes:

```bash
uv run scenario-check --library                                   # every module
uv run scenario-check --library autoware_carla_scenario.kinematics.vector
```

The whole package takes some 15-30 seconds. `test_typecheck_ty.py` runs it, so
a change that adds a diagnostic fails the tests. A name that is no module of
the package fails with exit 1 before anything is checked.
`ty_library.toml` lists the optional imports a module may make that need not
resolve (`rclpy`, the ROS 2 message packages, `ansible_runner`, ...): modules
that import them guard the import and run without them.

A new module needs no entry anywhere: it has to pass. Fix what ty reports; use
`# ty: ignore[<rule>]`, with a comment saying why, only where ty is wrong.

## Upgrading ty

`ty` is pinned to one release in the package's `pyproject.toml`: a new release
may report more. Bump it deliberately, run `uv run scenario-check --library`
and `uv run pytest autoware_carla_scenario/test/carla_scenario/test_typecheck_ty.py`,
and fix what the new version reports in the same change.
