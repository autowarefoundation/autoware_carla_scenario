"""Records what a Python process a test started executes and reads.

pytest-testmon sees the test's own process only.  While the nightly run
records (``select_tests.py``), a ``.pth`` file in the environment's
site-packages runs :func:`start` in every Python process started there, and
the variable :data:`PROCESS_ENV`, which a test's processes inherit, says where
to write and for which test.  Without the variable it does nothing.

A process announces itself when it first opens a file of the repository, to run
it or to read it (``<name>.started``), and writes what it recorded when it ends
(``<name>.json``).  One killed in between leaves no second file, and its test then runs on every pull request, as does one that
starts a process that cannot be recorded (:func:`unrecorded`).

The functions are those the standard library's profiler sees called.  testmon's
way, a trace function, changes what some programs do: Hydra takes one for a
debugger and prints its errors in full.

Only the standard library is imported here: the file is run at the start of
every process.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import sysconfig
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

#: The directory a test's processes write to, set while the test runs.
PROCESS_ENV = "AUTOWARE_CARLA_SCENARIO_TEST_PROCESS"

#: Next to those directories: the file that names the repository's root.
ROOT_FILE = "root"

PROCESS_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.exec",
        "os.fork",
        "os.forkpty",
        "os.posix_spawn",
        "os.system",
    }
)

#: Programs that run none of the repository's Python code themselves and read
#: none of its files.  What the shells start inherits the variable.
_PLAIN_PROGRAMS = frozenset(
    {
        "bash",
        "cat",
        "dash",
        "duarouter",
        "echo",
        "env",
        "false",
        "ffmpeg",
        "ffprobe",
        "git",
        "kill",
        "ldconfig",
        "netconvert",
        "netgenerate",
        "ps",
        "sh",
        "sleep",
        "sumo",
        "true",
        "uname",
    }
)
#: ``inspect.CO_OPTIMIZED``, which a function's code has and a body's does not.
_CO_OPTIMIZED = 1
#: Who opens a source file to run it or to show it, not to read it as data.
_SOURCE_READERS = (
    "importlib",
    "linecache",
    "runpy",
    "tokenize",
    "_pytest",
    "testmon",
)


def read_file(event: str, args: tuple[Any, ...], prefix: str) -> str | None:
    """The file or directory under *prefix* an audited *event* reads, if any."""
    if event not in ("open", "os.listdir", "os.scandir"):
        return None
    path = args[0]
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if not isinstance(path, str):
        return None
    if not os.path.isabs(path):
        try:
            path = os.path.join(os.getcwd(), path)
        except FileNotFoundError:  # The test removed its directory.
            return None
    if not path.startswith(prefix):
        return None
    if path.endswith(".py") or event != "open":
        try:
            caller = sys._getframe(2).f_code.co_filename
        except ValueError:  # The interpreter itself, opening the script.
            return None
        if any(reader in caller for reader in _SOURCE_READERS):
            return None
    return os.path.normpath(path)[len(prefix) :]


def _text(value: Any) -> str:
    return os.fsdecode(value) if isinstance(value, (str, bytes, os.PathLike)) else ""


def _is_script(path: str) -> bool:
    try:
        with open(path, "rb") as file:
            return file.read(2) == b"#!"
    except OSError:
        return False


def unrecorded(event: str, args: tuple[Any, ...]) -> str | None:
    """Why the process an audited *event* starts is not recorded, or None."""
    if event in ("os.fork", "os.forkpty"):
        return "a fork"
    if event == "os.system":
        return None  # A shell, with this process's environment.
    if event == "subprocess.Popen":
        program, command, _, environment = args
    else:
        program, command, environment = args
    words: Sequence[Any] = (
        [command] if isinstance(command, (str, bytes, os.PathLike)) else list(command)
    )
    name = _text(program) or _text(words[0] if words else "")
    search = None
    inherits = True
    if isinstance(environment, Mapping):
        variables = {_text(key): _text(value) for key, value in environment.items()}
        inherits = variables.get(PROCESS_ENV) == os.environ.get(PROCESS_ENV)
        search = variables.get("PATH")
    path = shutil.which(name, path=search) or shutil.which(name)
    if path is None:
        return None  # It does not start.
    base = os.path.basename(path)
    if base in _PLAIN_PROGRAMS and (inherits or base not in ("bash", "sh", "env")):
        return None
    if not inherits:
        return f"{base}, without the environment"
    scripts = sysconfig.get_path("scripts")
    if os.path.dirname(os.path.abspath(path)) == scripts and base.startswith("python"):
        options = [_text(word) for word in words[1:]]
        for option in options:
            if not option.startswith("-") or option in ("-c", "-m"):
                break
            if not option.startswith("--") and "S" in option:
                return f"{base} {option}"
        return None
    # A console script of the environment, or a program a test wrote.
    return None if _is_script(path) else base


_started = False


def start() -> None:
    """Record this process, for the test it is of."""
    global _started
    directory = os.environ.get(PROCESS_ENV)
    if _started or not directory or not os.path.isdir(directory):
        return
    _started = True
    import _lsprof  # noqa: PLC0415
    import dis  # noqa: PLC0415
    import threading  # noqa: PLC0415
    from types import CodeType  # noqa: PLC0415

    with open(os.path.join(os.path.dirname(directory), ROOT_FILE)) as file:
        root = file.read()
    prefix = f"{root}{os.sep}"
    name = ""
    reads: set[str] = set()
    missed: set[str] = set()
    profilers: list[_lsprof.Profiler] = []

    def profile(*_: object) -> None:
        """Profile this thread: the profiler replaces this function in it."""
        profiler = _lsprof.Profiler(subcalls=False, builtins=False)
        profilers.append(profiler)
        profiler.enable()

    def announce() -> None:
        nonlocal name
        name = os.path.join(directory, uuid.uuid4().hex)
        with open(f"{name}.started", "w"):
            pass

    def audit(event: str, args: tuple[Any, ...]) -> None:
        if not name and event == "open" and isinstance(args[0], str):
            if args[0].startswith(prefix) and "site-packages" not in args[0]:
                announce()
        if event in PROCESS_EVENTS:
            if event == "os.exec":
                save()  # The process ends here, without its exit handlers.
            if event not in ("os.fork", "os.forkpty") and (
                reason := unrecorded(event, args)
            ):
                missed.add(reason)
        elif file := read_file(event, args, prefix):
            reads.add(file)

    def save() -> None:
        if not name:
            if not (reads or missed):
                return
            announce()
        lines: dict[str, set[int]] = {}
        for profiler in list(profilers):
            for entry in profiler.getstats():
                code = entry.code
                # Functions only: a module's or a class's body also runs the
                # decorators of its functions, lines testmon counts to the
                # function before them.  So does a comprehension or a lambda
                # there; one in a function comes with the function.
                if (
                    isinstance(code, CodeType)
                    and code.co_flags & _CO_OPTIMIZED
                    and not code.co_name.startswith("<")
                    and code.co_filename.startswith(prefix)
                    and "site-packages" not in code.co_filename
                ):
                    lines.setdefault(code.co_filename[len(prefix) :], set()).update(
                        line for _, line in dis.findlinestarts(code) if line
                    )
        record = {
            "lines": {file: sorted(found) for file, found in lines.items()},
            "reads": sorted(reads),
            "unrecorded": sorted(missed),
        }
        try:
            with open(f"{name}.part", "w") as output:
                json.dump(record, output)
            os.replace(f"{name}.part", f"{name}.json")
        except OSError:
            pass  # Announced and not written: the test always runs.

    def exit_at_once(status: int, leave: Callable[[int], Any] = os._exit) -> None:
        save()
        leave(status)

    def forked() -> None:
        if name:
            announce()

    sys.addaudithook(audit)
    os._exit = exit_at_once  # type: ignore[assignment]
    os.register_at_fork(after_in_child=forked)
    import atexit  # noqa: PLC0415

    # Registered first, so run last: after the program's own handlers.
    atexit.register(save)
    threading.setprofile(profile)
    profile()
