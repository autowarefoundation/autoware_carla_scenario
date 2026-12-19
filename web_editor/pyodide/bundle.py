# /// script
# requires-python = ">=3.12"
# dependencies = ["packaging>=24"]
# ///
"""Assemble the wheels the Scenario Editor's preview installs in Pyodide.

The preview (web_editor/DESIGN.md, "Preview: the framework itself, on
Pyodide") runs ``autoware_carla_scenario`` in a Web Worker on Pyodide.  This
script writes everything that worker loads into one directory, served as
``<site>/editor/wheels/``:

- Pyodide's core (``pyodide.mjs``, ``pyodide.asm.mjs``, ``pyodide.asm.wasm``,
  ``python_stdlib.zip``), from the Pyodide release;
- every wheel of the run's dependency closure, from three sources, first
  match wins:

  1. the local wheels (``--wheels DIR``, repeatable): the framework's own
     wheel, ``stl_driver``'s Pyodide wheel, and any Pyodide wheel PyPI
     does not have for the version the framework asks for;
     ``typesafe_carla`` (1.2.0 on: built as ue58-dev, the client a
     native run on mini-carla uses), ``openodd_py`` (0.49.0 on),
     ``simple_lanelet2`` (1.5.0 on) and ``autoware_carla_scenario_rerun``
     (0.4.0 on) come from PyPI;
  2. Pyodide's own packages (numpy, pydantic, lxml, scipy, ...), from the
     same release, checked against its ``pyodide-lock.json``;
  3. PyPI: a pure-Python wheel, a wheel built for this Pyodide ABI, or --
     for a pure-Python project published as an sdist only (``PURE_SDISTS``)
     -- the wheel ``uv build`` makes of it.  Pinned by ``pins.json`` beside this script
     (version, file and SHA-256), so a bundle is rebuilt from the same files:
     a pinned project is the file its pin names, checked against the pin's
     SHA-256 (and against the index's, which must agree), and a pin the
     index no longer lists, or a requirement the pinned version does not
     meet, stops the run; ``--update`` resolves the newest versions again
     and rewrites it;

- ``pyodide-lock.json``: Pyodide's lock format, listing only these wheels,
  with each one's dependencies as the closure resolved them.  The worker
  passes it to ``loadPyodide`` and installs with ``loadPackage``: no
  request leaves the site, and no micropip;
- ``bundle.json``: what the worker installs (``roots``), and where each
  wheel came from.

With ``--remote`` the bundle copies only the wheels nothing else serves (the
local ones, and a wheel built from an sdist): the lock names every other
wheel by the URL it is published at -- PyPI's for a pinned wheel, Pyodide's
CDN (``PYODIDE_CDN``) for Pyodide's own packages -- and ``bundle.json``'s
``index_url`` names the CDN as where Pyodide's core loads from.  The files
are still downloaded and checked against their SHA-256 here, and Pyodide
checks each against the lock's SHA-256 as it installs it.  A site serving
several versions of the editor then holds Pyodide and PyPI's wheels once per
version no more (#3675); the preview needs both hosts to be reachable.

Usage (from the repository root)::

    uv run web_editor/pyodide/bundle.py \\
        --wheels DIR [--wheels DIR ...] -o OUT [--pyodide-dist DIR] \\
        [--require SPEC ...] [--update]

Without ``--pyodide-dist`` the Pyodide release
(``pyodide-<version>.tar.bz2``, about 340 MB) is downloaded from GitHub into
``~/.cache/acs-pyodide-bundle`` once and checked against its SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from email.parser import Parser
from pathlib import Path

from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import parse_tag
from packaging.utils import (
    InvalidWheelFilename,
    canonicalize_name,
    parse_sdist_filename,
    parse_wheel_filename,
)
from packaging.version import InvalidVersion, Version

HERE = Path(__file__).resolve().parent

#: The Pyodide release the preview runs on, and its archive's SHA-256.
PYODIDE_VERSION = "314.0.8"
PYODIDE_ARCHIVE_SHA256 = (
    "ce4ac9b450c22b1cee278ddda7c12ee5b83acb1f967d0675fff189be6739e574"
)
PYODIDE_RELEASE = (
    f"https://github.com/pyodide/pyodide/releases/download/{PYODIDE_VERSION}"
)
#: Where Pyodide's CDN serves the same release's core and packages
#: (``--remote``): the files of the release archive, with CORS headers.
PYODIDE_CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"

#: Pyodide's core: what ``loadPyodide`` fetches before any package.
CORE_FILES = (
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "package.json",
)

#: What the worker installs; the rest is their dependency closure.
#:
#: ``typesafe-carla`` is not among the framework's dependencies on Pyodide
#: (its requirement is marked for Linux): it is the CARLA client *and* the
#: in-process simulator, so the bundle names it.  ``stl-driver`` is the ego's
#: policy and ``autoware-carla-scenario-rerun`` writes the recording; both
#: are extras or other projects to the framework.
ROOTS = (
    "autoware-carla-scenario",
    "typesafe-carla",
    "stl-driver",
    "autoware-carla-scenario-rerun",
)

#: Requirements left out of the closure, and why: a dependency no preview
#: run imports, or one the worker stands a stub in for (boot.py).  Leaving
#: one out leaves out what only it needs.  (grpcio, which
#: carla-driver-interface needs for its gRPC transport, carries the marker
#: ``sys_platform != 'emscripten'`` since 2.9.0.)  CI's ``preview`` job runs
#: the starter with this bundle and compares it with a native run.
EXCLUDED: dict[str, str] = {
    "z3-solver": "the sweeper's constraint solver: a preview runs one "
    "concrete document, and never imports it",
    "pytest": "the framework's pytest fixtures: never imported by a run",
    "matplotlib": "pyxodr's plotting only: the worker stands "
    "matplotlib_stub.py in for it",
}

#: Projects whose PyPI release is an sdist only, known to be pure Python:
#: the bundle builds their wheel with ``uv build``.  Any other project needs
#: a wheel (PyPI's, Pyodide's or a local one).
PURE_SDISTS = {"antlr4-python3-runtime"}

PYPI_SIMPLE = "https://pypi.org/simple"


def _cache_dir() -> Path:
    """Where downloads are kept: ``$XDG_CACHE_HOME`` or ``~/.cache``."""
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "acs-pyodide-bundle"


CACHE = _cache_dir()


# -- the target --------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    """The interpreter the wheels are for: Pyodide's, from its lock."""

    python: str  # "3.14.2"
    abi: str  # "2026_0"
    emscripten: str  # "5.0.3"

    @property
    def platforms(self) -> frozenset[str]:
        # Pyodide 314 tags its wheels pyemscripten_<abi>; builds of some
        # tools still write pyodide_<abi> for the same ABI.
        return frozenset(
            {f"pyemscripten_{self.abi}_wasm32", f"pyodide_{self.abi}_wasm32"}
        )

    @property
    def markers(self) -> dict[str, str]:
        major_minor = ".".join(self.python.split(".")[:2])
        return {
            "implementation_name": "cpython",
            "implementation_version": self.python,
            "os_name": "posix",
            "platform_machine": "wasm32",
            "platform_python_implementation": "CPython",
            "platform_release": self.emscripten,
            "platform_system": "Emscripten",
            "platform_version": "",
            "python_full_version": self.python,
            "python_version": major_minor,
            "sys_platform": "emscripten",
        }

    def wheel_fits(self, filename: str) -> bool:
        """Whether the wheel *filename* installs on this interpreter."""
        try:
            _, _, _, tags = parse_wheel_filename(filename)
        except InvalidWheelFilename:
            return False
        minor = int(self.python.split(".")[1])
        for tag in tags:
            if tag.platform != "any" and tag.platform not in self.platforms:
                continue
            interp = tag.interpreter
            if interp in ("py3", "py2.py3") or re.fullmatch(r"py3\d*", interp):
                ok_interp = True
            elif m := re.fullmatch(r"cp3(\d+)", interp):
                ok_interp = int(m.group(1)) <= minor
            else:
                ok_interp = False
            if not ok_interp:
                continue
            if tag.abi == "none" or tag.abi == "abi3":
                return True
            if tag.abi == f"cp3{minor}" and interp == f"cp3{minor}":
                return True
        return False


def _expand_tags(filename: str) -> None:
    """Fail early on a wheel name ``packaging`` cannot read."""
    parse_tag(filename.removesuffix(".whl").split("-", 2)[-1])


# -- candidates ---------------------------------------------------------------


@dataclass
class Candidate:
    """One wheel that can satisfy a project."""

    name: str  # canonical
    version: Version
    filename: str
    source: str  # "local", "pyodide" or "pypi"
    path: Path | None = None  # a local file, once there is one
    url: str | None = None
    sha256: str | None = None
    sdist: bool = False  # a PyPI sdist, built into a wheel when chosen
    requires: list[str] | None = None  # Requires-Dist, once read


def _wheel_metadata(path: Path) -> list[str]:
    """The ``Requires-Dist`` lines of the wheel at *path*."""
    with zipfile.ZipFile(path) as zf:
        name = next(
            n
            for n in zf.namelist()
            if n.count("/") == 1 and n.endswith(".dist-info/METADATA")
        )
        message = Parser().parsestr(zf.read(name).decode("utf-8"))
    return message.get_all("Requires-Dist") or []


def _framework_holds(local: dict[str, list[Candidate]]) -> list[Requirement]:
    """What the framework's own wheel asks of the roots it does not require
    on emscripten: the ``rerun`` extra's converter, whose minor version
    follows the trajectory log's format (a newer one may not read this
    framework's logs)."""
    held: list[Requirement] = []
    for cand in local.get("autoware-carla-scenario", []):
        assert cand.path is not None
        for line in _wheel_metadata(cand.path):
            req = Requirement(line)
            if (
                canonicalize_name(req.name) in {canonicalize_name(r) for r in ROOTS}
                and req.marker is not None
                and req.marker.evaluate({"extra": "rerun"})
                and not req.marker.evaluate({"extra": ""})
            ):
                held.append(Requirement(f"{req.name}{req.specifier}"))
    return held


def _wheel_imports(path: Path) -> list[str]:
    """The top-level importable names of the wheel at *path*."""
    names: set[str] = set()
    with zipfile.ZipFile(path) as zf:
        for n in zf.namelist():
            top = n.split("/", 1)[0]
            if top.endswith((".dist-info", ".data")):
                continue
            if "/" in n:
                names.add(top)
            elif n.endswith(".py"):
                names.add(n[:-3])
            elif n.endswith(".so"):
                names.add(n.split(".", 1)[0])
    return sorted(n for n in names if n.isidentifier())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _get(url: str, accept: str | None = None) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "acs-bundle"})
    if accept:
        request.add_header("Accept", accept)
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _url_file(url: str) -> str:
    """The file name *url* names (a pin's ``file``)."""
    return Path(urllib.parse.urlsplit(url).path).name


def _download(url: str, sha256: str | None, dest: Path) -> Path:
    """*url* into *dest* (cached), checked against *sha256* when given."""
    if dest.exists() and (sha256 is None or _sha256(dest) == sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(_get(url))
    if sha256 is not None and _sha256(tmp) != sha256:
        tmp.unlink()
        raise SystemExit(f"{url}: SHA-256 mismatch (expected {sha256})")
    tmp.replace(dest)
    return dest


class PyPI:
    """PyPI's Simple API (JSON), restricted to what installs on the target."""

    def __init__(self, target: Target) -> None:
        self.target = target
        self._cache: dict[str, list[Candidate]] = {}
        self._files: dict[str, list[Candidate]] = {}

    def files(self, name: str) -> list[Candidate]:
        """Every file of *name* that installs on the target (or, an sdist,
        may be built for it), in the index's order."""
        self.candidates(name)
        return self._files[name]

    def candidates(self, name: str) -> list[Candidate]:
        """One file per version: the first wheel that fits, else the sdist."""
        if name in self._cache:
            return self._cache[name]
        try:
            raw = _get(
                f"{PYPI_SIMPLE}/{name}/",
                accept="application/vnd.pypi.simple.v1+json",
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                self._cache[name] = []
                self._files[name] = []
                return []
            raise
        files: list[Candidate] = []
        wheels: dict[Version, Candidate] = {}
        sdists: dict[Version, Candidate] = {}
        for f in json.loads(raw)["files"]:
            if f.get("yanked"):
                continue
            fn, url, sha = f["filename"], f["url"], f["hashes"].get("sha256")
            try:
                if fn.endswith(".whl"):
                    if not self.target.wheel_fits(fn):
                        continue
                    _, version, _, _ = parse_wheel_filename(fn)
                    cand = Candidate(name, version, fn, "pypi", url=url, sha256=sha)
                    wheels.setdefault(version, cand)
                elif fn.endswith(".tar.gz"):
                    _, version = parse_sdist_filename(fn)
                    cand = Candidate(
                        name, version, fn, "pypi", url=url, sha256=sha, sdist=True
                    )
                    sdists.setdefault(version, cand)
                else:
                    continue
            except (InvalidWheelFilename, InvalidVersion, ValueError):
                continue
            files.append(cand)
        # A wheel when there is one; an sdist only for a version without.
        found = list(wheels.values()) + [
            c for v, c in sdists.items() if v not in wheels
        ]
        self._cache[name] = found
        self._files[name] = files
        return found


# -- the resolver --------------------------------------------------------------


@dataclass
class Resolution:
    chosen: dict[str, Candidate] = field(default_factory=dict)
    depends: dict[str, set[str]] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)


class Resolver:
    """A small resolver: the newest version meeting every requirement met so
    far, sources in priority order.  The closure here has no conflicts a
    backtracking resolver would be needed for; one that appeared would be
    reported, not solved."""

    def __init__(
        self,
        target: Target,
        local: dict[str, list[Candidate]],
        pyodide: dict[str, Candidate],
        pypi: PyPI,
        pins: dict[str, dict[str, str]],
        update: bool,
        workdir: Path,
    ) -> None:
        self.target = target
        self.local = local
        self.pyodide = pyodide
        self.pypi = pypi
        self.pins = pins
        self.update = update
        self.workdir = workdir

    def _options(self, name: str) -> Iterator[list[Candidate]]:
        if name in self.local:
            yield self.local[name]
        if name in self.pyodide:
            yield [self.pyodide[name]]
        if not self.update and name in self.pins:
            yield [self._pinned(name)]
        else:
            yield self.pypi.candidates(name)

    def _pinned(self, name: str) -> Candidate:
        """The file ``pins.json`` pins *name* to, with the pin's SHA-256.

        Not the newest file of the pinned version, nor checked against the
        index's hash only: a pin names one file, and a bundle is rebuilt from
        that file or not at all.
        """
        pin = self.pins[name]
        what = f"pins.json pins {name} {pin.get('version', '?')}"
        file, sha256 = pin.get("file"), pin.get("sha256")
        if not file or not sha256 or not pin.get("version"):
            raise SystemExit(
                f"{what}, but its pin lacks a version, file or SHA-256: "
                "run with --update to pin it again"
            )
        found = [c for c in self.pypi.files(name) if _url_file(c.url or "") == file]
        if not found:
            raise SystemExit(
                f"{what} as {file}, which PyPI does not list for Pyodide "
                f"{PYODIDE_VERSION} (yanked, deleted or not for this ABI): "
                "run with --update to pin it again"
            )
        cand = found[0]
        if str(cand.version) != pin["version"]:
            raise SystemExit(
                f"{what} as {file}, which is version {cand.version}: "
                "run with --update to pin it again"
            )
        if cand.sha256 is not None and cand.sha256 != sha256:
            raise SystemExit(
                f"{what} as {file} with SHA-256 {sha256}, but PyPI lists "
                f"{cand.sha256} for it"
            )
        return replace(cand, sha256=sha256)

    def _pick(self, name: str, spec: SpecifierSet) -> Candidate:
        tried: list[str] = []
        for group in self._options(name):
            fits = [c for c in group if spec.contains(c.version, prereleases=True)]
            fits = [
                c for c in fits if not c.version.is_prerelease or spec.prereleases
            ] or fits
            # A wheel of an older version before an sdist of a newer one:
            # an sdist is built only where no wheel fits at all.
            fits = [c for c in fits if not c.sdist] or fits
            # An sdist is built only for a project known to be pure Python:
            # building one with native code takes long and makes no wheel
            # Pyodide can load.
            fits = [c for c in fits if not c.sdist or name in PURE_SDISTS]
            if fits:
                return max(fits, key=lambda c: c.version)
            tried += [
                f"{c.source} {c.version}{' (sdist)' if c.sdist else ''}" for c in group
            ]
        if not self.update and name in self.pins:
            # A pin is not overridden: a requirement it does not meet (an
            # exact --require among them) asks for the pins to be updated.
            raise SystemExit(
                f"pins.json pins {name} {self.pins[name]['version']}, which does "
                f"not meet {name}{spec} (found: {', '.join(tried) or 'none'}): "
                "run with --update to pin the version it allows"
            )
        raise SystemExit(
            f"no wheel of {name}{spec} for Pyodide {PYODIDE_VERSION} "
            f"(found: {', '.join(tried) or 'none'})"
        )

    def _requires(self, cand: Candidate) -> list[str]:
        if cand.requires is None:
            cand.path = self.fetch(cand)
            cand.requires = _wheel_metadata(cand.path)
        return cand.requires

    def fetch(self, cand: Candidate) -> Path:
        """A local wheel file for *cand*, downloading or building it."""
        if cand.path is not None:
            return cand.path
        assert cand.url is not None
        dest = CACHE / "pypi" / cand.filename
        _download(cand.url, cand.sha256, dest)
        if cand.sha256 is None:
            # An index that lists no hash: the pin --update writes records
            # the file's own.
            cand.sha256 = _sha256(dest)
        if not cand.sdist:
            return dest
        built = self.workdir / "built" / cand.name
        if built.exists():
            shutil.rmtree(built)
        subprocess.run(
            ["uv", "build", "--wheel", "--quiet", "-o", str(built), str(dest)],
            check=True,
        )
        (wheel,) = built.glob("*.whl")
        if not self.target.wheel_fits(wheel.name) or "-none-any" not in wheel.name:
            raise SystemExit(
                f"{cand.filename} builds {wheel.name}, which is not pure Python: "
                "build it for Pyodide and pass it with --wheels"
            )
        cand.filename = wheel.name
        return wheel

    def resolve(
        self, roots: Iterable[str], held: Iterable[Requirement] = ()
    ) -> Resolution:
        """The closure of *roots*, each package of it meeting *held* too."""
        res = Resolution()
        specs: dict[str, SpecifierSet] = {}
        for r in held:
            name = canonicalize_name(r.name)
            specs[name] = specs.get(name, SpecifierSet()) & r.specifier
        queue: list[tuple[str, Requirement]] = [("", Requirement(r)) for r in roots]
        while queue:
            parent, req = queue.pop(0)
            name = canonicalize_name(req.name)
            if req.marker is not None and not req.marker.evaluate(
                {**self.target.markers, "extra": ""}
            ):
                continue
            if name in EXCLUDED:
                res.skipped[name] = EXCLUDED[name]
                continue
            if parent:
                res.depends.setdefault(parent, set()).add(name)
            spec = specs.get(name, SpecifierSet()) & req.specifier
            specs[name] = spec
            current = res.chosen.get(name)
            if current is not None and spec.contains(current.version, prereleases=True):
                continue
            if current is not None:
                print(
                    f"  {name}: {current.version} does not meet {spec}, choosing again",
                    file=sys.stderr,
                )
            cand = self._pick(name, spec)
            res.chosen[name] = cand
            res.depends.setdefault(name, set())
            print(f"  {name} {cand.version} ({cand.source})", file=sys.stderr)
            for line in self._requires(cand):
                dep = Requirement(line)
                if dep.marker is not None:
                    # Requirements of an extra are not followed: no root
                    # asks for an extra.
                    env = {**self.target.markers, "extra": ""}
                    if not Marker(str(dep.marker)).evaluate(env):
                        continue
                queue.append((name, dep))
        return res


# -- sources -------------------------------------------------------------------


def _local_wheels(dirs: list[Path], target: Target) -> dict[str, list[Candidate]]:
    found: dict[str, list[Candidate]] = {}
    for d in dirs:
        for path in sorted(d.glob("*.whl")):
            if not target.wheel_fits(path.name):
                print(f"  skipping {path.name}: not for this Pyodide", file=sys.stderr)
                continue
            _expand_tags(path.name)
            name, version, _, _ = parse_wheel_filename(path.name)
            found.setdefault(canonicalize_name(name), []).append(
                Candidate(
                    canonicalize_name(name), version, path.name, "local", path=path
                )
            )
    return found


def _pyodide_dist(given: Path | None) -> Path:
    """An unpacked Pyodide distribution: *given*, or the release, cached."""
    if given is not None:
        return given
    root = CACHE / f"pyodide-{PYODIDE_VERSION}"
    if (root / "pyodide" / "pyodide-lock.json").exists():
        return root / "pyodide"
    archive = _download(
        f"{PYODIDE_RELEASE}/pyodide-{PYODIDE_VERSION}.tar.bz2",
        PYODIDE_ARCHIVE_SHA256,
        CACHE / f"pyodide-{PYODIDE_VERSION}.tar.bz2",
    )
    tmp = Path(tempfile.mkdtemp(dir=CACHE))
    with tarfile.open(archive) as tar:
        tar.extractall(tmp, filter="data")
    if root.exists():
        shutil.rmtree(root)
    tmp.replace(root)
    return root / "pyodide"


def _pyodide_packages(dist: Path) -> tuple[Target, dict[str, Candidate], dict]:
    lock = json.loads((dist / "pyodide-lock.json").read_text())
    info = lock["info"]
    if not info["platform"].startswith("emscripten_"):
        raise SystemExit(f"{dist}: not a Pyodide distribution")
    target = Target(
        python=info["python"],
        abi=info["abi_version"],
        emscripten=info["platform"].removeprefix("emscripten_").replace("_", "."),
    )
    packages: dict[str, Candidate] = {}
    for entry in lock["packages"].values():
        if entry.get("package_type", "package") != "package":
            continue
        if not entry["file_name"].endswith(".whl"):
            continue
        name = canonicalize_name(entry["name"])
        packages[name] = Candidate(
            name,
            Version(entry["version"]),
            entry["file_name"],
            "pyodide",
            path=dist / entry["file_name"],
            sha256=entry["sha256"],
        )
        packages[name].requires = []  # its dependencies are the lock's
    return target, packages, lock


# -- the output ----------------------------------------------------------------


def _remote_url(cand: Candidate) -> str | None:
    """Where *cand*'s wheel is published, for a ``--remote`` bundle's lock;
    ``None`` for a wheel only the bundle has (a local one, or one built from
    an sdist)."""
    if cand.source == "pyodide":
        return PYODIDE_CDN + cand.filename
    if cand.source == "pypi" and not cand.sdist and cand.url:
        return cand.url
    return None


def _place(cand: Candidate, path: Path, out: Path, remote: bool) -> str:
    """The lock's ``file_name`` for *cand* (whose wheel is at *path*): its
    published URL in a ``--remote`` bundle, else the copy put in *out*."""
    url = _remote_url(cand) if remote else None
    if url is not None:
        return url
    shutil.copy2(path, out / cand.filename)
    return cand.filename


def _lock_entry(
    cand: Candidate, path: Path, depends: Iterable[str], file_name: str
) -> dict:
    return {
        "name": cand.name,
        "version": str(cand.version),
        "file_name": file_name,
        "install_dir": "site",
        "sha256": _sha256(path),
        "package_type": "package",
        "imports": _wheel_imports(path),
        "depends": sorted(depends),
        "unvendored_tests": False,
    }


def _check_output(
    out: Path, wheels: list[Path], pyodide_dist: Path | None, pins: Path
) -> None:
    """Refuse an output the bundle cannot empty without deleting its inputs.

    The bundle empties its output first (``shutil.rmtree``), before it copies
    Pyodide's core and packages out of ``--pyodide-dist``, reads the cache or
    writes the pins.  So the output must not be, or hold: a ``--wheels``
    directory, ``--pyodide-dist``, ``--pins``, this script's own directory
    (``pins.json`` is only rewritten with ``--update``), the download cache
    or the home directory.  Nor may it lie inside ``--pyodide-dist`` or the
    cache, whose whole tree the bundle reads (a ``--wheels`` directory is
    only read at its top, and the default output is beside this script).
    A symbolic link, or anything else that is not a directory, is refused
    too: ``rmtree`` would fail on it, but only after the download.
    """
    if out.is_symlink():
        raise SystemExit(
            f"the output {out} is a symbolic link: name the directory it points "
            "to (the bundle empties its output first)"
        )
    if out.exists() and not out.is_dir():
        raise SystemExit(
            f"the output {out} is not a directory (the bundle empties its "
            "output first, and writes a directory)"
        )
    root = out.resolve()
    held: list[tuple[str, Path]] = [("--wheels directory", d) for d in wheels]
    held += [("--pins file", pins), ("directory of bundle.py", HERE)]
    inside: list[tuple[str, Path]] = [("download cache", CACHE)]
    if pyodide_dist is not None:
        inside.append(("--pyodide-dist directory", pyodide_dist))
    home = Path.home().resolve()
    if home == root or root in home.parents:
        raise SystemExit(
            f"the output {out} holds the home directory {Path.home()}: "
            "the bundle empties its output first, which would delete it"
        )
    for what, path in held + inside:
        resolved = path.resolve()
        if resolved == root or root in resolved.parents:
            raise SystemExit(
                f"the output {out} holds the {what} {path}: "
                "writing the bundle there would delete its inputs first"
            )
    for what, path in inside:
        if path.resolve() in root.parents:
            raise SystemExit(
                f"the output {out} lies inside the {what} {path}: "
                "writing the bundle there would delete its inputs first"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--wheels",
        type=Path,
        action="append",
        default=[],
        help="a directory of local wheels (repeatable): the framework's, "
        "stl_driver's and the Pyodide builds of its native dependencies",
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--pyodide-dist",
        type=Path,
        help="an unpacked Pyodide distribution (default: download the release)",
    )
    parser.add_argument(
        "--pins",
        type=Path,
        default=HERE / "pins.json",
        help="the PyPI pins (default: pins.json beside this script)",
    )
    parser.add_argument(
        "--require",
        action="append",
        default=[],
        metavar="SPEC",
        help="hold a package of the closure to SPEC (repeatable), e.g. "
        "typesafe-carla==1.5.0 to match a native run's",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="copy only the wheels nothing else serves: name PyPI's and "
        "Pyodide's CDN's by URL, and load Pyodide's core from the CDN",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="resolve the newest PyPI versions again and rewrite the pins",
    )
    args = parser.parse_args(argv)
    # Before anything is downloaded, read or deleted.
    _check_output(args.output, args.wheels, args.pyodide_dist, args.pins)

    dist = _pyodide_dist(args.pyodide_dist)
    target, pyodide, pyodide_lock = _pyodide_packages(dist)
    pins = json.loads(args.pins.read_text()) if args.pins.exists() else {}
    local = _local_wheels(args.wheels, target)

    out: Path = args.output
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        resolver = Resolver(
            target, local, pyodide, PyPI(target), pins, args.update, Path(work)
        )
        print(f"Resolving for Pyodide {PYODIDE_VERSION} ({target})", file=sys.stderr)
        held = _framework_holds(local) + [Requirement(r) for r in args.require]
        res = resolver.resolve(ROOTS, held)

        # Pyodide's lock by canonical name: its keys and its `depends`
        # spell names as each project does.
        plock = {
            canonicalize_name(e["name"]): e for e in pyodide_lock["packages"].values()
        }
        packages: dict[str, dict] = {}
        sources: dict[str, dict[str, str]] = {}
        new_pins: dict[str, dict[str, str]] = {}
        for name, cand in sorted(res.chosen.items()):
            path = resolver.fetch(cand)
            if cand.source == "pyodide" and _sha256(path) != cand.sha256:
                raise SystemExit(f"{path}: not the file Pyodide's lock lists")
            file_name = _place(cand, path, out, args.remote)
            depends = res.depends.get(name, set())
            if cand.source == "pyodide":
                # Pyodide's lock knows the shared libraries a wheel needs.
                depends = {canonicalize_name(d) for d in plock[name]["depends"]}
                depends -= EXCLUDED.keys()
            packages[name] = _lock_entry(cand, path, depends, file_name)
            sources[name] = {"version": str(cand.version), "source": cand.source}
            if cand.source == "pypi":
                new_pins[name] = {
                    "version": str(cand.version),
                    "file": _url_file(cand.url or ""),
                    "sha256": cand.sha256 or "",
                }
        # Pyodide's packages may depend on packages (and shared libraries)
        # the closure did not reach through Requires-Dist.
        todo = [n for n, s in sources.items() if s["source"] == "pyodide"]
        while todo:
            for dep in plock[todo.pop()]["depends"]:
                dname = canonicalize_name(dep)
                if dname in packages or dname in EXCLUDED:
                    continue
                entry = dict(plock[dname])
                if args.remote:
                    entry["file_name"] = PYODIDE_CDN + entry["file_name"]
                else:
                    shutil.copy2(dist / entry["file_name"], out / entry["file_name"])
                entry["name"] = dname
                entry["depends"] = sorted(
                    canonicalize_name(d)
                    for d in entry["depends"]
                    if canonicalize_name(d) not in EXCLUDED
                )
                packages[dname] = entry
                sources[dname] = {"version": entry["version"], "source": "pyodide"}
                todo.append(dname)

    if not args.remote:
        for name in CORE_FILES:
            shutil.copy2(dist / name, out / name)
    lock = {"info": pyodide_lock["info"], "packages": packages}
    (out / "pyodide-lock.json").write_text(
        json.dumps(lock, indent=1, sort_keys=True) + "\n"
    )
    bundle = {
        "pyodide": PYODIDE_VERSION,
        "roots": [canonicalize_name(r) for r in ROOTS],
        "packages": sources,
        "skipped": res.skipped,
    }
    if args.remote:
        # Pyodide's core, from the CDN serving its packages.
        bundle["index_url"] = PYODIDE_CDN
    (out / "bundle.json").write_text(
        json.dumps(bundle, indent=1, sort_keys=True) + "\n"
    )
    if args.update or not args.pins.exists():
        args.pins.write_text(json.dumps(new_pins, indent=1, sort_keys=True) + "\n")
    elif new_pins.keys() != pins.keys():
        # A version --require names exactly is pinned by it (CI holds the
        # native run's versions).
        exact = {
            canonicalize_name(r.name)
            for r in map(Requirement, args.require)
            if any(sp.operator in {"==", "==="} for sp in r.specifier)
        }
        unpinned = sorted(set(new_pins) - set(pins) - exact)
        if unpinned:
            raise SystemExit(
                f"{args.pins} pins nothing for {', '.join(unpinned)}: run with --update"
            )
    size = sum(p.stat().st_size for p in out.iterdir())
    print(f"{out}: {len(packages)} packages, {size / 2**20:.1f} MiB", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
