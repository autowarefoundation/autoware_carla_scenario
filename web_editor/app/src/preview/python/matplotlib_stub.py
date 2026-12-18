"""matplotlib, as far as the preview needs it: names, and nothing to draw.

pyxodr, which the framework reads OpenDRIVE maps with, imports
``matplotlib.pyplot`` (and ``patches`` and ``text``) at the top of its road
modules, for its ``plot*`` methods and their ``plt.Axes`` annotations.  The
preview never plots, so the bundle leaves matplotlib and its dependency
closure out (about 9 MB: web_editor/pyodide/bundle.py, ``EXCLUDED``) and the
worker installs this module as ``matplotlib`` when no ``matplotlib`` is
importable (boot.py).

Every name these modules are asked for is a class that cannot be used:
subclassing it or naming it in an annotation works, and creating one or
calling it raises, so a run that does plot fails with a message saying why.
"""

from __future__ import annotations

import sys
import types
from typing import Any, NoReturn

__version__ = "0.0.0+acs-preview-stub"

#: The submodules pyxodr imports.
SUBMODULES = ("pyplot", "patches", "text")


def _unavailable(qualname: str) -> NoReturn:
    raise RuntimeError(
        f"{qualname}: matplotlib is not installed in the Scenario Editor's "
        "preview (nothing in a preview run plots)"
    )


class _Unavailable:
    """A matplotlib name: usable as a base class or an annotation only."""

    _qualname = "matplotlib"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _unavailable(type(self)._qualname)


def _name(module: str, attr: str) -> type:
    qualname = f"{module}.{attr}"
    return type(attr, (_Unavailable,), {"_qualname": qualname, "__module__": module})


def _module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    cache: dict[str, type] = {}

    def __getattr__(attr: str) -> type:
        if attr.startswith("__"):
            raise AttributeError(attr)
        if attr not in cache:
            cache[attr] = _name(name, attr)
        return cache[attr]

    module.__getattr__ = __getattr__  # type: ignore[method-assign]
    return module


for _sub in SUBMODULES:
    _full = f"{__name__}.{_sub}"
    sys.modules[_full] = _module(_full)
    globals()[_sub] = sys.modules[_full]
