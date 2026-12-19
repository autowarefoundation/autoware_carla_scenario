"""The Scenario Editor's preview stands a stub in for matplotlib (#3683).

``web_editor/app/src/preview/python/matplotlib_stub.py`` is installed as
``matplotlib`` in the browser, where the bundle leaves matplotlib out:
pyxodr imports it for plotting only.  These tests load the stub under another
name, so they run beside a real matplotlib, and check that pyxodr's uses of
it at import time work and that drawing fails with a message.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

_STUB = (
    Path(__file__).resolve().parents[3]
    / "web_editor"
    / "app"
    / "src"
    / "preview"
    / "python"
    / "matplotlib_stub.py"
)
_NAME = "acs_matplotlib_stub_under_test"


@pytest.fixture
def stub() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location(_NAME, _STUB)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_NAME] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == _NAME]:
            del sys.modules[name]


def test_the_submodules_pyxodr_imports_are_importable(stub: ModuleType) -> None:
    for sub in ("pyplot", "patches", "text"):
        module = importlib.import_module(f"{_NAME}.{sub}")
        assert getattr(stub, sub) is module


def test_names_serve_as_annotations_and_base_classes(stub: ModuleType) -> None:
    plt = importlib.import_module(f"{_NAME}.pyplot")
    mtext = importlib.import_module(f"{_NAME}.text")
    assert plt.Axes is plt.Axes  # one class per name, as annotations expect

    text_class: type = mtext.Text
    # A subclass, as pyxodr's utils/curved_text.py makes.
    curved_text = type("CurvedText", (text_class,), {})
    assert issubclass(curved_text, text_class)


def test_drawing_fails_saying_why(stub: ModuleType) -> None:
    plt = importlib.import_module(f"{_NAME}.pyplot")
    with pytest.raises(RuntimeError, match="matplotlib is not installed"):
        plt.figure(figsize=(20, 20))
    with pytest.raises(AttributeError):
        plt.__wrapped__  # noqa: B018 -- a dunder is not a matplotlib name
