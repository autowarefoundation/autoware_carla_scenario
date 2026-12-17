import os
import sys
import pytest

os.chdir("/openodd")
sys.argv = ["pytest"]
rc = pytest.main(
    [
        "-q",
        "-p",
        "no:cacheprovider",
        "tests",
        *os.environ.get("PYTEST_ARGS", "").split(),
    ]
)
print("pytest exit", rc)
