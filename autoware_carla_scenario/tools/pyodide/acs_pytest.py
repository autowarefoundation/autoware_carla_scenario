import os
import sys
import pytest
import time

sys.path.insert(0, "/stubs")
os.chdir("/repo")
t = time.perf_counter()
rc = pytest.main(
    [
        "-o",
        "addopts=",
        "-p",
        "no:cacheprovider",
        "-v",
        "-m",
        "not slow and not integration",
        "-rfE",
        *os.environ["PYTEST_ARGS"].split(),
    ]
)
print("pytest exit", rc, "in %.0fs" % (time.perf_counter() - t))
