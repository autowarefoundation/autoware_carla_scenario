import os
import pytest

os.chdir(os.environ["PYTEST_CWD"])
for k, v in [kv.split("=", 1) for kv in os.environ.get("PYENV", "").split() if kv]:
    os.environ[k] = v
rc = pytest.main(["-q", "-p", "no:cacheprovider", *os.environ["PYTEST_ARGS"].split()])
print("pytest exit", rc)
