import sys

import pytest


def pytest_runtest_setup(item):
    """Tests marked ``linux`` (registered in pyproject.toml) run only on a real Linux kernel."""
    if item.get_closest_marker("linux") is not None and not sys.platform.startswith("linux"):
        pytest.skip("Linux-only (run with `python tools/linux_tests.py`)")
