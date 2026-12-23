"""Fixtures for tests/core. Plain helpers live in ``tests/core/_helpers.py``."""

from __future__ import annotations

import sys

import pytest

import statebench.tasks
from tests.core._helpers import FAKE_TASK, write_fake_task


@pytest.fixture
def fake_tasks_dir(tmp_path):
    """A folder with spaces holding the fake task, registered on ``statebench.tasks`` for this test only."""
    d = tmp_path / "fake tasks"
    write_fake_task(d)
    statebench.tasks.__path__.append(str(d))
    try:
        yield d
    finally:
        statebench.tasks.__path__.remove(str(d))
        for name in [m for m in sys.modules if m.startswith(f"statebench.tasks.{FAKE_TASK}")]:
            del sys.modules[name]
