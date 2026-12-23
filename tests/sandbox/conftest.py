"""Fixtures for the Docker sandbox tests.

- Tests marked ``docker`` are skipped, with the reason, when the Docker daemon can't be reached.
- Every container a test starts carries this session's label ``statebench.test_session=<uuid>`` and the test's own
  ``statebench.run=test-<uuid>``, so parallel sessions never touch each other's containers.
- After each test, anything left with that test's run label is removed (also when the test raised) and the test
  fails; at the end of the session, nothing with this session's label may remain (the session-level check).
"""

from __future__ import annotations

import uuid

import pytest

from statebench.core.types import TaskInstance
from statebench.sandbox import RUN_LABEL
from statebench.sandbox.cleanup import remove_containers
from statebench.sandbox.docker_cli import docker_available
from tests.sandbox._helpers import inst

SESSION_LABEL = "statebench.test_session"
SESSION_ID = uuid.uuid4().hex[:12]

_docker_state: tuple[bool, str] | None = None


def _docker() -> tuple[bool, str]:
    global _docker_state
    if _docker_state is None:
        _docker_state = docker_available()
    return _docker_state


def pytest_collection_modifyitems(config, items):
    docker_items = [i for i in items if i.get_closest_marker("docker")]
    if not docker_items:
        return
    ok, reason = _docker()
    if not ok:
        skip = pytest.mark.skip(reason=f"Docker is not reachable: {reason[:200]}")
        for item in docker_items:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def images():
    from statebench.sandbox.images import ensure_images
    return ensure_images()


@pytest.fixture(scope="session", autouse=True)
def _session_leftover_check(request):
    yield
    if not _docker()[0]:
        return
    left = remove_containers(f"{SESSION_LABEL}={SESSION_ID}")
    assert left == [], f"containers left behind by this test session (now removed): {left}"


@pytest.fixture
def run_id(request):
    """A unique run label for this test; anything still carrying it afterwards is removed and fails the test."""
    rid = f"test-{uuid.uuid4().hex[:12]}"
    yield rid
    left = remove_containers(f"{RUN_LABEL}={rid}")
    assert left == [], f"{request.node.name} left containers behind (now removed): {left}"


@pytest.fixture
def labels():
    return {SESSION_LABEL: SESSION_ID}


@pytest.fixture
def make_runner(images, run_id, labels):
    """``make_runner(instance=None, **limits)`` → an open DockerRunner, closed after the test."""
    from statebench.runners.docker import DockerRunner

    made = []

    def make(instance: TaskInstance | None = None, **kw):
        if instance is None:
            instance = inst(**kw)
        r = DockerRunner(instance, images=images, run_id=run_id, labels=labels)
        made.append(r)
        return r

    yield make
    for r in made:
        r.close()

