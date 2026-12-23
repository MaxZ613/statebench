"""Docker fixtures shared by ``tests/env`` and ``tests/gate`` (each conftest imports them; ``tests/sandbox`` has its
own). Same rules as ``tests/sandbox/conftest.py``:

- tests marked ``docker`` are skipped, with the reason, when the daemon can't be reached;
- every container carries this session's label ``statebench.test_session=<SESSION_ID>`` and the test's own run label;
- after each test, anything left with that run label is removed and the test fails; at the end of the session,
  nothing with this session's label may remain.
"""

from __future__ import annotations

import uuid

import pytest

from statebench.sandbox import RUN_LABEL
from statebench.sandbox.cleanup import remove_containers
from statebench.sandbox.docker_cli import docker_available

SESSION_LABEL = "statebench.test_session"
SESSION_ID = "envgate-" + uuid.uuid4().hex[:12]

_docker_state: tuple[bool, str] | None = None


def docker_state() -> tuple[bool, str]:
    global _docker_state
    if _docker_state is None:
        _docker_state = docker_available()
    return _docker_state


def skip_docker_items_without_docker(items) -> None:
    docker_items = [i for i in items if i.get_closest_marker("docker")]
    if not docker_items:
        return
    ok, reason = docker_state()
    if not ok:
        skip = pytest.mark.skip(reason=f"Docker is not reachable: {reason[:200]}")
        for item in docker_items:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def images():
    from statebench.sandbox.images import ensure_images
    return ensure_images()


@pytest.fixture(scope="session", autouse=True)
def _envgate_session_leftover_check():
    yield
    if not _docker_state or not _docker_state[0]:
        return
    left = remove_containers(f"{SESSION_LABEL}={SESSION_ID}")
    assert left == [], f"containers left behind by this test session (now removed): {left}"


@pytest.fixture
def run_id(request):
    """A unique run label for this test; anything still carrying it afterwards is removed and fails the test."""
    rid = f"test-{uuid.uuid4().hex[:12]}"
    yield rid
    if not docker_state()[0]:
        return
    left = remove_containers(f"{RUN_LABEL}={rid}")
    assert left == [], f"{request.node.name} left containers behind (now removed): {left}"


@pytest.fixture
def labels():
    return {SESSION_LABEL: SESSION_ID}


def session_leftovers() -> list[str]:
    from statebench.sandbox.cleanup import list_containers
    return list_containers(f"{SESSION_LABEL}={SESSION_ID}")
