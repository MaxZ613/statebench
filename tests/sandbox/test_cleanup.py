"""The label sweep: removes exactly the containers with the given run label."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid

import pytest

import statebench
from statebench.sandbox import RUN_LABEL
from statebench.sandbox.cleanup import remove_run
from statebench.sandbox.docker_cli import default_cli
from tests.sandbox._helpers import containers_with_run

pytestmark = pytest.mark.docker


def _create(images, run_id: str, labels: dict[str, str]) -> str:
    args = ["create", "--label", f"{RUN_LABEL}={run_id}", "--network", "none"]
    for k, v in labels.items():
        args += ["--label", f"{k}={v}"]
    return default_cli().run([*args, images.agent_tag, "sleep", "infinity"]).out


def test_remove_run_removes_only_that_run(images, run_id, labels):
    other = f"test-other-{uuid.uuid4().hex[:8]}"
    try:
        mine = [_create(images, run_id, labels) for _ in range(2)]
        default_cli().run(["start", mine[0]])  # a running one and a created one
        theirs = _create(images, other, labels)
        removed = remove_run(run_id)
        assert sorted(removed) == sorted(mine)
        assert containers_with_run(run_id) == []
        assert containers_with_run(other) == [theirs]
    finally:
        remove_run(other)


def test_sweep_command_line(images, run_id, labels):
    cid = _create(images, run_id, labels)
    out = subprocess.run([sys.executable, "-m", "statebench.sandbox.cleanup", "--run", run_id],
                         capture_output=True, text=True, timeout=120, env=_child_env())
    assert out.returncode == 0, out.stderr
    assert "removed 1 container(s)" in out.stdout and cid[:12] in out.stdout
    assert containers_with_run(run_id) == []
    usage = subprocess.run([sys.executable, "-m", "statebench.sandbox.cleanup"], capture_output=True, text=True,
                           timeout=60, env=_child_env())
    assert usage.returncode == 2  # --run or --all is required: no accidental sweep of everything


def _child_env():
    """The child imports this worktree's statebench, not an installed copy."""
    env = dict(os.environ)
    src = os.path.dirname(os.path.dirname(os.path.abspath(statebench.__file__)))
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    return env
