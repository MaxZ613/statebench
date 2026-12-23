"""Plain helpers for tests/sandbox (fixtures live in conftest.py)."""

from __future__ import annotations

from statebench.core.types import Limits, TaskInstance
from statebench.sandbox import RUN_LABEL
from statebench.sandbox.cleanup import list_containers


def inst(files=None, setup=(), timeout=20, **limits) -> TaskInstance:
    return TaskInstance(
        task="sandbox_demo", seed=1, split="dev", variant="v", params={"answer": "HIDDEN-PARAM-7f3a"},
        files=files if files is not None else {"hello.txt": b"hi\n"}, setup=setup,
        limits=Limits(command_timeout_s=timeout, **limits),
    )


def containers_with_run(run_id: str) -> list[str]:
    return list_containers(f"{RUN_LABEL}={run_id}")
