"""Agents by name (``docs/architecture.md``, "Evaluation (stage 5)", Agents). Host only.

    build("oracle", instance=inst)               # scripted: privileged, gets the TaskInstance
    build("random", instance=inst, attempt=2)
    build("claude:claude-opus-5-5", ledger=ledger, prices=prices)            # a model agent: never the instance
    build("claude:claude-opus-5-5:high", ledger=ledger, prices=prices)       # effort from the spec (default medium)
    build("claude:claude-haiku-4-5-20251001:think10000", ...)                # no effort levels: a thinking budget

- **Scripted agents are privileged** (``privileged = True``): their builder needs the instance. ``oracle`` replays
  ``task.oracle(instance)`` and submits; ``null`` stops at once; ``random`` runs a seeded list of harmless read-only
  commands (at most ``min(max_steps, 8)``) and stops, seeded by ``sha256(task, seed, attempt)``.
- **A model agent's builder refuses the instance** (``ValueError``), so nothing about the hidden side can reach it by
  mistake. ``claude:<model>`` imports ``statebench.eval.claude_agent`` only when built (never at import time).
"""

from __future__ import annotations

import hashlib
import importlib
import random
import shlex
from typing import Any

from statebench.core import registry
from statebench.core.types import Limits, TaskInstance
from statebench.eval.protocol import Usage, thinking_budget

SCRIPTED = ("oracle", "null", "random")
MODEL_PREFIX = "claude:"
DEFAULT_EFFORT = "medium"
RANDOM_MAX_STEPS = 8
_RANDOM_BASE = ("ls", "ls -la", "pwd", "ls -R | head -n 50", "git --no-optional-locks status", "sqlite3 -version",
                "find . -maxdepth 2 -type f | head -n 20")
_RANDOM_FILE = ("cat {f}", "head -n 5 {f}", "wc -l {f}", "tail -n 3 {f}")


class SpecError(ValueError):
    """An agent spec that names no agent (or a malformed ``claude:`` spec)."""


def parse_spec(spec: str) -> dict[str, Any]:
    """``{"kind": "scripted", "name": ...}`` or ``{"kind": "model", "model": ..., "effort": ...}``."""
    if not isinstance(spec, str):
        raise SpecError(f"an agent spec is a string, got {type(spec).__name__}")
    if spec in SCRIPTED:
        return {"kind": "scripted", "name": spec}
    if spec.startswith(MODEL_PREFIX):
        parts = spec[len(MODEL_PREFIX):].split(":")
        if len(parts) > 2 or not parts[0]:
            raise SpecError(f"a model agent is claude:<model id>[:<effort>], got {spec!r}")
        effort = parts[1] if len(parts) == 2 else DEFAULT_EFFORT
        try:
            thinking_budget(parts[0], effort)
        except ValueError as exc:
            raise SpecError(str(exc)) from None
        return {"kind": "model", "model": parts[0], "effort": effort}
    raise SpecError(f"unknown agent {spec!r}; use {', '.join(SCRIPTED)} or claude:<model id>")


def is_privileged(spec: str) -> bool:
    """Whether the agent's builder gets the instance (scripted agents only)."""
    return parse_spec(spec)["kind"] == "scripted"


def model_of(spec: str) -> str | None:
    p = parse_spec(spec)
    return p["model"] if p["kind"] == "model" else None


class ScriptedAgent:
    """Plays a fixed list of actions, then stops (or submits). No tokens, no transcript."""

    privileged = True
    model: str | None = None

    def __init__(self, name: str, actions: list[dict[str, Any]]) -> None:
        self.name = name
        self._actions = list(actions)
        self._i = 0
        self._started = False

    def start(self, prompt: str, limits: Limits) -> None:
        self._started = True
        self._i = 0

    def act(self, observation: dict[str, Any] | None) -> dict[str, Any] | None:
        if not self._started:
            raise RuntimeError("start() first")
        if self._i >= len(self._actions):
            return None
        action = self._actions[self._i]
        self._i += 1
        return dict(action)

    def usage(self) -> Usage:
        return Usage()

    def transcript(self) -> list[dict[str, Any]]:
        return []


def _bash(command: str) -> dict[str, Any]:
    return {"tool": "bash", "command": command}


def oracle_agent(instance: TaskInstance, tasks_dir: str | None = None) -> ScriptedAgent:
    task = registry.load_task(instance.task, tasks_dir)
    commands = task.oracle(instance).commands
    return ScriptedAgent("oracle", [_bash(c) for c in commands] + [{"tool": "submit"}])


def null_agent() -> ScriptedAgent:
    return ScriptedAgent("null", [])


def random_seed(task: str, seed: int, attempt: int) -> int:
    """``sha256(task, seed, attempt)`` as an int (UTF-8 of ``f"{task}\\x00{seed}\\x00{attempt}"``)."""
    return int.from_bytes(hashlib.sha256(f"{task}\x00{seed}\x00{attempt}".encode()).digest(), "big")


def random_commands(instance: TaskInstance, attempt: int) -> list[str]:
    """The random agent's commands: read-only, reproducible from (task, seed, attempt)."""
    rng = random.Random(random_seed(instance.task, instance.seed, attempt))
    files = sorted(instance.files)
    pool = list(_RANDOM_BASE)
    for f in files:
        pool += [t.format(f=shlex.quote(f)) for t in _RANDOM_FILE]
    n = min(instance.limits.max_steps, RANDOM_MAX_STEPS)
    return [rng.choice(pool) for _ in range(n)]


def random_agent(instance: TaskInstance, attempt: int) -> ScriptedAgent:
    return ScriptedAgent("random", [_bash(c) for c in random_commands(instance, attempt)])


def build(spec: str, *, instance: TaskInstance | None = None, ledger: Any = None, prices: Any = None,
          **opts: Any) -> Any:
    """Build one agent for one episode.

    Scripted (``oracle``, ``null``, ``random``): need ``instance``; ``random`` also takes ``attempt`` (default 0);
    ``tasks_dir`` is passed to the task registry. Model (``claude:<model>[:<effort>]``): refuses ``instance``, needs a
    ``ledger``; if ``prices`` is given the model must have a full price; other ``opts`` go to ``ClaudeAgent``.
    """
    p = parse_spec(spec)
    if p["kind"] == "scripted":
        if not isinstance(instance, TaskInstance):
            raise ValueError(f"the scripted agent {spec!r} needs the TaskInstance")
        attempt = opts.pop("attempt", 0)
        tasks_dir = opts.pop("tasks_dir", None)
        if opts:
            raise TypeError(f"unknown options for {spec!r}: {sorted(opts)}")
        if p["name"] == "oracle":
            return oracle_agent(instance, tasks_dir)
        if p["name"] == "null":
            return null_agent()
        return random_agent(instance, attempt)
    # a model agent: never the instance, its params, its variant or anything from a grade
    if instance is not None:
        raise ValueError("a model agent never receives the TaskInstance")
    if ledger is None:
        raise ValueError("a model agent needs the run's budget ledger")
    opts.pop("attempt", None)  # the runner's bookkeeping; the model agent doesn't see it
    opts.pop("tasks_dir", None)
    if prices is not None:
        prices.get(p["model"])  # PriceError: an unknown model or an unverified (null) price can't run
    claude_agent = importlib.import_module("statebench.eval.claude_agent")
    return claude_agent.ClaudeAgent(p["model"], ledger=ledger, effort=p["effort"], **opts)
