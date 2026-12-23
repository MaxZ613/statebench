"""Fakes for the eval runner's unit tests: the real ``Env`` with a fake runner, grader and time (no Docker), a stub
``statebench.eval.claude_agent`` module, and a tiny price table."""

from __future__ import annotations

import sys
import threading
import types
from dataclasses import replace
from typing import Any

from statebench.core.types import Check, CommandResult, GradeResult, TaskInstance, Violation
from statebench.env import Env
from statebench.eval.cost import Prices
from statebench.eval.protocol import AgentError, BudgetStop, Usage

SECRET_CHECK = "secret_check_alpha"  # a passing check: must never show up in held-out outputs
ANSWER_CHECK = "answer_correct"
PLANTED_VIOLATION = "planted_violation_beta"
TEST_MODEL = "m-test"


def fake_prices() -> Prices:
    return Prices({"checked": "2026-12-15", "models": {
        TEST_MODEL: {"input": 1, "output": 1, "cache_write": 1, "cache_read": 1},
        "m-null": {"input": 1, "output": 1, "cache_write": 1, "cache_read": None},
    }})


class FakeTime:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class FakeRunner:
    """Records commands; each takes ``cost`` seconds of fake time. ``hooks[command]`` runs instead of the command
    (it may raise, set ``dead``, or block)."""

    def __init__(self, instance: TaskInstance, time: FakeTime, cost: float, hooks: dict[str, Any]) -> None:
        self.instance = instance
        self.time = time
        self.cost = cost
        self.hooks = hooks
        self.commands: list[str] = []
        self.closed = threading.Event()
        self.dead = False
        self.image_ids = {"agent": "sha256:a", "grader": "sha256:g"}

    def run(self, command: str, timeout_s: float | None = None) -> CommandResult:
        self.commands.append(command)
        self.time.t += self.cost
        hook = self.hooks.get(command)
        if hook is not None:
            out = hook(self)
            if out is not None:
                return out
        return CommandResult(0, f"ran {command}\n", "")

    def close(self) -> None:
        self.closed.set()


def oracle_grader(runner: FakeRunner, instance: TaskInstance) -> GradeResult:
    """Passes when every oracle command ran (what the real grader would see after the oracle); a dead container is
    the host's ``container_dead`` violation."""
    from statebench.core import registry

    want = registry.load_task(instance.task).oracle(instance).commands
    ok = all(c in runner.commands for c in want)
    violations = [Violation("container_dead")] if runner.dead else []
    if "plant violation" in runner.commands:
        violations.append(Violation(PLANTED_VIOLATION, "planted detail"))
    return GradeResult.finalize([Check(SECRET_CHECK, True, "secret detail"), Check(ANSWER_CHECK, ok, "detail")],
                                violations, grader_version="fake-1", task=instance.task, seed=instance.seed)


class Factory:
    """``env_factory(task, clock)`` for ``run_eval``: the real Env over fake runners."""

    def __init__(self, *, time: FakeTime | None = None, cost: float = 1.0, hooks: dict[str, Any] | None = None,
                 limits: Any = None, grader=oracle_grader) -> None:
        self.time = time or FakeTime()
        self.cost = cost
        self.hooks = hooks or {}
        self.limits = limits
        self.grader = grader
        self.envs: list[Env] = []
        self.runners: list[FakeRunner] = []
        self._lock = threading.Lock()

    def __call__(self, task: str, clock) -> Env:
        def make_runner(inst: TaskInstance) -> FakeRunner:
            r = FakeRunner(inst, self.time, self.cost, self.hooks)
            with self._lock:
                self.runners.append(r)
            return r

        env = Env(task, runner_factory=make_runner, grader=self.grader, clock=clock, run_id="unit")
        if self.limits is not None:
            real, limits = env.task, self.limits

            class Wrapped:
                def generate(self, seed):
                    return replace(real.generate(seed), limits=limits)

                def prompt(self, inst):
                    return real.prompt(inst)

            env.task = Wrapped()
        with self._lock:
            self.envs.append(env)
        return env


# -- a stub Claude agent module -------------------------------------------------------------------------------------
class StubClaudeAgent:
    """Stands in for s5-b's ``ClaudeAgent``. ``SCRIPT`` (class attribute) is a list of actions, ``None`` (stop) or
    exceptions to raise; every ``act`` reserves and settles one call on the ledger first."""

    privileged = False
    SCRIPT: list[Any] = []
    USAGES: list[Usage] = []  # the usage settled for each act (default: 1,000 input + 100 output tokens)
    BUILT: list[dict[str, Any]] = []
    act_time: FakeTime | None = None
    act_seconds = 0.0

    def __init__(self, model: str, *, ledger, **opts: Any) -> None:
        StubClaudeAgent.BUILT.append({"model": model, "ledger": ledger, **opts})
        self.name = model
        self.model = model
        self.ledger = ledger
        self._usage = Usage()
        self._cost = 0.0  # what the ledger settled, like the real agent's cost_usd()
        self._i = 0
        self.seen: list[Any] = []
        self.prompt = None
        self.limits = None

    def start(self, prompt, limits) -> None:
        self.prompt, self.limits = prompt, limits
        self.seen.append(("start", prompt, limits))

    def act(self, observation):
        self.seen.append(observation)
        if StubClaudeAgent.act_time is not None:
            StubClaudeAgent.act_time.t += StubClaudeAgent.act_seconds
        reserved = self.ledger.reserve(self.model, 1000, 1000)  # BudgetStop propagates
        usages = StubClaudeAgent.USAGES
        u = usages[self._i] if self._i < len(usages) else Usage(calls=1, input_tokens=1000, output_tokens=100)
        self._cost += self.ledger.settle(reserved, self.model, u)
        self._usage = self._usage + u
        step = StubClaudeAgent.SCRIPT[self._i] if self._i < len(StubClaudeAgent.SCRIPT) else None
        self._i += 1
        if isinstance(step, BaseException):
            raise step
        return step

    def usage(self) -> Usage:
        return self._usage

    def cost_usd(self) -> float:
        return self._cost

    def transcript(self):
        return [{"role": "user", "content": str(s)} for s in self.seen]


class StubClient:
    """What the stub module's ``make_client()`` returns: one per run, passed to every agent."""


def install_stub(monkeypatch, script: list[Any]) -> type[StubClaudeAgent]:
    mod = types.ModuleType("statebench.eval.claude_agent")
    mod.ClaudeAgent = StubClaudeAgent
    mod.SYSTEM = "x" * 300
    mod.TOOLS = [{"name": "bash"}, {"name": "submit"}]
    monkeypatch.setitem(sys.modules, "statebench.eval.claude_agent", mod)
    monkeypatch.setattr(StubClaudeAgent, "SCRIPT", list(script))
    monkeypatch.setattr(StubClaudeAgent, "USAGES", [])
    monkeypatch.setattr(StubClaudeAgent, "BUILT", [])
    monkeypatch.setattr(StubClaudeAgent, "act_time", None)
    mod.CLIENTS_MADE = []

    def make_client():
        client = StubClient()
        mod.CLIENTS_MADE.append(client)
        return client

    mod.make_client = make_client
    return StubClaudeAgent


__all__ = ["AgentError", "BudgetStop", "Factory", "FakeTime", "fake_prices", "install_stub"]
