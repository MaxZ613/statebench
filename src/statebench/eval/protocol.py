"""The shared types of the evaluation runner (``docs/architecture.md``, "Evaluation (stage 5)"). Host only.

Change it only through the
contract in ``docs/architecture.md``.

- An **agent** plays one episode at a time: ``start(prompt, limits)``, then ``act(observation)`` until it returns
  ``None`` (it stops) or the episode ends; ``usage()`` reports what the episode cost so far.
- A **ledger** holds the run's dollar budget. A paying agent calls ``reserve`` with the worst case of a call BEFORE
  making it and ``settle`` with the real usage after; ``reserve`` raises ``BudgetStop`` when the call could push spend
  past the cap, and the call is never made.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Protocol, runtime_checkable

from statebench.core.types import Limits


class BudgetStop(RuntimeError):
    """The run's budget can't cover the next call. The episode stops unscored; no new episode starts."""


class AgentError(RuntimeError):
    """The agent could not go on for a reason that is not the task's (an API error after retries, a bad response).
    The episode is not scored; ``category`` says why (``api_error``, ``refusal``, ``bad_response``)."""

    def __init__(self, category: str, detail: str = "") -> None:
        super().__init__(f"{category}: {detail}" if detail else category)
        self.category = category
        self.detail = detail


@dataclass(frozen=True)
class Usage:
    """Token counts for one episode (all zero for scripted agents). Cost is computed by the runner from prices."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)})

    def to_dict(self) -> dict[str, int]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@runtime_checkable
class Agent(Protocol):
    """One agent instance plays one episode. ``name`` goes into every output line (``oracle``, ``claude-opus-5-5``)."""

    name: str
    model: str | None  # the model id, or None for a scripted agent

    def start(self, prompt: str, limits: Limits) -> None:
        """The episode's first observation: the task text and its limits (never the instance or its params)."""

    def act(self, observation: dict[str, Any] | None) -> dict[str, Any] | None:
        """The next action (``{"tool": "bash", "command": str}`` or ``{"tool": "submit"}``), or ``None`` when the
        agent stops. ``observation`` is the previous step's ``Observation.to_dict()`` (``None`` on the first call).
        May raise ``BudgetStop`` or ``AgentError``."""

    def usage(self) -> Usage:
        """Tokens used in this episode so far."""

    def transcript(self) -> list[dict[str, Any]]:
        """The agent's own record of the episode as JSON-safe data (model messages for a model agent, ``[]`` for a
        scripted one). Never holds a key or a grade."""


class Ledger(Protocol):
    """The run's budget, shared by every worker (thread-safe)."""

    def reserve(self, model: str, input_tokens: int, max_output_tokens: int) -> float:
        """Reserve the worst-case dollars of one call (every input token at the cache-write rate, every output token
        used). Returns
        the reserved amount; raises ``BudgetStop`` if spent + reserved + this would pass the cap."""

    def settle(self, reserved: float, model: str, usage: Usage) -> float:
        """Release a reservation and record the call's real cost (``usage`` holds that one call). Returns the cost."""


EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Models without an effort setting: they think up to a token budget named in the request instead. In a spec and in
# every record the budget takes the effort's place, as ``think<tokens>``.
BUDGET_MODELS = ("claude-haiku-4-5-20251001",)
MIN_THINKING_TOKENS = 1024  # the API's own floor


def thinking_budget(model: str, effort: str) -> int | None:
    """The thinking budget that ``effort`` (``think10000``) names for a budget model, None for a model with effort
    levels. ``ValueError`` when the two don't go together."""
    if model not in BUDGET_MODELS:
        if effort not in EFFORTS:
            raise ValueError(f"unknown effort {effort!r}; use one of {', '.join(EFFORTS)}")
        return None
    digits = effort.removeprefix("think") if isinstance(effort, str) else effort
    if digits == effort or not (digits.isascii() and digits.isdigit()) or digits.startswith("0") or len(digits) > 6:
        raise ValueError(f"{model} has no effort levels, got {effort!r}; use think<tokens>, such as think10000")
    if int(digits) < MIN_THINKING_TOKENS:
        raise ValueError(f"a thinking budget is at least {MIN_THINKING_TOKENS} tokens, got {digits}")
    return int(digits)
