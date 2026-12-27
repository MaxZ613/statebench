"""The evaluation runner (``docs/architecture.md``, "Evaluation (stage 5)"). Host only.

    cfg = EvalConfig(agent="oracle", tasks=("toy_sum",), seeds=3)
    result = run_eval(cfg)          # runs/<run id>/: config.json, episodes.jsonl, trajectories/, summary.json/.md

- **Episodes:** tasks x seeds x attempts, ``workers`` at a time (threads, each episode its own ``Env``). Seeds come
  from one split: ``dev`` (default), ``train``, or ``heldout`` with ``final=True`` only.
- **The clock** (``PausableClock``) goes into ``Env(clock=...)`` and stops while the agent thinks (``start`` and
  ``act``), so ``wall_clock_s`` counts the sandbox's time only. Each episode records ``env_s`` and ``agent_s``.
- **Privileged rule:** only a scripted agent's builder gets the instance; a model agent gets the prompt, the limits
  and the observations, nothing else.
- **Unscored episodes** (a harness error, an ``AgentError``, a ``BudgetStop``) are written with ``scored: false`` and
  counted beside the pass rate, never in it. After a ``BudgetStop`` no new episode starts; running ones stop before
  their next step, unscored.
- **Held-out outputs** keep reward, end reason, a coarse category, usage, cost and the variant: never checks, parts,
  violations or grade details (lines, trajectories, summaries).
- **Output:** ``episodes.jsonl`` gets one line per finished episode, appended and flushed under a lock. ``resume``
  skips episodes already there (a ``budget_stop`` episode runs again; the summary keeps each episode's last line) and
  refuses a changed config (only ``workers`` and ``budget_usd`` may change). Ctrl-C stops new episodes, closes every
  ``Env``, drops the episodes it cut short and leaves ``episodes.jsonl`` valid, then re-raises.
- **Budget:** ``budget_usd`` caps the whole run. On resume, every dollar already recorded (all lines, also superseded
  ``budget_stop`` ones, and calls of episodes that were dropped or killed) counts against it: ``spend.jsonl``
  (``cost.SpendLog``) holds every call's worst case before it is made and its cost after. A folder from before that
  file starts it with what its lines and its ``budget.json`` hold.
- **Model runs** are checked before anything starts: the Claude agent module must load and the SDK be installed
  (``ConfigError`` otherwise). Any exception from an agent other than ``AgentError`` / ``BudgetStop`` is a harness
  error.
- **Feedback arms** (``eval.feedback``): ``sqlite_etl_hard@verdict`` and the like are names for one task played another
  way. Dev split only, arms of one experiment only, never mixed with plain tasks; episodes go by seed, not by task, in a
  recorded shuffled order.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from typing import Any, Protocol

from statebench.core import registry
from statebench.core.seeds import SPLITS, split_for_seed
from statebench.eval import agents as agents_mod
from statebench.eval import feedback, stats
from statebench.eval.cost import BudgetLedger, Prices, SpendLog, SpendLogError
from statebench.eval.protocol import AgentError, BudgetStop, Usage

HELDOUT = "heldout"
SPLIT_FIRST = {name: lo for name, lo, _ in SPLITS}
LIMIT_ENDS = ("max_steps", "wall_clock", "cpu_budget", "container_dead")
# Never part of a run's identity or config.json: where things go and how this invocation runs.
_NOT_IDENTITY = ("workers", "budget_usd", "out_dir", "resume", "dry_run", "labels", "retry_unscored")
DEFAULT_MAX_TOKENS = 16_000  # the Claude agent's default max_tokens
# The agent does not stream, and the SDK refuses such a call when it could take over 10 minutes, counting 128,000
# output tokens an hour.
NONSTREAMING_MAX_TOKENS = 600 * 128_000 // 3600
BREAKER_LIMIT = 3  # consecutive harness_error / agent_error:api_error episodes before no new episode starts
BREAKER_CATEGORIES = ("harness_error", "agent_error:api_error")
LOCK_NAME = "run.lock"
RUN_ID_RE = re.compile(r"[A-Za-z0-9._-]+")


class ConfigError(ValueError):
    """A run that must not start (bad arguments, held-out without --final, a model run without a budget, ...)."""


class ResumeError(ConfigError):
    """``resume`` found a different config or a broken ``episodes.jsonl``."""


@dataclass(frozen=True)
class EvalConfig:
    agent: str
    tasks: tuple[str, ...]
    seeds: int
    first: int | None = None  # default: the split's first seed
    split: str = "dev"
    attempts: int = 1
    workers: int = 1
    budget_usd: float | None = None
    final: bool = False
    kind: str = "run"  # "run" or "noise" (attempts are then repeats)
    out_dir: str = "runs"
    run_id: str | None = None
    resume: str | None = None  # a run folder to continue
    dry_run: bool = False
    labels: dict[str, str] = field(default_factory=dict)  # extra container labels (tests)
    tasks_dir: str | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS  # model agents only (recorded in config.json and every line)
    retry_unscored: bool = False  # on resume, also re-run harness_error and agent_error episodes
    seed_numbers: tuple[int, ...] | None = None  # exactly these seeds instead of ``first`` and the ones after it

    @property
    def arms(self) -> bool:
        """Whether this is a run of arms (``check_config`` allows them only with other arms of their experiment)."""
        return any(feedback.is_arm(t) for t in self.tasks)

    def seed_list(self) -> list[int]:
        if self.seed_numbers is not None:
            return list(self.seed_numbers)
        first = SPLIT_FIRST[self.split] if self.first is None else self.first
        return list(range(first, first + self.seeds))

    def identity(self) -> dict[str, Any]:
        """What makes two runs the same run (config.json without the run id)."""
        d = asdict(self)
        for k in _NOT_IDENTITY + ("run_id",):
            d.pop(k, None)
        if d.pop("seed_numbers") is not None:  # only a run that has them names them: other configs keep their keys
            d["seed_numbers"] = list(self.seed_numbers)
        d["tasks"] = list(self.tasks)
        d["first"] = self.seed_list()[0] if self.seeds > 0 else self.first
        spec = agents_mod.parse_spec(self.agent)
        d["effort"] = spec.get("effort")  # None for a scripted agent
        if spec["kind"] != "model":
            d["max_tokens"] = None
        if self.arms:
            d["feedback_arms"] = feedback.config_block(self.tasks)
        return d


def check_config(cfg: EvalConfig, prices: Prices | None = None) -> None:
    """Refuse a run that must not start. Raises ``ConfigError`` (or ``agents.SpecError`` / ``cost.PriceError``)."""
    spec = agents_mod.parse_spec(cfg.agent)
    if not cfg.tasks:
        raise ConfigError("name at least one task")
    if len(set(cfg.tasks)) != len(cfg.tasks):
        raise ConfigError("a task is named twice")
    try:
        arms = [feedback.is_arm(t) for t in cfg.tasks]
    except feedback.ArmError as exc:
        raise ConfigError(str(exc)) from None
    if any(arms):
        if not all(arms):
            raise ConfigError("feedback arms can't be mixed with other tasks in one run")
        try:
            feedback.arm_set(cfg.tasks)
        except feedback.ArmError as exc:
            raise ConfigError(str(exc)) from None
        if cfg.split != "dev":
            raise ConfigError("feedback arms run on the dev split only")
        if cfg.kind != "run":
            raise ConfigError("feedback arms can't be used in a noise check")
    if cfg.split not in SPLIT_FIRST:
        raise ConfigError(f"unknown split {cfg.split!r}; use {', '.join(SPLIT_FIRST)}")
    if cfg.split == HELDOUT and not cfg.final:
        raise ConfigError("held-out seeds are for final evaluations only: add --final (never use the result to "
                          "change prompts, agents or graders)")
    if cfg.final and cfg.split != HELDOUT:
        raise ConfigError("--final is only for --split heldout")
    for name, v in (("seeds", cfg.seeds), ("attempts", cfg.attempts), ("workers", cfg.workers)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ConfigError(f"{name} must be a positive integer, got {v!r}")
    if agents_mod.model_of(cfg.agent) is not None and cfg.max_tokens > NONSTREAMING_MAX_TOKENS:
        raise ConfigError(f"at most {NONSTREAMING_MAX_TOKENS} output tokens per call: the SDK does not send a longer "
                          f"call without streaming, got {cfg.max_tokens}")
    if cfg.kind not in ("run", "noise"):
        raise ConfigError(f"unknown kind {cfg.kind!r}")
    if cfg.kind == "noise" and cfg.attempts < 2:
        raise ConfigError("a noise check needs at least 2 repeats")
    if cfg.seed_numbers is not None:
        if any(isinstance(s, bool) or not isinstance(s, int) for s in cfg.seed_numbers) \
                or len(set(cfg.seed_numbers)) != len(cfg.seed_numbers) or len(cfg.seed_numbers) != cfg.seeds:
            raise ConfigError(f"the seed list must hold {cfg.seeds} different whole numbers (as many as seeds says)")
        if cfg.first is not None:
            raise ConfigError("give a first seed or a seed list, not both")
    seeds = cfg.seed_list()
    for s in (seeds[0], seeds[-1]) if cfg.seed_numbers is None else seeds:
        try:
            split = split_for_seed(s)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
        if split != cfg.split:
            raise ConfigError(f"seed {s} is in the {split} split, not {cfg.split}")
    if spec["kind"] == "model":
        if cfg.budget_usd is None:
            raise ConfigError("a model run needs --budget-usd (a hard cap in dollars)")
        if isinstance(cfg.budget_usd, bool) or not isinstance(cfg.budget_usd, (int, float)) \
                or not math.isfinite(cfg.budget_usd) or not cfg.budget_usd > 0:
            raise ConfigError(f"--budget-usd must be a positive, finite number, got {cfg.budget_usd!r}")
        if isinstance(cfg.max_tokens, bool) or not isinstance(cfg.max_tokens, int) or cfg.max_tokens < 1:
            raise ConfigError(f"max_tokens must be a positive integer, got {cfg.max_tokens!r}")
        (prices or Prices.load()).get(spec["model"])  # PriceError if unknown or unverified
    elif cfg.budget_usd is not None:
        raise ConfigError("--budget-usd is for model agents; a scripted run costs nothing")
    if cfg.run_id is not None and not RUN_ID_RE.fullmatch(cfg.run_id):
        raise ConfigError(f"run id must match {RUN_ID_RE.pattern}, got {cfg.run_id!r}")


def new_run_id(agent: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", agent).strip("-") or "agent"
    return f"{stamp}-{slug}-{uuid.uuid4().hex[:6]}"


# -- the clock ------------------------------------------------------------------------------------------------------
class PausableClock:
    """A monotonic clock that stands still while paused. ``agent_s`` is the paused total, ``env_s`` the rest."""

    def __init__(self, base: Callable[[], float] = time.monotonic) -> None:
        self._base = base
        self._t0 = base()
        self._paused_total = 0.0
        self._paused_at: float | None = None

    def __call__(self) -> float:
        now = self._paused_at if self._paused_at is not None else self._base()
        return now - self._t0 - self._paused_total

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        if self._paused_at is not None:
            raise RuntimeError("the clock is already paused")
        self._paused_at = self._base()
        try:
            yield
        finally:
            self._paused_total += self._base() - self._paused_at
            self._paused_at = None

    @property
    def env_s(self) -> float:
        return self()

    @property
    def agent_s(self) -> float:
        extra = (self._base() - self._paused_at) if self._paused_at is not None else 0.0
        return self._paused_total + extra


# -- categories -----------------------------------------------------------------------------------------------------
def categorize(*, heldout: bool, harness_error: bool = False, agent_error: str | None = None,
               budget_stop: bool = False, reward: float | None = None, end: str | None = None,
               violations: list[str] | tuple[str, ...] = (), failed_checks: list[str] | tuple[str, ...] = ()) -> str:
    """The episode's category, first match (architecture "Categories")."""
    if harness_error:
        return "harness_error"
    if agent_error is not None:
        return f"agent_error:{agent_error}"
    if budget_stop:
        return "budget_stop"
    if reward == 1.0:
        return "pass"
    if heldout:
        return f"limit:{end}" if end in LIMIT_ENDS else "fail"
    if violations:
        return f"violation:{violations[0]}"
    if end in LIMIT_ENDS:
        return f"limit:{end}"
    if failed_checks:
        return f"check:{failed_checks[0]}"
    return "fail"


# -- the episode ----------------------------------------------------------------------------------------------------
class _Interrupted(Exception):
    """Ctrl-C reached the run while this episode was going: it is dropped, not written."""


class _NotStarted(Exception):
    """The budget stopped the run before this episode started: it goes back to the queue, unwritten."""


@dataclass
class _Ctx:
    cfg: EvalConfig
    run_id: str
    prices: Prices
    ledger: BudgetLedger | None
    env_factory: Callable[..., Any]
    grader_versions: dict[str, str]
    interrupted: threading.Event
    active: dict[int, Any]  # worker id -> the Env it is using (for Ctrl-C)
    active_lock: threading.Lock
    clock_base: Callable[[], float] = time.monotonic
    client: Any = None  # the one model client of a model run, shared by every episode's agent


def _agent_name(spec: str) -> str:
    p = agents_mod.parse_spec(spec)
    return p["name"] if p["kind"] == "scripted" else p["model"]


def _spent(ctx: _Ctx, agent: Any, usage: Usage) -> float | None:
    """The agent's dollars so far (None: they can't be worked out)."""
    try:
        # A model agent's own sum of what the ledger settled for each call: exact, each call on its own price tier.
        # An agent without it (a scripted one) is priced from its usage (0.0 with no model).
        agent_cost = getattr(agent, "cost_usd", None) if agent is not None else None
        return float(agent_cost()) if callable(agent_cost) else ctx.prices.cost_usd(agents_mod.model_of(ctx.cfg.agent),
                                                                                    usage)
    except Exception:  # noqa: BLE001 - a price problem must not lose the line
        return None


def run_episode(ctx: _Ctx, task: str, seed: int, attempt: int, worker: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Play and grade one episode. Returns (episode line, trajectory file content)."""
    cfg = ctx.cfg
    heldout = cfg.split == HELDOUT
    clock = PausableClock(ctx.clock_base)
    model = agents_mod.model_of(cfg.agent)
    agent = None
    env = None
    result = None
    end = None
    harness_exc: BaseException | None = None
    agent_err: AgentError | None = None
    budget_stop = False
    variant = None
    arm = feedback.split_name(task)[1]
    first_cost: float | None = None  # arms with a message record: the agent's cost when it made its first submit
    submitted = False
    if ctx.ledger is not None and ctx.ledger.stopped:
        raise _NotStarted  # the budget ran out after this episode was taken from the queue
    try:
        if not agents_mod.is_privileged(cfg.agent):
            # the model agent: built before any container starts, from the prompt-free spec; it gets the prompt,
            # the limits and the observations only
            agent = agents_mod.build(cfg.agent, ledger=ctx.ledger, prices=ctx.prices, client=ctx.client,
                                     max_tokens=cfg.max_tokens)
        env = ctx.env_factory(task, clock)
        with ctx.active_lock:
            ctx.active[worker] = env
        if ctx.interrupted.is_set():
            raise _Interrupted
        obs = env.reset(seed)
        inst = env.instance
        variant = inst.variant
        if agent is None:
            agent = agents_mod.build(cfg.agent, instance=inst, attempt=attempt, tasks_dir=cfg.tasks_dir)
        observation: dict[str, Any] | None = None
        try:
            with clock.paused():
                agent.start(obs.text, inst.limits)
        except BudgetStop:
            budget_stop = True
        except AgentError as exc:
            agent_err = exc
        while not env.done and not budget_stop and agent_err is None:
            if ctx.interrupted.is_set():
                raise _Interrupted
            if ctx.ledger is not None and ctx.ledger.stopped:
                budget_stop = True  # another episode ran out of budget: stop before the next step, unscored
                break
            try:
                with clock.paused():
                    action = agent.act(observation)
            except BudgetStop:
                budget_stop = True
                break
            except AgentError as exc:
                agent_err = exc
                break
            if arm in feedback.MESSAGE_RECORD and not submitted and action in (None, {"tool": "submit"}):
                submitted, first_cost = True, _spent(ctx, agent, agent.usage())
            if action is None:
                message = env.agent_stopped()
                if message is None:
                    break  # the agent stops; grading ends the episode as "stopped"
                observation = message.to_dict()  # a feedback arm: the first stop counts as the first submit
                continue
            try:
                obs, _done, _info = env.step(action)
            except ValueError as exc:  # not a valid action: the agent's fault, not the task's
                if ctx.interrupted.is_set():
                    raise _Interrupted from None
                agent_err = AgentError("bad_response", f"invalid action ({type(exc).__name__})")
                break
            observation = obs.to_dict()
        if ctx.interrupted.is_set():
            raise _Interrupted
        if not budget_stop and agent_err is None:
            result = env.grade()
        traj_env = env.trajectory()
        end = traj_env.get("end")
    except _Interrupted:
        raise
    except Exception as exc:  # noqa: BLE001 - anything else is the harness's (Docker, our code), never the agent's
        if ctx.interrupted.is_set():
            raise _Interrupted from None
        harness_exc = exc
        traj_env = None
        if env is not None:
            with contextlib.suppress(Exception):
                traj_env = env.trajectory()
                end = traj_env.get("end")
    finally:
        with ctx.active_lock:
            ctx.active.pop(worker, None)
        if env is not None:
            with contextlib.suppress(Exception):
                env.close()

    scored = harness_exc is None and agent_err is None and not budget_stop and result is not None
    if harness_exc is None and agent_err is None and not budget_stop and result is None:
        harness_exc = RuntimeError("no grade")  # defensive: a scored path always has a result
    usage = agent.usage() if agent is not None else Usage()
    cost = _spent(ctx, agent, usage)
    violations = [v.name for v in result.violations] if result is not None else []
    failed = [c.name for c in result.checks if not c.passed] if result is not None else []
    category = categorize(heldout=heldout, harness_error=harness_exc is not None,
                          agent_error=agent_err.category if agent_err is not None else None,
                          budget_stop=budget_stop, reward=result.reward if result is not None else None,
                          end=end, violations=violations, failed_checks=failed)
    steps = len(traj_env["steps"]) if traj_env else 0
    line: dict[str, Any] = {
        "run_id": ctx.run_id, "task": task, "seed": seed, "split": cfg.split, "variant": variant,
        "attempt": attempt, "agent": agent.name if agent is not None else _agent_name(cfg.agent), "model": model,
        "effort": agents_mod.parse_spec(cfg.agent).get("effort"),
        "max_tokens": cfg.max_tokens if model is not None else None,
        "scored": scored, "reward": result.reward if scored else None,
        "end": end if harness_exc is None else None,
        "steps": steps, "env_s": round(clock.env_s, 3),
        "agent_s": round(clock.agent_s - getattr(env, "silent_grade_s", 0.0), 3),
        "usage": usage.to_dict(), "cost_usd": round(cost, 6) if cost is not None else None,
        "grader_version": result.grader_version if result is not None else ctx.grader_versions.get(task),
        "category": category,
    }
    if harness_exc is not None:
        line["error"] = type(harness_exc).__name__
    if not heldout:
        line["failed_checks"] = failed
        line["violations"] = violations
    if arm is not None:
        line["arm"] = arm
        if arm in feedback.SECOND_CHANCE:
            line["first"] = _first_submit(traj_env)
        if arm in feedback.MESSAGE_RECORD:
            line["double_check"] = None if traj_env is None else {
                **traj_env["feedback"]["double_check"],
                "first_cost_usd": round(first_cost, 6) if first_cost is not None else None}
    if hasattr(env, "line_fields"):  # a task source's own columns
        line.update(env.line_fields(scored))
    trajectory: dict[str, Any] = {"episode": line, "env": _redact_env(traj_env, heldout, result),
                                  "agent": _safe_transcript(agent)}
    if harness_exc is not None and not heldout:
        trajectory["error_detail"] = f"{type(harness_exc).__name__}: {str(harness_exc)[:2000]}"
    if agent_err is not None and not heldout:
        trajectory["error_detail"] = f"AgentError: {agent_err.category}: {agent_err.detail[:2000]}"
    return line, trajectory


def _first_submit(traj_env: dict[str, Any] | None) -> dict[str, Any] | None:
    """An arm episode's first submit for its line (None: the episode ended before one)."""
    from statebench.eval.feedback_env import first_summary  # noqa: PLC0415 - imports the Docker side

    return first_summary(traj_env["feedback"]["first"]) if traj_env else None


def _safe_transcript(agent: Any) -> list[Any]:
    if agent is None:
        return []
    try:
        t = agent.transcript()
        json.dumps(t, allow_nan=False)  # the same rule the writer uses
        return t
    except Exception as exc:  # noqa: BLE001 - a transcript that isn't JSON must not lose the episode
        return [{"transcript_error": type(exc).__name__}]


def _redact_env(traj: dict[str, Any] | None, heldout: bool, result: Any) -> dict[str, Any] | None:
    """The Env trajectory; held-out: the grade becomes the reward alone."""
    if traj is None:
        return None
    traj = dict(traj)
    if heldout:
        traj["grade"] = {"reward": result.reward} if result is not None else None
    return traj


# -- output ---------------------------------------------------------------------------------------------------------
class _Writer:
    def __init__(self, run_dir: str) -> None:
        self.run_dir = run_dir
        self._lock = threading.Lock()
        os.makedirs(os.path.join(run_dir, "trajectories"), exist_ok=True)
        self._fh = open(os.path.join(run_dir, "episodes.jsonl"), "a", encoding="utf-8", newline="\n")
        self._closed = False

    def write(self, line: dict[str, Any], trajectory: dict[str, Any]) -> bool:
        """Write one finished episode (its trajectory first, then its line). False once closed (after Ctrl-C)."""
        name = f"{line['task']}-{line['seed']}-{line['attempt']}.json"
        text = json.dumps(line, sort_keys=True, allow_nan=False)
        with self._lock:
            if self._closed:
                return False
            _write_json(os.path.join(self.run_dir, "trajectories", name), trajectory)
            self._fh.write(text + "\n")
            self._fh.flush()
            os.fsync(self._fh.fileno())
            return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._fh.close()


def _write_json(path: str, data: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=1, sort_keys=True, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def read_episodes(run_dir: str, *, repair: bool = False) -> list[dict[str, Any]]:
    """Every line of ``episodes.jsonl``. A last line cut short by a crash (no newline, not JSON) is dropped, and with
    ``repair`` removed from the file; any other bad line is a ``ResumeError``."""
    path = os.path.join(run_dir, "episodes.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, "rb") as fh:
        data = fh.read()
    lines = data.split(b"\n")
    tail = lines.pop()  # b"" when the file ends with a newline
    out = []
    for i, raw in enumerate(lines, 1):
        try:
            out.append(json.loads(raw))
        except ValueError:
            raise ResumeError(f"{path}: line {i} is not valid JSON") from None
    if tail:
        try:
            out.append(json.loads(tail))
            if repair:
                with open(path, "ab") as fh:
                    fh.write(b"\n")
        except ValueError:
            if repair:
                with open(path, "r+b") as fh:
                    fh.truncate(len(data) - len(tail))
    return out


def latest_lines(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each episode's last line (a resumed ``budget_stop`` episode is written again)."""
    last: dict[tuple, dict[str, Any]] = {}
    for ln in lines:
        last[(ln["task"], ln["seed"], ln["attempt"])] = ln
    return sorted(last.values(), key=lambda ln: (ln["task"], ln["seed"], ln["attempt"]))


# -- the run --------------------------------------------------------------------------------------------------------
@dataclass
class RunResult:
    run_dir: str
    run_id: str
    summary: dict[str, Any]
    lines: list[dict[str, Any]]
    ran: int  # episodes played in this invocation
    skipped: int  # already done (resume)
    not_started: int  # left out after a budget stop
    budget: dict[str, Any] | None
    stopped: str | None = None  # why episodes were left unstarted (budget stop, circuit breaker)


class TaskSource(Protocol):
    """Tasks that are not in the registry. A plain run has none. The run's ``env_factory``
    must then be given too."""

    client: Any  # the model client to use, or None for the real one

    def grader_versions(self) -> dict[str, str]: ...

    def identity(self) -> dict[str, Any]:
        """Added to config.json; like the rest of it, it must be the same on resume."""

    def prompt_size(self, task: str) -> tuple[int, int]:
        """(prompt characters, max_steps)."""


def _default_env_factory(cfg: EvalConfig, run_id: str) -> Callable[..., Any]:
    from statebench.env import Env  # noqa: PLC0415 - Docker only when a real run starts
    from statebench.sandbox.images import ensure_images  # noqa: PLC0415

    if cfg.arms:
        from statebench.eval.feedback_env import FeedbackEnv as Env  # noqa: PLC0415
    images = ensure_images()
    labels = dict(cfg.labels)

    def make(task: str, clock: PausableClock) -> Any:
        return Env(task, images=images, run_id=run_id, labels=labels, clock=clock, tasks_dir=cfg.tasks_dir)

    return make


def _grader_versions(tasks: tuple[str, ...], tasks_dir: str | None) -> dict[str, str]:
    out = {}
    for t in tasks:
        base = feedback.base_of(t)
        registry.load_task(base, tasks_dir)  # UnknownTaskError early, in the main thread
        out[t] = str(getattr(registry.load_grading(base, tasks_dir), "GRADER_VERSION", ""))
    return out


def acquire_lock(run_dir: str) -> str:
    """Take the run folder's lock file (exclusive create). A second run or resume of the same folder is refused; a
    stale lock (a run that crashed hard) is never taken over: the message says how to remove it."""
    path = os.path.join(run_dir, LOCK_NAME)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise ConfigError(f"another run is using {run_dir} (lock file {path}). If no run is using it (a run that "
                          f"was killed hard leaves it behind), delete that file and try again") from None
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"pid": os.getpid(),
                             "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
    return path


def release_lock(path: str | None) -> None:
    if path is not None:
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def _prepare_dir(cfg: EvalConfig, identity: dict[str, Any]) -> tuple[str, str, list[dict[str, Any]], str]:
    """The run folder, its run id, the earlier episode lines and the lock file (taken; the caller releases it)."""
    if cfg.resume:
        run_dir = os.path.abspath(cfg.resume)
        cfg_path = os.path.join(run_dir, "config.json")
        if not os.path.exists(cfg_path):
            raise ResumeError(f"no config.json in {run_dir}")
        with open(cfg_path, encoding="utf-8") as fh:
            old = json.load(fh)
        run_id = old.get("run_id")
        old_identity = {k: v for k, v in old.items() if k not in ("run_id", "created", "budget_usd", "workers")}
        diff = sorted(k for k in set(old_identity) | set(identity) if old_identity.get(k) != identity.get(k))
        if diff:
            raise ResumeError(f"the config differs from {cfg_path} in: {', '.join(diff)} (only workers and "
                              f"budget may change on resume)")
        lock = acquire_lock(run_dir)
        try:
            return run_dir, run_id, read_episodes(run_dir, repair=True), lock
        except BaseException:
            release_lock(lock)
            raise
    run_id = cfg.run_id or new_run_id(cfg.agent)
    run_dir = os.path.abspath(os.path.join(cfg.out_dir, run_id))
    if os.path.exists(run_dir):
        raise ConfigError(f"{run_dir} already exists (use --resume to continue it)")
    os.makedirs(run_dir)
    lock = acquire_lock(run_dir)
    _write_json(os.path.join(run_dir, "config.json"),
                {"run_id": run_id, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "workers": cfg.workers, "budget_usd": cfg.budget_usd, **identity})
    return run_dir, run_id, [], lock


def _spend_log(run_dir: str) -> str:
    return os.path.join(run_dir, "spend.jsonl")


def _prior_spend(run_dir: str) -> Fraction:
    """Every dollar a run folder has recorded. The spend log holds them all; a folder from before it has its lines
    (also superseded ones) and what dropped episodes spent (budget.json)."""
    try:
        spent = SpendLog.spent(_spend_log(run_dir))
    except SpendLogError as exc:
        raise ConfigError(f"can't resume {run_dir}: {exc}") from None
    if spent is not None:
        return spent
    return sum((Fraction(str(ln.get("cost_usd") or 0)) for ln in read_episodes(run_dir)),
               Fraction(str(_read_unrecorded(run_dir))))


def first_call_worst_usd(cfg: EvalConfig, prices: Prices, episode: tuple[str, int, int],
                         source: TaskSource | None = None) -> float:
    """The worst case of an episode's first model call, the way the Claude agent reserves it: (system + tools +
    prompt + limits line characters) / 2 input tokens, plus ``max_tokens`` of output."""
    from statebench.eval import cost  # noqa: PLC0415

    task, seed, _attempt = episode
    prompt_chars, _max_steps = source.prompt_size(task) if source is not None else _prompt_size(cfg, task, seed)
    system_tools, _note = cost.system_tools_chars()
    tokens = (system_tools + prompt_chars + cost.LIMITS_LINE_CHARS) // 2
    return float(prices.get(agents_mod.model_of(cfg.agent)).worst_case(tokens, cfg.max_tokens))


def _prompt_size(cfg: EvalConfig, task: str, seed: int) -> tuple[int, int]:
    """(prompt characters, max_steps) of one episode. An arm is measured on ``feedback.SIZING_SEED``."""
    base, arm = feedback.split_name(task)
    mod = registry.load_task(base, cfg.tasks_dir)
    inst = mod.generate(seed if arm is None else feedback.SIZING_SEED)
    return len(feedback.arm_prompt(arm, mod.prompt(inst))), inst.limits.max_steps


def plan_episodes(cfg: EvalConfig) -> list[tuple[str, int, int]]:
    if cfg.arms:
        return feedback.plan(cfg.tasks, cfg.seed_list(), cfg.attempts)
    return [(t, s, a) for t in cfg.tasks for s in cfg.seed_list() for a in range(cfg.attempts)]


def run_eval(cfg: EvalConfig, *, env_factory: Callable[..., Any] | None = None, prices: Prices | None = None,
             progress: Callable[[str], None] | None = None,
             clock_base: Callable[[], float] = time.monotonic, source: TaskSource | None = None) -> RunResult:
    """Run (or resume) an eval; see the module docstring. ``env_factory(task, clock)`` replaces Docker in tests.
    ``source``: tasks from outside the registry."""
    prices = prices or Prices.load()
    check_config(cfg, prices)
    if cfg.dry_run:
        raise ConfigError("use dry_run_report() for a dry run")
    model = agents_mod.model_of(cfg.agent)
    client = source.client if source is not None else None
    if client is None and model is not None:
        client = model_preflight()  # before any folder or container exists
    grader_versions = source.grader_versions() if source is not None else _grader_versions(cfg.tasks, cfg.tasks_dir)
    identity = cfg.identity()
    if source is not None:
        identity.update(source.identity())
    identity["grader_versions"] = grader_versions
    if model is not None:  # N1: a budget that can't cover one call refuses before anything starts
        prior = float(_prior_spend(os.path.abspath(cfg.resume))) if cfg.resume else 0.0
        todo0 = _todo(cfg, read_episodes(os.path.abspath(cfg.resume)) if cfg.resume else [])
        if todo0:
            worst = first_call_worst_usd(cfg, prices, todo0[0], source)
            if prior + worst > cfg.budget_usd:
                raise ConfigError(f"the budget's remaining ${max(0.0, cfg.budget_usd - prior):.4f} (spent "
                                  f"${prior:.4f} of ${cfg.budget_usd:.2f}) can't cover one call (up to "
                                  f"${worst:.4f}); raise --budget-usd to continue")
    run_dir, run_id, earlier, lock = _prepare_dir(cfg, identity)
    try:
        return _run(cfg, prices, env_factory, progress, clock_base, client, grader_versions, run_dir, run_id,
                    earlier)
    finally:
        release_lock(lock)


def _todo(cfg: EvalConfig, earlier: list[dict[str, Any]]) -> list[tuple[str, int, int]]:
    """Episodes still to play: not in ``earlier``, or there only as a budget stop (or, with ``retry_unscored``, as a
    harness or agent error; an arm episode at most once)."""
    def is_error(ln: dict[str, Any]) -> bool:
        cat = ln.get("category", "")
        return cat == "harness_error" or cat.startswith("agent_error:")

    errors = Counter((ln["task"], ln["seed"], ln["attempt"]) for ln in earlier if is_error(ln))

    def again(ln: dict[str, Any]) -> bool:
        if ln.get("category", "") == "budget_stop":
            return True
        spent = cfg.arms and errors[ln["task"], ln["seed"], ln["attempt"]] > 1
        return cfg.retry_unscored and is_error(ln) and not spent

    done = {(ln["task"], ln["seed"], ln["attempt"]) for ln in latest_lines(earlier) if not again(ln)}
    return [e for e in plan_episodes(cfg) if e not in done]


def _run(cfg: EvalConfig, prices: Prices, env_factory: Callable[..., Any] | None,
         progress: Callable[[str], None] | None, clock_base: Callable[[], float], client: Any,
         grader_versions: dict[str, str], run_dir: str, run_id: str, earlier: list[dict[str, Any]]) -> RunResult:
    say = progress or (lambda _msg: None)
    todo = _todo(cfg, earlier)
    skipped = len(plan_episodes(cfg)) - len(todo)
    ledger = None
    if cfg.budget_usd is not None:
        # The cap is the whole run's: every dollar recorded so far (also superseded budget_stop lines and calls of
        # episodes that were dropped or killed) counts against it.
        ledger = BudgetLedger(cfg.budget_usd, prices, log=SpendLog(_spend_log(run_dir), _prior_spend(run_dir)))
    ctx = _Ctx(cfg, run_id, prices, ledger, env_factory or _default_env_factory(cfg, run_id), grader_versions,
               threading.Event(), {}, threading.Lock(), clock_base, client)
    writer = _Writer(run_dir)
    queue_lock = threading.Lock()
    pending = list(todo)
    counts: dict[str, Any] = {"ran": 0, "failing_in_a_row": 0}
    breaker: list[str] = []  # why no new episode starts (the circuit breaker)
    errors: list[BaseException] = []

    def worker(wid: int) -> None:
        while True:
            if ctx.interrupted.is_set() or (ledger is not None and ledger.stopped):
                return
            with queue_lock:
                if not pending or breaker:
                    return
                task, seed, attempt = pending.pop(0)
            try:
                line, traj = run_episode(ctx, task, seed, attempt, wid)
                if not writer.write(line, traj):
                    return
            except _NotStarted:
                with queue_lock:
                    pending.insert(0, (task, seed, attempt))
                return
            except _Interrupted:
                return
            except BaseException as exc:  # noqa: BLE001 - a runner bug or a failed write: stop everything, report it
                errors.append(exc)
                ctx.interrupted.set()
                return
            with queue_lock:
                counts["ran"] += 1
                if line["category"] in BREAKER_CATEGORIES:
                    counts["failing_in_a_row"] += 1
                    if counts["failing_in_a_row"] >= BREAKER_LIMIT and not breaker:
                        breaker.append(f"{BREAKER_LIMIT} episodes in a row ended in harness_error or "
                                       f"agent_error:api_error (last: {line['category']}); no new episode started")
                else:
                    counts["failing_in_a_row"] = 0
            say(f"{task} seed {seed} attempt {attempt}: {line['category']}")

    threads = [threading.Thread(target=worker, args=(i,), name=f"eval-worker-{i}", daemon=True)
               for i in range(min(cfg.workers, max(1, len(todo))))]
    try:
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                t.join(0.2)
    except KeyboardInterrupt:
        ctx.interrupted.set()
        _close_active(ctx)
        for t in threads:
            t.join(30)
        if env_factory is None:
            _sweep_label(run_id)
        raise
    finally:
        writer.close()
    if errors:
        raise errors[0]
    lines = latest_lines(read_episodes(run_dir))
    stopped = breaker[0] if breaker else ("budget stop" if ledger is not None and ledger.stopped and pending
                                          else None)
    summary = write_summary(run_dir, cfg, run_id, lines, ledger, stopped=stopped)
    return RunResult(run_dir, run_id, summary, lines, counts["ran"], skipped, len(pending),
                     ledger.snapshot() if ledger is not None else None, stopped)


def _read_unrecorded(run_dir: str) -> float:
    """What dropped episodes spent, in a folder from before the spend log."""
    path = os.path.join(run_dir, "budget.json")
    if not os.path.exists(path):
        return 0.0
    with open(path, encoding="utf-8") as fh:
        return float(json.load(fh).get("unrecorded_usd", 0.0))


def model_preflight() -> Any:
    """Before any folder or container exists: load the Claude agent module and make the run's one client
    (``make_client()``: the SDK is imported here, when a model run starts). Any failure is a ``ConfigError`` naming the
    exception type only (its message may echo configuration)."""
    try:
        claude_agent = importlib.import_module("statebench.eval.claude_agent")
    except Exception as exc:  # noqa: BLE001 - any import failure is a setup error
        raise ConfigError(f"the Claude agent can't be loaded ({type(exc).__name__})") from None
    try:
        return claude_agent.make_client()
    except Exception as exc:  # noqa: BLE001 - SDKMissing, a missing key, a bad setting: all setup errors
        hint = (" (the 'anthropic' package is not installed; installing it needs the user's approval)"
                if type(exc).__name__ == "SDKMissing" else "")
        raise ConfigError(f"the model client can't be made ({type(exc).__name__}){hint}") from None


def _close_active(ctx: _Ctx) -> None:
    with ctx.active_lock:
        envs = list(ctx.active.values())
    for env in envs:
        with contextlib.suppress(Exception):
            env.close()


def _sweep_label(run_id: str) -> None:
    """Backstop after Ctrl-C: remove any container still labelled with this run (never by name or image)."""
    with contextlib.suppress(Exception):
        from statebench.sandbox import RUN_LABEL  # noqa: PLC0415
        from statebench.sandbox.cleanup import remove_containers  # noqa: PLC0415
        remove_containers(f"{RUN_LABEL}={run_id}")


# -- summary --------------------------------------------------------------------------------------------------------
COST_NOTE = ("Costs are the budget ledger's record. A call that timed out, lost its connection or was cut short may or "
             "may not be billed; the budget counts it at the most it could cost, so it can over-count.")


ARMS_NOTES = {
    feedback.FEEDBACK_ARMS: "These rows are the feedback experiment's arms, by final result; the last row mixes them "
                            "and means nothing. The analysis is tools/feedback_analysis.py <run folder>.",
    feedback.DOUBLE_CHECK_ARMS: "These rows are the double-check experiment's arms, by final result; the last row mixes "
                                "them and means nothing. The analysis is tools/double_check_analysis.py <run folder>.",
    feedback.VISIBLE_ARMS: "These rows are the visible-mistakes experiment's arms; the last row mixes them and means "
                           "nothing. The analysis is tools/visible_analysis.py <run folder>.",
    feedback.FORCED_RECHECK_ARMS: "These rows are the forced-recheck experiment's arms, by final result; the last row "
                                  "mixes them and means nothing. The analysis is tools/recheck_analysis.py <run folder> "
                                  "(--pilot for the pilot).",
    feedback.SPECIFIC_CHECK_ARMS: "These rows are the specific-check experiment's arms, by final result; the last row "
                                  "mixes them and means nothing. The analysis is tools/specific_check_analysis.py "
                                  "<run folder> (--pilot for the pilot).",
}


def write_summary(run_dir: str, cfg: EvalConfig | dict[str, Any], run_id: str, lines: list[dict[str, Any]],
                  ledger: BudgetLedger | None = None, budget: dict[str, Any] | None = None,
                  stopped: str | None = None) -> dict[str, Any]:
    c = asdict(cfg) if isinstance(cfg, EvalConfig) else dict(cfg)
    attempts = int(c["attempts"])
    summary: dict[str, Any] = {
        "run_id": run_id, "agent": c["agent"], "split": c["split"], "kind": c.get("kind", "run"),
        "tasks": list(c["tasks"]), "seeds": c["seeds"], "attempts": attempts,
        "planned_episodes": len(c["tasks"]) * c["seeds"] * attempts,
        "config": config_block(_stored_config(run_dir, c), lines),
        **stats.summarize(lines, attempts),
    }
    if any(feedback.SEP in t for t in c["tasks"]):
        summary["arms_note"] = ARMS_NOTES[feedback.arm_set(c["tasks"])]
    if c.get("kind") == "noise":
        summary["noise"] = stats.noise_report(lines, attempts)
    if ledger is not None:
        summary["budget"] = ledger.snapshot()
    elif budget is not None:
        summary["budget"] = budget  # `summary <run dir>` keeps the last run's budget block
    if summary["overall"]["cost_usd"] or "budget" in summary:
        summary["cost_note"] = COST_NOTE
    if stopped is not None:
        summary["stopped"] = stopped
    _write_json(os.path.join(run_dir, "summary.json"), summary)
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(render_summary(summary))
    return summary


def _stored_config(run_dir: str, fallback: dict[str, Any]) -> dict[str, Any]:
    """The run folder's ``config.json`` (it has the effort and grader versions); ``fallback`` if there is none."""
    path = os.path.join(run_dir, "config.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return fallback


def config_block(c: dict[str, Any], lines: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """What a run was set up as (agent, model, effort, max_tokens, attempts, split, grader versions), so a later
    change can be told from a different setup. Missing grader versions come from the episode lines."""
    versions = dict(c.get("grader_versions") or {})
    for ln in lines or []:
        if ln.get("grader_version") and ln["task"] not in versions:
            versions[ln["task"]] = ln["grader_version"]
    agent = c["agent"]
    try:
        model = agents_mod.model_of(agent)
    except Exception:  # noqa: BLE001 - an old config with an odd spec must not break the summary
        model = None
    return {"agent": agent, "model": model, "effort": c.get("effort"), "max_tokens": c.get("max_tokens"),
            "attempts": c["attempts"], "split": c["split"], "kind": c.get("kind", "run"),
            "seeds": c["seeds"], "first": c.get("first"), "tasks": list(c["tasks"]),
            "grader_versions": dict(sorted(versions.items()))}


def render_config(cf: dict[str, Any]) -> str:
    """The config block as one line."""
    gv = ", ".join(f"{t} {v}" for t, v in cf["grader_versions"].items()) or "-"
    model = f", model {cf['model']}, effort {cf['effort']}, max_tokens {cf['max_tokens']}" if cf["model"] else ""
    return (f"Config: agent `{cf['agent']}`{model}, attempts {cf['attempts']}, split {cf['split']}; "
            f"grader versions: {gv}")


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _row(name: str, g: dict[str, Any], attempts: int) -> str:
    ci = g["interval_95"]
    ci_s = "-" if ci is None else f"{_pct(ci[0])} - {_pct(ci[1])}"
    ks = " ".join(f"{_pct(g['pass_at_k'][str(k)]['value'])}" for k in range(1, attempts + 1))
    hs = " ".join(f"{_pct(g['pass_hat_k'][str(k)]['value'])}" for k in range(1, attempts + 1))
    return (f"| {name} | {g['passes']}/{g['scored']} | {_pct(g['pass_rate'])} | {ci_s} | {g['unscored']} | {ks} | "
            f"{hs} | {g['steps']['mean'] if g['steps']['mean'] is not None else '-'} | "
            f"{g['env_s']['total']:.1f} / {g['agent_s']['total']:.1f} | ${g['cost_usd']:.4f} |")


def _groups(s: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [*s["tasks"].items(), ("all", s["overall"])]


def _headroom_lines(s: dict[str, Any]) -> list[str]:
    warn = [f"- {name}: {g['headroom']['message']}" for name, g in _groups(s)
            if g.get("headroom") and g["headroom"]["status"]]
    return ["", "Headroom warnings:", *warn] if warn else []


def _detectable_lines(s: dict[str, Any]) -> list[str]:
    rows = [(name, g["detectable_difference"]) for name, g in _groups(s) if g.get("detectable_difference")]
    if not rows:
        return []
    out = ["", "Smallest detectable difference (a second run of the same size must differ by at least this much to "
           "be outside the noise at 95%): " + ("; ".join(f"{name} {_pct(d['value'])}" for name, d in rows))]
    out.append("Method (shown for the overall figure): " + rows[-1][1]["method"] + ".")
    if s["attempts"] > 1:
        out.append("Note: the overall (all) figure pools the seeds of every task, so differences between tasks "
                   "count as spread.")
    if any(d["floored"] for _n, d in rows):
        out.append("Floored (the observed spread is 0, so the largest possible spread was assumed): "
                   + ", ".join(n for n, d in rows if d["floored"]) + ".")
    return out


def _flaky_lines(s: dict[str, Any]) -> list[str]:
    if s["attempts"] <= 1:
        return []
    out = ["", "Flaky seeds (mixed outcomes across attempts):"]
    for name, g in _groups(s):
        f = g.get("flaky")
        if not f:
            continue
        seeds = ("" if f["mixed_seeds"] is None else
                 (": " + ", ".join((f"{m['task']} " if name == "all" else "") + f"seed {m['seed']} {m['label']}"
                                   for m in f["mixed_seeds"])) if f["mixed_seeds"] else "")
        out.append(f"- {name}: {f['mixed']} mixed, {f['always_passed']} always passed, {f['always_failed']} always "
                   f"failed (of {f['seeds_judged']} seeds){seeds}")
    return out


def render_summary(s: dict[str, Any]) -> str:
    """The summary as Markdown (also what the CLI prints)."""
    a = s["attempts"]
    out = [f"# Eval {s['run_id']}", "",
           f"agent `{s['agent']}`, split {s['split']}, {', '.join(s['tasks'])}, {s['seeds']} seeds x {a} "
           f"attempt(s); {s['overall']['episodes']} of {s['planned_episodes']} episodes recorded", ""]
    if "config" in s:
        out += [render_config(s["config"]), ""]
    out += [
           f"Pass rate over scored episodes; interval: 95% {s['overall']['interval_method']}. Unscored episodes "
           "(harness error, agent error, budget stop) are counted beside the rate, never in it.", "",
           "| task | passed | rate | 95% interval | unscored | pass@1..k | pass^1..k | mean steps | env s / agent s "
           "| cost |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for t, g in s["tasks"].items():
        out.append(_row(t, g, a))
    out.append(_row("**all**", s["overall"], a))
    if "arms_note" in s:
        out += ["", s["arms_note"]]
    out += _headroom_lines(s) + _detectable_lines(s) + _flaky_lines(s)
    out += ["", "Categories: " + (", ".join(f"{k} {v}" for k, v in s["overall"]["categories"].items()) or "-")]
    u = s["overall"]["usage"]
    if any(u.values()):
        out.append("Tokens: " + ", ".join(f"{k} {v:,}" for k, v in u.items()))
    if s.get("stopped"):
        out.append(f"Stopped early: {s['stopped']}.")
    if "cost_note" in s:
        out.append(s["cost_note"])
    if "budget" in s:
        b = s["budget"]
        out.append(f"Budget: spent ${b['spent_usd']:.4f} of ${b['cap_usd']:.2f}" + (" (stopped)" if b["stopped"]
                                                                                    else ""))
    if "noise" in s:
        n = s["noise"]["overall"]
        sp = n["spread"]
        out.append(f"Noise ({s['noise']['repeats']} repeats): flip rate {_pct(n['flip_rate'])} "
                   f"({n['flipped_seeds']}/{n['seeds_judged']} seeds); pass rate per repeat "
                   f"{', '.join(_pct(r) for r in n['repeat_pass_rates'])}; range {_pct(sp['range'])}")
    return "\n".join(out) + "\n"


# -- dry run --------------------------------------------------------------------------------------------------------
def dry_run_report(cfg: EvalConfig, prices: Prices | None = None) -> dict[str, Any]:
    """List the episodes and estimate calls, tokens and dollars. Starts no container, makes no call, never imports
    the SDK (the task generators are pure; the Claude agent module is read for its prompt sizes only)."""
    from statebench.eval import cost  # noqa: PLC0415

    prices = prices or Prices.load()
    check_config(cfg, prices)
    episodes = plan_episodes(cfg)
    model = agents_mod.model_of(cfg.agent)
    report: dict[str, Any] = {"agent": cfg.agent, "split": cfg.split, "episodes": len(episodes),
                              "tasks": {}, "budget_usd": cfg.budget_usd}
    sizes: list[tuple[int, int]] = []
    for t in cfg.tasks:
        if cfg.arms:
            per_seed = dict.fromkeys(cfg.seed_list(), _prompt_size(cfg, t, feedback.SIZING_SEED))
        else:
            per_seed = {s: _prompt_size(cfg, t, s) for s in cfg.seed_list()}
        report["tasks"][t] = {"seeds": [cfg.seed_list()[0], cfg.seed_list()[-1]], "attempts": cfg.attempts,
                              "episodes": len(per_seed) * cfg.attempts,
                              "max_steps": sorted({v[1] for v in per_seed.values()})}
        if cfg.seed_numbers is not None:
            report["tasks"][t]["seed_numbers"] = cfg.seed_list()
        sizes += [per_seed[s] for _t, s, _a in episodes if _t == t]
    if cfg.arms:
        report["arms"] = {**feedback.config_block(cfg.tasks), "sizing_seed": feedback.SIZING_SEED}
    if model is not None:
        chars, note = cost.system_tools_chars()
        est = cost.estimate(model, prices, sizes, system_tools=chars, system_tools_note=note)
        report["estimate"] = est.to_dict()
    return report


def render_dry_run(r: dict[str, Any]) -> str:
    out = [f"Dry run: agent {r['agent']}, split {r['split']}, {r['episodes']} episodes (no container started, no "
           "call made)"]
    for t, d in r["tasks"].items():
        seeds = " ".join(map(str, d["seed_numbers"])) if "seed_numbers" in d else f"{d['seeds'][0]}-{d['seeds'][1]}"
        out.append(f"  {t}: seeds {seeds} x {d['attempts']} attempt(s) = {d['episodes']} "
                   f"episodes, max_steps {', '.join(map(str, d['max_steps']))}")
    if "arms" in r:
        a = r["arms"]
        out.append(f"  feedback arms {a['version']}: by seed, then attempt, arm order shuffled (seed {a['order_seed']}); "
                   f"prompt sizes measured on dev seed {a['sizing_seed']}, no other seed generated")
    est = r.get("estimate")
    if est is None:
        out.append("Cost: $0 (scripted agent)")
        return "\n".join(out) + "\n"
    lo, hi = est["low"], est["high"]

    def side(name: str, c: dict[str, Any]) -> str:
        return (f"  {name}: {c['calls']:,} calls, input {c['input_tokens']:,} + cache write "
                f"{c['cache_write_tokens']:,} + cache read {c['cache_read_tokens']:,} tokens, output "
                f"{c['output_tokens']:,} tokens: ${c['usd']:,.2f}")

    out += [f"Estimated cost for {est['model']}: ${lo['usd']:,.2f} - ${hi['usd']:,.2f}", side("low", lo),
            side("high", hi), "Assumptions:"]
    out += [f"  - {a}" for a in est["assumptions"]]
    b = r.get("budget_usd")
    if b is not None:
        if hi["usd"] <= b:
            out.append(f"Budget ${b:,.2f}: covers even the high estimate.")
        elif lo["usd"] <= b:
            out.append(f"Budget ${b:,.2f}: between the low and high estimates; the run may stop early (unscored "
                       "episodes) if agents use many steps.")
        else:
            out.append(f"Budget ${b:,.2f}: below the low estimate; the run will likely stop early.")
    return "\n".join(out) + "\n"
