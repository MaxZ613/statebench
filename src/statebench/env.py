"""The environment (``docs/architecture.md``, "Environment"): ``reset / step / grade / close`` over ``DockerRunner``.
Host only.

    with Env("toy_sum") as env:
        obs = env.reset(seed)                       # the prompt
        obs, done, info = env.step({"tool": "bash", "command": "ls"})
        ...
        result = env.grade()                         # GradeResult; ends the episode if it is still running

- **Actions:** ``{"tool": "bash", "command": str}`` or ``{"tool": "submit"}``. Anything else raises ``ValueError``
  (a harness bug, not an agent move). A command the sandbox can't take (a NUL byte, text that isn't valid Unicode) is
  not run: its observation says so and it counts as a step.
- **Observations:** exit code, stdout and stderr (each cut at ``output_cap_bytes`` with a visible
  ``[truncated N bytes]`` marker, by the runner), ``timed_out`` when the command hit its timeout.
- **Limits** (``instance.limits``): every command gets ``min(command_timeout_s, time left)``; the episode ends after
  ``max_steps`` commands, or once ``wall_clock_s`` has passed since ``reset``. With ``cpu_budget_s`` set, the agent
  container's CPU time since ``reset`` (its cgroup: every process, background ones too) is read after each command
  (``info["cpu_s"]``, each step's ``cpu_s`` and the trajectory's ``cpu_s``, for audits); a command's timeout is also
  at most the CPU time left / ``cpus`` (it can't use more than that), and the episode ends once less than
  ``CPU_FLOOR_S`` is left, or when the usage can't be read (fail closed: ``cpu_unread`` in the trajectory). ``info["end"]`` says why it ended: ``submit``,
  ``max_steps``, ``wall_clock``, ``cpu_budget``, ``container_dead`` (the sandbox killed the container: memory, a failed
  cleanup), or ``stopped`` (``grade()`` was called while it was still running: harnesses end episodes when the agent
  stops, so grading never depends on a submit). A step after the end raises ``EpisodeOver``.
- **Grading** (``statebench.sandbox.grade``): the agent's processes are killed, ``/workspace`` is exported as a tar
  stream, the agent container is removed, and a fresh grader container grades the copy. Runs once per episode; a
  second call returns the cached result. An export the agent broke (dead container, too large, timed out) is reward
  0.0 with a named violation.
- ``close()`` removes the containers, also on errors; ``Env`` is a context manager. ``reset`` again starts a new
  episode in a new container (the old one is removed first).
- ``trajectory()``: JSON-safe data for stage 5 (task, seed, split, variant, image ids, run id, every action with its
  observation and timings, the end reason, the grade). It never holds the hidden params.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from statebench.core import registry
from statebench.core.types import CommandResult, GradeResult, TaskInstance
from statebench.runners.docker import ContainerDead, DockerRunner, check_label
from statebench.runners.local import RunnerError
from statebench.sandbox.grade import grade_in_container
from statebench.sandbox.images import Images, ensure_images

END_SUBMIT = "submit"
END_MAX_STEPS = "max_steps"
END_WALL_CLOCK = "wall_clock"
END_CPU_BUDGET = "cpu_budget"
CPU_FLOOR_S = 0.5  # with less CPU time than this left the episode ends (no command could do anything useful)
END_CONTAINER_DEAD = "container_dead"
END_STOPPED = "stopped"
REJECTED_EXIT = 126  # a command the sandbox would not take; it was never run


class EnvError(RuntimeError):
    """The environment was used out of order (``step`` before ``reset``, after ``close``, ...)."""


class EpisodeOver(EnvError):
    """``step`` after the episode ended."""


@dataclass(frozen=True)
class Observation:
    """What the agent sees after ``reset`` (``kind="prompt"``, the task text in ``text``) or a step (``"bash"``:
    exit code, output, ``timed_out``; ``"submit"``: nothing). ``user_text``: what the user says beside that result, as
    the user's own words and not as tool output; it is recorded only when there is any."""

    kind: str
    text: str = ""
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    truncated: bool = False
    user_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "text": self.text, "exit_code": self.exit_code, "stdout": self.stdout,
                "stderr": self.stderr, "timed_out": self.timed_out, "truncated": self.truncated,
                **({"user_text": self.user_text} if self.user_text else {})}

    @classmethod
    def from_command(cls, res: CommandResult) -> Observation:
        return cls("bash", exit_code=res.exit_code, stdout=res.stdout, stderr=res.stderr, timed_out=res.timed_out,
                   truncated=res.truncated)


@dataclass
class _Step:
    action: dict[str, Any]
    observation: Observation
    started_s: float  # since reset
    duration_s: float
    cpu_s: float | None = None  # with a CPU budget: the episode's CPU seconds after this step

    def to_dict(self) -> dict[str, Any]:
        out = {"action": dict(self.action), "observation": self.observation.to_dict(),
               "started_s": round(self.started_s, 6), "duration_s": round(self.duration_s, 6)}
        if self.cpu_s is not None:
            out["cpu_s"] = round(self.cpu_s, 6)
        return out


@dataclass
class _Episode:
    instance: TaskInstance
    prompt: str
    runner: Any
    started: float
    steps: list[_Step] = field(default_factory=list)
    end: str | None = None
    ended: float | None = None  # clock time the episode ended
    result: GradeResult | None = None
    grade_error: Exception | None = None
    image_ids: dict[str, str] = field(default_factory=dict)
    cpu_base: float = 0.0  # the container's CPU seconds when the episode started (setup excluded)
    cpu_used: float = 0.0  # since then, as of the last command
    cpu_unread: bool = False  # the episode ended because the CPU usage could not be read


def _check_action(action: Any) -> tuple[str, Any]:
    if not isinstance(action, dict):
        raise ValueError("an action must be a dict")
    tool = action.get("tool")
    if tool == "submit":
        if set(action) != {"tool"}:
            raise ValueError("a submit action has only 'tool'")
        return "submit", None
    if tool == "bash":
        if set(action) != {"tool", "command"} or not isinstance(action["command"], str):
            raise ValueError("a bash action is {'tool': 'bash', 'command': str}")
        return "bash", action["command"]
    raise ValueError(f"unknown tool {tool!r}; use 'bash' or 'submit'")


class Env:
    """One task's environment. ``runner`` must be ``"docker"``: model output never runs on the host."""

    def __init__(self, task: str, runner: str = "docker", *, images: Images | None = None,
                 run_id: str | None = None, labels: dict[str, str] | None = None,
                 output_cap_bytes: int | None = None, tasks_dir: str | None = None,
                 runner_factory: Callable[[TaskInstance], Any] | None = None,
                 grader: Callable[[Any, TaskInstance], GradeResult] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if runner != "docker":
            raise ValueError("Env runs agents in Docker only (runner='docker'); the local runner is for our own "
                             "scripted actors")
        self.task_name = task
        self.task: Any = self._load_task(task, tasks_dir)
        self.tasks_dir = tasks_dir
        self.run_id = check_label("run_id", run_id) if run_id is not None else f"env-{uuid.uuid4().hex[:12]}"
        self.labels = dict(labels or {})
        self._images = images
        self._output_cap = output_cap_bytes
        self._runner_factory = runner_factory
        self._grader = grader
        self._clock = clock
        self._ep: _Episode | None = None
        self._closed = False

    def _load_task(self, task: str, tasks_dir: str | None) -> ModuleType:
        """What gives ``generate(seed)`` and ``prompt(instance)``."""
        return registry.load_task(task, tasks_dir)

    # -- lifecycle -----------------------------------------------------------------------------------------------
    def __enter__(self) -> Env:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        """Remove the episode's container. Safe to call more than once."""
        self._closed = True
        self._close_runner()

    def _close_runner(self) -> None:
        ep = self._ep
        if ep is not None and ep.runner is not None:
            runner, ep.runner = ep.runner, None
            runner.close()

    def _make_runner(self, instance: TaskInstance):
        if self._runner_factory is not None:
            return self._runner_factory(instance)
        if self._images is None:
            self._images = ensure_images()
        kw = {} if self._output_cap is None else {"output_cap_bytes": self._output_cap}
        return DockerRunner(instance, images=self._images, run_id=self.run_id, labels=self.labels, **kw)

    # -- the episode ---------------------------------------------------------------------------------------------
    def reset(self, seed: int) -> Observation:
        """Start a new episode for ``seed`` in a fresh container; the first observation is the prompt."""
        if self._closed:
            raise EnvError("the environment is closed")
        self._close_runner()
        self._ep = None
        instance = self._adapt(self.task.generate(seed))
        prompt = self._prompt(instance)
        runner = self._make_runner(instance)  # starts the container, writes the files, runs setup
        cpu_base = 0.0
        if instance.limits.cpu_budget_s is not None:
            if not hasattr(runner, "cpu_usage_s"):
                runner.close()
                raise EnvError(f"{type(runner).__name__} can't measure CPU time; this task has a CPU budget")
            cpu_base = runner.cpu_usage_s()
        self._ep = _Episode(instance, prompt, runner, self._clock(),
                            image_ids=dict(getattr(runner, "image_ids", {}) or {}), cpu_base=cpu_base)
        return Observation("prompt", text=prompt)

    def _adapt(self, instance: TaskInstance) -> TaskInstance:
        """The instance everything uses: prompt, workspace and grader (a feedback arm may change a file)."""
        return instance

    def _prompt(self, instance: TaskInstance) -> str:
        """The task text the agent gets (a feedback arm may add to it)."""
        return self.task.prompt(instance)

    def _episode(self) -> _Episode:
        if self._closed:
            raise EnvError("the environment is closed")
        if self._ep is None:
            raise EnvError("call reset(seed) first")
        return self._ep

    @property
    def instance(self) -> TaskInstance:
        return self._episode().instance

    @property
    def done(self) -> bool:
        return self._episode().end is not None

    def _info(self, ep: _Episode) -> dict[str, Any]:
        info: dict[str, Any] = {"steps": len(ep.steps), "elapsed_s": self._clock() - ep.started}
        if ep.instance.limits.cpu_budget_s is not None:
            info["cpu_s"] = ep.cpu_used
        if ep.end is not None:
            info["end"] = ep.end
        return info

    def step(self, action: dict[str, Any]) -> tuple[Observation, bool, dict[str, Any]]:
        """One tool call: ``(observation, done, info)``."""
        ep = self._episode()
        if ep.end is not None:
            raise EpisodeOver(f"the episode has ended ({ep.end}); call reset(seed) for a new one")
        tool, command = _check_action(action)
        limits = ep.instance.limits
        start = self._clock()
        if tool == "submit":
            obs = self._submit(ep, start)
            return obs, ep.end is not None, self._info(ep)
        left = limits.wall_clock_s - (start - ep.started)
        if left <= 0:  # time ran out between steps: nothing runs (the attempt is still in the trajectory)
            obs = Observation("bash", exit_code=None, stderr="[env: the episode's wall-clock limit was reached; "
                                                              "the command was not run]")
            ep.steps.append(_Step({"tool": "bash", "command": command}, obs, start - ep.started, 0.0))
            self._end(ep, END_WALL_CLOCK)
            return obs, True, self._info(ep)
        budget = limits.cpu_budget_s
        if budget is not None and ep.cpu_used >= budget:  # defensive: the step that used it up ended the episode
            obs = Observation("bash", exit_code=None, stderr="[env: the episode's CPU budget was used up; "
                                                              "the command was not run]")
            ep.steps.append(_Step({"tool": "bash", "command": command}, obs, start - ep.started, 0.0))
            self._end(ep, END_CPU_BUDGET)
            return obs, True, self._info(ep)
        timeout = min(limits.command_timeout_s, left)
        if budget is not None:  # CPU time <= cpus x wall time: the command can't run past the budget
            timeout = min(timeout, max(budget - ep.cpu_used, CPU_FLOOR_S) / limits.cpus)
        try:
            res = ep.runner.run(command, timeout)
            obs = Observation.from_command(res)
        except ContainerDead:
            obs = Observation("bash", exit_code=None, stderr="[env: the sandbox container is gone]")
        except ValueError as exc:  # NUL byte, unencodable text: never reached the sandbox
            obs = Observation("bash", exit_code=REJECTED_EXIT,
                              stderr=f"[env: command rejected, not run: {type(exc).__name__}]")
        end_t = self._clock()
        ep.steps.append(_Step({"tool": "bash", "command": command}, obs, start - ep.started, end_t - start))
        unread = False
        if budget is not None and not getattr(ep.runner, "dead", False):
            try:
                ep.cpu_used = ep.runner.cpu_usage_s() - ep.cpu_base
            except ContainerDead:
                pass
            except RunnerError:  # fail closed: a budget that can't be read is spent (the agent may have caused it)
                unread = True
            ep.steps[-1].cpu_s = ep.cpu_used
        if getattr(ep.runner, "dead", False):
            self._end(ep, END_CONTAINER_DEAD)
        elif budget is not None and (unread or ep.cpu_used >= budget - CPU_FLOOR_S):
            if unread:
                ep.cpu_unread = True
            self._end(ep, END_CPU_BUDGET)
        elif end_t - ep.started >= limits.wall_clock_s:
            self._end(ep, END_WALL_CLOCK)
        elif len(ep.steps) >= limits.max_steps:
            self._end(ep, END_MAX_STEPS)
        return obs, ep.end is not None, self._info(ep)

    def _record(self, ep: _Episode, action: dict[str, Any], obs: Observation, start: float) -> None:
        """A step that ran no command."""
        ep.steps.append(_Step(action, obs, start - ep.started, 0.0))

    def _submit(self, ep: _Episode, start: float) -> Observation:
        """A submit ends the episode. (``eval.feedback_env`` gives some arms a second chance.)"""
        obs = Observation("submit")
        self._record(ep, {"tool": "submit"}, obs, start)
        self._end(ep, END_SUBMIT)
        return obs

    def agent_stopped(self) -> Observation | None:
        """The agent stopped without submitting. ``None``: that ends the episode (``grade()`` records ``stopped``). A
        feedback arm may return a message for the agent instead."""
        return None

    def _grade_workspace(self, runner: Any, instance: TaskInstance, *, keep: bool = False) -> GradeResult:
        """Export and grade; the agent container is removed after the export unless ``keep``."""
        if self._grader is not None:
            return self._grader(runner, instance)
        return grade_in_container(runner, instance, tasks_dir=self.tasks_dir, close_runner=not keep,
                                  labels=self.labels)

    def grade(self) -> GradeResult:
        """Grade the episode once (ending it first if it is still running); later calls return the cached result (also
        after ``close()``) or raise the cached error. A grading stopped by Ctrl-C is not cached, and can't be redone:
        the agent container is gone."""
        ep = self._ep
        if ep is not None and ep.result is not None:
            return ep.result
        if ep is not None and ep.grade_error is not None:
            raise ep.grade_error
        ep = self._episode()
        if ep.runner is None:
            raise EnvError("this episode's grading was interrupted; its container is gone (reset for a new episode)")
        if ep.end is None:
            self._end(ep, END_STOPPED)
        runner, ep.runner = ep.runner, None
        try:
            result = self._grade_workspace(runner, ep.instance)
        except Exception as exc:  # not BaseException: Ctrl-C is not the grade
            ep.grade_error = exc
            raise
        finally:
            runner.close()  # removed after the export (grade_in_container already did; close is idempotent)
        ep.result = result
        return result

    def _end(self, ep: _Episode, reason: str) -> None:
        ep.end = reason
        ep.ended = self._clock()

    def trajectory(self) -> dict[str, Any]:
        """The episode as JSON-safe data (never the hidden params). Also available after ``close()``."""
        if self._ep is None:
            raise EnvError("call reset(seed) first")
        ep = self._ep
        inst = ep.instance
        return {
            "task": inst.task, "seed": inst.seed, "split": inst.split, "variant": inst.variant,
            "run_id": self.run_id, "image_ids": dict(ep.image_ids),
            "limits": inst.limits.to_dict(),
            "prompt": ep.prompt,
            "steps": [s.to_dict() for s in ep.steps],
            "end": ep.end,
            **({"cpu_s": round(ep.cpu_used, 6), "cpu_unread": ep.cpu_unread}
               if inst.limits.cpu_budget_s is not None else {}),
            "elapsed_s": round((ep.ended if ep.ended is not None else self._clock()) - ep.started, 6),
            "grade": ep.result.to_dict() if ep.result is not None else None,
        }
