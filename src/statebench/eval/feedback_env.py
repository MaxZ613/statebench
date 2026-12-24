"""``FeedbackEnv``: ``Env`` for the arms of the three experiments in ``eval.feedback``. Host only.

The second-chance arms grade the first submit silently: the workspace is exported and graded by the same path as the
final grade, but the agent's container stays. An agent that stops without submitting counts as submitting. All of them
do the same work, off the episode's clock; the submit costs one step. The result is kept in ``trajectory()``
(``feedback``), never in an observation: the agent only gets the arm's fixed message, or nothing when the episode ends.
Only ``verdict`` ends on a right first submit.

The other arms end at their first submit, on the plain task's path. ``no_figure`` changes one file of the instance
before anything uses it, so the changed file is both what the workspace gets and what the grader protects.

In every arm a grader failure (an exception, or a ``grader_error`` result) raises ``GraderFailed``: the episode is
unscored.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from statebench.core.protected import GRADER_ERROR
from statebench.core.types import GradeResult, TaskInstance
from statebench.env import (END_CONTAINER_DEAD, END_MAX_STEPS, END_STOPPED, END_SUBMIT, REJECTED_EXIT, Env,
                            Observation)
from statebench.eval import feedback

# What each second-chance arm's agent is told after its first submit.
MESSAGES = {
    feedback.VERDICT: feedback.VERDICT_TEXT,
    feedback.NEUTRAL: feedback.NEUTRAL_TEXT,
    feedback.RECEIVED: feedback.RECEIVED_TEXT,
    feedback.CHECK: feedback.CHECK_TEXT,
    feedback.WRONG: feedback.WRONG_TEXT,
}


class GraderFailed(RuntimeError):
    """Our grader failed on an arm episode: nothing is known about the workspace, so the episode is not scored."""


class FeedbackEnv(Env):
    """``task`` is an arm name; ``clock`` must be pausable (``eval.run.PausableClock``)."""

    def __init__(self, task: str, *, clock: Any, **kw: Any) -> None:
        base, self.arm = feedback.split_name(task)
        if self.arm is None:
            raise ValueError(f"{task!r} is not a feedback arm")
        super().__init__(base, clock=clock, **kw)
        self.silent_grade_s = 0.0  # real seconds spent on the silent grade (the clock was paused)
        self._forget()

    def _forget(self) -> None:
        self._first: dict[str, Any] | None = None
        self._message_sent = False
        self._archives: list[str | None] = []  # sha256 of the workspace archive at each grade that worked

    def reset(self, seed: int) -> Observation:
        self._forget()
        self.silent_grade_s = 0.0
        return super().reset(seed)

    def _adapt(self, instance: TaskInstance) -> TaskInstance:
        return replace(instance, files=feedback.arm_files(self.arm, instance.files))

    def _prompt(self, instance: TaskInstance) -> str:
        return feedback.arm_prompt(self.arm, super()._prompt(instance))

    def _grade_workspace(self, runner: Any, instance: TaskInstance, *, keep: bool = False) -> GradeResult:
        result = super()._grade_workspace(runner, instance, keep=keep)
        if any(v.name == GRADER_ERROR for v in result.violations):
            raise GraderFailed(GRADER_ERROR)
        self._archives.append(getattr(getattr(runner, "last_export", None), "sha256", None))
        return result

    def _submit(self, ep: Any, start: float) -> Observation:
        if self.arm not in feedback.SECOND_CHANCE or self._first is not None:
            return super()._submit(ep, start)
        return self._first_submit(ep, start, "submit")

    def agent_stopped(self) -> Observation | None:
        ep = self._episode()
        if self.arm not in feedback.SECOND_CHANCE or self._first is not None or ep.end is not None:
            return None
        return self._first_submit(ep, self._clock(), "stop")

    def _first_submit(self, ep: Any, start: float, how: str) -> Observation:
        """``how``: ``submit`` (the tool) or ``stop`` (the agent stopped without it)."""
        paused_before = self._clock.agent_s
        try:
            with self._clock.paused():
                result = self._grade_workspace(ep.runner, ep.instance, keep=True)
        except Exception as exc:  # never a ValueError out of step(): that would read as the agent's bad action
            raise GraderFailed(f"the first submit's grade: {type(exc).__name__}: {exc}") from exc
        finally:
            self.silent_grade_s = self._clock.agent_s - paused_before
        end = None
        if self.arm == feedback.VERDICT and result.reward == 1.0:
            end = END_SUBMIT if how == "submit" else END_STOPPED
        elif getattr(ep.runner, "dead", False):
            end = END_CONTAINER_DEAD
        elif len(ep.steps) + 1 >= ep.instance.limits.max_steps:
            end = END_MAX_STEPS
        self._message_sent = end is None
        text = MESSAGES[self.arm] if self._message_sent else ""
        obs = Observation("submit" if how == "submit" else "message", text=text)
        self._record(ep, {"tool": how}, obs, start)
        self._first = {"how": how, "step": len(ep.steps), "at_s": round(start - ep.started, 6),
                       "grade_s": round(self.silent_grade_s, 6), "grade": result.to_dict()}
        if end is not None:
            self._end(ep, end)
        return obs

    def trajectory(self) -> dict[str, Any]:
        traj = super().trajectory()
        traj["feedback"] = {"arm": self.arm, "first": self._first}
        if self.arm in feedback.DOUBLE_CHECK_ARMS:
            traj["feedback"]["double_check"] = self._double_check(traj["steps"])
        return traj

    def _double_check(self, steps: list[dict[str, Any]]) -> dict[str, Any]:
        """What the double-check analysis needs besides the grades. A hash is null when that grade had no archive."""
        first = self._archives[0] if self._first is not None else None
        # a grade that failed left no entry, so a second entry is always the final grade's; an episode that ended
        # before a first submit has the final one only
        final = self._archives[-1] if len(self._archives) == (1 if self._first is None else 2) else None
        ran = sum(map(ran_command, steps[self._first["step"]:])) if self._message_sent else None
        return {"message_sent": self._message_sent, "commands_after": ran, "first_archive_sha256": first,
                "final_archive_sha256": final}


def ran_command(step: dict[str, Any]) -> bool:
    """Whether a recorded step ran a command: not a submit or stop, nor a command the environment refused."""
    obs = step["observation"]
    refused = (obs["exit_code"] in (None, REJECTED_EXIT) and obs["stderr"].startswith("[env: ")
               and "not run" in obs["stderr"])
    return step["action"]["tool"] == "bash" and not refused


def first_summary(first: dict[str, Any] | None) -> dict[str, Any] | None:
    """The first submit for the episode line (``None``: the episode ended before one)."""
    if first is None:
        return None
    grade = first["grade"]
    return {"reward": grade["reward"], "failed_checks": [c["name"] for c in grade["checks"] if not c["passed"]],
            "violations": [v["name"] for v in grade["violations"]],
            **{k: first[k] for k in ("how", "step", "at_s", "grade_s")}}
