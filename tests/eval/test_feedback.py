"""The feedback arms without Docker: the real runner, ``FeedbackEnv`` and Claude agent over a fake runner, a scripted
grader and a fake API client."""

from __future__ import annotations

import _thread
import json
import os
import threading
from dataclasses import replace

import pytest

from statebench.core.types import Check, GradeResult, Limits, Violation
from statebench.eval import claude_agent as ca
from statebench.eval import feedback
from statebench.eval.__main__ import main as cli_main
from statebench.eval.feedback import FORMS_TEXT, NEUTRAL_TEXT, VERDICT_TEXT
from statebench.eval.feedback_env import FeedbackEnv
from statebench.eval.run import (ConfigError, EvalConfig, PausableClock, ResumeError, dry_run_report, plan_episodes,
                                 render_dry_run, run_eval)
from statebench.tasks.sqlite_etl_hard import task as etl
from statebench.tasks.toy_sum import grading as toy_grading
from tests.eval._fakes import Factory as PlainFactory
from tests.eval._fakes import FakeRunner, FakeTime
from tests.eval.fake_anthropic import APIConnectionError, FakeClient, bash, check_pairing, response, text, thinking, tool, usage

V, N, F = (f"sqlite_etl_hard@{a}" for a in ("verdict", "neutral", "forms"))
MODEL = "claude:claude-haiku-5-5"
SECRET = "secret_check_alpha"
SECRET_VIOLATION = "secret_violation_beta"
SECRET_ERROR = "secret error text"
TEXTS_PIN = "3a2e1662bd17cdea89ca6c07937d4a5d7b4ced63e671bfd71655c9dfe909126c"


def grade_as(*rewards):
    """A grader that gives these rewards in turn; an exception is raised."""
    todo = list(rewards)

    def grader(runner, inst):
        r = todo.pop(0)
        if isinstance(r, BaseException):
            raise r
        return GradeResult.finalize([Check(SECRET, r == 1.0, "secret detail")],
                                    [] if r == 1.0 else [Violation(SECRET_VIOLATION, "secret")],
                                    grader_version="fake-1", task=inst.task, seed=inst.seed)

    grader.todo = todo
    return grader


class Factory:
    def __init__(self, grader, limits=None, grade_seconds=0.0):
        self.time, self.limits, self.envs, self.runners = FakeTime(), limits, [], []

        def timed(runner, inst):
            assert not runner.closed.is_set() or runner.dead
            self.time.t += grade_seconds
            return grader(runner, inst)

        self.grader = timed

    def __call__(self, name, clock):
        def make_runner(inst):
            self.runners.append(FakeRunner(inst, self.time, 1.0, {"die": lambda r: setattr(r, "dead", True)}))
            return self.runners[-1]

        env = FeedbackEnv(name, runner_factory=make_runner, grader=self.grader, clock=clock, run_id="unit")
        if self.limits is not None:
            real, limits = env.task, self.limits

            class Wrapped:
                prompt = staticmethod(real.prompt)

                def generate(self, seed):
                    return replace(real.generate(seed), limits=limits)

            env.task = Wrapped()
        self.envs.append(env)
        return env


def cfg(tmp_path, *names, **kw):
    base = {"agent": MODEL, "tasks": names, "seeds": 1, "out_dir": str(tmp_path), "run_id": "r1", "budget_usd": 5.0}
    base.update(kw)
    return EvalConfig(**base)


def play(tmp_path, monkeypatch, name, script, grader, **kw):
    """One episode of the real Claude agent; (line, trajectory, client, factory)."""
    client = FakeClient(script)
    monkeypatch.setattr(ca, "make_client", lambda: client)
    f = Factory(grader, **{k: kw.pop(k) for k in ("limits", "grade_seconds") if k in kw})
    res = run_eval(cfg(tmp_path, name, **kw), env_factory=f, clock_base=f.time)
    check_pairing(client)
    (line,) = res.lines
    with open(os.path.join(res.run_dir, "trajectories", f"{name}-0-0.json"), encoding="utf-8") as fh:
        return line, json.load(fh), client, f


def ls(i="t1"):
    return response([bash(i, "ls")], "tool_use")


def submit(i):
    return response([tool(i, "submit", {})], "tool_use")


def stop(msg="All done."):
    return response([text(msg)], "end_turn")


def last_user(client):
    return client.calls[-1]["messages"][-1]


# -- texts and names --------------------------------------------------------------------------------------------------
def test_the_messages_are_exactly_the_designs():
    assert VERDICT_TEXT == "Submission checked: the final files are not correct. You can keep working and submit again."
    assert NEUTRAL_TEXT == ("Submission received. This message does not say whether the final files are correct. You "
                            "can keep working and submit again.")


def test_the_texts_are_pinned_to_the_version():
    """An edit to any text must bump ARMS_VERSION and this pin together."""
    assert (feedback.ARMS_VERSION, feedback.texts_sha256(feedback.FEEDBACK_ARMS)) == ("feedback-1", TEXTS_PIN)


def test_names():
    assert feedback.split_name(V) == ("sqlite_etl_hard", "verdict")
    assert feedback.split_name("toy_sum") == ("toy_sum", None)
    for bad in ("toy_sum@verdict", "sqlite_etl_hard@", "sqlite_etl_hard@other", "@verdict", f"{V}@forms"):
        with pytest.raises(feedback.ArmError):
            feedback.split_name(bad)


def test_the_registry_still_refuses_arm_names():
    from statebench.core import registry
    with pytest.raises(registry.UnknownTaskError):
        registry.load_task(V)


# -- the two second-chance arms ----------------------------------------------------------------------------------------
def test_verdict_wrong_then_right(tmp_path, monkeypatch):
    line, traj, client, f = play(tmp_path, monkeypatch, V, [ls(), submit("t2"), ls("t3"), submit("t4")],
                                 grade_as(0.0, 1.0))
    assert client.calls[2]["messages"][-1] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t2", "content": VERDICT_TEXT}]}
    assert line["scored"] and line["reward"] == 1.0 and line["end"] == "submit" and line["steps"] == 4
    assert line["task"] == V and line["arm"] == "verdict" and line["category"] == "pass"
    first = line["first"]
    assert (first["reward"], first["failed_checks"], first["violations"]) == (0.0, [SECRET], [SECRET_VIOLATION])
    assert first["how"] == "submit" and first["step"] == 2 and first["at_s"] == 1.0
    assert traj["env"]["feedback"]["first"]["grade"]["reward"] == 0.0 and traj["env"]["grade"]["reward"] == 1.0
    assert f.runners[0].commands == ["ls", "ls"] and f.runners[0].closed.is_set()


def test_verdict_right_ends_the_episode_as_a_submit(tmp_path, monkeypatch):
    g = grade_as(1.0, 1.0)
    line, _t, client, _f = play(tmp_path, monkeypatch, V, [ls(), submit("t2")], g)
    assert len(client.calls) == 2 and line["end"] == "submit" and line["first"]["reward"] == 1.0
    assert line["reward"] == 1.0 and g.todo == []  # graded twice: the final grade is independent


@pytest.mark.parametrize("first", [0.0, 1.0])
def test_neutral_says_the_same_whatever_the_grade(tmp_path, monkeypatch, first):
    line, _t, client, _f = play(tmp_path, monkeypatch, N, [submit("t1"), submit("t2")], grade_as(first, 0.0))
    assert last_user(client)["content"] == [{"type": "tool_result", "tool_use_id": "t1", "content": NEUTRAL_TEXT}]
    assert len(client.calls) == 2 and line["end"] == "submit" and line["steps"] == 2
    assert line["first"]["reward"] == first and line["reward"] == 0.0


def test_the_requests_match_until_the_first_submit_and_match_the_plain_task(tmp_path, monkeypatch):
    script = [ls(), ls("t2"), submit("t3")]
    calls = {}
    for name in (V, N):
        *_, client, _f = play(tmp_path / name, monkeypatch, name, [*script, stop()], grade_as(0.0, 0.0))
        calls[name] = client.calls
    assert calls[V][:3] == calls[N][:3] and calls[V][3] != calls[N][3]
    plain = plain_calls(tmp_path / "plain", monkeypatch, script)
    assert json.dumps(plain) == json.dumps(calls[V][:3])


def plain_calls(tmp_path, monkeypatch, script):
    """The plain task's requests, through a plain ``Env``."""
    from statebench.env import Env
    client = FakeClient(script)
    monkeypatch.setattr(ca, "make_client", lambda: client)
    t = FakeTime()
    run_eval(cfg(tmp_path, "sqlite_etl_hard"), clock_base=t, env_factory=lambda name, clock: Env(
        name, runner_factory=lambda inst: FakeRunner(inst, t, 1.0, {}), grader=grade_as(0.0), clock=clock))
    return client.calls


@pytest.mark.parametrize("name, message", [(V, VERDICT_TEXT), (N, NEUTRAL_TEXT)])
def test_a_stop_without_submit_gets_the_message_once(tmp_path, monkeypatch, name, message):
    line, traj, client, _f = play(tmp_path, monkeypatch, name, [ls(), stop(), ls("t2"), stop("Really done.")],
                                  grade_as(0.0, 0.0))
    assert client.calls[2]["messages"][-1] == {"role": "user", "content": message}
    assert len(client.calls) == 4 and line["end"] == "stopped" and line["first"]["how"] == "stop"
    assert [s["action"]["tool"] for s in traj["env"]["steps"]] == ["bash", "stop", "bash"]


def test_a_right_stop_in_the_verdict_arm_ends_the_episode(tmp_path, monkeypatch):
    line, _t, client, _f = play(tmp_path, monkeypatch, V, [stop()], grade_as(1.0, 1.0))
    assert len(client.calls) == 1 and line["end"] == "stopped" and line["reward"] == 1.0


@pytest.mark.parametrize("reply", [[], [thinking()], [text("")], [thinking(), text(" \n")]])
def test_a_stop_with_no_text_is_not_sent_back(tmp_path, monkeypatch, reply):
    _l, traj, client, _f = play(tmp_path, monkeypatch, N, [ls(), response(reply, "end_turn"), stop()],
                                grade_as(0.0, 0.0))
    sent = last_messages(client)
    assert [m["role"] for m in sent] == ["user", "assistant", "user", "user"] and sent[-1]["content"] == NEUTRAL_TEXT
    assert traj["agent"][3] == {"role": "assistant", "content": reply}  # the transcript keeps it


def test_a_stop_after_cut_replies_answers_the_cut_call(tmp_path, monkeypatch):
    cut = [response([bash(f"c{i}", "cat <<X")], "max_tokens") for i in range(3)]
    _l, _t, client, _f = play(tmp_path / "b", monkeypatch, N, [*cut, stop()], grade_as(0.0, 0.0))
    content = last_user(client)["content"]
    assert content[0]["tool_use_id"] == "c2" and content[-1] == {"type": "text", "text": NEUTRAL_TEXT}


def last_messages(client):
    return client.calls[-1]["messages"]


def test_the_silent_grade_costs_a_step_but_no_clock_time(tmp_path, monkeypatch):
    limits = Limits(command_timeout_s=10, max_steps=5, wall_clock_s=30)
    line, _t, _c, _f = play(tmp_path, monkeypatch, N, [ls(), submit("t2"), ls("t3"), submit("t4")],
                            grade_as(0.0, 0.0), limits=limits, grade_seconds=100.0)
    assert line["end"] == "submit" and line["steps"] == 4
    assert line["first"]["grade_s"] == 100.0 and line["agent_s"] == 0.0
    assert line["env_s"] == 102.0  # two commands, plus the final grade, which was always counted here


@pytest.mark.parametrize("name", [V, N])
def test_limits(tmp_path, monkeypatch, name):
    limits = Limits(command_timeout_s=10, max_steps=2, wall_clock_s=30)
    # a limit before the first submit: one state, no first result
    line, _t, client, _f = play(tmp_path / "a", monkeypatch, name, [ls(), ls("t2")], grade_as(0.0), limits=limits)
    assert line["end"] == "max_steps" and line["first"] is None and line["scored"]
    # the first submit is the last step: the agent gets nothing more, and hears nothing
    line, traj, client, _f = play(tmp_path / "b", monkeypatch, name, [ls(), submit("t2")], grade_as(0.0, 0.0),
                                  limits=limits)
    assert line["end"] == "max_steps" and line["first"]["reward"] == 0.0 and len(client.calls) == 2
    assert traj["env"]["steps"][-1]["observation"]["text"] == ""


@pytest.mark.parametrize("name", [V, N])
@pytest.mark.parametrize("failure", ["raise", "value_error", "result"])
def test_a_grader_failure_at_the_first_submit_is_unscored(tmp_path, monkeypatch, name, failure):
    def result(runner, inst):
        return GradeResult.finalize([], [Violation("grader_error", "TypeError")], grader_version="x", task=inst.task,
                                    seed=inst.seed)

    g = {"raise": grade_as(RuntimeError(SECRET_ERROR)), "value_error": grade_as(ValueError(SECRET_ERROR)),
         "result": result}[failure]
    line, traj, client, _f = play(tmp_path, monkeypatch, name, [submit("t1")], g)
    assert not line["scored"] and line["category"] == "harness_error" and line["error"] == "GraderFailed"
    assert line["reward"] is None and line["first"] is None and len(client.calls) == 1
    assert SECRET_ERROR not in json.dumps(traj["agent"])


@pytest.mark.parametrize("name, n", [(V, 1), (F, 0)])
def test_a_grader_error_at_the_end_is_unscored_in_every_arm(tmp_path, monkeypatch, name, n):
    ok = grade_as(*[0.0] * n)

    def g(runner, inst):
        if ok.todo:
            return ok(runner, inst)
        return GradeResult.finalize([], [Violation("grader_error", "TypeError")], grader_version="x", task=inst.task,
                                    seed=inst.seed)

    line, *_ = play(tmp_path, monkeypatch, name, [submit("t1"), submit("t2")][:n + 1], g)
    assert not line["scored"] and line["category"] == "harness_error"


def test_a_container_that_dies_before_the_first_submit_ends_the_episode_there(tmp_path, monkeypatch):
    line, _t, _c, _f = play(tmp_path, monkeypatch, N, [response([bash("t1", "die")], "tool_use")], grade_as(0.0))
    assert line["end"] == "container_dead" and line["first"] is None and line["reward"] == 0.0


@pytest.mark.parametrize("name", [V, N])
def test_a_container_that_dies_during_the_silent_grade_ends_the_episode(tmp_path, monkeypatch, name):
    def g(runner, inst):  # what the real path gives when the export finds the container dead
        runner.dead = True
        return GradeResult.finalize([], [Violation("container_dead")], grader_version="x", task=inst.task,
                                    seed=inst.seed)

    line, traj, client, _f = play(tmp_path, monkeypatch, name, [submit("t1")], g)
    assert line["end"] == "container_dead" and line["scored"] and line["reward"] == 0.0 and len(client.calls) == 1
    assert line["first"]["violations"] == ["container_dead"]
    assert traj["env"]["steps"][-1]["observation"]["text"] == ""


def test_a_budget_stop_after_the_first_submit_is_unscored_and_replayed_on_resume(tmp_path, monkeypatch):
    # a call may cost up to 1.04c with 20,000 output tokens; the second is not covered once the first cost 0.9c
    big = response([tool("t1", "submit", {})], "tool_use", use=usage(100, 17_500))
    line, *_ = play(tmp_path, monkeypatch, V, [big], grade_as(0.0), budget_usd=0.0125, max_tokens=20_000)
    assert line["category"] == "budget_stop" and not line["scored"] and line["first"]["reward"] == 0.0
    line, *_ = play(tmp_path, monkeypatch, V, [submit("t1"), submit("t2")], grade_as(0.0, 1.0), budget_usd=5.0,
                    max_tokens=20_000, resume=str(tmp_path / "r1"))
    assert line["scored"] and line["reward"] == 1.0


def test_ctrl_c_during_the_silent_grade_drops_the_episode(tmp_path):
    started = threading.Event()

    def g(runner, inst):
        started.set()
        _thread.interrupt_main()
        assert runner.closed.wait(10)  # the runner closes every container
        raise RuntimeError("the container is gone")

    with pytest.raises(KeyboardInterrupt):
        run_eval(cfg(tmp_path, V, agent="null", budget_usd=None), env_factory=Factory(g))
    assert started.is_set() and (tmp_path / "r1" / "episodes.jsonl").read_text(encoding="utf-8") == ""


def test_nothing_hidden_reaches_the_agent_or_its_container(tmp_path, monkeypatch):
    """In any request or command: no reward, check, violation, arm name, params or error text."""
    inst = etl.generate(0)
    hidden = [SECRET, SECRET_VIOLATION, "secret", "reward", "grade", "verdict", "neutral", "forms\"", "@", "feedback",
              "arm", inst.variant, inst.params["answer_sha256"],
              *[t["rows_sha256"] for t in inst.params["tables"].values()]]
    for name in (V, N, F):
        script = [ls(), submit("t2"), ls("t3"), submit("t4")] if name != F else [ls(), submit("t2")]
        _l, traj, client, f = play(tmp_path / name, monkeypatch, name, script, grade_as(0.0, 0.0))
        seen = json.dumps(client.calls) + json.dumps(traj["agent"]) + json.dumps(traj["env"]["prompt"])
        for word in hidden:
            assert word not in seen.replace("standard", "").replace("harm", ""), (name, word)
        assert f.runners[0].commands == (["ls"] if name == F else ["ls", "ls"])  # nothing else ran there
        inst0 = f.runners[0].instance
        assert (inst0.task, inst0.files) == ("sqlite_etl_hard", inst.files)


def test_the_agent_gets_only_the_message_in_its_observation():
    env = FeedbackEnv(V, runner_factory=lambda i: FakeRunner(i, FakeTime(), 1.0, {}), grader=grade_as(0.0, 0.0),
                      clock=PausableClock())
    env.reset(0)
    obs, done, info = env.step({"tool": "submit"})
    assert not done and set(info) == {"steps", "elapsed_s"}
    assert obs.to_dict() == {"kind": "submit", "text": VERDICT_TEXT, "exit_code": None, "stdout": "", "stderr": "",
                             "timed_out": False, "truncated": False}
    env.close()


# -- the forms arm ------------------------------------------------------------------------------------------------------
def test_the_forms_arm_adds_the_list_to_the_prompt_only(tmp_path, monkeypatch):
    line, traj, client, f = play(tmp_path, monkeypatch, F, [submit("t1")], grade_as(0.0))
    prompt = etl.prompt(etl.generate(0))
    assert traj["env"]["prompt"] == f"{prompt}\n\n{FORMS_TEXT}"
    assert client.calls[0]["messages"][0]["content"].startswith(f"{prompt}\n\n{FORMS_TEXT}\n\nLimits: at most 60 ")
    assert line["end"] == "submit" and line["arm"] == "forms" and "first" not in line and line["steps"] == 1
    assert f.runners[0].instance.files == etl.generate(0).files  # nothing new in docs/


# -- the run ------------------------------------------------------------------------------------------------------------
def scripted(tmp_path, *names, rewards=1.0, **kw):
    f = Factory(lambda r, i: grade_as(rewards)(r, i))
    return run_eval(cfg(tmp_path, *names, agent="null", budget_usd=None, **kw), env_factory=f)


def test_the_order_is_by_seed_then_attempt_with_the_arms_shuffled(tmp_path):
    c = cfg(tmp_path, V, N, F, seeds=30, attempts=3, first=1020)
    plan = plan_episodes(c)
    assert len(plan) == 270 and [(s, a) for _n, s, a in plan[::3]] == [(s, a) for s in range(1020, 1050)
                                                                       for a in range(3)]
    groups = [tuple(n for n, _s, _a in plan[i:i + 3]) for i in range(0, 270, 3)]
    assert all(set(g) == {V, N, F} for g in groups) and len(set(groups)) == 6  # every order occurs
    assert plan == plan_episodes(replace(c, tasks=(F, V, N)))  # fixed, whatever order the arms are named in


def test_a_plain_run_keeps_its_order_and_config(tmp_path):
    c = EvalConfig(agent="oracle", tasks=("toy_sum", "git_repair"), seeds=2, attempts=2)
    assert plan_episodes(c) == [(t, s, a) for t in c.tasks for s in (0, 1) for a in (0, 1)]
    assert set(c.identity()) == {"agent", "tasks", "seeds", "first", "split", "attempts", "final", "kind",
                                 "tasks_dir", "max_tokens", "effort"}


def test_a_folder_written_before_the_arms_existed_still_resumes(tmp_path):
    """The config as an old run wrote it, key for key."""
    old = {"agent": "null", "attempts": 1, "budget_usd": None, "created": "2026-12-16T00:00:00+00:00", "effort": None,
           "final": False, "first": 0, "grader_versions": {"toy_sum": toy_grading.GRADER_VERSION}, "kind": "run",
           "max_tokens": None, "run_id": "old", "seeds": 1, "split": "dev", "tasks": ["toy_sum"], "tasks_dir": None,
           "workers": 1}
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "config.json").write_text(json.dumps(old), encoding="utf-8")
    res = run_eval(EvalConfig(agent="null", tasks=("toy_sum",), seeds=1, resume=str(tmp_path / "old")),
                   env_factory=PlainFactory())
    assert res.ran == 1 and "arm" not in res.lines[0] and "first" not in res.lines[0]


@pytest.mark.parametrize("change, why", [
    ({"split": "heldout", "final": True}, "dev split only"), ({"split": "train"}, "dev split only"),
    ({"tasks": (V, "toy_sum")}, "mixed"), ({"tasks": ("toy_sum@verdict",)}, "unknown feedback arm"),
    ({"kind": "noise", "attempts": 2}, "noise")])
def test_refused_configs(tmp_path, change, why):
    with pytest.raises(ConfigError, match=why):
        run_eval(replace(cfg(tmp_path, V), **change))
    assert os.listdir(tmp_path) == []


def test_resume_plays_only_what_is_missing_in_every_arm(tmp_path):
    res = scripted(tmp_path, V, N, F, seeds=2, attempts=2)
    path = os.path.join(res.run_dir, "episodes.jsonl")
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    assert len(lines) == 12
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(lines[:5])
    again = scripted(tmp_path, V, N, F, seeds=2, attempts=2, resume=res.run_dir)
    assert (again.ran, again.skipped) == (7, 5) and len(again.lines) == 12
    assert len(os.listdir(os.path.join(res.run_dir, "trajectories"))) == 12
    assert again.summary["tasks"].keys() == {V, N, F} and "arms_note" in again.summary


@pytest.mark.parametrize("attr, value", [("VERDICT_TEXT", "Wrong."), ("ARMS_VERSION", "feedback-2"),
                                         ("FORMS_TEXT", "-"), ("ORDER_SEED", 1)])
def test_resume_refuses_changed_arms(tmp_path, monkeypatch, attr, value):
    res = scripted(tmp_path, V)
    monkeypatch.setattr(feedback, attr, value)
    with pytest.raises(ResumeError, match="feedback_arms"):
        scripted(tmp_path, V, resume=res.run_dir)


def test_an_unscored_arm_episode_is_retried_once(tmp_path, monkeypatch):
    for n in range(3):
        client = FakeClient([APIConnectionError("x")] * 3)
        monkeypatch.setattr(ca, "make_client", lambda c=client: c)
        monkeypatch.setattr(ca, "_sleep", lambda _s: None)
        kw = {"resume": str(tmp_path / "r1"), "retry_unscored": True} if n else {}
        res = run_eval(cfg(tmp_path, V, **kw), env_factory=Factory(grade_as()))
        assert res.ran == (1 if n < 2 else 0), n
        assert res.lines[0]["category"] == "agent_error:api_error"


def test_the_dry_run_plans_the_experiment_without_generating_its_seeds(tmp_path, monkeypatch, capsys):
    real, made = etl.generate, []
    monkeypatch.setattr(etl, "generate", lambda s: made.append(s) or real(s))
    r = dry_run_report(cfg(tmp_path, V, N, F, seeds=30, attempts=3, first=1020))
    assert set(made) == {feedback.SIZING_SEED} and r["episodes"] == 270 and r["estimate"]["episodes"] == 270
    assert "270 episodes" in render_dry_run(r) and "arm order shuffled" in render_dry_run(r)
    code = cli_main(["run", "--agent", MODEL, "--task", V, "--task", N, "--task", F, "--seeds", "1", "--budget-usd",
                     "1", "--dry-run"])
    assert code == 0 and "3 episodes" in capsys.readouterr().out


# -- other readers --------------------------------------------------------------------------------------------------------
def test_the_other_readers_of_run_folders(tmp_path):
    """The SFT export leaves arm episodes out by name; the advantage groups keep the arms apart."""
    from pathlib import Path

    from statebench.analysis.advantages import build_groups, load_episodes
    from statebench.export import sft
    res = scripted(tmp_path, V, N, F, attempts=2)
    counts = sft.export([res.run_dir], str(tmp_path / "o.jsonl"))
    assert counts["episodes"] == counts["skipped_feedback_arm"] == 6 and counts["kept"] == 0
    kept, _skipped = load_episodes([Path(res.run_dir)])
    assert [(g["task"], g["n"]) for g in build_groups(kept)] == [(F, 2), (N, 2), (V, 2)]
