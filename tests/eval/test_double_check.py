"""The double-check experiment's arms (``@received``, ``@check``, ``@wrong``) without Docker: the real runner,
``FeedbackEnv`` and Claude agent over a fake runner, a scripted grader and a fake API client."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from statebench.core.types import GradeResult, Limits, Violation
from statebench.eval import claude_agent as ca
from statebench.eval import feedback, feedback_env
from statebench.eval.__main__ import main as cli_main
from statebench.eval.feedback import CHECK_TEXT, RECEIVED_TEXT, WRONG_TEXT
from statebench.eval.run import ConfigError, ResumeError, dry_run_report, plan_episodes, render_dry_run, run_eval
from statebench.runners.docker import DockerRunner
from statebench.tasks.sqlite_etl_hard import task as etl
from tests.eval.fake_anthropic import APIConnectionError, FakeClient, bash, response, tool, usage
from tests.eval.test_feedback import (MODEL, SECRET, SECRET_VIOLATION, TEXTS_PIN, Factory, cfg, grade_as, last_user, ls,
                                      plain_calls, play, scripted, stop, submit)

OLD = tuple(f"sqlite_etl_hard@{a}" for a in ("verdict", "neutral", "forms"))
NEW = N, K, F = tuple(f"sqlite_etl_hard@{a}" for a in ("received", "check", "wrong"))
MESSAGE = {N: "Submission received. You can keep working and submit again.",
           K: "Submission received. Please double-check the final files. You can keep working and submit again.",
           F: "Submission received. The final files are not correct. You can keep working and submit again."}
NEW_PIN = "78f94aad48ecd407af4c8dc786108c1fc461682523f497d705aea477e2316fd7"


def hashing(grader, *hashes):
    """The grader, with the export before each grade leaving this hash (None: no archive)."""
    todo = list(hashes)

    def g(runner, inst):
        h = todo.pop(0)
        runner.last_export = None if h is None else SimpleNamespace(sha256=h)
        return grader(runner, inst)

    return g


# -- texts, names, sets -----------------------------------------------------------------------------------------------
def test_the_messages_are_exactly_the_designs():
    assert (RECEIVED_TEXT, CHECK_TEXT, WRONG_TEXT) == (MESSAGE[N], MESSAGE[K], MESSAGE[F])


def test_check_and_wrong_are_received_plus_one_sentence():
    start, end = "Submission received. ", "You can keep working and submit again."
    assert RECEIVED_TEXT == start + end
    for text in (CHECK_TEXT, WRONG_TEXT):
        assert text.startswith(start) and text.endswith(" " + end)
        extra = text[len(start):-len(end) - 1]
        assert extra.endswith(".") and extra.count(".") == 1


def test_every_second_chance_arm_has_its_own_message():
    assert set(feedback_env.MESSAGES) == set(feedback.SECOND_CHANCE) and feedback.FORMS not in feedback_env.MESSAGES
    assert len(set(feedback_env.MESSAGES.values())) == 8  # wrong_only has the text of wrong, general of scratch


def test_each_set_is_pinned_to_its_version():
    """An edit to any text must bump its set's version and pin together."""
    assert feedback.config_block(NEW) == {"version": "double-check-1", "texts_sha256": NEW_PIN, "order_seed": 20261221}
    assert feedback.config_block(OLD) == {"version": "feedback-1", "texts_sha256": TEXTS_PIN, "order_seed": 20261221}
    assert feedback.config_block(NEW[:1]) == feedback.config_block(NEW)


@pytest.mark.parametrize("names", [(N, OLD[0]), (*NEW, *OLD), (OLD[2], F)])
def test_a_run_holds_arms_of_one_set_only(tmp_path, names):
    with pytest.raises(ConfigError, match="one experiment only"):
        run_eval(cfg(tmp_path, *names))
    assert list(tmp_path.iterdir()) == []


# -- the episode ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("first", [0.0, 1.0])
def test_the_message_is_always_sent_whatever_the_grade(tmp_path, monkeypatch, name, first):
    """A right first submit goes on too, in the ``wrong`` arm as well; the second submit ends the episode."""
    line, _t, client, _f = play(tmp_path, monkeypatch, name, [ls(), submit("t2"), ls("t3"), submit("t4")],
                                hashing(grade_as(first, 0.0), "aa", "bb"))
    assert client.calls[2]["messages"][-1] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t2", "content": MESSAGE[name]}]}
    assert len(client.calls) == 4 and line["end"] == "submit" and line["steps"] == 4
    assert line["first"]["reward"] == first and line["reward"] == 0.0 and line["scored"]
    extra = line["double_check"]
    cost = extra.pop("first_cost_usd")
    assert 0 < cost < line["cost_usd"]
    assert extra == {"message_sent": True, "commands_after": 1, "first_archive_sha256": "aa",
                     "final_archive_sha256": "bb"}


def test_the_first_cost_is_the_agents_after_its_first_submit(tmp_path, monkeypatch):
    """Two calls had been paid for when the first submit was made: the same as a run that has only those two."""
    line, *_ = play(tmp_path / "a", monkeypatch, N, [ls(), submit("t2"), ls("t3"), submit("t4")], grade_as(0.0, 0.0))
    short, *_ = play(tmp_path / "b", monkeypatch, OLD[0], [ls(), submit("t2")], grade_as(1.0, 1.0))
    assert line["double_check"]["first_cost_usd"] == short["cost_usd"]


def test_the_requests_match_up_to_the_message_and_match_the_plain_task(tmp_path, monkeypatch):
    script = [ls(), ls("t2"), submit("t3")]
    calls = {}
    for name in NEW:
        for first in (0.0, 1.0):
            *_, client, _f = play(tmp_path / name / str(first), monkeypatch, name, [*script, stop()],
                                  grade_as(first, 0.0))
            calls[name, first] = [json.dumps(c) for c in client.calls]
        assert calls[name, 0.0] == calls[name, 1.0]  # nothing in any request depends on the silent grade
    plain = [json.dumps(c) for c in plain_calls(tmp_path / "plain", monkeypatch, script)]
    assert calls[N, 0.0][:3] == calls[K, 0.0][:3] == calls[F, 0.0][:3] == plain
    # and the request that carries the message differs in nothing else
    for name in (K, F):
        assert calls[name, 0.0][3].replace(MESSAGE[name], MESSAGE[N]) == calls[N, 0.0][3] != calls[name, 0.0][3]


@pytest.mark.parametrize("name", NEW)
def test_a_stop_without_submit_gets_the_message_once(tmp_path, monkeypatch, name):
    line, _t, client, _f = play(tmp_path, monkeypatch, name, [ls(), stop(), stop("Really done.")],
                                hashing(grade_as(1.0, 1.0), "aa", "aa"))
    assert last_user(client) == {"role": "user", "content": MESSAGE[name]} and len(client.calls) == 3
    assert line["end"] == "stopped" and line["first"]["how"] == "stop" and line["reward"] == 1.0
    extra = line["double_check"]
    assert extra["message_sent"] and extra["commands_after"] == 0 and extra["first_cost_usd"] > 0
    assert extra["first_archive_sha256"] == extra["final_archive_sha256"] == "aa"


@pytest.mark.parametrize("name", NEW)
def test_a_limit_at_or_before_the_first_submit_means_no_message(tmp_path, monkeypatch, name):
    limits = Limits(command_timeout_s=10, max_steps=2, wall_clock_s=30)
    line, _t, client, _f = play(tmp_path / "at", monkeypatch, name, [ls(), submit("t2")],
                                hashing(grade_as(0.0, 0.0), "aa", "aa"), limits=limits)
    assert line["end"] == "max_steps" and line["first"]["reward"] == 0.0 and len(client.calls) == 2
    assert not line["double_check"]["message_sent"] and line["double_check"]["commands_after"] is None
    assert MESSAGE[name] not in json.dumps(client.calls)
    line, *_ = play(tmp_path / "before", monkeypatch, name, [ls(), ls("t2")], hashing(grade_as(0.0), "cc"),
                    limits=limits)
    assert line["end"] == "max_steps" and line["first"] is None and line["scored"]
    assert line["double_check"] == {"message_sent": False, "commands_after": None, "first_archive_sha256": None,
                                    "final_archive_sha256": "cc", "first_cost_usd": None}


def test_a_limit_after_the_message_is_graded(tmp_path, monkeypatch):
    limits = Limits(command_timeout_s=10, max_steps=3, wall_clock_s=30)
    line, *_ = play(tmp_path, monkeypatch, F, [ls(), submit("t2"), ls("t3")], grade_as(1.0, 0.0), limits=limits)
    assert line["end"] == "max_steps" and line["scored"] and line["reward"] == 0.0
    assert line["double_check"]["message_sent"] and line["double_check"]["commands_after"] == 1


def test_a_command_the_environment_refused_did_not_run(tmp_path, monkeypatch):
    """A NUL byte (exit 126, never run) counts as a step, not as a command run; a failing command does count."""
    def refuse(_r):
        raise ValueError("NUL")

    real = Factory.__call__

    def with_hook(self, name, clock):
        env = real(self, name, clock)
        make = env._runner_factory

        def hooked(inst):
            r = make(inst)
            r.hooks["bad"] = refuse
            return r

        env._runner_factory = hooked
        return env

    monkeypatch.setattr(Factory, "__call__", with_hook)
    script = [submit("t1"), response([bash("t2", "bad")], "tool_use"), submit("t3")]
    line, traj, *_ = play(tmp_path, monkeypatch, N, script, grade_as(0.0, 0.0))
    assert traj["env"]["steps"][1]["observation"]["exit_code"] == 126
    assert line["steps"] == 3 and line["double_check"]["commands_after"] == 0


@pytest.mark.parametrize("name", NEW)
def test_a_container_that_dies_in_the_silent_grade_gets_no_message_and_no_hash(tmp_path, monkeypatch, name):
    def g(runner, inst):
        runner.dead, runner.last_export = True, None
        return GradeResult.finalize([], [Violation("container_dead")], grader_version="x", task=inst.task,
                                    seed=inst.seed)

    line, _t, client, _f = play(tmp_path, monkeypatch, name, [submit("t1")], g)
    assert line["end"] == "container_dead" and line["scored"] and len(client.calls) == 1
    extra = line["double_check"]
    assert (extra["message_sent"], extra["first_archive_sha256"], extra["final_archive_sha256"]) == (False, None, None)


def test_a_failed_first_export_on_a_live_container_gives_null_and_the_message_is_still_sent(tmp_path, monkeypatch):
    line, *_ = play(tmp_path, monkeypatch, F, [submit("t1"), submit("t2")], hashing(grade_as(0.0, 1.0), None, "bb"))
    extra = line["double_check"]
    assert (extra["message_sent"], extra["first_archive_sha256"], extra["final_archive_sha256"]) == (True, None, "bb")


def test_a_budget_stop_after_the_message_is_replayed_whole_on_resume(tmp_path, monkeypatch):
    big = response([tool("t1", "submit", {})], "tool_use", use=usage(100, 17_500))  # the next call can't be covered
    line, *_ = play(tmp_path, monkeypatch, F, [big], hashing(grade_as(1.0), "aa"), budget_usd=0.0125, max_tokens=20_000)
    assert line["category"] == "budget_stop" and not line["scored"]
    assert line["double_check"]["message_sent"] and line["double_check"]["final_archive_sha256"] is None
    line, *_ = play(tmp_path, monkeypatch, F, [submit("t1"), submit("t2")], hashing(grade_as(1.0, 1.0), "cc", "cc"),
                    budget_usd=5.0, max_tokens=20_000, resume=str(tmp_path / "r1"))
    assert line["scored"] and line["double_check"]["first_archive_sha256"] == "cc"
    assert line["double_check"]["first_cost_usd"] < 0.01  # this episode's own, not the stopped one's


def test_a_failed_final_export_gives_null_not_the_first_hash(tmp_path, monkeypatch):
    line, *_ = play(tmp_path, monkeypatch, N, [submit("t1"), submit("t2")], hashing(grade_as(1.0, 0.0), "aa", None))
    assert line["double_check"]["first_archive_sha256"] == "aa" and line["double_check"]["final_archive_sha256"] is None


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("at", [0, 1])
def test_a_grader_failure_at_either_grade_is_unscored(tmp_path, monkeypatch, name, at):
    ok = grade_as(*[1.0] * at)

    def g(runner, inst):
        runner.last_export = SimpleNamespace(sha256="aa")
        if ok.todo:
            return ok(runner, inst)
        return GradeResult.finalize([], [Violation("grader_error", "TypeError")], grader_version="x", task=inst.task,
                                    seed=inst.seed)

    line, _t, client, _f = play(tmp_path, monkeypatch, name, [submit("t1"), submit("t2")][:at + 1], g)
    assert not line["scored"] and line["category"] == "harness_error" and len(client.calls) == at + 1
    assert line["double_check"]["message_sent"] == bool(at) and line["double_check"]["final_archive_sha256"] is None
    assert line["double_check"]["first_archive_sha256"] == ("aa" if at else None)


def test_the_silent_grade_costs_a_step_but_no_clock_time(tmp_path, monkeypatch):
    limits = Limits(command_timeout_s=10, max_steps=5, wall_clock_s=30)
    line, *_ = play(tmp_path, monkeypatch, F, [ls(), submit("t2"), ls("t3"), submit("t4")], grade_as(1.0, 1.0),
                    limits=limits, grade_seconds=100.0)
    assert line["end"] == "submit" and line["steps"] == 4 and line["first"]["grade_s"] == 100.0
    assert line["agent_s"] == 0.0


def test_nothing_hidden_reaches_the_agent_or_its_container(tmp_path, monkeypatch):
    """In any request or command: no hash, reward, check, violation, arm name or params."""
    inst = etl.generate(0)
    digests = "ab" * 32, "cd" * 32
    hidden = [SECRET, SECRET_VIOLATION, "secret", "reward", "grade", "@", "feedback", "sha256", *digests, "arm",
              inst.variant, inst.params["answer_sha256"], *[t["rows_sha256"] for t in inst.params["tables"].values()]]
    for name in NEW:
        _l, traj, client, f = play(tmp_path / name, monkeypatch, name, [ls(), submit("t2"), ls("t3"), submit("t4")],
                                   hashing(grade_as(1.0, 0.0), *digests))
        prompt = etl.prompt(inst)
        assert traj["env"]["prompt"] == prompt
        # the task's own prompt is public text; everything else the agent got is searched
        seen = (json.dumps(client.calls) + json.dumps(traj["agent"])).replace(json.dumps(prompt)[1:-1], "")
        for word in [*hidden, "received\"", "\"check", "\"wrong", "double_check"]:
            assert word not in seen.replace("standard", "").replace("harm", ""), (name, word)
        assert f.runners[0].commands == ["ls", "ls"]
        assert (f.runners[0].instance.task, f.runners[0].instance.files) == ("sqlite_etl_hard", inst.files)


# -- the archive hash -------------------------------------------------------------------------------------------------
def test_an_export_that_fails_forgets_the_one_before():
    r = object.__new__(DockerRunner)
    r._finalizer = lambda: None
    r._lock, r.last_export = threading.Lock(), SimpleNamespace(sha256="old")

    def unusable():
        raise RuntimeError("closed")

    r._check_usable = unusable
    with pytest.raises(RuntimeError):
        r.export_tar(max_bytes=1)
    assert r.last_export is None


# -- the run ----------------------------------------------------------------------------------------------------------
def test_the_old_arms_record_what_they_did(tmp_path, monkeypatch):
    line, traj, *_ = play(tmp_path, monkeypatch, OLD[1], [submit("t1"), submit("t2")], grade_as(0.0, 0.0))
    assert "double_check" not in line and set(traj["env"]["feedback"]) == {"arm", "first"}
    assert set(line["first"]) == {"reward", "failed_checks", "violations", "how", "step", "at_s", "grade_s"}


def test_an_old_arm_folder_resumes_with_its_old_config(tmp_path):
    """The config as the feedback experiment's run wrote it, key for key (with the null agent)."""
    old = {"agent": "null", "attempts": 1, "budget_usd": None, "created": "2026-12-22T07:11:08+00:00", "effort": None,
           "feedback_arms": {"order_seed": 20261221, "texts_sha256": TEXTS_PIN, "version": "feedback-1"},
           "final": False, "first": 0, "grader_versions": {t: "sqlite_etl_hard-3" for t in OLD}, "kind": "run",
           "max_tokens": None, "run_id": "old", "seeds": 1, "split": "dev", "tasks": list(OLD), "tasks_dir": None,
           "workers": 3}
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "config.json").write_text(json.dumps(old), encoding="utf-8")
    res = scripted(tmp_path, *OLD, resume=str(tmp_path / "old"))
    assert res.ran == 3 and "tools/feedback_analysis.py" in res.summary["arms_note"]


@pytest.mark.parametrize("attr, value", [("RECEIVED_TEXT", "Hm."), ("CHECK_TEXT", "Hm."), ("WRONG_TEXT", "Hm."),
                                         ("DOUBLE_CHECK_VERSION", "double-check-2"), ("ORDER_SEED", 1)])
def test_resume_refuses_changed_arms(tmp_path, monkeypatch, attr, value):
    res = scripted(tmp_path, N)
    monkeypatch.setattr(feedback, attr, value)
    with pytest.raises(ResumeError, match="feedback_arms"):
        scripted(tmp_path, N, resume=res.run_dir)


def test_a_change_to_one_set_leaves_the_other_alone(tmp_path, monkeypatch):
    old, new = scripted(tmp_path / "o", OLD[0]), scripted(tmp_path / "n", N)
    monkeypatch.setattr(feedback, "VERDICT_TEXT", "Hm.")
    assert scripted(tmp_path, N, resume=new.run_dir).skipped == 1
    monkeypatch.undo()
    monkeypatch.setattr(feedback, "WRONG_TEXT", "Hm.")
    assert scripted(tmp_path, OLD[0], resume=old.run_dir).skipped == 1


def test_an_unscored_episode_is_retried_once(tmp_path, monkeypatch):
    for n in range(3):
        client = FakeClient([submit("t1")] + [APIConnectionError("x")] * 3)
        monkeypatch.setattr(ca, "make_client", lambda c=client: c)
        monkeypatch.setattr(ca, "_sleep", lambda _s: None)
        kw = {"resume": str(tmp_path / "r1"), "retry_unscored": True} if n else {}
        res = run_eval(cfg(tmp_path, F, **kw), env_factory=Factory(grade_as(1.0)))
        assert res.ran == (1 if n < 2 else 0), n
        assert res.lines[0]["category"] == "agent_error:api_error" and res.lines[0]["first"]["reward"] == 1.0


def test_the_dry_run_plans_360_episodes_without_generating_its_seeds(tmp_path, monkeypatch, capsys):
    real, made = etl.generate, []
    monkeypatch.setattr(etl, "generate", lambda s: made.append(s) or real(s))
    c = cfg(tmp_path, *NEW, seeds=40, attempts=3, first=1050)
    r = dry_run_report(c)
    assert set(made) == {feedback.SIZING_SEED} and r["episodes"] == r["estimate"]["episodes"] == 360
    assert "360 episodes" in render_dry_run(r) and "feedback arms double-check-1" in render_dry_run(r)
    plan = plan_episodes(c)
    trios = [plan[i:i + 3] for i in range(0, 360, 3)]
    assert all({n for n, _s, _a in t} == set(NEW) and len({(s, a) for _n, s, a in t}) == 1 for t in trios)
    assert len({tuple(n for n, _s, _a in t) for t in trios}) == 6  # every order occurs
    code = cli_main(["run", "--agent", MODEL, "--task", ",".join(NEW), "--seeds", "1", "--budget-usd", "1",
                     "--dry-run"])
    assert code == 0 and "3 episodes" in capsys.readouterr().out


def test_the_other_readers_of_run_folders(tmp_path):
    from pathlib import Path

    from statebench.analysis.advantages import build_groups, load_episodes
    from statebench.export import sft
    res = scripted(tmp_path, *NEW, attempts=2)
    assert res.summary["tasks"].keys() == set(NEW) and "double_check_analysis.py" in res.summary["arms_note"]
    counts = sft.export([res.run_dir], str(tmp_path / "o.jsonl"))
    assert counts["episodes"] == counts["skipped_feedback_arm"] == 6 and counts["kept"] == 0
    kept, _skipped = load_episodes([Path(res.run_dir)])
    assert {(g["task"], g["n"]) for g in build_groups(kept)} == {(n, 2) for n in NEW}
