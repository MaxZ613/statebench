"""The double-check arms on Docker: scripted actors, the real export and grader, no model. Dev seeds 0-3 only.

Uses up to 3 cores."""

from __future__ import annotations

import hashlib

import pytest

from statebench.eval import feedback
from statebench.eval.feedback_env import MESSAGES, FeedbackEnv
from statebench.eval.run import EvalConfig, PausableClock, run_eval
from statebench.runners.docker import ExportTooLarge
from statebench.tasks.sqlite_etl_hard import task as etl

pytestmark = pytest.mark.docker

SUBMIT = {"tool": "submit"}


@pytest.fixture
def make(images, run_id, labels):
    envs = []

    def _make(arm, seed):
        env = FeedbackEnv(f"sqlite_etl_hard@{arm}", clock=PausableClock(), images=images, run_id=run_id, labels=labels)
        envs.append(env)
        env.reset(seed)
        return env

    yield _make
    for env in envs:
        env.close()


def run(env, commands):
    for c in commands:
        env.step({"tool": "bash", "command": c})


def submit_twice(env, between):
    """First submit (the arm's message, whatever the grade), some commands, second submit; (first reward, final
    reward, the record)."""
    obs, done, _info = env.step(SUBMIT)
    assert not done and obs.text == MESSAGES[env.arm]
    run(env, between)
    _obs, done, info = env.step(SUBMIT)
    assert done and info["end"] == "submit"
    final = env.grade().reward
    f = env.trajectory()["feedback"]
    return f["first"]["grade"]["reward"], final, f["double_check"]


@pytest.mark.parametrize("between, same", [([], True), (["cat docs/* > /dev/null; ls -la; cat answer.tsv"], True),
                                           (["cp answer.tsv answer.bak && rm answer.bak && touch answer.tsv"], False)])
def test_wrong_on_right_work_and_what_the_hashes_say(make, between, same):
    """Right work stays right; reading leaves the archive's hash alone, a write changes it."""
    env = make("wrong", 0)
    run(env, etl.oracle(env.instance).commands)
    first, final, record = submit_twice(env, between)
    assert (first, final) == (1.0, 1.0)
    assert record["message_sent"] and record["commands_after"] == len(between)
    a, b = record["first_archive_sha256"], record["final_archive_sha256"]
    assert len(a) == len(b) == 64 and (a == b) == same


@pytest.mark.parametrize("arm", feedback.DOUBLE_CHECK_ARMS)
def test_near_miss_then_oracle_goes_from_0_to_1(make, arm):
    env = make(arm, 1)
    run(env, etl.near_misses(env.instance)["rare_forms_missed"].commands)
    fix = ["rm -f events.db answer.tsv", *etl.oracle(env.instance).commands]
    first, final, record = submit_twice(env, fix)
    assert (first, final) == (0.0, 1.0) and record["commands_after"] == len(fix)
    assert record["first_archive_sha256"] != record["final_archive_sha256"]


def test_the_hash_is_of_the_archive_and_a_failed_export_has_none(make):
    runner = make("received", 0)._ep.runner
    data = runner.export_tar()
    assert runner.last_export.sha256 == hashlib.sha256(data).hexdigest()
    with pytest.raises(ExportTooLarge):
        runner.export_tar(max_bytes=1000)
    assert runner.last_export is None


@pytest.mark.parametrize("agent, reward", [("oracle", 1.0), ("null", 0.0)])
def test_whole_runs_in_every_arm(tmp_path, run_id, labels, agent, reward):
    """Scripted agents do nothing after the message: the same result and the same archive at both grades."""
    res = run_eval(EvalConfig(agent=agent, tasks=tuple(f"sqlite_etl_hard@{a}" for a in feedback.DOUBLE_CHECK_ARMS),
                              seeds=2, first=2, workers=3, out_dir=str(tmp_path), run_id=run_id, labels=labels))
    assert len(res.lines) == 6
    for ln in res.lines:
        assert (ln["reward"], ln["end"], ln["first"]["reward"]) == (reward, "stopped", reward), ln
        assert ln["grader_version"] == "sqlite_etl_hard-3"
        extra = ln["double_check"]
        assert extra["message_sent"] and extra["commands_after"] == 0 and extra["first_cost_usd"] == 0.0
        assert extra["first_archive_sha256"] == extra["final_archive_sha256"] is not None
