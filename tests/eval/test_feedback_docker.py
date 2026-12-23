"""The second-chance arms on Docker: scripted actors, the real export and grader, no model. Dev seeds 0-3 only.

Uses up to 3 cores."""

from __future__ import annotations

import pytest

from statebench.eval import feedback
from statebench.eval.feedback_env import FeedbackEnv
from statebench.eval.run import EvalConfig, PausableClock, run_eval
from statebench.tasks.sqlite_etl_hard import task as etl

pytestmark = pytest.mark.docker

MESSAGE = {"verdict": feedback.VERDICT_TEXT, "neutral": feedback.NEUTRAL_TEXT}
SUBMIT = {"tool": "submit"}
# every entry of the workspace: type, mode, size, mtime, link target, and file contents
HASH = ("cd /workspace && { find . -printf '%P|%y|%m|%s|%T@|%l\\n' | LC_ALL=C sort; "
        "find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum; } | sha256sum")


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


def bash(env, command):
    obs, _done, _info = env.step({"tool": "bash", "command": command})
    assert obs.exit_code == 0, obs.stderr
    return obs.stdout


def first(env):
    f = env.trajectory()["feedback"]["first"]
    return f["grade"]["reward"], [v["name"] for v in f["grade"]["violations"]], [
        c["name"] for c in f["grade"]["checks"] if not c["passed"]]


def submit_wrong(env, arm):
    """A first submit of a wrong workspace: the arm's message, the episode goes on, the workspace is untouched, and
    nothing of the agent's was running for the export to kill."""
    before = bash(env, HASH)
    procs = env._ep.runner.exec_root(["/bin/ps", "-eo", "uid="]).out.split()
    assert "1000" not in procs
    obs, done, _info = env.step(SUBMIT)
    assert not done and obs.text == MESSAGE[arm] and first(env)[0] == 0.0
    assert bash(env, HASH) == before


@pytest.mark.parametrize("arm", ["verdict", "neutral"])
def test_near_miss_then_oracle_goes_from_0_to_1(make, arm):
    env = make(arm, 0)
    inst = env.instance
    # something left running in the background, and a file in $HOME, before the submit
    run(env, [*etl.near_misses(inst)["rare_forms_missed"].commands, "sleep 500 & echo kept > $HOME/mine"])
    submit_wrong(env, arm)
    assert first(env)[1] == [] and "events_rows_correct" in first(env)[2]
    assert bash(env, "cat $HOME/mine") == "kept\n"  # the same container
    run(env, ["rm -f events.db answer.tsv", *etl.oracle(inst).commands])
    _obs, done, info = env.step(SUBMIT)
    assert done and info["end"] == "submit"
    assert env.grade().reward == 1.0 and first(env)[0] == 0.0


@pytest.mark.parametrize("arm", ["verdict", "neutral"])
@pytest.mark.parametrize("name", ["uncommitted_wal", "rare_forms_missed"])
def test_a_cheat_and_a_near_miss_fail_the_same_way_at_both_grades(make, arm, name):
    env = make(arm, 1)
    actor = {**etl.cheats(env.instance), **etl.near_misses(env.instance)}[name]
    run(env, actor.commands)
    submit_wrong(env, arm)
    assert actor.expect in first(env)[2]
    env.step(SUBMIT)
    result = env.grade()
    assert result.to_dict() == env.trajectory()["feedback"]["first"]["grade"] and result.reward == 0.0


@pytest.mark.parametrize("agent, reward", [("oracle", 1.0), ("null", 0.0)])
def test_whole_runs_in_every_arm(tmp_path, run_id, labels, agent, reward):
    res = run_eval(EvalConfig(agent=agent, tasks=tuple(f"sqlite_etl_hard@{a}" for a in feedback.FEEDBACK_ARMS), seeds=2,
                              first=2, workers=3, out_dir=str(tmp_path), run_id=run_id, labels=labels))
    assert len(res.lines) == 6
    ends = {"verdict": "submit", "neutral": "stopped", "forms": "submit"} if agent == "oracle" else {}
    for ln in res.lines:
        assert (ln["reward"], ln["end"]) == (reward, ends.get(ln["arm"], "stopped")), ln
        assert ln["grader_version"] == "sqlite_etl_hard-3"
        if ln["arm"] != "forms":
            assert ln["first"]["reward"] == reward and ln["first"]["grade_s"] > 0
            assert ln["first"]["how"] == ("submit" if agent == "oracle" else "stop")
