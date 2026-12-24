"""The visible-mistakes experiment's arms (``@today``, ``@recheck``, ``@rejects``, ``@no_figure``) without Docker: the
real runner, ``FeedbackEnv`` and Claude agent over a fake runner, a scripted grader and a fake API client."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from statebench.core.types import GradeResult, Limits, Violation
from statebench.eval import feedback
from statebench.eval.__main__ import main as cli_main
from statebench.eval.feedback_env import FeedbackEnv
from statebench.eval.run import (ConfigError, PausableClock, ResumeError, dry_run_report, plan_episodes, render_dry_run,
                                 run_eval)
from statebench.tasks.sqlite_etl_hard import task as etl
from tests.eval._fakes import FakeRunner, FakeTime
from tests.eval.test_feedback import (MODEL, SECRET, SECRET_VIOLATION, TEXTS_PIN, cfg, grade_as, ls, plain_calls, play,
                                      scripted, stop, submit)

FEEDBACK = tuple(f"sqlite_etl_hard@{a}" for a in ("verdict", "neutral", "forms"))
DOUBLE = tuple(f"sqlite_etl_hard@{a}" for a in ("received", "check", "wrong"))
ARMS = A, C, R, Z = tuple(f"sqlite_etl_hard@{a}" for a in ("today", "recheck", "rejects", "no_figure"))
SENTENCE = {
    C: "Before you submit, run a command that double-checks the final files.",
    R: "Before you submit, run a command that prints, in full, every non-empty line of the files in `logs/` and every "
       "record of `data/users.csv` that you did not load (leave out repeated copies and older versions)."}
PIN = "64501ac6b2cfa7bd9ac675f51c8d525e4f0d4de8e6fabcd41b27610c9f73d2f4"
DOUBLE_PIN = "78f94aad48ecd407af4c8dc786108c1fc461682523f497d705aea477e2316fd7"
CONTRACT = "docs/data-contract.md"
SECTION = ("\n## Control figure\n\nIn a correct load, `logs/app.log` holds {} valid `login` and `view` events (distinct "
           "event ids). The figure covers only those; it is not part of the output.\n")


@pytest.fixture(scope="module")
def instances():
    return [etl.generate(s) for s in range(20)]


# -- texts, names, sets -----------------------------------------------------------------------------------------------
def test_the_prompts_are_the_tasks_plus_exactly_the_designs_sentence():
    prompt = etl.prompt(etl.generate(0))
    for name in ARMS:
        arm = feedback.split_name(name)[1]
        assert feedback.arm_prompt(arm, prompt) == (f"{prompt}\n\n{SENTENCE[name]}" if name in SENTENCE else prompt)


def test_the_set_is_pinned_and_the_old_ones_keep_their_blocks():
    """An edit to a sentence or to what ``no_figure`` removes must bump the version and this pin together."""
    order = {"order_seed": 20261221}
    assert feedback.config_block(ARMS) == {"version": "visible-1", "texts_sha256": PIN, **order}
    assert feedback.config_block(FEEDBACK) == {"version": "feedback-1", "texts_sha256": TEXTS_PIN, **order}
    assert feedback.config_block(DOUBLE) == {"version": "double-check-1", "texts_sha256": DOUBLE_PIN, **order}
    assert not set(feedback.VISIBLE_ARMS) & set(feedback.SECOND_CHANCE)


@pytest.mark.parametrize("names", [(A, FEEDBACK[0]), (Z, DOUBLE[0]), (*ARMS, *DOUBLE), (A, "sqlite_etl_hard")])
def test_a_run_holds_arms_of_one_set_only(tmp_path, names):
    with pytest.raises(ConfigError, match="one experiment only|mixed"):
        run_eval(cfg(tmp_path, *names))
    assert list(tmp_path.iterdir()) == []


# -- the contract without its figure ----------------------------------------------------------------------------------
def test_only_no_figure_changes_the_contract_and_only_by_the_section(instances):
    assert {i.variant for i in instances} == set(etl.VARIANTS) - {"backup_recovery"}  # every development variant
    for inst in instances:
        for arm in (None, *(a for arms in feedback.ARM_SETS for a in arms if a != "no_figure")):
            assert feedback.arm_files(arm, inst.files) == inst.files
        files = feedback.arm_files("no_figure", inst.files)
        assert {p for p in inst.files if files[p] != inst.files[p]} == {CONTRACT} and files.keys() == inst.files.keys()
        new, old = files[CONTRACT].decode("utf-8"), inst.files[CONTRACT].decode("utf-8")
        figure = re.search(r"holds ([0-9]+) valid", old)[1]
        assert old == new + SECTION.format(figure)
        assert new.endswith("nothing else is in the file.\n")
        assert "control figure" not in b"".join(files.values()).decode("latin-1").lower()


def test_the_environment_uses_the_changed_contract_everywhere(instances):
    inst = instances[0]
    seen = {}
    for name in ARMS:
        graded = []

        def grader(runner, i, graded=graded):
            graded.append(i)
            return grade_as(1.0)(runner, i)

        env = FeedbackEnv(name, runner_factory=lambda i: FakeRunner(i, FakeTime(), 1.0, {}), grader=grader,
                          clock=PausableClock())
        env.reset(0)
        env.step({"tool": "submit"})
        given = env._ep.runner.instance
        env.grade()
        assert graded == [given] == [env.instance]  # the workspace's files are the ones the grader protects
        seen[name] = given
        env.close()
    assert seen[A] == seen[C] == seen[R] == inst
    want = replace(inst, files={**inst.files, CONTRACT: seen[Z].files[CONTRACT]})
    assert seen[Z] == want != inst and CONTRACT in want.protected  # params, protected names, limits: all as they were


@pytest.mark.parametrize("change", [
    lambda t: t[:t.index("\n## Control figure")],  # missing
    lambda t: t + t[t.index("\n## Control figure"):],  # twice
    lambda t: t + "\n## Appendix\n\nMore.\n",  # not last
    lambda t: t.replace("## Table `users`", "See the control figure.\n\n## Table `users`"),  # named elsewhere too
    lambda t: t.replace("covers only those", "covers all of them"),  # another text than the pinned one
    lambda t: t.replace("## Control figure", "### Control figure"),
])
def test_another_contract_is_refused_not_run(tmp_path, monkeypatch, instances, change):
    inst = instances[0]
    text = change(inst.files[CONTRACT].decode("utf-8"))
    assert text != inst.files[CONTRACT].decode("utf-8")
    changed = replace(inst, files={**inst.files, CONTRACT: text.encode("utf-8")})
    with pytest.raises(feedback.ArmError):
        feedback.arm_files("no_figure", changed.files)
    monkeypatch.setattr(etl, "generate", lambda seed: changed)
    res = scripted(tmp_path, A, Z)
    lines = {ln["task"]: ln for ln in res.lines}
    assert lines[A]["scored"]
    assert not lines[Z]["scored"] and lines[Z]["category"] == "harness_error" and lines[Z]["error"] == "ArmError"


def test_no_contract_at_all_is_refused():
    with pytest.raises(feedback.ArmError):
        feedback.arm_files("no_figure", {})


# -- the episode ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ARMS)
@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_the_first_submit_ends_the_episode(tmp_path, monkeypatch, name, reward):
    g = grade_as(reward)
    line, traj, client, _f = play(tmp_path, monkeypatch, name, [ls(), submit("t2")], g)
    assert len(client.calls) == 2 and g.todo == [] and line["end"] == "submit" and line["steps"] == 2
    assert line["scored"] and line["reward"] == reward and line["arm"] == name.split("@")[1]
    assert "first" not in line and "double_check" not in line and traj["env"]["feedback"]["first"] is None


@pytest.mark.parametrize("name", ARMS)
def test_a_stop_or_a_limit_is_graded_like_the_plain_tasks(tmp_path, monkeypatch, name):
    line, _t, client, _f = play(tmp_path / "a", monkeypatch, name, [ls(), stop()], grade_as(1.0))
    assert line["end"] == "stopped" and line["reward"] == 1.0 and len(client.calls) == 2
    line, *_ = play(tmp_path / "b", monkeypatch, name, [ls(), ls("t2")], grade_as(1.0),
                    limits=Limits(command_timeout_s=10, max_steps=2, wall_clock_s=30))
    assert line["end"] == "max_steps" and line["reward"] == 1.0


@pytest.mark.parametrize("name", ARMS)
def test_a_grader_failure_is_unscored(tmp_path, monkeypatch, name):
    line, *_ = play(tmp_path, monkeypatch, name, [submit("t1")], lambda runner, i: GradeResult.finalize(
        [], [Violation("grader_error", "TypeError")], grader_version="x", task=i.task, seed=i.seed))
    assert not line["scored"] and line["category"] == "harness_error"


def test_every_request_is_the_plain_tasks_but_for_the_sentence(tmp_path, monkeypatch):
    """Today and no_figure send byte-identical requests; the others differ in their sentence alone, before the limits."""
    script = [ls(), ls("t2"), submit("t3")]
    plain = json.dumps(plain_calls(tmp_path / "plain", monkeypatch, script))
    for name in ARMS:
        _l, traj, client, f = play(tmp_path / name, monkeypatch, name, script, grade_as(0.0))
        sent = json.dumps(client.calls)
        if name in SENTENCE:
            assert sent.count(SENTENCE[name]) == 3  # the first message, in each of the three requests
            assert f"\n\n{SENTENCE[name]}\n\nLimits: at most 60 " in client.calls[0]["messages"][0]["content"]
            sent = sent.replace("\\n\\n" + SENTENCE[name], "")
        assert sent == plain
        assert f.runners[0].commands == ["ls", "ls"]


def test_nothing_hidden_reaches_the_agent_or_its_container(tmp_path, monkeypatch, instances):
    """No arm name, reward, check, violation or params in any request, command or workspace file of ours."""
    inst = instances[0]
    hidden = [SECRET, SECRET_VIOLATION, "secret", "reward", "@", "feedback", "sha256", "visible", "today", "recheck",
              "rejects", "no_figure", inst.variant, inst.params["answer_sha256"],
              *[t["rows_sha256"] for t in inst.params["tables"].values()]]
    for name in ARMS:
        _l, traj, client, f = play(tmp_path / name, monkeypatch, name, [ls(), submit("t2")], grade_as(0.0))
        seen = json.dumps(client.calls) + json.dumps(traj["agent"]) + traj["env"]["prompt"] + f.runners[0].commands[0]
        assert [w for w in hidden if w in seen] == [], name
        given = f.runners[0].instance
        assert given.task == "sqlite_etl_hard" and given.files.keys() == inst.files.keys()
        assert [w for w in ("today", "recheck", "rejects", "no_figure") if w.encode() in given.files[CONTRACT]] == []


# -- the run ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("names, block, tool", [
    (FEEDBACK, {"version": "feedback-1", "texts_sha256": TEXTS_PIN}, "feedback_analysis"),
    (DOUBLE, {"version": "double-check-1", "texts_sha256": DOUBLE_PIN}, "double_check_analysis"),
    (ARMS, {"version": "visible-1", "texts_sha256": PIN}, "visible_analysis")])
def test_folders_resume_with_the_config_they_were_written_with(tmp_path, names, block, tool):
    """The configs as the two old runs wrote them, key for key (with the null agent), and this experiment's."""
    old = {"agent": "null", "attempts": 1, "budget_usd": None, "created": "2026-12-23T17:09:26+00:00", "effort": None,
           "feedback_arms": {"order_seed": 20261221, **block}, "final": False, "first": 0,
           "grader_versions": {t: "sqlite_etl_hard-3" for t in names}, "kind": "run", "max_tokens": None,
           "run_id": "old", "seeds": 1, "split": "dev", "tasks": list(names), "tasks_dir": None, "workers": 3}
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "config.json").write_text(json.dumps(old), encoding="utf-8")
    res = scripted(tmp_path, *names, resume=str(tmp_path / "old"))
    assert res.ran == len(names) and f"tools/{tool}.py" in res.summary["arms_note"]


@pytest.mark.parametrize("attr, value", [("RECHECK_TEXT", "Hm."), ("REJECTS_TEXT", "Hm."), ("FIGURE_SECTION", "Hm."),
                                         ("CONTRACT_PATH", "docs/x.md"), ("VISIBLE_VERSION", "visible-2")])
def test_resume_refuses_changed_arms(tmp_path, monkeypatch, attr, value):
    new, old = scripted(tmp_path / "n", A), scripted(tmp_path / "o", DOUBLE[0])
    monkeypatch.setattr(feedback, attr, value)
    with pytest.raises(ResumeError, match="feedback_arms"):
        scripted(tmp_path, A, resume=new.run_dir)
    assert scripted(tmp_path, DOUBLE[0], resume=old.run_dir).skipped == 1  # the other sets don't notice


def test_the_dry_run_plans_480_episodes_without_generating_its_seeds(tmp_path, monkeypatch, capsys):
    real, made = etl.generate, []
    monkeypatch.setattr(etl, "generate", lambda s: made.append(s) or real(s))
    c = cfg(tmp_path, *ARMS, seeds=40, attempts=3, first=1100, budget_usd=8.0)
    r = dry_run_report(c)
    assert set(made) == {feedback.SIZING_SEED} and r["episodes"] == r["estimate"]["episodes"] == 480
    assert "480 episodes" in render_dry_run(r) and "feedback arms visible-1" in render_dry_run(r)
    plan = plan_episodes(c)
    groups = [plan[i:i + 4] for i in range(0, 480, 4)]
    assert all({n for n, _s, _a in g} == set(ARMS) and len({(s, a) for _n, s, a in g}) == 1 for g in groups)
    assert len({tuple(n for n, _s, _a in g) for g in groups}) > 20  # nearly all of the 24 orders occur
    code = cli_main(["run", "--agent", MODEL, "--task", ",".join(ARMS), "--seeds", "1", "--budget-usd", "1",
                     "--dry-run"])
    assert code == 0 and "4 episodes" in capsys.readouterr().out


def test_the_other_readers_of_run_folders(tmp_path):
    from statebench.analysis.advantages import build_groups, load_episodes
    from statebench.export import sft
    res = scripted(tmp_path, *ARMS, attempts=2)
    counts = sft.export([res.run_dir], str(tmp_path / "o.jsonl"))
    assert counts["episodes"] == counts["skipped_feedback_arm"] == 8 and counts["kept"] == 0
    kept, _skipped = load_episodes([Path(res.run_dir)])
    assert {(g["task"], g["n"]) for g in build_groups(kept)} == {(n, 2) for n in ARMS}
