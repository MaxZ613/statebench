"""The forced-recheck experiment's arms (``@scratch``, ``@wrong_only``) without Docker: the real runner, ``FeedbackEnv``
and Claude agent over a fake runner, a scripted grader and a fake API client."""

from __future__ import annotations

import io
import json
import tarfile
from hashlib import sha256
from types import SimpleNamespace

import pytest

from statebench.core.types import GradeResult, Limits, Violation
from statebench.eval import feedback, feedback_env
from statebench.eval.feedback_env import result_file_hashes
from statebench.eval.run import (ConfigError, EvalConfig, ResumeError, check_config, dry_run_report, plan_episodes,
                                 render_dry_run, run_eval)
from statebench.tasks.sqlite_etl_hard import task as etl
from tests.eval._fakes import FakeRunner
from tests.eval.test_double_check import NEW_PIN
from tests.eval.test_feedback import (MODEL, SECRET, SECRET_VIOLATION, TEXTS_PIN, cfg, grade_as, last_user, ls,
                                      plain_calls, play, scripted, stop, submit)

ARMS = S, W = tuple(f"sqlite_etl_hard@{a}" for a in ("scratch", "wrong_only"))
MESSAGE = {S: "Submission received. One more step is required before the task ends: run commands that check the final files "
              "from scratch against the task, then submit again.",
           W: "Submission received. The final files are not correct. You can keep working and submit again."}
PIN = "acc900b5a781a727d902b28230008057672342fa0477d4e55bd4de9b3ba27cae"
OLD_CONFIGS = {  # the other sets' config blocks, as their recorded runs hold them
    ("verdict", "neutral", "forms"): ("feedback-1", TEXTS_PIN),
    ("received", "check", "wrong"): ("double-check-1", NEW_PIN),
    ("today", "recheck", "rejects", "no_figure"): ("visible-1", "64501ac6b2cfa7bd9ac675f51c8d525e4f0d4de8e6fabcd41b27610c9f73d2f4"),
}
PILOT = (1027, 1040, 1050, 1053, 1061, 1070, 1083, 1087)


def tar_of(files, **links):
    """An archive the way the runner's export makes one: GNU format, names under ``./``."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"./{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, (kind, target) in links.items():
            info = tarfile.TarInfo(f"./{name}")
            info.type, info.linkname = kind, target
            tar.addfile(info)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def exports(monkeypatch):
    """The fake runner's archives, one for each grade in turn (the last one again after that)."""
    todo = [tar_of({"events.db": b"db", "answer.tsv": b"a"})]

    def export_tar(self, path="/workspace", **_kw):
        data = todo.pop(0) if len(todo) > 1 else todo[0]
        self.last_export = SimpleNamespace(sha256=sha256(data).hexdigest(), unarchived=(), unarchived_count=0)
        return data

    monkeypatch.setattr(FakeRunner, "export_tar", export_tar, raising=False)
    return todo


def exporting(grader):
    """The grader, after an export like the real one's."""
    def g(runner, inst):
        runner.export_tar("/workspace", timeout_s=1)
        return grader(runner, inst)

    return g


def graded(*rewards):
    return exporting(grade_as(*rewards))


# -- texts, names, sets -----------------------------------------------------------------------------------------------
def test_the_messages_are_exactly_the_designs():
    assert (feedback.SCRATCH_TEXT, feedback.WRONG_ONLY_TEXT) == (MESSAGE[S], MESSAGE[W])
    assert feedback.WRONG_ONLY_TEXT == feedback.WRONG_TEXT
    assert feedback_env.MESSAGES["scratch"] == MESSAGE[S] and feedback_env.MESSAGES["wrong_only"] == MESSAGE[W]


def test_each_set_is_pinned_to_its_version():
    """An edit to a text must bump FORCED_RECHECK_VERSION and this pin together; the old sets stay as recorded."""
    want = {"version": "recheck-2", "texts_sha256": PIN, "order_seed": 20261221}
    assert feedback.config_block(ARMS) == feedback.config_block([S]) == want
    for arms, (version, pin) in OLD_CONFIGS.items():
        block = feedback.config_block([f"sqlite_etl_hard@{a}" for a in arms])
        assert json.dumps(block) == json.dumps({"version": version, "texts_sha256": pin, "order_seed": 20261221})


@pytest.mark.parametrize("other", ["verdict", "wrong", "recheck"])
def test_a_run_holds_arms_of_one_set_only(tmp_path, other):
    with pytest.raises(ConfigError, match="one experiment only"):
        run_eval(cfg(tmp_path, S, f"sqlite_etl_hard@{other}"))
    with pytest.raises(ConfigError, match="can't be mixed"):
        run_eval(cfg(tmp_path, S, "sqlite_etl_hard"))
    assert list(tmp_path.iterdir()) == []


# -- the episode ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ARMS)
@pytest.mark.parametrize("last, end", [(submit("t2"), "submit"), (stop(), "stopped")])
def test_a_right_first_submit_ends_the_episode_without_a_message(tmp_path, monkeypatch, name, last, end):
    line, _t, client, _f = play(tmp_path, monkeypatch, name, [ls(), last], graded(1.0, 1.0))
    assert len(client.calls) == 2 and MESSAGE[name] not in json.dumps(client.calls)
    assert line["end"] == end and line["reward"] == line["first"]["reward"] == 1.0 and line["steps"] == 2
    extra = line["double_check"]
    assert extra["state"] == "right_at_first" and extra["message_sent"] is False and extra["commands_after"] is None


@pytest.mark.parametrize("name", ARMS)
@pytest.mark.parametrize("final", [0.0, 1.0])
def test_a_wrong_first_submit_gets_exactly_the_message_and_the_second_ends_it(tmp_path, monkeypatch, exports, name,
                                                                              final):
    exports[:] = [tar_of({"events.db": b"one", "answer.tsv": b"a"}), tar_of({"events.db": b"two", "answer.tsv": b"a"})]
    line, traj, client, _f = play(tmp_path, monkeypatch, name, [ls(), submit("t2"), ls("t3"), submit("t4")],
                                  graded(0.0, final))
    assert client.calls[2]["messages"][-1] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t2", "content": MESSAGE[name]}]}
    assert len(client.calls) == 4 and line["end"] == "submit" and line["steps"] == 4
    assert line["scored"] and line["first"]["reward"] == 0.0 and line["reward"] == final
    extra = dict(line["double_check"])
    assert 0 < extra.pop("first_cost_usd") < line["cost_usd"]
    assert extra.pop("first_archive_sha256") != extra.pop("final_archive_sha256")
    a = sha256(b"a").hexdigest()
    assert extra == {"message_sent": True, "commands_after": 1, "state": "message_sent",
                     "first_files_sha256": {"events.db": sha256(b"one").hexdigest(), "answer.tsv": a},
                     "final_files_sha256": {"events.db": sha256(b"two").hexdigest(), "answer.tsv": a}}
    assert traj["env"]["feedback"]["double_check"]["state"] == "message_sent"


@pytest.mark.parametrize("name", ARMS)
def test_a_stop_without_the_tool_counts_as_a_first_submit(tmp_path, monkeypatch, name):
    line, _t, client, _f = play(tmp_path, monkeypatch, name, [ls(), stop(), ls("t2"), stop("Done.")], graded(0.0, 1.0))
    assert client.calls[2]["messages"][-1] == {"role": "user", "content": MESSAGE[name]} and len(client.calls) == 4
    assert line["first"]["how"] == "stop" and line["end"] == "stopped" and line["reward"] == 1.0
    assert line["double_check"]["state"] == "message_sent" and line["double_check"]["commands_after"] == 1
    assert last_user(client)["content"] != MESSAGE[name]  # sent once


@pytest.mark.parametrize("name", ARMS)
def test_a_limit_before_at_and_after_the_first_submit(tmp_path, monkeypatch, name):
    limits = Limits(command_timeout_s=10, max_steps=2, wall_clock_s=30)
    line, _t, client, _f = play(tmp_path / "before", monkeypatch, name, [ls(), ls("t2")], graded(0.0), limits=limits)
    extra = line["double_check"]
    assert (line["end"], line["first"], extra["state"]) == ("max_steps", None, "no_message") and line["scored"]
    assert extra["first_files_sha256"] is None and extra["final_files_sha256"]["events.db"] == sha256(b"db").hexdigest()

    line, _t, client, _f = play(tmp_path / "at", monkeypatch, name, [ls(), submit("t2")], graded(0.0, 0.0),
                                limits=limits)
    assert (line["end"], line["first"]["reward"], line["double_check"]["state"]) == ("max_steps", 0.0, "no_message")
    assert len(client.calls) == 2 and line["double_check"]["message_sent"] is False

    # a right one on the last step ended by design, not at the limit
    line, *_ = play(tmp_path / "right", monkeypatch, name, [ls(), submit("t2")], graded(1.0, 1.0), limits=limits)
    assert (line["end"], line["double_check"]["state"]) == ("submit", "right_at_first")

    line, *_ = play(tmp_path / "after", monkeypatch, name, [submit("t1"), ls("t2")], graded(0.0, 1.0), limits=limits)
    assert (line["end"], line["reward"], line["double_check"]["state"]) == ("max_steps", 1.0, "message_sent")


def test_a_dead_container_means_no_message_and_no_hashes(tmp_path, monkeypatch):
    def g(runner, inst):  # an export that failed: no archive
        runner.dead, runner.last_export = True, None
        return GradeResult.finalize([], [Violation("container_dead")], grader_version="x", task=inst.task,
                                    seed=inst.seed)

    line, _t, client, _f = play(tmp_path, monkeypatch, S, [submit("t1")], g)
    extra = line["double_check"]
    assert line["end"] == "container_dead" and extra["state"] == "no_message" and len(client.calls) == 1
    assert extra["first_files_sha256"] is None is extra["final_files_sha256"]


def test_an_export_that_failed_at_one_grade_never_shows_the_other_ones_files(tmp_path, monkeypatch):
    ok = grade_as(0.0, 0.0)

    def g(runner, inst):
        if len(ok.todo) == 2:
            runner.export_tar()
        else:
            runner.last_export = None
        return ok(runner, inst)

    line, *_ = play(tmp_path, monkeypatch, S, [submit("t1"), submit("t2")], g)
    assert line["double_check"]["first_files_sha256"]["answer.tsv"] == sha256(b"a").hexdigest()
    assert line["double_check"]["final_files_sha256"] is None


@pytest.mark.parametrize("at", [0, 1])
def test_a_grader_failure_at_either_grade_is_unscored(tmp_path, monkeypatch, at):
    line, *_ = play(tmp_path, monkeypatch, W, [submit("t1"), submit("t2")][:at + 1],
                    graded(*[0.0] * at, RuntimeError("our bug")))
    assert not line["scored"] and line["category"] == "harness_error"
    assert line["double_check"]["state"] == ("message_sent" if at else "no_message")
    assert line["double_check"]["final_files_sha256"] is None


def test_the_requests_match_the_plain_task_up_to_the_message(tmp_path, monkeypatch):
    script = [ls(), ls("t2"), submit("t3")]
    calls = {}
    for name in ARMS:
        *_, client, _f = play(tmp_path / name, monkeypatch, name, [*script, stop()], graded(0.0, 0.0))
        calls[name] = [json.dumps(c) for c in client.calls]
    plain = [json.dumps(c) for c in plain_calls(tmp_path / "plain", monkeypatch, script)]
    assert calls[S][:3] == calls[W][:3] == plain
    assert calls[S][3].replace(MESSAGE[S], MESSAGE[W]) == calls[W][3] != calls[S][3]


def test_nothing_the_agent_sees_names_the_arm_or_the_grade(tmp_path, monkeypatch):
    inst = etl.generate(0)
    prompt = etl.prompt(inst)
    hidden = [SECRET, SECRET_VIOLATION, "secret", "reward", "grade", "@", "feedback", "sha256", "wrong_only", "scratch",
              "recheck", "right_at_first", "no_message", "message_sent", sha256(b"db").hexdigest(), inst.variant]
    for name in ARMS:
        _l, traj, client, f = play(tmp_path / name, monkeypatch, name, [ls(), submit("t2"), ls("t3"), submit("t4")],
                                   graded(0.0, 0.0))
        assert traj["env"]["prompt"] == prompt
        seen = json.dumps(client.calls) + json.dumps(traj["agent"])
        assert MESSAGE[name] in seen
        # the prompt and the message are the public texts; everything else the agent got is searched
        rest = seen.replace(json.dumps(prompt)[1:-1], "").replace(MESSAGE[name], "")
        assert [w for w in hidden if w in rest] == [], name
        assert f.runners[0].commands == ["ls", "ls"]
        assert (f.runners[0].instance.task, f.runners[0].instance.files) == ("sqlite_etl_hard", inst.files)


# -- the result files' hashes -----------------------------------------------------------------------------------------
def test_the_hashes_are_of_the_files_contents():
    db, answer = sha256(b"db").hexdigest(), sha256(b"a").hexdigest()
    both = tar_of({"data/x" + "y" * 150: b"1", "events.db": b"db", "sub/answer.tsv": b"no", "answer.tsv": b"a"})
    assert result_file_hashes(both) == {"events.db": db, "answer.tsv": answer}
    assert result_file_hashes(tar_of({"events.db": b"db"})) == {"events.db": db, "answer.tsv": "absent"}
    hard = tar_of({"backup.db": b"db"}, **{"events.db": (tarfile.LNKTYPE, "./backup.db")})
    assert result_file_hashes(hard)["events.db"] == db


def test_what_cannot_be_told_is_none(monkeypatch):
    linked = tar_of({"x": b"db"}, **{"events.db": (tarfile.SYMTYPE, "x"), "answer.tsv": (tarfile.LNKTYPE, "./gone")})
    assert result_file_hashes(linked) == {"events.db": None, "answer.tsv": None}
    assert result_file_hashes(b"not a tar") is None is result_file_hashes(b"")
    # the export says it could not read them: not the same as absent
    half = tar_of({"events.db": b"db"})
    assert result_file_hashes(half, ["answer.tsv", "x"])["answer.tsv"] is None
    assert result_file_hashes(tar_of({}), ["."]) == {"events.db": None, "answer.tsv": None}
    whole = tar_of({"events.db": b"d" * 5000})
    assert result_file_hashes(whole[:2000]) is None
    monkeypatch.setattr(feedback_env, "MAX_RESULT_BYTES", 4999)
    assert result_file_hashes(whole)["events.db"] is None


# -- the run ----------------------------------------------------------------------------------------------------------
def test_one_arm_alone_and_both_and_the_other_readers(tmp_path):
    from statebench.export import sft
    alone = scripted(tmp_path / "a", S)
    assert alone.ran == 1 and "recheck_analysis.py" in alone.summary["arms_note"]
    both = scripted(tmp_path / "b", *ARMS)
    assert both.summary["tasks"].keys() == set(ARMS)
    counts = sft.export([both.run_dir], str(tmp_path / "o.jsonl"))
    assert counts["episodes"] == counts["skipped_feedback_arm"] == 2 and counts["kept"] == 0


@pytest.mark.parametrize("attr, value", [("SCRATCH_TEXT", "Hm."), ("WRONG_ONLY_TEXT", "Hm."),
                                         ("FORCED_RECHECK_VERSION", "recheck-3")])
def test_resume_refuses_changed_arms(tmp_path, monkeypatch, attr, value):
    res = scripted(tmp_path, S)
    assert scripted(tmp_path, S, resume=res.run_dir).skipped == 1
    monkeypatch.setattr(feedback, attr, value)
    with pytest.raises(ResumeError, match="feedback_arms"):
        scripted(tmp_path, S, resume=res.run_dir)


@pytest.mark.parametrize("arms", OLD_CONFIGS)
def test_an_old_folder_resumes_with_its_old_config(tmp_path, arms):
    """The config as the recorded runs wrote it, key for key (with the null agent)."""
    names, (version, pin) = [f"sqlite_etl_hard@{a}" for a in arms], OLD_CONFIGS[arms]
    old = {"agent": "null", "attempts": 1, "budget_usd": None, "created": "2026-12-22T07:11:08+00:00", "effort": None,
           "feedback_arms": {"order_seed": 20261221, "texts_sha256": pin, "version": version}, "final": False,
           "first": 0, "grader_versions": {t: "sqlite_etl_hard-3" for t in names}, "kind": "run", "max_tokens": None,
           "run_id": "old", "seeds": 1, "split": "dev", "tasks": names, "tasks_dir": None, "workers": 3}
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "config.json").write_text(json.dumps(old), encoding="utf-8")
    assert scripted(tmp_path, *names, resume=str(tmp_path / "old")).ran == len(names)
    fresh = scripted(tmp_path / "new", *names)
    with open(f"{fresh.run_dir}/config.json", encoding="utf-8") as fh:
        assert set(json.load(fh)) == set(old)


# -- a list of seeds and the dry runs ---------------------------------------------------------------------------------
def test_the_full_dry_run_plans_480_episodes_on_seed_0_alone(tmp_path, monkeypatch):
    real, made = etl.generate, []
    monkeypatch.setattr(etl, "generate", lambda s: made.append(s) or real(s))
    c = cfg(tmp_path, *ARMS, seeds=60, attempts=4, first=1140, budget_usd=8.0)
    r = dry_run_report(c)
    text = render_dry_run(r)
    assert r["episodes"] == 480 and "480 episodes" in text and "feedback arms recheck-2" in text
    assert "@scratch: seeds 1140-1199 x 4 attempt(s) = 240 episodes" in text and set(made) == {0}
    pairs = [plan_episodes(c)[i:i + 2] for i in range(0, 480, 2)]
    assert all({n for n, _s, _a in p} == set(ARMS) and p[0][1:] == p[1][1:] for p in pairs)
    assert len({p[0][0] for p in pairs}) == 2  # both orders occur


def test_the_pilot_dry_run_plans_its_own_eight_seeds(tmp_path, monkeypatch):
    real, made = etl.generate, []
    monkeypatch.setattr(etl, "generate", lambda s: made.append(s) or real(s))
    c = cfg(tmp_path, S, seeds=8, attempts=3, seed_numbers=PILOT, budget_usd=1.0)
    r = dry_run_report(c)
    assert r["episodes"] == 24 and set(made) == {0}
    assert "@scratch: seeds 1027 1040 1050 1053 1061 1070 1083 1087 x 3 attempt(s) = 24" in render_dry_run(r)
    assert plan_episodes(c) == [(S, s, a) for s in PILOT for a in range(3)]


def test_a_list_of_seeds_is_part_of_the_run(tmp_path):
    res = scripted(tmp_path, S, seeds=2, seed_numbers=(3, 1))
    with open(f"{res.run_dir}/config.json", encoding="utf-8") as fh:
        config = json.load(fh)
    assert (config["seed_numbers"], config["first"], config["seeds"]) == ([3, 1], 3, 2)
    assert sorted(ln["seed"] for ln in res.lines) == [1, 3] and res.summary["planned_episodes"] == 2
    assert scripted(tmp_path, S, seeds=2, seed_numbers=(3, 1), resume=res.run_dir).skipped == 2
    for other in ({"seed_numbers": (3, 2)}, {"first": 3}):
        with pytest.raises(ResumeError, match="seed_numbers"):
            scripted(tmp_path, S, seeds=2, resume=res.run_dir, **other)


@pytest.mark.parametrize("kw, match", [({"seed_numbers": (1, 1)}, "2 different"), ({"seed_numbers": (1, 2, 3)}, "2 diff"),
                                       ({"seed_numbers": (1, True)}, "2 different"),
                                       ({"seed_numbers": (1, 2), "first": 1}, "not both"),
                                       ({"seed_numbers": (1, 900_000)}, "not dev"),
                                       ({"seed_numbers": (1, 900_000, 2), "seeds": 3}, "not dev")])
def test_a_bad_list_of_seeds_is_refused(kw, match):
    with pytest.raises(ConfigError, match=match):
        check_config(EvalConfig(**{"agent": MODEL, "tasks": (S,), "seeds": 2, "budget_usd": 1.0} | kw))


def test_command_line_takes_a_seed_list(capsys):
    from statebench.eval.__main__ import main

    seeds = "1027,1040,1050,1053,1061,1070,1083,1087"
    args = ["run", "--agent", "claude:claude-haiku-5-5:medium", "--task", "sqlite_etl_hard@scratch", "--split", "dev",
            "--attempts", "3", "--workers", "3", "--budget-usd", "1", "--dry-run", "--seed-list", seeds]
    assert main([*args, "--seeds", "8"]) == 0
    assert "24 episodes" in capsys.readouterr().out
    assert main([*args, "--seeds", "7"]) != 0  # as many as --seeds says
    assert main([*args, "--seeds", "8", "--first", "1027"]) != 0
    with pytest.raises(SystemExit):
        main([*args[:-1], "1027,x", "--seeds", "2"])


def test_a_cut_list_of_left_out_paths_leaves_nothing_known_as_absent():
    whole = SimpleNamespace(unarchived=(("file", "x"),), unarchived_count=1)
    cut = SimpleNamespace(unarchived=(("file", "x"),), unarchived_count=1001)
    empty = io.BytesIO()
    tarfile.open(fileobj=empty, mode="w").close()
    assert set(result_file_hashes(empty.getvalue(), feedback_env.left_out(whole)).values()) == {"absent"}
    assert set(result_file_hashes(empty.getvalue(), feedback_env.left_out(cut)).values()) == {None}
