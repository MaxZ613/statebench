"""The specific-check experiment's arms (``@general``, ``@specific``, ``@named``) without Docker: the real runner,
``FeedbackEnv`` and Claude agent over a fake runner, a scripted grader and a fake API client. What they share with the
forced-recheck arms is tested the same way as in ``test_forced_recheck.py``, whose helpers this file uses."""

from __future__ import annotations

import json
from hashlib import sha256
from itertools import permutations

import pytest

from statebench.core.types import Limits
from statebench.env import Observation
from statebench.eval import feedback, feedback_env
from statebench.eval.claude_agent import ClaudeAgent
from statebench.eval.run import ConfigError, ResumeError, dry_run_report, plan_episodes, render_dry_run, run_eval
from statebench.tasks.sqlite_etl_hard import task as etl
from tests.eval.fake_anthropic import FakeClient, response, tool
from tests.eval.test_claude_agent import FakeLedger
from tests.eval.test_feedback import (SECRET, SECRET_VIOLATION, cfg, grade_as, last_user, ls, plain_calls, play, scripted,
                                      stop, submit)
from tests.eval.test_forced_recheck import OLD_CONFIGS, PILOT, exports, graded, tar_of  # noqa: F401 - a fixture
from tests.eval.test_forced_recheck import PIN as RECHECK_PIN

ARMS = G, S, N = tuple(f"sqlite_etl_hard@{a}" for a in ("general", "specific", "named"))
ONE_MORE = "Submission received. One more step is required before the task ends: "
MESSAGE = {
    G: ONE_MORE + "run commands that check the final files from scratch against the task, then submit again.",
    S: ONE_MORE + "list every requirement in the task, its contract and its notes, and for each one run a command that "
                  "would fail if the final files did not meet it, then submit again.",
    N: ONE_MORE + "run a command that prints, in full, every non-empty line of the files in `logs/` and every record of "
                  "`data/users.csv` that you did not load (leave out repeated copies and older versions), then submit "
                  "again."}
OLD_PIN = "708f2770b8bac6055853cd35ee65de7fe0291deffeb5fda2f5a59977e337987c"  # specific-1: one part
PIN = "bcca54e596c295710425c5805ee072f8315f56c61234514e6d43acc15f458b92"
USER = {name: text.removeprefix("Submission received. ") for name, text in MESSAGE.items()}


def delivered(name, tool_id):
    """The user turn that answers a wrong first submit."""
    return {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": tool_id, "content": "Submission received."},
        {"type": "text", "text": USER[name]}]}


# -- texts, names, sets -----------------------------------------------------------------------------------------------
def test_the_messages_are_exactly_the_designs():
    assert (feedback.GENERAL_TEXT, feedback.SPECIFIC_TEXT, feedback.NAMED_TEXT) == tuple(MESSAGE.values())
    assert feedback.GENERAL_TEXT == feedback.SCRATCH_TEXT
    assert {f"sqlite_etl_hard@{a}": feedback_env.MESSAGES[a] for a in feedback.SPECIFIC_CHECK_ARMS} == MESSAGE


def test_each_set_is_pinned_to_its_version():
    """An edit to a text must bump SPECIFIC_CHECK_VERSION and this pin together; the four old sets stay as recorded."""
    want = {"version": "specific-2", "texts_sha256": PIN, "order_seed": 20261221}
    assert feedback.config_block(ARMS) == feedback.config_block([S, N]) == feedback.config_block([S]) == want
    assert PIN != OLD_PIN
    for arms, (version, pin) in {**OLD_CONFIGS, ("scratch", "wrong_only"): ("recheck-2", RECHECK_PIN)}.items():
        block = feedback.config_block([f"sqlite_etl_hard@{a}" for a in arms])
        assert json.dumps(block) == json.dumps({"version": version, "texts_sha256": pin, "order_seed": 20261221})


@pytest.mark.parametrize("other", ["verdict", "wrong", "recheck", "scratch"])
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
    assert len(client.calls) == 2 and "Submission received" not in json.dumps(client.calls)
    assert line["end"] == end and line["reward"] == line["first"]["reward"] == 1.0
    extra = line["double_check"]
    assert (extra["state"], extra["message_sent"], extra["commands_after"]) == ("right_at_first", False, None)


@pytest.mark.parametrize("name", ARMS)
@pytest.mark.parametrize("final", [0.0, 1.0])
def test_a_wrong_first_submit_gets_exactly_the_message_and_the_second_ends_it(tmp_path, monkeypatch, exports,  # noqa: F811
                                                                              name, final):
    exports[:] = [tar_of({"events.db": b"one", "answer.tsv": b"a"}), tar_of({"events.db": b"two", "answer.tsv": b"a"})]
    line, traj, client, _f = play(tmp_path, monkeypatch, name, [ls(), submit("t2"), ls("t3"), submit("t4")],
                                  graded(0.0, final))
    assert client.calls[2]["messages"][-1] == delivered(name, "t2")
    assert MESSAGE[name] not in json.dumps(client.calls)
    observed = traj["env"]["steps"][1]["observation"]
    assert (observed["text"], observed["user_text"]) == ("Submission received.", USER[name])
    assert [("user_text" in s["observation"]) for s in traj["env"]["steps"]] == [False, True, False, False]
    assert len(client.calls) == 4 and line["end"] == "submit" and line["scored"]
    assert line["first"]["reward"] == 0.0 and line["reward"] == final
    extra = dict(line["double_check"])
    assert 0 < extra.pop("first_cost_usd") < line["cost_usd"]
    assert extra.pop("first_archive_sha256") != extra.pop("final_archive_sha256")
    a = sha256(b"a").hexdigest()
    assert extra == {"message_sent": True, "commands_after": 1, "state": "message_sent",
                     "first_files_sha256": {"events.db": sha256(b"one").hexdigest(), "answer.tsv": a},
                     "final_files_sha256": {"events.db": sha256(b"two").hexdigest(), "answer.tsv": a}}


@pytest.mark.parametrize("name", ARMS)
def test_a_stop_without_the_tool_counts_as_a_first_submit(tmp_path, monkeypatch, name):
    line, _t, client, _f = play(tmp_path, monkeypatch, name, [ls(), stop(), ls("t2"), stop("Done.")], graded(0.0, 1.0))
    assert client.calls[2]["messages"][-1] == {"role": "user", "content": MESSAGE[name]} and len(client.calls) == 4
    assert line["first"]["how"] == "stop" and line["double_check"]["state"] == "message_sent"
    assert last_user(client)["content"] != MESSAGE[name]  # sent once


@pytest.mark.parametrize("name", ARMS)
def test_a_limit_before_at_and_after_the_first_submit(tmp_path, monkeypatch, name):
    limits = Limits(command_timeout_s=10, max_steps=2, wall_clock_s=30)

    def run(where, script, *rewards):
        line, *_ = play(tmp_path / where, monkeypatch, name, script, graded(*rewards), limits=limits)
        return line["end"], line["double_check"]["state"], line["scored"]

    assert run("before", [ls(), ls("t2")], 0.0) == ("max_steps", "no_message", True)
    assert run("at", [ls(), submit("t2")], 0.0, 0.0) == ("max_steps", "no_message", True)
    assert run("right", [ls(), submit("t2")], 1.0, 1.0) == ("submit", "right_at_first", True)
    assert run("after", [submit("t1"), ls("t2")], 0.0, 1.0) == ("max_steps", "message_sent", True)


@pytest.mark.parametrize("at", [0, 1])
def test_a_grader_failure_at_either_grade_is_unscored(tmp_path, monkeypatch, at):
    line, *_ = play(tmp_path, monkeypatch, N, [submit("t1"), submit("t2")][:at + 1],
                    graded(*[0.0] * at, RuntimeError("our bug")))
    assert not line["scored"] and line["category"] == "harness_error"
    assert line["double_check"]["state"] == ("message_sent" if at else "no_message")


def test_the_requests_match_the_plain_task_up_to_the_message(tmp_path, monkeypatch):
    script = [ls(), ls("t2"), submit("t3")]
    calls = {}
    for name in ARMS:
        *_, client, _f = play(tmp_path / name, monkeypatch, name, [*script, stop()], graded(0.0, 0.0))
        calls[name] = [json.dumps(c) for c in client.calls]
    plain = [json.dumps(c) for c in plain_calls(tmp_path / "plain", monkeypatch, script)]
    assert all(c[:3] == plain for c in calls.values())
    neutral = {c[3].replace(json.dumps(USER[name])[1:-1], "") for name, c in calls.items()}
    assert len(neutral) == 1 and len({c[3] for c in calls.values()}) == 3


def test_nothing_the_agent_sees_names_the_arm_or_the_grade(tmp_path, monkeypatch):
    inst = etl.generate(0)
    prompt = etl.prompt(inst)
    hidden = [SECRET, SECRET_VIOLATION, "secret", "reward", "grade", "@", "feedback", "sha256", "general", "specific",
              "named", "right_at_first", "no_message", "message_sent", sha256(b"db").hexdigest(), inst.variant]
    for name in ARMS:
        _l, traj, client, f = play(tmp_path / name, monkeypatch, name, [ls(), submit("t2"), ls("t3"), submit("t4")],
                                   graded(0.0, 0.0))
        assert traj["env"]["prompt"] == prompt
        seen = json.dumps(client.calls) + json.dumps(traj["agent"])
        assert USER[name] in seen
        rest = seen.replace(json.dumps(prompt)[1:-1], "").replace(USER[name], "")
        assert [w for w in hidden if w in rest] == [], name
        assert (f.runners[0].instance.task, f.runners[0].instance.files) == ("sqlite_etl_hard", inst.files)


@pytest.mark.parametrize("arm", [a for a in feedback.SECOND_CHANCE if a not in feedback.SPECIFIC_CHECK_ARMS])
def test_the_older_arms_get_their_message_as_the_submits_result_alone(tmp_path, monkeypatch, arm):
    _l, traj, client, _f = play(tmp_path, monkeypatch, f"sqlite_etl_hard@{arm}", [submit("t1"), submit("t2")],
                                graded(0.0, 0.0))
    text = feedback_env.MESSAGES[arm]
    assert json.dumps(client.calls[1]["messages"][-1]) == json.dumps({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": text}]})
    assert "user_text" not in json.dumps(traj)
    assert feedback.split_message(arm, text) == (text, "")


def test_the_parts_are_the_message():
    for name, message in MESSAGE.items():
        parts = feedback.split_message(name.partition("@")[2], message)
        assert parts == ("Submission received.", USER[name]) and " ".join(parts) == message
        assert parts[1].startswith("One more step is required")


@pytest.mark.parametrize("extra", [[], [tool("t9", "bash", {"command": "ls"})]])
def test_the_agent_sends_the_users_text_after_every_result_and_reserves_for_it(extra):
    ledger, client = FakeLedger(), FakeClient([response([tool("t1", "submit", {}), *extra], "tool_use"), submit("t2")])
    agent = ClaudeAgent("claude-haiku-5-5", ledger=ledger, client=client)
    agent.start("task", Limits(command_timeout_s=10, max_steps=9, wall_clock_s=30))
    assert agent.act(None) == {"tool": "submit"}
    obs = Observation("submit", text="Submission received.", user_text="caf\u00e9 " + USER[N])
    agent.act(obs.to_dict())
    sent = client.calls[1]["messages"][-1]["content"]
    assert sent[-1] == {"type": "text", "text": obs.user_text}
    assert [b["type"] for b in sent] == ["tool_result"] * (1 + len(extra)) + ["text"]
    first, second = (e[2] for e in ledger.events if e[0] == "reserve")
    assert second == 100 + 20 + len(json.dumps(sent, ensure_ascii=False).encode("utf-8"))  # last input and output, new bytes
    assert agent.transcript()[-2]["content"] == sent


def test_an_observation_without_user_text_has_no_such_key():
    assert "user_text" not in Observation("bash").to_dict() and Observation("bash", user_text="x").to_dict()["user_text"] == "x"


# -- the run ----------------------------------------------------------------------------------------------------------
def test_one_two_and_three_arms_and_the_other_readers(tmp_path):
    from statebench.export import sft
    for i, names in enumerate(([S], [N], [S, N], ARMS)):
        res = scripted(tmp_path / str(i), *names)
        assert res.ran == len(names) and "specific_check_analysis.py" in res.summary["arms_note"]
        assert res.summary["tasks"].keys() == set(names)
        assert "specific-check experiment" in (tmp_path / str(i) / "r1" / "summary.md").read_text(encoding="utf-8")
    counts = sft.export([res.run_dir], str(tmp_path / "o.jsonl"))
    assert counts["episodes"] == counts["skipped_feedback_arm"] == 3 and counts["kept"] == 0


@pytest.mark.parametrize("attr, value", [("GENERAL_TEXT", "Hm."), ("SPECIFIC_TEXT", "Hm."), ("NAMED_TEXT", "Hm."),
                                         ("SPECIFIC_CHECK_VERSION", "specific-3"), ("TOOL_PART", "Submission")])
def test_resume_refuses_changed_arms(tmp_path, monkeypatch, attr, value):
    res = scripted(tmp_path, S)
    assert scripted(tmp_path, S, resume=res.run_dir).skipped == 1
    monkeypatch.setattr(feedback, attr, value)
    with pytest.raises(ResumeError, match="feedback_arms"):
        scripted(tmp_path, S, resume=res.run_dir)


def test_an_unscored_episode_is_retried_once(tmp_path):
    first = scripted(tmp_path, *ARMS, rewards=RuntimeError("our bug"))
    assert not any(ln["scored"] for ln in first.lines)
    again = {"resume": first.run_dir, "retry_unscored": True}
    assert scripted(tmp_path, *ARMS, rewards=RuntimeError("again"), **again).ran == 3
    assert scripted(tmp_path, *ARMS, **again).ran == 0


# -- the dry runs -----------------------------------------------------------------------------------------------------
@pytest.fixture
def made(monkeypatch):
    """The seeds that get generated."""
    real, seeds = etl.generate, set()
    monkeypatch.setattr(etl, "generate", lambda s: seeds.add(s) or real(s))
    return seeds


def test_the_full_dry_run_plans_600_episodes_on_seed_0_alone(tmp_path, made):
    c = cfg(tmp_path, *ARMS, seeds=50, attempts=4, first=1200, budget_usd=9.0)
    r = dry_run_report(c)
    text = render_dry_run(r)
    assert r["episodes"] == 600 and "600 episodes" in text and "feedback arms specific-2" in text and made == {0}
    assert "@specific: seeds 1200-1249 x 4 attempt(s) = 200 episodes" in text
    plan = plan_episodes(c)
    groups = [plan[i:i + 3] for i in range(0, 600, 3)]
    assert all({n for n, _s, _a in g} == set(ARMS) and len({x[1:] for x in g}) == 1 for g in groups)
    assert {tuple(n for n, _s, _a in g) for g in groups} == set(permutations(ARMS))  # every order occurs


@pytest.mark.parametrize("names, episodes", [((S, N), 48), ((S,), 24), ((N,), 24)])
def test_the_pilot_and_top_up_dry_runs_plan_the_eight_used_seeds(tmp_path, made, names, episodes):
    c = cfg(tmp_path, *names, seeds=8, attempts=3, seed_numbers=PILOT, budget_usd=1.5)
    assert dry_run_report(c)["episodes"] == episodes and made == {0}
    assert {(n, s, a) for n, s, a in plan_episodes(c)} == {(n, s, a) for n in names for s in PILOT for a in range(3)}
