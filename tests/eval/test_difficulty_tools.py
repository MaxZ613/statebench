"""Flaky seeds, headroom warnings, detectable difference and the config block, on fake episode lines (no Docker)."""

import json
import math
import os

import pytest

from statebench.eval import stats
from statebench.eval.__main__ import main as cli_main
from statebench.eval.run import render_summary, write_summary

SQ2 = math.sqrt(2)


def ln(task, seed, attempt, passed, scored=True, split="dev"):
    return {"task": task, "seed": seed, "attempt": attempt, "scored": scored, "split": split,
            "reward": (1.0 if passed else 0.0) if scored else None, "category": "pass" if passed else "check:x",
            "steps": 2, "env_s": 1.0, "agent_s": 0.5, "usage": {"calls": 1}, "cost_usd": 0.01,
            "grader_version": f"{task}-1"}


def make_run(root, name, lines, *, attempts=1, split="dev", tasks=None, agent="claude:claude-sonnet-5-5",
             versions=None):
    tasks = tasks or sorted({x["task"] for x in lines})
    run_dir = os.path.join(str(root), name)
    os.makedirs(run_dir)
    cfg = {"run_id": name, "agent": agent, "attempts": attempts, "split": split, "tasks": tasks, "kind": "run",
           "seeds": len({x["seed"] for x in lines}), "first": 0, "effort": "medium", "max_tokens": 16000,
           "grader_versions": versions if versions is not None else {t: f"{t}-1" for t in tasks}}
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    with open(os.path.join(run_dir, "episodes.jsonl"), "w", encoding="utf-8") as fh:
        for x in lines:
            fh.write(json.dumps(x) + "\n")
    return run_dir


# -- hand-computed numbers --------------------------------------------------------------------------------------------
def test_detectable_difference_binomial_at_a_fixed_n_and_rate():
    # n = 20 episodes, 10 passed: p = 0.5, SE = sqrt(0.25 / 20) = 0.111803; 1.96 x sqrt(2) x SE = 0.30989
    d = stats.detectable_difference([1.0] * 10 + [0.0] * 10, 20, 1)
    assert d["value"] == pytest.approx(stats.Z95 * SQ2 * math.sqrt(0.25 / 20)) and d["value"] == pytest.approx(0.30989, abs=1e-5)
    assert d["floored"] is False and d["n"] == 20
    # n = 25, 5 passed: p = 0.2, SE = sqrt(0.16 / 25) = 0.08
    d = stats.detectable_difference([1.0] * 5 + [0.0] * 20, 25, 1)
    assert d["value"] == pytest.approx(stats.Z95 * SQ2 * 0.08)


def test_detectable_difference_floors_p_at_one_half_when_the_rate_is_0_or_1():
    for rates in ([1.0] * 15, [0.0] * 15):
        d = stats.detectable_difference(rates, 15, 1)
        assert d["floored"] is True
        assert d["value"] == pytest.approx(stats.Z95 * SQ2 * math.sqrt(0.25 / 15)) and d["value"] == pytest.approx(0.35783, abs=1e-5)
    assert "binomial" in d["method"] and "floored" in d["method"]


def test_detectable_difference_uses_the_seed_level_sd_with_attempts():
    # per-seed rates 0, 1, 1, 1: mean .75, squared deviations .5625 + 3 x .0625 = .75, variance .75 / 3 = .25,
    # sd .5, SE = .5 / sqrt(4) = .25, so 1.96 x sqrt(2) x .25 = 0.69295
    d = stats.detectable_difference([0.0, 1.0, 1.0, 1.0], 12, 3)
    assert d["value"] == pytest.approx(stats.Z95 * SQ2 * 0.25) and d["value"] == pytest.approx(0.69295, abs=1e-5)
    assert d["n"] == 4 and d["floored"] is False and "seed-level" in d["method"]
    # zero spread: sd floored at 0.5 (the largest possible), flagged
    d = stats.detectable_difference([1.0, 1.0, 1.0, 1.0], 12, 3)
    assert d["floored"] is True and d["value"] == pytest.approx(stats.Z95 * SQ2 * 0.25)
    # too little data
    assert stats.detectable_difference([1.0], 3, 3) is None and stats.detectable_difference([], 0, 1) is None


@pytest.mark.parametrize("b,c,p", [(0, 5, 0.0625), (5, 0, 0.0625), (1, 5, 0.21875), (3, 3, 1.0), (0, 0, 1.0),
                                    (2, 8, 0.109375), (0, 1, 1.0)])
def test_mcnemar_exact_hand_values(b, c, p):
    # (0, 5): n = 5, tail k <= 0 is 1/32, doubled 1/16. (1, 5): n = 6, (1 + 6) / 64 doubled. (2, 8): n = 10,
    # (1 + 10 + 45) / 1024 doubled. (3, 3): the doubled tail passes 1, so 1.
    assert stats.mcnemar_exact(b, c) == pytest.approx(p)


def test_mcnemar_refuses_negative_counts():
    with pytest.raises(ValueError):
        stats.mcnemar_exact(-1, 2)


# -- headroom ---------------------------------------------------------------------------------------------------------
def test_headroom_ceiling_floor_and_neither():
    assert stats.headroom(stats.wilson(5, 5))["status"] == "ceiling"
    assert "can't show a gain" in stats.headroom(stats.wilson(5, 5))["message"]
    assert stats.headroom(stats.wilson(0, 5))["status"] == "floor"
    assert "can't show a loss" in stats.headroom(stats.wilson(0, 5))["message"]
    assert stats.headroom(stats.wilson(5, 10))["status"] is None
    assert stats.headroom((0.0, 1.0))["status"] == "uninformative"
    assert stats.headroom(None)["status"] is None
    assert stats.headroom(stats.seed_bootstrap([1.0, 1.0, 1.0]))["status"] == "ceiling"


def test_summary_headroom_per_task_and_overall():
    lines = [ln("a", s, 0, True) for s in range(5)] + [ln("b", s, 0, s < 3) for s in range(6)] + \
            [ln("c", s, 0, False) for s in range(5)]
    s = stats.summarize(lines, 1)
    assert s["tasks"]["a"]["headroom"]["status"] == "ceiling"
    assert s["tasks"]["b"]["headroom"]["status"] is None  # 3/6: interval 0.19 - 0.81
    assert s["tasks"]["c"]["headroom"]["status"] == "floor"
    assert s["overall"]["headroom"]["status"] is None  # 8/16
    text = render_summary({**_summary_stub(s)})
    assert "Headroom warnings:" in text
    assert "- a: at the ceiling" in text and "- c: at the floor" in text and "- b:" not in text


def _summary_stub(s):
    return {"run_id": "r", "agent": "oracle", "split": "dev", "kind": "run", "tasks": list(s["tasks"]), "seeds": 5,
            "planned_episodes": 16, **s}


# -- flaky seeds ------------------------------------------------------------------------------------------------------
def test_flaky_counts_and_labels():
    per_seed = {("t", 0): [True, True, True], ("t", 1): [True, False, True], ("t", 2): [False, False, False],
                ("t", 3): [False, True, False], ("t", 4): [True]}  # seed 4 has one attempt: not judged
    f = stats.flaky(per_seed)
    assert (f["seeds_judged"], f["always_passed"], f["always_failed"], f["mixed"]) == (4, 1, 1, 2)
    assert [(m["seed"], m["label"]) for m in f["mixed_seeds"]] == [(1, "2/3"), (3, "1/3")]
    assert stats.flaky(per_seed, list_seeds=False)["mixed_seeds"] is None


def test_summary_flaky_only_with_attempts_above_one():
    one = stats.summarize([ln("t", 0, 0, True)], 1)
    assert one["overall"]["flaky"] is None
    lines = [ln("t", 0, a, True) for a in range(3)] + [ln("t", 1, a, a < 2) for a in range(3)] + \
            [ln("t", 2, a, False) for a in range(3)] + [ln("u", 0, a, a == 0) for a in range(3)]
    s = stats.summarize(lines, 3)
    assert s["tasks"]["t"]["flaky"]["mixed"] == 1 and s["tasks"]["t"]["flaky"]["always_failed"] == 1
    assert s["overall"]["flaky"]["mixed"] == 2 and s["overall"]["flaky"]["always_passed"] == 1
    text = render_summary(_summary_stub(s) | {"attempts": 3})
    assert "Flaky seeds" in text and "- t: 1 mixed, 1 always passed, 1 always failed (of 3 seeds): seed 1 2/3" in text
    assert "t seed 1 2/3, u seed 0 1/3" in text  # the overall line names the task


def test_unscored_attempts_are_left_out_of_flaky():
    lines = [ln("t", 0, 0, True), ln("t", 0, 1, False, scored=False), ln("t", 0, 2, True)]
    assert stats.summarize(lines, 3)["overall"]["flaky"]["mixed"] == 0


def test_heldout_summaries_show_counts_but_no_seed_numbers(tmp_path):
    lines = [ln("t", 900 + s, a, (s + a) % 2 == 0, split="heldout") for s in range(2) for a in range(2)]
    s = stats.summarize(lines, 2)
    assert s["overall"]["flaky"]["mixed"] == 2 and s["overall"]["flaky"]["mixed_seeds"] is None
    text = render_summary(_summary_stub(s) | {"attempts": 2})
    assert "2 mixed" in text and "900" not in text and "901" not in text


# -- the summary on a run folder --------------------------------------------------------------------------------------
def test_summary_command_warns_for_every_task_of_a_saturated_run(tmp_path, capsys):
    # the shape of the first paid run: three tasks, 5 seeds each, all passed, one attempt
    lines = [ln(t, s, 0, True) for t in ("toy_sum", "git_repair", "sqlite_etl") for s in range(5)]
    run_dir = make_run(tmp_path, "saturated", lines, versions={"toy_sum": "toy_sum-1", "git_repair": "git_repair-2",
                                                               "sqlite_etl": "sqlite_etl-1"})
    assert cli_main(["summary", run_dir]) == 0
    out = capsys.readouterr().out
    for t in ("toy_sum", "git_repair", "sqlite_etl", "all"):
        assert f"- {t}: at the ceiling" in out
    assert "Smallest detectable difference" in out and "binomial" in out
    assert "Config: agent `claude:claude-sonnet-5-5`, model claude-sonnet-5-5, effort medium, max_tokens 16000, " \
           "attempts 1, split dev; grader versions: git_repair git_repair-2, sqlite_etl sqlite_etl-1, " \
           "toy_sum toy_sum-1" in out
    with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as fh:
        j = json.load(fh)
    assert j["config"]["grader_versions"]["git_repair"] == "git_repair-2" and j["config"]["effort"] == "medium"
    assert j["tasks"]["toy_sum"]["headroom"]["status"] == "ceiling"
    assert j["overall"]["detectable_difference"]["floored"] is True
    with open(os.path.join(run_dir, "summary.md"), encoding="utf-8") as fh:
        assert fh.read() == out


def test_config_of_a_scripted_agent_has_no_model_and_grader_versions_fall_back_to_lines(tmp_path):
    lines = [ln("t", 0, 0, True)]
    run_dir = make_run(tmp_path, "scripted", lines, agent="oracle", versions={})
    s = write_summary(run_dir, json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8")), "scripted",
                      lines)
    assert s["config"]["model"] is None and s["config"]["grader_versions"] == {"t": "t-1"}
    assert "Config: agent `oracle`, attempts 1, split dev; grader versions: t t-1" in render_summary(s)
