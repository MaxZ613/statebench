"""tools/feedback_analysis.py on made-up episodes whose answers are known."""

from __future__ import annotations

import importlib.util
import json
import random
import time
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "feedback_analysis.py"
_spec = importlib.util.spec_from_file_location("feedback_analysis", TOOL)
fa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fa)

W, R = 0.0, 1.0  # wrong, right


def line(arm, seed, attempt, first, final, **kw):
    ln = {"task": f"sqlite_etl_hard@{arm}", "arm": arm, "seed": seed, "attempt": attempt, "scored": True,
          "reward": final, "end": "submit", "category": "pass" if final else "check:x"}
    if arm != "forms":
        ln["first"] = None if first is None else {"reward": first, "how": "submit"}
    return ln | kw


def config(seeds, attempts=3, first=100):
    return {"run_id": "t", "agent": "a", "effort": "medium", "first": first, "seeds": seeds, "attempts": attempts,
            "tasks": [f"sqlite_etl_hard@{a}" for a in fa.ARMS], "feedback_arms": {"version": "feedback-1"}}


def episodes(seeds, verdict, neutral, forms):
    """Each arm: a list of (first, final) per attempt, the same on every seed."""
    out = []
    for s in range(100, 100 + seeds):
        for arm, eps in (("verdict", verdict), ("neutral", neutral), ("forms", forms)):
            out += [line(arm, s, i, f, z) for i, (f, z) in enumerate(eps)]
    return out


def write(tmp_path, cfg, lines):
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8",
                                             newline="\n")
    return str(tmp_path)


def test_a_planted_effect_is_found(tmp_path, capsys):
    """Verdict repairs 2 of 2 wrong first submits per seed, neutral repairs none and breaks its one right one."""
    lines = episodes(30, [(W, R), (W, R), (R, R)], [(W, W), (W, W), (R, W)], [(None, R)] * 3)
    t = time.monotonic()
    assert fa.main([write(tmp_path, config(30), lines)]) == 0
    assert time.monotonic() - t < 60
    text = capsys.readouterr().out
    r = fa.analyse(config(30), lines)
    est = r["estimates"]
    assert est["test1"]["value"] == pytest.approx(2 / 3 + 1 / 3) and est["test2"]["value"] == pytest.approx(2 / 3)
    assert r["p"] == [1 / 10_001, 1 / 10_001] and r["p_holm"] == [2 / 10_001, 2 / 10_001]
    assert est["verdict_repair"]["value"] == 1.0 and est["neutral_repair"]["value"] == 0.0
    assert est["neutral_break"]["value"] == 1.0 and est["first_gap"]["value"] == 0.0
    assert est["test1"]["ci"] == (pytest.approx(1.0), pytest.approx(1.0))  # every seed is the same
    assert "supported" in r["decisions"]["test 1"] and "removes most failures" in r["decisions"]["test 2"]
    assert "neutral arm" not in r["decisions"]
    assert "30 of 30 seeds analysed" in text and "60 of 60 wrong first submits, 100.0%" in text
    assert fa.main([str(tmp_path)]) == 0 and capsys.readouterr().out == text  # the same text every time


def test_no_effect_at_all_gives_p_1():
    same = [(W, W), (W, R), (R, R)]
    r = fa.analyse(config(10), episodes(10, same, same, [(None, W), (None, R), (None, W)]))
    assert r["estimates"]["test1"]["value"] == 0 and r["p"] == [1.0, 1.0] and r["p_holm"] == [1.0, 1.0]
    assert "unsupported" in r["decisions"]["test 2"]


def test_the_exact_p_value_with_ties():
    # one seed, 3 against 3: 2 of the 20 labellings are as extreme (p = 0.1); equal statistics count as hits
    p = fa.permutation_p([([1, 1, 1], [0, 0, 0])], random.Random(0))
    assert p == pytest.approx(0.1, abs=0.01)
    # 1 against 1: both labellings tie, and so do seeds with no spread at all
    assert fa.permutation_p([([1], [0])], random.Random(0)) == 1.0
    assert fa.permutation_p([([1, 1, 1], [1, 1, 1])] * 4, random.Random(0)) == 1.0
    # 3 against 6, as in test 2: 1 of 84 labellings
    p = fa.permutation_p([([1, 1, 1], [0] * 6)], random.Random(0))
    assert p == pytest.approx(1 / 84, abs=0.004)


def test_the_test_keeps_its_level_when_seeds_differ_in_difficulty(monkeypatch):
    monkeypatch.setattr(fa, "PERMUTATIONS", 199)
    rng = random.Random(5)
    hits = 0
    for _ in range(400):
        groups = []
        for _ in range(12):
            p = rng.random()
            groups.append(([int(rng.random() < p) for _ in range(3)], [int(rng.random() < p) for _ in range(3)]))
        hits += fa.permutation_p(groups, rng) <= 0.05
    assert hits / 400 < 0.08


def test_holm():
    assert fa.holm([0.01, 0.04]) == [0.02, 0.04]
    assert fa.holm([0.04, 0.03]) == [0.06, 0.06]
    assert fa.holm([0.9, 0.6]) == [1.0, 1.0]


def test_only_complete_seeds_count(tmp_path):
    ok = [(W, W), (W, W), (R, R)]
    lines = episodes(5, ok, ok, [(None, R)] * 3)
    lines = [ln for ln in lines if not (ln["seed"] == 101 and ln["arm"] == "forms" and ln["attempt"] == 2)]
    for ln in lines:
        if ln["seed"] == 103 and ln["arm"] == "verdict" and ln["attempt"] == 0:
            ln.update(scored=False, reward=None, category="harness_error")
    lines = [ln for ln in lines if ln["seed"] != 104]
    cfg, read = fa.load(write(tmp_path, config(5), lines))
    r = fa.analyse(cfg, read)
    assert r["seeds"] == [100, 102] and set(r["left_out"]) == {101, 103, 104} and r["episodes_left_out"] == 8 + 9
    assert r["left_out"][101] == "forms 2 not run"
    assert r["left_out"][103] == "verdict 0 unscored (harness_error)"
    assert r["totals"]["verdict n"] == 6
    assert "seed 103: verdict 0 unscored" in fa.render(cfg, r)


def test_a_retried_episode_counts_by_its_last_line(tmp_path):
    ok = [(W, W)]
    lines = episodes(1, ok, ok, [(None, R)])
    bad = lines[0] | {"scored": False, "reward": None, "category": "harness_error"}
    cfg, read = fa.load(write(tmp_path, config(1, 1), [bad, *lines]))
    assert fa.analyse(cfg, read)["seeds"] == [100]


def test_an_episode_without_a_first_submit_has_one_state():
    assert fa.outcome(line("neutral", 1, 0, None, W)) == (0, 0)
    assert fa.outcome(line("neutral", 1, 0, None, R)) == (1, 1)
    assert fa.outcome(line("forms", 1, 0, None, R)) == (1, 1)
    lines = episodes(2, [(None, W)], [(W, W)], [(None, W)])
    for ln in lines:
        if ln["arm"] == "verdict":
            ln["end"] = "max_steps"
    r = fa.analyse(config(2, 1), lines)
    assert r["limits"] == {"verdict": 2} and r["one_state"] == {"verdict": 2}
    assert "no first" not in fa.render(config(2, 1), r)


def test_a_verdict_episode_whose_two_grades_disagree_is_shown():
    r = fa.analyse(config(2, 1), episodes(2, [(R, W)], [(R, R)], [(None, R)]))
    assert r["disagreeing_grades"] == [(100, 0), (101, 0)]


def test_rates_with_nothing_to_count_and_no_seeds():
    r = fa.analyse(config(2, 1), episodes(2, [(R, R)], [(R, R)], [(None, R)]))
    assert r["estimates"]["verdict_repair"] == {"value": None, "ci": None, "undefined": fa.RESAMPLES}
    assert "undefined (nothing to count)" in fa.render(config(2, 1), r)
    r = fa.analyse(config(2, 1), [])
    assert "nothing to analyse" in fa.render(config(2, 1), r)


def test_an_effect_that_is_only_the_neutral_arm_breaking_things_is_flagged():
    """Equal repair (1 of 2) in both arms; neutral also breaks its right one: test 1 is significant all the same."""
    r = fa.analyse(config(30), episodes(30, [(W, R), (W, W), (R, R)], [(W, R), (W, W), (R, W)], [(None, R)] * 3))
    assert r["p_holm"][0] <= 0.05 and r["estimates"]["repair_gap"]["value"] == 0
    assert "not shown" in r["decisions"]["test 1"] and "neutral arm broke" in r["decisions"]["test 1"]
    r = fa.analyse(config(30), episodes(30, [(W, R), (W, R), (R, R)], [(W, W), (W, W), (R, R)], [(None, R)] * 3))
    assert r["estimates"]["repair_gap"]["value"] == 1 and "supported" in r["decisions"]["test 1"]


def _est(t1, ci1, repair, t2=0.2, forms=0.9, neutral=(-0.1, 0.1)):
    return {"test1": {"value": t1, "ci": ci1}, "verdict_repair": {"value": repair}, "test2": {"value": t2},
            "forms_final": {"value": forms}, "neutral_change": {"ci": neutral},
            "repair_gap": {"ci": (0.1, 0.2)}}


@pytest.mark.parametrize("p1, est, want", [
    (0.05, _est(0.2, (0.1, 0.3), 0.5), "supported"), (0.01, _est(0.2, (0.1, 0.3), 0.49), "too strong"),
    (0.01, _est(0.2, (0.1, 0.3), 0.6) | {"repair_gap": {"ci": (0.0, 0.2)}}, "not shown"),
    (0.01, _est(-0.2, (-0.3, -0.1), 0.6), "no rule"), (0.051, _est(0.05, (-0.02, 0.14), 0.6), "fails here"),
    (0.2, _est(0.08, (-0.02, 0.15), 0.6), "inconclusive"), (0.2, _est(0.3, (0.16, 0.4), 0.6), "no rule")])
def test_the_rules_of_test_1(p1, est, want):
    assert want in fa.decide(p1, 1.0, est)["test 1"]


@pytest.mark.parametrize("p2, est, want", [
    (0.01, _est(0, (0, 0), 0, 0.2, 0.85), "removes most"), (0.01, _est(0, (0, 0), 0, 0.2, 0.84), "no rule"),
    (0.01, _est(0, (0, 0), 0, -0.1, 0.9), "no rule"), (0.06, _est(0, (0, 0), 0, 0.2, 0.9), "unsupported")])
def test_the_rules_of_test_2(p2, est, want):
    assert want in fa.decide(1.0, p2, est)["test 2"]


def test_model_errors_after_a_first_submit_are_shown_as_wrong_and_retries_are_counted(tmp_path, capsys):
    lines = episodes(4, [(W, R)] * 3, [(W, W)] * 3, [(None, R)] * 3)
    lost = {"scored": False, "reward": None, "category": "agent_error:bad_response"}
    lines[0] |= lost  # verdict, seed 100: wrong at its first submit, then unscored
    lines[13] |= lost | {"category": "agent_error:api_error"}  # seed 101: not the model's doing
    r = fa.analyse(config(4), [lines[13] | {"attempt": 0}, *lines])
    assert r["seeds"] == [102, 103] and r["sensitivity"]["seeds"] == 3
    assert r["estimates"]["test1"]["value"] == 1 and r["sensitivity"]["value"] == pytest.approx(8 / 9)
    assert sum(r["unscored"].values()) == 3 and sum(r["still_unscored"].values()) == 2
    assert fa.main([write(tmp_path, config(4), lines)]) == 0
    text = capsys.readouterr().out
    assert "count as wrong (3 seeds): +88.9 points" in text and "still unscored after retries" in text
    whole = episodes(4, [(W, R)] * 3, [(W, W)] * 3, [(None, R)] * 3)
    assert "sensitivity" not in fa.analyse(config(4), whole)


def test_a_model_error_before_any_first_submit_stays_out():
    lines = episodes(3, [(W, R)] * 3, [(W, W)] * 3, [(None, R)] * 3)
    lines[0] |= {"scored": False, "reward": None, "category": "agent_error:refusal", "first": None}
    assert "sensitivity" not in fa.analyse(config(3), lines)


def test_only_the_designed_run_is_called_a_result():
    design = config(30, first=1020) | {"agent": "claude:claude-haiku-5-5:medium", "max_tokens": 16000, "split": "dev"}
    assert fa.off_design(design) == [] == fa.off_design(design | {"agent": "claude:claude-haiku-5-5"})
    assert len(fa.off_design(design | {"first": 1000, "seeds": 1})) == 2
    assert fa.off_design(design | {"agent": "claude:claude-sonnet-5-5"})
    r = fa.analyse(config(3), episodes(3, [(W, R)] * 3, [(W, W)] * 3, [(None, R)] * 3))
    assert "**Not the designed run**" in fa.render(config(3), r)


def test_the_rule_for_the_neutral_arm():
    assert "neutral arm" in fa.decide(1.0, 1.0, _est(0, (0, 0), 0, neutral=(0.01, 0.2)))
    assert "neutral arm" not in fa.decide(1.0, 1.0, _est(0, (0, 0), 0, neutral=(0.0, 0.2)))


def test_other_folders_are_refused(tmp_path, capsys):
    assert fa.main([str(tmp_path)]) == 2
    cfg = config(1) | {"tasks": ["sqlite_etl_hard"]}
    assert fa.main([write(tmp_path, cfg, [])]) == 2 and "three arms" in capsys.readouterr().err
    assert fa.main([]) == 2
