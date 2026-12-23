"""tools/double_check_analysis.py on made-up episodes whose answers are known."""

from __future__ import annotations

import importlib.util
import itertools
import json
import random
import time
from fractions import Fraction
from pathlib import Path

import pytest

from statebench.eval import feedback

TOOL = Path(__file__).resolve().parents[2] / "tools" / "double_check_analysis.py"
_spec = importlib.util.spec_from_file_location("double_check_analysis", TOOL)
da = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(da)

N, K, F = "received", "check", "wrong"
W, R = 0.0, 1.0  # wrong, right
FIRST = 1050  # only a number here: nothing is generated


def line(arm, seed, attempt, first, final, *, ran=1, touched=True, sent=True, **kw):
    ln = {"task": f"sqlite_etl_hard@{arm}", "arm": arm, "seed": seed, "attempt": attempt, "scored": True,
          "reward": final, "end": "submit", "category": "pass" if final else "check:x", "cost_usd": 0.03,
          "first": None if first is None else {"reward": first, "how": "submit"},
          "double_check": {"message_sent": sent, "commands_after": ran if sent else None, "first_cost_usd": 0.01,
                           "first_archive_sha256": "a", "final_archive_sha256": "b" if ran and touched else "a"}}
    return ln | kw


def config(seeds, attempts=3):
    names = [f"sqlite_etl_hard@{a}" for a in (N, K, F)]
    return {"run_id": "t", "agent": "claude:claude-haiku-5-5:medium", "effort": "medium", "max_tokens": 16000,
            "split": "dev", "kind": "run", "tasks_dir": None, "first": FIRST, "seeds": seeds, "attempts": attempts,
            "tasks": names, "feedback_arms": feedback.config_block(names),
            "grader_versions": {n: "sqlite_etl_hard-3" for n in names}}


def episodes(seeds, received, check, wrong):
    """Each arm: a list of (first, final) or (first, final, options) per attempt, the same on every seed."""
    out = []
    for s in range(FIRST, FIRST + seeds):
        for arm, eps in ((N, received), (K, check), (F, wrong)):
            out += [line(arm, s, i, e[0], e[1], **(e[2] if len(e) > 2 else {})) for i, e in enumerate(eps)]
    return out


def report(lines, seeds, attempts=3):
    c = config(seeds, attempts)
    r = da.analyse(c, lines)
    return r, da.render(c, r)


def rows(r):
    return [k for k, _v in da.decide(r["verdicts"], r["estimates"], lambda name: da.show_gap_alone(r, name))]


def write(tmp_path, cfg, lines):
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8",
                                             newline="\n")
    return str(tmp_path)


# -- the exact test ---------------------------------------------------------------------------------------------------
def brute_force(gs):
    """The definition, by listing every relabelling of every group."""
    per_group, stat = [], Fraction(0)
    for na, ka, nb, kb in gs:
        events = [1] * ka + [0] * (na - ka) + [1] * kb + [0] * (nb - kb)
        expected = Fraction(na * sum(events), len(events)) if events else Fraction(0)
        stat += ka - expected
        per_group.append([sum(events[i] for i in pick) - expected
                          for pick in itertools.combinations(range(len(events)), na)])
    totals = [sum(t) for t in itertools.product(*per_group)]
    return stat, Fraction(sum(abs(t) >= abs(stat) for t in totals), len(totals))


@pytest.mark.parametrize("gs, stat, p", [
    ([(3, 3, 3, 0)], Fraction(3, 2), Fraction(2, 20)),        # both ends of 20 labellings
    ([(1, 1, 1, 0)], Fraction(1, 2), Fraction(1)),            # two labellings that tie
    ([(1, 1, 2, 0)], Fraction(2, 3), Fraction(1, 3)),         # unequal: only this labelling is as far
    ([(2, 0, 1, 1)], Fraction(-2, 3), Fraction(1, 3)),        # the same, the other way round
    ([(3, 3, 3, 0)] * 2, Fraction(3), Fraction(2, 400)),
    # each group gives 2/3 (1 way of 3) or -1/3 (2 ways), so the sums are 4/3 (1 way), 1/3 (4 ways) and -2/3 (4 ways)
    ([(1, 1, 2, 0), (2, 2, 1, 0)], Fraction(4, 3), Fraction(1, 9)),
])
def test_the_exact_p_against_hand_counts(gs, stat, p):
    got = da.exact_test([da.Group(*g) for g in gs])
    assert (got.statistic, got.p) == (stat, p) == brute_force(gs)


def test_the_exact_p_is_the_brute_force_count():
    rng = random.Random(3)
    for _ in range(150):
        gs = []
        for _ in range(rng.randint(1, 4)):
            na, nb = rng.randint(0, 3), rng.randint(0, 3)
            gs.append((na, rng.randint(0, na), nb, rng.randint(0, nb)))
        got = da.exact_test([da.Group(*g) for g in gs])
        assert (got.statistic, got.p) == brute_force(gs), gs


def test_groups_that_can_add_nothing():
    """One arm only, all events or no events: nothing added, p = 1 when that is all there is."""
    dull = [da.Group(3, 2, 0, 0), da.Group(0, 0, 2, 1), da.Group(2, 2, 1, 1), da.Group(2, 0, 3, 0), da.Group(0, 0, 0, 0)]
    assert da.exact_test(dull) == (0, 1, 0) == da.exact_test([])
    real = da.Group(3, 3, 3, 0)
    assert da.exact_test([*dull, real]) == da.exact_test([real]) and da.exact_test([real]).informative == 1


def test_the_level_holds_with_no_effect_and_unequal_groups():
    rng = random.Random(5)
    hits = 0
    for _ in range(1500):
        gs = []
        for _ in range(15):
            p, na, nb = rng.random(), rng.randint(0, 3), rng.randint(0, 3)
            gs.append(da.Group(na, sum(rng.random() < p for _ in range(na)), nb, sum(rng.random() < p for _ in range(nb))))
        hits += da.exact_test(gs).p <= 0.05
    assert 0.005 < hits / 1500 <= 0.06


def test_a_real_difference_is_found():
    assert da.exact_test([da.Group(2, 2, 1, 0)] * 20).p < 0.001


# -- which episodes count ---------------------------------------------------------------------------------------------
def test_one_arm_only_seeds_count_in_the_rates_but_not_in_the_test():
    lines = episodes(2, [(W, W)] * 3, [(W, W)] * 3, [(W, R)] * 3)
    for ln in lines:  # on the second seed every check episode was right at first
        if ln["seed"] == FIRST + 1 and ln["arm"] == K:
            ln["first"]["reward"] = ln["reward"] = R
    r, _t = report(lines, 2)
    assert r["tests"][0].informative == 1 and r["tests"][0].p == Fraction(1, 10)
    assert r["totals"]["wrong wrong"] == 6 and r["totals"]["check wrong"] == 3 and r["totals"]["check right"] == 3


def test_an_episode_without_a_message_is_left_out_and_its_seed_stays():
    before = {"sent": False, "end": "max_steps"}
    lines = episodes(2, [(W, W)] * 3, [(W, W)] * 3, [(W, R), (W, W, before), (None, W, before)])
    r, text = report(lines, 2)
    assert r["seeds"] == [FIRST, FIRST + 1] and r["no_message"] == {F: 4}
    assert r["totals"]["wrong sent"] == r["totals"]["wrong wrong"] == 2
    assert r["estimates"]["repair wrong"]["value"] == 1.0
    assert "left out of every rate and test: received 0, check 0, wrong 4" in text
    assert "wrong: 2 ended as max_steps at the first submit" in text
    assert "wrong: 2 ended as max_steps before the first submit" in text


def test_a_limit_after_the_message_counts_as_graded():
    r, text = report(episodes(1, [(R, W, {"end": "wall_clock"})], [(R, R)], [(R, R)], ), 1, 1)
    assert r["totals"]["received right changed"] == 1 and r["limits_after"] == {N: 1} and not r["no_message"]


def test_incomplete_seeds_are_left_out_with_the_reason():
    lines = episodes(4, [(W, W)] * 3, [(W, W)] * 3, [(W, R)] * 3)
    lines = [ln for ln in lines if (ln["seed"], ln["arm"], ln["attempt"]) != (FIRST, K, 2) and ln["seed"] != FIRST + 3]
    for ln in lines:
        if (ln["seed"], ln["arm"], ln["attempt"]) == (FIRST + 1, F, 0):
            ln |= {"scored": False, "reward": None, "category": "harness_error", "double_check": None}
    r, text = report(lines, 4)
    assert r["seeds"] == [FIRST + 2] and r["left_out"][FIRST] == "check 2 not run"
    assert r["left_out"][FIRST + 1] == "wrong 0 unscored (harness_error)" and r["episodes_left_out"] == 8 + 9
    assert f"seed {FIRST + 1}: wrong 0 unscored" in text


def test_a_retried_episode_counts_by_its_last_line():
    lines = episodes(1, [(W, W)], [(W, W)], [(W, R)])
    lost = lines[0] | {"scored": False, "reward": None, "category": "harness_error"}
    r, _t = report([lost, *lines], 1, 1)
    assert r["seeds"] == [FIRST] and r["unscored"] == {N: 1} and not r["still_unscored"]


def test_a_scored_line_without_the_record_is_refused(tmp_path, capsys):
    lines = episodes(1, [(W, W)], [(W, W)], [(W, R)])
    del lines[0]["double_check"]
    assert da.main([write(tmp_path, config(1, 1), lines)]) == 2 and "no record of the message" in capsys.readouterr().err


# -- estimates --------------------------------------------------------------------------------------------------------
def test_bounds_at_0_and_100_percent():
    assert da.one_sided_bound(0, 59) == pytest.approx(1 - 0.05 ** (1 / 59)) == pytest.approx(0.0495, abs=1e-3)
    assert da.one_sided_bound(59, 59) == pytest.approx(0.9505, abs=1e-3)
    assert da.one_sided_bound(0, 1) == pytest.approx(0.95)
    assert da.one_sided_bound(1, 2) is None is da.one_sided_bound(0, 0)
    r, text = report(episodes(20, [(R, R)] * 3, [(R, W)] * 3, [(R, R), (R, R), (R, W)]), 20)
    assert "received: 0 of 60, 0.0% [one-sided 95% bound: at most 4.9%]" in text
    assert "check: 60 of 60, 100.0% [one-sided 95% bound: at least 95.1%]" in text
    assert "wrong: 20 of 60, 33.3% [33.3%, 33.3%]" in text
    assert "treats episodes as independent" in text


def test_nothing_to_count():
    r, text = report(episodes(3, [(R, R)] * 3, [(R, R)] * 3, [(R, R)] * 3), 3)
    assert r["estimates"]["repair F-K"]["value"] is None and [t.p for t in r["tests"]] == [1, 1, 1]
    assert text.count("No seed can add anything to this test, so p = 1.") == 3
    assert "0 of 0, undefined (nothing to count)" in text
    assert rows(r) == ["2 not significant", "1 and 2 not significant", "3 not significant"]
    r, text = report([], 3)
    assert "nothing to analyse" in text


def test_resamples_with_nothing_to_count_are_left_out_and_counted():
    lines = episodes(3, [(R, R)], [(R, R)], [(R, R)])
    for ln in lines:
        if ln["seed"] == FIRST:
            ln["first"]["reward"] = W
    r, text = report(lines, 3, 1)
    # a seed is missed by all 3 draws with probability (2/3)^3
    assert r["estimates"]["repair F-K"]["undefined"] == pytest.approx(da.fa.RESAMPLES * 8 / 27, rel=0.05)
    assert "; undefined in" in text


def test_what_agents_did_after_the_message():
    unknown = {"double_check": {"message_sent": True, "commands_after": 2, "first_cost_usd": None,
                                "first_archive_sha256": "a", "final_archive_sha256": None}}
    r, text = report(episodes(2, [(R, R, {"ran": 0}), (R, R, {"touched": False}), (R, W, {"ran": 3})],
                              [(R, R, unknown), (W, W, {"ran": 0}), (W, R, {"ran": 5})],
                              [(W, R, {"ran": 2}), (W, W, {"ran": 2}), (W, W, {"ran": 0})]), 2)
    t = r["totals"]
    assert [t[f"received right {d}"] for d in ("nothing", "untouched", "touched", "unknown")] == [2, 2, 2, 0]
    assert t["check right unknown"] == 2 and "check, commands but an archive is missing: 2 of 2" in text
    assert "received, commands but an archive is missing" not in text
    assert (t["wrong wrong ran"], t["wrong wrong"]) == (4, 6) and r["estimates"]["repair if ran wrong"]["value"] == 0.5
    assert r["added"]["wrong wrong"] == {"n": 6, "commands": pytest.approx(4 / 3), "cost": pytest.approx(0.02),
                                         "no_cost": 0}
    assert r["added"]["check right"]["no_cost"] == 2 and "- (2 without a cost)" in text
    assert "Files that changed though nothing ran after the message (must be none): none" in text


def test_a_change_with_no_command_is_shown():
    lines = episodes(1, [(R, R, {"ran": 0})], [(R, R)], [(R, R)])
    lines[0]["double_check"]["final_archive_sha256"] = "z"
    r, _t = report(lines, 1, 1)
    assert r["unexplained"] == [(FIRST, N, 0)]


# -- the decision rows ------------------------------------------------------------------------------------------------
NOTHING = {"ran": 0}


@pytest.mark.parametrize("received, check, wrong, want, say", [
    # told repairs all; check and received nothing: 1, and most check agents ran a command
    ([(W, W)] * 3, [(W, W)] * 3, [(W, R)] * 3, ["1 significant", "2 not significant", "3 not significant"], "this request to double-check."),
    # the same, but the check agents ran nothing
    ([(W, W)] * 3, [(W, W, NOTHING)] * 3, [(W, R)] * 3, ["1 significant", "2 not significant", "3 not significant"], "weaker push"),
    # a third of the check agents ran nothing: not most
    ([(W, W)] * 3, [(W, W), (W, W), (W, W, NOTHING)], [(W, R)] * 3,
     ["1 significant", "2 not significant", "3 not significant"], "this request to double-check."),
    # check repairs as much as told
    ([(W, W)] * 3, [(W, R)] * 3, [(W, R)] * 3,
     ["2 significant", "2 significant, 1 not, interval of wrong minus check inside +/-20 points", "3 not significant"],
     "mostly a push to look again"),
    ([(W, W)] * 3, [(W, W)] * 3, [(W, W)] * 3, ["2 not significant", "1 and 2 not significant", "3 not significant"], "unresolved"),
    ([(R, R)] * 3, [(R, R)] * 3, [(R, W), (R, W), (R, R)], ["2 not significant", "1 and 2 not significant", "3 significant"],
     'agents told "not correct" about right work broke it in 66.7% of cases, against 0.0% after the neutral line; the '
     "difference is +66.7 points [+66.7, +66.7]"),
    ([(R, W)] * 3, [(R, R)] * 3, [(R, R)] * 3, ["2 not significant", "1 and 2 not significant", "3 significant, but not as expected"],
     "no rule covers this"),
    # told repairs less than check: no rule for 1, and neither of the "1 not" rows
    ([(W, W)] * 3, [(W, R)] * 3, [(W, W)] * 3,
     ["2 significant", "3 not significant", "1 significant, but not as expected"], "no rule covers this"),
])
def test_the_decision_rows(received, check, wrong, want, say):
    r, text = report(episodes(40, received, check, wrong), 40)
    assert rows(r) == want and say in text
    assert ("weaker push" in text) == (say == "weaker push") and "safe" not in text


def test_each_difference_is_the_first_arm_minus_the_second():
    r, text = report(episodes(4, [(W, R), (W, W), (W, W), (W, W), (R, W), (R, R), (R, R), (R, R)],
                              [(W, R), (W, R), (W, W), (W, W), (R, W), (R, W), (R, R), (R, R)],
                              [(W, R)] * 4 + [(R, W)] * 4), 4, 8)
    got = {k: r["estimates"][k]["value"] for k in da.GAPS}
    assert got == {"repair F-K": 0.5, "repair K-N": 0.25, "repair F-N": 0.75, "break F-N": 0.75, "break K-N": 0.25}
    assert "wrong minus received (not tested): +75.0 points" in text
    assert "check minus received (not tested): +25.0 points" in text


def test_a_quoted_interval_with_no_width_says_so():
    """No breaks at all, and full repair in both arms: the rows that may be quoted alone carry the arms' own bounds."""
    _r, text = report(episodes(5, [(R, R), (W, W), (W, W)], [(R, R), (W, R), (W, R)], [(R, R), (W, R), (W, R)]), 5)
    row = next(x for x in text.splitlines() if x.startswith("- 3 not significant"))
    assert "no width" in row and row.count("0 of 5, 0.0% [one-sided 95% bound: at most 45.1%]") == 2
    row = next(x for x in text.splitlines() if "inside +/-20 points" in x)
    assert "no width" in row and row.count("10 of 10, 100.0% [one-sided 95% bound: at least 74.1%]") == 2


def test_a_push_helps_and_the_rest_is_unresolved():
    """2 significant, 1 not, and the interval of wrong minus check too wide to call them close."""
    lines = episodes(8, [(W, W)] * 3, [(W, R)] * 3, [(W, R)] * 3)
    for ln in lines:  # told misses one repair on seeds 0-3, check on seeds 4-5
        if ln["attempt"] == 0 and ln["seed"] - FIRST in {F: range(4), K: range(4, 6), N: ()}[ln["arm"]]:
            ln["reward"] = W
    r, _t = report(lines, 8)
    assert r["verdicts"][:2] == ["not significant", "significant"]
    assert "2 significant, 1 not, interval wider than +/-20 points" in rows(r)


@pytest.mark.parametrize("p, stat, diff, want", [
    (Fraction(1, 20), 1, 0.1, "significant"), (Fraction(51, 1000), 1, 0.1, "not significant"),
    (0.01, -1, -0.1, "no rule covers this"), (0.01, 1, -0.1, "no rule covers this"),
    (0.01, -1, 0.1, "no rule covers this"), (0.2, -1, 0.1, "not significant")])
def test_significant_needs_both_signs(p, stat, diff, want):
    assert da.verdict(p, stat, diff) == want


def test_sign_disagreement_end_to_end():
    """Within every seed that has both arms told repairs more, yet pooled it repairs less (easy seeds have check only)."""
    lines = episodes(40, [(W, W)] * 3, [(W, W)] * 3, [(W, R), (W, W), (W, W)])
    for ln in lines:
        if ln["seed"] >= FIRST + 15:  # here every told episode was right at first, and check repairs everything
            if ln["arm"] == F:
                ln["first"]["reward"] = ln["reward"] = R
            elif ln["arm"] == K:
                ln["reward"] = R
    r, _t = report(lines, 40)
    assert r["tests"][0].statistic > 0 > r["estimates"]["repair F-K"]["value"] and r["p_holm"][0] <= 0.05
    assert r["verdicts"][0] == "no rule covers this" and "1 significant, but not as expected" in rows(r)


# -- the model's own errors -------------------------------------------------------------------------------------------
def test_model_errors_after_a_first_submit_are_counted_as_wrong_beside_the_main_tests():
    lines = episodes(4, [(R, R)] * 3, [(W, W)] * 3, [(R, R)] * 3)
    lost = {"scored": False, "reward": None, "category": "agent_error:bad_response"}
    lines[6] |= lost  # the first seed, wrong arm, right at its first submit
    lines[9] |= lost | {"category": "agent_error:api_error"}  # the second seed: not the model's doing
    r, text = report(lines, 4)
    assert r["seeds"] == [FIRST + 2, FIRST + 3] and r["sensitivity_seeds"] == 3
    assert r["totals"]["wrong right changed"] == 0 and r["sensitivity"]["totals"]["wrong right changed"] == 1
    assert "3 seeds. Described, not used by the rules below." in text
    lines[7] |= lost | {"category": "harness_error"}  # the first seed now stays incomplete either way
    r, text = report(lines, 4)
    assert r["sensitivity"] is None and "The results are the same as above." in text
    assert "also those a retry replaced: received 0, check 0, wrong 1." in text
    r, text = report(episodes(4, [(R, R)] * 3, [(W, W)] * 3, [(R, R)] * 3), 4)
    assert r["sensitivity"] is None and "also those a retry replaced: received 0, check 0, wrong 0." in text


def test_a_refusal_counts_as_wrong_even_when_its_retry_was_scored():
    lines = episodes(2, [(R, R)] * 3, [(W, W)] * 3, [(R, R)] * 3)
    refusal = lines[6] | {"scored": False, "reward": None, "category": "agent_error:refusal"}
    r, text = report([refusal, *lines], 2)  # the scored retry is the later line
    assert r["seeds"] == [FIRST, FIRST + 1] and r["totals"]["wrong right changed"] == 0  # the main analysis: the retry
    assert r["sensitivity"]["totals"]["wrong right changed"] == 1 and r["sensitivity_seeds"] == 2
    assert "also those a retry replaced: received 0, check 0, wrong 1." in text
    # an error before any first submit is not one of these
    r, _t = report([refusal | {"first": None}, *lines], 2)
    assert r["sensitivity"] is None and not r["model_errors"]


# -- the folder -------------------------------------------------------------------------------------------------------
def test_the_designed_run_end_to_end(tmp_path, capsys):
    rng = random.Random(9)
    lines = []
    for s in range(FIRST, FIRST + 40):
        for arm in (N, K, F):
            for a in range(3):
                first = float(rng.random() < 0.6)
                final = float(rng.random() < (0.95 if first else {N: 0.1, K: 0.4, F: 0.9}[arm]))
                lines.append(line(arm, s, a, first, final, ran=rng.randint(0, 4), touched=rng.random() < 0.5))
    folder = write(tmp_path, config(40), lines)
    t = time.monotonic()
    assert da.main([folder]) == 0
    assert time.monotonic() - t < 60
    text = capsys.readouterr().out
    assert "40 of 40 seeds analysed" in text and "Not the designed run" not in text and "Left out: nothing" in text
    assert da.main([folder]) == 0 and capsys.readouterr().out == text  # the same text every time


def test_only_the_designed_run_is_called_a_result(tmp_path, capsys):
    assert da.off_design(config(40)) == []
    smoke = config(1, 1) | {"first": 1000}
    lines = [ln | {"seed": 1000} for ln in episodes(1, [(W, W)], [(W, R)], [(R, R)])]
    assert len(da.off_design(smoke)) == 3
    assert da.main([write(tmp_path, smoke, lines)]) == 0 and "**Not the designed run**" in capsys.readouterr().out
    c = config(40)
    for change in ({"agent": "claude:claude-sonnet-5-5"}, {"kind": "noise"}, {"feedback_arms": None},
                   {"grader_versions": {"x": "sqlite_etl_hard-4"}}, {"tasks_dir": "x"}, {"effort": "high"}):
        assert len(da.off_design(c | change)) == 1, change


def test_other_folders_are_refused(tmp_path, capsys):
    assert da.main([str(tmp_path)]) == 2
    old = config(1) | {"tasks": [f"sqlite_etl_hard@{a}" for a in ("verdict", "neutral", "forms")]}
    assert da.main([write(tmp_path, old, [])]) == 2 and "three arms" in capsys.readouterr().err
    assert da.fa.main([write(tmp_path, config(1), [])]) == 2  # and the old script refuses this experiment's
    assert da.main([]) == 2
