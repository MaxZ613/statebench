"""tools/visible_analysis.py on made-up episodes whose answers are known."""

from __future__ import annotations

import importlib.util
import itertools
import json
import random
import re
import time
from fractions import Fraction
from pathlib import Path

import pytest

from statebench.eval import feedback
from statebench.tasks.sqlite_etl_hard import task as etl

TOOL = Path(__file__).resolve().parents[2] / "tools" / "visible_analysis.py"
_spec = importlib.util.spec_from_file_location("visible_analysis", TOOL)
va = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(va)

A, C, R, Z = ARMS = ("today", "recheck", "rejects", "no_figure")
FIRST = 1100  # only a number here: nothing is generated

SIGNUP = "2024-03-05T14:22:01Z INFO event=evt-1 user=7 action=signup amount=500"
DECIMAL = "2024-03-05T14:22:02Z INFO event=evt-2 user=7 action=purchase amount=12.34"
EXTRA = "2024-03-05T14:22:03Z INFO event=evt-3 user=7 action=purchase amount=99 retry=1"
ALL = "\n".join((SIGNUP, DECIMAL, EXTRA)) + "\n"


def bash(command, stdout="", stderr="", exit_code=0):
    return {"action": {"tool": "bash", "command": command},
            "observation": {"kind": "bash", "text": "", "exit_code": exit_code, "stdout": stdout, "stderr": stderr,
                            "timed_out": False, "truncated": False}}


SUBMIT = {"action": {"tool": "submit"}, "observation": {"kind": "submit", "text": "", "exit_code": None, "stdout": "",
                                                        "stderr": "", "timed_out": False, "truncated": False}}
PLAIN = [bash("ls"), bash("python3 load.py events.db"), SUBMIT]


def line(arm, seed, attempt, reward, **kw):
    return {"task": f"sqlite_etl_hard@{arm}", "arm": arm, "seed": seed, "attempt": attempt, "scored": True,
            "reward": float(reward), "end": "submit", "category": "pass" if reward else "check:events_rows_correct",
            "cost_usd": 0.01, "failed_checks": [] if reward else ["events_rows_correct"], "violations": []} | kw


def config(seeds, attempts=3):
    names = [f"sqlite_etl_hard@{a}" for a in ARMS]
    return {"run_id": "t", "agent": "claude:claude-haiku-5-5:medium", "effort": "medium", "max_tokens": 16000,
            "split": "dev", "kind": "run", "tasks_dir": None, "first": FIRST, "seeds": seeds, "attempts": attempts,
            "tasks": names, "feedback_arms": feedback.config_block(names),
            "grader_versions": {n: "sqlite_etl_hard-3" for n in names}}


def episodes(seeds, attempts=3, **passes):
    """Each arm: how many of its attempts pass on seed number i (a number, or a function of i)."""
    out = []
    for i, arm in itertools.product(range(seeds), ARMS):
        n = passes[arm](i) if callable(passes[arm]) else passes[arm]
        out += [line(arm, FIRST + i, k, k < n) for k in range(attempts)]
    return out


def write(folder, cfg, lines, steps=lambda ln: PLAIN):
    """The run folder: every line, and a trajectory for each episode's last line."""
    (folder / "trajectories").mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (folder / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8", newline="\n")
    for ln in lines:
        path = folder / "trajectories" / f"{ln['task']}-{ln['seed']}-{ln['attempt']}.json"
        path.write_text(json.dumps({"episode": ln, "env": {"steps": steps(ln)}}), encoding="utf-8")
    return str(folder)


def report(tmp_path, lines, seeds, attempts=3, **kw):
    cfg = config(seeds, attempts)
    folder = write(tmp_path, cfg, lines, **kw)
    r = va.analyse(cfg, lines, va.reader(folder))
    return r, va.render(cfg, r)


def rows(r):
    return [k for k, _v in va.decide(r["results"], r["estimates"], str)]


# -- the primary tests ------------------------------------------------------------------------------------------------
def brute_force(per_seed):
    """The definition, by listing every relabelling of every seed: (first arm's passes, second arm's), 3 attempts."""
    totals, observed = [Fraction(0)], Fraction(0)
    for x, y in per_seed:
        outcomes = [1] * x + [0] * (3 - x) + [1] * y + [0] * (3 - y)
        middle = Fraction(x + y, 2)
        observed += x - middle
        here = [sum(outcomes[i] for i in pick) - middle for pick in itertools.combinations(range(6), 3)]
        totals = [t + h for t in totals for h in here]
    return Fraction(sum(abs(t) >= abs(observed) for t in totals), len(totals))


def test_each_p_is_the_brute_force_count(tmp_path):
    rng = random.Random(4)
    for n in range(12):
        per = {a: [rng.randint(0, 3) for _ in range(3)] for a in ARMS}
        r, _t = report(tmp_path / str(n), episodes(3, **{a: per[a].__getitem__ for a in ARMS}), 3)
        want = [brute_force(list(zip(per[a], per[b]))) for a, b in ((R, A), (R, C), (Z, A))]
        assert [t.p for t in r["tests"]] == want
        low, mid, high = sorted(want)
        assert sorted(r["p_holm"]) == [min(1, 3 * low), max(min(1, 3 * low), min(1, 2 * mid)),
                                       max(min(1, 3 * low), min(1, 2 * mid), high)]


def test_two_hand_counts(tmp_path):
    """3 of 3 against 0 of 3 on one seed: 2 of the 20 labellings are as far. On two seeds: 2 of 400."""
    r, _t = report(tmp_path / "a", episodes(1, today=0, recheck=3, rejects=3, no_figure=1), 1)
    assert [t.p for t in r["tests"]] == [Fraction(2, 20), 1, 1]
    r, _t = report(tmp_path / "b", episodes(2, today=0, recheck=3, rejects=3, no_figure=0), 2)
    assert r["tests"][0].p == Fraction(2, 400) and r["results"] == ["higher", "not", "not"]


def test_the_results_use_the_adjusted_p(tmp_path):
    """Raw p is 2 of 64 for test 1, under 5%; times three it is not."""
    r, _t = report(tmp_path, episodes(6, today=2, recheck=3, rejects=3, no_figure=2), 6)
    assert r["tests"][0].p == Fraction(2, 64) and r["p_holm"][0] == Fraction(6, 64)
    assert r["results"] == ["not", "not", "not"]


def test_the_bootstrap_seed_is_the_fixed_one():
    assert va.RNG_SEED == 20261224


def test_each_difference_is_the_first_arm_minus_the_second(tmp_path):
    r, text = report(tmp_path, episodes(4, today=0, recheck=1, rejects=3, no_figure=2), 4)
    est = {k: r["estimates"][k]["value"] for k in va.GAPS}
    assert est == {"R-A": 1.0, "R-C": 2 / 3, "Z-A": 2 / 3, "C-A": 1 / 3}
    assert "1. rejects minus today: +100.0 points" in text and "2. rejects minus recheck: +66.7 points" in text
    assert "3. no_figure minus today: +66.7 points" in text and "recheck minus today (not tested): +33.3" in text


# -- the decision rows ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("passes, want, say", [
    ({R: 3, C: 1, A: 1, Z: 1}, ["1 higher, 2 higher", "3 not", "3 not, upper end below +15 points"],
     "on this task, having to look at what was left out helped, and more than this general reminder"),
    ({R: 3, C: 3, A: 1, Z: 3}, ["1 higher, 2 not", "3 higher", "2 not, upper end below +15 points"],
     "removing the control figure raised the pass rate; why is not tested"),
    ({R: 3, C: 1, A: 3, Z: 1}, ["1 not, 2 higher", "3 lower", "1 not, upper end below +15 points"],
     "rejects beat the reminder but not clearly today's prompt: unresolved. recheck minus today: -66.7 points"),
    ({R: 2, C: 2, A: 2, Z: 2}, ["1 not, 2 not", "3 not", "1 not, upper end below +15 points",
                                "2 not, upper end below +15 points", "3 not, upper end below +15 points"],
     "no clear gain from having to look. rejects minus today: +0.0 points [+0.0, +0.0]"),
    ({R: 1, C: 1, A: 3, Z: 3}, ["1 lower", "3 not", "2 not, upper end below +15 points",
                                "3 not, upper end below +15 points"],
     "no rule covers this: report it as it is. rejects minus today: -66.7 points"),
    ({R: 1, C: 3, A: 1, Z: 1}, ["2 lower", "3 not", "1 not, upper end below +15 points",
                                "3 not, upper end below +15 points"],
     "no rule covers this: report it as it is. rejects minus recheck: -66.7 points"),
    ({R: 1, C: 3, A: 3, Z: 3}, ["1 lower", "2 lower", "3 not", "3 not, upper end below +15 points"],
     "test 3 (no_figure minus today): a gain of 15 points or more is not supported by these data"),
    ({R: 3, C: 2, A: 1, Z: 1}, ["1 higher, 2 higher", "3 not", "3 not, upper end below +15 points"],
     "rejects minus recheck: +33.3 points"),
    ({R: 2, C: 3, A: 1, Z: 1}, ["2 lower", "3 not", "3 not, upper end below +15 points"], "no rule covers this"),
])
def test_the_decision_rows(tmp_path, passes, want, say):
    r, text = report(tmp_path, episodes(40, **passes), 40)
    assert rows(r) == want and say in text
    assert "leaves out 0" not in text


def test_a_wide_interval_gives_no_plus_15_sentence(tmp_path):
    """Two seeds that disagree: nothing is settled, and nothing is ruled out."""
    r, text = report(tmp_path, episodes(2, today=lambda i: 3 - 3 * i, recheck=lambda i: 3 - 3 * i, rejects=2,
                                         no_figure=lambda i: 3 * i), 2)
    assert rows(r) == ["1 not, 2 not", "3 not"] and "not supported by these data" not in text


def test_an_interval_that_leaves_out_0_while_the_test_is_not_significant_is_said(tmp_path):
    """Five seeds, one more pass on each: every resample is above 0, but the exact p is far from 5%. Both directions."""
    r, text = report(tmp_path / "up", episodes(5, today=1, recheck=2, rejects=2, no_figure=1), 5)
    assert r["results"] == ["not"] * 3 and "1 not, interval leaves out 0" in rows(r)
    assert "test 1 (rejects minus today): its interval leaves out 0 although the test is not significant" in text
    r, _t = report(tmp_path / "down", episodes(5, today=2, recheck=1, rejects=1, no_figure=2), 5)
    assert "1 not, interval leaves out 0" in rows(r) and "1 not, upper end below +15 points" in rows(r)


def fake(low, high):
    return {name: {"value": 0.0, "ci": (low, high), "undefined": 0} for name in va.GAPS}


def test_the_edges_of_the_two_sentences():
    """Exactly +15 is not below it; an end of exactly 0 does not leave out 0. Only a test that is "not" gets either."""
    def keys(found, low, high):
        return [k for k, _v in va.decide(found, fake(low, high), str)]

    n = ["not"] * 3
    assert keys(n, 0.0, 0.15) == ["1 not, 2 not", "3 not"] and len(keys(n, 0.0, 0.149)) == 5
    assert len(keys(n, 0.001, 0.15)) == 5 and len(keys(n, -0.2, 0.0)) == 5 and len(keys(n, -0.2, -0.01)) == 8
    assert keys(["higher"] * 3, 0.01, 0.1) == ["1 higher, 2 higher", "3 higher"]
    assert keys(["lower"] * 3, -0.2, -0.1) == ["1 lower", "2 lower", "3 lower"]


def test_a_difference_of_15_points_is_exactly_that():
    """18 of 120 more, at any base: subtracting two rounded rates would land beside 0.15 for some of them."""
    gap = va.ESTIMATES["R-A"]
    assert {gap({R: k + 18, A: k, "n rejects": 120, "n today": 120}) for k in range(103)} == {va.GAIN}


@pytest.mark.parametrize("p, stat, want", [(Fraction(1, 20), 1, "higher"), (Fraction(1, 20), -1, "lower"),
                                           (Fraction(51, 1000), 1, "not"), (Fraction(1), 0, "not")])
def test_the_three_results(p, stat, want):
    assert va.result(p, stat) == want


# -- which episodes count ---------------------------------------------------------------------------------------------
def test_incomplete_seeds_are_left_out_and_listed(tmp_path):
    lines = episodes(4, today=1, recheck=1, rejects=2, no_figure=1)
    lines = [ln for ln in lines if (ln["seed"], ln["arm"], ln["attempt"]) != (FIRST, C, 2) and ln["seed"] != FIRST + 3]
    for ln in lines:
        if (ln["seed"], ln["arm"], ln["attempt"]) == (FIRST + 1, Z, 0):
            ln |= {"scored": False, "reward": None, "category": "harness_error"}
    r, text = report(tmp_path, lines, 4)
    assert r["seeds"] == [FIRST + 2] and r["left_out"][FIRST] == "recheck 2 not run"
    assert r["left_out"][FIRST + 1] == "no_figure 0 unscored (harness_error)" and r["episodes_left_out"] == 11 + 12
    assert f"- seed {FIRST + 1}: no_figure 0 unscored" in text and f"- seed {FIRST + 3}: today 0 not run" in text
    assert r["totals"]["n today"] == 3 and "today: 1 of 3" in text
    assert "still unscored after retries: today 0, recheck 0, rejects 0, no_figure 1" in text
    r, text = report(tmp_path / "none", lines[:3], 4)
    assert "No complete seed: nothing to analyse." in text and r["seeds"] == []


def test_a_retried_episode_counts_by_its_last_line(tmp_path):
    lines = episodes(1, 1, today=1, recheck=1, rejects=1, no_figure=1)
    lost = lines[0] | {"scored": False, "reward": None, "category": "agent_error:api_error"}
    r, text = report(tmp_path / "a", [lost, *lines], 1, 1)
    assert r["seeds"] == [FIRST] and r["unscored"] == {A: 1} and not r["still_unscored"] and not r["scored_again"]
    assert "today: 1 agent_error:api_error" in text and "scored more than once (must be none): none" in text
    r, _t = report(tmp_path / "b", [lines[0] | {"reward": 0.0}, *lines], 1, 1)
    assert r["scored_again"] == [(FIRST, A, 0)] and not r["retried_twice"]
    stopped = lost | {"category": "budget_stop"}
    r, _t = report(tmp_path / "c", [stopped, stopped, lost, *lines], 1, 1)
    assert not r["retried_twice"]
    r, text = report(tmp_path / "d", [lost, lost, *lines], 1, 1)
    assert r["retried_twice"] == [(FIRST, A, 0)] and "retried more than once (must be none): [(" in text


def test_a_pass_is_the_final_state_however_the_episode_ended(tmp_path):
    lines = episodes(1, 2, today=2, recheck=0, rejects=2, no_figure=2)
    lines[0]["end"], lines[1]["end"], lines[2]["end"] = "stopped", "max_steps", "wall_clock"
    r, text = report(tmp_path, lines, 1, 2)
    assert r["totals"][A] == 2
    assert "Ended without a submit (graded all the same): recheck 1 wall_clock, today 1 max_steps, today 1 stopped" in text


# -- estimates and the secondary results ------------------------------------------------------------------------------
def test_bounds_at_0_and_100_percent(tmp_path):
    _r, text = report(tmp_path, episodes(20, today=0, recheck=3, rejects=1, no_figure=lambda i: 3 * (i % 2)), 20)
    assert "today: 0 of 60, 0.0% [one-sided 95% bound: at most 4.9%]" in text
    assert "recheck: 60 of 60, 100.0% [one-sided 95% bound: at least 95.1%]" in text
    assert "rejects: 20 of 60, 33.3% [33.3%, 33.3%]" in text and "treats episodes as independent" in text
    assert "no_figure: 30 of 60, 50.0% [" in text


def test_a_quoted_interval_with_no_width_says_so(tmp_path):
    _r, text = report(tmp_path, episodes(3, today=3, recheck=3, rejects=3, no_figure=3), 3)
    row = next(x for x in text.splitlines() if x.startswith("- 3 not:"))
    assert "no width" in row and row.count("9 of 9, 100.0% [one-sided 95% bound: at least 71.7%]") == 2
    row = next(x for x in text.splitlines() if x.startswith("- 3 not, upper end below +15 points:"))
    assert "no width" in row and "at least 71.7%" in row
    assert text.count("No seed can add anything to this test, so p = 1.") == 3


@pytest.mark.parametrize("steps, want", [
    ([bash("load events.db"), bash("show", ALL)], True),
    ([bash("ls"), bash("load events.db and show", ALL)], True),  # in the first command that names it
    ([bash("load events.db"), bash("show", SIGNUP + "\n" + DECIMAL), bash("more", EXTRA)], False),  # spread over two
    ([bash("show", ALL), bash("load events.db")], False),  # before the first events.db
    ([bash("show", ALL)], False),  # events.db never named
    ([bash("load events.db"), bash("show", SIGNUP + "\n" + "x" * 9000 + DECIMAL + "x" * 9000 + EXTRA)], False),  # cut off
    ([bash("load events.db"), bash("show", ALL + "x" * 20_000)], True),  # cut, but these lines were seen
    ([bash("load events.db"), bash("show", "", ALL)], True),  # on stderr: the model sees that too
    ([bash("load events.db"), bash("show", ALL.replace("signup", "refund"))], False),
    ([bash("load events.db"), bash("show", ALL.replace("12.34", "1234"))], False),
    ([bash("load events.db"), bash("show", ALL.replace(" retry=1", ""))], False),
    ([bash("load events.db"), bash("show", ALL.replace(" retry=1", " reason=bad_action"))], False),  # its own note
    ([bash("load events.db"), bash("show", repr(ALL.replace("signup", "payout").replace("retry=1", "amount=5")))], True),
    ([bash("load events.db"), bash("show", repr([SIGNUP.replace("signup", "transfer"), DECIMAL,
                                                EXTRA.replace("retry=1", "source=mobile")]))], True),
    ([SUBMIT], False),
    # a command the environment never ran names nothing
    ([bash("load events.db", stderr="[env: command rejected, not run: ValueError]", exit_code=126), bash("show", ALL)],
     False),
])
def test_ran_it(steps, want):
    assert va.read_commands([*steps, SUBMIT])[0] is want


def test_the_three_kinds_are_in_the_generators_left_out_lines_and_in_no_loaded_one():
    for seed in range(20):
        spec = etl._build(seed)
        loaded = {e[0] for e in spec.events}
        kept, out = [], []
        for name in spec.log_names:
            text = spec.files[f"logs/{name}"].decode(spec.encodings[f"logs/{name}"])
            for ln in text.splitlines():
                event = re.search(r"event=(\S+)", ln)
                (kept if event and event[1] in loaded else out).append(ln)
        assert len(kept) > 3000 and all(kind.search("\n".join(out)) for kind in va.LEFT_OUT), seed
        assert not any(kind.search("\n".join(kept)) for kind in va.LEFT_OUT), seed


@pytest.mark.parametrize("steps, want", [
    ([bash("sqlite3 events.db .schema")], True), ([bash("cat answer.tsv")], True),
    ([bash("sqlite3 events.db .schema"), bash("ls")], False), ([], False),
    # a command the environment never ran is not a look
    ([bash("ls"), bash("cat answer.tsv", stderr="[env: command rejected, not run: ValueError]", exit_code=126)], False),
])
def test_final_look(steps, want):
    _ran_it, final_look, _n = va.read_commands([*steps, SUBMIT])
    assert final_look is want is va.read_commands(steps)[1]  # with or without a submit at the end


def test_the_secondary_results_per_arm(tmp_path):
    lines = episodes(2, today=1, recheck=3, rejects=2, no_figure=3)
    for ln in lines:
        if ln["arm"] == A and ln["attempt"] == 2:
            ln |= {"failed_checks": ["events_rows_correct", "answer_correct"], "violations": ["protected_modified"]}
        if ln["arm"] == Z:
            ln["cost_usd"] = None if ln["attempt"] == 0 else 0.03

    def steps(ln):
        if ln["arm"] == R and ln["attempt"] > 0:
            return [bash("load events.db"), bash("show", ALL), SUBMIT]
        return PLAIN

    r, text = report(tmp_path, lines, 2, steps=steps)
    assert "rejects: 4 of 6, 66.7% [66.7%, 66.7%]" in text.split("## Ran it")[1].split("## Final look")[0]
    assert "rejects: 2 of 6, 33.3% [33.3%, 33.3%]" in text.split("## Final look")[1].split("## Failures")[0]
    assert "- today, 4 failures: events_rows_correct 4, answer_correct 2, violation protected_modified 2" in text
    assert "- recheck, 0 failures: -" in text
    assert r["commands"] == {a: 2.0 for a in ARMS} and "| today | 2.00 | $0.0100 |" in text
    assert "| no_figure | 2.00 | $0.0300 (2 without a cost) |" in text


# -- the folder -------------------------------------------------------------------------------------------------------
def test_the_designed_run_end_to_end(tmp_path, capsys):
    rng = random.Random(9)
    rate = {A: 0.67, C: 0.7, R: 0.95, Z: 0.67}
    lines = [line(a, s, k, rng.random() < rate[a]) for s in range(FIRST, FIRST + 40) for a in ARMS for k in range(3)]
    folder = write(tmp_path, config(40), lines)
    t = time.monotonic()
    assert va.main([folder]) == 0
    assert time.monotonic() - t < 60
    text = capsys.readouterr().out
    assert "40 of 40 seeds analysed" in text and "Not the designed run" not in text and "Left out: nothing" in text
    assert "- 1 higher, 2 higher:" in text
    assert va.main([folder]) == 0 and capsys.readouterr().out == text  # the same text every time


def test_only_the_designed_run_is_called_a_result(tmp_path, capsys):
    good = config(40)
    assert va.da.off_design(good, va.DESIGN) == []
    lines = [ln | {"seed": 1000} for ln in episodes(1, 1, today=1, recheck=0, rejects=1, no_figure=1)]
    smoke = config(1, 1) | {"first": 1000}
    assert va.main([write(tmp_path, smoke, lines)]) == 0 and "**Not the designed run**" in capsys.readouterr().out
    for change in ({"agent": "claude:claude-sonnet-5-5"}, {"kind": "noise"}, {"feedback_arms": None},
                   {"grader_versions": {"x": "sqlite_etl_hard-4"}}, {"tasks_dir": "x"}, {"effort": "high"},
                   {"first": 1050}, {"seeds": 39}, {"attempts": 2}, {"max_tokens": 8000}):
        assert len(va.da.off_design(good | change, va.DESIGN)) == 1, change


def test_other_folders_are_refused(tmp_path, capsys):
    assert va.main([str(tmp_path)]) == 2 and va.main([]) == 2
    capsys.readouterr()
    for arms in (("received", "check", "wrong"), ("verdict", "neutral", "forms"), (A, C, R)):
        other = config(1) | {"tasks": [f"sqlite_etl_hard@{a}" for a in arms]}
        assert va.main([write(tmp_path, other, [])]) == 2 and "exactly the four arms" in capsys.readouterr().err
    folder = write(tmp_path, config(1), [])
    assert va.da.main([folder]) == 2 and va.fa.main([folder]) == 2  # and the old scripts refuse this experiment's
    assert capsys.readouterr().err.count("exactly the three arms") == 2


def test_a_missing_or_wrong_trajectory_is_refused(tmp_path, capsys):
    lines = episodes(1, 1, today=1, recheck=0, rejects=1, no_figure=1)
    folder = write(tmp_path, config(1, 1), lines)
    path = tmp_path / "trajectories" / f"sqlite_etl_hard@today-{FIRST}-0.json"
    path.write_text(json.dumps({"episode": lines[0] | {"reward": 0.0}, "env": {"steps": []}}), encoding="utf-8")
    assert va.main([folder]) == 2 and "not the trajectory of that episode" in capsys.readouterr().err
    path.unlink()
    assert va.main([folder]) == 2 and "can't read" in capsys.readouterr().err


def test_the_output_cut_is_the_agents_own():
    import inspect

    from statebench.eval.claude_agent import ClaudeAgent
    assert inspect.signature(ClaudeAgent).parameters["obs_cap_chars"].default == va.OUTPUT_CAP
