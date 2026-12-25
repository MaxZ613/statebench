"""tools/recheck_analysis.py on made-up episodes whose answers are known."""

from __future__ import annotations

import importlib.util
import json
import random
import re
import time
from fractions import Fraction
from pathlib import Path

import pytest

from statebench.eval import feedback

TOOL = Path(__file__).resolve().parents[2] / "tools" / "recheck_analysis.py"
_spec = importlib.util.spec_from_file_location("recheck_analysis", TOOL)
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)

S, W = ra.ARMS
FIRST = 1140  # only a number here: nothing is generated
GOOD, FIXED, SAME, MESSED, IDLE = "right", "fixed", "same", "messed", "idle"  # what an episode did
SAME_FILES = {"events.db": "a", "answer.tsv": "b"}


def line(arm, seed, attempt, what, **extra):
    """One scored episode; keywords go into its message record."""
    right = what == GOOD
    ran = 0 if what == IDLE else 2
    changed = what in (FIXED, MESSED)
    rec = {"message_sent": not right, "commands_after": None if right else ran, "first_cost_usd": 0.01,
           "first_archive_sha256": "x", "final_archive_sha256": "y",
           "state": "right_at_first" if right else "message_sent", "first_files_sha256": SAME_FILES,
           "final_files_sha256": SAME_FILES | ({"events.db": "z"} if changed else {})}
    final = float(right or what == FIXED)
    return {"task": f"sqlite_etl_hard@{arm}", "arm": arm, "seed": seed, "attempt": attempt, "scored": True,
            "reward": final, "end": "submit", "category": "pass" if final else "check:x", "cost_usd": 0.03,
            "first": {"reward": float(right), "how": "submit", "step": 1}, "double_check": rec | extra}


def no_message(ln, first=None):
    """The episode ended at a limit before the message (``first``: its wrong first submit, if it had one)."""
    ln["double_check"] |= {"state": "no_message", "message_sent": False, "commands_after": None}
    return ln | {"end": "max_steps", "reward": 0.0, "first": first}


def config(seeds, attempts=4, arms=(S, W), **kw):
    names = [f"sqlite_etl_hard@{a}" for a in arms]
    return {"run_id": "t", "agent": "claude:claude-haiku-5-5:medium", "effort": "medium", "max_tokens": 16000,
            "split": "dev", "kind": "run", "tasks_dir": None, "first": FIRST, "seeds": seeds, "attempts": attempts,
            "tasks": names, "feedback_arms": feedback.config_block(names),
            "grader_versions": {n: "sqlite_etl_hard-3" for n in names}} | kw


def episodes(seeds, scratch, wrong_only):
    """Each arm: what every attempt did, the same on every seed."""
    return [line(arm, s, i, what) for s in range(FIRST, FIRST + seeds)
            for arm, eps in ((S, scratch), (W, wrong_only)) for i, what in enumerate(eps)]


def report(lines, seeds, attempts=4, **kw):
    c = config(seeds, attempts, **kw)
    r = ra.analyse(c, lines)
    return r, ra.render(c, r)


def rows(r):
    return [k for k, _v in ra.decide(r)]


def write(folder, cfg, lines):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (folder / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8",
                                           newline="\n")
    return str(folder)


# -- which episodes count ---------------------------------------------------------------------------------------------
def test_the_three_states_and_what_each_counts_in():
    lines = episodes(2, [GOOD, FIXED, SAME, SAME], [GOOD, FIXED, FIXED, FIXED])
    lines[2] = no_message(lines[2])  # scratch, first seed: a limit before any submit
    lines[3] = no_message(lines[3], {"reward": 0.0, "how": "submit", "step": 60})  # a wrong first submit at the limit
    r, text = report(lines, 2)
    t = r["totals"]
    assert r["seeds"] == [FIRST, FIRST + 1] and not r["left_out"]
    assert (t[f"right {S}"], t[f"sent {S}"], t[f"repaired {S}"]) == (2, 4, 2)
    assert t[f"reached {S}"] == 7  # the first-submit rate is over all that reached one, message or not
    assert f"| {S} | 2 | 4 | 2 |" in text and f"| {W} | 2 | 6 | 0 |" in text
    assert f"- {S}: 1 ended as max_steps at the first submit, no message" in text
    assert f"- {S}: 1 ended as max_steps before the first submit, no message" in text
    assert f"- {S}: 2 of 7, 28.6%" in text and f"- {W}: 2 of 8, 25.0%" in text


def test_a_limit_after_the_message_is_the_final_state():
    lines = episodes(1, [SAME], [FIXED])
    lines[0]["end"] = lines[1]["end"] = "wall_clock"
    r, _t = report(lines, 1, 1)
    assert r["totals"][f"repaired {W}"] == 1 and r["limits_after"] == {S: 1, W: 1}


def test_incomplete_seeds_are_listed_with_the_reason():
    lines = [ln for ln in episodes(3, [SAME] * 4, [FIXED] * 4) if (ln["seed"], ln["arm"], ln["attempt"]) != (FIRST, S, 2)]
    for ln in lines:
        if (ln["seed"], ln["arm"], ln["attempt"]) == (FIRST + 1, W, 0):
            ln |= {"scored": False, "reward": None, "category": "harness_error", "double_check": None}
    r, text = report(lines, 3)
    assert r["seeds"] == [FIRST + 2] and r["episodes_left_out"] == 7 + 8
    assert f"- seed {FIRST}: {S} 2 not run" in text and f"- seed {FIRST + 1}: {W} 0 unscored (harness_error)" in text
    r, text = report([], 3)
    assert "nothing to analyse" in text


def test_the_test_permutes_within_a_seed_among_wrong_first_submits():
    r, _t = report(episodes(1, [GOOD, SAME, SAME, SAME], [GOOD, FIXED, FIXED, FIXED]), 1)
    assert (r["test"].statistic, r["test"].p) == (Fraction(3, 2), Fraction(2, 20))
    r, text = report(episodes(2, [GOOD] * 4, [FIXED] * 4), 2)
    assert r["test"].p == 1 and "No seed can add anything to this test" in text


# -- described --------------------------------------------------------------------------------------------------------
def test_what_agents_did_after_the_message():
    lines = episodes(1, [IDLE, SAME, MESSED, FIXED], [IDLE, MESSED, MESSED, FIXED])
    lines[1]["double_check"]["final_files_sha256"] = None  # its files can't be compared
    lines[5]["cost_usd"] = None
    r, text = report(lines, 1)
    assert f"- {S}, 3: 1 ran nothing; 0 ran something, result files unchanged; 1 changed the result files, still wrong; " \
           "1 ran something, a result file's content not known" in text
    assert f"- {W}, 3: 1 ran nothing; 0 ran something, result files unchanged; 2 changed the result files, still wrong\n" \
        in text
    assert f"- {S}: 3 of 4, 75.0%" in text
    assert f"| {S} | 1.50 | $0.0200 |" in text and f"| {W} | 1.50 | $0.0200 (1 without a cost) |" in text


@pytest.mark.parametrize("first, final, want", [
    (SAME_FILES, SAME_FILES, False), (SAME_FILES, SAME_FILES | {"answer.tsv": "absent"}, True),
    (SAME_FILES, SAME_FILES | {"answer.tsv": None}, None), (None, SAME_FILES, None),
    (SAME_FILES | {"answer.tsv": None}, {"events.db": "z", "answer.tsv": None}, True)])
def test_whether_the_result_files_changed(first, final, want):
    assert ra.files_changed({"first_files_sha256": first, "final_files_sha256": final}) is want


def test_checks_that_must_be_none():
    lines = episodes(1, [GOOD, IDLE], [GOOD, FIXED])
    lines[0]["reward"] = 0.0
    lines[1]["double_check"]["final_files_sha256"] = {"events.db": "q", "answer.tsv": "b"}
    r, _t = report([*lines, lines[3]], 1, 2)
    assert r["disagreeing"] == [(FIRST, S, 0)] and r["unexplained"] == [(FIRST, S, 1)]
    assert r["scored_again"] == [(FIRST, W, 1)]


# -- the decision rows ------------------------------------------------------------------------------------------------
HIGHER, LOWER, SMALL = f"Clear, {W} higher", f"Clear, {S} higher", "Clear, but the interval is inside +/-15 points"
NEAR, OPEN = "Not clear, interval inside +/-15 points, both rates above 50%", "Not clear, anything else"
RULE80 = f"Under 80% of {S} ran a command"


@pytest.mark.parametrize("scratch, wrong_only, want, says, says_not", [
    ([MESSED] * 4, [FIXED] * 4, [HIGHER], "The instruction repaired few", "Most were"),
    ([FIXED] * 3 + [SAME], [FIXED] * 4, [HIGHER], "Most were repaired without being told", "repaired few"),
    ([FIXED] + [SAME] * 3, [FIXED] * 4, [HIGHER], "the instruction 60 of 240, 25.0%", "repaired few"),
    ([FIXED] * 4, [SAME] * 4, [LOWER], "no cause claimed", "Most were"),
    ([FIXED] * 4, [FIXED] * 4, [NEAR], "did about as well as being told", "unresolved"),
    ([SAME] * 4, [SAME] * 4, [OPEN], "unresolved", "about as well"),
    ([FIXED, FIXED, SAME, SAME], [FIXED, FIXED, SAME, SAME], [OPEN], "unresolved", "about as well"),  # 50%: not above
    ([GOOD] * 4, [FIXED] * 4, [OPEN], "undefined (nothing to count)", "about as well"),
    ([FIXED] * 4, [GOOD] * 4, [OPEN], "undefined (nothing to count)", "about as well"),
    ([IDLE] * 4, [FIXED] * 4, [RULE80], "about the message, not about checking", "Being told repaired"),
    ([FIXED] * 3 + [IDLE], [FIXED] * 4, [RULE80], "wasn't followed often enough", "Most were"),
])
def test_the_decision_rows(scratch, wrong_only, want, says, says_not):
    r, text = report(episodes(60, scratch, wrong_only), 60)
    assert rows(r) == want
    assert says in text and says_not not in text
    # both rates and their intervals come first, whatever the row
    head = text.index("## Repair rate among wrong first submits")
    assert head < text.index("## Decision rules") and text[head:].splitlines()[1].startswith(f"- {S}: ")


def few_misses(seeds, scratch_misses, told_misses):
    """All repaired but one episode on this many seeds in each arm (on different seeds)."""
    lines = episodes(seeds, [FIXED] * 4, [FIXED] * 4)
    for ln in lines:
        i = ln["seed"] - FIRST
        if ln["attempt"] == 0 and (i < scratch_misses if ln["arm"] == S else seeds - told_misses <= i):
            ln["reward"] = 0.0
    return lines


def test_a_small_but_clear_difference_gets_both_rows():
    r, text = report(few_misses(60, 14, 0), 60)
    assert rows(r) == [HIGHER, SMALL] and "the difference is small: +5.8 points" in text
    r, _t = report(few_misses(60, 0, 14), 60)
    assert rows(r) == [LOWER, SMALL]


def test_a_wide_interval_is_unresolved_however_high_the_rates():
    r, _t = report(few_misses(4, 3, 0), 4)
    assert r["test"].p > 0.05 and r["estimates"][ra.GAP]["ci"][1] >= 0.15 and rows(r) == [OPEN]


def test_exactly_80_percent_counts_as_followed():
    lines = episodes(5, [SAME] * 4, [FIXED] * 4)
    for ln, _ in zip([x for x in lines if x["arm"] == S], range(4)):
        ln["double_check"]["commands_after"] = 0
    r, _t = report(lines, 5)
    assert r["totals"][f"ran {S}"] == 16 and rows(r) == [HIGHER]
    next(x for x in lines if x["arm"] == S and x["double_check"]["commands_after"])["double_check"]["commands_after"] = 0
    assert rows(report(lines, 5)[0]) == [RULE80]


def test_signs_that_disagree_have_no_rule():
    """Told repairs more within every seed that has both arms, yet less when pooled."""
    lines = episodes(40, [SAME] * 4, [FIXED, SAME, SAME, SAME])
    for i, ln in enumerate(lines):
        if ln["seed"] >= FIRST + 15:
            lines[i] = line(ln["arm"], ln["seed"], ln["attempt"], GOOD if ln["arm"] == W else FIXED)
    r, text = report(lines, 40)
    assert r["test"].p <= 0.05 and r["test"].statistic > 0 > r["estimates"][ra.GAP]["value"]
    assert rows(r) == ["Clear, but the test and the plain difference disagree in sign"] and "no rule covers this" in text


def test_rates_of_0_and_100_percent_get_the_one_sided_bound():
    r, text = report(episodes(15, [SAME] * 4, [FIXED] * 4), 15)
    assert f"- {S}: 0 of 60, 0.0% [one-sided 95% bound: at most 4.9%]" in text
    assert f"- {W}: 60 of 60, 100.0% [one-sided 95% bound: at least 95.1%]" in text
    assert ra.interval(r, f"repair {S}") == (0.0, pytest.approx(0.0487, abs=1e-3))
    # one wrong first submit, not repaired: a bound of 95%, so not "few"
    r, text = report(episodes(1, [GOOD, GOOD, GOOD, SAME], [FIXED] * 4), 1)
    assert ra.interval(r, f"repair {S}")[1] == pytest.approx(0.95) and "repaired few" not in text


# -- the model's own errors -------------------------------------------------------------------------------------------
def test_model_errors_after_the_message_count_as_wrong_beside_the_test():
    lines = episodes(3, [FIXED] * 4, [FIXED] * 4)
    refusal = lines[0] | {"scored": False, "reward": None, "category": "agent_error:refusal"}
    r, text = report([refusal, *lines], 3)  # its retry was scored: the main analysis uses that
    assert r["totals"][f"repaired {S}"] == 12 and r["sensitivity"]["totals"][f"repaired {S}"] == 11
    assert f"also those a retry replaced: {S} 1, {W} 0." in text and "3 seeds. Described, not used" in text
    lost = {"scored": False, "reward": None, "category": "agent_error:bad_response"}
    r, _t = report([lines[0] | lost, *lines[1:]], 3)  # never scored: the seed is back in this version only
    assert r["seeds"] == [FIRST + 1, FIRST + 2] and r["sensitivity_seeds"] == 3
    r, text = report(lines, 3)
    assert r["sensitivity"] is None and "The results are the same as above." in text


# -- the pilot --------------------------------------------------------------------------------------------------------
def pilot_config(**kw):
    return config(8, 3, arms=(S,), first=1027, seed_numbers=ra.PILOT_SEEDS) | kw


def pilot(sent, ran, final=0.0):
    out = []
    for i in range(24):
        what = GOOD if i >= sent else FIXED if i < ran else IDLE
        out.append(line(S, ra.PILOT_SEEDS[i // 3], i % 3, what))
        if i < sent:
            out[-1]["reward"] = final
    return out


@pytest.mark.parametrize("sent, ran, rule", [
    (7, 7, "fewer than 8 messages sent: 24 more"), (7, 0, "fewer than 8 messages sent: 24 more"),
    (0, 0, "fewer than 8 messages sent: 24 more"), (8, 7, "go on"), (8, 6, "below 80%: one rewording"),
    (10, 8, "go on"), (10, 7, "below 80%"), (24, 19, "below 80%"), (24, 20, "go on")])
def test_the_pilot_rules_at_their_edges(sent, ran, rule):
    text = ra.render_pilot([(pilot_config(), pilot(sent, ran))])
    assert rule in text.splitlines()[-1] and "Not the designed pilot" not in text
    assert f"- First submits: {24 - sent} right, {sent} wrong" in text and f"- Messages sent: {sent}\n" in text
    assert f"message: {ran} of {sent}" in text and "24 scored of 24 planned" in text


def test_the_pilot_says_nothing_about_repairs(tmp_path, capsys):
    """The same text whether every one or none was repaired, and no word for it."""
    texts = []
    for final in (0.0, 1.0):
        assert ra.main(["--pilot", write(tmp_path / str(final), pilot_config(), pilot(12, 11, final))]) == 0
        texts.append(capsys.readouterr().out)
    assert texts[0] == texts[1] and not re.search("repair|final|reward|pass|fixed|still", texts[0], re.IGNORECASE)
    assert not {"final", "reward", "repaired"} & set(ra.Pilot._fields)


def test_24_more_are_read_together(tmp_path, capsys):
    a, b = (write(tmp_path / n, pilot_config(run_id=n), pilot(5, 4)) for n in "ab")
    assert ra.main(["--pilot", a, b]) == 0
    out = capsys.readouterr().out
    assert "48 scored of 48 planned" in out and "8 of 10 (80.0%)" in out and "go on" in out
    assert ra.main(["--pilot", a, a]) == 2 and "named twice" in capsys.readouterr().err
    other = pilot_config(feedback_arms={"version": "recheck-0"})
    assert ra.main(["--pilot", a, write(tmp_path / "c", other, [])]) == 2 and "same message" in capsys.readouterr().err


def test_still_too_few_messages_after_24_more_stops():
    text = ra.render_pilot([(pilot_config(run_id=n), pilot(3, 3)) for n in "ab"])
    assert "still fewer than 8 messages sent: stop and look" in text and "24 more" not in text


def test_an_unfinished_pilot_is_resumed_first():
    lines = pilot(9, 9)
    for some in (lines[:9], [*lines[:23], lines[23] | {"scored": False}]):
        rule = ra.render_pilot([(pilot_config(), some)]).splitlines()[-1]
        assert rule.startswith("- Rule: the pilot is incomplete, so no rule applies yet: resume it first")


def test_a_pilot_off_its_design_says_so():
    c = pilot_config(seed_numbers=None)
    assert "**Not the designed pilot** (t: seed_numbers None, not [1027" in ra.render_pilot([(c, pilot(8, 8))])


# -- the folder -------------------------------------------------------------------------------------------------------
def test_the_designed_run_end_to_end(tmp_path, capsys):
    rng = random.Random(9)
    chance = {S: [FIXED, SAME, MESSED, MESSED, GOOD, GOOD], W: [FIXED, FIXED, FIXED, MESSED, GOOD, GOOD]}
    lines = [line(arm, s, a, rng.choice(chance[arm])) for s in range(FIRST, FIRST + 60) for arm in (S, W)
             for a in range(4)]
    folder = write(tmp_path, config(60), lines)
    t = time.monotonic()
    assert ra.main([folder]) == 0 and time.monotonic() - t < 60
    text = capsys.readouterr().out
    assert "60 of 60 seeds analysed" in text and "Not the designed run" not in text and "Left out: nothing" in text
    assert ra.main([folder]) == 0 and capsys.readouterr().out == text


def test_only_the_designed_run_is_called_a_result():
    assert ra.da.off_design(config(60), ra.DESIGN) == []
    for change in ({"agent": "claude:claude-sonnet-5-5"}, {"kind": "noise"}, {"feedback_arms": None},
                   {"grader_versions": {"x": "sqlite_etl_hard-4"}}, {"tasks_dir": "x"}, {"effort": "high"},
                   {"first": 1050}, {"seeds": 59}, {"attempts": 3}, {"max_tokens": 8000}, {"seed_numbers": [1140]}):
        assert len(ra.da.off_design(config(60) | change, ra.DESIGN)) == 1, change
    _r, text = report(episodes(1, [SAME] * 4, [FIXED] * 4), 1)
    assert "**Not the designed run** (seeds 1, not 60)" in text


def test_other_folders_are_refused(tmp_path, capsys):
    assert ra.main([str(tmp_path)]) == 2 and ra.main([]) == 2 and ra.main(["--pilot"]) == 2
    assert ra.main(["x", "y"]) == 2 and ra.main(["--other", "x"]) == 2
    capsys.readouterr()
    both, alone = write(tmp_path / "both", config(1), []), write(tmp_path / "alone", pilot_config(), [])
    old = write(tmp_path / "old", config(1, arms=("received", "check", "wrong")), [])
    for args in ([alone], [old], ["--pilot", both], ["--pilot", old]):
        assert ra.main(args) == 2 and "does not hold exactly the" in capsys.readouterr().err, args
    listed = write(tmp_path / "listed", config(1, seed_numbers=[FIRST]), [])
    assert ra.main([listed]) == 2 and "a list of seeds" in capsys.readouterr().err
    import visible_analysis  # the script put tools/ on the path

    for tool in (ra.da, ra.fa, visible_analysis):  # and the old scripts refuse this experiment's
        assert tool.main([both]) == 2 and "does not hold exactly the" in capsys.readouterr().err


def test_a_scored_line_without_the_record_is_refused(tmp_path, capsys):
    lines = episodes(1, [SAME] * 4, [FIXED] * 4)
    lines[0]["double_check"] = None
    assert ra.main([write(tmp_path, config(1), lines)]) == 2 and "no record of the message" in capsys.readouterr().err
