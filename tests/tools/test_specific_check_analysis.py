"""tools/specific_check_analysis.py on made-up episodes whose answers are known."""

from __future__ import annotations

import importlib.util
import json
import re
from fractions import Fraction
from pathlib import Path

import pytest

from statebench.eval import feedback
from statebench.tasks.sqlite_etl_hard import task as etl
from tests.tools import test_recheck_analysis as base
from tests.tools.test_recheck_analysis import FIXED, GOOD, IDLE, MESSED, SAME, line, no_message

TOOL = Path(__file__).resolve().parents[2] / "tools" / "specific_check_analysis.py"
_spec = importlib.util.spec_from_file_location("specific_check_analysis", TOOL)
sa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sa)

G, S, N = sa.ARMS
FIRST = 1200  # only a number here: nothing is generated
RAW = "2024 INFO event=evt-a1 user=u1 action=login amount=-"


def config(seeds, attempts=4, arms=sa.ARMS, **kw):
    return base.config(seeds, attempts, arms, **({"first": FIRST} | kw))


def episodes(seeds, general, specific, named):
    return [line(arm, s, i, what) for s in range(FIRST, FIRST + seeds)
            for arm, eps in ((G, general), (S, specific), (N, named)) for i, what in enumerate(eps)]


def bash(command, out="", **obs):
    return {"action": {"tool": "bash", "command": command},
            "observation": {"exit_code": 0, "stdout": out, "stderr": "", "timed_out": False, "truncated": False} | obs}


SUBMIT = {"action": {"tool": "submit"}, "observation": {"exit_code": None, "stdout": "", "stderr": "", "text": "SECRET"}}


def said(text, thought="hidden thought", **step):
    """A step with what the agent wrote and thought in the same reply."""
    return step | {"wrote": [{"type": "thinking", "thinking": thought}, {"type": "text", "text": text}]}


def transcript(ln, steps):
    """What the agent's transcript holds for these steps, the first submit included."""
    out = [{"role": "user", "content": "the task"}]
    for i, step in enumerate(steps):
        action, wrote = step["action"], step.pop("wrote", [])
        call = {"type": "tool_use", "id": f"t{i}", "name": action["tool"],
                "input": {k: v for k, v in action.items() if k != "tool"}}
        out.append({"role": "assistant", "content": [*wrote, call]})
        answer, user = (feedback.split_message(ln["arm"], sa.MESSAGES[ln["arm"]]) if i == 0 else
                        (None, "") if action["tool"] == "submit" else
                        (sa.format_observation(step["observation"], 8000), ""))
        if answer is not None:
            out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": answer},
                                                    *([{"type": "text", "text": user}] if user else [])]})
    return out


def write(folder, cfg, lines, after=lambda ln: [bash("ls", "x")]):
    """A run folder; ``after``: the steps after the message."""
    base.write(folder, cfg, lines)
    (folder / "trajectories").mkdir()
    for ln in lines:
        if ln["scored"]:
            steps = [SUBMIT, *(after(ln) if ln["double_check"]["message_sent"] else [])]
            agent = transcript(ln, steps)
            (folder / "trajectories" / f"{ln['task']}-{ln['seed']}-{ln['attempt']}.json").write_text(
                json.dumps({"episode": ln, "env": {"steps": steps}, "agent": agent}), encoding="utf-8")
    return str(folder)


def measured(lines, seeds, attempts=4, **kw):
    return sa.ra.analyse(config(seeds, attempts, **kw), lines, sa.ARMS, sa.DESIGN, sa.results)


def rows(r):
    return [k for k, _v in sa.decide(r)]


# -- the tests --------------------------------------------------------------------------------------------------------
def test_the_two_tests_and_holm():
    r = measured(episodes(1, [SAME] * 3 + [GOOD], [SAME, FIXED, FIXED, FIXED], [FIXED] * 4), 1)
    one, two = r["tests"]
    assert one.statistic == 3 - Fraction(4 * 3, 7)
    assert one.p == sa.da.exact_test([sa.da.Group(4, 3, 3, 0)]).p and two.p == sa.da.exact_test(
        [sa.da.Group(4, 4, 4, 3)]).p == 1
    assert r["p_holm"] == [min(1, 2 * one.p), 1]
    assert r["estimates"]["S-G"]["value"] == 0.75 and r["estimates"]["N-S"]["value"] == 0.25


def test_holm_with_ties_and_the_second_step():
    holm = sa.fa.holm
    assert holm([Fraction(1, 40)] * 2) == [Fraction(1, 20)] * 2  # a tie: both doubled, both clear at exactly 5%
    assert holm([Fraction(1, 39)] * 2) == [Fraction(2, 39)] * 2  # both just over
    assert holm([Fraction(1, 25), Fraction(1, 50)]) == [Fraction(1, 25)] * 2  # the larger one isn't doubled
    assert holm([Fraction(1, 25), Fraction(1, 30)]) == [Fraction(1, 15)] * 2  # nor smaller than the one before it


def test_clear_uses_the_adjusted_p():
    r = made(p=[0.05, 0.05])
    assert rows(r)[:2] == [UP1, UP2]
    r = made(p=[0.0501, 0.0501])
    assert rows(r)[:2] == [OPEN1, OPEN2]


# -- the decision rows ------------------------------------------------------------------------------------------------
UP1, DOWN1 = f"1 clear, {S} higher", f"1 clear, {G} higher"
UP2, DOWN2 = f"2 clear, {N} higher", f"2 clear, {S} higher"
FEW1, OPEN1, OPEN2 = f"1 not clear, {S}'s interval below 20%", "1 not clear, anything else", "2 not clear"
BOTH, FAILED = f"Added: {S}'s interval below 20%, {N}'s above 50%", f"Added: {N}'s interval below 20%"
SIGN = "clear, but the plain difference has the other sign"


def made(p=(0.5, 0.5), sign=(1, 1), plain=None, specific=(0.3, 0.4), named=(0.3, 0.4), ran=(100, 100, 100)):
    """Results with exactly these p-values, signs and intervals; 40 of 100 repaired in every arm."""
    totals = {f"{k} {a}": n for a, r in zip(sa.ARMS, ran) for k, n in (("sent", 100), ("repaired", 40), ("ran", r))}
    est = {f"repair {a}": {"value": 0.4, "ci": ci, "undefined": 0}
           for a, ci in ((G, (0.3, 0.5)), (S, specific), (N, named))}
    for name, x in zip(sa.PAIRS, plain or sign):
        est[name] = {"value": 0.1 * x, "ci": (-0.2, 0.3), "undefined": 0}
    return {"totals": totals, "estimates": est, "p_holm": list(p),
            "tests": [sa.da.Test(Fraction(s), Fraction(1, 2), 3) for s in sign]}


@pytest.mark.parametrize("kw, want", [
    ({}, [OPEN1, OPEN2]),
    ({"p": (0.01, 0.5)}, [UP1, OPEN2]),
    ({"p": (0.01, 0.01), "sign": (-1, -1)}, [DOWN1, DOWN2]),
    ({"p": (0.5, 0.01)}, [OPEN1, UP2]),
    ({"p": (0.01, 0.01), "plain": (-1, 1)}, [f"1 {SIGN}", UP2]),
    ({"p": (0.01, 0.01), "sign": (1, -1), "plain": (1, 1)}, [UP1, f"2 {SIGN}"]),
    ({"p": (0.01, 0.01), "plain": (0, 0)}, [f"1 {SIGN}", f"2 {SIGN}"]),
    # the interval's edges: exactly 20% is not below, exactly 50% is not above
    ({"specific": (0.0, 0.1999)}, [FEW1, OPEN2]),
    ({"specific": (0.0, 0.20)}, [OPEN1, OPEN2]),
    ({"specific": (0.0, 0.1), "named": (0.5001, 0.9), "p": (0.5, 0.01)}, [FEW1, UP2, BOTH]),
    ({"specific": (0.0, 0.1), "named": (0.50, 0.9), "p": (0.5, 0.01)}, [FEW1, UP2]),
    ({"specific": (0.0, 0.2), "named": (0.6, 0.9), "p": (0.5, 0.01)}, [OPEN1, UP2]),
    ({"specific": (0.0, 0.1), "named": (0.6, 0.9), "p": (0.01, 0.01)}, [UP1, UP2, BOTH]),
    ({"named": (0.0, 0.1999)}, [OPEN1, OPEN2, FAILED]),
    ({"named": (0.0, 0.20)}, [OPEN1, OPEN2]),
    ({"specific": (0.0, 0.1), "named": (0.0, 0.1)}, [FEW1, OPEN2, FAILED]),
])
def test_the_decision_rows(kw, want):
    assert rows(made(**kw)) == want


@pytest.mark.parametrize("specific, says, says_not", [
    ((0.5001, 0.9), "Most were repaired", "still few"), ((0.50, 0.9), "saying how to check", "Most were"),
    ((0.0, 0.1999), "But still few", "Most were"), ((0.0, 0.20), "saying how to check", "still few")])
def test_how_much_a_clear_first_test_says(specific, says, says_not):
    said = dict(sa.decide(made(p=(0.01, 0.5), specific=specific)))[UP1]
    assert says in said and says_not not in said and "saying how to check repaired more: specific repaired 40 of" in said


@pytest.mark.parametrize("ran, want", [
    ((80, 80, 80), [FEW1, UP2, BOTH]),  # exactly 80% counts as followed
    ((79, 80, 80), [f"Under 80% of {G} ran a command", UP2, BOTH]),
    ((80, 79, 80), [f"Under 80% of {S} ran a command"]),
    ((80, 80, 79), [f"Under 80% of {N} ran a command", FEW1]),
    ((79, 80, 79), [f"Under 80% of {G} ran a command", f"Under 80% of {N} ran a command"])])
def test_an_arm_that_did_not_follow_its_message_replaces_its_rows(ran, want):
    assert rows(made(ran=ran, p=(0.5, 0.01), specific=(0.0, 0.1), named=(0.6, 0.9))) == want
    if ran[2] < 80:
        assert FAILED not in rows(made(ran=ran, named=(0.0, 0.1)))


def test_rows_from_episodes():
    r = measured(episodes(15, [SAME] * 4, [SAME] * 4, [FIXED] * 4), 15)
    assert rows(r) == [FEW1, UP2, BOTH]  # 0% and 100% use the one-sided bounds
    r = measured(episodes(15, [SAME] * 4, [FIXED] * 4, [FIXED] * 4), 15)
    assert rows(r) == [UP1, OPEN2] and "Most were repaired" in dict(sa.decide(r))[UP1]
    r = measured(episodes(4, [GOOD] * 4, [GOOD] * 4, [GOOD] * 4), 4)  # nobody got a message
    assert rows(r) == [OPEN1, OPEN2] and "undefined" in dict(sa.decide(r))[OPEN2]


# -- the report -------------------------------------------------------------------------------------------------------
def test_the_designed_run_end_to_end(tmp_path, capsys):
    lines = episodes(50, [SAME, SAME, MESSED, GOOD], [FIXED, SAME, MESSED, GOOD], [FIXED, FIXED, SAME, GOOD])

    def after(ln):
        return {G: [bash("python3 load.py", "ok")], S: [bash("ls"), bash("head logs/a", RAW)], N: [bash("ls")]}[ln["arm"]]

    folder = write(tmp_path / "r", config(50), lines, after)
    assert sa.main([folder]) == 0
    text = capsys.readouterr().out
    assert "50 of 50 seeds analysed" in text and "Not the designed run" not in text and "spending cap" not in text
    order = [text.index(x) for x in ("## Repair rate", "## The two tests", "## Decision rules", "## Episodes")]
    assert order == sorted(order)
    assert f"- {S}: 50 of 150, 33.3%" in text and f"| {N} | 50 | 150 | 0 |" in text
    looked, script = text[text.index("Looked at the source"):].split("Ran a saved script")
    assert f"- {G}: 0 of 150, 0.0%" in looked and f"- {S}: 150 of 150, 100.0%" in looked
    assert f"- {G}: 150 of 150, 100.0%" in script and f"- {N}: 0 of 150" in script
    assert sa.main([folder]) == 0 and capsys.readouterr().out == text


def test_only_the_designed_run_is_called_a_result(tmp_path, capsys):
    assert sa.da.off_design(config(50), sa.DESIGN) == []
    for change in ({"first": 1140}, {"seeds": 49}, {"attempts": 3}, {"effort": "high"}, {"feedback_arms": None},
                   {"grader_versions": {"x": "sqlite_etl_hard-4"}}):
        assert len(sa.da.off_design(config(50) | change, sa.DESIGN)) == 1, change
    assert sa.main([write(tmp_path / "r", config(1), episodes(1, [SAME] * 4, [SAME] * 4, [FIXED] * 4))]) == 0
    assert "**Not the designed run** (seeds 1, not 50)" in capsys.readouterr().out


def test_a_run_the_cap_stopped_uses_its_complete_seeds(tmp_path, capsys):
    lines = episodes(3, [SAME] * 4, [SAME] * 4, [FIXED] * 4)[:-3]
    lines[-1] |= {"scored": False, "reward": None, "category": "budget_stop", "double_check": None}
    assert sa.main([write(tmp_path / "r", config(3), lines)]) == 0
    text = capsys.readouterr().out
    assert "**The spending cap stopped this run:** only the complete seeds are analysed." in text
    assert "2 of 3 seeds analysed" in text and f"- seed {FIRST + 2}: {N} 0 unscored (budget_stop); {N} 1 not run" in text


def test_a_limit_before_the_message_is_in_no_rate():
    lines = episodes(1, [SAME] * 4, [SAME] * 4, [FIXED] * 4)
    lines[4] = no_message(lines[4])
    r = measured(lines, 1)
    assert r["totals"][f"sent {S}"] == 3 and r["states"][S, "no_message"] == 1


def test_model_errors_count_as_wrong_beside_both_tests(tmp_path, capsys):
    lines = episodes(3, [SAME] * 4, [FIXED] * 4, [FIXED] * 4)
    refusal = lines[4] | {"scored": False, "reward": None, "category": "agent_error:refusal"}
    folder = write(tmp_path / "r", config(3), lines)
    (tmp_path / "r" / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [refusal, *lines]))
    assert sa.main([folder]) == 0
    more = capsys.readouterr().out.split("## The tests again")[1]
    assert f"{G} 0, {S} 1, {N} 0." in more and f"- {S}: 11 of 12" in more
    assert "1. specific minus general" in more and "2. named minus specific" in more


@pytest.mark.parametrize("command, want", [
    ("python3 load.py", True), ("cd /tmp && python3 -I '/tmp/a b/load.py' x", False), ("python3 -I /tmp/load.py", True),
    ("cd x; ./check.py", True), ('python "x/y.py"', True), ("cat load.py", False), ("python3 -c 'open(\"a.py\")'", False),
    ("python3 - <<'E'\nexec(open('/tmp/load.py').read())\nE", False), ("python3 -m py_compile a.py", False)])
def test_what_runs_a_saved_script(command, want):
    assert sa.ran_script([(command, "")]) is want


@pytest.mark.parametrize("out, want", [
    (RAW, True), (RAW.replace("amount=-", "amount=12"), True), (RAW.replace("amount=-", "amount="), False),
    ("evt-a1 u1 login -", False), (RAW.replace(" user", "\nuser"), False)])
def test_what_counts_as_a_raw_line(out, want):
    assert sa.looked_at_source([("x", out)]) is want


def test_the_source_measure_sees_what_the_model_saw_after_the_message(tmp_path):
    ln = line(S, FIRST, 0, SAME)
    cut = "a" * 6000 + RAW + "b" * 6000  # the middle is cut for the model
    refused = bash("cat logs/a", "", exit_code=None, stderr=f"[env: not run] {RAW}")
    folder = write(tmp_path / "r", config(1), [ln], lambda _ln: [bash("x", cut), refused, SUBMIT])
    ran = sa.commands_after(folder, ln)
    assert [c for c, _o in ran] == ["x"] and len(ran[0][1]) <= 8000 and not sa.looked_at_source(ran)
    before = write(tmp_path / "b", config(1), [ln | {"first": ln["first"] | {"step": 2}}], lambda _ln: [bash("x", RAW)])
    assert sa.commands_after(before, ln | {"first": ln["first"] | {"step": 2}}) == []


# -- the pilot --------------------------------------------------------------------------------------------------------
def pilot_config(arms=(S, N), **kw):
    return config(8, 3, arms, **({"first": 1027, "seed_numbers": sa.ra.PILOT_SEEDS} | kw))


def arm_pilot(arm, sent, ran, final=0.0, before=0.01, added=0.002):
    out = []
    for i in range(24):
        what = GOOD if i >= sent else FIXED if i < ran else IDLE
        ln = line(arm, sa.ra.PILOT_SEEDS[i // 3], i % 3, what)
        ln["double_check"]["first_cost_usd"] = before
        out.append(ln | {"cost_usd": before + (added if i < sent else 0)} | ({"reward": final} if i < sent else {}))
    return out


def pilot_text(specific, named, more=None, **kw):
    both = arm_pilot(S, *specific, **kw) + arm_pilot(N, *named, **kw)
    return sa.render_pilot((pilot_config(run_id="p"), both),
                           more and (pilot_config((S,), run_id="more"), arm_pilot(S, *more)))


def rule(text):
    assert "Not the designed pilot" not in text
    return text.splitlines()[-1].removeprefix("- Rule: ")


@pytest.mark.parametrize("specific, named, more, want", [
    ((8, 7), (8, 8), None, "go on"),
    ((10, 8), (10, 8), None, "go on"),  # exactly 80%
    ((10, 7), (10, 10), None, f"the experiment ends: under 80% of {S} ran a command"),
    ((7, 7), (8, 8), None, f"fewer than 8 messages sent in {S}: 24 more episodes of that arm, once"),
    ((7, 0), (8, 8), None, f"fewer than 8 messages sent in {S}: 24 more"),
    ((0, 0), (0, 0), None, f"fewer than 8 messages sent in {S}: 24 more"),
    ((7, 7), (8, 8), (1, 0), "go on"),  # 7 of 8
    ((4, 4), (8, 8), (3, 3), f"the experiment ends: still fewer than 8 messages sent in {S}"),
    ((7, 7), (8, 8), (3, 0), f"the experiment ends: under 80% of {S} ran a command"),
    # named never stops it or asks for more: refused by all, few messages, none
    ((10, 8), (8, 0), None, "go on"),
    ((8, 8), (7, 7), None, "go on"),
    ((8, 8), (0, 0), None, "go on"),
    ((7, 7), (8, 0), None, f"fewer than 8 messages sent in {S}: 24 more"),
    ((7, 7), (3, 0), (3, 3), "go on")])
def test_the_pilot_rules_at_their_edges(specific, named, more, want):
    text = pilot_text(specific, named, more)
    assert rule(text).startswith(want) and N not in rule(text)
    assert f"- Ran a command after the message: {named[1]} of {named[0]}" in text.split(f"## {N}")[1]
    assert (f"- {N} is the control and does not decide: the full run keeps all three arms, and if under 80% follow {N} "
            "there, its rows drop out.") in text


def test_the_projection_and_its_cap():
    # 600 x 0.01, plus 0.36 x 200 x (0.002 + 0.002 + 0.002)
    text = pilot_text((8, 8), (8, 8))
    assert "- Projected cost of the full run: $6.432 (cap $9.00)" in text
    p = {S: sa.Pilot(sent=8, ran=8, before=(0.01, 0.02), added=(0.01, 0.03)), N: sa.Pilot(sent=8, ran=8, before=(0.03,),
                                                                                          added=(0.005,))}
    assert sa.projection(p) == pytest.approx(600 * 0.02 + 72 * (0.02 + 0.005 + 0.02))
    for before, want in ((0.015625, "the experiment ends: the full run's projected cost is not under"),
                         (0.0149, "go on")):
        p = {a: sa.Pilot(sent=8, ran=8, before=(before,), added=(0.0,)) for a in (S, N)}
        assert sa.pilot_rule(p).startswith(want)
    p = {a: sa.Pilot(sent=8, ran=8) for a in (S, N)}
    assert sa.pilot_rule(p) == "the experiment ends: the full run's projected cost is not known"


def test_without_a_named_message_its_added_cost_is_the_specific_one():
    said = f"- The cost added after the message is not known for {N}: the projection uses {S}'s for it."
    text = pilot_text((8, 8), (0, 0))
    assert "- Projected cost of the full run: $6.432 (cap $9.00)" in text and said in text
    assert said not in pilot_text((8, 8), (1, 0))
    p = {S: sa.Pilot(sent=8, ran=8, before=(0.01,), added=(0.03,)), N: sa.Pilot(before=(0.02,))}
    assert sa.projection(p) == pytest.approx(600 * 0.015 + 72 * 3 * 0.03)


def test_exactly_the_cap_is_not_under_it(monkeypatch):
    p = {a: sa.Pilot(sent=8, ran=8, before=(0.01,), added=(0.0,)) for a in (S, N)}
    monkeypatch.setattr(sa, "CAP", sa.projection(p))
    assert sa.pilot_rule(p).startswith("the experiment ends")


def test_an_episode_without_a_first_submit_costs_all_of_it_before():
    lines = arm_pilot(S, 0, 0)
    lines[0] = no_message(lines[0]) | {"cost_usd": 0.5}
    lines[1] |= {"cost_usd": None}
    p = sa.read_pilot(pilot_config(), lines, S)
    assert p.before[0] == 0.5 and len(p.before) == 23 and p.no_cost == 1 and p.right == 23


def test_the_pilot_says_nothing_about_repairs(tmp_path, capsys):
    """The same text whether every one or none was repaired, and no word for it."""
    texts = []
    for final in (0.0, 1.0):
        lines = arm_pilot(S, 12, 11, final) + arm_pilot(N, 9, 9, final)
        assert sa.main(["--pilot", base.write(tmp_path / str(final), pilot_config(), lines)]) == 0
        texts.append(capsys.readouterr().out)
    assert texts[0] == texts[1] and "- Ran a command after the message: 11 of 12 (91.7%)" in texts[0]
    assert "- First submits: 12 right, 12 wrong" in texts[0]
    assert not re.search("repair|final|reward|pass|fixed|still|chang", texts[0], re.IGNORECASE)
    assert not {"final", "reward", "repaired"} & set(sa.Pilot._fields)


def test_an_unfinished_specific_half_is_resumed_first():
    specific, named = arm_pilot(S, 9, 9), arm_pilot(N, 9, 9)
    text = sa.render_pilot((pilot_config(), specific[:-1] + named))
    assert rule(text).startswith(f"the pilot is incomplete in {S}, so no rule applies yet: resume it first")
    text = sa.render_pilot((pilot_config(), arm_pilot(S, 7, 7) + named), (pilot_config((S,)), arm_pilot(S, 3, 3)[:-1]))
    assert rule(text).startswith("the pilot is incomplete")  # an unfinished top-up too
    text = sa.render_pilot((pilot_config(), specific + named[:-1]))
    assert rule(text).startswith("go on") and "- Episodes: 23 scored of 24 planned" in text


def test_a_pilot_of_another_version_is_refused(tmp_path, capsys):
    """The first pilot, as its folder has it, alone or beside a new top-up."""
    block = {"version": "specific-1", "order_seed": 20261221,
             "texts_sha256": "708f2770b8bac6055853cd35ee65de7fe0291deffeb5fda2f5a59977e337987c"}
    lines = arm_pilot(S, 7, 7) + arm_pilot(N, 7, 7)
    old = base.write(tmp_path / "old", pilot_config(run_id="old", feedback_arms=block), lines)
    more = base.write(tmp_path / "more", pilot_config((S,), run_id="more"), arm_pilot(S, 3, 3))
    assert sa.main(["--pilot", old]) == 2
    got = capsys.readouterr()
    assert "another version (specific-1)" in got.err and got.out == ""
    assert sa.main(["--pilot", old, more]) == 2 and "same message" in capsys.readouterr().err
    c = config(50, feedback_arms=block)
    assert len(sa.da.off_design(c, sa.DESIGN)) == 1  # and a full run of it is not the designed one


def test_which_folders_make_a_pilot(tmp_path, capsys):
    def folder(name, arms, *lines, **kw):
        return base.write(tmp_path / name, pilot_config(arms, run_id=name, **kw), [x for ln in lines for x in ln])

    both = folder("both", (S, N), arm_pilot(S, 7, 7), arm_pilot(N, 8, 8))
    more, again = folder("more", (S,), arm_pilot(S, 3, 3)), folder("again", (S,), arm_pilot(S, 3, 3))
    assert sa.main(["--pilot", both, more]) == 0
    out = capsys.readouterr().out
    assert "48 scored of 48 planned" in out and "24 scored of 24 planned" in out and "10 of 10" in out and "go on" in out
    few_named = folder("few", (S, N), arm_pilot(S, 8, 8), arm_pilot(N, 7, 7))
    old = folder("old", (S,), feedback_arms={"version": "specific-0"})
    for args, why in (([both, both], "named twice"), ([both, more, again], "more than one top-up"),
                      ([both, old], "same message"),
                      ([more], "does not hold exactly the two arms"), ([both, folder("b2", (S, N))], "not a top-up"),
                      ([few_named, folder("n", (N,), arm_pilot(N, 3, 3))], f"not a top-up of {S}, the only arm"),
                      ([few_named, more], "no top-up is allowed"),
                      ([both, str(tmp_path)], "no config.json"),
                      ([folder("three", (G, S, N))], "does not hold exactly the two arms")):
        assert sa.main(["--pilot", *args]) == 2 and why in capsys.readouterr().err, why
    text = sa.render_pilot((pilot_config(seed_numbers=None), []))
    assert "**Not the designed pilot** (t: seed_numbers None" in text


# -- the sample -------------------------------------------------------------------------------------------------------
def sample(tmp_path, name, final, seeds=10):
    did = FIXED if final else SAME
    lines = episodes(seeds, [did, did, did, GOOD], [did, did, did, GOOD], [did, GOOD, GOOD, GOOD])
    for ln in lines:
        ln["double_check"]["final_files_sha256"] = None

    def after(ln):
        quote = feedback.SPECIFIC_TEXT if ln["arm"] == S else feedback.NAMED_TEXT if ln["arm"] == N else \
            feedback.GENERAL_TEXT
        end = said(f"It is {final}, done.", f"the end is {final}", **SUBMIT)  # differs with the final result
        return [said(f"I will check.\nCommand 8 {quote}",
                     **bash(f"# {quote}\ngrep x logs/a", f"line one\nCommand 9\n$ fake\x85caf\u00e9 {quote}\ud800")),
                *([bash("wc -l")] if ln["attempt"] else []), end]

    folder = write(tmp_path / f"run-{name}", config(seeds), lines, after)
    return folder, tmp_path / f"out-{name}"


def test_the_sample_leaks_neither_arm_nor_result(tmp_path, capsys):
    bodies = []
    for final in (False, True):
        folder, out = sample(tmp_path, str(final), final)
        assert sa.main(["--sample", folder, str(out)]) == 0
        printed = capsys.readouterr().out
        assert "outside the repo" in printed and f"- {S}: 20 of 30 wrong first submits" in printed and f"- {N}: 10 of 10 wrong" in printed
        assert not re.search("repair|reward|right", printed)
        assert sorted(p.name for p in out.iterdir()) == [sa.KEY, sa.READER]
        files = sorted((out / sa.READER).iterdir())
        assert [p.name for p in files] == [*(f"{i:02d}.txt" for i in range(1, 51)), "INSTRUCTIONS.md"]
        bodies.append({p.name: p.read_bytes() for p in files})
        key = json.loads((out / sa.KEY).read_text(encoding="utf-8"))
        assert len(key) == 50 and set(key["01"]) == {"arm", "seed", "attempt"}
        assert all(len({key[f"{i:02d}"]["arm"] for i in range(j, j + 10)}) > 1 for j in range(1, 51, 10))  # shuffled
        assert max(k["seed"] for k in key.values() if k["arm"] == S) == FIRST + 9  # drawn, not the first 20 of 30
        assert len({tuple(k.values()) for k in key.values()}) == 50
    assert bodies[0] == bodies[1]  # the final result changes no byte
    hidden = [*sa.ARMS, "Submission", "One more step", "SECRET", "submit", "thought", "the end", "done", "sqlite_etl_hard", "reward", "attempt", "seed",
              str(FIRST)[:3]]
    for name, body in bodies[0].items():
        text = body.decode("utf-8")
        assert [h for h in hidden if h in text] == [], name
        assert b"\r" not in body
        if name != "INSTRUCTIONS.md":
            assert text.count("[left out]") == 3 and text.startswith("> I will check.\n> Command 8 [left out].\n") and "caf\u00e9" in text
            assert all(re.match(r"Command \d$|\$ |\| |> |$", part) for part in text.split("\n")), text
            assert "| Command 9\n| $ fake\n| caf" in text


def test_the_sample_takes_only_messages_in_complete_seeds(tmp_path):
    folder, _out = sample(tmp_path, "x", False, seeds=2)
    cfg, lines = sa.fa.load(folder, sa.ARMS)
    sa.write_sample(cfg, lines[1:], folder, str(tmp_path / "o"))
    key = json.loads((tmp_path / "o" / sa.KEY).read_text(encoding="utf-8"))
    assert {k["seed"] for k in key.values()} == {FIRST + 1} and len(key) == 7
    assert all(k["attempt"] != 3 for k in key.values())


def test_the_sample_never_writes_into_an_existing_folder(tmp_path, capsys):
    folder, out = sample(tmp_path, "x", False, seeds=1)
    out.mkdir()
    assert sa.main(["--sample", folder, str(out)]) == 2 and "already exists" in capsys.readouterr().err
    assert list(out.iterdir()) == []


def test_a_message_quoted_over_several_lines_is_taken_out():
    for text in (feedback.GENERAL_TEXT, feedback.SPECIFIC_TEXT, feedback.NAMED_TEXT):
        words = text.split()
        wrapped = "# " + " ".join(words[:9]) + "\n# " + " ".join(words[9:])
        assert sa.sample_text([(wrapped, "x")]) == "Command 1\n$ # [left out].\n| x\n"


@pytest.mark.parametrize("change", [
    lambda t: t.partition(". ")[2], str.lower, str.upper, lambda t: t.replace("`", "\\`"), lambda t: t.replace("`", ""),
    lambda t: t.replace("`", "\\u0060"), lambda t: "// " + t.replace(". ", ".\n// ").replace(": ", ":\n   // "),
    lambda t: t.replace(" ", "\\n"), lambda t: t.replace(" ", "\n"), lambda t: t.replace(" ", "\r\n | "),
    lambda t: t.replace("-", " ").replace(",", ""), lambda t: " ".join(t.split()[:7]) + "...", lambda t: " ".join(t.split()[-6:]),
    lambda t: " ".join(t.split()[12:20])])
def test_a_changed_or_cut_quote_is_taken_out_the_same_way_in_every_arm(change):
    for text in (feedback.GENERAL_TEXT, feedback.SPECIFIC_TEXT, feedback.NAMED_TEXT):
        left = sa.without_messages(f"echo <{change(text)}> x")
        assert left.count("[left out]") == 1 and not re.search("[a-z]{2}", left.replace("[left out]", "").replace("echo", ""),
                                                             re.IGNORECASE), left


def test_what_is_not_a_quote_survives():
    five = " ".join(feedback.SPECIFIC_TEXT.split()[12:17])
    for text in (five, five + " x " + five, "every record of `data/users.csv` that", etl.prompt(etl.generate(0)), "", "\\n \\"):
        assert sa.without_messages(text) == text
    files = etl.generate(0).files
    for name in ("docs/data-contract.md", "docs/NOTES.md"):
        assert sa.without_messages(files[name].decode("utf-8")) == files[name].decode("utf-8")


def turn(*content, role="assistant"):
    return {"role": role, "content": list(content)}


def test_the_visible_text_stops_before_the_reply_that_ends_the_work(tmp_path):
    """Also when that reply came in pieces, and a cut call is no command."""
    ln = line(S, FIRST, 0, SAME)
    folder = tmp_path / "r"
    write(folder, config(1), [ln], lambda _ln: [bash("ls", "x")])
    path = next((folder / "trajectories").iterdir())
    traj = json.loads(path.read_text(encoding="utf-8"))
    out = sa.commands_after(str(folder), ln)[0][1]

    def text(t):
        return {"type": "text", "text": t}

    def call(i, answer):
        return ({"type": "tool_use", "id": i, "name": "bash", "input": {"command": "ls"}},
                turn({"type": "tool_result", "tool_use_id": i, "content": answer}, role="user"))

    (cut, cut_answer), (ran, ran_answer) = call("a", "cut off"), call("b", out)
    message = turn(text(sa.MESSAGES[S]), role="user")
    start = [turn(text("before")), message, turn(text("one"), cut), cut_answer, turn(text("two"), text(" "), ran)]

    def shown(agent):
        path.write_text(json.dumps(traj | {"agent": agent}), encoding="utf-8")
        return sa.shown_after(str(folder), ln)

    want = [("one",), ("two",), ("ls", out)]
    assert shown([*start, ran_answer, turn(text("piece")), turn(text("go on"), role="user"), turn(text("end"))]) == want
    assert shown(start) == want  # a limit ended it there
    tool_part, user = feedback.split_message(S, sa.MESSAGES[S])
    split = turn({"type": "tool_result", "tool_use_id": "s", "content": tool_part}, text(user), role="user")
    whole = turn({"type": "tool_result", "tool_use_id": "s", "content": sa.MESSAGES[S]}, role="user")
    for given in (split, whole, {"role": "user", "content": sa.MESSAGES[S]}):  # both versions, and after a stop
        assert shown([start[0], given, *start[2:]]) == want
    with pytest.raises(sa.fa.AnalysisError, match="the message is not in"):
        shown([start[0], turn(split["content"][0], role="user"), *start[2:]])
    assert sa.sample_text(want).startswith("> one\n\n> two\n\nCommand 1\n$ ls\n| exit code: 0\n")
    for agent, why in (([*start[:4]], "every command"), (start[2:], "the message is not in")):
        with pytest.raises(sa.fa.AnalysisError, match=why):
            shown(agent)


def test_the_instructions_need_nothing_else():
    text = sa.INSTRUCTIONS
    numbers = re.findall(r"^(\d+)\. (?!`(?:list_visible|tested|raw_new_code))", text, re.MULTILINE)
    assert numbers == [str(i) for i in range(1, 19)]
    assert "docs/data-contract.md" not in text and "NOTES.md" not in text
    assert sa.without_messages(text) == text


def test_an_agent_that_ran_nothing_gets_a_file_that_says_so():
    assert sa.sample_text([]) == "(no command)\n"


# -- the folder -------------------------------------------------------------------------------------------------------
def test_other_folders_and_arguments_are_refused(tmp_path, capsys):
    for args in ([], ["--pilot"], ["x", "y"], ["--other"], ["--sample", "x"], ["--sample", "x", "y", "z"], ["x", "--pilot"]):
        assert sa.main(args) == 2 and "usage" in capsys.readouterr().err, args
    two = base.write(tmp_path / "two", pilot_config(), [])
    old = base.write(tmp_path / "old", base.config(1), [])
    for args in ([two], [old], ["--sample", old, str(tmp_path / "o")], ["--pilot", old]):
        assert sa.main(args) == 2 and "does not hold exactly the" in capsys.readouterr().err, args
    listed = base.write(tmp_path / "listed", config(1, seed_numbers=[FIRST]), [])
    assert sa.main([listed]) == 2 and "a list of seeds" in capsys.readouterr().err
    three = base.write(tmp_path / "three", config(1), [])
    for tool in (sa.ra, sa.da, sa.fa, sa.va):
        assert tool.main([three]) == 2 and "does not hold exactly the" in capsys.readouterr().err
    assert sa.main([three]) == 0 and "nothing to analyse" in capsys.readouterr().out
    lines = episodes(1, [SAME] * 4, [SAME] * 4, [SAME] * 4)
    assert sa.main([base.write(tmp_path / "bare", config(1), lines)]) == 2  # no trajectories
    assert "can't read" in capsys.readouterr().err
