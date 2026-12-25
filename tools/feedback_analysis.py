"""The fixed analysis of the feedback experiment (``docs/research/feedback-experiment-design.md``).

    .venv/Scripts/python.exe tools/feedback_analysis.py runs/<run id>

Reads one run folder that holds all three arms (``statebench.eval run`` with ``sqlite_etl_hard@verdict``, ``@neutral``
and ``@forms``) and prints the two primary tests, the secondary results and the design's decision rules. Standard
library, fixed random seed: the same folder always prints the same text. Nothing here may change once the paid run has
started.

- **Seeds:** only seeds with every attempt of every arm present and scored. The rest are listed with the reason.
- **First and final:** verdict and neutral episodes have a first submit and a final state. An episode that ended before
  its first submit has one state, used as both. Right means reward 1.0.
- **Primary tests:** two-sided, arm labels permuted among the episodes of each seed, 10,000 permutations,
  p = (1 + hits) / (1 + permutations); Holm over the two at 5%. Test 1: the change from first to final, verdict minus
  neutral. Test 2: the forms arm's pass rate minus the first submits of verdict and neutral, pooled.
- **Intervals:** 95% percentile bootstrap over seeds, 10,000 resamples. A rate whose denominator is 0 in a resample is
  left out of that interval, and the number is shown.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from collections import Counter
from collections.abc import Callable
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from statebench.eval.feedback import BASE_TASK, FORMS, NEUTRAL, SEP, VERDICT  # noqa: E402
from statebench.eval.run import ConfigError, latest_lines, read_episodes  # noqa: E402

ARMS = (VERDICT, NEUTRAL, FORMS)  # this experiment's, named here: other arms exist
PERMUTATIONS = 10_000
RESAMPLES = 10_000
RNG_SEED = 20261221
ALPHA = 0.05
LIMIT_ENDS = ("max_steps", "wall_clock", "cpu_budget", "container_dead")

# Agent errors that are the model's own doing; after a first submit the sensitivity line counts them as a wrong final.
MODEL_ERRORS = ("agent_error:bad_response", "agent_error:refusal")
DESIGN = {"agent": "claude:claude-haiku-5-5", "effort": "medium", "max_tokens": 16000, "split": "dev", "first": 1020,
          "seeds": 30, "attempts": 3}

Seed = dict[str, list[tuple[int, int]]]  # arm -> one (first right, final right) per attempt


class AnalysisError(ValueError):
    """A run folder this analysis can't read."""


def load(run_dir: str, arms: tuple[str, ...] = ARMS) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The config and every recorded line, also those a retry replaced."""
    path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(path):
        raise AnalysisError(f"no config.json in {run_dir}")
    with open(path, encoding="utf-8") as fh:
        config = json.load(fh)
    want = {f"{BASE_TASK}{SEP}{a}" for a in arms}
    if set(config.get("tasks", [])) != want:
        n = {1: "one arm", 2: "two arms", 3: "three arms", 4: "four arms"}[len(arms)]
        raise AnalysisError(f"this run does not hold exactly the {n} ({', '.join(sorted(want))})")
    try:
        return config, read_episodes(run_dir)
    except ConfigError as exc:
        raise AnalysisError(str(exc)) from None


def off_design(config: dict[str, Any], design: dict[str, Any] = DESIGN) -> list[str]:
    """How the run differs from the design (the agent may carry its effort: ``claude:<model>:medium``)."""
    got = dict(config)
    effort = f":{design['effort']}"
    got["agent"] = str(config.get("agent")).removesuffix(effort)
    return [f"{k} {got.get(k)!r}, not {v!r}" for k, v in design.items() if got.get(k) != v]


def model_errors_as_wrong(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**ln, "scored": True, "reward": 0.0}
            if not ln["scored"] and ln["category"] in MODEL_ERRORS and ln.get("first") else ln for ln in lines]


def outcome(line: dict[str, Any]) -> tuple[int, int]:
    """(first right, final right) of one scored episode."""
    final = int(line["reward"] == 1.0)
    first = line.get("first")
    return (int(first["reward"] == 1.0) if first else final), final


def complete_seeds(config: dict[str, Any], lines: list[dict[str, Any]], arms: tuple[str, ...] = ARMS,
                   read: Callable[[dict[str, Any]], Any] = outcome) -> tuple[dict[int, Seed], dict[int, str]]:
    """The seeds to analyse, and why each other planned seed is left out."""
    by = {(ln["arm"], ln["seed"], ln["attempt"]): ln for ln in lines}
    kept: dict[int, Seed] = {}
    left: dict[int, str] = {}
    for seed in range(config["first"], config["first"] + config["seeds"]):
        got: Seed = {}
        why = []
        for arm in arms:
            for attempt in range(config["attempts"]):
                ln = by.get((arm, seed, attempt))
                if ln is None:
                    why.append(f"{arm} {attempt} not run")
                elif not ln["scored"]:
                    why.append(f"{arm} {attempt} unscored ({ln['category']})")
                else:
                    got.setdefault(arm, []).append(read(ln))
        if why:
            left[seed] = "; ".join(why)
        else:
            kept[seed] = got
    return kept, left


# -- the primary tests ------------------------------------------------------------------------------------------------
def permutation_p(groups: list[tuple[list[int], list[int]]], rng: random.Random) -> float:
    """Two-sided p of ``mean(a) - mean(b)``, labels permuted within each group (one group per seed, all the same
    sizes). Whole numbers throughout, so ties count exactly."""
    na, nb = len(groups[0][0]), len(groups[0][1])
    if any((len(a), len(b)) != (na, nb) for a, b in groups):
        raise ValueError("every seed needs the same number of episodes per arm")
    pools = [a + b for a, b in groups]
    total = sum(map(sum, pools))

    def stat(sum_a: int) -> int:  # (mean a - mean b) x (na x nb), summed over seeds
        return abs(sum_a * nb - (total - sum_a) * na)

    observed = stat(sum(sum(a) for a, _b in groups))
    # a seed whose values are all equal adds the same sum under every labelling
    fixed = sum(p[0] * na for p in pools if min(p) == max(p))
    mixed = [p for p in pools if min(p) != max(p)]
    hits = sum(stat(fixed + sum(sum(rng.sample(p, na)) for p in mixed)) >= observed for _ in range(PERMUTATIONS))
    return (1 + hits) / (1 + PERMUTATIONS)


def holm(ps: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given."""
    out = [0.0] * len(ps)
    worst = 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        worst = max(worst, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = worst
    return out


# -- estimates --------------------------------------------------------------------------------------------------------
def counts(seed: Seed) -> dict[str, int]:
    """One seed's sums; every estimate is a ratio or difference of ratios of these, summed over seeds."""
    c: dict[str, int] = {}
    for arm in ARMS:
        eps = seed[arm]
        c[f"{arm} n"] = len(eps)
        c[f"{arm} first"] = sum(f for f, _ in eps)
        c[f"{arm} final"] = sum(z for _, z in eps)
        c[f"{arm} repaired"] = sum(z and not f for f, z in eps)
        c[f"{arm} broken"] = sum(f and not z for f, z in eps)
    return c


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def _gap(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _change(c: dict[str, int], arm: str) -> float:
    return (c[f"{arm} final"] - c[f"{arm} first"]) / c[f"{arm} n"]


def _baseline(c: dict[str, int]) -> float:
    return (c[f"{VERDICT} first"] + c[f"{NEUTRAL} first"]) / (c[f"{VERDICT} n"] + c[f"{NEUTRAL} n"])


ESTIMATES: dict[str, Callable[[dict[str, int]], float | None]] = {
    "test1": lambda c: _change(c, VERDICT) - _change(c, NEUTRAL),
    "test2": lambda c: c[f"{FORMS} final"] / c[f"{FORMS} n"] - _baseline(c),
    "verdict_change": lambda c: _change(c, VERDICT),
    "neutral_change": lambda c: _change(c, NEUTRAL),
    "verdict_repair": lambda c: _ratio(c[f"{VERDICT} repaired"], c[f"{VERDICT} n"] - c[f"{VERDICT} first"]),
    "neutral_repair": lambda c: _ratio(c[f"{NEUTRAL} repaired"], c[f"{NEUTRAL} n"] - c[f"{NEUTRAL} first"]),
    "repair_gap": lambda c: _gap(ESTIMATES["verdict_repair"](c), ESTIMATES["neutral_repair"](c)),
    "neutral_break": lambda c: _ratio(c[f"{NEUTRAL} broken"], c[f"{NEUTRAL} first"]),
    "first_gap": lambda c: (c[f"{VERDICT} first"] / c[f"{VERDICT} n"] - c[f"{NEUTRAL} first"] / c[f"{NEUTRAL} n"]),
    "verdict_first": lambda c: c[f"{VERDICT} first"] / c[f"{VERDICT} n"],
    "neutral_first": lambda c: c[f"{NEUTRAL} first"] / c[f"{NEUTRAL} n"],
    "baseline": _baseline,
    "verdict_final": lambda c: c[f"{VERDICT} final"] / c[f"{VERDICT} n"],
    "neutral_final": lambda c: c[f"{NEUTRAL} final"] / c[f"{NEUTRAL} n"],
    "forms_final": lambda c: c[f"{FORMS} final"] / c[f"{FORMS} n"],
}


def estimates(seeds: list[Seed], rng: random.Random, count: Callable[[Seed], dict[str, int]] = counts,
              wanted: dict[str, Callable[[dict[str, int]], float | None]] = ESTIMATES) -> dict[str, dict[str, Any]]:
    """Each estimate with its bootstrap interval (seeds resampled; all estimates share the resamples)."""
    per = [count(s) for s in seeds]
    keys = list(per[0])
    rows = [tuple(c[k] for k in keys) for c in per]
    draws: dict[str, list[float]] = {name: [] for name in wanted}
    for _ in range(RESAMPLES):
        c = dict(zip(keys, map(sum, zip(*rng.choices(rows, k=len(rows))))))
        for name, fn in wanted.items():
            v = fn(c)
            if v is not None:
                draws[name].append(v)
    whole = dict(zip(keys, map(sum, zip(*rows))))
    out = {}
    for name, fn in wanted.items():
        d = sorted(draws[name])
        ci = (d[math.floor(0.025 * len(d))], d[math.ceil(0.975 * len(d)) - 1]) if d else None
        out[name] = {"value": fn(whole), "ci": ci, "undefined": RESAMPLES - len(d)}
    return out


# -- the decision rules ------------------------------------------------------------------------------------------------
NO_RULE = "no rule covers this pattern: report it as it is"


def decide(p1: float, p2: float, est: dict[str, dict[str, Any]]) -> dict[str, str]:
    """The design's table; ``p1`` and ``p2`` are Holm-adjusted."""
    t1, t2 = est["test1"], est["test2"]
    repair, forms, gap = est["verdict_repair"]["value"], est["forms_final"]["value"], est["repair_gap"]
    if p1 <= ALPHA:
        if t1["value"] <= 0 or repair is None:
            one = NO_RULE
        elif gap["ci"] is None or gap["ci"][0] <= 0:
            # test 1 also counts what the neutral arm broke; a verdict episode right at its first submit can't break
            one = ("not shown: the repair rates of the two arms do not clearly differ, so the effect may come from "
                   "right work the neutral arm broke, not from the verdict")
        elif repair >= 0.5:
            one = "told it was wrong, it usually fixed it: the explanation is supported on this task"
        else:
            one = "feedback helps, but 'keeps going until it is right' is too strong: reword it"
    elif t1["ci"][0] <= 0.15 <= t1["ci"][1]:
        one = "inconclusive"
    elif t1["ci"][1] < 0.15:
        one = "the feedback explanation fails here: say so in the lead"
    else:
        one = NO_RULE
    if p2 > ALPHA:
        two = "the 'method isn't spelled out' explanation is unsupported"
    elif t2["value"] > 0 and forms >= 0.85:
        two = "listing the forms removes most failures too (not ranked against the verdict arm)"
    else:
        two = NO_RULE
    out = {"test 1": one, "test 2": two}
    if est["neutral_change"]["ci"][0] > 0:
        out["neutral arm"] = "a second look helps by itself: report it beside the verdict arm"
    return out


def _change_groups(seeds: list[Seed]) -> list[tuple[list[int], list[int]]]:
    return [([z - f for f, z in s[VERDICT]], [z - f for f, z in s[NEUTRAL]]) for s in seeds]


def analyse(config: dict[str, Any], recorded: list[dict[str, Any]]) -> dict[str, Any]:
    lines = latest_lines(recorded)
    kept, left = complete_seeds(config, lines)
    used = [ln for ln in lines if ln["seed"] in kept]
    out: dict[str, Any] = {
        "planned_seeds": config["seeds"], "attempts": config["attempts"], "seeds": sorted(kept), "left_out": left,
        "episodes_left_out": sum(ln["seed"] not in kept for ln in lines),
        "off_design": off_design(config),
        # every recorded unscored episode, also those a retry replaced; then those still unscored
        "unscored": dict(Counter(ln["arm"] for ln in recorded if not ln["scored"])),
        "still_unscored": dict(Counter(ln["arm"] for ln in lines if not ln["scored"])),
        "limits": dict(Counter(ln["arm"] for ln in used if ln["end"] in LIMIT_ENDS)),
        "one_state": dict(Counter(ln["arm"] for ln in used if ln["arm"] != FORMS and not ln.get("first"))),
        "first_by_stop": dict(Counter(ln["arm"] for ln in used if (ln.get("first") or {}).get("how") == "stop")),
        # a verdict episode ends at a right first submit, so its two independent grades must agree
        "disagreeing_grades": sorted((ln["seed"], ln["attempt"]) for ln in used
                                     if ln["arm"] == VERDICT and outcome(ln) == (1, 0)),
    }
    if not kept:
        return out
    seeds = [kept[s] for s in sorted(kept)]
    rng = random.Random(RNG_SEED)
    p1 = permutation_p(_change_groups(seeds), rng)
    p2 = permutation_p([([z for _f, z in s[FORMS]], [f for f, _z in s[VERDICT] + s[NEUTRAL]]) for s in seeds], rng)
    adj = holm([p1, p2])
    est = estimates(seeds, rng)
    out |= {"p": [p1, p2], "p_holm": adj, "estimates": est, "decisions": decide(*adj, est),
            "totals": {k: sum(counts(s)[k] for s in seeds) for k in counts(seeds[0])}}
    more = complete_seeds(config, model_errors_as_wrong(lines))[0]
    if more != kept:
        rng = random.Random(RNG_SEED)
        wide = [more[s] for s in sorted(more)]
        out["sensitivity"] = {"seeds": len(more), "p": permutation_p(_change_groups(wide), rng),
                              **estimates(wide, rng)["test1"]}
    return out


# -- the text ----------------------------------------------------------------------------------------------------------
def render(config: dict[str, Any], r: dict[str, Any]) -> str:
    arms = config.get("feedback_arms", {})
    out = [f"# Feedback experiment: {config.get('run_id')}", "",
           f"Agent {config['agent']}, effort {config.get('effort')}, arms {arms.get('version')}, "
           f"{len(r['seeds'])} of {r['planned_seeds']} seeds analysed x {r['attempts']} attempt(s) per arm."]
    if r["off_design"]:
        out += [f"**Not the designed run** ({'; '.join(r['off_design'])}): nothing below is a result of the "
                "experiment.", ""]
    if r["left_out"]:
        out.append(f"Left out ({r['episodes_left_out']} recorded episodes):")
        out += [f"- seed {s}: {why}" for s, why in r["left_out"].items()]
    else:
        out.append("Left out: nothing.")
    if not r["seeds"]:
        return "\n".join([*out, "", "No complete seed: nothing to analyse."]) + "\n"
    est, tot = r["estimates"], r["totals"]

    def show(name: str, points: bool = False) -> str:
        e = est[name]
        if e["value"] is None:
            return "undefined (nothing to count)"
        fmt = (lambda x: f"{100 * x:+.1f}") if points else (lambda x: f"{100 * x:.1f}%")
        note = f"; undefined in {e['undefined']} resamples" if e["undefined"] else ""
        return f"{fmt(e['value'])}{' points' if points else ''} [{fmt(e['ci'][0])}, {fmt(e['ci'][1])}{note}]"

    def test(i: int, name: str, title: str) -> str:
        return (f"{i + 1}. {title}: {show(name, True)}, p = {r['p'][i]:.4f}, Holm p = {r['p_holm'][i]:.4f} "
                f"({'significant' if r['p_holm'][i] <= ALPHA else 'not significant'} at 5%)")

    n = {a: tot[f"{a} n"] for a in ARMS}
    out += ["", "Brackets: 95% intervals, bootstrap over seeds.", "", "## Primary tests",
            test(0, "test1", "Verdict against neutral, change from first to final"),
            test(1, "test2", "Forms listed against baseline, pass rate"),
            "", "## Pass rates", "| arm | first submit | final |", "|---|---|---|"]
    for a in (VERDICT, NEUTRAL):
        out.append(f"| {a} | {tot[f'{a} first']}/{n[a]}, {show(f'{a}_first')} | "
                   f"{tot[f'{a} final']}/{n[a]}, {show(f'{a}_final')} |")
    out += [f"| forms | - | {tot[f'{FORMS} final']}/{n[FORMS]}, {show('forms_final')} |",
            f"| baseline (first submits of both) | {show('baseline')} | - |", "", "## Secondary",
            *(f"- Repair rate, {a}: {tot[f'{a} repaired']} of {n[a] - tot[f'{a} first']} wrong first submits, "
              f"{show(f'{a}_repair')}" for a in (VERDICT, NEUTRAL)),
            f"- Repair rate, verdict minus neutral: {show('repair_gap', True)}",
            f"- Right first submits that neutral then broke: {tot[f'{NEUTRAL} broken']} of {tot[f'{NEUTRAL} first']}, "
            f"{show('neutral_break')}",
            f"- First submits, verdict minus neutral (should be near 0): {show('first_gap', True)}",
            f"- Change from first to final: verdict {show('verdict_change', True)}; neutral "
            f"{show('neutral_change', True)}",
            *([] if "sensitivity" not in r else
              ["- Test 1 if the model's own errors after a first submit count as wrong "
               f"({r['sensitivity']['seeds']} seeds): {100 * r['sensitivity']['value']:+.1f} points "
               f"[{100 * r['sensitivity']['ci'][0]:+.1f}, {100 * r['sensitivity']['ci'][1]:+.1f}], unadjusted "
               f"p = {r['sensitivity']['p']:.4f}"]),
            "", "## Decision rules", *(f"- {k}: {v}" for k, v in r["decisions"].items()), "", "## Checks"]

    def per_arm(d: dict[str, int]) -> str:
        return ", ".join(f"{a} {d.get(a, 0)}" for a in ARMS)

    out += [f"- Unscored episodes: {per_arm(r['unscored'])}; still unscored after retries: "
            f"{per_arm(r['still_unscored'])}",
            f"- Episodes that ended at a limit (a first submit on the last step included): {per_arm(r['limits'])}",
            f"- Ended before a first submit (one state used as both): {per_arm(r['one_state'])}",
            f"- First submit was a stop without the tool: {per_arm(r['first_by_stop'])}",
            "- Verdict episodes right at the first submit but wrong at the final grade (must be none; the grader is "
            f"then not repeatable): {r['disagreeing_grades'] or 'none'}"]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0].startswith("-"):
        print("usage: feedback_analysis.py <run folder>", file=sys.stderr)
        return 2
    try:
        config, lines = load(args[0])
    except AnalysisError as exc:
        print(f"feedback_analysis: error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(render(config, analyse(config, lines)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
