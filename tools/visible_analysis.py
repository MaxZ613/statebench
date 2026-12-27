"""The fixed analysis of the visible-mistakes experiment (``docs/research/visible-experiment-design.md``).

    .venv/Scripts/python.exe tools/visible_analysis.py runs/<run id>

Reads one run folder that holds all four arms (``statebench.eval run`` with ``sqlite_etl_hard@today``, ``@recheck``,
``@rejects`` and ``@no_figure``), trajectories included, and prints the three primary tests, the secondary results and
the design's decision rules. Standard library; the tests are exact and the bootstrap has a fixed random seed, so the
same folder always prints the same text. Nothing here may change once the paid run has started.

- **Seeds:** only seeds with every attempt of every arm present and scored; the rest are listed with the reason.
- **Pass:** reward 1.0 for the final state, however the episode ended.
- **Primary tests:** arm labels permuted within a seed, exact two-sided p (``double_check_analysis.exact_test``), Holm
  over the three at 5%.
- **Intervals:** 95% percentile bootstrap over seeds (``feedback_analysis.estimates``). A pass rate of 0% or 100% gets a
  one-sided 95% bound instead, treating episodes as independent.
- **"Ran it" and "Final look"** (``read_commands``) come from the recorded commands and their output, cut the way the
  agent's own code cut it for the model.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import Counter
from collections.abc import Callable
from typing import Any, NamedTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import double_check_analysis as da  # noqa: E402
import feedback_analysis as fa  # noqa: E402 - also puts this checkout's src first

from statebench.eval.claude_agent import format_observation  # noqa: E402
from statebench.eval.feedback import VISIBLE_ARMS  # noqa: E402
from statebench.eval.feedback_env import ran_command  # noqa: E402
from statebench.eval.run import latest_lines  # noqa: E402

A, C, R, Z = ARMS = VISIBLE_ARMS  # today, recheck, rejects, no_figure
RNG_SEED = 20261224
GAIN = 0.15  # "a gain of 15 points or more"
DESIGN = {**da.DESIGN, "first": 1100}
OUTPUT_CAP = 8000  # characters of one command's output the model sees (ClaudeAgent's default)

# The three kinds of line that a correct load leaves out on every seed; "Ran it" needs all three in one output.
LEFT_OUT = (re.compile(r"action=(?:signup|payout|transfer)\b"),  # an action that is never valid
            re.compile(r"amount=\d+\.\d"),  # a decimal amount
            # extra text after the amount: one of the fields the generator adds, not an agent's own note (``reason=...``)
            re.compile(r"amount=(?:\d+|-)[ \t]+(?:retry|source|amount)="))


class Episode(NamedTuple):
    passed: bool
    ran_it: bool
    final_look: bool
    commands: int
    cost: float | None


Seed = dict[str, list[Episode]]


def read_commands(steps: list[dict[str, Any]]) -> tuple[bool, bool, int]:
    """("Ran it", "Final look", commands run) of a trajectory's steps."""
    ran = [(s["action"]["command"], format_observation(s["observation"], OUTPUT_CAP)) for s in steps if ran_command(s)]
    first = next((i for i, (command, _out) in enumerate(ran) if "events.db" in command), len(ran))
    ran_it = any(all(kind.search(out) for kind in LEFT_OUT) for _command, out in ran[first:])
    final_look = bool(ran) and ("events.db" in ran[-1][0] or "answer.tsv" in ran[-1][0])
    return ran_it, final_look, len(ran)


def read_trajectory(run_dir: str, line: dict[str, Any]) -> dict[str, Any]:
    """One scored episode's trajectory file."""
    path = os.path.join(run_dir, "trajectories", f"{line['task']}-{line['seed']}-{line['attempt']}.json")
    try:
        with open(path, encoding="utf-8") as fh:
            trajectory = json.load(fh)
    except (OSError, ValueError) as exc:
        raise fa.AnalysisError(f"can't read {path}: {type(exc).__name__}") from None
    if trajectory["episode"] != line:
        raise fa.AnalysisError(f"{path} is not the trajectory of that episode's last line")
    return trajectory


def read_steps(run_dir: str, line: dict[str, Any]) -> list[dict[str, Any]]:
    return read_trajectory(run_dir, line)["env"]["steps"]


def reader(run_dir: str) -> Callable[[dict[str, Any]], Episode]:
    """Reads one scored episode: its line and its trajectory file."""
    def read(line: dict[str, Any]) -> Episode:
        return Episode(line["reward"] == 1.0, *read_commands(read_steps(run_dir, line)), line["cost_usd"])

    return read


# -- the tests and estimates ------------------------------------------------------------------------------------------
# difference -> (first arm, second arm); the first three are the primary tests
GAPS = {"R-A": (R, A), "R-C": (R, C), "Z-A": (Z, A), "C-A": (C, A)}
TESTS = tuple(GAPS)[:3]
TITLES = {name: f"{a} minus {b}" for name, (a, b) in GAPS.items()}
# rate -> (the key counted, the key it is a share of), for ``double_check_analysis.show_rate``
RATES = {f"{what}{a}": (f"{what}{a}", f"n {a}") for what in ("", "ran it ", "final look ") for a in ARMS}
HIGHER, LOWER, NOT = "higher", "lower", "not"


def counts(seed: Seed) -> dict[str, int]:
    """One seed's sums; every estimate is made of these, summed over seeds."""
    c: dict[str, int] = {}
    for a in ARMS:
        eps = seed[a]
        c[f"n {a}"] = len(eps)
        c[a] = sum(e.passed for e in eps)
        c[f"ran it {a}"] = sum(e.ran_it for e in eps)
        c[f"final look {a}"] = sum(e.final_look for e in eps)
    return c


def _rate(name: str) -> Callable[[dict[str, int]], float]:
    top, bottom = RATES[name]
    return lambda c: c[top] / c[bottom]


def _gap(a: str, b: str) -> Callable[[dict[str, int]], float]:
    """One division of whole numbers, so that a difference of exactly 0 or 15 points is exactly that."""
    return lambda c: (c[a] * c[f"n {b}"] - c[b] * c[f"n {a}"]) / (c[f"n {a}"] * c[f"n {b}"])


ESTIMATES = {**{name: _rate(name) for name in RATES}, **{name: _gap(*pair) for name, pair in GAPS.items()}}


def result(p_holm: Any, statistic: Any) -> str:
    if p_holm > fa.ALPHA:
        return NOT
    return HIGHER if statistic > 0 else LOWER


def results(kept: dict[int, Seed]) -> dict[str, Any]:
    seeds = [kept[s] for s in sorted(kept)]
    per_seed = [counts(s) for s in seeds]
    tests = [da.exact_test([da.Group(c[f"n {a}"], c[a], c[f"n {b}"], c[b]) for c in per_seed])
             for a, b in (GAPS[name] for name in TESTS)]
    adjusted = fa.holm([t.p for t in tests])
    return {"tests": tests, "p_holm": adjusted,
            "results": [result(p, t.statistic) for p, t in zip(adjusted, tests)],
            "estimates": fa.estimates(seeds, random.Random(RNG_SEED), counts, ESTIMATES),
            "totals": {k: sum(c[k] for c in per_seed) for k in per_seed[0]}}


# -- the decision rules -----------------------------------------------------------------------------------------------
def decide(found: list[str], est: dict[str, dict[str, Any]], show: Callable[[str], str]) -> list[tuple[str, str]]:
    """Every row of the design's table that applies, as (result, what we say)."""
    one, two, three = found
    out = []
    if (one, two) == (HIGHER, HIGHER):
        out.append(("1 higher, 2 higher", "on this task, having to look at what was left out helped, and more than this "
                                          "general reminder"))
    if (one, two) == (HIGHER, NOT):
        out.append(("1 higher, 2 not", "the instruction helped; whether it beats a general reminder is unresolved"))
    if (one, two) == (NOT, HIGHER):
        out.append(("1 not, 2 higher", f"{R} beat the reminder but not clearly today's prompt: unresolved. "
                                       f"{TITLES['C-A']}: {show('C-A')}"))
    if (one, two) == (NOT, NOT):
        out.append(("1 not, 2 not", f"no clear gain from having to look. {TITLES['R-A']}: {show('R-A')}; "
                                    f"{TITLES['R-C']}: {show('R-C')}"))
    out += [(f"{i} lower", f"no rule covers this: report it as it is. {TITLES[name]}: {show(name)}")
            for i, name in ((1, "R-A"), (2, "R-C")) if found[i - 1] == LOWER]
    out.append({HIGHER: ("3 higher", "removing the control figure raised the pass rate; why is not tested"),
                LOWER: ("3 lower", "removing the control figure lowered the pass rate; why is not tested"),
                NOT: ("3 not", f"no clear effect of the figure. {TITLES['Z-A']}: {show('Z-A')}")}[three])
    for i, name in enumerate(TESTS, 1):
        low, high = est[name]["ci"]
        if found[i - 1] == NOT and high < GAIN:
            alone = f". {show(name)}" if low == high else ""  # no width: ``show`` says what that is worth
            out.append((f"{i} not, upper end below +15 points",
                        f"test {i} ({TITLES[name]}): a gain of 15 points or more is not supported by these data{alone}"))
        if found[i - 1] == NOT and (low > 0 or high < 0):
            out.append((f"{i} not, interval leaves out 0",
                        f"test {i} ({TITLES[name]}): its interval leaves out 0 although the test is not significant; "
                        "the intervals are not adjusted for three tests, so this is not a finding"))
    return out


# -- all of it --------------------------------------------------------------------------------------------------------
def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _what_failed(line: dict[str, Any]) -> list[str]:
    return line["failed_checks"] + [f"violation {v}" for v in line["violations"]]


def analyse(config: dict[str, Any], recorded: list[dict[str, Any]],
            read: Callable[[dict[str, Any]], Episode]) -> dict[str, Any]:
    lines = latest_lines(recorded)
    kept, left = fa.complete_seeds(config, lines, ARMS, read)
    used = [ln for ln in lines if ln["seed"] in kept]
    scored = Counter((ln["seed"], ln["arm"], ln["attempt"]) for ln in recorded if ln["scored"])
    # a budget stop is played again on every resume; anything else unscored is retried once
    played = Counter((ln["seed"], ln["arm"], ln["attempt"]) for ln in recorded if ln["category"] != "budget_stop")
    out: dict[str, Any] = {
        "seeds": sorted(kept), "left_out": left, "off_design": da.off_design(config, DESIGN),
        "episodes_left_out": sum(ln["seed"] not in kept for ln in lines),
        # every recorded unscored episode, also those a retry replaced; then those still unscored
        "unscored": Counter(ln["arm"] for ln in recorded if not ln["scored"]),
        "unscored_why": Counter((ln["arm"], ln["category"]) for ln in recorded if not ln["scored"]),
        "still_unscored": Counter(ln["arm"] for ln in lines if not ln["scored"]),
        "scored_again": sorted(k for k, n in scored.items() if n > 1),
        "retried_twice": sorted(k for k, n in played.items() if n > 2),
        "no_submit": Counter((ln["arm"], ln["end"]) for ln in used if ln["end"] != "submit"),
        "failed": {a: Counter(w for ln in used if ln["arm"] == a and ln["reward"] != 1.0 for w in _what_failed(ln))
                   for a in ARMS},
    }
    if kept:
        out |= results(kept)
        episodes = {a: [e for s in kept.values() for e in s[a]] for a in ARMS}
        out["commands"] = {a: _mean([e.commands for e in eps]) for a, eps in episodes.items()}
        out["cost"] = {a: _mean([e.cost for e in eps if e.cost is not None]) for a, eps in episodes.items()}
        out["no_cost"] = Counter(a for a, eps in episodes.items() for e in eps if e.cost is None)
    return out


# -- the text ---------------------------------------------------------------------------------------------------------
def render(config: dict[str, Any], r: dict[str, Any]) -> str:
    version = (config.get("feedback_arms") or {}).get("version")
    out = [f"# Visible-mistakes experiment: {config.get('run_id')}", "",
           f"Agent {config['agent']}, effort {config.get('effort')}, arms {version}, {len(r['seeds'])} of "
           f"{config['seeds']} seeds analysed x {config['attempts']} attempt(s) per arm."]
    if r["off_design"]:
        out += [f"**Not the designed run** ({'; '.join(r['off_design'])}): nothing below is a result of the "
                "experiment.", ""]
    if r["left_out"]:
        out.append(f"Left out ({r['episodes_left_out']} recorded episodes):")
        out += [f"- seed {s}: {why}" for s, why in r["left_out"].items()]
    else:
        out.append("Left out: nothing.")

    def per_arm(d: dict[str, int]) -> str:
        return ", ".join(f"{a} {d.get(a, 0)}" for a in ARMS)

    checks = ["", "## Checks",
              f"- Unscored episodes: {per_arm(r['unscored'])}; still unscored after retries: "
              f"{per_arm(r['still_unscored'])}",
              *(f"  - {a}: {n} {why}" for (a, why), n in sorted(r["unscored_why"].items())),
              f"- Episodes scored more than once (must be none): {r['scored_again'] or 'none'}",
              f"- Episodes retried more than once (must be none): {r['retried_twice'] or 'none'}"]
    if not r["seeds"]:
        return "\n".join([*out, "", "No complete seed: nothing to analyse.", *checks]) + "\n"

    def rates(prefix: str = "") -> list[str]:
        return [f"- {a}: {da.show_rate(r, prefix + a, RATES)}" for a in ARMS]

    def show(name: str) -> str:
        return da.show_gap_alone(r, name, GAPS, RATES)

    out += ["", f"Arms: {A} (the plain task), {C} (asked to double-check the final files), {R} (asked to print what it "
            f"did not load), {Z} (the contract without its control figure).",
            "Brackets: 95% intervals, bootstrap over seeds, not adjusted for three tests; for a rate of 0% or 100% a "
            "one-sided bound that treats episodes as independent.",
            "", "## Primary tests (pass rates)"]
    for i, name in enumerate(TESTS):
        t = r["tests"][i]
        note = "" if t.informative else " No seed can add anything to this test, so p = 1."
        out.append(f"{i + 1}. {TITLES[name]}: {da.show_gap(r, name)}. Exact p {da._p(t.p)}, Holm p "
                   f"{da._p(r['p_holm'][i])}, {t.informative} seeds that can add something: {r['results'][i]}.{note}")
    out += ["", "## Decision rules", *(f"- {k}: {v}" for k, v in decide(r["results"], r["estimates"], show)),
            "- One task, one small model: no claim beyond that.",
            "", "## Pass rates", *rates(),
            f"- {TITLES['C-A']} (not tested): {show('C-A')}",
            "", "## Ran it (described, not tested)",
            "One command, from the first that names `events.db` on, whose output as the model saw it holds an action that "
            "is never valid, a decimal amount and extra text after an amount. A rough sign, not proof that the list was "
            "complete; 13 of 120 `@received` episodes did it unasked.", *rates("ran it "),
            "", "## Final look (described, not tested)",
            "The last command before the end names `events.db` or `answer.tsv`.", *rates("final look "),
            "", "## Failures: what failed (an episode can fail several checks)"]
    for a in ARMS:
        failures = r["totals"][f"n {a}"] - r["totals"][a]
        what = ", ".join(f"{k} {n}" for k, n in sorted(r["failed"][a].items(), key=lambda x: (-x[1], x[0])))
        out.append(f"- {a}, {failures} failures: {what or '-'}")
    out += ["", "## Per episode (means)", "| arm | commands | cost |", "|---|---|---|"]
    for a in ARMS:
        cost = "-" if r["cost"][a] is None else f"${r['cost'][a]:.4f}"
        cost += f" ({r['no_cost'][a]} without a cost)" if r["no_cost"][a] else ""
        out.append(f"| {a} | {r['commands'][a]:.2f} | {cost} |")
    out += [*checks, "- Ended without a submit (graded all the same): "
            + (", ".join(f"{a} {n} {end}" for (a, end), n in sorted(r["no_submit"].items())) or "none")]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0].startswith("-"):
        print("usage: visible_analysis.py <run folder>", file=sys.stderr)
        return 2
    try:
        config, lines = fa.load(args[0], ARMS)
        text = render(config, analyse(config, lines, reader(args[0])))
    except fa.AnalysisError as exc:
        print(f"visible_analysis: error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
