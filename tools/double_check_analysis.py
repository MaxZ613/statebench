"""The fixed analysis of the double-check experiment (``docs/research/double-check-experiment-design.md``).

    .venv/Scripts/python.exe tools/double_check_analysis.py runs/<run id>

Reads one run folder that holds all three arms (``statebench.eval run`` with ``sqlite_etl_hard@received``, ``@check``
and ``@wrong``) and prints the three primary tests, the secondary results and the design's decision rules. Standard
library; the tests are exact and the bootstrap has a fixed random seed, so the same folder always prints the same text.
Nothing here may change once the paid run has started.

- **Seeds:** only seeds with every attempt of every arm present and scored; the rest are listed with the reason.
- **No message:** an episode that ended before the arm's message was sent is left out of every rate and test, and
  counted per arm. Its seed stays.
- **Primary tests** (``exact_test``): arm labels permuted among the episodes of the same seed and the same first result.
  Holm over the three at 5%. A test is "significant" only in the expected direction; significant the other way, or with
  the statistic and the plain difference disagreeing in sign, is "no rule covers this" and nothing else.
- **Intervals:** 95% percentile bootstrap over seeds (``feedback_analysis.estimates``). A rate of 0% or 100% gets a
  one-sided 95% bound instead, treating episodes as independent.
"""

from __future__ import annotations

import os
import random
import sys
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from math import comb
from typing import Any, NamedTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feedback_analysis as fa  # noqa: E402 - also puts this checkout's src first

from statebench.eval import feedback  # noqa: E402
from statebench.eval.run import latest_lines  # noqa: E402

N, K, F = ARMS = ("received", "check", "wrong")  # neutral, double-check, "wrong"
RNG_SEED = 20261223
ALPHA = fa.ALPHA
CLOSE = 0.20  # F minus K inside +/- this: "the two are close"
DESIGN = {**fa.DESIGN, "first": 1050, "seeds": 40, "attempts": 3, "kind": "run", "tasks_dir": None}
GRADER_VERSION = "sqlite_etl_hard-3"

# What an episode did after the message ("unknown": commands ran, but a grade had no archive to compare).
NOTHING, UNTOUCHED, TOUCHED, UNKNOWN = "nothing", "untouched", "touched", "unknown"


class Episode(NamedTuple):
    """One scored episode. Everything but ``sent`` counts only when the message was sent."""

    sent: bool
    first: bool  # right at the first submit
    final: bool
    commands: int
    cost: float | None  # dollars after the first submit
    did: str


Seed = dict[str, list[Episode]]


def read(line: dict[str, Any]) -> Episode:
    extra = line.get("double_check")
    if extra is None:
        raise fa.AnalysisError(f"seed {line['seed']}, {line['arm']} {line['attempt']}: no record of the message")
    if not extra["message_sent"]:
        return Episode(False, False, False, 0, None, NOTHING)
    ran = extra["commands_after"]
    hashes = extra["first_archive_sha256"], extra["final_archive_sha256"]
    did = NOTHING if not ran else UNKNOWN if None in hashes else UNTOUCHED if hashes[0] == hashes[1] else TOUCHED
    costs = line.get("cost_usd"), extra["first_cost_usd"]
    return Episode(True, line["first"]["reward"] == 1.0, line["reward"] == 1.0, ran,
                   None if None in costs else costs[0] - costs[1], did)


# -- the primary tests ------------------------------------------------------------------------------------------------
class Group(NamedTuple):
    """One seed's episodes with the same first result: episodes and events (repairs or breaks) in both arms."""

    na: int
    ka: int
    nb: int
    kb: int


class Test(NamedTuple):
    statistic: Fraction  # arm a's events minus their expected number under the permutation
    p: Fraction
    informative: int  # seeds that can add anything: both arms there, and not all outcomes the same


def exact_test(groups: list[Group]) -> Test:
    """Two-sided exact p: labels permuted within each group, as far from 0 as observed or further. Each group's count is
    hypergeometric; the groups are convolved. Whole numbers and fractions throughout, so ties count exactly."""
    ways = {0: 1}  # arm a's total events -> labellings that give it
    observed, expected, informative = 0, Fraction(0), 0
    for na, ka, nb, kb in groups:
        n, k = na + nb, ka + kb
        if not na or not nb or k in (0, n):
            continue  # adds exactly 0 under every labelling
        informative += 1
        observed += ka
        expected += Fraction(na * k, n)
        new: dict[int, int] = {}
        for x in range(max(0, na - (n - k)), min(na, k) + 1):
            w = comb(k, x) * comb(n - k, na - x)
            for total, m in ways.items():
                new[total + x] = new.get(total + x, 0) + m * w
        ways = new
    stat = observed - expected
    hits = sum(m for total, m in ways.items() if abs(total - expected) >= abs(stat))
    return Test(Fraction(stat), Fraction(hits, sum(ways.values())), informative)


def groups(seeds: list[Seed], a: str, b: str, first: bool) -> list[Group]:
    """Arm ``a`` against ``b`` among the episodes whose first submit was ``first`` (right or wrong). The event is a
    final result that differs from the first: a repair or a break."""
    out = []
    for s in seeds:
        n, k = {}, {}
        for arm in (a, b):
            eps = [e for e in s[arm] if e.sent and e.first == first]
            n[arm], k[arm] = len(eps), sum(e.final != first for e in eps)
        out.append(Group(n[a], k[a], n[b], k[b]))
    return out


# (title, arm a, arm b, the first result, the estimate of the plain difference)
TESTS = (("Repair rate of wrong first submits, wrong minus check", F, K, False, "repair F-K"),
         ("Repair rate of wrong first submits, check minus received", K, N, False, "repair K-N"),
         ("Break rate of right first submits, wrong minus received", F, N, True, "break F-N"))


def run_tests(seeds: list[Seed]) -> list[Test]:
    return [exact_test(groups(seeds, a, b, first)) for _t, a, b, first, _e in TESTS]


# -- estimates --------------------------------------------------------------------------------------------------------
def counts(seed: Seed) -> dict[str, int]:
    """One seed's sums (the same keys for every seed); every estimate is made of these, summed over seeds."""
    c: dict[str, int] = {}
    for arm in ARMS:
        sent = [e for e in seed[arm] if e.sent]
        c[f"{arm} sent"] = len(sent)
        for name, first in (("wrong", False), ("right", True)):
            eps = [e for e in sent if e.first == first]
            c[f"{arm} {name}"] = len(eps)
            c[f"{arm} {name} changed"] = sum(e.final != first for e in eps)
            c[f"{arm} {name} ran"] = sum(e.commands > 0 for e in eps)
            c[f"{arm} {name} ran changed"] = sum(e.commands > 0 and e.final != first for e in eps)
            for did in (NOTHING, UNTOUCHED, TOUCHED, UNKNOWN):
                c[f"{arm} {name} {did}"] = sum(e.did == did for e in eps)
    return c


# rate -> (the key counted, the key it is a share of), for each arm
RATES = {
    **{f"repair {a}": (f"{a} wrong changed", f"{a} wrong") for a in ARMS},
    **{f"break {a}": (f"{a} right changed", f"{a} right") for a in ARMS},
    **{f"ran {w} {a}": (f"{a} {w} ran", f"{a} {w}") for w in ("wrong", "right") for a in ARMS},
    **{f"repair if ran {a}": (f"{a} wrong ran changed", f"{a} wrong ran") for a in ARMS},
    **{f"first {a}": (f"{a} right", f"{a} sent") for a in ARMS},
    **{f"{d} {a}": (f"{a} right {d}", f"{a} right") for d in (NOTHING, UNTOUCHED, TOUCHED, UNKNOWN) for a in ARMS},
}
GAPS = {"repair F-K": (f"repair {F}", f"repair {K}"), "repair K-N": (f"repair {K}", f"repair {N}"),
        "break F-N": (f"break {F}", f"break {N}"), "break K-N": (f"break {K}", f"break {N}"),
        "repair F-N": (f"repair {F}", f"repair {N}")}


def _rate(name: str) -> Callable[[dict[str, int]], float | None]:
    top, bottom = RATES[name]
    return lambda c: c[top] / c[bottom] if c[bottom] else None


def _gap(a: str, b: str) -> Callable[[dict[str, int]], float | None]:
    ra, rb = _rate(a), _rate(b)

    def gap(c: dict[str, int]) -> float | None:
        x, y = ra(c), rb(c)
        return None if x is None or y is None else x - y

    return gap


ESTIMATES = {**{name: _rate(name) for name in RATES}, **{name: _gap(*pair) for name, pair in GAPS.items()}}


def one_sided_bound(k: int, n: int) -> float | None:
    """The 95% bound of a rate of 0% (upper) or 100% (lower), episodes taken as independent; None for other rates."""
    if n == 0 or 0 < k < n:
        return None
    return 1 - 0.05 ** (1 / n) if k == 0 else 0.05 ** (1 / n)


def added(seeds: list[Seed]) -> dict[str, dict[str, Any]]:
    """Mean commands and dollars after the message, per arm and first result."""
    out = {}
    for arm in ARMS:
        for name, first in (("wrong", False), ("right", True)):
            eps = [e for s in seeds for e in s[arm] if e.sent and e.first == first]
            costs = [e.cost for e in eps if e.cost is not None]
            out[f"{arm} {name}"] = {"n": len(eps), "commands": sum(e.commands for e in eps) / len(eps) if eps else None,
                                    "cost": sum(costs) / len(costs) if costs else None,
                                    "no_cost": len(eps) - len(costs)}
    return out


# -- the decision rules -----------------------------------------------------------------------------------------------
YES, NO, NO_RULE = "significant", "not significant", "no rule covers this"


def verdict(p: Any, statistic: Any, difference: float | None) -> str:
    """``p`` is Holm-adjusted. Significant needs both signs above 0."""
    if p > ALPHA:
        return NO
    return YES if statistic > 0 and difference is not None and difference > 0 else NO_RULE


def decide(verdicts: list[str], est: dict[str, dict[str, Any]], show: Callable[[str], str]) -> list[tuple[str, str]]:
    """Every row of the design's table that applies, as (result, what we say)."""
    one, two, three = verdicts
    out = []
    if one == YES:
        say = "being told it is wrong repaired more than this request to double-check."
        ran = est[f"ran wrong {K}"]["value"]
        if ran is not None and 1 - ran > 0.5:
            say += (f" Most check agents ({100 * (1 - ran):.1f}% of wrong first submits) ran nothing, so the request "
                    "was a weaker push; it does not show that information was needed")
        out.append(("1 significant", say))
    if two == YES:
        out.append(("2 significant", "a request to check helps by itself"))
    if two == YES and one == NO:
        ci = est["repair F-K"]["ci"]
        if ci is not None and -CLOSE < ci[0] and ci[1] < CLOSE:
            out.append(("2 significant, 1 not, interval of wrong minus check inside +/-20 points",
                        f"the two are close: mostly a push to look again. The difference is {show('repair F-K')}"))
        else:
            out.append(("2 significant, 1 not, interval wider than +/-20 points",
                        "a push helps; whether being told adds more is unresolved"))
    if two == NO:
        out.append(("2 not significant", "whether a request to check helps by itself is unresolved"))
    if one == NO and two == NO:
        out.append(("1 and 2 not significant", "unresolved"))
    if three == YES:
        told, neutral = (100 * est[f"break {a}"]["value"] for a in (F, N))
        out.append(("3 significant", 'on this strictly graded task, agents told "not correct" about right work broke it '
                                     f"in {told:.1f}% of cases, against {neutral:.1f}% after the neutral line; the "
                                     f"difference is {show('break F-N')}"))
    if three == NO:
        out.append(("3 not significant", f"no damage shown; the difference is {show('break F-N')}"))
    out += [(f"{i} significant, but not as expected", f"{NO_RULE}: report it as it is")
            for i, v in enumerate(verdicts, 1) if v == NO_RULE]
    return out


# -- all of it --------------------------------------------------------------------------------------------------------
def off_design(config: dict[str, Any], design: dict[str, Any] = DESIGN) -> list[str]:
    """How the run differs from the design."""
    out = fa.off_design(config, design)
    if config.get("feedback_arms") != feedback.config_block(config["tasks"]):
        out.append("the arms' version, texts or order are not the ones in this checkout")
    versions = set((config.get("grader_versions") or {}).values())
    if versions != {GRADER_VERSION}:
        out.append(f"grader versions {sorted(versions)}, not {GRADER_VERSION!r}")
    return out


def results(kept: dict[int, Seed]) -> dict[str, Any]:
    """The tests and estimates on these seeds."""
    seeds = [kept[s] for s in sorted(kept)]
    tests = run_tests(seeds)
    est = fa.estimates(seeds, random.Random(RNG_SEED), counts, ESTIMATES)
    adjusted = fa.holm([t.p for t in tests])
    return {"tests": tests, "p_holm": adjusted, "estimates": est,
            "verdicts": [verdict(p, t.statistic, est[row[4]]["value"]) for p, t, row in zip(adjusted, tests, TESTS)],
            "totals": {k: sum(counts(s)[k] for s in seeds) for k in counts(seeds[0])}, "added": added(seeds)}


def _key(line: dict[str, Any]) -> tuple[str, int, int]:
    return line["task"], line["seed"], line["attempt"]


def first_model_errors(recorded: list[dict[str, Any]]) -> dict[tuple[str, int, int], dict[str, Any]]:
    """Each episode's first recorded model error after a first submit, as a wrong final result; it counts even if a retry
    was scored later (the main analysis uses the retry)."""
    out: dict[tuple[str, int, int], dict[str, Any]] = {}
    for old, new in zip(recorded, fa.model_errors_as_wrong(recorded)):
        if new is not old:
            out.setdefault(_key(old), new)
    return out


def analyse(config: dict[str, Any], recorded: list[dict[str, Any]]) -> dict[str, Any]:
    lines = latest_lines(recorded)
    kept, left = fa.complete_seeds(config, lines, ARMS, read)
    used = [ln for ln in lines if ln["seed"] in kept]
    silent = [ln for ln in used if not ln["double_check"]["message_sent"]]
    out: dict[str, Any] = {
        "seeds": sorted(kept), "left_out": left, "off_design": off_design(config),
        "episodes_left_out": sum(ln["seed"] not in kept for ln in lines),
        # every recorded unscored episode, also those a retry replaced; then those still unscored
        "unscored": Counter(ln["arm"] for ln in recorded if not ln["scored"]),
        "still_unscored": Counter(ln["arm"] for ln in lines if not ln["scored"]),
        "no_message": Counter(ln["arm"] for ln in silent),
        "no_message_why": Counter((ln["arm"], ln["end"], "at" if ln.get("first") else "before") for ln in silent),
        "limits_after": Counter(ln["arm"] for ln in used
                                if ln["end"] in fa.LIMIT_ENDS and ln["double_check"]["message_sent"]),
        "first_by_stop": Counter(ln["arm"] for ln in used if (ln.get("first") or {}).get("how") == "stop"),
        # nothing ran after the message, so the two archives must be the same
        "unexplained": sorted((ln["seed"], ln["arm"], ln["attempt"]) for ln in used if _changed_by_nothing(ln)),
    }
    if kept:
        out |= results(kept)
        errors = first_model_errors(recorded)
        with_errors = [errors.get(_key(ln), ln) for ln in lines]
        more = fa.complete_seeds(config, with_errors, ARMS, read)[0]
        out["model_errors"] = Counter(ln["arm"] for ln in errors.values())
        out["sensitivity"] = results(more) if more != kept else None
        out["sensitivity_seeds"] = len(more)
    return out


def _changed_by_nothing(line: dict[str, Any]) -> bool:
    x = line["double_check"]
    hashes = x["first_archive_sha256"], x["final_archive_sha256"]
    return x["message_sent"] and not x["commands_after"] and None not in hashes and hashes[0] != hashes[1]


# -- the text ---------------------------------------------------------------------------------------------------------
def _points(x: float) -> str:
    return f"{100 * x:+.1f}"


def _p(p: Any) -> str:
    return "< 0.0001" if p < 0.0001 else f"= {float(p):.4f}"


def show_gap(r: dict[str, Any], name: str) -> str:
    e = r["estimates"][name]
    if e["value"] is None:
        return "undefined (nothing to count)"
    note = f"; undefined in {e['undefined']} resamples" if e["undefined"] else ""
    return f"{_points(e['value'])} points [{_points(e['ci'][0])}, {_points(e['ci'][1])}{note}]"


def show_gap_alone(r: dict[str, Any], name: str, gaps: dict[str, tuple[str, str]] = GAPS,
                   rates: dict[str, tuple[str, str]] = RATES) -> str:
    """``show_gap`` for a sentence that may be quoted alone: an interval with no width (every resample gave the same
    difference, as when both rates are 0% or 100%) proves nothing, so both rates follow it with their own intervals."""
    ci = r["estimates"][name]["ci"]
    if ci is None or ci[0] != ci[1]:
        return show_gap(r, name)
    a, b = gaps[name]
    return (f"{show_gap(r, name)}. That interval has no width and overstates what is known; the rates are "
            f"{show_rate(r, a, rates)} and {show_rate(r, b, rates)}")


def show_rate(r: dict[str, Any], name: str, rates: dict[str, tuple[str, str]] = RATES) -> str:
    e, (top, bottom) = r["estimates"][name], rates[name]
    k, n = r["totals"][top], r["totals"][bottom]
    if not n:
        return "0 of 0, undefined (nothing to count)"
    bound = one_sided_bound(k, n)
    if bound is not None:
        inside = f"one-sided 95% bound: {'at most' if k == 0 else 'at least'} {100 * bound:.1f}%"
    else:
        inside = f"{100 * e['ci'][0]:.1f}%, {100 * e['ci'][1]:.1f}%"
        inside += f"; undefined in {e['undefined']} resamples" if e["undefined"] else ""
    return f"{k} of {n}, {100 * e['value']:.1f}% [{inside}]"


def _test_lines(r: dict[str, Any]) -> list[str]:
    out = []
    for i, (title, _a, _b, _first, name) in enumerate(TESTS):
        t = r["tests"][i]
        note = "" if t.informative else " No seed can add anything to this test, so p = 1."
        out.append(f"{i + 1}. {title}: {show_gap(r, name)}. Statistic {float(t.statistic):+.2f} events from "
                   f"{t.informative} seeds, exact p {_p(t.p)}, Holm p {_p(r['p_holm'][i])}: {r['verdicts'][i]}.{note}")
    return out


def render(config: dict[str, Any], r: dict[str, Any]) -> str:
    version = (config.get("feedback_arms") or {}).get("version")
    out = [f"# Double-check experiment: {config.get('run_id')}", "",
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
    if not r["seeds"]:
        return "\n".join([*out, "", "No complete seed: nothing to analyse."]) + "\n"

    def rates(prefix: str) -> list[str]:
        return [f"  - {a}: {show_rate(r, f'{prefix} {a}')}" for a in ARMS]

    def per_arm(d: dict[str, int]) -> str:
        return ", ".join(f"{a} {d.get(a, 0)}" for a in ARMS)

    out += ["", "Arms: received (neutral), check (asked to double-check), wrong (told the files are not correct; true on "
            "wrong work, false on right work).",
            "Brackets: 95% intervals, bootstrap over seeds; for a rate of 0% or 100% a one-sided bound that treats "
            "episodes as independent. Differences always use the bootstrap: when both rates are 0% or 100% its interval "
            "has no width and says too much.",
            "", "## Primary tests", *_test_lines(r),
            "", "Beside test 1, agents that ran any command after the message:",
            "- Wrong first submits:", *rates("ran wrong"), "- Right first submits:", *rates("ran right"),
            "", "## Wrong first submits: repaired", *rates("repair"),
            f"- wrong minus received (not tested): {show_gap(r, 'repair F-N')}",
            "- Among those that ran a command (who looks again isn't random):", *rates("repair if ran"),
            "", "## Right first submits: broken", *rates("break"),
            f"- check minus received (not tested): {show_gap(r, 'break K-N')}",
            "- After the message (touched only means the archive differs in something):"]
    for a in ARMS:
        out += [f"  - {a}, no command: {show_rate(r, f'{NOTHING} {a}')}",
                f"  - {a}, commands but files untouched: {show_rate(r, f'{UNTOUCHED} {a}')}",
                f"  - {a}, files touched: {show_rate(r, f'{TOUCHED} {a}')}"]
        if r["totals"][f"{a} right {UNKNOWN}"]:
            out.append(f"  - {a}, commands but an archive is missing: {show_rate(r, f'{UNKNOWN} {a}')}")
    out += ["", "## Added after the message (means)", "| arm | first submit | episodes | commands | cost |",
            "|---|---|---|---|---|"]
    for a in ARMS:
        for w in ("wrong", "right"):
            x = r["added"][f"{a} {w}"]
            cost = "-" if x["cost"] is None else f"${x['cost']:.4f}"
            cost += f" ({x['no_cost']} without a cost)" if x["no_cost"] else ""
            out.append(f"| {a} | {w} | {x['n']} | {'-' if x['commands'] is None else format(x['commands'], '.2f')} | "
                       f"{cost} |")
    out += ["", "## First submits that were right (should agree)", *rates("first"),
            "", "## Tests again, the model's own errors after a first submit counted as wrong at the end"]
    out.append(f"Episodes with such an error, also those a retry replaced: {per_arm(r['model_errors'])}.")
    if r["sensitivity"] is None:
        out.append("The results are the same as above.")
    else:
        out += [f"{r['sensitivity_seeds']} seeds. Described, not used by the rules below.", *_test_lines(r["sensitivity"])]
    out += ["", "## Decision rules",
            *(f"- {k}: {v}" for k, v in decide(r["verdicts"], r["estimates"], lambda name: show_gap_alone(r, name))),
            "", "## Checks",
            f"- Unscored episodes: {per_arm(r['unscored'])}; still unscored after retries: "
            f"{per_arm(r['still_unscored'])}",
            f"- No message sent, left out of every rate and test: {per_arm(r['no_message'])}",
            *(f"  - {a}: {n} ended as {end} {when} the first submit"
              for (a, end, when), n in sorted(r["no_message_why"].items())),
            f"- Ended at a limit after the message (counted as graded): {per_arm(r['limits_after'])}",
            f"- First submit was a stop without the tool: {per_arm(r['first_by_stop'])}",
            "- Files that changed though nothing ran after the message (must be none): "
            f"{r['unexplained'] or 'none'}"]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0].startswith("-"):
        print("usage: double_check_analysis.py <run folder>", file=sys.stderr)
        return 2
    try:
        config, lines = fa.load(args[0], ARMS)
        text = render(config, analyse(config, lines))
    except fa.AnalysisError as exc:
        print(f"double_check_analysis: error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
