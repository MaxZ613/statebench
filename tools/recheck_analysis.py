"""The fixed analysis of the forced-recheck experiment (``docs/research/recheck-experiment-design.md``).

    .venv/Scripts/python.exe tools/recheck_analysis.py runs/<run id>
    .venv/Scripts/python.exe tools/recheck_analysis.py --pilot runs/<run id> [runs/<run id> of the 24 more]

Reads a run folder that holds both arms (``statebench.eval run`` with ``sqlite_etl_hard@scratch`` and ``@wrong_only``), and prints the one test, the estimates and the design's decision rules. Standard library; the
test is exact and the bootstrap has a fixed random seed, so the same folder always prints the same text. Nothing here
may change once the paid run has started.

``--pilot`` reads folders with ``@scratch`` alone and prints whether agents ran a command after the message, and which
pilot rule applies. It never reads a final result: ``Pilot`` has no field for one.

- **Seeds:** only seeds with every attempt of both arms present and scored; the rest are listed with the reason.
- **States:** right at the first submit (ended there by design); wrong, message sent; ended before the message for another
  reason. The rates are over the second; the third is counted per arm.
- **The test:** arm labels permuted within a seed among the wrong first submits, exact two-sided p
  (``double_check_analysis.exact_test``), at 5%.
- **Intervals:** 95% percentile bootstrap over seeds (``feedback_analysis.estimates``). A rate of 0% or 100% gets a
  one-sided 95% bound instead, treating episodes as independent.

``tools/specific_check_analysis.py`` uses the functions that take ``arms`` or ``rates`` for its own arms.
"""

from __future__ import annotations

import os
import random
import sys
from collections import Counter
from collections.abc import Callable
from typing import Any, NamedTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import double_check_analysis as da  # noqa: E402
import feedback_analysis as fa  # noqa: E402 - also puts this checkout's src first

from statebench.eval.feedback import SCRATCH, WRONG_ONLY  # noqa: E402
from statebench.eval.feedback_env import MESSAGE_SENT, NO_MESSAGE, RIGHT_AT_FIRST  # noqa: E402
from statebench.eval.run import latest_lines  # noqa: E402

S, W = ARMS = (SCRATCH, WRONG_ONLY)
RNG_SEED = 20261225
CLOSE = 0.15  # an interval of the difference inside +/- this is "inside +/-15 points"
FOLLOWED = 80  # percent of ``scratch`` that must run a command after the message
DESIGN = {**fa.DESIGN, "first": 1140, "seeds": 60, "attempts": 4, "kind": "run", "tasks_dir": None,
          "seed_numbers": None}
PILOT_SEEDS = [1027, 1040, 1050, 1053, 1061, 1070, 1083, 1087]
PILOT_DESIGN = {**DESIGN, "first": PILOT_SEEDS[0], "seeds": len(PILOT_SEEDS), "attempts": 3,
                "seed_numbers": PILOT_SEEDS}
PILOT_MESSAGES = 8  # with fewer messages sent the pilot can't be read

# What an episode did after the message ("unknown": commands ran, but a result file's content is not known at a grade).
NOTHING, UNTOUCHED, TOUCHED, UNKNOWN = "nothing", "untouched", "touched", "unknown"


class Episode(NamedTuple):
    """One scored episode. The fields after ``final`` count only when the message was sent."""

    state: str
    reached: bool  # it had a first submit
    final: bool
    commands: int
    cost: float | None  # dollars after the first submit
    did: str


Seed = dict[str, list[Episode]]


def record(line: dict[str, Any]) -> dict[str, Any]:
    extra = line.get("double_check")
    if extra is None:
        raise fa.AnalysisError(f"seed {line['seed']}, {line['arm']} {line['attempt']}: no record of the message")
    return extra


def files_changed(extra: dict[str, Any]) -> bool | None:
    """Whether a result file's content differs between the two grades; None when that can't be told."""
    first, final = extra["first_files_sha256"] or {}, extra["final_files_sha256"] or {}
    pairs = [(first.get(f), final.get(f)) for f in ("events.db", "answer.tsv")]
    if any(None not in p and p[0] != p[1] for p in pairs):
        return True
    return None if any(None in p for p in pairs) else False


def read(line: dict[str, Any]) -> Episode:
    extra = record(line)
    reached, final = line.get("first") is not None, line["reward"] == 1.0
    if extra["state"] != MESSAGE_SENT:
        return Episode(extra["state"], reached, final, 0, None, NOTHING)
    ran = extra["commands_after"]
    did = NOTHING if not ran else {True: TOUCHED, False: UNTOUCHED, None: UNKNOWN}[files_changed(extra)]
    costs = line.get("cost_usd"), extra["first_cost_usd"]
    return Episode(MESSAGE_SENT, reached, final, ran, None if None in costs else costs[0] - costs[1], did)


# -- the test and the estimates ---------------------------------------------------------------------------------------
def counts(seed: Seed, arms: tuple[str, ...] = ARMS) -> dict[str, int]:
    """One seed's sums; every estimate is made of these, summed over seeds."""
    c: dict[str, int] = {}
    for a in arms:
        told = [e for e in seed[a] if e.state == MESSAGE_SENT]
        c[f"reached {a}"] = sum(e.reached for e in seed[a])
        c[f"right {a}"] = sum(e.state == RIGHT_AT_FIRST for e in seed[a])
        c[f"sent {a}"] = len(told)
        c[f"repaired {a}"] = sum(e.final for e in told)
        c[f"ran {a}"] = sum(e.commands > 0 for e in told)
        for did in (NOTHING, UNTOUCHED, TOUCHED, UNKNOWN):
            c[f"not repaired, {did} {a}"] = sum(not e.final and e.did == did for e in told)
    return c


def rates_of(arms: tuple[str, ...]) -> dict[str, tuple[str, str]]:
    """rate -> (the key counted, the key it is a share of), for ``double_check_analysis.show_rate``."""
    return {**{f"repair {a}": (f"repaired {a}", f"sent {a}") for a in arms},
            **{f"ran {a}": (f"ran {a}", f"sent {a}") for a in arms},
            **{f"first {a}": (f"right {a}", f"reached {a}") for a in arms}}


RATES = rates_of(ARMS)
GAP = "repair W-S"
GAPS = {GAP: (f"repair {W}", f"repair {S}")}


def _rate(top: str, bottom: str) -> Callable[[dict[str, int]], float | None]:
    return lambda c: c[top] / c[bottom] if c[bottom] else None


def _gap(a: str, b: str) -> Callable[[dict[str, int]], float | None]:
    """One division of whole numbers, so that a difference of exactly 0 or 15 points is exactly that."""
    def gap(c: dict[str, int]) -> float | None:
        n, m = c[f"sent {a}"], c[f"sent {b}"]
        return (c[f"repaired {a}"] * m - c[f"repaired {b}"] * n) / (n * m) if n and m else None

    return gap


def estimates_of(rates: dict[str, tuple[str, str]],
                 pairs: dict[str, tuple[str, str]]) -> dict[str, Callable[[dict[str, int]], float | None]]:
    """Every rate, and the difference in repair rate for each pair of arms."""
    return {**{name: _rate(*keys) for name, keys in rates.items()}, **{name: _gap(*pair) for name, pair in pairs.items()}}


ESTIMATES = estimates_of(RATES, {GAP: (W, S)})


def results(kept: dict[int, Seed]) -> dict[str, Any]:
    seeds = [kept[s] for s in sorted(kept)]
    per_seed = [counts(s) for s in seeds]
    return {"test": da.exact_test([da.Group(c[f"sent {W}"], c[f"repaired {W}"], c[f"sent {S}"], c[f"repaired {S}"])
                                   for c in per_seed]),
            "estimates": fa.estimates(seeds, random.Random(RNG_SEED), counts, ESTIMATES),
            "totals": {k: sum(c[k] for c in per_seed) for k in per_seed[0]}}


def interval(r: dict[str, Any], name: str, rates: dict[str, tuple[str, str]] = RATES) -> tuple[float, float] | None:
    """A rate's interval as it is printed: the one-sided bound for 0% or 100%, else the bootstrap's."""
    top, bottom = rates[name]
    k, n = r["totals"][top], r["totals"][bottom]
    bound = da.one_sided_bound(k, n)
    if bound is None:
        return r["estimates"][name]["ci"]
    return (0.0, bound) if k == 0 else (bound, 1.0)


# -- the decision rules -----------------------------------------------------------------------------------------------
def followed(ran: int, sent: int) -> bool:
    """At least 80% ran a command; whole numbers, so exactly 80% counts."""
    return 100 * ran >= FOLLOWED * sent


def show_gap(r: dict[str, Any]) -> str:
    return da.show_gap_alone(r, GAP, GAPS, RATES)


def decide(r: dict[str, Any]) -> list[tuple[str, str]]:
    """Every row of the design's table that applies, as (result, what we say)."""
    total, gap, ci = r["totals"], r["estimates"][GAP]["value"], r["estimates"][GAP]["ci"]
    told, asked = (da.show_rate(r, f"repair {a}", RATES) for a in (W, S))
    if not followed(total[f"ran {S}"], total[f"sent {S}"]):
        return [(f"Under {FOLLOWED}% of {S} ran a command",
                 "the instruction wasn't followed often enough. The result is about the message, not about checking")]
    inside = ci is not None and -CLOSE < ci[0] and ci[1] < CLOSE
    if r["test"].p <= fa.ALPHA:
        if r["test"].statistic > 0 and gap > 0:
            say = f"being told repaired {told}, the instruction {asked}"
            low, high = interval(r, f"repair {S}")
            say += (". Most were repaired without being told" if low > 0.5 else
                    ". The instruction repaired few" if high < 0.2 else "")
            out = [(f"Clear, {W} higher", say)]
        elif r["test"].statistic < 0 and gap < 0:
            out = [(f"Clear, {S} higher", f"as found; no cause claimed. The instruction repaired {asked}, being told "
                                          f"{told}")]
        else:
            return [("Clear, but the test and the plain difference disagree in sign",
                     f"no rule covers this: report it as it is. The difference is {show_gap(r)}")]
        if inside:
            out.append(("Clear, but the interval is inside +/-15 points", f"the difference is small: {show_gap(r)}"))
        return out
    if inside and all(2 * total[f"repaired {a}"] > total[f"sent {a}"] for a in ARMS):
        return [("Not clear, interval inside +/-15 points, both rates above 50%",
                 f"close: here the instruction did about as well as being told. The difference is {show_gap(r)}")]
    return [("Not clear, anything else", f"unresolved. The difference is {show_gap(r)}")]


# -- all of it --------------------------------------------------------------------------------------------------------
def _key(line: dict[str, Any]) -> tuple[str, int, int]:
    return line["task"], line["seed"], line["attempt"]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _described(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """One arm's means after the message."""
    told = [(ln, read(ln)) for ln in lines if record(ln)["state"] == MESSAGE_SENT]
    costs = [e.cost for _ln, e in told if e.cost is not None]
    return {"commands": _mean([e.commands for _ln, e in told]), "cost": _mean(costs), "no_cost": len(told) - len(costs)}


def analyse(config: dict[str, Any], recorded: list[dict[str, Any]], arms: tuple[str, ...] = ARMS,
            design: dict[str, Any] = DESIGN,
            results: Callable[[dict[int, Seed]], dict[str, Any]] = results) -> dict[str, Any]:
    lines = latest_lines(recorded)
    kept, left = fa.complete_seeds(config, lines, arms, read)
    used = [ln for ln in lines if ln["seed"] in kept]
    told = [ln for ln in used if record(ln)["state"] == MESSAGE_SENT]
    scored = Counter((ln["seed"], ln["arm"], ln["attempt"]) for ln in recorded if ln["scored"])
    # a budget stop is played again on every resume; anything else unscored is retried once
    played = Counter((ln["seed"], ln["arm"], ln["attempt"]) for ln in recorded if ln["category"] != "budget_stop")

    def named(some: list[dict[str, Any]]) -> list[tuple[int, str, int]]:
        return sorted((ln["seed"], ln["arm"], ln["attempt"]) for ln in some)

    out: dict[str, Any] = {
        "seeds": sorted(kept), "left_out": left, "off_design": da.off_design(config, design),
        "episodes_left_out": sum(ln["seed"] not in kept for ln in lines),
        # every recorded unscored episode, also those a retry replaced; then those still unscored
        "unscored": Counter(ln["arm"] for ln in recorded if not ln["scored"]),
        "still_unscored": Counter(ln["arm"] for ln in lines if not ln["scored"]),
        "scored_again": sorted(k for k, n in scored.items() if n > 1),
        "retried_twice": sorted(k for k, n in played.items() if n > 2),
        "states": Counter((ln["arm"], record(ln)["state"]) for ln in used),
        "no_message_why": Counter((ln["arm"], ln["end"], "at" if ln.get("first") else "before") for ln in used
                                  if record(ln)["state"] == NO_MESSAGE),
        "limits_after": Counter(ln["arm"] for ln in told if ln["end"] in fa.LIMIT_ENDS),
        "first_by_stop": Counter(ln["arm"] for ln in used if (ln.get("first") or {}).get("how") == "stop"),
        # it ended at a right first submit, so its two independent grades must agree
        "disagreeing": named([ln for ln in used if record(ln)["state"] == RIGHT_AT_FIRST and ln["reward"] != 1.0]),
        # nothing ran after the message, so the result files must be the same
        "unexplained": named([ln for ln in told if not record(ln)["commands_after"] and files_changed(record(ln))]),
    }
    if kept:
        out |= results(kept)
        out["described"] = {a: _described([ln for ln in used if ln["arm"] == a]) for a in arms}
        errors = da.first_model_errors(recorded)
        more = fa.complete_seeds(config, [errors.get(_key(ln), ln) for ln in lines], arms, read)[0]
        out["model_errors"] = Counter(ln["arm"] for ln in errors.values())
        out["sensitivity"] = results(more) if more != kept else None
        out["sensitivity_seeds"] = len(more)
    return out


# -- the text ---------------------------------------------------------------------------------------------------------
def _test_line(r: dict[str, Any]) -> str:
    t = r["test"]
    note = "" if t.informative else " No seed can add anything to this test, so p = 1."
    return (f"{W} minus {S}: {da.show_gap(r, GAP)}. Statistic {float(t.statistic):+.2f} repairs from {t.informative} "
            f"seeds, exact p {da._p(t.p)}: {'clear' if t.p <= fa.ALPHA else 'not clear'}.{note}")


def per_arm(d: dict[str, int], arms: tuple[str, ...]) -> str:
    return ", ".join(f"{a} {d.get(a, 0)}" for a in arms)


def show_rates(r: dict[str, Any], what: str, arms: tuple[str, ...], rates: dict[str, tuple[str, str]]) -> list[str]:
    return [f"- {a}: {da.show_rate(r, f'{what} {a}', rates)}" for a in arms]


def render_head(title: str, config: dict[str, Any], r: dict[str, Any]) -> list[str]:
    """What was run, and what is left out."""
    version = (config.get("feedback_arms") or {}).get("version")
    out = [f"# {title}: {config.get('run_id')}", "",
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
    return out


def render_checks(r: dict[str, Any], arms: tuple[str, ...]) -> list[str]:
    """The checks that need no complete seed."""
    return ["", "## Checks",
            f"- Unscored episodes: {per_arm(r['unscored'], arms)}; still unscored after retries: "
            f"{per_arm(r['still_unscored'], arms)}",
            f"- Episodes scored more than once (must be none): {r['scored_again'] or 'none'}",
            f"- Episodes retried more than once (must be none): {r['retried_twice'] or 'none'}"]


def render_episodes(r: dict[str, Any], arms: tuple[str, ...], rates: dict[str, tuple[str, str]]) -> list[str]:
    """The three states, the first submits, and what agents did after the message."""
    total, states = r["totals"], r["states"]
    out = ["", "## Episodes", "| arm | right at first (ended) | wrong, message sent | ended before the message |",
           "|---|---|---|---|",
           *(f"| {a} | {states[a, RIGHT_AT_FIRST]} | {states[a, MESSAGE_SENT]} | {states[a, NO_MESSAGE]} |"
             for a in arms),
           *(f"- {a}: {n} ended as {end} {when} the first submit, no message"
             for (a, end, when), n in sorted(r["no_message_why"].items())),
           "", "## First submits that were right (should agree)", *show_rates(r, "first", arms, rates),
           "", "## After the message (described, not tested)", "Ran a command:", *show_rates(r, "ran", arms, rates),
           "Not repaired:"]
    for a in arms:
        did = {d: total[f"not repaired, {d} {a}"] for d in (NOTHING, UNTOUCHED, TOUCHED, UNKNOWN)}
        unknown = f"; {did[UNKNOWN]} ran something, a result file's content not known" if did[UNKNOWN] else ""
        out.append(f"- {a}, {sum(did.values())}: {did[NOTHING]} ran nothing; {did[UNTOUCHED]} ran something, result files "
                   f"unchanged; {did[TOUCHED]} changed the result files, still wrong{unknown}")
    out += ["", "| arm | commands (mean) | cost added (mean) |",
            "|---|---|---|"]
    for a in arms:
        x = r["described"][a]
        ran = "-" if x["commands"] is None else format(x["commands"], ".2f")
        cost = "-" if x["cost"] is None else f"${x['cost']:.4f}"
        cost += f" ({x['no_cost']} without a cost)" if x["no_cost"] else ""
        out.append(f"| {a} | {ran} | {cost} |")
    return [*out, "The commands also hold the repair itself, and an agent that finds nothing stops early, so they don't "
                  "measure effort."]


def render_model_errors(r: dict[str, Any], arms: tuple[str, ...], rates: dict[str, tuple[str, str]], title: str,
                        tests: Callable[[dict[str, Any]], list[str]]) -> list[str]:
    out = ["", f"## {title}, the model's own errors after the message counted as wrong at the end",
           f"Episodes with such an error, also those a retry replaced: {per_arm(r['model_errors'], arms)}."]
    if r["sensitivity"] is None:
        return [*out, "The results are the same as above."]
    return [*out, f"{r['sensitivity_seeds']} seeds. Described, not used by the rules above.",
            *show_rates(r["sensitivity"], "repair", arms, rates), *tests(r["sensitivity"])]


def render_more_checks(r: dict[str, Any], arms: tuple[str, ...]) -> list[str]:
    """The rest of the checks, after ``render_checks``."""
    return [f"- Ended at a limit after the message (counted as graded): {per_arm(r['limits_after'], arms)}",
            f"- First submit was a stop without the tool: {per_arm(r['first_by_stop'], arms)}",
            "- Right at the first submit but wrong at the final grade (must be none; the grader is then not repeatable): "
            f"{r['disagreeing'] or 'none'}",
            "- Result files that changed though nothing ran after the message (must be none): "
            f"{r['unexplained'] or 'none'}"]


NO_SEED = ("", "No complete seed: nothing to analyse.")


def render(config: dict[str, Any], r: dict[str, Any]) -> str:
    out, checks = render_head("Forced-recheck experiment", config, r), render_checks(r, ARMS)
    if not r["seeds"]:
        return "\n".join([*out, *NO_SEED, *checks]) + "\n"
    out += ["", f"Arms, after a wrong first submit: {S} (told to run commands that check the final files from scratch), "
            f"{W} (told the files are not correct). A right first submit ends the episode.",
            "Brackets: 95% intervals, bootstrap over seeds; for a rate of 0% or 100% a one-sided bound that treats "
            "episodes as independent. The difference always uses the bootstrap: when both rates are 0% or 100% its "
            "interval has no width and says too much.",
            "", "## Repair rate among wrong first submits", *show_rates(r, "repair", ARMS, RATES),
            "", "## The one test", _test_line(r),
            "", "## Decision rules", *(f"- {k}: {v}" for k, v in decide(r)),
            "- One small model, one task with mostly one kind of mistake: no claim beyond that.",
            *render_episodes(r, ARMS, RATES),
            *render_model_errors(r, ARMS, RATES, "The test again", lambda more: [_test_line(more)]),
            *checks, *render_more_checks(r, ARMS)]
    return "\n".join(out) + "\n"


# -- the pilot --------------------------------------------------------------------------------------------------------
class Pilot(NamedTuple):
    """What the pilot may be read for."""

    planned: int
    scored: int
    right: int
    wrong: int
    sent: int
    ran: int


def read_pilot(config: dict[str, Any], recorded: list[dict[str, Any]]) -> Pilot:
    lines = [ln for ln in latest_lines(recorded) if ln["scored"]]
    firsts = [ln["first"]["reward"] == 1.0 for ln in lines if ln.get("first")]
    told = [ln for ln in lines if record(ln)["state"] == MESSAGE_SENT]
    return Pilot(config["seeds"] * config["attempts"], len(lines), sum(firsts), firsts.count(False), len(told),
                 sum(record(ln)["commands_after"] > 0 for ln in told))


def pilot_rule(p: Pilot, folders: int = 1) -> str:
    if p.sent < PILOT_MESSAGES:
        rule = (f"fewer than {PILOT_MESSAGES} messages sent: 24 more episodes on the same seeds" if folders == 1 else
                f"still fewer than {PILOT_MESSAGES} messages sent: stop and look")
    elif followed(p.ran, p.sent):
        rule = f"at least {FOLLOWED}% ran a command, with at least {PILOT_MESSAGES} messages sent: go on"
    else:
        rule = (f"below {FOLLOWED}%: one rewording and one more pilot; if this already was the reworded message, stop "
                "and report that")
    if p.scored < p.planned:
        return ("the pilot is incomplete, so no rule applies yet: resume it first. Only if the missing episodes were "
                f"already retried once: {rule}")
    return rule


def render_pilot(folders: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> str:
    p = Pilot(*map(sum, zip(*(read_pilot(*f) for f in folders))))
    off = [f"{config.get('run_id')}: {why}" for config, _lines in folders
           for why in da.off_design(config, PILOT_DESIGN)]
    share = f" ({100 * p.ran / p.sent:.1f}%)" if p.sent else ""
    return "\n".join([
        f"# Forced-recheck pilot: {', '.join(str(config.get('run_id')) for config, _lines in folders)}", "",
        *([f"**Not the designed pilot** ({'; '.join(off)}).", ""] if off else []),
        f"- Episodes: {p.scored} scored of {p.planned} planned",
        f"- First submits: {p.right} right, {p.wrong} wrong",
        f"- Messages sent: {p.sent}",
        f"- Ran a command after the message: {p.ran} of {p.sent}{share}",
        f"- Rule: {pilot_rule(p, len(folders))}"]) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    pilot = args[:1] == ["--pilot"]
    dirs = args[1:] if pilot else args
    if not dirs or (len(dirs) > 1 and not pilot) or any(d.startswith("-") for d in dirs):
        print("usage: recheck_analysis.py <run folder> | --pilot <run folder> [<run folder> ...]", file=sys.stderr)
        return 2
    try:
        if pilot:
            if len({os.path.realpath(d) for d in dirs}) != len(dirs):
                raise fa.AnalysisError("a pilot folder is named twice")
            folders = [fa.load(d, (S,)) for d in dirs]
            if any(c.get("feedback_arms") != folders[0][0].get("feedback_arms") for c, _lines in folders):
                raise fa.AnalysisError("these pilot folders did not send the same message")
            text = render_pilot(folders)
        else:
            config, lines = fa.load(dirs[0], ARMS)
            if config.get("seed_numbers") is not None:
                raise fa.AnalysisError("this run has a list of seeds; the analysis reads a run of consecutive ones")
            text = render(config, analyse(config, lines))
    except fa.AnalysisError as exc:
        print(f"recheck_analysis: error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
