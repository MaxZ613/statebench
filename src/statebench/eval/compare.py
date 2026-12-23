"""Paired comparison of two eval runs: ``python -m statebench.eval compare <run A> <run B> [--out DIR]``.

Host only, standard library. Episodes are paired by (task, seed, attempt); an episode unscored in either run is left
out (and counted). The difference is B minus A.

- **Refusals** (``CompareError``): different splits, different task lists, different grader versions for a task, a
  missing ``config.json``, no paired episode at all. Other setup differences (agent, model, effort, max_tokens,
  attempts, seed range) are allowed and listed at the head of the report, so a change can be told from a new setup.
- **Per task and overall:** the seeds that went fail to pass and pass to fail, the paired difference in the mean
  per-seed pass rate with a 95% interval (seed-level paired bootstrap of the per-seed differences: the 2,000
  resamples and fixed rng seed of ``stats.seed_bootstrap``), and an exact two-sided McNemar test (``stats.mcnemar_exact``)
  on the discordant pairs. When both runs have attempts = 1 the pairs are episodes; otherwise each seed's outcome is its
  majority over the paired attempts (more than half passed), and a seed with exactly half is left out of the test
  (listed as a tie).
- **Held-out runs** carry no checks, so only pass/fail per seed is used (the same code path).
- **Output:** ``compare.md`` and ``compare.json`` in ``--out`` (default: next to run B, ``compare-<A>-<B>``).
"""

from __future__ import annotations

import json
import os
from typing import Any

from statebench.eval import stats
from statebench.eval.run import (
    ConfigError,
    _pct,
    _write_json,
    config_block,
    latest_lines,
    read_episodes,
    render_config,
)

SETUP_FIELDS = ("agent", "model", "effort", "max_tokens", "attempts", "kind", "seeds", "first")


class CompareError(ConfigError):
    """Two runs that can't be compared (or a run folder that can't be read)."""


def load_run(run_dir: str) -> dict[str, Any]:
    path = os.path.join(run_dir, "config.json")
    if not os.path.exists(path):
        raise CompareError(f"no config.json in {run_dir}")
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    try:
        lines = latest_lines(read_episodes(run_dir))
    except ConfigError as exc:
        raise CompareError(str(exc)) from None
    name = cfg.get("run_id") or os.path.basename(os.path.normpath(run_dir))
    return {"dir": run_dir, "name": name, "config": config_block(cfg, lines), "lines": lines}


def check_comparable(a: dict[str, Any], b: dict[str, Any]) -> None:
    """Raise ``CompareError`` naming every reason the two runs can't be compared."""
    ca, cb = a["config"], b["config"]
    reasons = []
    if ca["split"] != cb["split"]:
        reasons.append(f"different splits: {ca['split']} vs {cb['split']}")
    if sorted(ca["tasks"]) != sorted(cb["tasks"]):
        reasons.append(f"different tasks: {', '.join(sorted(ca['tasks']))} vs {', '.join(sorted(cb['tasks']))}")
    else:
        for t in sorted(ca["tasks"]):
            va, vb = ca["grader_versions"].get(t), cb["grader_versions"].get(t)
            if va is None or vb is None:
                reasons.append(f"no grader version recorded for {t} in {'A' if va is None else 'B'}"
                               f"{' and B' if va is None and vb is None else ''}: can't tell if the grader changed")
            elif va != vb:
                reasons.append(f"different grader version for {t}: {va} vs {vb}")
    if reasons:
        raise CompareError("these runs can't be compared: " + "; ".join(reasons))


def _outcomes(lines: list[dict[str, Any]]) -> dict[tuple[str, int, int], bool | None]:
    """(task, seed, attempt) -> passed (True/False), or None for an unscored episode."""
    return {(ln["task"], ln["seed"], ln["attempt"]): ((ln.get("reward") == 1.0) if ln.get("scored") else None)
            for ln in lines}


def _majority(passes: int, n: int) -> bool | None:
    return True if 2 * passes > n else (False if 2 * passes < n else None)


def _group(per_seed: dict[tuple[str, int], list[tuple[bool, bool]]], by_episode: bool, with_task: bool,
           heldout: bool = False) -> dict[str, Any]:
    """The paired statistics of one group of seeds; ``per_seed[(task, seed)]`` lists (A passed, B passed) per attempt."""
    diffs, ra, rb = [], [], []
    f2p, p2f, ties = [], [], []
    both_pass = both_fail = 0
    moved = []

    def tag(key: tuple[str, int]) -> Any:
        return {"task": key[0], "seed": key[1]} if with_task else key[1]

    for key in sorted(per_seed):
        pairs = per_seed[key]
        n = len(pairs)
        pa, pb = sum(1 for x, _y in pairs if x), sum(1 for _x, y in pairs if y)
        ra.append(pa / n)
        rb.append(pb / n)
        diffs.append(pb / n - pa / n)
        if pa != pb and not by_episode:
            moved.append({**({"task": key[0]} if with_task else {}), "seed": key[1], "a": f"{pa}/{n}",
                          "b": f"{pb}/{n}"})
        if by_episode:  # attempts = 1 on both sides: one pair per seed
            oa, ob = pairs[0]
        else:
            oa, ob = _majority(pa, n), _majority(pb, n)
        if oa is None or ob is None:
            ties.append(tag(key))
        elif oa and ob:
            both_pass += 1
        elif not oa and not ob:
            both_fail += 1
        elif ob:
            f2p.append(tag(key))
        else:
            p2f.append(tag(key))
    ci = stats.seed_bootstrap(diffs)
    return {
        "seeds": len(per_seed), "pass_rate_a": sum(ra) / len(ra) if ra else None,
        "pass_rate_b": sum(rb) / len(rb) if rb else None,
        "difference": sum(diffs) / len(diffs) if diffs else None,
        "interval_95": list(ci) if ci is not None else None,
        "fail_to_pass": [] if heldout else f2p, "pass_to_fail": [] if heldout else p2f,
        "fail_to_pass_count": len(f2p), "pass_to_fail_count": len(p2f), "both_pass": both_pass, "both_fail": both_fail,
        # held-out: pass/fail per seed only (the fail->pass and pass->fail lists); no attempt counts, tie seeds
        "ties": [] if heldout else ties, "tie_count": len(ties), "moved": [] if heldout else moved,
        "mcnemar": {"fail_to_pass": len(f2p), "pass_to_fail": len(p2f), "p": stats.mcnemar_exact(len(p2f), len(f2p)),
                    "basis": "episodes" if by_episode else "per-seed majority"},
    }


def compare_runs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """The comparison of two loaded runs (``load_run``); raises ``CompareError`` if they can't be compared."""
    check_comparable(a, b)
    oa, ob = _outcomes(a["lines"]), _outcomes(b["lines"])
    keys = sorted(set(oa) | set(ob))
    paired = [k for k in keys if oa.get(k) is not None and ob.get(k) is not None]
    if not paired:
        raise CompareError("the runs have no episode in common that was scored in both")
    by_task: dict[str, dict[tuple[str, int], list[tuple[bool, bool]]]] = {}
    for task, seed, attempt in paired:
        by_task.setdefault(task, {}).setdefault((task, seed), []).append((oa[task, seed, attempt],
                                                                         ob[task, seed, attempt]))
    by_episode = (a["config"]["attempts"] <= 1 and b["config"]["attempts"] <= 1
                  and all(len(v) == 1 for t in by_task.values() for v in t.values()))
    heldout = a["config"]["split"] == "heldout"
    overall_seeds = {k: v for t in by_task.values() for k, v in t.items()}
    excluded = {"only_in_a": sum(1 for k in keys if k not in ob), "only_in_b": sum(1 for k in keys if k not in oa),
                "unscored_in_either": sum(1 for k in keys if k in oa and k in ob
                                          and (oa[k] is None or ob[k] is None))}
    setup_diff = {f: [a["config"][f], b["config"][f]] for f in SETUP_FIELDS if a["config"][f] != b["config"][f]}
    def shown(cf: dict[str, Any]) -> dict[str, Any]:  # held-out: not even the first seed number
        return {**cf, "first": None} if heldout else cf

    return {
        "run_a": {"name": a["name"], "config": shown(a["config"])},
        "run_b": {"name": b["name"], "config": shown(b["config"])},
        "setup_differences": setup_diff, "paired_episodes": len(paired), "excluded": excluded,
        "method": ("difference = B - A in the mean per-seed pass rate; interval: seed-level paired bootstrap of the "
                   f"per-seed differences ({stats.BOOTSTRAP_RESAMPLES} resamples, rng seed {stats.BOOTSTRAP_RNG_SEED}); "
                   "test: exact two-sided McNemar on the discordant pairs, "
                   + ("pairs are episodes (attempts = 1)" if by_episode else
                      "pairs are seeds by majority outcome over the paired attempts (a seed with exactly half "
                      "passing is a tie and left out)")),
        "tasks": {t: _group(by_task[t], by_episode, False, heldout) for t in sorted(by_task)},
        "overall": _group(overall_seeds, by_episode, True, heldout),
    }


def _seeds(items: list[Any]) -> str:
    if not items:
        return "-"
    return ", ".join(f"{i['task']}:{i['seed']}" if isinstance(i, dict) else str(i) for i in items)


def _signed(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:+.1f} pts"


def render_compare(c: dict[str, Any]) -> str:
    a, b = c["run_a"], c["run_b"]
    out = [f"# Compare {a['name']} (A) with {b['name']} (B)", "",
           "A: " + render_config(a["config"]), "B: " + render_config(b["config"]), ""]
    if c["setup_differences"]:
        out.append("Setup differs: " + "; ".join(f"{f} {x} -> {y}" for f, (x, y) in c["setup_differences"].items())
                   + ". A change in the results may come from any of these, not only from the thing you changed.")
    else:
        out.append("Same setup (agent, model, effort, max_tokens, attempts, seeds, grader versions).")
    ex = c["excluded"]
    out += [f"{c['paired_episodes']} paired episodes (left out: {ex['only_in_a']} only in A, {ex['only_in_b']} only "
            f"in B, {ex['unscored_in_either']} unscored in either).", "", "Difference = B - A. " + c["method"] + ".", "",
            "| task | seeds | A rate | B rate | difference | 95% interval | fail to pass | pass to fail | McNemar p |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, g in [*c["tasks"].items(), ("**all**", c["overall"])]:
        ci = g["interval_95"]
        ci_s = "-" if ci is None else f"{_signed(ci[0])} to {_signed(ci[1])}"
        m = g["mcnemar"]
        out.append(f"| {name} | {g['seeds']} | {_pct(g['pass_rate_a'])} | {_pct(g['pass_rate_b'])} | "
                   f"{_signed(g['difference'])} | {ci_s} | {m['fail_to_pass']} | {m['pass_to_fail']} | {m['p']:.4g} |")
    out.append("")
    for name, g in c["tasks"].items():
        held = a["config"]["split"] == "heldout"
        f2p = f"{g['fail_to_pass_count']} (held-out: counts only)" if held else f"seeds {_seeds(g['fail_to_pass'])}"
        p2f = str(g["pass_to_fail_count"]) if held else f"seeds {_seeds(g['pass_to_fail'])}"
        out += [f"- {name}: fail to pass: {f2p}; pass to fail: {p2f}; both pass {g['both_pass']}, both fail {g['both_fail']}"
                + (f"; ties (left out of the test): "
                   f"{('seeds ' + _seeds(g['ties'])) if g['ties'] else g['tie_count']}" if g["tie_count"] else "")
                + (("; rate changed: " + ", ".join(f"seed {m['seed']} {m['a']} -> {m['b']}" for m in g["moved"]))
                   if g["moved"] else "")]
    out.append("")
    out.append("The **all** row pools the seeds of every task (between-task differences count as spread).")
    return "\n".join(out) + "\n"


def default_out_dir(a_dir: str, b_dir: str) -> str:
    a, b = (os.path.basename(os.path.normpath(d)) for d in (a_dir, b_dir))
    return os.path.join(os.path.dirname(os.path.abspath(os.path.normpath(b_dir))), f"compare-{a}-{b}")


def write_compare(c: dict[str, Any], out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    jpath, mpath = os.path.join(out_dir, "compare.json"), os.path.join(out_dir, "compare.md")
    _write_json(jpath, c)
    with open(mpath, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(render_compare(c))
    return jpath, mpath


def run_compare(a_dir: str, b_dir: str, out_dir: str | None = None) -> tuple[dict[str, Any], str]:
    """Load, compare and write; returns the comparison and the folder it was written to."""
    c = compare_runs(load_run(a_dir), load_run(b_dir))
    out = out_dir or default_out_dir(a_dir, b_dir)
    write_compare(c, out)
    return c, out
