"""GRPO group advantages from real eval runs.

GRPO samples a group of attempts at the same prompt and scores each against its own group: ``A = (r - mean) / (std +
eps)``. A group whose attempts all got the same reward has every ``A == 0``, so it adds no gradient. This module
groups episode lines by (run, task, grader_version, seed) and reports how many groups carry signal.

Choices: a run that was resumed may hold two lines for one attempt;
the last line wins (as the eval summary does). Only ``scored`` episodes count; ``heldout`` lines are skipped and
counted, never read for rewards. All-pass / all-fail need 2+ attempts;
a one-attempt group is counted as "single". ``std`` is the population std. A group "has signal" when its rewards are not all
equal (an exact test, so float rounding in the mean can't invent signal); equal rewards get mean = that reward, std = 0
and advantage exactly 0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

DEFAULT_EPS = 1e-6


def load_episodes(run_dirs: list[Path]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read episode lines. Returns (kept scored non-held-out episodes, counts of what was left out).

    A directory without ``episodes.jsonl`` is treated as a folder of runs (its subfolders that have one).
    """
    files: list[tuple[str, Path]] = []
    for d in run_dirs:
        d = Path(d)
        if (d / "episodes.jsonl").is_file():
            files.append((d.name, d / "episodes.jsonl"))
        elif d.is_dir():
            subs = sorted(s for s in d.iterdir() if (s / "episodes.jsonl").is_file())
            files.extend((s.name, s / "episodes.jsonl") for s in subs)
        else:
            raise FileNotFoundError(f"no such run folder: {d}")
    if not files:
        raise FileNotFoundError("no episodes.jsonl found in the given folders")
    skipped = {"heldout": 0, "unscored": 0, "superseded": 0, "malformed": 0}
    kept: list[dict[str, Any]] = []
    seen_runs: set[str] = set()
    for name, path in files:
        if str(path.resolve()) in seen_runs:
            continue
        seen_runs.add(str(path.resolve()))
        last: dict[tuple, dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ep = json.loads(line)
                if ep.get("split") == "heldout":  # counted, never read further
                    skipped["heldout"] += 1
                    continue
                key = (ep["task"], ep["seed"], ep["attempt"])
                ep["scored"], ep["split"]  # noqa: B018  (presence check)
                if ep["scored"] and ep.get("reward") is not None:
                    ep["grader_version"]  # noqa: B018
                    if not math.isfinite(float(ep["reward"])):
                        raise ValueError("non-finite reward")
            except (ValueError, KeyError, TypeError, AttributeError):
                skipped["malformed"] += 1
                continue
            if key in last:
                skipped["superseded"] += 1
            last[key] = ep
        for ep in last.values():
            if not ep["scored"] or ep.get("reward") is None:
                skipped["unscored"] += 1
            else:
                ep = dict(ep)
                ep["_run"] = name  # the folder name: two folders never merge, even with one run_id
                kept.append(ep)
    return kept, skipped


def group_advantages(rewards: list[float], eps: float = DEFAULT_EPS) -> dict[str, Any]:
    """Mean, population std, and both advantage variants for one group, in the order given."""
    n = len(rewards)
    if n == 0:
        raise ValueError("empty group")
    if min(rewards) == max(rewards):  # exact: no signal, advantages exactly zero
        mean, std = rewards[0], 0.0
    else:
        mean = math.fsum(rewards) / n
        std = math.sqrt(math.fsum((r - mean) ** 2 for r in rewards) / n)
    return {
        "n": n, "mean": mean, "std": std, "signal": std > 0,
        "advantages": [(r - mean) / (std + eps) for r in rewards],
        "centered": [r - mean for r in rewards],
    }


def build_groups(episodes: list[dict[str, Any]], eps: float = DEFAULT_EPS) -> list[dict[str, Any]]:
    """Group by (run, task, grader_version, seed); attempts sorted by attempt number. Deterministic order."""
    by: dict[tuple, list[dict[str, Any]]] = {}
    for ep in episodes:
        by.setdefault((ep["_run"], ep["task"], ep["grader_version"], ep["seed"]), []).append(ep)
    groups = []
    for key in sorted(by, key=lambda k: (k[1], k[2], k[0], k[3])):
        eps_ = sorted(by[key], key=lambda e: e["attempt"])
        rewards = [float(e["reward"]) for e in eps_]
        g = group_advantages(rewards, eps)
        g.update({
            "run": key[0], "task": key[1], "grader_version": key[2], "seed": key[3],
            "attempts": [e["attempt"] for e in eps_], "rewards": rewards,
            "categories": [e.get("category") for e in eps_],
            "all_pass": len(rewards) > 1 and min(rewards) == 1.0 and max(rewards) == 1.0,
            "all_fail": len(rewards) > 1 and min(rewards) == 0.0 and max(rewards) == 0.0,
        })
        groups.append(g)
    return groups


def per_task(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (task, grader_version). Pass rate = mean reward over attempts (rewards are 0/1 today)."""
    rows: dict[tuple, dict[str, Any]] = {}
    for g in groups:
        r = rows.setdefault((g["task"], g["grader_version"]), {
            "task": g["task"], "grader_version": g["grader_version"], "groups": 0, "with_signal": 0, "all_pass": 0,
            "all_fail": 0, "single_attempt": 0, "attempts": 0, "_reward_sum": 0.0})
        r["groups"] += 1
        r["with_signal"] += g["signal"]
        r["all_pass"] += g["all_pass"]
        r["all_fail"] += g["all_fail"]
        r["single_attempt"] += g["n"] == 1
        r["attempts"] += g["n"]
        r["_reward_sum"] += math.fsum(g["rewards"])
    out = []
    for key in sorted(rows):
        r = rows[key]
        s = r.pop("_reward_sum")
        r["signal_share"] = r["with_signal"] / r["groups"]
        r["pass_rate"] = s / r["attempts"]
        out.append(r)
    return out


def _words(g: dict[str, Any]) -> str:
    head = (f"{g['task']} seed {g['seed']} ({g['grader_version']}, run {g['run']}): "
            f"{g['n']} attempts, rewards {_fmt_list(g['rewards'])}, mean {g['mean']:.3f}, std {g['std']:.3f}.")
    if g["n"] == 1:
        return head + " A single attempt has nothing to compare with: its advantage is 0, no gradient."
    if g["signal"]:
        up = [a for a, x in zip(g["attempts"], g["advantages"]) if x > 0]
        down = [a for a, x in zip(g["attempts"], g["advantages"]) if x < 0]
        parts = [f"attempt {a} gets {x:+.2f}" for a, x in zip(g["attempts"], g["advantages"])]
        return (head + f" Pushed up: attempts {up} (better than this group's average). Pushed down: attempts {down} "
                f"(worse than average). Advantages: {', '.join(parts)}.")
    why = "passed" if g["all_pass"] else "failed" if g["all_fail"] else "got the same reward"
    return (head + f" Every attempt {why}, so each is exactly as good as the group average: all advantages are 0 and "
            f"the group adds no gradient (nothing to prefer, up or down).")


def _fmt_list(xs: list[float]) -> str:
    return "[" + ", ".join(f"{x:g}" for x in xs) + "]"


def pick_examples(groups: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Up to ``k`` mixed groups (first in sorted order), plus (extra) one all-pass and one all-fail group if present."""
    if k <= 0:
        return []
    ex = [g for g in groups if g["signal"]][:k]
    for pred in (lambda g: g["all_pass"], lambda g: g["all_fail"]):
        ex.extend([g for g in groups if pred(g)][:1])
    return ex


def analyse(run_dirs: list[Path], eps: float = DEFAULT_EPS, examples: int = 3) -> dict[str, Any]:
    episodes, skipped = load_episodes(run_dirs)
    groups = build_groups(episodes, eps)
    tasks = per_task(groups)
    total = {
        "groups": len(groups), "with_signal": sum(g["signal"] for g in groups),
        "all_pass": sum(g["all_pass"] for g in groups), "all_fail": sum(g["all_fail"] for g in groups),
        "single_attempt": sum(g["n"] == 1 for g in groups), "attempts": sum(g["n"] for g in groups),
    }
    total["signal_share"] = total["with_signal"] / total["groups"] if total["groups"] else 0.0
    ex = pick_examples(groups, examples)
    return {
        "eps": eps, "runs": sorted({g["run"] for g in groups}), "skipped": skipped, "tasks": tasks, "total": total,
        "examples": [{**g, "explanation": _words(g)} for g in ex],
        "groups": groups,
    }


def to_markdown(res: dict[str, Any]) -> str:
    sk = res["skipped"]
    lines = [
        "# GRPO advantage analysis", "",
        f"Runs: {len(res['runs'])}. eps = {res['eps']:g}. Left out: {sk['heldout']} held-out, {sk['unscored']} "
        f"unscored, {sk['superseded']} superseded by a later line (resume), {sk['malformed']} malformed.", "",
        "| task | grader | groups | with signal | share | all-pass | all-fail | single | attempts | mean reward |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res["tasks"]:
        lines.append(f"| {r['task']} | {r['grader_version']} | {r['groups']} | {r['with_signal']} | "
                     f"{r['signal_share']:.1%} | {r['all_pass']} | {r['all_fail']} | {r['single_attempt']} | "
                     f"{r['attempts']} | {r['pass_rate']:.1%} |")
    t = res["total"]
    lines.append(f"| **all** | | {t['groups']} | {t['with_signal']} | {t['signal_share']:.1%} | {t['all_pass']} | "
                 f"{t['all_fail']} | {t['single_attempt']} | {t['attempts']} | |")
    if res["examples"]:
        lines += ["", "## Example groups", ""]
        lines += [f"- {e['explanation']}" for e in res["examples"]]
    return "\n".join(lines) + "\n"


def to_json(res: dict[str, Any], with_groups: bool = True) -> str:
    out = dict(res)
    if not with_groups:
        out.pop("groups")
    return json.dumps(out, indent=2, sort_keys=True) + "\n"
