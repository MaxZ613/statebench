"""Statistics for eval runs (``docs/architecture.md``, "Evaluation (stage 5)", Summary). Host only, standard library.

- ``wilson(passes, n)``: the 95% Wilson score interval of a pass rate (used when every seed ran once).
- ``seed_bootstrap(per_seed_rates)``: the 95% percentile interval of the mean per-seed pass rate, resampling seeds
  with replacement (2,000 resamples, fixed rng seed: reproducible). Used when seeds ran more than once, because
  attempts of one seed are not independent.
- ``pass_at_k`` / ``pass_hat_k``: the unbiased estimators ``1 - C(n-c,k)/C(n,k)`` and ``C(c,k)/C(n,k)`` for one seed
  with ``n`` scored attempts and ``c`` passes; ``averaged`` takes the mean over seeds with at least ``k`` attempts.
- ``noise(outcomes)``: the flip rate (share of seeds with mixed outcomes over repeats) and the spread of the pass
  rate between repeats.
- ``flaky(per_seed)``: seeds with mixed outcomes across attempts; ``headroom(interval)``: ceiling / floor of a
  pass rate; ``detectable_difference(...)``: the smallest pass-rate difference a second run of the same size could
  show outside the noise.
- ``mcnemar_exact(b, c)``: the exact two-sided McNemar p-value on discordant pairs (used by ``eval.compare``).
- ``summarize(lines, attempts)``: the summary of one run's episode lines (per task and overall).
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

Z95 = 1.959963984540054  # the 0.975 quantile of the standard normal
BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_RNG_SEED = 20261215


def wilson(passes: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """95% Wilson score interval for ``passes`` out of ``n``; None when ``n == 0``."""
    if n < 0 or not 0 <= passes <= n:
        raise ValueError(f"need 0 <= passes <= n, got {passes}/{n}")
    if n == 0:
        return None
    p = passes / n
    z2 = z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    lo = 0.0 if passes == 0 else max(0.0, centre - half)  # exact at the ends (the formula gives 1 - 1e-16)
    hi = 1.0 if passes == n else min(1.0, centre + half)
    return lo, hi


def seed_bootstrap(rates: Sequence[float], *, resamples: int = BOOTSTRAP_RESAMPLES,
                   rng_seed: int = BOOTSTRAP_RNG_SEED) -> tuple[float, float] | None:
    """95% percentile interval of the mean of ``rates`` (one per seed), resampling seeds; None for no seeds.

    The interval is the 2.5th and 97.5th percentiles of the sorted resample means, taken at indexes
    ``floor(0.025 * B)`` and ``ceil(0.975 * B) - 1``.
    """
    if not rates:
        return None
    rng = random.Random(rng_seed)
    n = len(rates)
    means = sorted(sum(rates[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return means[math.floor(0.025 * resamples)], means[math.ceil(0.975 * resamples) - 1]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of ``k`` attempts drawn without replacement from ``n`` (``c`` passing) passes."""
    _check_nck(n, c, k)
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that all ``k`` attempts drawn without replacement from ``n`` (``c`` passing) pass."""
    _check_nck(n, c, k)
    return math.comb(c, k) / math.comb(n, k)


def _check_nck(n: int, c: int, k: int) -> None:
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n} c={c} k={k}")


def averaged(per_seed: Iterable[tuple[int, int]], k: int, fn) -> tuple[float | None, int]:
    """Mean of ``fn(n, c, k)`` over seeds with ``n >= k`` scored attempts, and how many seeds that was."""
    vals = [fn(n, c, k) for n, c in per_seed if n >= k]
    return (sum(vals) / len(vals) if vals else None), len(vals)


def noise(outcomes: dict[Any, list[bool | None]]) -> dict[str, Any]:
    """``outcomes[seed][r]`` is repeat ``r``'s pass (True/False) or None when it was not scored.

    Flip rate: among seeds with at least two scored repeats, the share whose outcomes are not all the same. Spread:
    for each repeat index, the pass rate over the seeds scored in that repeat; reported as min, max, range and the
    sample standard deviation.
    """
    judged = [[o for o in rs if o is not None] for rs in outcomes.values()]
    judged = [rs for rs in judged if len(rs) >= 2]
    flips = sum(1 for rs in judged if len(set(rs)) > 1)
    repeats = max((len(rs) for rs in outcomes.values()), default=0)
    rates = []
    for r in range(repeats):
        got = [rs[r] for rs in outcomes.values() if r < len(rs) and rs[r] is not None]
        if got:
            rates.append(sum(got) / len(got))
    return {
        "seeds_judged": len(judged),
        "flipped_seeds": flips,
        "flip_rate": flips / len(judged) if judged else None,
        "repeat_pass_rates": rates,
        "spread": {
            "min": min(rates) if rates else None,
            "max": max(rates) if rates else None,
            "range": (max(rates) - min(rates)) if rates else None,
            "stdev": statistics.stdev(rates) if len(rates) >= 2 else None,
        },
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for ``b`` and ``c`` discordant pairs (one each way): twice the binomial
    (n = b + c, p = 1/2) lower tail at min(b, c), capped at 1; 1.0 with no discordant pair."""
    if b < 0 or c < 0:
        raise ValueError(f"need b, c >= 0, got {b}, {c}")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def flaky(per_seed: dict[tuple[str, int], list[bool]], *, list_seeds: bool = True) -> dict[str, Any]:
    """Seeds with mixed outcomes across attempts, among seeds with at least two scored attempts.

    ``mixed_seeds`` lists them as ``{task, seed, passes, n, label}`` (label ``2/3``); it is None when ``list_seeds`` is
    False (held-out runs: counts only, so which held-out seeds are hard never reaches a tuning decision).
    """
    judged = {k: v for k, v in per_seed.items() if len(v) >= 2}
    always_p = sum(1 for v in judged.values() if all(v))
    always_f = sum(1 for v in judged.values() if not any(v))
    mixed = sorted((k, v) for k, v in judged.items() if any(v) and not all(v))
    return {
        "seeds_judged": len(judged), "always_passed": always_p, "always_failed": always_f, "mixed": len(mixed),
        "mixed_seeds": ([{"task": k[0], "seed": k[1], "passes": sum(v), "n": len(v), "label": f"{sum(v)}/{len(v)}"}
                         for k, v in mixed] if list_seeds else None),
    }


def headroom(interval: Sequence[float] | None) -> dict[str, Any]:
    """Whether a pass rate's 95% interval reaches 100% (ceiling) or 0% (floor); both: nothing can be told."""
    if interval is None:
        return {"status": None, "message": None}
    lo, hi = interval
    top, bottom = hi >= 1.0, lo <= 0.0
    if top and bottom:
        return {"status": "uninformative", "message": "the 95% interval spans 0% to 100%: too little data to say "
                "anything about a gain or a loss"}
    if top:
        return {"status": "ceiling", "message": "at the ceiling for this agent: the 95% interval reaches 100%, so "
                "this can't show a gain"}
    if bottom:
        return {"status": "floor", "message": "at the floor for this agent: the 95% interval reaches 0%, so this "
                "can't show a loss"}
    return {"status": None, "message": None}


def detectable_difference(per_seed_rates: Sequence[float], scored: int, attempts: int) -> dict[str, Any] | None:
    """The smallest pass-rate difference that a second run of the same size would need to show to be outside the
    noise at 95%: ``1.96 x sqrt(2) x SE`` (two independent runs of this size; a paired comparison is more sensitive).

    attempts = 1: ``SE = sqrt(p(1-p)/n)`` at the observed rate over ``n`` scored episodes, ``p`` taken as 0.5 when the
    rate is 0 or 1. attempts > 1: ``SE = sd / sqrt(S)``, ``sd`` the sample standard deviation of the per-seed pass
    rates over ``S`` seeds (the run's own seed-level variance; 0.5, the largest possible, when it is 0, flagged
    ``floored``). None when there is too little data (no episodes; with attempts > 1, fewer than two seeds).
    """
    floored = False
    if attempts <= 1:
        n = scored
        if n < 1:
            return None
        p = sum(per_seed_rates) / len(per_seed_rates) if per_seed_rates else 0.0
        if p in (0.0, 1.0):
            p, floored = 0.5, True
        se = math.sqrt(p * (1 - p) / n)
        method = (f"binomial at the observed rate p = {p:.3g}{' (floored: the rate is 0 or 1)' if floored else ''}, "
                  f"n = {n} episodes: 1.96 x sqrt(2) x sqrt(p(1-p)/n)")
    else:
        n = len(per_seed_rates)
        if n < 2:
            return None
        sd = statistics.stdev(per_seed_rates)
        if sd == 0:
            sd, floored = 0.5, True
        se = sd / math.sqrt(n)
        method = (f"seed-level: sd of the per-seed pass rates{' (floored to 0.5: it is 0)' if floored else ''} over "
                  f"S = {n} seeds: 1.96 x sqrt(2) x sd/sqrt(S)")
    return {"value": Z95 * math.sqrt(2) * se, "n": n, "floored": floored, "method": method}


def _num(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"total": 0, "mean": None}
    return {"total": round(sum(values), 6), "mean": round(sum(values) / len(values), 6)}


def _group(lines: list[dict[str, Any]], attempts: int, heldout: bool = False) -> dict[str, Any]:
    scored = [ln for ln in lines if ln.get("scored")]
    passes = sum(1 for ln in scored if ln.get("reward") == 1.0)
    per_seed: dict[tuple[str, int], list[bool]] = {}
    for ln in scored:
        per_seed.setdefault((ln["task"], ln["seed"]), []).append(ln.get("reward") == 1.0)
    nc = [(len(v), sum(v)) for v in per_seed.values()]
    if attempts <= 1:
        ci = wilson(passes, len(scored))
        method = "wilson (episodes)"
    else:
        ci = seed_bootstrap([c / n for n, c in nc])
        method = f"seed bootstrap ({BOOTSTRAP_RESAMPLES} resamples, rng seed {BOOTSTRAP_RNG_SEED})"
    if attempts <= 1:
        rate = passes / len(scored) if scored else None
    else:  # the mean per-seed pass rate: what the bootstrap interval is about
        rate = sum(c / n for n, c in nc) / len(nc) if nc else None
    at_k, hat_k = {}, {}
    for k in range(1, attempts + 1):
        v, used = averaged(nc, k, pass_at_k)
        at_k[str(k)] = {"value": v, "seeds": used}
        v, used = averaged(nc, k, pass_hat_k)
        hat_k[str(k)] = {"value": v, "seeds": used}
    usage = Counter()
    for ln in lines:
        usage.update({k: v for k, v in (ln.get("usage") or {}).items() if isinstance(v, int)})
    seed_rates = [c / n for n, c in nc]
    return {
        "episodes": len(lines),
        "scored": len(scored),
        "unscored": len(lines) - len(scored),
        "passes": passes,
        "pass_rate": rate,
        "interval_95": list(ci) if ci is not None else None,
        "interval_method": method,
        "headroom": headroom(ci),
        "detectable_difference": detectable_difference(seed_rates, len(scored), attempts),
        "flaky": flaky(per_seed, list_seeds=not heldout) if attempts > 1 else None,
        "pass_at_k": at_k,
        "pass_hat_k": hat_k,
        "categories": dict(sorted(Counter(ln.get("category", "?") for ln in lines).items())),
        "steps": _num([ln.get("steps", 0) for ln in lines]),
        "env_s": _num([ln.get("env_s", 0.0) for ln in lines]),
        "agent_s": _num([ln.get("agent_s", 0.0) for ln in lines]),
        "usage": dict(sorted(usage.items())),
        "cost_usd": round(sum(ln.get("cost_usd", 0.0) or 0.0 for ln in lines), 6),
    }


def summarize(lines: list[dict[str, Any]], attempts: int) -> dict[str, Any]:
    """Per task and overall, over scored episodes only (unscored episodes are counted beside the rate)."""
    tasks = sorted({ln["task"] for ln in lines})
    heldout = any(ln.get("split") == "heldout" for ln in lines)
    return {
        "attempts": attempts,
        "overall": _group(lines, attempts, heldout),
        "tasks": {t: _group([ln for ln in lines if ln["task"] == t], attempts, heldout) for t in tasks},
    }


def noise_report(lines: list[dict[str, Any]], repeats: int) -> dict[str, Any]:
    """The noise report of a run whose attempts are repeats: overall and per task."""
    def outcomes(subset: list[dict[str, Any]]) -> dict[Any, list[bool | None]]:
        out: dict[Any, list[bool | None]] = {}
        for ln in subset:
            rs = out.setdefault((ln["task"], ln["seed"]), [None] * repeats)
            if 0 <= ln["attempt"] < repeats:
                rs[ln["attempt"]] = (ln.get("reward") == 1.0) if ln.get("scored") else None
        return out

    tasks = sorted({ln["task"] for ln in lines})
    return {"repeats": repeats, "overall": noise(outcomes(lines)),
            "tasks": {t: noise(outcomes([ln for ln in lines if ln["task"] == t])) for t in tasks}}
