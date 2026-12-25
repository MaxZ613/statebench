"""Power of the forced-recheck experiment, with the analysis' own exact test and a bootstrap interval over seeds.
Usage, one setting per process, from the repo root: python docs/research/recheck-power.py SEEDS ATTEMPTS RATE_A RATE_B
Made-up parts: 33% of first submits are wrong (32% in the double-check run); rates vary between seeds (logit-normal, 0.8)."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import double_check_analysis as dc  # noqa: E402

RND, SD, WRONG, SIMS, BOOT = random.Random(5), 0.8, 0.33, 400, 300


def logistic(x):
    return 1 / (1 + math.exp(-x))


def intercept(p):
    """The logit whose average rate over seeds is p."""
    zs, lo, hi = [RND.gauss(0, SD) for _ in range(2000)], -9, 9
    for _ in range(25):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(logistic(mid + z) for z in zs) / len(zs) < p else (lo, mid)
    return lo


def hits(n, p):
    return sum(RND.random() < p for _ in range(n))


seeds, attempts, a, b = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
f, ia, ib = intercept(WRONG), intercept(a), intercept(b)
clear = close = 0
for _ in range(SIMS):
    groups = []
    for _ in range(seeds):
        zf, zr = RND.gauss(0, SD), RND.gauss(0, SD)
        na, nb = (hits(attempts, logistic(f + zf)) for _ in range(2))
        groups.append(dc.Group(na, hits(na, logistic(ia + zr)), nb, hits(nb, logistic(ib + zr))))
    clear += dc.exact_test(groups).p <= 0.05
    gaps = []
    for _ in range(BOOT):
        g = RND.choices(groups, k=seeds)
        gaps.append(sum(x.ka for x in g) / sum(x.na for x in g) - sum(x.kb for x in g) / sum(x.nb for x in g))
    gaps.sort()
    close += -0.15 < gaps[int(0.025 * BOOT)] and gaps[int(0.975 * BOOT) - 1] < 0.15
print(f"{seeds} x {attempts}, {a:.2f} against {b:.2f}: clear {clear / SIMS:.2f}, interval inside +/-15 points {close / SIMS:.2f}")
