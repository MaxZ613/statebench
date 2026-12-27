"""Power of the specific-check experiment: the exact within-seed test, Holm over two tests.
Usage, from the repo root: python docs/research/specific-check-power.py SEEDS ATTEMPTS GENERAL SPECIFIC NAMED
Made-up parts: 36% of first submits are wrong (175 of 480 in recheck-full); rates vary between seeds (logit-normal, 0.8)."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import double_check_analysis as dc  # noqa: E402

RND, SD, WRONG, SIMS = random.Random(5), 0.8, 0.36, 1000


def logistic(x):
    return 1 / (1 + math.exp(-x))


def intercept(p):
    """The logit whose average rate over seeds is p."""
    zs, lo, hi = [RND.gauss(0, SD) for _ in range(4000)], -12, 9
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(logistic(mid + z) for z in zs) / len(zs) < p else (lo, mid)
    return lo


def hits(n, p):
    return sum(RND.random() < p for _ in range(n))


seeds, attempts = int(sys.argv[1]), int(sys.argv[2])
rates = [float(x) for x in sys.argv[3:6]]
wrong, arms = intercept(WRONG), [intercept(r) for r in rates]
one = two = 0
for _ in range(SIMS):
    data = []
    for _ in range(seeds):
        zf, zr = RND.gauss(0, SD), RND.gauss(0, SD)
        n = [hits(attempts, logistic(wrong + zf)) for _ in arms]
        data.append([(m, hits(m, logistic(a + zr))) for m, a in zip(n, arms)])
    p1 = dc.exact_test([dc.Group(*s[1], *s[0]) for s in data]).p  # specific against general
    p2 = dc.exact_test([dc.Group(*s[2], *s[1]) for s in data]).p  # named against specific
    first = min(p1, p2) <= 0.025
    one += first and p1 <= (0.025 if p1 <= p2 else 0.05)
    two += first and p2 <= (0.025 if p2 < p1 else 0.05)
print(f"{seeds} x {attempts}, general {rates[0]:.2f}, specific {rates[1]:.2f}, named {rates[2]:.2f}: "
      f"specific v general clear {one / SIMS:.2f}, named v specific clear {two / SIMS:.2f}")
