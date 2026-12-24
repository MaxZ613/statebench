"""Power of the visible-mistakes experiment (design: visible-experiment-design.md). Standard library; under a minute.

40 seeds x 3 attempts per arm, no seed effect (the recorded data show almost none), exact within-seed permutation test
(hypergeometric, seeds convolved), two-sided. Holm over three is bounded: ``first`` is the level of the smallest p
(5%/3), ``last`` that of the largest (5%).
"""
import random
from fractions import Fraction
from functools import lru_cache
from math import comb

SEEDS, K, REPS = 40, 3, 1500


@lru_cache(None)
def null_counts(per_total: tuple[int, ...]) -> list[float]:
    """Distribution of the first arm's passes given how many seeds have each total of passes (0..6)."""
    dist = [Fraction(1)]
    for total, n in enumerate(per_total):
        h = [Fraction(comb(K, x) * comb(K, total - x), comb(2 * K, total)) if 0 <= total - x <= K else Fraction(0)
             for x in range(K + 1)]
        for _ in range(n):
            new = [0.0] * (len(dist) + K)
            for i, a in enumerate(dist):
                for j, b in enumerate(h):
                    new[i + j] += float(a) * float(b)
            dist = new
    return dist


def p_value(a: list[int], b: list[int]) -> float:
    totals = [x + y for x, y in zip(a, b)]
    dist = null_counts(tuple(totals.count(t) for t in range(2 * K + 1)))
    centre = sum(totals) / 2
    far = abs(sum(a) - centre) - 1e-9
    return sum(p for i, p in enumerate(dist) if abs(i - centre) >= far)


def main() -> None:
    rng = random.Random(1)
    draw = lambda p: [sum(rng.random() < p for _ in range(K)) for _ in range(SEEDS)]  # noqa: E731
    print("base  other  first(1.67%)  last(5%)")
    for base in (0.60, 0.67):
        for other in (base, 0.75, 0.80, 0.85, 0.90):
            ps = [p_value(draw(other), draw(base)) for _ in range(REPS)]
            print(f"{base:.2f}  {other:.2f}   {sum(p <= 0.05 / 3 for p in ps) / REPS:.2f}          "
                  f"{sum(p <= 0.05 for p in ps) / REPS:.2f}")


if __name__ == "__main__":
    main()
