"""Seed splits and variant choice (``docs/architecture.md``, "Seed ranges").

Standard library only: this module ships into the grader container.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

SEED_MIN = 0
SEED_MAX = 999_999

# (split, first seed, last seed), inclusive.
SPLITS: tuple[tuple[str, int, int], ...] = (
    ("dev", 0, 9_999),
    ("train", 10_000, 899_999),
    ("heldout", 900_000, 999_999),
)
SPLIT_NAMES = tuple(name for name, _, _ in SPLITS)


class SeedRangeError(ValueError):
    """A seed outside 0 - 999,999, or not an integer."""


def _check_seed(seed: object) -> int:
    # bool is an int subclass; True is not a seed.
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SeedRangeError(f"seed must be an int, got {type(seed).__name__}")
    if not SEED_MIN <= seed <= SEED_MAX:
        raise SeedRangeError(f"seed {seed} is outside {SEED_MIN} - {SEED_MAX}")
    return seed


def split_for_seed(seed: int) -> str:
    """Return ``"dev"``, ``"train"`` or ``"heldout"`` for a seed; raise ``SeedRangeError`` outside 0 - 999,999."""
    _check_seed(seed)
    for name, lo, hi in SPLITS:
        if lo <= seed <= hi:
            return name
    raise AssertionError("unreachable: SPLITS covers the whole seed range")


def stable_index(task: str, seed: int, n: int) -> int:
    """``sha256(task, seed) % n``; the same in every process (never Python's ``hash()``).

    Encoding (part of the contract, changing it reshuffles every variant): UTF-8 of ``f"{task}\\x00{seed}"`` with the
    seed in decimal; the digest is read as a big-endian unsigned integer.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    digest = hashlib.sha256(f"{task}\x00{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest, "big") % n


def variants_for_split(split: str, variants: Sequence[str], heldout_variants: Sequence[str]) -> tuple[str, ...]:
    """The variant pool a split draws from, in the task's declared order."""
    variants = tuple(variants)
    heldout = tuple(heldout_variants)
    if not variants:
        raise ValueError("a task needs at least one variant")
    if len(set(variants)) != len(variants):
        raise ValueError("variant ids must be unique")
    unknown = [v for v in heldout if v not in variants]
    if unknown:
        raise ValueError(f"held-out variants not in VARIANTS: {unknown}")
    if split == "heldout":
        return variants
    if split not in SPLIT_NAMES:
        raise ValueError(f"unknown split {split!r}")
    pool = tuple(v for v in variants if v not in heldout)
    if not pool:
        raise ValueError("every variant is held out; dev and train would have none")
    return pool


def variant_for(task: str, seed: int, variants: Sequence[str], heldout_variants: Sequence[str]) -> str:
    """``VARIANTS_FOR_SPLIT[sha256(task, seed) % n]`` for the seed's split."""
    split = split_for_seed(seed)
    pool = variants_for_split(split, variants, heldout_variants)
    return pool[stable_index(task, seed, len(pool))]
