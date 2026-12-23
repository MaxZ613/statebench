import json
import os
import subprocess
import sys

import pytest

from statebench.core.seeds import SeedRangeError, split_for_seed, stable_index, variant_for, variants_for_split
from tests.core._helpers import SRC

VARIANTS = ("alpha", "beta", "gamma", "delta", "omega")
HELDOUT = ("omega",)


@pytest.mark.parametrize("seed,split", [
    (0, "dev"), (9_999, "dev"),
    (10_000, "train"), (899_999, "train"),
    (900_000, "heldout"), (999_999, "heldout"),
])
def test_range_boundaries(seed, split):
    assert split_for_seed(seed) == split


@pytest.mark.parametrize("seed", [-1, 1_000_000, 10**12, 1.0, "5", None, True])
def test_out_of_range_or_wrong_type_is_an_error(seed):
    with pytest.raises(SeedRangeError):
        split_for_seed(seed)
    with pytest.raises(SeedRangeError):
        variant_for("t", seed, VARIANTS, HELDOUT)


def test_heldout_variant_never_in_dev_or_train():
    seen = set()
    for seed in list(range(0, 10_000)) + list(range(10_000, 900_000, 97)):
        v = variant_for("some_task", seed, VARIANTS, HELDOUT)
        assert v not in HELDOUT
        seen.add(v)
    assert seen == set(VARIANTS) - set(HELDOUT)


def test_heldout_split_covers_every_variant():
    seen = {variant_for("some_task", s, VARIANTS, HELDOUT) for s in range(900_000, 902_000)}
    assert seen == set(VARIANTS)


def test_pool_validation():
    with pytest.raises(ValueError):
        variants_for_split("dev", (), ())
    with pytest.raises(ValueError):
        variants_for_split("dev", ("a", "a"), ())
    with pytest.raises(ValueError):
        variants_for_split("dev", ("a",), ("b",))
    with pytest.raises(ValueError):  # all held out: dev/train would be empty
        variants_for_split("train", ("a",), ("a",))
    assert variants_for_split("heldout", ("a",), ("a",)) == ("a",)
    assert variants_for_split("dev", VARIANTS, HELDOUT) == VARIANTS[:-1]


def test_stable_index_is_sha256_of_documented_encoding():
    import hashlib
    expected = int.from_bytes(hashlib.sha256(b"demo\x0042").digest(), "big") % 7
    assert stable_index("demo", 42, 7) == expected


def test_same_task_and_seed_same_variant_across_processes():
    seeds = [0, 1, 9_999, 10_000, 123_456, 899_999, 900_000, 999_999]
    here = [variant_for("demo_task", s, VARIANTS, HELDOUT) for s in seeds]
    code = (
        "import json, sys\n"
        "from statebench.core.seeds import variant_for\n"
        f"print(json.dumps([variant_for('demo_task', s, {VARIANTS!r}, {HELDOUT!r}) for s in {seeds!r}]))\n"
    )
    for hashseed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hashseed, PYTHONPATH=str(SRC))
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert json.loads(out.stdout) == here, f"PYTHONHASHSEED={hashseed}"
