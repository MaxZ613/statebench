"""git_bisect_hard-2 byte identity (s5h-k1): the sha256 of every file the -2 task generates, per seed.

``git_bisect_pair`` reuses ``git_bisect_hard``'s program model and project recipes through narrow hooks, and -2's
generated output must not change. ``hard2_baseline.json`` was recorded from the base commit (d59d4c1), before any
change to ``git_bisect_hard``'s files, with ``python tests/tasks/git_bisect_pair/hard2_baseline.py record``; the test
``test_git_bisect_hard_output_is_byte_identical`` rebuilds the same seeds and compares.

Seeds: dev 0-29, and the held-out seeds 900000-900004 (their own variants). Held-out builds are used only for this
pass/fail identity fact: the file holds hashes only, and the test reports a count, never a held-out seed's details.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

BASELINE = Path(__file__).with_name("hard2_baseline.json")
DEV_SEEDS = tuple(range(30))
HELDOUT_SEEDS = tuple(range(900_000, 900_005))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digests(seed: int) -> dict[str, str]:
    """Every generated -2 file for ``seed``: the workspace files, the params, the public facts, the setup commands and
    the prompt, each hashed."""
    from statebench.tasks.git_bisect_hard import task as t

    t._build.cache_clear()
    inst = t.generate(seed)
    out = {f"file:{name}": _sha(data) for name, data in sorted(inst.files.items())}
    out["params"] = _sha(json.dumps(inst.params, sort_keys=True).encode("utf-8"))
    out["public"] = _sha(json.dumps(inst.public, sort_keys=True).encode("utf-8"))
    out["setup"] = _sha("\n".join(inst.setup).encode("utf-8"))
    out["protected"] = _sha("\n".join(inst.protected).encode("utf-8"))
    out["variant"] = _sha(inst.variant.encode("utf-8"))
    out["prompt"] = _sha(t.prompt(inst).encode("utf-8"))
    t._build.cache_clear()
    return out


def record() -> None:
    data = {str(s): digests(s) for s in DEV_SEEDS + HELDOUT_SEEDS}
    BASELINE.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":  # pragma: no cover - the recording step
    if sys.argv[1:] != ["record"]:
        raise SystemExit("usage: hard2_baseline.py record")
    record()
