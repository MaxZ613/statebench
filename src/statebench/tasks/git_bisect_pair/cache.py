"""git_bisect_pair host half: a persistent build cache (s5h-k2; k1 review S4). Host only; never shipped.

A build takes a few seconds of CPU (up to a minute on a busy machine), and ``env.reset`` calls ``generate(seed)`` on
every episode. ``task._build`` keeps its per-process ``lru_cache`` and, behind it, this on-host cache:

- one file per (seed, variant), under ``<repo>/.cache/git_bisect_pair/`` (git-ignored), or the folder named by
  ``STATEBENCH_BUILD_CACHE`` (``off`` turns the cache off);
- keyed by the seed, the variant, the grader version and a hash of every source file in the generator's folders
  (and the Python version, for the pickle): any change to the generator makes every old file a miss;
- best effort: a file that cannot be written or read back is a miss, never an error;
- written atomically (a temporary file in the same folder, then ``os.replace``);
- read back only after its header's key equals the wanted key and the payload's sha256 matches the header.

The files hold host-side data, hidden answers included (the spec the hidden hashes are computed from). They are never
mounted into, copied to or read from an agent or grader container: the runners only ever get an instance's
``files`` and ``setup`` (a test proves the container's files are the same with and without the cache). The payload is a
pickle: only ever read from this host folder, which nothing in a sandbox can write. A folder named in
``STATEBENCH_BUILD_CACHE`` must be as private as the checkout (whoever can write it can run code on the host).
Builds of held-out seeds that ``env`` or the gate asks for are cached too (only the pre-generate CLI refuses them);
the files never leave the host.

``python -m statebench.tasks.git_bisect_pair.cache --first N --seeds K`` pre-generates a dev seed range (for example a
pilot's seeds); ``--prune`` removes files of other generator versions. Held-out seeds are refused.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

from statebench.core.seeds import split_for_seed, variant_for
from statebench.tasks.git_bisect_pair import history as h

ENV = "STATEBENCH_BUILD_CACHE"
FORMAT = "statebench-build-cache-1"
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DIR = REPO_ROOT / ".cache" / "git_bisect_pair"
PACKAGE_DIR = Path(__file__).resolve().parents[2]
# Every folder whose code can decide what ``history.build`` returns (relative to ``src/statebench``): all their .py
# files are hashed, so a new import inside them is covered without a list to keep up to date.
GENERATOR_DIRS = ("tasks/git_bisect_pair", "tasks/git_bisect_hard", "tasks/git_repair", "core")


def generator_sources() -> list[str]:
    return sorted(p.relative_to(PACKAGE_DIR).as_posix() for d in GENERATOR_DIRS
                  for p in (PACKAGE_DIR / d).rglob("*.py"))


def cache_dir() -> Path | None:
    """The cache folder, or None when the cache is off (``STATEBENCH_BUILD_CACHE=off``, or no repo checkout around
    the package and no folder named)."""
    named = os.environ.get(ENV, "")
    if named.lower() == "off":
        return None
    if named:
        return Path(named)
    return DEFAULT_DIR if (REPO_ROOT / "pyproject.toml").is_file() else None


@functools.cache
def source_hash() -> str:
    """Once per process (a source edit while a process runs is not seen until the next one)."""
    digest = hashlib.sha256()
    for rel in generator_sources():
        digest.update(rel.encode("ascii") + b"\0")
        digest.update((PACKAGE_DIR / rel).read_bytes() + b"\0")
    return digest.hexdigest()


def key(seed: int, variant: str, grader_version: str) -> dict:
    return {"format": FORMAT, "task": h.NAME, "seed": seed, "variant": variant, "grader_version": grader_version,
            "generator": source_hash(), "python": f"{sys.version_info[0]}.{sys.version_info[1]}"}


def _path(folder: Path, k: dict) -> Path:
    tag = hashlib.sha256(json.dumps(k, sort_keys=True).encode("ascii")).hexdigest()[:16]
    return folder / f"{k['seed']}-{k['variant']}-{tag}.build"


def _resolve(seed: int, variant: str | None) -> str:
    return variant or variant_for(h.NAME, seed, h.VARIANTS, h.HELDOUT_VARIANTS)


def load(folder: Path, k: dict) -> h.Spec | None:
    """The cached spec for key ``k``, or None (missing, another key, or damaged)."""
    try:
        data = _path(folder, k).read_bytes()
    except OSError:
        return None
    head, sep, payload = data.partition(b"\n")
    if not sep:
        return None
    try:
        header = json.loads(head)
    except ValueError:
        return None
    if header.get("key") != k or header.get("sha256") != hashlib.sha256(payload).hexdigest():
        return None
    try:
        spec = pickle.loads(payload)
    except Exception:  # noqa: BLE001 - a class changed outside the hashed folders, say: a miss, never a crash
        return None
    return spec if isinstance(spec, h.Spec) else None


def store(folder: Path, k: dict, spec: h.Spec) -> Path:
    """Write ``spec`` under key ``k`` atomically. The program's compiled evaluators are dropped (they don't pickle;
    the first evaluation compiles them again)."""
    light = dataclasses.replace(spec, program=dataclasses.replace(spec.program, _fns=None))
    payload = pickle.dumps(light, protocol=pickle.HIGHEST_PROTOCOL)
    head = json.dumps({"key": k, "sha256": hashlib.sha256(payload).hexdigest()}, sort_keys=True).encode("ascii")
    folder.mkdir(parents=True, exist_ok=True)
    target = _path(folder, k)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=folder)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(head + b"\n" + payload)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target


def build(seed: int, variant: str | None, grader_version: str, folder: Path | None = None) -> h.Spec:
    """``history.build(seed, variant)``, through the cache when it is on (``folder``: a folder to use instead of
    ``cache_dir()``)."""
    folder = folder if folder is not None else cache_dir()
    if folder is None:
        return h.build(seed, variant)
    k = key(seed, _resolve(seed, variant), grader_version)
    spec = load(folder, k)
    if spec is None:
        spec = h.build(seed, variant)
        try:
            store(folder, k, spec)
        except OSError:  # best effort: a full disk or a file another process holds open costs only the next build
            pass
    return spec


def prune(folder: Path, grader_version: str) -> int:
    """Remove cache files whose generator or grader version is not the current one. Returns how many."""
    current = source_hash()
    removed = 0
    for path in folder.glob("*.build"):
        try:
            header = json.loads(path.read_bytes().partition(b"\n")[0])
            k = header["key"]
            stale = k.get("generator") != current or k.get("grader_version") != grader_version
        except (OSError, ValueError, KeyError, AttributeError):
            stale = True
        if stale:
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def main(argv: list[str] | None = None) -> int:
    from statebench.tasks.git_bisect_pair.grading import GRADER_VERSION

    p = argparse.ArgumentParser(prog="python -m statebench.tasks.git_bisect_pair.cache",
                                description="Pre-generate git_bisect_pair builds into the on-host build cache.")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--seeds", type=int, default=0)
    p.add_argument("--prune", action="store_true", help="remove files of other generator or grader versions first")
    args = p.parse_args(argv)
    folder = cache_dir()
    if folder is None:
        print(f"the build cache is off ({ENV})", file=sys.stderr)
        return 2
    if args.prune:
        print(f"pruned {prune(folder, GRADER_VERSION)} files")
    seeds = list(range(args.first, args.first + args.seeds))
    held = [s for s in seeds if split_for_seed(s) != "dev"]
    if held:
        print(f"refused: {len(held)} seeds are not dev seeds (held-out seeds are never pre-generated here)",
              file=sys.stderr)
        return 2
    for s in seeds:
        started = time.process_time()
        k = key(s, _resolve(s, None), GRADER_VERSION)
        hit = load(folder, k) is not None
        state = "cached"
        if not hit:
            state = "built"
            try:
                store(folder, k, h.build(s))
            except OSError as e:  # a file another process holds open (Windows), a full disk: a miss, as in build()
                state = f"built, not stored ({type(e).__name__})"
        print(f"seed {s} {k['variant']}: {state} ({time.process_time() - started:.1f} s CPU)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
