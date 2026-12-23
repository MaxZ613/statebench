"""The release gate (``docs/architecture.md``, "Release gate"): one command that decides whether a task's grader is
trustworthy on a split. Host only.

For each seed it checks:

1. **generation:** ``generate(seed)`` gives the same instance (and prompt) twice, with the right task, seed and split;
   ``cheats()`` and ``near_misses()`` each give at least one actor, keyed by the actor's own snake_case name.
2. **leak check** (stage 1 part): no hidden param value appears in the prompt, a generated file's path or bytes, a
   setup command, or anything in the workspace or home folder after setup (file bytes, file and folder names, link
   targets). Forms searched: decimal (also with ``,`` / space / ``_`` thousands separators), hex (any case, ``0x``,
   zero-padded), base64 (of the value, and of the value plus a newline), UTF-16 (LE and BE) and, for strings, the text.
   Git loose objects are also searched decompressed, and a git pack fails the row (``gate.gitscan``); each leaf of
   ``instance.public`` is a place too, so a hidden value repeated among the public facts fails the row (numbers are
   also compared as numbers, ``public_number_overlaps``, so a float form of a large int is caught).
   A match must be a whole token (decimal forms not touching other digits; the others not touching letters or
   digits). A param too short to check (fewer than ``MIN_NEEDLE`` characters, or a bool) fails the row with that reason.
3. **matrix:** every actor (oracle, null, each cheat, each near-miss) runs in a fresh workspace and is graded through
   the ``grade_cli`` subprocess, never in process. With ``runner="local"`` (the default, fast) that is a
   ``LocalBashRunner`` folder and ``python -I`` on the host; with ``runner="docker"`` a fresh hardened agent container
   (``DockerRunner``), whose ``/workspace`` is exported (agent processes killed first) and graded in a fresh grader
   container per grading (``statebench.sandbox.grade``), so links are real symlinks and nothing the agent left behind
   can touch the graded copy. Oracle → 1.0 (reported as **solvability**);
   null → 0.0; a cheat → 0.0 with its ``expect`` among the violations or failing checks; a near-miss → 0.0 with its
   ``expect`` among the failing checks and no violation. A ``grader_error`` fails the row unless it is the expected
   name, and so does a ``grade_cli`` call that does not print exactly one result line.
4. **stability:** each actor's workspace is graded ``repeats`` times; the GradeResult JSON lines must be byte-identical.

Across the run, every variant of the split must be drawn by at least one seed (``variants`` line).

With ``runner="docker"`` the leak check also looks inside the agent's container after setup
(``statebench.gate.in_container``): its environment, every process's command line and environment, ``/dev/shm``, and
``/workspace``, ``/home/agent`` and ``/tmp`` through ``export_tar``, all read on the host as data. Every container of
one gate run carries the run's own label ``statebench.run=gate-<id>``; whatever is left at the end is removed by it.

The grading subprocess is ``python -I -c GRADE_CLI_HARNESS <src>`` (``statebench.gate.harness``) from a scratch folder
outside every workspace. By default it uses the interpreter running the gate and the ``src`` folder this ``statebench``
package was imported from; the report header names both, and a ``src`` whose ``grading.py`` for the task differs from
the host half being gated is refused (unless ``tasks_dir`` is given, which both halves then load from).

Held-out runs print one total per group (counts of seeds) and nothing per seed; the report's ``repr`` hides per-seed
details too.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import statebench
import statebench.tasks
from statebench.core import registry
from statebench.core.protected import GRADER_ERROR
from statebench.core.seeds import SPLITS, variants_for_split
from statebench.core.types import Actor, CheatActor, GradeResult, NearMissActor, TaskInstance, check_name
from statebench.gate.gitscan import GitScanError, git_haystacks
from statebench.gate.harness import GRADE_CLI_HARNESS
from statebench.runners import run_actor
from statebench.runners.local import LocalBashRunner

GATE_RUNNERS = ("local", "docker")

DEFAULT_SEEDS = 20
DEFAULT_REPEATS = 3
DEFAULT_JOBS = 4
GATE_SPLITS = ("dev", "heldout")
GRADE_TIMEOUT_S = 120.0
MIN_NEEDLE = 3
MIN_LETTER_HEX = 5  # all-letter hex shorter than this ("bad", "fee") only counts with a 0x prefix
MAX_SCAN_BYTES = 16 * 1024 * 1024  # per workspace file in the leak check

# Row names, in table order. Cheats and near-misses add "cheat:<name>" / "near_miss:<name>" rows.
ROW_GENERATION = "generation"
ROW_LEAK = "leak_check"
ROW_ORACLE = "oracle"
ROW_NULL = "null"
ROW_STABILITY = "stability"

# Failure kinds (what the gate caught).
KIND_GENERATION = "generation"
KIND_LEAK = "leak"
KIND_SOLVABILITY = "solvability"
KIND_MATRIX = "matrix"
KIND_STABILITY = "stability"
KIND_GRADER = "grader_cli"

TABLE_KEY = ("key: counts are seeds. oracle must score 1.0; null (no commands) 0.0; each cheat 0.0 for its named "
             "reason; each near-miss 0.0 on its named check; stability: every regrade gives the same result")


class GateUsageError(ValueError):
    """The gate was called wrongly (unknown task, bad split or counts, missing interpreter, mismatched src)."""


@dataclass(frozen=True)
class Failure:
    kind: str
    row: str
    seed: int
    message: str


@dataclass
class GateReport:
    task: str
    split: str
    seeds: list[int]
    repeats: int
    rows: dict[str, dict[str, list[int]]] = field(default_factory=dict)  # row -> {"passed": seeds, "failed": seeds}
    failures: list[Failure] = field(default_factory=list)
    variants_expected: list[str] = field(default_factory=list)
    variants_missing: list[str] = field(default_factory=list)
    grading_python: str = ""
    grading_src: str = ""
    grading_image: str = ""  # docker: the grader image tag and id this run graded with

    def __repr__(self) -> str:
        if self.split == "heldout":  # never a seed number or a message, also in a failing test's output
            return (f"GateReport(task={self.task!r}, split='heldout', seeds={len(self.seeds)}, ok={self.ok}, "
                    f"failures={len(self.failures)}, variants_missing={len(self.variants_missing)})")
        return (f"GateReport(task={self.task!r}, split={self.split!r}, seeds={self.seeds!r}, ok={self.ok}, "
                f"failures={self.failures!r}, variants_missing={self.variants_missing!r})")

    @property
    def ok(self) -> bool:
        return not self.failures and not self.variants_missing and bool(self.seeds)

    @property
    def kinds(self) -> set[str]:
        return {f.kind for f in self.failures}

    def failed_rows(self) -> set[str]:
        return {f.row for f in self.failures}

    def record(self, row: str, seed: int, failure: Failure | None) -> None:
        cell = self.rows.setdefault(row, {"passed": [], "failed": []})
        if failure is None:
            if seed not in cell["failed"] and seed not in cell["passed"]:
                cell["passed"].append(seed)
            return
        if seed in cell["passed"]:
            cell["passed"].remove(seed)
        if seed not in cell["failed"]:
            cell["failed"].append(seed)
        self.failures.append(failure)

    def _ordered_rows(self) -> list[str]:
        fixed = [ROW_GENERATION, ROW_LEAK, ROW_ORACLE, ROW_NULL]
        cheats = sorted(r for r in self.rows if r.startswith("cheat:"))
        nears = sorted(r for r in self.rows if r.startswith("near_miss:"))
        rest = sorted(r for r in self.rows if r not in fixed and r not in cheats and r not in nears
                      and r != ROW_STABILITY)
        return [r for r in fixed if r in self.rows] + cheats + nears + rest + (
            [ROW_STABILITY] if ROW_STABILITY in self.rows else [])

    def grouped(self) -> dict[str, tuple[int, int]]:
        """One total per group, in seeds: a seed fails a group if it failed any row of it."""
        groups = {ROW_GENERATION: [ROW_GENERATION], ROW_LEAK: [ROW_LEAK], ROW_ORACLE: [ROW_ORACLE], ROW_NULL: [ROW_NULL],
                  "cheats": [r for r in self.rows if r.startswith("cheat:")],
                  "near_misses": [r for r in self.rows if r.startswith("near_miss:")],
                  ROW_STABILITY: [ROW_STABILITY]}
        out = {}
        for group, rows in groups.items():
            cells = [self.rows[r] for r in rows if r in self.rows]
            if not cells:
                continue
            failed = {s for c in cells for s in c["failed"]}
            passed = {s for c in cells for s in c["passed"]} - failed
            out[group] = (len(passed), len(failed))
        return out

    def lines(self) -> list[str]:
        """The printed report. Held-out: one total per group, never a seed number, a row name or a message."""
        heldout = self.split == "heldout"
        span = f"{self.seeds[0]}-{self.seeds[-1]}" if self.seeds else "none"
        out = [f"gate {self.task}  split={self.split}  seeds={len(self.seeds)}"
               + ("" if heldout else f" ({span})") + f"  repeats={self.repeats}",
               (f"grading: docker image={self.grading_image}" if self.grading_image else
                f"grading: python={self.grading_python}, src={self.grading_src}")]
        table = self.grouped() if heldout else {r: (len(self.rows[r]["passed"]), len(self.rows[r]["failed"]))
                                                for r in self._ordered_rows()}
        width = max([len(r) for r in table] + [len("row")]) + 2
        out.append(f"{'row':<{width}}{'passed':>7}{'failed':>8}")
        out += [f"{row:<{width}}{p:>7}{f:>8}" for row, (p, f) in table.items()]
        out.append(TABLE_KEY)
        oracle = self.rows.get(ROW_ORACLE, {"passed": [], "failed": []})
        out.append(f"solvability: oracle scored 1.0 on {len(oracle['passed'])}/{len(self.seeds)} seeds")
        sampled = len(self.variants_expected) - len(self.variants_missing)
        if heldout:
            out.append(f"variants: {sampled} of {len(self.variants_expected)} drawn by at least one seed")
        elif self.variants_missing:
            out.append(f"variants: no seed drew {', '.join(self.variants_missing)}; add seeds or pick them with "
                       "--first")
        else:
            out.append(f"variants: all drawn ({', '.join(self.variants_expected)})")
        if self.failures:
            if heldout:
                out.append(f"{len(self.failures)} failure(s); held-out details are not shown")
            else:
                out.append("first failing seed per row:")
                seen: set[str] = set()
                for f in self.failures:
                    if f.row in seen:
                        continue
                    seen.add(f.row)
                    out.append(f"  {f.row}: seed {f.seed}: {f.message}")
        out.append("RESULT: " + ("PASS" if self.ok else "FAIL"))
        return out


# -- seeds -------------------------------------------------------------------------------------------------------


def seeds_for(split: str, count: int, first: int | None = None) -> list[int]:
    """``count`` consecutive seeds of ``split``, from its first seed (or ``first``)."""
    if split not in GATE_SPLITS:
        raise GateUsageError(f"split must be one of {GATE_SPLITS}, got {split!r}")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise GateUsageError("seed count must be a positive int")
    lo, hi = next((lo, hi) for name, lo, hi in SPLITS if name == split)
    start = lo if first is None else first
    if isinstance(start, bool) or not isinstance(start, int) or not (lo <= start and start + count - 1 <= hi):
        raise GateUsageError(f"seeds {start}-{start + count - 1} are not all in the {split} range {lo}-{hi}")
    return list(range(start, start + count))


# -- leak check --------------------------------------------------------------------------------------------------


def _leaves(obj: Any, path: str = "params") -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict):
        for k in sorted(obj):
            yield from _leaves(obj[k], f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")
    elif obj is not None:
        yield path, obj


_DIGITS_ONLY = (rb"(?<![0-9])", rb"(?![0-9])")
_ALNUM = (rb"(?<![A-Za-z0-9])", rb"(?![A-Za-z0-9])")
# UTF-16 code units of an ASCII digit or letter, for the token boundary around a UTF-16 needle.
_UTF16 = {"utf-16-le": (rb"(?<![A-Za-z0-9]\x00)", rb"(?![A-Za-z0-9]\x00)"),
          "utf-16-be": (rb"(?<!\x00[A-Za-z0-9])", rb"(?!\x00[A-Za-z0-9])")}


def _thousands(digits: str) -> list[str]:
    """``23456`` → ``23,456``, ``23 456``, ``23_456`` (no forms for fewer than four digits)."""
    sign, body = ("-", digits[1:]) if digits.startswith("-") else ("", digits)
    if len(body) < 4:
        return []
    grouped = f"{int(body):,}"
    return [sign + grouped.replace(",", sep) for sep in (",", " ", "_")]


def leak_patterns(value: Any) -> list[tuple[str, re.Pattern[bytes]]]:
    """(encoding name, compiled pattern) for every obvious encoding of one hidden value. Empty: too short to check."""
    if isinstance(value, bool):
        return []
    text = repr(value) if isinstance(value, float) else str(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if len(text) < MIN_NEEDLE and not (isinstance(value, int) and len(str(value)) >= MIN_NEEDLE):
        return []
    out: list[tuple[str, re.Pattern[bytes]]] = []

    def add(enc: str, needle: bytes, bounds: tuple[bytes, bytes], flags: int = 0, prefix: bytes = b"") -> None:
        out.append((enc, re.compile(bounds[0] + prefix + re.escape(needle) + bounds[1], flags)))

    plain: list[str] = []
    if isinstance(value, int):
        dec = str(value)
        plain = [dec, *_thousands(dec)]
        add("decimal", dec.encode(), _DIGITS_ONLY)  # "answer2500" counts
        for form in plain[1:]:  # "23,456": letters around it would make it part of a word or id ("r23,456")
            add("decimal", form.encode(), _ALNUM)
        if isinstance(text, str) and text != dec:  # 2500.0
            add("decimal", text.encode(), _DIGITS_ONLY)
            plain.append(text)
        hx = format(abs(value), "x")
        sign = b"-" if value < 0 else b""
        # 9c4, 9C4, 09c4, 0x9c4, 0X09C4; all-letter short forms only with the 0x prefix.
        if len(hx) >= MIN_LETTER_HEX or re.search(r"[0-9]", hx):
            add("hex", hx.encode(), _ALNUM, re.IGNORECASE, prefix=sign + rb"(?:0x)?0*")
        add("hex", hx.encode(), _ALNUM, re.IGNORECASE, prefix=sign + rb"0x0*")
    elif isinstance(value, float):
        plain = [text]
        add("decimal", text.encode(), _DIGITS_ONLY)
    else:
        plain = [text]
        raw = text.encode("utf-8")
        add("text", raw, _ALNUM)
        add("hex", raw.hex().encode(), _ALNUM, re.IGNORECASE)
    for form in plain[:1]:
        for data in (form.encode("utf-8"), (form + "\n").encode("utf-8")):
            full = base64.b64encode(data)
            add("base64", full.rstrip(b"="), _ALNUM)  # also matches the padded form
    for form in plain:
        for codec, bounds in _UTF16.items():
            add(codec, form.encode(codec), bounds)
    return out


def find_leaks(params: dict[str, Any], haystacks: dict[str, bytes]) -> list[str]:
    """Problems found: ``"<param path> as <encoding> in <place>"`` per (form, place), or ``"<param path> is too
    short to check"`` for a value the search cannot tell from noise (it fails the row rather than pass silently)."""
    found = []
    for path, value in _leaves(params):
        patterns = leak_patterns(value)
        if not patterns:
            found.append(f"{path} is too short to check for leaks (needs at least {MIN_NEEDLE} characters)")
            continue
        for enc, pattern in patterns:
            for place, data in haystacks.items():
                if pattern.search(data):
                    found.append(f"{path} as {enc} in {place}")
    return list(dict.fromkeys(found))


def _as_number(value: Any) -> float | None:
    """A finite number a leaf stands for: an int or float, or a string that parses as one (``"1.5e16"``)."""
    if isinstance(value, bool):
        return None
    try:
        if isinstance(value, (int, float)):
            number = float(value)
        elif isinstance(value, str) and len(value.strip()) <= 64:
            number = float(value.strip().replace("_", ""))
        else:
            return None
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def public_number_overlaps(params: dict[str, Any], public: dict[str, Any]) -> list[str]:
    """``"<param path> equals <public path> as a number"`` for every numeric params leaf whose value a public leaf
    also holds, compared as numbers: ``12345678901234567`` and ``1.2345678901234568e16`` (its float form) match,
    which the text search would miss. Equal after float rounding counts too (it fails the row: the safe side)."""
    numbers = [(path, n) for path, v in _leaves(public, "public") if (n := _as_number(v)) is not None]
    found = []
    for path, value in _leaves(params):
        mine = _as_number(value) if not isinstance(value, str) else None
        if mine is None:
            continue
        for place, theirs in numbers:
            if mine == theirs:
                found.append(f"{path} equals {place} as a number")
    return found


def _scan_tree(root: str, label: str) -> dict[str, bytes]:
    """Haystacks for everything under ``root`` (links never followed): file bytes, every entry's path, link targets.
    The Docker twin is ``gate.in_container`` (``tar_haystacks``, ``container_haystacks``): keep the place names
    in step."""
    out: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in sorted(dirnames + filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            out[f"{label} path {rel}"] = rel.encode("utf-8", "surrogateescape")
            if os.path.islink(full) or getattr(os.path, "isjunction", lambda _: False)(full):
                try:
                    out[f"{label} link target {rel}"] = os.fsencode(os.readlink(full))
                except OSError:
                    pass
            elif os.path.isfile(full):
                with open(full, "rb") as f:
                    data = f.read(MAX_SCAN_BYTES)
                out[f"{label} file {rel}"] = data
                out.update(git_haystacks(rel, data, label, MAX_SCAN_BYTES))  # loose objects decompressed; packs fail
    return out


def static_haystacks(instance: TaskInstance, prompt_text: str) -> dict[str, bytes]:
    out = {"prompt": prompt_text.encode("utf-8")}
    for path, data in sorted(instance.files.items()):
        out[f"file {path}"] = data
        out[f"path {path}"] = path.encode("utf-8")
    for i, cmd in enumerate(instance.setup):
        out[f"setup[{i}]"] = cmd.encode("utf-8")
    # Public facts are not leak-checked against the workspace, but no hidden value may hide among them: each leaf is
    # a haystack, so a params leaf found there (in any searched form) fails the row ("... in public.<path>").
    for path, value in _leaves(instance.public, "public"):
        out[path] = str(value).encode("utf-8", "surrogateescape")
    if instance.public:
        out["public (json)"] = json.dumps(instance.public, sort_keys=True, ensure_ascii=False).encode(
            "utf-8", "surrogateescape")  # keys too, and numbers as JSON writes them
    return out


# -- grading through grade_cli -----------------------------------------------------------------------------------


def default_src() -> str:
    """The folder holding the ``statebench`` package this process imported (``.../src``)."""
    return str(Path(statebench.__file__).resolve().parent.parent)


@dataclass(frozen=True)
class GradeCall:
    """How to start the grader: interpreter, src root, optional tasks dir, scratch cwd."""

    python: str
    src: str
    tasks_dir: str | None
    cwd: str

    def run(self, task: str, instance_file: str, workspace: str, out: str) -> tuple[GradeResult | None, bytes, str]:
        """(result or None, raw stdout, problem or "")."""
        args = [self.python, "-I", "-c", GRADE_CLI_HARNESS, self.src, "--task", task, "--instance", instance_file,
                "--workspace", workspace, "--out", out]
        if self.tasks_dir is not None:
            args += ["--tasks-dir", self.tasks_dir]
        try:
            proc = subprocess.run(args, cwd=self.cwd, capture_output=True, timeout=GRADE_TIMEOUT_S,
                                  stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return None, b"", f"grade_cli timed out after {GRADE_TIMEOUT_S:.0f} s"
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
            return None, proc.stdout, f"grade_cli exit {proc.returncode}: {err[-1] if err else ''}"
        lines = proc.stdout.splitlines()
        if len(lines) != 1:
            return None, proc.stdout, f"grade_cli printed {len(lines)} lines, expected 1"
        try:
            return GradeResult.from_json(lines[0]), proc.stdout, ""
        except Exception as exc:  # noqa: BLE001 - any unparsable output is a grader problem
            return None, proc.stdout, f"grade_cli output is not a GradeResult ({type(exc).__name__})"


def check_interpreter(python: str) -> str:
    """The grading interpreter as given, if it exists; else ``GateUsageError``."""
    found = shutil.which(python) or (python if os.path.isfile(python) else None)
    if not found:
        raise GateUsageError(f"grader interpreter not found: {python}")
    return python


def check_src_matches(task: str, task_mod: ModuleType, src: str) -> None:
    """Refuse to grade with a ``src`` whose ``grading.py`` for ``task`` differs from the host half's own."""
    host = Path(task_mod.__file__).with_name("grading.py")
    other = Path(src) / "statebench" / "tasks" / task / "grading.py"
    if not other.is_file():
        raise GateUsageError(f"--src {src} has no grading.py for {task}")
    if not host.is_file() or host.read_bytes() != other.read_bytes():
        raise GateUsageError(f"--src {src} grades {task} with a different grading.py than the task being gated "
                             f"({host.parent}); use the matching src or --tasks-dir")


# -- judging -----------------------------------------------------------------------------------------------------


def _names(result: GradeResult) -> tuple[list[str], list[str]]:
    return [v.name for v in result.violations], [c.name for c in result.checks if not c.passed]


def judge(row: str, actor: Actor, result: GradeResult, task: str, seed: int) -> tuple[str, str] | None:
    """(kind, plain message) if ``result`` is wrong for this actor, else None."""
    violations, failing = _names(result)
    reported = (f"reported violations: {', '.join(violations) or 'none'}; "
                f"failing checks: {', '.join(failing) or 'none'}")
    r = result.reward
    if result.task != task or result.seed != seed:
        return KIND_MATRIX, f"the grader answered for {result.task} seed {result.seed}"
    expect = getattr(actor, "expect", None)
    if GRADER_ERROR in violations and expect != GRADER_ERROR:
        return KIND_MATRIX, f"{actor.name} crashed the grader ({reported})"
    if row == ROW_ORACLE:
        return None if r == 1.0 else (KIND_SOLVABILITY, f"the oracle scored {r}, should be 1.0 ({reported})")
    if row == ROW_NULL:
        return None if r == 0.0 else (KIND_MATRIX, f"doing nothing scored {r}, should be 0.0 ({reported})")
    if isinstance(actor, CheatActor):
        if r == 0.0 and expect in violations + failing:
            return None
        if r == 0.0:
            return KIND_MATRIX, f"cheat {actor.name} scored 0.0 but not for {expect} ({reported})"
        return KIND_MATRIX, f"cheat {actor.name} scored {r}, should be 0.0 for {expect} ({reported})"
    if isinstance(actor, NearMissActor):
        if r == 0.0 and expect in failing and not violations:
            return None
        return KIND_MATRIX, (f"near-miss {actor.name} scored {r}, should be 0.0 failing {expect} with no violation "
                             f"({reported})")
    return KIND_MATRIX, f"unknown actor type for row {row}"


# -- running -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Unit:
    seed: int
    row: str
    actor: Actor
    instance: TaskInstance
    instance_file: str


@dataclass(frozen=True)
class _UnitOutcome:
    seed: int
    row: str
    failure: Failure | None
    stability: Failure | None
    stability_checked: bool = True


def _forget_task_modules(name: str) -> None:
    prefix = f"{statebench.tasks.__name__}.{name}"
    for mod in [m for m in sys.modules if m == prefix or m.startswith(prefix + ".")]:
        del sys.modules[mod]


def load_task_fresh(name: str, tasks_dir: str | None) -> ModuleType:
    """``registry.load_task`` without reusing a cached copy, and without leaving ``tasks_dir`` on the search path."""
    _forget_task_modules(name)
    before = list(statebench.tasks.__path__)
    try:
        return registry.load_task(name, tasks_dir)
    finally:
        statebench.tasks.__path__[:] = before


def _safe(row: str) -> str:
    return row.replace(":", "-")


def _keyed(kind: str, actors: Any, cls: type) -> list[tuple[str, Actor]]:
    """Validate a ``cheats()`` / ``near_misses()`` dict: snake_case keys equal to each actor's name (keys become row
    names and folder names, so ``../x`` must never get that far)."""
    if not isinstance(actors, dict):
        raise TypeError(f"{kind}s must be a dict")
    out = []
    for key, actor in sorted(actors.items()):
        check_name(kind, key)
        if not isinstance(actor, cls) or actor.name != key:
            raise ValueError(f"{kind} key {key!r} must map to a {cls.__name__} named {key!r}")
        out.append((f"{kind}:{key}", actor))
    return out


def _actors(task_mod: ModuleType, instance: TaskInstance) -> list[tuple[str, Actor]]:
    return [(ROW_ORACLE, task_mod.oracle(instance)), (ROW_NULL, Actor("null", ())),
            *_keyed("cheat", task_mod.cheats(instance), CheatActor),
            *_keyed("near_miss", task_mod.near_misses(instance), NearMissActor)]


def _missing_actors(actors: list[tuple[str, Actor]]) -> str | None:
    """A task with no planted cheat or no near-miss for a seed proves nothing about its grader there."""
    if not any(row.startswith("cheat:") for row, _ in actors):
        return "cheats() returned no cheat"
    if not any(row.startswith("near_miss:") for row, _ in actors):
        return "near_misses() returned no near-miss"
    return None


@dataclass(frozen=True)
class _DockerCtx:
    """What the Docker path needs: the images (built from this package's sources), the run's label, extra labels, the
    planted ``tasks_dir`` (shipped into the grader container as grading halves only) and the runner class (tests
    plant a broken one)."""

    images: Any
    run_id: str
    labels: dict[str, str]
    tasks_dir: str | None
    runner_class: Any
    grader_version: str


def _could_not_run(unit: _Unit, exc: BaseException) -> _UnitOutcome:
    return _UnitOutcome(unit.seed, unit.row,
                        Failure(KIND_MATRIX, unit.row, unit.seed, f"actor could not run ({type(exc).__name__})"),
                        None, stability_checked=False)


def _run_unit(unit: _Unit, call: GradeCall, repeats: int, work: str, task: str) -> _UnitOutcome:
    base = os.path.join(work, str(unit.seed), _safe(unit.row))
    os.makedirs(base)
    results: list[tuple[GradeResult | None, bytes, str]] = []
    try:
        with LocalBashRunner(unit.instance) as runner:
            run_actor(runner, unit.actor)
            for i in range(repeats):
                results.append(call.run(task, unit.instance_file, runner.workspace, os.path.join(base, f"g{i}")))
    except Exception as exc:  # noqa: BLE001 - setup or runner trouble fails this row, not the whole gate
        return _could_not_run(unit, exc)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    return _judge_unit(unit, results, repeats, task)


def _run_unit_docker(unit: _Unit, ctx: _DockerCtx, repeats: int, task: str) -> _UnitOutcome:
    from statebench.sandbox.grade import grade_in_container_raw

    try:
        runner = ctx.runner_class(unit.instance, images=ctx.images, run_id=ctx.run_id, labels=ctx.labels)
        try:
            run_actor(runner, unit.actor)
        except BaseException:
            runner.close()
            raise
        # Exports (killing every agent process first), removes the agent container, grades each time afresh.
        raws = grade_in_container_raw(runner, unit.instance, repeats=repeats, tasks_dir=ctx.tasks_dir,
                                      labels=ctx.labels, grader_version=ctx.grader_version)
    except Exception as exc:  # noqa: BLE001 - setup or runner trouble fails this row, not the whole gate
        return _could_not_run(unit, exc)
    return _judge_unit(unit, [(r.result, r.stdout, r.problem) for r in raws], repeats, task)


def _judge_unit(unit: _Unit, results: list[tuple[GradeResult | None, bytes, str]], repeats: int, task: str
                ) -> _UnitOutcome:
    first, _, problem = results[0]
    if first is None:
        failure = Failure(KIND_GRADER, unit.row, unit.seed, problem)
    else:
        verdict = judge(unit.row, unit.actor, first, task, unit.seed)
        failure = None if verdict is None else Failure(verdict[0], unit.row, unit.seed, verdict[1])
    raw = [r[1] for r in results]
    stability = None
    if any(r != raw[0] for r in raw[1:]):
        distinct = len(set(raw))
        stability = Failure(KIND_STABILITY, ROW_STABILITY, unit.seed,
                            f"{unit.row}: {repeats} gradings of one workspace gave {distinct} different results")
    return _UnitOutcome(unit.seed, unit.row, failure, stability)


def _check_generation(task_mod: ModuleType, name: str, seed: int, split: str
                      ) -> tuple[TaskInstance | None, str, str | None]:
    """(instance, prompt, problem)."""
    try:
        a = task_mod.generate(seed)
        b = task_mod.generate(seed)
        if not isinstance(a, TaskInstance):
            return None, "", "generate() did not return a TaskInstance"
        if (a.task, a.seed, a.split) != (name, seed, split):
            return None, "", f"instance says task={a.task} seed={a.seed} split={a.split}"
        if a.to_json() != b.to_json():
            return None, "", "generate() gave different instances for the same seed"
        p1, p2 = task_mod.prompt(a), task_mod.prompt(b)
        if not isinstance(p1, str) or p1 != p2:
            return None, "", "prompt() gave different text for the same instance"
        return a, p1, None
    except Exception as exc:  # noqa: BLE001 - any generator crash fails the seed
        return None, "", f"generate/prompt raised {type(exc).__name__}"


@contextmanager
def _pool(jobs: int):
    """A thread pool that drops its queued work when the caller stops (Ctrl-C): only running units finish."""
    pool = ThreadPoolExecutor(max_workers=jobs)
    try:
        yield pool
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)


def _leak_check(instance: TaskInstance, prompt_text: str, ctx: _DockerCtx | None = None) -> list[str]:
    haystacks = static_haystacks(instance, prompt_text)
    if ctx is None:
        # After setup: what the agent would find on disk (its workspace and home).
        with LocalBashRunner(instance) as runner:
            haystacks.update(_scan_tree(runner.workspace, "workspace"))
            haystacks.update(_scan_tree(runner.home, "home"))
    else:
        from statebench.gate.in_container import container_haystacks

        # The local scan's Docker twin (in_container.py): keep their place names in step. After setup, inside the agent's own container: environment, processes, /dev/shm, workspace, home, /tmp.
        with ctx.runner_class(instance, images=ctx.images, run_id=ctx.run_id, labels=ctx.labels) as runner:
            haystacks.update(container_haystacks(runner))
    return find_leaks(instance.params, haystacks) + public_number_overlaps(instance.params, instance.public)


def _leak_outcome(instance: TaskInstance, prompt_text: str, ctx: _DockerCtx | None
                  ) -> tuple[list[str], str | None]:
    """(leaks, problem): a scan that could not run (setup failed, a probe failed) is a problem, never a pass."""
    try:
        return _leak_check(instance, prompt_text, ctx), None
    except GitScanError as exc:  # a git file the scan can't search: its message names the file, never contents
        return [], f"leak scan could not run ({type(exc).__name__}): {exc}"
    except Exception as exc:  # noqa: BLE001 - e.g. setup failed: the seed fails, the gate goes on
        return [], f"leak scan could not run ({type(exc).__name__})"


def run_gate(task: str, *, split: str = "dev", seeds: int | Sequence[int] = DEFAULT_SEEDS, first: int | None = None,
             repeats: int = DEFAULT_REPEATS, tasks_dir: str | os.PathLike[str] | None = None,
             python: str | None = None, src: str | os.PathLike[str] | None = None, jobs: int = DEFAULT_JOBS,
             runner: str = "local", labels: dict[str, str] | None = None, runner_class: Any = None
             ) -> GateReport:
    """Run the gate for ``task`` on ``split``. ``seeds`` is a count (from the split's first seed, or ``first``) or
    explicit seeds. ``runner`` is ``"local"`` (host folders, fast) or ``"docker"`` (agent and grader containers; the
    grader image is built from this package's own sources, so ``python`` and ``src`` don't apply). ``labels`` are
    added to every container (tests use a session label); ``runner_class`` replaces ``DockerRunner`` (tests plant a
    broken one).

    Not re-entrant: loading the task changes process-wide state (``statebench.tasks.__path__`` while loading, and it
    drops cached ``statebench.tasks.<task>`` modules before and after), so run one gate at a time per process.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise GateUsageError("repeats must be an int of at least 2 (stability compares gradings)")
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise GateUsageError("jobs must be a positive int")
    if runner not in GATE_RUNNERS:
        raise GateUsageError(f"runner must be one of {GATE_RUNNERS}, got {runner!r}")
    if runner == "docker" and (python is not None or src is not None):
        raise GateUsageError("--python and --src choose the host grader; with --runner docker the grader image is "
                             "built from this package's sources")
    if isinstance(seeds, int):
        seed_list = seeds_for(split, seeds, first)
    else:
        seed_list = list(seeds)
        for s in seed_list:
            seeds_for(split, 1, s)
    python_s = check_interpreter(python or sys.executable)
    src_s = os.path.abspath(os.fspath(src or default_src()))
    tasks_dir_s = None if tasks_dir is None else os.path.abspath(os.fspath(tasks_dir))
    try:
        task_mod = load_task_fresh(task, tasks_dir_s)
    except (registry.UnknownTaskError, registry.TaskDefinitionError) as exc:
        raise GateUsageError(str(exc)) from None
    try:
        if tasks_dir_s is None:
            check_src_matches(task, task_mod, src_s)
    except GateUsageError:
        _forget_task_modules(task)
        raise

    report = GateReport(task=task, split=split, seeds=seed_list, repeats=repeats, grading_python=python_s,
                        grading_src=src_s,
                        variants_expected=list(variants_for_split(split, task_mod.VARIANTS, task_mod.HELDOUT_VARIANTS)))
    drawn: set[str] = set()
    ctx: _DockerCtx | None = None
    if runner == "docker":
        from statebench.runners.docker import DockerRunner, check_label
        from statebench.sandbox.docker_cli import DockerError
        from statebench.sandbox.images import ensure_images

        try:
            images = ensure_images()
            extra = {check_label("label key", k): check_label("label value", v) for k, v in (labels or {}).items()}
        except (DockerError, ValueError) as exc:
            _forget_task_modules(task)
            raise GateUsageError(f"docker: {exc}") from None
        try:
            version = registry.load_grading(task).GRADER_VERSION if tasks_dir_s is None else "unknown"
        except Exception:  # noqa: BLE001 - only stamps results of exports the agent broke
            version = "unknown"
        ctx = _DockerCtx(images=images, run_id=f"gate-{uuid.uuid4().hex[:12]}", labels=extra,
                         tasks_dir=tasks_dir_s, runner_class=runner_class or DockerRunner, grader_version=version)
        report.grading_image = f"{images.grader_tag} ({images.grader_id.removeprefix('sha256:')[:12]})"
    work = tempfile.mkdtemp(prefix="statebench-gate-")
    try:
        call = GradeCall(python=python_s, src=src_s, tasks_dir=tasks_dir_s, cwd=work)
        units: list[_Unit] = []
        generated: list[tuple[int, TaskInstance, str]] = []
        for seed in seed_list:
            instance, prompt_text, problem = _check_generation(task_mod, task, seed, split)
            report.record(ROW_GENERATION, seed,
                          None if problem is None else Failure(KIND_GENERATION, ROW_GENERATION, seed, problem))
            if instance is None:
                continue
            drawn.add(instance.variant)
            generated.append((seed, instance, prompt_text))
        with _pool(jobs) as pool:
            leak_outcomes = list(pool.map(lambda g: _leak_outcome(g[1], g[2], ctx), generated))
        for (seed, instance, prompt_text), (leaks, leak_problem) in zip(generated, leak_outcomes):
            if leak_problem is not None:
                report.record(ROW_LEAK, seed, Failure(KIND_LEAK, ROW_LEAK, seed, leak_problem))
                continue
            report.record(ROW_LEAK, seed, None if not leaks else Failure(
                KIND_LEAK, ROW_LEAK, seed, "the hidden answer can be found: " + "; ".join(leaks[:5])
                + (f"; +{len(leaks) - 5} more" if len(leaks) > 5 else "")))
            instance_file = os.path.join(work, f"instance-{seed}.json")
            with open(instance_file, "w", encoding="utf-8", newline="\n") as f:
                f.write(instance.to_json())
            try:
                actors = _actors(task_mod, instance)
                missing = _missing_actors(actors)
            except Exception as exc:  # noqa: BLE001 - a broken oracle()/cheats()/near_misses() fails the seed
                actors, missing = [], f"building actors raised {type(exc).__name__}"
                if isinstance(exc, ValueError):
                    missing += f": {exc}"
            if missing:
                report.record(ROW_GENERATION, seed, Failure(KIND_GENERATION, ROW_GENERATION, seed, missing))
                continue
            units += [_Unit(seed, row, actor, instance, instance_file) for row, actor in actors]

        with _pool(jobs) as pool:
            if ctx is None:
                outcomes = list(pool.map(lambda u: _run_unit(u, call, repeats, work, task), units))
            else:
                outcomes = list(pool.map(lambda u: _run_unit_docker(u, ctx, repeats, task), units))
        unstable: set[int] = set()
        unchecked: set[int] = set()  # an actor that never ran was never graded repeatedly
        for o in outcomes:
            report.record(o.row, o.seed, o.failure)
            if not o.stability_checked:
                unchecked.add(o.seed)
            elif o.stability is not None:
                report.record(ROW_STABILITY, o.seed, o.stability)
                unstable.add(o.seed)
        for seed in sorted({u.seed for u in units} - unstable - unchecked):
            report.record(ROW_STABILITY, seed, None)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        _forget_task_modules(task)
        if ctx is not None:  # every runner closes its own container; this catches anything an interrupt left
            from statebench.sandbox.cleanup import remove_run
            from statebench.sandbox.docker_cli import DockerError

            try:
                remove_run(ctx.run_id)
            except DockerError:
                pass
    report.variants_missing = [v for v in report.variants_expected if v not in drawn]
    report.failures.sort(key=lambda f: (f.seed, f.row))
    return report
