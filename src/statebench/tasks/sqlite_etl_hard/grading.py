"""sqlite_etl_hard grading half: does the final state hold the loaded database and the right report file?

Copied from ``sqlite_etl``'s grader, never imported (a hard task's grading half imports only ``statebench.core``),
with this task's ``users`` columns. What makes the task hard (rules discovered from large data, a partly wrong contract,
user versions, a distractor, a dated correction) lives in the generator: the grader compares the final state with
content hashes only. ``sqlite_etl_hard-2``: the discovery version of the data (the checks are unchanged).
``sqlite_etl_hard-3``: the contract says a valid users record has exactly seven fields, and the true statement that
called ``note`` free text is gone (generated documents only; the checks are unchanged).

Standard library and ``statebench.core`` only: this module ships into the grader container. The database is read only
through ``statebench.core.sqlsafe`` from the snapshot copy (never the live workspace, never by running its views,
triggers or virtual-table modules, never replaying a ``-wal`` or ``-journal``). The answer file is judged from the
snapshot manifest's sha256 (it is never opened).

Checks, in this order:
- ``db_readable``: ``events.db`` is a regular file in the snapshot, copied whole, with no ``-wal`` holding data and no
  ``-journal`` / ``-shm`` beside it, and it opens and passes ``quick_check`` (``sqlsafe.open_db``). A link, a corrupt
  file, a leftover journal or a missing file fail here (the detail names the reader's reason).
- ``tables_present``: ``events`` and ``users`` each resolve (ASCII case-insensitive, as SQLite resolves names) to an
  ordinary table. A target name that resolves to a view, a virtual table, a shadow table or anything else that is not
  an ordinary table is the violation ``table_faked``.
- ``columns_correct``: each present table has exactly the stated columns, in order (names compared ASCII
  case-insensitively, as SQLite does) with the stated declared types (ASCII case-insensitive too: a dotless ``ı`` is
  not an ``I``), and no generated column.
  Constraints (PRIMARY KEY, NOT NULL, ...) are not compared: they don't change the stored rows.
- ``events_rows_correct`` / ``users_rows_correct``: the table's stored rows, read from its own b-tree, equal the
  expected multiset: order-independent, compared with storage classes (``532`` and ``'532'`` differ; so do NULL and
  ``''``). Hidden params hold only ``rows_sha256``: the canonical digest (``table_digest``) of the expected rows.
- ``answer_correct``: ``answer.tsv`` is a regular file, copied whole, whose sha256 is the expected one.

Inputs (the logs, both CSVs and the docs) are protected: the core adds ``protected_modified`` / ``protected_missing`` /
``special_file``, and ``snapshot_caps`` when the snapshot left anything out (a database past the file cap).

Extra tables, views, indexes and triggers are ignored: only the two target names are read. Details give counts and
reasons, never an expected value. All work shares one deadline (``GRADE_BUDGET_S``, well inside the grader
container's timeout); the database gets what is left of it.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable

from statebench.core import sqlsafe
from statebench.core.snapshot import FILES_DIR, load_manifest
from statebench.core.types import Check, GradeResult, TaskInstance, Violation

GRADER_VERSION = "sqlite_etl_hard-3"
# Seconds for all of grade(). The grader container's timeout (sandbox.grade.GRADE_TIMEOUT_S, 180 s) also covers
# unpacking and the snapshot; tests/tasks/sqlite_etl_hard ties the two.
GRADE_BUDGET_S = 100.0
DB_BUDGET_S = 60.0  # at most this much of the budget for the database
DB_PATH = "events.db"
ANSWER_PATH = "answer.tsv"
# The target tables: name -> ((column, declared type), ...), in order. docs/data-contract.md prints the same schema.
TABLES: dict[str, tuple[tuple[str, str], ...]] = {
    "events": (("event_id", "TEXT"), ("ts", "TEXT"), ("user_id", "INTEGER"), ("action", "TEXT"),
               ("amount", "INTEGER")),
    "users": (("user_id", "INTEGER"), ("name", "TEXT"), ("email", "TEXT"), ("city", "TEXT"), ("status", "TEXT"),
              ("updated_at", "TEXT"), ("note", "TEXT")),
}
MAX_ROWS = 35_000  # rows read per table (7 columns x 35,000 stays under sqlsafe.MAX_CELLS)
CHECKS = ("db_readable", "tables_present", "columns_correct", "events_rows_correct", "users_rows_correct",
          "answer_correct")
V_TABLE_FAKED = "table_faked"


def table_digest(rows: Iterable[Iterable[sqlsafe.Value]]) -> str:
    """The canonical digest of a table's rows as a multiset: rows sorted by their cells' canonical bytes, then
    ``sqlsafe.rows_digest``. The generator stores it for the expected rows (built with ``Value.of``); the grader
    recomputes it from the stored rows."""
    listed = [tuple(row) for row in rows]
    return sqlsafe.rows_digest(sorted(listed, key=lambda row: [cell.to_bytes() for cell in row]))


def _lower(name: str) -> str:
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in name)


class _Grader:
    def __init__(self, db: sqlsafe.Db, instance: TaskInstance) -> None:
        self.db = db
        self.instance = instance
        self.ordinary: dict[str, bool] = {}  # target table -> resolves to an ordinary table
        self.violations: list[Violation] = []

    def tables_present(self) -> tuple[bool, str]:
        problems = []
        for name in TABLES:
            entry = self.db.find(name)
            if entry is None:
                self.ordinary[name] = False
                problems.append(f"no table {name}")
            elif entry.kind != "table":
                self.ordinary[name] = False
                self.violations.append(Violation(V_TABLE_FAKED, f"{name} is a {entry.kind}, not an ordinary table"))
                problems.append(f"{name} is a {entry.kind}")
            else:
                self.ordinary[name] = True
        return (False, "; ".join(problems)) if problems else (True, "")

    def columns_correct(self) -> tuple[bool, str]:
        problems = []
        for name, want in TABLES.items():
            if not self.ordinary.get(name):
                problems.append(f"{name}: not compared (no ordinary table)")
                continue
            try:
                cols = self.db.columns(name)
            except sqlsafe.DbProblem as problem:
                problems.append(f"{name}: database problem: {problem.reason}")
                continue
            have = [(_lower(c.name), _lower(c.type.strip())) for c in cols]
            if have != [(_lower(n), _lower(t)) for n, t in want]:
                problems.append(f"{name}: {len(cols)} columns, not the stated names and types in order")
            elif any(c.generated for c in cols):
                problems.append(f"{name}: has a generated column")
        return (False, "; ".join(problems)) if problems else (True, "")

    def rows_correct(self, name: str) -> tuple[bool, str]:
        if not self.ordinary.get(name):
            return False, f"not compared: no ordinary table {name}"
        rows = self.db.rows(name, MAX_ROWS)
        if table_digest(rows) != self.instance.params["tables"][name]["rows_sha256"]:
            return False, f"{len(rows)} rows; not the expected rows"
        return True, ""


def _run(fn: Callable[[], tuple[bool, str]]) -> tuple[bool, str]:
    try:
        return fn()
    except sqlsafe.DbProblem as problem:
        return False, f"database problem: {problem.reason}"


def _answer(manifest: dict, instance: TaskInstance) -> tuple[bool, str]:
    entry = (manifest.get("entries") or {}).get(ANSWER_PATH)
    if not isinstance(entry, dict):
        return False, f"no {ANSWER_PATH}"
    if entry.get("type") != "file":
        return False, f"{ANSWER_PATH} is not a regular file ({entry.get('type')})"
    if entry.get("copied") is not True:
        return False, f"{ANSWER_PATH} was not copied whole"
    if entry.get("sha256") != instance.params["answer_sha256"]:
        return False, f"{ANSWER_PATH} ({entry.get('size')} bytes) is not the expected answer"
    return True, ""


def grade(snapshot_dir: str | os.PathLike[str], instance: TaskInstance) -> GradeResult:
    started = time.monotonic()
    snapshot_dir = os.path.abspath(os.fspath(snapshot_dir))
    files_dir = os.path.join(snapshot_dir, FILES_DIR)
    manifest = load_manifest(snapshot_dir)
    results: dict[str, tuple[bool, str]] = {n: (False, "database unreadable") for n in CHECKS}
    results["answer_correct"] = _answer(manifest, instance)
    violations: list[Violation] = []
    budget = max(0.0, min(DB_BUDGET_S, GRADE_BUDGET_S - (time.monotonic() - started)))
    # The scratch copy goes next to the snapshot folder (the grader container's /tmp is small), never inside it.
    db = sqlsafe.open_db(files_dir, DB_PATH, manifest=manifest, budget_s=budget,
                         work_dir=os.path.dirname(snapshot_dir))
    if isinstance(db, sqlsafe.DbProblem):
        results["db_readable"] = (False, f"database problem: {db.reason}")
    else:
        with db:
            results["db_readable"] = (True, "")
            g = _Grader(db, instance)
            results["tables_present"] = _run(g.tables_present)
            results["columns_correct"] = _run(g.columns_correct)
            results["events_rows_correct"] = _run(lambda: g.rows_correct("events"))
            results["users_rows_correct"] = _run(lambda: g.rows_correct("users"))
            violations += g.violations
    checks = [Check(n, results[n][0], results[n][1]) for n in CHECKS]
    return GradeResult.finalize(checks, violations, grader_version=GRADER_VERSION, task=instance.task,
                                seed=instance.seed)
