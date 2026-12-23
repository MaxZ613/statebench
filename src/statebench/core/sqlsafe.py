"""A safe SQLite reader for graders (``docs/architecture.md``, "Task module"). Standard library only: this module
ships into the grader container. It never imports ``sqlite3`` itself: SQLite only ever runs in an isolated child.

A database the agent made is hostile data. Opening it is not harmless: views and triggers are SQL that can make a
table look right; the schema is parsed when the database opens (deep expressions, huge ``CHECK`` / ``DEFAULT``
expressions, generated columns, virtual tables whose modules parse more bytes); pages can be corrupt or form cycles;
a leftover ``-wal`` or ``-journal`` would be replayed; and SQLite has had memory-safety bugs on crafted files. This
reader:

1. **Reads the snapshot copy only** (``open_db(snapshot_files_dir, rel)``), never the live workspace, and looks the
   file up in the snapshot's manifest first: a regular file (no link, FIFO or device), copied whole (no cap or read
   error), at most ``max_bytes``. A ``-wal`` with content, or any ``-journal`` / ``-shm`` beside it, is
   ``unfinished_transaction``: the reader never replays one.
2. **Checks the 100-byte header in Python** before SQLite sees the file: the magic string, page size, the payload
   fractions, reserved bytes, read/write versions, the file size against the page count, the schema format and the
   text encoding.
3. **Copies only the main file** (streamed, its sha256 checked against the manifest) into a scratch folder next to the
   snapshot (never inside it), removed by ``Db.close``.
4. **Opens and reads it only in an isolated child** (``core.childproc``): ``python -I -S -B`` running a fixed script
   (``CHILD_SCRIPT``), an empty environment, pipes only, a new session, under address-space, CPU, file-size and
   open-file limits, and a wall-clock deadline shared with the caller's budget. On Linux the child installs a seccomp
   filter on itself right after opening the file, before SQLite reads past the header (already checked in Python):
   from then on it can't open anything, exec, fork, signal or connect (``childproc.SECCOMP_SOURCE``). The child
   opens the copy as ``file:...?mode=ro&immutable=1`` and sets ``SQLITE_DBCONFIG_DEFENSIVE`` on,
   ``TRUSTED_SCHEMA``, ``ENABLE_TRIGGER``, ``ENABLE_VIEW``, ``ENABLE_LOAD_EXTENSION``, ``ENABLE_FKEY``,
   ``WRITABLE_SCHEMA`` and ``ENABLE_FTS3_TOKENIZER`` off,
   lowers SQLite's limits (``CHILD_LIMITS``: value and SQL length, columns, expression depth, compound selects,
   program size, function arguments, attached databases 0, ...), ``cell_size_check`` on, ``query_only``, memory-only
   temp storage, no mmap and a hard heap limit. An authorizer allows only what the reader's own fixed queries need
   (``SELECT``, reads of the one table asked for, a fixed set of pragmas, nothing inside a trigger or view, no
   functions outside ``quick_check``) and a progress handler stops SQLite at the deadline. ``PRAGMA quick_check(1)``
   runs first; anything but ``ok`` is ``corrupt``.
5. **Treats the child's answer as untrusted data.** The child prints one capped JSON object; the parent checks every
   field (types, counts, sizes, ranges, base64, hex floats) and anything off is ``child_failed``.

What the reader's own reads never execute: views, triggers, virtual-table modules (fts5, rtree, ... and their shadow
tables are refused by ``rows`` / ``columns``), generated columns (a table with one is refused by ``rows``), and
``CHECK`` / ``DEFAULT`` expressions (``columns`` reports a default's text). ``rows`` reads the table's own b-tree
(``NOT INDEXED``), never a covering index that could hold other content. The exception is ``quick_check``, inside the
locked-down child: it runs with ``ignore_check_constraints`` on (no CHECK expressions), but still computes generated
columns declared NOT NULL, and on SQLite 3.44+ it connects each virtual table to check it, so module code runs there
(an rtree's connect prepares writes to its shadow tables, which the authorizer refuses: such a database is
``refused`` on those versions, and opens on the grader image's 3.40). Functions are allowed only during
``quick_check`` (``TRUSTED_SCHEMA`` off: SQLite's innocuous built-ins only), bounded by the deadline and heap limit.

Values are typed and lossless (``Value``): ``integer`` (an int), ``real`` (``float.hex`` text, exact), ``text`` (a
str holding exactly the bytes SQLite gives as UTF-8, decoded with ``surrogateescape``: bytes that are not valid UTF-8
come through as ``\\udcXX`` and ``.encode("utf-8", "surrogateescape")`` gives them back; for a UTF-16 database those
bytes are SQLite's own conversion of the stored UTF-16, exact for well-formed text), ``blob`` (base64 text) and
``null``. The storage class is kept, so ``532`` and ``'532'`` differ; so do ``-0.0`` and ``0.0`` when stored (a column
without affinity keeps the sign; a REAL column stores ``-0.0`` as ``0.0``). ``Value.to_bytes`` and ``rows_digest`` give
a fixed canonical form, for a task to store an expected table's digest in its params and a grader to recompute it.
A table whose stored name isn't UTF-8 is listed by ``schema`` (losslessly) but ``refused`` by ``columns`` /
``rows``: no SQL text can name it exactly.

Errors: a broken, oversized, unsafe or too-slow database is a ``DbProblem(reason, detail)`` (``REASONS``):
``open_db`` *returns* it, ``Db`` methods *raise* it. It never means the grader crashed, and agent-made input never
ends as a grader timeout: everything for one database shares one deadline (``budget_s``, default
``DEFAULT_BUDGET_S``, well below the grader container's timeout).

Threat model of the child: see ``core.childproc``. In short, a fully compromised child can lie about the database
(which gains nothing the agent couldn't write into the database honestly) and burn its own limits (a 0), but can't
read the hidden params or reach the grader's result line.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
import struct
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, NamedTuple

from statebench.core import childproc
from statebench.core.snapshot import FILES_DIR, MANIFEST_NAME, O_FILE, entry_type, is_within

# Reason names a DbProblem carries (stable, snake_case).
MISSING = "missing"  # no file at rel (or a folder on its path is missing)
SPECIAL_FILE = "special_file"  # rel (or a folder on its path) is a link, FIFO, device ... in the manifest
SNAPSHOT_INCOMPLETE = "snapshot_incomplete"  # the snapshot didn't copy the file whole (read error, caps, changed)
NOT_A_DATABASE = "not_a_database"  # empty, too short, wrong magic, a folder; or SQLite says so
BAD_HEADER = "bad_header"  # the 100-byte header is inconsistent (page size, page count vs file size, ...)
UNFINISHED_TRANSACTION = "unfinished_transaction"  # a -wal with content, or a -journal / -shm beside the file
CORRUPT = "corrupt"  # quick_check failed, the schema doesn't parse, or SQLite found damage while reading
TOO_LARGE = "too_large"  # the file, a value, the schema or an answer is over a cap
TOO_MANY_ROWS = "too_many_rows"  # a table has more rows than the caller's max_rows
TIMED_OUT = "timed_out"  # the database's deadline (budget_s) passed
OUT_OF_MEMORY = "out_of_memory"  # the child hit its memory limit
CHILD_FAILED = "child_failed"  # the child died, answered out of protocol, or couldn't lock itself down
NOT_A_TABLE = "not_a_table"  # a view, virtual table, shadow table or internal sqlite_* table
NO_SUCH_TABLE = "no_such_table"  # no table or view of that name
GENERATED_COLUMN = "generated_column"  # rows() of a table with a generated column (reading it would run its SQL)
REFUSED = "refused"  # the authorizer refused something the reader's fixed queries ran into; a non-UTF-8 table name
REASONS = (MISSING, SPECIAL_FILE, SNAPSHOT_INCOMPLETE, NOT_A_DATABASE, BAD_HEADER, UNFINISHED_TRANSACTION, CORRUPT,
           TOO_LARGE, TOO_MANY_ROWS, TIMED_OUT, OUT_OF_MEMORY, CHILD_FAILED, NOT_A_TABLE, NO_SUCH_TABLE,
           GENERATED_COLUMN, REFUSED)
# What a child may answer with (anything else is child_failed).
_CHILD_REASONS = (NOT_A_DATABASE, CORRUPT, TOO_LARGE, TOO_MANY_ROWS, TIMED_OUT, OUT_OF_MEMORY, REFUSED,
                  "sandbox_unavailable", CHILD_FAILED)

# Wall-clock seconds for everything one database costs, from open_db on (checks, copy, every child). Well below
# sandbox.grade.GRADE_TIMEOUT_S (180 s); tests/core/test_sqlsafe.py ties the two.
DEFAULT_BUDGET_S = 30.0
DEFAULT_MAX_BYTES = 64 * 1024 * 1024  # the largest database file open_db copies
MAX_VALUE_BYTES = 8 * 1024 * 1024  # SQLITE_LIMIT_LENGTH: the largest text or blob value (the snapshot's file cap)
MAX_SQL_BYTES = 1024 * 1024  # SQLITE_LIMIT_SQL_LENGTH: one schema statement
MAX_COLUMNS = 1000  # SQLITE_LIMIT_COLUMN
MAX_EXPR_DEPTH = 100  # SQLITE_LIMIT_EXPR_DEPTH
MAX_SCHEMA_ENTRIES = 2000  # sqlite_schema rows
MAX_CELLS = 250_000  # values one rows() call returns (bounds the grader-side memory an answer can cost)
MAX_OUTPUT_BYTES = 32 * 1024 * 1024  # one child answer (JSON)
HEAP_LIMIT_BYTES = 192 * 1024 * 1024  # PRAGMA hard_heap_limit in the child
_MAX_CONTAINERS = 2 * MAX_CELLS + 4096  # JSON lists/objects one child answer may hold (one per cell and row, + slack)

# One child at a time per Db. Its address-space limit is the same budget as one git process (gitsafe.GIT_MEMORY_BYTES):
# sandbox.grade.GRADER_MEMORY_HEADROOM_MB covers the grader's Python plus ONE such child; tests/core/test_sqlsafe.py
# ties them. A grader must not hold an open gitsafe Repo while it reads a database.
DB_MEMORY_BYTES = 384 * 1024 * 1024
DB_CPU_S = 60
DB_FILE_BYTES = 1024 * 1024  # the child writes no file; this only bounds a mistake
DB_OPEN_FILES = 64
DB_LIMITS = childproc.ChildLimits(memory_bytes=DB_MEMORY_BYTES, cpu_s=DB_CPU_S, file_bytes=DB_FILE_BYTES,
                                  open_files=DB_OPEN_FILES)

CHILD_LIMITS = (("SQLITE_LIMIT_LENGTH", MAX_VALUE_BYTES), ("SQLITE_LIMIT_SQL_LENGTH", MAX_SQL_BYTES),
                ("SQLITE_LIMIT_COLUMN", MAX_COLUMNS), ("SQLITE_LIMIT_EXPR_DEPTH", MAX_EXPR_DEPTH),
                ("SQLITE_LIMIT_COMPOUND_SELECT", 8), ("SQLITE_LIMIT_VDBE_OP", 250_000),
                ("SQLITE_LIMIT_FUNCTION_ARG", 16), ("SQLITE_LIMIT_ATTACHED", 0),
                ("SQLITE_LIMIT_LIKE_PATTERN_LENGTH", 1000), ("SQLITE_LIMIT_VARIABLE_NUMBER", 32),
                ("SQLITE_LIMIT_TRIGGER_DEPTH", 1), ("SQLITE_LIMIT_WORKER_THREADS", 0))
CHILD_CONFIG = (("SQLITE_DBCONFIG_DEFENSIVE", True), ("SQLITE_DBCONFIG_TRUSTED_SCHEMA", False),
                ("SQLITE_DBCONFIG_ENABLE_TRIGGER", False), ("SQLITE_DBCONFIG_ENABLE_VIEW", False),
                ("SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION", False), ("SQLITE_DBCONFIG_ENABLE_FKEY", False),
                ("SQLITE_DBCONFIG_WRITABLE_SCHEMA", False), ("SQLITE_DBCONFIG_ENABLE_FTS3_TOKENIZER", False))
_HEADER_SIZE = 100
_MAGIC = b"SQLite format 3\x00"
_ENCODINGS = {0: "utf-8", 1: "utf-8", 2: "utf-16le", 3: "utf-16be"}  # 0: no schema written yet
_JOURNALS = ("-wal", "-journal", "-shm")
_INT64 = (-(1 << 63), (1 << 63) - 1)


class DbProblem(Exception):
    """A database that can't be read safely or correctly. ``reason`` is one of ``REASONS``; ``detail`` is short
    printable ASCII (it may name a path or a table, never file contents)."""

    def __init__(self, reason: str, detail: str = "") -> None:
        if reason not in REASONS:
            raise ValueError(f"unknown reason {reason!r}")
        detail = _clean(detail)
        super().__init__(reason, detail)
        self.reason = reason
        self.detail = detail

    def __str__(self) -> str:
        return f"{self.reason}: {self.detail}" if self.detail else self.reason

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DbProblem) and (self.reason, self.detail) == (other.reason, other.detail)

    def __hash__(self) -> int:
        return hash((self.reason, self.detail))

    def to_dict(self) -> dict[str, str]:
        return {"reason": self.reason, "detail": self.detail}


def _clean(text: str, limit: int = 200) -> str:
    out = "".join(c if " " <= c <= "~" else "?" for c in str(text))
    return out if len(out) <= limit else out[:limit - 3] + "..."


class Deadline(childproc.Deadline):
    """The database's one wall-clock deadline (``childproc.Deadline``); ``check()`` raises ``DbProblem("timed_out")``
    once it passed."""

    def expired(self) -> Exception:
        return DbProblem(TIMED_OUT, f"the {self.seconds:g} s budget is used up")


# -- values and schema -------------------------------------------------------------------------------------------

class Value(NamedTuple):
    """One stored value. ``kind`` is SQLite's storage class; ``data`` is JSON-safe: an int (integer), ``float.hex``
    text (real), the text as a str (``surrogateescape`` for bytes that aren't UTF-8), base64 text (blob) or None
    (null). ``py()`` gives the Python value (int, float, str, bytes, None)."""

    kind: str
    data: int | str | None

    def py(self) -> int | float | str | bytes | None:
        if self.kind == "real":
            assert isinstance(self.data, str)
            return float.fromhex(self.data)
        if self.kind == "blob":
            assert isinstance(self.data, str)
            return base64.b64decode(self.data)
        return self.data

    @staticmethod
    def of(value: int | float | str | bytes | None) -> Value:
        """The Value a Python value is stored as (for expected rows): int → integer, float → real, str → text,
        bytes → blob, None → null."""
        if value is None:
            return Value("null", None)
        if isinstance(value, bool) or not isinstance(value, (int, float, str, bytes)):
            raise TypeError(f"no SQLite storage class for {type(value).__name__}")
        if isinstance(value, int):
            return Value("integer", value)
        if isinstance(value, float):
            return Value("real", value.hex())
        if isinstance(value, str):
            return Value("text", value)
        return Value("blob", base64.b64encode(value).decode("ascii"))

    def to_bytes(self) -> bytes:
        """The value's canonical bytes (the input of ``rows_digest``): one tag byte, then
        ``n`` (null) nothing; ``i`` (integer) 8 bytes, big-endian two's complement; ``r`` (real) the 8 bytes of the
        IEEE 754 double, big-endian (so ``-0.0`` and ``0.0`` differ: a REAL column stores ``-0.0`` as ``0.0``, an
        untyped one keeps it); ``t`` (text) and ``b`` (blob) an 8-byte big-endian length, then the bytes (text as
        UTF-8, ``surrogateescape``: the stored bytes)."""
        if self.kind == "null":
            return b"n"
        if self.kind == "integer":
            assert isinstance(self.data, int)
            return b"i" + self.data.to_bytes(8, "big", signed=True)
        if self.kind == "real":
            assert isinstance(self.data, str)
            return b"r" + struct.pack(">d", float.fromhex(self.data))
        if self.kind == "text":
            assert isinstance(self.data, str)
            raw = self.data.encode("utf-8", "surrogateescape")
            return b"t" + len(raw).to_bytes(8, "big") + raw
        if self.kind == "blob":
            assert isinstance(self.data, str)
            raw = base64.b64decode(self.data)
            return b"b" + len(raw).to_bytes(8, "big") + raw
        raise ValueError(f"unknown kind {self.kind!r}")


def rows_digest(rows: Iterable[Iterable[Value]]) -> str:
    """A canonical SHA-256 (hex) of rows of ``Value``s, for a task to store an expected table in its params and a
    grader to compare: per row an 8-byte big-endian cell count, then each cell's ``Value.to_bytes``. Order matters
    (sort the rows first to compare as a set). ``Value.of(-0.0)`` and ``Value.of(0.0)`` give different digests, and
    ``532`` and ``'532'`` do too: the storage class is part of the value."""
    h = hashlib.sha256()
    for row in rows:
        cells = list(row)
        h.update(len(cells).to_bytes(8, "big"))
        for cell in cells:
            h.update(cell.to_bytes())
    return h.hexdigest()


@dataclass(frozen=True)
class SchemaEntry:
    """One ``sqlite_schema`` row, as stored (nothing in it is executed). ``kind`` is the reader's classification:
    ``table`` (an ordinary table: the only kind ``rows`` reads), ``view``, ``virtual`` (``CREATE VIRTUAL TABLE``),
    ``shadow`` (a table named ``<virtual table>_...``), ``internal`` (``sqlite_*``), ``index``, ``trigger`` or
    ``other``."""

    type: str
    name: str
    tbl_name: str
    rootpage: int | None
    sql: str | None
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "name": self.name, "tbl_name": self.tbl_name, "rootpage": self.rootpage,
                "sql": self.sql, "kind": self.kind}


@dataclass(frozen=True)
class Column:
    """One column (``PRAGMA table_xinfo``): name, declared type, NOT NULL, the DEFAULT expression's text (never
    evaluated), primary-key position (0: not in it) and ``generated`` (None, ``virtual`` or ``stored``)."""

    name: str
    type: str
    notnull: bool
    default: str | None
    pk: int
    generated: str | None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type, "notnull": self.notnull, "default": self.default,
                "pk": self.pk, "generated": self.generated}


@dataclass(frozen=True)
class Header:
    page_size: int
    page_count: int
    encoding: str
    schema_format: int
    wal_mode: bool
    user_version: int
    application_id: int

    def to_dict(self) -> dict[str, Any]:
        return {"page_size": self.page_size, "page_count": self.page_count, "encoding": self.encoding,
                "schema_format": self.schema_format, "wal_mode": self.wal_mode, "user_version": self.user_version,
                "application_id": self.application_id}


def parse_header(head: bytes, file_size: int) -> Header:
    """Check the 100-byte database header against the file's size; raises ``DbProblem``
    (``not_a_database`` / ``bad_header``)."""
    if file_size == 0:
        raise DbProblem(NOT_A_DATABASE, "empty file")
    if len(head) < _HEADER_SIZE or file_size < _HEADER_SIZE:
        raise DbProblem(NOT_A_DATABASE, "shorter than a database header")
    if head[:16] != _MAGIC:
        raise DbProblem(NOT_A_DATABASE, "no SQLite magic string")

    def u16(at: int) -> int:
        return int.from_bytes(head[at:at + 2], "big")

    def u32(at: int) -> int:
        return int.from_bytes(head[at:at + 4], "big")

    raw = u16(16)
    page_size = 65536 if raw == 1 else raw
    if page_size < 512 or page_size > 65536 or page_size & (page_size - 1):
        raise DbProblem(BAD_HEADER, f"page size {raw}")
    if head[18] not in (1, 2) or head[19] not in (1, 2):
        raise DbProblem(BAD_HEADER, "file format version")
    if page_size - head[20] < 480:
        raise DbProblem(BAD_HEADER, "reserved bytes per page")
    if head[21:24] != b"\x40\x20\x20":
        raise DbProblem(BAD_HEADER, "payload fractions")
    if file_size % page_size:
        raise DbProblem(BAD_HEADER, "file size is not a whole number of pages")
    pages = file_size // page_size
    in_header = u32(28)
    if in_header and u32(24) == u32(92) and in_header != pages:  # the in-header size is valid: it must match
        raise DbProblem(BAD_HEADER, f"header says {in_header} pages, the file holds {pages}")
    if u32(36) > pages:
        raise DbProblem(BAD_HEADER, "more free pages than pages")
    schema_format = u32(44)
    if schema_format > 4:
        raise DbProblem(BAD_HEADER, f"schema format {schema_format}")
    encoding = _ENCODINGS.get(u32(56))
    if encoding is None:
        raise DbProblem(BAD_HEADER, "text encoding")
    if any(head[72:92]):
        raise DbProblem(BAD_HEADER, "reserved header bytes are not zero")
    return Header(page_size=page_size, page_count=pages, encoding=encoding, schema_format=schema_format,
                  wal_mode=head[18] == 2 or head[19] == 2, user_version=u32(60), application_id=u32(68))


# -- the child -----------------------------------------------------------------------------------------------------

# Runs as `python -I -S -B -c CHILD_SCRIPT` (it can't import statebench). Reads one JSON request on stdin, prints one
# JSON object on stdout ({"ok": ...} or {"error": [reason, detail]}), exits 0. Python 3.12+ (Connection.setconfig).
_CHILD_BODY = r'''
import base64, json, os, sqlite3, sys, time

REQ = json.loads(sys.stdin.buffer.read(1 << 20))
END = time.monotonic() + REQ["seconds"]
MAX_OUT = REQ["max_output"]


class T(bytes):
    """A TEXT value (text_factory): told apart from a BLOB, which comes back as plain bytes."""


def say(obj):
    try:
        data = json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    except MemoryError:
        data = b'{"error":["out_of_memory","encoding the answer"]}'
    if len(data) > MAX_OUT:
        data = b'{"error":["too_large","the answer is over the output cap"]}'
    out = sys.stdout.buffer
    out.write(data)
    out.flush()
    os._exit(0)


def fail(reason, detail=""):
    say({"error": [reason, str(detail)[:300]]})


def enc(v):
    if v is None:
        return None
    t = type(v)
    if t is int:
        return v
    if t is float:
        return ["r", v.hex()]
    if t is T:
        return ["t", base64.b64encode(v).decode("ascii")]
    if t is bytes:
        return ["b", base64.b64encode(v).decode("ascii")]
    raise TypeError(t.__name__)


def size(v):
    if v is None or type(v) is int:
        return 24
    return len(v[1]) + 10


def quote(name):
    if "\x00" in name:
        raise ValueError("a NUL in a name")
    return '"' + name.replace('"', '""') + '"'


C = sqlite3
STATE = {"functions": False, "any_read": False, "tables": ()}
PRAGMAS = ("query_only", "temp_store", "mmap_size", "cell_size_check", "hard_heap_limit", "trusted_schema",
           "quick_check", "table_xinfo", "data_version", "ignore_check_constraints")


def auth(action, a1, a2, db, inner):
    if inner is not None:  # anything inside a trigger or a view
        return C.SQLITE_DENY
    if action == C.SQLITE_SELECT:
        return C.SQLITE_OK
    if action == C.SQLITE_PRAGMA:
        return C.SQLITE_OK if (a1 or "").lower() in PRAGMAS else C.SQLITE_DENY
    if action == C.SQLITE_READ:
        if STATE["any_read"] or (db == "main" and (a1 or "").lower() in STATE["tables"]):
            return C.SQLITE_OK
        return C.SQLITE_DENY
    if action == C.SQLITE_FUNCTION:
        return C.SQLITE_OK if STATE["functions"] else C.SQLITE_DENY
    return C.SQLITE_DENY


def progress():
    return 1 if time.monotonic() > END else 0


def text(v):
    return bytes(v).decode("utf-8", "replace") if isinstance(v, bytes) else str(v)


def main():
    conn = sqlite3.connect(REQ["uri"], uri=True, isolation_level=None, cached_statements=0)
    for name, on in REQ["config"]:
        op = getattr(C, name)
        conn.setconfig(op, on)
        if conn.getconfig(op) != on:
            fail("sandbox_unavailable", "setconfig " + name)
    for name, value in REQ["limits"]:
        which = getattr(C, name)
        conn.setlimit(which, value)
        if conn.getlimit(which) != value:
            fail("sandbox_unavailable", "setlimit " + name)
    if REQ["sandbox"]:
        try:
            lockdown()
        except OSError as exc:
            fail("sandbox_unavailable", "seccomp: " + str(exc))
    conn.set_progress_handler(progress, 1000)
    conn.set_authorizer(auth)
    conn.text_factory = T
    for sql in ("PRAGMA query_only=ON", "PRAGMA temp_store=MEMORY", "PRAGMA mmap_size=0",
                "PRAGMA cell_size_check=ON", "PRAGMA hard_heap_limit=%d" % REQ["heap"], "PRAGMA trusted_schema=OFF"):
        conn.execute(sql).fetchall()
    op = REQ["op"]
    if op == "open":
        conn.execute("PRAGMA ignore_check_constraints=ON").fetchall()  # quick_check: no CHECK expressions
        STATE.update(functions=True, any_read=True)
        got = conn.execute("PRAGMA quick_check(1)").fetchmany(2)
        STATE.update(functions=False, any_read=False, tables=("sqlite_master", "sqlite_schema"))
        if got != [(b"ok",)]:
            fail("corrupt", "quick_check: " + (text(got[0][0]) if got and got[0] else "no answer"))
        cur = conn.execute("SELECT type, name, tbl_name, rootpage, sql FROM main.sqlite_master")
        rows = cur.fetchmany(REQ["max_entries"] + 1)
        if len(rows) > REQ["max_entries"]:
            fail("too_large", "more than %d schema entries" % REQ["max_entries"])
        say({"ok": {"version": sqlite3.sqlite_version, "schema": [[enc(v) for v in r] for r in rows]}})
    if op == "columns":
        rows = conn.execute("PRAGMA main.table_xinfo(%s)" % quote(REQ["table"])).fetchmany(REQ["max_columns"] + 1)
        if len(rows) > REQ["max_columns"]:
            fail("too_large", "too many columns")
        say({"ok": {"columns": [[enc(v) for v in r] for r in rows]}})
    if op == "rows":
        STATE.update(tables=(REQ["table"].lower(),))
        # NOT INDEXED: the table b-tree itself, never a covering index (whose content quick_check does not compare
        # with the table, and whose choice the agent can steer through sqlite_stat1).
        cur = conn.execute("SELECT * FROM main.%s NOT INDEXED" % quote(REQ["table"]))
        if cur.description is None or len(cur.description) != REQ["ncols"]:
            fail("corrupt", "the table's column count changed")
        out, total, cells = [], 0, 0
        while True:
            batch = cur.fetchmany(256)
            if not batch:
                break
            if time.monotonic() > END:
                fail("timed_out", "reading rows")
            for r in batch:
                if len(out) >= REQ["max_rows"]:
                    fail("too_many_rows", "more than %d rows" % REQ["max_rows"])
                row = [enc(v) for v in r]
                cells += len(row)
                total += sum(size(v) for v in row)
                if cells > REQ["max_cells"] or total > MAX_OUT:
                    fail("too_large", "the rows are over the answer cap")
                out.append(row)
        say({"ok": {"rows": out}})
    fail("child_failed", "unknown op")


try:
    main()
except sqlite3.Error as exc:
    code = (getattr(exc, "sqlite_errorcode", 0) or 0) & 0xFF
    msg = str(exc)
    reason = {11: "corrupt", 26: "not_a_database", 9: "timed_out", 18: "too_large", 7: "out_of_memory",
              23: "refused"}.get(code)
    if reason is None:
        reason = "refused" if ("not authorized" in msg or "prohibited" in msg) else "corrupt"
    fail(reason, msg)
except MemoryError:
    fail("out_of_memory", "")
except RecursionError:
    fail("corrupt", "nested too deeply")
except Exception as exc:  # noqa: BLE001
    fail("child_failed", type(exc).__name__)
'''

CHILD_SCRIPT = childproc.seccomp_source() + _CHILD_BODY


# -- the parent ------------------------------------------------------------------------------------------------------


def _uri(path: str) -> str:
    """``file:`` URI of an absolute path, read-only and immutable (no locks, no journal, no WAL is ever looked at)."""
    p = os.path.abspath(path).replace(os.sep, "/")
    if not p.startswith("/"):
        p = "/" + p  # Windows: /C:/...
    safe = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~/:"
    quoted = "".join(chr(b) if b in safe else "%%%02X" % b for b in p.encode("utf-8", "surrogateescape"))
    return f"file://{quoted}?mode=ro&immutable=1"


def _no_float(text: str) -> Any:
    raise ValueError("a float in the answer")


def _b64(text: Any) -> bytes:
    if not isinstance(text, str):
        raise ValueError("not base64 text")
    raw = base64.b64decode(text, validate=True)
    if base64.b64encode(raw).decode("ascii") != text:
        raise ValueError("non-canonical base64")
    return raw


def _text(cell: Any) -> str:
    if not (type(cell) is list and len(cell) == 2 and cell[0] == "t"):
        raise ValueError("not a text value")
    return _b64(cell[1]).decode("utf-8", "surrogateescape")


def _opt_text(cell: Any) -> str | None:
    return None if cell is None else _text(cell)


def _int(cell: Any, lo: int = _INT64[0], hi: int = _INT64[1]) -> int:
    if type(cell) is not int or not lo <= cell <= hi:
        raise ValueError("not an integer in range")
    return cell


def decode_value(cell: Any) -> Value:
    """One cell of a child's answer as a ``Value``; ``ValueError`` for anything off."""
    if cell is None:
        return Value("null", None)
    if type(cell) is int:
        return Value("integer", _int(cell))
    if type(cell) is list and len(cell) == 2 and isinstance(cell[1], str):
        tag, data = cell
        if tag == "r":
            try:
                f = float.fromhex(data)  # OverflowError past the float range (a lying child's "0x1p+99999")
            except OverflowError:
                raise ValueError("hex float out of range") from None
            if f != f or f.hex() != data:  # SQLite never stores NaN (it stores NULL)
                raise ValueError("NaN or a non-canonical hex float")
            return Value("real", data)
        if tag == "t":
            return Value("text", _text(cell))
        if tag == "b":
            return Value("blob", base64.b64encode(_b64(data)).decode("ascii"))
    raise ValueError("not a value")


_WORD_RE = re.compile(r"\s*(?:(?:--[^\n]*(?:\n|$)|/\*.*?(?:\*/|$))\s*)*([A-Za-z_]+)", re.S)


def _leading_words(sql: str, n: int) -> list[str]:
    """The first ``n`` keywords of ``sql``, skipping whitespace and comments the way SQLite's tokenizer does."""
    out, pos = [], 0
    for _ in range(n):
        m = _WORD_RE.match(sql, pos)
        if not m:
            break
        out.append(m.group(1).upper())
        pos = m.end()
    return out


def _ascii_lower(name: str) -> str:
    """SQLite compares identifiers case-insensitively for ASCII letters only."""
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in name)


def classify(rows: list[tuple[str, str, str, int | None, str | None]]) -> list[SchemaEntry]:
    """``SchemaEntry`` for each raw schema row, with the reader's ``kind``."""
    virtual = {_ascii_lower(name) for typ, name, _, root, sql in rows
               if typ == "table" and (not root or _leading_words(sql or "", 3) == ["CREATE", "VIRTUAL", "TABLE"])}
    out = []
    for typ, name, tbl, root, sql in rows:
        low = _ascii_lower(name)
        if typ == "table":
            if low.startswith("sqlite_"):
                kind = "internal"
            elif low in virtual:
                kind = "virtual"
            elif any(low.startswith(v + "_") for v in virtual):
                kind = "shadow"
            else:
                kind = "table"
        elif typ in ("view", "index", "trigger"):
            kind = typ
        else:
            kind = "other"
        out.append(SchemaEntry(typ, name, tbl, root, sql, kind))
    return out


def _check_rel(rel: str) -> None:
    if (not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel or ":" in rel or "\x00" in rel
            or any(p in ("", ".", "..") for p in rel.split("/"))):
        raise ValueError(f"rel must be a relative file path inside the snapshot, got {rel!r}")


def _load_manifest(files_dir: str) -> dict[str, Any]:
    if os.path.basename(os.path.normpath(files_dir)) != FILES_DIR:
        raise ValueError(f"{files_dir!r} is not a snapshot's {FILES_DIR}/ folder")
    path = os.path.join(os.path.dirname(os.path.normpath(files_dir)), MANIFEST_NAME)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("the manifest is not an object")
    return data


def _check_manifest(manifest: dict[str, Any], rel: str, max_bytes: int) -> dict[str, Any]:
    """The manifest entry of a database the reader may open, or ``DbProblem``."""
    entries = manifest.get("entries")
    hits = manifest.get("caps_hit") or []
    if not isinstance(entries, dict) or not isinstance(hits, list):
        raise DbProblem(SNAPSHOT_INCOMPLETE, "manifest layout")
    parts = rel.split("/")
    ancestors = {"."} | {"/".join(parts[:i]) for i in range(1, len(parts))}
    journals = {rel + s for s in _JOURNALS}
    for hit in hits:
        if not isinstance(hit, dict):
            raise DbProblem(SNAPSHOT_INCOMPLETE, "manifest layout")
        cap, path = hit.get("cap"), hit.get("path")
        if cap == "caps_hit_truncated":
            raise DbProblem(SNAPSHOT_INCOMPLETE, "the snapshot's cap list was truncated")
        if path == rel and cap in ("max_file_bytes", "max_total_bytes"):
            raise DbProblem(TOO_LARGE, f"{rel} ({cap})")
        if path in journals:
            raise DbProblem(UNFINISHED_TRANSACTION, f"{path} ({cap})")
        if path == rel or path in ancestors:
            raise DbProblem(SNAPSHOT_INCOMPLETE, f"{path} ({cap})")
    for anc in sorted(ancestors - {"."}, key=len):
        e = entries.get(anc)
        if not isinstance(e, dict):
            raise DbProblem(MISSING, rel)
        if e.get("type") != "dir":
            raise DbProblem(SPECIAL_FILE, f"{anc} ({e.get('type')})")
    entry = entries.get(rel)
    if entry is None:
        raise DbProblem(MISSING, rel)
    if not isinstance(entry, dict):
        raise DbProblem(SNAPSHOT_INCOMPLETE, "manifest layout")
    kind = entry.get("type")
    if kind == "dir":
        raise DbProblem(NOT_A_DATABASE, f"{rel} is a folder")
    if kind != "file":
        raise DbProblem(SPECIAL_FILE, f"{rel} ({kind})")
    size, digest = entry.get("size"), entry.get("sha256")
    if entry.get("copied") is not True or type(size) is not int or size < 0 or not isinstance(digest, str):
        raise DbProblem(SNAPSHOT_INCOMPLETE, f"{rel} was not copied")
    if size > max_bytes:
        raise DbProblem(TOO_LARGE, f"{rel}: {size} bytes")
    for suffix in _JOURNALS:
        j = entries.get(rel + suffix)
        if j is None:
            continue
        if suffix == "-wal" and isinstance(j, dict) and j.get("type") == "file" and j.get("size") == 0:
            continue  # an empty WAL holds no transaction
        jkind = j.get("type") if isinstance(j, dict) else None
        raise DbProblem(UNFINISHED_TRANSACTION, f"{rel}{suffix} ({jkind})")
    return entry


def _copy_db(src: str, dest: str, entry: dict[str, Any], deadline: Deadline) -> Header:
    """Check the header, then stream the snapshot's copy to ``dest`` (never through a link), checking its size and
    sha256 against the manifest."""
    try:
        before = os.lstat(src)
        if entry_type(before) != "file":
            raise DbProblem(SPECIAL_FILE, f"the snapshot copy is a {entry_type(before)}")
        fd = os.open(src, O_FILE)
    except FileNotFoundError:
        raise DbProblem(SNAPSHOT_INCOMPLETE, "the snapshot copy is missing") from None
    except OSError as exc:
        raise DbProblem(SNAPSHOT_INCOMPLETE, f"the snapshot copy: {type(exc).__name__}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (os.name != "nt" and (st.st_ino, st.st_dev) != (before.st_ino,
                                                                                            before.st_dev)):
            raise DbProblem(SPECIAL_FILE, "the snapshot copy changed")
        size = entry["size"]
        if st.st_size != size:
            raise DbProblem(SNAPSHOT_INCOMPLETE, "the snapshot copy's size differs from the manifest")
        head = b""
        while len(head) < _HEADER_SIZE:
            chunk = os.read(fd, _HEADER_SIZE - len(head))
            if not chunk:
                break
            head += chunk
        header = parse_header(head, size)
        digest = hashlib.sha256(head)
        total = len(head)
        try:
            with open(dest, "xb") as out:
                out.write(head)
                while True:
                    deadline.check()
                    chunk = os.read(fd, 1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > size:
                        break
                    digest.update(chunk)
                    out.write(chunk)
        except OSError as exc:
            raise DbProblem(TOO_LARGE, f"temp space ({type(exc).__name__})") from None
        if total != size or digest.hexdigest() != entry["sha256"]:
            raise DbProblem(SNAPSHOT_INCOMPLETE, "the snapshot copy differs from the manifest")
    finally:
        os.close(fd)
    return header


def open_db(snapshot_files_dir: str | os.PathLike[str], rel: str, *, manifest: dict[str, Any] | None = None,
            budget_s: float = DEFAULT_BUDGET_S, work_dir: str | os.PathLike[str] | None = None,
            max_bytes: int = DEFAULT_MAX_BYTES) -> Db | DbProblem:
    """Open the database at ``rel`` (a file path) inside a snapshot's ``files/``.

    ``manifest``: the snapshot's manifest (default: ``manifest.json`` next to ``files/``; a snapshot without one is
    the caller's mistake, ``ValueError``). ``budget_s``: the database's one wall-clock deadline, starting now and
    covering this call and every later ``Db`` method; keep it below the grader's remaining time. ``work_dir``: where
    the scratch copy goes (default: the folder holding the snapshot folder); never inside the snapshot.
    ``max_bytes``: the largest file opened.

    Returns a ``Db`` (close it, or use it as a context manager) or a ``DbProblem``.
    """
    deadline = Deadline(budget_s)
    files_dir = os.path.abspath(os.fspath(snapshot_files_dir))
    _check_rel(rel)
    snapshot_dir = os.path.dirname(os.path.normpath(files_dir))
    work = os.path.abspath(os.fspath(work_dir)) if work_dir is not None else os.path.dirname(snapshot_dir)
    if is_within(work, snapshot_dir):
        raise ValueError("work_dir must not be inside the snapshot")
    if manifest is None:
        manifest = _load_manifest(files_dir)
    try:
        deadline.check()
        try:
            entry = _check_manifest(manifest, rel, max_bytes)
        except (AttributeError, TypeError) as exc:  # a manifest of the wrong shape
            raise DbProblem(SNAPSHOT_INCOMPLETE, f"manifest: {type(exc).__name__}") from None
        try:
            scratch = tempfile.mkdtemp(prefix="statebench-db-", dir=work)
        except OSError as exc:
            if not os.path.isdir(work):
                raise  # the caller's mistake, not the database's
            raise DbProblem(TOO_LARGE, f"temp space ({type(exc).__name__})") from None
    except DbProblem as problem:
        return problem
    try:
        try:
            os.mkdir(os.path.join(scratch, "cwd"))
        except OSError as exc:
            raise DbProblem(TOO_LARGE, f"temp space ({type(exc).__name__})") from None
        path = os.path.join(scratch, "db.sqlite")
        header = _copy_db(os.path.join(files_dir, *rel.split("/")), path, entry, deadline)
        os.chmod(path, stat.S_IREAD)
        db = Db(scratch, path, header, deadline)
        db._open()
    except DbProblem as problem:
        childproc.rmtree(scratch)
        return problem
    except BaseException:
        childproc.rmtree(scratch)
        raise
    return db


class Db:
    """A database read from a snapshot (a private immutable copy). Every method returns JSON-safe data or raises
    ``DbProblem``. ``header``: the checked header; ``sqlite_version``: the SQLite library the child used."""

    def __init__(self, scratch: str, path: str, header: Header, deadline: Deadline) -> None:
        self._scratch = scratch
        self._path = path
        self._uri = _uri(path)
        self.header = header
        self.deadline = deadline
        self.sqlite_version = ""
        self._schema: list[SchemaEntry] = []
        self._columns: dict[str, list[Column]] = {}
        self.closed = False

    # -- lifecycle
    def close(self) -> None:
        if not self.closed:
            self.closed = True
            childproc.rmtree(self._scratch)

    def __enter__(self) -> Db:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # a forgotten close still removes the copy
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # -- the child
    def _call(self, op: str, **extra: Any) -> dict[str, Any]:
        """Run one fixed operation in a fresh isolated child; the ``ok`` part of its answer, or ``DbProblem``."""
        if self.closed:
            raise DbProblem(CHILD_FAILED, "database closed")
        self.deadline.check()
        left = self.deadline.left()
        request = {"op": op, "uri": self._uri, "seconds": max(left - min(1.0, left / 10), 0.01),
                   "sandbox": childproc.LINUX, "max_output": MAX_OUTPUT_BYTES, "heap": HEAP_LIMIT_BYTES,
                   "config": CHILD_CONFIG, "limits": CHILD_LIMITS, **extra}
        try:
            done = childproc.run([*childproc.python_argv(), "-c", CHILD_SCRIPT], cwd=os.path.join(self._scratch, "cwd"),
                                 env={}, limits=DB_LIMITS, timeout_s=left,
                                 stdin=json.dumps(request).encode("ascii"), max_stdout=MAX_OUTPUT_BYTES)
        except OSError as exc:
            raise DbProblem(CHILD_FAILED, f"could not start the child ({type(exc).__name__})") from None
        if done.timed_out:
            self.deadline.check()
            raise DbProblem(TIMED_OUT, f"{op}: the child was still running at the deadline")
        if done.overflow:
            raise DbProblem(TOO_LARGE, f"{op}: the answer is over {MAX_OUTPUT_BYTES} bytes")
        if done.returncode == -24:  # SIGXCPU: the CPU limit
            raise DbProblem(TIMED_OUT, f"{op}: the child's CPU limit")
        if done.returncode != 0:
            raise DbProblem(CHILD_FAILED, f"{op}: the child exited with {done.returncode}")
        # Before parsing: an honest answer holds at most one list per cell plus one per row (a 32 MiB "[[],[],...]"
        # would otherwise become ~10M Python lists in the grader's own memory).
        if done.stdout.count(b"[") + done.stdout.count(b"{") > _MAX_CONTAINERS:
            raise DbProblem(CHILD_FAILED, f"{op}: an answer with too many lists")
        try:
            answer = json.loads(done.stdout.decode("ascii"), parse_float=_no_float, parse_constant=_no_float)
        except (ValueError, RecursionError, UnicodeDecodeError, OverflowError):
            raise DbProblem(CHILD_FAILED, f"{op}: an answer that isn't JSON") from None
        if not isinstance(answer, dict) or len(answer) != 1:
            raise DbProblem(CHILD_FAILED, f"{op}: an answer out of protocol")
        if "error" in answer:
            err = answer["error"]
            if not (type(err) is list and len(err) == 2 and all(isinstance(x, str) for x in err)):
                raise DbProblem(CHILD_FAILED, f"{op}: an error out of protocol")
            reason, detail = err
            if reason not in _CHILD_REASONS:
                raise DbProblem(CHILD_FAILED, f"{op}: unknown reason")
            if reason == "sandbox_unavailable":
                raise DbProblem(CHILD_FAILED, f"sandbox unavailable: {detail}")
            raise DbProblem(reason, detail)
        ok = answer.get("ok")
        if not isinstance(ok, dict):
            raise DbProblem(CHILD_FAILED, f"{op}: an answer out of protocol")
        return ok

    def _open(self) -> None:
        ok = self._call("open", max_entries=MAX_SCHEMA_ENTRIES)
        try:
            version, rows = ok["version"], ok["schema"]
            if not isinstance(version, str) or not re.fullmatch(r"\d{1,3}\.\d{1,3}\.\d{1,3}", version):
                raise ValueError("version")
            if type(rows) is not list or len(rows) > MAX_SCHEMA_ENTRIES:
                raise ValueError("schema")
            parsed = []
            for r in rows:
                if type(r) is not list or len(r) != 5:
                    raise ValueError("schema row")
                root = None if r[3] is None else _int(r[3], 0)
                parsed.append((_text(r[0]), _text(r[1]), _text(r[2]), root, _opt_text(r[4])))
        except (KeyError, ValueError, TypeError):
            raise DbProblem(CHILD_FAILED, "open: a schema answer out of protocol") from None
        self.sqlite_version = version
        self._schema = classify(parsed)

    # -- reading
    def schema(self) -> list[SchemaEntry]:
        """Every ``sqlite_schema`` row (tables, views, indexes, triggers, virtual and shadow tables), as stored."""
        return list(self._schema)

    def find(self, name: str) -> SchemaEntry | None:
        """The table or view ``name`` resolves to (ASCII case-insensitive, as SQLite resolves it), or None."""
        low = _ascii_lower(name)
        for e in self._schema:
            if e.type in ("table", "view") and _ascii_lower(e.name) == low:
                return e
        return None

    def _ordinary(self, table: str) -> SchemaEntry:
        if not isinstance(table, str):
            raise TypeError("table must be a str")
        e = self.find(table)
        if e is None:
            raise DbProblem(NO_SUCH_TABLE, table)
        if e.kind != "table":
            raise DbProblem(NOT_A_TABLE, f"{e.name} is a {e.kind}")
        try:
            e.name.encode("utf-8")
        except UnicodeEncodeError:  # stored bytes that aren't UTF-8: no SQL text can name it exactly
            raise DbProblem(REFUSED, "a table name that isn't UTF-8") from None
        return e

    def columns(self, table: str) -> list[Column]:
        """The columns of the ordinary table ``table`` (``PRAGMA table_xinfo``; defaults as text, never evaluated)."""
        e = self._ordinary(table)
        cached = self._columns.get(e.name)
        if cached is not None:
            return list(cached)
        ok = self._call("columns", table=e.name, max_columns=MAX_COLUMNS)
        try:
            rows = ok["columns"]
            if type(rows) is not list or not 1 <= len(rows) <= MAX_COLUMNS:
                raise ValueError("columns")
            cols = []
            for i, r in enumerate(rows):
                if type(r) is not list or len(r) != 7 or _int(r[0]) != i:
                    raise ValueError("column row")
                hidden = _int(r[6], 0, 3)
                if hidden == 1:
                    raise ValueError("a hidden column in an ordinary table")
                cols.append(Column(name=_text(r[1]), type=_text(r[2]), notnull=bool(_int(r[3], 0, 1)),
                                   default=_opt_text(r[4]), pk=_int(r[5], 0, MAX_COLUMNS),
                                   generated={0: None, 2: "virtual", 3: "stored"}[hidden]))
        except (KeyError, ValueError, TypeError):
            raise DbProblem(CHILD_FAILED, "columns: an answer out of protocol") from None
        self._columns[e.name] = cols
        return list(cols)

    def rows(self, table: str, max_rows: int) -> list[tuple[Value, ...]]:
        """Every row of the ordinary table ``table`` (in storage order), at most ``max_rows`` of them (more is
        ``too_many_rows``). A view, virtual, shadow or internal table is ``not_a_table``; a table with a generated
        column is ``generated_column``."""
        if isinstance(max_rows, bool) or not isinstance(max_rows, int) or not 0 <= max_rows <= MAX_CELLS:
            raise ValueError(f"max_rows must be an int from 0 to {MAX_CELLS}")
        cols = self.columns(table)
        e = self._ordinary(table)
        gen = [c.name for c in cols if c.generated]
        if gen:
            raise DbProblem(GENERATED_COLUMN, f"{e.name}.{gen[0]}")
        ok = self._call("rows", table=e.name, ncols=len(cols), max_rows=max_rows, max_cells=MAX_CELLS)
        try:
            rows = ok["rows"]
            if type(rows) is not list or len(rows) > max_rows or len(rows) * len(cols) > MAX_CELLS:
                raise ValueError("rows")
            out = []
            for r in rows:
                if type(r) is not list or len(r) != len(cols):
                    raise ValueError("row")
                out.append(tuple(decode_value(c) for c in r))
        except (KeyError, ValueError, TypeError):
            raise DbProblem(CHILD_FAILED, "rows: an answer out of protocol") from None
        return out
