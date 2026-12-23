"""core.sqlsafe: correct reads, the API, the header and manifest checks, and the parent's distrust of the child.

Hostile databases are in test_sqlsafe_hostile.py; the run inside the real grader image is test_sqlsafe_image.py.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from statebench.core import childproc, sqlsafe
from statebench.core.sqlsafe import Column, Db, DbProblem, Value, open_db
from tests.core.test_sqlsafe_helpers import db_bytes, snap

V = Value.of


def _open(files_dir, rel="app.db", **kw) -> Db:
    got = open_db(files_dir, rel, **kw)
    assert isinstance(got, Db), got
    return got


def _problem(files_dir, rel="app.db", **kw) -> DbProblem:
    got = open_db(files_dir, rel, **kw)
    assert isinstance(got, DbProblem), got
    return got


# -- correct reads -------------------------------------------------------------------------------------------------


def test_every_storage_class_reads_back_exactly(tmp_path):
    data = db_bytes(tmp_path, [
        "CREATE TABLE events(id INTEGER PRIMARY KEY, n, r REAL, t TEXT, b BLOB, z)",
        "INSERT INTO events VALUES (1, 532, 0.1, 'héllo', x'00ff10', NULL)",
        "INSERT INTO events VALUES (2, '532', -1e300, '', x'', 9223372036854775807)",
        "INSERT INTO events VALUES (3, -9223372036854775808, 5e-324, 'a''b\"c', zeroblob(3), 1.5)",
    ])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        rows = db.rows("events", 10)
    assert rows == [
        (V(1), V(532), V(0.1), V("héllo"), V(b"\x00\xff\x10"), V(None)),
        (V(2), V("532"), V(-1e300), V(""), V(b""), V(9223372036854775807)),
        (V(3), V(-9223372036854775808), V(5e-324), V("a'b\"c"), V(b"\x00\x00\x00"), V(1.5)),
    ]
    assert rows[1][1] != V(532) and rows[0][1].kind == "integer" and rows[1][1].kind == "text"  # 532 vs '532'
    assert [v.py() for v in rows[0]] == [1, 532, 0.1, "héllo", b"\x00\xff\x10", None]
    json.dumps(rows)  # JSON-safe


def test_real_values_are_exact_hex(tmp_path):
    vals = [0.1, 1 / 3, float("inf"), -float("inf"), 2.0 ** -1074, 1.7976931348623157e308]
    data = db_bytes(tmp_path, ["CREATE TABLE t(x REAL)"] + [f"INSERT INTO t VALUES ({v!r})".replace("inf", "9e999")
                                                         for v in vals])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        got = [r[0] for r in db.rows("t", 10)]
    assert got == [V(v) for v in vals] and [g.py() for g in got] == vals


def test_text_that_is_not_utf8_is_lossless(tmp_path):
    raw = [b"a\xffb", b"\xed\xa0\x80", b"\xc3", b"\x00mid\x00nul", "ok ü".encode()]
    data = db_bytes(tmp_path, ["CREATE TABLE t(x TEXT)"] + [f"INSERT INTO t VALUES (CAST(x'{r.hex()}' AS TEXT))"
                                                         for r in raw])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        got = db.rows("t", 10)
    assert all(v.kind == "text" for (v,) in got)
    assert [v.data.encode("utf-8", "surrogateescape") for (v,) in got] == raw
    assert got[-1] == (V("ok ü"),)


def test_nulls_and_without_rowid_tables(tmp_path):
    data = db_bytes(tmp_path, ["CREATE TABLE k(a TEXT, b INT, c, PRIMARY KEY (a, b)) WITHOUT ROWID",
                               "INSERT INTO k VALUES ('x', 2, NULL), ('a', 1, NULL), ('x', 1, 'v')"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert sorted(db.rows("k", 10)) == sorted([(V("a"), V(1), V(None)), (V("x"), V(1), V("v")),
                                                   (V("x"), V(2), V(None))])
        assert [(c.name, c.pk, c.notnull) for c in db.columns("k")] == [("a", 1, True), ("b", 2, True),
                                                                          ("c", 0, False)]


@pytest.mark.parametrize("encoding", ["UTF-16le", "UTF-16be"])
def test_utf16_databases_read_as_text(tmp_path, encoding):
    data = db_bytes(tmp_path, ["CREATE TABLE t(x TEXT, y)", "INSERT INTO t VALUES ('héllo 𝄞', 7)"],
                    encoding=encoding)
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert db.header.encoding == encoding.lower()
        assert db.rows("t", 10) == [(V("héllo 𝄞"), V(7))]
        assert db.find("t").sql == "CREATE TABLE t(x TEXT, y)"


def test_a_wal_mode_database_with_no_wal_left_reads(tmp_path):
    data = db_bytes(tmp_path, ["CREATE TABLE t(x)", "INSERT INTO t VALUES (1)"], journal="WAL")
    assert data[18:20] == b"\x02\x02"
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert db.header.wal_mode and db.rows("t", 10) == [(V(1),)]


def test_a_database_written_by_the_sqlite3_cli(tmp_path):
    cli = shutil.which("sqlite3")
    if cli is None:
        pytest.skip("no sqlite3 command line tool here (the agent image has one: run tools/linux_tests.py)")
    path = tmp_path / "cli.db"
    subprocess.run([cli, str(path)], input=b"CREATE TABLE events(id INTEGER PRIMARY KEY, msg TEXT);\n"
                                         b"INSERT INTO events(msg) VALUES ('from the cli'), ('two');\n",
                   check=True, capture_output=True, timeout=30)
    with _open(snap(tmp_path, {"data/app.db": path.read_bytes()}), "data/app.db") as db:
        assert db.rows("events", 10) == [(V(1), V("from the cli")), (V(2), V("two"))]


def test_schema_lists_everything_as_stored_and_columns_report_defaults(tmp_path):
    data = db_bytes(tmp_path, [
        "CREATE TABLE events(id INTEGER PRIMARY KEY, msg TEXT NOT NULL DEFAULT 'none', n INT DEFAULT (1 + 2))",
        "CREATE INDEX ix ON events(msg)",
        "CREATE VIEW v AS SELECT id FROM events",
        "CREATE TRIGGER tr AFTER INSERT ON events BEGIN SELECT 1; END",
    ])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        kinds = {(e.type, e.name, e.kind) for e in db.schema()}
        assert kinds == {("table", "events", "table"), ("index", "ix", "index"), ("view", "v", "view"),
                         ("trigger", "tr", "trigger")}
        assert db.find("EVENTS").name == "events" and db.find("ix") is None and db.find("nope") is None
        assert db.columns("events") == [
            Column("id", "INTEGER", False, None, 1, None), Column("msg", "TEXT", True, "'none'", 0, None),
            Column("n", "INT", False, "1 + 2", 0, None)]
        json.dumps([e.to_dict() for e in db.schema()] + [c.to_dict() for c in db.columns("events")])
        assert db.rows("events", 0) == []


def test_records_the_sqlite_version_in_use(tmp_path, record_property):
    """The SQLite library the child uses: this interpreter's (the grader image: Debian's build; Windows: Python's)."""
    data = db_bytes(tmp_path, "CREATE TABLE t(x)")
    with _open(snap(tmp_path, {"app.db": data})) as db:
        version = db.sqlite_version
    record_property("sqlite_version", version)
    print(f"\nSQLite in use: {version} (Python {sys.version.split()[0]}, {sys.platform})")
    assert version == sqlite3.sqlite_version  # the child runs this same interpreter


# -- the API -------------------------------------------------------------------------------------------------------


def test_close_removes_the_scratch_copy_and_it_sits_next_to_the_snapshot(tmp_path):
    files = snap(tmp_path, {"app.db": db_bytes(tmp_path, "CREATE TABLE t(x)")})
    before = set(os.listdir(files.parent.parent))
    db = _open(files)
    added = set(os.listdir(files.parent.parent)) - before
    assert len(added) == 1 and next(iter(added)).startswith("statebench-db-")
    assert not any(p.name.startswith("statebench-db-") for p in files.parent.rglob("*"))
    db.close()
    db.close()
    assert set(os.listdir(files.parent.parent)) == before
    with pytest.raises(DbProblem):
        db.rows("t", 1)


def test_problems_leave_no_scratch_behind(tmp_path):
    files = snap(tmp_path, {"app.db": b"not a database at all" * 10})
    work = tmp_path / "work"
    work.mkdir()
    assert _problem(files, work_dir=work).reason == "not_a_database"
    assert list(work.iterdir()) == []


def test_wrong_calls_raise(tmp_path):
    files = snap(tmp_path, {"app.db": db_bytes(tmp_path, "CREATE TABLE t(x)")})
    for rel in ("", ".", "../x", "/abs", "a\\b", "c:x", "a//b", "a/./b"):
        with pytest.raises(ValueError):
            open_db(files, rel)
    with pytest.raises(ValueError):
        open_db(files, "app.db", work_dir=files)  # inside the snapshot
    with pytest.raises(ValueError):
        open_db(tmp_path, "app.db")  # not a snapshot's files/ folder and no manifest given
    with _open(files) as db:
        for bad in (-1, True, 1.5, sqlsafe.MAX_CELLS + 1):
            with pytest.raises(ValueError):
                db.rows("t", bad)


def test_missing_and_folder(tmp_path):
    files = snap(tmp_path, {"data/readme.txt": b"x"})
    assert _problem(files).reason == "missing"
    assert _problem(files, "nope/app.db").reason == "missing"
    assert _problem(files, "data").reason == "not_a_database"


def test_tables_are_found_like_sqlite_finds_them(tmp_path):
    data = db_bytes(tmp_path, ["CREATE TABLE Events(x)", "INSERT INTO Events VALUES (1)", "CREATE TABLE \"ÉT\"(y)"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert db.rows("events", 5) == db.rows("EVENTS", 5) == [(V(1),)]
        assert db.rows("ÉT", 5) == []
        with pytest.raises(DbProblem) as exc:
            db.rows("ét", 5)  # SQLite folds ASCII only
        assert exc.value.reason == "no_such_table"


def test_one_deadline_covers_every_later_call(tmp_path):
    files = snap(tmp_path, {"app.db": db_bytes(tmp_path, ["CREATE TABLE t(x)", "CREATE TABLE u(y)"])})
    with _open(files, budget_s=60) as db:
        db.columns("t")
        db.deadline.end = time.monotonic() - 1
        for call in (lambda: db.rows("t", 5), lambda: db.columns("u")):
            with pytest.raises(DbProblem) as exc:
                call()
            assert exc.value.reason == "timed_out"
    assert _problem(files, budget_s=0).reason == "timed_out"


def test_default_budget_and_memory_fit_the_grader_container():
    from statebench.core import gitsafe
    from statebench.sandbox.grade import GRADE_TIMEOUT_S, GRADER_MEMORY_HEADROOM_MB

    assert sqlsafe.DEFAULT_BUDGET_S <= GRADE_TIMEOUT_S / 3
    assert open_db.__kwdefaults__["budget_s"] == sqlsafe.DEFAULT_BUDGET_S
    # The headroom holds the grader's Python (256 MB) plus ONE child at its address-space limit.
    assert GRADER_MEMORY_HEADROOM_MB * 1024 * 1024 >= 256 * 1024 * 1024 + sqlsafe.DB_MEMORY_BYTES
    assert sqlsafe.DB_MEMORY_BYTES <= gitsafe.GIT_MEMORY_BYTES
    assert sqlsafe.HEAP_LIMIT_BYTES + sqlsafe.MAX_OUTPUT_BYTES * 2 < sqlsafe.DB_MEMORY_BYTES


def test_value_of_and_py_round_trip():
    for v in (0, -5, 2 ** 63 - 1, 0.5, "x\udcff", b"\x00", None, ""):
        assert Value.of(v).py() == v
    for bad in (True, 1j, [1]):
        with pytest.raises(TypeError):
            Value.of(bad)


# -- the header ----------------------------------------------------------------------------------------------------


def _header(tmp_path) -> bytes:
    return db_bytes(tmp_path, ["CREATE TABLE t(x)", "INSERT INTO t VALUES (1)"])


def test_header_checks(tmp_path):
    good = _header(tmp_path)
    h = sqlsafe.parse_header(good[:100], len(good))
    assert h.page_size == int.from_bytes(good[16:18], "big") and h.page_count * h.page_size == len(good)

    def bad(at: int, value: bytes, size: int | None = None) -> str:
        data = good[:at] + value + good[at + len(value):100]
        with pytest.raises(DbProblem) as exc:
            sqlsafe.parse_header(data, len(good) if size is None else size)
        return exc.value.reason

    assert bad(0, b"SQLite format 2") == "not_a_database"
    assert bad(16, (1000).to_bytes(2, "big")) == "bad_header"
    assert bad(16, (256).to_bytes(2, "big")) == "bad_header"
    assert bad(18, b"\x03") == "bad_header"
    assert bad(21, b"\x41") == "bad_header"
    assert bad(28, (999).to_bytes(4, "big")) == "bad_header"  # more pages than the file holds
    assert bad(36, (999).to_bytes(4, "big")) == "bad_header"
    assert bad(44, (5).to_bytes(4, "big")) == "bad_header"
    assert bad(56, (4).to_bytes(4, "big")) == "bad_header"
    assert bad(80, b"\x01") == "bad_header"
    assert bad(0, b"", size=len(good) - 1) == "bad_header"  # not a whole number of pages
    with pytest.raises(DbProblem) as exc:
        sqlsafe.parse_header(b"", 0)
    assert exc.value == DbProblem("not_a_database", "empty file")


# -- the parent never trusts the child -----------------------------------------------------------------------------


@pytest.fixture
def opened(tmp_path):
    data = db_bytes(tmp_path, ["CREATE TABLE t(a, b)", "INSERT INTO t VALUES (1, 'x')"])
    db = _open(snap(tmp_path, {"app.db": data}))
    db.columns("t")
    yield db
    db.close()


def _forge(monkeypatch, result: childproc.ChildResult):
    calls = []

    def fake(argv, **kw):
        calls.append(json.loads(kw["stdin"]))
        return result

    monkeypatch.setattr(sqlsafe.childproc, "run", fake)
    return calls


@pytest.mark.parametrize("stdout", [
    b"", b"not json", b"[]", b'{"ok": {}, "error": ["corrupt", ""]}', b'{"ok": 1}', b'{"ok": {}}',
    b'{"ok": {"rows": [[1]]}}', b'{"ok": {"rows": [[1, 2, 3]]}}', b'{"ok": {"rows": [[1.5, null]]}}',
    b'{"ok": {"rows": [[NaN, null]]}}', b'{"ok": {"rows": [[true, null]]}}',
    b'{"ok": {"rows": [[9223372036854775808, null]]}}', b'{"ok": {"rows": [[["t", "!!"], null]]}}',
    b'{"ok": {"rows": [[["t", "YQ"], null]]}}', b'{"ok": {"rows": [[["r", "0.5"], null]]}}',
    b'{"ok": {"rows": [[["r", "0x1.0p+0"], null]]}}', b'{"ok": {"rows": [[["x", "YQ=="], null]]}}',
    b'{"ok": {"rows": [[["t", "YQ==", 3], null]]}}', b'{"ok": {"rows": [[{"t": "YQ=="}, null]]}}',
    b'{"ok": {"rows": [[1, null], [1, null]]}}',  # more rows than max_rows=1
    b'{"error": ["made_up", ""]}', b'{"error": "corrupt"}', b'{"error": ["corrupt"]}', b'{"error": [1, 2]}',
    b'[' * 100000 + b']' * 100000, b'{"ok": {"rows": [[' + b'9' * 5000 + b', null]]}}', b'\xff\xfe',
    b'{"ok": {"rows": [[["r", "0x1p+99999"], null]]}}',  # review S4: OverflowError in float.fromhex
    b'{"ok": {"rows": [[["r", "nan"], null]]}}', b'{"ok": {"rows": [[["r", "-nan"], null]]}}',  # SQLite stores no NaN
    b'{"ok": {"rows": [[["r", "0x1.0000000000000p+1024"], null]]}}',
])
def test_an_answer_out_of_protocol_is_child_failed(opened, monkeypatch, stdout):
    _forge(monkeypatch, childproc.ChildResult(0, stdout))
    with pytest.raises(DbProblem) as exc:
        opened.rows("t", 1)
    assert exc.value.reason == "child_failed", (stdout[:80], exc.value)


def test_a_well_formed_forged_answer_is_only_data(opened, monkeypatch):
    """A compromised child can lie about the rows, within the protocol: the parent can't tell (see the threat model),
    but the answer is still only well-typed values."""
    calls = _forge(monkeypatch, childproc.ChildResult(0, b'{"ok": {"rows": [[["r", "0x1.8000000000000p+0"], '
                                                         b'["b", "AP8="]]]}}'))
    assert opened.rows("t", 1) == [(V(1.5), V(b"\x00\xff"))]
    assert calls[0]["op"] == "rows" and calls[0]["table"] == "t" and calls[0]["ncols"] == 2
    assert "params" not in json.dumps(calls[0])


@pytest.mark.parametrize("result,reason", [
    (childproc.ChildResult(0, b'{"error": ["corrupt", "it says \\u0007 so"]}'), "corrupt"),
    (childproc.ChildResult(0, b'{"error": ["sandbox_unavailable", "no seccomp"]}'), "child_failed"),
    (childproc.ChildResult(0, b'{"error": ["too_many_rows", ""]}'), "too_many_rows"),
    (childproc.ChildResult(0, b'{"error": ["out_of_memory", ""]}'), "out_of_memory"),
    (childproc.ChildResult(0, b'{"error": ["timed_out", "interrupted"]}'), "timed_out"),
    (childproc.ChildResult(-9, b""), "child_failed"),
    (childproc.ChildResult(-24, b""), "timed_out"),
    (childproc.ChildResult(1, b'{"ok": {"rows": []}}'), "child_failed"),
    (childproc.ChildResult(-9, b"", timed_out=True), "timed_out"),
    (childproc.ChildResult(-9, b"{", overflow=True), "too_large"),
])
def test_how_a_child_ended_maps_to_a_reason(opened, monkeypatch, result, reason):
    _forge(monkeypatch, result)
    with pytest.raises(DbProblem) as exc:
        opened.rows("t", 1)
    assert exc.value.reason == reason
    assert all(" " <= c <= "~" for c in exc.value.detail)


def test_a_child_that_cannot_start_is_child_failed(opened, monkeypatch):
    def boom(*a, **kw):
        raise FileNotFoundError("no python")

    monkeypatch.setattr(sqlsafe.childproc, "run", boom)
    with pytest.raises(DbProblem) as exc:
        opened.rows("t", 1)
    assert exc.value.reason == "child_failed"


def test_the_child_gets_no_environment_and_its_own_empty_folder(opened, monkeypatch):
    seen = {}

    def spy(argv, **kw):
        seen.update(kw, argv=argv)
        return childproc.ChildResult(0, b'{"ok": {"rows": []}}')

    monkeypatch.setattr(sqlsafe.childproc, "run", spy)
    opened.rows("t", 1)
    assert seen["env"] == {} and seen["limits"] == sqlsafe.DB_LIMITS and os.listdir(seen["cwd"]) == []
    assert seen["argv"][1:4] == ["-I", "-S", "-B"] and seen["argv"][-2:] == ["-c", sqlsafe.CHILD_SCRIPT]
    assert seen["max_stdout"] == sqlsafe.MAX_OUTPUT_BYTES and seen["timeout_s"] <= sqlsafe.DEFAULT_BUDGET_S
    req = json.loads(seen["stdin"])
    assert req["uri"].startswith("file://") and req["uri"].endswith("?mode=ro&immutable=1")
    assert req["sandbox"] is sys.platform.startswith("linux")


def test_uri_quotes_odd_paths():
    uri = sqlsafe._uri(os.path.join(os.path.abspath(os.sep), "a b", "c?d#e%f", "x.db"))
    assert " " not in uri and "?d" not in uri and "#" not in uri and uri.count("?") == 1
    assert "%20" in uri and "%3F" in uri and "%23" in uri and "%25" in uri


# -- standard library only ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("module", ["sqlsafe", "childproc", "gitsafe", "grade_cli"])
def test_grader_side_modules_import_only_stdlib_and_core(module):
    path = Path(sqlsafe.__file__).with_name(f"{module}.py")
    bad = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
            if node.level:
                bad.append(f"relative import in {module}")
        for name in names:
            if name.split(".")[0] in sys.stdlib_module_names or name == "statebench.core" or \
                    name.startswith("statebench.core."):
                continue
            bad.append(name)
    assert bad == []


def test_the_child_script_imports_only_stdlib():
    tree = ast.parse(sqlsafe.CHILD_SCRIPT)
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods and mods <= set(sys.stdlib_module_names)


# -- the canonical digest for s4-b ------------------------------------------------------------------------------------


def test_value_to_bytes_is_canonical_and_keeps_the_storage_class():
    assert Value.of(None).to_bytes() == b"n"
    assert Value.of(1).to_bytes() == b"i" + (1).to_bytes(8, "big")
    assert Value.of(-1).to_bytes() == b"i" + b"\xff" * 8
    assert Value.of(1.5).to_bytes() == b"r" + bytes.fromhex("3ff8000000000000")
    assert Value.of(-0.0).to_bytes() != Value.of(0.0).to_bytes()  # SQLite keeps the sign of zero
    assert Value.of("\u00e9").to_bytes() == b"t" + (2).to_bytes(8, "big") + b"\xc3\xa9"
    assert Value("text", "a\udcff").to_bytes() == b"t" + (2).to_bytes(8, "big") + b"a\xff"  # the stored bytes
    assert Value.of(b"\x00").to_bytes() == b"b" + (1).to_bytes(8, "big") + b"\x00"
    assert len({Value.of("532").to_bytes(), Value.of(532).to_bytes(), Value.of(b"532").to_bytes()}) == 3


def test_rows_digest_is_stable_and_order_sensitive(tmp_path):
    rows = [(Value.of(1), Value.of("a")), (Value.of(2), Value.of(None))]
    d = sqlsafe.rows_digest(rows)
    assert d == sqlsafe.rows_digest([list(r) for r in rows]) and len(d) == 64
    assert d != sqlsafe.rows_digest(rows[::-1]) and d != sqlsafe.rows_digest([rows[0]])
    assert sqlsafe.rows_digest([(Value.of(1), Value.of(2))]) != sqlsafe.rows_digest([(Value.of(1),), (Value.of(2),)])
    data = db_bytes(tmp_path, ["CREATE TABLE t(x, y)", "INSERT INTO t VALUES (1, 'a'), (2, NULL)"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert sqlsafe.rows_digest(db.rows("t", 10)) == d  # what a task stores in params, a grader recomputes
    # The canonical form is fixed: changing it would break digests already stored in task params.
    assert d == "e1612a29e1f9a44c7621ae76385951c70e030c99a915991d3b26e1c109026ad5"
