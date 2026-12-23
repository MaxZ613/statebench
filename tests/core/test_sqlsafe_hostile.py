"""core.sqlsafe against hostile databases: schema tricks, broken files, leftovers, odd manifest entries, big inputs."""

from __future__ import annotations

import json
import os
import random
import sqlite3
import time

import pytest

from statebench.core import sqlsafe
from statebench.core.snapshot import MANIFEST_NAME, SnapshotCaps
from statebench.core.sqlsafe import Db, DbProblem, Value, open_db
from tests.core._helpers import needs_symlinks, posix_only
from tests.core.test_sqlsafe_helpers import db_bytes, snap

V = Value.of
MIB = 1024 * 1024
BIG_CAPS = SnapshotCaps(max_file_bytes=128 * MIB, max_total_bytes=256 * MIB)


def _open(files_dir, rel="app.db", **kw) -> Db:
    got = open_db(files_dir, rel, **kw)
    assert isinstance(got, Db), got
    return got


def _reason(files_dir, rel="app.db", **kw) -> str:
    got = open_db(files_dir, rel, **kw)
    assert isinstance(got, DbProblem), got
    return got.reason


def _rows_problem(db: Db, table: str) -> DbProblem:
    with pytest.raises(DbProblem) as exc:
        db.rows(table, 100)
    return exc.value


# -- schema tricks ---------------------------------------------------------------------------------------------------


def test_a_view_named_like_the_target_table_is_refused_and_never_runs(tmp_path):
    data = db_bytes(tmp_path, ["CREATE TABLE secret(a)", "INSERT INTO secret VALUES ('s')",
                               "CREATE VIEW events AS SELECT a, upper(a) FROM secret"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert db.find("events").kind == "view"
        assert _rows_problem(db, "events").reason == "not_a_table"
        with pytest.raises(DbProblem) as exc:  # the parent's check bypassed: the child still refuses the view
            db._call("rows", table="events", ncols=2, max_rows=10, max_cells=100)
        assert exc.value.reason == "refused", exc.value


def test_the_authorizer_refuses_reads_of_any_other_table(tmp_path):
    """The child's own read of table A may touch only A: proven by asking it to read B under A's permission."""
    data = db_bytes(tmp_path, ["CREATE TABLE a(x)", "CREATE TABLE b(y)", "INSERT INTO b VALUES (1)"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        script = sqlsafe.CHILD_SCRIPT.replace('STATE.update(tables=(REQ["table"].lower(),))',
                                              'STATE.update(tables=("a",))')
        assert script != sqlsafe.CHILD_SCRIPT
        orig = sqlsafe.CHILD_SCRIPT
        sqlsafe.CHILD_SCRIPT = script
        try:
            with pytest.raises(DbProblem) as exc:
                db._call("rows", table="b", ncols=1, max_rows=10, max_cells=100)
        finally:
            sqlsafe.CHILD_SCRIPT = orig
        assert exc.value.reason == "refused"
        assert db.rows("b", 10) == [(V(1),)]  # positive control: allowed when it is the table asked for


def test_the_authorizer_refuses_function_calls_outside_quick_check(tmp_path, monkeypatch):
    """Review C1: the reader's own queries call no function; one that did (a crafted schema could only reach one
    through a view, a trigger or a generated column, all refused before) is refused by the authorizer."""
    data = db_bytes(tmp_path, ["CREATE TABLE t(x)", "INSERT INTO t VALUES (-3)"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        select = 'cur = conn.execute("SELECT * FROM main.%s NOT INDEXED" % quote(REQ["table"]))'
        assert sqlsafe.CHILD_SCRIPT.count(select) == 1
        with_abs = sqlsafe.CHILD_SCRIPT.replace(
            select, 'cur = conn.execute("SELECT abs(x) FROM main.%s NOT INDEXED" % quote(REQ["table"]))')
        monkeypatch.setattr(sqlsafe, "CHILD_SCRIPT", with_abs)
        with pytest.raises(DbProblem) as exc:
            db._call("rows", table="t", ncols=1, max_rows=10, max_cells=100)
        assert exc.value.reason == "refused", exc.value
        # Positive control: the same query with functions allowed (as during quick_check) reads |x|.
        monkeypatch.setattr(sqlsafe, "CHILD_SCRIPT", with_abs.replace(
            'STATE.update(tables=(REQ["table"].lower(),))',
            'STATE.update(tables=(REQ["table"].lower(),), functions=True)'))
        assert db._call("rows", table="t", ncols=1, max_rows=10, max_cells=100) == {"rows": [[3]]}


def test_a_database_with_triggers_is_listed_and_reads_honestly(tmp_path):
    """Triggers are listed (``kind`` trigger) and the tables read as stored. A read never fires a trigger; that the
    child also refuses anything run inside a trigger or a view is shown by the view-bypass test above."""
    data = db_bytes(tmp_path, [
        "CREATE TABLE events(id INTEGER PRIMARY KEY, msg)", "CREATE TABLE log(x)",
        "INSERT INTO events(msg) VALUES ('real')",
        "CREATE TRIGGER t1 AFTER INSERT ON events BEGIN INSERT INTO log VALUES (load_extension('x')); END",
        "CREATE TRIGGER t2 BEFORE DELETE ON events BEGIN SELECT raise(ABORT, 'no'); END",
    ])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert {e.name for e in db.schema() if e.kind == "trigger"} == {"t1", "t2"}
        assert db.rows("events", 10) == [(V(1), V("real"))]
        assert db.rows("log", 10) == []


def _has_module(name: str, sql: str) -> bool:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(sql)
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        conn.close()


@pytest.mark.skipif(not _has_module("fts5", "CREATE VIRTUAL TABLE x USING fts5(a)"), reason="no fts5 here")
def test_an_fts5_table_and_its_shadow_tables_are_refused(tmp_path):
    data = db_bytes(tmp_path, ["CREATE VIRTUAL TABLE docs USING fts5(body)", "INSERT INTO docs VALUES ('x')"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        kinds = {e.name: e.kind for e in db.schema() if e.type == "table"}
        assert kinds["docs"] == "virtual"
        assert {k for n, k in kinds.items() if n != "docs"} == {"shadow"}, kinds
        for name in kinds:
            assert _rows_problem(db, name).reason == "not_a_table", name


@pytest.mark.skipif(not _has_module("rtree", "CREATE VIRTUAL TABLE x USING rtree(i, a, b)"), reason="no rtree here")
def test_an_rtree_table_is_refused_or_the_database_is(tmp_path):
    """SQLite 3.44+ connects every virtual table during quick_check; an rtree's connect prepares writes to its shadow
    tables, which the authorizer refuses: the whole database is ``refused`` there. Older versions open it and refuse
    the rtree table itself."""
    data = db_bytes(tmp_path, ["CREATE VIRTUAL TABLE boxes USING rtree(id, a, b)",
                               "INSERT INTO boxes VALUES (1, 0, 1)"])
    got = open_db(snap(tmp_path, {"app.db": data}), "app.db")
    if isinstance(got, DbProblem):
        assert got.reason == "refused" and sqlite3.sqlite_version_info >= (3, 44), got
        return
    with got:
        for e in got.schema():
            if e.type == "table":
                assert e.kind in ("virtual", "shadow"), e
                assert _rows_problem(got, e.name).reason == "not_a_table", e


def test_a_virtual_table_hidden_behind_comments_is_still_virtual():
    rows = [("table", "v", "v", 0, "/* x */ -- y\n CREATE /* z */ VIRTUAL TABLE v USING fts5(a)"),
            ("table", "w", "w", 5, "-- a\nCREATE\n/* b */VIRTUAL TABLE w USING x(a)"),
            ("table", "v_data", "v_data", 3, "CREATE TABLE 'v_data'(id INTEGER PRIMARY KEY, block BLOB)"),
            ("table", "plain", "plain", 4, "/* VIRTUAL */ CREATE TABLE plain(a)"),
            ("table", "sqlite_stat1", "sqlite_stat1", 6, "CREATE TABLE sqlite_stat1(tbl,idx,stat)")]
    kinds = {e.name: e.kind for e in sqlsafe.classify(rows)}
    assert kinds == {"v": "virtual", "w": "virtual", "v_data": "shadow", "plain": "table", "sqlite_stat1": "internal"}


def test_generated_columns_are_listed_and_never_computed(tmp_path):
    data = db_bytes(tmp_path, ["CREATE TABLE g(a, b AS (a * 2) VIRTUAL, c AS (a + 1) STORED)",
                               "INSERT INTO g(a) VALUES (1)"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert [(c.name, c.generated) for c in db.columns("g")] == [("a", None), ("b", "virtual"), ("c", "stored")]
        problem = _rows_problem(db, "g")
        assert problem.reason == "generated_column" and problem.detail == "g.b"


def test_a_very_deep_expression_in_the_schema(tmp_path):
    """Deeper than the child's expression-depth limit (100): the schema doesn't parse, never a crash."""
    data = db_bytes(tmp_path, ["CREATE TABLE t(x DEFAULT (" + "+".join(["1"] * 600) + "))"])
    assert _reason(snap(tmp_path, {"app.db": data})) == "corrupt"


def test_huge_check_and_default_expressions(tmp_path):
    """A schema statement over the child's SQL-length limit (1 MiB) is corrupt; a big one under it reads honestly,
    its default reported as text and never evaluated."""
    huge = db_bytes(tmp_path, ["CREATE TABLE h(x CHECK (x <> '" + "a" * (MIB + 1000) + "'))"])
    assert _reason(snap(tmp_path, {"app.db": huge})) == "corrupt"
    big_default = "'" + "b" * 500_000 + "'"
    data = db_bytes(tmp_path, [f"CREATE TABLE d(x DEFAULT ({big_default}))", "INSERT INTO d VALUES (1)"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert db.columns("d")[0].default == big_default
        assert db.rows("d", 5) == [(V(1),)]


def test_a_costly_check_constraint_never_outlives_the_budget(tmp_path):
    """The reader evaluates no CHECK (read-only connection, ignore_check_constraints); whatever the database holds,
    open and read end within the budget."""
    data = db_bytes(tmp_path, [
        "CREATE TABLE t(x CHECK (length(printf('%.*c', 50000000, 'x')) > 0 AND x > 0))",
        "WITH RECURSIVE c(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM c LIMIT 2000) INSERT INTO t SELECT i FROM c"])
    start = time.monotonic()
    got = open_db(snap(tmp_path, {"app.db": data}), "app.db", budget_s=5)
    if isinstance(got, Db):
        with got:
            try:
                assert len(got.rows("t", 5000)) == 2000
            except DbProblem as exc:
                assert exc.reason == "timed_out", exc
    else:
        assert got.reason == "timed_out", got
    assert time.monotonic() - start < 9


def test_a_child_that_spins_is_ended_by_the_deadline(tmp_path, monkeypatch):
    """The one slow path left: the child itself (a parser stuck on a crafted file). Simulated by a child script that
    never answers: the parent kills it at the deadline and says timed_out."""
    files = snap(tmp_path, {"app.db": _good(tmp_path)})
    with _open(files, budget_s=4) as db:
        monkeypatch.setattr(sqlsafe, "CHILD_SCRIPT", "while True: pass")
        start = time.monotonic()
        assert _rows_problem(db, "t").reason == "timed_out"
        assert time.monotonic() - start < 8


# -- broken files ----------------------------------------------------------------------------------------------------


def _good(tmp_path) -> bytes:
    return db_bytes(tmp_path, ["CREATE TABLE t(x)", "INSERT INTO t VALUES (1)"])


def test_damaged_headers_and_files(tmp_path):
    good = _good(tmp_path)
    page = int.from_bytes(good[16:18], "big")

    def at(offset: int, value: bytes) -> bytes:
        return good[:offset] + value + good[offset + len(value):]

    cases = {
        "page_size": (at(16, (1000).to_bytes(2, "big")), "bad_header"),
        "page_count": (at(28, (50).to_bytes(4, "big")), "bad_header"),
        "payload_fraction": (at(21, b"\x41"), "bad_header"),
        "schema_format": (at(44, (9).to_bytes(4, "big")), "bad_header"),
        "reserved_bytes": (at(72, b"\x01"), "bad_header"),
        "truncated": (good[:len(good) - page // 2], "bad_header"),
        "truncated_whole_page": (good[:page], "bad_header"),
        "random": (random.Random(1).randbytes(4096), "not_a_database"),
        "empty": (b"", "not_a_database"),
        "short": (good[:60], "not_a_database"),
        "text": (b"id,msg\n1,hello\n" * 100, "not_a_database"),
    }
    for name, (data, reason) in cases.items():
        assert _reason(snap(tmp_path, {"app.db": data})) == reason, name


@pytest.mark.parametrize("enc", [2, 3])  # UTF-16le, UTF-16be
def test_a_header_that_claims_utf16(tmp_path, enc):
    """Review C3: a UTF-8 database whose header says UTF-16: its schema text, read as UTF-16, doesn't parse."""
    good = _good(tmp_path)
    data = good[:56] + enc.to_bytes(4, "big") + good[60:]
    got = open_db(snap(tmp_path, {"app.db": data}), "app.db")
    assert isinstance(got, DbProblem) and got.reason == "corrupt" and "malformed database schema" in got.detail, got


def _big_table(tmp_path) -> bytearray:
    return bytearray(db_bytes(tmp_path, ["CREATE TABLE t(x)", "WITH RECURSIVE c(i) AS (SELECT 1 UNION ALL "
                                         "SELECT i + 1 FROM c LIMIT 3000) INSERT INTO t SELECT printf('%0100d', i) "
                                         "FROM c"]))


def test_a_page_cycle_fails_quick_check(tmp_path):
    data = _big_table(tmp_path)
    page = int.from_bytes(data[16:18], "big")
    assert data[page] == 0x05  # page 2, t's root, is an interior table page
    data[page + 8:page + 12] = (2).to_bytes(4, "big")  # its right-most child: itself
    assert _reason(snap(tmp_path, {"app.db": bytes(data)})) == "corrupt"


def test_a_corrupt_leaf_page(tmp_path):
    data = _big_table(tmp_path)
    page = int.from_bytes(data[16:18], "big")
    leaf = 3 * page  # page 4: a leaf of t
    assert data[leaf] == 0x0D  # a table leaf page
    data[leaf + 100:leaf + page] = random.Random(2).randbytes(page - 100)
    assert _reason(snap(tmp_path, {"app.db": bytes(data)})) == "corrupt"


# -- leftovers and odd entries ---------------------------------------------------------------------------------------


def test_leftover_journals_are_unfinished_transactions(tmp_path):
    good = _good(tmp_path)
    for suffix, data in (("-wal", b"w" * 64), ("-journal", b"j" * 64), ("-journal", b""), ("-shm", b"s" * 64)):
        assert _reason(snap(tmp_path, {"app.db": good, "app.db" + suffix: data})) == "unfinished_transaction", suffix
    with _open(snap(tmp_path, {"app.db": good, "app.db-wal": b""})) as db:  # an empty WAL holds nothing
        assert db.rows("t", 5) == [(V(1),)]
    with _open(snap(tmp_path, {"app.db": good, "other.db-wal": b"w" * 64})) as db:  # another database's
        assert db.rows("t", 5) == [(V(1),)]


def test_a_journal_the_snapshot_could_not_copy_is_unfinished(tmp_path):
    good = _good(tmp_path)
    caps = SnapshotCaps(max_file_bytes=len(good) + 10)
    files = snap(tmp_path, {"app.db": good, "app.db-journal": b"j" * (len(good) + 1000)}, caps)
    assert _reason(files) == "unfinished_transaction"


def _manifest_case(tmp_path, change) -> str:
    files = snap(tmp_path, {"data/app.db": _good(tmp_path)})
    manifest = json.loads((files.parent / MANIFEST_NAME).read_text(encoding="utf-8"))
    change(manifest)
    return _reason(files, "data/app.db", manifest=manifest)


@pytest.mark.parametrize("kind", ["symlink", "fifo", "socket", "char_device", "block_device", "junction",
                                  "reparse_point", "unknown"])
def test_special_entries_in_the_manifest(tmp_path, kind):
    assert _manifest_case(tmp_path, lambda m: m["entries"]["data/app.db"].update(type=kind)) == "special_file"


def test_manifest_cases(tmp_path):
    def cap(name, path):
        return lambda m: m.setdefault("caps_hit", []).append({"cap": name, "path": path})

    cases = {
        "missing": (lambda m: m["entries"].pop("data/app.db"), "missing"),
        "a folder": (lambda m: m["entries"]["data/app.db"].update(type="dir"), "not_a_database"),
        "not copied": (lambda m: m["entries"]["data/app.db"].update(copied=False), "snapshot_incomplete"),
        "no digest": (lambda m: m["entries"]["data/app.db"].pop("sha256"), "snapshot_incomplete"),
        "the folder missing": (lambda m: m["entries"].pop("data"), "missing"),
        "the folder a file": (lambda m: m["entries"]["data"].update(type="file"), "special_file"),
        "truncated cap list": (cap("caps_hit_truncated", None), "snapshot_incomplete"),
        "the file over a cap": (cap("max_file_bytes", "data/app.db"), "too_large"),
        "the folder too deep": (cap("max_depth", "data"), "snapshot_incomplete"),
        "the file not listed": (cap("max_files", "data/app.db"), "snapshot_incomplete"),
        "a journal over a cap": (cap("max_file_bytes", "data/app.db-wal"), "unfinished_transaction"),
        "entries not a dict": (lambda m: m.update(entries=[]), "snapshot_incomplete"),
        "an entry not a dict": (lambda m: m["entries"].update({"data/app.db": "file"}), "snapshot_incomplete"),
        "caps_hit not a list": (lambda m: m.update(caps_hit="x"), "snapshot_incomplete"),
        "a journal entry": (lambda m: m["entries"].update({"data/app.db-shm": {"type": "fifo"}}),
                            "unfinished_transaction"),
    }
    for name, (change, reason) in cases.items():
        assert _manifest_case(tmp_path, change) == reason, name
    files = snap(tmp_path, {"app.db": _good(tmp_path)})
    assert _reason(files, max_bytes=100) == "too_large"


def test_a_database_inside_a_linked_folder_is_refused(tmp_path):
    assert _manifest_case(tmp_path, lambda m: m["entries"]["data"].update(type="symlink")) == "special_file"


@needs_symlinks
def test_a_real_symlink_is_never_followed(tmp_path):
    good = _good(tmp_path)
    ws = tmp_path / "linkws"
    ws.mkdir()
    (ws / "real.db").write_bytes(good)
    os.symlink("real.db", ws / "app.db")
    from statebench.core.snapshot import extract

    extract(str(ws), str(tmp_path / "linksnap"))
    files = tmp_path / "linksnap" / "files"
    assert _reason(files) == "special_file"
    with _open(files, "real.db") as db:  # the real file reads
        assert db.rows("t", 5) == [(V(1),)]


@posix_only
def test_a_real_fifo_is_never_opened(tmp_path):
    ws = tmp_path / "fifows"
    ws.mkdir()
    os.mkfifo(ws / "app.db")
    from statebench.core.snapshot import extract

    extract(str(ws), str(tmp_path / "fifosnap"))
    start = time.monotonic()
    assert _reason(tmp_path / "fifosnap" / "files") == "special_file"
    assert time.monotonic() - start < 5


def test_a_snapshot_copy_swapped_after_the_snapshot_is_refused(tmp_path):
    good = _good(tmp_path)
    files = snap(tmp_path, {"app.db": good})
    other = bytearray(good)
    other[-1] ^= 0xFF  # same size, other bytes
    (files / "app.db").write_bytes(bytes(other))
    assert _reason(files) == "snapshot_incomplete"
    (files / "app.db").write_bytes(good + b"\x00" * 4096)
    assert _reason(files) == "snapshot_incomplete"


# -- big inputs ------------------------------------------------------------------------------------------------------


def test_a_file_past_the_snapshot_cap(tmp_path):
    data = db_bytes(tmp_path, ["CREATE TABLE t(b)", "INSERT INTO t VALUES (zeroblob(200000))"])
    assert _reason(snap(tmp_path, {"app.db": data}, SnapshotCaps(max_file_bytes=100_000))) == "too_large"


def test_a_million_tiny_rows_past_max_rows(tmp_path):
    data = db_bytes(tmp_path, ["CREATE TABLE t(x)", "WITH RECURSIVE c(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM c "
                               "LIMIT 1000000) INSERT INTO t SELECT i FROM c"])
    with _open(snap(tmp_path, {"app.db": data}, BIG_CAPS)) as db:
        problem = _rows_problem(db, "t")
        assert problem.reason == "too_many_rows", problem


def test_big_values(tmp_path):
    """A 6 MiB value reads back whole; one over the child's 8 MiB value limit is too_large; a 70 MiB file is refused
    before any copy (and leaves no scratch)."""
    six = db_bytes(tmp_path, ["CREATE TABLE t(b)",
                              "INSERT INTO t VALUES (CAST(printf('%.*c', 6 * 1024 * 1024, 'q') AS BLOB))"])
    with _open(snap(tmp_path, {"app.db": six}, BIG_CAPS)) as db:
        (row,) = db.rows("t", 5)
        assert row[0].kind == "blob" and row[0].py() == b"q" * (6 * MIB)
    nine = db_bytes(tmp_path, ["CREATE TABLE t(b)",
                               "INSERT INTO t VALUES (CAST(printf('%.*c', 9 * 1024 * 1024, 'q') AS BLOB))"])
    with _open(snap(tmp_path, {"app.db": nine}, BIG_CAPS)) as db:
        assert _rows_problem(db, "t").reason == "too_large"
    data = db_bytes(tmp_path, ["CREATE TABLE t(b)", "INSERT INTO t VALUES (zeroblob(70 * 1024 * 1024))"])
    work = tmp_path / "work"
    work.mkdir()
    assert _reason(snap(tmp_path, {"app.db": data}, BIG_CAPS), work_dir=work) == "too_large"
    assert list(work.iterdir()) == []


# -- review findings -------------------------------------------------------------------------------------------------

_FORGED_INDEX = """
create table t(a,b); insert into t values('real','x');
create table u(a,b); insert into u values('fake','y');
create index i on u(a,b);
analyze;
pragma writable_schema=on;
update sqlite_master set tbl_name='t', sql='CREATE INDEX i ON t(a,b)' where name='i';
update sqlite_stat1 set tbl='t', stat='1 1 1 sz=1' where idx='i';
delete from sqlite_stat1 where tbl='t' and idx is null;
insert into sqlite_stat1 values('t',NULL,'1 sz=10000');
"""


def _plain(path, sql):
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def test_rows_come_from_the_table_never_from_a_forged_covering_index(tmp_path):
    """Review finding 1: an index moved onto the table (writable_schema) holding other rows, made attractive through
    sqlite_stat1. quick_check doesn't compare index and table; rows() must read the table itself."""
    data = db_bytes(tmp_path, [_FORGED_INDEX])
    path = tmp_path / "forged.db"
    path.write_bytes(data)
    assert _plain(path, "SELECT * FROM t") == [("fake", "y")]  # positive control: a plain SELECT is fooled
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert db.rows("t", 10) == [(V("real"), V("x"))]


def test_a_row_that_breaks_its_check_constraint_reads_as_stored(tmp_path):
    """Review finding 2 and S5: on a read-only, immutable connection (the reader's) quick_check doesn't evaluate
    CHECK constraints (shown below); the reader also sets ignore_check_constraints, belt and braces. A writable
    connection reports the broken row: the CHECK is real."""
    data = db_bytes(tmp_path, ["CREATE TABLE u(y CHECK (y > 0))", "PRAGMA ignore_check_constraints=ON",
                               "INSERT INTO u VALUES (-5)"])
    path = tmp_path / "check.db"
    path.write_bytes(data)
    assert _plain(path, "PRAGMA quick_check") == [("ok",)]  # read-only and immutable, as the reader opens it
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]  # writable: the CHECK is evaluated
    finally:
        conn.close()
    with _open(snap(tmp_path, {"app.db": data})) as db:
        assert db.rows("u", 5) == [(V(-5),)]


@pytest.mark.linux
def test_the_real_child_script_is_locked_down(tmp_path, monkeypatch):
    """Review finding 7: the reader's own child can't open a file after lockdown (and could before it)."""
    files = snap(tmp_path, {"app.db": _good(tmp_path)})
    marker = "    conn.set_progress_handler(progress, 1000)\n"
    gate = '    if REQ["sandbox"]:\n'
    assert marker in sqlsafe.CHILD_SCRIPT and gate in sqlsafe.CHILD_SCRIPT
    before = sqlsafe.CHILD_SCRIPT.replace(gate, "    open('/etc/hostname', 'rb')\n" + gate)
    after = sqlsafe.CHILD_SCRIPT.replace(marker, "    open('/etc/hostname', 'rb')\n" + marker)
    monkeypatch.setattr(sqlsafe, "CHILD_SCRIPT", before)
    with _open(files) as db:  # positive control: before lockdown the open works
        assert db.rows("t", 5) == [(V(1),)]
    monkeypatch.setattr(sqlsafe, "CHILD_SCRIPT", after)
    assert open_db(files, "app.db") == DbProblem("child_failed", "PermissionError")


# -- review C2: the child's own deadline and memory limits -----------------------------------------------------------


def _with_request(monkeypatch, **change):
    real = sqlsafe.childproc.run

    def run(argv, **kw):
        req = json.loads(kw["stdin"])
        req.update(change)
        kw["stdin"] = json.dumps(req).encode("ascii")
        return real(argv, **kw)

    monkeypatch.setattr(sqlsafe.childproc, "run", run)


def test_the_childs_progress_handler_stops_sqlite_at_its_deadline(tmp_path, monkeypatch):
    """The child's own deadline (``seconds``, a little under the parent's) ends a long SQLite step through the
    progress handler: SQLITE_INTERRUPT, answered by the child as timed_out (not killed by the parent)."""
    files = snap(tmp_path, {"app.db": bytes(_big_table(tmp_path))})
    _with_request(monkeypatch, seconds=0.0)
    start = time.monotonic()
    got = open_db(files, "app.db", budget_s=60)
    assert isinstance(got, DbProblem) and got.reason == "timed_out", got
    assert "interrupt" in got.detail and time.monotonic() - start < 30, got  # the child's answer, long before 60 s


def test_the_childs_row_loop_stops_at_its_deadline(tmp_path, monkeypatch):
    data = db_bytes(tmp_path, ["CREATE TABLE t(x)", "WITH RECURSIVE c(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM c "
                               "LIMIT 2000) INSERT INTO t SELECT i FROM c"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        db.columns("t")
        _with_request(monkeypatch, seconds=0.0)
        problem = _rows_problem(db, "t")
    assert problem.reason == "timed_out" and ("reading rows" in problem.detail or "interrupt" in problem.detail)


def test_sqlites_heap_limit_is_out_of_memory(tmp_path, monkeypatch):
    data = db_bytes(tmp_path, ["CREATE TABLE t(b)", "INSERT INTO t VALUES (zeroblob(6 * 1024 * 1024))"])
    with _open(snap(tmp_path, {"app.db": data}, BIG_CAPS)) as db:
        db.columns("t")
        monkeypatch.setattr(sqlsafe, "HEAP_LIMIT_BYTES", 2 * MIB)
        problem = _rows_problem(db, "t")
    assert problem.reason == "out_of_memory", problem


@pytest.mark.linux
def test_the_childs_address_space_limit_is_out_of_memory(tmp_path, monkeypatch):
    """Under a small RLIMIT_AS (the heap limit out of the way) the child runs out of memory reading a big value. The
    limit is found first: the smallest one (4 MiB steps) under which the child still answers a small call."""
    data = db_bytes(tmp_path, ["CREATE TABLE t(b)", "INSERT INTO t VALUES (zeroblob(6 * 1024 * 1024))"])

    def limit(n):
        monkeypatch.setattr(sqlsafe, "DB_LIMITS", sqlsafe.childproc.ChildLimits(
            memory_bytes=n * MIB, cpu_s=sqlsafe.DB_CPU_S, file_bytes=sqlsafe.DB_FILE_BYTES,
            open_files=sqlsafe.DB_OPEN_FILES))

    with _open(snap(tmp_path, {"app.db": data}, BIG_CAPS)) as db:
        db.columns("t")
        for n in range(16, 256, 4):
            limit(n)
            try:
                db._call("columns", table="t", max_columns=10)
                break
            except DbProblem:
                continue
        else:
            pytest.fail("the child never started")
        limit(n + 4)
        problem = _rows_problem(db, "t")
    assert problem.reason == "out_of_memory", (n, problem)


# -- review C8: honest table shapes s4-b relies on -------------------------------------------------------------------


def test_honest_table_shapes_read_as_stored(tmp_path):
    data = db_bytes(tmp_path, [
        "CREATE TABLE ev(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, n INT) "
        "STRICT",
        "CREATE INDEX i1 ON ev(n)", "CREATE UNIQUE INDEX i2 ON ev(ts, n)",
        "CREATE TABLE p(a REFERENCES ev(id) ON DELETE CASCADE, b TEXT COLLATE NOCASE)",
        "INSERT INTO ev(ts, n) VALUES ('2026-01-01 00:00:00', 1), ('2026-01-02 00:00:00', 2)",
        "INSERT INTO p VALUES (1, 'X'), (2, NULL)",
        "CREATE VIEW helper AS SELECT * FROM ev",
    ])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        kinds = {e.name: e.kind for e in db.schema()}
        assert kinds == {"ev": "table", "sqlite_sequence": "internal", "i1": "index", "i2": "index", "p": "table",
                         "helper": "view"}, kinds
        cols = db.columns("ev")
        assert [(c.name, c.type, c.notnull, c.default, c.pk) for c in cols] == [
            ("id", "INTEGER", False, None, 1), ("ts", "TEXT", True, "CURRENT_TIMESTAMP", 0),
            ("n", "INT", False, None, 0)]
        assert db.rows("ev", 10) == [(V(1), V("2026-01-01 00:00:00"), V(1)), (V(2), V("2026-01-02 00:00:00"), V(2))]
        assert db.rows("p", 10) == [(V(1), V("X")), (V(2), V(None))]
        assert _rows_problem(db, "helper").reason == "not_a_table"
        assert _rows_problem(db, "sqlite_sequence").reason == "not_a_table"


# -- review C12: a table name that isn't UTF-8 -----------------------------------------------------------------------


def test_a_table_name_that_is_not_utf8_is_refused(tmp_path):
    """The name is kept losslessly in the schema, but no SQL text can name it exactly: refused."""
    sql = 'CREATE TABLE "t\xff"(x)'.encode("latin-1").hex()
    data = db_bytes(tmp_path, ["CREATE TABLE t(x)", "INSERT INTO t VALUES (1)", "PRAGMA writable_schema=ON",
                               "UPDATE sqlite_master SET name = CAST(X'74FF' AS TEXT), "
                               "tbl_name = CAST(X'74FF' AS TEXT), "
                               f"sql = CAST(X'{sql}' AS TEXT) WHERE name = 't'"])
    with _open(snap(tmp_path, {"app.db": data})) as db:
        names = [e.name for e in db.schema()]
        assert names == ["t\udcff"], names  # lossless, as stored
        assert _rows_problem(db, "t\udcff").reason == "refused"
