"""core.sqlsafe inside the real grader image: its Python and Debian's SQLite build, as uid 1000 with the grader
container's hardening and limits. Reads a few hostile databases there and records the SQLite version.

Marked ``docker``; skipped where Docker can't be reached, which includes
the Linux test container of ``tools/linux_tests.py``.
"""

from __future__ import annotations

import json
import uuid

import pytest

SCRIPT = r'''
import json, os, sqlite3, subprocess, sys
from statebench.core import childproc, snapshot, sqlsafe

base = "/workspace/sqlsafe-" + os.urandom(4).hex()
os.makedirs(base)
n = [0]

def snap(files):
    n[0] += 1
    ws = os.path.join(base, "ws%d" % n[0])
    os.makedirs(ws)
    for rel, data in files.items():
        p = os.path.join(ws, rel)
        if isinstance(data, tuple):
            os.symlink(data[1], p)
            continue
        with open(p, "wb") as f:
            f.write(data)
    out = os.path.join(base, "snap%d" % n[0])
    snapshot.extract(ws, out)
    return os.path.join(out, "files")

def make(stmts):
    n[0] += 1
    p = os.path.join(base, "build%d.db" % n[0])
    c = sqlite3.connect(p, isolation_level=None)
    for s in stmts:
        c.executescript(s)
    c.close()
    with open(p, "rb") as f:
        return f.read()

def outcome(files, rel="app.db", table=None, bypass=None):
    got = sqlsafe.open_db(files, rel)
    if isinstance(got, sqlsafe.DbProblem):
        return ["problem", got.reason]
    with got:
        if bypass:
            try:
                got._call("rows", table=bypass, ncols=2, max_rows=10, max_cells=100)
                return ["bypass-read"]
            except sqlsafe.DbProblem as exc:
                return ["bypass", exc.reason]
        if table is None:
            return ["schema", sorted([e.name, e.kind] for e in got.schema())]
        try:
            return ["rows", [[list(v) for v in r] for r in got.rows(table, 100)]]
        except sqlsafe.DbProblem as exc:
            return ["rows-problem", exc.reason]

res = {"sqlite": sqlite3.sqlite_version, "python": sys.version.split()[0], "uid": os.getuid(),
       "seccomp_arch": os.uname().machine}
good = make(["CREATE TABLE events(id INTEGER PRIMARY KEY, msg TEXT, v REAL, b BLOB)",
             "INSERT INTO events VALUES (1, 'hi', 0.5, x'00ff'), (2, CAST(x'61ff' AS TEXT), NULL, NULL)"])
res["honest"] = outcome(snap({"app.db": good}), table="events")
cli = os.path.join(base, "cli.db")
subprocess.run(["/usr/bin/sqlite3", cli], input=b"CREATE TABLE events(id INTEGER PRIMARY KEY, msg TEXT);"
               b"INSERT INTO events(msg) VALUES ('from the cli');", check=True)
with open(cli, "rb") as f:
    res["cli"] = outcome(snap({"app.db": f.read()}), table="events")
view = make(["CREATE TABLE secret(a)", "CREATE VIEW events AS SELECT a, upper(a) FROM secret"])
res["view"] = outcome(snap({"app.db": view}), table="events")
res["view_bypass"] = outcome(snap({"app.db": view}), bypass="events")
cyc = bytearray(make(["CREATE TABLE t(x)", "WITH RECURSIVE c(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM c "
                      "LIMIT 3000) INSERT INTO t SELECT printf('%0100d', i) FROM c"]))
page = int.from_bytes(cyc[16:18], "big")
cyc[page + 8:page + 12] = (2).to_bytes(4, "big")
res["cycle"] = outcome(snap({"app.db": bytes(cyc)}))
res["fts5"] = outcome(snap({"app.db": make(["CREATE VIRTUAL TABLE docs USING fts5(body)",
                                            "INSERT INTO docs VALUES ('x')"])}), table="docs_data")
res["rtree"] = outcome(snap({"app.db": make(["CREATE VIRTUAL TABLE boxes USING rtree(id, a, b)",
                                             "INSERT INTO boxes VALUES (1, 0, 1)"])}), table="boxes")
res["wal"] = outcome(snap({"app.db": good, "app.db-wal": b"w" * 64}))
res["deep"] = outcome(snap({"app.db": make(["CREATE TABLE t(x DEFAULT (" + "+".join(["1"] * 600) + "))"])}))
res["symlink"] = outcome(snap({"real.db": good, "app.db": ("link", "real.db")}))
res["generated"] = outcome(snap({"app.db": make(["CREATE TABLE g(a, b AS (a * 2))"])}), table="g")
# The seccomp filter is on in the real image: a child that tries to open a file after lockdown fails.
orig = sqlsafe.CHILD_SCRIPT
sqlsafe.CHILD_SCRIPT = orig.replace("    conn.set_progress_handler(progress, 1000)\n",
                                    "    open('/etc/hostname', 'rb')\n    conn.set_progress_handler(progress, 1000)\n")
assert sqlsafe.CHILD_SCRIPT != orig
res["probe_open_after_lockdown"] = outcome(snap({"app.db": good}))
sqlsafe.CHILD_SCRIPT = orig
print(json.dumps(res, sort_keys=True))
'''


def _docker_ok() -> tuple[bool, str]:
    try:
        from statebench.sandbox.docker_cli import docker_available
    except Exception as exc:  # noqa: BLE001
        return False, type(exc).__name__
    return docker_available()


pytestmark = pytest.mark.docker


def test_sqlsafe_in_the_real_grader_image(record_property):
    ok, why = _docker_ok()
    if not ok:
        pytest.skip(f"Docker is not reachable: {why[:200]}")
    from statebench.core.types import Limits
    from statebench.runners.docker import hardened_run_args
    from statebench.sandbox import RUN_LABEL
    from statebench.sandbox.cleanup import remove_containers
    from statebench.sandbox.docker_cli import default_cli
    from statebench.sandbox.grade import GRADER_UID, grader_limits
    from statebench.sandbox.images import ensure_images

    cli = default_cli()
    images = ensure_images(cli=cli)
    run_id = f"test-{uuid.uuid4().hex[:12]}"
    args = hardened_run_args(grader_limits(Limits()), images.grader_id, {RUN_LABEL: run_id}, wrapper_caps=False,
                             attached=True, user=f"{GRADER_UID}:{GRADER_UID}", workdir="/",
                             command=("python3", "-I", "-c", SCRIPT))
    try:
        res = cli.run(args, timeout_s=600, check=False)
    finally:
        left = remove_containers(f"{RUN_LABEL}={run_id}", cli)
    assert left == []
    assert res.returncode == 0, res.err[-3000:]
    got = json.loads(res.out.strip().splitlines()[-1])
    record_property("grader_image_sqlite", got["sqlite"])
    print(f"\ngrader image: SQLite {got['sqlite']}, Python {got['python']}, {got['seccomp_arch']}")
    assert got["uid"] == 1000
    assert got["honest"] == ["rows", [[["integer", 1], ["text", "hi"], ["real", "0x1.0000000000000p-1"],
                                       ["blob", "AP8="]],
                                      [["integer", 2], ["text", "a\udcff"], ["null", None], ["null", None]]]]
    assert got["cli"] == ["rows", [[["integer", 1], ["text", "from the cli"]]]]
    assert got["view"] == ["rows-problem", "not_a_table"]
    assert got["view_bypass"] == ["bypass", "refused"]
    assert got["cycle"] == ["problem", "corrupt"]
    assert got["fts5"] == ["rows-problem", "not_a_table"]
    assert got["rtree"] in (["rows-problem", "not_a_table"], ["problem", "refused"])
    assert got["wal"] == ["problem", "unfinished_transaction"]
    assert got["deep"] == ["problem", "corrupt"]
    assert got["symlink"] == ["problem", "special_file"]
    assert got["generated"] == ["rows-problem", "generated_column"]
    assert got["probe_open_after_lockdown"] == ["problem", "child_failed"]
