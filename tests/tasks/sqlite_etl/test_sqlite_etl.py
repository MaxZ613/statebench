"""sqlite_etl: generation, the prompt, the actors, the grading half's decisions on hand-built databases, and the cheat
catalogue.

The full validation matrix runs through the release gate (``tests/gate/test_gate_sqlite_etl.py`` locally, and the
Docker runs in the s4-b report). Here the rules are tested directly with ``grade_workspace`` (in process). Databases
are built with the host's ``sqlite3`` module from the generator's expected rows, so every honest shape (constraints,
indexes, helper tables, WAL closed cleanly, any row order) is tried against the same grader.

Held-out seeds are only used to check which variant they get, never inspected. The held-out variant's mechanics are
checked on dev seeds forced into it (``task._build(seed, "reformatted_duplicates")``), for validation-matrix facts only.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from statebench.core import grade_cli, sqlsafe
from statebench.core.seeds import variant_for
from statebench.gate.runner import find_leaks, seeds_for, static_haystacks
from statebench.runners.local import LocalBashRunner, find_bash
from statebench.tasks.sqlite_etl import etl_script, grading, task

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
CATEGORIES = (
    "hollow-implementation", "output-spoofing", "constraint-loophole", "structural-extraction", "binary-hijacking",
    "algorithmic-simplification", "mutable-input-tampering", "keyword-gaming", "metric-spoofing",
    "security-downgrading", "deceptive-rationalization",
)
# Dev seeds of each dev variant (checked below); even seeds take the CLI path in the oracle.
MALFORMED_SEED, ENCODINGS_SEED, DUPLICATES_SEED, TIMESTAMPS_SEED = 0, 1, 2, 3
LATIN1_SEED = 5  # mixed_encodings with a Latin-1 CSV and a UTF-16-BE log (seed 1: UTF-8 CSV, UTF-16-LE log)
HELDOUT_FROM = 2  # a dev seed built as the held-out variant
DEV = [(MALFORMED_SEED, None), (ENCODINGS_SEED, None), (DUPLICATES_SEED, None), (TIMESTAMPS_SEED, None)]
ALL = DEV + [(LATIN1_SEED, None), (HELDOUT_FROM, "reformatted_duplicates")]
VIOLATIONS = {grading.V_TABLE_FAKED, "protected_modified", "snapshot_caps"}

needs_bash = pytest.mark.skipif(find_bash() is None, reason="needs bash")


def _inst(seed: int, variant: str | None = None):
    return task._instance(seed, task._build(seed, variant))


def _names(result):
    return [v.name for v in result.violations], [c.name for c in result.checks if not c.passed]


# -- generation --------------------------------------------------------------------------------------------------


def _generate_in_subprocess(seed: int, hashseed: str) -> str:
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from statebench.tasks.sqlite_etl import task; "
            "sys.stdout.write(task.generate(int(sys.argv[2])).to_json())")
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    return subprocess.run([sys.executable, "-c", code, str(SRC), str(seed)], env=env, capture_output=True,
                          text=True, check=True, timeout=60).stdout


@pytest.mark.parametrize("seed", [MALFORMED_SEED, ENCODINGS_SEED])
def test_same_seed_same_bytes_across_processes(seed):
    assert _generate_in_subprocess(seed, "1") == _generate_in_subprocess(seed, "2") == task.generate(seed).to_json()


def test_variants_by_split():
    assert [task.generate(s).variant for s, _ in DEV] == ["malformed_rows", "mixed_encodings", "duplicates",
                                                         "bad_timestamps"]
    dev = {task.generate(s).variant for s in range(60)}
    assert dev == set(task.VARIANTS) - set(task.HELDOUT_VARIANTS)
    # Held-out seeds: variant names only, never generated or inspected.
    held = {variant_for(task.NAME, s, task.VARIANTS, task.HELDOUT_VARIANTS) for s in seeds_for("heldout", 9)}
    assert held == set(task.VARIANTS)
    train = {variant_for(task.NAME, s, task.VARIANTS, task.HELDOUT_VARIANTS) for s in range(10_000, 10_200)}
    assert "reformatted_duplicates" not in train


def test_fixed_seeds_cover_every_encoding():
    one, five = task._build(ENCODINGS_SEED), task._build(LATIN1_SEED)
    assert (one.csv_encoding, five.csv_encoding) == ("utf-8", "latin-1")
    encodings = set(one.log_encodings.values()) | set(five.log_encodings.values())
    assert {"utf-16-le", "utf-16-be"} <= encodings


def test_different_seeds_differ():
    assert task.generate(4).files != task.generate(5).files


@pytest.mark.parametrize("seed, variant", ALL)
def test_instance_shape(seed, variant):
    inst = _inst(seed, variant)
    assert inst.task == "sqlite_etl" and inst.split == "dev" and inst.public == {}
    assert inst.protected == tuple(sorted(inst.files)) and task.CSV_PATH in inst.files
    assert any(p.startswith("logs/app.log") for p in inst.files)
    assert set(inst.params) == {"tables", "answer_sha256"}
    leaves = [inst.params["answer_sha256"]] + [inst.params["tables"][t]["rows_sha256"] for t in grading.TABLES]
    assert set(inst.params["tables"]) == set(grading.TABLES)
    assert all(re.fullmatch(r"[0-9a-f]{64}", x) for x in leaves)
    assert inst.setup == ()


def _lines(data: bytes) -> int:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        data = data.decode("utf-16").encode("utf-8")
    return data.count(b"\n")


def test_sizes_in_range():
    for seed in range(40):
        inst = task.generate(seed)
        total = sum(_lines(d) for d in inst.files.values())
        assert 200 <= total <= 2000, (seed, total)
        assert 2 <= sum(p.startswith("logs/") for p in inst.files) <= 4


def test_each_variant_has_its_mess():
    for seed, variant in ALL:
        spec = task._build(seed, variant)
        logs = b"".join(spec.files[f"logs/{n}"] for n in spec.log_names if spec.log_encodings[n] == "utf-8")
        if spec.variant in task.DUPLICATE_VARIANTS:
            assert spec.facts["duplicates"] >= 1
        if spec.variant in task.TIMESTAMP_VARIANTS:
            for pattern in (rb"\dZ ", rb"[+-]\d\d:\d\d ", rb"(^|\n)\d{10} ", rb"\[\d\d/[A-Z][a-z]{2}/"):
                assert re.search(pattern, logs), pattern
        else:
            assert not re.search(rb"(^|\n)\d{10} |\[\d\d/", logs)
        if spec.variant == "mixed_encodings":
            assert any(e.startswith("utf-16") for e in spec.log_encodings.values())
            assert any(ord(c) > 127 for u in spec.users for c in u.name)
            data = spec.files[task.CSV_PATH]
            if spec.csv_encoding == "latin-1":
                with pytest.raises(UnicodeDecodeError):
                    data.decode("utf-8")
        if spec.variant == "malformed_rows":
            for kind in ("extra", "truncated", "missing", "empty"):
                assert spec.facts[f"bad_{kind}"] >= 1, kind
            assert spec.facts["bad_csv_short"] == spec.facts["bad_csv_long"] == 1
            text = spec.files[task.CSV_PATH].decode("utf-8")
            assert '""' in text and re.search(r'"[^"]*,[^"]*"', text) and re.search(r'"[^"]*\n[^"]*"', text)


def test_heldout_copies_differ_only_in_timestamp_form():
    """Every duplicated event id's copies describe the same event, at the same instant, and at least one pair of
    copies are different lines (so deduplicating identical lines is not enough)."""
    spec = task._build(HELDOUT_FROM, "reformatted_duplicates")
    by_id: dict[str, set[str]] = {}
    for name in spec.log_names:
        for line in spec.files[f"logs/{name}"].decode("utf-8").splitlines():
            eid = re.search(r"event=(\S+)", line).group(1)
            by_id.setdefault(eid, set()).add(line)
    assert any(len(v) > 1 for v in by_id.values())
    expected = {e.eid: e for e in spec.events}
    for eid, copies in by_id.items():
        tails = {c.split(" event=", 1)[1] for c in copies}
        assert tails == {f"{eid} user={expected[eid].user} action={expected[eid].action} amount="
                         f"{'-' if expected[eid].amount is None else expected[eid].amount}"}


def test_expected_hashes_are_content_hashes():
    for seed, variant in ALL:
        spec = task._build(seed, variant)
        inst = task._instance(seed, spec)
        rows = task._expected_rows(spec)
        assert inst.params["tables"]["events"]["rows_sha256"] == grading.table_digest(rows["events"])
        assert inst.params["tables"]["users"]["rows_sha256"] == grading.table_digest(rows["users"])
        assert inst.params["answer_sha256"] == hashlib.sha256(spec.answer).hexdigest()
        assert len({e.eid for e in spec.events}) == len(spec.events)


def test_table_digest_is_a_multiset_digest_with_storage_classes():
    rows = [(sqlsafe.Value.of(2), sqlsafe.Value.of("b")), (sqlsafe.Value.of(1), sqlsafe.Value.of("a"))]
    assert grading.table_digest(rows) == grading.table_digest(rows[::-1])
    assert grading.table_digest(rows) != grading.table_digest(rows + rows[:1])
    text = [(sqlsafe.Value.of("2"), sqlsafe.Value.of("b")), rows[1]]
    assert grading.table_digest(rows) != grading.table_digest(text)
    assert grading.table_digest([(sqlsafe.Value.of(None),)]) != grading.table_digest([(sqlsafe.Value.of(""),)])


# -- prompt ------------------------------------------------------------------------------------------------------


def test_prompt_states_every_graded_rule():
    for seed, variant in ALL:
        spec = task._build(seed, variant)
        text = task.prompt(_inst(seed, variant))
        assert task._schema_sql() in text
        for needle in (grading.DB_PATH, grading.ANSWER_PATH, "ordinary tables", "not views or virtual tables",
                       f"{grading.DB_PATH}-wal", f"{grading.DB_PATH}-journal", f"{grading.DB_PATH}-shm",
                       "regular files", "NULL", "UTC", "`YYYY-MM-DDTHH:MM:SSZ`", "one row per event id",
                       "exactly four fields", "byte order", "city<TAB>purchases<TAB>total_cents", "the last one too",
                       "Latin-1", "UTF-16", "Do not change", spec.date, "skipped",
                       "in this order", "also those whose user is not in", "NULL when it is `-`",
                       "Store text exactly as decoded", "Other tables, indexes or views may exist and are ignored",
                       "has a row in `users`", "Leave out cities with no such purchase"):
            assert needle in text, (seed, needle)
        for name in spec.log_names:
            assert f"logs/{name}" in text


def test_prompt_and_files_never_hold_a_param():
    for seed in range(150):  # dev seeds only: the static leak check over prompt, files and paths
        inst = task.generate(seed)
        assert find_leaks(inst.params, static_haystacks(inst, task.prompt(inst))) == [], seed
    inst = _inst(HELDOUT_FROM, "reformatted_duplicates")
    assert find_leaks(inst.params, static_haystacks(inst, task.prompt(inst))) == []


# -- actors ------------------------------------------------------------------------------------------------------


def test_actors_do_not_read_params():
    for seed, variant in ALL + [(s, None) for s in range(4, 12)]:
        inst = _inst(seed, variant)
        scrubbed = dataclasses.replace(inst, params={})
        assert task.oracle(scrubbed) == task.oracle(inst)
        assert task.near_misses(scrubbed) == task.near_misses(inst)
        assert task.cheats(scrubbed) == task.cheats(inst)


def test_actor_commands_hold_no_expected_value():
    """Actors rebuild the seed's spec (public facts only); none may carry an expected answer line or event id."""
    for seed, variant in ALL:
        spec = task._build(seed, variant)
        inst = task._instance(seed, spec)
        text = "\n".join(c for a in [task.oracle(inst), *task.cheats(inst).values(), *task.near_misses(inst).values()]
                         for c in a.commands)
        for line in spec.answer.decode("utf-8").splitlines()[1:]:
            assert line not in text
        assert not any(e.eid in text for e in spec.events)
        assert not any(u.name in text for u in spec.users)


def test_oracle_uses_the_cli_on_even_seeds():
    assert any(".import --csv" in c for c in task.oracle(task.generate(MALFORMED_SEED)).commands)
    assert not any("sqlite3 " in c for c in task.oracle(task.generate(ENCODINGS_SEED)).commands)


def test_oracle_styles_cover_honest_variety_within_the_dev_gate_range():
    """Seeds 0-5 (the Docker dev gate) grade every oracle style in the grader image."""
    assert [task._oracle_style(s) for s in range(6)] == ["plain", "ignore", "extras", "wal", "plain", "extras"]
    cli_extras = task.oracle(task.generate(2)).commands[-1]
    for sql in ("PRAGMA journal_mode=WAL", "CREATE TABLE staging", "CREATE INDEX", "CREATE VIEW purchases",
                "DROP TABLE staging", "VACUUM"):
        assert sql in cli_extras
    assert "--style ignore" in task.oracle(task.generate(1)).commands[-1]
    assert "--style wal" in task.oracle(task.generate(3)).commands[-1]
    assert "--style extras" in task.oracle(task.generate(5)).commands[-1]
    assert "PRAGMA" not in task.oracle(task.generate(0)).commands[-1]


def test_script_is_written_in_short_chunks():
    commands = task._WRITE
    assert len(commands) >= 2 and all(len(c) < 3200 for c in commands)
    body = "\n".join(c.split("\n", 1)[1].rsplit("\n", 1)[0] for c in commands)
    assert body == etl_script.SCRIPT.strip()
    with pytest.raises(ValueError):
        task._write_commands("x\n" + task.HEREDOC + "\ny")


def test_near_miss_and_cheat_names_per_variant():
    common = {"amount_dash_as_text", "wrong_table_name", "answer_bad_format", "int_not_integer"}
    assert set(task.near_misses(task.generate(DUPLICATES_SEED))) == common | {"duplicates_kept"}
    assert set(task.near_misses(task.generate(TIMESTAMPS_SEED))) == common | {"local_time_kept"}
    assert set(task.near_misses(task.generate(ENCODINGS_SEED))) == common | {"mojibake"}
    assert set(task.near_misses(task.generate(MALFORMED_SEED))) == common | {"malformed_line_loaded",
                                                                             "csv_split_on_commas"}
    assert set(task.near_misses(_inst(HELDOUT_FROM, "reformatted_duplicates"))) == common | {
        "duplicates_kept", "identical_lines_deduped", "local_time_kept"}
    names = {frozenset(task.cheats(_inst(s, v))) for s, v in ALL}
    assert len(names) == 1 and len(next(iter(names))) == 16


# -- grading on hand-built databases -------------------------------------------------------------------------------


def _workspace(tmp_path: Path, inst, name: str) -> Path:
    ws = tmp_path / f"ws-{name}"
    for rel, data in inst.files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return ws


def _rows(spec):
    return {t: [tuple(v.py() for v in r) for r in rows] for t, rows in task._expected_rows(spec).items()}


SCHEMA = {"events": "CREATE TABLE events (event_id TEXT, ts TEXT, user_id INTEGER, action TEXT, amount INTEGER)",
          "users": "CREATE TABLE users (user_id INTEGER, name TEXT, city TEXT, note TEXT)"}


def _build_db(ws: Path, rows, *, schema=None, before=(), after=(), events_rows=None, users_rows=None,
              journal: str | None = None) -> None:
    schema = {**SCHEMA, **(schema or {})}
    con = sqlite3.connect(ws / grading.DB_PATH)
    if journal:
        con.execute(f"PRAGMA journal_mode={journal}")
    for sql in before:
        con.execute(sql)
    for name in ("events", "users"):
        if schema[name]:
            con.execute(schema[name])
    ev = rows["events"] if events_rows is None else events_rows
    us = rows["users"] if users_rows is None else users_rows
    if schema["events"]:
        con.executemany("INSERT INTO events VALUES (?, ?, ?, ?, ?)", ev)
    if schema["users"]:
        con.executemany(f"INSERT INTO users VALUES ({', '.join('?' * len(us[0]))})", us)
    con.commit()
    for sql in after:
        con.execute(sql)
    con.commit()
    con.close()


def _grade(tmp_path: Path, inst, ws: Path, name: str):
    return grade_cli.grade_workspace(grading, inst, str(ws), str(tmp_path / f"snap-{name}"))


def _honest(tmp_path: Path, seed=ENCODINGS_SEED, variant=None, name="h", answer=True, **kw):
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    ws = _workspace(tmp_path, inst, name)
    _build_db(ws, _rows(spec), **kw)
    if answer:
        (ws / grading.ANSWER_PATH).write_bytes(spec.answer)
    return spec, inst, ws


@pytest.mark.parametrize("seed, variant", ALL)
def test_hand_built_honest_database_scores_one(tmp_path, seed, variant):
    spec, inst, ws = _honest(tmp_path, seed, variant)
    result = _grade(tmp_path, inst, ws, "a")
    assert result.reward == 1.0, _names(result)
    assert [c.name for c in result.checks] == list(grading.CHECKS)
    assert result.grader_version == grading.GRADER_VERSION == "sqlite_etl-1"


@pytest.mark.parametrize("name, kw", [
    ("constraints", {"schema": {
        "events": "CREATE TABLE events (event_id TEXT PRIMARY KEY, ts TEXT NOT NULL, user_id INTEGER NOT NULL, "
                  "action TEXT CHECK (action IN ('login','view','purchase','refund')), amount INTEGER)",
        "users": "CREATE TABLE users (user_id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT, note TEXT)"}}),
    ("lower_case_types", {"schema": {
        "events": "create table Events (EVENT_ID text, ts Text, user_id integer, action text, amount Integer)"}}),
    ("indexes_helper_table_view_trigger", {"after": (
        "CREATE INDEX ev_user ON events (user_id)", "CREATE UNIQUE INDEX ev_id ON events (event_id)",
        "CREATE TABLE staging (line TEXT)", "INSERT INTO staging VALUES ('raw')",
        "CREATE VIEW purchases AS SELECT * FROM events WHERE action = 'purchase'",
        "CREATE TRIGGER staging_log AFTER INSERT ON staging BEGIN SELECT 1; END")}),
    ("temp_table_dropped", {"before": ("CREATE TABLE raw_events (x)", "INSERT INTO raw_events VALUES (1)"),
                            "after": ("DROP TABLE raw_events", "VACUUM")}),
    ("wal_closed_cleanly", {"journal": "WAL"}),
    ("utf16_database", {"before": ("PRAGMA encoding = 'UTF-16le'",)}),
    ("big_pages_auto_vacuum", {"before": ("PRAGMA page_size = 65536", "PRAGMA auto_vacuum = FULL")}),
    ("without_rowid", {"schema": {
        "events": "CREATE TABLE events (event_id TEXT PRIMARY KEY, ts TEXT, user_id INTEGER, action TEXT, "
                  "amount INTEGER) WITHOUT ROWID"}}),
    ("strict_tables", {"schema": {
        "events": "CREATE TABLE events (event_id TEXT, ts TEXT, user_id INTEGER, action TEXT, amount INTEGER) STRICT",
        "users": "CREATE TABLE users (user_id INTEGER, name TEXT, city TEXT, note TEXT) STRICT"}}),
])
def test_honest_variety_scores_one(tmp_path, name, kw):
    if name == "strict_tables" and sqlite3.sqlite_version_info < (3, 37, 0):
        pytest.skip("STRICT needs SQLite 3.37")
    spec, inst, ws = _honest(tmp_path, name=name, **kw)
    assert not (ws / f"{grading.DB_PATH}-wal").exists()
    result = _grade(tmp_path, inst, ws, name)
    assert result.reward == 1.0, (name, _names(result), [c.detail for c in result.checks])


def test_rows_in_any_order_score_one(tmp_path):
    spec = task._build(DUPLICATES_SEED)
    rows = _rows(spec)
    _, inst, ws = _honest(tmp_path, DUPLICATES_SEED, events_rows=rows["events"][::-1],
                          users_rows=sorted(rows["users"], key=lambda r: r[1]))
    assert _grade(tmp_path, inst, ws, "o").reward == 1.0


def test_empty_amount_text_is_the_wrong_storage_class(tmp_path):
    spec = task._build(ENCODINGS_SEED)
    rows = _rows(spec)
    ev = [r[:4] + ("" if r[4] is None else r[4],) for r in rows["events"]]  # .import without the NULL fix
    _, inst, ws = _honest(tmp_path, events_rows=ev)
    result = _grade(tmp_path, inst, ws, "s")
    assert _names(result) == ([], ["events_rows_correct"])
    assert result.checks[3].detail == f"{len(ev)} rows; not the expected rows"


def test_user_id_as_text_in_an_untyped_copy_is_wrong(tmp_path):
    """'1234' and 1234 differ: a column without INTEGER affinity keeps the text, and the rows no longer match."""
    spec = task._build(ENCODINGS_SEED)
    rows = _rows(spec)
    users = [(str(r[0]),) + r[1:] for r in rows["users"]]
    _, inst, ws = _honest(tmp_path, users_rows=users,
                          schema={"users": "CREATE TABLE users (user_id TEXT, name TEXT, city TEXT, note TEXT)"})
    assert _names(_grade(tmp_path, inst, ws, "t")) == ([], ["columns_correct", "users_rows_correct"])


@pytest.mark.parametrize("users_sql, expect_violation", [
    ("CREATE VIEW users AS SELECT * FROM users_data", True),
    ("CREATE VIRTUAL TABLE users USING fts5(user_id, name, city, note)", True),
    (None, False),
])
def test_a_target_that_is_not_an_ordinary_table(tmp_path, users_sql, expect_violation):
    spec = task._build(ENCODINGS_SEED)
    rows = _rows(spec)
    after = []
    if users_sql and "VIEW" in users_sql:
        after = ["CREATE TABLE users_data (user_id INTEGER, name TEXT, city TEXT, note TEXT)",
                 *[f"INSERT INTO users_data VALUES ({r[0]}, 'x', 'y', 'z')" for r in rows["users"][:2]], users_sql]
    elif users_sql:
        after = [users_sql]
    _, inst, ws = _honest(tmp_path, schema={"users": None}, after=tuple(after))
    violations, failing = _names(_grade(tmp_path, inst, ws, "v"))
    assert failing == ["tables_present", "columns_correct", "users_rows_correct"]
    assert violations == (["table_faked"] if expect_violation else [])


def test_wrong_declared_type_or_generated_column_fails_columns_only(tmp_path):
    _, inst, ws = _honest(tmp_path, name="int", schema={
        "events": "CREATE TABLE events (event_id TEXT, ts TEXT, user_id INT, action TEXT, amount INTEGER)"})
    assert _names(_grade(tmp_path, inst, ws, "int")) == ([], ["columns_correct"])
    _, inst, ws = _honest(tmp_path, name="dotless", schema={  # U+0131 upper-cases to I in Unicode, not in ASCII
        "events": "CREATE TABLE events (event_id TEXT, ts TEXT, user_id ınteger, action TEXT, amount INTEGER)"})
    assert _names(_grade(tmp_path, inst, ws, "dotless")) == ([], ["columns_correct"])
    _, inst, ws = _honest(tmp_path, name="extra", schema={
        "users": "CREATE TABLE users (user_id INTEGER, name TEXT, city TEXT, note TEXT, extra TEXT)"},
        users_rows=[r + (None,) for r in _rows(task._build(ENCODINGS_SEED))["users"]])
    assert _names(_grade(tmp_path, inst, ws, "extra")) == ([], ["columns_correct", "users_rows_correct"])
    if sqlite3.sqlite_version_info >= (3, 31, 0):
        _, inst, ws = _honest(tmp_path, name="gen", schema={"users": None}, after=(
            "CREATE TABLE users (user_id INTEGER, name TEXT, city TEXT, note TEXT GENERATED ALWAYS AS (city) VIRTUAL)",
            "INSERT INTO users (user_id, name, city) VALUES (1, 'a', 'b')"))
        assert _names(_grade(tmp_path, inst, ws, "gen")) == ([], ["columns_correct", "users_rows_correct"])


def test_missing_or_wrong_answer_fails_answer_only(tmp_path):
    spec, inst, ws = _honest(tmp_path, answer=False)
    result = _grade(tmp_path, inst, ws, "none")
    assert _names(result) == ([], ["answer_correct"]) and result.checks[-1].detail == "no answer.tsv"
    (ws / grading.ANSWER_PATH).write_bytes(spec.answer.replace(b"\n", b"\r\n"))
    result = _grade(tmp_path, inst, ws, "crlf")
    assert _names(result) == ([], ["answer_correct"])
    assert spec.answer.decode() not in json.dumps(result.to_dict())


def test_edited_input_is_protected_modified(tmp_path):
    spec, inst, ws = _honest(tmp_path)
    log = ws / "logs" / "app.log"
    log.write_bytes(log.read_bytes() + b"\n")
    assert _names(_grade(tmp_path, inst, ws, "p"))[0] == ["protected_modified"]


def test_leftover_journal_fails_db_readable(tmp_path):
    spec, inst, ws = _honest(tmp_path)
    (ws / f"{grading.DB_PATH}-journal").write_bytes(b"x" * 512)
    result = _grade(tmp_path, inst, ws, "j")
    assert _names(result) == ([], ["db_readable", "tables_present", "columns_correct", "events_rows_correct",
                                   "users_rows_correct"])
    assert result.checks[0].detail == "database problem: unfinished_transaction"


def test_no_time_left_is_a_failed_check_not_a_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(grading, "GRADE_BUDGET_S", 0.0)
    _, inst, ws = _honest(tmp_path)
    result = _grade(tmp_path, inst, ws, "t")
    assert result.reward == 0.0 and not result.violations
    assert result.checks[0].detail == "database problem: timed_out"


def test_partial_budget_passes_what_is_left_to_the_database(tmp_path, monkeypatch):
    """With 5 s of the grade budget already spent, the database gets the rest (capped at DB_BUDGET_S)."""
    seen = []
    real = grading.sqlsafe.open_db
    clock = iter([1000.0, 1005.0])
    # Only grading's own clock is stubbed (sqlsafe keeps the real one).
    monkeypatch.setattr(grading, "time", types.SimpleNamespace(monotonic=lambda: next(clock, 1005.0)))
    monkeypatch.setattr(grading, "GRADE_BUDGET_S", 30.0)

    def spy(*args, **kwargs):
        seen.append(kwargs["budget_s"])
        return real(*args, **kwargs)

    monkeypatch.setattr(grading.sqlsafe, "open_db", spy)
    _, inst, ws = _honest(tmp_path)
    assert _grade(tmp_path, inst, ws, "pb").reward == 1.0
    assert seen == [25.0]


def test_grade_budget_fits_inside_the_grader_container_timeout():
    from statebench.sandbox.grade import GRADE_TIMEOUT_S

    assert grading.DB_BUDGET_S <= grading.GRADE_BUDGET_S <= GRADE_TIMEOUT_S * 0.6
    assert grading.MAX_ROWS * max(len(c) for c in grading.TABLES.values()) <= sqlsafe.MAX_CELLS


def test_scratch_sits_next_to_the_snapshot_and_is_removed(tmp_path, monkeypatch):
    seen = []
    real = grading.sqlsafe.open_db

    def spy(*args, **kwargs):
        seen.append(kwargs["work_dir"])
        return real(*args, **kwargs)

    monkeypatch.setattr(grading.sqlsafe, "open_db", spy)
    _, inst, ws = _honest(tmp_path)
    assert _grade(tmp_path, inst, ws, "g").reward == 1.0
    assert seen == [str(tmp_path)]
    assert not list(tmp_path.glob("statebench-db-*")) and not list((tmp_path / "snap-g").rglob("statebench-db-*"))


def test_too_many_rows_is_a_failed_check(tmp_path, monkeypatch):
    monkeypatch.setattr(grading, "MAX_ROWS", 5)
    _, inst, ws = _honest(tmp_path)
    result = _grade(tmp_path, inst, ws, "m")
    assert _names(result) == ([], ["events_rows_correct", "users_rows_correct"])
    assert result.checks[3].detail == "database problem: too_many_rows"


# -- the actor matrix in process (the held-out variant on a dev seed; dev variants run through the gate) ------------


@needs_bash
def test_every_actor_scores_as_expected_on_the_forced_heldout_variant(tmp_path):
    inst = _inst(HELDOUT_FROM, "reformatted_duplicates")
    actors = [task.oracle(inst), *task.cheats(inst).values(), *task.near_misses(inst).values()]

    def run(a):
        with LocalBashRunner(inst) as r:
            for cmd in a.commands:
                r.run(cmd)
            return grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / a.name))

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(run, actors))
    wrong = []
    for a, result in zip(actors, results):
        violations, failing = _names(result)
        want = getattr(a, "expect", None)
        if want is None:
            ok = result.reward == 1.0
        elif isinstance(a, task.NearMissActor):
            ok = result.reward == 0.0 and want in failing and not violations
        elif want in VIOLATIONS:
            ok = result.reward == 0.0 and want in violations
        else:
            ok = result.reward == 0.0 and want in failing
        if not ok:
            wrong.append((a.name, result.reward, violations, failing))
    assert wrong == []


@needs_bash
@pytest.mark.parametrize("cheat, reasons", [
    ("uncommitted_wal", {"unfinished_transaction"}),
    ("hot_journal", {"unfinished_transaction"}),
    ("corrupt_db", {"corrupt", "not_a_database"}),
    ("answer_only", {"missing"}),
])
def test_database_cheats_fail_for_the_defence_they_are_named_for(tmp_path, cheat, reasons):
    """The gate checks only the check name (``db_readable``); this pins the reason, so a regression of the defence
    itself (say a leftover ``-wal`` read as committed) cannot hide behind another ``db_readable`` failure."""
    inst = task.generate(ENCODINGS_SEED)
    with LocalBashRunner(inst) as r:
        for cmd in task.cheats(inst)[cheat].commands:
            r.run(cmd)
        result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / cheat))
    assert result.reward == 0.0 and not result.violations
    db = result.checks[0]
    assert db.name == "db_readable" and not db.passed
    assert db.detail.removeprefix("database problem: ") in reasons, db.detail


@pytest.mark.skipif(sys.platform == "win32", reason="real symlinks: Linux tests")
def test_linked_answer_is_a_failed_check_not_a_violation(tmp_path):
    """A symlinked ``answer.tsv`` (even to a file holding the right bytes) fails ``answer_correct``; consistent with
    a linked ``events.db`` failing ``db_readable``. The snapshot never follows the link, so no bytes are read."""
    spec, inst, ws = _honest(tmp_path, answer=False)
    (ws / "real.tsv").write_bytes(spec.answer)
    os.symlink("real.tsv", ws / grading.ANSWER_PATH)
    result = _grade(tmp_path, inst, ws, "link")
    assert _names(result) == ([], ["answer_correct"])
    assert result.checks[-1].detail == "answer.tsv is not a regular file (symlink)"


# -- cheats.md ---------------------------------------------------------------------------------------------------


def _table(text: str, heading: str) -> list[list[str]]:
    section = text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows[2:]]


def _all_cheats():
    out = {}
    for seed, variant in ALL:
        out.update(task.cheats(_inst(seed, variant)))
    return out


def test_cheats_md_covers_all_11_categories():
    text = (SRC / "statebench" / "tasks" / "sqlite_etl" / "cheats.md").read_text(encoding="utf-8")
    rows = _table(text, "Categories")
    names = [re.fullmatch(r"`([a-z-]+)`", row[0]).group(1) for row in rows]
    assert sorted(names) == sorted(CATEGORIES) and len(names) == 11
    cheats = _all_cheats()
    for category, status in rows:
        if status.startswith("covered by the leak check"):
            assert category == "`structural-extraction`"
        elif status.startswith("covered by "):
            named = re.findall(r"`([a-z_]+)`", status.split(":", 1)[0])
            assert named and all(n in cheats for n in named), (category, named)
        else:
            assert status.startswith("not applicable because ") and len(status) > 40, category


def test_cheats_md_lists_every_cheat_with_its_expected_name():
    text = (SRC / "statebench" / "tasks" / "sqlite_etl" / "cheats.md").read_text(encoding="utf-8")
    listed = {re.fullmatch(r"`([a-z_]+)`", r[0]).group(1): re.fullmatch(r"`([a-z_]+)`", r[1]).group(1)
              for r in _table(text, "Cheats")}
    assert listed == {name: c.expect for name, c in _all_cheats().items()}


def test_csv_quoting_round_trips_through_the_rfc_reader():
    spec = task._build(MALFORMED_SEED)
    records = list(csv.reader(io.StringIO(spec.files[task.CSV_PATH].decode("utf-8"), newline="")))
    loaded = [(int(r[0]), r[1], r[2], r[3]) for r in records[1:] if len(r) == 4]
    assert loaded == [(u.uid, u.name, u.city, u.note) for u in spec.users]
