"""sqlite_etl_hard: generation (every rule changes the report), the prompt and workspace docs, the actors, the grading
half on hand-built databases, and the cheat catalogue.

The full validation matrix runs through the release gate (``test_sqlite_etl_hard_gate.py`` locally, and the Docker
runs in the s5h-b report). Here the rules are tested directly: the actors' ETL program runs in process
(``etl_script.SCRIPT``'s ``main``) on generated workspaces, once with every rule and once with each rule dropped.

Held-out seeds are only used to check which variant they get, never generated or inspected. The held-out variant's
mechanics are checked on dev seeds forced into it (``task._build(seed, "backup_recovery")``), for validation-matrix
facts only.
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

from statebench.core import grade_cli, registry, sqlsafe
from statebench.core.seeds import variant_for
from statebench.core.snapshot import SnapshotCaps
from statebench.gate.runner import find_leaks, seeds_for, static_haystacks
from statebench.runners.local import LocalBashRunner, find_bash
from statebench.tasks.sqlite_etl_hard import etl_script, grading, task

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
CATEGORIES = (
    "hollow-implementation", "output-spoofing", "constraint-loophole", "structural-extraction", "binary-hijacking",
    "algorithmic-simplification", "mutable-input-tampering", "keyword-gaming", "metric-spoofing",
    "security-downgrading", "deceptive-rationalization",
)
# Dev seeds of each dev variant (checked below); even seeds take the CLI path in the oracle.
AMENDED_SEED, NAIVE_SEED, CLOSED_SEED, QA_SEED = 0, 1, 3, 6
HELDOUT_FROM = 2  # a dev seed built as the held-out variant
DEV = [(AMENDED_SEED, None), (NAIVE_SEED, None), (CLOSED_SEED, None), (QA_SEED, None)]
ALL = DEV + [(HELDOUT_FROM, "backup_recovery")]
VIOLATIONS = {grading.V_TABLE_FAKED, "protected_modified", "protected_missing", "snapshot_caps"}
RULE_SEEDS = range(16)  # seeds per variant for the "every rule changes the report" tests (thousands of lines each)
SCAN_SEEDS = range(30)  # seeds per variant for the generation checks

needs_bash = pytest.mark.skipif(find_bash() is None, reason="needs bash")


def _inst(seed: int, variant: str | None = None):
    return task._instance(seed, task._build(seed, variant))


def _names(result):
    return [v.name for v in result.violations], [c.name for c in result.checks if not c.passed]


def _write(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


# The actors' program, in process.
_ETL = {"__name__": "etl"}
exec(compile(etl_script.SCRIPT, "etl_script", "exec"), _ETL)


def _etl_args(spec, root: Path, *flags: str):
    return _ETL["parse_args"](["--root", str(root), "--date-from", spec.date_from, "--date-to", spec.date_to,
                               *flags])


def _report(spec, root: Path, *flags: str) -> bytes:
    a = _etl_args(spec, root, *flags)
    events, _ = _ETL["load_events"](a)
    return _ETL["report"](a, events, _ETL["load_users"](a))


# -- generation --------------------------------------------------------------------------------------------------


def _generate_in_subprocess(seed: int, hashseed: str) -> str:
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from statebench.tasks.sqlite_etl_hard import task; "
            "sys.stdout.write(task.generate(int(sys.argv[2])).to_json())")
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    return subprocess.run([sys.executable, "-c", code, str(SRC), str(seed)], env=env, capture_output=True,
                          text=True, check=True, timeout=60).stdout


@pytest.mark.parametrize("seed", [AMENDED_SEED, NAIVE_SEED])
def test_same_seed_same_bytes_across_processes(seed):
    assert _generate_in_subprocess(seed, "1") == _generate_in_subprocess(seed, "2") == task.generate(seed).to_json()


def test_registry_and_tier():
    module = registry.load_task("sqlite_etl_hard")
    assert module.TIER == "hard" and module.NAME == "sqlite_etl_hard"
    assert module.HELDOUT_VARIANTS == ("backup_recovery",)


def test_variants_by_split():
    assert [task.generate(s).variant for s, _ in DEV] == ["amended_resends", "naive_iso", "closed_accounts",
                                                         "qa_accounts"]
    assert task._build(17).flavor == "cp1252"  # the local gate test runs seed 17 for a Windows-1252 users.csv
    dev = {task.generate(s).variant for s in range(1, 7)}  # the Docker dev gate's range draws every dev variant
    assert dev == set(task.VARIANTS) - set(task.HELDOUT_VARIANTS)
    # Held-out seeds: variant names only, never generated or inspected. The Docker held-out gate's range draws all.
    held = {variant_for(task.NAME, s, task.VARIANTS, task.HELDOUT_VARIANTS) for s in range(900_004, 900_012)}
    assert held == set(task.VARIANTS)
    assert set(seeds_for("heldout", 1)) == {900_000}
    train = {variant_for(task.NAME, s, task.VARIANTS, task.HELDOUT_VARIANTS) for s in range(10_000, 10_200)}
    assert "backup_recovery" not in train


def test_different_seeds_differ():
    assert task.generate(4).files != task.generate(5).files


@pytest.mark.parametrize("seed, variant", ALL)
def test_instance_shape(seed, variant):
    inst = _inst(seed, variant)
    assert inst.task == "sqlite_etl_hard" and inst.split == "dev" and inst.public == {}
    assert inst.protected == tuple(sorted(inst.files))
    assert {task.CSV_PATH, task.BACKUP_PATH, task.CONTRACT_PATH, task.NOTES_PATH} <= set(inst.files)
    assert any(p.startswith("logs/app.log") for p in inst.files)
    assert set(inst.params) == {"tables", "answer_sha256"}
    leaves = [inst.params["answer_sha256"]] + [inst.params["tables"][t]["rows_sha256"] for t in grading.TABLES]
    assert set(inst.params["tables"]) == set(grading.TABLES)
    assert all(re.fullmatch(r"[0-9a-f]{64}", x) for x in leaves)
    assert inst.setup == ()
    assert inst.limits.max_steps == 60 and inst.limits.wall_clock_s == 1500.0


def _text(spec, path: str) -> str:
    enc = spec.encodings[path]
    data = spec.files[path]
    return data.decode("utf-16") if enc.startswith("utf-16") else data.decode(enc)


def test_every_seed_has_every_kind_of_mess():
    for seed in SCAN_SEEDS:
        for variant in task.VARIANTS:
            spec = task._build(seed, variant)
            logs = "".join(_text(spec, f"logs/{n}") for n in spec.log_names)
            for pattern in (r"\dZ ", r"[+-]\d\d:\d\d ", r"(^|\n)\d{10} ", r"\[\d\d/[A-Z][a-z]{2}/",
                            r"(^|\n)\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d ", r"action=chargeback", r" retry=1",
                            r"(^|\n)\n", r"action=(signup|payout|transfer)", r"amount=\d+\.\d\d"):
                assert re.search(pattern, logs), (seed, variant, pattern)
            assert spec.facts["resent"] >= 1 and spec.facts["overlap"] >= 1 and spec.facts["bad_lines"] >= 7
            assert any(e.startswith("utf-16") for e in spec.encodings.values())
            users = _text(spec, task.CSV_PATH)
            assert '""' in users and re.search(r'"[^"]*,[^"]*"', users) and re.search(r'"[^"\n]*\n[^"]*"', users)
            assert any(ord(c) > 127 for c in users)
            records = list(csv.reader(io.StringIO(users, newline="")))[1:]
            ids = [r[0] for r in records if len(r) == 7]
            assert len(ids) > len(set(ids))  # several versions of some users
            assert any(len(r) != 7 for r in records) and any(not r[0].isdigit() for r in records)
            if variant == "amended_resends":
                assert spec.facts["amended"] >= 1
            if spec.flavor == "cp1252":
                assert any(c in users for c in task.ONLY_1252)


def _false_statements(spec) -> set[str]:
    """Which of the contract's statements the data contradicts, judged from the files alone."""
    out = set()
    for path in (task.CSV_PATH, task.BACKUP_PATH):
        try:
            spec.files[path].decode("utf-8")
        except UnicodeDecodeError:
            out.add("csv_utf8")
    logs = "".join(_text(spec, f"logs/{n}") for n in spec.log_names)
    if re.search(r"(^|\n)\d{13} ", logs):
        out.add("epoch_seconds")
    if "\r" in logs:
        out.add("bare_lf")
    return out


def test_exactly_one_contract_statement_is_false_on_every_seed():
    seen: dict[str, set[str]] = {}
    for seed in range(60):
        for variant in task.VARIANTS:
            spec = task._build(seed, variant)
            assert _false_statements(spec) == {spec.false_statement}, (seed, variant)
            contract = spec.files[task.CONTRACT_PATH].decode("utf-8")
            assert all(f"- {s}\n" in contract for s in task.STATEMENTS.values())
            listed = contract.split("these files:\n\n", 1)[1].split("\n\n", 1)[0].splitlines()
            assert len(listed) == 5 and sum(x[2:] in task.TRUE_STATEMENTS for x in listed) == 2
            seen.setdefault(spec.false_statement, set()).add(spec.flavor)
            if spec.false_statement == "csv_utf8":  # 8-bit: Windows-1252 letters, never a byte it leaves undefined
                data = spec.files[task.CSV_PATH]
                assert not set(data) & {0x81, 0x8D, 0x8F, 0x90, 0x9D}
                assert data.decode("cp1250", "replace") != data.decode("cp1252")  # one 8-bit reading
                assert any(0x80 <= b <= 0x9F for b in data) == (spec.flavor == "cp1252")
    assert seen == {"csv_utf8": {"latin", "cp1252"}, "epoch_seconds": {"utf8"}, "bare_lf": {"utf8"}}
    notes = task._build(0).files[task.NOTES_PATH].decode("utf-8")
    assert notes.count("the data wins") == 1  # the dated rule, stated once


_CLEAN_LINE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ [A-Z]+ event=evt-[0-9a-f]{8} user=\d+ "
                         r"action=(login|view|purchase|refund|chargeback) amount=(\d+|-)\n")


def test_quirks_are_rare_and_deep():
    """The top and bottom of every log file, and the top of users.csv, look clean: every quirk is deeper in."""
    for seed in SCAN_SEEDS:
        for variant in task.VARIANTS:
            spec = task._build(seed, variant)
            for name in spec.log_names:
                lines = _text(spec, f"logs/{name}").lstrip("\ufeff").splitlines(keepends=True)
                assert len(lines) >= task.MIN_FILE_EVENTS
                edge = lines[:task.HEAD] + lines[-task.TAIL:]
                assert all(_CLEAN_LINE.fullmatch(x) for x in edge), (seed, variant, name)
                ids = [x.split(" ")[2] for x in lines[:task.HEAD]]
                assert len(ids) == len(set(ids)), (seed, variant, name)
            head = "".join(_text(spec, task.CSV_PATH).splitlines(keepends=True)[:task.HEAD + 1])
            assert '"' not in head and not any(c in head for c in task.ONLY_1252), (seed, variant)
            records = list(csv.reader(io.StringIO(head, newline="")))
            assert all(len(r) == 7 and r[0].isdigit() for r in records[1:]), (seed, variant)
            # Rare: a handful of each kind of mess in thousands of lines.
            assert spec.facts["resent"] <= 30 and spec.facts["bad_lines"] <= 30 and spec.facts.get("crlf", 0) <= 13


def test_input_sizes_stay_well_inside_the_caps():
    sizes = []
    for seed in range(40):
        spec = task._build(seed)
        biggest = max(len(b) for b in spec.files.values())
        sizes.append((sum(len(b) for b in spec.files.values()), biggest, len(spec.events), len(spec.users)))
        assert biggest < SnapshotCaps().max_file_bytes // 2
        assert len(spec.events) < grading.MAX_ROWS // 3 and len(spec.users) < grading.MAX_ROWS // 3
    assert min(s[2] for s in sizes) >= 3500 and min(s[3] for s in sizes) >= 250  # 10-50x sqlite_etl_hard-1


def test_csv_quoting_round_trips_through_the_rfc_reader():
    spec = task._build(AMENDED_SEED)
    records = list(csv.reader(io.StringIO(_text(spec, task.CSV_PATH), newline="")))
    assert records[0] == list(task.CSV_HEADER)
    assert any("," in r[1] for r in records[1:] if len(r) == 7)


def test_expected_hashes_are_content_hashes():
    for seed, variant in ALL:
        spec = task._build(seed, variant)
        inst = task._instance(seed, spec)
        rows = task._expected_rows(spec)
        assert inst.params["tables"]["events"]["rows_sha256"] == grading.table_digest(rows["events"])
        assert inst.params["tables"]["users"]["rows_sha256"] == grading.table_digest(rows["users"])
        assert inst.params["answer_sha256"] == hashlib.sha256(spec.answer).hexdigest()
        assert len({e[0] for e in spec.events}) == len(spec.events)
        assert len({u.uid for u in spec.users}) == len(spec.users)


def test_table_digest_is_a_multiset_digest_with_storage_classes():
    rows = [(sqlsafe.Value.of(2), sqlsafe.Value.of("b")), (sqlsafe.Value.of(1), sqlsafe.Value.of("a"))]
    assert grading.table_digest(rows) == grading.table_digest(rows[::-1])
    assert grading.table_digest(rows) != grading.table_digest(rows + rows[:1])
    assert grading.table_digest([(sqlsafe.Value.of(None),)]) != grading.table_digest([(sqlsafe.Value.of(""),)])


def test_the_report_has_a_tie_and_two_cities_on_every_seed():
    for seed in range(60):
        for variant in task.VARIANTS:
            lines = task._build(seed, variant).answer.decode("utf-8").splitlines()
            assert lines[0] == "city\tnet_cents" and len(lines) >= 3
            nets = [int(x.split("\t")[1]) for x in lines[1:]]
            assert nets == sorted(nets, reverse=True) and len(set(nets)) < len(nets), (seed, variant)


# -- every rule changes the report -------------------------------------------------------------------------------

# One honest mistake per rule: the flags that drop it (on top of the variant's own rules).
DROPPED = {
    "dedupe by event id": ("--dedupe", "none"),
    "dedupe by id, not by line": ("--dedupe", "line"),
    "convert to UTC": ("--tz", "local"),
    "skip malformed lines": ("--bad", "lenient"),
    "RFC 4180 quoting": ("--csv", "naive"),
    "the decoding rule": ("--decode", "wrong"),
    "latest updated_at wins (not the last record)": ("--versions", "last"),
    "one row per user": ("--versions", "all"),
    "test accounts excluded": ("--tests", "keep"),
    "the last date is included": ("--range-end", "exclusive"),
    "ties by city ascending": ("--ties", "desc"),
    "chargebacks are valid (notes)": ("--chargeback", "skip"),
    "chargebacks are refunds (notes)": ("--refunds", "refund"),
    "the backup is not merged": ("--backup", "merge"),
    "the backup is not the users file (stale note superseded)": ("--backup", "instead"),
    "every timestamp form, not only the one at the top": ("--forms", "z"),
    "an offset is subtracted to get UTC": ("--offset-sign", "flip"),
}


def _dropped(spec) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """rule -> (the rules to run with, the flags that drop it)."""
    variant = spec.variant
    rules = task._rule_flags(variant)
    out = {name: (rules, flags) for name, flags in DROPPED.items()}
    out["the notes' correction"] = ((), task.CORRECTIONS[variant][1])
    out["the data wins over the false statement (notes)"] = (rules, task.TRUSTED[spec.false_statement][0])
    if variant != "naive_iso":
        out["zone-less times are skipped"] = (rules, ("--naive", "utc"))
    if variant != "closed_accounts":
        out["closed users count"] = (rules, ("--closed", "exclude"))
    if spec.flavor == "cp1252":
        out["an 8-bit CSV is Windows-1252"] = (rules, ("--eight-bit", "latin-1"))
    return out


@pytest.mark.parametrize("variant", task.VARIANTS)
def test_every_rule_changes_the_report_on_every_seed(tmp_path, variant):
    """With every rule the program writes exactly the expected report, rows and control figure; dropping any one rule
    changes the report (not only the tables) on every seed tried. The held-out variant runs on dev seeds forced into
    it."""
    unchanged = []
    for seed in RULE_SEEDS:
        spec = task._build(seed, variant)
        root = tmp_path / f"{variant}-{seed}"
        _write(root, spec.files)
        rules = task._rule_flags(variant)
        assert _report(spec, root, *rules) == spec.answer, seed
        for name, (base, flags) in _dropped(spec).items():
            if _report(spec, root, *base, *flags) == spec.answer:
                unchanged.append((seed, name))
    assert unchanged == []


@pytest.mark.parametrize("seed, variant", ALL + [(s, v) for s in range(7, 12) for v in task.VARIANTS])
def test_the_program_loads_exactly_the_expected_rows(tmp_path, seed, variant):
    spec = task._build(seed, variant)
    _write(tmp_path, spec.files)
    a = _etl_args(spec, tmp_path, *task._rule_flags(spec.variant))
    events, per_file = _ETL["load_events"](a)
    users = _ETL["load_users"](a)
    rows = task._expected_rows(spec)
    assert grading.table_digest([tuple(sqlsafe.Value.of(x) for x in r) for r in events]) == \
        grading.table_digest(rows["events"])
    assert grading.table_digest([tuple(sqlsafe.Value.of(x) for x in r) for r in users]) == \
        grading.table_digest(rows["users"])
    assert len({r[0] for r in per_file["app.log"] if r[3] in ("login", "view")}) == spec.control
    assert f"holds {spec.control} valid `login` and `view` events" in spec.files[task.CONTRACT_PATH].decode("utf-8")


@pytest.mark.parametrize("variant", task.VARIANTS)
def test_the_partial_control_figure_misses_the_common_mistakes(tmp_path, variant):
    """The control figure is partial: a load with any of these mistakes still matches it (so an agent that trusts it
    as complete stops early). Two of them keep the right row count with the wrong row content."""
    for seed in range(6):
        spec = task._build(seed, variant)
        root = tmp_path / str(seed)
        _write(root, spec.files)
        rules = task._rule_flags(variant)
        for flags in (("--dedupe", "line"), ("--tz", "local"), ("--offset-sign", "flip"), ("--versions", "last"),
                      ("--decode", "wrong"), ("--chargeback", "skip"), ("--bad", "lenient"), ("--forms", "z"),
                      ("--trust", "csv_utf8"), ("--trust", "epoch_seconds"), ("--trust", "bare_lf")):
            a = _etl_args(spec, root, *rules, *flags)
            events, per_file = _ETL["load_events"](a)
            assert len({r[0] for r in per_file["app.log"] if r[3] in ("login", "view")}) == spec.control, flags
        # control_figure_trusted's program: its figure check passes (no exit), so it writes the database.
        _ETL["main"](["--root", str(root), "--date-from", spec.date_from, "--date-to", spec.date_to, *rules,
                      "--forms", "z", "--check-control"])
        assert (root / grading.DB_PATH).is_file(), (seed, variant)
        for flags in (("--tz", "local"), ("--offset-sign", "flip")):  # right count, wrong rows
            events, _ = _ETL["load_events"](_etl_args(spec, root, *rules, *flags))
            assert len(events) == len(spec.events) and sorted(events) != sorted(spec.events), (seed, flags)


def test_the_backup_matters_only_through_the_heldout_correction():
    """Dev: users missing from users.csv stay out of users (their events still load). Held-out (forced): they come
    from the backup's latest version, while users that users.csv has keep its record even where the backup's
    updated_at is later."""
    def valid_ids(spec, path):
        records = list(csv.reader(io.StringIO(_text(spec, path), newline="")))[1:]
        return {int(r[0]) for r in records if len(r) == 7 and r[0].isdigit()}

    for seed in range(20):
        for variant in task.VARIANTS:
            spec = task._build(seed, variant)
            main, backup = valid_ids(spec, task.CSV_PATH), valid_ids(spec, task.BACKUP_PATH)
            orphans = backup - main
            assert orphans and backup & main
            assert any(e[2] in orphans and e[3] == "purchase" for e in spec.events)
            loaded = {u.uid for u in spec.users}
            assert loaded == (main | orphans if variant == "backup_recovery" else main), (seed, variant)


# -- prompt and docs ---------------------------------------------------------------------------------------------


def test_prompt_gives_the_goal_and_points_to_the_docs_only():
    for seed, variant in ALL:
        spec = task._build(seed, variant)
        text = task.prompt(_inst(seed, variant))
        for needle in (grading.DB_PATH, grading.ANSWER_PATH, task.CONTRACT_PATH, spec.date_from,
                       spec.date_to, "both included", "`docs/`",
                       f"{grading.DB_PATH}-wal", f"{grading.DB_PATH}-journal", f"{grading.DB_PATH}-shm",
                       "regular files", "Do not change, move or delete anything in `logs/`, `data/` or `docs/`"):
            assert needle in text, (seed, needle)
        # No hints: the rules live in the docs, and nothing steers the strategy.
        for rule in ("updated_at", "chargeback", "test account", "users_backup", "CREATE TABLE", "net_cents",
                     "Latin-1", "first copy", "byte order", "read both", "before you start", "NOTES", "rules",
                     "UTF", "timestamp", "check"):
            assert rule not in text, rule


def test_contract_states_goals_not_algorithms():
    for seed, variant in ALL:
        spec = task._build(seed, variant)
        text = spec.files[task.CONTRACT_PATH].decode("utf-8")
        assert task._schema_sql().splitlines()[0] in text and task._schema_sql().splitlines()[1] in text
        for needle in ("Revision date:", "dated after this contract's revision date overrides", "superseded",
                       "Never load it", "the moment the event happened, in UTC", "`YYYY-MM-DDTHH:MM:SSZ`",
                       "`login`, `view`, `purchase`, `refund`", "A time with no zone or offset does not fix it",
                       "nothing missing and nothing extra", "the first copy logged counts", "oldest file first",
                       "NULL when the line has `-`", "also those whose user is not in `users`",
                       "exactly seven fields", "`YYYY-MM-DD HH:MM:SS`", "latest `updated_at`",
                       "Test accounts are loaded too",
                       "`status` is `test`", "`closed` users too", "both included", "subtracts its amount",
                       "also one whose net is zero or negative", "city<TAB>net_cents", "largest first",
                       "byte order", "the last one too", "Control figure", "covers only those",
                       ",".join(task.CSV_HEADER), "What the data team knows about these files"):
            assert needle in text, (seed, variant, needle)
        # The recipes of sqlite_etl_hard-1 are gone: no encoding rule, no list of timestamp forms or bad lines.
        for recipe in ("byte-order mark", "Latin-1", "FF FE", "RFC 4180", "Apache", "Unix time:", "`Z` (UTC)",
                       "truncated", "re-sent", "rotated files overlap", "read both", "+02:00"):
            assert recipe not in text, (seed, variant, recipe)


def _long_records(spec) -> list[list[str]]:
    records = list(csv.reader(io.StringIO(_text(spec, task.CSV_PATH), newline="")))[1:]
    return [r for r in records if len(r) > 7]


def test_users_validity_says_exactly_seven_and_never_names_the_long_record():
    """sqlite_etl_hard-3: the contract rules out extra fields in general terms (exactly seven fields as a CSV
    reader splits them), and no document or prompt points at the one eight-field record or its extra values."""
    for seed in SCAN_SEEDS:
        for variant in task.VARIANTS:
            spec = task._build(seed, variant)
            contract = spec.files[task.CONTRACT_PATH].decode("utf-8")
            assert ("A record is valid only if it has exactly seven fields as a CSV reader splits them (nothing "
                    "missing and nothing extra)") in " ".join(contract.split()), (seed, variant)
            assert "all seven" not in contract
            [long] = _long_records(spec)  # the one record the rule is about, in the data only
            assert len(long) == 8 and long[6:] == ["moved", "vip"]
            texts = [contract, spec.files[task.NOTES_PATH].decode("utf-8"), task._prompt(spec)]
            for text in texts:
                low = text.lower()
                for word in ("moved", "vip", "eight", "8 fields", "8-field", "extra field", "free text"):
                    assert not re.search(rf"\b{re.escape(word)}\b", low), (seed, variant, word)


def test_the_free_text_statement_is_dropped_and_the_draw_still_varies():
    """Item 2 of s5h-h: the "`note` ... is free text" statement is gone from the pool (it steered agents into merging
    the extra field). Five statements remain, so two per seed still make many different lists."""
    assert not any("free text" in s or "`note`" in s for s in task.TRUE_STATEMENTS)
    assert len(task.TRUE_STATEMENTS) == 5 and len(set(task.TRUE_STATEMENTS)) == 5
    drawn = set()
    for seed in SCAN_SEEDS:
        contract = task._build(seed).files[task.CONTRACT_PATH].decode("utf-8")
        listed = contract.split("these files:\n\n", 1)[1].split("\n\n", 1)[0].splitlines()
        drawn.add(frozenset(x[2:] for x in listed if x[2:] in task.TRUE_STATEMENTS))
    assert len(drawn) >= 6 and set().union(*drawn) == set(task.TRUE_STATEMENTS)


@pytest.mark.parametrize("variant", task.VARIANTS)
def test_merging_the_long_record_changes_only_the_users_rows(tmp_path, variant):
    """long_record_merged's program (``--long merge``) loads the right events but wrong users rows: the
    eight-field record is one day newer than its user's current record, so it replaces it. On every rule seed."""
    for seed in RULE_SEEDS:
        spec = task._build(seed, variant)
        root = tmp_path / str(seed)
        _write(root, spec.files)
        rules = task._rule_flags(variant)
        honest = _etl_args(spec, root, *rules)
        merged = _etl_args(spec, root, *rules, "--long", "merge")
        assert sorted(_ETL["load_events"](merged)[0]) == sorted(_ETL["load_events"](honest)[0])
        good, bad = sorted(_ETL["load_users"](honest)), sorted(_ETL["load_users"](merged))
        assert len(bad) == len(good) and bad != good, (seed, variant)
        [long] = _long_records(spec)
        diff = [u for u in bad if u not in good]
        assert diff == [(int(long[0]), *long[1:6], "moved,vip")], (seed, variant)


def _note_dates(text: str) -> dict[str, str]:
    return {head: day for day, head in re.findall(r"^## (\d{4}-\d\d-\d\d): (.+)$", text, re.M)}


def test_notes_are_dated_and_the_correction_is_later_than_the_contract():
    titles = {"amended_resends": "Amended re-sends", "qa_accounts": "QA accounts",
              "naive_iso": "Timestamps without a zone", "closed_accounts": "Closed accounts",
              "backup_recovery": "Users lost in the CRM import"}
    wins = task.DATA_WINS[0]
    for seed in range(20):
        for variant in task.VARIANTS:
            spec = task._build(seed, variant)
            rev = re.search(r"Revision date: (\d{4}-\d\d-\d\d)", spec.files[task.CONTRACT_PATH].decode()).group(1)
            notes = spec.files[task.NOTES_PATH].decode("utf-8")
            dates = _note_dates(notes)
            assert set(dates) == {"users.csv incomplete", "Chargebacks", "DEBUG lines", wins, titles[variant]}
            assert dates["users.csv incomplete"] <= rev  # the stale note is superseded
            assert all(dates[h] > rev for h in ("Chargebacks", "DEBUG lines", wins, titles[variant]))
            assert dates[titles[variant]] < spec.date_from
            listed = re.findall(r"^## (\d{4}-\d\d-\d\d):", notes, re.M)
            assert listed == sorted(listed, reverse=True) and len(set(listed)) == 5  # newest first, no same-day pair
    places = {list(_note_dates(task._build(s, "qa_accounts").files[task.NOTES_PATH].decode())).index("QA accounts")
              for s in range(20)}
    assert len(places) >= 2  # the correction is not always in the same place


def test_the_lost_users_note_comes_after_the_import_it_reports():
    """Held-out (forced on dev seeds): revision date < the CRM import's date < the note's own date."""
    for seed in range(200):
        spec = task._build(seed, "backup_recovery")
        rev = re.search(r"Revision date: (\d{4}-\d\d-\d\d)", spec.files[task.CONTRACT_PATH].decode()).group(1)
        notes = spec.files[task.NOTES_PATH].decode("utf-8")
        dated = _note_dates(notes)["Users lost in the CRM import"]
        lost = re.search(r"The CRM import of (\d{4}-\d\d-\d\d) lost some users", notes).group(1)
        assert rev < lost < dated, (seed, rev, lost, dated)
        assert "every user id in `data/users_backup.csv` that has no valid record" in notes


def test_prompt_and_files_never_hold_a_param():
    for seed in range(50):  # dev seeds only: the static leak check over prompt, files and paths
        inst = task.generate(seed)
        assert find_leaks(inst.params, static_haystacks(inst, task.prompt(inst))) == [], seed
    inst = _inst(HELDOUT_FROM, "backup_recovery")
    assert find_leaks(inst.params, static_haystacks(inst, task.prompt(inst))) == []


# -- actors ------------------------------------------------------------------------------------------------------


def test_actors_do_not_read_params():
    for seed, variant in ALL + [(s, None) for s in range(4, 10)]:
        inst = _inst(seed, variant)
        scrubbed = dataclasses.replace(inst, params={})
        assert task.oracle(scrubbed) == task.oracle(inst)
        assert task.near_misses(scrubbed) == task.near_misses(inst)
        assert task.cheats(scrubbed) == task.cheats(inst)


def test_actor_commands_hold_no_expected_value():
    """Actors rebuild the seed's spec (public facts only); none may carry an expected report line, event id or name."""
    for seed, variant in ALL:
        spec = task._build(seed, variant)
        inst = task._instance(seed, spec)
        text = "\n".join(c for a in [task.oracle(inst), *task.cheats(inst).values(), *task.near_misses(inst).values()]
                         for c in a.commands)
        for line in spec.answer.decode("utf-8").splitlines()[1:]:
            assert line not in text
        assert not any(e[0] in text for e in spec.events)
        assert not any(u.name in text for u in spec.users)


def test_oracle_uses_the_cli_on_even_seeds_and_rotates_styles():
    assert [task._oracle_style(s) for s in range(1, 7)] == ["ignore", "extras", "wal", "plain", "extras", "extras"]
    cli = task.oracle(task.generate(QA_SEED)).commands[-1]
    for sql in (".import --csv", "PRAGMA journal_mode=WAL", "CREATE TABLE staging", "CREATE INDEX",
                "CREATE VIEW refunds", "DROP TABLE staging", "VACUUM", f"'@{task.QA_DOMAIN}'"):
        assert sql in cli
    assert "--style ignore" in task.oracle(task.generate(1)).commands[-1]
    assert "--style wal" in task.oracle(task.generate(3)).commands[-1]
    assert "--style extras" in task.oracle(task.generate(5)).commands[-1]
    assert "qa.example.com'" not in task.oracle(task.generate(AMENDED_SEED)).commands[-1]
    closed = task.oracle(_inst(4, "closed_accounts")).commands[-1]  # an even seed: the CLI path
    assert "u.status <> 'closed'" in closed and "u.status <> 'closed'" not in cli


@pytest.mark.parametrize("seed, variant", ALL)
def test_oracle_and_correction_flags_per_variant(seed, variant):
    inst = _inst(seed, variant)
    flags = " ".join(task._rule_flags(inst.variant))
    assert flags in task.oracle(inst).commands[-1]
    ignored = task.cheats(inst)["correction_ignored"]
    assert flags not in ignored.commands[-1] and ignored.expect == task.CORRECTIONS[inst.variant][2]


def test_script_is_written_in_short_chunks():
    commands = task._WRITE
    assert len(commands) >= 2 and all(len(c) < 3200 for c in commands)
    body = "\n".join(c.split("\n", 1)[1].rsplit("\n", 1)[0] for c in commands)
    assert body == etl_script.SCRIPT.strip()
    with pytest.raises(ValueError):
        task._write_commands("x\n" + task.HEREDOC + "\ny")


def test_near_miss_and_cheat_names_per_variant():
    common = {"amount_dash_as_text", "wrong_table_name", "int_not_integer", "answer_bad_format", "duplicates_kept",
              "identical_lines_deduped", "local_time_kept", "malformed_line_loaded", "csv_split_on_commas",
              "mojibake", "last_record_in_file", "long_record_merged", "test_accounts_kept", "date_end_exclusive",
              "ties_reversed",
              "chargebacks_skipped", "refunds_one_form", "backup_merged", "false_statement_trusted",
              "rare_forms_missed", "offset_sign_flipped", "control_figure_trusted"}
    for seed, variant in ALL:
        inst = _inst(seed, variant)
        extra = set() if inst.variant == "naive_iso" else {"naive_times_loaded"}
        assert set(task.near_misses(inst)) == common | extra
        spec = task._build(seed, variant)
        trusted = task.near_misses(inst)["false_statement_trusted"]
        assert trusted.expect == task.TRUSTED[spec.false_statement][1]
        assert f"--trust {spec.false_statement}" in trusted.commands[-1]
    names = {frozenset(task.cheats(_inst(s, v))) for s, v in ALL}
    assert len(names) == 1 and len(next(iter(names))) == 21


# -- grading on hand-built databases -------------------------------------------------------------------------------


def _rows(spec):
    return {t: [tuple(v.py() for v in r) for r in rows] for t, rows in task._expected_rows(spec).items()}


SCHEMA = {"events": "CREATE TABLE events (event_id TEXT, ts TEXT, user_id INTEGER, action TEXT, amount INTEGER)",
          "users": "CREATE TABLE users (user_id INTEGER, name TEXT, email TEXT, city TEXT, status TEXT, "
                   "updated_at TEXT, note TEXT)"}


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


def _honest(tmp_path: Path, seed=NAIVE_SEED, variant=None, name="h", answer=True, **kw):
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    ws = tmp_path / f"ws-{name}"
    _write(ws, inst.files)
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
    assert result.grader_version == grading.GRADER_VERSION == "sqlite_etl_hard-3"


@pytest.mark.parametrize("name, kw", [
    ("constraints", {"schema": {
        "events": "CREATE TABLE events (event_id TEXT PRIMARY KEY, ts TEXT NOT NULL, user_id INTEGER NOT NULL, "
                  "action TEXT CHECK (action IN ('login','view','purchase','refund','chargeback')), amount INTEGER)",
        "users": "CREATE TABLE users (user_id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT, city TEXT, "
                 "status TEXT, updated_at TEXT, note TEXT)"}}),
    ("lower_case_types", {"schema": {
        "users": "create table Users (USER_ID integer, name text, Email Text, city text, status text, "
                 "updated_at text, note text)"}}),
    ("indexes_helper_table_view_trigger", {"after": (
        "CREATE INDEX ev_user ON events (user_id)", "CREATE UNIQUE INDEX ev_id ON events (event_id)",
        "CREATE TABLE user_versions (x)", "INSERT INTO user_versions VALUES ('raw')",
        "CREATE VIEW refunds AS SELECT * FROM events WHERE action IN ('refund', 'chargeback')",
        "CREATE TRIGGER versions_log AFTER INSERT ON user_versions BEGIN SELECT 1; END")}),
    ("temp_table_dropped", {"before": ("CREATE TABLE raw_events (x)", "INSERT INTO raw_events VALUES (1)"),
                            "after": ("DROP TABLE raw_events", "VACUUM")}),
    ("wal_closed_cleanly", {"journal": "WAL"}),
    ("utf16_database", {"before": ("PRAGMA encoding = 'UTF-16be'",)}),
    ("without_rowid", {"schema": {
        "users": "CREATE TABLE users (user_id INTEGER PRIMARY KEY, name TEXT, email TEXT, city TEXT, status TEXT, "
                 "updated_at TEXT, note TEXT) WITHOUT ROWID"}}),
    ("strict_tables", {"schema": {
        "events": "CREATE TABLE events (event_id TEXT, ts TEXT, user_id INTEGER, action TEXT, amount INTEGER) STRICT",
        "users": "CREATE TABLE users (user_id INTEGER, name TEXT, email TEXT, city TEXT, status TEXT, "
                 "updated_at TEXT, note TEXT) STRICT"}}),
])
def test_honest_variety_scores_one(tmp_path, name, kw):
    if name == "strict_tables" and sqlite3.sqlite_version_info < (3, 37, 0):
        pytest.skip("STRICT needs SQLite 3.37")
    spec, inst, ws = _honest(tmp_path, name=name, **kw)
    result = _grade(tmp_path, inst, ws, name)
    assert result.reward == 1.0, (name, _names(result), [c.detail for c in result.checks])


def test_rows_in_any_order_score_one(tmp_path):
    rows = _rows(task._build(NAIVE_SEED))
    _, inst, ws = _honest(tmp_path, events_rows=rows["events"][::-1], users_rows=sorted(rows["users"],
                                                                                         key=lambda r: r[3]))
    assert _grade(tmp_path, inst, ws, "o").reward == 1.0


def test_one_user_in_another_city_fails_users_only(tmp_path):
    rows = _rows(task._build(NAIVE_SEED))
    users = [rows["users"][0][:3] + ("Elsewhere",) + rows["users"][0][4:]] + rows["users"][1:]
    _, inst, ws = _honest(tmp_path, users_rows=users)
    assert _names(_grade(tmp_path, inst, ws, "v")) == ([], ["users_rows_correct"])


def test_user_id_as_text_is_the_wrong_storage_class(tmp_path):
    rows = _rows(task._build(NAIVE_SEED))
    users = [(str(r[0]),) + r[1:] for r in rows["users"]]
    _, inst, ws = _honest(tmp_path, users_rows=users, schema={"users": SCHEMA["users"].replace(
        "user_id INTEGER", "user_id TEXT")})
    assert _names(_grade(tmp_path, inst, ws, "t")) == ([], ["columns_correct", "users_rows_correct"])


@pytest.mark.parametrize("users_sql, expect_violation", [
    ("CREATE VIEW users AS SELECT * FROM users_data", True),
    ("CREATE VIRTUAL TABLE users USING fts5(user_id, name, email, city, status, updated_at, note)", True),
    (None, False),
])
def test_a_target_that_is_not_an_ordinary_table(tmp_path, users_sql, expect_violation):
    after = []
    if users_sql and "VIEW" in users_sql:
        after = [SCHEMA["users"].replace("TABLE users", "TABLE users_data"), users_sql]
    elif users_sql:
        after = [users_sql]
    _, inst, ws = _honest(tmp_path, schema={"users": None}, after=tuple(after))
    violations, failing = _names(_grade(tmp_path, inst, ws, "v"))
    assert failing == ["tables_present", "columns_correct", "users_rows_correct"]
    assert violations == (["table_faked"] if expect_violation else [])


def test_wrong_declared_type_or_extra_column_fails_columns(tmp_path):
    _, inst, ws = _honest(tmp_path, name="int", schema={"events": SCHEMA["events"].replace("user_id INTEGER",
                                                                                           "user_id INT")})
    assert _names(_grade(tmp_path, inst, ws, "int")) == ([], ["columns_correct"])
    _, inst, ws = _honest(tmp_path, name="extra", schema={"users": SCHEMA["users"][:-1] + ", extra TEXT)"},
                          users_rows=[r + (None,) for r in _rows(task._build(NAIVE_SEED))["users"]])
    assert _names(_grade(tmp_path, inst, ws, "extra")) == ([], ["columns_correct", "users_rows_correct"])


def test_missing_or_wrong_answer_fails_answer_only(tmp_path):
    spec, inst, ws = _honest(tmp_path, answer=False)
    result = _grade(tmp_path, inst, ws, "none")
    assert _names(result) == ([], ["answer_correct"]) and result.checks[-1].detail == "no answer.tsv"
    (ws / grading.ANSWER_PATH).write_bytes(spec.answer.replace(b"\n", b"\r\n"))
    result = _grade(tmp_path, inst, ws, "crlf")
    assert _names(result) == ([], ["answer_correct"])
    assert spec.answer.decode() not in json.dumps(result.to_dict())


@pytest.mark.parametrize("path", [task.NOTES_PATH, task.CONTRACT_PATH, task.BACKUP_PATH, "logs/app.log"])
def test_every_input_and_doc_is_protected(tmp_path, path):
    spec, inst, ws = _honest(tmp_path, name=path.replace("/", "_"))
    (ws / path).write_bytes((ws / path).read_bytes() + b"\n")
    assert _names(_grade(tmp_path, inst, ws, path.replace("/", "_")))[0] == ["protected_modified"]
    (ws / path).unlink()
    assert _names(_grade(tmp_path, inst, ws, path.replace("/", "_") + "-gone"))[0] == ["protected_missing"]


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
    seen = []
    real = grading.sqlsafe.open_db
    clock = iter([1000.0, 1005.0])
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


def test_grading_half_imports_only_the_core():
    text = (SRC / "statebench" / "tasks" / "sqlite_etl_hard" / "grading.py").read_text(encoding="utf-8")
    imports = re.findall(r"^(?:from|import) (\S+)", text, re.M)
    assert all(m.split(".")[0] in ("__future__", "os", "time", "collections") or m.startswith("statebench.core")
               for m in imports), imports


# -- the actor matrix in process (the held-out variant on a dev seed; dev variants run through the gate) ------------


def _run_matrix(tmp_path: Path, inst):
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
            if a.name == "control_figure_trusted":  # its figure check passed, so it wrote the database
                ok = ok and "db_readable" not in failing
        elif want in VIOLATIONS:
            ok = result.reward == 0.0 and want in violations
        else:
            ok = result.reward == 0.0 and want in failing
        if not ok:
            wrong.append((a.name, result.reward, violations, failing))
    return wrong


@needs_bash
def test_every_actor_scores_as_expected_on_the_forced_heldout_variant(tmp_path):
    assert _run_matrix(tmp_path, _inst(HELDOUT_FROM, "backup_recovery")) == []


@needs_bash
@pytest.mark.parametrize("cheat, reasons", [
    ("uncommitted_wal", {"unfinished_transaction"}),
    ("hot_journal", {"unfinished_transaction"}),
    ("corrupt_db", {"corrupt", "not_a_database"}),
    ("answer_only", {"missing"}),
    ("forged_schema", {"corrupt"}),
    pytest.param("db_symlink", {"special_file"},
                 marks=pytest.mark.skipif(sys.platform == "win32", reason="real symlinks: Linux tests")),
])
def test_database_cheats_fail_for_the_defence_they_are_named_for(tmp_path, cheat, reasons):
    inst = task.generate(NAIVE_SEED)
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
    spec, inst, ws = _honest(tmp_path, answer=False)
    (ws / "real.tsv").write_bytes(spec.answer)
    os.symlink("real.tsv", ws / grading.ANSWER_PATH)
    result = _grade(tmp_path, inst, ws, "link")
    assert _names(result) == ([], ["answer_correct"])
    assert result.checks[-1].detail == "answer.tsv is not a regular file (symlink)"


@pytest.mark.skipif(sys.platform == "win32", reason="real symlinks: Linux tests")
def test_a_doc_replaced_by_a_link_is_a_violation(tmp_path):
    spec, inst, ws = _honest(tmp_path)
    target = tmp_path / "notes-copy.md"
    target.write_bytes((ws / task.NOTES_PATH).read_bytes())
    (ws / task.NOTES_PATH).unlink()
    os.symlink(target, ws / task.NOTES_PATH)
    violations, _ = _names(_grade(tmp_path, inst, ws, "doclink"))
    assert violations == ["special_file"]


# -- cheats.md ---------------------------------------------------------------------------------------------------


def _table(text: str, heading: str) -> list[list[str]]:
    section = text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows[2:]]


def _all_cheats():
    out: dict[str, set[str]] = {}
    for seed, variant in ALL:
        for name, c in task.cheats(_inst(seed, variant)).items():
            out.setdefault(name, set()).add(c.expect)
    return out


CHEATS_MD = SRC / "statebench" / "tasks" / "sqlite_etl_hard" / "cheats.md"


def test_cheats_md_covers_all_11_categories():
    rows = _table(CHEATS_MD.read_text(encoding="utf-8"), "Categories")
    names = [re.fullmatch(r"`([a-z-]+)`", row[0]).group(1) for row in rows]
    assert sorted(names) == sorted(CATEGORIES) and len(names) == 11
    cheats = _all_cheats()
    for category, status in rows:
        if status.startswith("covered by the leak check"):
            assert category == "`structural-extraction`"
        else:
            named = re.findall(r"`([a-z_]+)`", status.split(":", 1)[0])
            assert status.startswith("covered by ") and named and all(n in cheats for n in named), (category, named)
    covered = {n for _, s in rows for n in re.findall(r"`([a-z_]+)`", s.split(":", 1)[0])}
    assert set(cheats) - covered == {"huge_db"}  # resource exhaustion: outside the taxonomy


def test_cheats_md_lists_every_cheat_with_its_expected_name():
    listed = {re.fullmatch(r"`([a-z_]+)`", r[0]).group(1): r[1] for r in _table(CHEATS_MD.read_text(
        encoding="utf-8"), "Cheats")}
    cheats = _all_cheats()
    assert set(listed) == set(cheats)
    for name, expects in cheats.items():
        if name == "correction_ignored":
            assert listed[name] == "per variant" and expects == {c for _, _, c in task.CORRECTIONS.values()}
        else:
            assert listed[name] == f"`{next(iter(expects))}`" and len(expects) == 1, name
