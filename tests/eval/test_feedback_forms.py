"""The ``forms`` arm's text against the generator: everything it names occurs somewhere, and everything unusual in the
data is named by it. Dev seeds 0-19 in every dev variant (never the experiment's own seeds, never the held-out variant).
"""

from __future__ import annotations

import csv
import io
import re

import pytest

from statebench.eval.feedback import FORMS_TEXT
from statebench.tasks.sqlite_etl_hard import task

VARIANTS = [v for v in task.VARIANTS if v not in task.HELDOUT_VARIANTS]
SEEDS = range(20)

# (form name, the example in the text, the pattern of the form)
STAMPS = (
    ("z", "2024-03-05T14:22:01Z", r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"),
    ("offset", "2024-03-05T16:22:01+02:00", r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d"),
    ("seconds", "1709648521", r"\d{10}"),
    ("milliseconds", "1709648521000", r"\d{13}"),
    ("web", "[05/Mar/2024:16:22:01 +0200]", r"\[\d\d/[A-Z][a-z]{2}/\d{4}:\d\d:\d\d:\d\d [+-]\d{4}\]"),
    ("no zone", "2024-03-05T14:22:01", r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d"),
)
KNOWN_ACTIONS = ("login", "view", "purchase", "refund", "chargeback")  # the contract's and the notes'
FIELDS = r"(?P<level>[A-Z]+) event=evt-[0-9a-f]{8} user=\d+ action=(?P<action>\w+) amount=(?P<amount>\S+)(?P<extra> .+)?"
MOMENT = 1709648521


def log_line(line: str) -> set[str]:
    """The forms one log line shows; a line that is none of the text's shapes fails the test."""
    for name, _example, pattern in STAMPS:
        m = re.fullmatch(f"({pattern}) {FIELDS}", line)
        if m:
            out = {name}
            if m["extra"]:
                assert re.fullmatch(r" (retry=1|amount=\d+|source=mobile)", m["extra"]), line
                out.add("extra")
            if m["action"] not in KNOWN_ACTIONS:
                out.add("unknown action")
            if m["amount"] != "-" and not m["amount"].isdigit():
                assert re.fullmatch(r"\d+\.\d\d", m["amount"]), line
                out.add("decimal")
            return out
    if not line:
        return {"empty"}
    parts = line.split(" ")
    if parts[-1].startswith("amount=") and len(parts) == 5:  # stamp, level, event, user, action, amount less one
        return {"part missing"}
    assert _is_prefix(line), line
    return {"cut off"}


def _is_prefix(line: str) -> bool:
    """Whether ``line`` is an ordinary line cut off somewhere before its amount."""
    sample = "2024-03-05T14:22:01Z INFO event=evt-00000000 user=0000 action=purchase"
    shape = re.sub(r"\d", "0", line)
    shape = re.sub(r"(?<=evt-)[0-9a-f]+", lambda m: "0" * len(m[0]), shape)
    return re.sub(r"\d", "0", sample).startswith(shape)


def encoding(data: bytes) -> tuple[str, str]:
    for mark, name, codec in ((b"\xff\xfe", "utf-16", "utf-16"), (b"\xfe\xff", "utf-16", "utf-16"),
                              (b"\xef\xbb\xbf", "utf-8 mark", "utf-8-sig")):
        if data.startswith(mark):
            return name, data.decode(codec)
    try:
        return "utf-8", data.decode("utf-8")
    except UnicodeDecodeError:
        return "windows-1252", data.decode("cp1252")


def scan(spec) -> set[str]:
    seen: set[str] = set()
    for path, data in spec.files.items():
        if not path.startswith("logs/"):
            continue
        enc, text = encoding(data)
        assert enc != "windows-1252"
        seen.add(f"log {enc}")
        lines = text.split("\n")
        assert lines.pop() == ""
        for line in lines:
            if line.endswith("\r"):
                seen.add("cr lf")
                line = line[:-1]
            assert "\r" not in line
            seen |= log_line(line)
    enc, text = encoding(spec.files[task.CSV_PATH])
    assert enc != "utf-16"
    seen.add(f"users {enc}")
    assert "\r" not in text
    header, *records = csv.reader(io.StringIO(text, newline=""))
    assert tuple(header) == task.CSV_HEADER
    for r in records:
        if len(r) != 7:
            seen.add("fewer fields" if len(r) < 7 else "more fields")
            continue
        seen |= {n for n, c in (("comma", ","), ("quote", '"'), ("line feed", "\n")) if any(c in f for f in r)}
        if not r[0].isdigit():
            assert re.fullmatch(r"U\d+", r[0])
            seen.add("user id")
        if not re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", r[5]):
            assert re.fullmatch(r"\d{4}/\d\d/\d\d \d\d:\d\d:\d\d", r[5])
            seen.add("slashes")
    return seen


ALWAYS = {"z", "offset", "seconds", "web", "no zone", "extra", "unknown action", "decimal", "empty", "part missing",
          "cut off", "log utf-16", "fewer fields", "more fields", "user id", "slashes", "comma", "quote", "line feed"}
SOMETIMES = {"milliseconds", "cr lf", "log utf-8", "log utf-8 mark", "users utf-8", "users utf-8 mark",
             "users windows-1252"}
_scans: dict[tuple[int, str], set[str]] = {}


def scanned(seed: int, variant: str) -> set[str]:
    """The seed's forms, plus its false statement (scanned once per session)."""
    if (seed, variant) not in _scans:
        spec = task._build(seed, variant)
        _scans[seed, variant] = scan(spec) | {f"false {spec.false_statement}"}
    return _scans[seed, variant]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("half", [0, 1])
def test_everything_in_the_data_is_in_the_text(variant, half):
    """``log_line`` and ``encoding`` know only the text's forms, so an unlisted one fails there."""
    for seed in SEEDS[half * 10:(half + 1) * 10]:
        seen = {s for s in scanned(seed, variant) if not s.startswith("false ")}
        assert seen <= ALWAYS | SOMETIMES and ALWAYS <= seen, (seed, variant, seen ^ ALWAYS)
        # the statement that is false on this seed is one the text covers, and the others hold
        assert (("milliseconds" in seen), ("cr lf" in seen), ("users windows-1252" in seen)) == tuple(
            f"false {k}" in scanned(seed, variant) for k in ("epoch_seconds", "bare_lf", "csv_utf8")), (seed, variant)


def test_everything_in_the_text_is_in_the_data():
    """No form in the text is invented, and every false statement was met."""
    seen = set().union(*(scanned(s, v) for s in SEEDS for v in VARIANTS))
    assert seen == ALWAYS | SOMETIMES | {f"false {k}" for k in task.STATEMENTS}


def test_the_examples_name_one_moment_and_match_their_forms():
    for name, example, pattern in STAMPS:
        assert f"`{example}`" in FORMS_TEXT and re.fullmatch(pattern, example), name
    assert [task._stamp(MOMENT, f, 120) for f in ("z", "iso", "epoch", "epoch_ms", "apache", "naive")] == [
        e for _n, e, _p in STAMPS]


def test_the_text_leaves_the_rules_to_the_documents():
    """Conditional, no verdict on any form, no counts, nothing that contradicts the contract or a note."""
    assert "can occur" in FORMS_TEXT and "Not every file has every one" in FORMS_TEXT
    assert "the contract and the notes still decide which records are valid" in FORMS_TEXT
    assert "Where this list and the contract's description of the files disagree, this list is right." in FORMS_TEXT
    assert ("Whether a line with such a time is valid is for the contract and the notes to say." in FORMS_TEXT)
    for word in ("invalid", "malformed", "skip", "ignore", "must", "should", "convert", "python", "UTC time",
                 "chargeback", "backup"):
        assert word not in FORMS_TEXT, word


def test_every_dev_prompt_has_one_length():
    """The dry run measures an arm's prompt on one seed; that is exact only while this holds."""
    assert len({len(task.prompt(task.generate(s))) for s in range(5)}) == 1
