"""jsonsafe: hostile JSON becomes plain values or a named problem, never another exception or a long run."""

from __future__ import annotations

import json
import time

import pytest

from statebench.core import jsonsafe
from statebench.core.jsonsafe import JsonProblem, parse_object, read_object
from statebench.core.snapshot import SnapshotCaps, extract


def reason(data, **kw):
    with pytest.raises(JsonProblem) as caught:
        parse_object(data, **kw)
    return caught.value.reason


def test_an_ordinary_object_comes_back_with_its_kinds():
    got = parse_object(b' {"a": 1, "b": 1.0, "c": true, "d": null, "e": ["x", {"f": "\\u00e9"}], "g": 5.4e3}\n')
    assert got == {"a": 1, "b": 1.0, "c": True, "d": None, "e": ["x", {"f": "\u00e9"}], "g": 5400.0}
    assert [type(got[k]) for k in "abcg"] == [int, float, bool, float]


def test_one_byte_order_mark_is_accepted():
    assert parse_object(b'\xef\xbb\xbf{"a": 1}') == {"a": 1}
    assert reason(b'\xef\xbb\xbf\xef\xbb\xbf{}') == "not_json"


@pytest.mark.parametrize("data, want", [
    (b"", "not_json"), (b"{", "not_json"), (b"{} {}", "not_json"), (b"{'a': 1}", "not_json"),
    (b'{"a": 1,}', "not_json"), (b'{"a\n": 1}', "not_json"), (b'"unclosed', "not_json"), (b"{]", "not_json"),
    (b"[]", "not_an_object"), (b"5", "not_an_object"), (b"null", "not_an_object"), (b'"x"', "not_an_object"),
    (b'{"a": 1, "a": 1}', "repeated_key"), (b'{"x": {"a": 1, "\\u0061": 2}}', "repeated_key"),
    (b'{"a": NaN}', "bad_number"), (b'{"a": Infinity}', "bad_number"), (b'{"a": -Infinity}', "bad_number"),
    (b'{"a": 1e999}', "bad_number"), (b'{"a": -1e999}', "bad_number"),
    (b'{"a": ' + b"9" * 101 + b"}", "bad_number"), (b'{"a": ' + b"9" * 500_000 + b"}", "bad_number"),
    (b'{"a": 1.' + b"0" * 500_000 + b"}", "bad_number"),
    (b'{"a": "\\ud800"}', "lone_surrogate"), (b'{"\\udc00": 1}', "lone_surrogate"),
    (b'{"a": [["\\ud800x"]]}', "lone_surrogate"),
    (b'{"a": "\xff"}', "not_utf8"), (b'{"a": "\xed\xa0\x80"}', "not_utf8"), ('{"a": 1}'.encode("utf-16"), "not_utf8"),
])
def test_problems_have_a_name(data, want):
    assert reason(data) == want


def test_numbers_at_the_edge():
    got = parse_object(b'{"a": ' + b"9" * 100 + b', "b": 1e308, "c": 1e-999, "d": -0.0}')
    assert got["a"] == 10 ** 100 - 1 and got["b"] == 1e308 and got["c"] == 0.0 and got["d"] == 0


def test_a_surrogate_pair_is_one_character():
    assert parse_object(b'{"a": "\\ud83d\\ude00"}') == {"a": "\U0001f600"}


def test_depth():
    def nested(n):  # n levels, the outer object included
        return b'{"a": ' + b"[" * (n - 1) + b"]" * (n - 1) + b"}"

    parse_object(nested(jsonsafe.MAX_DEPTH))
    assert reason(nested(jsonsafe.MAX_DEPTH + 1)) == "too_deep"
    assert reason(b"[" * 1_000_000) == "too_deep"
    assert reason(b'{"a":' * 200_000) == "too_deep"
    # brackets, quotes and backslashes inside strings are not nesting
    text = json.dumps({"a": '[{' * 100 + '"\\' * 9 + "[" * 50, "b\\": "]" * 40})
    assert parse_object(text.encode()) == json.loads(text)
    assert reason(b'{"a": "\\\\", "b": ' + b"[" * 40) == "too_deep"  # the string ends after an escaped backslash


def test_a_raised_depth_cap_still_gives_a_problem():
    data = b'{"a": ' + b"[" * 200_000 + b"]" * 200_000 + b"}"
    assert reason(data, max_depth=10 ** 6) == "too_deep"


def test_size():
    whole = b'{"a": "' + b"x" * 91 + b'"}'
    assert len(whole) == 100 and parse_object(whole, max_bytes=100)
    assert reason(whole, max_bytes=99) == "too_large"
    assert reason(b" " * (jsonsafe.MAX_BYTES + 1)) == "too_large"


@pytest.mark.parametrize("data", [
    b'{"a": "' + b'\\"' * 524_000, b'"' * 1_048_576, b"\\" * 1_048_576, b'{"a": [' + b"[]," * 349_000,
    b'{"a": [' + b"0," * 520_000 + b"0]}", b"{" + b",".join(b'"%d":1' % i for i in range(90_000)) + b"}",
], ids=["escapes", "quotes", "backslashes", "lists", "numbers", "keys"])
def test_a_full_size_file_is_quick(data):
    assert len(data) <= jsonsafe.MAX_BYTES
    started = time.monotonic()
    try:
        parse_object(data)
    except JsonProblem:
        pass
    assert time.monotonic() - started < 10


def test_a_problem_never_quotes_the_file():
    with pytest.raises(JsonProblem) as caught:
        parse_object(b'{"secret-key": 1, "secret-key": 2}')
    assert "secret" not in str(caught.value)


def snapshot(tmp_path, caps=None, **files):
    ws = tmp_path / "ws"
    ws.mkdir()
    for name, data in files.items():
        if data is None:
            (ws / name).mkdir()
        else:
            (ws / name).write_bytes(data)
    manifest = extract(str(ws), str(tmp_path / "snap"), caps)
    return tmp_path / "snap" / "files", manifest


def test_read_object_takes_only_a_copied_regular_file(tmp_path):
    files, manifest = snapshot(tmp_path, SnapshotCaps(max_file_bytes=50), good=b'{"a": 1}', folder=None,
                               capped=b"{" + b" " * 60 + b"}")
    assert read_object(files, "good", manifest) == {"a": 1}

    def why(rel, m=manifest, **kw):
        with pytest.raises(JsonProblem) as caught:
            read_object(files, rel, m, **kw)
        return caught.value.reason

    assert why("absent") == "missing" and why("folder") == "not_a_file" and why("capped") == "not_copied"
    assert why("good", max_bytes=7) == "too_large"
    link = {"entries": {"good": {"type": "symlink", "size": 0, "copied": False, "target": "/etc/passwd"}}}
    assert why("good", link) == "not_a_file"
    assert why("gone", {"entries": {"gone": {"type": "file", "size": 1, "copied": True}}}) == "not_copied"
    assert why("good", {}) == "missing"
