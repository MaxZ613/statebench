"""Read JSON an agent wrote, as data (``docs/architecture.md``, "Agent-written JSON").

Standard library only: this module ships into the grader container. The bytes are hostile. Whatever they hold, the
caller gets plain Python values or a ``JsonProblem(reason, detail)``, never another exception, a deep recursion or a
long run. ``detail`` never quotes the file.

- ``parse_object(data)``: one JSON object from bytes. UTF-8, with or without one byte-order mark.
- ``read_object(files_dir, rel, manifest)``: the same from a snapshot's copy of a regular file. A link, a folder, a
  missing file or one the snapshot left out is a problem.

Reasons: ``missing``, ``not_a_file``, ``not_copied``, ``too_large``, ``not_utf8``, ``too_deep``, ``not_json``,
``repeated_key``, ``bad_number`` (NaN, an infinity, a number too large for a float, or one written with more than
``MAX_NUMBER_CHARS`` characters), ``lone_surrogate``, ``not_an_object``.

Numbers keep the kind they are written in: ``5400`` is an ``int``, ``5400.0`` and ``5.4e3`` are ``float``, ``true`` is a
``bool``. What counts as equal is the caller's rule.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any

MAX_BYTES = 1024 * 1024
MAX_DEPTH = 16  # objects and lists inside each other, the outermost one included
MAX_NUMBER_CHARS = 100

_STRUCTURE = re.compile(r'["\\\[\]{}]')


class JsonProblem(Exception):
    """Why the bytes are not usable. ``reason`` is a stable snake_case name."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


def _check_depth(text: str, max_depth: int) -> None:
    """Refuse deep nesting before the (recursive) parser runs. One pass; brackets inside strings don't count. Up to the
    first syntax error this reads strings exactly as the parser does, and the parser never gets past that error."""
    depth, in_string, escaped = 0, False, -1
    for m in _STRUCTURE.finditer(text):
        at = m.start()
        c = text[at]
        if at == escaped:
            continue
        if in_string:
            if c == "\\":
                escaped = at + 1
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c in "[{":
            depth += 1
            if depth > max_depth:
                raise JsonProblem("too_deep", f"more than {max_depth} levels")
        elif c in "]}":
            depth -= 1


def _constant(_text: str) -> Any:
    raise JsonProblem("bad_number", "NaN or an infinity")


def _number(kind: type) -> Any:
    def parse(text: str) -> Any:
        if len(text) > MAX_NUMBER_CHARS:
            raise JsonProblem("bad_number", f"a number of more than {MAX_NUMBER_CHARS} characters")
        value = kind(text)
        if kind is float and not math.isfinite(value):
            raise JsonProblem("bad_number", "a number too large for a float")
        return value

    return parse


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise JsonProblem("repeated_key", "an object holds the same key twice")
    return out


def _check_text(value: Any) -> None:
    """Every string, keys included, must be valid Unicode. The depth is already capped."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise JsonProblem("lone_surrogate", "a string holds half of a surrogate pair") from None
    elif isinstance(value, dict):
        for k, v in value.items():
            _check_text(k)
            _check_text(v)
    elif isinstance(value, list):
        for v in value:
            _check_text(v)


def parse_object(data: bytes, *, max_bytes: int = MAX_BYTES, max_depth: int = MAX_DEPTH) -> dict[str, Any]:
    """The JSON object ``data`` holds, or ``JsonProblem``."""
    if len(data) > max_bytes:
        raise JsonProblem("too_large", f"more than {max_bytes} bytes")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise JsonProblem("not_utf8", "the bytes are not UTF-8") from None
    _check_depth(text, max_depth)
    try:
        value = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant, parse_int=_number(int),
                           parse_float=_number(float))
        _check_text(value)
    except ValueError:
        raise JsonProblem("not_json", "the text is not one JSON value") from None
    except RecursionError:  # can't happen below max_depth unless the caller raised it
        raise JsonProblem("too_deep", "nested too deep for the parser") from None
    if not isinstance(value, dict):
        raise JsonProblem("not_an_object", "the outermost value is not an object")
    return value


def read_object(files_dir: str | os.PathLike[str], rel: str, manifest: dict[str, Any], *,
                max_bytes: int = MAX_BYTES, max_depth: int = MAX_DEPTH) -> dict[str, Any]:
    """The JSON object in the snapshot's copy of ``rel``, or ``JsonProblem``. ``files_dir`` is the snapshot's
    ``files/`` folder (never the live workspace) and ``manifest`` its manifest."""
    entry = (manifest.get("entries") or {}).get(rel)
    if not isinstance(entry, dict):
        raise JsonProblem("missing", f"no {rel}")
    if entry.get("type") != "file":
        raise JsonProblem("not_a_file", f"{rel} is not a regular file ({entry.get('type')})")
    size = entry.get("size")
    if isinstance(size, int) and size > max_bytes:
        raise JsonProblem("too_large", f"{size} bytes, more than {max_bytes}")
    if entry.get("copied") is not True:
        raise JsonProblem("not_copied", f"{rel} was not copied whole")
    try:
        with open(os.path.join(os.fspath(files_dir), *rel.split("/")), "rb") as f:
            data = f.read(max_bytes + 1)
    except OSError as exc:
        raise JsonProblem("not_copied", f"the copy of {rel} can't be read ({type(exc).__name__})") from None
    return parse_object(data, max_bytes=max_bytes, max_depth=max_depth)
