"""Helpers for the sqlsafe tests: build databases with this interpreter's sqlite3 and snapshot them for real."""

from __future__ import annotations

import itertools
import sqlite3
from pathlib import Path

from statebench.core.snapshot import SnapshotCaps, extract

_counter = itertools.count()


def make_db(path: Path, statements: list[str] | str, *, encoding: str | None = None,
            journal: str | None = None) -> bytes:
    """Write a database with ``statements`` and return its bytes (the connection is closed, so no journal is left)."""
    if isinstance(statements, str):
        statements = [statements]
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        if encoding:
            conn.execute(f"PRAGMA encoding='{encoding}'")
        if journal:
            conn.execute(f"PRAGMA journal_mode={journal}")
        for sql in statements:
            conn.executescript(sql)
    finally:
        conn.close()
    return path.read_bytes()


def db_bytes(tmp_path: Path, statements: list[str] | str, **kw) -> bytes:
    return make_db(tmp_path / "build" / f"db{next(_counter)}.sqlite", statements, **kw)


def snap(tmp_path: Path, files: dict[str, bytes], caps: SnapshotCaps | None = None) -> Path:
    """A real snapshot (``extract``) of a workspace holding ``files``; returns its ``files/`` folder."""
    n = next(_counter)
    ws = tmp_path / f"ws{n}"
    for rel, data in files.items():
        p = ws.joinpath(*rel.split("/"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    ws.mkdir(exist_ok=True)
    out = tmp_path / f"snap{n}"
    extract(str(ws), str(out), caps)
    return out / "files"
