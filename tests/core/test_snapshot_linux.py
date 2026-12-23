"""The snapshot's fd-relative walk against real races, on a real Linux kernel (``python tools/linux_tests.py``).

Each race is made deterministic by wrapping ``os.open``: the swap happens at the exact moment the walk opens the
entry it listed earlier (between listing/``lstat`` and descent/open), then the real ``os.open`` runs.
"""

import json
import os
import socket
import threading
from pathlib import Path

import pytest

import statebench.core.snapshot as snap
from statebench.core.snapshot import extract, load_manifest
from statebench.core.snapshot import SnapshotCaps, SnapshotError
from tests.core._helpers import _assert_secret_not_copied, _outside, _sha, assert_consistent

pytestmark = pytest.mark.linux

SECRET = b"HIDDEN-PARAM-VALUE"


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "work space"
    w.mkdir()
    return w


@pytest.fixture
def out(tmp_path):
    return tmp_path / "snap shot"


def swap_on_open(monkeypatch, name, swap):
    """Run ``swap()`` once, just before the walk opens ``name`` relative to a folder descriptor. Returns the calls."""
    real_open = os.open
    calls = []

    def fake_open(path, flags, mode=0o777, *, dir_fd=None):
        calls.append((path, dir_fd))
        if path == name and dir_fd is not None and not getattr(fake_open, "done", False):
            fake_open.done = True
            swap()
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(snap.os, "open", fake_open)
    return calls


def record_opens(monkeypatch):
    """Record every ``(path, dir_fd)`` the walk passes to ``os.open``, changing nothing."""
    real_open = os.open
    calls = []

    def fake_open(path, flags, mode=0o777, *, dir_fd=None):
        calls.append((path, dir_fd))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(snap.os, "open", fake_open)
    return calls


def extract_with_deadline(ws, out, seconds=20):
    """extract() in a thread, so a walk that blocks (e.g. opening a FIFO) fails the test instead of hanging it."""
    result = {}

    def run():
        try:
            result["m"] = extract(ws, out)
        except BaseException as exc:  # pragma: no cover - reported below
            result["exc"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), "extract() blocked"
    if "exc" in result:
        raise result["exc"]
    return result["m"]


def test_fd_walk_is_on_and_never_resolves_a_workspace_path(ws, out, monkeypatch):
    assert snap.FD_WALK
    (ws / "a").mkdir()
    (ws / "a" / "b").mkdir()
    (ws / "a" / "b" / "f.txt").write_bytes(b"f")
    (ws / "top.txt").write_bytes(b"t")
    os.symlink("top.txt", ws / "a" / "link")
    inside = str(ws) + os.sep
    real = {n: getattr(os, n) for n in ("lstat", "stat", "readlink", "scandir")}
    seen = {n: [] for n in real}

    def wrap(fn_name):
        def fn(p, *a, **k):
            seen[fn_name].append((p, k.get("dir_fd")))
            # out_dir checks may use paths; nothing under the workspace may be resolved by path
            assert not (isinstance(p, str) and p.startswith(inside)), (fn_name, p)
            return real[fn_name](p, *a, **k)
        return fn

    for n in real:
        monkeypatch.setattr(snap.os, n, wrap(n))
    calls = record_opens(monkeypatch)
    m = extract(ws, out)
    monkeypatch.undo()
    assert calls[0] == (str(ws), None)  # the root, by path, once
    assert all(dir_fd is not None and "/" not in path for path, dir_fd in calls[1:])  # everything else: name + fd
    assert {p for p, _ in calls[1:]} == {"a", "b", "f.txt", "top.txt"}
    assert seen["scandir"] and all(isinstance(p, int) for p, _ in seen["scandir"])  # listing: by descriptor only
    assert [p for p, _ in seen["readlink"]] == ["link"] and seen["readlink"][0][1] is not None
    assert all(d is not None for p, d in seen["stat"] if isinstance(p, str) and "/" not in p)
    assert m["entries"]["a/link"]["target"] == "top.txt"
    assert m["entries"]["a/b/f.txt"]["copied"] and m["caps_hit"] == []
    assert_consistent(out, m)


def _open_fds():
    return len(os.listdir("/proc/self/fd"))


def test_no_descriptor_leaks_on_any_path(tmp_path, monkeypatch):
    """Every folder descriptor is closed: normal walk, depth cap, link swap (ENOTDIR), folder swap, file swap."""
    def case(n, build, swap_name=None, swap=None, caps=None):
        ws = tmp_path / f"ws{n}"
        ws.mkdir()
        build(ws)
        if swap_name:
            swap_on_open(monkeypatch, swap_name, lambda: swap(ws))
        extract(ws, tmp_path / f"out{n}", caps)
        monkeypatch.undo()

    def deep(ws):
        p = ws
        for _ in range(6):
            p = p / "d"
            p.mkdir()
            (p / "f").write_bytes(b"f")

    def link_swap(ws):
        os.rename(ws / "d", tmp_path / f"moved{id(ws)}")
        os.symlink("/", ws / "d")

    def dir_swap(ws):
        os.rename(ws / "d" / "d", tmp_path / f"moved2{id(ws)}")
        (ws / "d" / "d").mkdir()

    def file_swap(ws):
        os.remove(ws / "d" / "f")
        os.symlink("/etc/passwd", ws / "d" / "f")

    before = _open_fds()
    case(0, deep)
    case(1, deep, caps=SnapshotCaps(max_depth=3))
    case(2, deep, "d", link_swap)
    case(3, deep, "d", dir_swap)  # the first "d" open is the top folder; the swap affects its child
    case(4, deep, "f", file_swap)
    assert _open_fds() == before


def test_root_swapped_before_open_is_a_calling_error_and_leaves_out_dir_alone(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    out = tmp_path / "out"
    real_open = os.open

    def fake_open(path, flags, mode=0o777, *, dir_fd=None):
        if path == str(ws) and dir_fd is None:
            os.rename(ws, tmp_path / "ws_moved")
            os.mkdir(ws)  # a different folder now stands at the workspace path
        return real_open(path, flags, mode, dir_fd=dir_fd)

    before = _open_fds()
    monkeypatch.setattr(snap.os, "open", fake_open)
    with pytest.raises(SnapshotError):
        extract(ws, out)
    monkeypatch.undo()
    assert _open_fds() == before
    assert not out.exists()  # nothing half-made: the same out_dir can be used again
    extract(ws, out)


def test_folder_swapped_for_symlink_to_root_between_listing_and_descent(tmp_path, ws, out, monkeypatch):
    (ws / "d").mkdir()
    (ws / "d" / "x").write_bytes(b"x")
    (ws / "z.txt").write_bytes(b"z")

    def swap():
        os.rename(ws / "d", tmp_path / "d_moved")
        os.symlink("/", ws / "d")

    swap_on_open(monkeypatch, "d", swap)
    m = extract(ws, out)
    monkeypatch.undo()
    assert os.path.islink(ws / "d")  # the swap really happened
    assert m["entries"]["d"]["type"] == "dir"  # what was listed
    assert not any(k.startswith("d/") for k in m["entries"])  # nothing from "/" (or the moved folder)
    assert len(m["caps_hit"]) == 1
    hit = m["caps_hit"][0]
    # O_DIRECTORY | O_NOFOLLOW on a symlink: Linux checks O_DIRECTORY first and answers ENOTDIR (documented).
    assert hit == {"cap": "read_error", "path": "d", "error": "ENOTDIR"}
    assert m["entries"]["z.txt"]["copied"]
    assert os.listdir(out / "files" / "d") == []
    assert_consistent(out, m)


def test_folder_swapped_for_another_folder_is_not_entered(tmp_path, ws, out, monkeypatch):
    (ws / "d").mkdir()
    (ws / "d" / "x").write_bytes(b"x")

    def swap():
        os.rename(ws / "d", tmp_path / "d_moved")
        (ws / "d").mkdir()
        (ws / "d" / "planted").write_bytes(b"p")

    swap_on_open(monkeypatch, "d", swap)
    m = extract(ws, out)
    monkeypatch.undo()
    assert not any(k.startswith("d/") for k in m["entries"])
    assert m["caps_hit"] == [{"cap": "read_error", "path": "d", "error": "changed_during_snapshot"}]
    assert_consistent(out, m)


def test_parent_swapped_for_symlink_after_entry_changes_nothing(tmp_path, ws, out, monkeypatch):
    """The case the path walk could not fully exclude: the walk is inside d/ when d is swapped for a link."""
    o = _outside(tmp_path)
    (o / "sub").mkdir()
    (o / "sub" / "x").write_bytes(SECRET)
    (ws / "d" / "sub").mkdir(parents=True)
    (ws / "d" / "sub" / "x").write_bytes(b"orig")

    def swap():
        os.rename(ws / "d", tmp_path / "d_moved")
        os.symlink(o, ws / "d")

    swap_on_open(monkeypatch, "sub", swap)
    m = extract(ws, out)
    monkeypatch.undo()
    assert os.path.islink(ws / "d")
    assert m["entries"]["d/sub/x"]["sha256"] == _sha(b"orig")  # read through the held descriptor, not the link
    assert (out / "files" / "d" / "sub" / "x").read_bytes() == b"orig"
    assert m["caps_hit"] == []
    _assert_secret_not_copied(out)
    assert_consistent(out, m)


def test_file_swapped_for_symlink_between_lstat_and_open(tmp_path, ws, out, monkeypatch):
    o = _outside(tmp_path)
    (ws / "a.txt").write_bytes(b"first")
    (ws / "b.txt").write_bytes(b"other")

    def swap():
        os.remove(ws / "a.txt")
        os.symlink(o / "secret.txt", ws / "a.txt")

    swap_on_open(monkeypatch, "a.txt", swap)
    m = extract(ws, out)
    monkeypatch.undo()
    assert os.path.islink(ws / "a.txt")
    a = m["entries"]["a.txt"]
    assert a["type"] == "file" and not a["copied"] and a["sha256"] is None  # as listed, never read
    assert m["caps_hit"] == [{"cap": "read_error", "path": "a.txt", "error": "ELOOP"}]  # O_NOFOLLOW refused it
    assert m["entries"]["b.txt"]["copied"]
    _assert_secret_not_copied(out)
    assert_consistent(out, m)


def test_file_swapped_for_fifo_between_lstat_and_open_does_not_block(ws, out, monkeypatch):
    (ws / "a.txt").write_bytes(b"first")

    def swap():
        os.remove(ws / "a.txt")
        os.mkfifo(ws / "a.txt")  # a blocking open for read would wait forever for a writer

    swap_on_open(monkeypatch, "a.txt", swap)
    m = extract_with_deadline(ws, out)
    monkeypatch.undo()
    assert not m["entries"]["a.txt"]["copied"]
    assert m["caps_hit"] == [{"cap": "read_error", "path": "a.txt", "error": "changed_during_snapshot"}]
    assert_consistent(out, m)


def test_fifos_and_sockets_are_recorded_never_opened(ws, out, monkeypatch):
    os.mkfifo(ws / "pipe")
    (ws / "d").mkdir()
    os.mkfifo(ws / "d" / "pipe2")
    (ws / "f.txt").write_bytes(b"f")
    s = socket.socket(socket.AF_UNIX)
    try:
        s.bind(str(ws / "sock"))
        calls = record_opens(monkeypatch)
        m = extract_with_deadline(ws, out)
        monkeypatch.undo()
    finally:
        s.close()
    opened = {p for p, _ in calls}
    assert not opened & {"pipe", "pipe2", "sock"}
    assert "f.txt" in opened
    e = m["entries"]
    assert (e["pipe"]["type"], e["d/pipe2"]["type"], e["sock"]["type"]) == ("fifo", "fifo", "socket")
    assert not any(e[k]["copied"] for k in ("pipe", "d/pipe2", "sock"))
    assert m["caps_hit"] == []
    assert_consistent(out, m)


def test_newline_and_invalid_utf8_names_round_trip_losslessly(ws, out):
    raw_ws = os.fsencode(ws)
    raw = {
        b"new\nline": b"1",
        b"bad\xffname": b"2",
        b"\xc3(": b"3",  # a truncated UTF-8 sequence
        b"tab\there\r": b"4",
        b"dir\xfe/inner\nfile\x80": b"5",
    }
    os.mkdir(raw_ws + b"/dir\xfe")
    for rel, data in raw.items():
        fd = os.open(raw_ws + b"/" + rel, os.O_CREAT | os.O_WRONLY, 0o644)
        os.write(fd, data)
        os.close(fd)
    m = extract(ws, out)
    on_disk = (out / "manifest.json").read_bytes()
    on_disk.decode("ascii")  # pure ASCII: the odd bytes are \u escapes
    assert b"\\udcff" in on_disk and b"\\n" in on_disk
    loaded = load_manifest(out)
    assert loaded == json.loads(json.dumps(m))
    keys = {os.fsencode(k) for k in loaded["entries"]}
    assert keys == set(raw) | {b"dir\xfe"}  # the documented decoding: os.fsencode(key) is the exact name
    raw_files = os.fsencode(out / "files")
    for rel, data in raw.items():
        key = os.fsdecode(rel)
        assert loaded["entries"][key]["sha256"] == _sha(data) and loaded["entries"][key]["copied"]
        with open(raw_files + b"/" + rel, "rb") as f:  # the copy sits at the same raw bytes path
            assert f.read() == data
        assert Path(snap.file_path(out, key)).read_bytes() == data
    assert m["caps_hit"] == []
    assert_consistent(out, m)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a non-root POSIX user (root reads a chmod 000 folder anyway)")
@pytest.mark.parametrize("fd_walk", [True, False], ids=["fd-walk", "path-walk"])
def test_unreadable_workspace_root_is_read_error_not_a_crash(ws, out, monkeypatch, fd_walk):
    """chmod 000 on the workspace (an agent can do that): both walks record read_error for "." and an empty
    manifest, so the grader still produces a result instead of a usage error."""
    monkeypatch.setattr(snap, "FD_WALK", fd_walk)
    (ws / "secret.txt").write_bytes(b"x")
    os.chmod(ws, 0)
    try:
        before = _open_fds()
        m = extract(ws, out)
        assert _open_fds() == before
    finally:
        os.chmod(ws, 0o755)
    assert m["entries"] == {}
    assert m["caps_hit"] == [{"cap": "read_error", "path": ".", "error": "EACCES"}]
    assert (out / "files").is_dir() and load_manifest(out) == json.loads(json.dumps(m))
    assert_consistent(out, m)


def test_deepest_allowed_tree_does_not_hit_the_recursion_limit(tmp_path, out):
    """max_depth at its bound (256) on a deeper tree: the walk finishes and records the cut."""
    ws = tmp_path / "w"
    raw = os.fsencode(ws)
    os.mkdir(raw)
    fd = os.open(raw, os.O_RDONLY | os.O_DIRECTORY)
    fds = [fd]
    try:
        for _ in range(300):  # built fd-relative: the full path would pass PATH_MAX
            os.mkdir("d", dir_fd=fds[-1])
            fds.append(os.open("d", os.O_RDONLY | os.O_DIRECTORY, dir_fd=fds[-1]))
    finally:
        for f in fds:
            os.close(f)
    m = extract(ws, out, SnapshotCaps(max_depth=snap.MAX_DEPTH_LIMIT))
    assert max(k.count("/") + 1 for k in m["entries"]) == 256
    assert any(h["cap"] == "max_depth" for h in m["caps_hit"])
