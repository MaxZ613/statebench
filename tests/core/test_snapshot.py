"""Snapshot extractor, including the adversarial cases (links, caps, odd names)."""

import errno
import os
import stat

import pytest

from statebench.core.snapshot import SnapshotCaps, SnapshotError, extract, file_path
from tests.core._helpers import (
    _assert_secret_not_copied,
    _outside,
    _sha,
    assert_consistent,
    make_junction,
    needs_symlinks,
    posix_only,
    windows_only,
)


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "work space"
    w.mkdir()
    return w


@pytest.fixture
def out(tmp_path):
    return tmp_path / "snap shot"


def test_empty_workspace(ws, out):
    m = extract(ws, out)
    assert m["entries"] == {} and m["caps_hit"] == []
    assert (out / "files").is_dir()
    assert_consistent(out, m)


def test_regular_tree_hashes_match_contents(ws, out):
    (ws / "a.txt").write_bytes(b"hello\n")
    (ws / "sub" / "deeper").mkdir(parents=True)
    (ws / "sub" / "b.bin").write_bytes(b"\x00\xff\r\n")
    (ws / "sub" / "deeper" / "c").write_bytes(b"")
    (ws / "emptydir").mkdir()
    m = extract(ws, out)
    e = m["entries"]
    assert e["a.txt"]["sha256"] == _sha(b"hello\n") and e["a.txt"]["size"] == 6
    assert e["sub/b.bin"]["sha256"] == _sha(b"\x00\xff\r\n")
    assert e["sub/deeper/c"]["sha256"] == _sha(b"")
    assert e["emptydir"]["type"] == "dir" and (out / "files" / "emptydir").is_dir()
    assert (out / "files" / "sub" / "b.bin").read_bytes() == b"\x00\xff\r\n"  # byte-exact, no CRLF games
    assert m["caps_hit"] == []
    assert list(e) == sorted(e)
    assert_consistent(out, m)


def test_mode_recorded_and_read_only_files_copied(ws, out):
    f = ws / "ro.txt"
    f.write_bytes(b"read only")
    os.chmod(f, stat.S_IREAD)
    try:
        m = extract(ws, out)
    finally:
        os.chmod(f, stat.S_IREAD | stat.S_IWRITE)
    e = m["entries"]["ro.txt"]
    assert e["copied"] and e["sha256"] == _sha(b"read only")
    assert not e["mode"] & stat.S_IWUSR
    assert os.access(out / "files" / "ro.txt", os.W_OK)  # the copy is ours, deletable
    assert_consistent(out, m)


def test_odd_names(ws, out):
    names = ["with space.txt", "-rf", "--help", "ünicøde ☃.txt", "日本.md", ".hidden", "#x"]
    for n in names:
        (ws / n).write_bytes(n.encode("utf-8"))
    m = extract(ws, out)
    for n in names:
        assert m["entries"][n]["sha256"] == _sha(n.encode("utf-8")), n
        assert (out / "files" / n).read_bytes() == n.encode("utf-8")
    assert m["caps_hit"] == []
    assert_consistent(out, m)


@posix_only
def test_newline_and_non_utf8_names(ws, out):
    (ws / "new\nline").write_bytes(b"1")
    os.close(os.open(os.path.join(os.fsencode(ws), b"bad\xffname"), os.O_CREAT | os.O_WRONLY, 0o644))
    m = extract(ws, out)
    assert m["entries"]["new\nline"]["copied"]
    bad = os.fsdecode(b"bad\xffname")
    assert m["entries"][bad]["copied"]
    assert_consistent(out, m)


# -- caps ----------------------------------------------------------------------------------------------------------

def test_file_size_cap(ws, out):
    (ws / "ok").write_bytes(b"x" * 10)
    (ws / "big").write_bytes(b"x" * 11)
    m = extract(ws, out, SnapshotCaps(max_file_bytes=10))
    assert m["entries"]["ok"]["copied"]
    big = m["entries"]["big"]
    assert big["type"] == "file" and not big["copied"] and big["size"] == 11 and big["sha256"] is None
    assert m["caps_hit"] == [{"cap": "max_file_bytes", "path": "big", "size": 11}]
    assert not (out / "files" / "big").exists()
    assert_consistent(out, m)


def test_total_bytes_cap(ws, out):
    for n in "abcd":
        (ws / n).write_bytes(b"123456")
    m = extract(ws, out, SnapshotCaps(max_total_bytes=15))
    copied = [k for k, e in m["entries"].items() if e["copied"]]
    assert copied == ["a", "b"]  # sorted walk: deterministic
    assert [h["cap"] for h in m["caps_hit"]] == ["max_total_bytes", "max_total_bytes"]
    assert_consistent(out, m)


def test_file_count_cap(ws, out):
    for i in range(10):
        (ws / f"f{i}").write_bytes(b"x")
    m = extract(ws, out, SnapshotCaps(max_files=3))
    # Which 3 depends on the OS listing order (the listing itself is bounded); the count and the hit don't.
    assert len(m["entries"]) == 3
    assert len(m["caps_hit"]) == 1 and m["caps_hit"][0]["cap"] == "max_files"
    assert_consistent(out, m)


def test_directory_listing_is_bounded(ws, out, monkeypatch):
    import statebench.core.snapshot as snap
    for i in range(300):
        (ws / f"f{i:03d}").write_bytes(b"")
    pulled = {"n": 0}
    real_scandir = os.scandir

    class Counting:
        def __init__(self, path):
            self.it = real_scandir(path)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.it.close()

        def __iter__(self):
            return self

        def __next__(self):
            pulled["n"] += 1
            return next(self.it)

    monkeypatch.setattr(snap.os, "scandir", Counting)
    m = extract(ws, out, SnapshotCaps(max_files=5))
    monkeypatch.undo()
    assert pulled["n"] <= 5 + 2  # room + 1, plus one look-ahead; never the 300 names
    assert len(m["entries"]) == 5 and m["caps_hit"][0]["cap"] == "max_files"
    assert_consistent(out, m)


def test_folder_copy_failure_is_read_error_and_skipped(ws, out, monkeypatch):
    import statebench.core.snapshot as snap
    (ws / "d").mkdir()
    (ws / "d" / "x").write_bytes(b"x")
    (ws / "y").write_bytes(b"y")
    real = os.makedirs

    def makedirs(p, *a, **k):
        if os.path.basename(p) == "d":
            raise OSError(errno.ENAMETOOLONG, "File name too long")
        return real(p, *a, **k)

    monkeypatch.setattr(snap.os, "makedirs", makedirs)
    m = extract(ws, out)
    monkeypatch.undo()
    assert "d/x" not in m["entries"] and m["entries"]["y"]["copied"]
    # the errno name, not a generic "OSError"
    assert m["caps_hit"] == [{"cap": "read_error", "path": "d", "error": "ENAMETOOLONG"}]


@pytest.mark.parametrize("exc,name", [(OSError(errno.EMFILE, "x"), "EMFILE"), (PermissionError(errno.EACCES, "x"),
                                      "EACCES"), (OSError("no errno"), "OSError"), (ValueError("x"), "ValueError")])
def test_error_names_are_errno_names(exc, name):
    from statebench.core.snapshot import _error_name
    assert _error_name(exc) == name


def test_fstat_failure_after_open_is_read_error(ws, out, monkeypatch):
    import statebench.core.snapshot as snap
    (ws / "a.txt").write_bytes(b"a")
    (ws / "b.txt").write_bytes(b"b")
    real_open, real_fstat = os.open, os.fstat
    bad = set()
    failed = []

    def fake_open(path, flags, *a, **k):
        fd = real_open(path, flags, *a, **k)
        if os.path.basename(os.fspath(path)) == "a.txt":
            bad.add(fd)
        return fd

    def fake_fstat(fd):
        if fd in bad:
            bad.discard(fd)  # once: the number is reused for the next open
            failed.append(fd)
            raise OSError(errno.EIO, "I/O error")
        return real_fstat(fd)

    monkeypatch.setattr(snap.os, "open", fake_open)
    monkeypatch.setattr(snap.os, "fstat", fake_fstat)
    m = extract(ws, out)
    monkeypatch.undo()
    assert failed, "the walk never opened a.txt"
    assert not m["entries"]["a.txt"]["copied"] and m["entries"]["b.txt"]["copied"]
    assert m["caps_hit"] == [{"cap": "read_error", "path": "a.txt", "error": "EIO"}]
    assert_consistent(out, m)


@pytest.mark.parametrize("name", ["trail.", "trail ", "a:stream", "NUL", "nul.txt", "Com1.log", "LPT9", "aux .x"])
def test_windows_only_bad_names(name):
    from statebench.core.snapshot import _safe_name
    assert not _safe_name(name, windows=True)
    assert _safe_name(name, windows=False) == ("\\" not in name)


@pytest.mark.parametrize("name", ["COM10", "nullable.txt", "console", "a.b.c", ".hidden", "con_fig"])
def test_windows_names_that_are_fine(name):
    from statebench.core.snapshot import _safe_name
    assert _safe_name(name, windows=True)


@windows_only
@pytest.mark.parametrize("name", ["trail.", "trail ", "nul.txt"])
def test_real_windows_bad_name_file_is_skipped(ws, out, name):
    raw = "\\\\?\\" + str(ws / name)  # the \\?\ prefix lets Win32 create names it would normally rewrite
    try:
        with open(raw, "wb") as f:
            f.write(b"x")
    except OSError:
        pytest.skip(f"cannot create {name!r} here")
    try:
        m = extract(ws, out)
        assert m["entries"] == {}
        assert m["caps_hit"] == [{"cap": "bad_name", "path": name}]
    finally:
        os.remove(raw)


def test_file_count_cap_stops_inside_subfolders(ws, out):
    d = ws / "d"
    d.mkdir()
    for i in range(5):
        (d / f"f{i}").write_bytes(b"x")
    (ws / "z").write_bytes(b"z")
    m = extract(ws, out, SnapshotCaps(max_files=3))
    assert len(m["entries"]) == 3 and "d" in m["entries"]
    assert all(k == "d" or k.startswith("d/") for k in m["entries"])
    assert len(m["caps_hit"]) == 1 and m["caps_hit"][0]["cap"] == "max_files"
    assert_consistent(out, m)


def test_depth_cap(ws, out):
    p = ws
    for part in "abcdef":
        p = p / part
    p.mkdir(parents=True)
    (p / "deep.txt").write_bytes(b"deep")
    (ws / "a" / "shallow.txt").write_bytes(b"s")
    m = extract(ws, out, SnapshotCaps(max_depth=3))
    assert set(m["entries"]) == {"a", "a/b", "a/b/c", "a/shallow.txt"}
    assert m["caps_hit"] == [{"cap": "max_depth", "path": "a/b/c"}]  # one hit per folder whose content was cut
    assert_consistent(out, m)


def test_caps_hit_list_is_bounded(ws, out):
    from statebench.core.snapshot import MAX_CAPS_HIT
    for i in range(MAX_CAPS_HIT + 50):
        (ws / f"f{i:04d}").write_bytes(b"xx")
    m = extract(ws, out, SnapshotCaps(max_file_bytes=1))
    assert len(m["caps_hit"]) == MAX_CAPS_HIT + 1
    assert m["caps_hit"][-1] == {"cap": "caps_hit_truncated", "path": None}
    assert m["caps_hit_total"] == MAX_CAPS_HIT + 50
    assert_consistent(out, m)


def test_hard_link_count_recorded(ws, out, tmp_path):
    outside = tmp_path / "outside_file"
    outside.write_bytes(b"user data")
    try:
        os.link(outside, ws / "hard")
    except OSError:
        pytest.skip("hard links not supported here")
    (ws / "plain").write_bytes(b"p")
    m = extract(ws, out)
    assert m["entries"]["hard"]["nlink"] == 2
    assert m["entries"]["plain"]["nlink"] == 1
    assert_consistent(out, m)


def test_folder_swapped_after_listing_is_not_entered(ws, out, monkeypatch):
    """The path walk (Windows'; forced here on every OS). The fd walk's real-swap version is in test_snapshot_linux."""
    import statebench.core.snapshot as snap
    monkeypatch.setattr(snap, "FD_WALK", False)
    (ws / "d").mkdir()
    (ws / "d" / "x").write_bytes(b"x")
    (ws / "e").mkdir()
    real_lstat = os.lstat
    calls = {"n": 0}

    def lstat(p, *a, **k):
        if os.fspath(p) == str(ws / "d"):
            calls["n"] += 1
            if calls["n"] > 1:  # the re-check before listing sees a different folder
                return real_lstat(ws / "e")
        return real_lstat(p, *a, **k)

    monkeypatch.setattr(snap.os, "lstat", lstat)
    m = extract(ws, out)
    monkeypatch.undo()
    assert "d/x" not in m["entries"]
    assert {"cap": "read_error", "path": "d", "error": "changed_during_snapshot"} in m["caps_hit"]
    assert_consistent(out, m)


def test_very_deep_nesting_does_not_crash(ws, out):
    p = ws
    for _ in range(60):
        p = p / "d"
    # Windows paths have a length limit; build as deep as the OS allows.
    try:
        p.mkdir(parents=True)
    except OSError:
        pytest.skip("OS path length limit prevents a 60-level tree here")
    m = extract(ws, out)  # default max_depth 32
    assert any(h["cap"] == "max_depth" for h in m["caps_hit"])
    assert max(k.count("/") + 1 for k in m["entries"]) == 32
    assert_consistent(out, m)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_caps_must_be_positive_ints(bad):
    with pytest.raises(ValueError):
        SnapshotCaps(max_files=bad)


def test_max_depth_is_bounded_so_the_walk_cannot_hit_the_recursion_limit():
    from statebench.core.snapshot import MAX_DEPTH_LIMIT
    assert MAX_DEPTH_LIMIT == 256
    assert SnapshotCaps(max_depth=MAX_DEPTH_LIMIT).max_depth == 256
    for bad in (MAX_DEPTH_LIMIT + 1, 5000):
        with pytest.raises(ValueError):
            SnapshotCaps(max_depth=bad)


# -- links ---------------------------------------------------------------------------------------------------------

def _assert_link(m, rel, kind, target_endswith):
    e = m["entries"][rel]
    assert e["type"] == kind and not e["copied"] and e["sha256"] is None
    assert e["target"].replace("\\", "/").endswith(target_endswith), e["target"]


@needs_symlinks
def test_symlinks_are_recorded_never_followed(tmp_path, ws, out):
    o = _outside(tmp_path)
    (ws / "inside.txt").write_bytes(b"in")
    os.symlink(o / "secret.txt", ws / "file_out")
    os.symlink(o, ws / "dir_out", target_is_directory=True)
    os.symlink("loop_b", ws / "loop_a")
    os.symlink("loop_a", ws / "loop_b")
    os.symlink("inside.txt", ws / "link_in")
    os.symlink("does/not/exist", ws / "dangling")
    m = extract(ws, out)
    _assert_link(m, "file_out", "symlink", "outside/secret.txt")
    _assert_link(m, "dir_out", "symlink", "outside")
    _assert_link(m, "loop_a", "symlink", "loop_b")
    _assert_link(m, "loop_b", "symlink", "loop_a")
    _assert_link(m, "link_in", "symlink", "inside.txt")
    _assert_link(m, "dangling", "symlink", "does/not/exist")
    assert not any(k.startswith("dir_out/") for k in m["entries"])
    assert m["entries"]["inside.txt"]["copied"]
    assert m["caps_hit"] == []
    _assert_secret_not_copied(out)
    assert_consistent(out, m)


@windows_only
def test_junctions_are_recorded_never_followed(tmp_path, ws, out):
    o = _outside(tmp_path)
    (ws / "inner").mkdir()
    (ws / "inner" / "x.txt").write_bytes(b"x")
    make_junction(ws / "dir_out", o)
    make_junction(ws / "dir_in", ws / "inner")
    make_junction(ws / "loop", ws)  # points at its own parent: a cycle if followed
    m = extract(ws, out)
    _assert_link(m, "dir_out", "junction", "outside")
    _assert_link(m, "dir_in", "junction", "inner")
    _assert_link(m, "loop", "junction", "work space")
    assert not any(k.startswith(("dir_out/", "dir_in/", "loop/")) for k in m["entries"])
    assert m["entries"]["inner/x.txt"]["copied"]
    assert m["caps_hit"] == []
    _assert_secret_not_copied(out)
    assert_consistent(out, m)


@posix_only
def test_fifo_and_socket_are_listed_not_opened(ws, out):
    import socket
    os.mkfifo(ws / "pipe")  # opening this for read would block forever
    s = socket.socket(socket.AF_UNIX)
    sock_path = ws / "sock"
    try:
        s.bind(str(sock_path))
    except OSError:
        pytest.skip("cannot bind a unix socket here")
    try:
        m = extract(ws, out)
    finally:
        s.close()
    assert m["entries"]["pipe"]["type"] == "fifo" and not m["entries"]["pipe"]["copied"]
    assert m["entries"]["sock"]["type"] == "socket"
    assert_consistent(out, m)


@needs_symlinks
def test_workspace_root_that_is_a_symlink_is_refused(tmp_path, out):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    os.symlink(real, link, target_is_directory=True)
    with pytest.raises(SnapshotError):
        extract(link, out)


# -- calling errors ----------------------------------------------------------------------------------------------

def test_out_dir_must_be_new_or_empty(ws, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale").write_bytes(b"")
    with pytest.raises(SnapshotError):
        extract(ws, out)
    empty = tmp_path / "empty"
    empty.mkdir()
    extract(ws, empty)


def test_out_dir_may_not_overlap_workspace(ws, tmp_path):
    with pytest.raises(SnapshotError):
        extract(ws, ws / "snap")
    with pytest.raises(SnapshotError):
        extract(ws, tmp_path)  # workspace inside out


def test_missing_workspace_is_a_calling_error(tmp_path):
    with pytest.raises(SnapshotError):
        extract(tmp_path / "nope", tmp_path / "out")


def test_file_path_rejects_escapes(out):
    for bad in ["../x", "a/../../x", "", "/etc/passwd", "a//b"]:
        with pytest.raises(ValueError):
            file_path(out, bad)
    assert file_path(out, "a/b") == os.path.join(str(out), "files", "a", "b")


# -- link handling without privileges: simulated lstat, so these paths run on every machine -----------------------

class _FakeStat:
    def __init__(self, mode, **extra):
        self.st_mode = mode
        self.st_ino = self.st_dev = 1
        self.st_size = 0
        self.__dict__.update(extra)


@pytest.mark.parametrize("mode,kind", [
    (stat.S_IFLNK | 0o777, "symlink"), (stat.S_IFREG | 0o644, "file"), (stat.S_IFDIR | 0o755, "dir"),
    (stat.S_IFIFO | 0o644, "fifo"), (stat.S_IFSOCK | 0o644, "socket"), (stat.S_IFCHR | 0o644, "char_device"),
    (stat.S_IFBLK | 0o644, "block_device"),
])
def test_entry_type_classification(mode, kind):
    from statebench.core.snapshot import _entry_type
    assert _entry_type(_FakeStat(mode)) == kind


@pytest.mark.parametrize("tag,kind", [(0xA000000C, "symlink"), (0xA0000003, "junction"), (0x9000001A, "reparse_point")])
def test_windows_reparse_points_are_never_files_or_dirs(tag, kind):
    from statebench.core.snapshot import _entry_type
    # A reparse point can report as a plain dir or file in st_mode; the attribute must win.
    st = _FakeStat(stat.S_IFDIR | 0o755, st_file_attributes=0x400 | 0x10, st_reparse_tag=tag)
    assert _entry_type(st) == kind


def test_simulated_symlinks_are_recorded_not_followed(tmp_path, ws, out, monkeypatch):
    """Same contract as test_symlinks_are_recorded_never_followed, with lstat faked so it runs without privileges.
    Path walk (forced); on Linux the real-symlink test covers the fd walk."""
    import statebench.core.snapshot as snap
    monkeypatch.setattr(snap, "FD_WALK", False)
    o = _outside(tmp_path)
    # Real folders/files stand where the links would be; lstat says they are links.
    (ws / "dir_out").mkdir()
    (ws / "dir_out" / "secret.txt").write_bytes(b"HIDDEN-PARAM-VALUE")
    (ws / "file_out").write_bytes(b"HIDDEN-PARAM-VALUE")
    (ws / "ok.txt").write_bytes(b"ok")
    fake = {str(ws / "dir_out"): str(o), str(ws / "file_out"): str(o / "secret.txt")}
    real_lstat, real_readlink = os.lstat, os.readlink

    def lstat(p, *a, **k):
        if os.fspath(p) in fake:
            return _FakeStat(stat.S_IFLNK | 0o777)
        return real_lstat(p, *a, **k)

    def readlink(p, *a, **k):
        return fake[os.fspath(p)] if os.fspath(p) in fake else real_readlink(p, *a, **k)

    monkeypatch.setattr(snap.os, "lstat", lstat)
    monkeypatch.setattr(snap.os, "readlink", readlink)
    m = extract(ws, out)
    monkeypatch.undo()
    _assert_link(m, "dir_out", "symlink", "outside")
    _assert_link(m, "file_out", "symlink", "outside/secret.txt")
    assert not any(k.startswith("dir_out/") for k in m["entries"])
    assert m["entries"]["ok.txt"]["copied"]
    _assert_secret_not_copied(out)
    assert_consistent(out, m)


def test_file_swapped_after_listing_is_not_copied(ws, out, monkeypatch):
    """lstat saw one file, open() finds another (a swap race): recorded as read_error, nothing copied.
    Path walk (forced); test_snapshot_linux swaps real files under the fd walk."""
    import statebench.core.snapshot as snap
    monkeypatch.setattr(snap, "FD_WALK", False)
    (ws / "a.txt").write_bytes(b"first")
    (ws / "b.txt").write_bytes(b"other")
    real_lstat = os.lstat

    def lstat(p, *a, **k):
        if os.fspath(p) == str(ws / "a.txt"):
            return real_lstat(ws / "b.txt")  # a different file from the one open() will see
        return real_lstat(p, *a, **k)

    monkeypatch.setattr(snap.os, "lstat", lstat)
    m = extract(ws, out)
    monkeypatch.undo()
    assert not m["entries"]["a.txt"]["copied"]
    assert m["caps_hit"] == [{"cap": "read_error", "path": "a.txt", "error": "changed_during_snapshot"}]
    assert m["entries"]["b.txt"]["copied"]
    assert_consistent(out, m)
