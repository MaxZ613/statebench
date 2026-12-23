"""Snapshot extractor (``docs/architecture.md``, "Snapshot").

Standard library only: this module ships into the grader container. It reads an untrusted workspace and copies
regular files into ``out_dir/files/``; it never follows a link, never runs anything it finds, and never raises because
of what the workspace contains (only because of how it was called).

Manifest (``out_dir/manifest.json``)::

    {
      "version": 1,
      "caps": {"max_file_bytes": ..., "max_total_bytes": ..., "max_files": ..., "max_depth": ...},
      "caps_hit": [{"cap": "max_file_bytes", "path": "big.bin"}, ...],   # empty list when nothing was cut
      "entries": {
        "a/b.txt": {"type": "file", "size": 12, "sha256": "...", "mode": 420, "copied": true},
        "a":       {"type": "dir", "size": 0, "sha256": null, "mode": 493, "copied": false},
        "link":    {"type": "symlink", "size": 0, "sha256": null, "mode": 511, "copied": false, "target": "../x"}
      }
    }

Types: ``file``, ``dir``, ``symlink``, ``junction`` (Windows), ``reparse_point`` (other Windows reparse points),
``fifo``, ``socket``, ``char_device``, ``block_device``, ``other``. Only ``file`` entries are ever copied, and every
copied file's ``sha256`` is the hash of exactly the bytes written to ``files/``. A file left out because of a cap or a
read error has ``copied: false`` and ``sha256: null``, and the reason is in ``caps_hit`` (``max_file_bytes``,
``max_total_bytes``, ``max_files``, ``max_depth``, ``read_error``, ``bad_name``; at most ``MAX_CAPS_HIT`` items, then a
``caps_hit_truncated`` marker; ``caps_hit_total`` counts them all). File entries also carry ``nlink``.

Names: a manifest key is the workspace path with ``/`` between components, as Python's ``os`` module names it. On
POSIX with a UTF-8 file system encoding (the grader container: ``LC_ALL=C.UTF-8``; Python 3.7+ also uses UTF-8 under
the C/POSIX locale), bytes that are not valid UTF-8 come through as lone surrogates (``surrogateescape``: byte
``0xff`` becomes ``"\\udcff"``), and ``json`` writes them as ``\\udcXX`` escapes, so the manifest file stays pure
ASCII. There this is lossless: ``json.load`` gives back the same key, and ``os.fsencode(key)`` (same encoding) gives
back the exact bytes of the name. On Windows names are UTF-16 and keys are those names as they are. A newline, or any
other byte except ``/`` and NUL, is an ordinary name character and is kept (``\\n`` in the JSON).

Errors: a ``read_error`` item carries ``error``: the ``errno`` name (``EACCES``, ``ELOOP``, ``ENAMETOOLONG``, ...)
when there is one, else the exception's type name, or ``changed_during_snapshot`` when a swap was detected. A
workspace root the grader can't open or list is recorded as ``read_error`` for ``"."`` (an empty manifest), not
raised; a root that is not a real folder, or is swapped between the checks and the open, is a ``SnapshotError``.

Precondition: the workspace is quiescent (the agent is stopped; from stage 2 it is mounted read-only in a fresh grader
container). The walk is still built to stay safe if that is broken:

- POSIX (``FD_WALK``): the walk holds an open file descriptor for each folder on the current path and does everything
  relative to it (``os.scandir(fd)``, ``os.stat(name, dir_fd=fd, follow_symlinks=False)``,
  ``os.readlink(name, dir_fd=fd)``, ``os.open(name, O_NOFOLLOW | ..., dir_fd=fd)``). A folder is entered by opening
  it with ``O_DIRECTORY | O_NOFOLLOW`` and checking the descriptor against what was listed. A link swapped in for a
  file or a folder at any moment is refused by the kernel and recorded as ``read_error`` (error ``ELOOP`` for a file;
  ``ENOTDIR`` for a folder, since Linux checks ``O_DIRECTORY`` first), and a parent folder
  swapped for a link after it was entered changes nothing, because no path is ever resolved through it again.
- Windows: path-based. Each file is opened with ``O_NOFOLLOW`` where there is one and checked against its ``lstat``,
  and each folder is re-checked (same file, still a real folder, still inside the workspace) before it is listed. A
  concurrent writer swapping a *parent* folder between those checks is not fully excluded there.
"""

from __future__ import annotations

import errno
import hashlib
import itertools
import json
import os
import stat
from dataclasses import asdict, dataclass
from typing import Any

MANIFEST_VERSION = 1
MANIFEST_NAME = "manifest.json"
FILES_DIR = "files"
FACTS_NAME = "facts.json"

_CHUNK = 1 << 16
MAX_CAPS_HIT = 100  # entries kept in caps_hit; beyond that one "caps_hit_truncated" marker, and caps_hit_total counts
MAX_DEPTH_LIMIT = 256  # the largest max_depth a SnapshotCaps accepts

# Windows file attribute / reparse tag values (stat module has them only on Windows builds).
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_IO_REPARSE_TAG_SYMLINK = 0xA000000C
_IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003


@dataclass(frozen=True)
class SnapshotCaps:
    """Limits on what one snapshot copies. Hitting one is recorded in ``caps_hit``, never raised."""

    max_file_bytes: int = 8 * 1024 * 1024  # one file
    max_total_bytes: int = 64 * 1024 * 1024  # all copied files together
    max_files: int = 5_000  # manifest entries of any type, directories included
    max_depth: int = 32  # path components; deeper entries are not listed

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive int")
        if self.max_depth > MAX_DEPTH_LIMIT:  # the walk recurses once per level: stay far below Python's limit
            raise ValueError(f"max_depth must be at most {MAX_DEPTH_LIMIT}")


DEFAULT_CAPS = SnapshotCaps()


class SnapshotError(ValueError):
    """The extractor was called wrongly (bad workspace or output folder). Workspace contents never raise this."""


def is_within(child: str, parent: str) -> bool:
    child = os.path.normcase(os.path.realpath(child))
    parent = os.path.normcase(os.path.realpath(parent))
    try:
        return os.path.commonpath([child, parent]) == parent
    except ValueError:  # different drives on Windows
        return False


def entry_type(st: os.stat_result) -> str:
    """The manifest type of an ``lstat`` result (also used by ``gitsafe``)."""
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
        tag = getattr(st, "st_reparse_tag", 0)
        if tag == _IO_REPARSE_TAG_SYMLINK or stat.S_ISLNK(st.st_mode):
            return "symlink"
        if tag == _IO_REPARSE_TAG_MOUNT_POINT:
            return "junction"
        return "reparse_point"
    mode = st.st_mode
    if stat.S_ISLNK(mode):
        return "symlink"
    if stat.S_ISREG(mode):
        return "file"
    if stat.S_ISDIR(mode):
        return "dir"
    if stat.S_ISFIFO(mode):
        return "fifo"
    if stat.S_ISSOCK(mode):
        return "socket"
    if stat.S_ISCHR(mode):
        return "char_device"
    if stat.S_ISBLK(mode):
        return "block_device"
    return "other"


_WINDOWS_DEVICES = frozenset(
    ["CON", "PRN", "AUX", "NUL"] + [f"COM{i}" for i in range(1, 10)] + [f"LPT{i}" for i in range(1, 10)]
)


def _safe_name(name: str, windows: bool = os.name == "nt") -> bool:
    """A single path component that cannot escape ``files/`` (and, on Windows, means what it says)."""
    if name in ("", ".", "..") or "/" in name or "\x00" in name:
        return False
    if os.sep != "/" and os.sep in name:
        return False
    if os.altsep and os.altsep in name:
        return False
    if windows:
        # Win32 strips trailing dots/spaces, ':' opens an alternate data stream, and device names (with any
        # extension) open a device instead of a file.
        if "\\" in name or ":" in name or name[-1] in ". ":
            return False
        if name.split(".")[0].rstrip(" ").upper() in _WINDOWS_DEVICES:
            return False
    return True


def _fd_walk_supported() -> bool:
    return (os.name == "posix" and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")
            and os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
            and os.readlink in os.supports_dir_fd and os.scandir in os.supports_fd)


# Walk with folder file descriptors (see "Precondition" above): True on Linux. The Windows walk is path-based.
FD_WALK = _fd_walk_supported()

_O_COMMON = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
# NONBLOCK: a FIFO swapped in after lstat can't block the open; NOCTTY: a terminal never becomes ours.
O_FILE = _O_COMMON | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0)
_entry_type = entry_type  # the old private name (existing tests import it)
_O_DIR = _O_COMMON | getattr(os, "O_DIRECTORY", 0)


class _Changed(Exception):
    """A folder is no longer the one that was listed (a swap during the snapshot)."""


def _error_name(exc: BaseException) -> str:
    """The errno name (``EACCES``, ``ELOOP``, ``ENAMETOOLONG``, ...) when there is one, else the type name."""
    code = getattr(exc, "errno", None)
    if isinstance(code, int) and code in errno.errorcode:
        return errno.errorcode[code]
    return type(exc).__name__


class _PathDir:
    """A workspace folder addressed by its path (the Windows walk)."""

    def __init__(self, path: str, workspace: str) -> None:
        self.path = path
        self.workspace = workspace

    def _join(self, name: str) -> str:
        return os.path.join(self.path, name)

    def scandir(self) -> Any:
        return os.scandir(self.path)

    def lstat(self, name: str) -> os.stat_result:
        return os.lstat(self._join(name))

    def readlink(self, name: str) -> str:
        return os.readlink(self._join(name))

    def open_file(self, name: str) -> int:
        return os.open(self._join(name), O_FILE)

    def enter(self, name: str, listed: os.stat_result) -> _PathDir:
        # Narrow the swap window: the folder must still be the one we listed, and still inside the workspace.
        # (Not a full guarantee against a concurrent writer: see "Precondition" in the module docstring.)
        path = self._join(name)
        now = os.lstat(path)
        if (entry_type(now) != "dir" or (now.st_ino, now.st_dev) != (listed.st_ino, listed.st_dev)
                or not is_within(path, self.workspace)):
            raise _Changed
        return _PathDir(path, self.workspace)

    def close(self) -> None:
        pass


class _FdDir:
    """A workspace folder held open as a file descriptor; every access is relative to it (the POSIX walk)."""

    def __init__(self, fd: int) -> None:
        self.fd = fd

    @classmethod
    def open_root(cls, path: str, listed: os.stat_result) -> _FdDir:
        return cls._checked(os.open(path, _O_DIR), listed)

    @classmethod
    def _checked(cls, fd: int, listed: os.stat_result) -> _FdDir:
        try:
            st = os.fstat(fd)
            if not stat.S_ISDIR(st.st_mode) or (st.st_ino, st.st_dev) != (listed.st_ino, listed.st_dev):
                raise _Changed
        except BaseException:
            os.close(fd)
            raise
        return cls(fd)

    def scandir(self) -> Any:
        return os.scandir(self.fd)  # scandir reads through its own duplicate of the descriptor

    def lstat(self, name: str) -> os.stat_result:
        return os.stat(name, dir_fd=self.fd, follow_symlinks=False)

    def readlink(self, name: str) -> str:
        return os.readlink(name, dir_fd=self.fd)

    def open_file(self, name: str) -> int:
        return os.open(name, O_FILE, dir_fd=self.fd)

    def enter(self, name: str, listed: os.stat_result) -> _FdDir:
        # O_DIRECTORY | O_NOFOLLOW: a link (to "/" or anywhere) swapped in after the listing is refused right here.
        return self._checked(os.open(name, _O_DIR, dir_fd=self.fd), listed)

    def close(self) -> None:
        os.close(self.fd)


class _Extractor:
    def __init__(self, out_dir: str, caps: SnapshotCaps) -> None:
        self.files_root = os.path.join(out_dir, FILES_DIR)
        self.caps = caps
        self.entries: dict[str, dict[str, Any]] = {}
        self.caps_hit: list[dict[str, Any]] = []
        self.total_bytes = 0
        self.stopped = False  # max_files reached: nothing more is listed
        self.hits_total = 0

    def hit(self, cap: str, path: str | None, **extra: Any) -> None:
        # Bounded: a hostile workspace must not be able to blow up the manifest through the list of what was cut.
        self.hits_total += 1
        if len(self.caps_hit) < MAX_CAPS_HIT:
            item: dict[str, Any] = {"cap": cap, "path": path}
            item.update(extra)
            self.caps_hit.append(item)
        elif len(self.caps_hit) == MAX_CAPS_HIT:
            self.caps_hit.append({"cap": "caps_hit_truncated", "path": None})

    def add(self, rel: str, info: dict[str, Any]) -> bool:
        if len(self.entries) >= self.caps.max_files:
            if not self.stopped:
                self.hit("max_files", rel)
                self.stopped = True
            return False
        self.entries[rel] = info
        return True

    def walk(self, d: _PathDir | _FdDir, rel_parts: tuple[str, ...]) -> None:
        rel_dir = "/".join(rel_parts) or "."
        # Bounded listing: never read more names than the entries we may still record (+1 to see there are more).
        room = max(0, self.caps.max_files - len(self.entries))
        try:
            with d.scandir() as it:
                names = [e.name for e in itertools.islice(it, room + 1)]
                more = next(it, None) is not None
        except OSError as exc:
            self.hit("read_error", rel_dir, error=_error_name(exc))
            return
        names.sort()
        if names and len(rel_parts) >= self.caps.max_depth:
            self.hit("max_depth", rel_dir)  # one hit per folder, not one per child
            return
        for name in names:
            if self.stopped:
                return
            parts = rel_parts + (name,)
            rel = "/".join(parts)
            if not _safe_name(name):
                self.hit("bad_name", rel)
                continue
            try:
                st = d.lstat(name)
            except OSError as exc:
                self.hit("read_error", rel, error=_error_name(exc))
                continue
            kind = entry_type(st)
            info: dict[str, Any] = {
                "type": kind,
                "size": st.st_size if kind == "file" else 0,
                "sha256": None,
                "mode": stat.S_IMODE(st.st_mode),
                "copied": False,
            }
            if kind == "file":
                info["nlink"] = st.st_nlink  # > 1: a hard link, possibly to a file outside the workspace
            if kind in ("symlink", "junction", "reparse_point"):
                try:
                    info["target"] = d.readlink(name)
                except (OSError, ValueError) as exc:
                    info["target"] = None
                    info["target_error"] = type(exc).__name__
            if not self.add(rel, info):
                return
            if kind == "dir":
                try:
                    os.makedirs(os.path.join(self.files_root, *parts), exist_ok=True)
                except OSError as exc:  # path too long, disk full, ...: skip this folder, fail closed
                    self.hit("read_error", rel, error=_error_name(exc))
                    continue
                try:
                    sub = d.enter(name, st)
                except _Changed:
                    self.hit("read_error", rel, error="changed_during_snapshot")
                    continue
                except OSError as exc:  # ELOOP: swapped for a link after the listing (O_NOFOLLOW refused it)
                    self.hit("read_error", rel, error=_error_name(exc))
                    continue
                try:
                    self.walk(sub, parts)
                finally:
                    sub.close()
            elif kind == "file":
                self.copy_file(d, name, parts, rel, st, info)
        if more and not self.stopped:
            # The listing was cut before we saw every name (some read names were skipped as bad names).
            self.hit("max_files", rel_dir)
            self.stopped = True

    def copy_file(self, d: _PathDir | _FdDir, name: str, parts: tuple[str, ...], rel: str, st: os.stat_result,
                  info: dict[str, Any]) -> None:
        caps = self.caps
        if st.st_size > caps.max_file_bytes:
            self.hit("max_file_bytes", rel, size=st.st_size)
            return
        if self.total_bytes + st.st_size > caps.max_total_bytes:
            self.hit("max_total_bytes", rel, size=st.st_size)
            return
        dest = os.path.join(self.files_root, *parts)
        try:
            fd = d.open_file(name)
        except OSError as exc:
            # ELOOP: swapped for a symlink after lstat (O_NOFOLLOW refused it).
            self.hit("read_error", rel, error=_error_name(exc))
            return
        try:
            try:
                fst = os.fstat(fd)
            except OSError as exc:
                self.hit("read_error", rel, error=_error_name(exc))
                return
            # The thing we opened must still be the regular file we listed (no swap between lstat and open).
            if not stat.S_ISREG(fst.st_mode) or (fst.st_ino, fst.st_dev) != (st.st_ino, st.st_dev):
                self.hit("read_error", rel, error="changed_during_snapshot")
                return
            budget = min(caps.max_file_bytes, caps.max_total_bytes - self.total_bytes)
            h = hashlib.sha256()
            size = 0
            try:
                with open(dest, "xb") as out:
                    while True:
                        chunk = os.read(fd, _CHUNK)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > budget:
                            break
                        h.update(chunk)
                        out.write(chunk)
            except OSError as exc:
                _remove_quietly(dest)
                self.hit("read_error", rel, error=_error_name(exc))
                return
            if size > budget:
                # The file grew past a cap while we read it: drop the partial copy.
                _remove_quietly(dest)
                cap = "max_file_bytes" if size > caps.max_file_bytes else "max_total_bytes"
                self.hit(cap, rel, size=size)
                return
        finally:
            os.close(fd)
        self.total_bytes += size
        info.update(size=size, sha256=h.hexdigest(), copied=True)


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def extract(workspace_dir: str | os.PathLike[str], out_dir: str | os.PathLike[str],
            caps: SnapshotCaps | None = None) -> dict[str, Any]:
    """Copy the workspace's regular files into ``out_dir/files/`` and write ``out_dir/manifest.json``.

    ``out_dir`` must not exist yet or be empty, and must not overlap the workspace. Returns the manifest.
    """
    caps = caps or DEFAULT_CAPS
    workspace = os.path.abspath(os.fspath(workspace_dir))
    out = os.path.abspath(os.fspath(out_dir))
    try:
        root_st = os.lstat(workspace)
    except OSError as exc:
        raise SnapshotError(f"workspace not readable: {type(exc).__name__}") from None
    if entry_type(root_st) != "dir":
        raise SnapshotError("workspace must be a real directory (not a link)")
    if is_within(out, workspace) or is_within(workspace, out):
        raise SnapshotError("out_dir and workspace must not overlap")
    if os.path.lexists(out):
        if os.path.islink(out) or not os.path.isdir(out) or os.listdir(out):
            raise SnapshotError("out_dir must not exist or be an empty directory")
    ex = _Extractor(out, caps)
    root: _PathDir | _FdDir | None
    if FD_WALK:
        try:  # before anything is created in out_dir, so a refusal leaves it as it was
            root = _FdDir.open_root(workspace, root_st)  # the same real folder we just checked, never a link
        except _Changed:
            raise SnapshotError("workspace changed while opening it") from None
        except OSError as exc:  # e.g. chmod 000: recorded like the path walk's failed listing, an empty manifest
            root = None
            ex.hit("read_error", ".", error=_error_name(exc))
    else:
        root = _PathDir(workspace, workspace)
    try:
        os.makedirs(os.path.join(out, FILES_DIR), exist_ok=True)
        if root is not None:
            ex.walk(root, ())
    finally:
        if root is not None:
            root.close()
    manifest = {
        "version": MANIFEST_VERSION,
        "caps": asdict(caps),
        "caps_hit": ex.caps_hit,
        "caps_hit_total": ex.hits_total,
        "entries": dict(sorted(ex.entries.items())),
    }
    with open(os.path.join(out, MANIFEST_NAME), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, sort_keys=True, ensure_ascii=True, indent=1)
        f.write("\n")
    return manifest


def load_manifest(snapshot_dir: str | os.PathLike[str]) -> dict[str, Any]:
    with open(os.path.join(os.fspath(snapshot_dir), MANIFEST_NAME), encoding="utf-8") as f:
        return json.load(f)


def file_path(snapshot_dir: str | os.PathLike[str], rel: str) -> str:
    """Where a workspace path's copy lives in the snapshot (validated: cannot point outside ``files/``)."""
    parts = rel.split("/")
    if not rel or not all(_safe_name(p) for p in parts):
        raise ValueError(f"bad snapshot path {rel!r}")
    return os.path.join(os.fspath(snapshot_dir), FILES_DIR, *parts)

