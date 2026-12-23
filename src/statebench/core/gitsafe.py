"""A safe git reader for graders (``docs/architecture.md``, "Task module"; audit A2). Standard library only: this
module ships into the grader container.

A repository the agent changed is hostile data. Even a trusted ``git`` runs code from it (``core.fsmonitor``,
``core.pager``, hooks, filters, ``include.path`` / ``includeIf``, aliases, ``core.sshCommand``) and believes files that
lie about history (``refs/replace/``, ``info/grafts``, ``shallow``, ``objects/info/alternates``, ``commit-graph``,
``multi-pack-index``). This reader never lets git see any of that, and never trusts git about history at all:

1. **Read from the snapshot copy only** (``open_repo(snapshot_files_dir, rel=".git")``): never the live workspace. If
   the snapshot's ``manifest.json`` sits next to ``files/`` it is consulted too: a link, FIFO or other special entry
   in the copied set, or a cap or read error under the repository, makes the repository a ``RepoProblem`` (the
   snapshot never copies links, so without the manifest a symlinked ``.git`` would just look missing). The walk
   itself ``lstat``-checks every entry and opens files with ``O_NOFOLLOW``; nothing is ever followed.
2. **Parse the small files in Python, validate every name.** ``HEAD`` must be ``ref: refs/heads/<name>`` or a full
   object id. Refs are ``refs/heads/**`` and ``refs/tags/**`` (loose files win over ``packed-refs``); every other ref
   (``refs/replace/``, ``refs/remotes/``, ``refs/original/`` ...) is ignored. A ref name outside a strict subset of
   git's own rules (``check_ref_name``: ``git check-ref-format``, plus valid UTF-8) is ``bad_ref``; a
   ``packed-refs`` line that is not ``<oid> <name>`` / ``^<oid>`` (or the header) is ``bad_packed_refs``.
3. **Clean copy, then git.** A fresh git dir in a temp folder outside the snapshot gets only loose objects
   (``objects/xx/<38 hex>``) and packs (``objects/pack/pack-<40 hex>.pack``) copied; each pack's index is rebuilt
   by ``git index-pack`` (which checks the pack and every object id), never taken from the agent; plus our own
   ``HEAD``, empty ``refs/`` and a minimal ``config`` (SHA-1, bare). Never ``objects/info/*`` (alternates,
   http-alternates, commit-graph, packs), ``multi-pack-index``, ``.rev`` / ``.bitmap`` / ``.keep`` / ``.promisor``,
   config, hooks, info, shallow, grafts, logs or the index. Sizes and counts are held to the snapshot caps.
4. **git only decompresses.** One ``git cat-file --batch-command`` process per repository, started by absolute path
   (``find_git``) with an argument list, an environment built from scratch (no system or global config, empty
   ``HOME``, no replace objects, no prompts, no optional locks, ``LC_ALL=C``, no pager), ``-c`` overrides for
   fsmonitor, hooks, pager, protocols, commit-graph and multi-pack-index, ``--git-dir`` explicit, no work tree, cwd an
   empty folder of ours, a timeout per request, one wall-clock deadline per repository (see 6), and a size check
   before any object body is read. git starts as an isolated child (``core.childproc``: no inherited descriptors, a
   new session, and on POSIX address-space, CPU and file-size limits); a kill reaches its whole process group.
5. **Every object is verified** (also when only its type is needed): its bytes must hash (SHA-1, ``"<type> <size>\\0" + body``) to the id it was asked
   for, or the read is ``bad_object``. Ancestry, ``rev_list``, tag peeling and tree listing are done in Python on
   verified objects, so a forged loose object, a doctored ``.idx`` or a truncated pack can make a read fail but never
   make it lie.
6. **One deadline per repository.** ``open_repo(..., budget_s=60)`` starts a wall-clock deadline that covers
   everything done for that repository: the copy, every ``git index-pack`` (at most ``MAX_PACKS`` packs), every
   ``cat-file`` request and every step of every Python walk. Past it the work stops with ``timed_out`` (git is
   killed). Parsing is linear in object size and parsed commits are cached, so the deadline is a backstop, not the
   usual way out. ``DEFAULT_BUDGET_S`` sits well below the grader container's timeout (``sandbox.grade``
   ``GRADE_TIMEOUT_S``): agent-made input can end only as a reward, never as a grader timeout.

Errors: a broken or missing repository is a ``RepoProblem`` (an exception carrying a ``reason`` from ``REASONS`` and a
``detail``). ``open_repo`` *returns* it; ``Repo`` methods *raise* it. Graders turn it into a failed check or a
violation; it never means the grader crashed. ``GitNotFound`` (no git binary) is an environment error and is raised.

Pure-Python ids (``blob_oid``, ``tree_oid``, ``commit_oid``, ``signature``) let generators know expected ids without
running git.

Data, not paths: names from trees and refs are agent-written text (``.git``, backslashes, control characters are
possible); never use them as host paths. Ids are checked with plain SHA-1 (no collision detection): fine against
ids a generator fixed in advance (that would need a second preimage), but two agent-made objects being "equal" means
nothing. ``object_type``/``resolve`` returning None means "not in this repository's objects", which, with indexes
rebuilt from the packs themselves, is what the snapshot holds.

Object ids are SHA-1 (git's default object format). A repository in the SHA-256 format fails to read
(``bad_ref`` / ``bad_object``), never misreads.
"""

from __future__ import annotations

import functools
import hashlib
import heapq
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from statebench.core import childproc
from statebench.core.snapshot import O_FILE, DEFAULT_CAPS, FILES_DIR, MANIFEST_NAME, SnapshotCaps, entry_type

OID_RE = re.compile(r"[0-9a-f]{40}")
# Characters `git check-ref-format` refuses anywhere in a ref name: ASCII control characters, DEL, space and
# ``~ ^ : ? * [ \``. (Rules on ``.``, ``/``, ``..``, ``@{`` and ``.lock`` are in check_ref_name.)
REF_BAD_CHAR_RE = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]")
REF_PREFIXES = ("refs/heads/", "refs/tags/")
MAX_REF_LEN = 255
MAX_SMALL_FILE = 4096  # HEAD and a loose ref file
MAX_COMMIT_BYTES = 1024 * 1024  # a commit or tag object
MAX_PEEL = 16  # tag-of-tag chains
DEFAULT_WALK_LIMIT = 100_000  # commits visited by is_ancestor
DEFAULT_TIMEOUT_S = 30.0  # one cat-file request (always also cut at the repository's deadline)
# Wall-clock seconds for everything one repository costs, from open_repo on (copy, index-pack, cat-file, walks).
# Must stay well below sandbox.grade.GRADE_TIMEOUT_S (180 s) so a grader that reads a repository or two still answers
# in time; tests/core/test_gitsafe.py ties the two. A grader that reads several repositories passes smaller budgets.
DEFAULT_BUDGET_S = 60.0
MAX_PACKS = 16  # .pack files copied per repository; more is too_large
_HEADER_MAX = 256
MAX_NAME_BYTES = 4096  # one tree entry name (file systems allow 255)
MAX_PATH_BYTES = 16 * 1024 * 1024  # all paths one tree listing or diff builds, together
COMMIT_OVERHEAD = 800  # bytes the parsed-commit cache counts per commit, on top of its body and message
PARENT_OVERHEAD = 100  # and per parent (a 40-character str and a tuple slot)
CACHE_BYTES = 32 * 1024 * 1024  # each of Repo's two caches (raw objects; parsed commits, counted as Python sizes)

TREE_MODES = ("100644", "100755", "120000", "40000", "160000")

# Reason names a RepoProblem carries (stable, snake_case).
MISSING = "missing"  # no repository at rel
NOT_A_DIRECTORY = "not_a_directory"  # rel is a file (a "gitdir:" file) or something else
SPECIAL_FILE = "special_file"  # a link, FIFO, device ... in the copied set
SNAPSHOT_INCOMPLETE = "snapshot_incomplete"  # the snapshot hit a cap or a read error under rel
TOO_LARGE = "too_large"  # over a size or count cap
BAD_HEAD = "bad_head"
BAD_REF = "bad_ref"
BAD_PACKED_REFS = "bad_packed_refs"
AMBIGUOUS_REF = "ambiguous_ref"  # a short name that is both a branch and a tag (pointing at different objects)
MISSING_OBJECT = "missing_object"
BAD_OBJECT = "bad_object"  # does not hash to its id, wrong type, or does not parse
TOO_DEEP = "too_deep"  # a tree nested past the depth cap
TOO_MANY_COMMITS = "too_many_commits"
GIT_FAILED = "git_failed"  # git died, a request timed out, or git answered out of protocol
TIMED_OUT = "timed_out"  # the repository's deadline (budget_s) passed
REASONS = (MISSING, NOT_A_DIRECTORY, SPECIAL_FILE, SNAPSHOT_INCOMPLETE, TOO_LARGE, BAD_HEAD, BAD_REF,
           BAD_PACKED_REFS, AMBIGUOUS_REF, MISSING_OBJECT, BAD_OBJECT, TOO_DEEP, TOO_MANY_COMMITS, GIT_FAILED,
           TIMED_OUT)


class RepoProblem(Exception):
    """A repository that can't be read safely or correctly. ``reason`` is one of ``REASONS``; ``detail`` is short
    text (it may name a path inside the repository, never file contents)."""

    def __init__(self, reason: str, detail: str = "") -> None:
        if reason not in REASONS:
            raise ValueError(f"unknown reason {reason!r}")
        super().__init__(reason, detail)
        self.reason = reason
        self.detail = detail

    def __str__(self) -> str:
        return f"{self.reason}: {self.detail}" if self.detail else self.reason

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RepoProblem) and (self.reason, self.detail) == (other.reason, other.detail)

    def __hash__(self) -> int:
        return hash((self.reason, self.detail))

    def to_dict(self) -> dict[str, str]:
        return {"reason": self.reason, "detail": self.detail}


class GitNotFound(RuntimeError):
    """No git binary at a fixed absolute location (an environment error, not the agent's doing)."""


class Deadline(childproc.Deadline):
    """The repository's one wall-clock deadline (``childproc.Deadline``): ``check()`` raises
    ``RepoProblem("timed_out")`` once it has passed; ``left()`` is the seconds remaining."""

    def expired(self) -> Exception:
        return RepoProblem(TIMED_OUT, f"the {self.seconds:g} s budget is used up")


# -- pure-Python object ids --------------------------------------------------------------------------------------


def object_oid(kind: str, body: bytes) -> str:
    """The SHA-1 object id git gives ``body`` stored as ``kind`` (``blob``, ``tree``, ``commit``, ``tag``)."""
    return hashlib.sha1(b"%s %d\x00" % (kind.encode("ascii"), len(body)) + body).hexdigest()


def blob_oid(data: bytes) -> str:
    return object_oid("blob", data)


def _name_bytes(name: str | bytes) -> bytes:
    return name if isinstance(name, bytes) else name.encode("utf-8", "surrogateescape")


def tree_bytes(entries: Iterable[tuple[str | int, str | bytes, str]]) -> bytes:
    """A tree object's body from ``(mode, name, oid)`` entries, in git's order (a folder sorts as ``name/``).
    ``mode`` is ``"100644"``, ``"100755"``, ``"120000"``, ``"40000"`` (a folder) or ``"160000"``; an int is read as
    octal digits (``0o100644``)."""
    rows = []
    for mode, name, oid in entries:
        m = format(mode, "o") if isinstance(mode, int) else str(mode)
        if m not in TREE_MODES:
            raise ValueError(f"unknown tree mode {m!r}")
        raw = _name_bytes(name)
        if raw in (b"", b".", b"..") or b"/" in raw or b"\x00" in raw:
            raise ValueError(f"bad tree entry name {name!r}")
        if not OID_RE.fullmatch(oid):
            raise ValueError(f"bad object id {oid!r}")
        rows.append((raw + b"/" if m == "40000" else raw, m.encode(), raw, bytes.fromhex(oid)))
    names = [r[2] for r in rows]
    if len(set(names)) != len(names):
        raise ValueError("duplicate tree entry name")
    rows.sort()
    return b"".join(m + b" " + raw + b"\x00" + oid for _, m, raw, oid in rows)


def tree_oid(entries: Iterable[tuple[str | int, str | bytes, str]]) -> str:
    return object_oid("tree", tree_bytes(entries))


def signature(name: str, email: str, when: int, tz: str = "+0000") -> str:
    """``"Name <email> 1700000000 +0000"``, the form of an author or committer header."""
    if any(c in name + email for c in "<>\n\x00") or not re.fullmatch(r"[+-]\d{4}", tz):
        raise ValueError("bad signature parts")
    return f"{name} <{email}> {int(when)} {tz}"


def commit_bytes(tree: str, parents: Iterable[str], author: str, committer: str, message: str | bytes) -> bytes:
    """A commit object's body as ``git commit-tree`` writes it (no signature, no encoding header)."""
    parents = list(parents)
    for oid in [tree, *parents]:
        if not OID_RE.fullmatch(oid):
            raise ValueError(f"bad object id {oid!r}")
    for who in (author, committer):
        if "\n" in who:
            raise ValueError("a signature can't hold a newline")
    msg = message if isinstance(message, bytes) else message.encode("utf-8")
    head = [f"tree {tree}"] + [f"parent {p}" for p in parents] + [f"author {author}", f"committer {committer}"]
    return ("\n".join(head) + "\n\n").encode("utf-8") + msg


def commit_oid(tree: str, parents: Iterable[str], author: str, committer: str, message: str | bytes) -> str:
    return object_oid("commit", commit_bytes(tree, parents, author, committer, message))


# -- parsed objects ----------------------------------------------------------------------------------------------


def _text(raw: bytes) -> str:
    return raw.decode("utf-8", "surrogateescape")  # lossless; json writes lone surrogates as \udcXX


_SIG_RE = re.compile(rb"(.*) <([^<>\n]*)> (-?\d{1,15}) ([+-]\d{4})")


@dataclass(frozen=True)
class Signature:
    name: str
    email: str
    time: int
    tz: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "email": self.email, "time": self.time, "tz": self.tz}


@dataclass(frozen=True)
class Commit:
    oid: str
    tree: str
    parents: tuple[str, ...]
    author: Signature
    committer: Signature
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"oid": self.oid, "tree": self.tree, "parents": list(self.parents), "author": self.author.to_dict(),
                "committer": self.committer.to_dict(), "message": self.message}


@dataclass(frozen=True)
class Head:
    """``ref``: the branch HEAD names (``refs/heads/x``), or None when detached. ``oid``: the commit it resolves to,
    or None for an unborn branch."""

    ref: str | None
    oid: str | None

    def to_dict(self) -> dict[str, Any]:
        return {"ref": self.ref, "oid": self.oid}


def _parse_signature(oid: str, raw: bytes) -> Signature:
    m = _SIG_RE.fullmatch(raw)
    if not m:
        raise RepoProblem(BAD_OBJECT, f"{oid}: unreadable signature")
    return Signature(_text(m.group(1)), _text(m.group(2)), int(m.group(3)), m.group(4).decode("ascii"))


def _headers(oid: str, data: bytes) -> tuple[list[tuple[bytes, bytes]], bytes]:
    """(``[(key, value)]``, body). Linear in ``len(data)``: a continuation line (gpgsig, mergetag) is collected and
    each value joined once (a 1 MiB header of 350,000 continuation lines must not cost 350,000 copies)."""
    head, sep, body = data.partition(b"\n\n")
    if not sep:
        head, body = data.rstrip(b"\n"), b""
    out: list[tuple[bytes, bytes]] = []
    key: bytes | None = None
    pieces: list[bytes] = []
    for line in head.split(b"\n"):
        if key is not None and line[:1] == b" ":  # continuation
            pieces.append(line[1:])
            continue
        if key is not None:
            out.append((key, b"\n".join(pieces)))
        key, space, value = line.partition(b" ")
        if not space or not key:
            raise RepoProblem(BAD_OBJECT, f"{oid}: bad header line")
        pieces = [value]
    if key is not None:
        out.append((key, b"\n".join(pieces)))
    return out, body


def _hex(oid: str, raw: bytes) -> str:
    text = raw.decode("ascii", "replace")
    if not OID_RE.fullmatch(text):
        raise RepoProblem(BAD_OBJECT, f"{oid}: bad object id in a header")
    return text


def parse_commit(oid: str, data: bytes) -> Commit:
    headers, body = _headers(oid, data)
    keys = [k for k, _ in headers]
    if not keys or keys[0] != b"tree" or keys.count(b"tree") != 1:
        raise RepoProblem(BAD_OBJECT, f"{oid}: commit without exactly one leading tree")
    n_parents = 0
    while 1 + n_parents < len(keys) and keys[1 + n_parents] == b"parent":
        n_parents += 1
    rest = keys[1 + n_parents:]
    if keys.count(b"parent") != n_parents or rest[:2] != [b"author", b"committer"] or rest.count(b"author") != 1 \
            or rest.count(b"committer") != 1:
        raise RepoProblem(BAD_OBJECT, f"{oid}: commit headers out of order")
    values = [v for _, v in headers]
    return Commit(oid=oid, tree=_hex(oid, values[0]), parents=tuple(_hex(oid, v) for v in values[1:1 + n_parents]),
                  author=_parse_signature(oid, values[1 + n_parents]),
                  committer=_parse_signature(oid, values[2 + n_parents]), message=_text(body))


def _parse_tag_target(oid: str, data: bytes) -> tuple[str, str]:
    headers, _ = _headers(oid, data)
    if len(headers) < 2 or headers[0][0] != b"object" or headers[1][0] != b"type":
        raise RepoProblem(BAD_OBJECT, f"{oid}: tag without object and type")
    kind = headers[1][1].decode("ascii", "replace")
    if kind not in ("commit", "tree", "blob", "tag"):
        raise RepoProblem(BAD_OBJECT, f"{oid}: tag of unknown type")
    return _hex(oid, headers[0][1]), kind


def parse_tree(oid: str, data: bytes, max_entries: int | None = None,
               deadline: Deadline | None = None) -> list[tuple[str, str, str]]:
    """``[(mode, name, oid)]`` of one tree object, checked: known modes, sane unique names, entries complete.
    More than ``max_entries`` entries is ``too_large`` as soon as it is passed (an 8 MiB tree holds ~270,000 tiny
    entries: never build them all just to refuse them); ``deadline`` is checked every 4096 entries."""
    out = []
    seen: set[bytes] = set()
    i = 0
    while i < len(data):
        if max_entries is not None and len(out) >= max_entries:
            raise RepoProblem(TOO_LARGE, "too many tree entries")
        if deadline is not None and not len(out) & 4095:
            deadline.check()
        sp = data.find(b" ", i, i + 8)
        nul = data.find(b"\x00", sp + 1) if sp != -1 else -1
        if sp == -1 or nul == -1 or nul + 21 > len(data):
            raise RepoProblem(BAD_OBJECT, f"{oid}: truncated tree entry")
        mode = data[i:sp].decode("ascii", "replace")
        name = data[sp + 1:nul]
        if mode not in TREE_MODES:
            raise RepoProblem(BAD_OBJECT, f"{oid}: unknown tree mode")
        if len(name) > MAX_NAME_BYTES:
            raise RepoProblem(TOO_LARGE, f"{oid}: a tree entry name over {MAX_NAME_BYTES} bytes")
        if name in (b"", b".", b"..") or b"/" in name or name in seen:
            raise RepoProblem(BAD_OBJECT, f"{oid}: bad or duplicate tree entry name")
        seen.add(name)
        out.append((mode, _text(name), data[nul + 1:nul + 21].hex()))
        i = nul + 21
    return out


# -- finding and running git -------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def find_git() -> str:
    """The absolute path of the git binary, found once: ``/usr/bin/git`` (the grader image), else the first
    ``git`` (``git.exe`` on Windows) in an absolute ``PATH`` entry, else Git for Windows' default location."""
    if os.name != "nt" and os.path.isfile("/usr/bin/git"):
        return "/usr/bin/git"
    exe = "git.exe" if os.name == "nt" else "git"
    found = None
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry and os.path.isabs(entry):
            candidate = os.path.join(entry, exe)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                found = os.path.abspath(candidate)
                break
    if os.name == "nt":
        if found is None:
            for base in (os.environ.get("ProgramFiles", ""), r"C:\Program Files"):
                if base and os.path.isfile(os.path.join(base, "Git", "cmd", "git.exe")):
                    found = os.path.join(base, "Git", "cmd", "git.exe")
                    break
        if found is not None:
            found = _real_windows_git(found)
    if found is None:
        raise GitNotFound("no git binary found")
    return found


def _real_windows_git(path: str) -> str:
    """Git for Windows' ``cmd\\git.exe`` / ``bin\\git.exe`` are launchers that start the real git as a child; killing
    a launcher would leave that child running. Use the real binary next to them when there is one."""
    folder = os.path.dirname(path)
    if os.path.basename(folder).lower() in ("cmd", "bin"):
        root = os.path.dirname(folder)
        for sub in ("mingw64", "ucrt64", "clangarm64", "mingw32"):
            candidate = os.path.join(root, sub, "bin", "git.exe")
            if os.path.isfile(candidate):
                return candidate
    return path


def git_env(home: str, empty_config: str, git: str) -> dict[str, str]:
    """The whole environment git gets: nothing inherited except, on Windows, ``SYSTEMROOT``
    (``childproc.scratch_env``)."""
    return childproc.scratch_env({
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": empty_config,
        "GIT_CONFIG_GLOBAL": empty_config,
        "GIT_ATTR_NOSYSTEM": "1",
        "HOME": home,
        "XDG_CONFIG_HOME": home,
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_PAGER": "cat",
        "PAGER": "cat",
        "LC_ALL": "C",
        "LANG": "C",
        "PATH": os.path.dirname(git),
    })


def git_config_args(hooks_dir: str) -> list[str]:
    """``-c`` overrides on every call (the copied repository has no config of its own anyway)."""
    pairs = (("core.fsmonitor", "false"), ("core.hooksPath", hooks_dir), ("core.pager", "cat"),
             ("protocol.allow", "never"), ("core.commitGraph", "false"), ("core.multiPackIndex", "false"),
             ("core.useReplaceRefs", "false"), ("gc.auto", "0"), ("maintenance.auto", "false"),
             ("core.sshCommand", "false"), ("core.askPass", ""), ("credential.helper", ""),
             # keep git's own memory use small and bounded (also under the POSIX address-space limit below)
             ("core.packedGitWindowSize", "16m"), ("core.packedGitLimit", "96m"),
             ("core.deltaBaseCacheLimit", "32m"), ("core.bigFileThreshold", "8m"), ("pack.threads", "1"),
             ("pack.writeReverseIndex", "false"))
    out: list[str] = []
    for key, value in pairs:
        out += ["-c", f"{key}={value}"]
    return out


_MINIMAL_CONFIG = "[core]\n\trepositoryformatversion = 0\n\tbare = true\n\tfilemode = false\n"


# Address space of one git process (POSIX). Only one git process runs per Repo at a time (index-pack finishes before
# cat-file starts). sandbox.grade.GRADER_MEMORY_HEADROOM_MB must cover this plus the grader's own Python, so the
# container's OOM killer never picks the grader: tests/core/test_gitsafe.py ties the two.
GIT_MEMORY_BYTES = 384 * 1024 * 1024
GIT_CPU_S = 120  # CPU seconds of one git process (POSIX); the wall-clock deadline is usually far tighter
GIT_FILE_BYTES = 256 * 1024 * 1024  # largest file one git process may write (index-pack's .idx)
GIT_LIMITS = childproc.ChildLimits(memory_bytes=GIT_MEMORY_BYTES, cpu_s=GIT_CPU_S, file_bytes=GIT_FILE_BYTES)


def _git_args(git: str, git_dir: str, scratch: str, *command: str) -> list[str]:
    return [git, "--no-replace-objects", "--no-optional-locks", "--git-dir", git_dir,
            *git_config_args(os.path.join(scratch, "hooks")), *command]


def _git_popen_kwargs(git: str, scratch: str) -> dict[str, Any]:
    """How every git child starts (``childproc.popen_kwargs``): cwd an empty folder of ours, the scratch environment,
    no inherited descriptors, a new session, and on POSIX hard memory, CPU and file-size limits (a hostile pack can't
    exhaust the grader)."""
    return childproc.popen_kwargs(cwd=scratch, env=git_env(os.path.join(scratch, "home"),
                                                           os.path.join(scratch, "empty.config"), git),
                                  limits=GIT_LIMITS)


def _index_pack(git: str, git_dir: str, scratch: str, pack: str, deadline: Deadline) -> None:
    """Build the ``.idx`` for a copied ``.pack`` ourselves (the agent's own index is never used: it could hide an
    object or point an id at the wrong one). ``git index-pack`` also checks the pack's checksum and every object's
    id. A pack it refuses is ``bad_object``; one still running at the repository's deadline is killed
    (``timed_out``)."""
    deadline.check()
    done = childproc.run(_git_args(git, git_dir, scratch, "index-pack", pack), cwd=scratch,
                         env=git_env(os.path.join(scratch, "home"), os.path.join(scratch, "empty.config"), git),
                         limits=GIT_LIMITS, timeout_s=max(deadline.left(), 0.01))
    if done.timed_out:  # run() has killed git's group and reaped git
        raise RepoProblem(TIMED_OUT, f"{os.path.basename(pack)}: index-pack still running at the deadline")
    if done.returncode != 0 or not os.path.isfile(pack[:-len(".pack")] + ".idx"):
        raise RepoProblem(BAD_OBJECT, f"{os.path.basename(pack)}: git refused the pack")


class _CatFile:
    """One ``git cat-file --batch-command`` process. Every request is cut at ``timeout_s`` or the repository's
    deadline, whichever comes first; past either, the process is killed."""

    def __init__(self, git: str, git_dir: str, scratch: str, timeout_s: float, deadline: Deadline) -> None:
        self.timeout_s = timeout_s
        self.deadline = deadline
        self.dead = False
        self._lock = threading.Lock()
        self._busy = False
        self.proc = subprocess.Popen(_git_args(git, git_dir, scratch, "cat-file", "--batch-command"),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     **_git_popen_kwargs(git, scratch))
        childproc.register(self.proc.pid)  # spared by the sweep of any other child while it runs

    @property
    def budget_left(self) -> float:
        """Seconds left before the repository's deadline."""
        return self.deadline.left()

    def _kill(self) -> None:
        self.dead = True
        childproc.kill(self.proc)

    def _deadline(self) -> None:
        with self._lock:
            if self._busy:  # never kill a process whose request already finished
                self._kill()

    def request(self, command: str, oid: str, body_limit: int | None) -> tuple[str, int, bytes | None]:
        """(type, size, body or None). ``info`` when ``body_limit`` is None, else ``contents`` (size checked first
        by the caller). Raises ``RepoProblem``."""
        if self.dead:
            raise RepoProblem(GIT_FAILED, "git is no longer running")
        left = self.deadline.left()
        if left <= 0:
            self._kill()
            self.deadline.check()
        by_deadline = left < self.timeout_s
        timer = threading.Timer(min(self.timeout_s, left), self._deadline)
        timer.daemon = True
        with self._lock:
            self._busy = True
        timer.start()
        try:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(f"{command} {oid}\n".encode("ascii"))
            self.proc.stdin.flush()
            header = self.proc.stdout.readline(_HEADER_MAX)
            parts = header.rstrip(b"\n").decode("ascii", "replace").split(" ")
            if not header.endswith(b"\n") or not parts or parts[0] != oid:
                raise RepoProblem(GIT_FAILED, f"{command} {oid}: no answer")
            if parts[1:] == ["missing"]:
                raise RepoProblem(MISSING_OBJECT, oid)
            if len(parts) != 3 or not parts[2].isdigit():
                raise RepoProblem(GIT_FAILED, f"{command} {oid}: unexpected answer")
            kind, size = parts[1], int(parts[2])
            if body_limit is None:
                return kind, size, None
            if size > body_limit:  # the caller asked for info first; this is a second guard
                raise RepoProblem(GIT_FAILED, f"{oid}: larger than requested")
            body = self.proc.stdout.read(size + 1)
            if len(body) != size + 1 or not body.endswith(b"\n"):
                raise RepoProblem(GIT_FAILED, f"{oid}: short read")
            return kind, size, body[:-1]
        except (OSError, ValueError) as exc:
            self._kill()
            if by_deadline:
                self.deadline.check()
            raise RepoProblem(GIT_FAILED, f"{command} {oid}: {type(exc).__name__}") from None
        except RepoProblem as exc:
            if exc.reason == GIT_FAILED:
                self._kill()
                if by_deadline:
                    self.deadline.check()  # killed by the repository's deadline: say so
            raise
        finally:
            with self._lock:
                self._busy = False
            timer.cancel()

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            childproc.kill(self.proc)
            self.proc.wait()
        if self.proc.stdout is not None:
            self.proc.stdout.close()
        childproc.unregister(self.proc.pid)
        childproc.sweep()  # in the grader container: nothing git started outlives the repository


# -- reading the snapshot ----------------------------------------------------------------------------------------


_LOOSE_DIR_RE = re.compile(r"[0-9a-f]{2}")
_LOOSE_NAME_RE = re.compile(r"[0-9a-f]{38}")
_PACK_RE = re.compile(r"pack-([0-9a-f]{40})\.(pack|idx)")


def check_ref_name(name: str) -> bool:
    """True for a ``refs/heads/...`` / ``refs/tags/...`` name that ``git check-ref-format`` accepts (``fix#1`` and
    ``über`` are fine): no control character, space or ``~ ^ : ? * [`` or a backslash, no ``..`` or ``@{``, no empty component,
    no component starting with ``.`` or ending with ``.lock``, not ending with ``.``. Also: valid UTF-8 (no lone
    surrogates, so it is JSON-safe) and at most ``MAX_REF_LEN`` characters."""
    if not name.startswith(REF_PREFIXES) or len(name) > MAX_REF_LEN or ".." in name or "@{" in name:
        return False
    if REF_BAD_CHAR_RE.search(name) or name.endswith(".") or any(0xD800 <= ord(c) <= 0xDFFF for c in name):
        return False
    parts = name.split("/")[2:]
    return bool(parts) and all(p and not p.startswith(".") and not p.endswith(".lock") for p in parts)


def _in_copied_set(sub: str) -> bool:
    """Whether a path relative to the git dir is (or holds) something the reader copies or parses."""
    if sub in ("", "HEAD", "packed-refs", "refs", "refs/heads", "refs/tags", "objects", "objects/pack"):
        return True
    if sub.startswith(("refs/heads/", "refs/tags/")):
        return True
    parts = sub.split("/")
    if parts[0] != "objects" or len(parts) > 3:
        return False
    if len(parts) == 2:
        return bool(_LOOSE_DIR_RE.fullmatch(parts[1]))
    if parts[1] == "pack":
        return bool(_PACK_RE.fullmatch(parts[2]))
    return bool(_LOOSE_DIR_RE.fullmatch(parts[1]) and _LOOSE_NAME_RE.fullmatch(parts[2]))


def _load_manifest(files_dir: str) -> dict[str, Any] | None:
    if os.path.basename(os.path.normpath(files_dir)) != FILES_DIR:
        return None
    path = os.path.join(os.path.dirname(os.path.normpath(files_dir)), MANIFEST_NAME)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else None


def _check_manifest(manifest: dict[str, Any], rel: str) -> None:
    """Raise ``RepoProblem`` for what the snapshot saw but did not copy: links and special files in the copied set,
    caps or read errors under the repository."""
    prefix = "" if rel == "." else rel + "/"

    def sub_of(key: str) -> str | None:
        if rel == "." or key == rel:
            return "" if key == rel else key
        return key[len(prefix):] if key.startswith(prefix) else None

    entries = manifest.get("entries") or {}
    if rel != "." and rel not in entries:
        raise RepoProblem(MISSING, rel)
    for key, entry in sorted(entries.items()):
        sub = sub_of(key)
        if sub is None or not _in_copied_set(sub):
            continue
        kind = entry.get("type") if isinstance(entry, dict) else None
        if sub == "" and kind == "file":
            raise RepoProblem(NOT_A_DIRECTORY, rel)
        if kind not in ("file", "dir"):
            raise RepoProblem(SPECIAL_FILE, f"{key} ({kind})")
    hits = manifest.get("caps_hit") or []
    if any(isinstance(h, dict) and h.get("cap") == "caps_hit_truncated" for h in hits):
        raise RepoProblem(SNAPSHOT_INCOMPLETE, "the snapshot's cap list was truncated")
    for hit in hits:
        path = hit.get("path") if isinstance(hit, dict) else None
        if isinstance(path, str) and (path in (".", rel) or rel == "." or path.startswith(prefix)):
            raise RepoProblem(SNAPSHOT_INCOMPLETE, f"{path} ({hit.get('cap')})")


class _Walker:
    """Reads the snapshot's repository files: lstat-checked, ``O_NOFOLLOW``, capped."""

    def __init__(self, root: str, caps: SnapshotCaps, deadline: Deadline | None = None) -> None:
        self.root = root
        self.caps = caps
        self.deadline = deadline or Deadline(DEFAULT_BUDGET_S)
        self.count = 0
        self.total = 0

    def kind(self, sub: str) -> str | None:
        try:
            return entry_type(os.lstat(os.path.join(self.root, sub)))
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise RepoProblem(SNAPSHOT_INCOMPLETE, f"{sub}: {type(exc).__name__}") from None

    def expect(self, sub: str, kinds: tuple[str, ...]) -> str | None:
        kind = self.kind(sub)
        if kind is not None and kind not in kinds:
            raise RepoProblem(SPECIAL_FILE, f"{sub} ({kind})")
        return kind

    def listdir(self, sub: str) -> list[str]:
        self.deadline.check()
        try:
            names = sorted(os.listdir(os.path.join(self.root, sub)))
        except OSError as exc:
            raise RepoProblem(SNAPSHOT_INCOMPLETE, f"{sub}: {type(exc).__name__}") from None
        self.count += len(names)
        if self.count > self.caps.max_files:
            raise RepoProblem(TOO_LARGE, "too many files")
        return names

    def read(self, sub: str, limit: int | None = None) -> bytes:
        """A regular file's bytes (never through a link), counted against the caps."""
        self.deadline.check()
        limit = self.caps.max_file_bytes if limit is None else min(limit, self.caps.max_file_bytes)
        path = os.path.join(self.root, sub)
        try:
            before = os.lstat(path)
            if entry_type(before) != "file":
                raise RepoProblem(SPECIAL_FILE, f"{sub} ({entry_type(before)})")
            fd = os.open(path, O_FILE)
        except OSError as exc:
            raise RepoProblem(SNAPSHOT_INCOMPLETE, f"{sub}: {type(exc).__name__}") from None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or (os.name != "nt" and (st.st_ino, st.st_dev) != (before.st_ino,
                                                                                                before.st_dev)):
                raise RepoProblem(SPECIAL_FILE, f"{sub} (changed)")
            chunks, size = [], 0
            while True:
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise RepoProblem(TOO_LARGE, sub)
                chunks.append(chunk)
        finally:
            os.close(fd)
        self.total += size
        if self.total > self.caps.max_total_bytes:
            raise RepoProblem(TOO_LARGE, "repository larger than the total cap")
        return b"".join(chunks)


def _parse_head(raw: bytes) -> tuple[str | None, str | None]:
    """(symbolic ref, detached oid)."""
    text = raw.decode("ascii", "replace")
    if text.endswith("\n"):
        text = text[:-1]
    if text.startswith("ref: "):
        target = text[5:]
        if target.startswith("refs/heads/") and check_ref_name(target):
            return target, None
    elif OID_RE.fullmatch(text):
        return None, text
    raise RepoProblem(BAD_HEAD, "HEAD is neither a branch reference nor an object id")


def _parse_packed_refs(raw: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    lines = raw.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    last_was_ref = False
    for i, line in enumerate(lines):
        text = line.decode("utf-8", "replace")  # a name that is not UTF-8 holds U+FFFD and is refused below
        if i == 0 and text.startswith("# pack-refs with:"):
            continue
        if text.startswith("^") and OID_RE.fullmatch(text[1:]) and last_was_ref:
            last_was_ref = False  # a peeled value: we peel (and verify) tags ourselves
            continue
        oid, space, name = text.partition(" ")
        if not space or not OID_RE.fullmatch(oid) or not name.startswith("refs/") or "\ufffd" in name:
            raise RepoProblem(BAD_PACKED_REFS, f"line {i + 1}")
        if name in out:
            raise RepoProblem(BAD_PACKED_REFS, f"line {i + 1}: duplicate")
        last_was_ref = True
        if not name.startswith(REF_PREFIXES):
            out[name] = ""  # ignored (refs/replace/, refs/remotes/ ...), kept only for the duplicate check
            continue
        if not check_ref_name(name):
            raise RepoProblem(BAD_REF, f"packed-refs line {i + 1}")
        out[name] = oid
    return {k: v for k, v in out.items() if v}


def _walk_refs(w: _Walker, sub: str, depth: int, out: dict[str, str]) -> None:
    if depth > 32:
        raise RepoProblem(TOO_DEEP, sub)
    for name in w.listdir(sub):
        child = f"{sub}/{name}"
        kind = w.expect(child, ("file", "dir"))
        if kind == "dir":
            _walk_refs(w, child, depth + 1, out)
            continue
        if name.endswith(".lock"):
            continue  # git's lock file (an interrupted git command): git itself ignores it when listing refs
        if not check_ref_name(child):
            raise RepoProblem(BAD_REF, repr(child))
        raw = w.read(child, MAX_SMALL_FILE)
        text = raw.decode("ascii", "replace")
        if text.endswith("\n"):
            text = text[:-1]
        if not OID_RE.fullmatch(text):
            raise RepoProblem(BAD_REF, f"{child}: not an object id")
        out[child] = text


def _copy_objects(w: _Walker, dest: str) -> list[str]:
    """Copy loose objects and ``.pack`` files into ``dest``; returns the copied packs' paths."""
    objects = os.path.join(dest, "objects")
    os.makedirs(os.path.join(objects, "pack"))
    packs: list[str] = []
    if w.expect("objects", ("dir",)) is None:
        return packs
    for name in w.listdir("objects"):
        sub = f"objects/{name}"
        if _LOOSE_DIR_RE.fullmatch(name):
            if w.expect(sub, ("dir",)) is None:
                continue
            for leaf in w.listdir(sub):
                if not _LOOSE_NAME_RE.fullmatch(leaf):
                    continue  # git's temporary files and the like: never copied
                data = w.read(f"{sub}/{leaf}")
                os.makedirs(os.path.join(objects, name), exist_ok=True)
                with open(os.path.join(objects, name, leaf), "wb") as f:
                    f.write(data)
        elif name == "pack" and w.expect(sub, ("dir",)) == "dir":
            for leaf in w.listdir(sub):
                m = _PACK_RE.fullmatch(leaf)
                if not m or m.group(2) != "pack":
                    continue  # the agent's .idx (and .rev, .bitmap, .keep, .promisor ...) is never copied
                if len(packs) >= MAX_PACKS:
                    raise RepoProblem(TOO_LARGE, f"more than {MAX_PACKS} packs")
                data = w.read(f"{sub}/{leaf}")
                # Header: "PACK", version 2 or 3, object count; each object takes at least 2 bytes, so a count the
                # file can't hold is refused before git allocates for it.
                if (len(data) < 32 or data[:4] != b"PACK" or int.from_bytes(data[4:8], "big") not in (2, 3)
                        or int.from_bytes(data[8:12], "big") > (len(data) - 32) // 2):
                    raise RepoProblem(BAD_OBJECT, f"{sub}/{leaf}: not a valid pack")
                with open(os.path.join(objects, "pack", leaf), "wb") as f:
                    f.write(data)
                packs.append(os.path.join(objects, "pack", leaf))
        # anything else under objects/ (info/, multi-pack-index, commit-graph ...) is never copied
    return packs


def open_repo(snapshot_files_dir: str | os.PathLike[str], rel: str = ".git", *, caps: SnapshotCaps | None = None,
              manifest: dict[str, Any] | None = None, work_dir: str | None = None,
              timeout_s: float = DEFAULT_TIMEOUT_S, budget_s: float = DEFAULT_BUDGET_S) -> Repo | RepoProblem:
    """Open the repository at ``rel`` (``"."`` for a bare repository at the root) inside a snapshot's ``files/``.

    ``manifest``: the snapshot's manifest; by default ``manifest.json`` next to ``files/`` when there is one.
    ``work_dir``: where the clean copy goes (default: the system temp folder); never inside the snapshot.
    ``timeout_s``: one ``cat-file`` request. ``budget_s``: the repository's one wall-clock deadline, starting now and
    covering this call and every later ``Repo`` method (``timed_out`` past it); keep it below the grader's own
    remaining time.
    Returns a ``Repo`` (close it, or use it as a context manager) or a ``RepoProblem``. Raises ``GitNotFound``.
    """
    deadline = Deadline(budget_s)
    files_dir = os.path.abspath(os.fspath(snapshot_files_dir))
    caps = caps or DEFAULT_CAPS
    if rel != "." and (not rel or rel.startswith("/") or "\\" in rel or ":" in rel or any(
            p in ("", ".", "..") for p in rel.split("/"))):
        raise ValueError(f"rel must be a relative path inside the snapshot, got {rel!r}")
    git = find_git()
    try:
        try:
            if manifest is None:
                manifest = _load_manifest(files_dir)
            if manifest is not None:
                _check_manifest(manifest, rel)
        except (ValueError, TypeError, AttributeError, OSError) as exc:  # a manifest that doesn't parse
            raise RepoProblem(SNAPSHOT_INCOMPLETE, f"manifest: {type(exc).__name__}") from None
        root = files_dir if rel == "." else os.path.join(files_dir, *rel.split("/"))
        w = _Walker(root, caps, deadline)
        try:
            kind = entry_type(os.lstat(root))
        except FileNotFoundError:
            return RepoProblem(MISSING, rel)
        if kind == "file":
            return RepoProblem(NOT_A_DIRECTORY, rel)
        if kind != "dir":
            return RepoProblem(SPECIAL_FILE, f"{rel} ({kind})")
        if w.expect("HEAD", ("file",)) is None:
            return RepoProblem(BAD_HEAD, "no HEAD")
        head_ref, head_oid = _parse_head(w.read("HEAD", MAX_SMALL_FILE))
        refs: dict[str, str] = {}
        if w.expect("packed-refs", ("file",)) == "file":
            refs.update(_parse_packed_refs(w.read("packed-refs")))
        if w.expect("refs", ("dir",)) == "dir":
            names = w.listdir("refs")
            for top in ("heads", "tags"):
                if top in names and w.expect(f"refs/{top}", ("dir",)) == "dir":
                    _walk_refs(w, f"refs/{top}", 1, refs)  # loose refs win over packed ones
        try:
            scratch = tempfile.mkdtemp(prefix="statebench-git-", dir=work_dir)
        except OSError as exc:
            if work_dir is not None and not os.path.isdir(work_dir):
                raise  # the caller's mistake, not the repository's
            raise RepoProblem(TOO_LARGE, f"temp space ({type(exc).__name__})") from None
    except RepoProblem as problem:
        return problem
    try:
        git_dir = os.path.join(scratch, "repo.git")
        try:
            for d in ("home", "hooks", os.path.join("repo.git", "refs", "heads"),
                      os.path.join("repo.git", "refs", "tags")):
                os.makedirs(os.path.join(scratch, d))
            with open(os.path.join(scratch, "empty.config"), "wb"):
                pass
            with open(os.path.join(git_dir, "HEAD"), "wb") as f:
                f.write(b"ref: refs/heads/main\n")
            with open(os.path.join(git_dir, "config"), "w", encoding="ascii", newline="\n") as f:
                f.write(_MINIMAL_CONFIG)
            packs = _copy_objects(w, git_dir)
        except OSError as exc:  # the temp folder is full (ENOSPC, a quota): the repository is too big to copy
            raise RepoProblem(TOO_LARGE, f"temp space ({type(exc).__name__})") from None
        for pack in packs:
            _index_pack(git, git_dir, scratch, pack, deadline)
        deadline.check()
        cat = _CatFile(git, git_dir, scratch, timeout_s, deadline)
    except RepoProblem as problem:
        childproc.rmtree(scratch)
        return problem
    except BaseException:
        childproc.rmtree(scratch)
        raise
    return Repo(cat, scratch, head_ref, head_oid, dict(sorted(refs.items())), caps, deadline)


class Repo:
    """A repository read from a snapshot. Every method returns JSON-safe data or raises ``RepoProblem``."""

    def __init__(self, cat: _CatFile, scratch: str, head_ref: str | None, head_oid: str | None,
                 refs: dict[str, str], caps: SnapshotCaps, deadline: Deadline | None = None) -> None:
        self._cat = cat
        self._scratch = scratch
        self._head_ref = head_ref
        self._head_oid = head_oid
        self._refs = refs
        self.caps = caps
        self.deadline = deadline or cat.deadline
        self._cache: dict[str, tuple[str, bytes]] = {}
        self._cache_bytes = 0
        self._commits: dict[str, Commit] = {}  # parsed commits (each parsed once)
        self._commits_bytes = 0
        self.closed = False

    # -- lifecycle
    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._cat.close()
        finally:
            childproc.rmtree(self._scratch)

    def __enter__(self) -> Repo:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # a forgotten close still removes the copy
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # -- objects
    def _read(self, oid: str, want: str | tuple[str, ...], limit: int) -> tuple[str, bytes]:
        """(type, body) of a verified object. The body of an unwanted type is still read and verified (a forged
        object must never pass as "not a commit"), under the snapshot's file cap."""
        if self.closed:
            raise RepoProblem(GIT_FAILED, "repository closed")
        self.deadline.check()
        if not isinstance(oid, str) or not OID_RE.fullmatch(oid):
            raise RepoProblem(BAD_OBJECT, f"not an object id: {oid!r}")
        wants = (want,) if isinstance(want, str) else want
        cached = self._cache.get(oid)
        if cached is None:
            kind, size, _ = self._cat.request("info", oid, None)
            if kind not in ("commit", "tree", "blob", "tag"):
                raise RepoProblem(BAD_OBJECT, f"{oid}: unknown type")
            if size > (limit if kind in wants else self.caps.max_file_bytes):
                raise RepoProblem(TOO_LARGE, f"{oid}: {size} bytes")
            _, _, body = self._cat.request("contents", oid, size)
            assert body is not None
            if object_oid(kind, body) != oid:
                raise RepoProblem(BAD_OBJECT, f"{oid}: content does not match its id")
            cached = (kind, body)
            if kind != "blob" and self._cache_bytes + len(body) <= CACHE_BYTES:
                self._cache[oid] = cached
                self._cache_bytes += len(body)
        elif cached[0] in wants and len(cached[1]) > limit:
            raise RepoProblem(TOO_LARGE, f"{oid}: {len(cached[1])} bytes")
        return cached

    def _typed(self, oid: str, kind: str, limit: int) -> bytes:
        got, body = self._read(oid, kind, limit)
        if got != kind:
            raise RepoProblem(BAD_OBJECT, f"{oid}: a {got}, expected a {kind}")
        return body

    def object_type(self, oid: str) -> str | None:
        """``commit``, ``tree``, ``blob`` or ``tag`` (verified: the object is read and hashed); None if it is not
        there."""
        try:
            return self._read(oid, (), self.caps.max_file_bytes)[0]
        except RepoProblem as exc:
            if exc.reason == MISSING_OBJECT:
                return None
            raise

    def commit(self, oid: str) -> Commit:
        found = self._commits.get(oid)
        if found is not None:
            return found
        body = self._typed(oid, "commit", MAX_COMMIT_BYTES)
        parsed = parse_commit(oid, body)
        # Python's size, not the body's: the message string (a 4-byte UTF-8 character is 4 bytes in a str too), plus
        # a flat cost for the Commit, its two Signatures and their strings (measured ~700 B) and each parent id.
        size = len(body) + sys.getsizeof(parsed.message) + COMMIT_OVERHEAD + PARENT_OVERHEAD * len(parsed.parents)
        if self._commits_bytes + size <= CACHE_BYTES:
            self._commits[oid] = parsed
            self._commits_bytes += size
        return parsed

    def _blob_size(self, oid: str) -> int:
        """A blob's size from git's ``info`` answer, without reading the body. Unverified: use it only to rule a match
        out. Not a blob: ``bad_object``."""
        cached = self._cache.get(oid)
        if cached is not None:
            kind, size = cached[0], len(cached[1])
        else:
            if self.closed:
                raise RepoProblem(GIT_FAILED, "repository closed")
            self.deadline.check()
            if not isinstance(oid, str) or not OID_RE.fullmatch(oid):
                raise RepoProblem(BAD_OBJECT, f"not an object id: {oid!r}")
            kind, size, _ = self._cat.request("info", oid, None)
        if kind != "blob":
            raise RepoProblem(BAD_OBJECT, f"{oid}: a {kind}, expected a blob")
        return size

    def blob(self, oid: str, max_bytes: int) -> bytes:
        """The blob's bytes; ``too_large`` past ``max_bytes`` (checked before git inflates it)."""
        return self._typed(oid, "blob", min(max_bytes, self.caps.max_file_bytes))

    def peel(self, oid: str) -> str | None:
        """The commit an object id leads to through annotated tags; None if it leads to a tree or blob."""
        for _ in range(MAX_PEEL):
            kind, body = self._read(oid, ("commit", "tag"), MAX_COMMIT_BYTES)
            if kind == "commit":
                return oid
            if kind != "tag":
                return None
            oid, _ = _parse_tag_target(oid, body)
        raise RepoProblem(BAD_OBJECT, "tag chain too long")

    # -- refs
    def head(self) -> Head:
        if self._head_ref is None:
            oid = self.peel(self._head_oid) if self._head_oid else None
            if oid is None:
                raise RepoProblem(BAD_HEAD, "a detached HEAD that names no commit")
            return Head(None, oid)
        oid = self._refs.get(self._head_ref)
        return Head(self._head_ref, self.peel(oid) if oid else None)

    def refs(self) -> dict[str, str]:
        """``{"refs/heads/main": oid, "refs/tags/v1": oid}``: branches and tags only, unpeeled (an annotated tag
        names its tag object)."""
        return dict(self._refs)

    def resolve(self, name: str) -> str | None:
        """The commit ``name`` leads to, or None: ``HEAD``, a full ref (``refs/heads/x``), a short branch or tag name
        (``ambiguous_ref`` if both exist and differ), or a full object id."""
        if name == "HEAD":
            return self.head().oid
        if OID_RE.fullmatch(name):
            return self.peel(name) if self.object_type(name) is not None else None
        if name.startswith("refs/"):
            oid = self._refs.get(name)
            return self.peel(oid) if oid else None
        found = {self._refs[p + name] for p in REF_PREFIXES if p + name in self._refs}
        if len(found) > 1:
            raise RepoProblem(AMBIGUOUS_REF, name)
        return self.peel(found.pop()) if found else None

    def _commit_of(self, name: str) -> str:
        oid = self.resolve(name)
        if oid is None:
            raise RepoProblem(MISSING_OBJECT, f"{name!r} names no commit")
        return oid

    # -- history (computed here from verified commits; git's own walk is never trusted)
    # Every walk checks the repository's deadline at each step (through ``commit``/``_read``, and directly).
    def _ancestors(self, start: str, limit: int, stop: set[str] | frozenset[str] = frozenset()) -> set[str]:
        """``start`` and every commit reachable from it, not entering ``stop``; ``too_many_commits`` past ``limit``."""
        if start in stop:
            return set()
        seen = {start}
        todo = [start]
        while todo:
            self.deadline.check()
            for p in self.commit(todo.pop()).parents:
                if p not in seen and p not in stop:
                    seen.add(p)
                    if len(seen) > limit:
                        raise RepoProblem(TOO_MANY_COMMITS, f"more than {limit}")
                    todo.append(p)
        return seen

    def is_ancestor(self, a: str, b: str, limit: int = DEFAULT_WALK_LIMIT) -> bool:
        """Whether commit ``a`` is ``b`` or reachable from ``b`` through parents (names or ids)."""
        a, b = self._commit_of(a), self._commit_of(b)
        seen = {b}
        todo = [b]
        while todo:
            self.deadline.check()
            oid = todo.pop()
            if oid == a:
                return True
            for p in self.commit(oid).parents:
                if p not in seen:
                    seen.add(p)
                    if len(seen) > limit:
                        raise RepoProblem(TOO_MANY_COMMITS, f"more than {limit}")
                    todo.append(p)
        return False

    def _by_time(self, start: str, limit: int, skip: set[str] | frozenset[str] = frozenset()) -> list[str]:
        out: list[str] = []
        if start in skip:
            return out
        seen = {start}
        counter = 0
        heap = [(-self.commit(start).committer.time, counter, start)]
        while heap:
            self.deadline.check()
            _, _, oid = heapq.heappop(heap)
            out.append(oid)
            if len(out) > limit:
                raise RepoProblem(TOO_MANY_COMMITS, f"more than {limit}")
            for p in self.commit(oid).parents:
                if p not in seen and p not in skip:
                    seen.add(p)
                    if len(seen) > limit:
                        raise RepoProblem(TOO_MANY_COMMITS, f"more than {limit}")
                    counter += 1
                    heapq.heappush(heap, (-self.commit(p).committer.time, counter, p))
        return out

    def rev_list(self, tip: str, limit: int) -> list[str]:
        """Every commit reachable from ``tip`` (``tip`` included). Order: newest committer time first; among equal
        times, the order the walk found them (parents in header order, breadth before depth). This is close to, but
        not promised to equal, ``git rev-list --date-order``; compare as a set or by membership when the order of
        equal-time commits matters. More than ``limit`` commits is ``too_many_commits`` (never a silently cut
        list)."""
        return self._by_time(self._commit_of(tip), limit)

    def commits_between(self, new: str, old: str | None, limit: int = DEFAULT_WALK_LIMIT) -> list[str]:
        """The commits reachable from ``new`` but not from ``old`` (``git rev-list old..new``), in ``rev_list``
        order; ``old=None`` means every commit reachable from ``new``. Empty when ``new`` is reachable from ``old``.
        ``limit`` bounds both walks."""
        new_oid = self._commit_of(new)
        exclude = self._ancestors(self._commit_of(old), limit) if old is not None else set()
        return self._by_time(new_oid, limit, exclude)

    def merge_bases(self, a: str, b: str, limit: int = DEFAULT_WALK_LIMIT) -> list[str]:
        """Every best common ancestor of ``a`` and ``b`` (``git merge-base --all``): common ancestors that are not
        an ancestor of another common ancestor. Sorted newest committer time first, then by id. Empty: unrelated
        histories."""
        a_oid, b_oid = self._commit_of(a), self._commit_of(b)
        common = self._ancestors(a_oid, limit) & self._ancestors(b_oid, limit)
        if not common:
            return []
        below: set[str] = set()  # proper ancestors of some common ancestor
        todo = [p for c in common for p in self.commit(c).parents]
        while todo:
            self.deadline.check()
            oid = todo.pop()
            if oid in below:
                continue
            below.add(oid)
            todo.extend(self.commit(oid).parents)
        best = common - below
        return sorted(best, key=lambda o: (-self.commit(o).committer.time, o))

    def merge_base(self, a: str, b: str, limit: int = DEFAULT_WALK_LIMIT) -> str | None:
        """The best common ancestor of ``a`` and ``b``, or None for unrelated histories. With several (criss-cross
        merges) the first of ``merge_bases``: newest committer time, then smallest id; git may pick another one
        there, so a grader that cares should use ``merge_bases``."""
        found = self.merge_bases(a, b, limit)
        return found[0] if found else None

    # -- trees
    def tree_files(self, tree: str) -> dict[str, tuple[str, str]]:
        """``{path: (mode, oid)}`` for every non-folder entry under ``tree`` (blobs, links ``120000``, submodule
        commits ``160000``), paths joined with ``/``. Deeper than ``caps.max_depth`` is ``too_deep``; more than
        ``caps.max_files`` entries is ``too_large``. ``tree`` may also be a commit (its tree is used)."""
        out: dict[str, tuple[str, str]] = {}
        count = path_bytes = 0  # paths are built per visit: a subtree listed K times costs K times its paths
        stack = [("", self._tree_of(tree), 1)]
        while stack:
            self.deadline.check()
            prefix, oid, depth = stack.pop()
            if depth > self.caps.max_depth:
                raise RepoProblem(TOO_DEEP, prefix.rstrip("/"))
            for mode, name, child in parse_tree(oid, self._typed(oid, "tree", self.caps.max_file_bytes),
                                                max(self.caps.max_files - count, 0), self.deadline):
                count += 1
                path_bytes += len(prefix) + len(name) + 1
                if count > self.caps.max_files:
                    raise RepoProblem(TOO_LARGE, "too many tree entries")
                if path_bytes > MAX_PATH_BYTES:
                    raise RepoProblem(TOO_LARGE, "tree paths too long in total")
                if mode == "40000":
                    stack.append((f"{prefix}{name}/", child, depth + 1))
                else:
                    out[prefix + name] = (mode, child)
        return dict(sorted(out.items()))

    def _tree_of(self, oid: str) -> str:
        """``oid`` itself for a tree; the tree of a commit (or of an annotated tag of one)."""
        kind, _ = self._read(oid, ("tree", "commit", "tag"), self.caps.max_file_bytes)
        if kind == "tree":
            return oid
        commit = self.peel(oid)
        if commit is None:
            raise RepoProblem(BAD_OBJECT, f"{oid}: not a tree or commit")
        return self.commit(commit).tree

    def diff_trees(self, old: str | None, new: str | None) -> dict[str, tuple[tuple[str, str] | None,
                                                                             tuple[str, str] | None]]:
        """``{path: (old (mode, oid) or None, new (mode, oid) or None)}`` for every non-folder path that differs
        between two trees (or commits); None for an empty tree. Equal subtrees are skipped without being read.
        A path that is a file on one side and a folder on the other shows the file and each file under the folder.
        Bounded like ``tree_files`` (depth, entry count, deadline)."""
        out: dict[str, tuple[tuple[str, str] | None, tuple[str, str] | None]] = {}
        count = path_bytes = 0
        stack: list[tuple[str, str | None, str | None, int]] = [
            ("", self._tree_of(old) if old else None, self._tree_of(new) if new else None, 1)]
        while stack:
            self.deadline.check()
            prefix, a, b, depth = stack.pop()
            if a == b:
                continue
            if depth > self.caps.max_depth:
                raise RepoProblem(TOO_DEEP, prefix.rstrip("/"))
            room = max(self.caps.max_files - count, 0)  # each side alone past it means the union is past it too
            left = {n: (m, o) for m, n, o in parse_tree(a, self._typed(a, "tree", self.caps.max_file_bytes), room,
                                                        self.deadline)} if a else {}
            right = {n: (m, o) for m, n, o in parse_tree(b, self._typed(b, "tree", self.caps.max_file_bytes), room,
                                                         self.deadline)} if b else {}
            for name in set(left) | set(right):
                count += 1
                path_bytes += len(prefix) + len(name) + 1
                if count > self.caps.max_files:
                    raise RepoProblem(TOO_LARGE, "too many tree entries")
                if path_bytes > MAX_PATH_BYTES:
                    raise RepoProblem(TOO_LARGE, "tree paths too long in total")
                x, y = left.get(name), right.get(name)
                if x == y:
                    continue
                x_dir = x is not None and x[0] == "40000"
                y_dir = y is not None and y[0] == "40000"
                if x_dir or y_dir:
                    stack.append((f"{prefix}{name}/", x[1] if x_dir else None, y[1] if y_dir else None, depth + 1))
                if not x_dir and not y_dir:
                    out[prefix + name] = (x, y)
                elif not x_dir and x is not None:
                    out[prefix + name] = (x, None)
                elif not y_dir and y is not None:
                    out[prefix + name] = (None, y)
        return dict(sorted(out.items()))

    def changed_paths(self, commit: str) -> list[str]:
        """The paths ``commit`` adds, deletes or changes (content or mode) against its first parent (against an
        empty tree for a root commit), sorted. Like ``git diff-tree -r --no-renames <first parent> <commit>``."""
        c = self.commit(self._commit_of(commit))
        parent = self.commit(c.parents[0]).tree if c.parents else None
        return list(self.diff_trees(parent, c.tree))

    # -- the work tree (from the snapshot's manifest; nothing is read from the workspace)
    def worktree_diff(self, snapshot_files_dir: str | os.PathLike[str], tree: str, *, root: str = ".",
                      manifest: dict[str, Any] | None = None, modes: bool = False) -> dict[str, list[str]]:
        """How the snapshot's files under ``root`` differ from ``tree`` (a tree or commit id, or a name):
        ``{"missing": [...], "modified": [...], "extra": [...]}``, paths relative to ``root``, sorted.

        Read from the snapshot's manifest (``manifest.json`` next to ``files/`` by default): a file matches when its
        ``sha256`` and size equal the blob's, a link when its target equals the link blob. ``.git`` at ``root`` and
        folders are ignored (git tracks no empty folders); files inside a nested ``.git`` count as ``extra``, and so
        do files ``.gitignore`` would hide (ignore rules are not applied). A submodule entry (``160000``) needs a
        folder there and its contents are ignored. ``modes=True`` also compares the executable bit (meaningless for a snapshot taken
        on Windows). Line endings are compared as bytes. A snapshot that hit a cap under ``root`` is
        ``snapshot_incomplete`` (what was not copied can't be compared)."""
        if root != "." and (not root or root.startswith("/") or "\\" in root or ":" in root or any(
                p in ("", ".", "..") for p in root.split("/"))):
            raise ValueError(f"root must be a relative path inside the snapshot, got {root!r}")
        files_dir = os.path.abspath(os.fspath(snapshot_files_dir))
        if manifest is None:
            try:
                manifest = _load_manifest(files_dir)
            except (ValueError, OSError) as exc:
                raise RepoProblem(SNAPSHOT_INCOMPLETE, f"manifest: {type(exc).__name__}") from None
        if not isinstance(manifest, dict) or not isinstance(manifest.get("entries"), dict):
            raise RepoProblem(SNAPSHOT_INCOMPLETE, "no snapshot manifest")
        prefix = "" if root == "." else root + "/"
        hits = manifest.get("caps_hit") or []
        for hit in hits if isinstance(hits, list) else [{"cap": "unreadable"}]:
            path = hit.get("path") if isinstance(hit, dict) else None
            cap = hit.get("cap") if isinstance(hit, dict) else None
            if cap == "caps_hit_truncated" or not isinstance(path, str) or path in (".", root) or not prefix \
                    or path.startswith(prefix):
                raise RepoProblem(SNAPSHOT_INCOMPLETE, f"{path} ({cap})")
        expected = self.tree_files(self._resolve_tree(tree))
        have: dict[str, dict[str, Any]] = {}
        for key, entry in manifest["entries"].items():
            self.deadline.check()
            if not isinstance(key, str) or not isinstance(entry, dict) or not key.startswith(prefix):
                continue
            rel = key[len(prefix):]
            if not rel or rel == ".git" or rel.startswith(".git/"):
                continue  # only the repository's own .git at root; a nested repository's files are extra
            have[rel] = entry
        submodules = {p for p, (m, _) in expected.items() if m == "160000"}
        hashed: dict[str, tuple[int, str]] = {}  # blob id -> (size, sha256): each blob body is read at most once
        out: dict[str, list[str]] = {"missing": [], "modified": [], "extra": []}
        for path, (mode, oid) in expected.items():
            self.deadline.check()
            entry = have.get(path)
            kind = entry.get("type") if entry else None
            if entry is None:
                out["missing"].append(path)
            elif mode == "160000":
                if kind != "dir":
                    out["modified"].append(path)
            elif mode == "120000":
                target = self.blob(oid, MAX_SMALL_FILE)
                if kind != "symlink" or not isinstance(entry.get("target"), str) or \
                        entry["target"].encode("utf-8", "surrogateescape") != target:
                    out["modified"].append(path)
            else:
                if kind != "file" or entry.get("copied") is False or not isinstance(entry.get("sha256"), str):
                    out["modified"].append(path)
                    continue
                if oid not in hashed:
                    if entry.get("size") != self._blob_size(oid):  # no body read: many paths can share one big blob
                        out["modified"].append(path)
                        continue
                    data = self.blob(oid, self.caps.max_file_bytes)
                    hashed[oid] = (len(data), hashlib.sha256(data).hexdigest())
                if hashed[oid] != (entry.get("size"), entry["sha256"]):
                    out["modified"].append(path)
                elif modes and isinstance(entry.get("mode"), int) and \
                        bool(entry["mode"] & 0o111) != (mode == "100755"):
                    out["modified"].append(path)
        for path, entry in have.items():
            parts = path.split("/")
            if path in expected or entry.get("type") == "dir" or any(
                    "/".join(parts[:i]) in submodules for i in range(1, len(parts))):
                continue
            out["extra"].append(path)
        return {k: sorted(v) for k, v in out.items()}

    def worktree_matches(self, snapshot_files_dir: str | os.PathLike[str], tree: str, *, root: str = ".",
                         manifest: dict[str, Any] | None = None, modes: bool = False) -> bool:
        """Whether the snapshot's files under ``root`` are exactly ``tree``'s (``worktree_diff`` is all empty)."""
        diff = self.worktree_diff(snapshot_files_dir, tree, root=root, manifest=manifest, modes=modes)
        return not any(diff.values())

    def _resolve_tree(self, name: str) -> str:
        """A tree id, or the tree of what ``name`` resolves to (a commit id, ``HEAD``, a branch or tag)."""
        if OID_RE.fullmatch(name):
            return self._tree_of(name)
        return self.commit(self._commit_of(name)).tree
