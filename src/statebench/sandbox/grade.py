"""Grading in a fresh grader container (``docs/architecture.md``, "Sandbox (stage 2)" → "Grading"). Host only.

The path, end to end:

1. ``export_for_grading(runner)``: ``runner.export_tar("/workspace")``. The runner's sweeper kills every agent
   process first, so nothing the agent started can change the copy (a background writer is dead before ``tar``
   runs). The image's own ``tar`` streams the workspace out; the host keeps the bytes in memory and **never unpacks
   them**. ``ContainerDead``, ``ExportTooLarge``, ``ExportTimeout`` and ``ExportOOM`` are the agent's doing: they
   become an ``ExportFailure`` that ``failure_result`` turns into reward 0.0 with a named violation (``container_dead``,
   ``export_too_large``, ``export_timeout``, ``export_oom``), never a retry; any other export failure raises (it is
   not known to be the agent's doing). The agent container is then removed.
2. ``grade_archive_raw(archive, instance, images)``: a fresh container from the grader image, with the same hardening
   flags as the agent's (``hardened_run_args(..., wrapper_caps=False)``: no network, no capabilities, read-only root,
   caps on memory, pids and tmpfs), running as uid 1000 (not root), its own run label. Its stdin carries three framed
   blobs: the instance JSON, an optional tar of planted grading halves (``--tasks-dir``, the gate's broken graders;
   only ``__init__.py`` and ``grading.py`` per task, never a host half), and the workspace archive.
   ``UNPACK_SCRIPT`` (``python3 -I -S`` from ``/``) unpacks the archive into ``/workspace/<random>/ws`` inside the
   grader container with ``tarfile`` under the rules of ``safe_member`` (the ``data`` filter's rules, except that symlinks
   are kept verbatim, absolute or not, and never followed; FIFOs are made as FIFOs, devices skipped; nothing is written
   through a link or over an existing entry; at most ``MAX_PARTS`` levels deep; file and folder modes kept minus
   setuid/setgid/sticky, folder modes applied at the end), then runs ``python3 -I -m statebench.core.grade_cli`` from
   ``/`` with an empty environment, the instance on its stdin (never a file) and ``--sweep``, and passes its stdout
   through: one GradeResult line. The grader container runs **without** ``--init``: the unpack script is PID 1, makes
   itself non-dumpable before anything else (no same-uid process can open ``/proc/1/fd/1``, the container's stdout),
   reaps orphans, and on SIGTERM/SIGINT/SIGHUP kills everything and exits; the host's timeout path removes the
   container (SIGKILL) by its label.
3. The host adds one violation when the copy is incomplete (``export_incomplete``: files or folders the agent's uid
   could not read, or archive entries the unpacker refused), so hiding something from the export never helps.

``grade_in_container(runner, instance)`` does all three and returns the ``GradeResult``; ``grade_in_container_raw``
returns the printed line(s) too, for the gate's stability check. A grader that does not print exactly one result line
raises ``GradingError``: that is our bug or an infrastructure problem, not the agent's.
"""

from __future__ import annotations

import io
import json
import os
import re
import struct
import subprocess
import tarfile
import uuid
from dataclasses import dataclass, field

from statebench.core import childproc, registry
from statebench.core.types import GradeResult, Limits, TaskInstance, Violation
from statebench.runners.docker import (ContainerDead, DockerRunner, ExportOOM, ExportTimeout, ExportTooLarge,
                                       check_label, hardened_run_args, inode_memory_mb, tmpfs_total_mb)
from statebench.sandbox import CONTAINER_LABEL, RUN_LABEL
from statebench.sandbox.cleanup import remove_containers
from statebench.sandbox.docker_cli import DockerCLI, DockerError, default_cli
from statebench.sandbox.images import Images

GRADER_UID = 1000
GRADE_TIMEOUT_S = 180.0
EXPORT_TIMEOUT_S = 120.0
SNAPSHOT_ROOM_MB = 80  # the snapshot's copy (64 MiB total cap) plus the instance and the planted tasks
# On top of its tmpfs: the grader's own Python (256 MB) plus one git process of core.gitsafe (GIT_MEMORY_BYTES,
# 384 MiB, its address-space limit), so the OOM killer never picks the grader. tests/core/test_gitsafe.py ties them.
GRADER_MEMORY_HEADROOM_MB = 256 + 384
GRADER_PIDS = 64

# Violations for a workspace that could not be graded because of what the agent did (reward 0.0).
V_CONTAINER_DEAD = "container_dead"
V_EXPORT_TOO_LARGE = "export_too_large"
V_EXPORT_TIMEOUT = "export_timeout"
V_EXPORT_OOM = "export_oom"
V_EXPORT_INCOMPLETE = "export_incomplete"
_COUNTED_UNARCHIVED = ("file", "dir", "unstatable")  # sockets hide nothing; devices can't be made by the agent

_UNPACK_NOTE = re.compile(r"^\[grader-unpack: (\{.*\})\]$", re.M)

# Runs in the grader container as uid 1000 and PID 1 (the grader container has no --init), `python3 -I -S` (stdlib
# only; no site, so nothing from statebench is even importable here), cwd /, empty environment. Makes itself
# non-dumpable first, handles SIGTERM/SIGINT/SIGHUP (kill everything, exit 128+n) and reaps every orphan. stdin: three
# big-endian u64 lengths, then the instance JSON, the planted-tasks tar (may be empty) and the workspace archive.
# Unpacks into random-named folders under /workspace (the grader's own tmpfs), then runs grade_cli as a child (`-I`,
# cwd /, empty environment, the instance on its stdin, --sweep) and copies its stdout through. The last stderr line
# is "[grader-unpack: {json}]" with the counts. The archive is hostile data: see safe_member.
UNPACK_SCRIPT = childproc.RELAY_MARKER + r'''
import ctypes
# First: this relay is PID 1 of the grader container (no --init) and holds the container's stdout, the one line the
# host trusts. Non-dumpable, no same-uid process (a hijacked git) can open /proc/1/fd/*, read its memory or trace it.
if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE 0
    raise SystemExit("grader-unpack: cannot make the relay non-dumpable")
import json, os, signal, stat, struct, subprocess, sys, tarfile, threading

def stop(signum, frame):
    # PID 1 ignores every signal it has no handler for: `docker stop` (SIGTERM) and Ctrl-C end the grading here.
    try:
        os.kill(-1, signal.SIGKILL)  # everything else in the container (PID 1 itself is spared)
    except OSError:
        pass
    os._exit(128 + signum)

for _sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(_sig, stop)
ROOT = "/workspace"
# Random folder names: nothing in the archive (an absolute symlink, say) can name the snapshot in advance.
WS, OUT, TASKS = (ROOT + "/" + os.urandom(8).hex() + "/" + leaf for leaf in ("ws", "out", "tasks"))
inp = sys.stdin.buffer

def read_exact(n):
    buf = bytearray()
    while len(buf) < n:
        chunk = inp.read(min(n - len(buf), 1 << 20))
        if not chunk:
            raise SystemExit("grader-unpack: input cut short")
        buf += chunk
    return bytes(buf)

MAX_PARTS = 64  # the snapshot copies 32 levels; deeper is refused here (no quadratic path work for the agent to buy)
made = {}  # relative path -> "dir" or another kind: this unpacker is the only writer under dest, so no lstat needed
dir_modes = []  # (relative path, mode): applied after the stream, deepest first, so folders stay writable meanwhile

def components_ok(dest, parts):
    # Every existing component must be a real folder we made (never a link): nothing is written through a link.
    for i in range(1, len(parts) + 1):
        kind = made.get(parts[:i])
        if kind is None:
            return True
        if kind != "dir":
            return False
    return True

def record(parts, kind):
    for i in range(1, len(parts)):
        made.setdefault(parts[:i], "dir")  # tarfile creates missing parents as folders
    made[parts] = kind

def clean_name(name):
    # "./a/b" -> ("a", "b"); None for the root entry; raise for anything that could leave dest.
    parts = name.split("/")
    while parts and parts[0] == ".":
        parts = parts[1:]
    while parts and parts[-1] == "":
        parts = parts[:-1]
    if not parts:
        return None
    if name.startswith("/") or any(p in ("", ".", "..") for p in parts) or "\x00" in name:
        raise ValueError("bad name")
    return tuple(parts)

def safe_member(member, dest):
    parts = clean_name(member.name)
    if parts is None:
        return None, "root"
    if len(parts) > MAX_PARTS:
        return None, "too_deep"
    if not components_ok(dest, parts[:-1]):
        return None, "through_link"
    existing = made.get(parts)
    common = dict(name="/".join(parts), uid=None, gid=None, uname=None, gname=None, deep=False)
    # Modes as the agent left them, minus setuid/setgid/sticky (no file here could hold a mode its owner can't
    # read: the export's tar runs as that owner and lists such entries as unarchived instead).
    mode = None if member.mode is None else member.mode & 0o777
    if member.isdir():
        if existing is not None and existing != "dir":
            return None, "duplicate"
        record(parts, "dir")
        if mode is not None:
            dir_modes.append((parts, mode))
        return member.replace(mode=None, **common), None
    if existing is not None:
        return None, "duplicate"
    if member.issym():
        record(parts, "symlink")
        return member.replace(mode=None, **common), None  # kept verbatim, never followed
    if member.islnk():
        lparts = clean_name(member.linkname)
        if lparts is None or len(lparts) > MAX_PARTS or not components_ok(dest, lparts[:-1]) \
                or made.get(lparts) != "file":
            return None, "bad_hardlink"
        record(parts, "file")
        return member.replace(linkname="/".join(lparts), mode=mode, **common), None
    if member.isreg():
        record(parts, "file")
        return member.replace(mode=mode, **common), None
    if member.isfifo():
        record(parts, "fifo")
        return member.replace(mode=mode, **common), None  # made, never opened
    return None, "special"

def unpack(fileobj, dest, trusted):
    counts = {"entries": 0, "skipped": 0, "reasons": {}}
    def keep(member, path):
        if trusted:
            return tarfile.data_filter(member, path)
        try:
            m, why = safe_member(member, dest)
        except (ValueError, OSError) as e:
            m, why = None, "bad_name" if isinstance(e, ValueError) else "error"
        if m is None and why != "root":
            counts["skipped"] += 1
            counts["reasons"][why] = counts["reasons"].get(why, 0) + 1
        return m
    with tarfile.open(fileobj=fileobj, mode="r|") as tar:
        for member in tar:
            counts["entries"] += 1
            try:
                tar.extract(member, dest, set_attrs=True, filter=keep)
            except Exception:  # any one member's failure skips that member, never the whole unpack
                counts["skipped"] += 1
                counts["reasons"]["error"] = counts["reasons"].get("error", 0) + 1
                try:
                    parts = clean_name(member.name)
                except ValueError:
                    parts = None
                if parts is not None and parts in made:
                    made[parts] = "failed"  # not there: no hard link may point at it, nothing goes under it
            del tar.members[:]  # stream mode keeps every header otherwise: many tiny entries would eat memory
    if not trusted:
        for parts, mode in sorted(dir_modes, key=lambda d: -len(d[0])):  # deepest first; real folders we made
            try:
                os.chmod(dest + "/" + "/".join(parts), mode)  # the table says it is a folder we made, not a link
            except OSError:
                pass
    return counts

n_inst, n_tasks, n_arch = struct.unpack(">QQQ", read_exact(24))
for d in (WS, TASKS, os.path.dirname(OUT)):
    os.makedirs(d, exist_ok=True)
INSTANCE = read_exact(n_inst)  # kept in memory, handed to the grader on its stdin: never a file a child could open
task = json.loads(INSTANCE)["task"]
tasks_dir = None
if n_tasks:
    import io
    unpack(io.BytesIO(read_exact(n_tasks)), TASKS, trusted=True)
    tasks_dir = TASKS

class Limited:
    def __init__(self, n):
        self.left = n
    def read(self, size=-1):
        if self.left <= 0:
            return b""
        size = self.left if size is None or size < 0 else min(size, self.left)
        data = inp.read(size)
        self.left -= len(data)
        return data

counts = unpack(Limited(n_arch), WS, trusted=False)
argv = ["/usr/local/bin/python3", "-I", "-m", "statebench.core.grade_cli", "--task", task, "--instance", "-",
        "--workspace", WS, "--out", OUT, "--sweep"]
if tasks_dir:
    argv += ["--tasks-dir", tasks_dir]
sys.stdout.flush()
proc = subprocess.Popen(argv, cwd="/", env={}, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
out = []
reader = threading.Thread(target=lambda: out.append(proc.stdout.read()), daemon=True)
reader.start()
try:
    proc.stdin.write(INSTANCE)
    proc.stdin.close()
except OSError:  # the grader stopped before reading it (a usage error): its exit code says so
    pass
# As PID 1, reap every child: the grader, and any orphan re-parented here (the grader's sweep kills leftovers).
status = None
while status is None:
    try:
        pid, st = os.wait()
    except ChildProcessError:
        break
    if pid == proc.pid:
        status = st
proc.returncode = os.waitstatus_to_exitcode(status) if status is not None else 1
try:
    os.kill(-1, signal.SIGKILL)  # nothing may outlive the grader (or hold its stdout pipe open)
except OSError:
    pass
while True:
    try:
        os.wait()
    except ChildProcessError:
        break
reader.join()
sys.stdout.buffer.write(out[0] if out else b"")
sys.stdout.flush()
sys.stderr.write("\n[grader-unpack: " + json.dumps(counts, sort_keys=True) + "]\n")
sys.exit(proc.returncode)
'''


class GradingError(RuntimeError):
    """The grader container did not give exactly one GradeResult line (our bug or infrastructure, never the agent)."""


@dataclass(frozen=True)
class ExportFailure:
    """The workspace could not be exported because of what the agent did. Scored as reward 0.0."""

    violation: str
    detail: str


@dataclass(frozen=True)
class Exported:
    """A workspace archive (hostile bytes, never unpacked on the host) and what the export could not include."""

    archive: bytes
    incomplete: int = 0  # files and folders the agent's uid could not read (the archive lacks them)


@dataclass(frozen=True)
class RawGrade:
    """One grading in a grader container: the parsed result (or None), the exact stdout, and why it failed."""

    result: GradeResult | None
    stdout: bytes
    problem: str = ""
    exit_code: int | None = None
    stderr: str = ""
    unpack: dict = field(default_factory=dict)


def grader_limits(limits: Limits) -> Limits:
    """The grader container's limits: room for the unpacked workspace (``disk_mb``) plus the snapshot, and memory for
    all of its tmpfs plus its own Python."""
    disk = limits.disk_mb + SNAPSHOT_ROOM_MB
    return Limits(network="none", command_timeout_s=GRADE_TIMEOUT_S, max_steps=1, wall_clock_s=GRADE_TIMEOUT_S,
                  cpus=limits.cpus,
                  memory_mb=tmpfs_total_mb(disk) + inode_memory_mb(disk) + GRADER_MEMORY_HEADROOM_MB, pids=GRADER_PIDS,
                  disk_mb=disk)


def grader_version_for(task: str) -> str:
    """The shipped task's ``GRADER_VERSION`` (loaded on the host: our own code), or ``"unknown"``. Only stamps
    failure results; a planted ``--tasks-dir`` copy is not loaded here (that would change process-wide state)."""
    try:
        version = getattr(registry.load_grading(task), "GRADER_VERSION", None)
    except Exception:  # noqa: BLE001 - only used to stamp a failure result
        return "unknown"
    return version if isinstance(version, str) and version else "unknown"


def failure_result(instance: TaskInstance, failure: ExportFailure, grader_version: str = "unknown") -> GradeResult:
    """Reward 0.0 with the failure's violation (no checks: nothing could be graded)."""
    return GradeResult.finalize([], [Violation(failure.violation, failure.detail)], grader_version=grader_version,
                                task=instance.task, seed=instance.seed)


def export_for_grading(runner: DockerRunner, *, timeout_s: float = EXPORT_TIMEOUT_S) -> Exported | ExportFailure:
    """Export ``/workspace`` (every agent process is killed first) for grading. The four failures the agent causes
    come back as an ``ExportFailure`` (reward 0.0, named violation); anything else (``ExportFailed``, a Docker error,
    a closed runner) raises: it is not known to be the agent's doing, so it must not become a silent zero."""
    agent_caused = ((ContainerDead, V_CONTAINER_DEAD), (ExportTooLarge, V_EXPORT_TOO_LARGE),
                    (ExportTimeout, V_EXPORT_TIMEOUT), (ExportOOM, V_EXPORT_OOM))
    try:
        archive = runner.export_tar("/workspace", timeout_s=timeout_s)
    except tuple(kind for kind, _ in agent_caused) as exc:
        name = next(v for kind, v in agent_caused if isinstance(exc, kind))
        return ExportFailure(name, type(exc).__name__)
    info = runner.last_export
    incomplete = 0
    if info is not None:
        incomplete = sum(1 for kind, _ in info.unarchived if kind in _COUNTED_UNARCHIVED)
        if info.unarchived_count > len(info.unarchived):  # the listing was capped: count the rest too
            incomplete += info.unarchived_count - len(info.unarchived)
    return Exported(archive, incomplete)


def tasks_tar(tasks_dir: str | os.PathLike[str], task: str) -> bytes:
    """The grading half of ``task`` from ``tasks_dir`` (``__init__.py`` and ``grading.py`` only, never ``task.py``)."""
    src = os.path.join(os.fspath(tasks_dir), task)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        d = tarfile.TarInfo(task)
        d.type, d.mode = tarfile.DIRTYPE, 0o755
        tar.addfile(d)
        for name in ("__init__.py", "grading.py"):
            path = os.path.join(src, name)
            if not os.path.isfile(path):
                continue
            with open(path, "rb") as f:
                data = f.read()
            ti = tarfile.TarInfo(f"{task}/{name}")
            ti.size, ti.mode = len(data), 0o644
            tar.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _frame(instance: TaskInstance, planted: bytes, archive: bytes) -> bytes:
    inst = instance.to_json().encode("utf-8")
    return struct.pack(">QQQ", len(inst), len(planted), len(archive)) + inst + planted + archive


def _with_violation(result: GradeResult, violation: Violation) -> GradeResult:
    return GradeResult.finalize(result.checks, [*result.violations, violation], grader_version=result.grader_version,
                                task=result.task, seed=result.seed)


def grade_archive_raw(archive: bytes, instance: TaskInstance, images: Images, *, run_id: str | None = None,
                      labels: dict[str, str] | None = None, tasks_dir: str | os.PathLike[str] | None = None,
                      incomplete: int = 0, cli: DockerCLI | None = None,
                      timeout_s: float = GRADE_TIMEOUT_S) -> RawGrade:
    """Grade one workspace archive in a fresh grader container. ``RawGrade.stdout`` is the final printed line (with
    ``export_incomplete`` added when the copy lacks entries), byte-comparable across gradings."""
    cli = cli or default_cli()
    run_id = check_label("run_id", run_id) if run_id is not None else f"grade-{uuid.uuid4().hex[:12]}"
    container_uuid = uuid.uuid4().hex
    all_labels = {**(labels or {}), RUN_LABEL: run_id, CONTAINER_LABEL: container_uuid}
    args = hardened_run_args(grader_limits(instance.limits), images.grader_id, all_labels, wrapper_caps=False,
                             command=("/usr/local/bin/python3", "-I", "-S", "-c", UNPACK_SCRIPT),
                             # No --init: the relay is PID 1. docker-init would be a dumpable process of the grader's
                             # uid holding the container's stdout (/proc/1/fd/1: review S2).
                             init=False,
                             # Attached and removed on exit (one CLI call), as uid 1000 (not the agent container's
                             # `nobody` main user), starting in / (outside every workspace).
                             attached=True, user=f"{GRADER_UID}:{GRADER_UID}", workdir="/")
    planted = tasks_tar(tasks_dir, instance.task) if tasks_dir is not None else b""
    clean_exit = False
    try:
        res = cli.run(args, input=_frame(instance, planted, archive), timeout_s=timeout_s, check=False)
        clean_exit = True
    finally:
        if not clean_exit:  # killed by the timeout or Ctrl-C: --rm never ran
            try:
                remove_containers(f"{CONTAINER_LABEL}={container_uuid}", cli)
            except DockerError:
                pass
    stderr = res.err
    notes = _UNPACK_NOTE.findall(stderr)
    unpack = json.loads(notes[-1]) if notes else {}
    if res.returncode != 0:
        tail = stderr.strip().splitlines()
        return RawGrade(None, res.stdout, f"grader exit {res.returncode}: {tail[-1] if tail else ''}",
                        res.returncode, stderr, unpack)
    lines = res.stdout.splitlines()
    if len(lines) != 1:
        return RawGrade(None, res.stdout, f"grader printed {len(lines)} lines, expected 1", res.returncode, stderr,
                        unpack)
    try:
        result = GradeResult.from_json(lines[0])
    except Exception as exc:  # noqa: BLE001 - any unparsable output is a grader problem
        return RawGrade(None, res.stdout, f"grader output is not a GradeResult ({type(exc).__name__})",
                        res.returncode, stderr, unpack)
    if not unpack:
        return RawGrade(None, res.stdout, "the grader's unpack note is missing", res.returncode, stderr, unpack)
    missing = incomplete + int(unpack.get("skipped", 0))
    if missing:
        result = _with_violation(result, Violation(V_EXPORT_INCOMPLETE,
                                                   f"{missing} workspace entries could not be copied for grading"))
    return RawGrade(result, (result.to_json() + "\n").encode("utf-8"), "", res.returncode, stderr, unpack)


def grade_in_container_raw(runner: DockerRunner, instance: TaskInstance, *, repeats: int = 1,
                           tasks_dir: str | os.PathLike[str] | None = None, close_runner: bool = True,
                           labels: dict[str, str] | None = None, grader_version: str | None = None
                           ) -> list[RawGrade]:
    """Export the runner's workspace (agent processes killed first), remove the agent container (unless
    ``close_runner=False``) and grade the archive ``repeats`` times, each in a fresh grader container. An export
    failure the agent caused gives one synthetic result per repeat (reward 0.0, named violation), stamped with
    ``grader_version`` (default: the shipped task's, or "unknown" with ``tasks_dir``)."""
    try:
        exported = export_for_grading(runner)
    finally:
        if close_runner:
            runner.close()
    if isinstance(exported, ExportFailure):
        if grader_version is None:
            grader_version = "unknown" if tasks_dir is not None else grader_version_for(instance.task)
        result = failure_result(instance, exported, grader_version)
        line = (result.to_json() + "\n").encode("utf-8")
        return [RawGrade(result, line, "") for _ in range(repeats)]
    return [grade_archive_raw(exported.archive, instance, runner.images, run_id=runner.run_id,
                              labels=labels, tasks_dir=tasks_dir, incomplete=exported.incomplete, cli=runner.cli)
            for _ in range(repeats)]


def grade_in_container(runner: DockerRunner, instance: TaskInstance, *,
                       tasks_dir: str | os.PathLike[str] | None = None, close_runner: bool = True,
                       labels: dict[str, str] | None = None) -> GradeResult:
    """Export, remove the agent container, grade in a fresh grader container: the ``GradeResult``. Raises
    ``GradingError`` when the grader itself fails."""
    raw = grade_in_container_raw(runner, instance, tasks_dir=tasks_dir, close_runner=close_runner, labels=labels)[0]
    if raw.result is None:
        raise GradingError(raw.problem)
    return raw.result
