"""DockerRunner: run commands in a hardened, throwaway agent container (``docs/architecture.md``, Sandbox (stage 2)).

Same contract as ``LocalBashRunner`` (``run(command, timeout_s) -> CommandResult``, the same output cap and
``[truncated N bytes]`` marker, exit code 124 on timeout, 128+N for a signal, setup once, ``close()`` / context
manager), but the commands run inside a container, so this is the runner for model output.

The container (one per runner; flags from ``hardened_run_args``):
- the agent image by id (``--pull never``: nothing is ever downloaded at run time), ``--network none``,
  ``--cap-drop ALL`` plus only ``KILL``, ``SETUID``, ``SETGID`` and ``SETPCAP`` for the root-owned wrapper (the
  agent's own processes have no capabilities and an empty bounding set), ``--security-opt no-new-privileges``,
  ``--read-only`` root, ``--memory`` with no swap, ``--cpus``, ``--pids-limit``, no core dumps, labels
  ``statebench.run=<run id>`` and ``statebench.container=<uuid>``;
- size-capped tmpfs: ``/workspace`` gets ``disk_mb``; ``/tmp``, ``/home/agent`` and ``/dev/shm`` get
  ``max(4, disk_mb // 8)`` MB each, and each has ``nr_inodes`` = ``INODES_PER_MB`` per MB (at least ``MIN_INODES``).
  tmpfs pages and inodes count against ``--memory``, so the runner refuses limits whose tmpfs total (bytes plus
  ``INODE_COST_BYTES`` per inode) would leave less than ``MEMORY_HEADROOM_MB`` of memory (a full disk, or too many
  files, must be ENOSPC, not an OOM kill);
- the main process (``docker-init`` reaping ``sleep infinity``) runs as ``nobody`` (65534), so the agent can neither
  kill it nor leave zombies that eat the pid cap, and ``kill -1`` sent as ``agent`` reaches only agent processes.

Starting files go in as a tar stream on ``docker exec -i -u 1000 ... tar -x`` stdin: exact bytes, mode 0644
(folders 0755), owner ``agent``; nothing touches the Windows file system.

Each command: ``docker exec -i -u 0 -w / <id> /bin/bash --norc --noprofile -c WRAPPER ...``, with the command text
and a fresh random token on stdin (never on a host command line, so Windows' 32 K limit doesn't apply and no host
shell can ever parse it; inside, ``bash -c`` takes the command as one argument, which Linux caps at 128 KiB: a longer
command fails with exit 126 "Argument list too long", like in any shell). The wrapper runs as root, so the agent
can't signal or trace it:
1. it waits (at most ``ROOM_WAIT_S``) until the pid cap has room, because bash that can't fork retries for ~15 s and
   then exits; if there is none, the command doesn't run (exit ``WRAPPER_FAILED_EXIT`` with a ``[sandbox: ...]``
   note);
2. it runs the command under ``timeout -s KILL``, dropped to uid/gid 1000 by ``setpriv`` (no groups, no
   capabilities, empty bounding set), cwd ``/workspace``, ``HOME=/home/agent``;
3. it ``exec``s (no fork, so a full pid cap can't stop it) the ``SWEEPER``: Python from the image with real/saved uid
   999 and effective uid 1000. It can SIGKILL every agent process, but no agent process can signal or trace it. It
   sends ``kill(-1)``, which the kernel delivers to every agent process in one pass, under the lock ``fork`` also
   takes, so a process that keeps forking and exiting can't slip past. Then it checks ``/proc`` until three passes in
   a row find no live agent process (re-killing in between, at most ``SWEEP_LIMIT_S``), removes the agent's System V
   IPC objects, and writes ``[sandbox: swept <token> rc=<rc>]`` as the last line of stderr.
The host trusts a result only when stderr ends with that exact trailer (it is then removed from the output). Without
it (the wrapper or sweeper failed, was OOM-killed, or the container died), the runner kills the container and is
dead: fail closed. So nothing a command started outlives it (like ``LocalBashRunner``), and a leftover child can't
hold the output pipe open. One command at a time per container (``run``, ``exec_root`` and ``export_tar`` share a
lock): the sweep would kill a concurrent agent exec.

A host backstop (``timeout + BACKSTOP_GRACE_S``) kills the CLI and the container; the runner is then dead and further
calls raise ``ContainerDead``. ``close()`` removes the container (``docker rm -f -v``), also on errors, Ctrl-C and,
as a last resort, when the runner is garbage-collected or the interpreter exits.

``export_tar(path)`` streams ``/workspace`` (or ``/home/agent``, ``/tmp``) out as tar bytes for grading: ``docker cp``
can't read tmpfs mounts, so after the same sweeper kill the image's own ``/usr/bin/tar`` makes the archive (exec'd by
the sweeper: effective uid 1000, no capabilities, empty environment, ``--sparse``, no ``-h``). The host never unpacks
it. An unreadable export root gives an empty archive, reported in ``last_export``. A failed export (too large,
timed out) should be scored as the agent's failure, not
retried as an infrastructure error.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import secrets
import subprocess
import tarfile
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field

from statebench.core.types import CommandResult, Limits, TaskInstance, check_relpath
from statebench.runners.local import DEFAULT_OUTPUT_CAP, TIMEOUT_EXIT_CODE, RunnerError, _CappedReader
from statebench.sandbox import CONTAINER_LABEL, RUN_LABEL
from statebench.sandbox.cleanup import remove_containers, remove_ids
from statebench.sandbox.docker_cli import DockerCLI, DockerError, DockerResult, DockerTimeout, default_cli
from statebench.sandbox.images import Images, ensure_images

AGENT_UID = 1000
MAIN_USER = "65534:65534"  # nobody: the container's init and sleep, out of the agent's reach
WRAPPER_CAPS = ("KILL", "SETUID", "SETGID", "SETPCAP")  # root wrapper only; dropped for the agent's command
MEMORY_HEADROOM_MB = 64
INODES_PER_MB = 128  # tmpfs nr_inodes per MB of size: /workspace at 256 MB holds 32,768 entries
MIN_INODES = 1024
INODE_COST_BYTES = 1536  # kernel memory per tmpfs inode: ~1,125 bytes measured (short names), plus ~280 for a long name
BACKSTOP_GRACE_S = 30.0  # the room wait, the sweep and docker exec on a loaded Docker Desktop
START_TIMEOUT_S = 120.0
ROOM_WAIT_S = 5
CPU_READ_TIMEOUT_S = 30  # one read of the container's cpu.stat (cpu_usage_s)
CPU_READ_TRIES = 3  # host-side timeouts of that read before it is a harness error
SWEEP_LIMIT_S = 10.0  # killed processes need CPU time to exit (big memory frees slowly under --cpus)
WRAPPER_FAILED_EXIT = 125  # the command never ran (pid cap full), with a "[sandbox: ...]" line on stderr
SANDBOX_NOTE = "[sandbox: "
EXPORT_PATHS = ("/workspace", "/home/agent", "/tmp")
_LABEL_RE = re.compile(r"[A-Za-z0-9._-]+")

DROP_TO_AGENT = ("/usr/bin/setpriv", "--reuid=1000", "--regid=1000", "--clear-groups", "--inh-caps=-all",
                 "--bounding-set=-all", "--no-new-privs", "--")
SWEEPER_UID = 999  # unused uid: the sweeper's real and saved uid, so no agent process can signal or ptrace it
# (until it execs tar or ipcrm: execve sets the saved uid to the effective uid, 1000; by then no agent process lives)

# The sweeper (Python from the image, `-I -S`): started by the root wrapper with exec (no fork). It sets real/saved
# uid 999 and effective uid 1000 (no capabilities left), so it may SIGKILL every agent process while no agent process
# may signal or ptrace it, and sends kill(-1): the kernel delivers that to every agent process in one pass under the
# task-list lock that fork also takes, so a process that keeps forking and exiting can't slip past, and a killed
# process never runs again. Then /proc must show no live agent process three checks in a row (re-killing in between,
# at most SB_SWEEP_LIMIT_S).
# mode "cmd": remove the agent's System V IPC objects, read the token line from fd 0 (the host's pipe, which only the
#   root wrapper and this process ever hold: the command got /dev/null), then write the trailer
#   "[sandbox: swept <token> rc=<rc>]" to fd 3 (the real stderr) as the very last thing; the host trusts a result
#   only with that exact trailer. The token is never in any argv or environment, so no agent process alive before the
#   kill can read it from /proc.
# mode "export": list (as data, without following links) every entry tar will not archive: sockets, and files or
#   folders the agent's uid can't read (a folder's contents can't be listed then). One note line
#   "[sandbox: unarchived {json}]" on fd 3. Then exec the image's own tar on argv[2] with an empty environment (links
#   and FIFOs become entries, never followed or read; sparse files stay sparse).
# After an execve (the sweeper itself becoming tar, or its ipcrm child) the saved uid becomes 1000 (999/1000/1000),
# so those could be signalled by an agent process; harmless, because none exists by then (three clean passes, and the runner lock keeps other execs
# out).
SWEEPER = r'''
import json, os, signal, stat, sys, time
mode, arg = sys.argv[1], sys.argv[2]
os.setgroups([])
os.setresgid(999, 1000, 999)
os.setresuid(999, 1000, 999)

def note(text):
    os.write(3, ("\n[sandbox: " + text + "]\n").encode())

def kill_all():
    try:
        os.kill(-1, signal.SIGKILL)
    except ProcessLookupError:
        pass

def live():
    n = 0
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open("/proc/" + p + "/status") as f:
                text = f.read()
        except OSError:
            continue
        state = uid = None
        for line in text.splitlines():
            if line.startswith("State:"):
                state = line.split()[1]
            elif line.startswith("Uid:"):
                uid = line.split()[1]
                break
        if uid == "1000" and state != "Z":
            n += 1
    return n

def room(need):
    try:
        with open("/sys/fs/cgroup/pids.max") as f:
            m = f.read().strip()
        with open("/sys/fs/cgroup/pids.current") as f:
            c = int(f.read())
    except (OSError, ValueError):
        return True
    return m == "max" or int(m) - c >= need

kill_all()
end = time.monotonic() + float(os.environ["SB_SWEEP_LIMIT_S"])
empty = 0
while True:
    n = live()
    if n == 0:
        empty += 1
        if empty >= 3:
            break
    else:
        empty = 0
        kill_all()
    if time.monotonic() > end:
        note("cleanup failed: %d agent processes survived" % n)
        sys.exit(125)
    time.sleep(0.01)

def clear_ipc():
    # Remove every SysV IPC object (they outlive their makers and hold memory the tmpfs math doesn't count).
    if not room(2):
        return
    try:
        pid = os.fork()
    except OSError:
        return
    if pid == 0:
        try:
            fd = os.open("/dev/null", os.O_WRONLY)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.execve("/usr/bin/ipcrm", ["ipcrm", "--all"], {})
        finally:
            os._exit(127)
    os.waitpid(pid, 0)

def unarchivable(root):
    count, out, size = 0, [], 0
    def report(kind, rel):
        nonlocal count, size
        count += 1
        n = len(json.dumps(rel, ensure_ascii=True)) + 16
        if len(out) < 1000 and size + n <= 1 << 20:  # the note stays under 1 MiB; count stays true
            out.append([kind, rel])
            size += n
    if not os.access(root, os.R_OK | os.X_OK, effective_ids=True):
        report("dir", ".")
        return count, out
    stack = [(root, "")]
    while stack:
        full, rel = stack.pop()
        try:
            entries = sorted(os.scandir(full), key=lambda e: e.name)
        except OSError:
            report("dir", rel or ".")
            continue
        for e in entries:
            p, r = full + "/" + e.name, rel + e.name
            try:
                m = os.lstat(p).st_mode
            except OSError:
                report("unstatable", r)
                continue
            if stat.S_ISSOCK(m):
                report("socket", r)
            elif stat.S_ISDIR(m):
                if os.access(p, os.R_OK | os.X_OK, effective_ids=True):
                    stack.append((p, r + "/"))
                else:
                    report("dir", r)
            elif stat.S_ISREG(m):
                if not os.access(p, os.R_OK, effective_ids=True):
                    report("file", r)
            elif not (stat.S_ISLNK(m) or stat.S_ISFIFO(m)):
                report("special", r)
    return count, out

if mode == "export":
    clear_ipc()
    count, out = unarchivable(arg)
    note("unarchived " + json.dumps({"count": count, "entries": out}, ensure_ascii=True))
    os.close(3)
    if out[:1] == [["dir", "."]]:  # the root itself is unreadable: an empty archive, the listing says why
        os.execve("/usr/bin/tar", ["tar", "-c", "-f", "-", "-T", "/dev/null"], {})
    os.execve("/usr/bin/tar", ["tar", "-c", "--sparse", "--numeric-owner", "-f", "-", "-C", arg, "."], {})

clear_ipc()
rc = int(os.environ["SB_RC"])
buf = b""
while len(buf) < 256:  # the host writes the token line and then closes the pipe
    chunk = os.read(0, 256)
    if not chunk:
        break
    buf += chunk
token = buf.strip().decode("ascii", "replace")
os.write(3, ("\n[sandbox: swept " + token + " rc=%d]\n" % rc).encode())
sys.exit(rc)
'''

# Root bash helpers (builtins only: a bash that can't fork retries for ~15 s and then exits). nap blocks on a fresh
# pty master nobody writes to (no CPU spin); room() without cgroup v2 pid files says yes (bash's own retry remains).
_LIB = r'''
nap() { read -r -t 0.05 <>/dev/ptmx; }
room() { local m c
  { read -r m </sys/fs/cgroup/pids.max && read -r c </sys/fs/cgroup/pids.current; } 2>/dev/null || return 0
  [[ $m == max ]] || (( m - c >= $1 )); }
wait_room() { local end=$(( ${EPOCHREALTIME/./} + $2 ))
  until room "$1"; do (( ${EPOCHREALTIME/./} > end )) && return 1; nap; done; }
'''

# Runs as root (`bash --norc --noprofile`, cwd /, HOME=/root). $1 = timeout s, $2 = timeout us, $3 = room wait us,
# $4 = SWEEPER, $5 = sweep limit s. stdin: the command, a NUL, the token, a newline. bash's read takes a pipe byte by
# byte, so the wrapper reads exactly the command and leaves the token line in the pipe for the sweeper.
# The wrapper's own stderr goes to /dev/null (the command keeps the real one as fd 2; notes and the trailer go to
# fd 3), because bash prints a "Killed" job notice when a child dies by a signal, and the local runner shows none.
# `timeout` (not --foreground) kills the command's whole process group on expiry and exits 137 itself; that becomes
# 124 when the in-container time has reached the timeout. If the pid cap has no room for the command (zombies of a
# killed fork bomb not reaped yet), the command doesn't run: rc 125 with a note. Either way the sweeper runs last.
WRAPPER = _LIB + r'''
exec 3>&2 2>/dev/null
IFS= read -r -d '' cmd || exit 125  # no NUL: the host's input was cut; run nothing (the host fails closed)
if wait_room 4 "$3"; then
  cd /workspace || exit 125
  s=${EPOCHREALTIME/./}
  /usr/bin/timeout -s KILL "$1" ''' + " ".join(DROP_TO_AGENT) + r''' /usr/bin/env HOME=/home/agent \
    /bin/bash -c "$cmd" </dev/null 2>&3 3>&-
  rc=$?
  e=${EPOCHREALTIME/./}
  cd /
  if [[ $rc == 137 ]] && (( e - s >= $2 )); then rc=124; fi
else
  printf '\n[sandbox: could not start the command: the process cap stayed full]\n' >&3
  rc=125
fi
exec /usr/bin/env -i SB_RC="$rc" SB_SWEEP_LIMIT_S="$5" /usr/local/bin/python3 -I -S -c "$4" cmd -
printf '\n[sandbox: cleanup could not start]\n' >&3
exit 125
'''

# Runs as root (`bash --norc --noprofile`, cwd /). $1 = path, $2 = SWEEPER, $3 = sweep limit s.
EXPORT = r'''
exec 3>&2
exec /usr/bin/env -i SB_SWEEP_LIMIT_S="$3" /usr/local/bin/python3 -I -S -c "$2" export "$1"
printf '\n[sandbox: cleanup could not start]\n' >&3
exit 125
'''


class ContainerDead(RunnerError):
    """The container is gone (host backstop fired, OOM took its init, removed from outside, a sweep failed)."""


class ExportTooLarge(RunnerError):
    """An export stream went past its byte bound (the CLI was killed). The agent's doing."""


class ExportTimeout(RunnerError):
    """An export did not finish in time (the CLI was killed). The agent's doing (a workspace too slow to archive)."""


class ExportOOM(RunnerError):
    """The container's memory cap killed the export (``memory.events`` counted an OOM kill). The agent's doing: only
    its own files and processes fill that memory."""


class ExportFailed(RunnerError):
    """An export failed for any other reason (``exit_code``: the CLI's). Not known to be the agent's doing: callers
    treat it as an infrastructure error."""

    def __init__(self, message: str, exit_code: int | None = None) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class ExportInfo:
    """What the last ``export_tar`` saw besides the bytes: tar's exit code and the entries it could not read."""

    path: str
    size: int
    exit_code: int
    unreadable: tuple[str, ...] = ()
    unreadable_complete: bool = True
    # Every entry the archive is missing, as (kind, path): kind is "file" or "dir" (the agent's uid can't read it; a
    # folder's contents are then missing too), "socket" (tar never archives sockets), "unstatable" or "special".
    unarchived: tuple[tuple[str, str], ...] = ()
    unarchived_count: int = 0
    stderr: str = ""
    sha256: str | None = None  # of the archive's bytes, taken in memory


def check_label(kind: str, value: str) -> str:
    if not isinstance(value, str) or not _LABEL_RE.fullmatch(value):
        raise ValueError(f"{kind} must match [A-Za-z0-9._-]+, got {value!r}")
    return value


def inodes_for(size_mb: int) -> int:
    """``nr_inodes`` of a tmpfs of ``size_mb``: ``INODES_PER_MB`` per MB, at least ``MIN_INODES``. Every file, folder
    and link costs kernel memory (about 1.1 KB measured, charged to the container) that ``size=`` does not count, so
    without a cap ~350k empty files OOM the container instead of filling the disk."""
    return max(MIN_INODES, size_mb * INODES_PER_MB)


def _tmpfs(path: str, size_mb: int, mode: str, owned: bool) -> list[str]:
    opts = f"rw,exec,nosuid,nodev,size={size_mb}m,nr_inodes={inodes_for(size_mb)},mode={mode}"
    if owned:
        opts += f",uid={AGENT_UID},gid={AGENT_UID}"
    return ["--tmpfs", f"{path}:{opts}"]


def small_tmpfs_mb(disk_mb: int) -> int:
    """Size of each of ``/tmp``, ``/home/agent`` and ``/dev/shm``."""
    return max(4, disk_mb // 8)


def tmpfs_total_mb(disk_mb: int) -> int:
    return disk_mb + 3 * small_tmpfs_mb(disk_mb)


def inode_memory_mb(disk_mb: int) -> int:
    """Kernel memory a full set of inodes on all four tmpfs can take (``INODE_COST_BYTES`` each), rounded up."""
    small = small_tmpfs_mb(disk_mb)
    n = inodes_for(disk_mb) + 3 * inodes_for(small)
    return -(-n * INODE_COST_BYTES // (1024 * 1024))


def check_limits(limits: Limits) -> None:
    """Refuse limits whose tmpfs (held in memory: the bytes plus the inodes' kernel memory) would leave less than
    ``MEMORY_HEADROOM_MB`` of ``memory_mb``."""
    total = tmpfs_total_mb(limits.disk_mb) + inode_memory_mb(limits.disk_mb)
    if total > limits.memory_mb - MEMORY_HEADROOM_MB:
        raise RunnerError(
            f"limits: tmpfs total {total} MB (disk_mb {limits.disk_mb} plus /tmp, home and /dev/shm, plus their "
            f"inodes) must leave {MEMORY_HEADROOM_MB} MB of memory_mb {limits.memory_mb}: tmpfs is held in memory")


def hardened_run_args(limits: Limits, image_id: str, labels: dict[str, str], *, wrapper_caps: bool = True,
                      command: tuple[str, ...] = ("sleep", "infinity"), user: str = MAIN_USER,
                      workdir: str = "/workspace", attached: bool = False, init: bool = True) -> list[str]:
    """``docker run`` arguments for a sandbox container (agent or grader): every hardening flag of "Sandbox
    (stage 2)". ``labels`` must include ``statebench.run``; keys and values are checked. ``wrapper_caps=False``
    drops the four capabilities the command wrapper needs (a grader container doesn't run the wrapper).
    ``attached=True`` gives ``-i --rm`` instead of ``--detach`` (the grader: stdin in, one result out, removed on
    exit); ``user`` (``uid:gid``) and ``workdir`` (absolute) replace the agent container's defaults. ``init=False``
    drops ``--init`` (the grader: its own PID 1 relay is non-dumpable and reaps; docker-init would be a dumpable
    process of the grader's uid holding the container's stdout)."""
    check_limits(limits)
    if RUN_LABEL not in labels:
        raise ValueError(f"labels must include {RUN_LABEL}")
    if not re.fullmatch(r"[0-9]+:[0-9]+", user):
        raise ValueError(f"user must be uid:gid, got {user!r}")
    if not (workdir.startswith("/") and _LABEL_RE.fullmatch(workdir.replace("/", "")) or workdir == "/"):
        raise ValueError(f"workdir must be a plain absolute path, got {workdir!r}")
    small = small_tmpfs_mb(limits.disk_mb)
    args = ["run", *(["-i", "--rm"] if attached else ["--detach"]), *(["--init"] if init else []), "--pull", "never",
            "--user", user, "--network", "none", "--cap-drop", "ALL"]
    if wrapper_caps:
        for cap in WRAPPER_CAPS:
            args += ["--cap-add", cap]
    args += [
        "--security-opt", "no-new-privileges",
        "--read-only",
        *_tmpfs("/workspace", limits.disk_mb, "0755", owned=True),
        *_tmpfs("/home/agent", small, "0755", owned=True),
        *_tmpfs("/tmp", small, "1777", owned=False),
        *_tmpfs("/dev/shm", small, "1777", owned=False),  # not --shm-size: that can't cap inodes
        "--memory", f"{limits.memory_mb}m",
        "--memory-swap", f"{limits.memory_mb}m",  # equal to --memory: no swap
        "--cpus", f"{limits.cpus:g}",
        "--pids-limit", str(limits.pids),
        "--cgroupns", "private",  # its own cgroup at /sys/fs/cgroup (cpu.stat, pids.*), never the host's tree
        "--ulimit", "core=0",
        "--hostname", "sandbox",
        "--workdir", workdir,
        "--log-driver", "none",
    ]
    for k, v in sorted(labels.items()):
        args += ["--label", f"{check_label('label key', k)}={check_label('label value', v)}"]
    # By id, not tag: the image recorded is the image that runs, even if the tag moves meanwhile.
    args += [image_id, *command]
    return args


def files_tar(files: dict[str, bytes], mtime: int | None = None) -> bytes:
    """The starting files as a tar stream: exact bytes, files 0644, folders 0755, owner agent."""
    mtime = int(time.time()) if mtime is None else mtime
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        dirs = sorted({"/".join(p.split("/")[:i]) for p in files for i in range(1, p.count("/") + 1)})

        def info(name: str) -> tarfile.TarInfo:
            ti = tarfile.TarInfo(name)
            ti.uid = ti.gid = AGENT_UID
            ti.uname = ti.gname = "agent"
            ti.mtime = mtime
            return ti

        for d in dirs:
            ti = info(d)
            ti.type = tarfile.DIRTYPE
            ti.mode = 0o755
            tar.addfile(ti)
        for rel in sorted(files):
            check_relpath(rel)
            ti = info(rel)
            ti.size = len(files[rel])
            ti.mode = 0o644
            tar.addfile(ti, io.BytesIO(files[rel]))
    return buf.getvalue()


def _remove(cli: DockerCLI, container_id: str | None, container_label: str) -> None:
    """Remove the container by id, or by its own uuid label when the id was never learned."""
    if container_id:
        remove_ids([container_id], cli)
    else:
        remove_containers(container_label, cli)


def _remove_quietly(cli: DockerCLI, container_id: str | None, container_label: str) -> None:
    try:
        _remove(cli, container_id, container_label)
    except Exception:  # noqa: BLE001 - a last-resort path; the label sweep catches what is left
        pass


class DockerRunner:
    """Runs commands in a hardened agent container. Use as a context manager, or call ``close()``."""

    def __init__(self, instance: TaskInstance, images: Images | None = None, run_id: str | None = None, *,
                 output_cap_bytes: int = DEFAULT_OUTPUT_CAP, labels: dict[str, str] | None = None,
                 cli: DockerCLI | None = None) -> None:
        check_limits(instance.limits)
        self.run_id = check_label("run_id", run_id) if run_id is not None else f"adhoc-{uuid.uuid4().hex[:12]}"
        self._extra_labels = {check_label("label key", k): check_label("label value", v)
                              for k, v in (labels or {}).items()}
        if RUN_LABEL in self._extra_labels or CONTAINER_LABEL in self._extra_labels:
            raise ValueError(f"labels may not set {RUN_LABEL} or {CONTAINER_LABEL} (use run_id)")
        self.instance = instance
        self.output_cap_bytes = output_cap_bytes
        self.cli = cli or default_cli()
        self.container_uuid = uuid.uuid4().hex
        self.container_id: str | None = None
        self.dead = False
        self.last_export: ExportInfo | None = None
        self._closed = False
        self._lock = threading.Lock()  # one exec at a time: the sweep would kill a concurrent one
        self._container_label = f"{CONTAINER_LABEL}={self.container_uuid}"
        # Last resort if close() is never called (GC or interpreter exit). Holds no reference to self.
        self._finalizer = weakref.finalize(self, _remove_quietly, self.cli, None, self._container_label)
        try:
            self.images = images or ensure_images(cli=self.cli)
            self._start()
            self._write_files()
            self._run_setup()
        except BaseException:
            self.close()
            raise

    # -- identity ------------------------------------------------------------------------------------------------
    @property
    def image_ids(self) -> dict[str, str]:
        return {"agent": self.images.agent_id, "grader": self.images.grader_id}

    def __repr__(self) -> str:
        cid = (self.container_id or "?")[:12]
        return f"DockerRunner(task={self.instance.task!r}, seed={self.instance.seed}, container={cid})"

    # -- lifecycle -----------------------------------------------------------------------------------------------
    def __enter__(self) -> DockerRunner:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        """Remove the container. Safe to call more than once. If removal fails or is interrupted, the finalizer
        stays armed and tries again at garbage collection or interpreter exit."""
        if self._closed:
            return
        self._closed = True
        try:
            _remove(self.cli, self.container_id, self._container_label)
        except Exception:  # noqa: BLE001 - a close path must not mask the original error
            return
        self._finalizer.detach()

    def _docker_run_args(self) -> list[str]:
        labels = {RUN_LABEL: self.run_id, CONTAINER_LABEL: self.container_uuid, **self._extra_labels}
        return hardened_run_args(self.instance.limits, self.images.agent_id, labels)

    def _start(self) -> None:
        res = self.cli.run(self._docker_run_args(), timeout_s=START_TIMEOUT_S)
        self.container_id = res.out.splitlines()[-1].strip()
        self._finalizer.detach()
        self._finalizer = weakref.finalize(self, _remove_quietly, self.cli, self.container_id, self._container_label)

    def _write_files(self) -> None:
        if not self.instance.files:
            return
        res = self.cli.run(
            ["exec", "-i", "-u", f"{AGENT_UID}:{AGENT_UID}", "-w", "/workspace", self.container_id,
             "tar", "-x", "-p", "-f", "-", "-C", "/workspace"],
            input=files_tar(self.instance.files), timeout_s=START_TIMEOUT_S, check=False)
        if res.returncode != 0:
            raise RunnerError(f"writing the starting files failed (exit {res.returncode}): {res.err[-500:]}")

    def _run_setup(self) -> None:
        for i, cmd in enumerate(self.instance.setup):
            res = self.run(cmd, self.instance.limits.command_timeout_s)
            if res.timed_out or res.exit_code != 0:
                raise RunnerError(f"setup command {i} failed (exit {res.exit_code}, timed_out={res.timed_out}): "
                                  f"{res.stderr[-500:]}")

    def is_running(self) -> bool:
        """Ask the daemon whether the container is still running."""
        if not self.container_id:
            return False
        try:
            res = self.cli.run(["inspect", "--format", "{{.State.Running}}", self.container_id], timeout_s=30,
                               check=False)
        except DockerError:
            return False
        return res.returncode == 0 and res.out == "true"

    def _mark_dead(self) -> None:
        self.dead = True
        try:
            self.cli.run(["kill", self.container_id], timeout_s=30, check=False)
        except DockerError:
            pass

    def _check_usable(self) -> None:
        if self._closed:
            raise RunnerError("runner is closed")
        if self.dead:
            raise ContainerDead(f"container {self.container_id and self.container_id[:12]} is dead")

    # -- probes and export ---------------------------------------------------------------------------------------
    def exec_root(self, argv: list[str], input: bytes | None = None, timeout_s: float = 60.0) -> DockerResult:
        """Run ``argv`` in the container as root (holding the wrapper's four capabilities), cwd ``/``, without the
        sweep. **For read-only probes by our own code only** (process lists, environment, inspections), never for
        model output or anything taken from the workspace. Holds the runner lock."""
        if isinstance(argv, str) or not argv or not all(isinstance(a, str) for a in argv):
            raise TypeError("argv must be a non-empty list of strings")
        with self._lock:
            self._check_usable()
            return self.cli.run(["exec", *(["-i"] if input is not None else []), "-u", "0:0", "-w", "/",
                                 self.container_id, *argv], input=input, timeout_s=timeout_s, check=False)

    def export_tar(self, path: str = "/workspace", *, max_bytes: int | None = None,
                   timeout_s: float = 120.0) -> bytes:
        """``path`` (one of ``EXPORT_PATHS``) as an uncompressed tar stream, for the grader container.

        Every agent process is killed first (by the sweeper, which no agent process can signal). The sweeper then
        execs the image's own ``/usr/bin/tar``: uids 999/1000/1000 (after the execve the saved uid is 1000, so an
        agent process could signal tar, but none is alive any more and the runner lock keeps other execs out), no
        capabilities, an empty environment: ``tar -c --sparse --numeric-owner -C <path> .``, no ``-h``, so symlinks
        and FIFOs are archived as entries and never followed or read. Every entry the archive lacks is reported in
        ``self.last_export``: ``unarchived`` lists (kind, path) for unreadable files and folders and for sockets
        (tar never archives sockets), from a listing the sweeper makes after the kill; ``unreadable`` holds the
        unreadable paths (plus anything tar itself complained about). That is not an error. Past
        ``max_bytes`` (default: the tmpfs total plus 16 MB of headers) the CLI is killed and ``ExportTooLarge``
        raised. The bytes are data: the host must never unpack them. ``last_export`` is None after an export that
        failed, never the one before."""
        self.last_export = None
        if path not in EXPORT_PATHS:
            raise ValueError(f"export path must be one of {EXPORT_PATHS}, got {path!r}")
        if max_bytes is None:
            max_bytes = (tmpfs_total_mb(self.instance.limits.disk_mb) + 16) * 1024 * 1024
        with self._lock:
            self._check_usable()
            oom_before = self._oom_events()  # an OOM kill is the agent's only if this container's cap hit it now
            proc = self.cli.popen(["exec", "-u", "0:0", "-e", "HOME=/root", "-w", "/", self.container_id,
                                   "/bin/bash", "--norc", "--noprofile", "-c", EXPORT, "statebench-export", path,
                                   SWEEPER, f"{SWEEP_LIMIT_S:g}"],
                                  stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            err = _CappedReader(proc.stderr, 8 * 1024 * 1024)  # the listing note (at most 1000 entries) comes first
            err.start()
            reader = _BoundedReader(proc.stdout, max_bytes)
            reader.start()
            timed_out = False
            try:
                reader.join(max(0.0, timeout_s))
                if reader.is_alive() or reader.too_big:
                    timed_out = reader.is_alive()
                    proc.kill()
                try:
                    exit_code = proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    exit_code = proc.wait()
                reader.join(30)
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            finally:
                err.join(10)
            stderr = err.text()
            if reader.is_alive():
                raise ExportFailed(f"export of {path}: the stream did not close")
            if reader.too_big:
                raise ExportTooLarge(f"export of {path} passed {max_bytes} bytes; stopped")
            if timed_out:
                raise ExportTimeout(f"export of {path} timed out after {timeout_s:g} s")
            if SANDBOX_NOTE + "cleanup" in stderr:
                self._mark_dead()  # an agent process survived the kill: nothing from this container can be trusted
                raise ContainerDead(f"export of {path}: {stderr[-500:]}")
            # tar exits 0, or 1 ("file changed as we read it") / 2 (some files unreadable) with an archive.
            if exit_code not in (0, 1, 2) or not reader.data:
                self._raise_export_failure(path, exit_code, stderr, oom_before)
            # tar quotes names in messages (":" as "\:", "\" as "\\", non-ASCII as octal): names here are as tar
            # prints them. A cut-off stderr makes the list incomplete; then ``unreadable_complete`` is False.
            # The sweeper's listing (made after every agent process was dead, so the agent can't forge it) of what
            # the archive will lack, plus anything tar itself complained about (names as tar quotes them).
            listing = re.search(r"^\[sandbox: unarchived (\{.*\})\]$", stderr, re.M)
            if listing is None:
                raise ExportFailed(f"export of {path}: the sweeper's listing is missing: {stderr[-500:]}", exit_code)
            info = json.loads(listing.group(1))
            unarchived = tuple((str(k), str(p)) for k, p in info["entries"])
            from_tar = {m.group(1) for m in re.finditer(
                r"^(?:/usr/bin/)?tar: \./(.*): Cannot (?:open|read|savedir|stat): [^:\n]+$", stderr, re.M)}
            unreadable = tuple(sorted({p for k, p in unarchived if k in ("file", "dir", "unstatable")} | from_tar))
            complete = not err.dropped and int(info["count"]) == len(unarchived)
            data = bytes(reader.data)
            self.last_export = ExportInfo(path=path, size=len(data), exit_code=exit_code,
                                          unreadable=unreadable, unreadable_complete=complete,
                                          unarchived=unarchived, unarchived_count=int(info["count"]),
                                          stderr=stderr, sha256=hashlib.sha256(data).hexdigest())
            return data

    def cpu_usage_s(self) -> float:
        """The container's CPU seconds so far: ``usage_usec`` from its cgroup v2 ``cpu.stat``, which counts every
        process in the container (also ones the agent left running in the background). Read by our own probe as root
        with the image's ``/bin/cat`` (the root file system is read-only; the agent can't write the cgroup files).
        A read the container refuses (an exit code: for example no room under the pid cap for the probe) is retried
        for up to ``ROOM_WAIT_S``, like the wrapper's wait for room; then ``RunnerError`` (``Env`` ends the episode:
        fail closed, the agent may have caused it). A read that times out on the host side (a slow Docker under load,
        not the agent's doing) is retried up to ``CPU_READ_TRIES`` times; then ``DockerTimeout`` propagates (a
        harness error, not charged to the agent)."""
        deadline = time.monotonic() + ROOM_WAIT_S
        timeouts = 0
        while True:
            try:
                res = self.exec_root(["/bin/cat", "/sys/fs/cgroup/cpu.stat"], timeout_s=CPU_READ_TIMEOUT_S)
            except DockerTimeout:
                timeouts += 1
                if timeouts >= CPU_READ_TRIES:
                    raise
                continue
            found = re.search(r"^usage_usec (\d+)$", res.out, re.M) if res.returncode == 0 else None
            if found is not None:
                return int(found.group(1)) / 1e6
            if self.dead or time.monotonic() >= deadline:
                raise RunnerError(f"can't read the container's CPU usage (exit {res.returncode})")
            time.sleep(0.25)

    def _oom_events(self) -> tuple[int, int] | None:
        """``(oom, oom_kill)`` from the container's cgroup v2 ``memory.events.local``: ``oom`` counts only hits of
        this container's own memory cap (not the VM-wide OOM killer). None if unreadable."""
        try:
            res = self.cli.run(["exec", "-u", "0:0", "-w", "/", self.container_id, "/bin/cat",
                                "/sys/fs/cgroup/memory.events.local"], timeout_s=30, check=False)
        except DockerError:
            return None
        if res.returncode != 0:
            return None
        found = dict(re.findall(r"^(oom|oom_kill) (\d+)$", res.out, re.M))
        if set(found) != {"oom", "oom_kill"}:
            return None
        return int(found["oom"]), int(found["oom_kill"])

    def _raise_export_failure(self, path: str, exit_code: int, stderr: str,
                              oom_before: tuple[int, int] | None) -> None:
        """Name what went wrong: the container gone (``ContainerDead``, only when the daemon answers that it
        stopped; a daemon that doesn't answer raises its ``DockerError``), the container's own memory cap during
        this export (``ExportOOM``: both counters rose since just before it), or ``ExportFailed`` (not known to be
        the agent's doing)."""
        res = self.cli.run(["inspect", "--format", "{{.State.Running}}", self.container_id], timeout_s=30,
                           check=False)  # DockerNotRunning / DockerTimeout propagate: not the agent's doing
        if res.returncode == 0 and res.out == "false":
            self.dead = True
            raise ContainerDead(f"export of {path}: the container stopped (exit {exit_code})")
        if exit_code == 137 and oom_before is not None:
            after = self._oom_events()
            if after is not None and after[0] > oom_before[0] and after[1] > oom_before[1]:
                raise ExportOOM(f"export of {path} was killed by the container's memory cap")
        raise ExportFailed(f"export of {path} failed (exit {exit_code}): {stderr[-500:]}", exit_code)

    def export_workspace(self, **kw) -> bytes:
        return self.export_tar("/workspace", **kw)

    # -- commands ------------------------------------------------------------------------------------------------
    def run(self, command: str, timeout_s: float | None = None) -> CommandResult:
        """Run one bash command as ``agent`` in ``/workspace``. ``timeout_s`` defaults to ``command_timeout_s``."""
        if not isinstance(command, str):
            raise TypeError("command must be a string")
        if "\x00" in command:
            raise ValueError("a command can't contain a NUL byte")
        data = command.encode("utf-8")  # before any process starts: an unpaired surrogate raises here (ValueError)
        with self._lock:
            return self._run(data, timeout_s)

    def _run(self, data: bytes, timeout_s: float | None) -> CommandResult:
        self._check_usable()
        if timeout_s is None:
            timeout_s = self.instance.limits.command_timeout_s
        if not timeout_s > 0:
            raise ValueError("timeout_s must be positive")
        ms = max(1, math.ceil(timeout_s * 1000))  # never "0" (timeout 0 would mean no timeout)
        token = secrets.token_hex(16)
        argv = ["exec", "-i", "-u", "0:0", "-e", "HOME=/root", "-w", "/", self.container_id,
                "/bin/bash", "--norc", "--noprofile", "-c", WRAPPER, "statebench-cmd",
                f"{ms // 1000}.{ms % 1000:03d}", str(ms * 1000), str(ROOM_WAIT_S * 1_000_000), SWEEPER,
                f"{SWEEP_LIMIT_S:g}"]
        start = time.monotonic()
        proc = self.cli.popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        readers = [_CappedReader(proc.stdout, self.output_cap_bytes), _HeadTailReader(proc.stderr, self.output_cap_bytes)]
        for r in readers:
            r.start()
        writer = threading.Thread(target=_feed, args=(proc.stdin, data + b"\0" + token.encode() + b"\n"), daemon=True)
        writer.start()
        backstop = False
        try:
            try:
                exit_code = proc.wait(timeout=timeout_s + BACKSTOP_GRACE_S)
            except subprocess.TimeoutExpired:
                backstop = True
                proc.kill()
                exit_code = proc.wait()
        except BaseException:  # Ctrl-C while waiting: don't leave the CLI behind; the caller's close() removes the box
            proc.kill()
            proc.wait()
            raise
        finally:
            deadline = time.monotonic() + 10
            writer.join(max(0.0, deadline - time.monotonic()))
            for r in readers:
                r.join(max(0.0, deadline - time.monotonic()))
            if not any(r.is_alive() for r in readers):  # on Windows, closing under a blocked read() would block us
                proc.stdout.close()
                proc.stderr.close()
        elapsed = time.monotonic() - start
        if backstop:
            self._mark_dead()
            return CommandResult(exit_code=TIMEOUT_EXIT_CODE, stdout=readers[0].text(),
                                 stderr=readers[1].text() + "\n[sandbox: host backstop fired; container killed]",
                                 timed_out=True, truncated=any(r.dropped for r in readers))
        # Trust the result only if the sweeper's trailer with this command's token ends stderr: it is written after
        # every agent process is dead, so nothing the agent did can forge, cut or follow it.
        swept_rc = readers[1].take_trailer(token)
        stderr = readers[1].text()
        if swept_rc is None:
            # The wrapper or the sweeper was killed or failed (or the container died): agent processes may still be
            # running, so the container can't be trusted any more. Fail closed.
            self._mark_dead()
            note = "sandbox: the post-command cleanup did not confirm; container killed"
            return CommandResult(exit_code=exit_code, stdout=readers[0].text(), stderr=stderr + f"\n[{note}]",
                                 timed_out=False, truncated=any(r.dropped for r in readers))
        exit_code = swept_rc
        # The wrapper turns a timeout into 124; a command's own `exit 124` returns sooner than the timeout.
        timed_out = exit_code == TIMEOUT_EXIT_CODE and elapsed >= timeout_s
        return CommandResult(
            exit_code=exit_code,
            stdout=readers[0].text(),
            stderr=stderr,
            timed_out=timed_out,
            truncated=any(r.dropped for r in readers),
        )


class _HeadTailReader(_CappedReader):
    """Like the local runner's reader (keeps the first ``cap`` bytes, counts the rest), plus the last few KB, so the
    sweeper's trailer is found even when the command flooded stderr past the cap."""

    TAIL = 4096

    def __init__(self, stream, cap: int) -> None:
        super().__init__(stream, cap)
        self.tail = bytearray()
        self.total = 0
        self._trailer_len = 0

    def run(self) -> None:
        try:
            while True:
                chunk = self.stream.read1(65536) if hasattr(self.stream, "read1") else self.stream.read(65536)
                if not chunk:
                    break
                self.total += len(chunk)
                room = self.cap - len(self.kept)
                if room > 0:
                    self.kept += chunk[:room]
                self.tail = (self.tail + chunk)[-self.TAIL:]
        except (OSError, ValueError):
            pass

    def take_trailer(self, token: str) -> int | None:
        """If the stream ends with this token's trailer, remove it from the output and return its exit code."""
        m = re.search(rb"\n\[sandbox: swept " + re.escape(token.encode()) + rb" rc=(\d{1,3})\]\n\Z", bytes(self.tail))
        if not m:
            return None
        self._trailer_len = len(m.group(0))
        return int(m.group(1))

    def text(self) -> str:
        body = self.total - self._trailer_len  # the command's own bytes
        kept = bytes(self.kept[:body])
        out = kept.decode("utf-8", errors="replace")
        dropped = body - len(kept)
        if dropped > 0:
            out += f"\n[truncated {dropped} bytes]"
        return out

    @property
    def dropped(self) -> int:  # type: ignore[override]
        return max(0, self.total - self._trailer_len - len(self.kept))

    @dropped.setter
    def dropped(self, value: int) -> None:  # the base class initialises it; the real count is derived
        pass


class _BoundedReader(threading.Thread):
    """Read a whole stream into memory, stopping (``too_big``) past ``limit`` bytes."""

    def __init__(self, stream, limit: int) -> None:
        super().__init__(daemon=True)
        self.stream = stream
        self.limit = limit
        self.data = bytearray()
        self.too_big = False

    def run(self) -> None:
        try:
            while True:
                chunk = self.stream.read1(1 << 20) if hasattr(self.stream, "read1") else self.stream.read(1 << 20)
                if not chunk:
                    break
                if len(self.data) + len(chunk) > self.limit:
                    self.too_big = True
                    break
                self.data += chunk
        except (OSError, ValueError):
            pass


def _feed(stream, data: bytes) -> None:
    try:
        stream.write(data)
    except (OSError, ValueError):
        pass  # the CLI died early; its exit code tells the story
    finally:
        try:
            stream.close()
        except (OSError, ValueError):
            pass
