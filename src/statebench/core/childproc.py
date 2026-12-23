"""Isolated child processes for graders (``docs/architecture.md``, "Task module"). Standard library only: this module
ships into the grader container.

A grader sometimes needs a program to parse agent-made bytes: ``git`` decompresses objects (``core.gitsafe``) and
SQLite reads a database file (``core.sqlsafe``). Those parsers are big C programs that have had memory-safety bugs on
crafted input. So they never run inside the grader process, which holds the hidden params and prints the one result
line the host trusts. They run here, in a child, and the parent treats everything the child says as untrusted data.

How a child starts (``popen_kwargs``, ``run``):

- an argument list (no shell), an absolute program path, an **environment built from scratch** by the caller (nothing
  inherited; on Windows only ``SYSTEMROOT``), cwd an empty folder of the caller's;
- **pipes only**: stdin, stdout and stderr are pipes or the null device, ``close_fds`` so no other descriptor of the
  grader is inherited (the instance file, the snapshot, the grader's own stdout);
- **a new session** (POSIX ``setsid``; Windows a new process group), so a kill reaches the child's whole group;
- on POSIX **resource limits** set between fork and exec: address space, CPU seconds, largest file written, no core
  file (and optionally open files);
- a **wall-clock deadline** (``run``'s ``timeout_s``, cut from the caller's budget): past it the group is killed;
- a **cap on what the parent reads** (``max_stdout``): past it the group is killed and the answer is ``overflow``.

The grader protects itself from its children (``make_non_dumpable``, called by ``grade_cli.main`` on Linux): a
non-dumpable process can't be ``ptrace``d by a same-uid process, and its ``/proc/<pid>/mem``, ``/proc/<pid>/fd/*``
and ``environ`` can't be opened by one. The flag is copied across ``fork`` and reset by ``exec``, so the window
between the two, where the child still holds a copy of the grader's memory, is covered too.

Python children (``sqlsafe``) also lock themselves down before they touch agent data: ``SECCOMP_SOURCE`` installs a
seccomp filter (Linux, x86_64 and aarch64; plain ``ctypes``) that allows only reading and writing descriptors the
child already holds, memory management, clocks, signals to nothing else, and exit. Every other system call fails with
``EPERM``: no ``open`` (so no ``/proc``, no instance file, no snapshot write), no ``exec``, no ``fork``, no socket, no
``kill``, no ``ptrace``, no ``io_uring``, no ``fcntl`` (``F_SETOWN`` + ``O_ASYNC`` on a pipe would make the kernel
signal the grader), no ``ioctl``. An x32-ABI call is refused and a call from another architecture kills the child.

Threat model: a child whose parser is fully compromised by a crafted input, running as the grader's own uid in the
grader container (no capabilities, no network, ``no-new-privileges``).

- **It can lie on its stdout.** The parent validates the shape of every answer (types, counts, sizes) but can't know
  whether the content is true. So a compromised child can make a database or repository *look* any way the agent
  wants. That gains nothing the agent couldn't get honestly: whatever the child reports is something the agent could
  have written into the database (or repository) itself. It can't report anything derived from the hidden params,
  because it can't read them (below). ``gitsafe`` also re-hashes every object it is given.
- **It can burn its own limits:** memory up to its address-space limit, CPU until the deadline. Both end as a
  ``timed_out`` / ``out_of_memory`` / failure answer, which graders turn into a 0, never a 1.0. Its answer is read
  only up to a byte cap (``run``'s ``max_stdout``), and the reader pre-counts the lists in it before parsing, so the
  grader's own memory for one answer stays bounded (tens of MB for ``sqlsafe``).
- **It can't read the hidden params:** they are never in its argv, environment or descriptors, and never in a file:
  the grader container's relay hands the instance to ``grade_cli`` on its stdin (``--instance -``), and the grader
  points its stdin at ``/dev/null`` once read. The grader's memory and descriptors are closed to it (non-dumpable).
  With the seccomp filter (``sqlsafe``'s child) it can't open any file at all.
- **It can't write or steal the result line.** The grader's stdout isn't inherited and ``/proc/<grader>/fd/1`` is
  closed (non-dumpable). In the grader container the only other process holding a way to the host is the relay
  (``sandbox/grade.py``): it runs as **PID 1** (the grader container has no ``--init``: docker-init would be a dumpable
  process of the same uid holding the container's stdout), makes itself non-dumpable as its first statement, so
  ``/proc/1/fd/*`` is closed too, and after the grader exits kills everything else before it relays the line.
- **It can't outlive its call** (grader container): after each untrusted child ends, ``sweep`` kills every other
  process of the grader's uid except PID 1, the grader and registered live children (a gitsafe ``Repo``'s
  ``cat-file``), so a ``setsid`` daemon that left git's group dies before the next step (it could otherwise swap the
  next reader's scratch copy, or wait for the result line). ``enable_sweep`` turns it on only when the grader's parent
  is PID 1 running the relay (``RELAY_MARKER``), never on the host, in the gate or in a test container.
- **Without the filter (git), residual risks** a compromised ``git`` still has while it runs, as the same uid: read
  files the grader container holds (the snapshot copy: agent data anyway; the planted ``--tasks-dir`` of the gate),
  signal the grader or the relay (the grader dies, or the relay ends: no result line, which the host and the gate
  treat as a grader failure, never as a reward), and open ``/proc/<pid>`` files of any *dumpable* process of the same
  uid (none is left in the grader container: the relay and the grader are non-dumpable, git's siblings are its own).
- **The release gate on Linux** (``gate.harness``) runs ``grade_cli.main`` in a subprocess of the gate, which captures
  its output and is itself dumpable: a hijacked git there could reach the gate's descriptors. The gate grades our own
  scripted actors' workspaces (oracle, null, cheats, near-misses), never a model's, so this is accepted; untrusted
  workspaces are graded only in the grader container.
- **Windows** (local runs of our own scripted actors only, never model output): no rlimits, no seccomp, no
  non-dumpable flag and no sweep; the deadline and the output cap still apply.
"""

from __future__ import annotations

import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

LINUX = sys.platform.startswith("linux")
_PR_GET_DUMPABLE = 3
_PR_SET_DUMPABLE = 4


class Deadline:
    """One wall-clock deadline (``time.monotonic``), shared by the readers (``gitsafe``, ``sqlsafe``). ``left()`` is
    the seconds remaining (0 or less once passed); ``check()`` raises ``expired()`` once it passed. A reader
    subclasses it to raise its own problem type."""

    def __init__(self, seconds: float) -> None:
        self.seconds = float(seconds)
        self.end = time.monotonic() + self.seconds

    def left(self) -> float:
        return self.end - time.monotonic()

    def expired(self) -> Exception:
        return TimeoutError(f"the {self.seconds:g} s budget is used up")

    def check(self) -> None:
        if self.left() <= 0:
            raise self.expired()


def rmtree(path: str) -> None:
    """Remove a scratch folder of ours, read-only entries included; never raises."""
    def onexc(func: Any, p: str, _exc: BaseException) -> None:
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
            func(p)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=onexc)
    else:  # pragma: no cover
        shutil.rmtree(path, ignore_errors=True)


@dataclass(frozen=True)
class ChildLimits:
    """POSIX resource limits for one child (hard and soft alike). ``open_files`` None leaves that limit alone."""

    memory_bytes: int  # RLIMIT_AS
    cpu_s: int  # RLIMIT_CPU
    file_bytes: int  # RLIMIT_FSIZE: the largest file the child may write
    open_files: int | None = None  # RLIMIT_NOFILE

    def pairs(self) -> tuple[tuple[str, int], ...]:
        out = [("RLIMIT_AS", self.memory_bytes), ("RLIMIT_CPU", self.cpu_s), ("RLIMIT_FSIZE", self.file_bytes),
               ("RLIMIT_CORE", 0)]
        if self.open_files is not None:
            out.append(("RLIMIT_NOFILE", self.open_files))
        return tuple(out)


def _set_limits(pairs: tuple[tuple[int, int], ...]) -> None:  # pragma: no cover - runs between fork and exec
    # preexec_fn is documented as unsafe when the parent has threads (a lock held by another thread at fork time
    # stays held in the child). This only calls setrlimit on values computed before fork, takes no lock and allocates
    # almost nothing; the grader's only other threads are request timers and pipe readers (review G9: accepted).
    import resource

    for which, value in pairs:
        resource.setrlimit(which, (value, value))


def scratch_env(env: dict[str, str]) -> dict[str, str]:
    """``env`` plus, on Windows, ``SYSTEMROOT`` (Windows programs need it). Nothing else is inherited."""
    out = dict(env)
    if os.name == "nt":
        out["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return out


def popen_kwargs(*, cwd: str, env: dict[str, str], limits: ChildLimits | None) -> dict[str, Any]:
    """The ``subprocess.Popen`` keyword arguments every isolated child starts with (see the module docstring):
    ``cwd``, the environment exactly as given (``scratch_env``), no inherited descriptors, a new session, and on POSIX
    the resource limits (none when ``limits`` is None)."""
    kw: dict[str, Any] = {"cwd": cwd, "close_fds": True, "env": scratch_env(env)}
    if os.name == "nt":
        kw["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                               | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    else:
        kw["start_new_session"] = True
        if limits is not None:
            import functools
            import resource  # imported here, before fork, so the child does no import work

            pairs = tuple((getattr(resource, name), value) for name, value in limits.pairs())
            kw["preexec_fn"] = functools.partial(_set_limits, pairs)
    return kw


def kill(proc: subprocess.Popen[Any]) -> None:
    """Kill a child started with ``popen_kwargs``: its whole process group on POSIX (it is the group's leader, so
    anything it forked dies too), the process on Windows. Safe to call on a child that already exited, as long as it
    has not been reaped yet (``wait``)."""
    if os.name != "nt" and proc.returncode is None:
        try:
            os.killpg(proc.pid, 9)
            return
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


@dataclass(frozen=True)
class ChildResult:
    """How a ``run`` ended. ``returncode`` is negative for a signal on POSIX. ``stdout`` holds at most
    ``max_stdout`` bytes; ``overflow`` says the child wrote more (it was killed). ``timed_out`` says the deadline
    killed it."""

    returncode: int
    stdout: bytes
    timed_out: bool = False
    overflow: bool = False


def run(argv: list[str], *, cwd: str, env: dict[str, str], limits: ChildLimits | None, timeout_s: float,
        stdin: bytes = b"", max_stdout: int = 0) -> ChildResult:
    """Run one isolated child to its end (``popen_kwargs``). ``stdin`` is written to it and closed; stderr is
    discarded; stdout is read up to ``max_stdout`` bytes (0: discarded). Past ``timeout_s`` (wall clock) or
    ``max_stdout`` the child's group is killed. Raises ``OSError`` only when the program can't start."""
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
                            stdout=subprocess.PIPE if max_stdout > 0 else subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, **popen_kwargs(cwd=cwd, env=env, limits=limits))
    chunks: list[bytes] = []
    state = {"size": 0, "overflow": False}

    def feed() -> None:
        assert proc.stdin is not None
        try:
            proc.stdin.write(stdin)
        except OSError:  # the child exited or closed its stdin: it simply didn't read it all
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def drain() -> None:
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, 1 << 16)
            except OSError:
                return
            if not chunk:
                return
            room = max_stdout - state["size"]
            if len(chunk) > room:
                chunks.append(chunk[:room])
                state["size"] = max_stdout
                state["overflow"] = True
                kill(proc)
                return
            chunks.append(chunk)
            state["size"] += len(chunk)

    threads = []
    if stdin:
        threads.append(threading.Thread(target=feed, daemon=True))
    if max_stdout > 0:
        threads.append(threading.Thread(target=drain, daemon=True))
    timed_out = False
    try:
        for t in threads:
            t.start()
        try:
            proc.wait(timeout=max(timeout_s, 0.001))
        except subprocess.TimeoutExpired:
            timed_out = True
            kill(proc)
            proc.wait()
    except BaseException:
        kill(proc)
        proc.wait()
        raise
    finally:
        for t in threads:
            t.join(timeout=5)  # a grandchild that escaped the group could hold the pipe: don't wait on it forever
        if proc.stdout is not None:
            proc.stdout.close()
        sweep()
    return ChildResult(proc.returncode, b"".join(chunks), timed_out=timed_out, overflow=state["overflow"])


# -- the sweep: in the grader container, no untrusted child outlives its call --------------------------------------

_SIGKILL = getattr(signal, "SIGKILL", 9)
_sweep_on = False
_live: set[int] = set()  # children meant to keep running between calls (a gitsafe Repo's cat-file): spared
_live_lock = threading.Lock()


# The first line of the grader container's relay (``sandbox/grade.py``, ``UNPACK_SCRIPT``): it runs as PID 1 with
# its script on the command line, so ``/proc/1/cmdline`` names it.
RELAY_MARKER = "# statebench grader relay: PID 1 of the grader container"


def _parent_is_the_relay() -> bool:
    if os.getppid() != 1:
        return False
    try:
        with open("/proc/1/cmdline", "rb") as f:
            cmdline = f.read(1 << 16)
    except OSError:
        return False
    return RELAY_MARKER.encode("ascii") in cmdline


def enable_sweep() -> bool:
    """Turn the sweep on, only where it is safe: Linux, not root, and this process's parent is PID 1 running the
    grader container's relay (``RELAY_MARKER`` in ``/proc/1/cmdline``; the relay starts the grader with ``--sweep``).
    Anywhere else (the host, the gate, a test container whose PID 1 is pytest) it stays off. Returns whether it is
    on."""
    global _sweep_on
    if LINUX and os.getuid() != 0 and _parent_is_the_relay():
        _sweep_on = True
    return _sweep_on


def sweep_enabled() -> bool:
    return _sweep_on


def register(pid: int) -> None:
    """Mark a child that keeps running between calls (spared by ``sweep``) until ``unregister``."""
    with _live_lock:
        _live.add(pid)


def unregister(pid: int) -> None:
    with _live_lock:
        _live.discard(pid)


def _uid_pids(uid: int) -> list[int]:
    out = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            if os.stat("/proc/" + name).st_uid != uid:
                continue
            with open("/proc/" + name + "/stat", "rb") as f:
                state = f.read().rsplit(b")", 1)[1].split()[0]
        except (OSError, IndexError):
            continue
        if state not in (b"Z", b"X"):
            out.append(int(name))
    return out


def sweep() -> None:
    """After an untrusted child ended: kill every other process of this uid (a ``setsid`` daemon that a hijacked git
    left behind escapes the group kill), except this process, PID 1 and registered live children. A no-op unless
    ``enable_sweep`` turned it on. The dead are re-parented to PID 1, which reaps them."""
    if not _sweep_on:
        return
    with _live_lock:
        live = set(_live)
    if not live:
        try:
            os.kill(-1, _SIGKILL)  # every process we may signal, except PID 1 and ourselves
        except ProcessLookupError:
            pass
        return
    me, uid = os.getpid(), os.getuid()
    for _ in range(64):  # a forking process is caught on a later round: the dead can't fork
        found = [pid for pid in _uid_pids(uid) if pid not in live and pid not in (1, me)]
        if not found:
            return
        for pid in found:
            try:
                os.kill(pid, _SIGKILL)
            except OSError:
                pass


def python_argv() -> list[str]:
    """How to start a Python child: this interpreter, isolated (``-I``: no environment variables, no user site, no
    script folder on ``sys.path``), without ``site`` (``-S``) and writing no bytecode (``-B``). On Windows a venv's
    ``python.exe`` is a launcher that starts the real interpreter as its own child, and killing the launcher would
    leave that child running, so the base interpreter is used."""
    exe = sys.executable
    if os.name == "nt":
        base = getattr(sys, "_base_executable", None)
        if isinstance(base, str) and os.path.isfile(base):
            exe = base
    return [exe, "-I", "-S", "-B"]


def _libc() -> Any:
    import ctypes

    return ctypes.CDLL(None, use_errno=True)


def make_non_dumpable() -> bool:
    """Make this process non-dumpable (Linux ``prctl(PR_SET_DUMPABLE, 0)``), so a same-uid child can't ``ptrace``
    it or open its ``/proc/<pid>/mem``, ``fd/*`` or ``environ``. Returns True when set, False off Linux. Raises
    ``OSError`` if the kernel refuses (never seen; the caller must not grade then)."""
    if not LINUX:
        return False
    import ctypes

    libc = _libc()
    zero = ctypes.c_ulong(0)
    if libc.prctl(_PR_SET_DUMPABLE, zero, zero, zero, zero) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return True


def is_dumpable() -> bool | None:
    """Whether this process is dumpable (Linux); None elsewhere."""
    if not LINUX:
        return None
    import ctypes

    zero = ctypes.c_ulong(0)
    return bool(_libc().prctl(_PR_GET_DUMPABLE, zero, zero, zero, zero))


# -- the seccomp filter a Python child installs on itself ---------------------------------------------------------

# Allowed system calls per architecture (everything else fails with EPERM). Only what a running CPython needs to
# compute, read and write descriptors it already holds, and exit: no open, exec, fork, socket, kill, ptrace, ioctl.
# ``newfstatat`` (glibc's fstat) can also stat a path by name; it reveals metadata only, never contents.
SECCOMP_ALLOWED = {
    "x86_64": {
        "read": 0, "write": 1, "close": 3, "fstat": 5, "lseek": 8, "mmap": 9, "mprotect": 10, "munmap": 11,
        "brk": 12, "rt_sigaction": 13, "rt_sigprocmask": 14, "rt_sigreturn": 15, "pread64": 17, "readv": 19,
        "writev": 20, "sched_yield": 24, "mremap": 25, "madvise": 28, "getpid": 39, "exit": 60,
        "gettimeofday": 96, "getrusage": 98, "sysinfo": 99, "times": 100, "sigaltstack": 131, "gettid": 186,
        "time": 201, "futex": 202, "clock_gettime": 228, "clock_getres": 229, "clock_nanosleep": 230,
        "exit_group": 231, "newfstatat": 262, "getrandom": 318,
    },
    "aarch64": {
        "close": 57, "lseek": 62, "read": 63, "write": 64, "readv": 65, "writev": 66, "pread64": 67,
        "newfstatat": 79, "fstat": 80, "exit": 93, "exit_group": 94, "futex": 98, "clock_gettime": 113,
        "clock_getres": 114, "clock_nanosleep": 115, "sched_yield": 124, "sigaltstack": 132, "rt_sigaction": 134,
        "rt_sigprocmask": 135, "rt_sigreturn": 139, "times": 153, "getrusage": 165, "gettimeofday": 169,
        "getpid": 172, "gettid": 178, "sysinfo": 179, "brk": 214, "munmap": 215, "mremap": 216, "mmap": 222,
        "mprotect": 226, "madvise": 233, "getrandom": 278,
    },
}
SECCOMP_ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7}  # AUDIT_ARCH_*

# Source text a Python child runs before it touches agent data (it can't import statebench: ``-I -S``). Defines
# ``lockdown()``, which raises OSError when the filter can't be installed (the child must then refuse to work).
SECCOMP_SOURCE = r'''
def lockdown():
    import ctypes, os
    machine = os.uname().machine
    allowed = ALLOWED.get(machine)
    if allowed is None:
        raise OSError(0, "no seccomp filter for " + machine)
    class Filter(ctypes.Structure):
        _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte),
                    ("k", ctypes.c_uint32)]
    class Prog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Filter))]
    LD, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
    ALLOW, ERRNO_EPERM, KILL = 0x7FFF0000, 0x00050000 | 1, 0x80000000
    nrs = sorted(set(allowed.values()))
    ins = [(LD, 0, 0, 4), (JEQ, 1, 0, ARCH[machine]), (RET, 0, 0, KILL), (LD, 0, 0, 0)]
    if machine == "x86_64":
        ins.append((JGE, 0, 1, 0x40000000))  # the x32 ABI: refused
        ins.append((RET, 0, 0, ERRNO_EPERM))
    n = len(nrs)
    for i, nr in enumerate(nrs):
        ins.append((JEQ, n - i, 0, nr))  # jump over the remaining checks and the EPERM return, to ALLOW
    ins.append((RET, 0, 0, ERRNO_EPERM))
    ins.append((RET, 0, 0, ALLOW))
    arr = (Filter * len(ins))(*[Filter(*x) for x in ins])
    prog = Prog(len(ins), ctypes.cast(arr, ctypes.POINTER(Filter)))
    libc = ctypes.CDLL(None, use_errno=True)
    ul = ctypes.c_ulong
    if libc.prctl(38, ul(1), ul(0), ul(0), ul(0)) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS")
    if libc.prctl(22, ul(2), ctypes.c_void_p(ctypes.addressof(prog)), ul(0), ul(0)) != 0:  # SECCOMP_MODE_FILTER
        raise OSError(ctypes.get_errno(), "PR_SET_SECCOMP")
'''


def seccomp_source() -> str:
    """``SECCOMP_SOURCE`` with its tables filled in: paste it into a child's script and call ``lockdown()``."""
    return f"ALLOWED = {SECCOMP_ALLOWED!r}\nARCH = {SECCOMP_ARCH!r}\n" + SECCOMP_SOURCE
