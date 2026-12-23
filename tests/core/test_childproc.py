"""core.childproc: how isolated children start, end and are cut off, and how the grader protects itself from them.

Tests marked ``linux`` need a real Linux kernel (rlimits, sessions, prctl, seccomp, /proc): run them with
``tools/linux_tests.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

from statebench.core import childproc
from statebench.core.childproc import ChildLimits
from tests.core._helpers import CLI_HARNESS, SRC, make_instance, materialize

PY = childproc.python_argv()
linux = pytest.mark.linux


def _run(code: str, tmp_path, **kw):
    kw.setdefault("env", {})
    kw.setdefault("limits", None)
    kw.setdefault("timeout_s", 30)
    kw.setdefault("max_stdout", 1 << 20)
    return childproc.run([*PY, "-c", code], cwd=str(tmp_path), **kw)


# -- every platform ------------------------------------------------------------------------------------------------


def test_run_returns_stdout_and_feeds_stdin(tmp_path):
    got = _run("import sys; sys.stdout.write(sys.stdin.read()[::-1])", tmp_path, stdin=b"abc")
    assert got == childproc.ChildResult(0, b"cba")


def test_run_gives_the_child_exactly_the_environment_it_was_given(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEBENCH_SECRET_PARAM", "hidden-7f3a")
    got = _run("import os, json; print(json.dumps(dict(os.environ)))", tmp_path, env={"ONLY": "this"})
    env = json.loads(got.stdout)
    assert "STATEBENCH_SECRET_PARAM" not in env and env["ONLY"] == "this"
    assert set(env) - {"ONLY", "SYSTEMROOT"} <= {"LC_CTYPE"}  # Python may set LC_CTYPE itself (C locale coercion)


def test_run_starts_in_the_given_folder(tmp_path):
    got = _run("import os; print(os.getcwd())", tmp_path)
    assert os.path.samefile(got.stdout.decode().strip(), tmp_path)


def test_the_deadline_kills_a_spinning_child(tmp_path):
    start = time.monotonic()
    got = _run("while True: pass", tmp_path, timeout_s=0.5)
    assert got.timed_out and got.returncode != 0 and time.monotonic() - start < 10


def test_the_output_cap_kills_a_chatty_child(tmp_path):
    start = time.monotonic()
    got = _run("import sys\nwhile True: sys.stdout.write('x' * 65536)", tmp_path, max_stdout=100_000)
    assert got.overflow and not got.timed_out and len(got.stdout) == 100_000
    assert time.monotonic() - start < 10


def test_no_stdout_wanted_means_none_read(tmp_path):
    got = _run("print('x' * 100000)", tmp_path, max_stdout=0)
    assert got == childproc.ChildResult(0, b"")


def test_a_child_that_ignores_its_stdin_is_fine(tmp_path):
    got = _run("import os; os._exit(3)", tmp_path, stdin=b"x" * (1 << 20))
    assert got.returncode == 3


def test_python_children_skip_the_venv_launcher_on_windows():
    argv = childproc.python_argv()
    assert argv[1:] == ["-I", "-S", "-B"] and os.path.isfile(argv[0])
    if os.name == "nt" and getattr(sys, "_base_executable", None):
        assert os.path.samefile(argv[0], sys._base_executable)


def test_scratch_env_inherits_nothing(monkeypatch):
    monkeypatch.setenv("PATH", "/planted")
    env = childproc.scratch_env({"A": "1"})
    assert env == ({"A": "1", "SYSTEMROOT": env["SYSTEMROOT"]} if os.name == "nt" else {"A": "1"})


def test_non_dumpable_is_a_no_op_off_linux():
    if sys.platform.startswith("linux"):
        pytest.skip("Linux behaviour is tested below")
    assert childproc.make_non_dumpable() is False and childproc.is_dumpable() is None


# -- Linux: limits, sessions, descriptors ---------------------------------------------------------------------------


@linux
def test_the_memory_limit_ends_a_child_that_allocates(tmp_path):
    limits = ChildLimits(memory_bytes=256 * 1024 * 1024, cpu_s=30, file_bytes=1 << 20)
    got = _run("import sys\ntry:\n    x = bytearray(1 << 30)\nexcept MemoryError:\n    sys.exit(42)\nprint('got it')",
               tmp_path, limits=limits)
    assert got.returncode == 42 and got.stdout == b""


@linux
def test_the_cpu_limit_ends_a_child_that_spins(tmp_path):
    limits = ChildLimits(memory_bytes=256 * 1024 * 1024, cpu_s=1, file_bytes=1 << 20)
    start = time.monotonic()
    got = _run("while True: pass", tmp_path, limits=limits, timeout_s=30)
    assert not got.timed_out and got.returncode in (-24, -9)  # SIGXCPU at the soft limit (= hard: SIGKILL)
    assert time.monotonic() - start < 20


@linux
def test_the_file_size_limit_and_no_core_files(tmp_path):
    limits = ChildLimits(memory_bytes=256 * 1024 * 1024, cpu_s=30, file_bytes=1000, open_files=20)
    code = textwrap.dedent("""
        import resource, json
        out = {"core": resource.getrlimit(resource.RLIMIT_CORE), "nofile": resource.getrlimit(resource.RLIMIT_NOFILE)}
        try:
            with open("big", "wb") as f:
                f.write(b"x" * 5000)
            out["write"] = "ok"
        except OSError as exc:
            out["write"] = exc.errno
        print(json.dumps(out))
    """)
    got = json.loads(_run(code, tmp_path, limits=limits).stdout)
    assert got["core"] == [0, 0] and got["nofile"] == [20, 20] and got["write"] == 27  # EFBIG


@linux
def test_children_get_a_new_session_and_no_inherited_descriptors(tmp_path):
    r, w = os.pipe()
    os.set_inheritable(w, True)  # even a descriptor marked inheritable is closed (close_fds)
    try:
        code = f"import os, json; print(json.dumps([os.getsid(0) == os.getpid(), sorted(os.listdir('/proc/self/fd'))]))"
        new_session, fds = json.loads(_run(code, tmp_path).stdout)
    finally:
        os.close(r)
        os.close(w)
    assert new_session is True
    assert str(w) not in fds or w <= 2
    assert set(fds) <= {"0", "1", "2", "3"}  # stdin, stdout, stderr (+ the listing's own descriptor)


@linux
def test_kill_reaches_the_whole_group(tmp_path):
    code = textwrap.dedent("""
        import os, sys, time
        pid = os.fork()
        if pid == 0:
            time.sleep(60)
            os._exit(0)
        print(pid, flush=True)
        time.sleep(60)
    """)
    got = _run(code, tmp_path, timeout_s=1.0)
    grandchild = int(got.stdout.split()[0])
    assert got.timed_out
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            with open(f"/proc/{grandchild}/stat") as f:
                if f.read().split(")")[-1].split()[0] == "Z":
                    break
        except FileNotFoundError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the grandchild survived the group kill")


# -- Linux: the grader protects itself from its children -----------------------------------------------------------

# A stand-in for the grader: holds a secret in its environment and memory, optionally makes itself non-dumpable, then
# starts a child (through childproc) that tries to read it. Prints its own verdict on its stdout.
_PARENT = textwrap.dedent("""
    import json, os, sys
    sys.path.insert(0, sys.argv[1])
    from statebench.core import childproc
    SECRET = "HIDDEN-PARAM-" + "7f3a"
    if sys.argv[2] == "protect":
        childproc.make_non_dumpable()
    got = childproc.run([*childproc.python_argv(), "-c", sys.argv[3]], cwd="/", env={}, limits=None, timeout_s=30,
                        max_stdout=1 << 16)
    print(json.dumps({"child": json.loads(got.stdout), "dumpable": childproc.is_dumpable(), "verdict": "PARENT-OK"}))
""")
_SPY = """
import json, os
ppid = os.getppid()
out = {}
for what in ("mem", "environ", "maps"):
    try:
        with open("/proc/%d/%s" % (ppid, what), "rb") as f:
            out[what] = "read:" + str(b"HIDDEN-PARAM" in f.read(1 << 20))
    except OSError as exc:
        out[what] = "error:" + str(exc.errno)
try:  # the parent's stdout (a pipe): opening it would let the child write the parent's result line
    os.close(os.open("/proc/%d/fd/1" % ppid, os.O_WRONLY | os.O_NONBLOCK))
    out["fd/1"] = "opened"
except OSError as exc:
    out["fd/1"] = "error:" + str(exc.errno)
try:
    out["fd_list"] = len(os.listdir("/proc/%d/fd" % ppid))
except OSError as exc:
    out["fd_list"] = "error:" + str(exc.errno)
print(json.dumps(out))
"""


def _parent(mode: str, tmp_path) -> dict:
    env = dict(os.environ, SECRET_IN_ENV="HIDDEN-PARAM-7f3a")
    p = subprocess.run([sys.executable, "-c", _PARENT, str(SRC), mode, _SPY], env=env, capture_output=True, text=True,
                       timeout=60, cwd=str(tmp_path))
    assert p.returncode == 0, p.stderr
    lines = p.stdout.splitlines()
    assert len(lines) == 1
    return json.loads(lines[0])


@linux
def test_a_child_cannot_read_a_non_dumpable_parent(tmp_path):
    got = _parent("protect", tmp_path)
    assert got["verdict"] == "PARENT-OK" and got["dumpable"] is False
    for what in ("mem", "environ", "fd/1", "maps"):
        assert got["child"][what] == "error:13", (what, got)  # EACCES
    assert got["child"]["fd_list"] == "error:13"


@linux
def test_positive_control_a_dumpable_parent_is_readable(tmp_path):
    """Without the flag the same child reads the parent's environment: the test above is not vacuous."""
    got = _parent("open", tmp_path)
    assert got["dumpable"] is True
    assert got["child"]["environ"] == "read:True" and got["child"]["fd/1"] == "opened"
    assert isinstance(got["child"]["fd_list"], int)


_KILLER_GRADING = textwrap.dedent('''
    import os, sys
    from statebench.core import childproc
    from statebench.core.types import Check, GradeResult
    GRADER_VERSION = "killer-1"

    def grade(snapshot_dir, instance):
        mode = open(os.path.join(snapshot_dir, "files", "mode.txt")).read().strip()
        if mode == "kill":
            code = "import os, signal; os.kill(os.getppid(), signal.SIGKILL)"
            childproc.run([*childproc.python_argv(), "-c", code], cwd="/", env={}, limits=None, timeout_s=30)
        return GradeResult.finalize([Check("dumpable", True, repr(childproc.is_dumpable()))], [],
                                    grader_version=GRADER_VERSION, task=instance.task, seed=instance.seed)
''')


def _grade_with_child(tmp_path, mode: str) -> subprocess.CompletedProcess:
    tasks = tmp_path / "tasks" / "killer_task"
    tasks.mkdir(parents=True)
    (tasks / "__init__.py").write_text("", encoding="utf-8")
    (tasks / "grading.py").write_text(_KILLER_GRADING, encoding="utf-8")
    inst = make_instance(files={"mode.txt": mode.encode()}, task="killer_task")
    ws = materialize(inst, tmp_path / "ws")
    (tmp_path / "instance.json").write_text(inst.to_json(), encoding="utf-8")
    # The release gate's grader subprocess: python -I -c GRADE_CLI_HARNESS <src> ...
    return subprocess.run([sys.executable, "-I", "-c", CLI_HARNESS, str(SRC), "--task", "killer_task", "--instance",
                           str(tmp_path / "instance.json"), "--workspace", str(ws), "--out", str(tmp_path / "out"),
                           "--tasks-dir", str(tmp_path / "tasks")], capture_output=True, text=True, timeout=60,
                          cwd=str(tmp_path))


@linux
def test_the_grader_subprocess_is_non_dumpable_while_it_grades(tmp_path):
    p = _grade_with_child(tmp_path, "report")
    assert p.returncode == 0, p.stderr
    result = json.loads(p.stdout)
    assert result["checks"] == [{"name": "dumpable", "passed": True, "detail": "False"}]


@linux
def test_a_child_that_kills_the_grader_ends_as_a_crash_never_a_result(tmp_path):
    p = _grade_with_child(tmp_path, "kill")
    assert p.returncode == -9 and p.stdout == ""  # no result line: the gate fails the row, the host raises


# -- Linux: the seccomp filter a Python child installs on itself --------------------------------------------------

_LOCKED = childproc.seccomp_source() + textwrap.dedent("""
    import ctypes, errno, fcntl, json, os, socket, sys
    keep = os.open("/proc/self/status", os.O_RDONLY)  # opened before the filter: still readable after it
    libc = ctypes.CDLL(None, use_errno=True)  # loaded before the filter too
    MACHINE = os.uname().machine  # uname is not allowed after the filter
    LOCKED = True
    lockdown()
    out = {}
    def attempt(name, fn):
        try:
            fn()
            out[name] = "allowed"
        except OSError as exc:
            out[name] = errno.errorcode.get(exc.errno, str(exc.errno))
        except Exception as exc:  # anything else is named, so a failure says what broke
            out[name] = type(exc).__name__
    attempt("open", lambda: open("/etc/hostname", "rb"))
    attempt("open_proc_parent", lambda: open("/proc/%d/environ" % os.getppid(), "rb"))
    attempt("kill_parent", lambda: os.kill(os.getppid(), 0))
    if LOCKED:  # unfiltered, these would replace or duplicate this process
        attempt("exec", lambda: os.execv("/bin/true", ["/bin/true"]))
        attempt("fork", lambda: os.fork())
    attempt("socket", lambda: socket.socket(socket.AF_UNIX))
    attempt("mkdir", lambda: os.mkdir("x-seccomp"))  # in the test's own folder
    attempt("unlink", lambda: os.unlink("/tmp/nothing"))
    attempt("fcntl_setown", lambda: fcntl.fcntl(1, fcntl.F_SETOWN, os.getppid()))  # SIGIO at the grader
    if MACHINE == "x86_64":
        def x32_getpid():
            if libc.syscall(ctypes.c_long(0x40000000 | 39)) == -1:
                raise OSError(ctypes.get_errno(), "x32")
        attempt("x32", x32_getpid)
    attempt("read_held_fd", lambda: out.__setitem__("held", len(os.pread(keep, 100, 0)) > 0))
    attempt("compute", lambda: out.__setitem__("sum", sum(range(1000000))))
    attempt("alloc", lambda: out.__setitem__("big", len(bytearray(50 * 1024 * 1024))))  # memory management works
    os.write(1, json.dumps(out).encode())
    os._exit(0)
""")


@linux
def test_seccomp_leaves_a_child_only_its_own_descriptors(tmp_path):
    got = _run(_LOCKED, tmp_path)
    assert got.returncode == 0, got
    out = json.loads(got.stdout)
    for name in ("open", "open_proc_parent", "kill_parent", "exec", "fork", "socket", "mkdir", "unlink",
                 "fcntl_setown") + (("x32",) if os.uname().machine == "x86_64" else ()):
        assert out[name] == "EPERM", (name, out)
    assert (out["held"], out["sum"], out["big"]) == (True, 499999500000, 50 * 1024 * 1024), out


@linux
def test_seccomp_positive_control_without_lockdown(tmp_path):
    """The same attempts succeed without the filter: the test above is not vacuous."""
    unlocked = _LOCKED.replace("LOCKED = True\nlockdown()", "LOCKED = False")
    assert unlocked != _LOCKED
    got = _run(unlocked, tmp_path)
    assert got.returncode == 0, got
    out = json.loads(got.stdout)
    assert out["open"] == "allowed" and out["kill_parent"] == "allowed" and out["socket"] == "allowed"
    assert out["mkdir"] == "allowed" and out["open_proc_parent"] == "allowed" and out["fcntl_setown"] == "allowed"


# Dangerous system calls by number, per architecture (Linux uapi unistd tables). Review S6: the allow table is checked
# by number, not only by name, so a wrong number for an allowed name can't open one of these.
DENIED_NUMBERS = {
    "x86_64": {"open": 2, "ioctl": 16, "dup": 32, "dup2": 33, "socket": 41, "clone": 56, "fork": 57, "vfork": 58,
               "execve": 59, "kill": 62, "uname": 63, "fcntl": 72, "ptrace": 101, "setsid": 112, "personality": 135,
               "prctl": 157, "mount": 165, "tkill": 200, "tgkill": 234, "openat": 257, "unshare": 272, "dup3": 292,
               "perf_event_open": 298, "open_by_handle_at": 304, "setns": 308, "process_vm_readv": 310,
               "process_vm_writev": 311, "seccomp": 317, "memfd_create": 319, "bpf": 321, "execveat": 322,
               "userfaultfd": 323, "io_uring_setup": 425, "pidfd_open": 434, "clone3": 435},
    "aarch64": {"dup": 23, "dup3": 24, "fcntl": 25, "ioctl": 29, "mount": 40, "openat": 56, "personality": 92,
                "unshare": 97, "ptrace": 117, "kill": 129, "tkill": 130, "tgkill": 131, "setsid": 157, "uname": 160,
                "prctl": 167, "socket": 198, "clone": 220, "execve": 221, "perf_event_open": 241, "setns": 268,
                "process_vm_readv": 270, "process_vm_writev": 271, "seccomp": 277, "memfd_create": 279, "bpf": 280,
                "execveat": 281, "userfaultfd": 282, "io_uring_setup": 425, "pidfd_open": 434, "clone3": 435},
}


def test_seccomp_tables_are_consistent():
    assert set(childproc.SECCOMP_ALLOWED) == set(DENIED_NUMBERS)
    for arch, table in childproc.SECCOMP_ALLOWED.items():
        assert arch in childproc.SECCOMP_ARCH
        assert len(set(table.values())) == len(table)
        for banned in DENIED_NUMBERS[arch]:
            assert banned not in table, (arch, banned)
        clash = set(table.values()) & set(DENIED_NUMBERS[arch].values())
        assert not clash, (arch, clash)
        assert len(table) < 255  # BPF jump offsets are one byte


_PROBE = childproc.seccomp_source() + textwrap.dedent(r"""
    import ctypes, errno, json, mmap, os, sys
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    pp = os.getppid()
    MODE = sys.argv[1]
    lockdown()
    out = {}
    def sc(name, nr, *args):
        r = libc.syscall(ctypes.c_long(nr), *[ctypes.c_long(a) for a in args])
        out[name] = "ok" if r != -1 else errno.errorcode.get(ctypes.get_errno(), "?")
    if MODE == "calls":
        for name, nr, args in CALLS:
            sc(name, nr, *[pp if a == "PP" else a for a in args])
        r = libc.syscall(ctypes.c_long(9), ctypes.c_long(0), ctypes.c_long(4096), ctypes.c_long(3),
                         ctypes.c_long(0x22), ctypes.c_long(-1), ctypes.c_long(0))
        out["mmap_anon"] = "ok" if r not in (-1, 0) else "refused"
        os.write(1, json.dumps(out).encode())
        os._exit(0)
    # 32-bit getpid through int 0x80 from a 64-bit process (AUDIT_ARCH_I386): the filter kills the child.
    buf = mmap.mmap(-1, 4096, prot=7)
    buf.write(bytes([0xb8, 20, 0, 0, 0, 0xcd, 0x80, 0xc3]))  # mov eax, 20; int 0x80; ret
    f = ctypes.CFUNCTYPE(ctypes.c_int)(ctypes.addressof(ctypes.c_char.from_buffer(buf)))
    os.write(1, b"before;")
    f()
    os.write(1, b"survived")
    os._exit(0)
""")

# Review S6: the security reviewer's probe calls (x86_64 numbers; "PP" is the parent's pid).
_CALLS = [("ptrace_attach_parent", 101, (16, "PP", 0, 0)), ("process_vm_readv", 310, ("PP", 0, 0, 0, 0, 0)),
          ("io_uring_setup", 425, (4, 0)), ("memfd_create", 319, (0, 0)), ("clone3", 435, (0, 0)),
          ("clone", 56, (17, 0, 0, 0, 0)), ("prctl_set_dumpable", 157, (4, 1, 0, 0, 0)),
          ("personality", 135, (0xFFFFFFFF,)), ("pidfd_open", 434, ("PP", 0)), ("tgkill_parent", 234, ("PP", "PP", 0)),
          ("kill_parent", 62, ("PP", 0)), ("openat", 257, (-100, 0, 0)), ("open_by_handle_at", 304, (0, 0, 0)),
          ("dup", 32, (1,)), ("dup2", 33, (1, 5)), ("fcntl", 72, (1, 8, "PP")), ("ioctl_TIOCSTI", 16, (0, 0x5412, 0)),
          ("setsid", 112, ()), ("bpf", 321, (0, 0, 0)), ("userfaultfd", 323, (0,)),
          ("perf_event_open", 298, (0, 0, -1, -1, 0)), ("seccomp_again", 317, (1, 0, 0)), ("uname", 63, (0,))]


@linux
@pytest.mark.skipif(os.uname().machine != "x86_64" if hasattr(os, "uname") else True, reason="x86_64 numbers")
def test_seccomp_refuses_the_reviewers_probe_calls(tmp_path):
    probe = f"CALLS = {_CALLS!r}\n" + _PROBE
    got = childproc.run([*childproc.python_argv(), "-c", probe, "calls"], cwd=str(tmp_path), env={},
                        limits=None, timeout_s=30, max_stdout=1 << 16)
    assert got.returncode == 0, got
    out = json.loads(got.stdout)
    assert {k for k, v in out.items() if v != "EPERM"} == {"mmap_anon"} and out["mmap_anon"] == "ok", out
    got = childproc.run([*childproc.python_argv(), "-c", probe, "int80"], cwd=str(tmp_path), env={},
                        limits=None, timeout_s=30, max_stdout=1 << 16)
    assert got.stdout == b"before;" and got.returncode == -31, got  # SIGSYS: killed, not refused


# -- the sweep (review S3); the real one runs in the grader image: tests/sandbox/test_grader_attacks.py ------------


def test_the_sweep_is_off_outside_the_grader_container():
    """Turned on only with the relay as the parent (PID 1): never on the host, in the gate or under pytest."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from statebench.core import childproc; "
            "print(childproc.enable_sweep(), childproc.sweep_enabled())")
    got = subprocess.run([sys.executable, "-I", "-c", code, str(SRC)], capture_output=True, text=True, timeout=60)
    assert got.stdout.split() == ["False", "False"], got


def test_the_sweep_kills_every_other_process_but_the_live_ones(monkeypatch):
    kills = []
    monkeypatch.setattr(childproc.os, "kill", lambda pid, sig: kills.append((pid, int(sig))))
    monkeypatch.setattr(childproc, "_sweep_on", False)
    childproc.sweep()
    assert kills == []  # off: nothing
    monkeypatch.setattr(childproc, "_sweep_on", True)
    monkeypatch.setattr(childproc, "_live", set())
    childproc.sweep()
    assert kills == [(-1, 9)]  # nothing live: every process this uid may signal (PID 1 and the caller are spared)
    kills.clear()
    rounds = [[1, 50, 60, os.getpid()], [61], []]  # 61: forked by 60 before it died
    monkeypatch.setattr(childproc, "_uid_pids", lambda uid: rounds.pop(0))
    monkeypatch.setattr(childproc.os, "getuid", lambda: 1000, raising=False)
    childproc.register(50)
    try:
        childproc.sweep()
    finally:
        childproc.unregister(50)
    assert kills == [(60, 9), (61, 9)] and rounds == []  # 50 is live, 1 and the caller are spared


def test_enable_sweep_needs_linux_a_non_root_uid_and_the_relay_as_parent(monkeypatch):
    monkeypatch.setattr(childproc, "_sweep_on", False)
    monkeypatch.setattr(childproc, "LINUX", True)
    monkeypatch.setattr(childproc.os, "getuid", lambda: 1000, raising=False)
    relay = {"yes": False}
    monkeypatch.setattr(childproc, "_parent_is_the_relay", lambda: relay["yes"])
    assert childproc.enable_sweep() is False
    relay["yes"] = True
    monkeypatch.setattr(childproc.os, "getuid", lambda: 0, raising=False)
    assert childproc.enable_sweep() is False
    monkeypatch.setattr(childproc.os, "getuid", lambda: 1000, raising=False)
    assert childproc.enable_sweep() is True
    monkeypatch.setattr(childproc, "_sweep_on", False)  # never leave it on in the test process


def test_the_relay_carries_the_marker_the_guard_looks_for():
    from statebench.sandbox import grade

    assert grade.UNPACK_SCRIPT.startswith(childproc.RELAY_MARKER + "\n")
