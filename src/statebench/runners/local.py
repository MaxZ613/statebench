"""LocalBashRunner: run bash commands in a temporary folder on the host.

**FOR OUR OWN SCRIPTED ACTORS ONLY (oracle, cheats, near-misses). NEVER FOR MODEL OUTPUT.** There is no sandbox: a
command runs with the user's own rights, network and files. Stage 2's Docker runner is the one for agents.

What it does: makes a temp folder, writes ``instance.files`` as exact bytes (no newline conversion), runs
``instance.setup`` once, then runs commands with ``bash -c`` in the workspace with a timeout. When a command ends
(normally or by timeout) its whole process tree is killed, so no background child outlives it (a process group on
POSIX, a Job Object on Windows, where Git Bash's fork emulation defeats parent-pid tree walks). stdout and stderr are each cut to ``output_cap_bytes`` with a visible ``[truncated N bytes]``
marker. ``close()`` (or leaving the ``with`` block, also on an exception) deletes the temp folder.

Environment: an allowlist (``PATH``, ``SystemRoot``, ``TEMP``/``TMP``/``TMPDIR``, ``COMSPEC``), never a copy of the
host's, so host secrets and host git state (``GIT_DIR``, ``GIT_INDEX_FILE``, ...) don't reach commands. Git is isolated
from the user's own config: ``HOME`` points at a scratch folder next to the workspace, ``GIT_CONFIG_GLOBAL`` /
``GIT_CONFIG_NOSYSTEM`` keep global and system config (hooks, signing) out. Setup commands that commit must pass an
identity themselves (``git -c user.name=... -c user.email=...``).

Bash: Git Bash on Windows (``Program Files\\Git\\bin\\bash.exe``; never WSL's ``System32\\bash.exe``), ``bash`` on
``PATH`` elsewhere. ``find_bash()`` returns ``None`` when there is none.
"""

from __future__ import annotations

import os
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time

from statebench.core.types import CommandResult, TaskInstance, check_relpath

DEFAULT_OUTPUT_CAP = 16 * 1024
# Host variables a command may see (compared upper-case). Everything else, every GIT_* included, is dropped.
_ENV_ALLOW = frozenset({"PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "COMSPEC"})
TIMEOUT_EXIT_CODE = 124  # what GNU timeout(1) uses
IS_WINDOWS = os.name == "nt"


class RunnerError(RuntimeError):
    """Setup failed, or the runner is used after close()."""


class BashNotFound(RunnerError):
    """No usable bash on this machine."""


def find_bash() -> str | None:
    """Path to a usable bash, or None."""
    if IS_WINDOWS:
        candidates = []
        for var in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
            base = os.environ.get(var)
            if base:
                candidates.append(os.path.join(base, "Git", "bin", "bash.exe"))
        local = os.environ.get("LOCALAPPDATA")
        if local:
            candidates.append(os.path.join(local, "Programs", "Git", "bin", "bash.exe"))
        for c in candidates:
            if os.path.isfile(c):
                return c
        found = shutil.which("bash")
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        # System32\bash.exe is WSL: a different filesystem view, not what we want.
        if found and not os.path.normcase(found).startswith(os.path.normcase(system_root)):
            return found
        return None
    found = shutil.which("bash")
    if found:
        return found
    return "/bin/bash" if os.path.isfile("/bin/bash") else None


def _rmtree(path: str) -> None:
    def onexc(func, p, exc):  # read-only files (git objects) block deletion on Windows
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
            func(p)
        except OSError:
            pass

    shutil.rmtree(path, onexc=onexc)


class _ProcessTree:
    """Start ``argv`` so that it and every descendant can be killed together.

    POSIX: a new session; the process group id is the leader's pid, ``killpg`` reaches every member. Known gap: a
    child that calls ``setsid`` itself leaves the group and survives (acceptable for our own scripted actors).
    Windows: a Job Object. Git Bash (MSYS) emulates fork/exec with fresh Windows processes whose Windows parent may
    already be gone, so ``taskkill /T`` (parent-pid walk) leaves orphans; a job holds every descendant regardless.
    The process starts suspended, joins the job, then resumes, so not even its first child can escape.
    """

    def __init__(self, argv: list[str], **popen_kwargs) -> None:
        self.job = None
        if IS_WINDOWS:
            self.job = _win_job_create()
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | _CREATE_SUSPENDED
            try:
                self.proc = subprocess.Popen(argv, creationflags=flags, **popen_kwargs)
                handle = int(self.proc._handle)  # Popen's process handle (Windows-only private attribute)
                _win_job_assign_and_resume(self.job, handle)
            except BaseException:
                if hasattr(self, "proc"):
                    self.proc.kill()
                _win_job_close(self.job)
                raise
        else:
            self.proc = subprocess.Popen(argv, start_new_session=True, **popen_kwargs)

    def wait_exit(self, timeout_s: float) -> bool:
        """Wait for the leader to exit; True if it did. On POSIX the leader is left unreaped (``WNOWAIT``)."""
        if IS_WINDOWS:
            try:
                self.proc.wait(timeout=timeout_s)
                return True
            except subprocess.TimeoutExpired:
                return False
        deadline = time.monotonic() + timeout_s
        while True:
            if os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is not None:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)

    def kill_all(self) -> None:
        """Kill the process and every descendant still running. Safe to call more than once."""
        if IS_WINDOWS:
            if self.job is not None:
                _win_job_terminate(self.job)
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def close(self) -> None:
        self.kill_all()
        if self.job is not None:
            _win_job_close(self.job)
            self.job = None


_CREATE_SUSPENDED = 0x00000004

if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.restype = ctypes.c_long

    _JobObjectExtendedLimitInformation = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    def _win_check(ok, what: str) -> None:
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error(), f"{what} failed")

    def _win_job_create():
        job = _kernel32.CreateJobObjectW(None, None)
        _win_check(job, "CreateJobObjectW")
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # If this Python process dies, closing its last job handle kills whatever is still running.
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = _kernel32.SetInformationJobObject(job, _JobObjectExtendedLimitInformation, ctypes.byref(info),
                                               ctypes.sizeof(info))
        if not ok:
            _kernel32.CloseHandle(job)
            _win_check(False, "SetInformationJobObject")
        return job

    def _win_job_assign_and_resume(job, handle: int) -> None:
        _win_check(_kernel32.AssignProcessToJobObject(job, handle), "AssignProcessToJobObject")
        status = _ntdll.NtResumeProcess(handle)
        if status != 0:
            raise OSError(f"NtResumeProcess failed (NTSTATUS {status & 0xFFFFFFFF:#x})")

    def _win_job_terminate(job) -> None:
        _kernel32.TerminateJobObject(job, TIMEOUT_EXIT_CODE)

    def _win_job_close(job) -> None:
        _kernel32.CloseHandle(job)


class _CappedReader(threading.Thread):
    """Drain a pipe, keeping the first ``cap`` bytes and counting the rest (no unbounded memory)."""

    def __init__(self, stream, cap: int) -> None:
        super().__init__(daemon=True)
        self.stream = stream
        self.cap = cap
        self.kept = bytearray()
        self.dropped = 0

    def run(self) -> None:
        try:
            while True:
                chunk = self.stream.read1(65536) if hasattr(self.stream, "read1") else self.stream.read(65536)
                if not chunk:
                    break
                room = self.cap - len(self.kept)
                if room > 0:
                    self.kept += chunk[:room]
                self.dropped += max(0, len(chunk) - max(room, 0))
        except (OSError, ValueError):
            pass

    def text(self) -> str:
        out = bytes(self.kept).decode("utf-8", errors="replace")
        if self.dropped:
            out += f"\n[truncated {self.dropped} bytes]"
        return out


class LocalBashRunner:
    """Runs scripted-actor commands in a temp workspace. See the module docstring: our own actors only."""

    def __init__(self, instance: TaskInstance, *, output_cap_bytes: int = DEFAULT_OUTPUT_CAP,
                 bash: str | None = None) -> None:
        self.bash = bash or find_bash()
        if not self.bash:
            raise BashNotFound("no bash found (install Git for Windows, or bash on PATH)")
        self.instance = instance
        self.output_cap_bytes = output_cap_bytes
        self.root = tempfile.mkdtemp(prefix="statebench-local-")
        self.workspace = os.path.join(self.root, "workspace")
        self.home = os.path.join(self.root, "home")
        self._closed = False
        try:
            os.mkdir(self.workspace)
            os.mkdir(self.home)
            self._write_files()
            self._run_setup()
        except BaseException:
            self.close()
            raise

    # -- lifecycle ---------------------------------------------------------------------------------------------
    def __enter__(self) -> LocalBashRunner:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if os.path.isdir(self.root):
            _rmtree(self.root)

    # -- setup ---------------------------------------------------------------------------------------------------
    def _write_files(self) -> None:
        for rel, data in sorted(self.instance.files.items()):
            check_relpath(rel)
            dest = os.path.join(self.workspace, *rel.split("/"))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as f:  # binary: exact bytes, never CRLF
                f.write(data)

    def _run_setup(self) -> None:
        for i, cmd in enumerate(self.instance.setup):
            res = self.run(cmd, self.instance.limits.command_timeout_s)
            if res.timed_out or res.exit_code != 0:
                raise RunnerError(f"setup command {i} failed (exit {res.exit_code}, timed_out={res.timed_out}): "
                                  f"{res.stderr[-500:]}")

    def _env(self) -> dict[str, str]:
        # Allowlist, not a copy: host secrets (API keys) and host git state (GIT_DIR, GIT_INDEX_FILE from a hook, ...)
        # must not reach the commands.
        env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_ALLOW}
        env.update({
            "HOME": self.home,
            "GIT_CONFIG_GLOBAL": "/dev/null",  # git for Windows maps this too
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "LC_ALL": "C.UTF-8",
        })
        if IS_WINDOWS:
            env["USERPROFILE"] = self.home
        return env

    # -- commands ------------------------------------------------------------------------------------------------
    def run(self, command: str, timeout_s: float | None = None) -> CommandResult:
        """Run one bash command in the workspace. ``timeout_s`` defaults to the instance's ``command_timeout_s``."""
        if self._closed:
            raise RunnerError("runner is closed")
        if timeout_s is None:
            timeout_s = self.instance.limits.command_timeout_s
        tree = _ProcessTree(
            [self.bash, "-c", command], cwd=self.workspace, env=self._env(),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        proc = tree.proc
        readers = [_CappedReader(proc.stdout, self.output_cap_bytes), _CappedReader(proc.stderr, self.output_cap_bytes)]
        for r in readers:
            r.start()
        try:
            timed_out = not tree.wait_exit(timeout_s)
        finally:
            # Always, also after a normal exit: nothing a command started outlives it (a leftover background child
            # would also hold the pipes open and block the readers). On POSIX the leader is not reaped yet, so its
            # pid (the group id) cannot have been reused when we kill the group.
            tree.close()
            exit_code = proc.wait()
            deadline = time.monotonic() + 10
            for r in readers:
                r.join(max(0.0, deadline - time.monotonic()))
            # On Windows, closing under a reader still blocked in read() would block us too; on POSIX it is safe.
            if not IS_WINDOWS or not any(r.is_alive() for r in readers):
                proc.stdout.close()
                proc.stderr.close()
        if timed_out:
            exit_code = TIMEOUT_EXIT_CODE
        elif exit_code < 0:
            exit_code = 128 - exit_code  # killed by a signal: report like bash does (128 + signal)
        return CommandResult(
            exit_code=exit_code,
            stdout=readers[0].text(),
            stderr=readers[1].text(),
            timed_out=timed_out,
            truncated=any(r.dropped for r in readers),
        )

