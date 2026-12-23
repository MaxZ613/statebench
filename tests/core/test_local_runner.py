"""LocalBashRunner (our scripted actors only). Skipped with a reason when the machine has no bash."""

import os
import time

import pytest

import statebench.runners.local as local
from statebench.core.types import Limits, TaskInstance
from statebench.runners.local import LocalBashRunner, RunnerError, find_bash

BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="no bash on this machine (Git Bash on Windows, bash on Linux)")


def _inst(files=None, setup=(), timeout=20):
    return TaskInstance(
        task="runner_demo", seed=1, split="dev", variant="v", params={"answer": "HIDDEN-PARAM-7f3a"},
        files=files if files is not None else {"hello.txt": b"hi\n"}, setup=setup,
        limits=Limits(command_timeout_s=timeout),
    )


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x00100000 | 0x1000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: still running
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie is dead for our purposes
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def test_find_bash_never_returns_wsl():
    if os.name == "nt":
        assert "system32" not in BASH.lower()


def test_exit_codes_and_stream_capture():
    with LocalBashRunner(_inst()) as r:
        res = r.run("cat hello.txt; echo to-err >&2; exit 3", 20)
        assert res.exit_code == 3
        assert res.stdout == "hi\n" and res.stderr == "to-err\n"
        assert not res.timed_out and not res.truncated
        ok = r.run("true")
        assert ok.exit_code == 0 and ok.stdout == "" and ok.stderr == ""
        assert r.run("exit 255").exit_code == 255


def test_commands_share_the_workspace_and_cwd_is_it():
    with LocalBashRunner(_inst()) as r:
        r.run("echo state > made.txt")
        assert r.run("cat made.txt").stdout == "state\n"
        assert os.path.isfile(os.path.join(r.workspace, "made.txt"))


def test_files_written_as_exact_bytes():
    data = {"a/b/crlf.txt": b"one\r\ntwo\n", "lf.sh": b"#!/bin/sh\necho x\n", "bin.dat": bytes(range(256))}
    with LocalBashRunner(_inst(files=data)) as r:
        for rel, b in data.items():
            with open(os.path.join(r.workspace, *rel.split("/")), "rb") as f:
                assert f.read() == b, rel
        assert r.run("wc -c < lf.sh").stdout.strip() == str(len(data["lf.sh"]))


def test_setup_runs_once_before_commands():
    with LocalBashRunner(_inst(setup=["echo ran >> setup.log", "echo second >> setup.log"])) as r:
        r.run("true")
        r.run("true")
        assert r.run("cat setup.log").stdout == "ran\nsecond\n"


def test_setup_git_ignores_user_config():
    with LocalBashRunner(_inst(setup=["git config --global --list > global.txt 2>&1 || true"])) as r:
        with open(os.path.join(r.workspace, "global.txt"), encoding="utf-8", errors="replace") as f:
            assert "user.email" not in f.read()


def test_failing_setup_raises_and_cleans_up(monkeypatch):
    made = []
    real = local.tempfile.mkdtemp

    def mkdtemp(*a, **k):
        made.append(real(*a, **k))
        return made[-1]

    monkeypatch.setattr(local.tempfile, "mkdtemp", mkdtemp)
    with pytest.raises(RunnerError):
        LocalBashRunner(_inst(setup=["exit 7"]))
    assert made and not os.path.exists(made[0])


def test_temp_folder_removed_on_close_and_on_exception():
    r = LocalBashRunner(_inst())
    root = r.root
    r.run("mkdir -p d && echo x > d/f && chmod 444 d/f")  # read-only content must not block cleanup
    r.close()
    assert not os.path.exists(root)
    r.close()  # idempotent
    with pytest.raises(RunnerError):
        r.run("true")

    with pytest.raises(ZeroDivisionError):
        with LocalBashRunner(_inst()) as r2:
            root2 = r2.root
            r2.run("echo y > y.txt")
            1 / 0
    assert not os.path.exists(root2)


def test_output_truncated_with_visible_marker():
    with LocalBashRunner(_inst(), output_cap_bytes=1000) as r:
        res = r.run("head -c 100000 /dev/zero | tr '\\0' a; head -c 1500 /dev/zero | tr '\\0' e >&2")
        assert res.truncated and not res.timed_out and res.exit_code == 0
        assert res.stdout == "a" * 1000 + "\n[truncated 99000 bytes]"
        assert res.stderr == "e" * 1000 + "\n[truncated 500 bytes]"
        small = r.run("printf abc")
        assert small.stdout == "abc" and not small.truncated


def test_timeout_kills_the_process_tree():
    # Print the child's real OS pid, then wait on it; the timeout must kill both bash and the sleep.
    pid_cmd = "cat /proc/$!/winpid" if os.name == "nt" else "echo $!"
    with LocalBashRunner(_inst()) as r:
        t0 = time.monotonic()
        res = r.run(f"sleep 60 & {pid_cmd}; wait", timeout_s=2)
        elapsed = time.monotonic() - t0
    assert res.timed_out and res.exit_code == local.TIMEOUT_EXIT_CODE
    assert elapsed < 20
    pid = int(res.stdout.strip().splitlines()[0])
    deadline = time.monotonic() + 10
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not _alive(pid), f"orphan sleep left running (pid {pid})"


def test_background_child_does_not_outlive_its_command():
    pid_cmd = "cat /proc/$!/winpid" if os.name == "nt" else "echo $!"
    with LocalBashRunner(_inst()) as r:
        t0 = time.monotonic()
        res = r.run(f"sleep 60 > /dev/null 2>&1 & {pid_cmd}", timeout_s=20)
        assert time.monotonic() - t0 < 15
        assert res.exit_code == 0 and not res.timed_out
        pid = int(res.stdout.strip())
        deadline = time.monotonic() + 10
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not _alive(pid)


def test_default_timeout_comes_from_limits():
    with LocalBashRunner(_inst(timeout=1)) as r:
        res = r.run("sleep 30")
    assert res.timed_out


def test_poisoned_host_env_reaches_neither_setup_nor_commands(tmp_path, monkeypatch):
    """A host secret and host git state (as a git hook would set them) must not leak into the runner."""
    host_index = tmp_path / "host_index"
    host_git_dir = tmp_path / "host.git"
    monkeypatch.setenv("STATEBENCH_TEST_SECRET", "SECRET-7f3a")
    monkeypatch.setenv("GIT_INDEX_FILE", str(host_index))
    monkeypatch.setenv("GIT_DIR", str(host_git_dir))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))
    setup = ["git init -q && git add hello.txt && git -c user.name=t -c user.email=t@e commit -qm init"]
    with LocalBashRunner(_inst(setup=setup)) as r:
        env_out = r.run("env").stdout
        log = r.run("git log --oneline")
        assert os.path.isdir(os.path.join(r.workspace, ".git"))
    assert "SECRET-7f3a" not in env_out
    assert "GIT_INDEX_FILE" not in env_out and "GIT_DIR=" not in env_out and "GIT_WORK_TREE" not in env_out
    assert log.exit_code == 0 and "init" in log.stdout
    assert not host_index.exists() and not host_git_dir.exists()


def test_run_actor_runs_every_command_in_order():
    from statebench.core.types import Actor, Runner
    from statebench.runners import run_actor
    with LocalBashRunner(_inst()) as r:
        assert isinstance(r, Runner)
        results = run_actor(r, Actor("demo", ["echo one > a", "exit 4", "cat a"]))
    assert [x.exit_code for x in results] == [0, 4, 0]
    assert results[2].stdout == "one\n"


def test_run_actor_with_a_fake_runner():
    from statebench.core.types import Actor, CommandResult, Runner
    from statebench.runners import run_actor

    class Fake:
        def __init__(self):
            self.seen = []

        def run(self, command, timeout_s=None):
            self.seen.append((command, timeout_s))
            return CommandResult(exit_code=0, stdout=command, stderr="")

    fake = Fake()
    assert isinstance(fake, Runner)
    out = run_actor(fake, Actor("a", ["x", "y"]))
    assert [o.stdout for o in out] == ["x", "y"] and fake.seen == [("x", None), ("y", None)]
