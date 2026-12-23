"""Sandbox pieces that need no Docker: finding the CLI, error mapping, image tags and contexts, the files tar."""

from __future__ import annotations

import hashlib
import io
import os
import re
import tarfile

import pytest

import statebench.sandbox.docker_cli as dc
import statebench.sandbox.images as images
from statebench.runners.docker import files_tar
from statebench.sandbox.docker_cli import (DockerCLI, DockerError, DockerNotFound, DockerNotRunning, DockerResult,
                                           raise_for)

ROOT = images.REPO_ROOT


# -- finding docker ------------------------------------------------------------------------------------------------
def test_find_docker_prefers_path(monkeypatch):
    path = "C:/somewhere/docker.exe" if os.name == "nt" else "/somewhere/docker"
    monkeypatch.setattr(dc.shutil, "which", lambda name: path)
    assert dc.find_docker() == path


@pytest.mark.skipif(os.name != "nt", reason="Docker Desktop's per-user location is a Windows path")
def test_find_docker_falls_back_to_docker_desktop_per_user_location(monkeypatch, tmp_path):
    exe = tmp_path / "Programs" / "DockerDesktop" / "resources" / "bin" / "docker.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    monkeypatch.setattr(dc.shutil, "which", lambda name: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("ProgramW6432", str(tmp_path / "none"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "none"))
    assert dc.find_docker() == str(exe)
    # Its folder goes first on the CLI's PATH (the credential helper lives there).
    cli = DockerCLI()
    assert cli.env["PATH"].split(os.pathsep)[0] == str(exe.parent)


def test_no_docker_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(dc, "find_docker", lambda: None)
    with pytest.raises(DockerNotFound, match="not found"):
        DockerCLI()
    missing = DockerCLI(str(tmp_path / "no-docker.exe"))
    with pytest.raises(DockerNotFound):
        missing.run(["version"])
    ok, reason = missing.available()
    assert ok is False and "cannot start" in reason


def test_arguments_must_be_a_list_never_a_shell_string(tmp_path):
    cli = DockerCLI(str(tmp_path / "docker"))
    with pytest.raises(TypeError):
        cli.argv("ps -a")
    with pytest.raises(TypeError):
        cli.argv(["ps", 3])
    assert cli.argv(["ps", "-a"]) == [cli.path, "ps", "-a"]


def test_daemon_down_maps_to_docker_not_running():
    down = DockerResult(1, b"", b"error during connect: Get \"http://%2F%2F.%2Fpipe%2FdockerDesktopLinuxEngine\": "
                                b"open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.")
    with pytest.raises(DockerNotRunning, match="start Docker Desktop"):
        raise_for(["ps"], down)
    other = DockerResult(125, b"", b"docker: invalid reference format.")
    with pytest.raises(DockerError) as ei:
        raise_for(["run", "x"], other)
    assert not isinstance(ei.value, DockerNotRunning) and ei.value.returncode == 125


# -- images: pinning, tags, contexts -------------------------------------------------------------------------------
def test_base_image_is_pinned_by_digest_and_recorded_in_the_readme():
    with open(os.path.join(ROOT, "docker", "agent.Dockerfile"), encoding="utf-8") as f:
        froms = [ln for ln in f if ln.startswith("FROM ")]
    assert len(froms) == 1
    m = re.fullmatch(r"FROM python:3\.12-slim-bookworm@(sha256:[0-9a-f]{64})\n", froms[0])
    assert m, froms
    with open(os.path.join(ROOT, "docker", "README.md"), encoding="utf-8") as f:
        assert m.group(1) in f.read()


def test_no_syntax_directive_so_buildkit_downloads_no_frontend():
    for name in ("agent.Dockerfile", "grader.Dockerfile"):
        with open(os.path.join(ROOT, "docker", name), encoding="utf-8") as f:
            assert not any(re.match(r"#\s*syntax\s*=", ln, re.I) for ln in f), name


def test_tags_are_stable_and_follow_the_content():
    assert images.agent_tag() == images.agent_tag()
    assert images.grader_tag() == images.grader_tag()
    assert re.fullmatch(r"statebench-agent:[0-9a-f]{16}", images.agent_tag())
    ctx = {"Dockerfile": b"FROM x\n", "a/b.py": b"print(1)\n"}
    h = images.content_hash(ctx)
    assert images.content_hash(dict(reversed(list(ctx.items())))) == h  # order-independent
    assert images.content_hash({**ctx, "a/b.py": b"print(2)\n"}) != h  # a byte changes it
    assert images.content_hash({"Dockerfile": b"FROM x\n", "a/c.py": b"print(1)\n"}) != h  # a name changes it
    assert images.content_hash(ctx, "statebench-agent:aaa") != images.content_hash(ctx, "statebench-agent:bbb")
    # The grader tag follows the agent tag (a rebuilt agent image means a rebuilt grader image).
    assert images.grader_tag("statebench-agent:aaa") != images.grader_tag("statebench-agent:bbb")


def test_agent_context_is_the_dockerfile_alone():
    assert list(images.agent_context()) == ["Dockerfile"]


def test_grader_context_holds_core_and_grading_halves_only():
    srcs = images.grader_sources()
    names = set(srcs)
    assert "statebench/__init__.py" in names
    assert "statebench/core/grade_cli.py" in names and "statebench/core/snapshot.py" in names
    assert "statebench/tasks/toy_sum/grading.py" in names and "statebench/tasks/toy_sum/__init__.py" in names
    for n in names:
        parts = n.split("/")
        assert parts[0] == "statebench", n
        assert parts[1] in ("__init__.py", "core", "tasks"), n
        if parts[1] == "tasks" and len(parts) > 2:
            assert parts[-1] in ("__init__.py", "grading.py"), n
        assert "__pycache__" not in parts and n.endswith(".py"), n
    for bad in ("runners", "gate", "sandbox"):
        assert not any(f"/{bad}/" in n for n in names)
    assert not any(n.endswith("task.py") or n.endswith("cheats.md") for n in names)
    ctx = images.grader_context()
    assert set(ctx) == names | {"Dockerfile", "statebench.pth"}


def test_grader_context_picks_up_every_task_with_a_grading_half(tmp_path):
    pkg = tmp_path / "statebench"
    (pkg / "core").mkdir(parents=True)
    (pkg / "__init__.py").write_bytes(b"")
    (pkg / "core" / "__init__.py").write_bytes(b"")
    (pkg / "core" / "__pycache__").mkdir()
    (pkg / "core" / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"junk")
    for t in ("alpha", "beta"):
        (pkg / "tasks" / t).mkdir(parents=True)
        (pkg / "tasks" / t / "__init__.py").write_bytes(b"")
        (pkg / "tasks" / t / "grading.py").write_bytes(b"GRADER_VERSION = '1'\n")
        (pkg / "tasks" / t / "task.py").write_bytes(b"SECRET_HOST_HALF\n")
    (pkg / "tasks" / "__init__.py").write_bytes(b"")
    (pkg / "tasks" / "no_grader").mkdir()
    (pkg / "tasks" / "no_grader" / "task.py").write_bytes(b"x\n")
    srcs = images.grader_sources(str(pkg))
    assert sorted(srcs) == [
        "statebench/__init__.py", "statebench/core/__init__.py", "statebench/tasks/__init__.py",
        "statebench/tasks/alpha/__init__.py", "statebench/tasks/alpha/grading.py",
        "statebench/tasks/beta/__init__.py", "statebench/tasks/beta/grading.py",
    ]


def test_context_tar_is_deterministic_and_exact():
    ctx = {"Dockerfile": b"FROM x\n", "statebench/core/a.py": b"A\r\n"}
    t1, t2 = images.context_tar(ctx), images.context_tar(dict(reversed(list(ctx.items()))))
    assert t1 == t2
    with tarfile.open(fileobj=io.BytesIO(t1)) as tar:
        assert tar.extractfile("statebench/core/a.py").read() == b"A\r\n"
        assert {m.name for m in tar.getmembers()} == {"Dockerfile", "statebench", "statebench/core",
                                                      "statebench/core/a.py"}


# -- the runner's pieces -------------------------------------------------------------------------------------------
def test_files_tar_has_exact_bytes_modes_and_owner():
    files = {"a/b/crlf.txt": b"one\r\ntwo\n", "bin.dat": bytes(range(256)), "top.sh": b"#!/bin/sh\n"}
    data = files_tar(files, mtime=1_000_000)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = {m.name: m for m in tar.getmembers()}
        assert set(members) == {"a", "a/b", "a/b/crlf.txt", "bin.dat", "top.sh"}
        for rel, b in files.items():
            m = members[rel]
            assert m.isfile() and m.mode == 0o644 and m.uid == 1000 and m.gid == 1000 and m.mtime == 1_000_000
            assert hashlib.sha256(tar.extractfile(m).read()).digest() == hashlib.sha256(b).digest()
        assert members["a"].isdir() and members["a"].mode == 0o755


def test_files_tar_refuses_bad_paths():
    for bad in ("../x", "/etc/passwd", "a/../../b", "a\\b"):
        with pytest.raises(ValueError):
            files_tar({bad: b"x"})


def test_run_id_and_labels_are_validated_before_docker_is_touched():
    from statebench.runners.docker import DockerRunner
    from tests.sandbox._helpers import inst

    never = DockerCLI("never-started")
    for bad in ("", "a b", "x;rm", "ü", "a=b", "a\nb"):
        with pytest.raises(ValueError):
            DockerRunner(inst(), run_id=bad, cli=never)
        with pytest.raises(ValueError):
            DockerRunner(inst(), run_id="ok", labels={bad: "v"}, cli=never)
        with pytest.raises(ValueError):
            DockerRunner(inst(), run_id="ok", labels={"k": bad}, cli=never)
    with pytest.raises(ValueError, match="use run_id"):
        DockerRunner(inst(), run_id="ok", labels={"statebench.run": "other"}, cli=never)


def test_hardened_run_args_carry_every_flag_and_are_reusable_for_a_grader():
    from statebench.core.types import Limits
    from statebench.runners.docker import hardened_run_args

    args = hardened_run_args(Limits(), "sha256:abc", {"statebench.run": "r1"})
    joined = " ".join(args)
    for flag in ("--pull never", "--network none", "--cap-drop ALL", "--security-opt no-new-privileges",
                 "--read-only", "--memory 512m", "--memory-swap 512m", "--pids-limit 256", "--cgroupns private",
                 "--ulimit core=0",
                 "--user 65534:65534", "--label statebench.run=r1"):
        assert flag in joined, flag
    assert args[-3:] == ["sha256:abc", "sleep", "infinity"]
    assert joined.count("--cap-add") == 4
    grader = hardened_run_args(Limits(), "sha256:def", {"statebench.run": "r1"}, wrapper_caps=False,
                               command=("true",))
    assert "--cap-add" not in grader and grader[-2:] == ["sha256:def", "true"]
    with pytest.raises(ValueError):
        hardened_run_args(Limits(), "sha256:abc", {})
    with pytest.raises(ValueError):
        hardened_run_args(Limits(), "sha256:abc", {"statebench.run": "bad value"})


def test_limits_whose_tmpfs_would_eat_the_memory_cap_are_refused():
    from statebench.runners.docker import DockerRunner, tmpfs_total_mb
    from statebench.runners.local import RunnerError
    from tests.sandbox._helpers import inst

    assert tmpfs_total_mb(256) == 256 + 3 * 32 and tmpfs_total_mb(16) == 16 + 3 * 4
    with pytest.raises(RunnerError, match="tmpfs is held in memory"):
        DockerRunner(inst(disk_mb=400, memory_mb=512), cli=DockerCLI("never-started"))


@pytest.mark.skipif(os.name != "nt", reason="cmd.exe shims are a Windows thing")
def test_a_cmd_shim_on_path_is_never_used(monkeypatch, tmp_path):
    monkeypatch.setattr(dc.shutil, "which", lambda name: str(tmp_path / "docker.CMD"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none"))
    monkeypatch.setenv("ProgramW6432", str(tmp_path / "none"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "none"))
    assert dc.find_docker() is None


def test_a_missing_file_is_not_mistaken_for_docker_down():
    res = DockerResult(1, b"", b"open C:\\x\\Dockerfile: The system cannot find the file specified.")
    with pytest.raises(DockerError) as ei:
        raise_for(["build", "x"], res)
    assert not isinstance(ei.value, DockerNotRunning)


def test_every_tmpfs_caps_its_inodes_and_the_inodes_count_against_memory():
    """B1: without nr_inodes, ~350k empty files OOM the container instead of filling the disk."""
    from statebench.core.types import Limits
    from statebench.runners.docker import (INODE_COST_BYTES, MIN_INODES, hardened_run_args, inode_memory_mb,
                                           inodes_for)

    args = hardened_run_args(Limits(), "sha256:abc", {"statebench.run": "r1"})
    mounts = {a.split(":", 1)[0]: a.split(":", 1)[1] for a in args if a.startswith("/") and ":" in a}
    assert set(mounts) == {"/workspace", "/home/agent", "/tmp", "/dev/shm"} and "--shm-size" not in args
    assert f"nr_inodes={inodes_for(256)}" in mounts["/workspace"] and inodes_for(256) == 32768
    for small in ("/home/agent", "/tmp", "/dev/shm"):
        assert f"size=32m,nr_inodes={inodes_for(32)}" in mounts[small]
    assert inodes_for(1) == MIN_INODES
    assert inode_memory_mb(256) * 1024 * 1024 >= (inodes_for(256) + 3 * inodes_for(32)) * INODE_COST_BYTES


def test_grader_style_options_replace_the_defaults_without_list_surgery():
    from statebench.core.types import Limits
    from statebench.runners.docker import hardened_run_args

    args = hardened_run_args(Limits(), "sha256:abc", {"statebench.run": "r1"}, attached=True, user="1000:1000",
                             workdir="/", wrapper_caps=False, command=("true",))
    assert args[:3] == ["run", "-i", "--rm"] and "--detach" not in args
    assert args[args.index("--user") + 1] == "1000:1000" and args[args.index("--workdir") + 1] == "/"
    assert "--init" in args  # the agent container keeps docker-init
    no_init = hardened_run_args(Limits(), "sha256:abc", {"statebench.run": "r1"}, attached=True, user="1000:1000",
                                workdir="/", wrapper_caps=False, command=("true",), init=False)
    assert no_init == [a for a in args if a != "--init"]  # only --init differs
    for bad in ({"user": "root"}, {"user": "0:0 --privileged"}, {"workdir": "rel"}, {"workdir": "/a b"}):
        with pytest.raises(ValueError):
            hardened_run_args(Limits(), "sha256:abc", {"statebench.run": "r1"}, **bad)


def test_the_grader_container_runs_without_init_and_hands_the_instance_over_by_pipe():
    """Review S1/S2/S3: the relay is PID 1 (no docker-init holding the container's stdout), non-dumpable first, and
    the instance never lands in a file."""
    import inspect

    from statebench.sandbox import grade

    src = inspect.getsource(grade.grade_archive_raw)
    assert "init=False" in src
    first = [ln for ln in grade.UNPACK_SCRIPT.splitlines() if ln.strip() and not ln.lstrip().startswith("#")][:2]
    assert first == ["import ctypes", "if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE 0"]
    assert "instance.json" not in grade.UNPACK_SCRIPT and '"--instance", "-"' in grade.UNPACK_SCRIPT
    assert '"--sweep"' in grade.UNPACK_SCRIPT


class _ExportCLI:
    """``inspect`` answers ``running`` (or raises it, if an exception); ``exec cat`` gives ``events``."""

    def __init__(self, running, events):
        self.running = running
        self.events = events

    def run(self, args, **kw):
        if args[0] == "inspect":
            if isinstance(self.running, BaseException):
                raise self.running
            return DockerResult(0, (b"true" if self.running else b"false"), b"")
        return DockerResult(0, self.events.encode(), b"")


@pytest.mark.parametrize("exit_code, running, before, events, expected", [
    (137, True, (0, 0), "low 0\noom 1\noom_kill 1\n", "ExportOOM"),
    (137, True, (1, 1), "oom 1\noom_kill 1\n", "ExportFailed"),  # an earlier OOM (in the episode) isn't this one
    (137, True, (0, 0), "oom 0\noom_kill 1\n", "ExportFailed"),  # a kill without this cap's own OOM (VM-wide)
    (137, True, None, "oom 5\noom_kill 5\n", "ExportFailed"),  # no baseline: can't tell
    (2, True, (0, 0), "oom 3\noom_kill 3\n", "ExportFailed"),  # not a kill: tar failed for its own reasons
    (137, False, (0, 0), "", "ContainerDead"),  # the daemon says it stopped
    (137, DockerNotRunning("down"), (0, 0), "", "DockerNotRunning"),  # the daemon didn't answer: not the agent
])
def test_a_failed_export_is_named_by_what_happened(exit_code, running, before, events, expected):
    """B1/B2: only named kinds are the agent's doing; the rest is ExportFailed or a Docker error (callers raise)."""
    import statebench.runners.docker as rd

    runner = rd.DockerRunner.__new__(rd.DockerRunner)
    runner.cli = _ExportCLI(running, events)
    runner.container_id = "c" * 64
    runner.dead = False
    with pytest.raises(Exception) as ei:
        runner._raise_export_failure("/workspace", exit_code, "tar: boom", before)
    assert type(ei.value).__name__ == expected
    assert runner.dead == (expected == "ContainerDead")
    if expected == "ExportFailed":
        assert ei.value.exit_code == exit_code


def test_cpu_usage_reads_retry_a_refusal_then_fail_closed_and_a_host_timeout_is_not_the_agents():
    """s5h-j fix round 2: a read the container refuses (no pid room) is retried for ROOM_WAIT_S, then RunnerError
    (Env ends the episode as cpu_budget); a host-side timeout is retried, then DockerTimeout propagates (a harness
    error, not charged to the agent)."""
    import pytest

    from statebench.runners import docker as dk
    from statebench.runners.local import RunnerError
    from statebench.sandbox.docker_cli import DockerResult, DockerTimeout

    class Stub:
        dead = False

        def __init__(self, answers):
            self.answers = list(answers)
            self.calls = 0

        def exec_root(self, argv, timeout_s):
            self.calls += 1
            a = self.answers.pop(0) if self.answers else self.answers_default
            if isinstance(a, BaseException):
                raise a
            return a

    ok = DockerResult(0, b"usage_usec 2500000\nuser_usec 1\n", b"")
    refused = DockerResult(126, b"", b"no room")
    s = Stub([refused, refused, ok])
    assert dk.DockerRunner.cpu_usage_s(s) == 2.5 and s.calls == 3
    s = Stub([DockerTimeout("slow"), ok])
    assert dk.DockerRunner.cpu_usage_s(s) == 2.5
    s = Stub([])
    s.answers_default = DockerTimeout("slow")
    with pytest.raises(DockerTimeout):
        dk.DockerRunner.cpu_usage_s(s)
    assert s.calls == dk.CPU_READ_TRIES
    s = Stub([])
    s.answers_default = refused
    s.dead = True  # gives up at once instead of waiting ROOM_WAIT_S
    with pytest.raises(RunnerError):
        dk.DockerRunner.cpu_usage_s(s)
