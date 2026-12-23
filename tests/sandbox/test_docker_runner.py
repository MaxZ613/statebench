"""DockerRunner: the same contract as LocalBashRunner, plus container lifecycle and cleanup."""

from __future__ import annotations

import _thread
import gc
import hashlib
import json
import threading
import time

import pytest

import statebench.runners.docker as dr
from statebench.core.types import Runner
from statebench.runners import run_actor
from statebench.core.types import Actor
from statebench.runners.docker import ContainerDead, DockerRunner
from statebench.runners.local import RunnerError
from statebench.sandbox import RUN_LABEL
from statebench.sandbox.docker_cli import DockerError, default_cli
from statebench.sandbox.images import Images
from tests.sandbox._helpers import containers_with_run, inst

pytestmark = pytest.mark.docker


def _agent_procs(r) -> list[str]:
    """Processes owned by agent, other than the ps that lists them and its wrapper."""
    out = r.run("ps -u agent -o pid=,args=").stdout
    return [ln.strip() for ln in out.splitlines()
            if ln.strip() and "ps -u agent" not in ln and "statebench-cmd" not in ln]


def test_is_a_runner_and_exposes_container_and_image_ids(make_runner, images, run_id):
    r = make_runner()
    assert isinstance(r, Runner)
    assert r.images == images and r.image_ids == {"agent": images.agent_id, "grader": images.grader_id}
    cli = default_cli()
    info = json.loads(cli.run(["inspect", r.container_id]).out)[0]
    assert info["Id"] == r.container_id
    assert info["Image"] == images.agent_id
    assert info["Config"]["Labels"][RUN_LABEL] == run_id
    assert r.container_id in containers_with_run(run_id)


def test_exit_codes_and_stream_capture(make_runner):
    r = make_runner()
    res = r.run("cat hello.txt; echo to-err >&2; exit 3", 20)
    assert (res.exit_code, res.stdout, res.stderr, res.timed_out, res.truncated) == (3, "hi\n", "to-err\n", False,
                                                                                       False)
    ok = r.run("true")
    assert ok.exit_code == 0 and ok.stdout == "" and ok.stderr == ""
    assert r.run("exit 255").exit_code == 255
    killed = r.run("kill -9 $$")
    assert killed.exit_code == 137 and not killed.timed_out and killed.stderr == ""  # 128 + SIGKILL, like bash


def test_commands_share_workspace_cwd_user_and_home(make_runner):
    r = make_runner()
    r.run("echo state > made.txt; echo h > ~/h.txt")
    res = r.run("pwd; id -u; id -g; echo $HOME; cat made.txt ~/h.txt")
    assert res.stdout.split() == ["/workspace", "1000", "1000", "/home/agent", "state", "h"]


def test_stdin_is_empty(make_runner):
    r = make_runner()
    t = time.monotonic()
    res = r.run("cat; read x; echo rc=$?", 10)
    assert res.stdout == "rc=1\n" and time.monotonic() - t < 8


def test_files_arrive_with_exact_bytes_and_modes(make_runner):
    data = {"a/b/crlf.txt": b"one\r\ntwo\n", "lf.sh": b"#!/bin/sh\necho x\n", "bin.dat": bytes(range(256)) * 4,
            "sp ace/ü.txt": "ü\n".encode(), "empty": b""}
    r = make_runner(files=data)
    listing = r.run("find . -mindepth 1 -printf '%P\\t%y\\t%m\\t%U\\t%G\\t%s\\n'").stdout
    stat = {f[0]: f[1:] for f in (ln.split("\t") for ln in listing.splitlines())}
    for rel, b in data.items():
        assert stat[rel] == ["f", "644", "1000", "1000", str(len(b))], rel
    for d in ("a", "a/b", "sp ace"):
        assert stat[d][:4] == ["d", "755", "1000", "1000"], d
    assert len(stat) == len(data) + 3  # nothing else in the workspace
    sums = r.run("find . -type f -printf '%P\\0' | xargs -0 sha256sum --").stdout
    got = {ln[66:]: ln[:64] for ln in sums.splitlines()}
    assert got == {rel: hashlib.sha256(b).hexdigest() for rel, b in data.items()}


def test_setup_runs_once_as_agent_before_commands(make_runner):
    r = make_runner(setup=["echo ran-$(id -u) >> setup.log", "echo second >> setup.log"])
    assert r.run("cat setup.log").stdout == "ran-1000\nsecond\n"
    run_actor(r, Actor(name="a", commands=("true",)))
    assert r.run("cat setup.log").stdout == "ran-1000\nsecond\n"


def test_failing_setup_raises_and_leaves_no_container(images, run_id, labels):
    with pytest.raises(RunnerError, match="setup command 1 failed"):
        DockerRunner(inst(setup=["true", "echo boom >&2; exit 4"]), images=images, run_id=run_id, labels=labels)
    assert containers_with_run(run_id) == []


def test_start_failure_leaves_no_container(images, run_id, labels):
    # Never pulled (--pull never): a missing image fails at once, with no download.
    bad = Images(agent_tag="statebench-agent:does-not-exist", agent_id="sha256:" + "0" * 64, grader_tag="g",
                 grader_id="y")
    t = time.monotonic()
    with pytest.raises(DockerError):
        DockerRunner(inst(), images=bad, run_id=run_id, labels=labels)
    assert time.monotonic() - t < 15
    assert containers_with_run(run_id) == []


@pytest.mark.parametrize("escape", [
    "kill -9 -1; sleep 300 >/dev/null 2>&1 &",  # kill everything it may signal, then leave a child
    "kill -9 $(ps -o ppid= -p $PPID) $PPID; setsid sleep 301 >/dev/null 2>&1 &",  # kill the wrapper by pid
    "kill -9 $(pgrep -x timeout); nohup sleep 302 >/dev/null 2>&1 &",
])
def test_a_hostile_command_cannot_stop_the_sweep(make_runner, escape):
    r = make_runner()
    res = r.run(escape, 20)
    assert not res.timed_out
    assert _agent_procs(r) == []
    assert not r.dead and r.run("echo alive").stdout == "alive\n"


def test_long_commands_and_shell_metacharacters_arrive_exactly(make_runner):
    r = make_runner()
    # ~100 KB: three times Windows' 32 K command-line limit, under Linux's 128 KiB limit for one argument.
    body = "".join(f"line {i} & | % ^ < > \" ' ` $HOME !x\n" for i in range(2400))
    res = r.run(f"cat > big.txt <<'EOF'\n{body}EOF\nsha256sum big.txt")
    assert res.exit_code == 0
    assert res.stdout.split()[0] == hashlib.sha256(body.encode()).hexdigest()
    assert r.run("printf '%s' \"$1\" ; echo \"[$0]\"").stdout == "[/bin/bash]\n"  # no stray arguments
    # Past 128 KiB: a plain failed command (like E2BIG in any shell), not a crashed runner.
    huge = r.run("true #" + "x" * 140_000)
    assert huge.exit_code == 126 and "Argument list too long" in huge.stderr and not r.dead
    assert r.run("echo alive").stdout == "alive\n"


def test_timeout_kills_the_command_and_leaves_no_process(make_runner):
    r = make_runner()
    t = time.monotonic()
    res = r.run("echo started; sleep 30; echo never", 1)
    took = time.monotonic() - t
    assert res.timed_out and res.exit_code == 124 and res.stdout == "started\n" and res.stderr == ""
    assert took < 10
    assert _agent_procs(r) == []
    assert not r.dead and r.run("echo alive").stdout == "alive\n"


def test_exit_124_by_itself_is_not_a_timeout(make_runner):
    res = make_runner().run("exit 124", 20)
    assert res.exit_code == 124 and not res.timed_out


def test_background_children_never_outlive_a_command(make_runner):
    r = make_runner()
    t = time.monotonic()
    res = r.run("sleep 300 & setsid sleep 301 & (trap '' HUP TERM; nohup sleep 302 >/dev/null 2>&1 &); echo bg", 20)
    assert res.stdout == "bg\n" and not res.timed_out
    assert time.monotonic() - t < 10  # a child holding the output pipe does not block the command
    assert _agent_procs(r) == []


def test_output_is_truncated_with_the_local_marker(make_runner, images, run_id, labels):
    r = DockerRunner(inst(), images=images, run_id=run_id, labels=labels, output_cap_bytes=100)
    try:
        res = r.run("head -c 1000 /dev/zero | tr '\\0' a; head -c 250 /dev/zero | tr '\\0' b >&2")
        assert res.truncated
        assert res.stdout == "a" * 100 + "\n[truncated 900 bytes]"
        assert res.stderr == "b" * 100 + "\n[truncated 150 bytes]"
        big = r.run("yes | head -c 50000000")  # 50 MB through the pipe, memory stays bounded
        assert big.truncated and big.stdout.endswith("[truncated 49999900 bytes]")
    finally:
        r.close()


def test_close_removes_the_container_and_is_idempotent(make_runner, run_id):
    r = make_runner()
    assert containers_with_run(run_id) == [r.container_id]
    r.close()
    r.close()
    assert containers_with_run(run_id) == []
    with pytest.raises(RunnerError, match="closed"):
        r.run("true")


def test_exception_inside_with_block_removes_the_container(images, run_id, labels):
    with pytest.raises(ZeroDivisionError):
        with DockerRunner(inst(), images=images, run_id=run_id, labels=labels) as r:
            assert containers_with_run(run_id) == [r.container_id]
            1 / 0
    assert containers_with_run(run_id) == []


def test_ctrl_c_during_a_command_removes_the_container(images, run_id, labels):
    timer = threading.Timer(2.0, _thread.interrupt_main)
    with pytest.raises(KeyboardInterrupt):
        with DockerRunner(inst(), images=images, run_id=run_id, labels=labels) as r:
            timer.start()
            r.run("sleep 6", 60)  # short: on Windows the interrupt may only land when the wait returns
    timer.cancel()
    assert containers_with_run(run_id) == []


def test_forgotten_runner_is_removed_when_collected(images, run_id, labels):
    r = DockerRunner(inst(), images=images, run_id=run_id, labels=labels)
    assert len(containers_with_run(run_id)) == 1
    del r
    gc.collect()
    assert containers_with_run(run_id) == []


def test_host_backstop_kills_the_container_and_reports_it_dead(make_runner, monkeypatch, run_id):
    r = make_runner()
    monkeypatch.setattr(dr, "BACKSTOP_GRACE_S", -9.0)  # host gives up after 1 s, before the in-container 10 s
    t = time.monotonic()
    res = r.run("sleep 60", 10)
    assert time.monotonic() - t < 8
    assert res.timed_out and res.exit_code == 124 and "host backstop" in res.stderr
    assert r.dead and not r.is_running()
    with pytest.raises(ContainerDead):
        r.run("true")
    r.close()
    assert containers_with_run(run_id) == []


def test_container_stopped_from_outside_is_reported_dead(make_runner):
    r = make_runner()
    default_cli().run(["kill", r.container_id])
    res = r.run("echo hi")
    assert res.exit_code != 0 and r.dead
    with pytest.raises(ContainerDead):
        r.run("echo hi")


def test_host_environment_does_not_reach_the_container(make_runner, monkeypatch):
    monkeypatch.setenv("STATEBENCH_HOST_SECRET", "sk-host-secret-123")
    monkeypatch.setenv("GIT_DIR", "/host/git")
    r = make_runner()
    env = r.run("env; cat /proc/1/environ 2>/dev/null | tr '\\0' '\\n'").stdout
    assert "sk-host-secret-123" not in env and "GIT_DIR" not in env
    assert "HIDDEN-PARAM-7f3a" not in env  # the instance's hidden params are never passed in


def test_parallel_runners_do_not_collide(make_runner):
    a, b = make_runner(), make_runner()
    assert a.container_id != b.container_id
    a.run("echo A > f")
    assert b.run("cat f 2>/dev/null || echo none").stdout == "none\n"
