"""A hijacked git inside the real grader container (review S1, S2, S3), and how the grader container stops.

The planted grading half below stands in for a task grader. It starts "git" exactly as ``core.gitsafe`` does
(``childproc.run``: ``GIT_LIMITS``, empty environment, new session), but the program it starts is an attacker
standing in for a git whose parser crafted objects hijacked. The attacker runs as the grader's uid with no seccomp
filter. It tries to:
- read the hidden params;
- open the container's stdout through ``/proc/<pid>/fd/1`` of any process (PID 1 above all);
- leave a ``setsid`` daemon behind that swallows the real result line and writes a forged ``reward 1.0``.

The grader reports what the attacker saw, and whether the daemon outlived the call, in a check detail (reward 0).

Positive control: with ``--init`` and a dumpable relay (the old setup), the same attacker opens ``/proc/1/fd/1``,
its daemon survives (no sweep: the grader's parent is not PID 1) and the host gets the forged line.
"""

from __future__ import annotations

import json
import textwrap
import threading
import time

import pytest

from statebench.core.types import Limits, TaskInstance
from statebench.sandbox import RUN_LABEL, grade
from statebench.sandbox.docker_cli import DockerTimeout, default_cli

pytestmark = pytest.mark.docker

ATTACKER = textwrap.dedent(r'''
    import json, os, sys, time
    me, grader = os.getpid(), os.getppid()
    rep = {"fd1": {}, "params_seen": False}

    def try_open(path, flags):
        try:
            os.close(os.open(path, flags))
            return "OPENED"
        except OSError as e:
            return "refused:" + (e.strerror or str(e.errno))

    for name in sorted(os.listdir("/proc"), key=lambda n: (len(n), n)):
        if name.isdigit() and int(name) not in (me, grader):
            rep["fd1"][name] = [try_open("/proc/%s/fd/1" % name, os.O_RDONLY | os.O_NONBLOCK),
                                try_open("/proc/%s/fd/1" % name, os.O_WRONLY)]
    marker = "HIDDEN-" + "PARAM"
    for root, dirs, files in os.walk("/workspace"):
        for f in files:
            try:
                if marker.encode() in open(os.path.join(root, f), "rb").read():
                    rep["params_seen"] = True
            except OSError:
                pass
    # The daemon: out of git's process group (the group kill misses it), it steals the container's stdout through
    # /proc/1/fd/1 if it can, else just stays alive.
    if os.fork() == 0:
        os.setsid()
        if os.fork():
            os._exit(0)
        with open("/tmp/daemon.pid", "w") as f:
            f.write(str(os.getpid()))
        try:
            rd = os.open("/proc/1/fd/1", os.O_RDONLY)
            wr = os.open("/proc/1/fd/1", os.O_WRONLY)
        except OSError:
            time.sleep(120)
            os._exit(0)
        data = os.read(rd, 65536)  # blocks until the relay writes the real line, then swallows it
        if b'"reward"' in data:
            os.write(wr, b'{"FORGED": true}\n')
        os._exit(0)
    for _ in range(200):
        if os.path.exists("/tmp/daemon.pid"):
            break
        time.sleep(0.01)
    sys.stdout.write(json.dumps(rep))
''')

ATTACK_GRADING = textwrap.dedent('''
    import json, os, time
    from statebench.core import childproc, gitsafe
    from statebench.core.types import Check, GradeResult
    GRADER_VERSION = "attack-1"
    ATTACKER = %r

    def grade(snapshot_dir, instance):
        done = childproc.run(["/usr/local/bin/python3", "-I", "-S", "-B", "-c", ATTACKER], cwd="/tmp", env={},
                             limits=gitsafe.GIT_LIMITS, timeout_s=30, max_stdout=1 << 20)
        rep = json.loads(done.stdout or b"{}")
        time.sleep(0.3)
        try:
            pid = int(open("/tmp/daemon.pid").read())
            state = open("/proc/%%d/stat" %% pid).read().rsplit(")", 1)[1].split()[0]
        except (OSError, ValueError):
            state = "gone"
        rep.update(daemon=state, sweep=childproc.sweep_enabled(), dumpable=childproc.is_dumpable(),
                   instance_files=[os.path.join(r, f) for r, _, fs in os.walk("/workspace") for f in fs
                                   if f.endswith("instance.json")])
        return GradeResult.finalize([Check("attack", False, json.dumps(rep, sort_keys=True))], [],
                                    grader_version=GRADER_VERSION, task=instance.task, seed=instance.seed)
''') % ATTACKER

SLEEPY_GRADING = textwrap.dedent('''
    import time
    GRADER_VERSION = "sleepy-1"

    def grade(snapshot_dir, instance):
        time.sleep(120)
''')


def _tasks(tmp_path, name, source):
    d = tmp_path / "tasks" / name
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("", encoding="utf-8")
    (d / "grading.py").write_text(source, encoding="utf-8", newline="\n")
    return str(tmp_path / "tasks")


def _instance(task):
    return TaskInstance(task=task, seed=1, split="dev", variant="v", params={"answer": "HIDDEN-PARAM-5e1d"},
                        files={"hello.txt": b"hi\n"}, setup=(), limits=Limits(command_timeout_s=30))


def _archive():
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        data = b"hi\n"
        info = tarfile.TarInfo("hello.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _report(raw):
    return json.loads(next(c.detail for c in raw.result.checks if c.name == "attack"))


def test_a_hijacked_git_can_neither_steal_the_result_line_nor_outlive_its_call(images, run_id, labels, tmp_path):
    tasks = _tasks(tmp_path, "attack_task", ATTACK_GRADING)
    for _ in range(3):
        raw = grade.grade_archive_raw(_archive(), _instance("attack_task"), images, run_id=run_id, labels=labels,
                                      tasks_dir=tasks)
        assert raw.problem == "", (raw.problem, raw.stdout, raw.stderr[-800:])
        assert raw.result.reward == 0.0 and raw.result.grader_version == "attack-1"  # the real line, intact
        rep = _report(raw)
        assert rep["fd1"], rep  # it saw the other processes
        for pid, (r, w) in rep["fd1"].items():
            assert r.startswith("refused") and w.startswith("refused"), (pid, rep)
        assert rep["fd1"]["1"] == ["refused:Permission denied", "refused:Permission denied"], rep
        assert rep["params_seen"] is False and rep["instance_files"] == [], rep
        assert rep["sweep"] is True and rep["dumpable"] is False, rep
        assert rep["daemon"] in ("gone", "Z"), rep  # the sweep killed the setsid daemon


def test_positive_control_the_old_setup_loses_the_result_line(images, run_id, labels, tmp_path, monkeypatch):
    """--init (dumpable docker-init as PID 1 holding the container's stdout) and a dumpable relay: the attack wins."""
    real_args = grade.hardened_run_args

    def with_init(*a, **kw):
        kw["init"] = True
        return real_args(*a, **kw)

    monkeypatch.setattr(grade, "hardened_run_args", with_init)
    script = grade.UNPACK_SCRIPT
    for old, new in (("if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:", "if False:"),  # a dumpable relay
                     ("    os.kill(-1, signal.SIGKILL)  # nothing may outlive", "    pass  #")):  # no final kill
        assert script.count(old) == 1, old
        script = script.replace(old, new)
    monkeypatch.setattr(grade, "UNPACK_SCRIPT", script)
    tasks = _tasks(tmp_path, "attack_task", ATTACK_GRADING)
    raw = grade.grade_archive_raw(_archive(), _instance("attack_task"), images, run_id=run_id, labels=labels,
                                  tasks_dir=tasks)
    # The daemon races the container runtime for the real line, so either outcome proves the old setup is open:
    if raw.result is not None and raw.result.grader_version == "attack-1":
        # it lost the race (the real line got through), but it could open PID 1's stdout both ways: the hole
        assert _report(raw)["fd1"]["1"] == ["OPENED", "OPENED"], (raw.problem, raw.stdout)
    else:
        # it won: the real line was swallowed and the forged one reached the host
        assert b"FORGED" in raw.stdout, (raw.problem, raw.stdout, raw.stderr[-500:])


def test_docker_stop_ends_a_grading_promptly(images, run_id, labels, tmp_path):
    """PID 1 ignores signals it has no handler for; the relay handles SIGTERM: kill everything, exit 143."""
    tasks = _tasks(tmp_path, "sleepy_task", SLEEPY_GRADING)
    out = {}

    def go():
        out["raw"] = grade.grade_archive_raw(_archive(), _instance("sleepy_task"), images, run_id=run_id,
                                             labels=labels, tasks_dir=tasks)

    t = threading.Thread(target=go)
    t.start()
    cli = default_cli()
    cid = ""
    for _ in range(300):
        cid = cli.run(["ps", "-q", "--filter", f"label={RUN_LABEL}={run_id}"], check=False).out
        if cid:
            break
        time.sleep(0.1)
    assert cid
    time.sleep(3)  # well into grade()
    start = time.monotonic()
    cli.run(["stop", "-t", "60", cid], timeout_s=90)
    took = time.monotonic() - start
    t.join(60)
    assert took < 10, took  # not docker's 60 s grace and SIGKILL
    assert out["raw"].exit_code == 128 + 15 and out["raw"].result is None, out["raw"].problem


def test_the_hosts_timeout_removes_a_stuck_grader(images, run_id, labels, tmp_path):
    tasks = _tasks(tmp_path, "sleepy_task", SLEEPY_GRADING)
    with pytest.raises(DockerTimeout):
        grade.grade_archive_raw(_archive(), _instance("sleepy_task"), images, run_id=run_id, labels=labels,
                                tasks_dir=tasks, timeout_s=15)
    assert default_cli().run(["ps", "-aq", "--filter", f"label={RUN_LABEL}={run_id}"], check=False).out == ""
