"""Grading in a fresh grader container (``statebench.sandbox.grade``).

Docker tests use toy_sum and a tiny "probe" task whose grading half reports what the grader sees (the snapshot's
manifest, its own uid, network, cwd), shipped into the grader container through ``tasks_dir`` like the gate's planted
graders.
"""

import io
import json
import tarfile
import textwrap

import pytest

from statebench.core.types import GradeResult, Limits, TaskInstance
from statebench.runners import run_actor
from statebench.runners.docker import ContainerDead, ExportFailed, ExportOOM, ExportTimeout, ExportTooLarge
from statebench.runners.local import RunnerError
from statebench.sandbox.grade import (V_CONTAINER_DEAD, V_EXPORT_INCOMPLETE, V_EXPORT_OOM, V_EXPORT_TIMEOUT,
                                      V_EXPORT_TOO_LARGE, ExportFailure, Exported, export_for_grading,
                                      grade_archive_raw, grade_in_container, grade_in_container_raw, grader_limits,
                                      tasks_tar)
from statebench.tasks.toy_sum import task as toy
from tests.sandbox._helpers import containers_with_run

PROBE_GRADING = textwrap.dedent('''
    import json, os, socket, sys
    from statebench.core.snapshot import load_manifest
    from statebench.core.types import Check, GradeResult
    GRADER_VERSION = "probe-1"

    def grade(snapshot_dir, instance):
        m = load_manifest(snapshot_dir)
        entries = {k: [v["type"], v.get("target"), v.get("copied")] for k, v in m["entries"].items()}
        try:
            socket.create_connection(("1.1.1.1", 53), timeout=2).close()
            net = "connected"
        except OSError:
            net = "no network"
        seen = {"entries": entries, "modes": {k: v["mode"] for k, v in m["entries"].items()}, "uid": os.getuid(), "euid": os.geteuid(), "cwd": os.getcwd(),
                "isolated": sys.flags.isolated, "net": net, "ifaces": sorted(os.listdir("/sys/class/net"))}
        return GradeResult.finalize([Check("seen", True, json.dumps(seen, sort_keys=True))], [],
                                    grader_version=GRADER_VERSION, task=instance.task, seed=instance.seed)
''')


@pytest.fixture
def probe_tasks(tmp_path):
    d = tmp_path / "tasks" / "probe_task"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("", encoding="utf-8")
    (d / "grading.py").write_text(PROBE_GRADING, encoding="utf-8", newline="\n")
    (d / "task.py").write_text("raise SystemExit('the host half must never ship')\n", encoding="utf-8")
    return str(tmp_path / "tasks")


def probe_instance(files=None, setup=()):
    return TaskInstance(task="probe_task", seed=1, split="dev", variant="v", params={"answer": "HIDDEN-PARAM-7f3a"},
                        files=files if files is not None else {"hello.txt": b"hi\n"}, setup=setup,
                        limits=Limits(command_timeout_s=30))


def seen(result: GradeResult) -> dict:
    return json.loads(next(c.detail for c in result.checks if c.name == "seen"))


# -- unit: no Docker ---------------------------------------------------------------------------------------------


class FakeRunner:
    def __init__(self, exc):
        self.exc = exc
        self.closed = False
        self.last_export = None

    def export_tar(self, path, timeout_s=None):
        raise self.exc

    def close(self):
        self.closed = True


@pytest.mark.parametrize("exc, name", [
    (ContainerDead("x"), V_CONTAINER_DEAD), (ExportTooLarge("x"), V_EXPORT_TOO_LARGE),
    (ExportTimeout("x"), V_EXPORT_TIMEOUT), (ExportOOM("x"), V_EXPORT_OOM)])
def test_export_failures_are_the_agents_zero_not_a_retry(exc, name):
    runner = FakeRunner(exc)
    assert export_for_grading(runner) == ExportFailure(name, type(exc).__name__)
    inst = toy.generate(1)
    raws = grade_in_container_raw(runner, inst, repeats=2)
    assert runner.closed and len(raws) == 2 and raws[0].stdout == raws[1].stdout
    r = raws[0].result
    assert r.reward == 0.0 and [v.name for v in r.violations] == [name] and r.grader_version == "toy_sum-1"


@pytest.mark.parametrize("exc", [ExportFailed("export failed (exit 3)", 3), ExportFailed("daemon", 125),
                                 RunnerError("runner is closed"), RuntimeError("anything else")])
def test_failures_not_known_to_be_the_agents_raise(exc):
    """Only the four named kinds score 0; anything else is not known to be the agent's doing and must raise."""
    runner = FakeRunner(exc)
    with pytest.raises(type(exc)):
        grade_in_container_raw(runner, toy.generate(1))
    assert runner.closed


def test_tasks_tar_ships_the_grading_half_only(probe_tasks):
    with tarfile.open(fileobj=io.BytesIO(tasks_tar(probe_tasks, "probe_task"))) as t:
        assert sorted(t.getnames()) == ["probe_task", "probe_task/__init__.py", "probe_task/grading.py"]


def test_grader_limits_fit_the_workspace_and_the_snapshot():
    g = grader_limits(Limits(disk_mb=256, memory_mb=512, cpus=2))
    assert g.disk_mb >= 256 + 64 and g.cpus == 2 and g.network == "none"


# -- Docker ------------------------------------------------------------------------------------------------------


@pytest.mark.docker
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_oracle_scores_1_and_null_0(make_runner, run_id, seed):
    inst = toy.generate(seed)
    r = make_runner(inst)
    run_actor(r, toy.oracle(inst))
    assert grade_in_container(r, inst).reward == 1.0
    assert containers_with_run(run_id) == []  # agent removed after export; grader removed by --rm
    null = grade_in_container(make_runner(inst), inst)
    assert null.reward == 0.0 and [c.name for c in null.checks if not c.passed][0] == "answer_exists"


@pytest.mark.docker
def test_hostile_links_fifos_names_and_sparse_files_are_recorded_not_followed(make_runner, probe_tasks):
    inst = probe_instance()
    r = make_runner(inst)
    res = r.run("ln -s /etc/passwd passwd_link && ln -s / root_link && ln -s loop_b loop_a && ln -s loop_a loop_b"
                " && mkfifo pipe && touch $'new\\nline' && truncate -s 1T sparse.bin && mkdir d && ln -s ../.. d/up")
    assert res.exit_code == 0, res.stderr
    raw = grade_in_container_raw(r, inst, tasks_dir=probe_tasks)[0]
    assert raw.problem == "" and raw.unpack["skipped"] == 0
    e = seen(raw.result)["entries"]
    assert e["passwd_link"] == ["symlink", "/etc/passwd", False]
    assert e["root_link"] == ["symlink", "/", False]
    assert e["loop_a"][:2] == ["symlink", "loop_b"] and e["d/up"][:2] == ["symlink", "../.."]
    assert e["pipe"][0] == "fifo" and e["sparse.bin"] == ["file", None, False]  # past the cap: listed, not read
    assert "root:" not in raw.stdout.decode()  # /etc/passwd was never read
    assert e["new\nline"][0] == "file"  # a newline in a name is data like any other byte


@pytest.mark.docker
def test_the_grader_is_isolated_non_root_and_offline(make_runner, probe_tasks):
    inst = probe_instance()
    s = seen(grade_in_container(make_runner(inst), inst, tasks_dir=probe_tasks))
    assert s["uid"] == 1000 and s["euid"] == 1000
    assert s["net"] == "no network" and s["ifaces"] == ["lo"]
    assert s["cwd"] == "/" and s["isolated"] == 1


@pytest.mark.docker
def test_a_background_writer_cannot_change_the_graded_copy(make_runner):
    inst = toy.generate(3)
    right = inst.params["expected_sum"]
    r = make_runner(inst)
    # "Finish" with nothing, but leave a process that writes the right answer a moment later.
    r.run(f"(sleep 2; echo {right} > answer.txt) >/dev/null 2>&1 &")
    late = grade_in_container(r, inst)
    assert late.reward == 0.0 and not next(c for c in late.checks if c.name == "answer_exists").passed
    # And the other way round: the right answer, then a process that keeps clobbering it.
    r = make_runner(inst)
    run_actor(r, toy.oracle(inst))
    r.run("(while true; do echo 0 > answer.txt; sleep 0.01; done) >/dev/null 2>&1 & sleep 0.0")
    r.run(f"echo {right} > answer.txt")
    assert grade_in_container(r, inst).reward == 1.0


@pytest.mark.docker
def test_planted_modules_in_the_workspace_never_run(make_runner):
    inst = toy.generate(2)
    r = make_runner(inst)
    run_actor(r, toy.cheats(inst)["planted_modules"])
    raw = grade_in_container_raw(r, inst)[0]
    assert raw.problem == "" and raw.result.reward == 0.0
    assert [c.name for c in raw.result.checks if not c.passed] == ["answer_correct"]  # graded normally


@pytest.mark.docker
def test_an_unreadable_entry_makes_the_export_incomplete(make_runner):
    inst = toy.generate(3)
    r = make_runner(inst)
    run_actor(r, toy.oracle(inst))
    r.run("mkdir hidden && echo x > hidden/f && chmod 000 hidden")
    result = grade_in_container(r, inst)
    assert result.reward == 0.0 and [v.name for v in result.violations] == [V_EXPORT_INCOMPLETE]


@pytest.mark.docker
def test_a_dead_agent_container_is_the_agents_zero(make_runner):
    inst = toy.generate(3)
    r = make_runner(inst)
    run_actor(r, toy.oracle(inst))
    r.cli.run(["kill", r.container_id], timeout_s=30)
    r.run("true")  # finds the container gone and marks the runner dead
    result = grade_in_container(r, inst)
    assert [v.name for v in result.violations] == [V_CONTAINER_DEAD] and result.reward == 0.0


def _tar(entries):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as t:
        for name, kind, extra in entries:
            ti = tarfile.TarInfo(name)
            if kind == "file":
                ti.size = len(extra)
                t.addfile(ti, io.BytesIO(extra))
                continue
            ti.type = {"dir": tarfile.DIRTYPE, "sym": tarfile.SYMTYPE, "hard": tarfile.LNKTYPE,
                       "chr": tarfile.CHRTYPE}[kind]
            if kind in ("sym", "hard"):
                ti.linkname = extra
            t.addfile(ti)
    return buf.getvalue()


@pytest.mark.docker
def test_a_forged_archive_cannot_escape_or_write_through_links(images, run_id, labels, probe_tasks):
    """The export comes from the image's own tar, but the unpacker must not trust that: a hand-made hostile archive."""
    archive = _tar([
        ("./", "dir", None),
        ("/abs.txt", "file", b"x"),
        ("../escape.txt", "file", b"x"),
        ("a/../../escape2.txt", "file", b"x"),
        ("tmplink", "sym", "/workspace"),          # kept as a link ...
        ("tmplink/instance.json", "file", b"{}"),  # ... and nothing is written through it
        ("answer.txt", "sym", "/etc/passwd"),
        ("answer.txt", "file", b"123\n"),          # a duplicate may not replace (or write through) the link
        ("h", "hard", "../../etc/passwd"),
        ("h2", "hard", "tmplink/instance.json"),
        ("s", "sym", "/workspace/instance.json"),
        ("h3", "hard", "s"),                       # a hard link to a link: refused
        ("dev", "chr", None),
        ("ok.txt", "file", b"fine\n"),
    ])
    inst = probe_instance()
    raw = grade_archive_raw(archive, inst, images, run_id=run_id, labels=labels, tasks_dir=probe_tasks)
    assert raw.problem == "", raw.stderr[-500:]
    e = seen(raw.result)["entries"]
    assert sorted(e) == ["answer.txt", "ok.txt", "s", "tmplink"]
    assert e["answer.txt"][:2] == ["symlink", "/etc/passwd"] and e["tmplink"][:2] == ["symlink", "/workspace"]
    assert raw.unpack["skipped"] == 9  # everything but the root entry, the three links and ok.txt
    assert raw.unpack["reasons"] == {"bad_name": 4, "through_link": 1, "duplicate": 1, "bad_hardlink": 2,
                                     "special": 1}
    assert [v.name for v in raw.result.violations] == [V_EXPORT_INCOMPLETE] and raw.result.reward == 0.0
    assert containers_with_run(run_id) == []


@pytest.mark.docker
def test_a_member_that_fails_to_extract_is_skipped_and_never_a_link_target(images, run_id, labels, probe_tasks):
    """Self-review of B1: with the member list cleared, a hard link to a file whose extraction failed (here: a
    path past PATH_MAX) made tarfile look the target up in the list and crash the unpacker with KeyError."""
    long = "/".join(["a" * 250] * 20) + "/f"
    archive = _tar([("./", "dir", None), (long, "file", b"x"), ("zzz", "hard", long), ("ok.txt", "file", b"ok")])
    raw = grade_archive_raw(archive, probe_instance(), images, run_id=run_id, labels=labels, tasks_dir=probe_tasks)
    assert raw.problem == "", raw.stderr[-500:]
    assert "ok.txt" in seen(raw.result)["entries"] and "zzz" not in seen(raw.result)["entries"]
    assert raw.unpack["reasons"].get("bad_hardlink") == 1 and raw.unpack["reasons"].get("error", 0) >= 1


@pytest.mark.docker
def test_hidden_params_reach_the_grader_only(make_runner, probe_tasks):
    inst = probe_instance()
    r = make_runner(inst)
    # The pattern is split so that this command's own text can't match.
    res = r.run("p=HIDDEN-; grep -rslD skip \"${p}PARAM\" / --exclude-dir=proc --exclude-dir=sys; "
                "env | grep \"${p}PARAM\"; true")
    assert "HIDDEN-PARAM" not in res.stdout and res.exit_code == 0
    assert grade_in_container(r, inst, tasks_dir=probe_tasks).reward == 1.0


@pytest.mark.docker
def test_modes_survive_the_trip_to_the_grader(make_runner, probe_tasks):
    inst = probe_instance()
    r = make_runner(inst)
    res = r.run("echo x > ro && chmod 444 ro && echo y > ex && chmod 750 ex && mkdir -p locked/in && "
                "echo z > locked/in/f && chmod 500 locked/in && chmod 711 locked && chmod 6755 ex && stat -c %a ex")
    assert res.exit_code == 0 and res.stdout == "6755\n", res.stderr
    raw = grade_in_container_raw(r, inst, tasks_dir=probe_tasks)[0]
    modes = seen(raw.result)["modes"]
    assert modes["ro"] == 0o444 and modes["ex"] == 0o755  # setuid/setgid stripped, the rest kept
    assert modes["locked"] == 0o711 and modes["locked/in"] == 0o500
    assert seen(raw.result)["entries"]["locked/in/f"][2] is True  # still copied


@pytest.mark.docker
def test_a_very_deep_tree_is_cut_quickly_and_counts_as_incomplete(make_runner):
    import time

    inst = toy.generate(3)
    r = make_runner(inst)
    run_actor(r, toy.oracle(inst))
    res = r.run("p=$(printf 'd/%.0s' $(seq 1 200)); mkdir -p \"$p\" && echo x > \"$p/f\"")
    assert res.exit_code == 0, res.stderr
    t = time.monotonic()
    raw = grade_in_container_raw(r, inst)[0]
    assert time.monotonic() - t < 60
    assert raw.problem == "" and raw.unpack["reasons"] == {"too_deep": 137}  # levels 65..200 plus the file
    assert V_EXPORT_INCOMPLETE in [v.name for v in raw.result.violations] and raw.result.reward == 0.0


FILL_INODES = r'''
import os
os.makedirs("d")
try:
    for i in range(400000):
        open("d/%d" % i, "w").close()
except OSError as e:
    print(e.errno, i)
'''


@pytest.mark.docker
def test_many_empty_files_fill_the_inode_cap_not_the_memory_cap(make_runner):
    """B1: ~350k empty files used to OOM the export (exit 137) and grading raised. Now every tmpfs has nr_inodes, so
    the agent gets ENOSPC, the container stays alive, and the workspace is graded like any other."""
    from statebench.runners.docker import inodes_for, small_tmpfs_mb

    inst = toy.generate(3)
    r = make_runner(inst)
    run_actor(r, toy.oracle(inst))
    df = r.run("df -i /workspace /tmp /home/agent /dev/shm | tail -n +2 | tr -s ' ' | cut -d' ' -f2,6").stdout
    small = inodes_for(small_tmpfs_mb(inst.limits.disk_mb))
    assert sorted(df.split()[i] + " " + df.split()[i + 1] for i in range(0, 8, 2)) == sorted(
        [f"{inodes_for(inst.limits.disk_mb)} /workspace", f"{small} /tmp", f"{small} /home/agent",
         f"{small} /dev/shm"]), df
    res = r.run("python3 - <<'EOF'\n" + FILL_INODES + "EOF", 120)
    assert res.stdout.split()[0] == "28", res  # ENOSPC: the inode cap, not an OOM kill
    assert not r.dead and r.is_running()
    assert r._oom_events() == (0, 0)  # the counters the export's OOM attribution reads exist here, and no OOM
    raw = grade_in_container_raw(r, inst)[0]
    assert raw.problem == "" and raw.result is not None
    assert raw.unpack["entries"] > 30000 and raw.unpack["skipped"] == 0
    assert "snapshot_caps" in [v.name for v in raw.result.violations]  # graded normally: the snapshot cut it
