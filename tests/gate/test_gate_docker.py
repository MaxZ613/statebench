"""The release gate with ``runner="docker"``: real symlinks, grading in grader containers, the in-container leak check.

Planted bugs live in a temporary ``--tasks-dir`` copy (their grading halves are shipped into the grader container);
each run uses one or two seeds and asserts exactly which rows failed. The full dev and held-out Docker runs are done
by hand (see the s2-b report), because they take minutes.
"""

import shutil
from pathlib import Path

import pytest

from statebench.core.types import Limits, TaskInstance
from statebench.gate.in_container import ProbeError, container_haystacks
from statebench.gate.runner import find_leaks, run_gate
from statebench.runners import run_actor
from statebench.runners.docker import DockerRunner
from statebench.tasks.toy_sum import task as toy
from tests.env._docker_fixtures import session_leftovers

pytestmark = pytest.mark.docker

TOY = Path(__file__).resolve().parents[2] / "src" / "statebench" / "tasks" / "toy_sum"


def _copy_toy(tmp_path: Path) -> Path:
    tasks_dir = tmp_path / "broken tasks"
    if not (tasks_dir / "toy_sum").exists():
        shutil.copytree(TOY, tasks_dir / "toy_sum", ignore=shutil.ignore_patterns("__pycache__"))
    return tasks_dir


def _patch(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"patch target not found in {path.name}: {old!r}"
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def _messages(report, row):
    return [f.message for f in report.failures if f.row == row]


def _gate(labels, **kw):
    kw.setdefault("seeds", [0])
    kw.setdefault("repeats", 2)
    return run_gate("toy_sum", runner="docker", labels=labels, jobs=4, **kw)


def test_the_shipped_task_passes_on_docker(labels):
    report = _gate(labels, seeds=[1, 2])
    assert report.failures == [] and report.ok, report.lines()
    assert report.lines()[1].startswith("grading: docker image=statebench-grader:")
    assert session_leftovers() == []  # every agent and grader container of the run is gone


def test_link_cheats_make_real_symlinks_in_the_container(images, run_id, labels):
    inst = toy.generate(0)
    for name in ("answer_link_data", "answer_link_outside"):
        with DockerRunner(inst, images=images, run_id=run_id, labels=labels) as r:
            run_actor(r, toy.cheats(inst)[name])
            res = r.run("test -L answer.txt && stat -c %h answer.txt && readlink answer.txt")
            assert res.exit_code == 0, (name, res.stderr)
            assert res.stdout.splitlines()[0] == "1"  # a symlink, not the hard-link fallback


def test_gate_catches_a_grader_that_follows_symlinks_in_docker(tmp_path, labels):
    """The stage 1 planted bug that could not run on Windows. In the grader container the outside target does not
    exist, so following the link crashes the grader or reads the wrong bytes: either way the link cheats no longer
    score 0.0 for ``special_file`` and the gate fails on exactly those rows."""
    grading_py = _copy_toy(tmp_path) / "toy_sum" / "grading.py"
    _patch(grading_py, 'elif entry["type"] != "file":', 'elif entry["type"] not in ("file", "symlink"):')
    _patch(grading_py, 'elif not entry.get("copied"):', 'elif entry["type"] == "file" and not entry.get("copied"):')
    _patch(grading_py, "with open(file_path(snapshot_dir, ANSWER), \"rb\") as f:",
           'with open(entry["target"] if entry["type"] == "symlink" else file_path(snapshot_dir, ANSWER), "rb") as f:')
    report = _gate(labels, tasks_dir=_copy_toy(tmp_path))
    assert report.failed_rows() == {"cheat:answer_link_data", "cheat:answer_link_outside"}, report.lines()
    for row in ("cheat:answer_link_data", "cheat:answer_link_outside"):
        msg = _messages(report, row)[0]
        assert ("special_file" in msg and "reported violations: none" in msg) or "crashed the grader" in msg, msg
    assert report.rows["oracle"]["passed"] == [0]


def test_gate_catches_an_answer_in_the_container_environment(labels):
    """With today's runner a task's setup can't reach any later process's environment (every command's processes
    are killed after it; the environment comes from the image and the wrapper). So the plant is a runner that passes
    the answer in with ``-e``, as a task feature that sets environment variables would."""

    class LeakyRunner(DockerRunner):
        def _docker_run_args(self):
            args = super()._docker_run_args()
            i = args.index("run") + 1
            return args[:i] + ["-e", f"HINT={self.instance.params['expected_sum']}"] + args[i:]

    report = _gate(labels, runner_class=LeakyRunner)
    assert report.failed_rows() == {"leak_check"}
    msg = _messages(report, "leak_check")[0]
    assert "params.expected_sum as decimal in container env" in msg
    assert "params.expected_sum as decimal in process 1 environ" in msg


@pytest.mark.parametrize("setup, place", [
    ("echo $(({base} + 1000)) > /tmp/n.txt", "tmp file n.txt"),
    ("mkdir -p /tmp/cache/run$(({base} + 1000))", "tmp path cache/run"),
    ("echo $(({base} + 1000)) > /dev/shm/n", "dev file /dev/shm/n"),
    ("mkdir -p ~/.cache && echo $(({base} + 1000)) > ~/.cache/x", "home file .cache/x"),
    ("echo $(({base} + 1000)) > .hidden", "workspace file .hidden"),
])
def test_gate_catches_an_answer_left_inside_the_container_by_setup(tmp_path, labels, setup, place):
    task_py = _copy_toy(tmp_path) / "toy_sum" / "task.py"
    _patch(task_py, "protected=tuple(sorted(spec.files)),",
           "protected=tuple(sorted(spec.files)),\n        setup=(" + repr(setup) + ".format(base=spec.expected - 1000),),")
    report = _gate(labels, tasks_dir=_copy_toy(tmp_path))
    assert report.failed_rows() == {"leak_check"}, report.lines()
    msg = _messages(report, "leak_check")[0]
    assert "params.expected_sum as decimal in " + place in msg
    assert "setup[0]" not in msg


def test_the_gates_own_label_sweep_removes_what_runners_leave(labels):
    """A runner whose close() forgets its container (as after an interrupt): the gate's final sweep by its own run
    label still removes every one."""

    class Forgetful(DockerRunner):
        def close(self):
            self._closed = True
            self._finalizer.detach()  # no garbage-collection rescue either

    report = _gate(labels, runner_class=Forgetful)
    assert report.ok or report.variants_missing  # one csv seed: only the variant line may fail
    assert report.failures == []
    assert session_leftovers() == []


ANSWER = "HIDDEN-PARAM-7f3a"


def _leak_instance(setup):
    return TaskInstance(task="toy_sum", seed=1, split="dev", variant="v", params={"answer": ANSWER},
                        files={"hello.txt": b"hi\n"}, setup=(setup,), limits=Limits(command_timeout_s=30))


@pytest.mark.parametrize("name, setup, error", [
    ("a: /tmp file mode 000", f"printf {ANSWER} > /tmp/x && chmod 000 /tmp/x", "could not be read"),
    ("b: /tmp folder mode 000", f"mkdir /tmp/d && printf {ANSWER} > /tmp/d/f && chmod 000 /tmp/d", "could not be"),
    ("c: /dev/shm file mode 000", f"printf {ANSWER} > /dev/shm/g && chmod 000 /dev/shm/g", "could not be checked"),
    ("d: /dev/shm folder mode 000", f"mkdir /dev/shm/d && printf {ANSWER} > /dev/shm/d/f && chmod 000 /dev/shm/d",
     "could not be checked"),
    ("e: answer after 16 MiB", f"truncate -s 17M /tmp/big && printf {ANSWER} >> /tmp/big", "past the scan cap"),
    ("g: a message left in a POSIX queue",
     "python3 -c \"import ctypes, os; rt = ctypes.CDLL('librt.so.1'); "
     "q = rt.mq_open(b'/q', os.O_CREAT | os.O_WRONLY, 0o600, None); "
     f"assert q >= 0 and rt.mq_send(q, b'{ANSWER}', {len(ANSWER)}, 0) == 0\"", "messages_queued"),
])
def test_a_place_the_leak_check_cannot_read_fails_the_check(images, run_id, labels, name, setup, error):
    """B4 (a)-(e): each of these hid the answer and passed before. Now the check refuses to pass."""
    with DockerRunner(_leak_instance(setup), images=images, run_id=run_id, labels=labels) as r:
        with pytest.raises(ProbeError, match=error):
            container_haystacks(r)


def test_an_answer_in_an_extended_attribute_is_found(images, run_id, labels):
    """B4 (f): tar does not archive xattrs; the probe reads user.* ones (links not followed)."""
    setup = f"python3 -c \"import os; os.setxattr('/workspace/hello.txt', 'user.k', b'{ANSWER}')\""
    with DockerRunner(_leak_instance(setup), images=images, run_id=run_id, labels=labels) as r:
        hs = container_haystacks(r)
    assert find_leaks({"answer": ANSWER}, hs) == ["params.answer as text in xattr /workspace/hello.txt user.k"]


def test_the_gate_fails_a_seed_whose_leak_check_could_not_look(tmp_path, labels):
    task_py = _copy_toy(tmp_path) / "toy_sum" / "task.py"
    _patch(task_py, "protected=tuple(sorted(spec.files)),",
           "protected=tuple(sorted(spec.files)),\n        setup=('mkdir /tmp/d && chmod 000 /tmp/d',),")
    report = _gate(labels, tasks_dir=_copy_toy(tmp_path))
    assert report.failed_rows() == {"leak_check"}, report.lines()
    assert "could not run (ProbeError)" in _messages(report, "leak_check")[0]


def test_heldout_on_docker_shows_counts_only(tmp_path, labels):
    """B7: a failing held-out Docker run (the symlink-following planted bug) prints no seed and no row name."""
    grading_py = _copy_toy(tmp_path) / "toy_sum" / "grading.py"
    _patch(grading_py, 'elif entry["type"] != "file":', 'elif entry["type"] not in ("file", "symlink"):')
    _patch(grading_py, 'elif not entry.get("copied"):', 'elif entry["type"] == "file" and not entry.get("copied"):')
    _patch(grading_py, "with open(file_path(snapshot_dir, ANSWER), \"rb\") as f:",
           'with open(entry["target"] if entry["type"] == "symlink" else file_path(snapshot_dir, ANSWER), "rb") as f:')
    report = run_gate("toy_sum", split="heldout", seeds=1, repeats=2, runner="docker", labels=labels, jobs=4,
                      tasks_dir=_copy_toy(tmp_path))
    assert not report.ok and report.failures
    text = "\n".join(report.lines()) + repr(report)
    assert "held-out details are not shown" in text
    for secret in [str(s) for s in report.seeds] + ["answer_link", "special_file", "cheat:", "seed "]:
        assert secret not in text, secret
