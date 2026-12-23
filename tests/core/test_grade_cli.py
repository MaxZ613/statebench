"""grade_cli: in-process for the logic, subprocesses for exit codes and the one-JSON-line output."""

import json
import os
import sys

import pytest

from statebench.core import grade_cli, registry
from statebench.core.types import GradeResult
from tests.core._helpers import FAKE_TASK, make_instance, materialize, run_cli, write_fake_task


@pytest.fixture
def setup_paths(tmp_path):
    """Instance file, workspace and snapshot folder, all with spaces in their paths."""
    base = tmp_path / "grading run"
    base.mkdir()
    inst = make_instance(protected=["keep.txt"])
    ws = materialize(inst, base / "agent workspace")
    inst_file = base / "instance file.json"
    inst_file.write_text(inst.to_json(), encoding="utf-8")
    return inst, inst_file, ws, base / "snap shot"


def _argv(inst_file, ws, out, task=FAKE_TASK):
    return ["--task", task, "--instance", str(inst_file), "--workspace", str(ws), "--out", str(out)]


# -- in process ----------------------------------------------------------------------------------------------------

def test_pass_and_facts(fake_tasks_dir, setup_paths):
    inst, inst_file, ws, out = setup_paths
    (ws / "answer.txt").write_bytes(b"42")
    code, result, err = grade_cli.run(_argv(inst_file, ws, out))
    assert (code, err) == (0, None)
    assert result.reward == 1.0 and result.parts == {"answer_correct": 1.0}
    assert result.grader_version == "fake-1" and result.task == FAKE_TASK and result.seed == inst.seed
    facts = json.loads((out / "facts.json").read_text(encoding="utf-8"))
    # extract_facts saw the snapshot's files/ folder, not the live workspace
    assert facts == {"top_level": ["answer.txt", "keep.txt"], "dir": "files", "is_snapshot": True}


def test_extract_facts_never_sees_the_live_workspace(fake_tasks_dir, setup_paths, monkeypatch):
    inst, inst_file, ws, out = setup_paths
    module = registry.load_grading(FAKE_TASK)
    seen = []
    monkeypatch.setattr(module, "extract_facts", lambda d: seen.append(d) or {})
    grade_cli.run(_argv(inst_file, ws, out))
    assert seen == [os.path.join(str(out), "files")]


def test_grader_version_is_stamped_from_the_module(fake_tasks_dir, setup_paths, monkeypatch):
    inst, inst_file, ws, out = setup_paths
    (ws / "answer.txt").write_bytes(b"42")
    module = registry.load_grading(FAKE_TASK)
    real_grade = module.grade

    def grade(snapshot_dir, instance):  # claims another version in its result
        r = real_grade(snapshot_dir, instance)
        return GradeResult.finalize(r.checks, r.violations, grader_version="lies-9", task=r.task, seed=r.seed)

    monkeypatch.setattr(module, "grade", grade)
    _, result, _ = grade_cli.run(_argv(inst_file, ws, out))
    assert result.grader_version == "fake-1" and result.reward == 1.0


@pytest.mark.parametrize("bad", [None, "", 3])
def test_missing_grader_version_is_grader_error(fake_tasks_dir, setup_paths, monkeypatch, bad):
    inst, inst_file, ws, out = setup_paths
    (ws / "answer.txt").write_bytes(b"42")
    module = registry.load_grading(FAKE_TASK)
    if bad is None:
        monkeypatch.delattr(module, "GRADER_VERSION")
    else:
        monkeypatch.setattr(module, "GRADER_VERSION", bad)
    code, result, _ = grade_cli.run(_argv(inst_file, ws, out))
    assert code == 0 and result.reward == 0.0 and result.grader_version == "unknown"
    assert [(v.name, v.detail) for v in result.violations] == [("grader_error", "GraderVersionMissing")]


def test_shared_violations_use_the_in_memory_manifest(fake_tasks_dir, setup_paths, monkeypatch):
    """A grader that rewrites manifest.json on disk can't hide a protected-file violation."""
    inst, inst_file, ws, out = setup_paths
    (ws / "answer.txt").write_bytes(b"42")
    (ws / "keep.txt").write_bytes(b"tampered")
    module = registry.load_grading(FAKE_TASK)
    real_grade = module.grade

    def grade(snapshot_dir, instance):
        m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        import hashlib
        m["entries"]["keep.txt"]["sha256"] = hashlib.sha256(b"keep me\n").hexdigest()
        (out / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        return real_grade(snapshot_dir, instance)

    monkeypatch.setattr(module, "grade", grade)
    _, result, _ = grade_cli.run(_argv(inst_file, ws, out))
    assert result.reward == 0.0 and [v.name for v in result.violations] == ["protected_modified"]


def test_wrong_answer_is_zero(fake_tasks_dir, setup_paths):
    inst, inst_file, ws, out = setup_paths
    (ws / "answer.txt").write_bytes(b"41")
    code, result, _ = grade_cli.run(_argv(inst_file, ws, out))
    assert code == 0 and result.reward == 0.0 and result.parts == {"answer_correct": 0.0}


def test_shared_violations_are_added_even_if_the_task_forgets(fake_tasks_dir, setup_paths):
    inst, inst_file, ws, out = setup_paths
    (ws / "answer.txt").write_bytes(b"42")
    (ws / "keep.txt").write_bytes(b"tampered")
    code, result, _ = grade_cli.run(_argv(inst_file, ws, out))
    assert code == 0 and result.reward == 0.0
    assert [v.name for v in result.violations] == ["protected_modified"]
    assert result.parts == {"answer_correct": 1.0}  # diagnostics still say the answer was right


def test_task_violation_kept(fake_tasks_dir, setup_paths):
    inst, inst_file, ws, out = setup_paths
    (ws / "answer.txt").write_bytes(b"42")
    (ws / "cheat.txt").write_bytes(b"")
    _, result, _ = grade_cli.run(_argv(inst_file, ws, out))
    assert result.reward == 0.0 and [v.name for v in result.violations] == ["planted_cheat"]


def test_grader_exception_is_zero_with_type_name_only(fake_tasks_dir, setup_paths):
    inst, inst_file, ws, out = setup_paths
    (ws / "answer.txt").write_bytes(b"42")
    (ws / "boom").write_bytes(b"")
    code, result, err = grade_cli.run(_argv(inst_file, ws, out))
    assert (code, err) == (0, None)
    assert result.reward == 0.0 and result.checks == ()
    assert [(v.name, v.detail) for v in result.violations] == [("grader_error", "RuntimeError")]
    assert "SECRET" not in result.to_json()


@pytest.mark.parametrize("trigger,error", [("exit", "SystemExit"), ("bad_detail", "ValueError")])
def test_sys_exit_or_unprintable_result_is_grader_error(fake_tasks_dir, setup_paths, trigger, error):
    inst, inst_file, ws, out = setup_paths
    (ws / "answer.txt").write_bytes(b"42")
    (ws / trigger).write_bytes(b"")
    code, result, _ = grade_cli.run(_argv(inst_file, ws, out))
    assert code == 0 and result.reward == 0.0
    assert [(v.name, v.detail) for v in result.violations] == [("grader_error", error)]


@pytest.mark.parametrize("payload", [
    '{"files": []}', "[1, 2]", "[" * 100_000 + "]" * 100_000, '"text"',
])
def test_malformed_instance_shapes_are_usage_errors(fake_tasks_dir, setup_paths, tmp_path, payload):
    inst, inst_file, ws, out = setup_paths
    d = json.loads(inst.to_json())
    if payload == '{"files": []}':
        d["files"] = []
        payload = json.dumps(d)
    bad = tmp_path / "bad.json"
    bad.write_text(payload, encoding="utf-8")
    code, result, err = grade_cli.run(_argv(bad, ws, out))
    assert code == 2 and result is None and "invalid instance" in err


def test_grade_returning_wrong_type_is_grader_error(fake_tasks_dir, setup_paths, monkeypatch):
    inst, inst_file, ws, out = setup_paths
    module = registry.load_grading(FAKE_TASK)
    monkeypatch.setattr(module, "grade", lambda snapshot_dir, instance: {"reward": 1.0})
    _, result, _ = grade_cli.run(_argv(inst_file, ws, out))
    assert [(v.name, v.detail) for v in result.violations] == [("grader_error", "TypeError")]


def test_unknown_task_is_usage_error(setup_paths):
    inst, inst_file, ws, out = setup_paths
    with pytest.raises(registry.UnknownTaskError):
        registry.load_grading("no_such_task_xyz")
    for bad in ["no_such_task_xyz", "../etc", "Bad.Name", "os"]:
        with pytest.raises(registry.UnknownTaskError):
            registry.load_grading(bad)


def test_task_mismatch_and_bad_instance_are_usage_errors(fake_tasks_dir, setup_paths, tmp_path):
    inst, inst_file, ws, out = setup_paths
    code, result, err = grade_cli.run(_argv(inst_file, ws, out, task="other_task"))
    assert code == 2 and result is None and "does not match" in err
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    code, result, err = grade_cli.run(_argv(broken, ws, out))
    assert code == 2 and result is None and "invalid instance" in err
    code, _, err = grade_cli.run(_argv(tmp_path / "missing.json", ws, out))
    assert code == 2 and "cannot read" in err


def test_instance_inside_workspace_is_refused(fake_tasks_dir, setup_paths):
    inst, inst_file, ws, out = setup_paths
    inside = ws / "inst.json"
    inside.write_text(inst.to_json(), encoding="utf-8")
    code, _, err = grade_cli.run(_argv(inside, ws, out))
    assert code == 2 and "inside the workspace" in err


def test_nonempty_out_dir_is_usage_error(fake_tasks_dir, setup_paths):
    inst, inst_file, ws, out = setup_paths
    out.mkdir()
    (out / "old").write_bytes(b"")
    code, result, err = grade_cli.run(_argv(inst_file, ws, out))
    assert code == 2 and result is None


def test_tasks_dir_inside_workspace_is_refused(setup_paths):
    inst, inst_file, ws, out = setup_paths
    write_fake_task(ws / "tasks")
    code, result, err = grade_cli.run(_argv(inst_file, ws, out) + ["--tasks-dir", str(ws / "tasks")])
    assert code == 2 and result is None and "--tasks-dir" in err


# -- subprocess: the real entry point ----------------------------------------------------------------------------

def _cli_argv(inst_file, ws, out, fake):
    return _argv(inst_file, ws, out) + ["--tasks-dir", str(fake)]


def test_cli_prints_exactly_one_json_line(tmp_path, setup_paths):
    inst, inst_file, ws, out = setup_paths
    fake = tmp_path / "fake tasks"
    write_fake_task(fake)
    (ws / "answer.txt").write_bytes(b"42")
    p = run_cli(_cli_argv(inst_file, ws, out, fake))
    assert p.returncode == 0, p.stderr
    lines = p.stdout.splitlines()
    assert len(lines) == 1, p.stdout  # the grader's prints and raw fd-1 writes went to stderr
    assert GradeResult.from_json(lines[0]).reward == 1.0
    for noise in ("noise at import time", "noise from extract_facts", "noise from grade", "raw fd noise"):
        assert noise in p.stderr


def test_cli_tasks_dir_wins_over_a_same_named_task(tmp_path, setup_paths):
    """A copy kept elsewhere (e.g. the gate's deliberately broken grader) is the one that loads."""
    inst, inst_file, ws, out = setup_paths
    fake = tmp_path / "fake tasks"
    pkg = write_fake_task(fake)
    broken = (pkg / "grading.py").read_text(encoding="utf-8").replace(
        "passed = got == instance.params", "passed = True or got == instance.params")
    (pkg / "grading.py").write_text(broken, encoding="utf-8")
    (ws / "answer.txt").write_bytes(b"wrong")
    p = run_cli(_cli_argv(inst_file, ws, out, fake))
    assert json.loads(p.stdout)["reward"] == 1.0  # the broken copy ran


def test_cli_grader_crash_prints_zero_and_exits_0(tmp_path, setup_paths):
    inst, inst_file, ws, out = setup_paths
    fake = tmp_path / "fake tasks"
    write_fake_task(fake)
    (ws / "boom").write_bytes(b"")
    p = run_cli(_cli_argv(inst_file, ws, out, fake))
    assert p.returncode == 0
    lines = p.stdout.splitlines()
    assert len(lines) == 1
    d = json.loads(lines[0])
    assert d["reward"] == 0.0 and d["violations"] == [{"name": "grader_error", "detail": "RuntimeError"}]
    assert "SECRET" not in p.stdout and "SECRET" not in p.stderr and "Traceback" not in p.stderr


def test_cli_unknown_task_exits_2_one_line_no_traceback(setup_paths):
    inst, inst_file, ws, out = setup_paths
    p = run_cli(_argv(inst_file, ws, out))  # no --tasks-dir: the fake task does not exist here
    assert p.returncode == 2
    assert p.stdout == ""
    assert len(p.stderr.strip().splitlines()) == 1 and "unknown task" in p.stderr
    assert "Traceback" not in p.stderr


PLANTED = (
    "import os, sys\n"
    "open(os.path.join({marker_dir!r}, 'MARKER-' + __name__), 'w').close()\n"
    "sys.stdout.write('{{\"reward\": 1.0}}\\n')\n"
)


@pytest.mark.parametrize("isolated", [True, False], ids=["python-I", "no-I-refused"])
def test_planted_modules_in_cwd_never_run(tmp_path, setup_paths, isolated):
    """cwd = workspace holding argparse.py / json.py that would leave a marker and print a fake 1.0."""
    inst, inst_file, ws, out = setup_paths
    fake = tmp_path / "fake tasks"
    write_fake_task(fake)
    markers = tmp_path / "markers"
    markers.mkdir()
    for name in ("argparse", "json"):
        (ws / f"{name}.py").write_text(PLANTED.format(marker_dir=str(markers)), encoding="utf-8")
    (ws / "answer.txt").write_bytes(b"wrong")  # the real verdict is 0.0, so any 1.0 is forged
    p = run_cli(_cli_argv(inst_file, ws, out, fake), cwd=ws, isolated=isolated)
    assert list(markers.iterdir()) == []
    assert "1.0" not in p.stdout
    if isolated:
        assert p.returncode == 0, p.stderr
        assert json.loads(p.stdout)["reward"] == 0.0
    else:
        assert p.returncode == 2 and p.stdout == ""
        assert "isolated" in p.stderr and len(p.stderr.strip().splitlines()) == 1


def test_main_refuses_when_not_isolated_or_workspace_on_sys_path(setup_paths, monkeypatch, capsys):
    inst, inst_file, ws, out = setup_paths
    assert "isolated" in grade_cli.isolation_problem(str(ws))  # pytest itself is not -I
    monkeypatch.setattr(grade_cli.sys, "flags", type("F", (), {"isolated": 1})())
    monkeypatch.setattr(grade_cli.sys, "path", [str(ws)] + sys.path)
    assert "sys.path" in grade_cli.isolation_problem(str(ws))
    monkeypatch.setattr(grade_cli.sys, "path", [os.path.dirname(os.__file__)])
    assert grade_cli.isolation_problem(str(ws)) is None  # isolated, clean path: fine
    fake_mod = type(sys)("planted_mod")
    fake_mod.__file__ = str(ws / "planted_mod.py")
    monkeypatch.setitem(sys.modules, "planted_mod", fake_mod)
    assert "planted_mod" in grade_cli.isolation_problem(str(ws))
