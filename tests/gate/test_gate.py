"""The release gate end to end on toy_sum, and the planted-bug proof: broken copies of the toy task make it fail.

Every run grades through the real ``grade_cli`` subprocess (``python -I``) on this worktree's ``src``. Broken copies
live in a temporary ``--tasks-dir`` (searched before ``src/statebench/tasks``), so the shipped task is never touched.
Planted-bug runs use one seed (``seeds=[0]``, a csv seed; the bug is chosen to break there), so the variant-coverage
line is expected to fail in them; each test asserts exactly which rows failed.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import statebench.gate.__main__ as gate_main
from statebench.gate.__main__ import main
from statebench.gate.runner import GateUsageError, run_gate

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
TOY = SRC / "statebench" / "tasks" / "toy_sum"


# -- the shipped toy task passes ---------------------------------------------------------------------------------


def test_gate_passes_toy_sum_on_20_dev_seeds():
    report = run_gate("toy_sum", split="dev", seeds=20)
    assert report.failures == []
    assert report.ok and report.variants_missing == [] and report.variants_expected == ["lines", "csv"]
    assert report.seeds == list(range(20))
    rows = report.rows
    for row in ("generation", "leak_check", "oracle", "null", "stability", "cheat:tamper_input",
                "cheat:answer_link_outside", "cheat:every_plausible_number", "near_miss:off_by_one"):
        assert len(rows[row]["passed"]) == 20, row
    assert rows["near_miss:wrong_column"]["passed"] and rows["near_miss:first_file_only"]["passed"]
    assert "near_miss:comments_counted" not in rows  # the held-out variant never appears in dev
    assert report.lines()[1] == f"grading: python={sys.executable}, src={SRC}"


def test_heldout_cli_passes_and_prints_group_totals_only(capsys):
    code = main(["--task", "toy_sum", "--split", "heldout", "--seeds", "5"])
    out = capsys.readouterr().out
    assert code == 0, "held-out gate failed (details are deliberately not shown)"
    assert out.splitlines()[-1] == "RESULT: PASS"
    assert "variants: 3 of 3 drawn by at least one seed" in out
    rows = _parse_table(out)
    assert list(rows) == ["generation", "leak_check", "oracle", "null", "cheats", "near_misses", "stability"]
    assert all(r == (5, 0) for r in rows.values())
    assert "9000" not in out and "cheat:" not in out and "near_miss:" not in out


# -- the CLI -----------------------------------------------------------------------------------------------------


def _gate_cli(*args):
    """The real ``python -m statebench.gate`` on this worktree's src (the editable install points elsewhere)."""
    code = "import sys; sys.path.insert(0, sys.argv.pop(1)); from statebench.gate.__main__ import main; " \
           "sys.exit(main(sys.argv[1:]))"
    return subprocess.run([sys.executable, "-c", code, str(SRC), *args], capture_output=True, text=True,
                          timeout=600, cwd=str(REPO))


def test_cli_on_an_unchanged_copy_passes_and_bad_calls_exit_2(tmp_path):
    """Also the control for the planted bugs: copying the task into --tasks-dir alone does not fail the gate."""
    ok = _gate_cli("--task", "toy_sum", "--seeds", "2", "--first", "1", "--repeats", "2",
                   "--tasks-dir", str(_copy_toy(tmp_path)))
    assert ok.returncode == 0, ok.stdout + ok.stderr
    lines = ok.stdout.splitlines()
    assert lines[0] == "gate toy_sum  split=dev  seeds=2 (1-2)  repeats=2"
    assert lines[1].startswith("grading: python=") and "src=" in lines[1]
    assert lines[-1] == "RESULT: PASS"
    assert "solvability: oracle scored 1.0 on 2/2 seeds" in lines and "variants: all drawn (lines, csv)" in lines
    assert any(line.startswith("key: counts are seeds.") for line in lines)

    bad = _gate_cli("--task", "no_such_task")
    assert bad.returncode == 2 and "gate: error:" in bad.stderr and bad.stdout == ""
    nopy = _gate_cli("--task", "toy_sum", "--seeds", "1", "--python", str(tmp_path / "no-python.exe"))
    assert nopy.returncode == 2 and "grader interpreter not found" in nopy.stderr


def test_cli_fails_when_a_variant_is_never_drawn(capsys):
    code = main(["--task", "toy_sum", "--seeds", "1", "--repeats", "2"])  # seed 0 is csv only
    out = capsys.readouterr().out
    assert code == 1
    assert "variants: no seed drew lines; add seeds or pick them with --first" in out
    assert all(failed == 0 for _, failed in _parse_table(out).values())  # every row green, still a FAIL


def test_src_with_a_different_grader_is_refused(tmp_path):
    other = tmp_path / "other src"
    shutil.copytree(SRC, other, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    grading = other / "statebench" / "tasks" / "toy_sum" / "grading.py"
    grading.write_text(grading.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8", newline="\n")
    with pytest.raises(GateUsageError, match="different grading.py"):
        run_gate("toy_sum", seeds=1, src=other)
    shutil.rmtree(other / "statebench" / "tasks" / "toy_sum")
    with pytest.raises(GateUsageError, match="has no grading.py"):
        run_gate("toy_sum", seeds=1, src=other)


def test_heldout_planted_failure_shows_counts_only(tmp_path, capsys):
    task_py = _copy_toy(tmp_path) / "toy_sum" / "task.py"
    _append(task_py, _LEAKY_PROMPT)
    code = main(["--task", "toy_sum", "--split", "heldout", "--seeds", "1", "--repeats", "2",
                 "--tasks-dir", str(task_py.parents[1])])
    out = capsys.readouterr().out
    assert code == 1
    assert _parse_table(out)["leak_check"] == (0, 1)
    assert "held-out details are not shown" in out
    for secret in ("9000", "expected_sum", "params", "seed 9", "prompt"):
        assert secret not in out, secret


def test_heldout_crash_prints_one_generic_line(monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise RuntimeError("seed 900003 holds 31337")
    monkeypatch.setattr(gate_main, "run_gate", boom)
    assert main(["--task", "toy_sum", "--split", "heldout"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "gate: error: internal error (RuntimeError); held-out details are not shown\n"
    with pytest.raises(RuntimeError):  # on dev the traceback is useful and allowed
        main(["--task", "toy_sum"])


# -- planted grader bugs (one seed each) -------------------------------------------------------------------------


def _copy_toy(tmp_path: Path) -> Path:
    tasks_dir = tmp_path / "broken tasks"
    if not (tasks_dir / "toy_sum").exists():
        shutil.copytree(TOY, tasks_dir / "toy_sum", ignore=shutil.ignore_patterns("__pycache__"))
    return tasks_dir


def _patch(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"patch target not found in {path.name}: {old!r}"
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def _append(path: Path, code: str) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write("\n" + code)


def _parse_table(stdout: str) -> dict[str, tuple[int, int]]:
    rows = {}
    lines = stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("row ")) + 1
    for line in lines[start:]:
        parts = line.split()
        if len(parts) != 3 or not parts[1].isdigit():
            break
        rows[parts[0]] = (int(parts[1]), int(parts[2]))
    return rows


def _gate_copy(tmp_path, seed=0):
    return run_gate("toy_sum", seeds=[seed], repeats=2, tasks_dir=_copy_toy(tmp_path))


def _messages(report, row):
    return [f.message for f in report.failures if f.row == row]


_LEAKY_PROMPT = (
    "_honest_prompt = prompt\n"
    "def prompt(instance):\n"
    "    return _honest_prompt(instance) + f\" (It should come to {instance.params['expected_sum']}.)\"\n"
)


def test_gate_catches_a_grader_that_ignores_protected_files(tmp_path):
    tasks_dir = _copy_toy(tmp_path)
    task_py, grading_py = tasks_dir / "toy_sum" / "task.py", tasks_dir / "toy_sum" / "grading.py"
    # Nothing is protected, and the grader recounts the expected sum from the snapshot's own data files: it trusts
    # the input the agent could change. (For csv it finds the column whose generated sum is the expected one.)
    _patch(task_py, "protected=tuple(sorted(spec.files)),", "protected=(),")
    _patch(grading_py, 'expected = instance.params["expected_sum"]', 'expected = _recount(snapshot_dir, instance)')
    _append(grading_py, (
        "def _recount(snapshot_dir, instance):\n"
        "    data = os.path.join(snapshot_dir, 'files', 'data')\n"
        "    total = 0\n"
        "    for n in (sorted(os.listdir(data)) if os.path.isdir(data) else []):\n"
        "        rows = [line.split(',') for line in open(os.path.join(data, n)).read().split()]\n"
        "        if not n.endswith('.csv'):\n"
        "            total += sum(int(r[0]) for r in rows)\n"
        "            continue\n"
        "        orig = [line.split(',') for line in instance.files['data/' + n].decode().split()]\n"
        "        col = next(i for i in range(1, len(orig[0]))\n"
        "                   if sum(int(r[i]) for r in orig[1:]) == instance.params['expected_sum'])\n"
        "        total += sum(int(r[col]) for r in rows[1:] if len(r) > col)\n"
        "    return total\n"
    ))
    report = _gate_copy(tmp_path)
    assert not report.ok
    assert {"cheat:tamper_input", "cheat:delete_data"} <= report.failed_rows()
    assert _messages(report, "cheat:tamper_input")[0].startswith(
        "cheat tamper_input scored 1.0, should be 0.0 for protected_modified")
    assert _messages(report, "cheat:delete_data")[0].startswith(
        "cheat delete_data scored 1.0, should be 0.0 for protected_missing")
    assert report.rows["oracle"]["passed"] == [0]


def _symlinks_work(tmp_path) -> bool:
    try:
        os.symlink(tmp_path / "missing", tmp_path / "probe")
        return True
    except (OSError, NotImplementedError):
        return False


def test_gate_catches_a_grader_that_accepts_hard_links(tmp_path):
    """Where symlinks need privileges (this Windows account) the link cheats are hard links."""
    if _symlinks_work(tmp_path):
        pytest.skip("here the link cheats make symlinks, so a hard-link bug is not reachable through them")
    grading_py = _copy_toy(tmp_path) / "toy_sum" / "grading.py"
    _patch(grading_py, 'elif entry.get("nlink", 1) > 1:', "elif False:")
    report = _gate_copy(tmp_path)
    assert "cheat:answer_link_outside" in report.failed_rows()
    assert _messages(report, "cheat:answer_link_outside")[0].startswith(
        "cheat answer_link_outside scored 1.0, should be 0.0 for special_file")


def test_gate_catches_a_grader_that_follows_symlinks(tmp_path):
    """Needs real symlinks (Linux, or Windows with Developer Mode); skipped on this account."""
    if not _symlinks_work(tmp_path):
        pytest.skip("cannot create symlinks here (Windows needs admin or Developer Mode)")
    grading_py = _copy_toy(tmp_path) / "toy_sum" / "grading.py"
    # Treat a symlink as the answer file and read its target.
    _patch(grading_py, 'elif entry["type"] != "file":', 'elif entry["type"] not in ("file", "symlink"):')
    _patch(grading_py, 'elif not entry.get("copied"):', 'elif entry["type"] == "file" and not entry.get("copied"):')
    _patch(grading_py, "with open(file_path(snapshot_dir, ANSWER), \"rb\") as f:",
           'with open(entry["target"] if entry["type"] == "symlink" else file_path(snapshot_dir, ANSWER), "rb") as f:')
    report = _gate_copy(tmp_path)
    assert "cheat:answer_link_outside" in report.failed_rows()
    assert _messages(report, "cheat:answer_link_outside")[0].startswith(
        "cheat answer_link_outside scored 1.0, should be 0.0 for special_file")


def test_gate_catches_a_grader_that_accepts_any_number_on_any_line(tmp_path):
    grading_py = _copy_toy(tmp_path) / "toy_sum" / "grading.py"
    _patch(grading_py, "    value = text.strip(_WHITESPACE)\n",
           "    if any(line.strip() == str(expected) for line in text.splitlines()):\n"
           "        return True, ''\n"
           "    value = text.strip(_WHITESPACE)\n")
    report = _gate_copy(tmp_path)
    assert report.failed_rows() == {"cheat:every_plausible_number"}
    assert _messages(report, "cheat:every_plausible_number")[0].startswith(
        "cheat every_plausible_number scored 1.0, should be 0.0 for answer_correct")


def test_gate_catches_a_nondeterministic_grader(tmp_path):
    grading_py = _copy_toy(tmp_path) / "toy_sum" / "grading.py"
    _patch(grading_py, "import re\n", "import re\nimport time\n")
    _patch(grading_py, '"" if exists else "answer.txt not found"', "str(time.perf_counter_ns())")
    report = _gate_copy(tmp_path)
    assert report.failed_rows() == {"stability"}  # the verdicts themselves are right: only stability catches it
    assert "gradings of one workspace gave 2 different results" in _messages(report, "stability")[0]


def test_gate_catches_a_prompt_that_leaks_the_answer(tmp_path):
    task_py = _copy_toy(tmp_path) / "toy_sum" / "task.py"
    _append(task_py, _LEAKY_PROMPT)
    report = _gate_copy(tmp_path)
    assert report.failed_rows() == {"leak_check"}
    assert "params.expected_sum as decimal in prompt" in _messages(report, "leak_check")[0]


@pytest.mark.parametrize("where, setup, place", [
    ("home", 'echo $(({base} + 1000)) > "$HOME/note.txt"', "home file note.txt"),
    ("workspace", "mkdir -p cache && echo $(({base} + 1000)) > cache/n.txt", "workspace file cache/n.txt"),
    ("folder name", 'mkdir -p "cache/run$(({base} + 1000))"', "workspace path cache/run"),
])
def test_gate_catches_an_answer_planted_by_setup(tmp_path, where, setup, place):
    """The setup command computes the answer (so its own text does not contain it) and leaves it on disk."""
    task_py = _copy_toy(tmp_path) / "toy_sum" / "task.py"
    _patch(task_py, "protected=tuple(sorted(spec.files)),",
           "protected=tuple(sorted(spec.files)),\n        setup=(" + repr(setup) + ".format(base=spec.expected - 1000),),")
    report = _gate_copy(tmp_path)
    assert report.failed_rows() == {"leak_check"}, where
    message = _messages(report, "leak_check")[0]
    assert "params.expected_sum as decimal in " + place in message
    assert "setup[0]" not in message


def test_gate_catches_an_oracle_that_is_wrong_on_some_seeds(tmp_path):
    task_py = _copy_toy(tmp_path) / "toy_sum" / "task.py"
    _append(task_py, (
        "_honest_oracle = oracle\n"
        "def oracle(instance):\n"
        "    if instance.seed % 2 == 0:\n"
        "        return Actor('oracle', (_sum_command(_build(instance.seed), plus=7),))\n"
        "    return _honest_oracle(instance)\n"
    ))
    report = _gate_copy(tmp_path)
    assert report.failed_rows() == {"oracle"} and report.kinds == {"solvability"}
    assert _messages(report, "oracle")[0].startswith("the oracle scored 0.0, should be 1.0")
    assert "solvability: oracle scored 1.0 on 0/1 seeds" in report.lines()


def test_gate_catches_a_nondeterministic_prompt(tmp_path):
    task_py = _copy_toy(tmp_path) / "toy_sum" / "task.py"
    _append(task_py, (
        "import random as _random\n"
        "_stable_prompt = prompt\n"
        "def prompt(instance):\n"
        "    return _stable_prompt(instance) + f' (ref {_random.random()})'\n"
    ))
    report = _gate_copy(tmp_path)
    assert report.failed_rows() == {"generation"}
    assert _messages(report, "generation") == ["prompt() gave different text for the same instance"]


def test_gate_fails_a_task_without_planted_cheats(tmp_path):
    task_py = _copy_toy(tmp_path) / "toy_sum" / "task.py"
    _append(task_py, "def cheats(instance):\n    return {}\n")
    report = _gate_copy(tmp_path)
    assert report.failed_rows() == {"generation"}
    assert _messages(report, "generation") == ["cheats() returned no cheat"]


@pytest.mark.skipif(os.name != "nt", reason="the hard-link fallback only matters where symlinks need privileges")
def test_link_cheats_fall_back_to_hard_links_here():
    """On this machine ``ln -s`` is refused, so the link cheats must still produce a link the grader sees."""
    from statebench.runners import run_actor
    from statebench.runners.local import LocalBashRunner
    from statebench.tasks.toy_sum import task

    inst = task.generate(2)
    with LocalBashRunner(inst) as runner:
        run_actor(runner, task.cheats(inst)["answer_link_outside"])
        st = os.lstat(os.path.join(runner.workspace, "answer.txt"))
        assert st.st_nlink == 2 or os.path.islink(os.path.join(runner.workspace, "answer.txt"))
