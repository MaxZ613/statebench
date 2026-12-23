"""registry: load_grading / load_task with an outside tasks_dir."""

import sys
import textwrap

import pytest

import statebench.tasks
from statebench.core import registry

GOOD_TASK = textwrap.dedent('''
    NAME = "{name}"
    VARIANTS = ("a", "b", "c")
    HELDOUT_VARIANTS = ("c",)
    def generate(seed): ...
    def prompt(instance): ...
    def oracle(instance): ...
    def cheats(instance): ...
    def near_misses(instance): ...
''')


@pytest.fixture
def tasks_dir(tmp_path):
    d = tmp_path / "outside tasks"
    d.mkdir()
    before = list(statebench.tasks.__path__)
    yield d
    statebench.tasks.__path__[:] = before
    for name in [m for m in sys.modules if m.startswith("statebench.tasks.reg_")]:
        del sys.modules[name]


def _pkg(tasks_dir, name, task_src=None, grading_src=None):
    pkg = tasks_dir / name
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    if task_src is not None:
        (pkg / "task.py").write_text(task_src, encoding="utf-8")
    if grading_src is not None:
        (pkg / "grading.py").write_text(grading_src, encoding="utf-8")
    return pkg


def test_load_task_accepts_a_complete_task(tasks_dir):
    _pkg(tasks_dir, "reg_good", GOOD_TASK.format(name="reg_good"))
    mod = registry.load_task("reg_good", tasks_dir)
    assert mod.NAME == "reg_good"
    assert statebench.tasks.__path__[0] == str(tasks_dir)  # searched first


@pytest.mark.parametrize("edit,problem", [
    (lambda s: s.replace('NAME = "reg_bad"', 'NAME = "other"'), "NAME"),
    (lambda s: s.replace('VARIANTS = ("a", "b", "c")', "VARIANTS = ()"), "at least one variant"),
    (lambda s: s.replace('VARIANTS = ("a", "b", "c")', 'VARIANTS = ("a", "a")'), "unique"),
    (lambda s: s.replace('HELDOUT_VARIANTS = ("c",)', 'HELDOUT_VARIANTS = ("z",)'), "not in VARIANTS"),
    (lambda s: s.replace('HELDOUT_VARIANTS = ("c",)', 'HELDOUT_VARIANTS = ("a", "b", "c")'), "every variant"),
    (lambda s: s.replace('HELDOUT_VARIANTS = ("c",)', ""), "HELDOUT_VARIANTS"),
    (lambda s: s.replace("def oracle(instance): ...", ""), "oracle"),
    (lambda s: s.replace("def near_misses(instance): ...", "near_misses = 3"), "near_misses"),
])
def test_load_task_rejects_incomplete_tasks(tasks_dir, edit, problem):
    _pkg(tasks_dir, "reg_bad", edit(GOOD_TASK.format(name="reg_bad")))
    with pytest.raises(registry.TaskDefinitionError, match=problem):
        registry.load_task("reg_bad", tasks_dir)


def test_load_task_unknown_and_bad_names(tasks_dir):
    for bad in ["reg_nope", "Bad", "x\n", "../x"]:
        with pytest.raises(registry.UnknownTaskError):
            registry.load_task(bad, tasks_dir)


def test_load_grading_never_imports_the_host_half(tasks_dir):
    _pkg(tasks_dir, "reg_split", task_src="raise AssertionError('host half imported')\n",
         grading_src="GRADER_VERSION = '1'\ndef grade(snapshot_dir, instance): ...\n")
    mod = registry.load_grading("reg_split", tasks_dir)
    assert callable(mod.grade)
    assert "statebench.tasks.reg_split.task" not in sys.modules


def test_load_grading_without_grade_is_unknown(tasks_dir):
    _pkg(tasks_dir, "reg_nograde", grading_src="GRADER_VERSION = '1'\n")
    with pytest.raises(registry.UnknownTaskError):
        registry.load_grading("reg_nograde", tasks_dir)


def test_missing_tasks_dir_is_unknown(tmp_path):
    with pytest.raises(registry.UnknownTaskError):
        registry.load_grading("whatever", tmp_path / "missing")
