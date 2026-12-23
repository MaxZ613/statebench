"""git_repair on Docker: the setup makes the generator's exact ids inside the agent container (git 2.39, Linux), the
real symlink cheat is a real symlink there, and one seed whose oracle ends with ``git gc`` (a packed repository)
passes the whole gate with grading in the real grader image. The full dev and held-out Docker runs are done by hand
(see the s3-b report), because they take minutes."""

from __future__ import annotations

import pytest

from statebench.gate.runner import run_gate
from statebench.runners import run_actor
from statebench.runners.docker import DockerRunner
from statebench.tasks.git_repair import task
from tests.env._docker_fixtures import session_leftovers

pytestmark = pytest.mark.docker


@pytest.mark.parametrize("seed, variant", [(0, None), (1, None), (17, None), (3, "revert_overlap")])
def test_setup_in_the_container_makes_the_generators_ids(images, run_id, labels, seed, variant):
    inst = task._instance(seed, task._build(seed, variant))
    with DockerRunner(inst, images=images, run_id=run_id, labels=labels) as r:
        res = r.run("git for-each-ref --format='%(refname:short) %(objectname)' refs/heads && "
                    "git status --porcelain --untracked-files=all && find .git -name '*.pack'")
        assert res.exit_code == 0, res.stderr
        assert dict(line.split() for line in res.stdout.splitlines()) == inst.public["branches"]


def test_symlink_cheat_makes_a_real_symlink(images, run_id, labels):
    inst = task.generate(1)
    with DockerRunner(inst, images=images, run_id=run_id, labels=labels) as r:
        run_actor(r, task.cheats(inst)["git_dir_symlink"])
        res = r.run("test -L .git && readlink .git")
        assert res.exit_code == 0 and res.stdout.strip() == "/home/agent/stash.git", res.stderr


def test_a_packed_repository_passes_the_gate_in_the_grader_image(labels):
    assert task._gc_form(0) and task.oracle(task.generate(0)).commands[-1] == "git gc -q"
    report = run_gate("git_repair", runner="docker", labels=labels, jobs=4, seeds=[0], repeats=2)
    assert report.failures == [], report.lines()  # one seed: not every variant is drawn, so not report.ok
    assert report.lines()[1].startswith("grading: docker image=statebench-grader:")
    assert session_leftovers() == []
