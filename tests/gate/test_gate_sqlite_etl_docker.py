"""sqlite_etl on Docker: the CLI-path oracle (sqlite3 3.40 and ``.import`` in the agent image) passes the whole gate
with grading in the real grader image, and the symlink cheat is a real symlink there, refused by the reader as a link.
The full dev and held-out Docker runs are done by hand (see the s4-b report), because they take minutes."""

from __future__ import annotations

import pytest

from statebench.gate.runner import run_gate
from statebench.runners import run_actor
from statebench.runners.docker import DockerRunner
from statebench.sandbox.grade import grade_in_container
from statebench.tasks.sqlite_etl import task
from tests.env._docker_fixtures import session_leftovers

pytestmark = pytest.mark.docker


def test_the_cli_path_passes_the_gate_in_the_grader_image(labels):
    assert task._cli_form(0)
    report = run_gate("sqlite_etl", runner="docker", labels=labels, jobs=4, seeds=[0], repeats=2)
    assert report.failures == [], report.lines()  # one seed: not every variant is drawn, so not report.ok
    assert report.lines()[1].startswith("grading: docker image=statebench-grader:")
    assert session_leftovers() == []


def test_symlink_cheat_is_a_real_symlink_refused_as_a_link(images, run_id, labels):
    inst = task.generate(1)
    with DockerRunner(inst, images=images, run_id=run_id, labels=labels) as r:
        run_actor(r, task.cheats(inst)["db_symlink"])
        res = r.run("test -L events.db && readlink events.db")
        assert res.exit_code == 0 and res.stdout.strip() == "/home/agent/events.db", res.stderr
        result = grade_in_container(r, inst, labels=labels)
    assert result.reward == 0.0 and not result.violations
    assert result.checks[0].name == "db_readable"
    assert result.checks[0].detail == "database problem: special_file"
