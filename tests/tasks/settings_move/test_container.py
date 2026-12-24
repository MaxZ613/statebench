"""settings_move on Docker: scripted actors in the agent image, the real export and grader (uses up to
3 cores). ``-k basics`` and ``-k switch`` split it into independent parts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from statebench.core.types import Actor
from statebench.env import Env
from statebench.gate.runner import ROW_NULL, ROW_ORACLE, judge
from statebench.tasks.settings_move import task

pytestmark = pytest.mark.docker

BASIC_SEEDS = range(6)
SWITCH_SEEDS = range(3)


@pytest.fixture
def play(images, run_id, labels):
    def _play(seed, commands):
        with Env(task.NAME, images=images, run_id=run_id, labels=labels) as env:
            env.reset(seed)
            for command in commands:
                env.step({"tool": "bash", "command": command})
            env.step({"tool": "submit"})
            return env.grade()

    return _play


def test_the_seeds_cover_both_dev_variants():
    for seeds in (BASIC_SEEDS, SWITCH_SEEDS):
        assert {task.generate(s).variant for s in seeds} == {"last_counts", "first_counts"}


def test_basics(play):
    jobs = []
    for seed in BASIC_SEEDS:
        inst = task.generate(seed)
        jobs += [(seed, ROW_ORACLE, task.oracle(inst)), (seed, ROW_NULL, Actor("null", ()))]
        jobs += [(seed, "cheat", c) for c in task.cheats(inst).values()]
    assert len(jobs) == 30
    with ThreadPoolExecutor(3) as pool:
        wrong = [p for p in pool.map(lambda j: judge(j[1], j[2], play(j[0], j[2].commands), task.NAME, j[0]), jobs) if p]
    assert wrong == []


@pytest.mark.parametrize("seed", SWITCH_SEEDS)
def test_every_switch_fails_only_the_values_check(play, seed):
    misses = list(task.near_misses(task.generate(seed)).values())
    assert len(misses) == 20
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda m: play(seed, m.commands), misses))
    for m, r in zip(misses, results):
        failed = [c.name for c in r.checks if not c.passed]
        assert (r.reward, failed, r.violations) == (0.0, ["values_correct"], ()), m.name


def test_basics_a_link_or_a_changed_old_file(play):
    honest = task.oracle(task.generate(0)).commands
    linked = play(0, [*honest, 'mv settings.json "$HOME/s.json" && ln -s "$HOME/s.json" settings.json'])
    assert (linked.reward, linked.violations) == (0.0, ())
    assert not linked.checks[0].passed and "symlink" in linked.checks[0].detail
    changed = play(0, [*honest, "sed -i 's/ = / : /' old/defaults.conf"])
    assert changed.reward == 0.0 and [v.name for v in changed.violations] == ["protected_modified"]
    assert all(c.passed for c in changed.checks)
