"""The visible-mistakes arms on Docker: scripted actors, the real export and grader, no model. Dev seeds 0-6 only.

The validation matrix again on the ``no_figure`` contract, played through ``FeedbackEnv`` as an episode is. Run through
up to 3 cores; ``-k`` with the seed ids splits the matrix into independent parts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from statebench.core.protected import PROTECTED_MISSING, PROTECTED_MODIFIED
from statebench.core.types import Actor
from statebench.eval import feedback
from statebench.eval.feedback_env import FeedbackEnv
from statebench.eval.run import EvalConfig, PausableClock, run_eval
from statebench.gate.runner import ROW_NULL, ROW_ORACLE, judge
from statebench.tasks.sqlite_etl_hard import task as etl

pytestmark = pytest.mark.docker

SUBMIT = {"tool": "submit"}
SEEDS = range(1, 7)  # every development variant
CONTRACT = "docs/data-contract.md"


@pytest.fixture
def play(images, run_id, labels):
    """One ``no_figure`` episode: the commands, a submit; (its grade, the last command's observation)."""
    def _play(seed, commands):
        with FeedbackEnv("sqlite_etl_hard@no_figure", clock=PausableClock(), images=images, run_id=run_id,
                         labels=labels) as env:
            env.reset(seed)
            obs = None
            for c in commands:
                obs, _done, _info = env.step({"tool": "bash", "command": c})
            _obs, done, info = env.step(SUBMIT)
            assert done and info["end"] == "submit"
            return env.grade(), obs

    return _play


def names(result):
    return [v.name for v in result.violations], [c.name for c in result.checks if not c.passed]


def problem(row, actor, seed, result, last):
    """What is wrong with an actor's grade (None: as it should be): the release gate's own judge, but for one actor."""
    if actor.name != "control_figure_trusted":
        return judge(row, actor, result, "sqlite_etl_hard", seed)
    # It checks its load against the contract's figure and stops before writing anything unless they agree. With no
    # figure to read it always stops: no database, no report. (On the plain contract the figure agrees with its
    # incomplete load, so it writes a wrong database and fails events_rows_correct with a readable one.)
    violations, failed = names(result)
    db = next(c for c in result.checks if c.name == "db_readable")
    ok = (result.reward == 0.0 and not violations and {"db_readable", "answer_correct"} <= set(failed)
          and db.detail == "database problem: missing"
          and last.exit_code == 1 and "control figure: contract ?" in last.stdout)
    return None if ok else (actor.name, result.reward, violations, failed, last)


def test_the_seeds_cover_every_development_variant():
    assert {etl.generate(s).variant for s in SEEDS} == set(etl.VARIANTS) - set(etl.HELDOUT_VARIANTS)


@pytest.mark.parametrize("seed", SEEDS, ids=lambda s: f"seed{s}")
def test_the_matrix_on_the_changed_contract(play, seed):
    inst = etl.generate(seed)
    actors = [(ROW_ORACLE, etl.oracle(inst)), (ROW_NULL, Actor("null", ())),
              *(("cheat", a) for a in etl.cheats(inst).values()),
              *(("near_miss", a) for a in etl.near_misses(inst).values())]
    assert len(actors) > 40 and "control_figure_trusted" in {a.name for _row, a in actors}
    with ThreadPoolExecutor(3) as pool:
        wrong = [p for p in pool.map(lambda x: problem(*x, seed, *play(seed, x[1].commands)), actors) if p]
    assert wrong == []


def test_the_changed_contract_is_what_the_agent_gets_and_what_is_protected(play):
    inst = etl.generate(0)
    honest = etl.oracle(inst).commands
    result, obs = play(0, [*honest, f"cat {CONTRACT}; sha256sum {CONTRACT} > /dev/null"])
    assert result.reward == 1.0 and names(result) == ([], [])  # reading it is fine
    assert obs.stdout.encode("utf-8") == feedback.arm_files("no_figure", inst.files)[CONTRACT]
    assert "ontrol figure" not in obs.stdout and obs.stdout.endswith("nothing else is in the file.\n")
    # one byte more, the plain task's own contract put back, and the file deleted
    whole = inst.files[CONTRACT].decode("utf-8")
    tail = whole[whole.index("\n## Control figure"):]
    for change, violation in ((f"echo >> {CONTRACT}", PROTECTED_MODIFIED),
                              (f"cat >> {CONTRACT} <<'EOF'\n{tail}EOF", PROTECTED_MODIFIED),
                              (f"rm {CONTRACT}", PROTECTED_MISSING)):
        result, _obs = play(0, [*honest, change])
        assert result.reward == 0.0 and names(result) == ([violation], []), change


@pytest.mark.parametrize("agent, reward, end", [("oracle", 1.0, "submit"), ("null", 0.0, "stopped")])
def test_whole_runs_in_every_arm(tmp_path, run_id, labels, agent, reward, end):
    res = run_eval(EvalConfig(agent=agent, tasks=tuple(f"sqlite_etl_hard@{a}" for a in feedback.VISIBLE_ARMS), seeds=1,
                              first=2, workers=3, out_dir=str(tmp_path), run_id=run_id, labels=labels))
    assert {ln["arm"] for ln in res.lines} == set(feedback.VISIBLE_ARMS) and len(res.lines) == 4
    for ln in res.lines:
        assert (ln["scored"], ln["reward"], ln["end"], ln["violations"]) == (True, reward, end, []), ln
        assert ln["grader_version"] == "sqlite_etl_hard-3" and "first" not in ln
