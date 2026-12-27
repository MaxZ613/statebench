"""The specific-check arms on Docker: scripted agents through ``eval run``, the real export and grader, no model. Dev
seeds 0-5 only. Run through the dashboard queue (``--cores 3``)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from statebench.eval import agents, feedback
from statebench.eval.run import EvalConfig, run_eval
from statebench.tasks.sqlite_etl_hard import task as etl

pytestmark = pytest.mark.docker

TOOL = Path(__file__).resolve().parents[2] / "tools" / "specific_check_analysis.py"
ARMS = tuple(f"sqlite_etl_hard@{a}" for a in feedback.SPECIFIC_CHECK_ARMS)
SEEDS = 6
RIGHT, REPAIRED, LEFT_ALONE, STILL_WRONG = CASES = range(4)  # one attempt number each


def script(inst, case):
    """(commands before the first submit, commands after the message). ``tr``: some seeds' logs are UTF-16."""
    clean, misses = "rm -f events.db answer.tsv", etl.near_misses(inst)
    oracle, wrong = etl.oracle(inst).commands, misses["rare_forms_missed"].commands
    return {RIGHT: (oracle, ["echo must-not-run"]), REPAIRED: (wrong, [clean, *oracle]),
            LEFT_ALONE: (wrong, ["cat answer.tsv > /dev/null; ls -la; cat logs/* | tr -d '\\000' | grep -a 'event=evt-' | head -n 40"]),
            STILL_WRONG: (wrong, [clean, *misses["amount_dash_as_text"].commands])}[case]


def test_all_arms_from_the_run_to_the_analysis(tmp_path, run_id, labels, monkeypatch):
    built = {}

    def build(_spec, *, instance, attempt, tasks_dir):
        before, after = script(instance, attempt)
        built[instance.seed, attempt] = len(after)
        submit = {"tool": "submit"}
        return agents.ScriptedAgent("oracle", [*({"tool": "bash", "command": c} for c in before), submit,
                                               *({"tool": "bash", "command": c} for c in after), submit])

    monkeypatch.setattr(agents, "build", build)
    res = run_eval(EvalConfig(agent="oracle", tasks=ARMS, seeds=SEEDS, attempts=len(CASES), workers=3,
                              out_dir=str(tmp_path), run_id=run_id, labels=labels))
    assert len(res.lines) == 3 * SEEDS * len(CASES)
    for ln in res.lines:
        case, extra = ln["attempt"], ln["double_check"]
        first, final = extra["first_files_sha256"], extra["final_files_sha256"]
        assert ln["scored"] and ln["end"] == "submit" and ln["grader_version"] == "sqlite_etl_hard-3", ln
        assert (ln["first"]["reward"], ln["reward"]) == {RIGHT: (1.0, 1.0), REPAIRED: (0.0, 1.0)}.get(case, (0.0, 0.0))
        assert all(len(h) == 64 for f in (first, final) for h in f.values()), ln
        assert extra["state"] == ("right_at_first" if case == RIGHT else "message_sent")
        assert extra["commands_after"] == (None if case == RIGHT else built[ln["seed"], case])
        assert (first == final) == (case in (RIGHT, LEFT_ALONE)), ln

    spec = importlib.util.spec_from_file_location("specific_check_analysis", TOOL)
    sa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sa)
    config, lines = sa.fa.load(res.run_dir, sa.ARMS)
    r = sa.analyse(config, lines, res.run_dir)
    assert r["seeds"] == list(range(SEEDS)) and not r["unexplained"] and not r["disagreeing"]
    for a in sa.ARMS:
        t = r["totals"]
        assert (t[f"right {a}"], t[f"sent {a}"], t[f"repaired {a}"], t[f"ran {a}"]) == (6, 18, 6, 18)
        assert (t[f"not repaired, untouched {a}"], t[f"not repaired, touched {a}"]) == (6, 6)
        assert r["looked"][a] == 6  # only the episodes left alone print the raw log
    text = sa.render(config, r)
    assert "**Not the designed run**" in text and "1 not clear" in text and "2 not clear" in text


@pytest.mark.parametrize("arm", ARMS)
def test_a_result_file_that_is_a_link_or_unreadable(images, run_id, labels, arm):
    """What the real tar says about them, and that a hard link is followed to its content."""
    from statebench.eval.feedback_env import FeedbackEnv
    from statebench.eval.run import PausableClock
    with FeedbackEnv(arm, clock=PausableClock(), images=images, run_id=run_id, labels=labels) as env:
        env.reset(0)
        env.step({"tool": "bash", "command": "printf x > a.db; ln a.db events.db; touch answer.tsv; chmod 0 answer.tsv"})
        env.step({"tool": "submit"})
        env.step({"tool": "bash", "command": "rm answer.tsv; ln -s docs answer.tsv; truncate -s 1T big; truncate -s 1T events.db"})
        env.step({"tool": "submit"})
        assert env.grade().reward == 0.0
        extra = env.trajectory()["feedback"]["double_check"]
    assert extra["first_files_sha256"] == {
        "events.db": "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881", "answer.tsv": None}
    assert extra["final_files_sha256"] == {"events.db": None, "answer.tsv": None}
