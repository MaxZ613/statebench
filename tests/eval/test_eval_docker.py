"""The runner end to end on Docker: scripted agents on every task, held-out redaction, the noise check.

Uses up to 4 cores."""

import json
import os

import pytest

from statebench.eval.run import EvalConfig, run_eval

pytestmark = pytest.mark.docker

TASKS = ("toy_sum", "git_repair", "sqlite_etl")
SHARED_VIOLATIONS = ("protected_modified", "protected_missing", "snapshot_caps", "special_file", "container_dead",
                     "export_too_large", "export_timeout", "export_oom", "export_incomplete", "grader_error",
                     "table_faked")


def _cfg(tmp_path, run_id, labels, **kw):
    base = {"tasks": TASKS, "seeds": 3, "first": 0, "workers": 3, "out_dir": str(tmp_path), "run_id": run_id,
            "labels": labels}
    base.update(kw)
    return EvalConfig(**base)


def test_oracle_scores_1_on_every_task(tmp_path, run_id, labels):
    res = run_eval(_cfg(tmp_path, run_id, labels, agent="oracle"))
    assert [(ln["task"], ln["seed"], ln["reward"], ln["category"]) for ln in res.lines] == \
        [(t, s, 1.0, "pass") for t in sorted(TASKS) for s in range(3)]
    assert res.summary["overall"]["passes"] == 9 and res.summary["overall"]["unscored"] == 0


@pytest.mark.parametrize("agent", ["null", "random"])
def test_null_and_random_score_0(tmp_path, run_id, labels, agent):
    res = run_eval(_cfg(tmp_path, run_id, labels, agent=agent))
    assert len(res.lines) == 9
    assert all(ln["scored"] and ln["reward"] == 0.0 for ln in res.lines), [ln["category"] for ln in res.lines]


def test_a_final_heldout_run_passes_and_holds_no_check_names(tmp_path, run_id, labels):
    # every check name the tasks report, from a dev run of the null agent (its grades fail and list every check)
    dev = run_eval(_cfg(tmp_path, run_id + "-dev", labels, agent="null", seeds=1))
    names = set(SHARED_VIOLATIONS)
    for ln in dev.lines:
        with open(os.path.join(dev.run_dir, "trajectories", f"{ln['task']}-{ln['seed']}-0.json"),
                  encoding="utf-8") as fh:
            grade = json.load(fh)["env"]["grade"]
        names |= {c["name"] for c in grade["checks"]} | {v["name"] for v in grade["violations"]}
    assert len(names) > len(SHARED_VIOLATIONS)
    res = run_eval(_cfg(tmp_path, run_id, labels, agent="oracle", split="heldout", final=True, seeds=2,
                        first=None))
    assert [ln["reward"] for ln in res.lines] == [1.0] * 6 and {ln["split"] for ln in res.lines} == {"heldout"}
    for root, _dirs, files in os.walk(res.run_dir):
        for f in files:
            with open(os.path.join(root, f), encoding="utf-8") as fh:
                text = fh.read()
            for name in sorted(names):
                assert f'"{name}"' not in text and f":{name}" not in text, (f, name)
            assert '"checks"' not in text and '"violations"' not in text, f


def test_noise_with_the_oracle_has_no_flips(tmp_path, run_id, labels):
    res = run_eval(_cfg(tmp_path, run_id, labels, agent="oracle", tasks=("toy_sum",), seeds=2, attempts=2,
                        kind="noise", workers=2))
    assert res.summary["noise"]["overall"]["flip_rate"] == 0 and res.summary["overall"]["passes"] == 4
