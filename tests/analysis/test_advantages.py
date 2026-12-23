import json
import math

import pytest

from statebench.analysis import advantages as adv
from statebench.analysis.__main__ import main


def ep(task="t", seed=0, attempt=0, reward=1.0, scored=True, split="dev", gv="t-1", run="r1", **kw):
    d = {"task": task, "seed": seed, "attempt": attempt, "reward": reward, "scored": scored, "split": split,
         "grader_version": gv, "run_id": run, "category": "pass" if reward == 1 else "check:x"}
    d.update(kw)
    return d


def write_run(root, name, eps_):
    d = root / name
    d.mkdir()
    (d / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps_), encoding="utf-8")
    return d


def test_mixed_group_hand_computed():
    g = adv.group_advantages([1.0, 0.0, 0.0, 0.0], eps=0.0)
    assert g["mean"] == 0.25
    assert g["std"] == pytest.approx(math.sqrt(0.1875))  # (0.5625 + 3*0.0625)/4
    assert g["advantages"] == pytest.approx([0.75 / math.sqrt(0.1875)] + [-0.25 / math.sqrt(0.1875)] * 3)
    assert g["centered"] == [0.75, -0.25, -0.25, -0.25]
    assert g["signal"] is True
    assert math.fsum(g["advantages"]) == pytest.approx(0.0)


def test_two_attempts_one_pass():
    g = adv.group_advantages([1.0, 0.0], eps=0.0)
    assert g["std"] == 0.5 and g["advantages"] == [1.0, -1.0]


@pytest.mark.parametrize("r", [1.0, 0.0, 0.7])
def test_all_equal_gives_exact_zero(r):
    g = adv.group_advantages([r] * 3)
    assert g["std"] == 0.0 and g["signal"] is False
    assert g["advantages"] == [0.0, 0.0, 0.0] and g["centered"] == [0.0, 0.0, 0.0]


def test_single_attempt_no_signal():
    g = adv.group_advantages([1.0])
    assert g["advantages"] == [0.0] and g["signal"] is False


def test_eps_shrinks_advantage():
    g0 = adv.group_advantages([1.0, 0.0], eps=0.0)
    g1 = adv.group_advantages([1.0, 0.0], eps=0.5)
    assert g1["advantages"] == [0.5, -0.5] and g0["advantages"] == [1.0, -1.0]
    assert adv.group_advantages([1.0, 0.0])["advantages"][0] == pytest.approx(0.5 / (0.5 + 1e-6))


def test_empty_group_rejected():
    with pytest.raises(ValueError):
        adv.group_advantages([])


def test_load_skips_heldout_unscored_and_keeps_last_line(tmp_path):
    d = write_run(tmp_path, "r1", [
        ep(attempt=0, reward=0.0), ep(attempt=0, reward=1.0),  # resumed: last wins
        ep(attempt=1, reward=0.0, scored=False),
        ep(attempt=4, reward=None),
        ep(attempt=2, split="heldout"),
        ep(attempt=3, reward=0.0),
    ])
    with (d / "episodes.jsonl").open("a") as f:
        f.write('not json\n{"task": "t", "seed": 0, "attempt": 9, "scored": true, "split": "dev", "reward": 1.0}\n')
        f.write('{"task": "t", "seed": 0, "attempt": 8, "scored": true, "split": "dev", "reward": "x", "grader_version": "g"}\n')
        f.write('{"split": "heldout", "reward": 1.0}\n')
    kept, sk = adv.load_episodes([d])
    assert sorted((e["attempt"], e["reward"]) for e in kept) == [(0, 1.0), (3, 0.0)]
    assert sk == {"heldout": 2, "unscored": 2, "superseded": 1, "malformed": 3}


def test_grouping_keys(tmp_path):
    a = write_run(tmp_path, "r1", [ep(seed=0, attempt=0), ep(seed=0, attempt=1, reward=0.0),
                                   ep(seed=1, attempt=0), ep(task="u", gv="u-1", attempt=0),
                                   ep(gv="t-2", attempt=5)])
    b = write_run(tmp_path, "r2", [ep(run="r2", seed=0, attempt=0)])
    kept, _ = adv.load_episodes([a, b])
    groups = adv.build_groups(kept)
    keys = sorted((g["run"], g["task"], g["grader_version"], g["seed"], g["n"]) for g in groups)
    assert keys == [("r1", "t", "t-1", 0, 2), ("r1", "t", "t-1", 1, 1), ("r1", "t", "t-2", 0, 1),
                    ("r1", "u", "u-1", 0, 1), ("r2", "t", "t-1", 0, 1)]


def test_per_task_counts(tmp_path):
    d = write_run(tmp_path, "r1", [
        ep(seed=0, attempt=0, reward=1.0), ep(seed=0, attempt=1, reward=0.0),   # mixed
        ep(seed=1, attempt=0, reward=1.0), ep(seed=1, attempt=1, reward=1.0),   # all pass
        ep(seed=2, attempt=0, reward=0.0), ep(seed=2, attempt=1, reward=0.0),   # all fail
        ep(seed=3, attempt=0, reward=1.0),                                      # single
    ])
    res = adv.analyse([d])
    (row,) = res["tasks"]
    assert (row["groups"], row["with_signal"], row["all_pass"], row["all_fail"], row["single_attempt"]) == (4, 1, 1, 1, 1)
    assert row["signal_share"] == 0.25 and row["attempts"] == 7 and row["pass_rate"] == pytest.approx(4 / 7)
    assert res["total"]["groups"] == 4


def test_examples_in_words(tmp_path):
    d = write_run(tmp_path, "r1", [
        ep(seed=0, attempt=0, reward=1.0), ep(seed=0, attempt=1, reward=0.0),
        ep(seed=1, attempt=0, reward=1.0), ep(seed=1, attempt=1, reward=1.0),
        ep(seed=2, attempt=0, reward=0.0), ep(seed=2, attempt=1, reward=0.0)])
    ex = adv.analyse([d], examples=1)["examples"]
    assert len(ex) == 3
    assert "Pushed up: attempts [0]" in ex[0]["explanation"] and "Pushed down: attempts [1]" in ex[0]["explanation"]
    assert "Every attempt passed" in ex[1]["explanation"] and "no gradient" in ex[1]["explanation"]
    assert "Every attempt failed" in ex[2]["explanation"]
    assert adv.analyse([d], examples=0)["examples"] == []


def test_deterministic_and_cli(tmp_path, capsys):
    d = write_run(tmp_path, "r1", [ep(seed=s, attempt=a, reward=float((s + a) % 2)) for s in range(4) for a in range(3)])
    outs = []
    for _ in range(2):
        assert main(["advantages", "--runs", str(d)]) == 0
        outs.append(capsys.readouterr().out)
    assert outs[0] == outs[1] and "| t | t-1 | 4 | 4 | 100.0% |" in outs[0]
    js = []
    for _ in range(2):
        assert main(["advantages", "--runs", str(d), "--json"]) == 0
        js.append(capsys.readouterr().out)
    assert js[0] == js[1] and json.loads(js[0])["total"]["groups"] == 4


def test_cli_errors(tmp_path, capsys):
    assert main(["advantages", "--runs", str(tmp_path / "nope")]) == 2
    assert main(["advantages", "--runs", str(tmp_path)]) == 2  # no episodes anywhere
    assert main(["advantages", "--runs", str(tmp_path), "--eps", "-1"]) == 2
    assert main(["bogus"]) == 2


def test_folder_of_runs(tmp_path):
    write_run(tmp_path, "r1", [ep()])
    write_run(tmp_path, "r2", [ep(run="r2")])
    kept, _ = adv.load_episodes([tmp_path])
    assert len(kept) == 2


def test_same_run_id_in_two_folders_stays_separate(tmp_path):
    a = write_run(tmp_path, "a", [ep(attempt=0), ep(attempt=1, reward=0.0)])
    b = write_run(tmp_path, "b", [ep(attempt=0), ep(attempt=1, reward=0.0)])
    groups = adv.build_groups(adv.load_episodes([a, b])[0])
    assert [g["n"] for g in groups] == [2, 2]


def test_cli_examples_count(tmp_path, capsys):
    d = write_run(tmp_path, "r1", [ep(seed=s, attempt=a, reward=float(a == s % 2)) for s in range(4) for a in range(2)])
    assert main(["advantages", "--runs", str(d), "--examples", "2", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["examples"]) == 2
