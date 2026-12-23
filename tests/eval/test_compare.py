"""``eval compare``: refusals, pairing, the paired interval and the McNemar test, on fixture runs (no Docker)."""

import json
import os

import pytest

from statebench.eval import stats
from statebench.eval.__main__ import main as cli_main
from statebench.eval.compare import CompareError, compare_runs, default_out_dir, load_run, render_compare
from tests.eval.test_difficulty_tools import ln, make_run


def lines_from(task, per_seed, split="dev"):
    """per_seed: {seed: [pass/fail/None per attempt]}."""
    return [ln(task, s, a, bool(v), scored=v is not None, split=split)
            for s, outs in per_seed.items() for a, v in enumerate(outs)]


def cmp(tmp_path, a_lines, b_lines, a=None, b=None, **common):
    """Make runs A and B (``common`` settings for both, ``a`` / ``b`` for one) and compare them."""
    a_dir = make_run(tmp_path, "A", a_lines, **(common | (a or {})))
    b_dir = make_run(tmp_path, "B", b_lines, **(common | (b or {})))
    return compare_runs(load_run(a_dir), load_run(b_dir))


# -- refusals ---------------------------------------------------------------------------------------------------------
def test_refuses_different_splits(tmp_path):
    a = make_run(tmp_path, "A", lines_from("t", {0: [True]}), split="dev")
    b = make_run(tmp_path, "B", lines_from("t", {0: [True]}, split="train"), split="train")
    with pytest.raises(CompareError, match="different splits: dev vs train"):
        compare_runs(load_run(a), load_run(b))


def test_refuses_different_tasks(tmp_path):
    a = make_run(tmp_path, "A", lines_from("t", {0: [True]}))
    b = make_run(tmp_path, "B", lines_from("u", {0: [True]}))
    with pytest.raises(CompareError, match="different tasks: t vs u"):
        compare_runs(load_run(a), load_run(b))


def test_refuses_different_grader_versions_and_names_the_task(tmp_path):
    a = make_run(tmp_path, "A", lines_from("t", {0: [True]}) + lines_from("u", {0: [True]}),
                 versions={"t": "t-1", "u": "u-1"})
    b = make_run(tmp_path, "B", lines_from("t", {0: [True]}) + lines_from("u", {0: [True]}),
                 versions={"t": "t-1", "u": "u-2"})
    with pytest.raises(CompareError, match="different grader version for u: u-1 vs u-2"):
        compare_runs(load_run(a), load_run(b))


def test_refuses_a_folder_without_config_and_runs_without_common_episodes(tmp_path):
    os.makedirs(tmp_path / "empty")
    with pytest.raises(CompareError, match="no config.json"):
        load_run(str(tmp_path / "empty"))
    a = make_run(tmp_path, "A", lines_from("t", {0: [True]}))
    b = make_run(tmp_path, "B", lines_from("t", {1: [True]}))
    with pytest.raises(CompareError, match="no episode in common"):
        compare_runs(load_run(a), load_run(b))


# -- a full comparison, attempts = 1 ----------------------------------------------------------------------------------
def test_full_comparison_of_two_single_attempt_runs(tmp_path):
    # task t, 10 seeds: A passes 0-4, B passes all. task u, 2 seeds: A passes both, B fails seed 1.
    a_lines = lines_from("t", {s: [s < 5] for s in range(10)}) + lines_from("u", {0: [True], 1: [True]})
    b_lines = lines_from("t", {s: [True] for s in range(10)}) + lines_from("u", {0: [True], 1: [False]})
    c = cmp(tmp_path, a_lines, b_lines)
    t, u, allg = c["tasks"]["t"], c["tasks"]["u"], c["overall"]
    assert t["fail_to_pass"] == [5, 6, 7, 8, 9] and t["pass_to_fail"] == [] and t["both_pass"] == 5
    assert t["pass_rate_a"] == 0.5 and t["pass_rate_b"] == 1.0 and t["difference"] == pytest.approx(0.5)
    assert t["mcnemar"]["p"] == pytest.approx(0.0625) and t["mcnemar"]["basis"] == "episodes"  # 2 x (1/32)
    lo, hi = t["interval_95"]
    assert 0 < lo < 0.5 < hi < 1 and t["interval_95"] == list(stats.seed_bootstrap([0.0] * 5 + [1.0] * 5))
    assert u["pass_to_fail"] == [1] and u["difference"] == -0.5 and u["mcnemar"]["p"] == 1.0
    # overall: 5 fail->pass, 1 pass->fail: n = 6, (1 + 6) / 64 doubled = 0.21875; rate over 12 seeds
    assert allg["fail_to_pass"] == [{"task": "t", "seed": s} for s in range(5, 10)]
    assert allg["pass_to_fail"] == [{"task": "u", "seed": 1}]
    assert allg["mcnemar"]["p"] == pytest.approx(0.21875)
    assert allg["difference"] == pytest.approx((5 - 1) / 12)
    assert c["paired_episodes"] == 12 and c["setup_differences"] == {}


def test_the_bootstrap_is_reproducible(tmp_path):
    a_lines = lines_from("t", {s: [s < 4] for s in range(8)})
    b_lines = lines_from("t", {s: [s < 6] for s in range(8)})
    first = cmp(tmp_path, a_lines, b_lines)
    again = compare_runs(load_run(str(tmp_path / "A")), load_run(str(tmp_path / "B")))
    assert first["overall"]["interval_95"] == again["overall"]["interval_95"] \
        == list(stats.seed_bootstrap([0.0] * 4 + [1.0] * 2 + [0.0] * 2))


def test_unscored_and_unpaired_episodes_are_left_out_and_counted(tmp_path):
    a_lines = lines_from("t", {0: [True], 1: [None], 2: [False], 3: [True]})
    b_lines = lines_from("t", {0: [True], 1: [True], 2: [True]})  # seed 3 only in A
    c = cmp(tmp_path, a_lines, b_lines)
    assert c["paired_episodes"] == 2 and c["excluded"] == {"only_in_a": 1, "only_in_b": 0, "unscored_in_either": 1}
    assert c["tasks"]["t"]["fail_to_pass"] == [2]


def test_a_setup_difference_is_listed(tmp_path):
    lines = lines_from("t", {0: [True]})
    c = cmp(tmp_path, lines, lines, b={"agent": "claude:claude-opus-5-5"})
    assert c["setup_differences"]["agent"] == ["claude:claude-sonnet-5-5", "claude:claude-opus-5-5"]
    assert c["setup_differences"]["model"] == ["claude-sonnet-5-5", "claude-opus-5-5"]


# -- attempts > 1 -----------------------------------------------------------------------------------------------------
def test_attempts_compare_per_seed_majority(tmp_path):
    a = {0: [True, True, False], 1: [False, False, False], 2: [True, True, True]}
    b = {0: [True, True, True], 1: [True, False, False], 2: [False, False, True]}
    c = cmp(tmp_path, lines_from("t", a), lines_from("t", b), attempts=3)
    t = c["tasks"]["t"]
    # majorities: seed 0 pass/pass, seed 1 fail/fail, seed 2 pass -> fail
    assert t["both_pass"] == 1 and t["both_fail"] == 1 and t["pass_to_fail"] == [2] and t["fail_to_pass"] == []
    assert t["mcnemar"] == {"fail_to_pass": 0, "pass_to_fail": 1, "p": 1.0, "basis": "per-seed majority"}
    # rates: A 2/3, 0, 1 (mean 5/9); B 1, 1/3, 1/3 (mean 5/9); per-seed differences 1/3, 1/3, -2/3
    assert t["pass_rate_a"] == pytest.approx(5 / 9) and t["pass_rate_b"] == pytest.approx(5 / 9)
    assert t["difference"] == pytest.approx(0.0, abs=1e-12)
    assert t["interval_95"] == pytest.approx(list(stats.seed_bootstrap([1 / 3, 1 / 3, -2 / 3])))
    assert t["moved"] == [{"seed": 0, "a": "2/3", "b": "3/3"}, {"seed": 1, "a": "0/3", "b": "1/3"},
                          {"seed": 2, "a": "3/3", "b": "1/3"}]


def test_a_half_and_half_seed_is_a_tie_left_out_of_the_test(tmp_path):
    c = cmp(tmp_path, lines_from("t", {0: [True, False], 1: [False, False]}),
            lines_from("t", {0: [True, True], 1: [True, True]}), attempts=2)
    t = c["tasks"]["t"]
    assert t["ties"] == [0] and t["fail_to_pass"] == [1] and t["mcnemar"]["p"] == 1.0  # n = 1: 2 x 1/2


def test_mixed_attempts_counts_use_majority_when_either_run_has_attempts(tmp_path):
    # A ran once, B three times: pairs exist for attempt 0 only; the majority mode is used
    c = cmp(tmp_path, lines_from("t", {0: [False]}), lines_from("t", {0: [True, True, True]}),
            a={"attempts": 1}, b={"attempts": 3})
    assert c["paired_episodes"] == 1 and c["tasks"]["t"]["mcnemar"]["basis"] == "per-seed majority"
    assert c["tasks"]["t"]["fail_to_pass"] == [0]


# -- held-out ---------------------------------------------------------------------------------------------------------
def test_heldout_runs_compare_on_pass_fail_only(tmp_path):
    def held(per_seed):
        out = lines_from("t", per_seed, split="heldout")
        for x in out:  # a held-out line has no checks and no violations
            x.pop("failed_checks", None), x.pop("violations", None)
        return out

    c = cmp(tmp_path, held({900: [False], 901: [True]}), held({900: [True], 901: [True]}), split="heldout")
    t = c["tasks"]["t"]
    assert t["fail_to_pass"] == [] and t["pass_to_fail"] == []  # held-out: counts only
    assert t["fail_to_pass_count"] == 1 and t["pass_to_fail_count"] == 0 and t["both_pass"] == 1
    assert t["mcnemar"]["fail_to_pass"] == 1 and t["difference"] == pytest.approx(0.5)


def test_no_held_out_seed_number_reaches_compare_md_or_json(tmp_path, capsys):
    seeds = [7771, 7772, 7773, 7774, 7775]
    a_runs = {7771: [True, False, False], 7772: [False, False, False], 7773: [True, True, True],
              7774: [True, False, True], 7775: [False, True, False]}
    b_runs = {7771: [True, True, True], 7772: [True, False, False], 7773: [False, False, True],
              7774: [True, True, True], 7775: [False, True, False]}
    for attempts, (pa, pb) in ((3, (a_runs, b_runs)), (1, ({s: v[:1] for s, v in a_runs.items()},
                                                         {s: v[:1] for s, v in b_runs.items()}))):
        root = tmp_path / f"att{attempts}"
        root.mkdir()
        a = make_run(root, "ha", held3(pa), attempts=attempts, split="heldout")
        b = make_run(root, "hb", held3(pb), attempts=attempts, split="heldout")
        # a real held-out config names its first seed: it must not be copied into the comparison either
        for d in (a, b):
            with open(os.path.join(d, "config.json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
            cfg["first"] = 7771
            with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as fh:
                json.dump(cfg, fh)
        assert cli_main(["compare", a, b]) == 0
        printed = capsys.readouterr().out
        texts = [printed] + [(root / "compare-ha-hb" / n).read_text(encoding="utf-8")
                             for n in ("compare.md", "compare.json")]
        for text in texts:
            for s in seeds:
                assert str(s) not in text, (attempts, s)
        assert "counts only" in texts[1]


def test_heldout_compare_with_attempts_shows_no_counts_or_tie_seeds(tmp_path):
    c = cmp(tmp_path, held3({900: [True, False], 901: [False, False]}), held3({900: [True, True], 901: [True, True]}),
            attempts=2, split="heldout")
    t = c["tasks"]["t"]
    assert t["moved"] == [] and t["ties"] == [] and t["tie_count"] == 1 and t["fail_to_pass"] == []
    assert t["fail_to_pass_count"] == 1
    text = render_compare(c)
    assert "1/2" not in text and "900" not in text and "ties (left out of the test): 1" in text


def test_a_dev_compare_lists_tie_seeds_and_moved_rates(tmp_path):
    d = cmp(tmp_path, lines_from("t", {0: [True, False]}), lines_from("t", {0: [True, True]}), attempts=2)
    assert d["tasks"]["t"]["ties"] == [0] and d["tasks"]["t"]["moved"] == [{"seed": 0, "a": "1/2", "b": "2/2"}]


def held3(per_seed):
    return lines_from("t", per_seed, split="heldout")


def test_runs_with_no_grader_version_anywhere_are_refused(tmp_path):
    bare = [{k: v for k, v in x.items() if k != "grader_version"} for x in lines_from("t", {0: [True]})]
    a = make_run(tmp_path, "A", bare, versions={})
    b = make_run(tmp_path, "B", bare, versions={})
    with pytest.raises(CompareError, match="no grader version recorded for t in A and B"):
        compare_runs(load_run(a), load_run(b))


# -- the command ------------------------------------------------------------------------------------------------------
def test_cli_compare_writes_md_and_json_next_to_run_b(tmp_path, capsys):
    a = make_run(tmp_path, "run-a", lines_from("t", {0: [False], 1: [True]}))
    b = make_run(tmp_path, "run-b", lines_from("t", {0: [True], 1: [True]}))
    assert cli_main(["compare", a, b]) == 0
    out_dir = tmp_path / "compare-run-a-run-b"
    assert default_out_dir(a, b) == str(out_dir)
    with open(out_dir / "compare.json", encoding="utf-8") as fh:
        j = json.load(fh)
    assert j["tasks"]["t"]["fail_to_pass"] == [0] and j["run_a"]["name"] == "run-a"
    md = (out_dir / "compare.md").read_text(encoding="utf-8")
    assert md in capsys.readouterr().out
    assert "fail to pass" in md and "McNemar" in md and "Config: agent" in md and "Same setup" in md
    # --out picks the folder
    custom = tmp_path / "elsewhere"
    assert cli_main(["compare", a, b, "--out", str(custom)]) == 0 and (custom / "compare.md").exists()


def test_cli_compare_refusal_exits_2_and_names_the_reason(tmp_path, capsys):
    a = make_run(tmp_path, "run-a", lines_from("t", {0: [True]}), versions={"t": "t-1"})
    b = make_run(tmp_path, "run-b", lines_from("t", {0: [True]}), versions={"t": "t-2"})
    assert cli_main(["compare", a, b]) == 2
    err = capsys.readouterr().err
    assert "different grader version for t: t-1 vs t-2" in err
    assert not (tmp_path / "compare-run-a-run-b").exists()
