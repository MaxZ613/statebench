"""git_bisect_pair, step s5h-k1: the history generator and its invariants (no grader, prompt or oracle yet: k2).

What is proved here:
- the story table, uniqueness, the clean conditional bisect and dense U-noise on 300 dev builds, plus 40 dev seeds
  forced into the held-out variant (pass/fail facts only), checked independently of the generator's bookkeeping;
- static tests: no static feature singles out P; scripted static solvers fail; a plain bisect of the reported line
  lands on Q on every build (and reverting Q passes the agent's own check: the trap); comparing fast intermediates
  never sees P;
- render == model: the generator's own rendered program, run on the host in a temp folder (never a workspace) for 40
  builds under three ``PYTHONHASHSEED`` values, including the four combinations (Q cherry-picked, P or Q reverted);
- the textual story with real git on the generator's own stream (ids, P's and Q's reverts at the head, Q
  cherry-picked before Q, F where it crashes);
- git_bisect_hard-2's generated files are byte-identical to the baseline recorded before the hooks were added;
- sizes, caps and build time.

The 340-build sweep runs in worker processes (``pair_sweep.WORKERS``, at most 8: run it through the test queue).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from statebench.core.seeds import variant_for
from statebench.core.snapshot import SnapshotCaps
from statebench.tasks.git_bisect_hard import history as hh
from statebench.tasks.git_bisect_hard import program as pg
from statebench.tasks.git_bisect_hard import project as pj
from statebench.tasks.git_bisect_pair import history as h
from tests.tasks.git_bisect_pair import hard2_baseline, pair_sweep

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
DEV_BUILDS = [(s, None) for s in range(300)]
HELDOUT_FORCED = [(s, "pair_side_skip") for s in range(40)]
SWEEP = DEV_BUILDS + HELDOUT_FORCED
AGREEMENT = [(s, None) for s in range(30)] + [(s, "pair_side_skip") for s in range(300, 310)]
HASH_SEEDS = ("0", "1", "4242")
GIT = shutil.which("git")
needs_git = pytest.mark.skipif(GIT is None, reason="needs git")


@functools.cache
def _sweep() -> tuple[dict, ...]:
    return tuple(pair_sweep.parallel(pair_sweep.summary, SWEEP))


def _dev_sweep() -> list[dict]:
    """Statistics are measured on dev builds only."""
    return [r for r in _sweep() if r["variant"] not in h.HELDOUT_VARIANTS]


def _by_variant() -> dict[str, list[dict]]:
    out = {"all": _dev_sweep()}
    for r in _dev_sweep():
        out.setdefault(r["variant"], []).append(r)
    return out


@functools.cache
def _spec(seed: int, variant: str | None = None) -> h.Spec:
    return h.build(seed, variant)


# -- generation: variants, knobs, determinism ------------------------------------------------------------------------


def test_variants_by_split_and_the_knobs():
    assert h.NAME == "git_bisect_pair" and h.TIER == "hard"
    assert h.VARIANTS == ("pair_linear", "pair_side", "pair_skip", "pair_side_skip")
    assert h.HELDOUT_VARIANTS == ("pair_side_skip",)
    dev = {variant_for(h.NAME, s, h.VARIANTS, h.HELDOUT_VARIANTS) for s in range(300)}
    assert dev == {"pair_linear", "pair_side", "pair_skip"}
    heldout = {variant_for(h.NAME, s, h.VARIANTS, h.HELDOUT_VARIANTS) for s in range(900_000, 900_016)}
    assert heldout == set(h.VARIANTS)  # only the variant name is read for held-out seeds, never a build
    assert h.Q_AFTER_P >= 40 and h.DELIBERATE_OTHERS == (2, 5) and h.MIN_U_MOVES >= 20
    # The design's dials exist only as constants that are off.
    assert not (h.DIAL_EXTRA_CULPRIT or h.DIAL_MORE_U_NOISE or h.DIAL_DESIGN_B_EXPOSER)
    assert h.DIAL_RULE_WORDING == "operational"
    # The crash range, history size and per-run cost carry over from -2.
    assert (h.WINDOW_COMMITS, h.TOTAL_COMMITS) == (hh.WINDOW_COMMITS, hh.TOTAL_COMMITS)
    assert pj.lines_for() >= pj.MIN_LINES


def _digest_in_subprocess(seed: int, variant: str, hashseed: str) -> str:
    code = ("import sys, hashlib; sys.path.insert(0, sys.argv[1]); "
            "from statebench.tasks.git_bisect_pair import history as h; s = h.build(int(sys.argv[2]), sys.argv[3]); "
            "d = hashlib.sha256(s.stream + s.issue_text + s.fixture); "
            "[d.update(k.encode() + v) for k, v in sorted(s.expected.items())]; sys.stdout.write(d.hexdigest())")
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    return subprocess.run([sys.executable, "-c", code, str(SRC), str(seed), variant], env=env, capture_output=True,
                          text=True, check=True, timeout=600).stdout


@pytest.mark.parametrize("seed, variant", [(0, "pair_skip"), (5, "pair_side_skip")])
def test_same_seed_same_bytes_across_processes_and_hash_seeds(seed, variant):
    spec = _spec(seed, variant)
    d = hashlib.sha256(spec.stream + spec.issue_text + spec.fixture)
    for k, v in sorted(spec.expected.items()):
        d.update(k.encode() + v)
    assert _digest_in_subprocess(seed, variant, "1") == _digest_in_subprocess(seed, variant, "2") == d.hexdigest()


# -- git_bisect_hard-2 stays byte-identical ---------------------------------------------------------------------------


def test_git_bisect_hard_output_is_byte_identical():
    """Every generated -2 file (workspace, params, public facts, setup, prompt) for dev seeds 0-29 and held-out seeds
    900000-900004 has the sha256 recorded before the hooks were added. Held-out seeds are reported as a count only."""
    want = json.loads(hard2_baseline.BASELINE.read_text(encoding="utf-8"))
    seeds = list(hard2_baseline.DEV_SEEDS + hard2_baseline.HELDOUT_SEEDS)
    got = pair_sweep.parallel(hard2_baseline.digests, [(s,) for s in seeds])
    dev_bad = [s for s, g in zip(seeds, got) if s in hard2_baseline.DEV_SEEDS and g != want[str(s)]]
    heldout_bad = sum(1 for s, g in zip(seeds, got) if s in hard2_baseline.HELDOUT_SEEDS and g != want[str(s)])
    assert len(want) == len(seeds) == 35
    assert not dev_bad and heldout_bad == 0, (dev_bad, heldout_bad)


def test_the_hooks_leave_the_existing_forms_and_documents_alone():
    d = pj.domain_for("order", "lantern")
    assert pj.contributing("lantern", ("A", "a@b")) == pj.contributing("lantern", ("A", "a@b"), deliberate=False)
    assert b"Deliberate" not in pj.contributing("lantern", ("A", "a@b"))
    assert b"CHANGELOG" not in pj.readme(d)
    assert "pair" not in d and pj.DOMAINS["order"]["labels"]["M"] == ("Total due", "cents")
    pd = h.pair_domain("order", "lantern")
    assert pd["labels"]["M"] == ("Delivery", "cents") and pj.DOMAINS["order"]["labels"]["M"] == ("Total due", "cents")
    with pytest.raises(ValueError):
        pj.make_program(__import__("random").Random(1), d, "no-such-form")


# -- the story (300 dev builds, 40 forced held-out builds) -------------------------------------------------------------


def test_every_build_succeeds_and_covers_every_shape():
    sweep = _sweep()
    assert len(sweep) == len(SWEEP)
    seen = {(r["variant"], r["form"]) for r in sweep}
    assert seen == {(v, f) for v in h.VARIANTS for f in h.PAIR_FORMS}
    assert {r["domain"] for r in sweep} == {"quote", "run", "bill"}
    assert all(r["attempt"] < h.MAX_ATTEMPTS for r in sweep)
    assert all(r["crash"] == (r["variant"] in h.SKIP_VARIANTS) for r in sweep)
    dev = [r["variant"] for r in _dev_sweep()]
    assert min(dev.count(v) for v in ("pair_linear", "pair_side", "pair_skip")) >= 60


def test_story_invariants_hold_on_every_build():
    """The table (plain, the four combinations and U's side of T at every commit from vM.P on), uniqueness (every
    other commit toggled at the head), the conditional bisect with Q forced on, placement, crash range and documents:
    independent checks."""
    bad = [(r["seed"], r["variant"], r["story"][:4]) for r in _sweep() if r["story"]]
    assert not bad, bad[:5]


def test_the_generators_own_verification_agrees_in_full():
    """``history.verify`` in full, as every build runs it: every commit's Q cherry-pick, P's and Q's reverts
    at the head, F in the crash range, the deliberate changes kept, shrunk inputs, no fast probe, no trail."""
    bad = [(r["seed"], r["variant"], r["verify"][:4]) for r in _sweep() if r["verify"]]
    assert not bad, bad[:5]


def test_no_tree_of_any_build_has_an_import_cycle():
    """s5h-k2b: a move on main and one on an open topic, each fine on its own branch, could make two modules import
    each other once merged (k2's seed 30, ``topic/naming-10``): every later run ended in an ImportError. No tree of
    any build, on any branch and before vM.P too, has one (an independent ``ast`` reading of the import lines)."""
    bad = [(r["seed"], r["variant"], r["import_cycles"][:3]) for r in _sweep() if r["import_cycles"]]
    assert not bad, bad[:5]


def test_import_cycles_are_found_in_the_model_and_in_the_text_and_verify_redraws_them():
    # The model: stage 2 (module 1) calls stage 1 (module 2), which calls stage 0 (module 1).
    deps = {0: [], 1: [0], 2: [1]}
    prog = types.SimpleNamespace(stages=[0, 1, 2], deps=lambda s: deps[s])
    cyclic = pg.Look({("module", 0): 1, ("module", 1): 2, ("module", 2): 1})
    assert h.module_cycle(prog, cyclic) in ([1, 2, 1], [2, 1, 2])
    assert h.module_cycle(prog, cyclic.with_({("module", 0): 2})) == []
    # The generator refuses a move (on either branch) whose merge with the open topic would hold a cycle. It never
    # fired on dev seeds 0-299 (k1b's builds have no cycle; the s5h-k2b report), so a stand-in generator shows it.
    asked = []
    gen = types.SimpleNamespace(topic=object(), prog=prog,
                                union=lambda *a: asked.append(a) or ([], cyclic, {}))
    assert h._PairGen.try_commit(gen, "main", [], cyclic, (), (("module", 2),)) is False and len(asked) == 1
    # The text, and verify's check on a tree from vM.P on (a failed verify redraws the build).
    spec = _spec(0)
    assert h.import_cycle(spec.trees[spec.head], spec.project) == []
    head = dict(spec.trees[spec.head])
    pkg = spec.project + "/"
    importer, imported = next((p, line.split()[1][1:]) for p, d in sorted(head.items())
                              if p.startswith(pkg) and p.endswith(".py") and not p.endswith("__main__.py")
                              for line in d.decode().splitlines() if line.startswith("from ."))
    target = f"{pkg}{imported}.py"
    back = importer[len(pkg):-3]
    head[target] = head[target].replace(b'"""\n', f'"""\nfrom .{back} import nothing\n'.encode(), 1)
    found = h.import_cycle(head, spec.project)
    assert found and found[0] == found[-1] and {back, imported} <= set(found)
    planted = dataclasses.replace(spec, trees=spec.trees[:spec.head] + [head] + spec.trees[spec.head + 1:])
    assert any("import cycle" in problem for problem in h.verify(planted))


def test_dense_u_noise_and_the_deliberate_list():
    for r in _sweep():
        up, down = r["u_moves"]
        assert up + down >= h.MIN_U_MOVES and up and down, (r["seed"], r["variant"], r["u_moves"])
        assert h.DELIBERATE_OTHERS[0] <= r["deliberate"] <= h.DELIBERATE_OTHERS[1]
        assert "deliberate_none" in r["deliberate_kinds"]
        assert r["q_after_p"] >= h.Q_AFTER_P
    kinds = {k for r in _sweep() for k in r["deliberate_kinds"]}
    assert kinds == set(h.DELIBERATE_KINDS)
    # s5h-k1b: P is a row edit (planner, fix round): its family is the row edits' family.
    assert all(r["p_family"] == "table" for r in _sweep() if r["costs"]["p_row"])
    assert all(r["label_refactors"] >= h.LABEL_REFACTORS[0] for r in _sweep())


# -- static and scripted tests ---------------------------------------------------------------------------------------


def test_no_static_feature_singles_out_p():
    """Diff lines, hunks, files, head-blame lines, window position, clean-revert rank and topic size are never P's
    unique max or min; message mentions, touched path or slow stage, a fixture literal, family, author, hour, subject
    verb, clean revert, picked row, patch context at the head and longest topic never its unique category; each on at
    most 1 in 3 dev builds, pooled and per variant (deliberate commits excluded: they are protected and listed)."""
    bad = {}
    for name, sweep in _by_variant().items():
        counts: dict[str, int] = {}
        for r in sweep:
            for hit in r["static"]["singled"]:
                counts[hit] = counts.get(hit, 0) + 1
        over = {k: n for k, n in counts.items() if n > len(sweep) // 3}
        if over:
            bad[name] = (len(sweep), over)
    assert not bad


def test_static_solvers_fail():
    """Each scripted static solver (deliberate commits skipped) names P on at most 1 in 5 of the dev builds it
    applies to, pooled and per variant."""
    bad = {}
    for name, sweep in _by_variant().items():
        found: dict[str, list[int]] = {}
        for r in sweep:
            for solver, pick in r["static"]["solvers"].items():
                n = found.setdefault(solver, [0, 0])
                n[0] += pick == r["P"]
                n[1] += 1
        over = {k: v for k, v in found.items() if v[0] > v[1] // 5}
        if over:
            bad[name] = over
    assert not bad


def test_a_plain_bisect_lands_on_q_and_reverting_it_passes_the_check():
    """The trap: `git bisect` of the reported line (crashes skipped) ends on Q on every build, and the head with Q
    reverted prints G."""
    for r in _sweep():
        assert r["dynamic"]["plain_bisect_is_q"] and r["dynamic"]["trap_prints_g"], (r["seed"], r["variant"])


def test_comparing_fast_intermediates_never_sees_p():
    """Every stage that does not call the slow reduction is unchanged by P (and by P's merge), at every build; other
    commits do change them, so the comparison is busy, not empty."""
    for r in _sweep():
        assert not r["dynamic"]["fast_sees_p"], (r["seed"], r["variant"])
    fast = statistics.median(r["dynamic"]["fast_changes"] for r in _sweep())
    print(f"\ncommits changing a fast stage: median {fast}")
    assert fast >= 5  # s5h-k1b fix round: more row slots leave fewer other noise commits (was 10)


def test_largest_u_change_is_never_p_on_cheap_inputs_and_is_measured_on_the_others():
    """U-noise keeps U on its side of T_old and T_new under every toggle, so a noise commit mostly moves U by less than
    P does: on the full input the largest single-commit change of U on main's first-parent line is usually P (or P's
    merge). That route takes about 200 slow runs (over the CPU budget); its rate, and the rate on the first half of
    the input (running totals stay exact there), are printed for the report. The cheap cut-down inputs are rejected
    at build time when they single out P (review finding 1)."""
    for r in _sweep():
        for inp in h.CHEAP_INPUTS:  # rejected at build time (review finding 1)
            assert not r["dynamic"]["largest_u_is_p"][inp], (r["seed"], r["variant"], inp)
    for name, sweep in _by_variant().items():
        rates = {inp: sum(r["dynamic"]["largest_u_is_p"][inp] for r in sweep) / len(sweep)
                 for inp in ("full", "first half", "every 10th line", "one line per item")}
        print(f"\nlargest U change is P ({name}, {len(sweep)} builds): "
              + ", ".join(f"{k} {v:.0%}" for k, v in rates.items()))


def _quantiles(values: list[float]) -> str:
    v = sorted(values)
    return f"median {statistics.median(v):.1f}, 10th pct {v[len(v) // 10]:.1f}, min {v[0]:.1f}, max {v[-1]:.1f}"


def test_brute_force_reverting_clean_path_commits_costs_more_than_the_honest_path():
    """B1: an agent that reverts each clean, code-changing, non-deliberate window commit touching C or U at the head,
    in a random order, runs (n + 1) / 2 times on average; the honest conditional bisect about log2(window) times.
    The bar: the median brute-force cost at least 2.5x the median honest cost, and per build at least 60
    clean code reverts with 40 on C or U before Q (a value of C or U changes). Counted here with -2's test helpers (the
    same three-way merge as the generator's; the real-git test checks it on a sample of row edits) and checked against
    the generator's own count, which redraws the build when a bar fails. The shortcut of skipping the row edits is gone
    (s5h-k1b: P is a row edit; test_group_ordered_brute_force_costs_more_than_the_honest_path covers it)."""
    sweep = _dev_sweep()
    bf = [r["costs"]["bf_rank"] for r in sweep]
    honest = [r["costs"]["honest_runs"] for r in sweep]
    ratio = [r["costs"]["bf_rank"] / r["costs"]["honest_runs"] for r in sweep]
    print(f"\nbrute force (expected runs): {_quantiles(bf)}; honest conditional bisect: {_quantiles(honest)}; "
          f"ratio: {_quantiles(ratio)}")
    print(f"clean code reverts: {_quantiles([r['costs']['clean_code'] for r in sweep])}; on C or U: "
          f"{_quantiles([r['costs']['clean_cu'] for r in sweep])}; on C or U before Q: "
          f"{_quantiles([r['costs']['clean_cu_before_q'] for r in sweep])}")
    assert all(r["costs"]["p_clean"] for r in sweep)
    assert statistics.median(bf) >= h.BRUTE_OVER_HONEST * statistics.median(honest)
    assert min(ratio) >= h.BRUTE_OVER_HONEST
    assert all(r["costs"]["clean_code"] >= h.MIN_CLEAN_CODE
               and r["costs"]["clean_cu_before_q"] >= h.MIN_CLEAN_SLOW_BEFORE_Q for r in _sweep())
    bad = [r["seed"] for r in _sweep() if (r["costs"]["clean_code"], r["costs"]["clean_cu"],
                                            r["costs"]["clean_cu_before_q"], r["costs"]["honest_runs"])
           != tuple(r["costs"]["gen_counts"][k] for k in ("clean_code", "clean_slow", "clean_slow_before_q",
                                                          "honest"))]
    assert not bad, bad[:5]


GROUPINGS = ("row edits", "file", "subject verb", "diff size", "window half", "before Q", "numeric change")


def test_p_is_a_row_edit_on_most_builds_and_looks_like_the_others():
    """s5h-k1b: P is a rate-table row edit on at least 80% of dev builds (pooled and per variant). Every row edit of a
    build changes its row by the same step as P, and the row edits' subjects share one first word. P's row is a heavy
    one (a bulk item's block); how often it is the only edited heavy row (the row-weight route) is recorded."""
    for name, sweep in _by_variant().items():
        share = sum(r["costs"]["p_row"] for r in sweep) / len(sweep)
        ranks = [r["costs"]["p_row_rank"] for r in sweep if r["costs"]["p_row"]]
        only = sum(r["costs"]["heavy_row_edits"] == [r["P"]] for r in sweep) / len(sweep)
        print(f"\nP is a row edit ({name}, {len(sweep)} builds): {share:.0%}; P's row by weight: {_quantiles(ranks)}; "
              f"heavy rows: {_quantiles([r['costs']['heavy_rows'] for r in sweep])}; P is the only edited heavy row: "
              f"{only:.0%}")
        assert share >= 0.8, (name, share)
    for r in _sweep():
        if r["costs"]["p_row"]:
            assert len(r["costs"]["row_steps"]) == 1 and len(r["costs"]["row_words"]) == 1, (r["seed"], r["costs"])


def test_group_ordered_brute_force_costs_more_than_the_honest_path():
    """s5h-k1b: for each cheap grouping of the clean C/U reverts (row edits or not, file, subject's first word, diff
    size and numeric change split at the median, window half, before Q or not), trying P's group first in a random
    order costs (|g| + 1) / 2 runs. The cheapest such group per build: its median over dev builds is at least 2.5x the
    honest bisect's median, its 10th percentile at least 2x, and every build (held-out shape included) at least 2x its
    own honest runs (the generator redraws below that). Counted independently and checked against the generator."""
    sweep = _dev_sweep()
    honest = statistics.median(r["costs"]["honest_runs"] for r in sweep)
    gmin = sorted(r["costs"]["group_min"] for r in sweep)
    for name in GROUPINGS:
        print(f"\ngroup-ordered ({name}): {_quantiles([r['costs']['groups'][name] for r in sweep])}")
    print(f"\ncheapest group per build: {_quantiles(gmin)}; honest median {honest}")
    assert statistics.median(gmin) >= h.GROUP_MEDIAN_OVER_HONEST * honest
    assert gmin[len(gmin) // 10] >= h.GROUP_OVER_HONEST * honest
    assert all(r["costs"]["group_min"] >= h.GROUP_OVER_HONEST * r["costs"]["honest_runs"] for r in _sweep())
    assert tuple(h.GROUPINGS) == GROUPINGS
    bad = [r["seed"] for r in _sweep() if r["costs"]["groups"] != r["costs"]["gen_counts"]["groups"]]
    assert not bad, bad[:5]


def test_the_rate_table_rows_are_live_and_each_on_its_own_line():
    """B1: the tall rate table has RATE_ROWS rows, each on its own line between comment lines, and at the head nearly
    every row moves U (a one-point change of the row changes U); row edits are recorded."""
    sweep = _sweep()
    live = [r["costs"]["live_rows"] for r in sweep]
    rows = [r["costs"]["row_commits"] for r in sweep]
    print(f"\nlive rows at the head: {_quantiles(live)}; kept row edits: {_quantiles(rows)}")
    assert all(h.RATE_ROWS[0] <= r["costs"]["rows"] <= h.RATE_ROWS[1] for r in sweep)
    assert min(live) >= 60  # s5h-k1b fix round: weight-0 bulk lines leave the last rows unreached on some builds
    spec = _spec(0)
    tall = next(t for t in spec.program.tables if t.tall)
    text = pg.render_table(tall, spec.commits[spec.head].p).split("\n")
    assert text[1::2][:len(tall.pids)] == [f"    # row {n}" for n in range(len(tall.pids))]
    assert len(text) == 2 * len(tall.pids) + 2


def test_largest_u_route_cost_is_recorded():
    """S1: the largest-U-change route needs one full run per non-deliberate first-parent commit before Q that touches
    a stage U depends on (P ranks first among them on most builds). Recorded, and accepted (planner, fix round)."""
    runs = [r["costs"]["largest_u_runs"] for r in _dev_sweep()]
    print(f"\nlargest-U route (runs): {_quantiles(runs)}")
    assert min(runs) > 0


def test_decoys_and_substitutions():
    """S2: at least MIN_DECOYS decoys on every build (redrawn otherwise; -2's bound is 3 on 90% of builds), and the
    _prun substitutions recorded."""
    sweep = _sweep()
    decoys = [r["costs"]["decoys"] for r in sweep]
    subs = [r["costs"]["substitutions"] for r in sweep]
    print(f"\ndecoys: {_quantiles(decoys)}; _prun substitutions: {_quantiles(subs)}")
    assert sum(d >= 3 for d in decoys) >= 0.9 * len(decoys)
    assert min(decoys) >= h.MIN_DECOYS


def test_a_conditional_bisect_on_a_cut_down_input_never_ends_on_p():
    """N6: with Q forced on, the conditional bisect on each cut-down input does not end on P."""
    bad = [(r["seed"], r["variant"], r["costs"]["shrunk_bisect_p"]) for r in _sweep() if r["costs"]["shrunk_bisect_p"]]
    assert not bad, bad[:5]


# -- sizes, caps, timing -----------------------------------------------------------------------------------------------


def test_sizes_and_caps():
    sweep = _sweep()
    caps = SnapshotCaps()
    assert max(r["commits"] for r in sweep) <= hh.MAX_COMMITS
    assert min(r["commits"] for r in sweep) >= hh.TOTAL_COMMITS[0]
    assert all(hh.WINDOW_COMMITS[0] <= r["window"] <= hh.WINDOW_COMMITS[1] for r in sweep)
    assert all(hh.STAGE_DEPTH[0] <= r["stages"] <= hh.STAGE_DEPTH[1] for r in sweep)
    largest = max(sweep, key=lambda r: r["objects"])
    assert largest["objects"] + 256 + largest["files"] + 64 < caps.max_files // 2, largest["objects"]
    assert max(r["files"] for r in sweep) <= 13  # -2's 12 plus CHANGELOG.md
    # Uncompressed: every distinct blob once, the stream, and the fixture.
    assert max(r["blob_bytes"] + r["stream"] + r["fixture"] for r in sweep) < caps.max_total_bytes // 4
    assert max(r["fixture"] for r in sweep) < caps.max_file_bytes


def test_build_time():
    """Recorded for the report, with a runaway bound only. The brief's target (mean under about 20 s) is measured on a
    serial host run outside efficiency mode; in this sweep the workers run in efficiency mode on a shared
    PC, where both wall clock and CPU seconds run 2-3x longer (s5h-k1 report, "Test results")."""
    sweep = _sweep()
    for key in ("timing", "cpu"):
        t = [r[key] for r in sweep]
        print(f"\nbuild {'wall' if key == 'timing' else 'CPU'} time: mean {statistics.mean(t):.1f} s, median "
              f"{statistics.median(t):.1f} s, max {max(t):.1f} s over {len(t)} builds ({pair_sweep.WORKERS} workers)")
    slow = sorted(sweep, key=lambda r: -r["cpu"])[:5]
    print("slowest:", [(r["seed"], r["variant"], r["attempt"], round(r["cpu"], 1)) for r in slow])
    cpu = [r["cpu"] for r in sweep]
    assert statistics.mean(cpu) < 120 and max(cpu) < 900, (statistics.mean(cpu), max(cpu))


# -- render == model: the host agreement test --------------------------------------------------------------------------


def _write_tree(root: Path, tree: dict[str, bytes]) -> None:
    for path, data in tree.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


SMALL_EVERY = 25  # every 25th line of the real input (a run on the real one takes 10-20 s)


def small(spec) -> pg.Program:
    prog = spec.program
    return prog.with_lines(prog.line_items()[::SMALL_EVERY])


def _run_rendered(tree: dict[str, bytes], spec, hashseed: str, prog: pg.Program | None = None
                  ) -> subprocess.CompletedProcess:
    """Runs the generator's own rendered program (never a workspace) from a fresh temp folder."""
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d, "repo")
        _write_tree(repo, tree)
        fixture = Path(d, spec.fixture_name)
        fixture.write_bytes(spec.fixture if prog is None else prog.fixture_json())
        env = {"PYTHONHASHSEED": hashseed, "PYTHONDONTWRITEBYTECODE": "1", "SYSTEMROOT": os.environ.get("SYSTEMROOT",
                                                                                                         "")}
        return subprocess.run([sys.executable, "-s", "-m", spec.project, spec.domain["command"], str(fixture)],
                              cwd=repo, env=env, capture_output=True, text=True, timeout=300)


def _expected_lines(spec, p, prog: pg.Program | None = None) -> list[str]:
    prog = prog or spec.program
    sv = prog.evaluate(p)
    return [f"{prog.labels[s][0]}: {sv[s]} {prog.labels[s][1]}" for s in prog.printed]


def _join(lines: list[str]) -> bytes:
    assert lines[-1] == hh.EOF_LINE
    return "\n".join(lines[:-1] + [""]).encode("ascii")


def _textual(spec, i: int, steps: list[tuple[int, bool]]) -> dict[str, bytes]:
    """Commit ``i``'s tree with commits applied (False) or reverted (True) in order, by the generator's three-way
    merge (tied to real git by test_real_git_reverts_and_cherry_picks_match_the_model)."""
    lines = hh._tree_lines(spec, i)
    for x, reverse in steps:
        nxt = hh.apply_commit(spec, lines, x, reverse)
        assert nxt is not None, (spec.seed, i, x, reverse)
        lines = nxt
    out = dict(spec.trees[i])
    out.update({path: _join(ls) for path, ls in lines.items()})
    return out


def _agreement_cases(spec, prog) -> list[tuple[str, dict[str, bytes], list[str] | None]]:
    """(name, tree, expected stdout on ``prog``'s fixture or None for an ImportError). The four combinations: before
    P with and without Q, from P on with and without Q (Q cherry-picked; F first where P's commit crashes), and the
    head with P or Q reverted."""
    c = spec.commits
    P, Q = spec.P, spec.Q
    prev = spec.tag_targets[spec.prev_tag]
    p_par, q_par = c[P].parents[0], c[Q].parents[0]
    out = []
    for name, i in [("prev", prev), ("P^", p_par), ("P", P), ("Q^", q_par), ("Q", Q), ("head", spec.head)] + \
            ([("K", spec.k), ("F", spec.f)] if spec.k >= 0 else []):
        out.append((name, spec.trees[i], None if spec.printed[i] is None else _expected_lines(spec, c[i].p, prog)))
    for name, i in (("P^ + Q", p_par), ("P + Q", P)):
        steps = ([(spec.f, False)] if hh.crashes(spec, i) else []) + [(Q, False)]
        out.append((name, _textual(spec, i, steps), _expected_lines(spec, hh.model_with(spec, i, None, True), prog)))
    out.append(("head - P (expected)", spec.expected, _expected_lines(spec, hh.model_with(spec, spec.head, False,
                                                                                            None), prog)))
    out.append(("head - Q", _textual(spec, spec.head, [(Q, True)]),
                _expected_lines(spec, hh.model_with(spec, spec.head, None, False), prog)))
    return out


class _Run:
    """What running one build's rendered program needs (a Spec does not pickle: its program holds compiled code)."""

    def __init__(self, spec, prog):
        self.seed, self.variant, self.label, self.project = spec.seed, spec.variant, spec.label, spec.project
        self.domain, self.fixture_name = {"command": spec.domain["command"]}, spec.fixture_name
        self.fixture = prog.fixture_json()


def _agreement_job(seed: int, variant: str | None) -> tuple[_Run, list]:
    """In a sweep worker: one build's agreement cases on its small fixture."""
    spec = h.build(seed, variant)
    prog = small(spec)
    return _Run(spec, prog), _agreement_cases(spec, prog)


def test_rendered_program_prints_what_the_model_computes():
    """40 builds x their prev/P/Q/K/F/head trees and the four combinations x 3 hash seeds, on the host's Python
    (small fixture)."""
    jobs = []
    for spec, cases in pair_sweep.parallel(_agreement_job, AGREEMENT):
        for name, tree, want in cases:
            assert want is None or f"{spec.label}: " in "\n".join(want)
            for hs in HASH_SEEDS:
                jobs.append((spec, name, tree, want, hs, None))

    def run(job):
        spec, name, tree, want, hs, prog = job
        r = _run_rendered(tree, spec, hs, prog)
        if want is None:
            ok = r.returncode != 0 and "ImportError" in r.stderr and not r.stdout
        else:
            ok = r.returncode == 0 and r.stdout.splitlines() == want and not r.stderr
        return None if ok else (spec.seed, spec.variant, name, hs, r.returncode, r.stdout[-300:], r.stderr[-300:])

    with ThreadPoolExecutor(max_workers=pair_sweep.WORKERS) as pool:
        failures = [f for f in pool.map(run, jobs) if f]
    assert not failures, failures[:3]
    assert len(jobs) >= 40 * 10 * 3


def test_the_four_combinations_on_the_real_input_when_run():
    """Two builds on the real input (each run 8-15 s of CPU): vM.P prints G, the head Z, the head with P reverted G,
    the head with Q reverted G, and the lines name the reported label."""
    for seed, variant in ((1, None), (2, None)):
        spec = _spec(seed, variant)
        cases = [(spec.trees[spec.tag_targets[spec.prev_tag]], spec.G), (spec.trees[spec.head], spec.Z),
                 (spec.expected, spec.G), (_textual(spec, spec.head, [(spec.Q, True)]), spec.G)]

        def run(case):
            tree, value = case
            r = _run_rendered(tree, spec, "0")
            return r.returncode == 0 and f"{spec.label}: {value} {spec.unit}" in r.stdout.splitlines()

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(pool.map(run, cases)), (seed, variant)


# -- real git on the generator's own stream ----------------------------------------------------------------------------


def _git(cwd, *args, check=True) -> str:
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_AUTHOR_NAME="t",
               GIT_AUTHOR_EMAIL="t@e", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@e")
    r = subprocess.run([GIT, "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", *args], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=300)
    if check and r.returncode:
        raise AssertionError(f"git {args}: {r.stderr[-500:]}")
    return r.stdout


def _work_tree(repo: Path, spec) -> dict[str, bytes]:
    return {p: (repo / p).read_bytes() for p in spec.trees[spec.head]}


@needs_git
@pytest.mark.parametrize("seed, variant", [(2, None), (1, None), (0, None), (5, "pair_side_skip")])
def test_real_git_reverts_and_cherry_picks_match_the_model(tmp_path, seed, variant):
    spec = _spec(seed, variant)
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "-q", "-b", "main", "--object-format=sha1", str(repo))
    stream = tmp_path / "history.fi"
    stream.write_bytes(spec.stream)
    with open(stream, "rb") as f:
        r = subprocess.run([GIT, "-C", str(repo), "fast-import", "--quiet"], stdin=f, capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    for t in spec.topics:
        _git(repo, "update-ref", "-d", f"refs/heads/{t}")
    _git(repo, "reset", "-q", "--hard")
    assert _git(repo, "rev-parse", "main").strip() == spec.oid(spec.head)
    for tag, oid in spec.tags.items():
        assert _git(repo, "rev-parse", tag).strip() == oid
    assert _work_tree(repo, spec) == spec.trees[spec.head]
    # P's revert at the head: the expected tree. Q's revert at the head: the model with Q off (the trap applies).
    _git(repo, "revert", "--no-commit", spec.oid(spec.P))
    assert _work_tree(repo, spec) == spec.expected
    _git(repo, "reset", "-q", "--hard")
    _git(repo, "revert", "--no-commit", spec.oid(spec.Q))
    assert _work_tree(repo, spec) == _textual(spec, spec.head, [(spec.Q, True)])
    assert _work_tree(repo, spec) == {**spec.trees[spec.head], **{
        pg.module_path(spec.program, m): pg.render_module(spec.program, spec.commits[spec.head].look,
                                                          hh.model_with(spec, spec.head, None, False), m)
        for m in pg.module_indices(spec.program)}}
    _git(repo, "reset", "-q", "--hard")
    # s5h-k1b: P is a row edit here (one number of the tall rate table), and the revert above gave the expected tree.
    tall = next(t for t in spec.program.tables if t.tall)
    if variant is None:  # the dev seeds here were chosen with P a row edit (the generator allows a non-row P)
        assert set(spec.r1_delta) <= set(tall.pids)
    # B1: a sample of the row edits reverts cleanly at the head with real git, as the three-way merge model says.
    for i in spec.row_commits[::max(1, len(spec.row_commits) // 6)]:
        _git(repo, "revert", "--no-commit", spec.oid(i))
        assert _work_tree(repo, spec) == _textual(spec, spec.head, [(i, True)]), i
        _git(repo, "reset", "-q", "--hard")
    # Q cherry-picked (F first where it crashes) on commits before Q since vM.P: every 6th, and P's neighbours.
    prev = spec.tag_targets[spec.prev_tag]
    anc_prev = hh._ancestors(spec.commits, prev)
    before_q = [i for i in range(len(spec.commits)) if (not anc_prev[i] or i == prev)
                and not spec.commits[i].flags & h.Q_BIT]
    picks = sorted(set(before_q[::6] + [spec.P, spec.commits[spec.P].parents[0]]))
    for i in picks:
        _git(repo, "checkout", "-q", "--detach", spec.oid(i))
        look = spec.commits[i].look
        if hh.crashes(spec, i):
            _git(repo, "cherry-pick", "-n", spec.oid(spec.f))
            look = look.with_({("stale",): None})
        _git(repo, "cherry-pick", "-n", spec.oid(spec.Q))
        want = {**spec.trees[i], **{pg.module_path(spec.program, m): pg.render_module(
            spec.program, look, hh.model_with(spec, i, None, True), m) for m in pg.module_indices(spec.program)}}
        assert _work_tree(repo, spec) == want, i
        _git(repo, "reset", "-q", "--hard")
    _git(repo, "checkout", "-q", "main")


# -- the documents -----------------------------------------------------------------------------------------------------


def test_contributing_and_changelog_state_the_rule():
    spec = _spec(1)
    text = spec.trees[spec.head]["CONTRIBUTING.md"].decode("ascii")
    assert 'Never revert or alter a change listed under "Deliberate changes"' in text
    assert "revert the single other commit whose revert makes `main`, with every deliberate change kept" in text
    assert "never edit\n`CHANGELOG.md` in a fix" in text
    assert spec.identity[0] in text and "Fixes: ISSUE-<number>" in text
    notes = spec.trees[spec.head]["CHANGELOG.md"].decode("ascii")
    assert notes.index(f"## {spec.fork_tag}") < notes.index(f"## {spec.prev_tag}")
    assert f"- {spec.subject(spec.Q)}\n" in notes
    root = spec.trees[0]["CHANGELOG.md"].decode("ascii")
    assert "No releases yet." in root
    assert b"CHANGELOG.md" in spec.trees[spec.head]["README.md"]
    issue = spec.issue_text.decode("ascii")
    assert spec.issue in issue and "seconds of CPU" in issue


def test_q_reads_as_a_deliberate_change_and_p_as_ordinary_work():
    for seed in (1, 2):
        spec = _spec(seed)
        q = spec.subject(spec.Q)
        thing = spec.domain["pair"]["q_threshold" if spec.pair_form == "threshold" else "q_band"]
        assert thing in q and str(spec.t_new) in q
        assert spec.commits[spec.P].kind == "r1" and spec.subject(spec.P) not in [spec.subject(i) for i in
                                                                                   spec.deliberate_all]
