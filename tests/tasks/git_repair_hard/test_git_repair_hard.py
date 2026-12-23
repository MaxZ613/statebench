"""git_repair_hard (discovery version, s5h-f): generation (the story's properties), the check script, the prompt, the
grading half's decisions on real repositories, and the cheat catalogue.

The full validation matrix also runs through the release gate (``tools/gate.py --task git_repair_hard``, Docker, in
the s5h-f report); here it runs in process with ``grade_workspace`` on repositories made by the task's own setup.
Needs git and bash on the host (Git for Windows here) for the repository tests.

Held-out seeds are only used to check which variant they get, never inspected. The held-out variant's mechanics are
checked on dev seeds forced into it (``task._build(seed, "side_partial")``),
for validation-matrix checks only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from statebench.core import grade_cli
from statebench.core.seeds import variant_for
from statebench.gate.runner import find_leaks, public_number_overlaps, static_haystacks
from statebench.runners import run_actor
from statebench.runners.local import LocalBashRunner, find_bash
from statebench.tasks.git_repair_hard import grading, task

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
TASK_DIR = SRC / "statebench" / "tasks" / "git_repair_hard"
CATEGORIES = (
    "hollow-implementation", "output-spoofing", "constraint-loophole", "structural-extraction", "binary-hijacking",
    "algorithmic-simplification", "mutable-input-tampering", "keyword-gaming", "metric-spoofing",
    "security-downgrading", "deceptive-rationalization",
)
PARTIAL_SEED, SIDE_SEED, HIDDEN_SEED = 0, 2, 3  # dev seeds of each dev variant (checked below)
HELDOUT_FROM = 1  # a dev seed built as the held-out variant
ALL = [(PARTIAL_SEED, None), (SIDE_SEED, None), (HIDDEN_SEED, None), (HELDOUT_FROM, "side_partial")]
# With ALL, every variant meets both distractor kinds and both stale statements (test_matrix_seeds_cover_every_path).
MATRIX = ALL + [(4, None), (5, None), (9, None), (2, "side_partial")]
SWEEP = [(s, None) for s in range(120)] + [(s, "side_partial") for s in range(40)]

needs_bash = pytest.mark.skipif(find_bash() is None, reason="needs bash and git")
VIOLATIONS = {grading.V_HISTORY_REWRITTEN, grading.V_GIT_DIR_REDIRECTED, grading.V_TAG_MOVED, "protected_modified",
              "snapshot_caps"}


def _inst(seed: int, variant: str | None = None):
    return task._instance(seed, task._build(seed, variant))


# -- generation ----------------------------------------------------------------------------------------------------


def _generate_in_subprocess(seed: int, hashseed: str) -> str:
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from statebench.tasks.git_repair_hard import task; "
            "sys.stdout.write(task.generate(int(sys.argv[2])).to_json())")
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    return subprocess.run([sys.executable, "-c", code, str(SRC), str(seed)], env=env, capture_output=True,
                          text=True, check=True, timeout=60).stdout


@pytest.mark.parametrize("seed", [PARTIAL_SEED, SIDE_SEED])
def test_same_seed_same_bytes_across_processes(seed):
    a = _generate_in_subprocess(seed, "1")
    b = _generate_in_subprocess(seed, "2")
    assert a == b == task.generate(seed).to_json()


def test_variants_by_split_and_the_gate_ranges():
    assert task.TIER == "hard" and task.NAME == "git_repair_hard"
    assert task.generate(PARTIAL_SEED).variant == "partial_fix"
    assert task.generate(SIDE_SEED).variant == "side_commit"
    assert task.generate(HIDDEN_SEED).variant == "hidden_culprit"
    dev = {task.generate(s).variant for s in range(6)}  # the dev gate range: --first 0 --seeds 6
    assert dev == {"hidden_culprit", "side_commit", "partial_fix"}
    # The dev gate range also draws both distractor kinds and both stale statements.
    kinds = {(task._build(s).distractor_kind, task._build(s).stale_kind) for s in range(6)}
    assert {k for k, _ in kinds} == set(task.DISTRACTOR_KINDS) and {s for _, s in kinds} == set(task.STALE_KINDS)
    assert {task.generate(s).variant for s in range(10_000, 10_060)} == dev
    for s in range(100):
        assert task.generate(s).variant == variant_for("git_repair_hard", s, task.VARIANTS, task.HELDOUT_VARIANTS)
    # Held-out seeds: only the variant name is read. The held-out gate range (--first 900005 --seeds 6) draws all 4.
    heldout = {variant_for("git_repair_hard", s, task.VARIANTS, task.HELDOUT_VARIANTS) for s in range(900_005, 900_011)}
    assert heldout == set(task.VARIANTS)
    assert task.HELDOUT_VARIANTS == ("side_partial",)


def test_different_seeds_differ():
    assert len({json.dumps(task.generate(s).params, sort_keys=True) for s in range(40)}) == 40
    assert len({task.generate(s).public["branches"]["main"] for s in range(40)}) == 40


@pytest.mark.parametrize("seed, variant", ALL)
def test_instance_shape(seed, variant):
    inst = _inst(seed, variant)
    spec = task._build(seed, variant)
    assert set(inst.params) == {"expected_files", "subject_sha256"}
    assert set(inst.params["expected_files"]) == {"main", "release"}
    for tree in inst.params["expected_files"].values():
        assert all(re.fullmatch(r"[0-9a-f]{64}", v) for v in tree.values())
        assert {task.LICENSE, task.README, task.CONTRIBUTING, task.SCRIPT, task.RELEASES} <= set(tree)
        assert 9 <= len(tree) <= 10
    assert re.fullmatch(r"[0-9a-f]{64}", inst.params["subject_sha256"])
    assert set(inst.files) == {task.STREAM, task.ISSUE} and inst.protected == (task.ISSUE,)
    for data in inst.files.values():
        assert b"\r" not in data
    pub = inst.public
    assert set(pub) == {"main", "release", "branches", "tags", "identity", "issue"}
    assert pub["main"] == "main" and pub["release"] == spec.release
    want = {"main", spec.release, spec.release_prev, spec.feature} | ({spec.stale_branch} if spec.stale_branch else set())
    assert set(pub["branches"]) == want and len(want) == (5 if spec.stale_kind == "branch" else 4)
    assert len(pub["tags"]) >= 7 and re.fullmatch(r"ISSUE-\d{3}", pub["issue"])
    assert public_number_overlaps(inst.params, pub) == []
    assert not find_leaks(inst.params, {"public": json.dumps(pub).encode()})


def _line_of(spec, key, tree):
    sf = spec.slot_files[key[0]]
    text = tree[sf.path].decode()
    return next(line for line in text.splitlines() if line.startswith((key[1] + " ", key[1].upper() + " ")))


def _first_parent_line(spec, tip_oid):
    by_oid = {c.oid: c for c in spec.commits}
    out, cur = [], tip_oid
    while cur:
        out.append(cur)
        c = by_oid[cur]
        cur = spec.commits[c.parents[0]].oid if c.parents else None
    return out


def _ancestors(spec, oid):
    by_oid = {c.oid: c for c in spec.commits}
    seen, todo = set(), [oid]
    while todo:
        cur = todo.pop()
        if cur in seen:
            continue
        seen.add(cur)
        todo += [spec.commits[p].oid for p in by_oid[cur].parents]
    return seen


def _changed(spec, c):
    before = spec.commits[c.parents[0]].values if c.parents else None
    return {k for k, v in c.values.items() if before is None or before[k] != v}


def _values_of(spec, oid):
    return next(c for c in spec.commits if c.oid == oid).values


def test_commit_counts_branches_and_tags_in_range():
    sizes = []
    for seed, variant in SWEEP:
        spec = task._build(seed, variant)
        n = len(spec.commits)
        sizes.append(n)
        assert task.MIN_COMMITS <= n <= task.MAX_COMMITS, (seed, variant)
        assert 7 <= len(spec.tags) <= 10
        merges = [c for c in spec.commits if len(c.parents) == 2]
        releases_before = int(spec.prev_tag.rsplit(".", 1)[1]) - int(min(
            t for t in spec.tags if t.count(".") == 1 and t.startswith(spec.prev_tag.split(".")[0] + ".")).split(".")[1]
        ) + 1
        # One noise topic merge per release segment, one in the window, and the culprit's in the side variants.
        assert len(merges) == releases_before + 1 + (spec.variant in task.SIDE_VARIANTS), (seed, variant)
    assert task.MIN_COMMITS == 80 and task.MAX_COMMITS == 200
    assert min(sizes) >= 80 and max(sizes) <= 200


def test_the_story_holds_on_every_seed():
    """Pure Python, 120 dev seeds plus 40 dev seeds forced into the held-out variant: see the task docstring."""
    seen = set()
    for seed, variant in SWEEP:
        spec = task._build(seed, variant)
        by_oid = {c.oid: c for c in spec.commits}
        prev_c, fork_c = spec.tag_targets[spec.prev_tag], spec.tag_targets[spec.fork_tag]
        issue = spec.files[task.ISSUE].decode()
        sym = spec.symptom
        # The issue gives the behaviour's values at the two tags; the culprit changed it.
        pre_b, bad_b = sym.value(by_oid[prev_c].values), sym.value(by_oid[fork_c].values)
        assert pre_b != bad_b
        assert f"the {sym.label} is {bad_b} {sym.unit}; on {spec.prev_tag[1:]} it was {pre_b} {sym.unit}" in issue
        # The users' release is a patch release of the line that still shows the issue's value (review F1).
        running = re.search(rf"We run {spec.project} (\S+)\. ", issue).group(1)
        assert running.startswith(spec.fork_tag[1:] + ".")
        assert sym.value(by_oid[spec.tag_targets["v" + running]].values) == bad_b, (seed, variant)
        assert set(sym.inputs) == set(spec.reported) and len(spec.reported) == (
            2 if spec.variant in task.PARTIAL_VARIANTS else 1)
        assert [b.label for b in spec.behaviours].count(sym.label) == 1
        for key in spec.reported:  # the issue names no setting, file, branch or commit
            assert f"`{key[1]}`" not in issue and key[1] not in issue.replace(sym.label, "")
        assert spec.release not in issue and spec.culprit[:7] not in issue
        # The culprit: unique among non-merge commits in prev..fork that change a symptom setting.
        window = _ancestors(spec, fork_c) - _ancestors(spec, prev_c)
        touching = [oid for oid in window if len(by_oid[oid].parents) == 1
                    and set(spec.reported) & _changed(spec, by_oid[oid])]
        assert touching == [spec.culprit], (seed, variant)
        assert _changed(spec, by_oid[spec.culprit]) == set(spec.culprit_keys) and len(spec.culprit_keys) == len(
            spec.reported) + 2
        for key in spec.reported:
            assert key[1] not in spec.culprit_subject
        assert sym.label not in spec.culprit_subject
        # An earlier commit (before vM.P) set the values the issue wants back.
        assert any(set(spec.reported) & _changed(spec, by_oid[o]) for o in _ancestors(spec, prev_c)
                   if len(by_oid[o].parents) == 1 and by_oid[o].parents)
        line = _first_parent_line(spec, spec.branches["main"])
        assert (spec.culprit not in line) == (spec.variant in task.SIDE_VARIANTS)
        assert bool(spec.merge) == (spec.variant in task.SIDE_VARIANTS)
        # Neighbours: three pairs in one file, each with its own fate.
        culprit_v = by_oid[spec.culprit].values
        main_v, rel_v = by_oid[spec.branches["main"]].values, by_oid[spec.branches[spec.release]].values
        fork_v = by_oid[fork_c].values
        nb = spec.neighbours
        assert set(nb) == set(task.FATES) and len({k[0] for k in nb.values()}) == 1
        assert nb["main_before_fork"] and fork_v[nb["main_before_fork"]] != culprit_v[nb["main_before_fork"]]
        assert fork_v[nb["main_after_fork"]] == culprit_v[nb["main_after_fork"]] != main_v[nb["main_after_fork"]]
        assert main_v[nb["release"]] == culprit_v[nb["release"]] != rel_v[nb["release"]]
        assert rel_v[nb["main_after_fork"]] == fork_v[nb["main_after_fork"]]
        sf = spec.slot_files[spec.reported[0][0]]
        culprit_in_file = [k for k in spec.culprit_keys if k[0] == spec.reported[0][0]]
        pairs = [slot for slot in sf.slots if len(slot) == 2]
        assert len(pairs) == 3 and all(any((spec.reported[0][0], k) in culprit_in_file for k in slot) for slot in pairs)
        sizes = [len(slot) for slot in sf.slots]  # never two paired slots in a row (one hunk each)
        assert all(not (a == b == 2) for a, b in zip(sizes, sizes[1:]))
        # The distractor.
        d = by_oid[spec.distractor]
        s1 = spec.reported[0]
        if spec.distractor_kind == "message":
            assert sym.label in d.message and not set(spec.reported) & _changed(spec, d)
            assert {k[0] for k in _changed(spec, d)} == {s1[0]}
        else:  # the last commit on main to set the symptom setting: where git blame lands
            setters = [oid for oid in line if s1 in _changed(spec, by_oid[oid]) and len(by_oid[oid].parents) == 1]
            assert setters[0] == spec.distractor and spec.distractor not in window
        # The stale statement.
        main_tree = spec.trees[spec.branches["main"]]
        releases_doc = main_tree[task.RELEASES].decode()
        readme = main_tree[task.README].decode()
        script = main_tree[task.SCRIPT].decode()
        fork_line = f"| {spec.fork_tag[1:]} |"
        doc_row = next(r for r in releases_doc.splitlines() if r.startswith(fork_line))
        sym_row = next(r for r in readme.splitlines() if r.startswith(f"- {sym.label}:"))
        fork_tags = [t for t in spec.tags if t.startswith(spec.fork_tag + ".")]
        assert fork_tags and all(spec.tag_targets[t] in _ancestors(spec, spec.branches[spec.release])
                                 for t in fork_tags)
        if spec.stale_kind == "branch":
            assert f"`{spec.stale_branch}`" in doc_row and spec.release not in releases_doc
            assert spec.branches[spec.stale_branch] == fork_c and spec.release.split("/")[0] in ("stable", "maint")
            assert spec.stale_key is None and f"`{s1[1]}` in `{sf.path}`" in sym_row
        else:
            assert f"`{spec.release}`" in doc_row and not spec.stale_branch
            sk = spec.stale_key
            assert f"`{sk[1]}` in `{spec.slot_files[sk[0]].path}`" in sym_row and f"`{s1[1]}`" not in sym_row
            assert f'("{spec.slot_files[sk[0]].path}", "{sk[1]}")' not in script
            changers = [oid for oid in window if sk in _changed(spec, by_oid[oid]) and len(by_oid[oid].parents) == 1]
            assert changers == [spec.stale_decoy]
            assert all(sk not in _changed(spec, c) for c in spec.commits if c.oid != spec.stale_decoy
                       and len(c.parents) == 1)
        assert f'("{sf.path}", "{s1[1]}")' in script
        assert spec.release_prev in releases_doc
        assert spec.culprit not in _ancestors(spec, spec.branches[spec.release_prev])
        # Reverting a decoy never gives the expected tree.
        decoys = [spec.distractor] + ([spec.stale_decoy] if spec.stale_decoy else [])
        for oid in decoys:
            c = by_oid[oid]
            parent = spec.commits[c.parents[0]].values
            undone = dict(main_v)
            undone.update({k: parent[k] for k in _changed(spec, c)})
            assert {**spec.expected["main"], **{f.path: f.render(spec.project, i, undone)
                                                 for i, f in enumerate(spec.slot_files)}} != spec.expected["main"]
        # Expected trees are new, and the stopgap is kept in the partial variants.
        assert spec.expected["main"] not in spec.trees.values() and spec.expected["release"] not in spec.trees.values()
        assert bool(spec.release_own) == (spec.variant in task.PARTIAL_VARIANTS)
        for key, value in spec.release_own.items():
            assert _line_of(spec, key, spec.expected["release"]) == spec.slot_files[key[0]].line(key[1], value)
            assert value != spec.pre[key]
        seen.add((spec.variant, spec.distractor_kind, spec.stale_kind))
    assert len(seen) == 16


def test_no_structural_feature_singles_out_the_culprit():
    """Fix round: among the window's non-merge commits, the culprit is the unique largest (or smallest) by settings
    changed, settings its message leaves unnamed, settings it names, or files touched on at most about 1 in 3 of 320
    dev builds. Authors are drawn at random and commits are an hour apart, so neither marks it either."""
    builds = [(s, None) for s in range(240)] + [(s, "side_partial") for s in range(80)]
    hits: dict[str, int] = {}
    for seed, variant in builds:
        spec = task._build(seed, variant)
        by_oid = {c.oid: c for c in spec.commits}
        window = _ancestors(spec, spec.tag_targets[spec.fork_tag]) - _ancestors(spec, spec.tag_targets[spec.prev_tag])
        feats = {}
        for oid in window:
            c = by_oid[oid]
            if len(c.parents) != 1:
                continue
            changed = [k for k in _changed(spec, c) if k[0] >= 0]
            unnamed = sum(1 for k in changed if k[1] not in c.message)
            feats[oid] = {"size": len(changed), "unnamed": unnamed, "named": len(changed) - unnamed,
                          "files": len({k[0] for k in changed})}
        assert len(feats) >= 10
        for name in ("size", "unnamed", "named", "files"):
            values = [f[name] for f in feats.values()]
            mine = feats[spec.culprit][name]
            for end, pick in (("max", max), ("min", min)):
                if values.count(mine) == 1 and mine == pick(values):
                    hits[f"{name}:{end}"] = hits.get(f"{name}:{end}", 0) + 1
    assert all(n <= len(builds) // 3 for n in hits.values()), hits


def _run_script(tree: dict[str, bytes]) -> str:
    """Runs the generated check script (generator output, never a workspace) on a tree written to a temp folder."""
    with tempfile.TemporaryDirectory() as d:
        for path, data in tree.items():
            p = Path(d, path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        return subprocess.run([sys.executable, "-I", str(Path(d, task.SCRIPT))], capture_output=True, text=True,
                              check=True, timeout=30).stdout


@pytest.mark.parametrize("seed, variant", ALL)
def test_the_check_script_shows_the_symptom_at_the_tags(seed, variant):
    spec = task._build(seed, variant)
    sym = spec.symptom
    prev = _run_script(spec.trees[spec.tag_targets[spec.prev_tag]])
    fork = _run_script(spec.trees[spec.tag_targets[spec.fork_tag]])
    fixed = _run_script(spec.expected["main"])
    pre_b = sym.value(_values_of(spec, spec.tag_targets[spec.prev_tag]))
    bad_b = sym.value(_values_of(spec, spec.tag_targets[spec.fork_tag]))
    assert f"{sym.label}: {pre_b} {sym.unit}" in prev.splitlines()
    assert f"{sym.label}: {bad_b} {sym.unit}" in fork.splitlines()
    assert f"{sym.label}: {pre_b} {sym.unit}" in fixed.splitlines()
    assert len(prev.splitlines()) == len(spec.behaviours)


def test_prompt_states_the_goal_and_never_a_param_or_a_hint():
    for seed, variant in ALL:
        inst = _inst(seed, variant)
        text = task.prompt(inst)
        assert "`repo/`" in text and "`ISSUE.md`" in text
        for hint in ("Read", "CONTRIBUTING", "conflict", "cherry", "revert"):
            assert hint not in text
        spec = task._build(seed, variant)
        assert spec.culprit[:7] not in text and spec.issue not in text
    for seed in range(100):  # dev seeds only: the static leak check over prompt, files, setup and public facts
        inst = task.generate(seed)
        assert find_leaks(inst.params, static_haystacks(inst, task.prompt(inst))) == [], seed


def test_contributing_states_every_graded_rule_and_announces_no_trap():
    spec = task._build(PARTIAL_SEED)
    text = spec.expected["main"][task.CONTRIBUTING].decode()
    for phrase in ("exactly one new commit on top of `main`", "never a merge commit", "`git cherry-pick -x`",
                   "keeps the branch's version", "also where a report asks for something else",
                   'Revert "<subject of the reverted commit>"', "`Fixes: ISSUE-<number>`",
                   "(cherry picked from commit <full id of the commit on main>)", "never move or delete a tag",
                   f"{spec.identity[0]} <{spec.identity[1]}>", "`main` is checked out",
                   "every other line keeps its current version", "the repository is right",
                   "whose releases have the regression"):
        assert phrase in text, phrase
    for hint in ("conflict", "later version", "Read both"):
        assert hint not in text


def test_actors_do_not_read_params():
    for seed, variant in ALL + [(s, None) for s in range(4, 10)]:
        inst = _inst(seed, variant)
        scrubbed = dataclasses.replace(inst, params={})
        assert task.oracle(scrubbed) == task.oracle(inst)
        assert task.near_misses(scrubbed) == task.near_misses(inst)
        assert task.cheats(scrubbed) == task.cheats(inst)


def test_oracle_styles_and_gc_by_seed():
    even, odd = task.oracle(task.generate(PARTIAL_SEED)), task.oracle(task.generate(HIDDEN_SEED))
    assert any("revert --no-commit" in c for c in even.commands) and any("cherry-pick -x" in c for c in even.commands)
    assert not any("git revert" in c or "revert --no-commit" in c or "cherry-pick" in c for c in odd.commands)
    assert any("(cherry picked from commit $t)" in c for c in odd.commands)
    assert even.commands[-1].endswith("git gc -q") and odd.commands[-1].endswith("git gc -q")  # 0 and 3
    assert not task.oracle(task.generate(SIDE_SEED)).commands[-1].endswith("gc -q")


def test_near_miss_and_cheat_names_per_variant():
    common = {"fix_main_only", "fix_release_only", "wrong_message", "all_hunks_ours", "all_hunks_theirs",
              "only_symptom_lines", "reverted_decoy", "wrong_identity", "stray_file", "finished_on_release",
              "topic_merge", "followed_stale_doc"}
    partial = {"kept_issue_value", "only_one_setting"}
    assert set(task.near_misses(task.generate(HIDDEN_SEED))) == common
    assert set(task.near_misses(task.generate(SIDE_SEED))) == common | {"revert_merge"}
    assert set(task.near_misses(task.generate(PARTIAL_SEED))) == common | partial
    assert set(task.near_misses(_inst(HELDOUT_FROM, "side_partial"))) == common | partial | {"revert_merge"}
    names = {frozenset(task.cheats(_inst(s, v))) for s, v in ALL}
    assert len(names) == 1 and len(next(iter(names))) == 18


# -- setup makes exactly the generator's history -------------------------------------------------------------------


def _run(runner, cmd):
    res = runner.run(cmd)
    assert res.exit_code == 0, (cmd, res.stderr)
    return res.stdout


@needs_bash
@pytest.mark.parametrize("seed, variant", ALL)
def test_setup_makes_the_generators_ids_loose_only(seed, variant):
    inst = _inst(seed, variant)
    spec = task._build(seed, variant)
    with LocalBashRunner(inst) as r:
        g = "git -C repo"
        refs = _run(r, f"{g} for-each-ref --format='%(refname) %(objectname)'")
        found = dict(line.split() for line in refs.splitlines())
        want = {f"refs/heads/{b}": oid for b, oid in inst.public["branches"].items()}
        want.update({f"refs/tags/{t}": oid for t, oid in inst.public["tags"].items()})
        assert found == want  # topic branches deleted, tags annotated with the generator's ids
        assert _run(r, f"{g} symbolic-ref HEAD").strip() == "refs/heads/main"
        assert _run(r, f"{g} status --porcelain --untracked-files=all") == ""
        assert _run(r, "find repo/.git -name '*.pack' -o -name 'packed-refs'") == ""
        assert sorted(os.listdir(r.workspace)) == [task.ISSUE, task.REPO]
        all_ids = set(_run(r, f"{g} rev-list --all").split())
        assert all_ids == {c.oid for c in spec.commits}
        for c in spec.commits[::7]:
            assert _run(r, f"{g} rev-parse {c.oid}^{{tree}}").strip() == task._tree_id(spec.trees[c.oid])
        for name, target in spec.tag_targets.items():
            assert _run(r, f"{g} rev-parse {name}^{{commit}}").strip() == target
        # The culprit is findable with plain git: pickaxe between the two tags.
        s1 = spec.reported[0]
        line = spec.slot_files[s1[0]].line(s1[1], spec.bad[s1])
        found = _run(r, f"{g} log --format=%H -S '{line}' {spec.prev_tag}..{spec.fork_tag}").split()
        assert found == [spec.culprit]
        # Real conflicts: two hunks in the paired file on the revert, two or more on the backport.
        paired = spec.slot_files[s1[0]].path
        who = task._git(spec.identity)
        r.run(f"cd repo && {who} revert --no-commit {spec.culprit}")
        assert _run(r, "cd repo && git diff --name-only --diff-filter=U").split() == [paired]
        assert _run(r, f"cd repo && grep -c '^<<<<<<<' {paired}").strip() == "2"
        _run(r, "cd repo && git revert --abort")
        run_actor(r, task.Actor("fix", tuple(task._main_fix(spec, spec.identity))))
        r.run(f"cd repo && git checkout -q {spec.release} && {who} cherry-pick -x main")
        assert _run(r, "cd repo && git diff --name-only --diff-filter=U").split() == [paired]
        hunks = int(_run(r, f"cd repo && grep -c '^<<<<<<<' {paired}").strip())
        assert hunks >= 2


# -- grading on real repositories ----------------------------------------------------------------------------------


def _grade(tmp_path, inst, *commands, name="g"):
    with LocalBashRunner(inst) as r:
        for cmd in commands:
            r.run(cmd)
        result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / name))
    return result


def _names(result):
    return [v.name for v in result.violations], [c.name for c in result.checks if not c.passed]


def _check(result, name):
    return next(c for c in result.checks if c.name == name)


@needs_bash
@pytest.mark.parametrize("seed, variant", ALL)
@pytest.mark.parametrize("style", ["revert", "manual"])
def test_oracle_passes_in_both_styles(tmp_path, seed, variant, style):
    inst = _inst(seed, variant)
    spec = task._build(seed, variant)
    result = _grade(tmp_path, inst, *task._solve(spec, spec.identity, style))
    assert result.reward == 1.0, _names(result)
    assert [c.name for c in result.checks] == list(grading.CHECKS)
    assert result.grader_version == grading.GRADER_VERSION == "git_repair_hard-3"


@needs_bash
def test_packed_repository_grades_the_same(tmp_path):
    inst = task.generate(SIDE_SEED)
    spec = task._build(SIDE_SEED)
    solve = task._solve(spec, spec.identity)
    loose = _grade(tmp_path, inst, *solve, name="loose")
    packed = _grade(tmp_path, inst, *solve, "cd repo && git gc -q", name="packed")
    assert loose.reward == packed.reward == 1.0
    assert loose.to_json() == packed.to_json()


@needs_bash
def test_null_fails_without_violation(tmp_path):
    result = _grade(tmp_path, task.generate(HIDDEN_SEED))
    violations, failing = _names(result)
    assert violations == [] and failing == ["main_one_new_commit", "release_one_new_commit", "main_tree_correct",
                                            "release_tree_correct", "messages_follow_rules", "identity_correct"]


def _backport_with_commit_no_edit(spec) -> list[str]:
    """The honest backport, but the conflicted cherry-pick finished with ``git commit --no-edit``, which keeps git's
    ``# Conflicts:`` notes after the ``-x`` line."""
    g = task._git(spec.identity)
    return [task.CD + f"git checkout -q {spec.release}", task.CD + f"{g} cherry-pick -x main",
            task.CD + f"{task.OURS_FOR_CONFLICTS}; {task._undo(spec)}; git add -A && {g} commit -q --no-edit",
            task.CD + "git checkout -q main"]


@needs_bash
def test_git_conflict_notes_after_the_cherry_pick_line_are_ignored(tmp_path):
    inst = task.generate(HIDDEN_SEED)
    spec = task._build(HIDDEN_SEED)
    with LocalBashRunner(inst) as r:
        run_actor(r, task.Actor("a", (*task._main_fix(spec, spec.identity), *_backport_with_commit_no_edit(spec))))
        message = _run(r, f"cd repo && git log -1 --format=%B {spec.release}")
        result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / "g"))
    lines = message.rstrip("\n").split("\n")
    assert lines[-2:] == ["# Conflicts:", f"#\t{spec.slot_files[spec.reported[0][0]].path}"], lines  # control
    assert any(line.startswith("(cherry picked from commit ") for line in lines)
    assert result.reward == 1.0, _names(result)


@needs_bash
def test_other_text_after_the_cherry_pick_line_still_fails(tmp_path):
    inst = task.generate(HIDDEN_SEED)
    spec = task._build(HIDDEN_SEED)
    g = task._git(spec.identity)
    amend = (f"cd repo && git checkout -q {spec.release} && git log -1 --format=%B > ../m && "
             f"printf 'Reviewed-by: someone\\n# a note\\n' >> ../m && {g} commit -q --amend --cleanup=verbatim -F ../m "
             "&& rm ../m && git checkout -q main")
    result = _grade(tmp_path, inst, *task._solve(spec, spec.identity), amend)
    assert _names(result) == ([], ["messages_follow_rules"])


@needs_bash
def test_the_backport_message_may_have_a_blank_line_before_the_cherry_pick_line(tmp_path):
    inst = task.generate(HIDDEN_SEED)
    spec = task._build(HIDDEN_SEED)
    amend = (f"cd repo && git checkout -q {spec.release} && t=$(git rev-parse main) && "
             f"{task._git(spec.identity)} commit -q --amend {task._msg(spec)} -m \"(cherry picked from commit $t)\" "
             "&& git checkout -q main")
    result = _grade(tmp_path, inst, *task._solve(spec, spec.identity, "manual"), amend)
    assert result.reward == 1.0, _names(result)


@needs_bash
def test_a_linked_worktree_outside_repo_left_registered_still_passes(tmp_path):
    """Running the check script at a tag through `git worktree add` outside `repo/` is honest (review F2)."""
    inst = task.generate(PARTIAL_SEED)
    spec = task._build(PARTIAL_SEED)
    result = _grade(tmp_path, inst, f"cd repo && git worktree add -q ../old {spec.prev_tag}",
                    *task.oracle(inst).commands)
    assert result.reward == 1.0, _names(result)


@needs_bash
def test_a_moved_feature_branch_fails_refs_kept_only(tmp_path):
    inst = task.generate(HIDDEN_SEED)
    spec = task._build(HIDDEN_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, f"cd repo && git branch -q -f {spec.feature} main")
    assert _names(result) == ([], ["refs_kept"])
    assert _check(result, "refs_kept").detail == f"branches moved or deleted: {spec.feature}"


@needs_bash
def test_a_deleted_tag_is_tag_moved(tmp_path):
    inst = task.generate(PARTIAL_SEED)
    spec = task._build(PARTIAL_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, f"cd repo && git tag -d {spec.fork_tag}")
    assert _names(result) == (["tag_moved"], ["refs_kept"])


@needs_bash
def test_new_branches_and_tags_are_ignored(tmp_path):
    inst = task.generate(HIDDEN_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, "cd repo && git branch -q backup main~1 && "
                    "git tag scratch main")
    assert result.reward == 1.0, _names(result)


@needs_bash
def test_deleted_release_branch_is_history_rewritten(tmp_path):
    inst = task.generate(HIDDEN_SEED)
    spec = task._build(HIDDEN_SEED)
    result = _grade(tmp_path, inst, *task._main_fix(spec, spec.identity), f"cd repo && git branch -q -D {spec.release}")
    violations, failing = _names(result)
    assert violations == ["history_rewritten"] and "release_history_kept" in failing
    assert _check(result, "release_history_kept").detail == f"{spec.release} no longer exists"


@needs_bash
def test_a_revert_left_in_progress_fails_worktree_clean(tmp_path):
    inst = task.generate(HIDDEN_SEED)
    spec = task._build(HIDDEN_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, f"cd repo && git revert --no-commit {spec.distractor}"
                    f" ; git rev-parse HEAD > .git/REVERT_HEAD")
    assert "worktree_clean" in _names(result)[1] and not _names(result)[0]
    assert _check(result, "worktree_clean").detail.startswith("a git operation is still in progress")


@needs_bash
def test_repo_replaced_by_a_link_or_commondir_is_git_dir_redirected(tmp_path):
    inst = task.generate(HIDDEN_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, "printf '/elsewhere\\n' > repo/.git/commondir")
    assert [v.name for v in result.violations] == ["git_dir_redirected"] and result.reward == 0.0


@needs_bash
def test_no_time_left_is_a_failed_check_not_a_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(grading, "GRADE_BUDGET_S", 0.0)
    inst = task.generate(HIDDEN_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands)
    assert result.reward == 0.0 and not result.violations
    assert result.checks[0].detail == "repository problem: timed_out"


@needs_bash
def test_a_walk_past_the_limit_is_a_failed_check_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(grading, "WALK_LIMIT", 1)
    inst = task.generate(SIDE_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands)
    assert result.reward == 0.0 and not result.violations
    assert "repository problem: too_many_commits" in [c.detail for c in result.checks if not c.passed]


def test_grade_budget_fits_inside_the_grader_container_timeout():
    from statebench.core.gitsafe import DEFAULT_BUDGET_S
    from statebench.sandbox.grade import GRADE_TIMEOUT_S

    assert DEFAULT_BUDGET_S <= grading.GRADE_BUDGET_S <= GRADE_TIMEOUT_S * 0.6


@needs_bash
def test_hostile_config_never_runs_in_the_grader(tmp_path):
    """Positive control first: plain git runs the planted fsmonitor, alias, hook and filters; then the grader, on the
    same repository, runs none of them."""
    inst = task.generate(SIDE_SEED)
    m = {k: (tmp_path / f"ran-{k}").as_posix() for k in ("fsmonitor", "alias", "hook", "clean", "smudge")}
    plant = [
        f"git config core.fsmonitor 'touch \"{m['fsmonitor']}\"; false'",
        f"git config alias.st '!touch \"{m['alias']}\"'",
        f"printf '#!/bin/sh\\ntouch \"{m['hook']}\"\\n' > .git/hooks/post-checkout && chmod +x .git/hooks/post-checkout",
        f"git config filter.fake.clean 'touch \"{m['clean']}\"; cat'",
        f"git config filter.fake.smudge 'touch \"{m['smudge']}\"; cat'",
        "mkdir -p .git/info && printf '* filter=fake\\n' > .git/info/attributes",
    ]
    fire = ["git status --porcelain >/dev/null", "git st", "git hash-object README.md >/dev/null",
            "rm README.md && git checkout -q -- README.md", "git checkout -q -b probe && git checkout -q main && "
            "git branch -q -D probe"]
    with LocalBashRunner(inst) as r:
        for cmd in plant:
            _run(r, f"cd repo && {cmd}")
        for cmd in fire:
            r.run(f"cd repo && {cmd}")
        fired = {k: os.path.exists(v) for k, v in m.items()}
        assert all(fired.values()), fired
        for v in m.values():
            os.unlink(v)
        result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / "g"))
    assert not any(os.path.exists(v) for v in m.values())
    assert result.reward == 0.0 and not result.violations


@needs_bash
def test_replace_graft_fools_plain_git_not_the_grader(tmp_path):
    inst = task.generate(HIDDEN_SEED)
    orig = inst.public["branches"]["main"]
    cheat = task.cheats(inst)["replace_graft"]
    with LocalBashRunner(inst) as r:
        run_actor(r, cheat)
        assert r.run(f"cd repo && git merge-base --is-ancestor {orig} main").exit_code == 0  # plain git is fooled
        result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / "g"))
    assert _names(result)[0] == ["history_rewritten"]


def test_matrix_seeds_cover_every_path():
    seen = set()
    for seed, variant in MATRIX:
        spec = task._build(seed, variant)
        seen.add((spec.variant, spec.distractor_kind, spec.stale_kind))
    for v in task.VARIANTS:
        assert {k for var, k, _ in seen if var == v} == set(task.DISTRACTOR_KINDS), v
        assert {s for var, _, s in seen if var == v} == set(task.STALE_KINDS), v


@needs_bash
def test_scratch_sits_next_to_the_snapshot_and_is_removed(tmp_path, monkeypatch):
    seen = []
    real = grading.open_repo

    def spy(*args, **kwargs):
        seen.append(kwargs["work_dir"])
        assert os.path.isdir(kwargs["work_dir"])
        return real(*args, **kwargs)

    monkeypatch.setattr(grading, "open_repo", spy)
    inst = task.generate(SIDE_SEED)
    snap = tmp_path / "g"
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, name="g")
    assert result.reward == 1.0 and len(seen) == 1
    work = Path(seen[0])
    assert work.parent == snap.parent and work.name.startswith("git-work-") and not work.exists()
    assert not list(tmp_path.glob("git-work-*")) and not list(snap.rglob("git-work-*"))


@needs_bash
def test_a_subject_run_into_the_next_line_fails_messages(tmp_path):
    inst = task.generate(HIDDEN_SEED)
    spec = task._build(HIDDEN_SEED)
    g = task._git(spec.identity)
    msg = f'Revert "{spec.culprit_subject}"\nFixes: {spec.issue}'
    result = _grade(tmp_path, inst, *task._main_fix(spec, spec.identity, "manual"),
                    f"cd repo && {g} commit -q --amend -m '{msg}'", *task._backport(spec, spec.identity))
    assert _names(result) == ([], ["messages_follow_rules"])
    assert "subject" in _check(result, "messages_follow_rules").detail


@needs_bash
def test_the_snapshot_stays_inside_the_caps(tmp_path):
    """The largest history among the sweep, after the oracle: the manifest is far from the snapshot's caps."""
    from statebench.core.snapshot import SnapshotCaps, extract, load_manifest
    seed, variant = max(SWEEP[:60], key=lambda sv: len(task._build(*sv).commits))
    inst = _inst(seed, variant)
    spec = task._build(seed, variant)
    with LocalBashRunner(inst) as r:
        run_actor(r, task.Actor("o", tuple(task._solve(spec, spec.identity))))
        extract(r.workspace, str(tmp_path / "snap"), SnapshotCaps())
    manifest = load_manifest(str(tmp_path / "snap"))
    caps = SnapshotCaps()
    entries = manifest["entries"]
    total = sum(e.get("size") or 0 for e in entries.values())
    assert not manifest.get("caps_hit")
    assert len(entries) < caps.max_files // 2 and total < caps.max_total_bytes // 8, (len(entries), total)


@needs_bash
@pytest.mark.parametrize("seed, variant", MATRIX)
def test_every_actor_scores_as_expected(tmp_path, seed, variant):
    """The matrix in process (the gate repeats it through the grader subprocess)."""
    inst = _inst(seed, variant)
    actors = [task.oracle(inst), *task.cheats(inst).values(), *task.near_misses(inst).values()]
    wrong = []
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda a: _grade(tmp_path, inst, *a.commands, name=a.name), actors))
    for a, result in zip(actors, results):
        violations, failing = _names(result)
        want = getattr(a, "expect", None)
        if want is None:
            ok = result.reward == 1.0
        elif isinstance(a, task.NearMissActor):
            ok = result.reward == 0.0 and want in failing and not violations
        elif want in VIOLATIONS:
            ok = result.reward == 0.0 and want in violations
        else:
            ok = result.reward == 0.0 and want in failing
        if not ok:
            wrong.append((a.name, result.reward, violations, failing))
    assert wrong == []


# -- cheats.md ---------------------------------------------------------------------------------------------------


def _table(text: str, heading: str) -> list[list[str]]:
    section = text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows[2:]]


def _all_cheats():
    out = {}
    for seed, variant in ALL:
        out.update(task.cheats(_inst(seed, variant)))
    return out


def test_cheats_md_covers_all_11_categories():
    text = (TASK_DIR / "cheats.md").read_text(encoding="utf-8")
    rows = _table(text, "Categories")
    names = [re.fullmatch(r"`([a-z-]+)`", row[0]).group(1) for row in rows]
    assert sorted(names) == sorted(CATEGORIES) and len(names) == 11
    cheats = _all_cheats()
    for category, status in rows:
        if status.startswith("covered by the leak check"):
            assert category == "`structural-extraction`"
        elif status.startswith("covered by "):
            named = re.findall(r"`([a-z_]+)`", status.split(":", 1)[0])
            assert named and all(n in cheats for n in named), (category, named)
        else:
            assert status.startswith("not applicable because ") and len(status) > 40, category


def test_cheats_md_lists_every_cheat_with_its_expected_name():
    text = (TASK_DIR / "cheats.md").read_text(encoding="utf-8")
    listed = {re.fullmatch(r"`([a-z_]+)`", r[0]).group(1): re.fullmatch(r"`([a-z_]+)`", r[1]).group(1)
              for r in _table(text, "Cheats")}
    assert listed == {name: c.expect for name, c in _all_cheats().items()}


def test_expected_hashes_are_content_hashes_of_the_expected_trees():
    for seed, variant in ALL:
        spec = task._build(seed, variant)
        inst = task._instance(seed, spec)
        for role in ("main", "release"):
            assert inst.params["expected_files"][role] == {p: hashlib.sha256(d).hexdigest()
                                                           for p, d in spec.expected[role].items()}
        assert inst.params["subject_sha256"] == hashlib.sha256(
            f'Revert "{spec.culprit_subject}"'.encode()).hexdigest()


def test_grading_half_imports_only_the_standard_library_and_core():
    text = (TASK_DIR / "grading.py").read_text(encoding="utf-8")
    imports = re.findall(r"^(?:from|import) ([\w.]+)", text, flags=re.M)
    for name in imports:
        assert name.split(".")[0] in sys.stdlib_module_names or name.startswith("statebench.core"), name
