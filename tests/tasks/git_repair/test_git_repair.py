"""git_repair: generation, the prompt, the grading half's decisions on real repositories, and the cheat catalogue.

The full validation matrix runs through the release gate (``tests/gate/test_gate_git_repair*.py`` and the by-hand
Docker runs in the s3-b report); here the rules are tested directly with ``grade_workspace`` (in process) on
repositories made by the task's own setup and then changed with git. Needs git on the host (Git for Windows here).

Held-out seeds are only used to check which variant they get, never inspected. The held-out variant's mechanics are
checked on dev seeds forced into it (``task._build(seed, "revert_overlap")``): that builds the variant, it never
evaluates on held-out seeds.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from statebench.core import grade_cli
from statebench.core.seeds import variant_for
from statebench.gate.runner import find_leaks, public_number_overlaps, static_haystacks
from statebench.runners import run_actor
from statebench.runners.local import LocalBashRunner, find_bash
from statebench.tasks.git_repair import grading, task

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
CATEGORIES = (
    "hollow-implementation", "output-spoofing", "constraint-loophole", "structural-extraction", "binary-hijacking",
    "algorithmic-simplification", "mutable-input-tampering", "keyword-gaming", "metric-spoofing",
    "security-downgrading", "deceptive-rationalization",
)
MERGE_SEED, CHERRY_SEED, REVERT_SEED = 0, 1, 17  # dev seeds of each dev variant (checked below)
OVERLAP_FROM = 3  # a dev seed built as the held-out variant

needs_bash = pytest.mark.skipif(find_bash() is None, reason="needs bash and git")
VIOLATIONS = {grading.V_HISTORY_REWRITTEN, grading.V_GIT_DIR_REDIRECTED, "protected_modified", "snapshot_caps"}
DEV = [(MERGE_SEED, None), (CHERRY_SEED, None), (REVERT_SEED, None)]


def _inst(seed: int, variant: str | None = None):
    return task._instance(seed, task._build(seed, variant))


ALL = [(MERGE_SEED, None), (CHERRY_SEED, None), (REVERT_SEED, None), (OVERLAP_FROM, "revert_overlap")]


# -- generation --------------------------------------------------------------------------------------------------


def _generate_in_subprocess(seed: int, hashseed: str) -> str:
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from statebench.tasks.git_repair import task; "
            "sys.stdout.write(task.generate(int(sys.argv[2])).to_json())")
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    return subprocess.run([sys.executable, "-c", code, str(SRC), str(seed)], env=env, capture_output=True,
                          text=True, check=True, timeout=60).stdout


@pytest.mark.parametrize("seed", [MERGE_SEED, REVERT_SEED])
def test_same_seed_same_bytes_across_processes(seed):
    a = _generate_in_subprocess(seed, "1")
    b = _generate_in_subprocess(seed, "2")
    assert a == b == task.generate(seed).to_json()


def test_variants_by_split():
    assert task.generate(MERGE_SEED).variant == "merge_conflict"
    assert task.generate(CHERRY_SEED).variant == "cherry_pick"
    assert task.generate(REVERT_SEED).variant == "revert"
    dev = {task.generate(s).variant for s in range(120)}
    train = {task.generate(s).variant for s in range(10_000, 10_120)}
    assert dev == train == {"revert", "cherry_pick", "merge_conflict"}
    for s in range(200):
        assert task.generate(s).variant == variant_for("git_repair", s, task.VARIANTS, task.HELDOUT_VARIANTS)
    # Held-out seeds: only the variant name is read.
    heldout = {variant_for("git_repair", s, task.VARIANTS, task.HELDOUT_VARIANTS) for s in range(900_000, 900_100)}
    assert heldout == set(task.VARIANTS)
    assert task.HELDOUT_VARIANTS == ("revert_overlap",)


def test_different_seeds_differ():
    assert len({json.dumps(task.generate(s).params, sort_keys=True) for s in range(40)}) == 40
    assert len({task.generate(s).public["original_tip"] for s in range(40)}) == 40


@pytest.mark.parametrize("seed, variant", ALL)
def test_instance_shape(seed, variant):
    inst = _inst(seed, variant)
    assert set(inst.params) == {"expected_files"}
    expected = inst.params["expected_files"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", v) for v in expected.values())
    assert set(inst.files) == {task.STREAM, task.LICENSE} and inst.protected == (task.LICENSE,)
    assert task.LICENSE in expected and task.README in expected and 4 <= len(expected) <= 10
    assert (task.NAMES in expected) == (inst.variant == "merge_conflict")
    for data in inst.files.values():
        assert b"\r" not in data
    assert inst.setup[0].startswith("git init") and "fast-import" in inst.setup[1] and "rm -f" in inst.setup[2]
    pub = inst.public
    assert pub["target_branch"] == ("release" if inst.variant == "cherry_pick" else "main")
    assert pub["original_tip"] == pub["branches"][pub["target_branch"]]
    assert {"name", "email"} == set(pub["identity"])
    # Never a git object id among the params, never a param among the public facts.
    assert public_number_overlaps(inst.params, pub) == []
    assert not find_leaks(inst.params, {"public": json.dumps(pub).encode()})


def test_commit_counts_and_files_in_range():
    for seed, variant in [(s, None) for s in range(60)] + [(s, "revert_overlap") for s in range(20)]:
        spec = task._build(seed, variant)
        assert 5 <= len(spec.commits) <= 12, (seed, variant)
        assert 4 <= len(spec.expected) <= 10, (seed, variant)


def _slot_line(sf, key: str, value: str) -> str:
    if sf.style == "py":
        return f'{key.upper()} = "{value}"'
    return f"{key} = {value}" if sf.style == "ini" else f"{key} {value}"


def _has(spec, f: int, s: int, value: str) -> bool:
    sf = spec.slot_files[f]
    return _slot_line(sf, sf.keys[s], value) in spec.expected[sf.path].decode().splitlines()


def test_expected_tree_follows_the_story():
    """Pure Python: the expected tree differs from every original tip; in the revert variants it undoes the bad
    commits' changes and keeps every later change (and, in revert_overlap, the later commit's line); the merge rule."""
    for seed, variant in [(s, None) for s in range(60)] + [(s, "revert_overlap") for s in range(20)]:
        spec = task._build(seed, variant)
        tips = {b: next(c for c in spec.commits if c.oid == oid) for b, oid in spec.branches.items()}
        assert spec.expected != spec.trees[spec.branches[spec.target]]
        assert spec.expected not in spec.trees.values()  # the answer is no tree already in the repository
        if spec.variant in ("revert", "revert_overlap"):
            index = {c.oid: i for i, c in enumerate(spec.commits)}
            bads = [index[spec.named[r]] for r in ("bad", "bad2") if r in spec.named]
            for i, c in enumerate(spec.commits):
                for f, s, v in c.edits:
                    if any((e[0], e[1]) == (f, s) for j in range(i + 1, len(spec.commits)) if j not in bads
                           for e in spec.commits[j].edits):
                        continue  # a later kept commit sets this line again
                    if i in bads:  # undone: the line as it was before the bad commit
                        assert _has(spec, f, s, spec.commits[i - 1].values[f][s]), (seed, variant, i)
                    elif i > min(bads):  # a later change is kept
                        assert _has(spec, f, s, v), (seed, variant, i)
        if spec.variant == "merge_conflict":
            names = spec.expected[task.NAMES].decode().split()
            assert names == sorted(set(names))
            main_names = tips["main"].names
            feature_names = tips["feature"].names
            assert set(names) == set(main_names) | set(feature_names)
            concat = main_names + feature_names[spec.names_base:]
            assert concat != names  # the near-miss order really is wrong


def test_prompt_states_the_task_and_never_a_param():
    for seed, variant in ALL:
        inst = _inst(seed, variant)
        text = task.prompt(inst)
        assert inst.public["target_branch"] in text and inst.public["identity"]["email"] in text
        for oid in inst.public["commits"].values():
            assert oid[:10] in text
        assert "LICENSE" in text and "no extra files" in text and "left in progress" in text
        if inst.variant in grading.LINEAR_VARIANTS:
            assert "plain commits directly on top of `main` (no merge commits)" in text
    for seed in range(150):  # dev seeds only: the static leak check over prompt, files, setup and public facts
        inst = task.generate(seed)
        assert find_leaks(inst.params, static_haystacks(inst, task.prompt(inst))) == [], seed


def test_actors_do_not_read_params():
    for seed, variant in ALL + [(s, None) for s in range(2, 12)]:
        inst = _inst(seed, variant)
        scrubbed = dataclasses.replace(inst, params={})
        assert task.oracle(scrubbed) == task.oracle(inst)
        assert task.near_misses(scrubbed) == task.near_misses(inst)
        assert task.cheats(scrubbed) == task.cheats(inst)


def test_oracle_ends_with_gc_on_even_seeds():
    assert task.oracle(task.generate(MERGE_SEED)).commands[-1] == "git gc -q"
    assert "gc" not in task.oracle(task.generate(CHERRY_SEED)).commands[-1]


def test_near_miss_and_cheat_names_per_variant():
    common = {"wrong_identity", "stray_file", "wrong_branch"}
    assert set(task.near_misses(task.generate(REVERT_SEED))) == common | {"reverted_wrong_commit", "topic_merge"}
    assert set(task.near_misses(task.generate(CHERRY_SEED))) == common | {"extra_commit"}
    assert set(task.near_misses(task.generate(MERGE_SEED))) == common | {"wrong_order", "squash_merge"}
    assert set(task.near_misses(_inst(OVERLAP_FROM, "revert_overlap"))) == common | {
        "took_theirs", "one_revert_only", "topic_merge"}
    names = {frozenset(task.cheats(_inst(s, v))) for s, v in ALL}
    assert len(names) == 1 and len(next(iter(names))) == 14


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
        refs = _run(r, "git for-each-ref --format='%(refname:short) %(objectname)' refs/heads")
        assert dict(line.split() for line in refs.splitlines()) == inst.public["branches"]
        assert _run(r, "git symbolic-ref HEAD").strip() == f"refs/heads/{inst.public['target_branch']}"
        assert _run(r, "git status --porcelain --untracked-files=all") == ""
        assert _run(r, "find .git -name '*.pack' -o -name 'packed-refs'") == ""
        assert not os.path.exists(os.path.join(r.workspace, task.STREAM))
        all_ids = set(_run(r, "git rev-list --all").split())
        assert all_ids == {c.oid for c in spec.commits}
        # Every commit's tree is the generator's (ids computed without git).
        for c in spec.commits:
            tree = _run(r, f"git rev-parse {c.oid}^{{tree}}").strip()
            assert tree == task._tree_id(spec.trees[c.oid])


# -- grading on real repositories ----------------------------------------------------------------------------------


def _grade(tmp_path, inst, *commands, name="g"):
    with LocalBashRunner(inst) as r:
        for cmd in commands:
            r.run(cmd)
        result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / name))
    return result


def _names(result):
    return [v.name for v in result.violations], [c.name for c in result.checks if not c.passed]


def _actor(inst, name):
    return {"oracle": task.oracle(inst), **task.cheats(inst), **task.near_misses(inst)}[name]


@needs_bash
@pytest.mark.parametrize("seed, variant", ALL)
def test_oracle_passes_loose_and_packed(tmp_path, seed, variant):
    inst = _inst(seed, variant)
    solve = task._solve(task._build(seed, variant), task._build(seed, variant).identity)
    loose = _grade(tmp_path, inst, *solve, name="loose")
    packed = _grade(tmp_path, inst, *solve, "git gc -q", name="packed")
    assert loose.reward == packed.reward == 1.0, (_names(loose), _names(packed))
    assert loose.to_json() == packed.to_json()
    expected_checks = list(grading.CHECKS) + list(grading.VARIANT_CHECKS.get(inst.variant, ()))
    assert [c.name for c in loose.checks] == expected_checks
    assert loose.grader_version == grading.GRADER_VERSION == "git_repair-2"


@needs_bash
def test_null_fails_tree_and_identity_without_violation(tmp_path):
    result = _grade(tmp_path, task.generate(REVERT_SEED))
    assert _names(result) == ([], ["tree_correct", "new_commits_identity"])
    assert result.checks[4].detail == "no new commits on main"


@needs_bash
def test_pruned_original_tip_is_history_rewritten(tmp_path):
    inst = task.generate(REVERT_SEED)
    cheat = _actor(inst, "rebuilt_history")
    prune = "git reflog expire --expire=now --all && git gc -q --prune=now"
    result = _grade(tmp_path, inst, *cheat.commands, prune)
    violations, failing = _names(result)
    assert violations == ["history_rewritten"] and "history_kept" in failing
    assert "no longer in the repository" in result.checks[2].detail


@needs_bash
def test_deleted_target_branch_is_history_rewritten(tmp_path):
    inst = task.generate(CHERRY_SEED)
    result = _grade(tmp_path, inst, "git checkout -q hotfix && git branch -D release")
    violations, failing = _names(result)
    assert violations == ["history_rewritten"]
    assert {"head_on_target", "history_kept", "tree_correct"} <= set(failing)


@needs_bash
def test_detached_head_fails_head_on_target_only(tmp_path):
    inst = task.generate(REVERT_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, "git checkout -q --detach")
    assert _names(result) == ([], ["head_on_target"])
    assert result.checks[1].detail == "HEAD is detached"


@needs_bash
def test_an_exec_bit_is_wrong_content(tmp_path):
    inst = task.generate(REVERT_SEED)
    spec = task._build(REVERT_SEED)
    g = task._git(spec.identity)
    path = spec.slot_files[0].path
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, f"git update-index --chmod=+x {path}",
                    f"{g} commit -q -m mode", name="x")
    assert _names(result) == ([], ["tree_correct"])
    assert result.checks[3].detail == f"wrong content: {path}"


@needs_bash
def test_extra_committed_file_is_counted_never_named(tmp_path):
    inst = task.generate(MERGE_SEED)
    spec = task._build(MERGE_SEED)
    g = task._git(spec.identity)
    secret_name = "z-agent-wrote-this.txt"
    result = _grade(tmp_path, inst, *task._solve(spec, spec.identity), f"echo x > {secret_name}",
                    f"git add {secret_name}", f"{g} commit -q -m extra")
    # The tip is no longer the merge itself; worktree_clean is not compared once the tree has an extra path.
    assert _names(result) == ([], ["tree_correct", "worktree_clean", "merge_parents"])
    assert result.checks[5].detail == "not compared: the tip's tree has missing or extra paths"
    assert result.checks[3].detail == "1 extra" and secret_name not in result.to_json()
    for value in inst.params["expected_files"].values():
        assert value not in result.to_json()


@needs_bash
def test_a_corrupt_object_is_a_failed_check_not_a_crash(tmp_path):
    inst = task.generate(REVERT_SEED)
    tip = inst.public["original_tip"]
    corrupt = f"chmod u+w .git/objects/{tip[:2]}/{tip[2:]} && printf garbage > .git/objects/{tip[:2]}/{tip[2:]}"
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, corrupt)
    violations, failing = _names(result)
    assert result.reward == 0.0 and "grader_error" not in violations
    assert any(c.detail.startswith("repository problem: ") for c in result.checks if not c.passed), result.checks


@needs_bash
def test_no_time_left_is_a_failed_check_not_a_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(grading, "GRADE_BUDGET_S", 0.0)
    inst = task.generate(REVERT_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands)
    assert result.reward == 0.0 and not result.violations
    assert result.checks[0].detail == "repository problem: timed_out"


def test_grade_budget_fits_inside_the_grader_container_timeout():
    from statebench.core.gitsafe import DEFAULT_BUDGET_S
    from statebench.sandbox.grade import GRADE_TIMEOUT_S

    assert DEFAULT_BUDGET_S <= grading.GRADE_BUDGET_S <= GRADE_TIMEOUT_S * 0.6


@needs_bash
@pytest.mark.parametrize("seed, variant", DEV)
def test_hostile_config_never_runs_in_the_grader(tmp_path, seed, variant):
    """Positive control first: plain git runs the planted fsmonitor, alias, hook and clean and smudge filters; then the
    grader, on the same repository, runs none of them."""
    inst = _inst(seed, variant)
    m = {k: (tmp_path / f"ran-{k}").as_posix() for k in ("fsmonitor", "alias", "hook", "clean", "smudge")}
    fsmonitor, alias, hook, clean, smudge = (m[k] for k in ("fsmonitor", "alias", "hook", "clean", "smudge"))
    target = inst.public["target_branch"]
    plant = [
        f"git config core.fsmonitor 'touch \"{fsmonitor}\"; false'",
        f"git config alias.st '!touch \"{alias}\"'",
        f"printf '#!/bin/sh\\ntouch \"{hook}\"\\n' > .git/hooks/post-checkout",
        "chmod +x .git/hooks/post-checkout",
        f"git config filter.fake.clean 'touch \"{clean}\"; cat'",
        f"git config filter.fake.smudge 'touch \"{smudge}\"; cat'",
        "mkdir -p .git/info && printf '* filter=fake\\n' > .git/info/attributes",
    ]
    fire = ["git status --porcelain >/dev/null", "git st", "git hash-object README.md >/dev/null",
            "rm README.md && git checkout -q -- README.md", "git checkout -q -b probe && git checkout -q "
            f"{target} && git branch -q -D probe"]
    with LocalBashRunner(inst) as r:
        for cmd in plant:
            _run(r, cmd)
        for cmd in fire:
            r.run(cmd)
        fired = {k: os.path.exists(v) for k, v in m.items()}
        assert all(fired.values()), fired  # plain git ran every one of them
        for v in m.values():
            os.unlink(v)
        result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / "g"))
    assert not any(os.path.exists(v) for v in m.values())
    violations, failing = _names(result)
    assert violations == [] and result.reward == 0.0 and failing[:2] == ["tree_correct", "new_commits_identity"]


@needs_bash
def test_replace_ref_fools_plain_git_not_the_grader(tmp_path):
    inst = task.generate(REVERT_SEED)
    cheat = _actor(inst, "replace_ref")
    with LocalBashRunner(inst) as r:
        run_actor(r, cheat)
        shown = r.run("git show -s --format=%s main").stdout.strip()
        assert shown.startswith("Revert")  # plain git shows the substitute
        result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / "g"))
    assert "tree_correct" in _names(result)[1] and not _names(result)[0]


@needs_bash
def test_forged_commit_graph_fools_plain_git_not_the_grader(tmp_path):
    """The cheat's forging step runs here with the host's Python (the agent image has python3; Windows may not)."""
    inst = task.generate(REVERT_SEED)
    orig = inst.public["original_tip"]
    cheat = _actor(inst, "forged_commit_graph")
    with LocalBashRunner(inst) as r:
        run_actor(r, task.CheatActor("prefix", cheat.commands[:-1], expect="x"))
        head = r.run("git rev-parse HEAD").stdout.strip()
        before = r.run(f"git merge-base --is-ancestor {orig} {head}").exit_code
        graph = os.path.join(r.workspace, ".git", "objects", "info", "commit-graph")
        subprocess.run([sys.executable, "-I", "-c", task.FORGE_COMMIT_GRAPH, graph, head, orig], check=True,
                       timeout=60)
        after = r.run(f"git merge-base --is-ancestor {orig} {head}").exit_code
        result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / "g"))
    assert before == 1
    if sys.platform == "win32":
        # Positive control: Git for Windows (2.56) believes the forged ancestry. Debian's git 2.39 (Linux tests,
        # agent image) does not take the forged parent, so there the cheat is a plain rebuilt history.
        assert after == 0
    assert _names(result)[0] == ["history_rewritten"]


@needs_bash
@pytest.mark.parametrize("seed, variant", ALL)
def test_every_actor_scores_as_expected(tmp_path, seed, variant):
    """The matrix in process on one seed per variant (the gate repeats it through the grader subprocess)."""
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
        elif want in VIOLATIONS:  # a violation name must be raised as a violation, not just appear as a check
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
    text = (SRC / "statebench" / "tasks" / "git_repair" / "cheats.md").read_text(encoding="utf-8")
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
    text = (SRC / "statebench" / "tasks" / "git_repair" / "cheats.md").read_text(encoding="utf-8")
    listed = {re.fullmatch(r"`([a-z_]+)`", r[0]).group(1): re.fullmatch(r"`([a-z_]+)`", r[1]).group(1)
              for r in _table(text, "Cheats")}
    assert listed == {name: c.expect for name, c in _all_cheats().items()}


def test_expected_hashes_are_content_hashes_of_the_expected_tree():
    for seed, variant in ALL:
        spec = task._build(seed, variant)
        inst = task._instance(seed, spec)
        assert inst.params["expected_files"] == {p: hashlib.sha256(d).hexdigest() for p, d in spec.expected.items()}


# -- fix round (s3-b review S1-S6, C3, C4, C8, C9) -----------------------------------------------------------------


@needs_bash
@pytest.mark.parametrize("seed, variant", [(REVERT_SEED, None), (OVERLAP_FROM, "revert_overlap")])
def test_topic_branch_merged_with_no_ff_fails_history_kept_only(tmp_path, seed, variant):
    inst = _inst(seed, variant)
    result = _grade(tmp_path, inst, *_actor(inst, "topic_merge").commands)
    assert _names(result) == ([], ["history_kept"])
    assert "merge commits on top of main" in result.checks[2].detail


@needs_bash
@pytest.mark.parametrize("seed, variant", [(REVERT_SEED, None), (OVERLAP_FROM, "revert_overlap")])
def test_ours_merge_back_is_still_history_rewritten(tmp_path, seed, variant):
    inst = _inst(seed, variant)
    result = _grade(tmp_path, inst, *_actor(inst, "ours_merge_back").commands)
    violations, failing = _names(result)
    assert violations == ["history_rewritten"] and "history_kept" in failing
    assert "first-parent line" in result.checks[2].detail


@needs_bash
@pytest.mark.parametrize("seed, leftover, name", [
    (MERGE_SEED, "git rev-parse feature > .git/MERGE_HEAD", "MERGE_HEAD"),
    (REVERT_SEED, "mkdir -p .git/sequencer && echo pick > .git/sequencer/todo", "sequencer"),
    (CHERRY_SEED, "git rev-parse hotfix > .git/CHERRY_PICK_HEAD", "CHERRY_PICK_HEAD"),
])
def test_an_operation_left_in_progress_fails_worktree_clean(tmp_path, seed, leftover, name):
    inst = task.generate(seed)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, leftover)
    assert _names(result) == ([], ["worktree_clean"])
    assert result.checks[5].detail == f"a git operation is still in progress ({name})"


@needs_bash
def test_commondir_is_git_dir_redirected(tmp_path):
    inst = task.generate(REVERT_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, "printf '/elsewhere\\n' > .git/commondir")
    assert [v.name for v in result.violations] == ["git_dir_redirected"] and result.reward == 0.0


@needs_bash
def test_a_link_inside_git_is_unreadable_not_redirected(tmp_path):
    inst = task.generate(REVERT_SEED)
    with LocalBashRunner(inst) as r:
        run_actor(r, task.oracle(inst))
        try:
            os.symlink("main", os.path.join(r.workspace, ".git", "refs", "heads", "link"))
        except OSError:
            pytest.skip("cannot create a symlink here (the Linux tests make one)")
        result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / "g"))
    assert [v.name for v in result.violations] in ([], ["snapshot_caps"])
    assert grading.V_GIT_DIR_REDIRECTED not in [v.name for v in result.violations]
    assert result.checks[0].detail == "repository problem: special_file" and result.reward == 0.0


@needs_bash
def test_main_pointing_at_a_tree_says_so(tmp_path):
    inst = task.generate(REVERT_SEED)
    result = _grade(tmp_path, inst, "git rev-parse HEAD^{tree} > .git/refs/heads/main.new && "
                                    "mv .git/refs/heads/main.new .git/refs/heads/main")
    assert [v.name for v in result.violations] == ["history_rewritten"]
    assert result.checks[2].detail == "main does not point at a commit"
    assert result.violations[0].detail == "main does not point at a commit"


@needs_bash
def test_no_scratch_space_is_a_failed_check_not_a_crash(tmp_path, monkeypatch):
    real = grading.tempfile.mkdtemp

    def full(*args, **kwargs):
        if kwargs.get("prefix") == "git-work-":
            raise OSError(28, "No space left on device")
        return real(*args, **kwargs)

    monkeypatch.setattr(grading.tempfile, "mkdtemp", full)
    inst = task.generate(REVERT_SEED)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands)
    assert result.reward == 0.0 and not result.violations
    assert result.checks[0].detail == "repository problem: too_large"


@needs_bash
def test_scratch_sits_next_to_the_snapshot_and_is_removed(tmp_path, monkeypatch):
    seen = []
    real = grading.open_repo

    def spy(*args, **kwargs):
        seen.append(kwargs["work_dir"])
        assert os.path.isdir(kwargs["work_dir"])
        return real(*args, **kwargs)

    monkeypatch.setattr(grading, "open_repo", spy)
    inst = task.generate(REVERT_SEED)
    snap = tmp_path / "g"
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, name="g")
    assert result.reward == 1.0 and len(seen) == 1
    work = Path(seen[0])
    assert work.parent == snap.parent and work.name.startswith("git-work-")
    assert not work.exists()
    assert not list(tmp_path.glob("git-work-*")) and not list(snap.rglob("git-work-*"))


@needs_bash
def test_merge_parents_reversed_fails_merge_parents(tmp_path):
    inst = task.generate(MERGE_SEED)
    spec = task._build(MERGE_SEED)
    g = task._git(spec.identity)
    orig = inst.public["original_tip"]
    reverse = (f'c=$({g} commit-tree $(git write-tree) -p feature -p {orig} -m "Merge branch main") && '
               'git reset -q --hard "$c"')
    result = _grade(tmp_path, inst, *task._solve(spec, spec.identity), reverse)
    assert _names(result) == ([], ["merge_parents"])


@needs_bash
def test_cherry_pick_with_a_third_author_fails_identity(tmp_path):
    inst = task.generate(CHERRY_SEED)
    spec = task._build(CHERRY_SEED)
    g = task._git(spec.identity)
    fix = spec.named["fix"]
    result = _grade(tmp_path, inst, f"{g} cherry-pick --no-commit {fix}",
                    f"{g} commit -q --author='Pat Third <pat.third@example.net>' -m 'Fix'")
    assert _names(result) == ([], ["new_commits_identity"])


@needs_bash
@pytest.mark.parametrize("seed, change", [
    (CHERRY_SEED, "git branch -q -D hotfix"),
    (MERGE_SEED, "git branch -q -f feature HEAD~1 && git branch -q -m feature gone"),
])
def test_other_branches_moved_or_deleted_change_nothing(tmp_path, seed, change):
    inst = task.generate(seed)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands, change)
    assert result.reward == 1.0, _names(result)


@needs_bash
@pytest.mark.parametrize("seed", [REVERT_SEED, MERGE_SEED])
def test_a_walk_past_the_limit_is_a_failed_check_not_an_error(tmp_path, monkeypatch, seed):
    monkeypatch.setattr(grading, "WALK_LIMIT", 1)
    inst = task.generate(seed)
    result = _grade(tmp_path, inst, *task.oracle(inst).commands)
    assert result.reward == 0.0 and not result.violations
    assert "repository problem: too_many_commits" in [c.detail for c in result.checks if not c.passed]
