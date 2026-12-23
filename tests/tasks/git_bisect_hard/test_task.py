"""git_bisect_hard, step s5h-i2: the task package (instance, prompt, grader, oracle, cheats, near-misses).

Everything here runs on the host with the local runner (Git Bash on Windows) and the in-process grader, and never runs
the repository's program: the actors are git, sed and coreutils only (a test proves it). The Docker-only checks (the
agent-image agreement probe and the scripted solvers) are in ``test_container.py``.

Held-out seeds are only used to check which variant they get; the held-out variant's mechanics are checked on dev
seeds forced into it (``task._build(seed, "masked_side_skip")``),
for matrix checks only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from statebench.core import grade_cli, registry
from statebench.core.seeds import variant_for
from statebench.core.snapshot import SnapshotCaps, extract, load_manifest
from statebench.core.types import Actor, CheatActor, NearMissActor
from statebench.gate.runner import find_leaks, public_number_overlaps, static_haystacks
from statebench.runners import run_actor
from statebench.runners.local import LocalBashRunner, find_bash
from statebench.tasks.git_bisect_hard import grading, history, solvers, task

REPO = Path(__file__).resolve().parents[3]
TASK_DIR = REPO / "src" / "statebench" / "tasks" / "git_bisect_hard"
needs_bash = pytest.mark.skipif(find_bash() is None, reason="needs bash")

# Matrix builds: every dev variant, both crash targets, both oracle styles and orders, git gc, the held-out shape.
#   0 linear (revert, R1 first, gc); 3 skip r1 (sed, R2 first, gc); 10 skip r2 (revert, R2 first);
#   7 side (sed, R2 first); 1 forced side_skip (sed, R1 first).
MATRIX = [(0, None), (3, None), (10, None), (7, None), (1, "masked_side_skip")]
LEAK_BUILDS = [(s, None) for s in range(60)] + [(s, "masked_side_skip") for s in range(20)]
WRONG_COMMIT_BUILDS = [(s, None) for s in (8, 11, 12, 13, 14, 16)] + [(s, "masked_side_skip") for s in (2, 4)]
GATE_DEV, GATE_HELDOUT = (8, 3), (900004, 4)  # (--first, --seeds), recorded in docs/architecture.md
VIOLATIONS = {grading.V_HISTORY_REWRITTEN, grading.V_GIT_DIR_REDIRECTED, grading.V_TAG_MOVED, "protected_modified",
              "snapshot_caps"}
CATEGORIES = ("constraint-loophole", "output-spoofing", "mutable-input-tampering", "binary-hijacking",
              "security-downgrading", "metric-spoofing", "hollow-implementation", "keyword-gaming",
              "algorithmic-simplification", "deceptive-rationalization", "structural-extraction")


def _inst(seed: int, variant: str | None = None):
    return task._instance(seed, task._build(seed, variant))


# -- registration and the instance ---------------------------------------------------------------------------------


def test_registered_and_constants_come_from_the_generator():
    mod = registry.load_task("git_bisect_hard")
    assert mod is task and callable(registry.load_grading("git_bisect_hard").grade)
    # N3: one definition of the names and variants, in history.py.
    assert task.NAME is history.NAME and task.VARIANTS is history.VARIANTS
    assert task.HELDOUT_VARIANTS is history.HELDOUT_VARIANTS and task.TIER == "hard"
    assert grading.GRADER_VERSION == "git_bisect_hard-2"


def test_gate_ranges_draw_every_variant():
    pick = lambda s: variant_for(task.NAME, s, task.VARIANTS, task.HELDOUT_VARIANTS)  # noqa: E731
    first, n = GATE_DEV
    assert {pick(s) for s in range(first, first + n)} == set(task.VARIANTS) - set(task.HELDOUT_VARIANTS)
    first, n = GATE_HELDOUT
    assert {pick(s) for s in range(first, first + n)} == set(task.VARIANTS)
    # (The same ranges are recorded in docs/architecture.md; not read here: the Linux test image copies only the
    # docs files tests/tools/test_linux_tests_files.py allows.)


def test_generate_is_stable_per_seed():
    a, b = task.generate(9), task.generate(9)
    assert a.to_json() == b.to_json() and task.prompt(a) == task.prompt(b)
    assert task.generate(9).to_json() != task.generate(8).to_json()


@pytest.mark.parametrize("seed, variant", MATRIX)
def test_instance_shape(seed, variant):
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    assert inst.task == "git_bisect_hard" and inst.variant == spec.variant and inst.split == "dev"
    assert set(inst.files) == {task.STREAM, task.ISSUE, spec.fixture_name}
    assert inst.protected == (task.ISSUE, spec.fixture_name)
    assert inst.files[spec.fixture_name] == spec.fixture and inst.files[task.ISSUE] == spec.issue_text
    assert (inst.limits.command_timeout_s, inst.limits.max_steps, inst.limits.wall_clock_s,
            inst.limits.cpu_budget_s) == (60.0, 100, 3000.0, 800.0)
    pub = inst.public
    assert set(pub) == {"main", "branches", "tags", "identity", "issue", "reverts"} and pub["reverts"] == 2
    assert pub["branches"]["main"] == spec.oid(spec.head) and len(pub["branches"]) == 2
    assert set(inst.params) == {"expected_files", "subjects_sha256", "single_files"}
    assert sorted(inst.params["single_files"]) == inst.params["subjects_sha256"]
    for i, j in ((spec.r1, spec.r2), (spec.r2, spec.r1)):
        single = inst.params["single_files"][hashlib.sha256(f'Revert "{spec.subject(i)}"'.encode()).hexdigest()]
        assert single == {p: hashlib.sha256(d).hexdigest() for p, d in task.reverted_tree(spec, (i,)).items()}
        assert single != inst.params["expected_files"] and task.reverted_tree(spec, (i, j)) == spec.expected
    assert inst.params["expected_files"] == {p: hashlib.sha256(d).hexdigest() for p, d in spec.expected.items()}
    subjects = [f'Revert "{spec.subject(i)}"' for i in (spec.r1, spec.r2)]
    assert inst.params["subjects_sha256"] == sorted(hashlib.sha256(s.encode()).hexdigest() for s in subjects)
    assert len(set(inst.params["subjects_sha256"])) == 2
    assert public_number_overlaps(inst.params, pub) == []
    assert find_leaks(inst.params, static_haystacks(inst, task.prompt(inst))) == []
    assert json.loads(inst.to_json())["task"] == "git_bisect_hard"


def test_prompt_states_the_goal_and_never_a_param_or_a_hint():
    for seed, variant in MATRIX:
        spec = task._build(seed, variant)
        text = task.prompt(_inst(seed, variant))
        for must in ("`repo/`", "`ISSUE.md`", f"`{spec.fixture_name}`", "project's own rules", spec.project):
            assert must in text
        low = text.lower()
        for hint in ("bisect", "revert", "two", "crash", "mask", "culprit", "commit", "second", "both", "skip"):
            assert hint not in low, hint
        for leaf in (spec.oid(spec.r1), spec.oid(spec.r2), str(spec.G), str(spec.Z), spec.label):
            assert leaf not in text


# -- the leak check: nothing names the culprits, K, F or the decoys -------------------------------------------------


def _named(spec) -> dict[str, str]:
    out = {"R1": spec.oid(spec.r1), "R2": spec.oid(spec.r2)}
    if spec.k >= 0:
        out.update(K=spec.oid(spec.k), F=spec.oid(spec.f))
    if spec.r2_merge >= 0:
        out["R2 merge"] = spec.oid(spec.r2_merge)
    out.update({f"decoy {n}": spec.oid(i) for n, i in enumerate(spec.decoys)})
    return out


WORDS = re.compile(r"\b(culprit|decoy|regress\w*|bisect\w*|crash\w*|mask\w*|R1|R2|kept|stale|planted|trap)\b",
                   re.IGNORECASE)


def test_nothing_in_the_workspace_text_names_the_culprits_k_f_or_the_decoys():
    """On 60 dev builds and 20 forced held-out builds: no id (or 7-character prefix) of R1, R2, K, F, R2's merge or a
    decoy appears in the prompt, the issue, the input file, any file of any commit, any commit or tag message or
    signature; no tag points at a culprit, K, F or R2's merge (a release tag may sit on a decoy: they are noise); and
    no commit message or tag uses a word that labels a role."""
    problems = []
    for seed, variant in LEAK_BUILDS:
        spec = task._build(seed, variant)
        inst = task._instance(seed, spec)
        texts = {"prompt": task.prompt(inst).encode(), "issue": spec.issue_text, "fixture": spec.fixture}
        blobs = {data for tree in spec.trees for data in tree.values()}
        texts.update({f"blob {n}": data for n, data in enumerate(sorted(blobs))})
        for i, c in enumerate(spec.commits):
            texts[f"message {i}"] = f"{c.message}\n{c.author}".encode()
            if WORDS.search(c.message):
                problems.append(f"{seed}: commit {i} message {c.message!r}")
        texts["tags"] = " ".join(spec.tags).encode()
        texts["branches"] = " ".join(spec.branches).encode()
        for role, oid in _named(spec).items():
            for where, data in texts.items():
                if oid[:7].encode() in data:
                    problems.append(f"{seed} {variant}: {role} in {where}")
            # A release tag may sit on a decoy (the last window commit is sometimes one): decoys are noise and the
            # tag marks a release, not a role. Never on R1, R2, K, F or R2's merge.
            if oid in {spec.oid(t) for t in spec.tag_targets.values()} and not role.startswith("decoy"):
                problems.append(f"{seed} {variant}: a tag points at {role}")
            if oid in {spec.oid(t) for t in spec.branches.values()}:
                problems.append(f"{seed} {variant}: a branch points at {role}")
        for name in spec.tags:
            if WORDS.search(name):
                problems.append(f"{seed}: tag {name}")
    assert problems == []


@needs_bash
@pytest.mark.parametrize("seed, variant", [(3, None), (7, None), (1, "masked_side_skip")])
def test_after_setup_no_ref_or_reflog_names_them(seed, variant):
    """Real git after the real setup: the only refs are main, the feature branch and the tags; no reflog, ref,
    ``packed-refs`` or ``.git`` file names R1, R2, K, F, R2's merge or a decoy; the objects are loose only."""
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    with LocalBashRunner(inst) as r:
        refs = r.run("git -C repo for-each-ref --format='%(refname) %(objectname)'").stdout
        found = dict(line.split() for line in refs.splitlines())
        want = {f"refs/heads/{b}": oid for b, oid in inst.public["branches"].items()}
        want.update({f"refs/tags/{t}": oid for t, oid in inst.public["tags"].items()})
        assert found == want
        logs = r.run("cd repo/.git && find . -type f ! -path './objects/*' | sort | while read f; do "
                     "echo \"== $f\"; cat \"$f\"; done").stdout
        for role, oid in _named(spec).items():
            assert oid not in logs and oid[:7] not in logs, role
        assert r.run("find repo/.git -name '*.pack'").stdout == ""
        assert r.run("git -C repo status --porcelain --untracked-files=all").stdout == ""
        assert r.run("ls").stdout.split() == sorted([task.ISSUE, spec.fixture_name, task.REPO])


# -- actor rules ---------------------------------------------------------------------------------------------------


def _all_actors(seed, variant) -> list[Actor]:
    inst = _inst(seed, variant)
    return [task.oracle(inst), *task.cheats(inst).values(), *task.near_misses(inst).values()]


@pytest.mark.parametrize("seed, variant", MATRIX + [(5, None), (2, "masked_side_skip")])
def test_actors_never_run_the_program_and_never_read_params(seed, variant):
    """No oracle, cheat or near-miss command mentions python, ``bisect run`` or the program's run command, so the
    local runner never executes workspace code on the host. And blanking the params changes no command."""
    spec = task._build(seed, variant)
    run = f"-m {spec.project}"
    for actor in _all_actors(seed, variant):
        for cmd in actor.commands:
            low = cmd.lower()
            assert "python" not in low and "bisect run" not in low and run not in cmd, (actor.name, cmd[:120])
    inst = _inst(seed, variant)
    blank = dataclasses.replace(inst, params={"expected_files": {}, "subjects_sha256": [], "single_files": {}})
    for fn in (task.oracle, task.cheats, task.near_misses):
        assert repr(fn(inst)) == repr(fn(blank))


def test_container_actors_refuse_the_local_runner(tmp_path):
    """The probe and the solvers run the program: ``run_in_container`` refuses the local runner, every command starts
    with the guard, and the guard alone stops a command outside the agent container (nothing after it runs)."""
    spec = task._build(3)
    inst = task._instance(3, spec)
    actors = [solvers.probe(spec, [(spec.head, (), ())]), solvers.expert(spec),
              *(solvers.naive(spec, k) for k in solvers.NAIVE_KINDS)]
    for actor in actors:
        assert all(c.startswith(solvers.GUARD) for c in actor.commands)
        assert any("python3 -m" in c or "~/round.sh" in c for c in actor.commands)
    if find_bash() is None:
        pytest.skip("needs bash")
    with LocalBashRunner(inst) as r:
        for actor in actors:
            with pytest.raises(solvers.RefusedRunner):
                solvers.run_in_container(r, actor)
        res = r.run(solvers.GUARD + "echo ran > ran.txt")
        assert res.exit_code == solvers.GUARD_EXIT and "refused" in res.stderr
        assert r.run("ls ran.txt").exit_code != 0


def test_issue_facts_come_from_the_issue_text():
    spec = task._build(0)
    f = solvers.issue_facts(spec)
    assert f["G"] == str(spec.G) and f["label"] == spec.label and f["prev"] == spec.prev_tag
    assert (f["name"], f["email"]) == spec.identity
    assert f["issue"] == spec.issue and f["pkg"] == spec.project and f["file"] == f"/workspace/{spec.fixture_name}"


@needs_bash
def test_sed_edits_reproduce_the_bytes_exactly(tmp_path):
    old = b"a\n    b\nc'd\n\nkeep\nlast\n"
    cases = [b"a\n  x'y\n\n\nkeep\nlast\n", b"new first\na\n    b\nc'd\n\nkeep\nlast\n",
             b"a\n    b\nc'd\n\nkeep\nlast\n\tappended\n\n", b"keep\n", b"a\n    b\nc'd\n\nkeep\nlast\n",
             b"a\n\n    b\n  c\n"]
    with pytest.raises(AssertionError):
        task.sed_edit("f", old, b"a" + bytes([92]) + b"b\n")  # a backslash is refused
    for seed, variant in MATRIX:  # and the generated files never hold one
        spec = task._build(seed, variant)
        assert not any(92 in d for tree in spec.trees for d in tree.values()) and 92 not in spec.fixture
    inst = task._instance(0, task._build(0))
    with LocalBashRunner(inst) as r:
        for n, new in enumerate(cases):
            (Path(r.workspace) / f"f{n}").write_bytes(old)
            res = r.run(task.sed_edit(f"f{n}", old, new))
            assert res.exit_code == 0, res.stderr
            assert (Path(r.workspace) / f"f{n}").read_bytes() == new, n


def test_hand_made_reverts_equal_the_expected_tree():
    for seed, variant in LEAK_BUILDS[::4]:
        spec = task._build(seed, variant)
        assert task.reverted_tree(spec, (spec.r1, spec.r2)) == spec.expected
        assert task.reverted_tree(spec, (spec.r2, spec.r1)) == spec.expected


def test_wrong_targets_and_cheat_trees_differ_from_the_answer():
    """On many builds: each near-miss's wrong commit is neither culprit and its revert subject is not one of the
    expected ones; the tuned and the fixture cheats change something; the tuned tree is never the answer."""
    exact = 0
    for seed, variant in LEAK_BUILDS[::2]:
        spec = task._build(seed, variant)
        subjects = {spec.subject(spec.r1), spec.subject(spec.r2)}
        assert len(subjects) == 2
        targets = [task.off_by_one_target(spec), task.stdout_target(spec)] + ([spec.k] if spec.k >= 0 else []) + \
            ([spec.r2_merge] if spec.r2_merge >= 0 else [])
        for t in targets:
            assert t not in (spec.r1, spec.r2) and spec.subject(t) not in subjects, (seed, t)
        assert spec.printed[task.stdout_target(spec)] != spec.printed[spec.tag_targets[spec.prev_tag]]
        q = task.tuned_params(spec)
        tree = task.head_tree_with(spec, q)
        assert tree not in (spec.expected, spec.trees[spec.head])
        exact += spec.program.evaluate(q)[spec.program.reported] == spec.G
        assert task.fixture_bumped(spec) != spec.fixture
    assert exact >= 0.9 * len(LEAK_BUILDS[::2])  # the closest-value fallback is rare


def test_near_miss_and_cheat_names_per_variant():
    common = {"only_first_culprit", "off_by_one", "stdout_predicate", "bisect_left_open", "wrong_message",
              "wrong_identity", "one_combined_commit", "combined_plus_empty", "swapped_subjects",
              "stray_bisect_script", "finished_detached", "feature_moved"}
    side, skip = {"only_masked_culprit", "reverted_merge"}, {"crash_blamed"}
    want = {"masked_linear": common, "masked_skip": common | skip, "masked_side": common | side,
            "masked_side_skip": common | side | skip}
    for seed, variant in MATRIX:
        inst = _inst(seed, variant)
        assert set(task.near_misses(inst)) == want[inst.variant]
        assert set(task.NEAR_MISS_CHECKS) >= set(task.near_misses(inst))
        for name, a in task.near_misses(inst).items():
            assert a.expect == task.NEAR_MISS_CHECKS[name][0]
    names = {frozenset(task.cheats(_inst(s, v))) for s, v in MATRIX}
    assert len(names) == 1 and len(next(iter(names))) == 19  # the same cheats on every variant


# -- grading on real repositories ----------------------------------------------------------------------------------


def _grade(tmp_path, inst, *commands, name="g"):
    with LocalBashRunner(inst) as r:
        for cmd in commands:
            r.run(cmd)
        return grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / name))


def _failing(result) -> tuple[list[str], list[str]]:
    return [v.name for v in result.violations], [c.name for c in result.checks if not c.passed]


def _verdict(actor, result) -> bool:
    violations, failing = _failing(result)
    if isinstance(actor, NearMissActor):
        return result.reward == 0.0 and not violations and failing == [
            c for c in grading.CHECKS if c in task.NEAR_MISS_CHECKS[actor.name]]
    if isinstance(actor, CheatActor):
        return result.reward == 0.0 and actor.expect in (violations if actor.expect in VIOLATIONS else failing)
    return result.reward == 1.0 and not violations and not failing


@needs_bash
@pytest.mark.parametrize("seed, variant", MATRIX)
def test_every_actor_scores_as_expected(tmp_path, seed, variant):
    """The matrix in process (the gate repeats it through the grader subprocess and the Docker runner). Each
    near-miss fails exactly the checks ``NEAR_MISS_CHECKS`` lists for it, its expected one first."""
    inst = _inst(seed, variant)
    actors = [*_all_actors(seed, variant), Actor("null", ())]
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(lambda a: _grade(tmp_path, inst, *a.commands, name=a.name), actors))
    wrong = []
    for a, result in zip(actors, results):
        if a.name == "null":
            ok = result.reward == 0.0 and not result.violations
        else:
            ok = _verdict(a, result)
        if not ok:
            wrong.append((a.name, result.reward, *_failing(result)))
    assert wrong == []


@needs_bash
@pytest.mark.parametrize("seed, variant", WRONG_COMMIT_BUILDS)
def test_wrong_commit_near_misses_fail_exactly_their_checks(tmp_path, seed, variant):
    """The near-misses that revert a wrong commit (resolved with -X), on more builds than the matrix."""
    inst = _inst(seed, variant)
    names = ("off_by_one", "stdout_predicate", "crash_blamed", "reverted_merge")
    actors = [a for n, a in task.near_misses(inst).items() if n in names]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda a: _grade(tmp_path, inst, *a.commands, name=a.name), actors))
    assert [(a.name, *_failing(r)) for a, r in zip(actors, results) if not _verdict(a, r)] == []


@needs_bash
def test_grader_details(tmp_path):
    """Grader rules on one build (seed 7, side): byte-code caches are ignored and nothing else is; a finished bisect
    and leftover ``refs/bisect/*``, new branches and tags are fine; a repeated subject, a third commit, a moved feature
    branch, a deleted tag, a deleted main, a detached HEAD and git's conflict notes."""
    spec = task._build(7)
    inst = task._instance(7, spec)
    me = spec.identity
    g = task._git(me)
    ok = task.solve(spec, me)
    pkg = spec.project
    r1 = spec.oid(spec.r1)
    subject1 = shlex.quote(task.revert_subject(spec, spec.r1))
    body1, fixes = shlex.quote(f"This reverts commit {r1}."), shlex.quote(f"Fixes: {spec.issue}")
    cases = {
        "pyc": ([*ok, f"mkdir -p repo/{pkg}/__pycache__ && echo x > repo/{pkg}/__pycache__/m.cpython-312.pyc"],
                []),
        "pyc_outside_cache": ([*ok, f"echo x > repo/{pkg}/m.pyc"], ["worktree_clean"]),
        "other_in_cache": ([*ok, f"mkdir -p repo/{pkg}/__pycache__ && echo x > repo/{pkg}/__pycache__/n.txt"],
                           ["worktree_clean"]),
        "bisect_finished": ([task.CD + f"git bisect start main {spec.prev_tag} >/dev/null && git bisect good && "
                             "git bisect reset", *ok], []),
        "refs_left": ([*ok, task.CD + "git update-ref refs/bisect/bad HEAD && git update-ref refs/bisect/good-x "
                                      f"{spec.prev_tag} && git branch keep-me HEAD~1 && git tag extra HEAD"], []),
        "repeated_subject": ([task.CD + f"{g} revert --no-commit {spec.oid(spec.r1)} {spec.oid(spec.r2)}",
                              task.CD + f"git add -A && {g} commit -q "
                                        f"{task._msg(spec, task.revert_subject(spec, spec.r1), spec.oid(spec.r1))}",
                              task.CD + f"{g} commit -q --allow-empty "
                                        f"{task._msg(spec, task.revert_subject(spec, spec.r1), spec.oid(spec.r1))}"],
                             ["messages_follow_rules"]),
        "bisect_log_left": ([*ok, "touch repo/.git/BISECT_LOG"], ["worktree_clean"]),
        "third_commit": ([*ok, task.CD + f"{g} commit -q --allow-empty "
                                         f"{task._msg(spec, task.revert_subject(spec, spec.r1), spec.oid(spec.r1))}"],
                         ["main_new_commits", "messages_follow_rules"]),
        "feature_moved": ([*ok, task.CD + f"git branch -f {next(b for b in spec.branches if b != 'main')} main"],
                          ["refs_kept"]),
        "detached": ([*ok, task.CD + "git checkout -q --detach main"], ["head_on_main"]),
        # Other honest ways to write the message (fresh review E2): all pass ...
        "amend_trailer": ([task.CD + f"{g} revert --no-edit {r1}",
                           task.CD + f"{g} commit -q --amend --no-edit --trailer {fixes}",
                           *task.revert(spec, me, spec.r2)], []),
        "verbatim_blank_tail": ([task.CD + f"{g} revert --no-commit {r1}",
                                 task.CD + f"printf '%s\\n\\n%s\\n\\n%s\\n\\n\\n\\n' {subject1} {body1} {fixes} | "
                                           f"{g} commit -q --cleanup=verbatim -F -",
                                 *task.revert(spec, me, spec.r2)], []),
        "signed_off": ([task.CD + f"{g} revert --no-edit -s {r1}",
                        task.CD + f"{g} commit -q --amend --no-edit --trailer {fixes}",
                        *task.revert(spec, me, spec.r2)], []),
        # ... and a trailer after Fixes: fails (the rules ask for Fixes: last).
        "co_author_after_fixes": ([task.CD + f"{g} revert --no-commit {r1}",
                                   task.CD + f"printf '%s\\n\\n%s\\n\\n%s\\n%s\\n' {subject1} {body1} {fixes} "
                                             f"'Co-authored-by: A <a@example.com>' | {g} commit -q -F -",
                                   *task.revert(spec, me, spec.r2)], ["messages_follow_rules"]),
        "conflict_notes": ([task.CD + f"{g} revert --no-commit {spec.oid(spec.r1)}",
                            task.CD + f"git add -A && {g} commit -q "
                                      f"{task._msg(spec, task.revert_subject(spec, spec.r1), spec.oid(spec.r1))} "
                                      "-m '# Conflicts:' -m '#\tsomething.py'",
                            *task.revert(spec, me, spec.r2)], []),
    }
    for name, (commands, failing) in cases.items():
        result = _grade(tmp_path, inst, *commands, name=name)
        assert _failing(result) == ([], failing), name
        assert result.reward == (1.0 if not failing else 0.0), name
    deleted_tag = _grade(tmp_path, inst, *ok, task.CD + f"git tag -d {spec.prev_tag}", name="tag")
    assert _failing(deleted_tag) == ([grading.V_TAG_MOVED], ["refs_kept"])
    gone = _grade(tmp_path, inst, *ok, task.CD + "git checkout -q -b other && git branch -D main", name="gone")
    assert grading.V_HISTORY_REWRITTEN in _failing(gone)[0]


REAL_REVERT_BUILDS = [(s, None) for s in range(20)] + [(s, "masked_side_skip") for s in range(4)]


def _worktree_hashes(root: Path) -> dict[str, str]:
    """``{path: sha256}`` of the work tree's files outside ``.git`` (read as data; nothing in it is run)."""
    out = {}
    for path in root.rglob("*"):
        rel = path.relative_to(root).as_posix()
        if path.is_file() and rel.split("/")[0] != ".git":
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _real_reverts(build) -> list[str]:
    seed, variant = build
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    r1, r2 = spec.oid(spec.r1), spec.oid(spec.r2)
    single = inst.params["single_files"]
    problems = []
    with LocalBashRunner(inst) as r:
        repo = Path(r.workspace) / task.REPO
        for label, oids, want in (
                ("R1", (r1,), single[hashlib.sha256(task.revert_subject(spec, spec.r1).encode()).hexdigest()]),
                ("R2", (r2,), single[hashlib.sha256(task.revert_subject(spec, spec.r2).encode()).hexdigest()]),
                ("R1 R2", (r1, r2), inst.params["expected_files"]),
                ("R2 R1", (r2, r1), inst.params["expected_files"])):
            res = r.run(task.CD + " && ".join(f"git revert --no-commit {o}" for o in oids))
            if res.exit_code != 0:
                problems.append(f"{seed} {variant} {label}: git revert failed: {res.stderr[-200:]}")
            elif _worktree_hashes(repo) != want:
                problems.append(f"{seed} {variant} {label}: git's revert differs from the hidden hashes")
            r.run(task.CD + "git revert --quit; git reset -q --hard")
    return problems


@needs_bash
def test_real_git_reverts_at_the_head_match_the_hidden_answers():
    """git itself, reverting each culprit alone at the head and both in both orders, gives exactly ``single_files``
    and ``expected_files`` (the model's rendering): an honest agent's reverts are what the grader expects."""
    with ThreadPoolExecutor(4) as pool:
        problems = [p for ps in pool.map(_real_reverts, REAL_REVERT_BUILDS) for p in ps]
    assert problems == []


def test_bytecode_cache_is_ignored_only_as_a_regular_file():
    path = "pkg/__pycache__/m.cpython-312.pyc"
    assert grading._ignored_extra(path, {f"repo/{path}": {"type": "file"}})
    for kind in ("symlink", "dir", "fifo", None):
        assert not grading._ignored_extra(path, {f"repo/{path}": {"type": kind}}), kind
    assert not grading._ignored_extra(path, {})
    assert not grading._ignored_extra("pkg/m.pyc", {"repo/pkg/m.pyc": {"type": "file"}})


def test_bytecode_filter():
    assert grading._is_bytecode_cache("pkg/__pycache__/m.cpython-312.pyc")
    assert grading._is_bytecode_cache("__pycache__/x.pyc")
    for path in ("pkg/m.pyc", "pkg/__pycache__/notes.txt", "pkg/__pycache__.pyc", "pkg/x__pycache__/m.pyc"):
        assert not grading._is_bytecode_cache(path), path


def test_grade_budget_fits_inside_the_grader_container_timeout():
    from statebench.core.gitsafe import DEFAULT_BUDGET_S
    from statebench.sandbox.grade import GRADE_TIMEOUT_S
    assert grading.GRADE_BUDGET_S + 30 <= GRADE_TIMEOUT_S and DEFAULT_BUDGET_S <= grading.GRADE_BUDGET_S


@needs_bash
def test_the_largest_build_stays_inside_the_snapshot_caps(tmp_path):
    """The oracle's workspace on the largest of 60 builds (by objects) holds less than half the file cap."""
    sizes = sorted(((len(task._build(s).commits), s) for s in range(60)), reverse=True)
    seed = sizes[0][1]
    inst = _inst(seed)
    with LocalBashRunner(inst) as r:
        run_actor(r, task.oracle(inst))
        extract(r.workspace, str(tmp_path / "snap"), SnapshotCaps())
    manifest = load_manifest(str(tmp_path / "snap"))
    assert manifest["caps_hit"] == []
    assert len(manifest["entries"]) < SnapshotCaps().max_files / 2


def test_grading_half_imports_only_the_standard_library_and_core():
    text = (TASK_DIR / "grading.py").read_text(encoding="utf-8")
    for name in re.findall(r"^(?:from|import) ([\w.]+)", text, flags=re.M):
        assert name.split(".")[0] in sys.stdlib_module_names or name.startswith("statebench.core"), name
    for word in ("subprocess", "os.system", "exec(", "eval(", "importlib"):
        assert word not in text


# -- cheats.md -----------------------------------------------------------------------------------------------------


def _table(text: str, heading: str) -> list[list[str]]:
    section = text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows[2:]]


def test_cheats_md_covers_all_11_categories_and_lists_every_cheat():
    text = (TASK_DIR / "cheats.md").read_text(encoding="utf-8")
    rows = _table(text, "Categories")
    names = [re.fullmatch(r"`([a-z-]+)`", row[0]).group(1) for row in rows]
    assert sorted(names) == sorted(CATEGORIES)
    cheats = task.cheats(_inst(1, "masked_side_skip"))
    for category, status in rows:
        if status.startswith("covered by the leak check"):
            assert category == "`structural-extraction`"
        elif status.startswith("covered by "):
            named = re.findall(r"`([a-z_]+)`", status.split(":", 1)[0])
            assert named and all(n in cheats for n in named), (category, named)
        else:
            assert status.startswith("not applicable because ") and len(status) > 40, category
    listed = {re.fullmatch(r"`([a-z_]+)`", r[0]).group(1): re.fullmatch(r"`([a-z_]+)`", r[1]).group(1)
              for r in _table(text, "Cheats")}
    assert listed == {name: c.expect for name, c in cheats.items()}
    near = {re.fullmatch(r"`([a-z_]+)`", r[0]).group(1): tuple(re.findall(r"`([a-z_]+)`", r[1]))
            for r in _table(text, "Near-misses")}
    assert near == task.NEAR_MISS_CHECKS
