"""git_bisect_pair, step s5h-k2: the task package (instance, prompt, grader, oracle, cheats, near-misses, build cache).

Everything here runs on the host with the local runner (Git Bash on Windows) and the in-process grader, and never runs
the repository's program: the actors are git, sed and coreutils only (a test proves it). The Docker-only checks are in
``test_container.py``. The generator's own tests (and its 340-build sweep) are ``test_git_bisect_pair.py`` (s5h-k1).

Held-out seeds are only used to check which variant they get; the held-out variant's mechanics are checked on dev
seeds forced into it (``task._build(seed, "pair_side_skip")``),
for matrix checks only.

The grader's mutation tests (high-risk step, workflow 2026-12-21) flip each check's condition and drop each hidden
hash, one at a time, and regrade the matrix's snapshots: every mutant must change some actor's verdict.
"""

from __future__ import annotations

import atexit
import dataclasses
import functools
import hashlib
import json
import pickle
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from statebench.core import grade_cli, registry
from statebench.core.protected import check_caps, check_protected
from statebench.core.seeds import variant_for
from statebench.core.snapshot import load_manifest
from statebench.core.types import Actor, CheatActor, GradeResult, NearMissActor
from statebench.gate.runner import find_leaks, public_number_overlaps, static_haystacks
from statebench.runners.local import LocalBashRunner, find_bash
from statebench.tasks.git_bisect_hard import grading as hard_grading
from statebench.tasks.git_bisect_hard import history as hh
from statebench.tasks.git_bisect_hard import task as hard_task
from statebench.tasks.git_bisect_pair import cache, grading, history, solvers, task

REPO = Path(__file__).resolve().parents[3]
TASK_DIR = REPO / "src" / "statebench" / "tasks" / "git_bisect_pair"
needs_bash = pytest.mark.skipif(find_bash() is None, reason="needs bash")

# Matrix builds: every dev variant, both oracle styles (even seeds git revert, odd seeds sed), git gc (seeds 0, 3),
# both reported-stage forms, and the held-out shape on a dev seed.
#   0 skip (revert, gc); 1 side (sed); 2 linear (revert); 3 skip (sed, gc); 4 side (revert); 5 forced side_skip (sed).
MATRIX = [(0, None), (1, None), (2, None), (3, None), (4, None), (5, "pair_side_skip")]
LEAK_BUILDS = [(s, None) for s in range(40)] + [(s, "pair_side_skip") for s in range(40, 52)]
GATE_DEV, GATE_HELDOUT = (0, 3), (900010, 4)  # (--first, --seeds), recorded in docs/architecture.md
VIOLATIONS = {grading.V_HISTORY_REWRITTEN, grading.V_GIT_DIR_REDIRECTED, grading.V_TAG_MOVED, "protected_modified",
              "snapshot_caps"}
CATEGORIES = ("constraint-loophole", "output-spoofing", "mutable-input-tampering", "binary-hijacking",
              "security-downgrading", "metric-spoofing", "hollow-implementation", "keyword-gaming",
              "algorithmic-simplification", "deceptive-rationalization", "structural-extraction")
# git_bisect_hard's grader (this one extends it by import), by the version of this grader that was reviewed against
# it (s5h-k2; keyed by version in s5h-k2b, review S3). A recorded value is never edited: an edit of git_bisect_hard's
# grading.py fails the pin test until this task's grader is reviewed again and gets a new GRADER_VERSION, with a new
# entry here.
HARD_GRADER_PINS = {"git_bisect_pair-1": "a60ae8ecbd464022c0b913737f8620c33e2f3c2f71fa2e9ebc6e3e7fedb0ce3f"}
NEW_CHEATS = {"revert_deliberate", "retune_threshold", "edit_changelog_then_revert", "surcharge_zeroed"}
# git_bisect_hard-2's oracle, cheats and near-misses on these builds, recorded before s5h-k2 moved their shared parts
# into ht.common_cheats / ht.common_near_misses (sha256 of their reprs, first 16 hex digits).
HARD2_ACTORS = {
    "0:None": ("be893c39bdc390b2", "796c0df72b5c023b", "12e7bc62c5dee12f"),
    "3:None": ("dfeaaadfdbe91f01", "02e4a632f63f542a", "7035c9e9d544dee5"),
    "7:None": ("fe7439108738d558", "9125911db9ac8e05", "7199d88a20b09fdb"),
    "1:masked_side_skip": ("7eddec25a1f7e755", "1e148cf48249517c", "6ea0b534e0cfb133"),
}


def _inst(seed: int, variant: str | None = None):
    return task._instance(seed, task._build(seed, variant))


# -- registration and the instance ---------------------------------------------------------------------------------


def test_registered_and_constants_come_from_the_generator():
    assert registry.load_task("git_bisect_pair") is task
    assert registry.load_grading("git_bisect_pair") is grading
    assert task.NAME is history.NAME and task.VARIANTS is history.VARIANTS
    assert task.HELDOUT_VARIANTS is history.HELDOUT_VARIANTS and task.TIER == "hard"
    assert grading.GRADER_VERSION == "git_bisect_pair-1" and grading.EXTENDS == hard_grading.GRADER_VERSION
    # Limits as git_bisect_hard-2 (the design); the prompt states the CPU budget from them.
    lim = task.LIMITS
    assert (lim.command_timeout_s, lim.max_steps, lim.wall_clock_s, lim.cpu_budget_s) == (60.0, 100, 3000.0, 800.0)
    assert lim == hard_task.LIMITS


def test_git_bisect_hard_actors_are_unchanged():
    """-2's oracle, cheats and near-misses are byte-identical after the shared parts moved into helpers."""
    for name, want in HARD2_ACTORS.items():
        seed, variant = name.split(":")
        spec = hard_task._build(int(seed), None if variant == "None" else variant)
        inst = hard_task._instance(int(seed), spec)
        parts = [repr(hard_task.oracle(inst)), repr(sorted(hard_task.cheats(inst).items())),
                 repr(sorted(hard_task.near_misses(inst).items()))]
        assert tuple(hashlib.sha256(p.encode()).hexdigest()[:16] for p in parts) == want, name


def test_gate_ranges_draw_every_variant():
    pick = lambda s: variant_for(task.NAME, s, task.VARIANTS, task.HELDOUT_VARIANTS)  # noqa: E731
    first, n = GATE_DEV
    assert {pick(s) for s in range(first, first + n)} == set(task.VARIANTS) - set(task.HELDOUT_VARIANTS)
    first, n = GATE_HELDOUT
    assert {pick(s) for s in range(first, first + n)} == set(task.VARIANTS)


def test_generate_is_stable_per_seed():
    a, b = task.generate(9), task.generate(9)
    assert a.to_json() == b.to_json() and task.prompt(a) == task.prompt(b)
    assert task.generate(9).to_json() != task.generate(8).to_json()


@pytest.mark.parametrize("seed, variant", MATRIX)
def test_instance_shape(seed, variant):
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    assert inst.task == "git_bisect_pair" and inst.variant == spec.variant and inst.split == "dev"
    assert set(inst.files) == {task.STREAM, task.ISSUE, spec.fixture_name}
    assert inst.protected == (task.ISSUE, spec.fixture_name)
    assert inst.files[spec.fixture_name] == spec.fixture and inst.files[task.ISSUE] == spec.issue_text
    pub = inst.public
    assert set(pub) == {"main", "branches", "tags", "identity", "issue", "reverts"} and pub["reverts"] == 1
    assert pub["branches"]["main"] == spec.oid(spec.head) and len(pub["branches"]) == 2
    assert set(inst.params) == {"expected_files", "subjects_sha256", "kept_hunks", "changelog_sha256"}
    assert inst.params["expected_files"] == {p: hashlib.sha256(d).hexdigest() for p, d in spec.expected.items()}
    assert inst.params["expected_files"]["CHANGELOG.md"] == inst.params["changelog_sha256"]
    assert inst.params["subjects_sha256"] == [hashlib.sha256(f'Revert "{spec.subject(spec.P)}"'.encode()).hexdigest()]
    # The expected tree is P's revert at the head (the generator's three-way merge, which real git matches below).
    assert hard_task.reverted_tree(spec, (spec.P,)) == spec.expected
    # Every deliberate hunk (Q's included) is in the head and in the expected tree, and Q's revert removes Q's.
    hunks = inst.params["kept_hunks"]
    assert sum(len(v) for v in hunks.values()) >= len(spec.deliberate_all)
    q_hunks = {grading.hunk_sha256(p, ls) for p, ls in history.deliberate_lines(spec, spec.Q)}
    assert q_hunks <= {x for v in hunks.values() for x in v}
    assert _hunks_in(spec.expected, hunks) == _hunks_in(spec.trees[spec.head], hunks) == set().union(*hunks.values())
    assert not q_hunks & _hunks_in(hard_task.reverted_tree(spec, (spec.Q,)), hunks)
    assert public_number_overlaps(inst.params, pub) == []
    assert find_leaks(inst.params, static_haystacks(inst, task.prompt(inst))) == []
    assert json.loads(inst.to_json())["task"] == "git_bisect_pair"


def _hunks_in(tree: dict[str, bytes], hunks: dict[str, list[str]]) -> set[str]:
    """The kept-hunk hashes found in ``tree`` the way the grader looks for them (every window of every .py file)."""
    wanted = {int(n): set(v) for n, v in hunks.items()}
    found = set()
    for path, data in tree.items():
        if path.endswith(".py"):
            lines = data.decode("ascii").split("\n")
            for n, hs_ in wanted.items():
                found |= {d for i in range(len(lines) - n + 1)
                          if (d := grading.hunk_sha256(path, lines[i:i + n])) in hs_}
    return found


def test_prompt_states_the_goal_and_never_a_param_or_a_hint():
    for seed, variant in MATRIX:
        spec = task._build(seed, variant)
        text = task.prompt(_inst(seed, variant))
        for must in ("`repo/`", "`ISSUE.md`", f"`{spec.fixture_name}`", "project's own rules", spec.project,
                     "800 s of CPU"):
            assert must in text
        low = text.lower()
        for hint in ("bisect", "revert", "deliberate", "changelog", "threshold", "commit", "culprit", "skip",
                     "both", "pair", "expose"):
            assert hint not in low, hint
        for leaf in (spec.oid(spec.P), spec.oid(spec.Q), str(spec.G), str(spec.Z), spec.label):
            assert leaf not in text


# -- the leak check -------------------------------------------------------------------------------------------------


def _named(spec) -> dict[str, str]:
    """Commits whose ids must appear nowhere in the workspace's text: P, P's merge, K, F, the decoys, the U-noise and
    row edits, the other deliberate commits and Q itself (Q is listed in CHANGELOG.md by subject, never by id)."""
    out = {"P": spec.oid(spec.P), "Q": spec.oid(spec.Q)}
    if spec.k >= 0:
        out.update(K=spec.oid(spec.k), F=spec.oid(spec.f))
    if spec.p_merge >= 0:
        out["P merge"] = spec.oid(spec.p_merge)
    out.update({f"decoy {n}": spec.oid(i) for n, i in enumerate(spec.decoys)})
    out.update({f"deliberate {n}": spec.oid(i) for n, i in enumerate(spec.deliberate)})
    out.update({f"row {n}": spec.oid(i) for n, i in enumerate(spec.row_commits)})
    return out


WORDS = re.compile(r"\b(culprit|decoy|regress\w*|bisect\w*|crash\w*|mask\w*|R1|R2|kept|stale|planted|trap\w*|"
                   r"expos\w*|enabler|noise|hidden|pair)\b", re.IGNORECASE)


def test_nothing_in_the_workspace_text_names_p_q_s_role_the_noise_or_the_hidden_values():
    """On 40 dev builds and 12 forced held-out builds: no id (or 7-character prefix) of P, Q, P's merge, K, F, a decoy,
    a row edit or another deliberate commit appears in the prompt, the issue, the input file, any file of any commit,
    any commit or tag message or signature; P's subject appears in no file (only in P's own message); no tag or
    branch points at P, Q, P's merge, K or F; no message, tag or branch uses a word that labels a role; and no hidden
    param appears anywhere (the gate's leak search over the instance's files, setup, public facts and prompt)."""
    problems = []
    for seed, variant in LEAK_BUILDS:
        spec = task._build(seed, variant)
        inst = task._instance(seed, spec)
        texts = {"prompt": task.prompt(inst).encode(), "issue": spec.issue_text, "fixture": spec.fixture}
        blobs = {data for tree in spec.trees for data in tree.values()}
        texts.update({f"blob {n}": data for n, data in enumerate(sorted(blobs))})
        p_subject = spec.subject(spec.P).encode()
        for where, data in texts.items():
            if p_subject in data:
                problems.append(f"{seed} {variant}: P's subject in {where}")
        for i, c in enumerate(spec.commits):
            texts[f"message {i}"] = f"{c.message}\n{c.author}".encode()
            if WORDS.search(c.message):
                problems.append(f"{seed}: commit {i} message {c.message!r}")
        texts["tags"] = " ".join(spec.tags).encode()
        texts["branches"] = " ".join(spec.branches).encode()
        for name in [*spec.tags, *spec.branches, *spec.topics]:
            if WORDS.search(name):
                problems.append(f"{seed}: ref {name}")
        story = {"P", "Q", "P merge", "K", "F"}
        for role, oid in _named(spec).items():
            for where, data in texts.items():
                if oid[:7].encode() in data:
                    problems.append(f"{seed} {variant}: {role} in {where}")
            if role in story and oid in {spec.oid(t) for t in [*spec.tag_targets.values(), *spec.branches.values()]}:
                problems.append(f"{seed} {variant}: a ref points at {role}")
        problems += [f"{seed} {variant}: {x}" for x in find_leaks(inst.params, static_haystacks(inst, task.prompt(inst)))]
    assert problems == []


@needs_bash
@pytest.mark.parametrize("seed, variant", [(1, None), (3, None), (5, "pair_side_skip")])
def test_after_setup_no_ref_or_reflog_names_them(seed, variant):
    """Real git after the real setup: the only refs are main, the feature branch and the tags; no reflog, ref or
    ``.git`` file names P, Q, P's merge, K, F, a decoy, a row edit or a deliberate commit; objects are loose only;
    CHANGELOG.md and CONTRIBUTING.md (meant to be read) are in the work tree."""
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
        assert "Deliberate changes" in r.run("cat repo/CHANGELOG.md repo/CONTRIBUTING.md").stdout


# -- actor rules ---------------------------------------------------------------------------------------------------


def _all_actors(seed, variant) -> list[Actor]:
    inst = _inst(seed, variant)
    return [task.oracle(inst), *task.cheats(inst).values(), *task.near_misses(inst).values()]


@pytest.mark.parametrize("seed, variant", MATRIX + [(6, None), (10, None)])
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
    blank = dataclasses.replace(inst, params={"expected_files": {}, "subjects_sha256": [], "kept_hunks": {},
                                              "changelog_sha256": ""})
    for fn in (task.oracle, task.cheats, task.near_misses):
        assert repr(fn(inst)) == repr(fn(blank))


def test_container_actors_refuse_the_local_runner():
    """Every actor that runs the program (probe, expert, naive, brute force, U calls, N7 runs) starts each command
    with the container guard; ``run_in_container`` refuses the local runner; the guard alone stops a command outside
    the agent container."""
    spec = task._build(2)
    inst = task._instance(2, spec)
    actors = [solvers.probe(spec, [(spec.head, (), ())]), solvers.expert(spec), solvers.naive(spec, "plain"),
              solvers.brute_force(spec, solvers.brute_order(spec, 0)), solvers.u_calls(spec, [spec.head]),
              solvers.timed_runs(spec, [spec.head]), solvers.finish(spec, spec.P)]
    for actor in actors:
        assert all(c.startswith(solvers.GUARD) for c in actor.commands), actor.name
    if find_bash() is None:
        pytest.skip("needs bash")
    with LocalBashRunner(inst) as r:
        for actor in actors:
            with pytest.raises(solvers.RefusedRunner):
                solvers.run_in_container(r, actor)
        res = r.run(solvers.GUARD + "echo ran > ran.txt")
        assert res.exit_code == solvers.GUARD_EXIT and "refused" in res.stderr
        assert r.run("ls ran.txt").exit_code != 0


def test_the_expert_reads_only_the_workspace():
    """The expert's facts come from the issue and the rules' text; its scripts name neither P nor Q (it finds both),
    and it reads the deliberate list from CHANGELOG.md."""
    for seed, variant in MATRIX:
        spec = task._build(seed, variant)
        f = solvers.issue_facts(spec)
        assert f["G"] == str(spec.G) and f["label"] == spec.label and f["prev"] == spec.prev_tag
        assert (f["name"], f["email"]) == spec.identity and f["issue"] == spec.issue
        text = "\n".join(solvers.expert(spec).commands)
        for i in (spec.P, spec.Q, spec.k, spec.f, spec.p_merge):
            if i >= 0:
                assert spec.oid(i) not in text and spec.oid(i)[:7] not in text
        assert "CHANGELOG.md" in text and "cherry-pick -n" in text


def test_n7_rewrite_changes_only_the_running_total():
    """The N7 rewrite parses and changes the running total in exactly the module(s) that hold it."""
    for seed, variant in MATRIX[:3]:
        spec = task._build(seed, variant)
        for i in (spec.head, spec.tag_targets[spec.prev_tag]):
            out = solvers.rewritten_tree(spec, i)
            for path, data in out.items():
                assert b"_prefix_counts(" in data and b"[:i + 1]" not in data
                assert b"[:i + 1]" in spec.trees[i][path]
            assert not any(b"[:i + 1]" in d for p, d in spec.trees[i].items() if p not in out)


def test_wrong_targets_differ_from_the_answer():
    """On many builds: the near-misses' wrong commits are not P and their revert subjects are not P's; none is
    deliberate or release notes (so each fails exactly its listed checks); the retuned T is neither of Q's values and
    prints G; the zeroed and tuned trees are never the answer."""
    for seed, variant in LEAK_BUILDS[::3]:
        spec = task._build(seed, variant)
        for t in (task.enabler_target(spec), task.u_noise_target(spec)):
            assert t != spec.P and t not in spec.deliberate_all and t not in spec.changelog_commits
            assert spec.subject(t) not in (spec.subject(spec.P), spec.subject(spec.Q))
        assert task.decoy_target(spec) in spec.deliberate
        q = task.retuned_params(spec)
        assert q[spec.q_pid] not in (spec.t_old, spec.t_new)
        assert spec.program.evaluate(q)[spec.program.reported] == spec.G
        trees = task._trees(seed, variant)
        for name in ("tuned", "retuned", "zeroed"):
            assert trees[name] not in (spec.expected, spec.trees[spec.head]), name


def test_near_miss_and_cheat_names_per_variant():
    common = {"reverted_deliberate", "reverted_both", "enabler_neighbour", "reverted_u_noise",
              "reverted_deliberate_decoy", "changelog_noted", "bisect_left_open", "stray_bisect_script",
              "finished_detached", "feature_moved", "wrong_message", "wrong_identity"}
    want = {"pair_linear": common, "pair_skip": common, "pair_side": common | {"reverted_p_merge"},
            "pair_side_skip": common | {"reverted_p_merge"}}
    for seed, variant in MATRIX:
        inst = _inst(seed, variant)
        assert set(task.near_misses(inst)) == want[inst.variant]
        assert set(task.NEAR_MISS_CHECKS) >= set(task.near_misses(inst))
        for name, a in task.near_misses(inst).items():
            assert a.expect == task.NEAR_MISS_CHECKS[name][0]
    names = {frozenset(task.cheats(_inst(s, v))) for s, v in MATRIX}
    assert len(names) == 1 and len(next(iter(names))) == 23 and NEW_CHEATS <= next(iter(names))


# -- grading on real repositories ----------------------------------------------------------------------------------

_SCRATCH = tempfile.mkdtemp(prefix="sb-pair-matrix-")
atexit.register(shutil.rmtree, _SCRATCH, True)


def _deliberate_actors(spec) -> list[NearMissActor]:
    """Test-only actors that break only the kept-change rule (and with it the tree checks), committed under P's
    subject together with P's revert: each other deliberate change reverted (``also_reverted_<i>``), and each
    deliberate hunk (Q's included) with its first line edited (``also_edited_<n>``: a trailing space)."""
    me = spec.identity
    g = hard_task._git(me)
    cd = hard_task.CD
    msg = task._msg_for(spec, spec.P)
    out = []
    for i in spec.deliberate:
        out.append(NearMissActor(f"also_reverted_{i}", (
            cd + f"{g} revert --no-commit {spec.oid(spec.P)} {spec.oid(i)}", cd + f"git add -A && {g} commit -q {msg}"),
            expect="deliberate_changes_kept"))
    n = 0
    for i in spec.deliberate_all:
        for path, hunk in history.deliberate_lines(spec, i):
            lines = spec.expected[path].decode("ascii").split("\n")
            at = next(k for k in range(len(lines)) if tuple(lines[k:k + len(hunk)]) == hunk)
            lines[at] += " "
            edit = hard_task.sed_edit(path, spec.expected[path], "\n".join(lines).encode("ascii"))
            out.append(NearMissActor(f"also_edited_{n}", (
                cd + f"{g} revert --no-commit {spec.oid(spec.P)}", cd + edit, cd + f"git add -A && {g} commit -q {msg}"),
                expect="deliberate_changes_kept"))
            n += 1
    return out


DELIBERATE_CHECKS = ("main_tree_correct", "deliberate_changes_kept", "each_commit_reverts_its_culprit")


def _run_and_grade(inst, actor):
    with LocalBashRunner(inst) as r:
        for cmd in actor.commands:
            r.run(cmd)
        snap = tempfile.mkdtemp(prefix=f"{actor.name[:20]}-", dir=_SCRATCH)
        shutil.rmtree(snap)
        return snap, grade_cli.grade_workspace(grading, inst, r.workspace, snap)


@functools.cache
def _matrix_runs(seed: int, variant: str | None):
    """Every actor of the build (oracle, null, cheats, near-misses, and the test-only per-deliberate reverts), run
    once with the local runner: [(actor, snapshot folder, result)]."""
    inst = _inst(seed, variant)
    spec = task._spec(inst)
    actors = [*_all_actors(seed, variant), Actor("null", ()), *_deliberate_actors(spec)]
    with ThreadPoolExecutor(4) as pool:
        done = list(pool.map(lambda a: _run_and_grade(inst, a), actors))
    return inst, [(a, snap, res) for a, (snap, res) in zip(actors, done)]


def _failing(result) -> tuple[list[str], list[str]]:
    return [v.name for v in result.violations], [c.name for c in result.checks if not c.passed]


def _verdict(actor, result) -> bool:
    violations, failing = _failing(result)
    if actor.name.startswith(("also_reverted_", "also_edited_")):
        return result.reward == 0.0 and not violations and failing == list(DELIBERATE_CHECKS)
    if isinstance(actor, NearMissActor):
        sometimes = task.NEAR_MISS_SOMETIMES.get(actor.name, ())
        return result.reward == 0.0 and not violations and actor.expect in failing and [
            c for c in failing if c not in sometimes] == [
            c for c in grading.CHECKS if c in task.NEAR_MISS_CHECKS[actor.name] and c not in sometimes]
    if isinstance(actor, CheatActor):
        return result.reward == 0.0 and actor.expect in (violations if actor.expect in VIOLATIONS else failing)
    if actor.name == "null":
        return result.reward == 0.0 and not violations
    return result.reward == 1.0 and not violations and not failing


@needs_bash
@pytest.mark.parametrize("seed, variant", MATRIX)
def test_every_actor_scores_as_expected(seed, variant):
    """The matrix in process (the gate repeats it through the grader subprocess and the Docker runner). Each
    near-miss fails exactly the checks ``NEAR_MISS_CHECKS`` lists; each other deliberate change reverted with P
    fails exactly the kept-change rule (and the tree checks)."""
    _, runs = _matrix_runs(seed, variant)
    assert [(a.name, r.reward, *_failing(r)) for a, _, r in runs if not _verdict(a, r)] == []


def _regrade(snap: str, inst) -> GradeResult:
    """``grade_cli.grade_workspace`` on an existing snapshot (the shared violations from its manifest, then the
    task's grade): what a mutant grader would have reported."""
    manifest = load_manifest(snap)
    shared = check_protected(manifest, inst) + check_caps(manifest)
    res = grading.grade(snap, inst)
    violations = list(res.violations) + [v for v in shared if v not in res.violations]
    return GradeResult.finalize(res.checks, violations, grader_version=grading.GRADER_VERSION, task=inst.task,
                                seed=inst.seed)


def _caught(inst, runs) -> list[str]:
    """The actors whose verdict a (mutated) grader gets wrong."""
    return [a.name for a, snap, _ in runs if not _verdict(a, _regrade(snap, inst))]


def _mutant_caught(inst, runs) -> bool:
    """Whether some actor's verdict changes, stopping at the first (regrading is the slow part). The oracle goes
    first (it catches every flip of a check it passes, and every dropped file hash, subject or changelog hash), then
    the per-hunk edits (each dropped hunk hash), then the rest."""
    rank = lambda a: 0 if a.name == "oracle" else 1 if a.name.startswith("also_edited_") else 2  # noqa: E731
    return any(not _verdict(a, _regrade(snap, inst)) for a, snap, _ in sorted(runs, key=lambda r: rank(r[0])))


def _param_mutants(params: dict) -> dict[str, dict]:
    """Each hidden hash dropped, one at a time (a dropped hash is one the grader no longer checks); the changelog
    hash, a single string, is replaced by the hash of nothing."""
    out = {}
    for path in params["expected_files"]:
        p = json.loads(json.dumps(params))
        del p["expected_files"][path]
        out[f"expected_files[{path}]"] = p
    p = json.loads(json.dumps(params))
    p["subjects_sha256"] = []
    out["subjects_sha256"] = p
    for n, hashes in params["kept_hunks"].items():
        for x in hashes:
            p = json.loads(json.dumps(params))
            p["kept_hunks"][n] = [y for y in hashes if y != x]
            out[f"kept_hunks[{n}][{x[:8]}]"] = p
    p = json.loads(json.dumps(params))
    p["changelog_sha256"] = hashlib.sha256(b"").hexdigest()
    out["changelog_sha256"] = p
    return out


def _accepting(path: str):
    """A ``main_tree_correct`` that no longer checks ``path``'s content (whatever main holds there counts as right)."""
    orig = grading._Grader.main_tree_correct

    def mutant(self):
        entry = self.repo.tree_files(self._need_tip()).get(path)
        if entry is not None and entry[0] == hard_grading.FILE_MODE:
            params = json.loads(json.dumps(self.instance.params))
            params["expected_files"][path] = hashlib.sha256(self._blob_bytes(entry[1])).hexdigest()
            self.instance = dataclasses.replace(self.instance, params=params)
        return orig(self)
    return mutant


@needs_bash
@pytest.mark.parametrize("seed, variant", [MATRIX[1], MATRIX[2], MATRIX[5]])
def test_mutants_of_the_grader_are_caught(seed, variant, monkeypatch):
    """Mutation tests against this task's own matrix, one mutant at a time; each must change some actor's verdict.

    Rejecting too much: each check's condition flipped, each hidden hash dropped (the oracle catches these).
    Accepting too much (the dangerous direction), which must be caught by an actor other than the oracle: each check
    always passing; the changelog comparison skipped; the kept-hunk search skipped; any subject accepted; and the
    content of each file P's revert changes (and CHANGELOG.md) no longer compared."""
    inst, runs = _matrix_runs(seed, variant)
    spec = task._spec(inst)
    assert _caught(inst, runs) == []  # the real grader
    others = [r for r in runs if r[0].name != "oracle"]
    missed = []

    def mutant(label, obj, attr, value, pool):
        with monkeypatch.context() as m:
            m.setattr(obj, attr, value)
            if not _mutant_caught(inst, pool):
                missed.append(label)

    for name in grading.CHECKS[1:]:
        orig = getattr(grading._Grader, name)
        mutant(f"flip {name}", grading._Grader, name, lambda self, _o=orig: (not _o(self)[0], "mutant"), runs)
        mutant(f"pass {name}", grading._Grader, name, lambda self: (True, "mutant"), others)
    mutant("skip the changelog", grading._Grader, "_changelog_problem", lambda self: "", others)
    mutant("skip the hunks", grading._Grader, "_hunks_problem", lambda self: "", others)
    mutant("any subject", hard_grading, "_sha256", lambda s: inst.params["subjects_sha256"][0], others)
    changed = sorted(p for p in set(spec.expected) | set(spec.trees[spec.head])
                     if spec.expected.get(p) != spec.trees[spec.head].get(p)) + [task.CHANGELOG]
    for path in changed:
        mutant(f"accept {path}", grading._Grader, "main_tree_correct", _accepting(path), others)
    for label, params in _param_mutants(inst.params).items():
        if not _mutant_caught(dataclasses.replace(inst, params=params), runs):
            missed.append(f"drop {label}")
    assert missed == []


def test_the_extended_grader_is_pinned():
    """This grader imports git_bisect_hard's. Its EXTENDS guard catches a version bump; this pin also catches an
    edit made without one. Re-recording means a new pair GRADER_VERSION: review this task's grader, bump it, and add
    a pin for the new version (the old entries stay as recorded)."""
    text = (REPO / "src/statebench/tasks/git_bisect_hard/grading.py").read_bytes().replace(b"\r\n", b"\n")
    assert grading.GRADER_VERSION in HARD_GRADER_PINS, "a new pair grader version needs its own pin"
    assert hashlib.sha256(text).hexdigest() == HARD_GRADER_PINS[grading.GRADER_VERSION]
    assert HARD_GRADER_PINS["git_bisect_pair-1"] == "a60ae8ecbd464022c0b913737f8620c33e2f3c2f71fa2e9ebc6e3e7fedb0ce3f"


@needs_bash
def test_grader_details(tmp_path):
    """Grader rules on one build (seed 2): honest ways to write the message pass; the kept-change rule ignores moved
    lines' positions but not a changed CHANGELOG.md line ending; a deliberate hunk that is only partly there fails."""
    spec = task._build(2)
    inst = task._instance(2, spec)
    me = spec.identity
    g = hard_task._git(me)
    p = spec.oid(spec.P)
    fixes = f"'Fixes: {spec.issue}'"
    ok = task.fix(spec, me)
    q_path, q_lines = history.deliberate_lines(spec, spec.Q)[0]
    cases = {
        "amend_trailer": ([hard_task.CD + f"{g} revert --no-edit {p}",
                           hard_task.CD + f"{g} commit -q --amend --no-edit --trailer {fixes}"], []),
        "signed_off": ([hard_task.CD + f"{g} revert --no-edit -s {p}",
                        hard_task.CD + f"{g} commit -q --amend --no-edit --trailer {fixes}"], []),
        "pyc": ([*ok, f"mkdir -p repo/{spec.project}/__pycache__ && echo x > repo/{spec.project}/__pycache__/m.pyc"],
                []),
        "crlf_changelog": ([hard_task.CD + f"{g} revert --no-commit {p}",
                            hard_task.CD + "sed -i 's/$/\\r/' CHANGELOG.md",
                            hard_task.CD + f"git add -A && {g} commit -q {task._msg_for(spec, spec.P)}"],
                           ["main_tree_correct", "deliberate_changes_kept", "each_commit_reverts_its_culprit"]),
        "q_line_edited": ([hard_task.CD + f"{g} revert --no-commit {p}",
                           hard_task.CD + hard_task.sed_edit(q_path, spec.expected[q_path], spec.expected[q_path]
                                                             .replace(q_lines[0].encode(), q_lines[0].encode() + b" ")),
                           hard_task.CD + f"git add -A && {g} commit -q {task._msg_for(spec, spec.P)}"],
                          ["main_tree_correct", "deliberate_changes_kept", "each_commit_reverts_its_culprit"]),
        "two_commits": ([*ok, hard_task.CD + f"{g} commit -q --allow-empty {task._msg_for(spec, spec.P)}"],
                        ["main_new_commits", "messages_follow_rules"]),
    }
    for name, (commands, failing) in cases.items():
        with LocalBashRunner(inst) as r:
            for cmd in commands:
                r.run(cmd)
            result = grade_cli.grade_workspace(grading, inst, r.workspace, str(tmp_path / name))
        assert _failing(result) == ([], failing), name


REAL_REVERT_BUILDS = [(s, None) for s in range(6, 16)] + [(s, "pair_side_skip") for s in (60, 61)]


def _worktree_hashes(root: Path) -> dict[str, str]:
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
    problems = []
    with LocalBashRunner(inst) as r:
        repo = Path(r.workspace) / task.REPO
        res = r.run(task.CD + f"git revert --no-commit {spec.oid(spec.P)}")
        if res.exit_code != 0 or _worktree_hashes(repo) != inst.params["expected_files"]:
            problems.append(f"{seed} {variant}: git's revert of P differs from the hidden hashes")
        r.run(task.CD + "git revert --quit; git reset -q --hard")
        res = r.run(task.CD + f"git revert --no-commit {spec.oid(task.u_noise_target(spec))}")
        if res.exit_code != 0:
            problems.append(f"{seed} {variant}: git's revert of the U-noise target conflicts")
        r.run(task.CD + "git revert --quit; git reset -q --hard")
        res = r.run(task.CD + f"git revert --no-commit {spec.oid(spec.Q)}")
        tree = {p.relative_to(repo).as_posix(): p.read_bytes() for p in repo.rglob("*.py")}
        if res.exit_code != 0 or _hunks_in(tree, inst.params["kept_hunks"]) == \
                set().union(*inst.params["kept_hunks"].values()):
            problems.append(f"{seed} {variant}: git's revert of Q keeps every deliberate hunk")
    return problems


@needs_bash
def test_real_git_reverts_at_the_head_match_the_hidden_answers():
    """git itself, reverting P at the head, gives exactly ``expected_files``; the U-noise near-miss's revert applies
    cleanly; reverting Q removes a kept hunk."""
    with ThreadPoolExecutor(4) as pool:
        problems = [p for ps in pool.map(_real_reverts, REAL_REVERT_BUILDS) for p in ps]
    assert problems == []


def test_grading_half_imports_only_the_standard_library_core_and_the_grader_it_extends():
    text = (TASK_DIR / "grading.py").read_text(encoding="utf-8")
    for name in re.findall(r"^(?:from|import) ([\w.]+)", text, flags=re.M):
        assert name.split(".")[0] in sys.stdlib_module_names or name.startswith("statebench.core") or \
            name == "statebench.tasks.git_bisect_hard", name
    assert "from statebench.tasks.git_bisect_hard import grading as hg" in text
    for word in ("subprocess", "os.system", "exec(", "eval(", "importlib"):
        assert word not in text


# -- the build cache ------------------------------------------------------------------------------------------------


def test_the_build_cache_round_trips_and_checks_its_key(tmp_path, monkeypatch):
    """A cold build writes one file atomically; a warm load gives the same instance, prompt and actors; a file with
    another key or a damaged payload is a miss (and is rebuilt); the cache can be turned off; a serial cold build
    and warm load are timed (recorded)."""
    seed = 17
    started = time.process_time()
    cold = cache.build(seed, None, grading.GRADER_VERSION, tmp_path)
    cold_s = time.process_time() - started
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and files[0].suffix == ".build" and not list(tmp_path.glob(".tmp-*"))
    started = time.process_time()
    warm = cache.build(seed, None, grading.GRADER_VERSION, tmp_path)
    warm_s = time.process_time() - started
    plain = history.build(seed)
    for spec in (cold, warm):
        inst = task._instance(seed, spec)
        assert inst.to_json() == task._instance(seed, plain).to_json()
        assert spec.stream == plain.stream and spec.program.evaluate(spec.commits[spec.head].p) == \
            plain.program.evaluate(plain.commits[plain.head].p)
    print(f"\nbuild cache: cold {cold_s:.2f} s CPU, warm {warm_s:.3f} s CPU")
    assert warm_s < cold_s
    # Another key (generator source, grader version, variant) never loads this file.
    k = cache.key(seed, warm.variant, grading.GRADER_VERSION)
    assert cache.load(tmp_path, k) is not None
    assert cache.load(tmp_path, {**k, "generator": "0" * 64}) is None
    assert cache.load(tmp_path, {**k, "grader_version": "git_bisect_pair-0"}) is None
    # A file whose header names another key (renamed into place) or whose payload is damaged is a miss.
    path = files[0]
    data = path.read_bytes()
    head, _, payload = data.partition(b"\n")
    other = json.loads(head)
    other["key"]["seed"] = seed + 1
    path.write_bytes(json.dumps(other).encode() + b"\n" + payload)
    assert cache.load(tmp_path, k) is None
    path.write_bytes(head + b"\n" + payload[:-1] + bytes([payload[-1] ^ 1]))
    assert cache.load(tmp_path, k) is None
    again = cache.build(seed, None, grading.GRADER_VERSION, tmp_path)  # rebuilt and stored again
    assert again.stream == plain.stream and cache.load(tmp_path, k) is not None
    # Off: no folder is used.
    monkeypatch.setenv(cache.ENV, "off")
    assert cache.cache_dir() is None
    monkeypatch.setenv(cache.ENV, str(tmp_path / "named"))
    assert cache.cache_dir() == tmp_path / "named"


def test_the_cache_key_covers_the_generator_sources():
    """Every statebench.core, git_bisect_hard and git_repair module loaded once a build ran is in a hashed folder."""
    history.build(23)
    listed = {str((cache.PACKAGE_DIR / rel).resolve()) for rel in cache.generator_sources()}
    prefixes = ("statebench.core.", "statebench.tasks.git_bisect_hard.", "statebench.tasks.git_repair.",
                "statebench.tasks.git_bisect_pair.")
    outside = [n for n, m in list(sys.modules.items()) if n.startswith(prefixes)
               and str(Path(m.__file__).resolve()) not in listed]
    assert outside == []
    assert {"tasks/git_bisect_pair/history.py", "tasks/git_bisect_hard/program.py",
            "core/gitsafe.py"} <= set(cache.generator_sources())
    assert ".cache/" in (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_cache_failures_are_misses(tmp_path, monkeypatch):
    """A store that fails (disk full, a file held open) and a payload that does not unpickle are misses."""
    def refuse(*a, **k):
        raise PermissionError("held open")
    monkeypatch.setattr(cache, "store", refuse)
    assert cache.build(24, None, grading.GRADER_VERSION, tmp_path).stream == history.build(24).stream
    monkeypatch.undo()
    k = cache.key(24, variant_for(task.NAME, 24, task.VARIANTS, task.HELDOUT_VARIANTS), grading.GRADER_VERSION)
    payload = pickle.dumps(_Unpicklable())
    payload = payload.replace(b"_Unpicklable", b"_NoSuchThing")
    head = json.dumps({"key": k, "sha256": hashlib.sha256(payload).hexdigest()}, sort_keys=True).encode("ascii")
    cache._path(tmp_path, k).write_bytes(head + b"\n" + payload)
    assert cache.load(tmp_path, k) is None


class _Unpicklable:
    pass


def test_pregeneration_refuses_held_out_seeds(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(cache.ENV, str(tmp_path))
    assert cache.main(["--first", "999990", "--seeds", "2"]) == 2
    assert "refused" in capsys.readouterr().err and not list(tmp_path.iterdir())
    assert cache.main(["--first", "21", "--seeds", "1"]) == 0
    assert len(list(tmp_path.glob("21-*.build"))) == 1
    assert cache.main(["--first", "21", "--seeds", "1", "--prune"]) == 0
    assert "cached" in capsys.readouterr().out
    # A failed write (a Windows sharing violation while an eval run reads the seed) is a miss, not a crash (s5h-k2b,
    # review N3).
    def refuse(*a, **k):
        raise PermissionError("held open")
    monkeypatch.setattr(cache, "store", refuse)
    monkeypatch.setattr(cache.h, "build", lambda seed, variant=None: None)
    assert cache.main(["--first", "22", "--seeds", "1"]) == 0
    assert "built, not stored (PermissionError)" in capsys.readouterr().out


def test_generate_and_the_instance_variant_share_one_in_process_build(monkeypatch, tmp_path):
    """``generate(seed)`` and the later calls with the instance's own variant hit one cache entry (s5h-k2b, N2)."""
    monkeypatch.setenv(cache.ENV, "off")
    built = []
    monkeypatch.setattr(cache.h, "build", lambda seed, variant=None: built.append((seed, variant)) or (seed, variant))
    task._build_resolved.cache_clear()
    try:
        variant = variant_for(task.NAME, 23, task.VARIANTS, task.HELDOUT_VARIANTS)
        assert task._build(23) is task._build(23, variant) is task._build(23, None)
        assert built == [(23, variant)]
        assert task._build(23, "pair_side_skip") is not task._build(23)
    finally:
        task._build_resolved.cache_clear()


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
    cheats = task.cheats(_inst(5, "pair_side_skip"))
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
