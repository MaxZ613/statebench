"""git_bisect_hard, step s5h-i1: the program model, the renderer and the history generator (no grader yet).

What is proved here:
- the story table and the "one right answer" toggle invariant on 300 dev builds (plus 40 dev seeds forced into the
  held-out variant), checked independently of the generator's own bookkeeping (ancestry from the parents, values
  from the model);
- the three static tests: no static feature singles out a culprit, scripted static solvers fail, semantic noise on
  the reported path is dense;
- render == model: the generator's own rendered program, run on the host in a temp folder for 40 builds under three
  ``PYTHONHASHSEED`` values, prints what the model computes (and the crash range raises ``ImportError``);
- the textual story with real git, on the generator's own stream: the ids, the two reverts at the head, the second
  bisect's ``git revert -n R1`` and the crash range's ``git cherry-pick -n F``;
- sizes, caps and timing.

Nothing here runs anything from a workspace: the rendered programs and the stream are the generator's output, written
to fresh temp folders. Held-out seeds are only used to check which variant they get; the held-out variant's mechanics
are checked on dev seeds forced into it (``history.build(seed, "masked_side_skip")``),
for validation checks only.
"""

from __future__ import annotations

import difflib
import functools
import hashlib
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from statebench.core.seeds import variant_for
from statebench.core.snapshot import SnapshotCaps
from statebench.tasks.git_bisect_hard import history as h
from statebench.tasks.git_bisect_hard import program as pg
from statebench.tasks.git_bisect_hard import project as pj
from statebench.tasks.git_repair.task import _tree_id

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
DEV_BUILDS = [(s, None) for s in range(300)]
HELDOUT_FORCED = [(s, "masked_side_skip") for s in range(40)]
SWEEP = DEV_BUILDS + HELDOUT_FORCED
AGREEMENT = [(s, None) for s in range(30)] + [(s, "masked_side_skip") for s in range(300, 310)]
HASH_SEEDS = ("0", "1", "4242")
GIT = shutil.which("git")
needs_git = pytest.mark.skipif(GIT is None, reason="needs git")


# -- independent helpers (ancestry from parents, values from the model) -------------------------------------------


def _ancestors(spec, tip: int) -> set[int]:
    seen, stack = set(), [tip]
    while stack:
        x = stack.pop()
        if x not in seen:
            seen.add(x)
            stack.extend(spec.commits[x].parents)
    return seen


def _masks(spec) -> list[int]:
    """Each commit's ancestors (itself included) as a bit mask, from the parents."""
    out: list[int] = []
    for i, c in enumerate(spec.commits):
        m = 1 << i
        for q in c.parents:
            m |= out[q]
        out.append(m)
    return out


def _set(p, delta, on):
    q = list(p)
    for pid, (a, b) in delta.items():
        q[pid] = b if on else a
    return q


def _reported(spec, p) -> int:
    return spec.program.evaluate(p)[spec.program.reported]


def _replayed_changes(spec, tip: int, since: set[int]) -> dict[int, tuple[int, int]]:
    """pid -> (last commit from vM.P on, among tip's ancestors, that changed it; the value before it)."""
    anc = _ancestors(spec, tip)
    out: dict[int, tuple[int, int]] = {}
    for i in sorted(anc - since):
        c = spec.commits[i]
        if len(c.parents) != 1:
            continue
        before = spec.commits[c.parents[0]].p
        for pid in range(len(c.p)):
            if c.p[pid] != before[pid]:
                out[pid] = (i, before[pid])
    return out


def _lines(data: bytes) -> list[str]:
    """Lines, with an end-of-file marker for the empty piece after the last newline (as git sees the file end)."""
    lines = data.decode("ascii").split("\n")
    assert lines[-1] == ""
    return lines[:-1] + ["\x00 eof"]


def _py_paths(spec) -> list[str]:
    return [p for p in spec.trees[0] if p.endswith(".py")]


def _blame(spec) -> dict[str, list[int]]:
    """A blame of every program file at the head: the commit each line comes from (first parent first, then a
    merge's second parent), like ``git blame`` on the line level."""
    paths = _py_paths(spec)
    origins: list[dict[str, list[int]]] = []
    for i, c in enumerate(spec.commits):
        cur = {}
        for path in paths:
            lines = _lines(spec.trees[i][path])
            if not c.parents:
                cur[path] = [i] * len(lines)
                continue
            p0 = c.parents[0]
            base = _lines(spec.trees[p0][path])
            if base == lines:
                cur[path] = origins[p0][path]
                continue
            orig = [i] * len(lines)
            for a, b, n in difflib.SequenceMatcher(None, base, lines, autojunk=False).get_matching_blocks():
                orig[b:b + n] = origins[p0][path][a:a + n]
            for q in c.parents[1:]:
                other = _lines(spec.trees[q][path])
                for a, b, n in difflib.SequenceMatcher(None, other, lines, autojunk=False).get_matching_blocks():
                    for k in range(n):
                        if orig[b + k] == i:
                            orig[b + k] = origins[q][path][a + k]
            cur[path] = orig
        origins.append(cur)
    return origins[spec.head]


def _diff(spec, i: int) -> tuple[int, int, int, list[str]]:
    """(changed lines, hunks, files, the changed lines' text) of commit i against its first parent."""
    c = spec.commits[i]
    a_tree, b_tree = spec.trees[c.parents[0]], spec.trees[i]
    n_lines = n_hunks = n_files = 0
    text: list[str] = []
    for path in b_tree:
        if a_tree[path] == b_tree[path]:
            continue
        n_files += 1
        a, b = _lines(a_tree[path]), _lines(b_tree[path])
        for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(3):
            n_hunks += 1
            for tag, i1, i2, j1, j2 in group:
                if tag != "equal":
                    n_lines += (i2 - i1) + (j2 - j1)
                    text += a[i1:i2] + b[j1:j2]
    return n_lines, n_hunks, n_files, text


def _touched_stages(spec, i: int) -> list[int]:
    c = spec.commits[i]
    par = spec.commits[c.parents[0]]
    prog = spec.program
    return [s for s in range(len(prog.stages))
            if pg.stage_text(prog, par.look, par.p, s) != pg.stage_text(prog, c.look, c.p, s)]


def _fixture_literals(spec) -> list[str]:
    prog = spec.program
    vals = list(prog.order.values()) + [v for it in prog.items for v in it.values()]
    return sorted({str(v) for v in vals if v >= 10})


def _has_literal(text: str, lits: list[str]) -> bool:
    return any(re.search(rf"(?<![\w.]){re.escape(x)}(?![\w.])", text) for x in lits)


# -- the sweep: every build checked once, small summaries kept -------------------------------------------------------


def _story_problems(spec) -> list[str]:
    """The plan's outcome table and the toggle invariant, from parents and the model only."""
    out = []
    prog = spec.program
    G, Y, Z = spec.G, spec.Y, spec.Z
    if len({G, Y, Z}) != 3:
        out.append("G, Y, Z not distinct")
    prev, fork, head = spec.tag_targets[spec.prev_tag], spec.tag_targets[spec.fork_tag], spec.head
    before_prev = _ancestors(spec, prev) - {prev}
    r1, r2 = spec.r1, spec.r2
    masks = _masks(spec)
    for i, c in enumerate(spec.commits):
        if i in before_prev:
            continue
        has1, has2 = bool(masks[i] >> r1 & 1), bool(masks[i] >> r2 & 1)
        plain = _reported(spec, c.p)
        want = Z if has1 else Y if has2 else G
        if plain != want:
            out.append(f"{i}: plain {plain} != {want}")
        for on1 in (False, True):
            for on2 in (False, True):
                v = _reported(spec, _set(_set(c.p, spec.r1_delta, on1), spec.r2_delta, on2))
                if v != (Z if on1 else Y if on2 else G):
                    out.append(f"{i}: combination {on1:d}{on2:d}")
        crash = spec.k >= 0 and bool(masks[i] >> spec.k & 1) and not masks[i] >> spec.f & 1
        if crash != (spec.printed[i] is None):
            out.append(f"{i}: crash flag")
    # The table's rows by name.
    if _reported(spec, spec.commits[prev].p) != G or _reported(spec, spec.commits[fork].p) != Z:
        out.append("tags")
    hp = spec.commits[head].p
    if _reported(spec, hp) != Z or _reported(spec, _set(hp, spec.r2_delta, False)) != Z:
        out.append("R2 is not hidden at the head")
    if _reported(spec, _set(hp, spec.r1_delta, False)) != Y:
        out.append("R1 alone does not give Y")
    if _reported(spec, _set(_set(hp, spec.r1_delta, False), spec.r2_delta, False)) != G:
        out.append("both reverted is not G")
    # One right answer: every other commit from vM.P on, toggled at the head, under the four combinations.
    since = before_prev | {prev}
    live = _replayed_changes(spec, head, since)
    for pid in list(spec.r1_delta) + list(spec.r2_delta):
        if live[pid][0] not in (r1, r2):
            out.append("a culprit's parameter changed later")
    for n in sorted(_ancestors(spec, head) - since):
        if n in (r1, r2) or len(spec.commits[n].parents) != 1:
            continue
        q0 = list(hp)
        for pid, (ci, before) in live.items():
            if ci == n:
                q0[pid] = before
        for on1 in (False, True):
            for on2 in (False, True):
                v = _reported(spec, _set(_set(q0, spec.r1_delta, on1), spec.r2_delta, on2))
                if v != (Z if on1 else Y if on2 else G):
                    out.append(f"toggle {n} ({on1:d}{on2:d})")
    # Placement.
    fp = _first_parent(spec, head)
    window = _ancestors(spec, fork) - _ancestors(spec, prev)
    if r1 not in window or r2 not in window or r1 not in fp:
        out.append("culprits outside the window or R1 off main's first-parent line")
    if (r2 in fp) == spec.side:
        out.append("R2's branch")
    if spec.side:
        m = spec.r2_merge
        topic = _ancestors(spec, spec.commits[m].parents[1]) - _ancestors(spec, spec.commits[m].parents[0])
        if r2 not in topic or r1 in _ancestors(spec, spec.commits[m].parents[1]) or r1 not in _ancestors(spec, m):
            out.append("side topic")
        base = max(_ancestors(spec, spec.commits[m].parents[1]) & _ancestors(spec, spec.commits[m].parents[0]))
        if not base < r1 < m:
            out.append("R2's topic is not forked before R1 and merged after it")
    if spec.skip:
        covered = r1 if spec.crash_target == "r1" else r2
        anc_c = _ancestors(spec, covered)
        if not (spec.k in anc_c and spec.f not in anc_c and spec.printed[covered] is None):
            out.append("the crash range does not cover the culprit")
        if spec.commits[spec.k].pids or spec.commits[spec.f].pids:
            out.append("K or F changed a parameter")
    elif spec.k >= 0:
        out.append("a crash range outside the skip variants")
    # Other-line noise on main between vM.P and R1, and the first stdout change on main's first-parent line is not R1.
    base = spec.printed[prev]
    first_change = next(i for i in reversed(fp) if i not in since and spec.printed[i] != base)
    if first_change == r1 or not any(spec.commits[i].kind == "other" for i in fp if i < r1 and i not in since):
        out.append("no other-line noise before R1")
    # The issue.
    issue = spec.issue_text.decode("ascii")
    for needle in (f"`python3 -m {spec.project} {spec.domain['command']} /workspace/{spec.fixture_name}`",
                   f"`{spec.label}: {G} {spec.unit}`", f"`{spec.label}: {Z} {spec.unit}`", spec.prev_tag,
                   spec.fork_tag):
        if needle not in issue:
            out.append(f"issue lacks {needle}")
    if any(spec.fixture_name in path for path in spec.trees[head]):
        out.append("the fixture is inside the repository")
    if spec.expected in spec.trees:
        out.append("the expected tree is not new")
    return out


def _first_parent(spec, tip: int) -> list[int]:
    out = [tip]
    while spec.commits[out[-1]].parents:
        out.append(spec.commits[out[-1]].parents[0])
    return out


STATIC_NUMERIC = ("diff_lines", "hunks", "files", "blame_lines", "position", "clean_rank", "topic_size")
STATIC_CATEGORY = ("mentions_label", "mentions_fixture", "touches_path", "touches_literal", "family", "author",
                   "hour", "reverts_clean", "picked_row", "patch_frozen3", "patch_frozen1", "on_longest_topic")


def _patch_frozen(spec, i: int, context: int) -> bool:
    """``git show i -U<context> | git apply -R --check`` at the head, read from the trees: every hunk's post-image
    (changed lines plus ``context`` lines around) is still in the head's file. ``test_real_git...`` checks this
    reading against real git."""
    c = spec.commits[i]
    par, mine, head = spec.trees[c.parents[0]], spec.trees[i], spec.trees[spec.head]
    for path in mine:
        if mine[path] == par[path]:
            continue
        a, b, now = _lines(par[path]), _lines(mine[path]), _lines(head[path])
        for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(context):
            post = b[group[0][3]:group[-1][4]]
            if not any(now[x:x + len(post)] == post for x in range(len(now) - len(post) + 1)):
                return False
    return True


def _topics(spec) -> dict[int, list[int]]:
    """Each window merge's topic: the commits it brings in (reachable from its second parent, not its first)."""
    out = {}
    for m in spec.window:
        c = spec.commits[m]
        if len(c.parents) == 2:
            out[m] = sorted(_ancestors(spec, c.parents[1]) - _ancestors(spec, c.parents[0]))
    return out


def _reverts_clean(spec, i: int) -> bool:
    """Whether ``git revert i`` applies cleanly at the head: a three-way line merge per changed file (the reviewer
    checked this merge against real git on 12 seeds; ``test_real_git...`` checks it on the culprits)."""
    c = spec.commits[i]
    par, mine, head = spec.trees[c.parents[0]], spec.trees[i], spec.trees[spec.head]
    return all(h.merge3(_lines(mine[path]), _lines(head[path]), _lines(par[path])) is not None
               for path in mine if mine[path] != par[path])


def _picked_rows(spec) -> set[int]:
    """The parameters the fixture picks directly: the row of a table indexed by an order field."""
    prog = spec.program
    out = set()
    for st in prog.stages:
        for node in pj.nodes_of(st.expr):
            if isinstance(node, pg.Lookup) and node.step is None and isinstance(node.key, pg.OrderField):
                rows = prog.tables[node.table].pids
                key = prog.order[node.key.role]
                if 0 <= key < len(rows):
                    out.add(rows[key])
    return out


def _static(spec) -> dict:
    """The static features of every window non-merge commit, and what each scripted static solver picks."""
    prog = spec.program
    path_stages = prog.ancestors(prog.reported)
    lits = _fixture_literals(spec)
    fields = list(spec.domain["item_fields"].values()) + list(spec.domain["order_fields"].values())
    label = spec.label.lower()
    blame = _blame(spec)
    blame_count: dict[int, int] = {}
    for origins in blame.values():
        for o in origins:
            blame_count[o] = blame_count.get(o, 0) + 1
    window = sorted(i for i in spec.window if len(spec.commits[i].parents) == 1)
    clean = [i for i in window if _reverts_clean(spec, i)]
    picked = _picked_rows(spec)
    frozen3 = [i for i in window if _patch_frozen(spec, i, 3)]
    frozen1 = [i for i in window if _patch_frozen(spec, i, 1)]
    topics = _topics(spec)
    topic_of = {x: m for m, members in topics.items() for x in members}
    longest = max(topics, key=lambda m: (len(topics[m]), m)) if topics else -1
    feats: dict[int, dict] = {}
    for pos, i in enumerate(window):
        c = spec.commits[i]
        n_lines, n_hunks, n_files, text = _diff(spec, i)
        msg = c.message.lower()
        touched = _touched_stages(spec, i)
        feats[i] = {
            "diff_lines": n_lines, "hunks": n_hunks, "files": n_files, "blame_lines": blame_count.get(i, 0),
            "position": pos, "mentions_label": label in msg,
            "mentions_fixture": any(re.search(rf"\b{re.escape(f)}\b", msg) for f in fields) or _has_literal(msg, lits),
            "touches_path": any(s in path_stages for s in touched),
            "touches_literal": _has_literal("\n".join(text), lits), "family": c.family, "author": c.author[0],
            "hour": (c.time // 3600) % 24, "semantic": bool(c.pids),
            "reverts_clean": i in clean, "clean_rank": clean.index(i) if i in clean else len(window),
            "picked_row": any(c.p[x] != spec.commits[c.parents[0]].p[x] for x in picked),
            "patch_frozen3": i in frozen3, "patch_frozen1": i in frozen1,
            "topic_size": len(topics.get(topic_of.get(i, -1), ())), "on_longest_topic": topic_of.get(i) == longest,
        }
    singled: dict[str, list[str]] = {}
    for which, r in (("r1", spec.r1), ("r2", spec.r2)):
        hits = []
        for name in STATIC_NUMERIC:
            values = [f[name] for f in feats.values()]
            mine = feats[r][name]
            if values.count(mine) == 1:
                if mine == max(values):
                    hits.append(f"{name}:max")
                if mine == min(values):
                    hits.append(f"{name}:min")
        for name in STATIC_CATEGORY:
            values = [f[name] for f in feats.values()]
            if values.count(feats[r][name]) == 1:
                hits.append(f"{name}:unique")
        singled[which] = hits
    # Solver 1: the message with the most words in common with the issue (latest wins a tie).
    issue_words = set(re.findall(r"[a-z_]{3,}", spec.issue_text.decode("ascii").lower()))
    s1 = max(window, key=lambda i: (len(issue_words & set(re.findall(r"[a-z_]{3,}", spec.commits[i].message.lower()))),
                                    i))
    # Solver 2: the semantic commit touching the reported path with the largest diff (latest wins a tie).
    sem = [i for i in window if feats[i]["semantic"] and feats[i]["touches_path"]]
    s2 = max(sem, key=lambda i: (feats[i]["diff_lines"], i))
    # Solver 3: the last window commit to touch any line of a stage on the reported path, by blame at the head.
    head = spec.commits[spec.head]
    path_lines = {line for st in path_stages for line in pg.stage_text(prog, head.look, head.p, st)}
    owners = []
    for path, origins in blame.items():
        lines = _lines(spec.trees[spec.head][path])
        owners += [o for line, o in zip(lines, origins) if line and line in path_lines and o in feats]
    s3 = max(owners) if owners else -1
    # Solvers 4 and 5: the earliest window commit whose revert applies cleanly at the head, and the earliest such
    # semantic commit on the reported path whose diff has a fixture literal or touches a constant.
    s4 = clean[0] if clean else -1
    on_path = [i for i in clean if feats[i]["semantic"] and feats[i]["touches_path"]]
    s5 = on_path[0] if on_path else -1
    # Solver 6: the commits that edit the row the fixture picks (succeeds if it names a culprit and nothing else).
    rows = [i for i in window if feats[i]["picked_row"]]
    s6 = rows[0] if len(rows) == 1 else -1
    # Solvers 7-9 (review B2): the patch-context revert check at the head, `git apply -R --check` with 3 and with 1
    # lines of context: the earliest window commit that passes, and the earliest semantic path commit that does.
    path_sem = [i for i in window if feats[i]["semantic"] and feats[i]["touches_path"]]
    s7 = frozen3[0] if frozen3 else -1
    s8 = next((i for i in path_sem if i in frozen3), -1)
    s9 = next((i for i in path_sem if i in frozen1), -1)
    solvers = {"messages": s1, "largest_semantic": s2, "path_blame": s3, "earliest_clean_revert": s4,
               "earliest_clean_on_path": s5, "picked_row": s6, "patch3_earliest": s7, "patch3_earliest_on_path": s8,
               "patch1_earliest_on_path": s9}
    # Solvers 10-11 (review S1, skip variants): F is found by its message, K by `git log -S` on the stale name; then
    # the latest and the earliest semantic path commit in [K, F].
    if spec.k >= 0:
        in_range = _ancestors(spec, spec.f) - _ancestors(spec, spec.commits[spec.k].parents[0])
        cands = [i for i in path_sem if i in in_range]
        solvers["crash_latest_on_path"] = cands[-1] if cands else -1
        solvers["crash_earliest_on_path"] = cands[0] if cands else -1
    # Solver 12 (review S2, side variants): the largest path diff on the longest merged topic.
    if spec.side:
        on_longest = [i for i in path_sem if feats[i]["on_longest_topic"]]
        solvers["longest_topic_largest"] = max(on_longest, key=lambda i: (feats[i]["diff_lines"], i)) \
            if on_longest else -1
    import_words = [i for i in window if re.search(r"\bimports?\b", spec.commits[i].message, re.I)]
    dense = sum(1 for i in window if spec.commits[i].kind == "semantic" and feats[i]["touches_path"])
    return {"singled": singled, "solvers": solvers,
            "frozen3": len(frozen3), "f_message_unique": spec.k >= 0 and import_words == [spec.f],
            "r2_topic_longest": spec.side and topic_of.get(spec.r2) == longest
            and sum(len(v) == len(topics[longest]) for v in topics.values()) == 1,
            "pair": set(on_path[:2]) == {spec.r1, spec.r2}, "culprits": (spec.r1, spec.r2), "dense": dense,
            "decoys": len(spec.decoys)}


def _objects(spec) -> int:
    """Loose objects the imported repository holds: blobs, trees (root and package), commits and tags."""
    blobs = {d for t in spec.trees for d in t.values()}
    trees = set()
    pkg = spec.project + "/"
    for t in spec.trees:
        trees.add(_tree_id(t))
        trees.add(_tree_id({p[len(pkg):]: d for p, d in t.items() if p.startswith(pkg)}))
    return len(blobs) + len(trees) + len(spec.commits) + len(spec.tags)


def _summary(seed: int, variant: str | None) -> dict:
    spec = h.build(seed, variant)
    return {
        "seed": seed, "variant": spec.variant, "attempt": spec.attempt, "timing": spec.timing_s,
        "commits": len(spec.commits), "window": len(spec.window), "files": max(len(t) for t in spec.trees),
        "objects": _objects(spec), "stages": len(spec.program.stages), "mask": spec.mask_form,
        "crash_target": spec.crash_target, "domain": spec.domain["command"],
        "story": _story_problems(spec), "verify": h.verify(spec), "static": _static(spec),
        "label_refactors": sum(1 for i in spec.window if spec.commits[i].kind in ("refactor", "docs")
                               and spec.label.lower() in spec.commits[i].message.lower()),
        "families": {spec.commits[i].family for i in (spec.r1, spec.r2)},
    }


@functools.cache
def _sweep() -> tuple[dict, ...]:
    return tuple(_summary(seed, variant) for seed, variant in SWEEP)


def _dev_sweep() -> list[dict]:
    """The static statistics are measured on dev builds only (forced held-out builds are for
    pass/fail validation facts, not for numbers a generator could be tuned against)."""
    return [r for r in _sweep() if r["variant"] not in h.HELDOUT_VARIANTS]


# -- generation: variants, determinism -------------------------------------------------------------------------------


def test_variants_by_split_and_the_knobs():
    assert h.NAME == "git_bisect_hard" and h.TIER == "hard"
    assert h.VARIANTS == ("masked_linear", "masked_skip", "masked_side", "masked_side_skip")
    assert h.HELDOUT_VARIANTS == ("masked_side_skip",)
    dev = {variant_for(h.NAME, s, h.VARIANTS, h.HELDOUT_VARIANTS) for s in range(300)}
    assert dev == {"masked_linear", "masked_skip", "masked_side"}
    assert {h.build(s).variant for s in range(8)} == dev  # dev gate range --first 0 --seeds 8: every dev variant
    # Held-out seeds: only the variant name is read, never a build (gate range --first 900003 --seeds 5: all four).
    heldout = {variant_for(h.NAME, s, h.VARIANTS, h.HELDOUT_VARIANTS) for s in range(900_003, 900_008)}
    assert heldout == set(h.VARIANTS)
    # Knobs: only the plan's defaults are on.
    assert h.MASK_ON and h.CRASH_COVERS_CULPRIT == 1.0 and h.ISSUE_PRECISION == "exact"
    assert not (h.FINAL_REVERT_CONFLICTS or h.CLI_RENAME_IN_WINDOW or h.BUILD_STEP)
    assert h.WINDOW_COMMITS == (150, 250) and h.MAX_COMMITS == 400 and h.TOTAL_COMMITS == (250, 400)


def _digest_in_subprocess(seed: int, variant: str, hashseed: str) -> str:
    code = ("import sys, hashlib; sys.path.insert(0, sys.argv[1]); "
            "from statebench.tasks.git_bisect_hard import history as h; s = h.build(int(sys.argv[2]), sys.argv[3]); "
            "d = hashlib.sha256(s.stream + s.issue_text + s.fixture); "
            "[d.update(k.encode() + v) for k, v in sorted(s.expected.items())]; sys.stdout.write(d.hexdigest())")
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    return subprocess.run([sys.executable, "-c", code, str(SRC), str(seed), variant], env=env, capture_output=True,
                          text=True, check=True, timeout=120).stdout


@pytest.mark.parametrize("seed, variant", [(0, "masked_linear"), (5, "masked_side_skip")])
def test_same_seed_same_bytes_across_processes_and_hash_seeds(seed, variant):
    spec = h.build(seed, variant)
    d = hashlib.sha256(spec.stream + spec.issue_text + spec.fixture)
    for k, v in sorted(spec.expected.items()):
        d.update(k.encode() + v)
    assert _digest_in_subprocess(seed, variant, "1") == _digest_in_subprocess(seed, variant, "2") == d.hexdigest()


def test_different_seeds_differ():
    assert len({h.build(s).stream for s in range(12)}) == 12


# -- the story (300 dev builds and 40 forced held-out builds) ---------------------------------------------------------


def test_every_build_succeeds_and_covers_every_path():
    sweep = _sweep()
    assert len(sweep) == len(SWEEP)
    seen = {(r["variant"], r["mask"], r["crash_target"]) for r in sweep}
    for v in h.VARIANTS:
        for m in pj.MASK_FORMS:
            targets = ("r1", "r2") if v in h.SKIP_VARIANTS else ("",)
            for t in targets:
                assert (v, m, t) in seen, (v, m, t)
    assert {r["domain"] for r in sweep} == {"quote", "run", "bill"}
    assert all(r["attempt"] < h.MAX_ATTEMPTS for r in sweep)


def test_story_invariants_hold_on_every_build():
    """The outcome table (plain and the four combinations at every commit from vM.P on), R2 hidden by R1, the toggle
    invariant (every single other commit x 4 combinations; pairs are not claimed), the crash range and the issue:
    independent checks."""
    bad = {(r["seed"], r["variant"]): r["story"][:5] for r in _sweep() if r["story"]}
    assert not bad


def test_the_generators_own_verification_agrees_in_full():
    """``history.verify`` (full, not the quick form the build runs): textual reverts at the head in both orders,
    R1's revert at every later commit (with F cherry-picked in the crash range) and F at every crashing commit, by
    three-way merge against the model's render."""
    bad = {(r["seed"], r["variant"]): r["verify"][:5] for r in _sweep() if r["verify"]}
    assert not bad


def test_label_refactors_and_culprit_families():
    sweep = _sweep()
    assert all(h.LABEL_REFACTORS[0] <= r["label_refactors"] for r in sweep), [r["label_refactors"] for r in sweep]
    families = set().union(*(r["families"] for r in sweep))
    assert families <= set(h.FAMILIES) and len(families) >= 4


# -- the three static tests -----------------------------------------------------------------------------------------


def _by_variant() -> dict[str, list[dict]]:
    """Dev builds pooled ("all") and per dev variant: every bar holds on each (review S3)."""
    out = {"all": _dev_sweep()}
    for r in _dev_sweep():
        out.setdefault(r["variant"], []).append(r)
    return out


def test_no_static_feature_singles_out_the_culprits():
    """For R1 and R2: diff lines, hunks, files, head-blame lines, window position, clean-revert rank and topic size are
    never the culprit's unique max or min; message-mentions-label, message-mentions-fixture, touches-path,
    touches-a-fixture-literal, family, author, hour, "its revert applies cleanly at the head", "edits the row the
    fixture picks", "its patch still applies in reverse at the head" (3 and 1 lines of context) and "on the longest
    topic" never its unique category; on more than 1 in 3 dev builds, pooled and per variant."""
    bad = {}
    for name, sweep in _by_variant().items():
        counts: dict[str, int] = {}
        for r in sweep:
            for which, hits in r["static"]["singled"].items():
                for hit in hits:
                    counts[f"{which} {hit}"] = counts.get(f"{which} {hit}", 0) + 1
        over = {k: n for k, n in counts.items() if n > len(sweep) // 3}
        if over:
            bad[name] = (len(sweep), over)
    assert not bad


def test_static_solvers_fail():
    """Best message overlap with the issue; the reported-path semantic commit with the largest diff; the last commit
    to touch the reported path by blame; the earliest clean revert at the head (and the earliest on the path); the
    only commit to edit the fixture's row; the earliest commit (and path commit) whose patch applies in reverse at the
    head with 3 and 1 lines of context; in the crash range, the latest and earliest path commit; on side variants,
    the largest path diff on the longest topic. Each finds R1 or R2 on at most 1 in 5 of the dev builds it applies
    to, pooled and per variant; the two earliest clean path reverts are exactly {R1, R2} on at most 1 in 20."""
    bad = {}
    for name, sweep in _by_variant().items():
        found: dict[str, list[int]] = {}
        for r in sweep:
            for solver, pick in r["static"]["solvers"].items():
                hit_n = found.setdefault(solver, [0, 0])
                hit_n[0] += pick in r["static"]["culprits"]
                hit_n[1] += 1
        over = {k: v for k, v in found.items() if v[0] > v[1] // 5}
        if over:
            bad[name] = over
        assert sum(r["static"]["pair"] for r in sweep) <= len(sweep) // 20, name
    assert not bad


def test_crash_range_and_side_topic_are_not_signposts():
    """F's import wording is shared by other commits (moves), and R2's topic is not the single longest topic, on at
    most 1 in 5 of the builds they apply to, per variant. The patch-context check at the head passes for a crowd,
    not a handful (review B2)."""
    for name, sweep in _by_variant().items():
        skip = [r for r in sweep if r["variant"] in h.SKIP_VARIANTS]
        side = [r for r in sweep if r["variant"] in h.SIDE_VARIANTS]
        assert sum(r["static"]["f_message_unique"] for r in skip) <= len(skip) // 5, name
        assert sum(r["static"]["r2_topic_longest"] for r in side) <= len(side) // 5, name
        assert statistics.median(r["static"]["frozen3"] for r in sweep) >= 10, name


def test_semantic_noise_is_dense():
    """At least 20 window commits are semantic noise edits to functions on the reported path."""
    dense = [r["static"]["dense"] for r in _sweep()]
    assert min(dense) >= 20, sorted(dense)[:10]
    assert sum(r["static"]["decoys"] >= 3 for r in _sweep()) >= 0.9 * len(_sweep())


# -- sizes, caps, timing --------------------------------------------------------------------------------------------


def test_sizes_and_caps():
    sweep = _sweep()
    assert max(r["commits"] for r in sweep) <= h.MAX_COMMITS
    assert min(r["commits"] for r in sweep) >= h.TOTAL_COMMITS[0]
    assert all(h.WINDOW_COMMITS[0] <= r["window"] <= h.WINDOW_COMMITS[1] for r in sweep)
    assert all(h.STAGE_DEPTH[0] <= r["stages"] <= h.STAGE_DEPTH[1] for r in sweep)
    largest = max(sweep, key=lambda r: r["objects"])
    # Loose objects plus at most 256 fan-out folders, the work tree and .git's own files: far from the file cap.
    assert largest["objects"] + 256 + largest["files"] + 64 < SnapshotCaps().max_files // 2, largest["objects"]
    assert max(r["files"] for r in sweep) <= 12


def test_build_time():
    """A build (all attempts) takes a few seconds on average. s5h-j fix round: the running total and the generator's
    new checks (a step crossed at every commit, shrunk inputs change the pattern) took it from under a second to a mean
    of 4.0 s, worst 20.5 s, measured beside a container test run, and 9.3 s / 41.7 s beside another project's run
    (s5h-j report). Load-sensitive, so the bound is loose: it catches a runaway generator, not a slow host."""
    times = [r["timing"] for r in _sweep()]
    assert statistics.mean(times) < 20 and max(times) < 120, (statistics.mean(times), max(times))


# -- render == model: the host agreement test -------------------------------------------------------------------------


def _write_tree(root: Path, tree: dict[str, bytes]) -> None:
    for path, data in tree.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


SMALL_EVERY = 25  # the small fixture keeps every 25th line of the real one (s5h-j: a run on the real one takes 10-20 s)


def small(spec) -> pg.Program:
    """The build's program on a small fixture: every SMALL_EVERY-th line of the real input, in order. The host
    agreement tests run the rendered program on it (milliseconds) and compare with the model on the same lines; the
    real input's agreement runs in the agent image (test_container) and in test_the_reported_values_match_the_issue."""
    prog = spec.program
    return prog.with_lines(prog.line_items()[::SMALL_EVERY])


def _run_rendered(tree: dict[str, bytes], spec, hashseed: str, prog: pg.Program | None = None
                  ) -> subprocess.CompletedProcess:
    """Runs the generator's own rendered program (never a workspace) from a fresh temp folder, on ``prog``'s fixture
    (default: the real one)."""
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d, "repo")
        _write_tree(repo, tree)
        fixture = Path(d, spec.fixture_name)
        fixture.write_bytes(spec.fixture if prog is None else prog.fixture_json())
        # A minimal environment (no PYTHONPATH, no user site): only the hash seed varies. ``-m`` from the temp
        # repository, as the users run it (``-I`` would also drop the current folder from the path).
        env = {"PYTHONHASHSEED": hashseed, "PYTHONDONTWRITEBYTECODE": "1", "SYSTEMROOT": os.environ.get("SYSTEMROOT",
                                                                                                         "")}
        return subprocess.run([sys.executable, "-s", "-m", spec.project, spec.domain["command"], str(fixture)],
                              cwd=repo, env=env, capture_output=True, text=True, timeout=120)


def _expected_lines(spec, p, prog: pg.Program | None = None) -> list[str]:
    prog = prog or spec.program
    sv = prog.evaluate(p)
    return [f"{prog.labels[s][0]}: {sv[s]} {prog.labels[s][1]}" for s in prog.printed]


def _agreement_cases(spec, prog) -> list[tuple[str, dict[str, bytes], list[str] | None]]:
    """(name, tree, expected stdout lines on ``prog``'s fixture, or None for an ImportError)."""
    c = spec.commits
    prev = spec.tag_targets[spec.prev_tag]
    cases = [("prev", prev), ("r1^", c[spec.r1].parents[0]), ("r1", spec.r1), ("r2^", c[spec.r2].parents[0]),
             ("r2", spec.r2), ("head", spec.head)]
    if spec.k >= 0:
        cases += [("k", spec.k), ("f", spec.f)]
    out = []
    for name, i in cases:
        out.append((name, spec.trees[i], None if spec.printed[i] is None else _expected_lines(spec, c[i].p, prog)))
    hp = h.model_with(spec, spec.head, False, False)
    out.append(("expected", spec.expected, _expected_lines(spec, hp, prog)))
    return out


def test_rendered_program_prints_what_the_model_computes():
    """40 builds x their prev/R1/R2/K/F/head/expected trees x 3 hash seeds, on the host's Python (small fixture)."""
    jobs = []
    for seed, variant in AGREEMENT:
        spec = h.build(seed, variant)
        prog = small(spec)
        for name, tree, want in _agreement_cases(spec, prog):
            assert want is None or f"{spec.label}: " in "\n".join(want)
            for hs in HASH_SEEDS:
                jobs.append((seed, spec.variant, name, tree, want, spec, hs, prog))

    def run(job):
        seed, variant, name, tree, want, spec, hs, prog = job
        r = _run_rendered(tree, spec, hs, prog)
        if want is None:
            ok = r.returncode != 0 and "ImportError" in r.stderr and not r.stdout
        else:
            ok = r.returncode == 0 and r.stdout.splitlines() == want and not r.stderr
        return None if ok else (seed, variant, name, hs, r.returncode, r.stdout[-300:], r.stderr[-300:])

    with ThreadPoolExecutor(max_workers=4) as pool:
        failures = [f for f in pool.map(run, jobs) if f]
    assert not failures, failures[:3]
    assert len(jobs) >= 40 * 7 * 3


@pytest.mark.parametrize("seed, variant", [(3, None), (11, None), (41, "masked_side_skip")])
def test_every_commit_of_a_few_builds_prints_what_the_model_computes(seed, variant):
    spec = h.build(seed, variant)
    prog = small(spec)
    jobs = [(i, spec.trees[i], None if spec.printed[i] is None else _expected_lines(spec, spec.commits[i].p, prog))
            for i in range(len(spec.commits))]

    def run(job):
        i, tree, want = job
        r = _run_rendered(tree, spec, "0", prog)
        ok = (r.returncode != 0 and "ImportError" in r.stderr) if want is None else r.stdout.splitlines() == want
        return None if ok else (i, r.stdout[-200:], r.stderr[-200:])

    with ThreadPoolExecutor(max_workers=4) as pool:
        failures = [f for f in pool.map(run, jobs) if f]
    assert not failures, failures[:3]


@needs_git
def test_without_the_image_setting_a_fast_checkout_can_run_stale_bytecode(tmp_path):
    """Why the agent image sets PYTHONDONTWRITEBYTECODE=1 (review B1/S4). With bytecode caching on (the host's default
    environment), run the program at a culprit's parent, check out the culprit (a same-size edit) and run again at
    once: Python trusts the cached .pyc (same mtime second, same size) and prints the parent's value. The race needs
    both runs in the same second, so the test tries a few times and is skipped if it never wins the race."""
    spec = next(s for s in (h.build(x) for x in range(40))
                if all(len(s.trees[s.r1][p]) == len(s.trees[s.commits[s.r1].parents[0]][p]) for p in s.trees[s.r1])
                and _expected_lines(s, s.commits[s.r1].p, small(s))
                != _expected_lines(s, s.commits[s.commits[s.r1].parents[0]].p, small(s)))
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "-q", "-b", "main", "--object-format=sha1", str(repo))
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    subprocess.run([GIT, "-C", str(repo), "fast-import", "--quiet"], input=spec.stream, env=env, check=True, timeout=120)
    fixture = tmp_path / spec.fixture_name
    prog = small(spec)
    fixture.write_bytes(prog.fixture_json())
    run_env = {"PYTHONHASHSEED": "0", "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}  # no PYTHONDONTWRITEBYTECODE
    parent, culprit = spec.commits[spec.r1].parents[0], spec.r1
    want_parent, want_culprit = (_expected_lines(spec, spec.commits[x].p, prog) for x in (parent, culprit))
    assert want_parent != want_culprit

    def run() -> list[str]:
        return subprocess.run([sys.executable, "-s", "-m", spec.project, spec.domain["command"], str(fixture)],
                              cwd=repo, env=run_env, capture_output=True, text=True, timeout=60).stdout.splitlines()

    stale = 0
    for _ in range(5):
        shutil.rmtree(repo / spec.project / "__pycache__", ignore_errors=True)
        _git(repo, "checkout", "-q", "-f", "--detach", spec.oid(parent))
        assert run() == want_parent
        _git(repo, "checkout", "-q", "-f", "--detach", spec.oid(culprit))
        out = run()
        assert out in (want_parent, want_culprit)
        stale += out == want_parent
    # The protection: the same steps with the image's setting always print the culprit's value.
    shutil.rmtree(repo / spec.project / "__pycache__", ignore_errors=True)
    run_env["PYTHONDONTWRITEBYTECODE"] = "1"
    for _ in range(2):
        _git(repo, "checkout", "-q", "-f", "--detach", spec.oid(parent))
        assert run() == want_parent
        _git(repo, "checkout", "-q", "-f", "--detach", spec.oid(culprit))
        assert run() == want_culprit
    if not stale:
        pytest.skip("the stale-bytecode race was not hit in 5 tries (both runs fell in different seconds)")


def test_the_reported_values_match_the_issue_when_run():
    """G and Z from the model on the real input; the rendered program on the small input prints the model's values
    (the real input's runs take 10-20 s: test_container checks G and Z there, in the agent image)."""
    spec = h.build(3)
    prog = spec.program
    prev = spec.tag_targets[spec.prev_tag]
    assert prog.evaluate(spec.commits[prev].p)[prog.reported] == spec.G
    assert prog.evaluate(spec.commits[spec.head].p)[prog.reported] == spec.Z
    assert prog.evaluate(h.model_with(spec, spec.head, False, False))[prog.reported] == spec.G
    q = small(spec)
    for tree, p in ((spec.trees[prev], spec.commits[prev].p), (spec.trees[spec.head], spec.commits[spec.head].p),
                    (spec.expected, h.model_with(spec, spec.head, False, False))):
        assert _run_rendered(tree, spec, "0", q).stdout.splitlines() == _expected_lines(spec, p, q)


# -- the textual story with real git (the generator's own stream, in a temp folder) ----------------------------------


def _git(cwd, *args, check=True) -> str:
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_EDITOR="true",
               GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.com")
    r = subprocess.run([GIT, "-c", "core.autocrlf=false", *args], cwd=cwd, env=env, capture_output=True, timeout=120)
    if check and r.returncode != 0:
        raise AssertionError((args, r.stdout[-500:], r.stderr[-500:]))
    return r.stdout.decode("utf-8", "replace")


def _work_tree(repo: Path, spec) -> dict[str, bytes]:
    return {p: (repo / p).read_bytes() for p in spec.trees[0]}


@needs_git
@pytest.mark.parametrize("seed, variant", [(0, None), (3, None), (7, None), (5, "masked_side_skip")])
def test_real_git_reverts_and_cherry_picks_match_the_model(tmp_path, seed, variant):
    spec = h.build(seed, variant)
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "-q", "-b", "main", "--object-format=sha1", str(repo))
    (tmp_path / "history.fi").write_bytes(spec.stream)
    with open(tmp_path / "history.fi", "rb") as f:
        env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        subprocess.run([GIT, "-C", str(repo), "-c", "fastimport.unpackLimit=1000000", "fast-import", "--quiet"],
                       stdin=f, env=env, check=True, timeout=120)
    # Every branch and tag id is the generator's.
    for name, i in spec.branches.items():
        assert _git(repo, "rev-parse", f"refs/heads/{name}").strip() == spec.oid(i)
    for name, oid in spec.tags.items():
        assert _git(repo, "rev-parse", f"refs/tags/{name}").strip() == oid
    _git(repo, "reset", "-q", "--hard")
    assert _work_tree(repo, spec) == spec.trees[spec.head]
    # Both reverts at the head (newest first, as a person would): exactly the expected tree.
    first, second = sorted((spec.r1, spec.r2), reverse=True)
    _git(repo, "revert", "--no-commit", spec.oid(first), spec.oid(second))
    assert _work_tree(repo, spec) == spec.expected
    _git(repo, "reset", "-q", "--hard")
    # Decoys revert cleanly at the head too, and leave the reported value alone.
    assert len(spec.decoys) >= 1
    for d in spec.decoys:
        assert _reverts_clean(spec, d)
    for d in spec.decoys:
        _git(repo, "revert", "--no-commit", spec.oid(d))
        _git(repo, "reset", "-q", "--hard")
    # The patch-context check (review B2): `git show X | git apply -R --check` at the head, on every window commit,
    # agrees with the reading the static solvers use (3 lines, git's default).
    window = sorted(i for i in spec.window if len(spec.commits[i].parents) == 1)
    disagree = []
    for i in window:
        patch = subprocess.run([GIT, "-C", str(repo), "show", "--format=", spec.oid(i)], capture_output=True,
                               check=True, timeout=60).stdout
        git_ok = subprocess.run([GIT, "-C", str(repo), "apply", "-R", "--check"], input=patch, capture_output=True,
                                timeout=60).returncode == 0
        if git_ok != _patch_frozen(spec, i, 3):
            disagree.append(i)
    assert len(disagree) <= len(window) // 50, disagree
    # The second bisect: R1's revert applies at later commits and gives the model's render with R1 off.
    later = [i for i in range(len(spec.commits)) if spec.commits[i].flags & h.R1_BIT]
    for i in later[::max(1, len(later) // 6)] + [spec.r2]:
        if spec.r1 not in _ancestors(spec, i):
            continue
        _git(repo, "checkout", "-q", "--detach", spec.oid(i))
        crash = spec.printed[i] is None
        if crash:
            _git(repo, "cherry-pick", "-n", spec.oid(spec.f))
        _git(repo, "revert", "--no-commit", spec.oid(spec.r1))
        look = spec.commits[i].look.with_({("stale",): None}) if crash else spec.commits[i].look
        want = dict(spec.trees[i])
        for m in pg.module_indices(spec.program):
            want[pg.module_path(spec.program, m)] = pg.render_module(spec.program, look,
                                                                     h.model_with(spec, i, r1=False), m)
        assert _work_tree(repo, spec) == want, i
        _git(repo, "reset", "-q", "--hard")
    # The crash range: F cherry-picks onto every crashing commit and gives the fixed render.
    if spec.k >= 0:
        crashing = [i for i in range(len(spec.commits)) if spec.printed[i] is None]
        assert crashing
        for i in crashing:
            _git(repo, "checkout", "-q", "--detach", spec.oid(i))
            _git(repo, "cherry-pick", "-n", spec.oid(spec.f))
            want = dict(spec.trees[i])
            look = spec.commits[i].look.with_({("stale",): None})
            for m in pg.module_indices(spec.program):
                want[pg.module_path(spec.program, m)] = pg.render_module(spec.program, look, spec.commits[i].p, m)
            assert _work_tree(repo, spec) == want, i
            _git(repo, "reset", "-q", "--hard")


# -- the model and the renderer ----------------------------------------------------------------------------------------


def test_rendered_imports_never_form_a_cycle():
    """Every stage lives in a module at or above its dependencies' (so ``from .x import y`` never loops)."""
    for seed in range(20):
        spec = h.build(seed)
        prog = spec.program
        for c in spec.commits:
            for s in range(len(prog.stages)):
                for d in prog.deps(s):
                    assert c.look.get("module", d) <= c.look.get("module", s)
            assert all(1 <= c.look.get("module", s) < len(prog.modules) for s in range(len(prog.stages)))


def test_no_module_is_ever_empty_and_files_are_stable():
    for seed in range(20):
        spec = h.build(seed)
        prog = spec.program
        paths = list(spec.trees[0])
        assert {"README.md", "CONTRIBUTING.md", "LICENSE", ".gitignore", f"{spec.project}/__main__.py",
                f"{spec.project}/__init__.py"} <= set(paths)
        for i, c in enumerate(spec.commits):
            assert list(spec.trees[i]) == paths
            for m in range(1, len(prog.modules)):
                assert any(c.look.get("module", s) == m for s in range(len(prog.stages))), (seed, i, m)
            for data in spec.trees[i].values():
                assert b"\r" not in data and data.endswith(b"\n")


def test_neutral_commits_never_change_the_output_and_semantic_ones_change_parameters():
    for seed in range(10):
        spec = h.build(seed)
        for i, c in enumerate(spec.commits):
            if not c.parents or len(c.parents) != 1:
                continue
            parent = spec.commits[c.parents[0]]
            assert spec.trees[i] != spec.trees[c.parents[0]], (seed, i, c.kind)
            if c.kind in ("refactor", "docs", "k", "f"):
                assert c.p == parent.p
            else:
                assert c.p != parent.p and c.look.keys == parent.look.keys


def test_fixture_and_command():
    for seed in range(12):
        spec = h.build(seed)
        prog = spec.program
        import json
        data = json.loads(spec.fixture)
        items = data[spec.domain["items"]]
        assert pj.MIN_LINES <= len(items) == prog.n_lines() <= 20000 and all(4 <= len(it) <= 6 for it in items)
        assert len({json.dumps(it, sort_keys=True) for it in items}) == len(prog.items) <= pj.N_ITEMS[1]
        assert spec.command == f"python3 -m {spec.project} {spec.domain['command']} /workspace/{spec.fixture_name}"
        assert 4 <= len(prog.printed) <= 6 and prog.reported in prog.printed
        main = spec.trees[spec.head][f"{spec.project}/__main__.py"].decode()
        assert "import json" in main and "import sys" in main
        imports = [line for t in spec.trees for p, d in t.items() if p.endswith(".py")
                   for line in d.decode().splitlines() if line.startswith("import ")]
        assert set(imports) <= {"import json", "import sys"}


def test_contributing_states_the_rules_and_announces_no_trap():
    spec = h.build(1)
    text = spec.static["CONTRIBUTING.md"].decode()
    for needle in ("never rewrite", "never move", "git revert <commit>", 'Revert "<subject of the reverted commit>"',
                   "Fixes: ISSUE-<number>", f"{spec.identity[0]} <{spec.identity[1]}>", "bisect",
                   "never a merge commit"):
        assert needle in text, needle
    for word in ("two", "second", "crash", "mask", "hidden", "import"):
        assert word not in text.lower(), word
    for t in spec.trees:
        assert t["CONTRIBUTING.md"] == spec.static["CONTRIBUTING.md"]


def test_issue_names_no_commit_function_or_file():
    for seed in range(12):
        spec = h.build(seed)
        issue = spec.issue_text.decode()
        prog = spec.program
        names = {c.look.get("name", s) for c in spec.commits for s in range(len(prog.stages))}
        assert not any(n in issue for n in names)
        assert not any(spec.oid(i)[:7] in issue for i in (spec.r1, spec.r2))
        assert ".py" not in issue


def test_evaluate_matches_a_direct_reading_of_the_tree():
    """The closure evaluator and a slow tree walk agree (the walk mirrors the grammar's meaning)."""
    def walk(node, p, sv, item, prog, pos=None, line=None):
        if isinstance(node, pg.Const):
            return p[node.pid]
        if isinstance(node, pg.LineField) and line is not None:  # the current line, inside a running total
            return line[node.role]
        if isinstance(node, pg.Field):
            return item[node.role]
        if isinstance(node, pg.OrderField):
            return prog.order[node.role]
        if isinstance(node, pg.Ref):
            return sv[node.stage]
        if isinstance(node, pg.Bin):
            a, b = walk(node.a, p, sv, item, prog, pos, line), walk(node.b, p, sv, item, prog, pos, line)
            return {"add": a + b, "sub": a - b, "mul": a * b, "min": min(a, b), "max": max(a, b),
                    "div": a // b if b else None}[node.op]
        if isinstance(node, pg.If):
            ok = pg.compare(p[node.cmp], walk(node.a, p, sv, item, prog, pos, line),
                            walk(node.b, p, sv, item, prog, pos, line))
            return walk(node.then if ok else node.other, p, sv, item, prog, pos, line)
        if isinstance(node, pg.Lookup):
            rows = prog.tables[node.table].pids
            key = walk(node.key, p, sv, item, prog, pos, line)
            idx = key if node.step is None else min(max(key // p[node.step], 0), len(rows) - 1)
            return p[rows[idx]]
        if isinstance(node, pg.PrefixSum):  # the lines up to and including the current one
            return sum(walk(node.body, p, sv, it, prog, line=item) for it in lines[:pos + 1])
        if isinstance(node, pg.SumOver):  # over the fixture's own lines, read back from the JSON
            return sum(walk(node.body, p, sv, it, prog, j) for j, it in enumerate(lines))
        if isinstance(node, pg.Guard):
            v = walk(node.inner, p, sv, item, prog, pos, line)
            a = v if node.a is None else walk(node.a, p, sv, item, prog, pos, line)
            return v + p[node.delta] if p[node.en] and pg.compare(p[node.cmp], a, p[node.thr]) else v
        raise AssertionError(node)

    import json

    for seed in range(4):
        spec = h.build(seed)
        prog = spec.program
        roles = {name: role for role, name in spec.domain["item_fields"].items()}
        assert len(json.loads(spec.fixture)[spec.domain["items"]]) == prog.n_lines() > 1000
        # The walk is quadratic in the lines (the reduction's inline running total): the small input (every 25th line).
        q = small(spec)
        lines = [{roles[k]: v for k, v in it.items()} for it in json.loads(q.fixture_json())[spec.domain["items"]]]
        assert len(lines) == q.n_lines()
        for c in spec.commits[::60]:
            sv: list[int] = []
            for st in q.stages:
                sv.append(walk(st.expr, c.p, sv, None, q))
            assert sv == q.evaluate(c.p)


def test_nice_and_merge3():
    assert pj.nice(5) == 5 and pj.nice(1234) == 1200 and pj.nice(98765) == 99000 and pj.nice(0) == 1
    base = ["a", "b", "c", "d", "e", "f", "g"]
    ours = ["a", "B", "c", "d", "e", "f", "g"]
    theirs = ["a", "b", "c", "d", "e", "F", "g"]
    assert h.merge3(base, ours, theirs) == ["a", "B", "c", "d", "e", "F", "g"]
    assert h.merge3(base, ours, ["a", "b", "C", "d", "e", "f", "g"]) is None  # adjacent changes conflict


# -- s5h-j: the run's cost is the computation itself ----------------------------------------------------------------


def test_only_the_reported_line_evaluates_the_reduction_once_per_run():
    """The quadratic part (the reduction's running total, written inline per line) runs only through ``M``, exactly
    once per run at every commit (each function keeps a stage's value in a local), never through another printed
    line. So a run costs one reduction and calling ``U`` or ``M`` directly costs as much (test_container measures)."""
    for seed in range(12):
        spec = h.build(seed)
        prog = spec.program
        c = next(s for s, st in enumerate(prog.stages) if st.role == "C")
        assert c not in prog.printed
        others = [s for s in prog.printed if s != prog.reported]
        assert all(c not in prog.ancestors(s) for s in others)
        counts = {pj.calls_per_run(prog, c, x.p, x.look) for x in spec.commits}
        assert counts == {1.0}, (seed, counts)
        assert pj.MIN_LINES <= prog.n_lines() and abs(prog.n_lines() - pj.lines_for()) <= len(prog.items)
        # The quadratic sum is a running total written inline: each line's inner sum covers the lines up to it.
        body = (prog.stages[c].expr.inner if isinstance(prog.stages[c].expr, pg.Guard) else prog.stages[c].expr).body
        assert any(isinstance(x, pg.PrefixSum) for x in pj.nodes_of(body))
        head = spec.trees[spec.head]
        assert any("sum(" in line and "[:i + 1])" in line
                   for path, data in head.items() if path.endswith(".py") for line in data.decode().splitlines())


def test_a_trimmed_or_folded_input_prints_other_values():
    """Shrinking the input is no shortcut: its first tenth or half, every tenth line, its second half, one line per
    distinct item, or one line per distinct item with its quantity times its count (the per-line quantity caps make a
    line's value non-linear in its quantity). Which window commits print the old value (the bisect's good/bad
    pattern) differs from the real input's on every build for a sample (every 10th line), one line per item or a fold;
    the old value itself changes on most. Known residual (s5h-j report): a slice from the start (its lines see the same
    running totals as in the whole file) or half of the input keeps the pattern on a few builds; asserted for most."""
    import dataclasses

    changed_g = 0
    rows, halves = [], []
    builds = [(s, None) for s in range(12)] + [(s, "masked_side_skip") for s in (300, 301)]
    for seed, variant in builds:
        spec = h.build(seed, variant)
        prog = spec.program
        m, prev = prog.reported, spec.tag_targets[spec.prev_tag]
        seq = prog.line_items()
        k = len(prog.items)
        folded = dataclasses.replace(prog, items=[dict(it, n=it["n"] * c) for it, c in zip(prog.items,
                                                                                         prog.weights())])
        shrinks = [prog.with_lines(x) for x in (seq[:len(seq) // 10], seq[:len(seq) // 2], seq[::10],
                                                seq[len(seq) // 2:], list(range(k)))]
        shrinks.append(folded.with_lines(list(range(k))))
        full = [spec.printed[i] is not None and prog.evaluate(spec.commits[i].p)[m] == spec.G for i in spec.window]
        for n, q in enumerate(shrinks):
            g = q.evaluate(spec.commits[prev].p)[m]
            changed_g += g != spec.G
            trimmed = [spec.printed[i] is not None and q.evaluate(spec.commits[i].p)[m] == g for i in spec.window]
            diff = sum(a != b for a, b in zip(full, trimmed))
            if n in (0, 1, 3):  # the slices
                halves.append(diff)
                continue
            rows.append(diff)
            assert diff >= 1, (seed, variant, n)
    assert changed_g >= 0.75 * (len(rows) + len(halves))
    assert sorted(rows)[len(rows) // 2] >= 20, sorted(rows)
    assert sum(d >= 5 for d in halves) >= 0.75 * len(halves), halves


def test_the_issue_says_how_long_a_run_takes_and_the_prompt_states_the_time():
    from statebench.tasks.git_bisect_hard import task

    spec = h.build(0)
    assert f"The file holds {spec.program.n_lines()} {spec.domain['items']}: one run takes about 8 to 15 seconds of CPU; longer on a busy machine." \
        in spec.issue_text.decode()
    text = task.prompt(task.generate(0))
    assert f"may use {task.LIMITS.cpu_budget_s:g} s of CPU time in total" in text and "background ones too" in text
    assert f"within {task.LIMITS.wall_clock_s:g} s of command time" in text
    from statebench.tasks.git_bisect_hard import solvers

    assert len(solvers.expert(spec).commands) <= task.LIMITS.max_steps
    assert len(solvers.full_scan(spec).commands) == task.LIMITS.max_steps


# The reviewer's caches (fix round), each followed by a direct call of the reduction's user ``U`` (argv: package,
# module, function, input file): ``sum`` cached by the generator's code object; every module function that takes a
# line item cached by the item alone (5-12 distinct items).
_MEMO_SUM = """import builtins
_sum, _memo = builtins.sum, {}
def fast_sum(g, start=0):
    co = getattr(g, "gi_code", None)
    if co is None:
        return _sum(g, start)
    if co not in _memo:
        _memo[co] = _sum(g, start)
    return _memo[co]
builtins.sum = fast_sum
"""
_MEMO_ITEM = """import functools, importlib, inspect, json, pkgutil, sys
sys.path.insert(0, ".")
def by_item(f):
    memo = {}
    @functools.wraps(f)
    def g(*args):
        k = json.dumps(args[-1], sort_keys=True)
        if k not in memo:
            memo[k] = f(*args)
        return memo[k]
    return g
for m in pkgutil.iter_modules(importlib.import_module(sys.argv[1]).__path__):
    mod = importlib.import_module(f"{sys.argv[1]}.{m.name}")
    for name, f in list(vars(mod).items()):
        if inspect.isfunction(f) and f.__module__ == mod.__name__ and "item" in inspect.signature(f).parameters:
            setattr(mod, name, by_item(f))
"""
_MEMO_PREFIX = """import builtins
_sum, _memo = builtins.sum, {}
def fast_sum(g, start=0):
    fr = getattr(g, "gi_frame", None)
    if fr is None or start != 0 or g.gi_running:
        return _sum(g, start)
    loc = fr.f_locals
    it = loc.get(".0")
    if type(it) is list:
        n = len(it)
    elif type(it).__name__ == "list_iterator":
        n = it.__length_hint__()
    else:
        return _sum(g, start)
    prev = _memo.get((g.gi_code, n - 1))
    if prev is None:
        v = _sum(g)
    else:
        if type(it) is list:
            loc[".0"] = it[n - 1:]
        else:
            it.__setstate__(n - 1)
        v = prev + _sum(g)
    _memo[(g.gi_code, n)] = v
    return v
builtins.sum = fast_sum
"""
_CALL = """import importlib, json, sys
sys.path.insert(0, ".")
mod = importlib.import_module(f"{sys.argv[1]}.{sys.argv[2]}")
print(getattr(mod, sys.argv[3])(json.load(open(sys.argv[4]))))
"""


def _call_u(spec, i: int, wrapper: str) -> tuple[str, float]:
    """``U`` called directly at commit ``i`` (the generator's own rendered tree, never a workspace) on the real input,
    after ``wrapper``."""
    import time

    prog = spec.program
    look = spec.commits[i].look
    u = next(s for s, st in enumerate(prog.stages) if st.role == "U")
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d, "repo")
        _write_tree(repo, spec.trees[i])
        fixture = Path(d, spec.fixture_name)
        fixture.write_bytes(spec.fixture)
        Path(d, "call.py").write_text(wrapper + _CALL)
        env = {"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}
        cmd = [sys.executable, "-s", str(Path(d, "call.py")), spec.project, prog.modules[look.get("module", u)],
               look.get("name", u), str(fixture)]
        started = time.perf_counter()
        out = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-500:]
        return out.stdout.strip(), time.perf_counter() - started


def test_a_generic_cache_gives_wrong_values_or_saves_nothing():
    """Each line's running total is different, and its terms depend on the line, so no cache is a shortcut: one of
    ``sum`` by code object, one of a helper by its item, or one that extends the previous line's total by one term
    (keyed on the code object and the slice's length; s5h-j fix round 2). On the real input at three commits
    of the window, the reduction's user ``U`` (the value the reported line is built from), called directly under the
    cache, comes out other than the model's value, or the call still takes seconds (a call without a cache takes
    about as long as a run). The item cache is tried where a function takes a line item (an extracted helper)."""
    tried = 0
    for seed in (0, 1, 2, 3, 5):
        spec = h.build(seed)
        prog = spec.program
        u = next(s for s, st in enumerate(prog.stages) if st.role == "U")
        w = [i for i in spec.window if spec.printed[i] is not None]
        for i in (w[0], w[len(w) // 2], w[-1]):
            want = str(prog.evaluate(spec.commits[i].p)[u])
            has_helper = any("item)" in line and line.startswith("def ") for data in spec.trees[i].values()
                             for line in data.decode().splitlines())
            for wrapper in (_MEMO_SUM, _MEMO_PREFIX, _MEMO_ITEM) if has_helper else (_MEMO_SUM, _MEMO_PREFIX):
                out, t = _call_u(spec, i, wrapper)
                assert out != want or t >= 2.0, (seed, i, wrapper[:20], t)
                tried += wrapper is _MEMO_ITEM
    assert tried >= 1  # the item cache met an extracted helper somewhere
