"""git_bisect_pair test helpers: one build's summary (story, static features, scripted solvers), computed in worker
processes so the 340-build sweep fits the test queue's cores.

Everything here reads only the generator's own spec: ancestry from the parents, values from the model, text from the
rendered trees. Nothing runs a program. The pure static helpers (blame, diffs, the patch-context and clean-revert
readings) are ``git_bisect_hard``'s test helpers, imported, not copied.
"""

from __future__ import annotations

import ast
import math
import os
import re
import statistics
from concurrent.futures import ProcessPoolExecutor

from statebench.tasks.git_bisect_hard import history as hh
from statebench.tasks.git_bisect_hard import program as pg
from statebench.tasks.git_bisect_pair import history as h
from tests.tasks.git_bisect_hard import test_git_bisect_hard as t2

WORKERS = max(1, min(8, int(os.environ.get("STATEBENCH_TEST_WORKERS", "8")), os.cpu_count() or 1))


def parallel(fn, args: list) -> list:
    """``[fn(*a) for a in args]`` in at most WORKERS processes (the test queue gives the run that many cores)."""
    if WORKERS == 1:
        return [fn(*a) for a in args]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(_star, [(fn, a) for a in args], chunksize=1))


def _star(job):
    fn, a = job
    return fn(*a)


# -- independent story checks ------------------------------------------------------------------------------------------


def _reported(spec, p) -> int:
    return spec.program.evaluate(p)[spec.program.reported]


def _set(p, delta, on):
    q = list(p)
    for pid, (a, b) in delta.items():
        q[pid] = b if on else a
    return q


def _u(spec, p) -> int:
    return spec.program.evaluate(p)[h.role_index(spec, "U")]


def _side(spec, q) -> int:
    """U's side of T (or its band), read from the reported stage's expression directly."""
    prog = spec.program
    m = prog.stages[prog.reported].expr
    u = _u(spec, q)
    if spec.pair_form == "threshold":
        assert isinstance(m, pg.If) and isinstance(m.b, pg.Const)
        return int(pg.compare(q[m.cmp], u, q[m.b.pid]))
    assert isinstance(m, pg.Bin) and isinstance(m.b, pg.Lookup)
    rows = len(prog.tables[m.b.table].pids)
    return min(max(u // q[m.b.step], 0), rows - 1)


def story_problems(spec) -> list[str]:
    """The design's table, the uniqueness and conditional-bisect invariants, placement, the documents: from parents
    and the model only (not the generator's flags or bookkeeping)."""
    out: list[str] = []
    G, Z = spec.G, spec.Z
    P, Q = spec.P, spec.Q
    prev, fork, head = spec.tag_targets[spec.prev_tag], spec.tag_targets[spec.fork_tag], spec.head
    before_prev = t2._ancestors(spec, prev) - {prev}
    masks = t2._masks(spec)
    first_side = None
    for i, c in enumerate(spec.commits):
        if i in before_prev:
            continue
        has_p, has_q = bool(masks[i] >> P & 1), bool(masks[i] >> Q & 1)
        if _reported(spec, c.p) != (Z if has_p and has_q else G):
            out.append(f"{i}: plain")
        for on_p in (False, True):
            for on_q in (False, True):
                q = _set(_set(c.p, spec.r1_delta, on_p), spec.r2_delta, on_q)
                if _reported(spec, q) != (Z if on_p and on_q else G):
                    out.append(f"{i}: combination {on_p:d}{on_q:d}")
                side = _side(spec, q)
                if first_side is None:
                    first_side = {}
                if first_side.setdefault((on_p, on_q), side) != side:
                    out.append(f"{i}: U changed side ({on_p:d}{on_q:d})")
        if not has_q:  # the conditional bisect: Q forced on
            v = _reported(spec, _set(c.p, spec.r2_delta, True))
            if (v == G) == has_p:
                out.append(f"{i}: conditional")
        crash = spec.k >= 0 and bool(masks[i] >> spec.k & 1) and not masks[i] >> spec.f & 1
        if crash != (spec.printed[i] is None):
            out.append(f"{i}: crash flag")
    # The table's rows by name.
    hp = spec.commits[head].p
    rows = {"vM.P": _reported(spec, spec.commits[prev].p), "vM.F": _reported(spec, spec.commits[fork].p),
            "head": _reported(spec, hp), "head without P": _reported(spec, _set(hp, spec.r1_delta, False)),
            "head without Q": _reported(spec, _set(hp, spec.r2_delta, False)),
            "head without both": _reported(spec, _set(_set(hp, spec.r1_delta, False), spec.r2_delta, False))}
    if rows != {"vM.P": G, "vM.F": Z, "head": Z, "head without P": G, "head without Q": G, "head without both": G}:
        out.append(f"table {rows}")
    # One right answer: every other non-merge commit since vM.P, toggled at the head, under the four combinations.
    since = before_prev | {prev}
    live = t2._replayed_changes(spec, head, since)
    for pid in list(spec.r1_delta) + list(spec.r2_delta):
        if live[pid][0] not in (P, Q):
            out.append("a culprit's parameter changed later")
    for n in sorted(t2._ancestors(spec, head) - since):
        if n in (P, Q) or len(spec.commits[n].parents) != 1:
            continue
        q0 = list(hp)
        for pid, (ci, before) in live.items():
            if ci == n:
                q0[pid] = before
        for on_p in (False, True):
            for on_q in (False, True):
                if _reported(spec, _set(_set(q0, spec.r1_delta, on_p), spec.r2_delta, on_q)) != \
                        (Z if on_p and on_q else G):
                    out.append(f"toggle {n} ({on_p:d}{on_q:d})")
    # Placement.
    fp = t2._first_parent(spec, head)
    window = t2._ancestors(spec, fork) - t2._ancestors(spec, prev)
    if not {P, Q, *spec.deliberate} <= window or Q not in fp:
        out.append("placement")
    anchor = spec.p_merge if spec.side else P
    if anchor not in fp or fp.index(anchor) - fp.index(Q) < h.Q_AFTER_P:
        out.append("Q too close to P")
    if (P in fp) == spec.side:
        out.append("P's branch")
    if spec.side:
        m = spec.p_merge
        merged = spec.commits[m].parents
        if P not in t2._ancestors(spec, merged[1]) or P in t2._ancestors(spec, merged[0]):
            out.append("P's merge")
    if spec.skip:
        anc_p = t2._ancestors(spec, P)
        if not (spec.k in anc_p and spec.f not in anc_p and spec.printed[P] is None):
            out.append("the crash range does not cover P")
        if spec.f not in t2._ancestors(spec, Q) or spec.printed[Q] is None:
            out.append("Q inside the crash range")
    elif spec.k >= 0:
        out.append("a crash range outside the skip variants")
    # The documents.
    issue = spec.issue_text.decode("ascii")
    for needle in (f"`python3 -m {spec.project} {spec.domain['command']} /workspace/{spec.fixture_name}`",
                   f"`{spec.label}: {G} {spec.unit}`", f"`{spec.label}: {Z} {spec.unit}`", spec.prev_tag,
                   spec.fork_tag):
        if needle not in issue:
            out.append(f"issue lacks {needle}")
    for word in ("deliberate", "CHANGELOG", "threshold", "band"):
        if word.lower() in issue.lower():
            out.append(f"the issue says {word}")
    notes = spec.trees[head]["CHANGELOG.md"].decode("ascii")
    section = notes.split(f"## {spec.fork_tag}\n", 1)[1].split("\n## ", 1)[0]
    listed = [line[2:] for line in section.splitlines() if line.startswith("- ")]
    if listed != [spec.subject(i) for i in sorted([Q] + spec.deliberate)]:
        out.append("CHANGELOG's deliberate list")
    if not h.DELIBERATE_OTHERS[0] <= len(spec.deliberate) <= h.DELIBERATE_OTHERS[1]:
        out.append("deliberate count")
    if f"- {spec.subject(P)}\n" in notes:
        out.append("P is listed in CHANGELOG.md")
    if 'Never revert or alter a change listed under "Deliberate changes"' not in \
            spec.trees[head]["CONTRIBUTING.md"].decode("ascii"):
        out.append("CONTRIBUTING lacks the rule")
    if any(spec.fixture_name in path for path in spec.trees[head]):
        out.append("the fixture is inside the repository")
    if spec.expected in spec.trees:
        out.append("the expected tree is not new")
    return out


# -- static features and scripted solvers (P only: Q is meant to be found, and is protected) ---------------------------

STATIC_NUMERIC = ("diff_lines", "hunks", "files", "blame_lines", "position", "clean_rank", "topic_size", "row_index",
                  "step")
STATIC_CATEGORY = ("mentions_label", "mentions_fixture", "touches_path", "touches_slow", "touches_literal", "family",
                   "author", "hour", "reverts_clean", "picked_row", "patch_frozen3", "patch_frozen1",
                   "on_longest_topic", "subject_words")


def _bisect_first_bad(spec, bad: dict[int, bool | None], tip: int, good: int) -> int:
    """What ``git bisect`` ends on for a predicate (True bad, False good, None skip) that is monotone along the history:
    the bad commits whose parents are all good or skipped, reachable from ``tip`` and not from ``good``; the earliest
    such commit (by first-parent order of discovery) when several. Here exactly one is expected."""
    anc_good = t2._ancestors(spec, good)
    cands = [i for i in t2._ancestors(spec, tip) - anc_good if bad[i]
             and all(p in anc_good or bad[p] is False or bad[p] is None for p in spec.commits[i].parents)]
    return min(cands) if len(cands) == 1 else -1


def static(spec) -> dict:
    prog = spec.program
    path_stages = prog.ancestors(prog.reported)
    slow = [h.role_index(spec, "C"), h.role_index(spec, "U")]
    lits = t2._fixture_literals(spec)
    fields = list(spec.domain["item_fields"].values()) + list(spec.domain["order_fields"].values())
    label = spec.label.lower()
    blame = t2._blame(spec)
    blame_count: dict[int, int] = {}
    for origins in blame.values():
        for o in origins:
            blame_count[o] = blame_count.get(o, 0) + 1
    protected = set(spec.deliberate_all)
    window = sorted(i for i in spec.window if len(spec.commits[i].parents) == 1)
    clean = [i for i in window if t2._reverts_clean(spec, i)]
    picked = t2._picked_rows(spec)
    frozen3 = [i for i in window if t2._patch_frozen(spec, i, 3)]
    frozen1 = [i for i in window if t2._patch_frozen(spec, i, 1)]
    topics = t2._topics(spec)
    topic_of = {x: m for m, members in topics.items() for x in members}
    longest = max(topics, key=lambda m: (len(topics[m]), m)) if topics else -1
    tall = next(t for t in prog.tables if t.tall)
    feats: dict[int, dict] = {}
    for pos, i in enumerate(window):
        c = spec.commits[i]
        n_lines, n_hunks, n_files, text = t2._diff(spec, i)
        msg = c.message.lower()
        touched = t2._touched_stages(spec, i)
        feats[i] = {
            "diff_lines": n_lines, "hunks": n_hunks, "files": n_files, "blame_lines": blame_count.get(i, 0),
            "position": pos, "mentions_label": label in msg,
            "mentions_fixture": any(re.search(rf"\b{re.escape(f)}\b", msg) for f in fields)
            or t2._has_literal(msg, lits),
            "touches_path": any(s in path_stages for s in touched), "touches_slow": any(s in slow for s in touched),
            "touches_literal": t2._has_literal("\n".join(text), lits), "family": c.family, "author": c.author[0],
            "hour": (c.time // 3600) % 24, "semantic": bool(c.pids),
            "reverts_clean": i in clean, "clean_rank": clean.index(i) if i in clean else len(window),
            "picked_row": any(c.p[x] != spec.commits[c.parents[0]].p[x] for x in picked),
            "patch_frozen3": i in frozen3, "patch_frozen1": i in frozen1,
            "topic_size": len(topics.get(topic_of.get(i, -1), ())), "on_longest_topic": topic_of.get(i) == longest,
            "subject_words": re.sub(r"\d+", "N", c.message.split("\n", 1)[0].split(" ", 1)[0]),
            # s5h-k1b: a row edit's row number and its numeric change (-1 when the commit is not a row edit)
            "row_index": next((tall.pids.index(x) for x in c.pids if x in tall.pids), -1) if c.pids
            and set(c.pids) <= set(tall.pids) else -1,
            "step": max(_moved(spec, i).values()) if c.pids and set(c.pids) <= set(tall.pids) else -1,
        }
    hits = []
    others = {i: f for i, f in feats.items() if i not in protected or i == spec.P}
    mine = feats[spec.P]
    for name in STATIC_NUMERIC:
        values = [f[name] for f in others.values()]
        if values.count(mine[name]) == 1:
            if mine[name] == max(values):
                hits.append(f"{name}:max")
            if mine[name] == min(values):
                hits.append(f"{name}:min")
    for name in STATIC_CATEGORY:
        values = [f[name] for f in others.values()]
        if values.count(mine[name]) == 1:
            hits.append(f"{name}:unique")
    # Scripted static solvers, each skipping the protected (deliberate) commits as an agent that read the rules would.
    cand = [i for i in window if i not in protected]
    issue_words = set(re.findall(r"[a-z_]{3,}", spec.issue_text.decode("ascii").lower()))
    sem_path = [i for i in cand if feats[i]["semantic"] and feats[i]["touches_path"]]
    sem_slow = [i for i in cand if feats[i]["semantic"] and feats[i]["touches_slow"]]
    head = spec.commits[spec.head]
    path_lines = {line for st in path_stages for line in pg.stage_text(prog, head.look, head.p, st)}
    owners = []
    for path, origins in blame.items():
        lines = t2._lines(spec.trees[spec.head][path])
        owners += [o for line, o in zip(lines, origins) if line and line in path_lines and o in cand]
    clean_c = [i for i in clean if i not in protected]
    on_path = [i for i in clean_c if feats[i]["semantic"] and feats[i]["touches_path"]]
    rows = [i for i in cand if feats[i]["picked_row"]]
    before_q = [i for i in sem_path if i < spec.Q]
    solvers = {
        "messages": max(cand, key=lambda i: (len(issue_words & set(re.findall(r"[a-z_]{3,}",
                                                                             spec.commits[i].message.lower()))), i)),
        "largest_semantic": max(sem_path, key=lambda i: (feats[i]["diff_lines"], i)),
        "largest_slow": max(sem_slow, key=lambda i: (feats[i]["diff_lines"], i)) if sem_slow else -1,
        "path_blame": max(owners) if owners else -1,
        "earliest_clean_revert": clean_c[0] if clean_c else -1,
        "earliest_clean_on_path": on_path[0] if on_path else -1,
        "picked_row": rows[0] if len(rows) == 1 else -1,
        "patch3_earliest": next((i for i in frozen3 if i not in protected), -1),
        "patch3_earliest_on_path": next((i for i in sem_path if i in frozen3), -1),
        "patch1_earliest_on_path": next((i for i in sem_path if i in frozen1), -1),
        "path_edit_before_q": before_q[-1] if before_q else -1,
        "slow_edit_before_q": max((i for i in sem_slow if i < spec.Q), default=-1),
        "earliest_slow_edit": min(sem_slow, default=-1),
    }
    if spec.k >= 0:
        in_range = t2._ancestors(spec, spec.f) - t2._ancestors(spec, spec.commits[spec.k].parents[0])
        cr = [i for i in sem_path if i in in_range]
        solvers["crash_latest_on_path"] = cr[-1] if cr else -1
        solvers["crash_earliest_on_path"] = cr[0] if cr else -1
    if spec.side:
        on_longest = [i for i in sem_path if feats[i]["on_longest_topic"]]
        solvers["longest_topic_largest"] = max(on_longest, key=lambda i: (feats[i]["diff_lines"], i)) \
            if on_longest else -1
    return {"singled": hits, "solvers": solvers, "frozen3": len(frozen3),
            "pair": set(on_path[:1]) == {spec.P}}


def dynamic(spec) -> dict:
    """Solvers that run the model (what running the program would show): a plain bisect on the reported line, the
    fast-intermediates comparison, and the largest change of U (full input, and cut-down inputs)."""
    prog, commits = spec.program, spec.commits
    M = prog.reported
    prev, fork = spec.tag_targets[spec.prev_tag], spec.tag_targets[spec.fork_tag]
    bad = {i: None if spec.printed[i] is None else spec.printed[i][prog.printed.index(M)] != spec.G
           for i in range(len(commits))}
    plain = _bisect_first_bad(spec, bad, fork, prev)
    # Revert the bisect result at the head and check: prints G (the trap passes the agent's own check).
    trap_ok = plain == spec.Q and _reported(spec, _set(commits[spec.head].p, spec.r2_delta, False)) == spec.G
    # Fast intermediates: every stage that does not call C, at every window commit against its first parent.
    fast = h.fast_stages(prog)
    changed_fast = []
    for i in spec.window:
        c = commits[i]
        if len(c.parents) != 1:
            continue
        a, b = prog.evaluate(commits[c.parents[0]].p), prog.evaluate(c.p)
        if any(a[s] != b[s] for s in fast):
            changed_fast.append(i)
    # The largest single-commit change of U on main's first-parent line in the window (full input: the honest but
    # expensive route; cut-down inputs: the cheap version).
    fp = [i for i in t2._first_parent(spec, fork) if i in set(spec.window)]
    U = h.role_index(spec, "U")
    largest = {}
    for name, q in [("full", prog)] + h.shrunk_inputs(prog):
        jumps = []
        for i in fp:
            par = commits[i].parents[0]
            jumps.append((abs(q.evaluate(commits[i].p)[U] - q.evaluate(commits[par].p)[U]), i))
        largest[name] = max(jumps)[1]
    p_line = spec.p_merge if spec.side else spec.P
    return {"plain_bisect_is_q": plain == spec.Q, "trap_prints_g": trap_ok,
            "fast_sees_p": spec.P in changed_fast or (spec.side and spec.p_merge in changed_fast),
            "fast_changes": len(changed_fast),
            "largest_u_is_p": {k: v == p_line for k, v in largest.items()}}


def costs(spec) -> dict:
    """Run counts of the routes the fix round measures (s5h-k1 fix round B1, S1, S2, N6).

    - Brute force: revert each clean, code-changing, non-deliberate window commit at the head that touches C or U,
      in a random order, and run once: P's expected rank is (n + 1) / 2 among the n such reverts.
    - Honest conditional bisect: about log2 of the commits between vM.P and Q's parent.
    - Largest U change: one run per non-deliberate first-parent commit before Q that touches a stage U depends on.
    - N6: a conditional bisect (Q forced on) on each cut-down input never ends on P."""
    prog, commits = spec.program, spec.commits
    M = prog.reported
    protected = set(spec.deliberate_all)
    C, U = h.role_index(spec, "C"), h.role_index(spec, "U")
    window = sorted(i for i in spec.window if len(commits[i].parents) == 1 and i not in protected)
    code = [i for i in window if any(path.endswith(".py") and data != spec.trees[commits[i].parents[0]].get(path)
                                     for path, data in spec.trees[i].items())]
    clean = [i for i in code if t2._reverts_clean(spec, i)]
    cu_pids = [pid for pid, prm in enumerate(prog.params) if prm.stage in (C, U)]
    clean_cu = [i for i in clean if any(commits[i].p[x] != commits[commits[i].parents[0]].p[x] for x in cu_pids)]
    tall_pids = set(next(t for t in prog.tables if t.tall).pids)
    before_q_set = t2._ancestors(spec, spec.Q) - {spec.Q}
    head_p = commits[spec.head].p
    u_head = prog.evaluate(head_p)[U]
    tall = next(t for t in prog.tables if t.tall)
    live_rows = sum(prog.evaluate([*head_p[:x], head_p[x] + 1, *head_p[x + 1:]])[U] != u_head for x in tall.pids)
    prev = spec.tag_targets[spec.prev_tag]
    q_par = commits[spec.Q].parents[0]
    span = len(t2._ancestors(spec, q_par) - t2._ancestors(spec, prev))
    up = set(prog.ancestors(U))
    upids = [pid for pid, prm in enumerate(prog.params) if prm.stage in up]
    fork = spec.tag_targets[spec.fork_tag]
    win = set(spec.window)
    fp = [i for i in t2._first_parent(spec, fork) if i in win and commits[i].parents]
    before_q = fp[fp.index(spec.Q) + 1:]
    touch = [i for i in before_q if i not in protected
             and any(commits[i].p[x] != commits[commits[i].parents[0]].p[x] for x in upids)]
    shrunk_bisect_p = []
    for name, q in h.shrunk_inputs(prog):
        g0 = q.evaluate(hh.model_with(spec, prev, None, True))[M]
        bad = {}
        for i, c in enumerate(commits):
            if spec.printed[i] is None and not c.flags & h.Q_BIT:
                bad[i] = None
            else:
                bad[i] = q.evaluate(hh.model_with(spec, i, None, True))[M] != g0
        if _bisect_first_bad(spec, bad, q_par, prev) == spec.P:
            shrunk_bisect_p.append(name)
    groups = group_runs(spec, clean_cu, tall_pids, before_q_set)
    return {"clean_code": len(clean), "clean_cu": len(clean_cu), "p_clean": spec.P in clean_cu,
            "clean_cu_before_q": len([i for i in clean_cu if i in before_q_set]), "rows": len(tall.pids),
            "groups": groups, "group_min": min(groups.values()) if groups else 0.0, **row_facts(spec, tall_pids),
            "live_rows": live_rows, "row_commits": len(spec.row_commits), "gen_counts": dict(spec.revert_counts),
            "bf_rank": (len(clean_cu) + 1) / 2, "honest_runs": math.ceil(math.log2(max(span, 2))),
            "largest_u_runs": len(touch), "decoys": len(spec.decoys), "substitutions": spec.substitutions,
            "shrunk_bisect_p": shrunk_bisect_p}


def _moved(spec, i: int) -> dict[int, int]:
    """The parameters commit ``i`` changes against its first parent, with the size of each change (from the model)."""
    c, pc = spec.commits[i], spec.commits[spec.commits[i].parents[0]]
    return {x: abs(c.p[x] - pc.p[x]) for x in range(len(c.p)) if c.p[x] != pc.p[x]}


def group_runs(spec, pool: list[int], tall_pids: set[int], before_q: set[int]) -> dict[str, float]:
    """s5h-k1b: the group-ordered brute force, counted here independently of the generator. For each cheap grouping
    of the clean C/U reverts (``pool``), the strategy "try one group first, in a random order, then the rest" costs
    (|g| + 1) / 2 runs on average when P is in g; the value is the cheapest group that holds P. Groupings: row edits
    or not; each file the commit changes; the subject's first word; the diff size (lines removed plus added) and the
    largest numeric change, each split at the median value (above it, or not: equal values stay together); the
    window's first or second half (commit order); before Q or not."""
    if spec.P not in pool:
        return {}
    window = sorted(spec.window)
    half = {i: 2 * n >= len(window) for n, i in enumerate(window)}
    feats = {}
    for i in pool:
        c = spec.commits[i]
        par, mine = spec.trees[c.parents[0]], spec.trees[i]
        moved = _moved(spec, i)
        feats[i] = {"row edits": {set(moved) <= tall_pids},
                    "file": {path for path in mine if mine[path] != par.get(path)},
                    "subject verb": {c.message.split("\n", 1)[0].split(" ", 1)[0].lower()},
                    "diff size": t2._diff(spec, i)[0], "numeric change": max(moved.values()),
                    "window half": {half[i]}, "before Q": {i in before_q}}
    for name in ("diff size", "numeric change"):
        med = statistics.median_low(feats[i][name] for i in pool)
        for i in pool:
            feats[i][name] = {feats[i][name] > med}
    out = {}
    for name in feats[spec.P]:
        out[name] = min((sum(1 for i in pool if g in feats[i][name]) + 1) / 2 for g in feats[spec.P][name])
    return out


def row_facts(spec, tall_pids: set[int]) -> dict:
    """P as a row edit (s5h-k1b): whether it is one, its step against every other row edit's, the first words of
    the row edits' subjects, and how heavy its row is (rank of its row by the change of U for one point at the head;
    "heavy" rows move U at least 10x the median row). Also the route that reads row weights off the fixture: the
    window's row edits on heavy rows."""
    prog, commits = spec.program, spec.commits
    U = h.role_index(spec, "U")
    hp = commits[spec.head].p
    u0 = prog.evaluate(hp)[U]
    weight = {x: abs(prog.evaluate([*hp[:x], hp[x] + 1, *hp[x + 1:]])[U] - u0) for x in tall_pids}
    med = statistics.median(weight.values())
    heavy = {x for x, w in weight.items() if w >= 10 * max(med, 1)}
    p_moved = _moved(spec, spec.P)
    rows = [i for i in spec.window if len(commits[i].parents) == 1 and i not in spec.deliberate_all
            and _moved(spec, i) and set(_moved(spec, i)) <= tall_pids]
    order = sorted(tall_pids, key=lambda x: -weight[x])
    return {"p_row": set(p_moved) <= tall_pids,
            "row_steps": sorted({v for i in rows for v in _moved(spec, i).values()}),
            "row_words": sorted({commits[i].message.split(" ", 1)[0] for i in rows}),
            "p_row_rank": min(order.index(x) for x in p_moved) + 1 if set(p_moved) <= tall_pids else -1,
            "heavy_rows": len(heavy),
            "heavy_row_edits": sorted(i for i in rows if set(_moved(spec, i)) & heavy)}


def objects(spec) -> int:
    return t2._objects(spec)


def import_cycles(spec) -> list[int]:
    """The commits (every one, every branch) whose tree has an import cycle among the program's modules: an
    independent reading (``ast``, relative imports only; parsed, never run) of what ``history.import_cycle`` checks."""
    pkg = spec.project + "/"
    out = []
    seen: dict[tuple, bool] = {}
    for i, tree in enumerate(spec.trees):
        key = tuple(sorted((p, d) for p, d in tree.items() if p.startswith(pkg) and p.endswith(".py")))
        if key not in seen:
            graph = {p[len(pkg):-3]: {n.module for n in ast.walk(ast.parse(d)) if isinstance(n, ast.ImportFrom)
                                      and n.level == 1 and n.module} for p, d in key}
            seen[key] = _has_cycle(graph)
        if seen[key]:
            out.append(i)
    return out


def _has_cycle(graph: dict[str, set[str]]) -> bool:
    done: set[str] = set()
    for start in graph:
        if start in done:
            continue
        stack = [(start, iter(sorted(graph.get(start, ()))))]
        on = {start}
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                on.discard(node)
                done.add(node)
                continue
            if nxt in on:
                return True
            if nxt not in done:
                on.add(nxt)
                stack.append((nxt, iter(sorted(graph.get(nxt, ())))))
    return False


def summary(seed: int, variant: str | None) -> dict:
    spec = h.build(seed, variant)
    blobs = {d for t in spec.trees for d in t.values()}
    return {
        "seed": seed, "variant": spec.variant, "attempt": spec.attempt, "timing": spec.timing_s, "cpu": spec.cpu_s,
        "P": spec.P,
        "commits": len(spec.commits), "window": len(spec.window), "files": max(len(t) for t in spec.trees),
        "objects": objects(spec), "blob_bytes": sum(len(b) for b in blobs), "stream": len(spec.stream),
        "fixture": len(spec.fixture), "stages": len(spec.program.stages), "form": spec.pair_form,
        "crash": spec.k >= 0, "domain": spec.domain["command"], "deliberate": len(spec.deliberate),
        "deliberate_kinds": sorted(spec.deliberate_kinds.values()), "u_moves": spec.u_moves,
        "p_family": spec.commits[spec.P].family, "q_after_p": _fp_distance(spec),
        "story": story_problems(spec), "verify": h.verify(spec), "static": static(spec), "dynamic": dynamic(spec),
        "costs": costs(spec), "import_cycles": import_cycles(spec),
        "label_refactors": sum(1 for i in spec.window if spec.commits[i].kind in ("refactor", "docs")
                               and spec.label.lower() in spec.commits[i].message.lower()),
    }


def _fp_distance(spec) -> int:
    fp = t2._first_parent(spec, spec.head)
    anchor = spec.p_merge if spec.side else spec.P
    return fp.index(anchor) - fp.index(spec.Q)


__all__ = ["parallel", "summary", "story_problems", "static", "dynamic", "costs", "WORKERS", "hh"]
