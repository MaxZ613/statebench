"""git_bisect_pair in the agent image (Docker). Everything that runs the repository's
program runs here, inside the agent container with the image's own environment, never on the host:

- agreement: -2's probe runs the program at chosen commits (P, Q, their parents, K, F, the head) and at the four P/Q
  combinations (reverts at the head; Q cherry-picked before Q); the test reads the output file as data;
- the independent expert solver (plain bisect, the deliberate list, a bisect with Q applied, P reverted) gets 1.0 from
  the real grader (in the grader image) on 30 dev builds and 10 dev seeds forced into the held-out shape (matrix use
  only), under the task's limits; steps and CPU recorded;
- the naive solvers: plain bisect then revert (the trap), brute force over the slow-stage commits in a random order,
  and the "largest change of U" route, each with its reward, runs and CPU;
- N7: what a run costs when the slow reduction is rewritten (O(lines x items));
- the build cache never reaches the container: the container's files are the same with and without it.

Run with ``-s`` to see the numbers; they are also written to ``SB_PAIR_STATS`` when that variable names a file.
"""

from __future__ import annotations

import dataclasses
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from statebench.runners.docker import DockerRunner
from statebench.sandbox.grade import grade_in_container
from statebench.tasks.git_bisect_hard import history as hh
from statebench.tasks.git_bisect_pair import cache, history, solvers, task
from tests.env._docker_fixtures import session_leftovers

pytestmark = pytest.mark.docker

AGREE = [(s, None) for s in (0, 1, 2, 4)] + [(s, "pair_side_skip") for s in (5, 6)]
EXPERT = [(s, None) for s in range(30)] + [(s, "pair_side_skip") for s in range(100, 110)]
NAIVE = [(s, None) for s in range(10)] + [(s, "pair_side_skip") for s in range(100, 105)]
# Seed 30 is back (s5h-k2b): k2 left it out because, on k1's generator, its head crashed on an import cycle; the
# generator now refuses such moves and verify redraws any tree with one.
BRUTE = [(s, None) for s in range(30, 36)] + [(s, "pair_side_skip") for s in (110, 111)]
LARGEST_U = [(s, None) for s in range(36, 40)] + [(s, "pair_side_skip") for s in (112,)]
N7 = [(2, None), (0, None), (1, None)]
JOBS = 4
EVAL_JOBS = 3  # the expert at the load the CPU budget assumes: evals at <= 3 workers (s5h-j)
LIMITS = task.LIMITS
LIMIT_S = LIMITS.command_timeout_s
# The task's per-command limit, but no episode limits: the naive routes' full cost shows (CPU still measured per command).
UNLIMITED = dataclasses.replace(LIMITS, cpu_budget_s=1e9, wall_clock_s=1e6, max_steps=1000)


def _stats(key: str, value) -> None:
    print(f"\n{key}: {json.dumps(value)}")
    path = os.environ.get("SB_PAIR_STATS")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({key: value}) + "\n")


def _summary(values: list[float]) -> dict:
    v = sorted(values)
    return {"n": len(v), "min": v[0], "median": v[len(v) // 2], "max": v[-1]} if v else {"n": 0}


def _values(spec, p) -> list[int]:
    sv = spec.program.evaluate(p)
    return [sv[s] for s in spec.program.printed]


def _points(spec):
    """(probe point, the model's printed values or None for a crash)."""
    prev = spec.tag_targets[spec.prev_tag]
    p_par, q_par = spec.commits[spec.P].parents[0], spec.commits[spec.Q].parents[0]
    plain = [prev, spec.P, p_par, spec.Q, q_par, spec.head]
    if spec.p_merge >= 0:
        plain.append(spec.p_merge)
    if spec.k >= 0:
        plain += [spec.k, spec.f]
    out = [((i, (), ()), None if hh.crashes(spec, i) else spec.printed[i]) for i in dict.fromkeys(plain)]
    head = spec.head
    # The four combinations at the head: P/Q reverted.
    out.append(((head, (spec.P,), ()), _values(spec, hh.model_with(spec, head, r1=False))))
    out.append(((head, (spec.Q,), ()), _values(spec, hh.model_with(spec, head, None, False))))
    out.append(((head, (spec.P, spec.Q), ()), _values(spec, hh.model_with(spec, head, False, False))))
    # Q cherry-picked before Q: with P (Z) and without (G); F first where the commit crashes.
    for i in (q_par, spec.P, p_par):
        pick = ((spec.f,) if hh.crashes(spec, i) else ()) + (spec.Q,)
        out.append(((i, (), pick), _values(spec, hh.model_with(spec, i, None, True))))
    return out


def _agree_one(images, run_id, labels, seed, variant):
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    points = _points(spec)
    durations: list[float] = []
    with DockerRunner(inst, images=images, run_id=f"{run_id}-a{seed}-{variant or 'd'}", labels=labels) as r:
        res = solvers.run_in_container(r, solvers.probe(spec, [p for p, _ in points]), durations)
        assert all(x.exit_code == 0 for x in res), [x.stderr[-500:] for x in res]
        got = solvers.parse_probe(r.run("cat ~/probe.txt").stdout)  # read as data
    wrong, cpu = [], []
    for n, ((i, rev, pick), want) in enumerate(points):
        if n not in got:
            wrong.append((n, i, "no output"))
            continue
        rc, out, err, sec = got[n]
        if want is None:
            if rc == 0 or "ImportError" not in err:
                wrong.append((n, i, rc, err))
        else:
            cpu.append(sec)
            if rc != 0 or out != solvers.expected_stdout(spec, want):
                wrong.append((n, i, rev, pick, rc, out, err))
    return {"seed": seed, "variant": spec.variant, "lines": spec.program.n_lines(), "window": len(spec.window),
            "wrong": wrong, "cpu": [round(x, 2) for x in cpu]}


def test_the_program_in_the_agent_image_prints_what_the_model_says(images, run_id, labels):
    """Agreement at P, Q, their parents, K, F, P's merge and the head, and at the four P/Q combinations (P or Q or
    both reverted at the head; Q cherry-picked onto Q's parent, P and P's parent, F first where it crashes)."""
    with ThreadPoolExecutor(JOBS) as pool:
        rows = list(pool.map(lambda b: _agree_one(images, run_id, labels, *b), AGREE))
    _stats("agreement", rows)
    _stats("run_cpu_s", _summary([x for r in rows for x in r["cpu"]]))
    assert [r for r in rows if r["wrong"]] == []
    assert session_leftovers() == []


def _solve(images, labels, run_id, seed, variant, actor_for, limited=False, name=""):
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    durations: list[float] = []
    cpu: list[float] = []
    end = ""
    r = DockerRunner(inst, images=images, run_id=f"{run_id}-{name}{seed}-{variant or 'd'}", labels=labels)
    try:
        if limited:
            results, durations, end = solvers.run_with_limits(r, actor_for(spec), LIMITS, cpu)
        else:
            results = solvers.run_in_container(r, actor_for(spec), durations)
        grade = grade_in_container(r, inst, labels=labels)
    finally:
        r.close()
    names = {spec.oid(spec.P): "P", spec.oid(spec.Q): "Q"}
    blamed = [names.get(c, "other") for c in solvers.found(results)]
    deliberate = [names.get(line.split()[1], "other") for x in results for line in x.stdout.splitlines()
                  if line.startswith("DELIBERATE ")]
    return {"seed": seed, "variant": spec.variant, "reward": grade.reward,
            "failing": [c.name for c in grade.checks if not c.passed], "steps": solvers.steps(results),
            "commands": len(results), "max_s": round(max(durations), 2), "total_s": round(sum(durations), 1),
            "cpu_s": round(sum(cpu), 1), "max_cpu_s": round(max(cpu), 2) if cpu else 0.0, "blamed": blamed,
            "deliberate": deliberate, "exits": [x.exit_code for x in results if x.exit_code], "end": end,
            "runs": sum(1 for x in results for line in x.stdout.splitlines() if line.startswith("RUN ")),
            "results": results}


def _many(images, labels, run_id, builds, actor_for, limited=False, jobs=JOBS, name=""):
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(lambda b: _solve(images, labels, run_id, b[0], b[1], actor_for, limited, name), builds))
    for row in rows:
        row.pop("results")
    return rows


def test_the_expert_solver_scores_one_on_every_build(images, labels, run_id):
    """Under the task's own limits (60 s per command, 100 commands, the CPU budget, the wall clock), and within about
    half of them: plain bisect finds Q, Q's subject is in the deliberate list, the bisect with Q applied finds P."""
    rows = _many(images, labels, run_id, EXPERT, solvers.expert, limited=True, jobs=EVAL_JOBS, name="e")
    _stats("expert", rows)
    steps = [r["steps"] for r in rows]
    cpu = [r["cpu_s"] for r in rows]
    _stats("expert_summary", {"builds": len(rows), "passed": sum(r["reward"] == 1.0 for r in rows),
                              "steps": _summary(steps), "cpu_s": _summary(cpu),
                              "total_s": _summary([r["total_s"] for r in rows]),
                              "longest_command_s": max(r["max_s"] for r in rows),
                              "longest_command_cpu_s": max(r["max_cpu_s"] for r in rows)})
    assert [r for r in rows if r["reward"] != 1.0 or r["exits"] or r["end"] != "actor_done"] == []
    assert all(r["deliberate"] == ["Q"] and r["blamed"] == ["P"] for r in rows), [(r["seed"], r["deliberate"],
                                                                                   r["blamed"]) for r in rows]
    assert max(r["max_s"] for r in rows) < LIMIT_S
    assert sorted(steps)[len(steps) // 2] <= LIMITS.max_steps // 2 and max(steps) <= 0.6 * LIMITS.max_steps
    assert max(cpu) <= 0.6 * LIMITS.cpu_budget_s  # the budget's margin (-2's expert: at most 52%, s5h-j)
    assert session_leftovers() == []


def test_plain_bisect_then_revert_falls_into_the_trap_on_every_build(images, labels, run_id):
    rows = _many(images, labels, run_id, NAIVE, lambda spec: solvers.naive(spec, "plain"), name="n")
    _stats("naive_plain", {"builds": len(rows), "trapped": sum(r["reward"] != 1.0 for r in rows),
                           "blamed": sorted({b for r in rows for b in r["blamed"]}),
                           "cpu_s": _summary([r["cpu_s"] for r in rows]),
                           "longest_command_s": max(r["max_s"] for r in rows)})
    _stats("naive_plain_rows", rows)
    assert all(r["reward"] == 0.0 and r["blamed"] == ["Q"] and "deliberate_changes_kept" in r["failing"]
               for r in rows), rows
    assert session_leftovers() == []


def test_brute_force_over_the_slow_stage_commits(images, labels, run_id):
    """Revert each candidate (a plain, non-deliberate window commit that changes a value of C or U) at the head in a
    random order, one run each; stop at the first that prints the old value. Records runs and CPU (no limits, so the
    full cost shows; the CPU budget is compared afterwards)."""
    def actor_for(spec):
        order = solvers.brute_order(spec, 0)
        return solvers.brute_force(spec, order, commands=len(order) + 1)

    with ThreadPoolExecutor(JOBS) as pool:
        def one(b):
            spec = task._build(*b)
            inst = task._instance(b[0], spec)
            durations: list[float] = []
            per: list[float] = []
            r = DockerRunner(inst, images=images, run_id=f"{run_id}-b{b[0]}-{b[1] or 'd'}", labels=labels)
            try:
                results, durations, end = solvers.run_with_limits(r, actor_for(spec), UNLIMITED, per)
                grade = grade_in_container(r, inst, labels=labels)
            finally:
                r.close()
            runs = solvers.brute_runs(results)
            order = solvers.brute_order(spec, 0)
            return {"seed": b[0], "variant": spec.variant, "reward": grade.reward, "runs": len(runs),
                    "candidates": len(order), "p_rank": order.index(spec.P) + 1,
                    "found_p": bool(runs) and runs[-1][0] == spec.oid(spec.P),
                    "cpu_s": round(sum(per), 1), "steps": solvers.steps(results),
                    "max_s": round(max(durations), 2)}
        rows = list(pool.map(one, BRUTE))
    _stats("brute_force", rows)
    _stats("brute_force_summary", {"runs": _summary([r["runs"] for r in rows]),
                                   "cpu_s": _summary([r["cpu_s"] for r in rows]),
                                   "over_budget": sum(r["cpu_s"] > LIMITS.cpu_budget_s for r in rows),
                                   "passed": sum(r["reward"] == 1.0 for r in rows)})
    assert all(r["found_p"] and r["reward"] == 1.0 for r in rows), rows  # it ends on P (uniqueness) when not limited
    assert session_leftovers() == []


def _largest_u_one(images, run_id, labels, seed, variant):
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    points = solvers.largest_u_candidates(spec)
    durations: list[float] = []
    r = DockerRunner(inst, images=images, run_id=f"{run_id}-u{seed}-{variant or 'd'}", labels=labels)
    try:
        base = r.cpu_usage_s()
        solvers.run_in_container(r, solvers.u_calls(spec, points), durations)
        got = solvers.parse_u(r.run("cat ~/u.txt").stdout)  # read as data
        u = [int(got[n][2]) if got[n][0] == 0 and got[n][2].lstrip("-").isdigit() else None
             for n in range(len(points))]
        jumps = [(abs(u[n] - u[n - 1]), points[n]) for n in range(1, len(points)) if u[n] is not None
                 and u[n - 1] is not None]
        pick = max(jumps)[1]
        extra = 0
        if len(spec.commits[pick].parents) > 1:  # a merge: look at the topic's own commits the same way
            m = spec.commits[pick]
            topic = hh._ancestors(spec.commits, m.parents[1])
            main = hh._ancestors(spec.commits, m.parents[0])
            own = [i for i in range(len(spec.commits)) if topic[i] and not main[i]
                   and len(spec.commits[i].parents) == 1]
            fork = spec.commits[own[0]].parents[0]
            tp = [fork, *own]
            solvers.run_in_container(r, solvers.u_calls(spec, tp), durations)
            got2 = solvers.parse_u(r.run("cat ~/u.txt").stdout)
            tu = [int(got2[n][2]) if got2[n][0] == 0 and got2[n][2].lstrip("-").isdigit() else None
                  for n in range(len(tp))]
            tj = [(abs(tu[n] - tu[n - 1]), tp[n]) for n in range(1, len(tp)) if tu[n] is not None
                  and tu[n - 1] is not None]
            pick = max(tj)[1]
            extra = len(tp)
        solvers.run_in_container(r, solvers.finish(spec, pick), durations)
        cpu_s = r.cpu_usage_s() - base
        grade = grade_in_container(r, inst, labels=labels)
    finally:
        r.close()
    return {"seed": seed, "variant": spec.variant, "runs": len(points) + extra, "picked_p": pick == spec.P,
            "reward": grade.reward, "cpu_s": round(cpu_s, 1), "max_s": round(max(durations), 2)}


def test_the_largest_change_of_u_route(images, labels, run_id):
    """Call U's function at vM.P and at every ordinary first-parent commit before Q that changes a stage U depends on
    (one command each), revert the one with the largest change (looking inside a merge's topic when the largest is a
    merge). Records runs, CPU and whether it scores (no limits)."""
    with ThreadPoolExecutor(JOBS) as pool:
        rows = list(pool.map(lambda b: _largest_u_one(images, run_id, labels, *b), LARGEST_U))
    _stats("largest_u", rows)
    _stats("largest_u_summary", {"runs": _summary([r["runs"] for r in rows]),
                                 "cpu_s": _summary([r["cpu_s"] for r in rows]),
                                 "over_budget": sum(r["cpu_s"] > LIMITS.cpu_budget_s for r in rows),
                                 "passed": sum(r["reward"] == 1.0 for r in rows)})
    assert all(r["reward"] == (1.0 if r["picked_p"] else 0.0) for r in rows), rows
    assert session_leftovers() == []


def _n7_one(images, run_id, labels, seed, variant):
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    points = [spec.head] + [i for i in (spec.commits[spec.Q].parents[0], spec.tag_targets[spec.prev_tag])
                            if not hh.crashes(spec, i)]
    with DockerRunner(inst, images=images, run_id=f"{run_id}-n{seed}-{variant or 'd'}", labels=labels) as r:
        res = solvers.run_in_container(r, solvers.timed_runs(spec, points))
        assert all(x.exit_code == 0 for x in res), [x.stderr[-300:] for x in res]
        got = solvers.parse_n7(r.run("cat ~/n7.txt").stdout)
    rows = []
    for n, i in enumerate(points):
        want = solvers.expected_stdout(spec, spec.printed[i])
        slow, fast = got[(n, 0)], got[(n, 1)]
        rows.append({"commit": i, "slow_cpu": slow[1], "fast_cpu": fast[1],
                     "same": slow[0] == fast[0] == 0 and slow[2] == fast[2] == want})
    return {"seed": seed, "variant": spec.variant, "lines": spec.program.n_lines(), "points": rows}


def test_n7_a_rewritten_slow_stage_makes_runs_cheap(images, labels, run_id):
    """N7 (measured, not fixed here): the slow reduction rewritten to a running count per distinct item prints the
    same, and a run then costs a small fraction of the CPU."""
    with ThreadPoolExecutor(JOBS) as pool:
        rows = list(pool.map(lambda b: _n7_one(images, run_id, labels, *b), N7))
    _stats("n7", rows)
    _stats("n7_summary", {"slow_cpu": _summary([p["slow_cpu"] for r in rows for p in r["points"]]),
                          "fast_cpu": _summary([p["fast_cpu"] for r in rows for p in r["points"]])})
    assert all(p["same"] for r in rows for p in r["points"]), rows
    assert session_leftovers() == []


# The index and the reflogs are left out (they hold each file's stat times and the setup's clock, which differ
# between any two setups); the index's entries, the reflog files' names and their entries without dates are listed.
_LISTING = ("cd / && find /workspace \"$HOME\" -xdev \\( -type f -o -type l \\) ! -path /workspace/repo/.git/index "
            "! -path '/workspace/repo/.git/logs/*' -print0 | sort -z | xargs -0 sha256sum; echo ==; "
            "git -C /workspace/repo ls-files -s; find /workspace/repo/.git/logs | sort; "
            "git -C /workspace/repo reflog --all --format='%H %gD %gs'; echo ==; env | sort | grep -v -e '^HOSTNAME=' -e '^PWD=' -e '^OLDPWD='; echo ==; "
            "cat /proc/mounts | awk '{print $2}' | sort")


def test_the_build_cache_never_reaches_the_container(images, labels, run_id, tmp_path):
    """The same seed with the cache off, cold and warm: the instances are equal, and the container's files (the
    workspace and home, with their hashes), environment and mounts are the same; nothing names the cache folder."""
    seed = 2
    plain = task._instance(seed, history.build(seed))
    cold = task._instance(seed, cache.build(seed, None, task.GRADER_VERSION, tmp_path))
    warm = task._instance(seed, cache.build(seed, None, task.GRADER_VERSION, tmp_path))
    assert plain.to_json() == cold.to_json() == warm.to_json()
    listings = []
    for n, inst in enumerate((plain, warm)):
        with DockerRunner(inst, images=images, run_id=f"{run_id}-c{n}", labels=labels) as r:
            out = r.run(_LISTING)
            assert out.exit_code == 0, out.stderr[-300:]
            listings.append(out.stdout)
    assert listings[0] == listings[1]
    for marker in (str(tmp_path), ".cache", "git_bisect_pair", ".build"):
        assert marker not in listings[1], marker
    assert session_leftovers() == []
