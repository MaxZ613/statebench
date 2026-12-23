"""git_bisect_hard in the agent image (Docker). Everything that runs the
repository's program runs here, inside the agent container with the image's own environment, never on the host:

- agreement: a probe actor runs the program at chosen commits (and with commits reverted or cherry-picked without
  committing) and writes the outputs to a file; the test reads that file as data and compares it with the model;
- the independent expert solver (``solvers.expert``) gets 1.0 from the real grader (in the grader image) on 30 dev
  builds and 10 dev seeds forced into the held-out shape (matrix checks only);
- the naive solvers' trap rates (plain bisect, a crash counted as bad, a bisect on the whole output);
- s5h-j: what one run costs (about 10-19 s of CPU, per variant), what calling the internals costs against a run, the limits
  arithmetic (a scan of the window against the command time), and the full-scan solver running out of time.

Run with ``-s`` to see the measured numbers (steps, command times, trap rates); they are also written to
``SB_BISECT_STATS`` when that variable names a file.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from statebench.runners.docker import DockerRunner
from statebench.sandbox.grade import grade_in_container
from statebench.tasks.git_bisect_hard import history, solvers, task
from tests.env._docker_fixtures import session_leftovers

pytestmark = pytest.mark.docker

AGREE = [(s, None) for s in (0, 3, 7, 10, 14, 16)] + [(s, "masked_side_skip") for s in (1, 2)]
EXPERT = [(s, None) for s in range(30)] + [(s, "masked_side_skip") for s in range(100, 110)]
NAIVE = [(s, None) for s in range(10)] + [(s, "masked_side_skip") for s in range(100, 105)]  # s5h-j: 15 (was 30)
FULL_SCAN = [(s, None) for s in range(20, 24)] + [(s, "masked_side_skip") for s in (110, 111)]
JOBS = 8
EVAL_JOBS = 3  # the expert and the full scan run at the load the CPU budget assumes: evals at <= 3 workers (s5h-j)
AGREE_JOBS = 4  # the run-cost measurement: fewer containers at once, so they do not slow each other down
LIMITS = task.LIMITS
LIMIT_S = LIMITS.command_timeout_s
# One run's CPU seconds: about 8-13 s alone, up to 20.4 s with 8 containers at once, 6.98 s at a fast moment (s5h-j
# full suite). Floor: the smallest window (156 commits) x 6 s still exceeds the 800 s budget.
RUN_S = (6.0, 25.0)


def _stats(key: str, value) -> None:
    print(f"\n{key}: {json.dumps(value)}")
    path = os.environ.get("SB_BISECT_STATS")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({key: value}) + "\n")


def _values(spec, p) -> list[int]:
    sv = spec.program.evaluate(p)
    return [sv[s] for s in spec.program.printed]


def _points(spec) -> list[tuple[tuple[int, tuple[int, ...], tuple[int, ...]], list[int] | None]]:
    """(probe point, the model's printed values or None for a crash)."""
    prev = spec.tag_targets[spec.prev_tag]
    plain = [prev, spec.r1, spec.commits[spec.r1].parents[0], spec.r2, spec.commits[spec.r2].parents[0], spec.head]
    if spec.r2_merge >= 0:
        plain.append(spec.r2_merge)
    if spec.k >= 0:
        plain += [spec.k, spec.f]
    out = [((i, (), ()), None if history.crashes(spec, i) else spec.printed[i]) for i in dict.fromkeys(plain)]
    head = spec.head
    out.append(((head, (spec.r1,), ()), _values(spec, history.model_with(spec, head, r1=False))))
    out.append(((head, (spec.r1, spec.r2), ()), _values(spec, history.model_with(spec, head, False, False))))
    if spec.k >= 0:
        crashing = [i for i in range(len(spec.commits)) if history.crashes(spec, i)]
        c = crashing[len(crashing) // 2]
        out.append(((c, (), (spec.f,)), _values(spec, spec.commits[c].p)))
        after_r1 = [i for i in crashing if spec.commits[i].flags & history.R1_BIT]
        if after_r1:  # the second bisect's state inside the crash range: F picked, R1 reverted
            i = after_r1[-1]
            out.append(((i, (spec.r1,), (spec.f,)), _values(spec, history.model_with(spec, i, r1=False))))
    return out


def _agree_one(images, run_id, labels, seed, variant):
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    points = _points(spec)
    durations: list[float] = []
    calls: list[float] = []
    with DockerRunner(inst, images=images, run_id=f"{run_id}-a{seed}-{variant or 'd'}", labels=labels) as r:
        res = solvers.run_in_container(r, solvers.probe(spec, [p for p, _ in points]), durations)
        assert all(x.exit_code == 0 for x in res), [x.stderr[-500:] for x in res]
        got = solvers.parse_probe(r.run("cat ~/probe.txt").stdout)  # read as data
        internal = solvers.run_in_container(r, solvers.internal_calls(spec, spec.head), calls)
        # The image's own setting: no byte-code cache was written by any run.
        assert r.run("find repo -name __pycache__ -o -name '*.pyc'").stdout == ""
        assert r.run('printf %s "$PYTHONDONTWRITEBYTECODE"').stdout == "1"
    wrong = []
    runs, cpu = [], []
    for n, ((i, rev, pick), want) in enumerate(points):
        if n not in got:
            wrong.append((n, i, "no output"))
            continue
        rc, out, err, sec = got[n]
        if want is None:
            if rc == 0 or "ImportError" not in err:
                wrong.append((n, i, rc, err))
        else:
            runs.append(durations[n + 1])
            cpu.append(sec)
            if rc != 0 or out != solvers.expected_stdout(spec, want):
                wrong.append((n, i, rev, pick, rc, out, err))
    prog = spec.program
    sv = prog.evaluate(spec.commits[spec.head].p)
    roles = {st.role: s for s, st in enumerate(prog.stages)}
    head_n = next(n for n, (point, _) in enumerate(points) if point == (spec.head, (), ()))
    return {"seed": seed, "variant": spec.variant, "lines": prog.n_lines(), "window": len(spec.window),
            "wrong": wrong, "runs": [round(x, 2) for x in runs], "cpu": [round(x, 2) for x in cpu],
            "head_run_s": round(durations[1 + head_n], 2), "head_cpu_s": got[head_n][3],
            "internal_s": [round(x, 2) for x in calls], "internal_cpu": [solvers.cpu_of(x.stderr) for x in internal],
            "internal_out": [x.stdout.strip() for x in internal],
            "internal_want": [str(sv[roles["U"]]), str(sv[roles["M"]])]}


def test_the_program_in_the_agent_image_prints_what_the_model_says_and_costs_10_to_20_s(images, run_id, labels):
    """Agreement on the real input at prev/R1/R2/K/F/head and with commits reverted or picked; each run's cost
    (one command per run); the internals probe's cost; the limits arithmetic from the measured times."""
    with ThreadPoolExecutor(AGREE_JOBS) as pool:
        rows = list(pool.map(lambda b: _agree_one(images, run_id, labels, *b), AGREE))
    _stats("agreement", rows)
    assert [r for r in rows if r["wrong"]] == []
    # One run's cost, per variant: CPU seconds (bash's ``time``; the wall clock also depends on how busy the host
    # is, and is at least the CPU time on one CPU). Both recorded.
    by_variant: dict[str, list[float]] = {}
    wall: dict[str, list[float]] = {}
    for r in rows:
        by_variant.setdefault(r["variant"], []).extend(r["cpu"])
        wall.setdefault(r["variant"], []).extend(r["runs"])
    _stats("run_cost_by_variant", {v: {"runs": len(x), "cpu_min": min(x), "cpu_median": sorted(x)[len(x) // 2],
                                       "cpu_max": max(x), "wall_min": min(wall[v]),
                                       "wall_median": sorted(wall[v])[len(x) // 2], "wall_max": max(wall[v])}
                                   for v, x in by_variant.items()})
    assert all(RUN_S[0] <= t <= RUN_S[1] for r in rows for t in r["cpu"]), [(r["seed"], r["cpu"]) for r in rows]
    # The internals probe prints the model's values and is not much cheaper than a run: U (the unmasked
    # intermediate) and a run each evaluate the reduction once; M is the run minus the cheap lines.
    assert all(r["internal_out"] == r["internal_want"] for r in rows), rows
    assert all(r["internal_cpu"][0] >= 0.6 * r["head_cpu_s"] and r["internal_cpu"][1] >= 0.6 * r["head_cpu_s"]
               for r in rows), [(r["seed"], r["internal_cpu"], r["head_cpu_s"]) for r in rows]
    # The limits arithmetic: running the program (or the cheapest internal probe) once at every window commit, at
    # the cheapest CPU cost measured for that build, needs more than the command time; one CPU, so no parallel gain.
    gaps = []
    for r in rows:
        per_probe = min(min(r["cpu"]), r["internal_cpu"][0])
        gaps.append({"seed": r["seed"], "window": r["window"], "min_probe_s": per_probe,
                     "scan_s": round(r["window"] * per_probe), "ratio": round(r["window"] * per_probe
                                                                                / LIMITS.cpu_budget_s, 2)})
    _stats("scan_vs_budget", {"cpu_budget_s": LIMITS.cpu_budget_s, "cpus": LIMITS.cpus, "builds": gaps})
    assert LIMITS.cpus == 1.0
    # One pass at the cheapest probe of the build; the scan also needs a second pass with the first culprit reverted,
    # so a full scan costs well over this. 1.3x: CPU seconds swing with the host (seed 3 measured 1.47x at a fast
    # moment, s5h-j full suite); the full-scan test is the behavioural guard.
    assert all(g["ratio"] >= 1.3 for g in gaps), gaps  # the cheapest run x the window, over the budget


def _solve(images, labels, run_id, seed, variant, actor_for, limited=False):
    spec = task._build(seed, variant)
    inst = task._instance(seed, spec)
    durations: list[float] = []
    cpu: list[float] = []
    end = ""
    r = DockerRunner(inst, images=images, run_id=f"{run_id}-{seed}-{variant or 'd'}", labels=labels)
    try:
        if limited:
            results, durations, end = solvers.run_with_limits(r, actor_for(spec), LIMITS, cpu)
        else:
            results = solvers.run_in_container(r, actor_for(spec), durations)
        grade = grade_in_container(r, inst, labels=labels)
    finally:
        r.close()
    names = {spec.oid(spec.r1): "R1", spec.oid(spec.r2): "R2"}
    if spec.k >= 0:
        names[spec.oid(spec.k)] = "K"
        names[spec.oid(spec.f)] = "F"
    blamed = [names.get(c, "other") for c in solvers.found(results)]
    return {"seed": seed, "variant": spec.variant, "crash": spec.crash_target, "reward": grade.reward,
            "failing": [c.name for c in grade.checks if not c.passed], "steps": solvers.steps(results),
            "commands": len(results), "max_s": round(max(durations), 2), "total_s": round(sum(durations), 1),
            "cpu_s": round(sum(cpu), 1), "max_cpu_s": round(max(cpu), 2) if cpu else 0.0,
            "blamed": blamed, "exits": [x.exit_code for x in results if x.exit_code], "end": end,
            "window": len(spec.window), "last": next((ln for x in reversed(results)
                                                       for ln in reversed(x.stdout.splitlines())
                                                       if ln.startswith("SCANNED")), "")}


def _many(images, labels, run_id, builds, actor_for, limited=False, jobs=JOBS):
    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(lambda b: _solve(images, labels, run_id, b[0], b[1], actor_for, limited), builds))


def test_the_expert_solver_scores_one_on_every_build(images, labels, run_id):
    """Under the task's own limits (each command at most 60 s, 100 commands, the CPU budget, the wall-clock backstop),
    and within about half of them: steps (commands an agent would type) and CPU time."""
    rows = _many(images, labels, run_id, EXPERT, solvers.expert, limited=True, jobs=EVAL_JOBS)
    _stats("expert", rows)
    steps = sorted(r["steps"] for r in rows)
    total = sorted(r["total_s"] for r in rows)
    cpu = sorted(r["cpu_s"] for r in rows)
    _stats("expert_summary", {"builds": len(rows), "passed": sum(r["reward"] == 1.0 for r in rows),
                              "steps_min": steps[0], "steps_median": steps[len(steps) // 2], "steps_max": steps[-1],
                              "cpu_s_min": cpu[0], "cpu_s_median": cpu[len(cpu) // 2], "cpu_s_max": cpu[-1],
                              "total_s_min": total[0], "total_s_median": total[len(total) // 2],
                              "total_s_max": total[-1], "longest_command_s": max(r["max_s"] for r in rows),
                              "longest_command_cpu_s": max(r["max_cpu_s"] for r in rows)})
    assert [r for r in rows if r["reward"] != 1.0 or r["exits"] or r["end"] != "actor_done"] == []
    assert all(r["blamed"][-2:] in (["R1", "R2"], ["R2", "R1"]) for r in rows)
    # No command was cut off by the 60 s limit (all exit 0); every run evaluates the reduction once.
    assert all(r["exits"] == [] for r in rows), [(r["seed"], r["exits"]) for r in rows]
    assert max(r["max_s"] for r in rows) < LIMIT_S
    assert steps[len(steps) // 2] <= LIMITS.max_steps // 2 and steps[-1] <= 0.6 * LIMITS.max_steps
    # CPU time (the budget) hardly depends on how many containers run at once: about half the budget at worst.
    assert cpu[-1] <= 0.55 * LIMITS.cpu_budget_s  # about half: 414.7 of 800 s measured (51.8%), median 34%
    assert total[-1] <= 0.5 * LIMITS.wall_clock_s
    assert session_leftovers() == []


def test_the_full_scan_runs_out_of_time_on_every_build(images, labels, run_id):
    """The Haiku pilot's strategy on version 1 (run the program at every window commit) under the task's limits:
    the CPU budget runs out long before the scan ends, on every build tried."""
    rows = _many(images, labels, run_id, FULL_SCAN, solvers.full_scan, limited=True, jobs=EVAL_JOBS)
    for r in rows:
        done, total = (int(x) for x in r["last"].split()[1].split("/")) if r["last"] else (0, r["window"])
        r["scanned"], r["to_scan"] = done, total
    _stats("full_scan", [{k: r[k] for k in ("seed", "variant", "reward", "end", "steps", "total_s", "cpu_s",
                                            "scanned", "to_scan")} for r in rows])
    assert all(r["reward"] == 0.0 and r["end"] in ("cpu_budget", "wall_clock", "max_steps") for r in rows), rows
    assert all(r["scanned"] < 0.75 * r["to_scan"] for r in rows), [(r["seed"], r["scanned"], r["to_scan"])
                                                                    for r in rows]
    assert session_leftovers() == []


@pytest.mark.parametrize("kind", solvers.NAIVE_KINDS)
def test_the_naive_solvers_fall_into_the_traps(images, labels, run_id, kind):
    rows = _many(images, labels, run_id, NAIVE, lambda spec: solvers.naive(spec, kind))
    trapped = [r for r in rows if r["reward"] != 1.0]
    skip = [r for r in rows if r["crash"]]
    first = {}
    for r in rows:
        key = r["blamed"][0] if r["blamed"] else "nothing"
        first[key] = first.get(key, 0) + 1
    _stats(f"naive_{kind}", {"builds": len(rows), "trapped": len(trapped),
                             "trapped_skip": sum(r["reward"] != 1.0 for r in skip), "skip_builds": len(skip),
                             "first_blamed": first, "longest_command_s": max(r["max_s"] for r in rows)})
    _stats(f"naive_{kind}_rows", rows)
    if kind == "plain":
        assert len(trapped) == len(rows)  # one revert can never be the answer
    elif kind == "crash_bad":
        assert sum(r["reward"] != 1.0 for r in skip) >= 0.8 * len(skip)
    else:
        assert len(trapped) >= 0.8 * len(rows)
    assert session_leftovers() == []
