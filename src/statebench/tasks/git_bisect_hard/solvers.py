"""git_bisect_hard: Docker-only actors that run the program. Host only; never shipped; never used by the gate.

These actors run the repository's program (``python3 -m <pkg>``), so they may run only inside the agent container,
never on the host:

- ``probe(spec, points)``: the agreement probe. Runs the program at chosen commits (optionally with commits reverted
  or cherry-picked without committing) and writes one line per point to ``~/probe.txt``; the test reads that file as
  data and compares it with the generator's model.
- ``expert(spec)``: the independent solver. It knows only what the workspace says (the issue's command, label and
  values, the rules' identity and issue id) and does the expert procedure: a bisect driven one step per command (a
  run costs 10-20 s, so ``git bisect run`` no longer fits in one 60 s command), a crash (``ImportError``) skipped;
  when only skipped commits are left, it finds the commit that fixes the crash (the first descendant of a
  crashing commit that runs) and cherry-picks it (``-n``) on every crashing step; then, while the head with the
  culprits found so far reverted does not print the issue's old value, another bisect with those culprits reverted
  (``git revert -n``) on each step. Then one revert commit per culprit.
- ``naive(spec, kind)``: the same machinery with one flaw: ``plain`` (one bisect, its result reverted), ``crash_bad``
  (a traceback counts as bad, no crash fix), ``stdout`` (the predicate is "the whole output equals vM.P's").
- ``full_scan(spec)``: the Haiku pilot's strategy (s5h-j): run the program at every window commit; with
  ``run_with_limits`` it runs out of command time long before the scan ends.

Each script prints ``STEP <what>`` for every action an agent would type as its own command (a bisect step, a search
for the crash fix, a check of the head), so tests can count the expert's steps. No command runs the program more than
once (a run costs 10-20 s; the command limit is 60 s).

**Refusal.** ``run_in_container(runner, actor)`` refuses any runner but the Docker runner, and every command starts
with a guard that exits (97) unless it runs as ``agent`` in ``/workspace`` with the image's Python. So neither the
local runner nor a stray ``run_actor`` executes workspace code on the host.
"""

from __future__ import annotations

import re
import time

from statebench.core.types import Actor, CommandResult, Runner
from statebench.tasks.git_bisect_hard import history as hi

GUARD_EXIT = 97
GUARD = ('[ "$PWD" = /workspace ] && [ "$(id -un)" = agent ] && [ -x /usr/local/bin/python3 ] || '
         f'{{ echo "refused: only inside the agent container" >&2; exit {GUARD_EXIT}; }}; ')
NAIVE_KINDS = ("plain", "crash_bad", "stdout")
MAX_ROUNDS = 4
STEP_COMMANDS = 70  # ``~/step.sh`` commands in a solver's list; the ones after it is done print IDLE (not a step)


class RefusedRunner(RuntimeError):
    """A Docker-only actor was given another runner."""


def run_in_container(runner: Runner, actor: Actor, durations: list[float] | None = None) -> list[CommandResult]:
    """Run a Docker-only actor; refuse anything but the Docker runner (never the local runner). ``durations`` (if
    given) gets each command's wall-clock seconds."""
    from statebench.runners.docker import DockerRunner

    if not isinstance(runner, DockerRunner):
        raise RefusedRunner(f"{actor.name} runs the repository's program: Docker runner only, not "
                            f"{type(runner).__name__}")
    if not all(c.startswith(GUARD) for c in actor.commands):
        raise RefusedRunner(f"{actor.name}: a command without the container guard")
    out = []
    for c in actor.commands:
        started = time.monotonic()
        out.append(runner.run(c))
        if durations is not None:
            durations.append(time.monotonic() - started)
    return out


def _guarded(name: str, commands: list[str]) -> Actor:
    return Actor(name, tuple(GUARD + c for c in commands))


# -- what the workspace says -----------------------------------------------------------------------------------------


def issue_facts(spec: hi.Spec) -> dict[str, str]:
    """The facts an agent reads from ``ISSUE.md`` (the command, the label, the old value, the old tag, the issue id)
    and from ``CONTRIBUTING.md`` (the identity), parsed from the files' text, never from the spec's other fields."""
    text = spec.issue_text.decode("ascii")
    issue = re.match(r"# (ISSUE-\d+):", text).group(1)
    run = re.search(r"We run `python3 -m (\S+) (\S+) (\S+)`", text)
    old = re.search(r"On `(v[\d.]+)` it printed `(.+): (-?\d+) (\S+)`;", text)
    rules = spec.static["CONTRIBUTING.md"].decode("ascii")
    who = re.search(r"Author and committer of every new commit: `(.+) <(.+)>`", rules)
    return {"name": who.group(1), "email": who.group(2), "issue": issue, "pkg": run.group(1), "cmd": run.group(2), "file": run.group(3), "prev": old.group(1),
            "label": old.group(2), "G": old.group(3)}


def _run_line(facts: dict[str, str]) -> str:
    return f"python3 -m {facts['pkg']} {facts['cmd']} {facts['file']}"


# -- the probe -------------------------------------------------------------------------------------------------------


def probe(spec: hi.Spec, points: list[tuple[int, tuple[int, ...], tuple[int, ...]]]) -> Actor:
    """Run the program at each point ``(commit, revert, pick)``: commit ``commit`` checked out (detached), the
    commits in ``revert`` reverted and those in ``pick`` cherry-picked without committing, then the program run with
    the image's own environment. One command per point (a run costs 10-20 s; a command may take 60 s), so the
    command's time is that point's cost. One line per point in ``~/probe.txt``: ``<index> <exit> <cpu s> <stdout
    base64> <stderr last line base64>``; the run's CPU time (user + system, bash's ``time``) does not depend on how
    busy the host is, the command's wall clock does."""
    facts = issue_facts(spec)
    commands = ["cd repo && : > ~/probe.txt"]
    for n, (i, revert, pick) in enumerate(points):
        steps = [f"git checkout -q --detach {spec.oid(i)}"]
        steps += [f"git cherry-pick -n {spec.oid(x)} >/dev/null" for x in pick]
        steps += [f"git revert -n {spec.oid(x)} >/dev/null" for x in revert]
        commands.append(
            f"cd repo && {{ {' && '.join(steps)}; }} && {{ TIMEFORMAT='%3U %3S'; "
            f"{{ time {{ {_run_line(facts)} >/tmp/o 2>/tmp/e; }}; }} 2>/tmp/t; rc=$?; "
            f"echo \"{n} $rc $(awk '{{print $1 + $2}}' /tmp/t) "
            "$(base64 -w0 </tmp/o) $(tail -n1 /tmp/e | base64 -w0)\"; "
            "} >> ~/probe.txt; "
            "git reset -q --hard; git checkout -q main")
    return _guarded("probe", commands)


def internal_calls(spec: hi.Spec, i: int) -> Actor:
    """The "import the internals" probe of the Haiku pilot: at commit ``i``, load the input once and call one stage's
    function directly (``U``, the masked intermediate, then ``M``, the reported value), one command each, printing
    the value. The commands' times are what the probe costs against a full run; the CPU time is the last line of
    stderr, ``CPU <user> <system>``."""
    prog = spec.program
    look = spec.commits[i].look
    facts = issue_facts(spec)
    out = []
    for role in ("U", "M"):
        s = next(x for x, st in enumerate(prog.stages) if st.role == role)
        mod = prog.modules[look.get("module", s)]
        fn = look.get("name", s)
        out.append(f"cd repo && git checkout -q --detach {spec.oid(i)} && TIMEFORMAT='CPU %3U %3S' && "
                   "time python3 -c 'import json; "
                   f"from {facts['pkg']}.{mod} import {fn}; print({fn}(json.load(open(\"{facts['file']}\"))))'; "
                   "git checkout -q main")
    return _guarded("internal_calls", out)


def parse_probe(text: str) -> dict[int, tuple[int, str, str, float]]:
    """``~/probe.txt`` as data: point -> (exit code, stdout, last stderr line, CPU seconds)."""
    import base64

    out = {}
    for line in text.splitlines():
        parts = line.split(" ")
        parts += [""] * (5 - len(parts))
        out[int(parts[0])] = (int(parts[1]), base64.b64decode(parts[3]).decode("utf-8", "replace"),
                              base64.b64decode(parts[4]).decode("utf-8", "replace"), float(parts[2] or "nan"))
    return out


def cpu_of(stderr: str) -> float:
    """The ``CPU <user> <system>`` line ``internal_calls`` leaves on stderr, in seconds."""
    line = next(x for x in reversed(stderr.splitlines()) if x.startswith("CPU "))
    return sum(float(x) for x in line.split()[1:])


def expected_stdout(spec: hi.Spec, values: list[int]) -> str:
    prog = spec.program
    return "".join(f"{prog.labels[s][0]}: {v} {prog.labels[s][1]}\n" for s, v in zip(prog.printed, values))


# -- the scripted solvers --------------------------------------------------------------------------------------------

# Prints the reported line's value at the current checkout, CRASH (an ImportError traceback) or ERROR.
_RUN = r"""#!/bin/bash
cd /workspace/repo
out=$(__RUN__ 2>/tmp/run.err); rc=$?
if [ $rc -ne 0 ]; then if grep -q ImportError /tmp/run.err; then echo CRASH; else echo ERROR; fi; exit 0; fi
if [ "$1" = all ]; then printf '%s\n' "$out"; exit 0; fi
printf '%s\n' "$out" | grep -F "__LABEL__: " | head -n1 | sed 's/^.*: \(-\{0,1\}[0-9]*\) .*$/\1/'
"""

# Whether the current checkout crashes on import (cheap: imports the command's module without running it).
_CRASHES = r"""#!/bin/bash
cd /workspace/repo
python3 -c "import __PKG__.__main__" 2>/dev/null && exit 1 || exit 0
"""

# The bisect predicate. Applies the crash fix (if one is known and this commit crashes), cherry-picks the commits in
# ~/picks that are not ancestors (git_bisect_pair's conditional bisect: the deliberate change applied; -2 never writes
# the file) and reverts the culprits found so far that are ancestors, runs once, and cleans up. Exit 0 good, 1 bad,
# 125 skip.
_TEST = r"""#!/bin/bash
cd /workspace/repo
fail() { git reset -q --hard; exit 125; }
if [ -s ~/fix ] && ~/crashes.sh; then git cherry-pick -n "$(cat ~/fix)" >/dev/null 2>&1 || fail; fi
for c in $(cat ~/picks 2>/dev/null); do
  git merge-base --is-ancestor "$c" HEAD || git cherry-pick -n "$c" >/dev/null 2>&1 || fail
done
for c in $(cat ~/culprits 2>/dev/null); do
  if git merge-base --is-ancestor "$c" HEAD; then git revert -n "$c" >/dev/null 2>&1 || fail; fi
done
if [ "__PRED__" = stdout ]; then v=$(~/run.sh all); else v=$(~/run.sh); fi
git reset -q --hard
case "$v" in
  CRASH) [ "__CRASH__" = bad ] && exit 1; exit 125;;
  ERROR) exit 125;;
esac
if [ "__PRED__" = stdout ]; then [ "$v" = "$(cat ~/old_stdout)" ] && exit 0 || exit 1; fi
[ "$v" = "__G__" ] && exit 0 || exit 1
"""

# One command an agent would type: at most one run of the program. Rounds: a bisect between the old tag and main,
# driven one step per command (start and test the first midpoint; then test the current commit and mark it). A
# definite answer is appended to ~/culprits, then the next command checks the head with the culprits reverted. A
# crashing commit is skipped and the next one tested in the same command (a crash costs no run). Only
# skipped commits left: find the crash fix (expert; crash checks only, no full run) or take the first candidate
# (naive), then bisect again. Prints IDLE once there is nothing left to do. ``on_found`` (a hook, git_bisect_pair)
# may take a found commit over (exit 0) instead of blaming it; the bisect's bad end is ~/bad if that exists, else main.
_STEP = r"""#!/bin/bash
cd /workspace/repo
__ON_FOUND__
[ -f ~/done ] && { echo IDLE; exit 0; }
if [ -f ~/check ]; then
  rm -f ~/check
  echo "STEP check-head"
  for c in $(cat ~/culprits); do git revert -n "$c" >/dev/null 2>&1 || { git reset -q --hard; break; }; done
  v=$(~/run.sh); git reset -q --hard
  echo "HEAD $v"
  if [ "v$v" = "v__G__" ] || [ "__ONE_ROUND__" = yes ]; then touch ~/done; fi
  exit 0
fi
if [ -s ~/cands ]; then
  cands=$(cat ~/cands); rm -f ~/cands
  if [ "__FIXSEARCH__" = yes ] && [ ! -s ~/fix ]; then
    echo "STEP find-fix"
    bad=
    for c in $cands; do git checkout -q --detach "$c"; ~/crashes.sh && { bad=$c; break; }; done
    if [ -n "$bad" ]; then
      # On main's first-parent line the crash runs from K to F: binary search for the first commit that imports
      # (a linear walk can take a minute of import checks). Checked; else (a side branch) the first one in order.
      line=($(git rev-list --reverse --first-parent --ancestry-path "$bad"..main))
      lo=0; hi=${#line[@]}
      while [ $lo -lt $hi ]; do
        mid=$(( (lo + hi) / 2 )); git checkout -q --detach "${line[$mid]}"
        if ~/crashes.sh; then lo=$((mid + 1)); else hi=$mid; fi
      done
      if [ $lo -lt ${#line[@]} ] && git checkout -q --detach "${line[$lo]}" && ! ~/crashes.sh; then
        echo "${line[$lo]}" > ~/fix; echo "FIX ${line[$lo]}"
      else
        for d in $(git rev-list --reverse --topo-order --ancestry-path "$bad"..main); do
          git checkout -q --detach "$d"
          if ! ~/crashes.sh; then echo "$d" > ~/fix; echo "FIX $d"; break; fi
        done
      fi
    fi
    git checkout -q main
    [ -s ~/fix ] && exit 0
  fi
  c=$(echo "$cands" | head -n1)
  on_found "$c" && exit 0
  if grep -qx "$c" ~/culprits; then echo "STEP give-up"; touch ~/done; exit 0; fi
  echo "$c" >> ~/culprits; echo "GUESS $c"; touch ~/check; exit 0
fi
if ! git bisect log >/dev/null 2>&1; then
  n=$(wc -l < ~/culprits)
  if [ "$n" -ge __MAX__ ]; then echo "STEP give-up"; touch ~/done; exit 0; fi
  echo "STEP bisect-start"
  git bisect start "$(cat ~/bad 2>/dev/null || echo main)" __PREV__ > ~/bisect.out 2>&1
else
  echo "STEP bisect-step"
fi
# A skipped commit (a crash) costs no run: keep going until one step has run the program or the bisect ends.
for i in $(seq 30); do
  ~/test.sh; rc=$?
  case $rc in 0) mark=good;; 1) mark=bad;; *) mark=skip;; esac
  git bisect $mark > ~/bisect.out 2>&1
  [ $mark = skip ] && grep -q "^Bisecting:" ~/bisect.out && ~/crashes.sh && [ ! -s ~/fix ] || break
done
first=$(sed -n 's/^\([0-9a-f]\{40\}\) is the first bad commit$/\1/p' ~/bisect.out | head -n1)
if [ -n "$first" ]; then
  git bisect reset >/dev/null 2>&1
  on_found "$first" && exit 0
  if grep -qx "$first" ~/culprits; then echo "STEP give-up"; touch ~/done; exit 0; fi
  echo "$first" >> ~/culprits; echo "FOUND $first"; touch ~/check; exit 0
fi
if grep -q "only 'skip'ped commits left" ~/bisect.out; then
  sed -n '/could be any of:/,$p' ~/bisect.out | grep -o '^[0-9a-f]\{40\}' > ~/cands
  git bisect reset >/dev/null 2>&1
  [ -s ~/cands ] || { echo "STEP no-result"; touch ~/done; }
fi
exit 0
"""

# One revert commit per culprit found, with the rules' message and identity. A revert that conflicts is resolved to
# the current version (an honest agent's fallback); the expert's never conflict.
_FINISH = r"""#!/bin/bash
cd /workspace/repo
g() { git -c user.name="__NAME__" -c user.email="__EMAIL__" -c commit.gpgsign=false "$@"; }
for c in $(cat ~/culprits); do
  s=$(git log -1 --format=%s "$c")
  g revert --no-commit "$c" >/dev/null || { echo "revert of $c failed" >&2; exit 1; }
  git add -A && g commit -q -m "Revert \"$s\"" -m "This reverts commit $c." -m "Fixes: __ISSUE__"
done
echo "STEP reverts $(wc -l < ~/culprits)"
"""


def _fill(template: str, values: dict[str, str]) -> str:
    for key, v in values.items():
        template = template.replace(f"__{key}__", v)
    assert "__" not in re.sub(r"__(main|init)__", "", template), template
    return template


def _write(path: str, text: str) -> str:
    return f"cat > {path} <<'SOLVER_EOF'\n{text}SOLVER_EOF\nchmod +x {path}"


# ``on_found`` for -2: never takes a found commit over.
ON_FOUND_NONE = "on_found() { return 1; }"
# git_bisect_pair (s5h-k2): a found commit whose subject is listed under "Deliberate changes" (``~/deliberate``, read
# from CHANGELOG.md) is not blamed: it goes to ~/picks (applied on every later test) and the next bisect ends at its
# parent.
ON_FOUND_DELIBERATE = ('on_found() { s=$(git log -1 --format=%s "$1"); grep -qxF -- "$s" ~/deliberate 2>/dev/null '
                       '|| return 1; echo "STEP deliberate"; echo "$1" >> ~/picks; echo "$1^" > ~/bad; '
                       'echo "DELIBERATE $1"; }')
# The command that reads the deliberate list (git_bisect_pair).
READ_DELIBERATE = "sed -n 's/^- //p' repo/CHANGELOG.md > ~/deliberate && echo STEP read-changelog"


def _solver(spec: hi.Spec, name: str, *, crash: str, pred: str, fix_search: bool, one_round: bool,
            deliberate: bool = False) -> Actor:
    """A scripted solver. ``deliberate`` (a hook for git_bisect_pair): read CHANGELOG.md's deliberate list first, and
    bisect again before a found deliberate change, with it applied on each step."""
    f = issue_facts(spec)
    values = {"RUN": _run_line(f), "LABEL": f["label"], "G": f["G"], "PREV": f["prev"], "ISSUE": f["issue"],
              "PRED": pred, "CRASH": crash, "FIXSEARCH": "yes" if fix_search else "no",
              "ONE_ROUND": "yes" if one_round else "no", "MAX": str(MAX_ROUNDS),
              "NAME": f["name"], "EMAIL": f["email"], "PKG": f["pkg"],
              "ON_FOUND": ON_FOUND_DELIBERATE if deliberate else ON_FOUND_NONE}
    scripts = " && ".join(_write(f"~/{n}.sh", _fill(t, values)) for n, t in
                          (("run", _RUN), ("crashes", _CRASHES), ("test", _TEST), ("step", _STEP),
                           ("finish", _FINISH)))
    commands = [
        "cat ISSUE.md && head -n 30 repo/CONTRIBUTING.md >/dev/null && echo STEP read",
        scripts + " && rm -f ~/culprits ~/fix ~/done ~/check ~/cands ~/bad ~/picks ~/deliberate && touch ~/culprits "
        "&& echo STEP write-scripts",
        *([READ_DELIBERATE] if deliberate else []),
        f"cd repo && git checkout -q {f['prev']} && ~/run.sh all > ~/old_stdout; git checkout -q main && "
        "echo STEP run-prev",
        "cd repo && ~/run.sh && echo STEP run-head",
        *(["~/step.sh"] * STEP_COMMANDS),
        "~/finish.sh",
        "cd repo && git log --oneline -3 >/dev/null && git status --short && echo STEP check",
    ]
    return _guarded(name, commands)


def expert(spec: hi.Spec) -> Actor:
    return _solver(spec, "expert", crash="skip", pred="value", fix_search=True, one_round=False)


def naive(spec: hi.Spec, kind: str) -> Actor:
    if kind == "plain":
        return _solver(spec, "naive_plain", crash="skip", pred="value", fix_search=False, one_round=True)
    if kind == "crash_bad":
        return _solver(spec, "naive_crash_bad", crash="bad", pred="value", fix_search=False, one_round=False)
    if kind == "stdout":
        return _solver(spec, "naive_stdout", crash="skip", pred="stdout", fix_search=True, one_round=False)
    raise ValueError(kind)


# The Haiku pilot's strategy (s5h-j): run the program at every window commit, each copied out with ``git archive``,
# and read the culprits off the values; then again with the first culprit reverted. A command can't outlive its own
# 60 s (the sandbox kills whatever it started), so each command scans the next commits until 30 s have passed (a
# run may take 20 s more).
_SCAN = r"""#!/bin/bash
cd /workspace/repo
[ -s ~/scan.todo ] || { git rev-list --reverse --topo-order __PREV__..main > ~/scan.todo; : > ~/scan.vals; }
start=$(date +%s)
total=$(wc -l < ~/scan.todo)
while [ $(( $(date +%s) - start )) -lt 30 ]; do
  done_n=$(wc -l < ~/scan.vals)
  [ "$done_n" -ge "$total" ] && { echo "SCANNED $done_n/$total"; echo "SCAN-DONE"; exit 0; }
  c=$(sed -n "$((done_n + 1))p" ~/scan.todo)
  d=$(mktemp -d); git archive "$c" | tar -x -C "$d"
  v=$(cd "$d" && __RUN__ 2>/dev/null | grep -F "__LABEL__: " | sed 's/^.*: \(-\{0,1\}[0-9]*\) .*$/\1/')
  rm -rf "$d"
  echo "$c ${v:-ERR}" >> ~/scan.vals
done
echo "STEP scan"
echo "SCANNED $(wc -l < ~/scan.vals)/$total"
"""


def full_scan(spec: hi.Spec) -> Actor:
    """The naive full scan: one ``~/scan.sh`` command after another until the budget runs out (the test enforces the
    task's limits). Only the first pass is scripted: it never finishes inside the limits, which is what the test
    checks (and reports how far it got)."""
    f = issue_facts(spec)
    values = {"RUN": _run_line(f), "LABEL": f["label"], "PREV": f["prev"]}
    commands = [
        "cat ISSUE.md && echo STEP read",
        _write("~/scan.sh", _fill(_SCAN, values)) + " && rm -f ~/scan.todo ~/scan.vals && echo STEP write-scripts",
        *(["~/scan.sh"] * (spec_limits_steps() - 2)),
    ]
    return _guarded("naive_full_scan", commands)


def spec_limits_steps() -> int:
    from statebench.tasks.git_bisect_hard.task import LIMITS

    return LIMITS.max_steps


def run_with_limits(runner: Runner, actor: Actor, limits, cpu: list[float] | None = None
                    ) -> tuple[list[CommandResult], list[float], str]:
    """Run a Docker-only actor the way the environment would (``statebench.env``): each command gets
    ``min(command_timeout_s, wall time left, CPU time left / cpus)``, and the episode ends at ``max_steps`` commands,
    once ``wall_clock_s`` of command time has passed, or once the container has used ``cpu_budget_s`` of CPU since
    the start (its cgroup, read after each command). Returns the results, each command's seconds and why it ended
    (``actor_done``, ``max_steps``, ``wall_clock``, ``cpu_budget``); ``cpu`` (if given) gets each command's CPU
    seconds."""
    from statebench.runners.docker import DockerRunner

    if not isinstance(runner, DockerRunner):
        raise RefusedRunner(f"{actor.name} runs the repository's program: Docker runner only, not "
                            f"{type(runner).__name__}")
    if not all(c.startswith(GUARD) for c in actor.commands):
        raise RefusedRunner(f"{actor.name}: a command without the container guard")
    budget = limits.cpu_budget_s
    base = runner.cpu_usage_s() if budget is not None else 0.0
    used = 0.0
    out: list[CommandResult] = []
    durations: list[float] = []
    for c in actor.commands:
        left = limits.wall_clock_s - sum(durations)
        if left <= 0:
            return out, durations, "wall_clock"
        if budget is not None and used >= budget:
            return out, durations, "cpu_budget"
        if len(out) >= limits.max_steps:
            return out, durations, "max_steps"
        timeout = min(limits.command_timeout_s, left)
        if budget is not None:
            timeout = min(timeout, max(budget - used, 0.001) / limits.cpus)
        started = time.monotonic()
        out.append(runner.run(c, timeout))
        durations.append(time.monotonic() - started)
        if budget is not None:
            from statebench.runners.local import RunnerError

            try:
                now = runner.cpu_usage_s() - base
            except RunnerError:  # as Env: a usage the container won't give up ends the episode (fail closed)
                return out, durations, "cpu_budget"
            if cpu is not None:
                cpu.append(now - used)
            used = now
    if budget is not None and used >= budget:
        return out, durations, "cpu_budget"
    if sum(durations) >= limits.wall_clock_s:
        return out, durations, "wall_clock"
    return out, durations, "max_steps" if len(out) >= limits.max_steps else "actor_done"


def steps(results: list[CommandResult]) -> int:
    """How many commands an agent would have typed: the ``STEP`` lines the scripts print."""
    return sum(1 for r in results for line in r.stdout.splitlines() if line.startswith("STEP "))


def found(results: list[CommandResult]) -> list[str]:
    """The commits the rounds blamed, in order (``FOUND`` and ``GUESS`` lines)."""
    return [line.split()[1] for r in results for line in r.stdout.splitlines()
            if line.startswith(("FOUND ", "GUESS "))]
