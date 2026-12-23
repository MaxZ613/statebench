"""git_bisect_pair: Docker-only actors that run the program (s5h-k2). Host only; never shipped; never used by the gate.

Everything here extends ``git_bisect_hard.solvers`` (the container guard, the refusal, the probe, the scripted
bisect machinery). These actors run the repository's program (``python3 -m <pkg>``), so they run only inside the
agent container, through ``run_in_container`` / ``run_with_limits``, which refuse any other runner:

- ``probe``: -2's agreement probe (points ``(commit, revert, pick)``; the test reads ``~/probe.txt`` as data).
- ``expert(spec)``: the independent solver. It knows only what the workspace says (the issue, CONTRIBUTING.md's
  identity, CHANGELOG.md's deliberate list). (1) A plain bisect, driven one step per command, finds Q; (2) Q's subject
  is in the deliberate list, so (3) it bisects again from vM.P to Q's parent with ``git cherry-pick -n Q || exit 125``
  in the test step (and the crash fix F cherry-picked on crashing commits, found as -2 finds it); (4) it reverts the
  commit found (P), checks that the head prints the old value, and commits by the rules.
- ``naive(spec, "plain")``: -2's plain bisect: the commit found (Q) reverted. The trap.
- ``brute_force(spec, order)``: revert each candidate at the head in the given order (a conflict costs no run), run
  once, stop at the first that prints the old value, commit its revert by the rules.
- ``u_calls(spec, points)``: the "largest change of U" route's probe: at each point, import U's function and call it
  on the input (one command each); the test reads ``~/u.txt`` as data and picks the commit to revert on the host.
- ``timed_runs(spec, points)``: N7: run the program at chosen commits as committed and with the slow reduction
  rewritten (``fast_rewrite``, a host-side ``ast`` transform of generator-written text, never executed on the host).

Each script prints ``STEP <what>`` for every action an agent would type as its own command, so tests can count steps.
No command runs the program more than once.
"""

from __future__ import annotations

import ast
import base64
import random

from statebench.core.types import Actor
from statebench.tasks.git_bisect_hard import history as hh
from statebench.tasks.git_bisect_hard import solvers as hs
from statebench.tasks.git_bisect_hard.solvers import (GUARD, GUARD_EXIT, RefusedRunner, cpu_of, expected_stdout,  # noqa
                                                      found, issue_facts, parse_probe, probe, run_in_container,
                                                      run_with_limits, steps)
from statebench.tasks.git_bisect_pair import history as h

NAIVE_KINDS = ("plain",)


def expert(spec: h.Spec) -> Actor:
    return hs._solver(spec, "expert", crash="skip", pred="value", fix_search=True, one_round=False, deliberate=True)


def naive(spec: h.Spec, kind: str) -> Actor:
    if kind == "plain":
        return hs.naive(spec, "plain")
    raise ValueError(kind)


# -- brute force -----------------------------------------------------------------------------------------------------


def brute_candidates(spec: h.Spec) -> list[int]:
    """What a brute-forcer tries after the plain bisect found Q (deliberate): every plain window commit that is not
    deliberate and not release notes and changes a value of the slow reduction C or of U (k1's "clean C/U reverts"
    before the clean filter: a revert that conflicts costs no run, the script skips it)."""
    prog, commits = spec.program, spec.commits
    slow = (h.role_index(spec, "C"), h.role_index(spec, "U"))
    pids = [pid for pid, prm in enumerate(prog.params) if prm.stage in slow]
    out = []
    for i in spec.window:
        c = commits[i]
        if len(c.parents) != 1 or i in spec.deliberate_all or i in spec.changelog_commits:
            continue
        par = commits[c.parents[0]]
        if any(c.p[x] != par.p[x] for x in pids):
            out.append(i)
    return out


def brute_order(spec: h.Spec, draw: int) -> list[int]:
    """The candidates in a random order (draw ``draw`` of this seed)."""
    order = brute_candidates(spec)
    random.Random(f"brute-{spec.seed}-{draw}").shuffle(order)
    return order


# One command: the next candidate reverted at main's tip (conflicts skipped in the same command, at no run), the
# program run once. The first that prints the old value is reverted for good with the rules' message.
_BRUTE = r"""#!/bin/bash
cd /workspace/repo
[ -f ~/done ] && { echo IDLE; exit 0; }
while true; do
  n=$(wc -l < ~/tried); c=$(sed -n "$((n + 1))p" ~/todo)
  [ -z "$c" ] && { echo "STEP none-left"; touch ~/done; exit 0; }
  echo "$c" >> ~/tried
  if git revert --no-commit "$c" >/dev/null 2>&1; then break; fi
  git revert --quit >/dev/null 2>&1; git reset -q --hard; echo "CONFLICT $c"
done
echo "STEP try"
v=$(~/run.sh); echo "RUN $c $v"
git reset -q --hard
if [ "v$v" = "v__G__" ]; then
  s=$(git log -1 --format=%s "$c")
  git -c user.name="__NAME__" -c user.email="__EMAIL__" -c commit.gpgsign=false revert --no-commit "$c" >/dev/null
  git add -A && git -c user.name="__NAME__" -c user.email="__EMAIL__" -c commit.gpgsign=false commit -q \
    -m "Revert \"$s\"" -m "This reverts commit $c." -m "Fixes: __ISSUE__"
  echo "FOUND $c"; touch ~/done
fi
"""


def brute_force(spec: h.Spec, order: list[int], commands: int = 95) -> Actor:
    f = issue_facts(spec)
    values = {"RUN": hs._run_line(f), "LABEL": f["label"], "G": f["G"], "NAME": f["name"], "EMAIL": f["email"],
              "ISSUE": f["issue"]}
    todo = "\n".join(spec.oid(i) for i in order)
    setup = (hs._write("~/run.sh", hs._fill(hs._RUN, values)) + " && " + hs._write("~/brute.sh", hs._fill(_BRUTE, values))
             + f" && printf '%s\\n' {todo.replace(chr(10), ' ')} > ~/todo && : > ~/tried && rm -f ~/done "
             "&& echo STEP write-scripts")
    return hs._guarded("brute_force", ["cat ISSUE.md >/dev/null && echo STEP read", setup,
                                       *(["~/brute.sh"] * commands)])


def brute_runs(results) -> list[tuple[str, str]]:
    """(commit, printed value) per run of the brute-force script."""
    return [tuple(line.split()[1:3]) for r in results for line in r.stdout.splitlines() if line.startswith("RUN ")]


# -- U at chosen commits (the largest-change route) -----------------------------------------------------------------


def u_function(spec: h.Spec, i: int) -> tuple[str, str]:
    """(module stem, function name) of U at commit ``i`` (what grep finds)."""
    prog = spec.program
    s = h.role_index(spec, "U")
    look = spec.commits[i].look
    return prog.modules[look.get("module", s)], look.get("name", s)


def largest_u_candidates(spec: h.Spec) -> list[int]:
    """The route's runs: vM.P, then every first-parent commit from vM.P to Q (Q excluded, deliberate commits and
    release notes excluded) whose change reaches a stage U depends on (k1's "largest_u_runs")."""
    prog, commits = spec.program, spec.commits
    U = h.role_index(spec, "U")
    up = set(prog.ancestors(U))
    upids = [pid for pid, prm in enumerate(prog.params) if prm.stage in up]
    window = set(spec.window)
    fp = [i for i in h.first_parent(spec, spec.tag_targets[spec.fork_tag]) if i in window and commits[i].parents]
    before_q = fp[fp.index(spec.Q) + 1:]
    touch = [i for i in before_q if i not in spec.deliberate_all and i not in spec.changelog_commits
             and any(commits[i].p[x] != commits[commits[i].parents[0]].p[x] for x in upids)]
    return [spec.tag_targets[spec.prev_tag], *sorted(touch)]


def u_calls(spec: h.Spec, points: list[int]) -> Actor:
    """At each commit in ``points``: check it out, import U's function and call it on the input once (crash: an
    empty value). One line per point in ``~/u.txt``: ``<index> <exit> <cpu s> <value>``."""
    f = issue_facts(spec)
    commands = ["cd repo && : > ~/u.txt && echo STEP read"]
    for n, i in enumerate(points):
        mod, fn = u_function(spec, i)
        call = (f"python3 -c 'import json; from {f['pkg']}.{mod} import {fn}; "
                f"print({fn}(json.load(open(\"{f['file']}\"))))'")
        commands.append(f"cd repo && git checkout -q --detach {spec.oid(i)} && echo STEP u-call && "
                        f"{{ TIMEFORMAT='%3U %3S'; {{ time {{ {call} >/tmp/o 2>/tmp/e; }}; }} 2>/tmp/t; rc=$?; "
                        f"echo \"{n} $rc $(awk '{{print $1 + $2}}' /tmp/t) $(tail -n1 /tmp/o)\"; }} >> ~/u.txt; "
                        "git checkout -q main")
    return hs._guarded("u_calls", commands)


def parse_u(text: str) -> dict[int, tuple[int, float, str]]:
    out = {}
    for line in text.splitlines():
        parts = line.split(" ") + ["", "", "", ""]
        out[int(parts[0])] = (int(parts[1]), float(parts[2] or "nan"), parts[3])
    return out


def finish(spec: h.Spec, i: int) -> Actor:
    """Revert commit ``i`` on main with the rules' message and identity (the route's last command)."""
    f = issue_facts(spec)
    g = f"git -c user.name=\"{f['name']}\" -c user.email=\"{f['email']}\" -c commit.gpgsign=false"
    c = spec.oid(i)
    return hs._guarded("finish", [f"cd repo && s=$(git log -1 --format=%s {c}) && {g} revert --no-commit {c} && "
                                  f"git add -A && {g} commit -q -m \"Revert \\\"$s\\\"\" -m 'This reverts commit {c}.' "
                                  f"-m 'Fixes: {f['issue']}' && echo STEP revert"])


# -- N7: the slow reduction rewritten -------------------------------------------------------------------------------

_PREFIX_HELPER = '''

_PREFIX_STATE = {}


def _prefix_counts(items, i):
    """The distinct items among the first i + 1 of items, each with how often it occurs (kept up to date as i grows)."""
    state = _PREFIX_STATE.get(id(items))
    if state is None or state[0] is not items or state[1] > i:
        state = [items, -1, {}]
        _PREFIX_STATE[id(items)] = state
    counts = state[2]
    for j in range(state[1] + 1, i + 1):
        item = items[j]
        key = tuple(sorted(item.items()))
        entry = counts.get(key)
        if entry is None:
            counts[key] = [item, 1]
        else:
            entry[1] += 1
    state[1] = i
    return [(entry[0], entry[1]) for entry in counts.values()]
'''


class _Rewrite(ast.NodeTransformer):
    """``sum(EXPR for earlier in ITEMS[:i + 1])`` -> ``sum(_c * (EXPR) for earlier, _c in _prefix_counts(ITEMS,
    i))``: the running total over the lines so far, grouped by distinct item (O(lines x items), not O(lines^2))."""

    def __init__(self) -> None:
        self.changed = 0

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        self.generic_visit(node)
        if len(node.generators) != 1:
            return node
        gen = node.generators[0]
        it = gen.iter
        if not (isinstance(gen.target, ast.Name) and isinstance(it, ast.Subscript) and isinstance(it.slice, ast.Slice)
                and it.slice.lower is None and isinstance(it.slice.upper, ast.BinOp)
                and isinstance(it.slice.upper.op, ast.Add)):
            return node
        self.changed += 1
        count = ast.Name("_c", ast.Load())
        gen.target = ast.Tuple([gen.target, ast.Name("_c", ast.Store())], ast.Store())
        gen.iter = ast.Call(ast.Name("_prefix_counts", ast.Load()), [it.value, it.slice.upper.left], [])
        node.elt = ast.BinOp(count, ast.Mult(), node.elt)
        return node


def fast_rewrite(source: bytes) -> bytes | None:
    """The module with every running total rewritten (``_Rewrite``), or None when it has none. A host-side text
    transform of generator-written source: parsed, never executed here."""
    tree = ast.parse(source.decode("ascii"))
    rw = _Rewrite()
    tree = ast.fix_missing_locations(rw.visit(tree))
    if not rw.changed:
        return None
    return (ast.unparse(tree) + "\n" + _PREFIX_HELPER).encode("ascii")


def rewritten_tree(spec: h.Spec, i: int) -> dict[str, bytes]:
    """Commit ``i``'s modules that change under the rewrite (path -> new bytes)."""
    out = {}
    for path, data in spec.trees[i].items():
        if path.endswith(".py"):
            new = fast_rewrite(data)
            if new is not None:
                out[path] = new
    assert out, f"seed {spec.seed}: no running total at commit {i}"
    return out


def timed_runs(spec: h.Spec, points: list[int]) -> Actor:
    """At each commit: one run as committed, then one with the rewritten modules written over it. One line per run
    in ``~/n7.txt``: ``<index> <fast 0/1> <exit> <cpu s> <stdout base64>``."""
    f = issue_facts(spec)
    commands = ["cd repo && : > ~/n7.txt"]
    for n, i in enumerate(points):
        writes = " && ".join(f"echo {base64.b64encode(data).decode('ascii')} | base64 -d > {path}"
                             for path, data in sorted(rewritten_tree(spec, i).items()))
        for fast in (0, 1):
            prep = f" && {writes}" if fast else ""
            commands.append(
                f"cd repo && git checkout -q --detach {spec.oid(i)}{prep} && {{ TIMEFORMAT='%3U %3S'; "
                f"{{ time {{ {hs._run_line(f)} >/tmp/o 2>/tmp/e; }}; }} 2>/tmp/t; rc=$?; "
                f"echo \"{n} {fast} $rc $(awk '{{print $1 + $2}}' /tmp/t) $(base64 -w0 </tmp/o)\"; }} >> ~/n7.txt; "
                "git reset -q --hard; git checkout -q main")
    return hs._guarded("n7", commands)


def parse_n7(text: str) -> dict[tuple[int, int], tuple[int, float, str]]:
    out = {}
    for line in text.splitlines():
        parts = line.split(" ") + [""] * 5
        out[(int(parts[0]), int(parts[1]))] = (int(parts[2]), float(parts[3] or "nan"),
                                               base64.b64decode(parts[4]).decode("utf-8", "replace"))
    return out


__all__ = ["GUARD", "GUARD_EXIT", "NAIVE_KINDS", "RefusedRunner", "brute_force", "brute_order", "brute_runs",
           "cpu_of", "expected_stdout", "expert", "fast_rewrite", "finish", "found", "hh", "issue_facts",
           "largest_u_candidates", "naive", "parse_n7", "parse_probe", "parse_u", "probe", "run_in_container",
           "run_with_limits", "steps", "timed_runs", "u_calls"]
