"""git_bisect_hard: the program model, its evaluator and its renderer. Host only; pure (no I/O, no clock).

The project in every build is a small integer-only calculator: ``python3 -m <pkg> <command> FILE.json`` reads a
fixture (a few top-level fields and thousands of line items: 5-12 distinct ones, each repeated; s5h-j) and prints
4-6 labelled lines. Its logic is a list of *stages*: each stage is an expression tree over a fixed grammar
(``Const``, ``Field``, ``OrderField``, ``Ref``, ``Bin`` with ``add``/``sub``/``mul``/``div``/``min``/``max``, ``If``,
``Lookup``, ``SumOver`` and ``Guard``, an optional extra branch). Every number in a tree is a parameter: an index into one flat list of ints (``p``), so a *semantic* edit is a
change to some entries of ``p`` and the tree shapes never change during a build.

How the code looks is a separate *presentation* state (``Look``): function names, which module a stage lives in,
operand order, ``min()`` or a conditional expression, helpers extracted or inlined, constants named or inline, loop or
``sum()``, docstrings, and one deliberately stale import (the crash range). A *neutral refactor* changes only the
``Look``. ``render`` turns ``(Program, Look, p)`` into the repository's files.

Determinism: the model and the renderer use lists, tuples and dicts (insertion ordered) only, never sets or
``hash()``-ordered iteration; arithmetic is Python ``int`` with ``//`` by positive divisors only. The rendered program
uses the same operations on the same ints, so it prints exactly what ``evaluate`` computes on every Python version
(the host agreement test runs the rendered program to prove it).
"""

from __future__ import annotations

import json
from collections.abc import Callable
import dataclasses
from dataclasses import dataclass, field

CMP_OPS = ("<", "<=", ">", ">=")
MAIN = -1  # the module index of ``__main__.py``
COMMON = 0  # the module index of the shared helpers (``bucket``)


# -- the grammar -----------------------------------------------------------------------------------------------------


class Node:
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class Const(Node):
    pid: int


@dataclass(frozen=True, slots=True)
class Field(Node):
    role: str  # an item field (only inside SumOver)


@dataclass(frozen=True, slots=True)
class LineField(Field):
    """Inside a ``PrefixSum`` body: a field of the current line (``item``), where a plain ``Field`` reads the earlier
    line being added up (``earlier``). Elsewhere it is the current item, like ``Field`` (s5h-j fix round 2: the
    running total's terms depend on the current line, so the total for line n is not the total for line n-1 plus one
    term, and a cache that extends the previous line's total gives wrong values)."""


@dataclass(frozen=True, slots=True)
class OrderField(Node):
    role: str  # a top-level field of the fixture


@dataclass(frozen=True, slots=True)
class Ref(Node):
    stage: int


@dataclass(frozen=True, slots=True)
class Bin(Node):
    op: str  # add, sub, mul, div, min, max
    a: Node
    b: Node
    nid: int


@dataclass(frozen=True, slots=True)
class If(Node):
    cmp: int  # pid of the comparator (an index into CMP_OPS)
    a: Node
    b: Node
    then: Node
    other: Node
    nid: int


@dataclass(frozen=True, slots=True)
class Lookup(Node):
    table: int
    key: Node
    step: int | None  # pid of the bucket width, or None: the key is the row (a class field in 0..len-1)


@dataclass(frozen=True, slots=True)
class SumOver(Node):
    body: Node
    nid: int


@dataclass(frozen=True, slots=True)
class PrefixSum(SumOver):
    """Inside a per-line sum only: ``body`` added up over the lines from the first up to and including the current one
    (s5h-j). Each line's total differs, so no cache of the inner sum (by code object, or by the line's own fields) can
    stand in for it; its terms also read the current line (``LineField``), so neither can extending the previous
    line's total by one term; only rewriting it (per kind of line) can. It may only be the key of a bucketed ``Lookup`` or one
    side of an ``If`` comparison (against a constant), so a line's value depends on it through a step function."""


@dataclass(frozen=True, slots=True)
class Guard(Node):
    """``value = inner; if p[en] and <a> <cmp> p[thr]: value += p[delta]``. ``a`` None compares the inner value."""

    en: int
    cmp: int
    a: Node | None
    thr: int
    delta: int
    inner: Node
    nid: int


COMMUTATIVE = ("add", "mul", "min", "max")


@dataclass(frozen=True)
class Param:
    kind: str  # const, div, base (a percent base, never edited), thr, step, cmp, entry, guard_*, mask
    stage: int  # the stage whose code holds it
    name: str = ""  # the constant's name when it is rendered named (thr, step, const, div, mask)
    table: int = -1
    row: int = -1
    against: Node | None = None  # thr / guard_thr / step: the expression compared or bucketed
    item_scope: bool = False  # ``against`` is evaluated per item
    lo: int = 0  # the smallest allowed value


@dataclass(frozen=True)
class Table:
    name: str
    stage: int
    pids: tuple[int, ...]
    tall: bool = False  # git_bisect_pair (s5h-k1): one row per line, a comment line between rows (render_table)


def render_table(t: Table, p: list[int]) -> str:
    """A table's assignment. A ``tall`` table puts each row on its own line, with a ``# row N`` comment line before
    it, so an edit to one row never touches a line another row's edit changes (each row reverts cleanly)."""
    if not t.tall:
        return f"{t.name} = ({', '.join(_literal(p[x]) for x in t.pids)})"
    rows = [f"    # row {n}\n    {_literal(p[x])}," for n, x in enumerate(t.pids)]
    return "\n".join([f"{t.name} = ("] + rows + [")"])


@dataclass(frozen=True)
class Stage:
    role: str  # A, B, C, U, W, M, E1, E2, E3
    expr: Node
    var: str  # the local variable name used in statement forms


FAMILY_OF_KIND = {"thr": "threshold", "step": "threshold", "guard_thr": "threshold", "cmp": "comparator",
                  "entry": "table", "const": "constant", "div": "constant", "guard_delta": "constant",
                  "guard_en": "branch", "mask": "mask", "base": "fixed"}


@dataclass
class Program:
    """The structure of one build's program (fixed for the whole history) and its fixture."""

    domain: dict
    stages: list[Stage]
    tables: list[Table]
    params: list[Param]
    modules: tuple[str, ...]  # module file stems; index 0 is the shared helpers
    printed: tuple[int, ...]  # stages printed by the CLI, in print order
    labels: dict[int, tuple[str, str]]  # stage -> (label, unit)
    order: dict[str, int]  # top-level fixture fields, by role
    items: list[dict[str, int]]  # the distinct line items, by role
    item_roles: tuple[str, ...]  # item fields present in the fixture, by role
    helper_names: dict[int, str]  # SumOver nid -> the helper's name when extracted
    reported: int  # the stage the issue is about (M)
    counts: list[int] | None = None  # how many times each distinct item occurs in the fixture (None: once each)
    seq: list[int] | None = None  # the fixture's line items in file order, as indices into ``items`` (None: in order)
    _fns: list[Callable] | None = field(default=None, repr=False)

    # -- structure helpers ------------------------------------------------------------------------------------------

    def deps(self, s: int) -> list[int]:
        return _refs(self.stages[s].expr)

    def ancestors(self, s: int) -> list[int]:
        """Stages ``s`` depends on, ``s`` included, in stage order."""
        seen = [False] * len(self.stages)
        stack = [s]
        while stack:
            x = stack.pop()
            if not seen[x]:
                seen[x] = True
                stack.extend(self.deps(x))
        return [i for i, v in enumerate(seen) if v]

    def dependents(self, s: int) -> list[int]:
        return [i for i in range(len(self.stages)) if s in self.deps(i)]

    def pids_of(self, stages: list[int]) -> list[int]:
        return [i for i, prm in enumerate(self.params) if prm.stage in stages]

    def weights(self) -> list[int]:
        return [1] * len(self.items) if self.counts is None else list(self.counts)

    def line_items(self) -> list[int]:
        """The fixture's line items in file order (indices into ``items``)."""
        if self.seq is not None:
            return list(self.seq)
        return [i for i, c in enumerate(self.weights()) for _ in range(c)]

    def n_lines(self) -> int:
        return sum(self.weights())

    def fixture_json(self) -> bytes:
        names = self.domain["item_fields"]
        order = {self.domain["order_fields"][r]: v for r, v in self.order.items()}
        rows = [{names[r]: it[r] for r in self.item_roles} for it in self.items]
        order[self.domain["items"]] = [rows[i] for i in self.line_items()]
        return (json.dumps(order, indent=2) + "\n").encode("ascii")

    def with_lines(self, seq: list[int]) -> Program:
        """The same program on another fixture: the line items ``seq`` (indices into ``items``, in file order)."""
        counts = [0] * len(self.items)
        for i in seq:
            counts[i] += 1
        return dataclasses.replace(self, counts=counts, seq=list(seq), _fns=None)

    # -- evaluation -------------------------------------------------------------------------------------------------

    def _lines(self) -> _Lines:
        return _Lines(zip(self.items, self.weights()), self.line_items())

    def fns(self) -> list[Callable]:
        if self._fns is None:
            lines = self._lines()
            self._fns = [_compile(st.expr, self.order, lines, self.tables) for st in self.stages]
        return self._fns

    def evaluate(self, p: list[int], start: int = 0, base: list[int] | None = None) -> list[int]:
        """Every stage's value. With ``base``, stages before ``start`` are taken from it."""
        sv = list(base[:start]) if base is not None else []
        for fn in self.fns()[len(sv):]:
            sv.append(fn(p, sv, None))
        return sv

    def crossings(self, p: list[int]) -> dict[int, bool]:
        """Per stage with a running total (a per-line sum reading ``PrefixSum``): whether it crosses a step."""
        sv = self.evaluate(p)
        return {s: fn.crosses(p, sv) for s, fn in enumerate(self.fns()) if hasattr(fn, "crosses")}

    def probe(self, node: Node, p: list[int], sv: list[int], item_scope: bool) -> list[int]:
        """``node``'s value (once, or once per distinct item)."""
        fn = _compile(node, self.order, self._lines(), self.tables)
        if item_scope:
            return [fn(p, sv, it) for it in self.items]
        return [fn(p, sv, None)]


def _refs(node: Node) -> list[int]:
    out: list[int] = []

    def walk(n: Node | None) -> None:
        if n is None:
            return
        if isinstance(n, Ref):
            if n.stage not in out:
                out.append(n.stage)
        elif isinstance(n, Bin):
            walk(n.a)
            walk(n.b)
        elif isinstance(n, If):
            walk(n.a)
            walk(n.b)
            walk(n.then)
            walk(n.other)
        elif isinstance(n, Lookup):
            walk(n.key)
        elif isinstance(n, SumOver):
            walk(n.body)
        elif isinstance(n, Guard):
            walk(n.a)
            walk(n.inner)

    walk(node)
    return out


def uses_input(node: Node) -> bool:
    """Whether ``node`` reads the input beyond the current item (a top-level field, or another stage: a call)."""
    if isinstance(node, (Ref, OrderField)):
        return True
    if isinstance(node, Bin):
        return uses_input(node.a) or uses_input(node.b)
    if isinstance(node, If):
        return any(uses_input(x) for x in (node.a, node.b, node.then, node.other))
    if isinstance(node, Lookup):
        return uses_input(node.key)
    if isinstance(node, SumOver):
        return True  # it reads the input's list of lines
    if isinstance(node, Guard):
        return (node.a is not None and uses_input(node.a)) or uses_input(node.inner)
    return False


def has_prefix(node: Node | None) -> bool:
    if node is None:
        return False
    if isinstance(node, PrefixSum):
        return True
    if isinstance(node, Bin):
        return has_prefix(node.a) or has_prefix(node.b)
    if isinstance(node, If):
        return any(has_prefix(x) for x in (node.a, node.b, node.then, node.other))
    if isinstance(node, Lookup):
        return has_prefix(node.key)
    if isinstance(node, SumOver):
        return has_prefix(node.body)
    if isinstance(node, Guard):
        return has_prefix(node.a) or has_prefix(node.inner)
    return False


class _Lines(list):
    """The distinct line items with their counts (the list), plus the file order ``seq`` and, per distinct item, how
    many of its lines come up to and including each position (``cum``, built on first use)."""

    def __init__(self, items, seq: list[int]) -> None:
        super().__init__(items)
        self.seq = seq
        self._cum: list[list[int]] | None = None
        self._pos: list[list[int]] | None = None

    def positions(self) -> list[list[int]]:
        """Per distinct item, the positions of its lines in file order."""
        if self._pos is None:
            out: list[list[int]] = [[] for _ in range(len(self))]
            for i, x in enumerate(self.seq):
                out[x].append(i)
            self._pos = out
        return self._pos

    def cum(self) -> list[list[int]]:
        if self._cum is None:
            out = []
            for k in range(len(self)):
                run, row = 0, []
                for x in self.seq:
                    run += x == k
                    row.append(run)
                out.append(row)
            self._cum = out
        return self._cum


def compare(c: int, x: int, y: int) -> bool:
    if c == 0:
        return x < y
    if c == 1:
        return x <= y
    if c == 2:
        return x > y
    return x >= y


def _compile(node: Node, order: dict[str, int], items: _Lines, tables: list[Table],
             cell: list[int] | None = None, line: list | None = None) -> Callable:
    """A closure ``f(p, sv, item) -> int`` computing ``node``. ``items`` are the distinct line items with their counts:
    a sum over the fixture's lines is the sum over the distinct items of count x value (a line's value depends only on
    the line, ``p`` and ``sv``), which is what the rendered program's loop adds up one line at a time."""
    if isinstance(node, Const):
        pid = node.pid
        return lambda p, sv, it: p[pid]
    if isinstance(node, LineField) and line is not None:  # the current line, inside a running total's body
        role = node.role
        return lambda p, sv, it: line[0][role]
    if isinstance(node, Field):
        role = node.role
        return lambda p, sv, it: it[role]
    if isinstance(node, OrderField):
        value = order[node.role]
        return lambda p, sv, it: value
    if isinstance(node, Ref):
        s = node.stage
        return lambda p, sv, it: sv[s]
    if isinstance(node, Bin):
        fa, fb = (_compile(x, order, items, tables, cell, line) for x in (node.a, node.b))
        op = node.op
        if op == "add":
            return lambda p, sv, it: fa(p, sv, it) + fb(p, sv, it)
        if op == "sub":
            return lambda p, sv, it: fa(p, sv, it) - fb(p, sv, it)
        if op == "mul":
            return lambda p, sv, it: fa(p, sv, it) * fb(p, sv, it)
        if op == "div":
            return lambda p, sv, it: fa(p, sv, it) // fb(p, sv, it)
        if op == "min":
            return lambda p, sv, it: min(fa(p, sv, it), fb(p, sv, it))
        if op == "max":
            return lambda p, sv, it: max(fa(p, sv, it), fb(p, sv, it))
        raise AssertionError(op)
    if isinstance(node, If):
        fa, fb, ft, fo = (_compile(x, order, items, tables, cell, line)
                          for x in (node.a, node.b, node.then, node.other))
        c = node.cmp
        return lambda p, sv, it: ft(p, sv, it) if compare(p[c], fa(p, sv, it), fb(p, sv, it)) else fo(p, sv, it)
    if isinstance(node, Lookup):
        rows = tables[node.table].pids
        n = len(rows)
        fk = _compile(node.key, order, items, tables, cell, line)
        step = node.step
        if step is None:
            return lambda p, sv, it: p[rows[fk(p, sv, it)]]
        return lambda p, sv, it: p[rows[min(max(fk(p, sv, it) // p[step], 0), n - 1)]]
    if isinstance(node, PrefixSum) and cell is not None:
        return lambda p, sv, it: cell[0]
    if isinstance(node, SumOver) and has_prefix(node.body):
        return _prefix_sum_over(node, order, items, tables)
    if isinstance(node, SumOver):  # a PrefixSum outside a line's scope (a probe) is the whole input's sum
        fb = _compile(node.body, order, items, tables)

        def sum_over(p, sv, it):
            total = 0
            for x, count in items:
                total += count * fb(p, sv, x)
            return total
        return sum_over
    if isinstance(node, Guard):
        fi = _compile(node.inner, order, items, tables, cell, line)
        fa = None if node.a is None else _compile(node.a, order, items, tables, cell, line)
        en, c, thr, delta = node.en, node.cmp, node.thr, node.delta

        def guard(p, sv, it):
            v = fi(p, sv, it)
            if p[en] and compare(p[c], v if fa is None else fa(p, sv, it), p[thr]):
                return v + p[delta]
            return v
        if hasattr(fi, "crosses"):
            guard.crosses = fi.crosses
        return guard
    raise AssertionError(node)


def _nodes(node: Node | None) -> list[Node]:
    if node is None:
        return []
    kids: list[Node | None] = []
    if isinstance(node, Bin):
        kids = [node.a, node.b]
    elif isinstance(node, If):
        kids = [node.a, node.b, node.then, node.other]
    elif isinstance(node, Lookup):
        kids = [node.key]
    elif isinstance(node, SumOver):
        kids = [node.body]
    elif isinstance(node, Guard):
        kids = [node.a, node.inner]
    return [node] + [x for k in kids for x in _nodes(k)]


def _reads(node: Node | None, tables: list[Table]) -> tuple[list[int], list[int]]:
    """The parameters and the stages ``node``'s value reads."""
    pids: list[int] = []
    refs: list[int] = []

    def walk(n: Node | None) -> None:
        if n is None:
            return
        if isinstance(n, Const):
            pids.append(n.pid)
        elif isinstance(n, Ref):
            refs.append(n.stage)
        elif isinstance(n, Bin):
            walk(n.a)
            walk(n.b)
        elif isinstance(n, If):
            pids.append(n.cmp)
            for x in (n.a, n.b, n.then, n.other):
                walk(x)
        elif isinstance(n, Lookup):
            pids.extend(tables[n.table].pids)
            if n.step is not None:
                pids.append(n.step)
            walk(n.key)
        elif isinstance(n, SumOver):
            walk(n.body)
        elif isinstance(n, Guard):
            pids.extend((n.en, n.cmp, n.thr, n.delta))
            walk(n.a)
            walk(n.inner)

    walk(node)
    return sorted(set(pids)), sorted(set(refs))


def _prefix_sum_over(node: SumOver, order: dict[str, int], items: _Lines, tables: list[Table]) -> Callable:
    """A per-line sum whose body reads the running total (``PrefixSum``). The running total P only grows along the
    file (its terms are not negative; checked, else a plain line-by-line walk), and a line's value depends on P only
    through monotone step functions (a bucketed lookup, a comparison with a constant), so the lines split into a few
    runs with the same steps; each run is found by bisection on the position and added up per distinct item. Exactly
    the line-by-line sum, in O(steps x log lines x items)."""
    cell = [0]
    fb = _compile(node.body, order, items, tables, cell)
    prefix: list[PrefixSum] = []
    decisions: list[Callable] = []
    dec_pids: list[int] = []  # the parameters the decisions read
    row_of: dict[int, tuple[int, int]] = {}  # a keyed table's entry -> (its decision, its row)

    def scan(n: Node | None) -> None:
        if n is None:
            return
        if isinstance(n, Lookup) and isinstance(n.key, PrefixSum):
            assert n.step is not None, "a running total keys a bucketed lookup only"
            prefix.append(n.key)
            rows, step = len(tables[n.table].pids), n.step
            for r, x in enumerate(tables[n.table].pids):
                assert x not in row_of, "a table keyed by the running total is read by one lookup only"
                row_of[x] = (len(decisions), r)
            dec_pids.append(step)
            decisions.append(lambda p, sv, v: min(max(v // p[step], 0), rows - 1))
            return
        if isinstance(n, If) and (isinstance(n.a, PrefixSum) or isinstance(n.b, PrefixSum)):
            pre_a = isinstance(n.a, PrefixSum)
            other = n.b if pre_a else n.a
            assert isinstance(other, Const), "a running total is compared with a constant only"
            prefix.append(n.a if pre_a else n.b)
            c, pid = n.cmp, other.pid
            dec_pids.extend((c, pid))
            if pre_a:
                decisions.append(lambda p, sv, v: compare(p[c], v, p[pid]))
            else:
                decisions.append(lambda p, sv, v: compare(p[c], p[pid], v))
            scan(n.then)
            scan(n.other)
            return
        assert not isinstance(n, PrefixSum), "a running total outside a lookup key or a comparison"
        if isinstance(n, Bin):
            scan(n.a)
            scan(n.b)
        elif isinstance(n, If):
            for x in (n.a, n.b, n.then, n.other):
                scan(x)
        elif isinstance(n, Lookup):
            scan(n.key)
        elif isinstance(n, Guard):
            scan(n.a)
            scan(n.inner)
        elif isinstance(n, SumOver):
            assert not has_prefix(n.body), "nested running totals"

    scan(node.body)
    assert len({x.body for x in prefix}) == 1, "one running total per line"
    line: list = [None]
    fw = _compile(prefix[0].body, order, items, tables, line=line)
    seq = items.seq
    k_items = range(len(items))

    def weights(p, sv) -> list[list[int]]:
        """``w[t][k]``: one line of item k's term in the running total of a line of item t."""
        out = []
        for t in k_items:
            line[0] = items[t][0]
            out.append([fw(p, sv, x) for x, _ in items])
        return out

    # Memo (s5h-k1 B1; values unchanged): the runs depend on ``p`` and ``sv`` only through what the running total and
    # the decisions read (``skey``), and each run's value only through what the body reads (``bkey``). The runs are
    # kept per ``skey`` and merged per (kind of line, decisions): within a run the body reads the running total only
    # through the decisions. Totals are kept per (``skey``, ``bkey``); a total whose body inputs differ from a recent
    # one's only in entries of a table keyed by the running total is updated from that one, run by run.
    s_pids, s_refs = _reads(prefix[0].body, tables)
    s_pids = sorted(set(s_pids) | set(dec_pids))
    keyed = {tables[n.table].pids for n in _nodes(node.body) if isinstance(n, Lookup) and isinstance(n.key, PrefixSum)}
    assert sum(1 for n in _nodes(node.body) if isinstance(n, Lookup) and tables[n.table].pids in keyed) == len(keyed), \
        "a table keyed by the running total is read by its lookup only (the incremental update relies on it)"
    b_pids, b_refs = _reads(node.body, tables)
    b_pids = sorted(set(b_pids) | set(s_pids))
    b_rows = [row_of.get(x) for x in b_pids] + [None] * len(b_refs)
    runs_memo: dict[tuple, tuple[list, dict]] = {}
    totals: dict[tuple, int] = {}
    recent: dict[tuple, list] = {}

    def runs_of(w) -> tuple[list, dict]:
        cum = items.cum()
        merged: dict[tuple, list] = {}
        for t, pos in enumerate(items.positions()):  # the lines of item t, bisected on their order
            if not pos:
                continue
            wt = w[t]

            def key(j: int) -> tuple[tuple, int]:
                i = pos[j]
                v = sum(wt[k] * cum[k][i] for k in k_items)
                return tuple(d(p0[0], sv0[0], v) for d in decisions), v

            def put(dec: tuple, v: int, count: int) -> None:
                slot = merged.get((t, dec))
                if slot is None:
                    merged[(t, dec)] = [count, v]
                else:
                    slot[0] += count

            todo = [(0, len(pos) - 1, key(0), key(len(pos) - 1))]
            while todo:
                lo, hi, klo, khi = todo.pop()
                if klo[0] == khi[0]:
                    put(klo[0], klo[1], hi - lo + 1)
                elif hi == lo + 1:
                    put(klo[0], klo[1], 1)
                    put(khi[0], khi[1], 1)
                else:
                    mid = (lo + hi) // 2
                    todo += [(lo, mid, klo, key(mid)), (mid + 1, hi, key(mid + 1), khi)]
        runs = [(t, dec, count, v) for (t, dec), (count, v) in merged.items()]
        by_row: dict[tuple[int, int], list[int]] = {}
        for n, (_, dec, _, _) in enumerate(runs):
            for di, r in enumerate(dec):
                by_row.setdefault((di, r), []).append(n)
        return runs, by_row

    p0: list = [None]
    sv0: list = [None]

    def value(p, sv, run) -> int:
        t, _, count, v = run
        cell[0] = v
        return count * fb(p, sv, items[t][0])

    def run_sum(p, sv, it):
        if not seq:
            return 0
        skey = tuple([p[x] for x in s_pids] + [sv[x] for x in s_refs])
        got = runs_memo.get(skey)
        if got is None:
            w = weights(p, sv)
            if min(min(r) for r in w) < 0:  # not monotone: the line-by-line walk
                total = 0
                runs = [0] * len(items)  # per kind of line t: its running total so far
                for k in seq:
                    for t in k_items:
                        runs[t] += w[t][k]
                    cell[0] = runs[k]
                    total += fb(p, sv, items[k][0])
                return total
            p0[0], sv0[0] = p, sv
            got = runs_of(w)
            if len(runs_memo) > 2048:
                runs_memo.clear()
            runs_memo[skey] = got
        runs, by_row = got
        bkey = tuple([p[x] for x in b_pids] + [sv[x] for x in b_refs])
        total = totals.get((skey, bkey))
        if total is not None:
            return total
        vals = None
        mine = recent.setdefault(skey, [])
        for old_key, old_vals in mine:
            diff = [j for j, (x, y) in enumerate(zip(old_key, bkey)) if x != y]
            if all(b_rows[j] is not None for j in diff):
                vals = list(old_vals)
                for n in {n for j in diff for n in by_row.get(b_rows[j], ())}:
                    vals[n] = value(p, sv, runs[n])
                break
        if vals is None:
            vals = [value(p, sv, run) for run in runs]
        total = sum(vals)
        mine.insert(0, (bkey, vals))
        del mine[4:]
        if len(totals) > 50_000:
            totals.clear()
            recent.clear()
            recent[skey] = [(bkey, vals)]
        totals[(skey, bkey)] = total
        return total

    def crosses(p, sv) -> bool:
        """Whether, for the most common kind of line, the running total crosses a step between its first line and
        its last (else those lines all see the same steps, and a cache of the inner sum would give the right
        value)."""
        if not seq:
            return False
        w = weights(p, sv)
        cum = items.cum()
        pos = items.positions()
        t = max(k_items, key=lambda k: len(pos[k]))

        def at(i: int) -> tuple:
            v = sum(w[t][k] * cum[k][i] for k in k_items)
            return tuple(d(p, sv, v) for d in decisions)
        return at(pos[t][0]) != at(pos[t][-1])
    run_sum.crosses = crosses
    return run_sum


# -- presentation ------------------------------------------------------------------------------------------------------


@dataclass
class Look:
    """How the code is written. Flat keys so a merge can combine two sides' changes key by key:
    ``("name", s)`` function name, ``("module", s)`` module index, ``("doc", s)`` docstring variant,
    ``("swap", nid)`` operand order, ``("cond", nid)`` conditional form (min/max) or statement form off (If root),
    ``("gen", nid)`` ``sum()`` instead of a loop, ``("helper", nid)`` extracted helper, ``("named", pid)`` named
    constant, ``("stale",)`` the stale import ``(importer module, stage, old name)`` or None."""

    keys: dict[tuple, object]

    def get(self, *key):
        return self.keys.get(key)

    def copy(self) -> Look:
        return Look(dict(self.keys))

    def with_(self, changes: dict[tuple, object]) -> Look:
        out = self.copy()
        out.keys.update(changes)
        return out


def _literal(v: int) -> str:
    return str(v)


class _Renderer:
    def __init__(self, prog: Program, look: Look, p: list[int]) -> None:
        self.prog, self.look, self.p = prog, look, p
        self.arg = prog.domain["arg"]
        self.items = prog.domain["items"]
        self.ifields = prog.domain["item_fields"]
        self.ofields = prog.domain["order_fields"]
        # s5h-j: a function calls each stage it uses once, outside any per-line sum, and keeps the value in a local
        # (``hoist``: stage -> local name, filled while a function's body is written; None: write calls).
        self.hoist: dict[int, str] | None = None
        self.in_sum = 0
        self.in_prefix = 0  # inside a running total: a plain field is the earlier line (``earlier``)

    def local_for(self, stage: int) -> str:
        """The local variable for stage ``stage``'s value: its own variable name, unless that names a function."""
        var = self.prog.stages[stage].var
        names = {self.look.get("name", t) for t in range(len(self.prog.stages))}
        return var if var not in names else f"{var}_value"

    # expressions: (text, precedence); 0 conditional, 1 add/sub, 2 mul/div, 9 atom
    def const(self, pid: int) -> str:
        prm = self.prog.params[pid]
        if self.look.get("named", pid):
            return prm.name
        return _literal(self.p[pid])

    def wrap(self, node: Node, need: int) -> str:
        text, prec = self.expr(node)
        return f"({text})" if prec < need else text

    def expr(self, node: Node) -> tuple[str, int]:
        lk = self.look
        if isinstance(node, Const):
            return self.const(node.pid), 9
        if isinstance(node, Field):
            var = "item" if isinstance(node, LineField) or not self.in_prefix else "earlier"
            return f'{var}["{self.ifields[node.role]}"]', 9
        if isinstance(node, OrderField):
            return f'{self.arg}["{self.ofields[node.role]}"]', 9
        if isinstance(node, Ref):
            if self.hoist is not None and not self.in_sum:
                return self.hoist.setdefault(node.stage, self.local_for(node.stage)), 9
            return f"{lk.get('name', node.stage)}({self.arg})", 9
        if isinstance(node, Bin):
            a, b = node.a, node.b
            if node.op in COMMUTATIVE and lk.get("swap", node.nid):
                a, b = b, a
            if node.op in ("min", "max"):
                if lk.get("cond", node.nid):
                    op = "<=" if node.op == "min" else ">="
                    x, y = self.wrap(a, 1), self.wrap(b, 1)
                    return f"{x} if {x} {op} {y} else {y}", 0
                return f"{node.op}({self.expr(a)[0]}, {self.expr(b)[0]})", 9
            sym, prec = {"add": ("+", 1), "sub": ("-", 1), "mul": ("*", 2), "div": ("//", 2)}[node.op]
            return f"{self.wrap(a, prec)} {sym} {self.wrap(b, prec + 1)}", prec
        if isinstance(node, If):
            return (f"{self.wrap(node.then, 1)} if {self.cond(node.cmp, node.a, node.b)} "
                    f"else {self.wrap(node.other, 1)}"), 0
        if isinstance(node, Lookup):
            table = self.prog.tables[node.table].name
            key = self.expr(node.key)[0]
            if node.step is None:
                return f"{table}[{key}]", 9
            return f"{table}[bucket({key}, {self.const(node.step)}, len({table}))]", 9
        if isinstance(node, PrefixSum):  # the lines up to and including line ``i``
            self.in_sum += 1
            self.in_prefix += 1
            text = self.expr(node.body)[0]
            self.in_prefix -= 1
            self.in_sum -= 1
            return f'sum({text} for earlier in {self.arg}["{self.items}"][:i + 1])', 9
        if isinstance(node, SumOver):
            return f"sum({self.body(node)} for {self.loop_vars(node)} in {self.lines_of(node)})", 9
        raise AssertionError(node)

    def loop_vars(self, node: SumOver) -> str:
        return "i, item" if has_prefix(node.body) else "item"

    def lines_of(self, node: SumOver) -> str:
        lines = f'{self.arg}["{self.items}"]'
        return f"enumerate({lines})" if has_prefix(node.body) else lines

    def cond(self, cmp_pid: int, a: Node, b: Node) -> str:
        return f"{self.wrap(a, 1)} {CMP_OPS[self.p[cmp_pid]]} {self.wrap(b, 1)}"

    def body(self, node: SumOver) -> str:
        helper = self.look.get("helper", node.nid)
        if helper:
            return f"{helper}({self.helper_params(node)})"
        self.in_sum += 1
        text = self.expr(node.body)[0]
        self.in_sum -= 1
        return text

    def helper_params(self, node: SumOver) -> str:
        """An extracted helper takes the item, and the whole input too when the item's value needs it (a total), and
        the line's position when it needs the running total."""
        if has_prefix(node.body):
            return f"{self.arg}, i, item"
        return f"{self.arg}, item" if uses_input(node.body) else "item"

    def helper_def(self, node: SumOver, role: str) -> list[str]:
        self.in_sum += 1
        text = self.expr(node.body)[0]
        self.in_sum -= 1
        return [f"def {self.look.get('helper', node.nid)}({self.helper_params(node)}):",
                f'    """{self.prog.domain["helper_docs"][role]}"""',
                f"    return {text}", "", ""]

    # statements
    def stage_lines(self, s: int) -> list[str]:
        prog, lk, p = self.prog, self.look, self.p
        st = prog.stages[s]
        doc = prog.domain["docs"][st.role][lk.get("doc", s)]
        out: list[str] = []
        expr = st.expr
        if isinstance(expr, SumOver) and lk.get("helper", expr.nid):
            out += self.helper_def(expr, st.role)
        guard = None
        if isinstance(expr, Guard):
            guard, expr = expr, expr.inner
            if isinstance(expr, SumOver) and lk.get("helper", expr.nid):
                out += self.helper_def(expr, st.role)
        var = st.var
        body: list[str] = []
        in_var = False
        text = ""
        self.hoist = {}
        if isinstance(expr, SumOver) and not lk.get("gen", expr.nid):
            body += [f"{var} = 0", f"for {self.loop_vars(expr)} in {self.lines_of(expr)}:",
                     f"    {var} += {self.body(expr)}"]
            in_var = True
        elif isinstance(expr, If) and not lk.get("cond", expr.nid):
            body += [f"if {self.cond(expr.cmp, expr.a, expr.b)}:", f"    {var} = {self.expr(expr.then)[0]}",
                     "else:", f"    {var} = {self.expr(expr.other)[0]}"]
            in_var = True
        else:
            text = self.expr(expr)[0]
        if guard is not None and p[guard.en]:
            if not in_var:
                body.append(f"{var} = {text}")
            a = var if guard.a is None else self.wrap(guard.a, 1)
            body.append(f"if {a} {CMP_OPS[p[guard.cmp]]} {self.const(guard.thr)}:")
            d = p[guard.delta]
            body.append(f"    {var} += {d}" if d >= 0 else f"    {var} -= {-d}")
            body.append(f"return {var}")
        else:
            body.append(f"return {var}" if in_var else f"return {text}")
        calls = []
        for t, local in self.hoist.items():
            assert local != var, (s, t, local)
            calls.append(f"{local} = {lk.get('name', t)}({self.arg})")
        self.hoist = None
        out += [f"def {lk.get('name', s)}({self.arg}):", f'    """{doc}"""'] + ["    " + b for b in calls + body]
        return out

    def uses(self, s: int) -> tuple[list[int], bool]:
        """Stages ``s`` calls, and whether it needs ``bucket``."""
        st = self.prog.stages[s]
        needs_bucket = False

        def walk(n: Node | None) -> None:
            nonlocal needs_bucket
            if isinstance(n, Lookup):
                needs_bucket = needs_bucket or n.step is not None
                walk(n.key)
            elif isinstance(n, Bin):
                walk(n.a)
                walk(n.b)
            elif isinstance(n, If):
                walk(n.a)
                walk(n.b)
                walk(n.then)
                walk(n.other)
            elif isinstance(n, SumOver):
                walk(n.body)
            elif isinstance(n, Guard):
                walk(n.a)
                walk(n.inner)

        walk(st.expr)
        return _refs(st.expr), needs_bucket

    def import_lines(self, m: int, called: list[int], bucket: bool) -> list[str]:
        prog, lk = self.prog, self.look
        rows: list[tuple[int, str]] = []  # (module, name written)
        if bucket:
            rows.append((COMMON, "bucket"))
        stale = lk.get("stale")
        for t in called:
            tm = lk.get("module", t)
            if tm == m:
                continue
            name = lk.get("name", t)
            if stale is not None and stale[0] == m and stale[1] == t:
                name = stale[2]  # the rename forgot this import
            if (tm, name) not in rows:
                rows.append((tm, name))
        rows.sort()
        return [f"from .{prog.modules[tm]} import {name}" for tm, name in rows]

    def module(self, m: int) -> bytes:
        prog, lk, p = self.prog, self.look, self.p
        if m == COMMON:
            text = (f'"""Shared helpers for {prog.domain["project"]}."""\n\n\n'
                    "def bucket(value, step, size):\n"
                    '    """The table row for value: one row per step, clamped to the table."""\n'
                    "    return min(max(value // step, 0), size - 1)\n")
            return text.encode("ascii")
        mine = [s for s in range(len(prog.stages)) if lk.get("module", s) == m]
        called: list[int] = []
        bucket = False
        for s in mine:
            refs, b = self.uses(s)
            bucket = bucket or b
            called += [r for r in refs if r not in called]
        lines = [f'"""{prog.domain["module_docs"][prog.modules[m]]}"""']
        imports = self.import_lines(m, called, bucket)
        if imports:
            lines += [""] + imports
        consts = []
        for pid, prm in enumerate(prog.params):
            if prm.stage in mine and prm.name and lk.get("named", pid):
                consts.append(f"{prm.name} = {_literal(p[pid])}")
        for t in prog.tables:
            if t.stage in mine:
                consts.append(render_table(t, p))
        if consts:
            lines += [""] + consts
        for s in mine:
            lines += ["", ""] + self.stage_lines(s)
        return ("\n".join(lines) + "\n").encode("ascii")

    def main(self) -> bytes:
        prog, lk = self.prog, self.look
        d = prog.domain
        imports = self.import_lines(MAIN, list(prog.printed), False)
        prints = []
        for s in prog.printed:
            label, unit = prog.labels[s]
            prints.append(f'    print(f"{label}: {{{lk.get("name", s)}({self.arg})}} {unit}")')
        usage = f"usage: python3 -m {d['project']} {d['command']} FILE.json"
        text = "\n".join([
            f'"""Command line: python3 -m {d["project"]} {d["command"]} FILE.json"""',
            "",
            "import json",
            "import sys",
            "",
            *imports,
            "",
            "",
            "def main(argv):",
            f'    if len(argv) != 2 or argv[0] != "{d["command"]}":',
            f'        print("{usage}", file=sys.stderr)',
            "        return 2",
            '    with open(argv[1], encoding="utf-8") as f:',
            f"        {self.arg} = json.load(f)",
            *prints,
            "    return 0",
            "",
            "",
            'if __name__ == "__main__":',
            "    sys.exit(main(sys.argv[1:]))",
            "",
        ])
        return text.encode("ascii")


def module_path(prog: Program, m: int) -> str:
    pkg = prog.domain["project"]
    if m == MAIN:
        return f"{pkg}/__main__.py"
    return f"{pkg}/{prog.modules[m]}.py"


def render_module(prog: Program, look: Look, p: list[int], m: int) -> bytes:
    r = _Renderer(prog, look, p)
    return r.main() if m == MAIN else r.module(m)


def render(prog: Program, look: Look, p: list[int]) -> dict[str, bytes]:
    """The program's files (paths relative to the repository root), excluding the static documents."""
    r = _Renderer(prog, look, p)
    pkg = prog.domain["project"]
    out = {f"{pkg}/__init__.py": f'"""{prog.domain["project"]}: {prog.domain["what"]}."""\n'.encode("ascii"),
           module_path(prog, MAIN): r.main()}
    for m in range(len(prog.modules)):
        out[module_path(prog, m)] = r.module(m)
    return out


def stage_text(prog: Program, look: Look, p: list[int], s: int) -> list[str]:
    """Stage ``s``'s code: its function (and extracted helper) and the constants and tables it owns."""
    lines = _Renderer(prog, look, p).stage_lines(s)
    for pid, prm in enumerate(prog.params):
        if prm.stage == s and prm.name and look.get("named", pid):
            lines.append(f"{prm.name} = {_literal(p[pid])}")
    for t in prog.tables:
        if t.stage == s:
            lines.append(render_table(t, p))
    return lines


def module_indices(prog: Program) -> list[int]:
    return [MAIN] + list(range(len(prog.modules)))


def touched_stages(prog: Program, look: Look, m: int) -> list[int]:
    """Stages whose function lives in module ``m``."""
    return [s for s in range(len(prog.stages)) if look.get("module", s) == m]
