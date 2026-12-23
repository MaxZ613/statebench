"""git_bisect_hard host half, step 1 (s5h-i1): the history generator and its invariants. Host only; never shipped.

The workspace
holds ``repo/`` (a git repository of a small integer calculator: the model and renderer are ``program.py``, the
domains and recipes ``project.py``), ``ISSUE.md`` (protected) and the fixture (``order.json``, ``payroll.json`` or
``usage.json``, by domain; protected), outside the repository.

**The history** (250-400 commits; the window ``vM.P..vM.F`` holds 150-250): ``main`` with annotated ``vX.Y`` tags,
noise topic branches merged with merge commits, and one unmerged feature branch. Every commit is a delta on the
program's parameters (a *semantic* edit: threshold shift, comparator flip, table entry, constant, extra branch) or on
its presentation (a *neutral refactor*: rename, move, operand order, ``min()`` or conditional, helper extracted or
inlined, constant named or inlined, loop or ``sum()``; or a docstring). Culprits and semantic noise come from one
proposal sampler (``_Gen.propose``); only the acceptance test differs:

- **R1** (in ``U``'s subtree) and **R2** (in ``W``'s subtree) are planned at ``vM.P`` together with the mask
  constant, so that the reported value ``f(r1, r2)`` is ``G`` with neither, ``Z`` (the mask) whenever R1 is
  present, and ``Y`` (``!= G``, ``!= Z``) with R2 alone. No other commit from ``vM.P`` on touches their parameters.
- **Semantic noise** is accepted only if, in the resulting state, the reported value under every one of the four
  hypothetical combinations (R1 on/off x R2 on/off, by model-level toggle) is still ``f(r1, r2)``, *and* toggling
  any earlier live window commit (its parameters put back) still gives ``f`` under all four. So at every commit from
  ``vM.P`` on the plain reported value is ``f(R1 is an ancestor, R2 is an ancestor)``, and at the head only
  reverting exactly {R1, R2} gives ``G`` (the "one right answer" invariant).
- **Other-line noise** (a share of the semantic noise) changes another printed line, never the reported one; at
  least one sits on ``main`` between ``vM.P`` and R1, so "stdout equals vM.P's" finds the wrong commit.
- **The crash range** (``*_skip``): K renames a function and leaves a stale ``from .x import old`` (an
  ``ImportError`` on any run); F fixes that one line. The import lines and ``CONTEXT`` lines around them never
  change between K and F, so ``git cherry-pick -n F`` applies on every crashing commit. K..F covers R1 or R2
  (``crash_target``, drawn 50/50).
- **Revertability:** after R1 (R2), its changed lines and ``CONTEXT`` (1) line of context around them, extended past
  blank lines to the next non-blank one, never change again (``_Block``), so ``git revert`` of each applies at every
  later commit and at the head the two reverts together give exactly the model's render of the head with both
  toggled off (checked textually in ``_verify``; with real git in the s5h-i2 task tests).
- **Decoys** (``Spec.decoys``, 9-13): semantic noise on the reported path whose lines and ``DECOY_CONTEXT`` (3)
  lines of context are kept the same way, so "its revert or reverse patch still applies at the head" singles out
  nothing (s5h-i1 review B2).
- ``*_side`` variants: R2 sits on a topic branch forked before R1 and merged after it (unmasked there: ``Y``).
- R1 and R2 never share a subject (a build where they would is redrawn; s5h-i2: the grader tells the two reverts
  apart by subject).

Everything is replayed in Python: the generator evaluates its own model at every commit, renders every tree,
computes every object id with ``statebench.core.gitsafe``'s pure functions and writes a ``git fast-import`` stream.
A build that breaks an invariant at a forced step (R1, R2, K, F, a merge) is redrawn from the next attempt's
``random.Random`` (``"git_bisect_hard\\x00<seed>"``, then ``...\\x00<attempt>``); every check is repeated over the
finished history in ``_verify``.
"""

from __future__ import annotations

import dataclasses

import difflib
import random
from dataclasses import dataclass, field

from statebench.core.gitsafe import commit_oid, object_oid, signature
from statebench.core.seeds import variant_for
from statebench.tasks.git_bisect_hard import program as pg
from statebench.tasks.git_bisect_hard import project as pj
from statebench.tasks.git_repair.task import AUTHORS, IDENTITIES, PROJECTS, T0, _tree_id

NAME = "git_bisect_hard"
TIER = "hard"
VARIANTS = ("masked_linear", "masked_skip", "masked_side", "masked_side_skip")
HELDOUT_VARIANTS = ("masked_side_skip",)
SIDE_VARIANTS = ("masked_side", "masked_side_skip")
SKIP_VARIANTS = ("masked_skip", "masked_side_skip")

# -- knobs (plan section 8). Only the defaults the plan names are on; the others are not built yet. ---------------
MASK_ON = True  # 1. off would give a one-culprit easy rung
CRASH_COVERS_CULPRIT = 1.0  # 2. probability (skip variants) that K..F covers a culprit
CRASH_SPAN = (4, 10)  # 2. commits from K to the covered culprit, and from it to F (first-parent steps)
CRASH_PATH_NOISE = 2  # semantic path noise forced on each side of the covered culprit inside K..F (review S1)
R2_ON_SIDE_BRANCH = SIDE_VARIANTS  # 3. by variant
OTHER_LINE_SHARE = 0.25  # 4. share of the semantic noise aimed at another printed line
FINAL_REVERT_CONFLICTS = False  # 5.
ISSUE_PRECISION = "exact"  # 6. exact command and both numbers
CLI_RENAME_IN_WINDOW = False  # 7.
BUILD_STEP = False  # 8.
WINDOW_COMMITS = (150, 250)  # 9.
TOTAL_COMMITS = (250, 400)
MAX_COMMITS = 400
STAGE_DEPTH = (7, 9)  # 10. stages per program (fixture: 5-12 distinct items, thousands of lines: project.lines_for)
SHARES = {"refactor": 0.35, "docs": 0.25, "semantic": 0.40}  # window commit kinds
LABEL_REFACTORS = (5, 10)  # neutral refactors whose message names the reported label
CONTEXT = 1  # lines of context kept untouched around a culprit's (and a decoy's) lines and the stale import. The
# plan said 3; with 3 for culprits and 1 for decoys, `git show X | git apply -R --check` at the head singled out the
# culprits (review B2). One kept line is enough for git's three-way merge.
MAX_ATTEMPTS = 40
TRIES = 60  # proposals per commit before a semantic event falls back to a neutral one
# Decoys (s5h-i1 review): semantic noise on the reported path whose lines are kept like a culprit's, so "its revert
# still applies cleanly at the head" does not single out R1 and R2. Some come before R1.
DECOYS = (9, 13)
DECOYS_BEFORE_R1 = (3, 5)
CULPRIT_GUARD_KEEP = 0.4  # share of guard-enable culprit candidates kept (static test: largest path diff)
DECOYS_AFTER_R2 = (2, 3)  # and some after R2 (after its merge): the latest kept lines are not a culprit's (blame)
MIN_PATH_EDITS = 22  # semantic noise edits to stages on the reported path in the window (brief: at least 20)
DECOY_CONTEXT = 3  # decoys keep at least as much as culprits: every decoy passes the patch-context check at the
# head (`git show X | git apply -R --check`, 3 lines), so neither that check nor the clean-revert one picks a culprit
LONG_TOPICS = (3, 4)  # noise topics in the window as long as the side topic, so R2's topic is not the long one (S2)
LONG_TOPIC_SIZE = (9, 17)  # commits on a long noise topic
SIDE_TOPIC_SIZE = (8, 15)  # R2's topic: a little shorter on average, so it is rarely the single longest
IMPORT_WORDING = 0.5  # share of moves and renames that touch an import whose message talks about the import

R1_BIT, R2_BIT, K_BIT, F_BIT = 1, 2, 4, 8
DECOY_BIT0 = 16  # decoy j's bit: DECOY_BIT0 << j
FAMILIES = ("threshold", "comparator", "table", "constant", "branch")
FAMILY_WEIGHTS = (3, 1, 3, 3, 1)
REFACTORS = ("rename", "move", "swap", "minform", "ifform", "sumform", "helper", "named")
REFACTOR_WEIGHTS = (3, 2, 3, 2, 1, 1, 2, 3)
EXTRA_AUTHORS = (("Noor Haddad", "noor.haddad@example.org"), ("Ivo Petrov", "ivo.petrov@example.org"),
                 ("Kemi Adeyemi", "kemi.adeyemi@example.org"))
ALL_AUTHORS = tuple(AUTHORS) + EXTRA_AUTHORS
TOPIC_WORDS = ("metrics", "cleanup", "logging", "rounding", "batching", "caching", "tracing", "quotas", "docs",
               "refactor", "rates", "tables", "typing", "naming", "layout", "bands", "limits", "tidy")
FEATURE_WORDS = ("invoices", "webhooks", "export", "audit-log", "currency", "plans", "search", "reports")

if not (MASK_ON and CRASH_COVERS_CULPRIT == 1.0 and not FINAL_REVERT_CONFLICTS and ISSUE_PRECISION == "exact"
        and not CLI_RENAME_IN_WINDOW and not BUILD_STEP):  # pragma: no cover - knobs not built yet
    raise NotImplementedError("only the plan's default knobs are built")

# Messages: one pool per family, whatever the commit's effect (culprits draw from the same pools).
MESSAGES = {
    "threshold": ("Raise {const} to {new}", "Lower {const} to {new}", "Move the {thing} cutoff to {new}",
                  "Retune the {thing} threshold", "Adjust {const}", "Use {new} as the {thing} limit"),
    "comparator": ("Make the {thing} cutoff inclusive", "Make the {thing} cutoff exclusive",
                   "Fix the boundary check in {fn}", "Compare {thing} with {op}"),
    "table": ("Update {table}", "Retune {table}", "Adjust row {row} of {table}", "Refresh the {thing} rates",
              "Set {table}[{row}] to {new}"),
    "constant": ("Change {const} to {new}", "Adjust the {thing} factor", "Update the {thing} constant in {fn}",
                 "Tune {fn}", "Use {new} in {fn}"),
    "branch": ("Add a special case to {fn}", "Handle large amounts in {fn}", "Add an adjustment rule to the {thing}",
               "Adjust large {thing} values in {fn}"),
    "branch_off": ("Drop the special case in {fn}", "Remove the extra {thing} rule", "Simplify {fn}",
                   "Remove the adjustment from the {thing}"),
    "rename": ("Rename {old} to {new}", "Rename {old}", "Use a clearer name for {old}"),
    "move": ("Move {fn} to {module}", "Move {fn} into {module}.py", "Relocate {fn}"),
    "swap": ("Reorder operands in {fn}", "Tidy the expression in {fn}", "Simplify {fn}"),
    "minform": ("Use min/max in {fn}", "Spell out the comparison in {fn}", "Tidy {fn}"),
    "ifform": ("Use a conditional expression in {fn}", "Use an if statement in {fn}", "Tidy {fn}"),
    "sumform": ("Use sum() in {fn}", "Use a loop in {fn}", "Simplify {fn}"),
    "helper": ("Extract {helper} from {fn}", "Inline {helper} into {fn}", "Tidy {fn}"),
    "named": ("Name the {thing} constant", "Inline {const}", "Introduce {const}", "Tidy constants in {fn}"),
    "docs": ("Reword the {fn} docstring", "Document {fn}", "Clarify the {thing} docs", "Docs: {fn}"),
    "import_fix": ("Fix the {new} import in {module}", "Import {new} in {module}"),
    "label": ("Tidy {label} rounding", "Clean up the {label} code", "Simplify the {label} computation",
              "Fix {label} formatting", "Tidy up {label}", "Refactor the {label} code"),
}


class _Retry(Exception):
    """This attempt broke an invariant at a forced step; draw the build again."""


@dataclass
class Commit:
    ref: str  # the branch it is written on (refs/heads/<ref>)
    parents: tuple[int, ...]
    message: str
    author: tuple[str, str]
    time: int
    p: list[int]
    look: pg.Look
    kind: str  # init, refactor, docs, semantic, other, free, r1, r2, k, f, merge
    family: str  # the edit family or refactor kind
    pids: tuple[int, ...]  # parameters changed against the first parent
    keys: tuple[tuple, ...]  # presentation keys changed against the first parent
    stage: int  # the stage the edit is about (-1: none)
    flags: int  # R1/R2/K/F among its ancestors (itself included)
    phase: str  # pre, window, post
    oid: str = ""


@dataclass
class _Block:
    """Lines that must stay as they are (exactly once in the module) in every commit whose flags satisfy ``need``
    and ``absent``; with ``branch`` set, only in that topic's own commits (main gets its own block at the merge)."""

    module: int
    lines: tuple[str, ...]
    need: int  # bits that must be set
    absent: int = 0  # bits that must be clear
    branch: str = ""
    off: str = ""  # "r1" / "r2": the lines are those of the render with that culprit toggled off (its pre-image)


@dataclass
class _Topic:
    name: str
    fork: int
    tip: int
    pids: list[int] = field(default_factory=list)  # changed on the topic since its fork
    keys: list[tuple] = field(default_factory=list)
    main_pids: list[int] = field(default_factory=list)  # changed on main since its fork
    main_keys: list[tuple] = field(default_factory=list)
    own_live: dict[int, tuple[int, int]] = field(default_factory=dict)
    side: bool = False  # the topic that carries R2 (side variants)


@dataclass
class Spec:
    """Everything about one build (s5h-i2 reads it; see the report's "For s5h-i2")."""

    seed: int
    variant: str
    attempt: int
    domain: dict
    project: str
    identity: tuple[str, str]
    issue: str  # ISSUE-<n>
    mask_form: str
    crash_target: str  # "r1", "r2" or "" (no crash range)
    program: pg.Program
    commits: list[Commit]
    tags: dict[str, str]  # tag -> tag object id
    tag_targets: dict[str, int]  # tag -> commit index
    branches: dict[str, int]  # branch -> tip commit index (main, the feature branch)
    prev_tag: str  # vM.P
    fork_tag: str  # vM.F
    label: str
    unit: str
    G: int
    Y: int
    Z: int
    r1: int  # commit indices
    r2: int
    r2_merge: int  # side variants: the merge that brought R2 into main (-1 otherwise)
    k: int  # crash range: K and F (-1 when absent)
    f: int
    r1_delta: dict[int, tuple[int, int]]  # pid -> (before, after)
    r2_delta: dict[int, tuple[int, int]]
    command: str  # what the users run, from repo/
    fixture_name: str
    fixture: bytes
    issue_text: bytes
    static: dict[str, bytes]
    trees: list[dict[str, bytes]]  # per commit index
    expected: dict[str, bytes]  # the head with R1 and R2 toggled off (rendered by the model)
    stream: bytes
    printed: list[list[int] | None] = field(default_factory=list)  # plain printed values per commit (None: crash)
    combos: list[tuple[int, int, int, int]] = field(default_factory=list)  # reported value, (r1,r2)=00,01,10,11
    window: list[int] = field(default_factory=list)  # commit indices reachable from vM.F and not from vM.P
    head_window: list[int] = field(default_factory=list)  # reachable from main's tip, not from vM.P (merges too)
    timing_s: float = 0.0
    tag_manager: tuple[str, str] = ("", "")
    topics: list[str] = field(default_factory=list)  # topic branch refs the stream creates (setup deletes them)
    decoys: list[int] = field(default_factory=list)  # semantic noise kept clean-revertable at the head

    @property
    def side(self) -> bool:
        return self.variant in SIDE_VARIANTS

    @property
    def skip(self) -> bool:
        return self.variant in SKIP_VARIANTS

    @property
    def head(self) -> int:
        return self.branches["main"]

    def oid(self, i: int) -> str:
        return self.commits[i].oid

    def subject(self, i: int) -> str:
        return self.commits[i].message.split("\n", 1)[0]


# -- the generator ---------------------------------------------------------------------------------------------------


class _Gen:
    def __init__(self, rng: random.Random, seed: int, variant: str, attempt: int) -> None:
        # The hooks below (_variant_flags ... _init_extra) let a subclass change a draw without copying this
        # constructor; each keeps -2's random-draw order (git_bisect_pair uses them).
        self.rng, self.seed, self.variant, self.attempt = rng, seed, variant, attempt
        self._variant_flags(variant)
        kind = rng.choice(tuple(pj.DOMAINS))
        self.project = rng.choice(PROJECTS)
        self.domain = self._draw_domain(kind, self.project)
        self.identity = rng.choice(IDENTITIES)
        self.issue = f"ISSUE-{rng.randint(100, 989)}"
        self.manager = rng.choice(ALL_AUTHORS)
        self.mask_form = self._draw_mask_form()
        self.crash_target = self._draw_crash_target()
        self.prog, p0 = pj.make_program(rng, self.domain, self.mask_form, **self._program_options())
        n_st = len(self.prog.stages)
        assert STAGE_DEPTH[0] <= n_st <= STAGE_DEPTH[1], n_st
        self.M = self.prog.reported
        self.role = {st.role: i for i, st in enumerate(self.prog.stages)}
        self.path = self.prog.ancestors(self.M)
        self.mask_pid = next(i for i, prm in enumerate(self.prog.params) if prm.kind == "mask")
        self._after_program()
        self.guards = {}  # en pid -> (cmp, thr, delta, a node or inner, stage)
        for s, st in enumerate(self.prog.stages):
            for node in pj.nodes_of(st.expr):
                if isinstance(node, pg.Guard):
                    self.guards[node.en] = node
        look = {}
        modules = pj.initial_modules(rng, self.prog)
        for s, st in enumerate(self.prog.stages):
            look[("name", s)] = rng.choice(self.domain["names"][st.role])
            look[("module", s)] = modules[s]
            look[("doc", s)] = rng.randrange(3)
            for node in pj.nodes_of(st.expr):
                if isinstance(node, pg.Bin) and node.op in pg.COMMUTATIVE:
                    look[("swap", node.nid)] = rng.random() < 0.3
                if isinstance(node, pg.Bin) and node.op in ("min", "max"):
                    look[("cond", node.nid)] = rng.random() < 0.3
                if isinstance(node, pg.If):
                    look[("cond", node.nid)] = rng.random() < 0.5
                if isinstance(node, pg.SumOver):
                    look[("gen", node.nid)] = rng.random() < 0.3
                    look[("helper", node.nid)] = ""
        for pid, prm in enumerate(self.prog.params):
            if prm.name:
                look[("named", pid)] = rng.random() < 0.6
        look[("stale",)] = None
        self._dedupe_names(look)
        self.commits: list[Commit] = []
        self.t0 = T0 + rng.randrange(365) * 86_400 + rng.randrange(86_400)
        self.static = self._static(2023 + (self.t0 - T0) // (365 * 86_400))
        self.blocks: list[_Block] = []
        self.live: dict[str, dict[int, tuple[int, int]]] = {}
        self.tips: dict[str, int] = {}
        self.topic: _Topic | None = None
        self.phase = "pre"
        self.feature = ""
        self.stale_info: tuple = ()
        self.plan: dict = {}
        self.roles_done: list[str] = []
        self.r1_delta: dict[int, tuple[int, int]] = {}
        self.r2_delta: dict[int, tuple[int, int]] = {}
        self.f_values = (0, 0, 0)  # G, Y, Z
        self.locked: list[int] = self._locked()
        self.roles: dict[str, int] = {}
        self.tags: list[tuple[str, int]] = []
        self.used_topics: list[str] = []
        self.decoys: list[int] = []  # commit indices
        self.decoy_bits = 0  # bits handed out (a failed decoy keeps its bit: a later one must not reuse it)
        self._render_cache: dict[int, dict[int, bytes]] = {}
        self._init_extra()
        root = self.add("main", (), p0, pg.Look(look), "Initial import", "init", "init", (), (), -1)
        self.tips["main"] = root
        self.live["main"] = {}

    # -- constructor hooks (no random draws beyond the ones named) -----------------------------------------------------

    def _variant_flags(self, variant: str) -> None:
        self.side = variant in SIDE_VARIANTS
        self.skip = variant in SKIP_VARIANTS

    def _draw_domain(self, kind: str, project: str) -> dict:
        return pj.domain_for(kind, project)

    def _draw_mask_form(self) -> str:
        return self.rng.choice(pj.MASK_FORMS)  # one draw

    def _draw_crash_target(self) -> str:
        return self.rng.choice(("r1", "r2")) if self.skip else ""  # one draw on skip variants

    def _program_options(self) -> dict:
        """Extra keyword arguments to ``project.make_program`` (none: -2's program)."""
        return {}

    def _after_program(self) -> None:
        """Called once the program exists (no draws)."""

    def _static(self, year: int) -> dict:
        return pj.static_files(self.domain, self.identity, year)

    def _locked(self) -> list[int]:
        return [self.mask_pid]

    def _init_extra(self) -> None:
        """Called just before the root commit (no draws)."""

    def _dedupe_names(self, look: dict) -> None:
        used: list[str] = []
        for s, st in enumerate(self.prog.stages):
            name = look[("name", s)]
            if name in used:
                name = next(n for n in self.domain["names"][st.role] if n not in used)
                look[("name", s)] = name
            used.append(name)

    # -- commits and state -------------------------------------------------------------------------------------------

    def add(self, ref: str, parents: tuple[int, ...], p: list[int], look: pg.Look, message: str, kind: str,
            family: str, pids: tuple[int, ...], keys: tuple[tuple, ...], stage: int, own: int = 0) -> int:
        flags = own
        for q in parents:
            flags |= self.commits[q].flags
        author = self.rng.choice(ALL_AUTHORS)
        self.commits.append(Commit(ref, parents, message, author, self.t0 + 3600 * len(self.commits), p, look, kind,
                                   family, pids, keys, stage, flags, self.phase))
        return len(self.commits) - 1

    def files(self, i: int) -> dict[int, bytes]:
        """Commit ``i``'s rendered modules (cached)."""
        out = self._render_cache.get(i)
        if out is None:
            c = self.commits[i]
            out = {m: pg.render_module(self.prog, c.look, c.p, m) for m in pg.module_indices(self.prog)}
            self._render_cache[i] = out
        return out

    def combo(self, p: list[int], r1: bool, r2: bool) -> list[int]:
        q = list(p)
        for pid, (a, b) in self.r1_delta.items():
            q[pid] = b if r1 else a
        for pid, (a, b) in self.r2_delta.items():
            q[pid] = b if r2 else a
        return q

    def f(self, r1: bool, r2: bool) -> int:
        G, Y, Z = self.f_values
        return Z if r1 else Y if r2 else G

    def check_f(self, p: list[int]) -> bool:
        for r1 in (False, True):
            for r2 in (False, True):
                if self.prog.evaluate(self.combo(p, r1, r2))[self.M] != self.f(r1, r2):
                    return False
        return True

    def check_toggles(self, p: list[int], live: dict[int, tuple[int, int]]) -> bool:
        groups: dict[int, dict[int, int]] = {}
        for pid, (ci, before) in live.items():
            if ci in (self.roles.get("r1"), self.roles.get("r2")):
                continue
            groups.setdefault(ci, {})[pid] = before
        if not groups:
            return True
        prog, M = self.prog, self.M
        for r1 in (False, True):
            for r2 in (False, True):
                base_p = self.combo(p, r1, r2)
                base = prog.evaluate(base_p)
                want = self.f(r1, r2)
                for g in groups.values():
                    q = list(base_p)
                    start = len(prog.stages)
                    for pid, before in g.items():
                        q[pid] = before
                        start = min(start, prog.params[pid].stage)
                    if start > M:
                        continue
                    if prog.evaluate(q, start, base)[M] != want:
                        return False
        return True

    def affects_m(self, pids) -> bool:
        return any(self.prog.params[pid].stage in self.path for pid in pids)

    def blocks_ok(self, p: list[int], look: pg.Look, flags: int, ref: str) -> bool:
        rendered: dict[tuple[str, int], list[str]] = {}
        for b in self.blocks:
            if (flags & b.need) != b.need or (flags & b.absent) or (b.branch and b.branch != ref):
                continue
            key = (b.off, b.module)
            if key not in rendered:
                q = p
                if b.off:
                    q = self.combo(p, b.off != "r1" and bool(flags & R1_BIT), b.off != "r2" and bool(flags & R2_BIT))
                rendered[key] = _split(pg.render_module(self.prog, look, q, b.module))
            if _count(rendered[key], b.lines) != 1:
                return False
        return True

    # -- proposals (one sampler for noise and culprits) --------------------------------------------------------------

    def editable(self, branch: str) -> list[int]:
        """Parameters a proposal on ``branch`` may change (not locked, not reserved by a concurrent branch)."""
        out = [pid for pid, prm in enumerate(self.prog.params)
               if prm.kind not in ("mask", "base", "guard_thr", "guard_delta") and pid not in self.locked]
        t = self.topic
        if t is not None:
            other = t.pids if branch == "main" else t.main_pids if branch == t.name else t.pids + t.main_pids
            out = [pid for pid in out if pid not in other]
        return out

    def propose(self, p: list[int], pool: list[int]) -> tuple[dict[int, int], str, int]:
        """A semantic edit: ``({pid: new value}, family, stage)``; ``({}, ...)`` if the drawn family has nothing."""
        rng, prog = self.rng, self.prog
        guard_cmp = [g.cmp for g in self.guards.values()]
        fam = rng.choices(FAMILIES, weights=FAMILY_WEIGHTS)[0]
        cands = [pid for pid in pool if pg.FAMILY_OF_KIND[prog.params[pid].kind] == fam and pid not in guard_cmp]
        if fam == "threshold":  # an enabled guard's limit is a threshold too
            cands += [g.thr for en, g in self.guards.items() if p[en] and en in pool]
        if fam == "constant":
            cands += [g.delta for en, g in self.guards.items() if p[en] and en in pool]
        if fam == "comparator":
            cands += [g.cmp for en, g in self.guards.items() if p[en] and en in pool]
        if not cands:
            return {}, fam, -1
        pid = rng.choice(cands)
        prm = prog.params[pid]
        old = p[pid]
        if fam == "comparator":
            return {pid: old ^ 1}, fam, prm.stage
        if fam == "branch":
            g = self.guards[pid]
            if old:
                return {pid: 0}, fam, prm.stage
            sv = prog.evaluate(p)
            v = prog.probe(g.a if g.a is not None else g.inner, p, sv, False)[0]
            thr = pj.nice(max(1, int(abs(v) * rng.uniform(0.4, 2.2))))
            mag = max(1, abs(v) // rng.randint(10, 40))
            delta = pj.nice(mag) * (1 if rng.random() < 0.5 else -1)
            return ({pid: 1, g.thr: thr, g.delta: delta, g.cmp: rng.choice((2, 3))}, fam, prm.stage)
        step = max(1, round(abs(old) * rng.uniform(0.04, 0.35)))
        new = old + step if rng.random() < 0.5 else old - step
        if abs(new) >= 100:
            new = pj.nice(abs(new)) * (1 if new > 0 else -1)
        if prm.kind == "guard_delta":
            if new == 0 or (new > 0) != (old > 0):
                new = old + (1 if old > 0 else -1)
        lo = prm.lo
        if prm.kind == "entry" and prm.table >= 0:
            lo = max(lo, 0)
        if new < lo:
            new = old + step
            if abs(new) >= 100:
                new = pj.nice(abs(new)) * (1 if new > 0 else -1)
        if new == old or new < lo:
            return {}, fam, -1
        return {pid: new}, fam, prm.stage

    def _importers(self, look: pg.Look, s: int, home: int) -> list[str]:
        """The files that import stage ``s`` (living in module ``home``) under ``look``."""
        prog = self.prog
        mods = sorted({look.get("module", t) for t in range(len(prog.stages))
                       if s in prog.deps(t) and look.get("module", t) != home})
        return [prog.modules[x] + ".py" for x in mods] + (["__main__.py"] if s in prog.printed else [])

    def refactor(self, p: list[int], look: pg.Look, branch: str) -> tuple[dict[tuple, object], str, int, dict]:
        """A neutral presentation change: ``(changes, kind, stage, message fields)``; empty if none was found."""
        rng, prog = self.rng, self.prog
        kind = rng.choices(REFACTORS, weights=REFACTOR_WEIGHTS)[0]
        reserved = self.reserved_keys(branch)
        stale = look.get("stale")
        names_now = [look.get("name", s) for s in range(len(prog.stages))]
        s = rng.randrange(len(prog.stages))
        st = prog.stages[s]
        fn = look.get("name", s)
        nodes = pj.nodes_of(st.expr)
        info = {"fn": fn, "thing": self.domain["things"][st.role]}
        if kind == "rename":
            if ("name", s) in reserved or (stale and stale[1] == s):
                return {}, kind, s, info
            options = [n for n in self.domain["names"][st.role] if n not in names_now
                       and not (stale and n == stale[2]) and n not in prog.helper_names.values()]
            if not options:
                return {}, kind, s, info
            new = rng.choice(options)
            info.update(old=fn, new=new, fn_now=new)
            importers = self._importers(look, s, look.get("module", s))
            if importers:
                info["importer"] = rng.choice(importers)
            return {("name", s): new}, kind, s, info
        if kind == "move":
            if ("module", s) in reserved or (stale and stale[1] == s):
                return {}, kind, s, info
            modules = [look.get("module", x) for x in range(len(prog.stages))]
            targets = pj.move_targets(prog, modules, s)
            if modules.count(modules[s]) == 1:  # never empty a module
                targets = []
            if not targets:
                return {}, kind, s, info
            m = rng.choice(targets)
            info["module"] = prog.modules[m]
            importers = self._importers(look.with_({("module", s): m}), s, m)
            if importers:
                info.update(importer=rng.choice(importers), fn_now=fn)
            return {("module", s): m}, kind, s, info
        if kind in ("swap", "minform"):
            want = pg.COMMUTATIVE if kind == "swap" else ("min", "max")
            key = "swap" if kind == "swap" else "cond"
            opts = [n.nid for n in nodes if isinstance(n, pg.Bin) and n.op in want and (key, n.nid) not in reserved]
            if not opts:
                return {}, kind, s, info
            nid = rng.choice(opts)
            return {(key, nid): not look.get(key, nid)}, kind, s, info
        if kind == "ifform":
            opts = [n.nid for n in nodes if isinstance(n, pg.If) and ("cond", n.nid) not in reserved]
            if not opts:
                return {}, kind, s, info
            nid = rng.choice(opts)
            return {("cond", nid): not look.get("cond", nid)}, kind, s, info
        if kind in ("sumform", "helper"):
            key = "gen" if kind == "sumform" else "helper"
            top = st.expr.inner if isinstance(st.expr, pg.Guard) else st.expr  # a sum inside a line's expression is
            # always written ``sum(...)`` inline (s5h-j): only the stage's own sum has a loop form or a helper
            opts = [n.nid for n in nodes if isinstance(n, pg.SumOver) and n is top and (key, n.nid) not in reserved]
            if not opts:
                return {}, kind, s, info
            nid = rng.choice(opts)
            if kind == "sumform":
                return {("gen", nid): not look.get("gen", nid)}, kind, s, info
            helper = prog.helper_names[nid]
            info["helper"] = helper
            return {("helper", nid): "" if look.get("helper", nid) else helper}, kind, s, info
        # named
        opts = [pid for pid, prm in enumerate(prog.params) if prm.stage == s and prm.name
                and ("named", pid) not in reserved and prm.kind != "mask"]
        if not opts:
            return {}, kind, s, info
        pid = rng.choice(opts)
        info["const"] = prog.params[pid].name
        return {("named", pid): not look.get("named", pid)}, kind, s, info

    def reserved_keys(self, branch: str) -> list[tuple]:
        t = self.topic
        out: list[tuple] = []
        if t is not None:
            out = t.keys if branch == "main" else t.main_keys if branch == t.name else t.keys + t.main_keys
        if self.side and self.plan and self.phase == "window" and "r2_merge" not in self.roles:
            # R1's and R2's stages stay in their modules until R2 is merged (main leaves R2's module alone).
            out = out + [("module", self.plan["r1"][2]), ("module", self.plan["r2"][2])]
        stale = self.commits[self.tips.get(branch, self.tips["main"])].look.get("stale")
        if stale is not None:
            out = out + [("name", stale[1]), ("module", stale[1]), ("stale",)]
        return out

    # -- writing commits ---------------------------------------------------------------------------------------------

    def tip_state(self, branch: str) -> tuple[list[int], pg.Look, int]:
        c = self.commits[self.tips[branch]]
        return c.p, c.look, c.flags

    def union(self, branch: str, p: list[int], look: pg.Look, pids: tuple[int, ...] = (),
              keys: tuple[tuple, ...] = ()) -> tuple[list[int], pg.Look, dict] | None:
        """Main's state with the open topic's changes (what the merge will hold), seen from a candidate on
        ``branch`` that changes ``pids`` and ``keys``; None when no topic is open."""
        t = self.topic
        if t is None or branch not in ("main", t.name):
            return None
        tpids, tkeys = list(t.pids), list(t.keys)
        if branch == "main":
            mp, ml = p, look
            tc = self.commits[t.tip]
            tp, tl = tc.p, tc.look
        else:
            mc = self.commits[self.tips["main"]]
            mp, ml = mc.p, mc.look
            tp, tl = p, look
            tpids += [x for x in pids if x not in tpids]
            tkeys += [x for x in keys if x not in tkeys]
        live = dict(self.live["main"])
        up = list(mp)
        for pid in tpids:
            up[pid] = tp[pid]
        ul = ml.copy()
        for key in tkeys:
            ul.keys[key] = tl.keys[key]
        live.update(t.own_live)
        return up, ul, live

    def try_commit(self, branch: str, p: list[int], look: pg.Look, pids: tuple[int, ...], keys: tuple[tuple, ...],
                   own: int = 0, need_other_line: bool = False) -> bool:
        """Whether a candidate on ``branch`` keeps every invariant."""
        parent = self.commits[self.tips[branch]]
        flags = parent.flags | own
        if not self.blocks_ok(p, look, flags, branch):
            return False
        t = self.topic
        if t is not None and t.side and branch == "main":
            x = look.get("module", self.plan["r2"][2])
            if pg.render_module(self.prog, look, p, x) != self.files(self.tips["main"])[x]:
                return False  # main leaves R2's module alone while R2's topic is open
        if t is not None and t.side and branch == t.name:
            y = look.get("module", self.plan["r1"][2])
            if pg.render_module(self.prog, look, p, y) != self.files(t.tip)[y]:
                return False  # and the topic leaves R1's module alone
        if self.phase == "pre":
            return True
        if need_other_line:
            before = self.prog.evaluate(parent.p)
            after = self.prog.evaluate(p)
            if before[self.M] != after[self.M] or all(before[s] == after[s] for s in self.prog.printed):
                return False
        if pids and self.affects_m(pids):
            if not self.check_f(p):
                return False
            if branch != self.feature:
                live = dict(self.live[branch])
                for pid in pids:
                    live[pid] = (len(self.commits), parent.p[pid])
                if not self.check_toggles(p, live):
                    return False
                u = self.union(branch, p, look, pids, keys)
                if u is not None:
                    up, _, ulive = u
                    for pid in pids:
                        ulive[pid] = (len(self.commits), parent.p[pid])
                    if not self.check_f(up) or not self.check_toggles(up, ulive):
                        return False
        if self.topic is not None and (keys or pids):
            u = self.union(branch, p, look, pids, keys)
            if u is not None:
                up, ul, _ = u
                mflags = self.commits[self.tips["main"]].flags | own | self.commits[self.topic.tip].flags
                if not self.blocks_ok(up, ul, mflags, "main"):
                    return False
        return True

    def commit(self, branch: str, p: list[int], look: pg.Look, message: str, kind: str, family: str,
               pids: tuple[int, ...], keys: tuple[tuple, ...], stage: int, own: int = 0) -> int:
        parent = self.tips[branch]
        i = self.add(branch, (parent,), p, look, message, kind, family, pids, keys, stage, own)
        self.tips[branch] = i
        if self.phase != "pre":
            live = self.live.setdefault(branch, {})
            for pid in pids:
                live[pid] = (i, self.commits[parent].p[pid])
        t = self.topic
        if t is not None:
            if branch == t.name:
                t.tip = i
                t.pids += [x for x in pids if x not in t.pids]
                t.keys += [x for x in keys if x not in t.keys]
                if self.phase != "pre":
                    for pid in pids:
                        t.own_live[pid] = (i, self.commits[parent].p[pid])
            elif branch == "main":
                t.main_pids += [x for x in pids if x not in t.main_pids]
                t.main_keys += [x for x in keys if x not in t.main_keys]
        return i

    def keep_lines(self, branch: str, i: int, bit: int, context: int) -> bool:
        """Keeps commit ``i``'s changed lines and ``context`` lines around them in every later commit that carries
        ``bit`` (so ``i`` reverts cleanly at the head); False, and nothing kept, when that cannot hold. ``i`` must
        carry ``bit`` in its own flags."""
        look, q = self.commits[i].look, self.commits[i].p
        n = len(self.blocks)
        for m, _, post in _hunks(self.files(self.commits[i].parents[0]), self.files(i), context):
            self.blocks.append(_Block(m, post, bit))
        # The culprits still to come must not touch these lines: they must hold with either culprit on.
        ok = all(_count(_split(pg.render_module(self.prog, look, self.combo(q, a, b), x)),
                        blk.lines) == 1 for blk in self.blocks[n:] for x in (blk.module,)
                 for a in (False, True) for b in (False, True))
        u = self.union(branch, *self.tip_state(branch)[:2]) if ok else None
        ok = ok and (u is None or self.blocks_ok(u[0], u[1], self.commits[self.tips["main"]].flags
                                                 | self.commits[self.topic.tip].flags, "main"))
        if not ok:
            del self.blocks[n:]  # an ordinary semantic commit after all
        return ok

    def message(self, family: str, info: dict) -> str:
        if family == "branch" and info.get("new") == 0:
            family = "branch_off"
        pool = list(MESSAGES[family])
        if family in ("move", "rename") and "importer" in info and self.rng.random() < IMPORT_WORDING:
            # The same words F uses: a move or a rename rewrites the import lines of the modules that use it.
            pool = [m.replace("{new}", "{fn_now}").replace("{module}", "{importer}") for m in MESSAGES["import_fix"]]
        old, new = info.get("old_value"), info.get("new")
        if family == "threshold" and isinstance(old, int) and isinstance(new, int):
            pool = [m for m in pool if not (m.startswith("Raise") and new < old or m.startswith("Lower") and new > old)]
        if family == "comparator" and info.get("op"):
            inclusive = info["op"] in ("<=", ">=")
            pool = [m for m in pool if not m.endswith("exclusive" if inclusive else "inclusive")]
        return self.rng.choice(pool).format(**_Fmt(info))

    def semantic(self, branch: str, kind: str, decoy: bool = False) -> bool:
        """One semantic commit on ``branch`` (``kind``: free, semantic or other); False if none was accepted. A decoy's
        lines (and CONTEXT around them) are then kept like a culprit's, so its revert applies cleanly at the head."""
        p, look, _ = self.tip_state(branch)
        pool = self.editable(branch)
        if kind == "semantic":
            pool = [pid for pid in pool if self.prog.params[pid].stage in self.path]
        elif kind == "other":
            pool = [pid for pid in pool if self.prog.params[pid].stage not in self.path]
        for attempt in range(TRIES * (2 if decoy else 1)):
            changes, fam, stage = self.propose(p, pool)
            if not changes:
                continue
            if decoy and attempt < TRIES and not (fam == "branch" and any(changes.get(en) for en in self.guards)):
                continue  # a decoy prefers enabling a guard: the same big diff as a guard culprit, and few noise
                # guard edits survive the culprits' and decoys' kept lines
            q = list(p)
            for pid, v in changes.items():
                q[pid] = v
            pids = tuple(pid for pid in changes if q[pid] != p[pid])
            if not pids:
                continue
            if not self.try_commit(branch, q, look, pids, (), need_other_line=(kind == "other")):
                continue
            info = self.edit_info(p, q, look, pids, stage)
            bit = 0
            if decoy:
                bit = DECOY_BIT0 << self.decoy_bits
                self.decoy_bits += 1
            i = self.commit(branch, q, look, self.message(fam, info), kind, fam, pids, (), stage, own=bit)
            if decoy and self.keep_lines(branch, i, bit, DECOY_CONTEXT):
                self.decoys.append(i)
            return True
        return False

    def edit_info(self, p: list[int], q: list[int], look: pg.Look, pids, stage: int) -> dict:
        prog = self.prog
        pid = pids[0]
        prm = prog.params[pid]
        info = {"fn": look.get("name", stage), "thing": self.domain["things"][prog.stages[stage].role],
                "new": q[pid], "old_value": p[pid], "op": pg.CMP_OPS[q[pid]] if prm.kind == "cmp" else ""}
        name = prm.name or ""
        if prm.kind == "entry":
            t = prog.tables[prm.table]
            info.update(table=t.name, row=prm.row)
            name = t.name
        info["const"] = name or info["thing"]
        info.setdefault("table", name or info["thing"])
        info.setdefault("row", 0)
        return info

    def neutral(self, branch: str, kind: str = "", label: bool = False) -> bool:
        """One refactor or docs commit on ``branch``."""
        p, look, _ = self.tip_state(branch)
        kind = kind or ("docs" if self.rng.random() < SHARES["docs"] / (SHARES["docs"] + SHARES["refactor"])
                        else "refactor")
        for _ in range(TRIES):
            if kind == "docs":
                s = self.rng.randrange(len(self.prog.stages))
                if ("doc", s) in self.reserved_keys(branch):
                    continue
                d = (look.get("doc", s) + self.rng.randint(1, 2)) % 3
                changes: dict = {("doc", s): d}
                fam = "docs"
                info = {"fn": look.get("name", s), "thing": self.domain["things"][self.prog.stages[s].role]}
            else:
                changes, fam, s, info = self.refactor(p, look, branch)
                if not changes:
                    continue
            new_look = look.with_(changes)
            keys = tuple(changes)
            if not self.renders_differ(p, look, new_look):
                continue
            if not self.try_commit(branch, p, new_look, (), keys):
                continue
            if label:
                msg = self.message("label", {"label": self.prog.labels[self.M][0].lower()})
            else:
                msg = self.message(fam, info)
            self.commit(branch, p, new_look, msg, kind, fam, (), keys, s)
            return True
        return False

    def renders_differ(self, p: list[int], a: pg.Look, b: pg.Look) -> bool:
        return pg.render(self.prog, a, p) != pg.render(self.prog, b, p)

    # -- branches ----------------------------------------------------------------------------------------------------

    def fork(self, name: str, side: bool = False) -> None:
        assert self.topic is None
        self.tips[name] = self.tips["main"]
        self.live[name] = dict(self.live["main"])
        self.topic = _Topic(name, self.tips["main"], self.tips["main"], side=side)

    def merge(self) -> int:
        t = self.topic
        assert t is not None
        u = self.union("main", *self.tip_state("main")[:2])
        assert u is not None
        up, ul, ulive = u
        main_tip = self.tips["main"]
        if t.tip == t.fork:  # an empty topic: nothing to merge
            self.topic = None
            del self.tips[t.name]
            return main_tip
        flags = self.commits[main_tip].flags | self.commits[t.tip].flags
        if not self.blocks_ok(up, ul, flags, "main"):
            raise _Retry("merge breaks a block")
        if self.phase != "pre" and (not self.check_f(up) or not self.check_toggles(up, ulive)):
            raise _Retry("merge breaks the story")
        i = self.add("main", (main_tip, t.tip), up, ul, f"Merge branch '{t.name}'", "merge", "merge", tuple(t.pids),
                     tuple(t.keys), -1)
        self.tips["main"] = i
        if self.phase != "pre":
            self.live["main"] = ulive
        # A culprit's lines on the topic: from now on main keeps them (and their context) as the merge has them.
        for b in [b for b in self.blocks if b.branch == t.name]:
            self.blocks.remove(b)
            if b.absent & flags or b.off:
                continue
            for which, bit in (("r1", R1_BIT), ("r2", R2_BIT)):
                if b.need == bit:
                    off = self.combo(up, which != "r1" and bool(flags & R1_BIT), which != "r2" and bool(flags & R2_BIT))
                    before = {m: pg.render_module(self.prog, ul, off, m) for m in pg.module_indices(self.prog)}
                    for m, pre, post in _hunks(before, self.files(i)):
                        self.blocks.append(_Block(m, post, bit))
                        self.blocks.append(_Block(m, pre, bit, off=which))
        self.topic = None
        del self.tips[t.name]
        return i

    def topic_name(self) -> str:
        word = self.rng.choice([w for w in TOPIC_WORDS if w not in self.used_topics] or list(TOPIC_WORDS))
        self.used_topics.append(word)
        return f"topic/{word}-{len(self.used_topics)}"

    # -- the forced steps ---------------------------------------------------------------------------------------------

    def plan_culprits(self) -> None:
        """At vM.P: R1, R2 and the mask constant, from the same proposal sampler as the noise."""
        rng, prog, M = self.rng, self.prog, self.M
        p, look, _ = self.tip_state("main")
        U, W = self.role["U"], self.role["W"]
        # Not a row of a table indexed directly by a fixture field: noise can never edit the row the fixture picks,
        # so a culprit there would be the only commit to touch it (s5h-i1 review).
        direct = {node.table for st in prog.stages for node in pj.nodes_of(st.expr)
                  if isinstance(node, pg.Lookup) and node.step is None}
        pool = [pid for pid in self.editable("main")
                if not (prog.params[pid].kind == "entry" and prog.params[pid].table in direct)]
        pool1 = [pid for pid in pool if prog.params[pid].stage in prog.ancestors(U)]
        pool2 = [pid for pid in pool if prog.params[pid].stage in prog.ancestors(W)]
        base = prog.evaluate(p)

        def draw(pool_, n):
            out = []
            for _ in range(n * 8):
                changes, fam, stage = self.propose(p, pool_)
                if not changes:
                    continue
                q = list(p)
                for pid, v in changes.items():
                    q[pid] = v
                delta = {pid: (p[pid], q[pid]) for pid in changes if q[pid] != p[pid]}
                if delta and all(delta.keys() != d.keys() for d, _, _ in out):
                    out.append((delta, fam, stage))
                if len(out) >= n:
                    break
            return out

        r1s = [c for c in draw(pool1, 60) if _apply(prog, p, c[0])[U] != base[U]]
        r2s = [c for c in draw(pool2, 60) if _apply(prog, p, c[0])[W] != base[W]]
        # A guard culprit's diff (an if-block added) is larger than most noise, so the largest path diff would pick
        # it: keep only CULPRIT_GUARD_KEEP of the guard candidates (the rest of the sampler is unchanged).
        r1s = [c for c in r1s if c[1] != "branch" or rng.random() < CULPRIT_GUARD_KEEP]
        r2s = [c for c in r2s if c[1] != "branch" or rng.random() < CULPRIT_GUARD_KEEP]
        rng.shuffle(r1s)
        rng.shuffle(r2s)
        for d1, fam1, st1 in r1s:
            for d2, fam2, st2 in r2s:
                if set(d1) & set(d2):
                    continue
                if self.side and look.get("module", st1) == look.get("module", st2):
                    continue  # main leaves R2's module alone while R2's topic is open, and R1 is on main
                vals = {}
                for r1 in (0, 1):
                    for r2 in (0, 1):
                        q = list(p)
                        for pid, (a, b) in d1.items():
                            q[pid] = b if r1 else a
                        for pid, (a, b) in d2.items():
                            q[pid] = b if r2 else a
                        vals[(r1, r2)] = (q, prog.evaluate(q))
                mask = self.mask_value(vals)
                if mask is None:
                    continue
                out = {k: prog.evaluate(_with(q, self.mask_pid, mask))[M] for k, (q, _) in vals.items()}
                G, Y, Z = out[(0, 0)], out[(0, 1)], out[(1, 0)]
                if out[(1, 1)] != Z or len({G, Y, Z}) != 3 or min(G, Y, Z) <= 0:
                    continue
                if not self.apart(p, look, d1, d2):
                    continue
                self.r1_delta, self.r2_delta = d1, d2
                self.f_values = (G, Y, Z)
                self.plan = {"r1": (d1, fam1, st1), "r2": (d2, fam2, st2)}
                # The mask constant never changed: set it in every commit so far (nothing before depends on it).
                for c in self.commits:
                    c.p = _with(c.p, self.mask_pid, mask)
                self._render_cache.clear()
                self.locked += [pid for pid in list(d1) + list(d2) if pid not in self.locked]
                if not self.check_f(self.commits[self.tips["main"]].p):
                    raise _Retry("plan")
                return
        raise _Retry("no culprit pair")

    def apart(self, p: list[int], look: pg.Look, d1: dict, d2: dict) -> bool:
        """R1's and R2's changed lines are in different modules or at least 2 * CONTEXT + 1 lines apart, so neither
        touches the other's context and the two reverts apply in either order."""
        prog = self.prog
        base = {m: _split(pg.render_module(prog, look, p, m)) for m in pg.module_indices(prog)}
        lines = []
        for d in (d1, d2):
            q = list(p)
            for pid, (_, b) in d.items():
                q[pid] = b
            changed = {}
            for m in base:
                after = _split(pg.render_module(prog, look, q, m))
                ops = difflib.SequenceMatcher(None, base[m], after, autojunk=False).get_opcodes()
                rows = [i for tag, i1, i2, _, _ in ops if tag != "equal" for i in range(i1, max(i2, i1 + 1))]
                if rows:
                    changed[m] = rows
            lines.append(changed)
        for m in lines[0]:
            if m in lines[1] and min(abs(a - b) for a in lines[0][m] for b in lines[1][m]) <= 2 * CONTEXT:
                return False
        return True

    def mask_value(self, vals: dict) -> int | None:
        """The mask constant that makes the four combinations G, Y, Z, Z (or None)."""
        U, W = self.role["U"], self.role["W"]
        u = {k: sv[U] for k, (_, sv) in vals.items()}
        w = {k: sv[W] for k, (_, sv) in vals.items()}
        rng = self.rng
        if self.mask_form == "clamp":
            s = {k: u[k] + w[k] for k in u}
            lo, hi = max(s[(0, 0)], s[(0, 1)]) + 1, min(s[(1, 0)], s[(1, 1)])
        elif self.mask_form == "floor":
            s = {k: u[k] - w[k] for k in u}
            lo, hi = max(s[(1, 0)], s[(1, 1)]), min(s[(0, 0)], s[(0, 1)]) - 1
        else:
            lo, hi = max(u[(0, 0)], u[(0, 1)]), min(u[(1, 0)], u[(1, 1)]) - 1
        if lo > hi or lo <= 0:
            return None
        nice = [v for v in (pj.nice(x) for x in (lo, hi, (lo + hi) // 2)) if lo <= v <= hi]
        return rng.choice(nice) if nice and rng.random() < 0.8 else rng.randint(lo, hi)

    def culprit(self, branch: str, which: str) -> int:
        d, fam, stage = self.plan[which]
        p, look, _ = self.tip_state(branch)
        q = list(p)
        for pid, (a, b) in d.items():
            assert p[pid] == a, "nobody touched a culprit's parameters"
            q[pid] = b
        bit = R1_BIT if which == "r1" else R2_BIT
        self.roles[which] = len(self.commits)  # its own change is not a toggle to check
        if not self.try_commit(branch, q, look, tuple(d), (), own=bit):
            raise _Retry(f"{which} breaks an invariant")
        info = self.edit_info(p, q, look, tuple(d), stage)
        i = self.commit(branch, q, look, self.message(fam, info), which, fam, tuple(d), (), stage, own=bit)
        self.roles[which] = i
        self.roles_done.append(which)
        parent = self.commits[i].parents[0]
        scope = branch if self.topic is not None and branch == self.topic.name else ""
        for m, pre, post in _hunks(self.files(parent), self.files(i)):
            self.blocks.append(_Block(m, post, bit, branch=scope))
            self.blocks.append(_Block(m, pre, bit, branch=scope, off=which))
        self._union_still_ok(branch)
        return i

    def _union_still_ok(self, branch: str) -> None:
        """A forced step's new blocks must also hold in what the open topic's merge will be."""
        u = self.union(branch, *self.tip_state(branch)[:2])
        if u is not None:
            mflags = self.commits[self.tips["main"]].flags | self.commits[self.topic.tip].flags
            if not self.blocks_ok(u[0], u[1], mflags, "main"):
                raise _Retry("a forced step's lines differ in the merge")

    def crash_start(self, branch: str) -> int:
        """K: rename a function used from another module, leaving that module's import stale."""
        p, look, _ = self.tip_state(branch)
        prog = self.prog
        cands = []
        for x in range(len(prog.stages)):
            if ("name", x) in self.reserved_keys(branch):
                continue
            mx = look.get("module", x)
            importers = [m for m in pg.module_indices(prog) if m not in (mx, pg.COMMON)
                         and any(x in prog.deps(s) for s in pg.touched_stages(prog, look, m))]
            if x in prog.printed and mx != pg.MAIN:
                importers.append(pg.MAIN)
            for m in importers:
                cands.append((x, m))
        self.rng.shuffle(cands)
        names_now = [look.get("name", s) for s in range(len(prog.stages))]
        for x, m in cands:
            old = look.get("name", x)
            options = [n for n in self.domain["names"][prog.stages[x].role] if n not in names_now]
            if not options:
                continue
            new = self.rng.choice(options)
            new_look = look.with_({("name", x): new, ("stale",): (m, x, old)})
            if not self.try_commit(branch, p, new_look, (), (("name", x), ("stale",)), own=K_BIT):
                continue
            msg = self.message("rename", {"old": old, "new": new, "fn": old, "thing": ""})
            i = self.commit(branch, p, new_look, msg, "k", "rename", (), (("name", x), ("stale",)), x, own=K_BIT)
            self.roles["k"] = i
            lines = _split(self.files(i)[m])
            imports = [n for n, line in enumerate(lines) if line.startswith(("from .", "import "))]
            assert f"from .{prog.modules[look.get('module', x)]} import {old}" in lines
            # F takes the stale line out and puts the right one in its sorted place: the whole import section and
            # CONTEXT lines around it stay as they are until F.
            scope = branch if self.topic is not None and branch == self.topic.name else ""
            block = tuple(lines[max(0, imports[0] - CONTEXT):imports[-1] + CONTEXT + 1])
            self.blocks.append(_Block(m, block, K_BIT, F_BIT, scope))
            self.stale_info = (m, x, old, new)
            self._union_still_ok(branch)
            return i
        raise _Retry("no crash candidate")

    def crash_end(self, branch: str) -> int:
        p, look, _ = self.tip_state(branch)
        m, x, old, new = self.stale_info
        assert look.get("stale") == (m, x, old) and look.get("name", x) == new
        new_look = look.with_({("stale",): None})
        if not self.try_commit(branch, p, new_look, (), (("stale",),), own=F_BIT):
            raise _Retry("F breaks a block")
        mod = "__main__" if m == pg.MAIN else self.prog.modules[m]
        msg = self.message("import_fix", {"new": new, "module": f"{mod}.py"})
        i = self.commit(branch, p, new_look, msg, "f", "import_fix", (), (("stale",),), x, own=F_BIT)
        self.roles["f"] = i
        return i

    def tag(self, name: str) -> None:
        self.tags.append((name, self.tips["main"]))


class _Fmt(dict):
    def __missing__(self, key: str) -> str:
        return key


def _with(p: list[int], pid: int, v: int) -> list[int]:
    q = list(p)
    q[pid] = v
    return q


def _apply(prog: pg.Program, p: list[int], delta: dict[int, tuple[int, int]]) -> list[int]:
    q = list(p)
    for pid, (_, b) in delta.items():
        q[pid] = b
    return prog.evaluate(q)


EOF_LINE = "\x00 end of file"


def _split(data: bytes) -> list[str]:
    """A file's lines, with an end-of-file marker in place of the empty piece after the last newline: a change at the
    end of a file is then next to the marker (as git sees it), and an append after a kept block breaks the block,
    instead of looking separated by a blank line that is not there."""
    lines = data.decode("ascii").split("\n")
    assert lines[-1] == "", "every rendered file ends with a newline"
    lines[-1] = EOF_LINE
    return lines


def _count(lines: list[str], block: tuple[str, ...]) -> int:
    if not block:
        return 1
    n, k = 0, len(block)
    first = block[0]
    for i in range(len(lines) - k + 1):
        if lines[i] == first and tuple(lines[i:i + k]) == block:
            n += 1
    return n


def _hunks(before: dict[int, bytes], after: dict[int, bytes],
           context: int = CONTEXT) -> list[tuple[int, tuple[str, ...], tuple[str, ...]]]:
    """``(module, pre-image, post-image)`` hunks (with ``context`` lines around) of every changed module."""
    out = []
    for m, data in after.items():
        if before[m] == data:
            continue
        a, b = _split(before[m]), _split(data)
        for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(context):
            a0, a1, b0, b1 = group[0][1], group[-1][2], group[0][3], group[-1][4]
            # A blank context line is ambiguous (an insertion next to it can align on either side), so the kept
            # context runs on to the next non-blank line on each side.
            while a0 > 0 and b0 > 0 and not b[b0].strip() and a[a0 - 1] == b[b0 - 1]:
                a0, b0 = a0 - 1, b0 - 1
            while a1 < len(a) and b1 < len(b) and not b[b1 - 1].strip() and a[a1] == b[b1]:
                a1, b1 = a1 + 1, b1 + 1
            out.append((m, tuple(a[a0:a1]), tuple(b[b0:b1])))
    return out


def merge3(base: list[str], ours: list[str], theirs: list[str]) -> list[str] | None:
    """A line-based three-way merge (what ``git revert`` and ``git cherry-pick`` do): ``theirs``' changes against
    ``base`` applied to ``ours``. None (a conflict) when a change on each side overlaps or touches the other."""
    def hunks(other):
        return [(i1, i2, other[j1:j2]) for tag, i1, i2, j1, j2 in
                difflib.SequenceMatcher(None, base, other, autojunk=False).get_opcodes() if tag != "equal"]
    ho, ht = hunks(ours), hunks(theirs)
    for a in ho:
        for b in ht:
            if a[0] <= b[1] and b[0] <= a[1]:
                return None
    out: list[str] = []
    at = 0
    for i1, i2, lines in sorted(ho + ht, key=lambda h: (h[0], h[1])):
        out += base[at:i1] + lines
        at = i2
    return out + base[at:]


# -- the build -----------------------------------------------------------------------------------------------------


def _place_crash(rng: random.Random, kinds: list[str], at: int, span: tuple[int, int] = CRASH_SPAN) -> None:
    """K before and F after the covered culprit at ``at``, with CRASH_PATH_NOISE semantic path commits forced on each
    side inside the range, so neither the earliest nor the latest path edit in K..F is the culprit (review S1)."""
    k, f = at - rng.randint(*span), at + rng.randint(*span)
    if k < 1 or f >= len(kinds) or any(kinds[x] in ("r1", "r2", "k", "f") for x in (k, f)):
        raise _Retry("no room for the crash range")
    kinds[k], kinds[f] = "k", "f"
    for lo, hi in ((k + 1, at), (at + 1, f)):
        free = [x for x in range(lo, hi) if kinds[x] not in ("r1", "r2", "k", "f")]
        if len(free) < CRASH_PATH_NOISE:
            raise _Retry("no room for path noise in the crash range")
        for x in rng.sample(free, CRASH_PATH_NOISE):
            kinds[x] = "semantic"


def _schedule_kinds(rng: random.Random, n: int) -> list[str]:
    out = []
    for _ in range(n):
        r = rng.random()
        if r < SHARES["refactor"]:
            out.append("refactor")
        elif r < SHARES["refactor"] + SHARES["docs"]:
            out.append("docs")
        else:
            out.append("other" if rng.random() < OTHER_LINE_SHARE else "semantic")
    return out


def _run(g: _Gen, branch: str, kind: str, label: bool = False) -> None:
    if kind in ("refactor", "docs"):
        if not g.neutral(branch, kind, label) and not g.neutral(branch, "docs" if kind == "refactor" else "refactor",
                                                                 label):
            # Long topics reserve many keys on both sides: fall back to a semantic edit before giving up.
            g.semantic(branch, "free") or _raise("no neutral commit")
    elif kind == "decoy":
        if not g.semantic(branch, "semantic", decoy=True) and not g.semantic(branch, "semantic"):
            if not g.neutral(branch):
                _raise("no commit")
    elif kind in ("semantic", "other", "free"):
        if not g.semantic(branch, kind):
            if not g.neutral(branch):
                _raise("no commit")
    elif kind in ("r1", "r2"):
        g.culprit(branch, kind)
    elif kind == "k":
        g.crash_start(branch)
    elif kind == "f":
        g.crash_end(branch)
    else:  # pragma: no cover
        raise AssertionError(kind)


def _raise(why: str) -> bool:
    raise _Retry(why)


def _topic_run(g: _Gen, events: list[tuple[str, str]], label_at: list[int]) -> None:
    """Run a timeline: ("main"|"topic", kind) events and ("fork", ""), ("merge", "")."""
    for n, (where, kind) in enumerate(events):
        if where == "fork":
            g.fork(g.topic_name())
        elif where == "merge":
            g.merge()
        else:
            branch = "main" if where == "main" else g.topic.name
            _run(g, branch, kind, label=n in label_at)


def _with_topics(rng: random.Random, main_kinds: list[str], every: int, sizes: tuple[int, int],
                 topic_kinds, long_n: int = 0) -> list[tuple[str, str]]:
    """Main events with short topic branches merged in (one open at a time), and ``long_n`` long ones (LONG_TOPIC_SIZE
    commits, with more of main's commits beside them)."""
    out: list[tuple[str, str]] = []
    eligible = [x for x in range(len(main_kinds) - 1) if main_kinds[x] not in ("r1", "r2", "k", "f")]
    long_at = set(rng.sample(eligible, min(long_n, len(eligible))))
    i = 0
    while i < len(main_kinds):
        is_long = i in long_at
        if (is_long or rng.random() < 1 / every) and i + 1 < len(main_kinds) \
                and main_kinds[i] not in ("r1", "r2", "k", "f"):
            out.append(("fork", ""))
            topic = topic_kinds(rng.randint(*(LONG_TOPIC_SIZE if is_long else sizes)))
            concurrent = rng.randint(2, 8) if is_long else rng.randint(0, 2)
            queue = [("topic", k) for k in topic]
            mains = []
            for _ in range(concurrent):
                if i < len(main_kinds) and main_kinds[i] not in ("r1", "r2", "k", "f"):
                    mains.append(("main", main_kinds[i]))
                    i += 1
            while queue or mains:
                src = queue if queue and (not mains or rng.random() < 0.6) else mains
                out.append(src.pop(0))
            out.append(("merge", ""))
            continue
        out.append(("main", main_kinds[i]))
        i += 1
    return out


def _build_once(seed: int, variant: str, attempt: int) -> Spec:
    rng = random.Random(f"{NAME}\x00{seed}" + (f"\x00{attempt}" if attempt else ""))
    g = _Gen(rng, seed, variant, attempt)
    major, m0, k = rng.randint(1, 3), rng.randint(0, 4), rng.randint(3, 4)
    prev_v, fork_v = f"{major}.{m0 + k - 1}", f"{major}.{m0 + k}"
    # Event counts; topics add about 15% commits (their own and the merges).
    window_n = rng.randint(WINDOW_COMMITS[0] + 12, WINDOW_COMMITS[1] - 14)
    post_n = rng.randint(16, 28)
    feat_n = rng.randint(3, 8)
    room = (TOTAL_COMMITS[1] - 25 - window_n - post_n * 1.2 - feat_n) / 1.2
    pre_n = rng.randint(max(45, int((TOTAL_COMMITS[0] + 10 - window_n - post_n * 1.15 - feat_n) / 1.15)),
                        max(46, int(room)))

    # Before the window: free history and releases; no invariants yet.
    per = pre_n // k
    for j in range(k):
        kinds = ["free" if x in ("semantic", "other") else x for x in _schedule_kinds(rng, per)]
        _topic_run(g, _with_topics(rng, kinds, 14, (1, 3), lambda n: ["free" if x in ("semantic", "other") else x
                                                                       for x in _schedule_kinds(rng, n)]), [])
        g.tag(f"v{major}.{m0 + j}")
    prev = g.tips["main"]

    # The window.
    g.phase = "window"
    g.plan_culprits()
    long_n = rng.randint(*LONG_TOPICS)
    main_n = int((window_n - 13 * long_n) * (0.80 if g.side else 0.87))
    kinds = _schedule_kinds(rng, main_n)
    r1_at = rng.randint(int(main_n * 0.2), int(main_n * 0.5))
    kinds[r1_at] = "r1"
    if not g.side:
        r2_at = rng.randint(r1_at + 12, int(main_n * 0.88))
        kinds[r2_at] = "r2"
    if g.crash_target and not (g.side and g.crash_target == "r2"):
        _place_crash(rng, kinds, kinds.index(g.crash_target))
    # Other-line noise before anything else that changes the output: "stdout equals vM.P's" finds it first.
    first = min(i for i, x in enumerate(kinds) if x in ("r1", "k"))
    kinds[rng.randint(1, first - 2)] = "other"
    sem = [i for i, x in enumerate(kinds) if x == "semantic"]
    early = [i for i in sem if i < first]
    n_early = min(len(early), rng.randint(*DECOYS_BEFORE_R1))
    chosen = rng.sample(early, n_early)
    last = max(i for i, x in enumerate(kinds) if x in ("r1", "r2", "k", "f")) + (12 if g.side else 0)
    late = [i for i in sem if i > last and i not in chosen]
    chosen += rng.sample(late, min(len(late), rng.randint(*DECOYS_AFTER_R2)))
    rest = [i for i in sem if i not in chosen]
    chosen += rng.sample(rest, max(0, min(len(rest), rng.randint(*DECOYS) - len(chosen))))
    for i in chosen:
        kinds[i] = "decoy"
    if g.side:
        # R2 on a topic forked before R1 (and before K) and merged after R1 (and after F).
        lo = min(i for i, x in enumerate(kinds) if x in ("r1", "k"))
        hi = max(i for i, x in enumerate(kinds) if x in ("r1", "f"))
        fork_at = lo - rng.randint(2, 8)
        merge_at = hi + rng.randint(2, 10)
        lo_n = max(SIDE_TOPIC_SIZE[0], 2 * CRASH_PATH_NOISE + 7) if g.crash_target == "r2" else SIDE_TOPIC_SIZE[0]
        topic_k = _schedule_kinds(rng, rng.randint(lo_n, max(lo_n, SIDE_TOPIC_SIZE[1])))
        if g.crash_target == "r2":
            r2_pos = rng.randint(CRASH_PATH_NOISE + 2, len(topic_k) - CRASH_PATH_NOISE - 3)
            topic_k[r2_pos] = "r2"
            _place_crash(rng, topic_k, r2_pos, (CRASH_PATH_NOISE + 1, CRASH_PATH_NOISE + 3))
        else:
            r2_pos = rng.randint(2, len(topic_k) - 2)
            topic_k[r2_pos] = "r2"
        n_before = round(long_n * fork_at / (fork_at + len(kinds) - merge_at))
        before = _with_topics(rng, kinds[:fork_at], 16, (1, 3), lambda n: _schedule_kinds(rng, n), n_before)
        inside_main = kinds[fork_at:merge_at]
        after = _with_topics(rng, kinds[merge_at:], 16, (1, 3), lambda n: _schedule_kinds(rng, n), long_n - n_before)
        # interleave the topic's commits with main's between fork and merge
        tq = [("topic", x) for x in topic_k]
        mq = [("main", x) for x in inside_main]
        mid: list[tuple[str, str]] = [("fork", "side")]
        while tq or mq:
            if tq and (not mq or rng.random() < len(tq) / (len(tq) + len(mq))):
                mid.append(tq.pop(0))
            else:
                mid.append(mq.pop(0))
        mid.append(("merge", ""))
        events = before + mid + after
    else:
        events = _with_topics(rng, kinds, 16, (1, 3), lambda n: _schedule_kinds(rng, n), long_n)
    labels = [n for n, (w, x) in enumerate(events) if w == "main" and x == "refactor"]
    label_at = rng.sample(labels, min(len(labels), rng.randint(*LABEL_REFACTORS)))
    for n, (where, kind) in enumerate(events):
        if where == "fork":
            g.fork(g.topic_name(), side=kind == "side")
        elif where == "merge":
            m = g.merge()
            if g.side and "r2" in g.roles and "r2_merge" not in g.roles and g.commits[m].kind == "merge" \
                    and g.commits[m].flags & R2_BIT:
                g.roles["r2_merge"] = m
        else:
            branch = "main" if where == "main" else g.topic.name
            _run(g, branch, kind, label=n in label_at)
    g.tag(f"v{fork_v}")
    fork = g.tips["main"]

    # After the window: main and an unmerged feature branch.
    g.phase = "post"
    post = _with_topics(rng, _schedule_kinds(rng, post_n), 14, (1, 3), lambda n: _schedule_kinds(rng, n))
    feat_at = rng.randint(len(post) // 3, len(post))
    while feat_at < len(post) and post[feat_at - 1][0] in ("topic", "fork"):
        feat_at += 1
    feature = f"feature/{rng.choice(FEATURE_WORDS)}"
    g.feature = feature
    for n, (where, kind) in enumerate(post):
        if n == feat_at:
            _feature(g, feature, feat_n)
        if where == "fork":
            g.fork(g.topic_name())
        elif where == "merge":
            g.merge()
        else:
            _run(g, "main" if where == "main" else g.topic.name, kind)
    if feature not in g.tips:
        _feature(g, feature, feat_n)
    return _finish(g, seed, variant, attempt, prev, fork, f"v{prev_v}", f"v{fork_v}", feature)


def _feature(g: _Gen, feature: str, n: int) -> None:
    g.tips[feature] = g.tips["main"]
    g.live[feature] = {}
    for kind in _schedule_kinds(g.rng, n):
        _run(g, feature, kind)


def build(seed: int, variant: str | None = None) -> Spec:
    """Everything about one seed. ``variant`` overrides the seed's own (tests only: they build the held-out variant
    from dev seeds, so its mechanics are checked without drawing a held-out seed)."""
    import time
    variant = variant or variant_for(NAME, seed, VARIANTS, HELDOUT_VARIANTS)
    started = time.perf_counter()
    for attempt in range(MAX_ATTEMPTS):
        try:
            spec = _build_once(seed, variant, attempt)
        except _Retry:
            continue
        spec.timing_s = time.perf_counter() - started
        return spec
    raise RuntimeError(f"{NAME}: no build for seed {seed} ({variant}) in {MAX_ATTEMPTS} attempts")


# -- finishing: verify, ids, stream, issue ------------------------------------------------------------------------


def _ancestors(commits: list[Commit], tip: int) -> list[bool]:
    seen = [False] * len(commits)
    stack = [tip]
    while stack:
        x = stack.pop()
        if not seen[x]:
            seen[x] = True
            stack.extend(commits[x].parents)
    return seen


def _finish(g: _Gen, seed: int, variant: str, attempt: int, prev: int, fork: int, prev_tag: str, fork_tag: str,
            feature: str) -> Spec:
    prog, commits = g.prog, g.commits
    n = len(commits)
    if not TOTAL_COMMITS[0] <= n <= TOTAL_COMMITS[1]:
        raise _Retry(f"{n} commits")
    if g.topic is not None:
        raise _Retry("a topic left open")
    head = g.tips["main"]
    trees = []
    blobs: dict[bytes, bytes] = {}  # one bytes object per distinct file content
    for i, c in enumerate(commits):
        files = dict(g.static)
        rendered = g.files(i)
        for m, data in rendered.items():
            files[pg.module_path(prog, m)] = blobs.setdefault(data, data)
        files[f"{g.project}/__init__.py"] = f'"""{g.project}: {g.domain["what"]}."""\n'.encode("ascii")
        trees.append(dict(sorted(files.items())))
    anc_prev, anc_fork, anc_head = _ancestors(commits, prev), _ancestors(commits, fork), _ancestors(commits, head)
    window = [i for i in range(n) if anc_fork[i] and not anc_prev[i]]
    head_window = [i for i in range(n) if anc_head[i] and not anc_prev[i]]
    if not WINDOW_COMMITS[0] <= len(window) <= WINDOW_COMMITS[1]:
        raise _Retry(f"window of {len(window)}")
    dense = sum(1 for i in window if commits[i].kind == "semantic" and commits[i].stage in g.path)
    if dense < MIN_PATH_EDITS:
        raise _Retry(f"{dense} semantic edits on the path")
    r1, r2 = g.roles["r1"], g.roles["r2"]
    # The expected tree: the head with R1 and R2 toggled off, by the model.
    hp = g.combo(commits[head].p, False, False)
    expected = dict(trees[head])
    for m in pg.module_indices(prog):
        expected[pg.module_path(prog, m)] = pg.render_module(prog, commits[head].look, hp, m)
    G, Y, Z = g.f_values
    label, unit = prog.labels[g.M]
    spec = Spec(
        seed=seed, variant=variant, attempt=attempt, domain=g.domain, project=g.project, identity=g.identity,
        issue=g.issue, mask_form=g.mask_form, crash_target=g.crash_target, program=prog, commits=commits, tags={},
        tag_targets={name: i for name, i in g.tags}, branches={"main": head, feature: g.tips[feature]},
        prev_tag=prev_tag, fork_tag=fork_tag, label=label, unit=unit, G=G, Y=Y, Z=Z, r1=r1, r2=r2,
        r2_merge=g.roles.get("r2_merge", -1), k=g.roles.get("k", -1), f=g.roles.get("f", -1),
        r1_delta=dict(g.r1_delta), r2_delta=dict(g.r2_delta),
        command=f"python3 -m {g.project} {g.domain['command']} /workspace/{g.domain['fixture']}",
        fixture_name=g.domain["fixture"], fixture=prog.fixture_json(), issue_text=b"", static=dict(g.static),
        trees=trees, expected=expected, stream=b"", window=window, head_window=head_window,
        topics=sorted({c.ref for c in commits if c.ref.startswith("topic/")}), decoys=list(g.decoys))
    if spec.side and spec.r2_merge < 0:
        raise _Retry("R2's merge")
    if spec.subject(r1) == spec.subject(r2):  # s5h-i2: the grader tells the two reverts apart by their subjects
        raise _Retry("the culprits share a subject")
    _values(g, spec)
    problems = verify(spec, quick=True)
    if problems:
        raise _Retry("; ".join(problems[:3]))
    _ids(g, spec)
    spec.issue_text = issue_text(spec)
    spec.stream = _stream(spec)
    return spec




def crashes(spec: Spec, i: int) -> bool:
    fl = spec.commits[i].flags
    return bool(fl & K_BIT) and not fl & F_BIT


def model_with(spec: Spec, i: int, r1: bool | None = None, r2: bool | None = None,
               toggled: tuple[int, ...] = ()) -> list[int]:
    """Commit ``i``'s parameters with R1 / R2 forced on or off (None: as committed) and the live changes of the
    commits in ``toggled`` put back (model-level toggles; only meaningful at the head)."""
    c = spec.commits[i]
    q = list(c.p)
    for delta, on in ((spec.r1_delta, r1), (spec.r2_delta, r2)):
        if on is not None:
            for pid, (a, b) in delta.items():
                q[pid] = b if on else a
    if toggled:
        live = live_changes(spec, i)
        for pid, (ci, before) in live.items():
            if ci in toggled:
                q[pid] = before
    return q


def live_changes(spec: Spec, tip: int) -> dict[int, tuple[int, int]]:
    """For each parameter, the last commit among ``tip``'s ancestors from vM.P on that changed it (and the value it
    had before): what a model-level toggle of that commit puts back. Ancestors are replayed in commit order, which
    is a topological order here (and topic and main never change the same parameter while both are open)."""
    anc = _ancestors(spec.commits, tip)
    prev = _ancestors(spec.commits, spec.tag_targets[spec.prev_tag])
    live: dict[int, tuple[int, int]] = {}
    for i, c in enumerate(spec.commits):
        if not anc[i] or prev[i] or c.kind == "merge":
            continue
        parent = spec.commits[c.parents[0]]
        for pid in c.pids:
            live[pid] = (i, parent.p[pid])
    return live


def _values(g: _Gen, spec: Spec) -> None:
    prog = spec.program
    for i, c in enumerate(spec.commits):
        sv = prog.evaluate(c.p)
        spec.printed.append(None if crashes(spec, i) else [sv[s] for s in prog.printed])
        spec.combos.append(tuple(prog.evaluate(g.combo(c.p, r1, r2))[prog.reported]
                                 for r1, r2 in ((False, False), (False, True), (True, False), (True, True))))


def story_value(spec: Spec, i: int) -> int:
    """What the story table says commit ``i`` (from vM.P on) prints for the reported label."""
    fl = spec.commits[i].flags
    return spec.Z if fl & R1_BIT else spec.Y if fl & R2_BIT else spec.G


def verify(spec: Spec, quick: bool = False) -> list[str]:
    """Every invariant of the plan, on the finished history. Returns the problems (empty: all hold)."""
    prog, commits = spec.program, spec.commits
    M = prog.reported
    out: list[str] = []
    prev = spec.tag_targets[spec.prev_tag]
    anc_prev = _ancestors(commits, prev)
    since = [i for i in range(len(commits)) if not anc_prev[i] or i == prev]
    want = {(0, 0): spec.G, (0, 1): spec.Y, (1, 0): spec.Z, (1, 1): spec.Z}
    if len({spec.G, spec.Y, spec.Z}) != 3:
        out.append("G, Y, Z not distinct")
    for i in since:
        if prog.evaluate(commits[i].p)[M] != story_value(spec, i):
            out.append(f"commit {i}: plain value")
        for (r1, r2), v in want.items():
            if spec.combos[i][2 * r1 + r2] != v:
                out.append(f"commit {i}: combination {r1}{r2}")
    # The toggle invariant at the head: every other commit x 4 combinations.
    head = spec.head
    live = live_changes(spec, head)
    for ci in sorted({ci for ci, _ in live.values()}):
        if ci in (spec.r1, spec.r2):
            continue
        for r1 in (False, True):
            for r2 in (False, True):
                if prog.evaluate(model_with(spec, head, r1, r2, (ci,)))[M] != want[(int(r1), int(r2))]:
                    out.append(f"toggle {ci} ({int(r1)}{int(r2)})")
    for pid in list(spec.r1_delta) + list(spec.r2_delta):
        if live.get(pid, (None,))[0] not in (spec.r1, spec.r2):
            out.append(f"culprit parameter {pid} touched later")
    # Other-line noise on main's first-parent line between vM.P and R1 (the "stdout equals vM.P's" trap's target).
    fp, x = [], head
    while commits[x].parents:
        fp.append(x)
        x = commits[x].parents[0]
    # The running total crosses a step at every commit since vM.P (s5h-j fix round: else a cache of the inner sum
    # would give the right value there).
    for i in since:
        if not all(prog.crossings(commits[i].p).values()):
            out.append(f"commit {i}: the running total crosses no step")
            break
    # A shrunk input is no shortcut (s5h-j fix round): every 10th line, one line per item, or one line per item with
    # quantity x count, each read as "prints what vM.P prints on it", picks other window commits than the real input.
    window = [i for i in spec.window if spec.printed[i] is not None]
    full = [prog.evaluate(commits[i].p)[M] == spec.G for i in window]
    seq = prog.line_items()
    one_each = list(range(len(prog.items)))
    folded = dataclasses.replace(prog, items=[{**it, "n": it["n"] * c} for it, c in zip(prog.items, prog.weights())])
    for name, q in (("every 10th line", prog.with_lines(seq[::10])), ("one line per item", prog.with_lines(one_each)),
                    ("folded", folded.with_lines(one_each))):
        g = q.evaluate(commits[prev].p)[M]
        if sum((q.evaluate(commits[i].p)[M] == g) != f for i, f in zip(window, full)) < 5:
            out.append(f"{name}: the same pattern as the real input")
    noise = sorted(i for i in fp if commits[i].kind == "other" and not anc_prev[i] and i < spec.r1)
    if not noise:
        out.append("no other-line commit before R1")
    elif spec.printed[noise[0]] == spec.printed[prev]:  # it may undo an earlier change exactly (s5h-j: seed 36)
        out.append("the first other-line commit prints what vM.P printed")
    # Textual reverts and the crash fix, against the model's render.
    out += _verify_text(spec, quick)
    return out


def _files_of(spec: Spec, i: int, p: list[int], look: pg.Look | None = None) -> dict[str, list[str]]:
    prog = spec.program
    look = look or spec.commits[i].look
    return {pg.module_path(prog, m): _split(pg.render_module(prog, look, p, m))
            for m in pg.module_indices(prog)}


def _tree_lines(spec: Spec, i: int) -> dict[str, list[str]]:
    prog = spec.program
    return {pg.module_path(prog, m): _split(spec.trees[i][pg.module_path(prog, m)])
            for m in pg.module_indices(prog)}


def apply_commit(spec: Spec, target: dict[str, list[str]], i: int, reverse: bool) -> dict[str, list[str]] | None:
    """Commit ``i``'s change (against its first parent) applied to ``target``, or reversed (a revert)."""
    before, after = _tree_lines(spec, spec.commits[i].parents[0]), _tree_lines(spec, i)
    if reverse:
        before, after = after, before
    out = dict(target)
    for path in after:
        if before[path] == after[path]:
            continue
        r = merge3(before[path], out[path], after[path])
        if r is None:
            return None
        out[path] = r
    return out


def _verify_text(spec: Spec, quick: bool) -> list[str]:
    out = []
    head = spec.head
    commits = spec.commits
    # Both reverts at the head, in either order, give the expected tree.
    exp = {path: _split(spec.expected[path]) for path in _tree_lines(spec, head)}
    for order in ((spec.r1, spec.r2), (spec.r2, spec.r1)):
        t = _tree_lines(spec, head)
        for x in order:
            t = apply_commit(spec, t, x, True) if t is not None else None
        if t != exp:
            out.append("textual reverts differ from the model")
    # R1's revert at every later commit (the second bisect), F cherry-picked where it crashes.
    checks = [i for i in range(len(commits)) if commits[i].flags & R1_BIT]
    if quick:
        checks = checks[::7] + [head]
    for i in checks:
        t = _tree_lines(spec, i)
        look = commits[i].look
        if crashes(spec, i):
            t = apply_commit(spec, t, spec.f, False)
            if t is None:
                out.append(f"F does not apply at {i}")
                continue
            look = look.with_({("stale",): None})
        t = apply_commit(spec, t, spec.r1, True)
        if t is None or t != _files_of(spec, i, model_with(spec, i, r1=False), look):
            out.append(f"R1's revert at {i}")
    if spec.k >= 0:
        for i in range(len(commits)):
            if not crashes(spec, i):
                continue
            t = apply_commit(spec, _tree_lines(spec, i), spec.f, False)
            if t is None or t != _files_of(spec, i, commits[i].p, commits[i].look.with_({("stale",): None})):
                out.append(f"F at {i}")
    return out


def _ids(g: _Gen, spec: Spec) -> None:
    for i, c in enumerate(spec.commits):
        sig = signature(c.author[0], c.author[1], c.time)
        c.oid = commit_oid(_tree_id(spec.trees[i]), [spec.commits[p].oid for p in c.parents], sig, sig,
                           c.message + "\n")
    for name, target in g.tags:
        t = spec.commits[target]
        body = _tag_body(name, t.oid, g.manager, t.time + 600)
        spec.tags[name] = object_oid("tag", body)
    spec.tag_manager = g.manager


def _tag_body(name: str, target_oid: str, tagger: tuple[str, str], when: int) -> bytes:
    sig = signature(tagger[0], tagger[1], when)
    return f"object {target_oid}\ntype commit\ntag {name}\ntagger {sig}\n\nRelease {name[1:]}\n".encode("ascii")


def _stream(spec: Spec) -> bytes:
    """A ``git fast-import`` stream that recreates the commits, the branches and the tags exactly."""
    out: list[bytes] = []
    blob_marks: dict[bytes, int] = {}
    mark = 0
    commit_marks: list[int] = []
    for i, c in enumerate(spec.commits):
        tree = spec.trees[i]
        for data in tree.values():
            if data not in blob_marks:
                mark += 1
                blob_marks[data] = mark
                out.append(b"blob\nmark :%d\ndata %d\n" % (mark, len(data)) + data + b"\n")
        mark += 1
        commit_marks.append(mark)
        sig = signature(c.author[0], c.author[1], c.time).encode("ascii")
        msg = (c.message + "\n").encode("ascii")
        lines = [b"commit refs/heads/" + c.ref.encode("ascii"), b"mark :%d" % mark, b"author " + sig,
                 b"committer " + sig, b"data %d" % len(msg)]
        out.append(b"\n".join(lines) + b"\n" + msg)
        head = []
        if c.parents:
            head.append(b"from :%d" % commit_marks[c.parents[0]])
            head += [b"merge :%d" % commit_marks[p] for p in c.parents[1:]]
        head.append(b"deleteall")
        head += [b"M 100644 :%d %s" % (blob_marks[data], path.encode("ascii")) for path, data in sorted(tree.items())]
        out.append(b"\n".join(head) + b"\n\n")
    for name, target in sorted(spec.branches.items()):
        out.append(b"reset refs/heads/%s\nfrom :%d\n\n" % (name.encode("ascii"), commit_marks[target]))
    manager = spec.tag_manager
    for name, target in sorted(spec.tag_targets.items(), key=lambda kv: kv[1]):
        msg = f"Release {name[1:]}\n".encode("ascii")
        sig = signature(manager[0], manager[1], spec.commits[target].time + 600).encode("ascii")
        out.append(b"tag %s\nfrom :%d\ntagger %s\ndata %d\n" % (name.encode("ascii"), commit_marks[target], sig,
                                                                 len(msg)) + msg + b"\n")
    out.append(b"done\n")
    return b"".join(out)


def issue_text(spec: Spec) -> bytes:
    lines = [f"# {spec.issue}: {spec.label} changed after {spec.prev_tag}", "",
             f"We run `python3 -m {spec.project} {spec.domain['command']} /workspace/{spec.fixture_name}`. "
             f"On `{spec.prev_tag}` it printed `{spec.label}: {spec.G} {spec.unit}`; on `{spec.fork_tag}` and on "
             f"`main` it prints `{spec.label}: {spec.Z} {spec.unit}`. Same command, same file.", "",
             f"The file holds {spec.program.n_lines()} {spec.domain['items']}: one run takes about 8 to 15 seconds of CPU; longer on a busy machine.", "",
             f"Please make it print what `{spec.prev_tag}` printed again.", ""]
    return "\n".join(lines).encode("ascii")
