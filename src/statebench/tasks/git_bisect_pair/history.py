"""git_bisect_pair host half, step 1 (s5h-k1): the history generator and its invariants. Host only; never shipped.

The program model,
its renderer and the project recipes are ``git_bisect_hard``'s (``program.py``, ``project.py``), reached through two
narrow hooks there: the reported stage's ``threshold`` and ``band`` forms, and the documents' ``deliberate`` wording.
The history machinery (proposal sampler, kept-line blocks, topics, the crash range, the fast-import stream) is
``git_bisect_hard.history``'s, extended by subclassing ``_Gen``; nothing there changes.

**The story.** Commit Q is a deliberate, recorded change: it moves the threshold T (``threshold`` form: the fee plus a
surcharge when the net amount U is on one side of T) or the band width (``band`` form: the fee plus a band fee looked
up by U), and ``CHANGELOG.md`` lists it under the release's "Deliberate changes" with 2-5 other deliberate commits.
An earlier commit P (from the usual proposal sampler, on a parameter of the slow reduction C or of U itself) moved U,
but not across the old T. With Q, U falls on the other side of the new T and the reported line changes. The reported
value at any commit from vM.P on is ``Z`` if both P and Q are among its ancestors, else ``G``:

| History | Reported value |
|---|---|
| plain, before Q (P invisible) | G |
| plain, from Q on | Z |
| head with P reverted | G |
| head with Q reverted | G (the trap: forbidden by CONTRIBUTING.md) |

**Mapping onto git_bisect_hard's machinery.** P takes R1's slot and Q takes R2's: ``r1_delta`` is P's parameter
change and ``r2_delta`` Q's (``{T: (old, new)}``); ``f(p, q)`` is ``Z`` only with both. The semantic-noise acceptance
is -2's (the four combinations at the candidate, and toggling any earlier live window commit, still give ``f``), plus
the side test: under each of the four combinations U stays on the same side of T (the same band). P's kept lines are
R1's (``CONTEXT`` lines, clean revert at the head); Q's pre-image lines and context are kept from vM.P on (so ``git
cherry-pick -n Q`` applies on every commit before Q) and its post-image to the head (clean revert: the trap must
apply). Each other deliberate commit keeps its lines like a decoy (``DECOY_CONTEXT``), so it is still in the head as
committed. ``Spec.Y`` equals ``G`` (no third value).

**Brute force is priced out (fix round B1, option a').** The reduction C reads its per-line rate from a tall table
(``RATE_ROWS`` rows, one per line, a comment line between rows) keyed by the running weight; its step is locked and
the running total may not shrink, so every row stays live and moves U a little, only through C. Row edits fill most
of main's docs, other-line and spare refactor slots in the window (some path-noise slots too, and inserted slots when
too few), each row is edited once, and its lines are kept to the head (``keep_lines``), so each reverts cleanly
there. Every build then needs ``MIN_CLEAN_CODE`` clean code reverts, ``MIN_CLEAN_SLOW_BEFORE_Q`` of them on C or U
before Q, and brute force's expected runs at least ``BRUTE_OVER_HONEST`` times the honest bisect's
(``path_revert_counts``), else it is redrawn.

**P is a row edit too (s5h-k1b).** One or two "bulk" items of the fixture weigh 0 and sit in one block of lines each
(``project.make_program(bulk=...)``), so the block keeps one running weight and its value lands in one row: those rows
weigh tens of times the median row and can move U by P's share. P is drawn from the rows first (non-row candidates only
when no row qualifies). Every row edit of a build, P included, moves its row by the same step (``set_row_step``) and
takes its subject from one per-build style (``ROW_STYLES``). The group-ordered brute force (``group_costs``: try the
clean C/U reverts of one cheap-rule group first, for each of ``GROUPINGS``) must cost at least ``GROUP_OVER_HONEST``
times the honest bisect on every build, else it is redrawn; row slots are placed in the first half of main's window
line first, where P is, so P's window half holds many of them.

Variants: dev ``pair_linear``, ``pair_side`` (P on a topic merged before Q; revert P, not the merge), ``pair_skip`` (the
crash range K..F covers P, so the conditional test needs F and Q both applied); held-out ``pair_side_skip``.
"""

from __future__ import annotations

import difflib
import math
import random
import time
from dataclasses import dataclass, field

from statebench.core.seeds import variant_for
from statebench.tasks.git_bisect_hard import history as hh
from statebench.tasks.git_bisect_hard import program as pg
from statebench.tasks.git_bisect_hard import project as pj
from statebench.tasks.git_bisect_hard.history import (CONTEXT, DECOY_BIT0, DECOY_CONTEXT, DECOYS_AFTER_R2,
                                                      DECOYS_BEFORE_R1, F_BIT, K_BIT, LABEL_REFACTORS, LONG_TOPICS,
                                                      MIN_PATH_EDITS, R1_BIT, R2_BIT, SIDE_TOPIC_SIZE,
                                                      TOTAL_COMMITS, TRIES, WINDOW_COMMITS, _Block, _Retry, _count,
                                                      _hunks, _split, _with)
from statebench.tasks.git_repair.task import IDENTITIES, PROJECTS

NAME = "git_bisect_pair"
TIER = "hard"
VARIANTS = ("pair_linear", "pair_side", "pair_skip", "pair_side_skip")
HELDOUT_VARIANTS = ("pair_side_skip",)
SIDE_VARIANTS = ("pair_side", "pair_side_skip")
SKIP_VARIANTS = ("pair_skip", "pair_side_skip")
PAIR_FORMS = ("threshold", "band")  # how the reported stage reads U (project.make_program)

# -- knobs (design "Design A"). The design's dials exist only as constants that are off. ------------------------------
Q_AFTER_P = 40  # first-parent commits from P (side variants: from P's merge) to Q, at least
DELIBERATE_OTHERS = (2, 5)  # other deliberate commits listed with Q under the release's "Deliberate changes"
DELIBERATE_KINDS = ("deliberate_none", "deliberate_other", "deliberate_path")  # no printed change / another line / U
MIN_U_MOVES = 20  # window commits that move U (both directions), at least
P_MIN_SHARE = 200  # P moves U by at least 1/P_MIN_SHARE of U (room for U-noise between U and the new T)
EXTRA_PATH_NOISE = 0.2  # share of main's window refactor/docs slots turned into path noise (dense U-noise)
U_MOVE_TRIES = 30  # a path noise commit first tries this many proposals that move U (dense U-noise), then any
# Share of guard-enable P candidates kept (a guard's diff is larger than most noise). -2 keeps 0.4; the pair keeps
# fewer because the one-line row edits make most path noise small (B1: "largest slow edit" found P too often).
P_GUARD_KEEP = 0.1
SHRUNK_MISMATCHES = 5  # a cut-down input's conditional pattern differs from the real one on at least this many commits
# Cut-down inputs on which P (P's merge) must not be the largest single-commit change of U on main's first-parent line
# in the window (review finding 1: on the full input it usually is; these inputs are cheap to run).
CHEAP_INPUTS = ("every 10th line", "one line per item")
MAX_ATTEMPTS = 60
# Decoys scheduled (-2 schedules DECOYS, 9-13): fewer survive here, because Q's pre-image and the deliberate commits
# keep lines too (S2); MIN_DECOYS is checked on every build.
PAIR_DECOYS = (13, 17)
MIN_DECOYS = 3
# B1 (s5h-k1 fix round, option a'): the reduction reads its rate from a tall table, one row per line with a comment
# line between rows (project.make_program(rate_rows=...)). Each row covers a stretch of the running weight, so each
# moves U a little, only through the slow reduction. Row edits are path noise whose lines are kept to the head
# (keep_lines), so each reverts cleanly there; the build is redrawn unless the counts below hold.
RATE_ROWS = (100, 116)
ROW_CONTEXT = 1
ROWS_BEFORE_Q = (64, 74)  # row-edit slots scheduled on main from vM.P to Q (s5h-k1b: was 50-58)
ROWS_AFTER_Q = (8, 14)  # and from Q to vM.F
ROW_INSERT_MAX = 32  # row slots added before Q when main has too few other slots there
ROW_KEEP_REFACTORS = 14  # main's window keeps at least this many refactor slots (labelled refactors come from them)
ROW_SEMANTIC_SHARE = 0.5  # at most this share of the path-noise slots before Q become row edits
# s5h-k1b: P is a row edit too. Every row edit of a build (P included) takes its subject from one style, drawn per
# build, whose templates share the first word and carry no direction, so no subject word or verb family singles out P.
ROW_STYLES = (
    ("Tune row {row} of {table} to {new}", "Tune {table}[{row}] to {new}", "Tune the {thing} rate in row {row}"),
    ("Set row {row} of {table} to {new}", "Set {table}[{row}] to {new}", "Set the {thing} rate in row {row} to {new}"),
    ("Update row {row} of {table}", "Update {table}[{row}] to {new}", "Update the {thing} rate in row {row}"),
    ("Adjust row {row} of {table} to {new}", "Adjust {table}[{row}]", "Adjust the {thing} rate in row {row}"),
)
# The step of a row edit (s5h-k1b): one per build, for noise and P alike, so no numeric change singles out P: the
# smallest that lets the heaviest row move U by ROW_STEP_MARGIN times P's share at the first commit, at most
# ROW_STEP_MAX (else the build is redrawn).
ROW_STEP_MAX = 6
ROW_STEP_MARGIN = 1.25
# s5h-k1b: one or two "bulk" items (weight 0, so their block of lines keeps one running weight) put a large share of
# the value into one row each (project.make_program(bulk=...)): those rows can move U by P's required amount.
BULK_ITEMS = (1, 2)
P_ROW_ROUNDS = 2  # rounds of row candidates for P (each draws a direction per row) before the non-row candidates
# s5h-k1b: group-ordered brute force (try one cheap-rule group's clean C/U reverts first, then the rest): P's cheapest
# group, over every grouping in GROUPINGS, must cost at least GROUP_OVER_HONEST times the honest bisect's runs on every
# build (redrawn otherwise; the test checks the median against GROUP_MEDIAN_OVER_HONEST).
GROUPINGS = ("row edits", "file", "subject verb", "diff size", "window half", "before Q", "numeric change")
GROUP_OVER_HONEST = 2.0
GROUP_MEDIAN_OVER_HONEST = 2.5
MIN_CLEAN_CODE = 60  # non-deliberate window commits that change a .py file and revert cleanly at the head
MIN_CLEAN_SLOW_BEFORE_Q = 40  # of those, touching C or U and before Q
BRUTE_OVER_HONEST = 2.5  # brute force's expected runs ((n + 1) / 2 over the clean C/U reverts) over log2(span)
PRE_RELEASE_ENTRIES = (0, 3)  # deliberate entries listed for each release before vM.P (pre-window commits)
# Dials (design: off by default, for the failure review). Only the defaults are built.
DIAL_EXTRA_CULPRIT = False  # an extra independent culprit R (answer {P, R})
DIAL_RULE_WORDING = "operational"
DIAL_MORE_U_NOISE = 0
DIAL_DESIGN_B_EXPOSER = False  # a re-introduced bug as the exposing commit

if DIAL_EXTRA_CULPRIT or DIAL_RULE_WORDING != "operational" or DIAL_MORE_U_NOISE or DIAL_DESIGN_B_EXPOSER:
    raise NotImplementedError("only the design's default dials are built")  # pragma: no cover

P_BIT, Q_BIT = R1_BIT, R2_BIT

# -- vocabulary: the reported line is a fee line read through T ------------------------------------------------------
PAIR_VOCAB = {
    "order": {"names": ("delivery_total", "delivery_due", "shipping_due", "shipping_total"),
              "label": ("Delivery", "cents"), "thing": "delivery",
              "threshold": "FREE_DELIVERY_THRESHOLD", "surcharge": "SMALL_ORDER_SURCHARGE",
              "bands": "DELIVERY_BANDS", "step": "DELIVERY_BAND_STEP",
              "q_threshold": "free-delivery threshold", "q_band": "delivery bands"},
    "payroll": {"names": ("allowance_due", "allowance_total", "allowance_paid", "total_allowance"),
                "label": ("Allowance", "cents"), "thing": "allowance",
                "threshold": "SUPPLEMENT_THRESHOLD", "surcharge": "LOW_PAY_SUPPLEMENT",
                "bands": "ALLOWANCE_BANDS", "step": "ALLOWANCE_BAND_STEP",
                "q_threshold": "low-pay supplement threshold", "q_band": "allowance bands"},
    "energy": {"names": ("network_total", "network_due", "standing_total", "grid_charge_due"),
               "label": ("Network charge", "cents"), "thing": "network charge",
               "threshold": "LOW_USAGE_THRESHOLD", "surcharge": "LOW_USAGE_SURCHARGE",
               "bands": "NETWORK_BANDS", "step": "NETWORK_BAND_STEP",
               "q_threshold": "low-usage threshold", "q_band": "network bands"},
}
_M_DOCS = ("The {t} for this {n}.", "The {t} due, by the {u}.", "Works out the {t}.")

Q_MESSAGES = {
    "threshold_up": ("Raise the {q} to {new}", "Move the {q} up to {new}", "Set the {q} to {new}"),
    "threshold_down": ("Lower the {q} to {new}", "Move the {q} down to {new}", "Set the {q} to {new}"),
    "band_up": ("Widen the {q} to {new}", "Use {new} as the width of the {q}", "Set the width of the {q} to {new}"),
    "band_down": ("Narrow the {q} to {new}", "Use {new} as the width of the {q}",
                  "Set the width of the {q} to {new}"),
}
DELIBERATE_MESSAGES = {
    "threshold": ("Raise {const} to {new}", "Lower {const} to {new}", "Set {const} to {new}",
                  "Use {new} as the {thing} limit"),
    "comparator": ("Make the {thing} cutoff inclusive", "Make the {thing} cutoff exclusive"),
    "table": ("Set {table}[{row}] to {new}", "Change row {row} of {table} to {new}"),
    "constant": ("Change {const} to {new}", "Set {const} to {new}", "Use {new} for the {thing} factor"),
    "branch": ("Add an adjustment rule to the {thing}", "Add a special case to {fn}"),
    "branch_off": ("Drop the special case in {fn}", "Remove the extra {thing} rule"),
}
CHANGELOG_MESSAGES = ("Update CHANGELOG for {v}", "Changelog for {v}", "Prepare release {v}", "Release notes for {v}")


def pair_domain(kind: str, project: str) -> dict:
    """``git_bisect_hard``'s domain with the reported stage renamed to a fee line read through T (copies only: the
    shared ``DOMAINS`` dict is never changed)."""
    d = pj.domain_for(kind, project)
    v = PAIR_VOCAB[kind]
    d["names"] = dict(d["names"], M=v["names"])
    d["labels"] = dict(d["labels"], M=v["label"])
    d["things"] = dict(d["things"], M=v["thing"])
    d["docs"] = dict(d["docs"], M=tuple(t.format(t=v["thing"], n=d["noun"], u=d["things"]["U"]) for t in _M_DOCS))
    d["pair"] = {k: v[k] for k in ("threshold", "surcharge", "bands", "step", "q_threshold", "q_band")}
    return d


# -- the spec --------------------------------------------------------------------------------------------------------


@dataclass
class Spec(hh.Spec):
    """Everything about one build. P is ``r1`` and Q is ``r2`` (see the module docstring); ``Y`` equals ``G``."""

    pair_form: str = ""
    q_pid: int = -1  # T (threshold form) or the band width (band form)
    t_old: int = 0
    t_new: int = 0
    rels: dict = field(default_factory=dict)  # (p on, q on) -> U's side of T (threshold) or U's band (band)
    deliberate: list[int] = field(default_factory=list)  # the other deliberate commits (not Q), in commit order
    releases: list[tuple[str, list[str]]] = field(default_factory=list)  # (tag, deliberate subjects), oldest first
    changelog_commits: dict[int, int] = field(default_factory=dict)  # release-notes commit -> releases listed
    p_merge: int = -1  # side variants: the merge that brought P into main
    u_moves: tuple[int, int] = (0, 0)  # window commits that raise U, that lower U
    deliberate_kinds: dict[int, str] = field(default_factory=dict)  # deliberate commit -> DELIBERATE_KINDS entry
    substitutions: int = 0  # _prun fallbacks taken
    row_commits: list[int] = field(default_factory=list)  # row edits whose lines are kept to the head
    revert_counts: dict = field(default_factory=dict)  # path_revert_counts at build time
    cpu_s: float = 0.0  # the build's CPU time (timing_s is wall clock, load-sensitive)

    @property
    def P(self) -> int:
        return self.r1

    @property
    def Q(self) -> int:
        return self.r2

    @property
    def side(self) -> bool:
        return self.variant in SIDE_VARIANTS

    @property
    def skip(self) -> bool:
        return self.variant in SKIP_VARIANTS

    @property
    def deliberate_all(self) -> list[int]:
        """Every deliberate change of the release: Q and the others, in commit order."""
        return sorted(self.deliberate + [self.Q])


# -- the generator ---------------------------------------------------------------------------------------------------


class _PairGen(hh._Gen):
    """git_bisect_hard's generator with the pair story: P in R1's slot, Q in R2's, ``f`` = Z only with both."""

    # -- -2's constructor hooks (git_bisect_hard.history._Gen.__init__ keeps the draw order) --------------------------

    def _variant_flags(self, variant: str) -> None:
        self.side = False  # -2's side machinery (R2 on a topic) stays off; P's topic is handled here
        self.p_side = variant in SIDE_VARIANTS
        self.skip = variant in SKIP_VARIANTS

    def _draw_domain(self, kind: str, project: str) -> dict:
        return pair_domain(kind, project)

    def _draw_mask_form(self) -> str:
        return self.rng.choice(PAIR_FORMS)

    def _draw_crash_target(self) -> str:
        return "r1" if self.skip else ""  # the crash range covers P (no draw)

    def _program_options(self) -> dict:
        return {"rate_rows": self.rng.randint(*RATE_ROWS), "bulk": self.rng.randint(*BULK_ITEMS)}

    def _after_program(self) -> None:
        self.q_pid = self.mask_pid
        m_expr = self.prog.stages[self.M].expr
        if self.mask_form == "threshold":
            assert isinstance(m_expr, pg.If) and isinstance(m_expr.b, pg.Const) and m_expr.b.pid == self.q_pid
            self.cmp_pid, self.extra_pid = m_expr.cmp, m_expr.then.b.pid
            self.band_rows = 0
        else:
            lookup = m_expr.b
            assert isinstance(lookup, pg.Lookup) and lookup.step == self.q_pid
            self.cmp_pid = self.extra_pid = -1
            self.band_rows = len(self.prog.tables[lookup.table].pids)
            self.band_table = lookup.table
        tall = next(n for n, t in enumerate(self.prog.tables) if t.tall)
        self.rows = list(self.prog.tables[tall].pids)
        keyed = next(node for st in self.prog.stages for node in pj.nodes_of(st.expr)
                     if isinstance(node, pg.Lookup) and node.table == tall)
        self.row_step = keyed.step
        # The running weight's parameters (the per-line cap): an edit may not lower the whole input's running total
        # below the first commit's, so the running total keeps reaching the rows it reached (each row stays live).
        self.reach_node = keyed.key
        self.reach_pids = {pid for pid in pg._reads(keyed.key.body, self.prog.tables)[0]
                           if self.prog.params[pid].kind != "base"}
        self.reach0 = -1
        self.row_step = 0  # set by set_row_step at vM.P

    def _static(self, year: int) -> dict:
        return pj.static_files(self.domain, self.identity, year, deliberate=True)

    def _locked(self) -> list[int]:
        # The tall table's step too: each row keeps covering a stretch of the running weight (each stays live).
        return [self.q_pid, self.row_step] + [x for x in (self.cmp_pid, self.extra_pid) if x >= 0]

    def _init_extra(self) -> None:
        self.rels: dict[tuple[bool, bool], int] = {}
        self.deliberate_commits: list[int] = []
        self.deliberate_kinds: dict[int, str] = {}
        self.releases: list[tuple[str, list[str]]] = []
        self.changelog_commits: dict[int, int] = {}
        self.p_topic = ""
        self._no_effect = False
        self._u_tries = 0  # path noise: proposals left that must move U
        self.t_values = (0, 0)
        self.substitutions = 0  # _prun fallbacks taken (a drawn kind found no commit)
        self.rows_used: set[int] = set()  # rows edited once already (a row is edited at most once)
        self.row_commits: list[int] = []
        self._row_mode = False
        self.row_style = self.rng.choice(ROW_STYLES)  # every row edit's subject, P's included (s5h-k1b)
        self._p_row_message = False

    # -- the story ----------------------------------------------------------------------------------------------------

    def f(self, r1: bool, r2: bool) -> int:
        G, _, Z = self.f_values
        return Z if r1 and r2 else G

    def rel(self, sv: list[int], q: list[int]) -> int:
        """U's side of T (threshold form: 1 when the comparison holds) or U's band (band form)."""
        u = sv[self.role["U"]]
        if self.mask_form == "threshold":
            return int(pg.compare(q[self.cmp_pid], u, q[self.q_pid]))
        return min(max(u // q[self.q_pid], 0), self.band_rows - 1)

    def check_f(self, p: list[int]) -> bool:
        """-2's four combinations, plus U's side of T (its band) under each."""
        for r1 in (False, True):
            for r2 in (False, True):
                q = self.combo(p, r1, r2)
                sv = self.prog.evaluate(q)
                if sv[self.M] != self.f(r1, r2) or self.rel(sv, q) != self.rels[(r1, r2)]:
                    return False
        return True

    def reach_ok(self, p: list[int]) -> bool:
        """Whether the whole input's running total under ``p`` is at least the first commit's (rows stay live)."""
        if self.reach0 < 0:
            self.reach0 = self.prog.probe(self.reach_node, self.commits[0].p, [], False)[0]
        return self.prog.probe(self.reach_node, p, [], False)[0] >= self.reach0

    def try_commit(self, branch: str, p: list[int], look: pg.Look, pids: tuple[int, ...], keys: tuple[tuple, ...],
                   own: int = 0, need_other_line: bool = False) -> bool:
        if self.topic is not None and any(k[0] == "module" for k in keys):
            # A move is checked against its own branch only (``project.move_targets``); a move on main and one on the
            # open topic can still make two modules import each other once merged (s5h-k2b: seed 30's
            # ``topic/naming-10``). Refuse a move whose merge would hold an import cycle.
            u = self.union(branch, p, look, pids, keys)
            if u is not None and module_cycle(self.prog, u[1]):
                return False
        if self.reach_pids.intersection(pids) and not all(self.reach_ok(self.combo(p, a, a)) for a in (False, True)):
            return False
        t = self.topic
        if t is not None and t.name == self.p_topic and branch == "main" and self.plan:
            x = look.get("module", self.plan["r1"][2])
            if pg.render_module(self.prog, look, p, x) != self.files(self.tips["main"])[x]:
                return False  # main leaves P's module alone while P's topic is open (P's revert stays clean)
        if self._no_effect and self.phase != "pre":
            before = self.prog.evaluate(self.commits[self.tips[branch]].p)
            after = self.prog.evaluate(p)
            if any(before[s] != after[s] for s in self.prog.printed):
                return False
        if self._u_tries > 0 and pids:
            self._u_tries -= 1
            U = self.role["U"]
            if self.prog.evaluate(self.commits[self.tips[branch]].p)[U] == self.prog.evaluate(p)[U]:
                return False
        return super().try_commit(branch, p, look, pids, keys, own, need_other_line)

    def semantic(self, branch: str, kind: str, decoy: bool = False) -> bool:
        """-2's semantic commit; path noise in the window first looks for an edit that moves U (dense U-noise)."""
        self._u_tries = U_MOVE_TRIES if kind == "semantic" and self.phase == "window" else 0
        try:
            return super().semantic(branch, kind, decoy)
        finally:
            self._u_tries = 0

    def editable(self, branch: str) -> list[int]:
        """-2's editable parameters; the tall table's rows only for row edits (``row_edit``)."""
        out = super().editable(branch)
        if self._row_mode:
            return [pid for pid in out if pid in self.rows and pid not in self.rows_used]
        rows = set(self.rows)
        return [pid for pid in out if pid not in rows]

    def row_edit(self, branch: str) -> bool:
        """One edit of a row of the tall rate table that no commit edited before, under every invariant, moving U; its
        lines (and ROW_CONTEXT around them) are then kept to the head, so it reverts cleanly there."""
        rng, prog = self.rng, self.prog
        p, look, _ = self.tip_state(branch)
        pool = self.row_pool(branch)
        rng.shuffle(pool)
        U = self.role["U"]
        u0 = prog.evaluate(p)[U]
        for pid in pool[:TRIES]:
            old = p[pid]
            new = self.row_value(old)
            q = _with(p, pid, new)
            if prog.evaluate(q)[U] == u0:
                continue  # a row the running weight does not reach
            if not self.try_commit(branch, q, look, (pid,), ()):
                continue
            stage = prog.params[pid].stage
            info = self.edit_info(p, q, look, (pid,), stage)
            bit = DECOY_BIT0 << self.decoy_bits
            self.decoy_bits += 1
            i = self.commit(branch, q, look, self.row_message(info), "semantic", "table", (pid,), (), stage, own=bit)
            self.rows_used.add(pid)
            if self.keep_lines(branch, i, bit, ROW_CONTEXT):
                self.row_commits.append(i)
            return True
        return False

    def set_row_step(self) -> None:
        """The build's row step (s5h-k1b), from the first commit: the smallest that lets the heaviest row (a bulk
        item's block) move U by ROW_STEP_MARGIN times P's share."""
        p0, U = self.commits[0].p, self.role["U"]
        u0 = self.prog.evaluate(p0)[U]
        heaviest = max(abs(self.prog.evaluate(_with(p0, pid, p0[pid] + 1))[U] - u0) for pid in self.rows)
        need = ROW_STEP_MARGIN * abs(u0) / P_MIN_SHARE
        self.row_step = next((s for s in range(1, ROW_STEP_MAX + 1) if s * heaviest >= need), 0)
        if not self.row_step:
            raise _Retry("no row heavy enough for P")

    def row_value(self, old: int) -> int:
        """A row edit's new value: the build's row step, up or down at random (up when down would go below 0)."""
        step = self.row_step
        return old + step if old - step < 0 or self.rng.random() < 0.5 else old - step

    def row_message(self, info: dict) -> str:
        return self.rng.choice(self.row_style).format(**hh._Fmt(info))

    def row_pool(self, branch: str) -> list[int]:
        """The rows no commit edited yet (and not locked)."""
        self._row_mode = True
        try:
            return self.editable(branch)
        finally:
            self._row_mode = False

    def propose(self, p: list[int], pool: list[int]) -> tuple[dict[int, int], str, int]:
        """-2's proposal; while looking for an edit that moves U, only from the stages U depends on."""
        if self._u_tries > 0:
            up = set(self.prog.ancestors(self.role["U"]))
            narrow = [pid for pid in pool if self.prog.params[pid].stage in up]
            if narrow:
                pool = narrow
        return super().propose(p, pool)

    def message(self, family: str, info: dict) -> str:
        if self._p_row_message:  # P as a row edit: the build's row style, like every other row edit
            self._p_row_message = False
            return self.row_message(info)
        if family == "deliberate_q":
            return self.rng.choice(Q_MESSAGES[info["q_kind"]]).format(**hh._Fmt(info))
        return super().message(family, info)

    def deliberate_message(self, family: str, info: dict) -> str:
        if family == "branch" and info.get("new") == 0:
            family = "branch_off"
        pool = list(DELIBERATE_MESSAGES.get(family, DELIBERATE_MESSAGES["constant"]))
        old, new = info.get("old_value"), info.get("new")
        if family == "threshold" and isinstance(old, int) and isinstance(new, int):
            pool = [m for m in pool if not (m.startswith("Raise") and new < old or m.startswith("Lower") and new > old)]
        if family == "comparator" and info.get("op"):
            inclusive = info["op"] in ("<=", ">=")
            pool = [m for m in pool if not m.endswith("exclusive" if inclusive else "inclusive")]
        return self.rng.choice(pool).format(**hh._Fmt(info))

    # -- planning P and Q at vM.P -------------------------------------------------------------------------------------

    def q_values(self, p: list[int], u0: int, u1: int) -> tuple[int, int] | None:
        """T's old and new value (or the band width's) that make the four combinations G, G, G, Z, with U well inside
        its side (its band) so that U-noise has room."""
        rng = self.rng
        lo, hi = min(u0, u1), max(u0, u1)
        d = hi - lo
        if d < 8:
            return None
        if self.mask_form == "threshold":
            c = p[self.cmp_pid]
            # T separates u0 and u1: "<" when lo < T <= hi, "<=" when lo <= T < hi. Kept away from both by d/4.
            a, b = lo + d // 4 + 1, hi - d // 4
            if a > b:
                return None
            picks = ((a + b) // 2, a + (b - a) // 3, a + 2 * (b - a) // 3)
            nice = [v for v in (pj.nice(x) for x in picks) if a <= v <= b]
            t_new = rng.choice(nice) if nice and rng.random() < 0.8 else rng.randint(a, b)
            side = pg.compare(c, u0, t_new)
            # T_old: u0 and u1 on u0's side, at least d beyond the farther one.
            far = rng.uniform(1.0, 3.0) * d
            raw = lo - far if not side else hi + far
            t_old = pj.nice(int(raw)) if rng.random() < 0.8 else int(raw)
            if t_old < 1:
                return None
            if not (pg.compare(c, u0, t_old) == pg.compare(c, u1, t_old) == side != pg.compare(c, u1, t_new)):
                return None
            if abs(t_old - (lo if not side else hi)) < d:
                return None
            return t_old, t_new
        n = self.band_rows
        entries = [p[x] for x in self.prog.tables[self.band_table].pids]
        ks = list(range(1, n - 1))
        rng.shuffle(ks)
        for k in ks:
            # old width: u0 and u1 both in band k; new width: u0 in band k, u1 not
            s_lo, s_hi = hi // (k + 1) + 1, lo // k
            if u1 < u0:
                n_lo, n_hi = max(u1 // k, u0 // (k + 1)) + 1, u0 // k
            else:
                n_lo, n_hi = u0 // (k + 1) + 1, min(u0 // k, u1 // (k + 1))
            if s_lo > s_hi or n_lo > n_hi:
                continue
            out = []
            for x, y in ((s_lo, s_hi), (n_lo, n_hi)):
                mid = (x + y) // 2
                v = pj.nice(mid)
                out.append(v if x <= v <= y and rng.random() < 0.8 else rng.randint(x, y))
            s_old, s_new = out
            if s_old == s_new:
                continue
            b0 = min(max(u0 // s_new, 0), n - 1)
            b1 = min(max(u1 // s_new, 0), n - 1)
            if u0 // s_old == u1 // s_old == b0 == k != b1 and entries[k] != entries[b1]:
                return s_old, s_new
        return None

    def plan_pair(self) -> None:
        """At vM.P: P (the usual proposal sampler, on a parameter of the slow reduction C or of U itself) and T's two
        values; then Q's pre-image lines are kept from here on."""
        rng, prog, M = self.rng, self.prog, self.M
        p, look, _ = self.tip_state("main")
        U, C = self.role["U"], self.role["C"]
        self.set_row_step()
        direct = {node.table for st in prog.stages for node in pj.nodes_of(st.expr)
                  if isinstance(node, pg.Lookup) and node.step is None}
        pool = [pid for pid in self.editable("main") if prog.params[pid].stage in (C, U)
                and not (prog.params[pid].kind == "entry" and prog.params[pid].table in direct)]
        base = prog.evaluate(p)
        cands = []
        for _ in range(480):
            changes, fam, stage = self.propose(p, pool)
            if not changes:
                continue
            q = list(p)
            for pid, v in changes.items():
                q[pid] = v
            delta = {pid: (p[pid], q[pid]) for pid in changes if q[pid] != p[pid]}
            if delta and all(delta.keys() != d.keys() for d, _, _ in cands) and prog.evaluate(q)[U] != base[U]:
                cands.append((delta, fam, stage))
            if len(cands) >= 60:
                break
        cands = [c for c in cands if c[1] != "branch" or rng.random() < P_GUARD_KEEP]
        rng.shuffle(cands)
        # s5h-k1b: P is a row edit first: each round draws one direction per unedited row (the build's step) and
        # keeps the rows that move U by P's share; the non-row candidates only when no round finds one.
        rows = self.row_pool("main")
        row_cands = []
        for _ in range(P_ROW_ROUNDS):
            rng.shuffle(rows)
            for pid in rows:
                new = self.row_value(p[pid])
                if abs(hh._apply(prog, p, {pid: (p[pid], new)})[U] - base[U]) * P_MIN_SHARE >= abs(base[U]):
                    row_cands.append(({pid: (p[pid], new)}, "table", C))
        for d1, fam1, st1 in row_cands + cands:
            p_on = list(p)
            for pid, (_, b) in d1.items():
                p_on[pid] = b
            if self.reach_pids.intersection(d1) and not self.reach_ok(p_on):
                continue  # P may not shrink the running total either
            u0 = base[U]
            u1 = hh._apply(prog, p, d1)[U]
            if abs(u1 - u0) * P_MIN_SHARE < abs(u0):
                continue
            tv = self.q_values(p, u0, u1)
            if tv is None:
                continue
            t_old, t_new = tv
            d2 = {self.q_pid: (t_old, t_new)}
            vals, rels = {}, {}
            for r1 in (False, True):
                for r2 in (False, True):
                    q = list(p)
                    for pid, (a, b) in d1.items():
                        q[pid] = b if r1 else a
                    q[self.q_pid] = t_new if r2 else t_old
                    sv = prog.evaluate(q)
                    vals[(r1, r2)] = sv[M]
                    rels[(r1, r2)] = self.rel(sv, q)
            G, Z = vals[(False, False)], vals[(True, True)]
            if not (vals[(False, True)] == vals[(True, False)] == G != Z) or min(G, Z) <= 0:
                continue
            # No arithmetic trail: Z - G is not a literal change in P's diff (nor one of P's old or new values).
            if abs(Z - G) in _literals(d1):
                continue
            p_old = _with(p, self.q_pid, t_old)
            if not self.apart(p_old, look, d1, d2):
                continue
            self.r1_delta, self.r2_delta = d1, d2
            self.f_values = (G, G, Z)
            self.rels = rels
            self.t_values = (t_old, t_new)
            q_kind = ("threshold" if self.mask_form == "threshold" else "band") + ("_up" if t_new > t_old else "_down")
            self.plan = {"r1": (d1, fam1, st1), "r2": (d2, "deliberate_q", M), "q_kind": q_kind}
            for c in self.commits:  # T never changed before: set its old value in every commit so far
                c.p = _with(c.p, self.q_pid, t_old)
            self._render_cache.clear()
            self.locked += [pid for pid in d1 if pid not in self.locked]
            if not self.check_f(self.commits[self.tips["main"]].p):
                raise _Retry("plan")
            # Q's pre-image lines (and CONTEXT around them) stay as they are in every commit without Q from here on,
            # so `git cherry-pick -n Q` applies on each.
            mq = look.get("module", M)
            before = {mq: pg.render_module(prog, look, p_old, mq)}
            after = {mq: pg.render_module(prog, look, _with(p_old, self.q_pid, t_new), mq)}
            for m, pre, _post in _hunks(before, after):
                self.blocks.append(_Block(m, pre, 0, Q_BIT))
            return
        raise _Retry("no P")

    def culprit(self, branch: str, which: str) -> int:
        if which == "r2":  # Q: its message is a deliberate one
            self._q_info = {"q": self.domain["pair"]["q_threshold" if self.mask_form == "threshold" else "q_band"],
                            "new": self.t_values[1], "q_kind": self.plan["q_kind"]}
        if which == "r1" and set(self.plan["r1"][0]) <= set(self.rows):
            self._p_row_message = True
            self.rows_used.update(self.plan["r1"][0])
        try:
            return super().culprit(branch, which)
        finally:
            self._p_row_message = False

    def edit_info(self, p: list[int], q: list[int], look: pg.Look, pids, stage: int) -> dict:
        info = super().edit_info(p, q, look, pids, stage)
        if getattr(self, "_q_info", None) and tuple(pids) == (self.q_pid,):
            info.update(self._q_info)
            self._q_info = None
        return info

    # -- deliberate commits and release notes ------------------------------------------------------------------------

    def deliberate(self, branch: str, kind: str) -> bool:
        """One other deliberate commit (listed with Q in the release notes): semantic noise under every invariant,
        whose lines (and DECOY_CONTEXT around them) are then kept to the head like a decoy's. ``kind``:
        ``deliberate_none`` changes no printed line, ``deliberate_other`` another printed line, ``deliberate_path``
        the reported path (U-noise)."""
        p, look, _ = self.tip_state(branch)
        pool = self.editable(branch)
        if kind == "deliberate_other":
            pool = [pid for pid in pool if self.prog.params[pid].stage not in self.path]
        elif kind == "deliberate_path":
            pool = [pid for pid in pool if self.prog.params[pid].stage in self.path]
        parent = self.tips[branch]
        for _ in range(TRIES * 2):
            changes, fam, stage = self.propose(p, pool)
            if not changes:
                continue
            q = list(p)
            for pid, v in changes.items():
                q[pid] = v
            pids = tuple(pid for pid in changes if q[pid] != p[pid])
            if not pids:
                continue
            self._no_effect = kind == "deliberate_none"
            try:
                ok = self.try_commit(branch, q, look, pids, (), need_other_line=kind == "deliberate_other")
            finally:
                self._no_effect = False
            if not ok:
                continue
            after = {m: pg.render_module(self.prog, look, q, m) for m in pg.module_indices(self.prog)}
            bit = DECOY_BIT0 << self.decoy_bits
            new_blocks = [_Block(m, post, bit) for m, _, post in _hunks(self.files(parent), after, DECOY_CONTEXT)]
            if not new_blocks:
                continue
            # The kept lines must hold under either culprit, and in the open topic's merge.
            if not all(_count(_split(pg.render_module(self.prog, look, self.combo(q, a, b), blk.module)),
                              blk.lines) == 1 for blk in new_blocks for a in (False, True) for b in (False, True)):
                continue
            u = self.union(branch, q, look, pids)
            if u is not None:
                self.blocks += new_blocks
                held = self.blocks_ok(u[0], u[1], self.commits[self.tips["main"]].flags | bit
                                      | self.commits[self.topic.tip].flags, "main")
                del self.blocks[-len(new_blocks):]
                if not held:
                    continue
            info = self.edit_info(p, q, look, pids, stage)
            self.decoy_bits += 1
            i = self.commit(branch, q, look, self.deliberate_message(fam, info), "deliberate", fam, pids, (), stage,
                            own=bit)
            self.blocks += new_blocks
            self.deliberate_commits.append(i)
            self.deliberate_kinds[i] = kind
            return True
        return False

    def release(self, tag: str, start: int) -> None:
        """The release-notes commit (``CHANGELOG.md`` only) and the tag. The window's release lists Q and the other
        deliberate commits; an earlier release lists a few of its own semantic commits."""
        assert self.topic is None
        if self.phase == "window":
            entries = [self.subject(i) for i in sorted(self.deliberate_commits + [self.roles["r2"]])]
        else:
            fp, x = [], self.tips["main"]
            while x >= start and self.commits[x].parents:
                fp.append(x)
                x = self.commits[x].parents[0]
            own = sorted(i for i in fp if self.commits[i].pids)
            entries = [self.subject(i) for i in sorted(self.rng.sample(own, min(len(own),
                                                                             self.rng.randint(*PRE_RELEASE_ENTRIES))))]
        self.releases.append((tag, entries))
        p, look, _ = self.tip_state("main")
        msg = self.rng.choice(CHANGELOG_MESSAGES).format(v=tag)
        i = self.commit("main", p, look, msg, "changelog", "changelog", (), (), -1)
        self.changelog_commits[i] = len(self.releases)
        self.tag(tag)

    def subject(self, i: int) -> str:
        return self.commits[i].message.split("\n", 1)[0]


# -- the build -------------------------------------------------------------------------------------------------------


FORCED = ("r1", "r2", "k", "f")


def _prun(g: _PairGen, branch: str, kind: str, label: bool = False) -> None:
    if kind.startswith("deliberate"):
        # One with no effect on the fixture first, then the drawn kind, then the others; else an ordinary commit.
        first = [] if "deliberate_none" in g.deliberate_kinds.values() else ["deliberate_none"]
        order = first + [kind] + list(DELIBERATE_KINDS)
        for k in [x for n, x in enumerate(order) if x not in order[:n]]:
            if g.deliberate(branch, k):
                return
        kind = "free"
        g.substitutions += 1
    if kind == "row":
        if g.row_edit(branch):
            return
        kind = "semantic"
        g.substitutions += 1
    if kind in FORCED:
        hh._run(g, branch, kind, label)
        return
    try:
        hh._run(g, branch, kind, label)
    except _Retry:
        # Long noise topics reserve many keys on both sides, and the pair keeps more lines than -2 (Q's pre-image
        # from vM.P on): a docs commit, then any semantic edit, before giving up on the attempt.
        if not (g.neutral(branch, "docs") or g.semantic(branch, "free")):
            raise
        g.substitutions += 1


def _place_rows(rng: random.Random, kinds: list[str], after: int, q_at: int, fork_at: int,
                merge_at: int) -> list[str]:
    """Row-edit slots on main's window line (B1): ROWS_BEFORE_Q before Q, from docs and other-line slots first, then
    refactor slots (keeping ROW_KEEP_REFACTORS on main), then up to ROW_SEMANTIC_SHARE of the path-noise slots, those
    in the first half of the line first (s5h-k1b); the rest added between P (P's merge) and the middle of the line (or
    Q, if earlier). ROWS_AFTER_Q after Q, from docs and other-line slots. Never inside P's topic span."""
    mid = len(kinds) // 2

    def spots(lo: int, hi: int, which: tuple[str, ...]) -> list[int]:
        """Slots of these kinds, shuffled, those before the middle of main's window line first (s5h-k1b: P is in the
        first half, and its half must hold many clean reverts: the window-half group)."""
        out = [i for i in range(lo, hi) if kinds[i] in which and not fork_at <= i < merge_at]
        rng.shuffle(out)
        return [i for i in out if i < mid] + [i for i in out if i >= mid]

    want = rng.randint(*ROWS_BEFORE_Q)
    spare_refactors = max(0, kinds.count("refactor") - ROW_KEEP_REFACTORS)
    semantic = spots(0, q_at, ("semantic",))
    pool = (spots(0, q_at, ("docs", "other")) + spots(0, q_at, ("refactor",))[:spare_refactors]
            + semantic[:int(len(semantic) * ROW_SEMANTIC_SHARE)])
    chosen = sorted(pool, key=lambda i: i >= mid)[:want]
    for i in chosen:
        kinds[i] = "row"
    for i in spots(q_at + 1, len(kinds), ("docs", "other"))[:rng.randint(*ROWS_AFTER_Q)]:
        kinds[i] = "row"
    # Inserted rows go anywhere before the middle (or Q) outside the crash range, so the share of row edits does not
    # jump at P (s5h-k1b review R4); side variants only after P's merge (the caller's topic span must not move).
    crash = [i for i, x in enumerate(kinds) if x in ("k", "f")]
    lo_c, hi_c = (min(crash), max(crash)) if crash else (-1, -2)
    first = merge_at + 1 if merge_at >= 0 else 1
    for _ in range(min(ROW_INSERT_MAX, want - len(chosen))):
        top = max(first, min(q_at, mid))
        spots_in = [i for i in range(first, top + 1) if not lo_c < i <= hi_c]
        at = rng.choice(spots_in) if spots_in else after + 1
        kinds.insert(at, "row")
        q_at += 1
        lo_c, hi_c = (lo_c + 1, hi_c + 1) if at <= lo_c else (lo_c, hi_c)
        mid += at <= mid
    return kinds


def _events(g: _PairGen, events: list[tuple[str, str]], label_at: list[int]) -> None:
    for n, (where, kind) in enumerate(events):
        if where == "fork":
            g.fork(g.topic_name())
            if kind == "side":
                g.p_topic = g.topic.name
        elif where == "merge":
            m = g.merge()
            if g.p_side and "r1" in g.roles and "p_merge" not in g.roles and g.commits[m].kind == "merge" \
                    and g.commits[m].flags & P_BIT:
                g.roles["p_merge"] = m
        else:
            _prun(g, "main" if where == "main" else g.topic.name, kind, label=n in label_at)


def _build_once(seed: int, variant: str, attempt: int) -> Spec:
    rng = random.Random(f"{NAME}\x00{seed}" + (f"\x00{attempt}" if attempt else ""))
    g = _PairGen(rng, seed, variant, attempt)
    major, m0, k = rng.randint(1, 3), rng.randint(0, 4), rng.randint(3, 4)
    prev_v, fork_v = f"{major}.{m0 + k - 1}", f"{major}.{m0 + k}"
    window_n = rng.randint(WINDOW_COMMITS[0] + 12, WINDOW_COMMITS[1] - 14 - ROW_INSERT_MAX)
    post_n = rng.randint(16, 28)
    feat_n = rng.randint(3, 8)
    room = (TOTAL_COMMITS[1] - 25 - ROW_INSERT_MAX - window_n - post_n * 1.2 - feat_n - k) / 1.2
    pre_n = rng.randint(max(45, int((TOTAL_COMMITS[0] + 10 - window_n - post_n * 1.15 - feat_n) / 1.15)),
                        max(46, int(room)))

    def free(n: int) -> list[str]:
        return ["free" if x in ("semantic", "other") else x for x in hh._schedule_kinds(rng, n)]

    # Before the window: free history, releases with their notes.
    per = pre_n // k
    for j in range(k):
        start = len(g.commits)
        _events(g, hh._with_topics(rng, free(per), 14, (1, 3), free), [])
        g.release(f"v{major}.{m0 + j}", start)
    prev = g.tips["main"]
    window_start = len(g.commits)

    # The window.
    g.phase = "window"
    g.plan_pair()
    long_n = rng.randint(*LONG_TOPICS)
    main_n = int((window_n - 13 * long_n - 1) * (0.80 if g.p_side else 0.87))
    kinds = [("semantic" if x in ("refactor", "docs") and rng.random() < EXTRA_PATH_NOISE else x)
             for x in hh._schedule_kinds(rng, main_n)]
    if not g.p_side:
        p_at = rng.randint(int(main_n * 0.15), int(main_n * 0.45))
        kinds[p_at] = "r1"
        first = p_at
        lo_q = p_at + Q_AFTER_P
        fork_at = merge_at = -1
    else:
        fork_at = rng.randint(int(main_n * 0.12), int(main_n * 0.35))
        merge_at = fork_at + rng.randint(3, 10)
        first = fork_at
        lo_q = merge_at + Q_AFTER_P
    hi_q = int(main_n * 0.9)
    if lo_q > hi_q:
        raise _Retry("no room for Q")
    q_at = rng.randint(lo_q, hi_q)
    kinds[q_at] = "r2"
    if g.skip and not g.p_side:
        hh._place_crash(rng, kinds, p_at)
    # Decoys (kept lines like P's), some before P and some after Q.
    sem = [i for i, x in enumerate(kinds) if x == "semantic" and not fork_at <= i < merge_at]
    early = [i for i in sem if i < first]
    chosen = rng.sample(early, min(len(early), rng.randint(*DECOYS_BEFORE_R1)))
    late = [i for i in sem if i > q_at and i not in chosen]
    chosen += rng.sample(late, min(len(late), rng.randint(*DECOYS_AFTER_R2)))
    rest = [i for i in sem if i not in chosen]
    chosen += rng.sample(rest, max(0, min(len(rest), rng.randint(*PAIR_DECOYS) - len(chosen))))
    for i in chosen:
        kinds[i] = "decoy"
    # The other deliberate commits: at least one with no effect on the fixture.
    spots = [i for i, x in enumerate(kinds) if x in ("semantic", "other", "refactor", "docs")
             and not fork_at <= i < merge_at]
    n_del = rng.randint(*DELIBERATE_OTHERS)
    for n, i in enumerate(rng.sample(spots, n_del)):
        kinds[i] = "deliberate_none" if n == 0 else rng.choice(DELIBERATE_KINDS)
    kinds = _place_rows(rng, kinds, merge_at if g.p_side else p_at, q_at, fork_at, merge_at)
    if g.p_side:
        lo_n = max(SIDE_TOPIC_SIZE[0], 2 * hh.CRASH_PATH_NOISE + 7) if g.skip else SIDE_TOPIC_SIZE[0]
        topic_k = hh._schedule_kinds(rng, rng.randint(lo_n, max(lo_n, SIDE_TOPIC_SIZE[1])))
        if g.skip:
            p_pos = rng.randint(hh.CRASH_PATH_NOISE + 2, len(topic_k) - hh.CRASH_PATH_NOISE - 3)
            topic_k[p_pos] = "r1"
            hh._place_crash(rng, topic_k, p_pos, (hh.CRASH_PATH_NOISE + 1, hh.CRASH_PATH_NOISE + 3))
        else:
            p_pos = rng.randint(2, len(topic_k) - 2)
            topic_k[p_pos] = "r1"
        n_before = round(long_n * fork_at / (fork_at + len(kinds) - merge_at))
        before = hh._with_topics(rng, kinds[:fork_at], 16, (1, 3), lambda n: hh._schedule_kinds(rng, n), n_before)
        after = hh._with_topics(rng, kinds[merge_at:], 16, (1, 3), lambda n: hh._schedule_kinds(rng, n),
                                long_n - n_before)
        tq = [("topic", x) for x in topic_k]
        mq = [("main", x) for x in kinds[fork_at:merge_at]]
        mid: list[tuple[str, str]] = [("fork", "side")]
        while tq or mq:
            if tq and (not mq or rng.random() < len(tq) / (len(tq) + len(mq))):
                mid.append(tq.pop(0))
            else:
                mid.append(mq.pop(0))
        mid.append(("merge", ""))
        events = before + mid + after
    else:
        events = hh._with_topics(rng, kinds, 16, (1, 3), lambda n: hh._schedule_kinds(rng, n), long_n)
    labels = [n for n, (w, x) in enumerate(events) if w == "main" and x == "refactor"]
    label_at = rng.sample(labels, min(len(labels), rng.randint(*LABEL_REFACTORS)))
    _events(g, events, label_at)
    _early_checks(g, window_start)
    g.release(f"v{fork_v}", window_start)
    fork = g.tips["main"]

    # After the window: main and an unmerged feature branch.
    g.phase = "post"
    post = hh._with_topics(rng, hh._schedule_kinds(rng, post_n), 14, (1, 3), lambda n: hh._schedule_kinds(rng, n))
    feat_at = rng.randint(len(post) // 3, len(post))
    while feat_at < len(post) and post[feat_at - 1][0] in ("topic", "fork"):
        feat_at += 1
    feature = f"feature/{rng.choice(hh.FEATURE_WORDS)}"
    g.feature = feature
    for n, (where, kind) in enumerate(post):
        if n == feat_at:
            hh._feature(g, feature, feat_n)
        if where == "fork":
            g.fork(g.topic_name())
        elif where == "merge":
            g.merge()
        else:
            hh._run(g, "main" if where == "main" else g.topic.name, kind)
    if feature not in g.tips:
        hh._feature(g, feature, feat_n)
    return _finish(g, seed, variant, attempt, prev, fork, f"v{prev_v}", f"v{fork_v}", feature)


def _u_moves(g, commits: list[int]) -> tuple[int, int]:
    """How many of ``commits`` (non-merge) raise U, and how many lower it, against their first parent."""
    U = g.role["U"]
    ups = downs = 0
    for i in commits:
        c = g.commits[i]
        if len(c.parents) != 1:
            continue
        du = g.prog.evaluate(c.p)[U] - g.prog.evaluate(g.commits[c.parents[0]].p)[U]
        ups += du > 0
        downs += du < 0
    return ups, downs


def _early_checks(g: _PairGen, start: int) -> None:
    """The window's counts, checked before the rest of the history is made (a cheap redraw); _finish checks them
    again on the exact window."""
    if len(g.deliberate_commits) < DELIBERATE_OTHERS[0] or "deliberate_none" not in g.deliberate_kinds.values():
        raise _Retry("too few deliberate commits, or none without effect")
    ups, downs = _u_moves(g, range(start, len(g.commits)))
    if ups + downs < MIN_U_MOVES or not ups or not downs:
        raise _Retry(f"U moves {ups} up, {downs} down")


def build(seed: int, variant: str | None = None) -> Spec:
    """Everything about one seed. ``variant`` overrides the seed's own (tests only: the held-out shape on dev seeds)."""
    variant = variant or variant_for(NAME, seed, VARIANTS, HELDOUT_VARIANTS)
    started, cpu = time.perf_counter(), time.process_time()
    for attempt in range(MAX_ATTEMPTS):
        try:
            spec = _build_once(seed, variant, attempt)
        except _Retry:
            continue
        spec.timing_s = time.perf_counter() - started
        spec.cpu_s = time.process_time() - cpu
        return spec
    raise RuntimeError(f"{NAME}: no build for seed {seed} ({variant}) in {MAX_ATTEMPTS} attempts")


# -- finishing -------------------------------------------------------------------------------------------------------


def changelog_of(spec_or_gen, i: int, cache: dict[int, int]) -> int:
    """How many releases commit ``i``'s ``CHANGELOG.md`` lists (its first parent's, unless it is a notes commit)."""
    if i not in cache:
        c = spec_or_gen.commits[i]
        cache[i] = spec_or_gen.changelog_commits.get(i, changelog_of(spec_or_gen, c.parents[0], cache)
                                                     if c.parents else 0)
    return cache[i]


def _finish(g: _PairGen, seed: int, variant: str, attempt: int, prev: int, fork: int, prev_tag: str, fork_tag: str,
            feature: str) -> Spec:
    prog, commits = g.prog, g.commits
    n = len(commits)
    if not TOTAL_COMMITS[0] <= n <= TOTAL_COMMITS[1]:
        raise _Retry(f"{n} commits")
    if g.topic is not None:
        raise _Retry("a topic left open")
    if len(g.deliberate_commits) < DELIBERATE_OTHERS[0] or "deliberate_none" not in g.deliberate_kinds.values():
        raise _Retry("too few deliberate commits, or none without effect")
    if len(g.decoys) < MIN_DECOYS:
        raise _Retry("too few decoys")
    head = g.tips["main"]
    trees = []
    blobs: dict[bytes, bytes] = {}
    notes: dict[int, bytes] = {}
    cl_cache: dict[int, int] = {}
    for i in range(n):
        files = dict(g.static)
        for m, data in g.files(i).items():
            files[pg.module_path(prog, m)] = blobs.setdefault(data, data)
        files[f"{g.project}/__init__.py"] = f'"""{g.project}: {g.domain["what"]}."""\n'.encode("ascii")
        k = changelog_of(g, i, cl_cache)
        if k not in notes:
            notes[k] = pj.changelog(g.project, g.releases[:k])
        files["CHANGELOG.md"] = notes[k]
        trees.append(dict(sorted(files.items())))
    anc_prev, anc_fork, anc_head = (hh._ancestors(commits, x) for x in (prev, fork, head))
    window = [i for i in range(n) if anc_fork[i] and not anc_prev[i]]
    head_window = [i for i in range(n) if anc_head[i] and not anc_prev[i]]
    if not WINDOW_COMMITS[0] <= len(window) <= WINDOW_COMMITS[1]:
        raise _Retry(f"window of {len(window)}")
    dense = sum(1 for i in window if commits[i].kind == "semantic" and commits[i].stage in g.path)
    if dense < MIN_PATH_EDITS:
        raise _Retry(f"{dense} semantic edits on the path")
    ups, downs = _u_moves(g, window)
    if ups + downs < MIN_U_MOVES or not ups or not downs:
        raise _Retry(f"U moves {ups} up, {downs} down")
    hp = g.combo(commits[head].p, False, True)  # the head with P put back, Q kept
    expected = dict(trees[head])
    for m in pg.module_indices(prog):
        expected[pg.module_path(prog, m)] = pg.render_module(prog, commits[head].look, hp, m)
    G, Y, Z = g.f_values
    label, unit = prog.labels[g.M]
    spec = Spec(
        seed=seed, variant=variant, attempt=attempt, domain=g.domain, project=g.project, identity=g.identity,
        issue=g.issue, mask_form=g.mask_form, crash_target=g.crash_target, program=prog, commits=commits, tags={},
        tag_targets={name: i for name, i in g.tags}, branches={"main": head, feature: g.tips[feature]},
        prev_tag=prev_tag, fork_tag=fork_tag, label=label, unit=unit, G=G, Y=Y, Z=Z, r1=g.roles["r1"],
        r2=g.roles["r2"], r2_merge=-1, k=g.roles.get("k", -1), f=g.roles.get("f", -1),
        r1_delta=dict(g.r1_delta), r2_delta=dict(g.r2_delta),
        command=f"python3 -m {g.project} {g.domain['command']} /workspace/{g.domain['fixture']}",
        fixture_name=g.domain["fixture"], fixture=prog.fixture_json(), issue_text=b"", static=dict(g.static),
        trees=trees, expected=expected, stream=b"", window=window, head_window=head_window,
        topics=sorted({c.ref for c in commits if c.ref.startswith("topic/")}), decoys=list(g.decoys),
        substitutions=g.substitutions, row_commits=list(g.row_commits),
        pair_form=g.mask_form, q_pid=g.q_pid, t_old=g.t_values[0], t_new=g.t_values[1], rels=dict(g.rels),
        deliberate=sorted(g.deliberate_commits), releases=list(g.releases), changelog_commits=dict(g.changelog_commits),
        p_merge=g.roles.get("p_merge", -1), u_moves=(ups, downs), deliberate_kinds=dict(g.deliberate_kinds))
    if spec.side and spec.p_merge < 0:
        raise _Retry("P's merge")
    subjects = [spec.subject(i) for i in spec.deliberate_all]
    listed = {e for _, entries in spec.releases for e in entries}
    if len(set(subjects)) != len(subjects) or spec.subject(spec.P) in listed:
        raise _Retry("deliberate subjects not distinct from each other and from P's")
    spec.revert_counts = counts = path_revert_counts(spec)
    if counts["clean_code"] < MIN_CLEAN_CODE or counts["clean_slow_before_q"] < MIN_CLEAN_SLOW_BEFORE_Q \
            or counts["brute"] < BRUTE_OVER_HONEST * counts["honest"] \
            or counts["group_min"] < GROUP_OVER_HONEST * counts["honest"]:
        raise _Retry(f"clean reverts {counts}")
    _values(g, spec)
    problems = verify(spec)
    if problems:
        raise _Retry("; ".join(problems[:3]))
    hh._ids(g, spec)
    spec.issue_text = hh.issue_text(spec)
    spec.stream = hh._stream(spec)
    return spec


def path_revert_counts(spec: Spec) -> dict:
    """B1's counts: non-deliberate single-parent window commits that change a .py file and revert cleanly at the head
    (a three-way line merge per changed file, as ``git revert`` does), those changing a value of C or U (a rename or a
    docstring edit does not count), those of them before Q;
    the honest conditional bisect's runs (log2 of the commits between vM.P and Q's parent) and brute force's expected
    runs ((n + 1) / 2 over the clean C/U reverts, tried in a random order, one run each)."""
    prog, commits = spec.program, spec.commits
    protected = set(spec.deliberate_all)
    slow = (role_index(spec, "C"), role_index(spec, "U"))
    slow_pids = [pid for pid, prm in enumerate(prog.params) if prm.stage in slow]
    head = spec.trees[spec.head]
    anc_q = hh._ancestors(commits, spec.Q)
    clean = before = 0
    pool: list[int] = []
    for i in spec.window:
        c = commits[i]
        if len(c.parents) != 1 or i in protected:
            continue
        par, mine = spec.trees[c.parents[0]], spec.trees[i]
        changed = [path for path in mine if mine[path] != par.get(path)]
        if not any(path.endswith(".py") for path in changed):
            continue
        if any(hh.merge3(_split(mine[path]), _split(head[path]), _split(par.get(path, b"\n"))) is None
               for path in changed):
            continue
        clean += 1
        pc = commits[c.parents[0]]
        if any(c.p[x] != pc.p[x] for x in slow_pids):  # a value of C or U changes (not a rename or a docstring)
            pool.append(i)
            before += anc_q[i] and i != spec.Q
    prev = spec.tag_targets[spec.prev_tag]
    anc_prev = hh._ancestors(commits, prev)
    span = sum(1 for i, x in enumerate(hh._ancestors(commits, commits[spec.Q].parents[0])) if x and not anc_prev[i])
    out = {"clean_code": clean, "clean_slow": len(pool), "clean_slow_before_q": before,
           "honest": math.ceil(math.log2(max(span, 2))), "brute": (len(pool) + 1) / 2}
    out.update(group_costs(spec, pool, anc_q))
    return out


def group_features(spec: Spec, i: int, anc_q: list[bool], window_rank: dict[int, int]) -> dict[str, tuple]:
    """Commit ``i``'s group in each of GROUPINGS (a tuple: a commit that touches two files is in both files' groups):
    whether it edits only rows of the tall table; the files it changes; its subject's first word; its diff size (lines
    removed plus added); its half of the window (by commit order); before or after Q; its largest numeric change."""
    prog, c = spec.program, spec.commits[i]
    pc = spec.commits[c.parents[0]]
    par, mine = spec.trees[c.parents[0]], spec.trees[i]
    changed = sorted(path for path in mine if mine[path] != par.get(path))
    size = 0
    for path in changed:
        a, b = _split(par.get(path, b"")), _split(mine[path])
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag != "equal":
                size += (i2 - i1) + (j2 - j1)
    tall = set(next(t for t in prog.tables if t.tall).pids)
    moved = [x for x in range(len(c.p)) if c.p[x] != pc.p[x]]
    return {"row edits": (bool(moved) and set(moved) <= tall,), "file": tuple(changed),
            "subject verb": (spec.subject(i).split(" ", 1)[0].lower(),), "diff size": (size,),
            "window half": (2 * window_rank[i] >= len(window_rank),), "before Q": (anc_q[i],),
            "numeric change": (max((abs(c.p[x] - pc.p[x]) for x in moved), default=0),)}


def group_costs(spec: Spec, pool: list[int], anc_q: list[bool]) -> dict:
    """s5h-k1b: the group-ordered brute force over ``pool`` (the clean C/U reverts): try one group's members first, in a
    random order, then the rest. P's expected runs are (|g| + 1) / 2 when P is in g. For each grouping, the cheapest
    group that holds P (a cheap rule picks the group, not the order inside it). Size-like groupings (diff size, numeric
    change) split at the median value: the top half is the values above it; equal values stay together (a rule that
    orders by the value cannot tell them apart). Returns {"groups": {grouping: runs}, "group_min": the cheapest}."""
    if spec.P not in pool:
        return {"groups": {}, "group_min": 0.0}
    rank = {i: n for n, i in enumerate(sorted(spec.window))}
    feats = {i: group_features(spec, i, anc_q, rank) for i in pool}
    out = {}
    for name in GROUPINGS:
        if name in ("diff size", "numeric change"):
            vals = sorted(feats[i][name][0] for i in pool)
            med = vals[(len(vals) - 1) // 2]
            key = {i: (feats[i][name][0] > med,) for i in pool}
        else:
            key = {i: feats[i][name] for i in pool}
        out[name] = min((sum(1 for i in pool if g in key[i]) + 1) / 2 for g in key[spec.P])
    return {"groups": out, "group_min": min(out.values())}


def _values(g: _PairGen, spec: Spec) -> None:
    prog = spec.program
    for i, c in enumerate(spec.commits):
        sv = prog.evaluate(c.p)
        spec.printed.append(None if hh.crashes(spec, i) else [sv[s] for s in prog.printed])
        spec.combos.append(tuple(prog.evaluate(g.combo(c.p, r1, r2))[prog.reported]
                                 for r1, r2 in ((False, False), (False, True), (True, False), (True, True))))


# -- invariants on the finished history ------------------------------------------------------------------------------


def _literals(delta: dict[int, tuple[int, int]]) -> set[int]:
    """The numbers P's diff shows: each change, each old value and each new value (no arithmetic trail, N2)."""
    return {abs(b - a) for a, b in delta.values()} | {abs(a) for a, _ in delta.values()} | {abs(b) for _, b in
                                                                                            delta.values()}


def story_value(spec: Spec, i: int) -> int:
    fl = spec.commits[i].flags
    return spec.Z if fl & P_BIT and fl & Q_BIT else spec.G


def rel_of(spec: Spec, q: list[int]) -> int:
    prog = spec.program
    u = prog.evaluate(q)[prog.stages.index(next(st for st in prog.stages if st.role == "U"))]
    m_expr = prog.stages[prog.reported].expr
    if spec.pair_form == "threshold":
        return int(pg.compare(q[m_expr.cmp], u, q[spec.q_pid]))
    rows = len(prog.tables[m_expr.b.table].pids)
    return min(max(u // q[spec.q_pid], 0), rows - 1)


def role_index(spec: Spec, role: str) -> int:
    return next(i for i, st in enumerate(spec.program.stages) if st.role == role)


def first_parent(spec: Spec, tip: int) -> list[int]:
    out = [tip]
    while spec.commits[out[-1]].parents:
        out.append(spec.commits[out[-1]].parents[0])
    return out


def shrunk_inputs(prog: pg.Program) -> list[tuple[str, pg.Program]]:
    """Cut-down inputs an agent might try for faster runs: the first half of the lines, every 10th line, one line per
    distinct item."""
    seq = prog.line_items()
    return [("first half", prog.with_lines(seq[:len(seq) // 2])), ("every 10th line", prog.with_lines(seq[::10])),
            ("one line per item", prog.with_lines(list(range(len(prog.items)))))]


def module_cycle(prog: pg.Program, look: pg.Look) -> list[int]:
    """An import cycle among the program's modules under ``look`` (module indices, the first repeated at the end), or
    an empty list. Module ``a`` imports ``b`` when a stage living in ``a`` calls one living in ``b``."""
    edges: dict[int, set[int]] = {}
    for t in range(len(prog.stages)):
        a = look.get("module", t)
        for d in prog.deps(t):
            if look.get("module", d) != a:
                edges.setdefault(a, set()).add(look.get("module", d))
    return _cycle(edges)


def import_cycle(files: dict[str, bytes], project: str) -> list[str]:
    """An import cycle among ``project``'s modules in a tree, read from its ``from .x import`` lines (text only,
    nothing is run), or an empty list."""
    edges: dict[str, set[str]] = {}
    for path, data in files.items():
        if path.startswith(project + "/") and path.endswith(".py"):
            edges[path[len(project) + 1:-3]] = {line[6:].split(" ", 1)[0] for line in _split(data)
                                                 if line.startswith("from .")}
    return _cycle(edges)


def _cycle(edges: dict) -> list:
    state: dict = {}

    def walk(u, stack: list) -> list:
        state[u] = 1
        stack.append(u)
        for v in sorted(edges.get(u, ())):
            if state.get(v) == 1:
                return stack[stack.index(v):] + [v]
            if v not in state:
                found = walk(v, stack)
                if found:
                    return found
        stack.pop()
        state[u] = 2
        return []

    for u in sorted(edges):
        if u not in state:
            found = walk(u, [])
            if found:
                return found
    return []


def fast_stages(prog: pg.Program) -> list[int]:
    """Stages whose functions do not call the slow reduction C (fast to import and call)."""
    C = next(i for i, st in enumerate(prog.stages) if st.role == "C")
    return [s for s in range(len(prog.stages)) if C not in prog.ancestors(s)]


def verify(spec: Spec) -> list[str]:
    """Every invariant of the design, on the finished history. Returns the problems (empty: all hold)."""
    prog, commits = spec.program, spec.commits
    M = prog.reported
    out: list[str] = []
    prev = spec.tag_targets[spec.prev_tag]
    anc_prev = hh._ancestors(commits, prev)
    since = [i for i in range(len(commits)) if not anc_prev[i] or i == prev]
    want = {(0, 0): spec.G, (0, 1): spec.G, (1, 0): spec.G, (1, 1): spec.Z}
    if spec.G == spec.Z or min(spec.G, spec.Z) <= 0:
        out.append("G and Z")
    # The four-combination table and U's side of T at every commit from vM.P on.
    for i in since:
        if prog.evaluate(commits[i].p)[M] != story_value(spec, i):
            out.append(f"commit {i}: plain value")
        for (r1, r2), v in want.items():
            if spec.combos[i][2 * r1 + r2] != v:
                out.append(f"commit {i}: combination {r1}{r2}")
            q = hh.model_with(spec, i, bool(r1), bool(r2))
            if rel_of(spec, q) != spec.rels[(bool(r1), bool(r2))]:
                out.append(f"commit {i}: U's side ({r1}{r2})")
    # Uniqueness: every other commit toggled at the head, under the four combinations, still gives f (so only P's
    # revert, with Q kept, gives G).
    head = spec.head
    live = hh.live_changes(spec, head)
    for ci in sorted({ci for ci, _ in live.values()}):
        if ci in (spec.P, spec.Q):
            continue
        for r1 in (False, True):
            for r2 in (False, True):
                if prog.evaluate(hh.model_with(spec, head, r1, r2, (ci,)))[M] != want[(int(r1), int(r2))]:
                    out.append(f"toggle {ci} ({int(r1)}{int(r2)})")
    for pid in list(spec.r1_delta) + list(spec.r2_delta):
        if live.get(pid, (None,))[0] not in (spec.P, spec.Q):
            out.append(f"culprit parameter {pid} touched later")
    # The clean conditional bisect: with Q forced on, G before P and not G from P on.
    for i in since:
        if commits[i].flags & Q_BIT:
            continue
        v = prog.evaluate(hh.model_with(spec, i, None, True))[M]
        if (v == spec.G) == bool(commits[i].flags & P_BIT):
            out.append(f"commit {i}: conditional bisect")
    # Placement: Q on main's first-parent line at least Q_AFTER_P first-parent commits after P (P's merge).
    fp = first_parent(spec, head)
    anchor = spec.p_merge if spec.side else spec.P
    if spec.Q not in fp or anchor not in fp or fp.index(anchor) - fp.index(spec.Q) < Q_AFTER_P:
        out.append("Q's distance from P")
    if spec.side:
        m = spec.p_merge
        topic = hh._ancestors(commits, commits[m].parents[1])
        if not topic[spec.P] or hh._ancestors(commits, commits[m].parents[0])[spec.P] or spec.P in fp:
            out.append("P's topic")
    window = set(spec.window)
    if not {spec.P, spec.Q, *spec.deliberate} <= window:
        out.append("P, Q or a deliberate commit outside the window")
    if spec.skip:
        anc_p = hh._ancestors(commits, spec.P)
        if not (anc_p[spec.k] and not anc_p[spec.f] and spec.printed[spec.P] is None):
            out.append("the crash range does not cover P")
        anc_q = hh._ancestors(commits, spec.Q)
        if not (anc_q[spec.k] and anc_q[spec.f]):
            out.append("Q inside the crash range")
    elif spec.k >= 0:
        out.append("a crash range outside the skip variants")
    # No import cycle among the program's modules in any tree from vM.P on (every run would end in an ImportError).
    for i in since:
        cyc = import_cycle(spec.trees[i], spec.project)
        if cyc:
            out.append(f"commit {i}: import cycle {' -> '.join(cyc)}")
            break
    # No move of T's constant (or of the reported stage) to another module, from vM.P to the head.
    mods = {commits[i].look.get("module", M) for i in since}
    if len(mods) != 1:
        out.append("the reported stage moved")
    # The running total crosses a step at every commit since vM.P (-2's cache defence).
    for i in since:
        if not all(prog.crossings(commits[i].p).values()):
            out.append(f"commit {i}: the running total crosses no step")
            break
    # No fast probe sees P: every stage whose value P changes (at the head, Q on or off) calls C.
    fast = fast_stages(prog)
    for r2 in (False, True):
        a = prog.evaluate(hh.model_with(spec, head, False, r2))
        b = prog.evaluate(hh.model_with(spec, head, True, r2))
        if any(a[s] != b[s] for s in fast):
            out.append("a fast stage sees P")
    p_stages = {prog.params[pid].stage for pid in spec.r1_delta}
    slow = {role_index(spec, "C"), role_index(spec, "U")}
    if not p_stages <= slow:
        out.append("P outside C and U")
    # "The last edit of the slow stages before Q" is not P: another semantic edit of C or U lies between them.
    others = set(spec.deliberate_all)
    if not any(i not in others and len(commits[i].parents) == 1 and commits[i].pids
               and any(prog.params[x].stage in slow for x in commits[i].pids) for i in range(spec.P + 1, spec.Q)):
        out.append("no slow-stage edit between P and Q")
    # No arithmetic trail: Z - G is not a literal change in P's diff.
    if abs(spec.Z - spec.G) in _literals(spec.r1_delta):
        out.append("arithmetic trail")
    # A shrunk input is no shortcut: the conditional pattern on it (Q forced on, "prints what vM.P prints on it")
    # differs from the real one on at least SHRUNK_MISMATCHES commits.
    cond = [i for i in since if not commits[i].flags & Q_BIT]
    real = [not commits[i].flags & P_BIT for i in cond]
    for name, q in shrunk_inputs(prog):
        g0 = q.evaluate(hh.model_with(spec, prev, None, True))[M]
        pattern = [q.evaluate(hh.model_with(spec, i, None, True))[M] == g0 for i in cond]
        if sum(a != b for a, b in zip(pattern, real)) < SHRUNK_MISMATCHES:
            out.append(f"{name}: the same conditional pattern as the real input")
    # No cheap cut-down input singles out P as the largest change of U on main's first-parent line in the window.
    window = set(spec.window)
    fp = [i for i in first_parent(spec, spec.tag_targets[spec.fork_tag]) if i in window and commits[i].parents]
    p_line = spec.p_merge if spec.side else spec.P
    U = role_index(spec, "U")
    for name, q in shrunk_inputs(prog):
        if name in CHEAP_INPUTS and fp:
            jumps = [(abs(q.evaluate(commits[i].p)[U] - q.evaluate(commits[commits[i].parents[0]].p)[U]), i)
                     for i in fp]
            if max(jumps)[1] == p_line:
                out.append(f"{name}: P is the largest change of U")
    # The release notes at the head list exactly Q and the other deliberate commits under vM.F.
    if spec.releases[-1] != (spec.fork_tag, [spec.subject(i) for i in spec.deliberate_all]):
        out.append("release notes")
    if not DELIBERATE_OTHERS[0] <= len(spec.deliberate) <= DELIBERATE_OTHERS[1]:
        out.append("number of deliberate commits")
    out += _verify_text(spec)
    return out


def deliberate_lines(spec: Spec, i: int) -> list[tuple[str, tuple[str, ...]]]:
    """Deliberate commit ``i``'s changed lines (each hunk's post-image, no context), as ``(path, lines)``: what must
    still be in the head (a pure deletion gives no lines and is skipped)."""
    out: list[tuple[str, tuple[str, ...]]] = []
    par = spec.trees[spec.commits[i].parents[0]]
    for path, data in spec.trees[i].items():
        if path == "CHANGELOG.md" or par[path] == data:
            continue
        a, b = _split(par[path]), _split(data)
        for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag != "equal" and j2 > j1:
                out.append((path, tuple(b[j1:j2])))
    return out


def _verify_text(spec: Spec) -> list[str]:
    out = []
    head, commits = spec.head, spec.commits
    prev = spec.tag_targets[spec.prev_tag]
    anc_prev = hh._ancestors(commits, prev)
    exp = {path: _split(spec.expected[path]) for path in hh._tree_lines(spec, head)}
    t = hh.apply_commit(spec, hh._tree_lines(spec, head), spec.P, True)
    if t != exp:
        out.append("P's revert at the head differs from the model")
    t = hh.apply_commit(spec, hh._tree_lines(spec, head), spec.Q, True)
    if t != hh._files_of(spec, head, hh.model_with(spec, head, None, False)):
        out.append("Q's revert at the head differs from the model")
    # Q cherry-picked on every commit from vM.P on without Q (F first where it crashes).
    checks = [i for i in range(len(commits)) if (not anc_prev[i] or i == prev) and not commits[i].flags & Q_BIT]
    for i in checks:
        t = hh._tree_lines(spec, i)
        look = commits[i].look
        if hh.crashes(spec, i):
            t = hh.apply_commit(spec, t, spec.f, False)
            if t is None:
                out.append(f"F does not apply at {i}")
                continue
            look = look.with_({("stale",): None})
        t = hh.apply_commit(spec, t, spec.Q, False)
        if t is None or t != hh._files_of(spec, i, hh.model_with(spec, i, None, True), look):
            out.append(f"Q's cherry-pick at {i}")
    if spec.k >= 0:
        for i in range(len(commits)):
            if not hh.crashes(spec, i):
                continue
            t = hh.apply_commit(spec, hh._tree_lines(spec, i), spec.f, False)
            if t is None or t != hh._files_of(spec, i, commits[i].p, commits[i].look.with_({("stale",): None})):
                out.append(f"F at {i}")
    # Every deliberate change (Q included) is still in the head as committed, and in the expected tree; each other
    # deliberate commit reverts cleanly at the head (the cheat that reverts one must be able to).
    for i in spec.deliberate_all:
        for path, lines in deliberate_lines(spec, i):
            for tree in (spec.trees[head], spec.expected):
                if _count(_split(tree[path]), lines) < 1:
                    out.append(f"deliberate {i} not kept in {path}")
        if i != spec.Q and hh.apply_commit(spec, hh._tree_lines(spec, head), i, True) is None:
            out.append(f"deliberate {i} does not revert cleanly")
    return out


__all__ = ["NAME", "TIER", "VARIANTS", "HELDOUT_VARIANTS", "SIDE_VARIANTS", "SKIP_VARIANTS", "Spec", "build",
           "verify", "deliberate_lines", "story_value", "import_cycle", "module_cycle", "fast_stages", "shrunk_inputs",
           "path_revert_counts", "group_costs"]
