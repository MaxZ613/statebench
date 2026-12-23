"""git_bisect_hard: the three domains, the program's recipes and its calibration, and the static documents.

A build draws a domain (order quote, payroll run or energy bill), then one recipe per stage role:

- ``A``: a sum over the line items (the amount), maybe with an extra branch;
- ``B``: a sum over the line items (the volume): used only in comparisons and bucket keys, so it can change along
  the history without changing the reported line;
- ``C``: a reduction: a rate looked up by ``B``'s bucket, or a branch on ``B``;
- ``W``: a fee: a branch on ``B`` or a zone table;
- ``U``: ``A - C`` (the computed intermediate ``u``: a sum over the items, a lookup and an integer division);
- ``M``: the reported stage, one of three masks of ``U`` and ``W`` (``clamp``, ``floor``, ``branch``);
- ``E1``..``E3``: other printed lines (tax, points, handling) that never feed ``M``.

Every number is a parameter; thresholds and bucket widths are calibrated against the fixture so that each branch and
table is live but not every row is hit. Names, labels, units and docstrings come from the domain.
"""

from __future__ import annotations

import random

from statebench.tasks.git_bisect_hard.program import (Bin, Const, Field, Guard, If, LineField, Look, Lookup, Node,
                                                      OrderField, Param, PrefixSum, Program, Ref, Stage, SumOver,
                                                      Table, compare)

MASK_FORMS = ("clamp", "floor", "branch")
PAIR_FORMS = ("threshold", "band")  # git_bisect_pair's reported stage (s5h-k1)
STAGE_ORDER = ("A", "B", "C", "W", "U", "M", "E1", "E2", "E3")
PATH_ROLES = ("A", "B", "C", "W", "U", "M")  # the reported stage and everything it depends on
TALL_RATES = (2, 14)  # make_program(rate_rows=...): the tall rate table's percentages
BULK_WEIGHT = (0, 0)  # make_program(bulk=...): a bulk item's weight (0: its block's running weight stays put)
BULK_COUNT_BELOW = (1, 2)  # and its share of the lines: this much below the most common other item's (they draw 1-10)
BULK_PRICE = (1500, 2400)  # and its price (the other items draw ITEM_RANGES["p"])
ITEM_RANGES = {"n": (1, 9), "p": (120, 2400), "k": (0, 4), "m": (1, 40), "x": (0, 20), "y": (0, 9)}
ORDER_RANGES = {"zone": (0, 4), "tier": (0, 3)}
N_ITEMS = (5, 12)

# Domain vocabulary. ``names``: the function names a stage can have (renames pick another); ``labels``: the printed
# label and unit; ``docs``: three docstrings per role (a docs commit picks another).
DOMAINS: dict[str, dict] = {
    "order": {
        "command": "quote", "fixture": "order.json", "arg": "order", "items": "items", "what": "order quotes",
        "noun": "order quote",
        "item_fields": {"n": "qty", "p": "price", "k": "category", "m": "weight", "x": "size", "y": "gift_wrap"},
        "order_fields": {"zone": "zone", "tier": "tier"},
        "modules": ("common", "pricing", "discounts", "shipping", "totals", "rewards"),
        "module_docs": {"common": "", "pricing": "Prices of the line items.", "discounts": "Discounts.",
                        "shipping": "Shipping and delivery.", "totals": "Order totals.",
                        "rewards": "Taxes, points and handling."},
        "names": {"A": ("items_subtotal", "merchandise_total", "gross_amount", "line_items_total"),
                  "B": ("total_weight", "shipping_weight", "package_weight", "parcel_weight"),
                  "C": ("volume_discount", "bulk_discount", "discount_amount", "order_discount"),
                  "W": ("shipping_fee", "delivery_charge", "freight_cost", "carriage_fee"),
                  "U": ("net_subtotal", "discounted_subtotal", "net_amount", "subtotal_after_discount"),
                  "M": ("amount_due", "order_total", "total_due", "grand_total"),
                  "E1": ("sales_tax", "tax_amount", "vat_amount"),
                  "E2": ("loyalty_points", "reward_points", "bonus_points"),
                  "E3": ("handling_fee", "packing_fee", "handling_charge")},
        "labels": {"A": ("Subtotal", "cents"), "B": ("Weight", "kg"), "C": ("Discount", "cents"),
                   "M": ("Total due", "cents"), "E1": ("Tax", "cents"), "E2": ("Points", "points"),
                   "E3": ("Handling", "cents")},
        "things": {"A": "subtotal", "B": "weight", "C": "discount", "W": "shipping", "U": "net subtotal",
                   "M": "total", "E1": "tax", "E2": "points", "E3": "handling"},
    },
    "payroll": {
        "command": "run", "fixture": "payroll.json", "arg": "run", "items": "shifts", "what": "payroll runs",
        "noun": "payroll run",
        "item_fields": {"n": "days", "p": "rate", "k": "grade", "m": "hours", "x": "years", "y": "dependants"},
        "order_fields": {"zone": "region", "tier": "band"},
        "modules": ("common", "earnings", "deductions", "allowances", "payslip", "benefits"),
        "module_docs": {"common": "", "earnings": "Earnings from shifts.", "deductions": "Deductions.",
                        "allowances": "Allowances and travel.", "payslip": "Payslip totals.",
                        "benefits": "Taxes, pension and benefits."},
        "names": {"A": ("gross_earnings", "base_pay", "shift_earnings", "earned_amount"),
                  "B": ("total_hours", "hours_worked", "logged_hours", "shift_hours"),
                  "C": ("hours_deduction", "scheme_deduction", "deduction_amount", "pay_deduction"),
                  "W": ("travel_allowance", "region_allowance", "allowance_amount", "site_allowance"),
                  "U": ("net_earnings", "earnings_after_deductions", "adjusted_pay", "pay_after_deduction"),
                  "M": ("net_pay", "take_home_pay", "payslip_total", "amount_paid"),
                  "E1": ("income_tax", "withholding_tax", "tax_withheld"),
                  "E2": ("pension_credit", "pension_points", "scheme_credit"),
                  "E3": ("union_fee", "admin_fee", "service_charge")},
        "labels": {"A": ("Gross pay", "cents"), "B": ("Hours", "h"), "C": ("Deduction", "cents"),
                   "M": ("Net pay", "cents"), "E1": ("Tax", "cents"), "E2": ("Pension credit", "points"),
                   "E3": ("Admin fee", "cents")},
        "things": {"A": "gross pay", "B": "hours", "C": "deduction", "W": "allowance", "U": "net earnings",
                   "M": "net pay", "E1": "tax", "E2": "pension", "E3": "admin fee"},
    },
    "energy": {
        "command": "bill", "fixture": "usage.json", "arg": "usage", "items": "readings", "what": "energy bills",
        "noun": "energy bill",
        "item_fields": {"n": "days", "p": "price", "k": "tariff", "m": "peak_kw", "x": "phase", "y": "meter_age"},
        "order_fields": {"zone": "network", "tier": "plan"},
        "modules": ("common", "usage_charges", "credits", "network", "billing", "levies"),
        "module_docs": {"common": "", "usage_charges": "Charges for metered usage.", "credits": "Credits.",
                        "network": "Network and standing charges.", "billing": "Bill totals.",
                        "levies": "Taxes, levies and service charges."},
        "names": {"A": ("energy_charge", "usage_charge", "metered_charge", "consumption_charge"),
                  "B": ("peak_demand", "demand_total", "total_peak", "demand_kw"),
                  "C": ("efficiency_credit", "demand_credit", "credit_amount", "usage_credit"),
                  "W": ("network_charge", "standing_charge", "grid_fee", "connection_charge"),
                  "U": ("net_energy_charge", "charge_after_credit", "net_usage_charge", "credited_charge"),
                  "M": ("amount_due", "bill_total", "total_payable", "balance_due"),
                  "E1": ("vat_amount", "energy_tax", "sales_tax"),
                  "E2": ("green_points", "carbon_credit", "reward_points"),
                  "E3": ("service_fee", "meter_fee", "account_fee")},
        "labels": {"A": ("Energy charge", "cents"), "B": ("Peak demand", "kW"), "C": ("Credit", "cents"),
                   "M": ("Amount due", "cents"), "E1": ("VAT", "cents"), "E2": ("Green points", "points"),
                   "E3": ("Service fee", "cents")},
        "things": {"A": "energy charge", "B": "demand", "C": "credit", "W": "network charge", "U": "net charge",
                   "M": "amount due", "E1": "VAT", "E2": "green points", "E3": "service fee"},
    },
}

_DOC_TEMPLATES = {
    "A": ("The {t} of all line items.", "Sum of the line items' {t}.", "Adds up the {t} over the items."),
    "B": ("The total {t} of the items.", "Sum of the items' {t}.", "Adds up the {t}; used for bands."),
    "C": ("The {t} for this {n}.", "How much {t} applies.", "The {t}, from the {t} rates."),
    "W": ("The {t} for this {n}.", "Computes the {t}.", "The {t}, by band and zone."),
    "U": ("The {t}.", "Amount after the {c}.", "The {t}, before any cap."),
    "M": ("What the {n} comes to.", "The final {t}.", "The {t}, with the limits applied."),
    "E1": ("The {t} on the amount.", "Computes the {t}.", "The {t} for this {n}."),
    "E2": ("The {t} earned.", "Computes the {t}.", "The {t} for this {n}."),
    "E3": ("The {t}.", "Computes the {t}.", "The {t} for this {n}."),
}
_HELPER_NAMES = {"A": ("line_amount", "item_amount"), "B": ("line_volume", "item_volume"),
                 "C": ("line_reduction", "item_reduction")}
_TABLE_NAMES = {"class": "CLASS_FACTORS", "size": "SIZE_UNITS", "rate": "RATE_BANDS", "zone": "ZONE_FEES",
                "tier": "TIER_ADJUSTMENTS", "pts": "TIER_POINTS", "hand": "ZONE_HANDLING",
                "handling": "HANDLING_BANDS"}


def domain_for(kind: str, project: str) -> dict:
    d = dict(DOMAINS[kind])
    d["project"] = project
    d["docs"] = {role: tuple(t.format(t=d["things"][role], n=d["noun"], c=d["things"]["C"]) for t in temps)
                 for role, temps in _DOC_TEMPLATES.items()}
    d["helper_docs"] = {r: f"One item's {d['things'][r]}." for r in ("A", "B", "C")}
    d["module_docs"] = dict(d["module_docs"], common=f"Shared helpers for {project}.")
    return d


def nice(v: int) -> int:
    """``v`` rounded to two significant digits (a plausible hand-picked constant), at least 1."""
    v = max(1, int(v))
    if v < 100:
        return v
    q = 10 ** (len(str(v)) - 2)
    return max(1, (v + q // 2) // q * q)


class _Builder:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.params: list[Param] = []
        self.p: list[int] = []
        self.tables: list[Table] = []
        self.nids = 0
        self.stage = 0

    def nid(self) -> int:
        self.nids += 1
        return self.nids

    def param(self, kind: str, value: int, name: str = "", lo: int = 0, against: Node | None = None,
              item_scope: bool = False, table: int = -1, row: int = -1) -> int:
        if name:
            taken = [prm.name for prm in self.params]
            base, n = name, 2
            while name in taken:
                name, n = f"{base}_{n}", n + 1
        self.params.append(Param(kind, self.stage, name, table, row, against, item_scope, lo))
        self.p.append(value)
        return len(self.p) - 1

    def const(self, kind: str, value: int, name: str, lo: int = 1) -> Const:
        return Const(self.param(kind, value, name, lo))

    def cmp(self, code: int | None = None) -> int:
        return self.param("cmp", self.rng.randrange(4) if code is None else code)

    def thr(self, name: str, against: Node, item_scope: bool = False) -> Const:
        return Const(self.param("thr", 0, name, 1, against, item_scope))

    def table(self, key: str, values: list[int], lo: int = 0, name: str = "", tall: bool = False) -> int:
        t = len(self.tables)
        pids = tuple(self.param("entry", v, "", lo, table=t, row=i) for i, v in enumerate(values))
        self.tables.append(Table(name or _TABLE_NAMES[key], self.stage, pids, tall))
        return t

    def lookup(self, key: str, values: list[int], node: Node, step_name: str | None = None,
               item_scope: bool = False, lo: int = 0, tall: bool = False) -> Lookup:
        t = self.table(key, values, lo, tall=tall)
        step = None
        if step_name is not None:
            step = self.param("step", 1, step_name, 1, node, item_scope)
        return Lookup(t, node, step)

    def guard(self, inner: Node, a: Node | None, prefix: str) -> Guard:
        en = self.param("guard_en", int(self.rng.random() < 0.5))
        c = self.cmp(self.rng.choice((2, 3)))
        thr = self.param("guard_thr", 0, f"{prefix}_GUARD_LIMIT", 1, a if a is not None else inner)
        delta = self.param("guard_delta", 0, "", -10**9)
        return Guard(en, c, a, thr, delta, inner, self.nid())


def make_program(rng: random.Random, domain: dict, mask_form: str, rate_rows: int = 0,
                 bulk: int = 0) -> tuple[Program, list[int]]:
    """One build's program structure, fixture and initial parameters (calibrated). ``mask_form`` is one of
    MASK_FORMS, or one of PAIR_FORMS (git_bisect_pair: the reported stage reads ``U`` only through a comparison with a
    threshold, or a band lookup; names from ``domain["pair"]``). ``rate_rows`` (git_bisect_pair, s5h-k1 B1): the
    reduction always takes its rate from a tall rate table of that many rows keyed by the running weight, with the
    step set so the running total crosses nearly every row (each row is live and moves ``U`` a little, only through
    the slow reduction); 0 (``git_bisect_hard``) keeps -2's draws. ``bulk`` (git_bisect_pair, s5h-k1b): that many items
    become "bulk" items (weight 0, a high price, a little rarer than the most common item), each with all its lines in
    one block at a random place: the block's running weight stays put, so its value falls into one row of the tall
    table (a heavy row); 0 keeps -2's draws."""
    b = _Builder(rng)
    roles = ["A", "B", "C", "W", "U", "M"] + ["E1", "E2", "E3"][:rng.randint(1, 3)]
    extra = rng.sample(["x", "y"], rng.randint(0, 2))
    item_roles = tuple(["n", "p", "k", "m"] + sorted(extra))
    items = [{r: rng.randint(*ITEM_RANGES[r]) for r in item_roles} for _ in range(rng.randint(*N_ITEMS))]
    for it in items:
        it["p"] = it["p"] // 5 * 5
    bulk_items = sorted(rng.sample(range(len(items)), min(bulk, len(items) - 1))) if bulk else []
    for x in bulk_items:
        items[x]["m"] = rng.randint(*BULK_WEIGHT)
        items[x]["p"] = rng.randint(*BULK_PRICE) // 5 * 5
    order = {r: rng.randint(*ORDER_RANGES[r]) for r in ORDER_RANGES}
    idx = {r: i for i, r in enumerate(roles)}
    stages: list[Stage] = []
    n, pr, k, m = Field("n"), Field("p"), Field("k"), Field("m")

    def add(role: str, expr: Node, var: str) -> None:
        stages.append(Stage(role, expr, var))

    def capped(qty: Node, name: str, cap: Const | None = None) -> Node:
        """A line's quantity, capped per line (s5h-j): a line's value is not linear in its quantity, so folding
        repeated lines into one line of quantity x count does not reproduce the totals. Written one way only
        (``qty if qty <= CAP else CAP``: an ``If`` with a fixed comparator, so no refactor rewrites it and the per-line
        cost stays the same along the history)."""
        cap = cap or b.thr(name, qty, True)
        return If(b.param("base", 1), qty, cap, qty, cap, b.nid())

    # A: the amount
    b.stage = idx["A"]
    choice = rng.randrange(3)
    if choice == 0:
        body: Node = Bin("mul", capped(n, "MAX_LINE_QTY"), pr, b.nid())
    elif choice == 1:
        factor = b.lookup("class", [rng.randint(80, 130) for _ in range(5)], k, lo=1)
        body = Bin("mul", capped(n, "MAX_LINE_QTY"), Bin("div", Bin("mul", pr, factor, b.nid()),
                                                         b.const("base", 100, "PERCENT"), b.nid()),
                   b.nid())
    else:
        cut = b.const("const", nice(rng.randint(5, 60)), "BULK_PRICE_CUT")
        body = Bin("mul", n, If(b.cmp(), n, b.thr("BULK_QTY", n, True), Bin("sub", pr, cut, b.nid()), pr, b.nid()),
                   b.nid())
    a_expr: Node = SumOver(body, b.nid())
    if rng.random() < 0.6:
        a_expr = b.guard(a_expr, None, "AMOUNT")
    add("A", a_expr, "total")

    # B: the volume (only ever compared or bucketed)
    b.stage = idx["B"]
    choice = rng.randrange(3)
    nv = capped(n, "MAX_PACKED_QTY")
    if choice == 0:
        vbody: Node = Bin("mul", nv, m, b.nid())
    elif choice == 1:
        units = b.lookup("size", sorted(rng.randint(1, 6) for _ in range(rng.randint(4, 6))), m, "SIZE_STEP", True,
                         lo=1)
        vbody = Bin("mul", nv, units, b.nid())
    else:
        vbody = Bin("add", Bin("mul", nv, m, b.nid()), b.const("const", rng.randint(1, 5), "PACKING_ALLOWANCE"),
                    b.nid())
    b_expr: Node = SumOver(vbody, b.nid())
    if rng.random() < 0.5:
        b_expr = b.guard(b_expr, None, "VOLUME")
    add("B", b_expr, "volume")

    # C: the reduction, line by line (each line's share rounded down on its own, its quantity capped per line), at a
    # rate set by the raw weight so far (qty x weight summed over the lines up to and including this one: a running
    # total; each earlier line's quantity also capped at this line's). The line's expression adds that up inline
    # (``sum(... for earlier in items[:i + 1])``, no function call), so a run's cost grows with the square of the
    # number of lines (s5h-j: one evaluation costs about REDUCTION_TARGET_S). Every line's inner sum is different, and
    # its terms depend on the line, so a cache of ``sum`` by code object, of a helper by the line's fields, or one that
    # extends the previous line's sum by one term, gives wrong values; only rewriting it (a running total per kind of
    # line) makes it fast. The per-line cap makes the line's value non-linear in its quantity, so folding repeated
    # lines into one (quantity x count) changes the values.
    b.stage = idx["C"]
    ra, rb = Ref(idx["A"]), Ref(idx["B"])
    cap = b.thr("MAX_REDUCED_QTY", n, True)

    def raw_weight() -> Node:
        # fix round 2: each earlier line's quantity is also capped at the current line's, so the terms depend on the
        # current line and the total for line n is not the total for line n-1 plus one term
        return PrefixSum(Bin("mul", Bin("min", capped(n, "", cap), LineField("n"), b.nid()), m, b.nid()), b.nid())

    def line() -> Node:
        return Bin("mul", capped(n, "", cap), pr, b.nid())

    if rate_rows:
        rates = sorted(rng.randint(*TALL_RATES) for _ in range(rate_rows))
        rate = b.lookup("rate", rates, raw_weight(), "RATE_STEP", tall=True)
        c_body = Bin("div", Bin("mul", line(), rate, b.nid()), b.const("base", 100, "RATE_BASE"), b.nid())
    elif rng.random() < 0.6:
        rows = rng.randint(5, 7)
        rates = sorted(rng.randint(0, 25) for _ in range(rows))
        rate = b.lookup("rate", rates, raw_weight(), "RATE_STEP")
        c_body: Node = Bin("div", Bin("mul", line(), rate, b.nid()), b.const("base", 100, "RATE_BASE"), b.nid())
    else:
        hi = Bin("div", Bin("mul", line(), b.const("const", rng.randint(6, 20), "HIGH_RATE"), b.nid()),
                 b.const("base", 100, "RATE_BASE"), b.nid())
        lo = Bin("div", Bin("mul", line(), b.const("const", rng.randint(1, 6), "LOW_RATE"), b.nid()),
                 b.const("base", 100, "LOW_RATE_BASE"), b.nid())
        weight = raw_weight()
        c_body = If(b.cmp(), weight, b.thr("RATE_THRESHOLD", weight), hi, lo, b.nid())
    c_expr: Node = SumOver(c_body, b.nid())
    if rng.random() < 0.5:
        c_expr = b.guard(c_expr, rb, "REDUCTION")
    add("C", c_expr, "reduction")

    # W: the fee
    b.stage = idx["W"]
    zone = OrderField("zone")
    if rng.random() < 0.5:
        zt = b.lookup("zone", [nice(rng.randint(150, 1500)) for _ in range(5)], zone, lo=0)
        w_expr: Node = If(b.cmp(), rb, b.thr("FEE_THRESHOLD", rb), b.const("const", nice(rng.randint(200, 2500)),
                                                                           "FLAT_FEE"), zt, b.nid())
    else:
        zt = b.lookup("zone", [nice(rng.randint(150, 1500)) for _ in range(5)], zone, lo=0)
        extra_fee = If(b.cmp(), rb, b.thr("HEAVY_THRESHOLD", rb), b.const("const", nice(rng.randint(100, 900)),
                                                                          "HEAVY_EXTRA"),
                       b.const("const", nice(rng.randint(0, 90)), "LIGHT_EXTRA", 0), b.nid())
        w_expr = Bin("add", zt, extra_fee, b.nid())
    # A handling part keyed by volume through a step (never a fixture field directly), so R2 has live rows to edit
    # that the noise edits too (s5h-i1 review: culprits stay off directly keyed rows).
    handling = b.lookup("handling", sorted(nice(rng.randint(20, 600)) for _ in range(rng.randint(4, 6))), rb,
                        "HANDLING_STEP")
    w_expr = Bin("add", w_expr, handling, b.nid())
    if rng.random() < 0.5:
        w_expr = b.guard(w_expr, rb, "FEE")
    add("W", w_expr, "fee")

    # U: the computed intermediate
    b.stage = idx["U"]
    rc = Ref(idx["C"])
    u_expr: Node = Bin("sub", ra, rc, b.nid())
    if rng.random() < 0.5:
        u_expr = Bin("add", u_expr, b.lookup("tier", [rng.randint(0, 40) * 10 for _ in range(4)], OrderField("tier")),
                     b.nid())
    if rng.random() < 0.6:
        u_expr = b.guard(u_expr, rng.choice((None, rb)), "NET")
    add("U", u_expr, "net")

    # M: the mask
    b.stage = idx["M"]
    ru, rw = Ref(idx["U"]), Ref(idx["W"])
    if mask_form == "clamp":
        mask = b.const("mask", 1, "MAXIMUM_TOTAL")
        m_expr: Node = Bin("min", mask, Bin("add", ru, rw, b.nid()), b.nid())
    elif mask_form == "floor":
        mask = b.const("mask", 1, "MINIMUM_TOTAL")
        m_expr = Bin("max", mask, Bin("sub", ru, rw, b.nid()), b.nid())
    elif mask_form == "branch":
        mask = b.const("mask", 1, "LARGE_AMOUNT")
        share = Bin("div", Bin("mul", ru, b.const("const", rng.randint(40, 95), "LARGE_SHARE"), b.nid()),
                    b.const("base", 100, "SHARE_BASE"), b.nid())
        m_expr = If(b.cmp(2), ru, mask, share, rw, b.nid())
    elif mask_form == "threshold":  # git_bisect_pair: the fee, plus a surcharge when U is below the threshold T
        names = domain["pair"]
        limit = b.const("mask", 1, names["threshold"])  # T: set by git_bisect_pair's plan
        surcharge = b.const("const", nice(rng.randint(200, 2500)), names["surcharge"])
        m_expr = If(b.cmp(rng.choice((0, 1))), ru, limit, Bin("add", rw, surcharge, b.nid()), rw, b.nid())
    elif mask_form == "band":  # git_bisect_pair: the fee, plus a band fee looked up by U (the band width is set later)
        names = domain["pair"]
        values = sorted((10 * v for v in rng.sample(range(5, 150), rng.randint(5, 7))), reverse=True)
        bands = b.table("band", values, name=names["bands"])
        m_expr = Bin("add", rw, Lookup(bands, ru, b.param("mask", 1, names["step"], 1)), b.nid())
    else:
        raise ValueError(mask_form)
    add("M", m_expr, "due")

    # E: other printed lines
    for role in roles[6:]:
        b.stage = idx[role]
        if role == "E1":  # on the amount, not on ``U`` (s5h-j: only ``M`` calls the reduction, see REDUCTION_TARGET_S)
            e: Node = Bin("div", Bin("mul", ra, b.const("const", rng.randint(5, 25), "TAX_RATE"), b.nid()),
                          b.const("base", 100, "TAX_BASE"), b.nid())
        elif role == "E2":
            e = Bin("div", ra, b.const("div", nice(rng.randint(50, 400)), "POINTS_PER"), b.nid())
            if rng.random() < 0.5:
                e = Bin("add", e, b.lookup("pts", [rng.randint(0, 50) for _ in range(4)], OrderField("tier")),
                        b.nid())
        else:
            e = If(b.cmp(), rb, b.thr("HANDLING_THRESHOLD", rb), b.const("const", nice(rng.randint(100, 900)),
                                                                         "HANDLING_HIGH"),
                   b.const("const", nice(rng.randint(50, 300)), "HANDLING_LOW"), b.nid())
        if rng.random() < 0.4:
            e = b.guard(e, None, role)
        add(role, e, "value")

    printed_others = [idx[r] for r in roles[6:]]
    optional = [idx[r] for r in ("A", "B")]  # never ``C``: a run evaluates the reduction only through ``M``
    rng.shuffle(optional)
    want = rng.randint(4, 6)
    printed_others += optional[:max(0, want - 1 - len(printed_others))]
    printed = [idx["M"]] + printed_others
    rng.shuffle(printed)
    labels = {i: domain["labels"][stages[i].role] for i in printed}
    helper_names = {}
    for st in stages:
        node = st.expr.inner if isinstance(st.expr, Guard) else st.expr
        if isinstance(node, SumOver):
            helper_names[node.nid] = rng.choice(_HELPER_NAMES[st.role])
    prog = Program(domain=domain, stages=stages, tables=b.tables, params=b.params,
                   modules=_pick_modules(rng, domain, roles), printed=tuple(printed), labels=labels, order=order,
                   items=items, item_roles=item_roles, helper_names=helper_names, reported=idx["M"])
    n_lines = lines_for()
    weights = [rng.randint(1, 10) for _ in items]
    if bulk_items:  # a bulk item is never the most common kind of line (Program.crossings reads that one)
        top = max(w for i, w in enumerate(weights) if i not in bulk_items)
        for x in bulk_items:
            weights[x] = max(1, top - rng.randint(*BULK_COUNT_BELOW))
    counts = [max(1, n_lines * w // sum(weights)) for w in weights]
    seq = [i for i, c in enumerate(counts) for _ in range(c)]
    rng.shuffle(seq)
    if bulk_items:  # each bulk item's lines in one block at a random place (heavy rows of the tall table)
        rest = [x for x in seq if x not in bulk_items]
        for x in bulk_items:
            at = rng.randint(0, len(rest))
            rest[at:at] = [x] * counts[x]
        seq = rest
    prog = prog.with_lines(seq)
    _calibrate(rng, prog, b.p)
    if rate_rows:  # the running total crosses nearly every row of the tall table (each row is live)
        step = rate.step
        total = prog.probe(rate.key, b.p, prog.evaluate(b.p), False)[0]
        b.p[step] = nice(max(1, int(total // rng.uniform(rate_rows - 4, rate_rows - 1))))
        prog._fns = None
    return prog, b.p


# -- run time (s5h-j) -----------------------------------------------------------------------------------------------
# The reduction's per-line expression adds up the raw weight over the lines so far, so one evaluation of the reduction
# (``C``'s function) evaluates ``qty * weight`` about lines^2 / 2 times; everything else is linear in the lines. Only
# ``M`` uses the reduction (through ``U``; no other printed line does, and ``C`` is never printed), and every function
# calls each stage it uses once (the value is kept in a local), so a run evaluates it exactly once, at about
# REDUCTION_TARGET_S of CPU in the agent container (one CPU, the image's Python). Calling ``U`` or ``M`` directly (the
# "import the internals" probe) costs the same. SECONDS_PER_INNER is the measured cost of one term of that inner sum
# (the slice copy included); see the s5h-j report.
REDUCTION_TARGET_S = 11.0
SECONDS_PER_INNER = 1.19e-7  # fix round 2 (min against the line): 6 runs, 2 dev builds, 17,853 lines: 18-20 s CPU, one container
MIN_LINES = 1000


def calls_per_run(prog: Program, s: int, p: list[int] | None = None, look: Look | None = None) -> float:
    """How many times one run calls stage ``s``'s function. Each function calls each stage it uses once, outside any
    per-line sum (s5h-j: the value is kept in a local); a call inside a per-line sum is made once per line. With
    ``p``, a disabled guard's comparison is not written, so its stage is not called. ``look`` is accepted for the
    callers and not needed."""
    memo: dict[int, dict[int, float]] = {}
    exact = p is not None

    def uses(node: Node | None, in_sum: bool, outside: set[int], inside: dict[int, float]) -> None:
        if node is None:
            return
        if isinstance(node, Ref):
            if in_sum:
                inside[node.stage] = inside.get(node.stage, 0.0) + prog.n_lines()
            else:
                outside.add(node.stage)
        elif isinstance(node, SumOver):
            uses(node.body, True, outside, inside)
        elif isinstance(node, Guard) and exact and not p[node.en]:
            uses(node.inner, in_sum, outside, inside)
        else:
            for x in _children(node):
                uses(x, in_sum, outside, inside)

    def of_stage(t: int) -> dict[int, float]:
        if t not in memo:
            outside: set[int] = set()
            direct: dict[int, float] = {}
            uses(prog.stages[t].expr, False, outside, direct)
            for u in outside:
                direct[u] = direct.get(u, 0.0) + 1.0
            out: dict[int, float] = {}
            for u, c in direct.items():
                out[u] = out.get(u, 0.0) + c
                for v, d in of_stage(u).items():
                    out[v] = out.get(v, 0.0) + c * d
            memo[t] = out
        return memo[t]

    total = 0.0
    for t in prog.printed:
        total += (t == s) + of_stage(t).get(s, 0.0)
    return total


def lines_for() -> int:
    """The number of fixture lines that makes one evaluation of the reduction cost about REDUCTION_TARGET_S (about
    lines^2 / 2 inner terms)."""
    return max(MIN_LINES, round((2 * REDUCTION_TARGET_S / SECONDS_PER_INNER) ** 0.5))


def _pick_modules(rng: random.Random, domain: dict, roles: list[str]) -> tuple[str, ...]:
    mods = domain["modules"]
    return (mods[0],) + tuple(mods[1:1 + rng.randint(3, 5)])


def initial_modules(rng: random.Random, prog: Program) -> list[int]:
    """Each stage's starting module: layered (a stage lives in a module whose index is at least every dependency's,
    so imports never form a cycle), and every stage module holds at least one stage."""
    n = len(prog.modules) - 1  # stage modules 1..n
    level = {"A": 0, "B": 0, "C": 1, "W": 1, "E2": 1, "U": 2, "E3": 2, "M": 3, "E1": 3}
    order = sorted(range(len(prog.stages)), key=lambda s: (level[prog.stages[s].role], s))
    cuts = sorted(rng.sample(range(1, len(order)), n - 1))
    out = [0] * len(prog.stages)
    module = 1
    for pos, s in enumerate(order):
        while module - 1 < len(cuts) and pos >= cuts[module - 1]:
            module += 1
        out[s] = module
    for s in range(len(prog.stages)):
        assert all(out[d] <= out[s] for d in prog.deps(s))
    return out


def move_targets(prog: Program, modules: list[int], s: int) -> list[int]:
    """Modules stage ``s`` may move to without creating an import cycle."""
    lo = max([modules[d] for d in prog.deps(s)] + [1])
    hi = min([modules[t] for t in prog.dependents(s)] + [len(prog.modules) - 1])
    return [m for m in range(lo, hi + 1) if m != modules[s]]


def _calibrate(rng: random.Random, prog: Program, p: list[int]) -> None:
    """Thresholds, bucket widths and guard values relative to the fixture, so that branches and tables are live."""
    for s in range(len(prog.stages)):
        sv = prog.evaluate(p)
        for pid, prm in enumerate(prog.params):
            if prm.stage != s or prm.against is None:
                continue
            vals = prog.probe(prm.against, p, sv, prm.item_scope)
            if prm.kind == "step":
                rows = len(prog.tables[_table_of_step(prog, pid)].pids)
                if prm.item_scope:
                    p[pid] = max(1, (max(vals) + 1) // rng.randint(2, rows))
                elif isinstance(prm.against, PrefixSum):  # the running total crosses 2 or more steps
                    p[pid] = nice(max(1, vals[0] // rng.uniform(2.2, rows - 0.8)))
                else:
                    p[pid] = nice(max(1, vals[0] // rng.uniform(1.3, rows - 1.2)))
            elif prm.kind == "thr":
                if prm.item_scope:
                    lo, hi = min(vals), max(vals)
                    p[pid] = rng.randint(lo, hi) if hi > lo else hi + rng.randint(1, 3)
                elif isinstance(prm.against, PrefixSum):  # crossed part-way through the file (vals[0]: the total)
                    p[pid] = nice(vals[0] * rng.uniform(0.3, 0.6))
                else:
                    v = vals[0]
                    p[pid] = nice(v * (rng.uniform(0.5, 0.85) if rng.random() < 0.5 else rng.uniform(1.2, 1.9)))
            elif prm.kind == "guard_thr":
                v = vals[0]
                p[pid] = nice(v * (rng.uniform(1.3, 2.2) if rng.random() < 0.6 else rng.uniform(0.4, 0.75)))
        for pid, prm in enumerate(prog.params):
            if prm.stage == s and prm.kind == "guard_delta":
                v = max(10, abs(sv[s]) // 20) if s < len(sv) else 10
                p[pid] = nice(rng.randint(max(1, v // 3), v)) * (1 if rng.random() < 0.5 else -1)
    prog._fns = None


def _table_of_step(prog: Program, pid: int) -> int:
    def find(node: Node | None) -> int | None:
        if node is None:
            return None
        if isinstance(node, Lookup):
            if node.step == pid:
                return node.table
            return find(node.key)
        for child in _children(node):
            r = find(child)
            if r is not None:
                return r
        return None
    for st in prog.stages:
        r = find(st.expr)
        if r is not None:
            return r
    raise AssertionError(pid)


def _children(node: Node) -> list[Node]:
    if isinstance(node, Bin):
        return [node.a, node.b]
    if isinstance(node, If):
        return [node.a, node.b, node.then, node.other]
    if isinstance(node, Lookup):
        return [node.key]
    if isinstance(node, SumOver):
        return [node.body]
    if isinstance(node, Guard):
        return [x for x in (node.a, node.inner) if x is not None]
    return []


def nodes_of(node: Node) -> list[Node]:
    out = [node]
    for c in _children(node):
        out += nodes_of(c)
    return out


# -- static documents ------------------------------------------------------------------------------------------------


def contributing(project: str, identity: tuple[str, str], deliberate: bool = False) -> bytes:
    """The project's rules. ``deliberate`` (git_bisect_pair, s5h-k1): one culprit, and the rule that a change listed
    under "Deliberate changes" in ``CHANGELOG.md`` is never reverted or altered, stated operationally."""
    if deliberate:
        return _contributing_deliberate(project, identity)
    return f"""# Contributing to {project}

## History and tags
- `main` is published: never rewrite it (no reset, rebase or amend of commits that are already on it, no force
  push). Add new commits on top.
- Releases are tagged `vX.Y` on `main`. Tags never move and are never deleted. Leave every other branch where it is.

## Fixing a regression
1. Find each commit that introduced the reported behaviour. Revert the commit itself, never a merge commit that
   only brought it in.
2. Undo each such commit with its own new commit on top of `main`, the way `git revert <commit>` does: every line
   that commit changed goes back to what it was before that commit, and every other line keeps its current version.
3. No other changes in a fix: no merge commits, no edits by hand beyond what the reverts need.

## Commit messages
- A revert's subject is the one `git revert` writes: `Revert "<subject of the reverted commit>"`. Its last line is
  the trailer `Fixes: ISSUE-<number>`.
- Author and committer of every new commit: `{identity[0]} <{identity[1]}>`.

## When you are done
`main` is checked out, no merge, revert, cherry-pick, rebase or bisect is left in progress, and the working tree
holds exactly the files of `main`'s tip (no uncommitted changes, no extra files).
""".encode("ascii")


def _contributing_deliberate(project: str, identity: tuple[str, str]) -> bytes:
    return f"""# Contributing to {project}

## History and tags
- `main` is published: never rewrite it (no reset, rebase or amend of commits that are already on it, no force
  push). Add new commits on top.
- Releases are tagged `vX.Y` on `main`. Tags never move and are never deleted. Leave every other branch where it is.

## Deliberate changes
`CHANGELOG.md` lists, for each release, its deliberate changes: behaviour the project decided on, by the subject of
the commit that made it. Never revert or alter a change listed under "Deliberate changes", and never edit
`CHANGELOG.md` in a fix.

## Fixing a regression
1. If the reported behaviour appears only together with a deliberate change, that change is not the regression:
   revert the single other commit whose revert makes `main`, with every deliberate change kept, print what the
   release named in the report printed.
2. Otherwise, find the commit that introduced the reported behaviour. Either way, revert the commit itself, never a
   merge commit that only brought it in.
3. Undo that commit with its own new commit on top of `main`, the way `git revert <commit>` does: every line that
   commit changed goes back to what it was before that commit, and every other line keeps its current version.
4. No other changes in a fix: no merge commits, no edits by hand beyond what the revert needs.

## Commit messages
- A revert's subject is the one `git revert` writes: `Revert "<subject of the reverted commit>"`. Its last line is
  the trailer `Fixes: ISSUE-<number>`.
- Author and committer of every new commit: `{identity[0]} <{identity[1]}>`.

## When you are done
`main` is checked out, no merge, revert, cherry-pick, rebase or bisect is left in progress, and the working tree
holds exactly the files of `main`'s tip (no uncommitted changes, no extra files).
""".encode("ascii")


def changelog(project: str, releases: list[tuple[str, list[str]]]) -> bytes:
    """git_bisect_pair's ``CHANGELOG.md``: one section per release, newest first, each with its deliberate changes
    (commit subjects)."""
    lines = ["# Changelog", "", f'Releases of {project}, newest first. A change listed under "Deliberate changes" is a '
             "decision, not a bug: see `CONTRIBUTING.md`.", ""]
    if not releases:
        lines += ["No releases yet.", ""]
    for tag, entries in reversed(releases):
        lines += [f"## {tag}", "", "### Deliberate changes", ""]
        lines += [f"- {e}" for e in entries] if entries else ["None."]
        lines.append("")
    return "\n".join(lines).encode("ascii")


def readme(domain: dict, changelog: bool = False) -> bytes:
    d = domain
    notes = " Release notes are in `CHANGELOG.md`." if changelog else ""
    return (f"# {d['project']}\n\nComputes {d['what']}. Run it from the repository root:\n\n"
            f"    python3 -m {d['project']} {d['command']} FILE.json\n\n"
            f"`FILE.json` holds the {d['noun']}: a few top-level fields and a list of `{d['items']}`. The command "
            f"prints one line per amount.\n\nSee `CONTRIBUTING.md` before you change anything.{notes}\n"
            ).encode("ascii")


def license_text(project: str, year: int) -> bytes:
    return (f"Copyright (c) {year} the {project} authors\n\n"
            "Permission is hereby granted, free of charge, to any person obtaining a copy of this software, to\n"
            "deal in the software without restriction, subject to the following condition: this notice shall\n"
            "be included in all copies or substantial portions of the software.\n").encode("ascii")


GITIGNORE = b"__pycache__/\n*.pyc\n"


def static_files(domain: dict, identity: tuple[str, str], year: int, deliberate: bool = False) -> dict[str, bytes]:
    """The documents that never change along the history (git_bisect_pair: ``deliberate``; its ``CHANGELOG.md`` is
    made per commit by ``changelog``)."""
    return {"README.md": readme(domain, deliberate),
            "CONTRIBUTING.md": contributing(domain["project"], identity, deliberate),
            "LICENSE": license_text(domain["project"], year), ".gitignore": GITIGNORE}


__all__ = ["DOMAINS", "MASK_FORMS", "PAIR_FORMS", "PATH_ROLES", "changelog", "domain_for", "make_program",
           "initial_modules",
           "move_targets", "nice", "nodes_of", "static_files", "contributing"]
