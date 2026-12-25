"""Prices, the run's budget and the dry-run estimate (``docs/architecture.md``, "Evaluation (stage 5)"). Host only.

- **Prices** (``prices.json``): dollars per million tokens for ``input``, ``output``, ``cache_write`` (5-minute) and
  ``cache_read``, per model id, with the date they were checked. A model that is not in the table, or has a ``null``
  price, can't run or be estimated (``PriceError``).
- **Long-prompt tier** (optional, per model): ``"long_prompt": {"over_tokens": N, "input": ..., "output": ...,
  "cache_write": ..., "cache_read": ...}``. A call whose prompt (input + cache read + cache write tokens) is strictly
  over ``N`` is priced at these rates, every token of it; otherwise at the model's base rates. A malformed tier is a
  ``PriceError`` when the table is loaded. A model with no tier is priced exactly as before.
- **``BudgetLedger``** implements ``protocol.Ledger``: one per run, shared by every worker thread. Money is counted
  exactly (``fractions.Fraction``), so the cap is never passed by a rounding error. ``reserve`` raises ``BudgetStop``
  when spent + reserved + the call's worst case would pass the cap; reaching the cap exactly is allowed. After the
  first refusal the ledger is ``stopped``: every later ``reserve`` refuses too, and the runner starts no new episode.
- **``SpendLog``** keeps the ledger's money on disk (``spend.jsonl`` in the run folder), so a run that is killed can't
  forget it: a call's worst case is written and flushed before the call is made, its cost after it. A call with no
  cost on record counts in full.
- **The worst case of a call** is every input token at the higher of the input and cache-write prices (automatic
  caching may write the whole prompt, which costs 1.25 x input) plus every possible output token. For a tiered model
  the rates are the dearer of the two tiers, field by field, once the input estimate passes ``over_tokens / 1.3``
  (``TIER_MARGIN``). The Claude agent's reserve estimate is a byte count, already an upper bound on its tokens, so
  there the margin is extra safety; the 30% figure is the reason for it in the dry run (characters / 3), whose high
  side uses the same rule. A call that lands in the long tier must never have been reserved at the base rates.
- **``estimate``**: the dry run's cost range. It imports neither Docker nor the SDK.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import threading
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

from statebench.eval.protocol import BudgetStop, Usage

PRICES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prices.json")
PRICE_FIELDS = ("input", "output", "cache_write", "cache_read")
TIER_KEY = "long_prompt"
TIER_FIELDS = ("over_tokens", *PRICE_FIELDS)
# A character-based estimate may count this many times fewer tokens than the model's tokenizer (Haiku 5.5 counts about
# 30% more), so the reserve and the dry run's high side switch to the long tier this much early. (The agent's reserve
# estimate counts bytes, an upper bound already; the margin is extra safety there.)
TIER_MARGIN = Fraction(13, 10)
MILLION = 1_000_000


class PriceError(ValueError):
    """A model with no usable price: not in the table, or a price is ``null`` (unverified), or a malformed tier."""


@dataclass(frozen=True)
class Rates:
    """One tier's dollars per million tokens, kept exact."""

    input: Fraction
    output: Fraction
    cache_write: Fraction
    cache_read: Fraction

    def cost(self, usage: Usage) -> Fraction:
        return (self.input * usage.input_tokens + self.output * usage.output_tokens
                + self.cache_write * usage.cache_write_tokens + self.cache_read * usage.cache_read_tokens) / MILLION

    def dearer(self, other: Rates) -> Rates:
        return Rates(*(max(getattr(self, f), getattr(other, f)) for f in PRICE_FIELDS))


@dataclass(frozen=True)
class LongPrompt:
    """The long-prompt tier: ``rates`` apply to a call whose prompt is strictly over ``over_tokens``."""

    over_tokens: int
    rates: Rates


def prompt_tokens(usage: Usage) -> int:
    """A call's prompt length, which picks its tier: input + cache read + cache write tokens."""
    return usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens


@dataclass(frozen=True)
class ModelPrice:
    """Dollars per million tokens, kept exact: the base rates (the flat fields) and an optional long-prompt tier."""

    model: str
    input: Fraction
    output: Fraction
    cache_write: Fraction
    cache_read: Fraction
    long_prompt: LongPrompt | None = None

    @property
    def base(self) -> Rates:
        return Rates(self.input, self.output, self.cache_write, self.cache_read)

    def rates_for(self, prompt: int, *, cautious: bool = False) -> Rates:
        """The rates of a call with a ``prompt``-token prompt. ``cautious``: ``prompt`` is an estimate that may be up
        to ``TIER_MARGIN`` times too low, so past ``over_tokens / TIER_MARGIN`` use the dearer of the two tiers."""
        tier = self.long_prompt
        if tier is None:
            return self.base
        if cautious:
            return self.base.dearer(tier.rates) if prompt * TIER_MARGIN > tier.over_tokens else self.base
        return tier.rates if prompt > tier.over_tokens else self.base

    def cost(self, usage: Usage) -> Fraction:
        """The dollars of one call's ``usage``, at the tier of its own prompt length.

        A usage that adds up several calls (``calls > 1``) whose total prompt is over the threshold can't be split
        into tiers; for a tiered model it is priced as an upper bound, every token at the dearer of the two tiers. (An
        episode line uses the agent's own ``cost_usd()``, the sum of its settled calls, when the agent has one.)"""
        prompt = prompt_tokens(usage)
        tier = self.long_prompt
        if tier is not None and usage.calls > 1 and prompt > tier.over_tokens:
            return self.base.dearer(tier.rates).cost(usage)
        return self.rates_for(prompt).cost(usage)

    def cautious_cost(self, usage: Usage) -> Fraction:
        """The dollars of one call whose ``usage`` is an estimate: the tier is picked with ``TIER_MARGIN``."""
        return self.rates_for(prompt_tokens(usage), cautious=True).cost(usage)

    def worst_case(self, input_tokens: int, max_output_tokens: int) -> Fraction:
        r = self.rates_for(input_tokens, cautious=True)
        return (max(r.input, r.cache_write) * input_tokens + r.output * max_output_tokens) / MILLION


class Prices:
    """The price table. ``get(model)`` raises ``PriceError`` for an unknown model or a ``null`` price."""

    def __init__(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
            raise ValueError("a price table needs a 'models' object")
        self.checked = str(data.get("checked", ""))
        self.source = str(data.get("source", ""))
        self.models: dict[str, dict[str, Any]] = data["models"]
        self._tiers: dict[str, LongPrompt] = {}
        for model, row in self.models.items():  # a malformed tier fails here, at load, never mid-run
            if isinstance(row, dict) and row.get(TIER_KEY) is not None:
                self._tiers[model] = _parse_tier(model, row[TIER_KEY])

    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None) -> Prices:
        with open(path or PRICES_PATH, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def get(self, model: str) -> ModelPrice:
        row = self.models.get(model)
        if not isinstance(row, dict):
            raise PriceError(f"model {model!r} is not in the price table ({', '.join(sorted(self.models))})")
        missing = [f for f in PRICE_FIELDS if row.get(f) is None]
        if missing:
            raise PriceError(f"model {model!r} has no verified price for {', '.join(missing)} (checked "
                             f"{self.checked}); it can't run until the price table is filled in")
        values = {f: _price(model, f, row[f]) for f in PRICE_FIELDS}
        return ModelPrice(model, **values, long_prompt=self._tiers.get(model))

    def describe(self, model: str) -> str:
        """The model's prices in words (both tiers for a tiered model), for the dry run's assumptions."""
        p = self.models[model]
        base = (f"input {p['input']}, output {p['output']}, cache write {p['cache_write']}, cache read "
                f"{p['cache_read']}")
        head = f"prices for {model} ($ per million tokens, checked {self.checked})"
        tier = p.get(TIER_KEY)
        if tier is None:
            return f"{head}: {base}"
        n = tier["over_tokens"]
        return (f"{head}: prompts up to {n:,} tokens: {base}; prompts over {n:,} tokens: input {tier['input']}, "
                f"output {tier['output']}, cache write {tier['cache_write']}, cache read {tier['cache_read']} "
                f"(prompt = input + cache read + cache write tokens; each call is priced on its own tier)")

    def cost_usd(self, model: str | None, usage: Usage) -> float:
        """The dollars of ``usage`` (0.0 for a scripted agent: ``model`` is None)."""
        if model is None:
            return 0.0
        return float(self.get(model).cost(usage))


def _price(model: str, field: str, v: Any) -> Fraction:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise PriceError(f"model {model!r}: price {field} must be a non-negative number, got {v!r}")
    return Fraction(str(v))  # the decimal as written, not the binary float


def _parse_tier(model: str, tier: Any) -> LongPrompt:
    where = f"model {model!r}: {TIER_KEY}"
    if not isinstance(tier, dict):
        raise PriceError(f"{where} must be an object with {', '.join(TIER_FIELDS)}, got {tier!r}")
    if set(tier) != set(TIER_FIELDS):
        missing, extra = sorted(set(TIER_FIELDS) - set(tier)), sorted(set(tier) - set(TIER_FIELDS))
        raise PriceError(f"{where} needs exactly {', '.join(TIER_FIELDS)}"
                         + (f"; missing {', '.join(missing)}" if missing else "")
                         + (f"; unknown {', '.join(extra)}" if extra else ""))
    n = tier["over_tokens"]
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise PriceError(f"{where}.over_tokens must be a positive integer, got {n!r}")
    rates = Rates(*(_price(model, f"{TIER_KEY}.{f}", tier[f]) for f in PRICE_FIELDS))  # null is malformed here
    return LongPrompt(n, rates)


class SpendLogError(ValueError):
    """The spend log holds something this module did not write: the money already spent is not known."""


def _dollars(amount: Fraction) -> str:
    """Prices are decimals per million tokens, so an amount is a short exact decimal."""
    return format(Decimal(amount.numerator) / Decimal(amount.denominator), "f")


class SpendLog:
    """The append-only record of a run's money: one JSON line each for the opening amount (what the folder's older
    records hold), a reservation before its call and the cost after it. Every line is on disk before the method
    returns. The caller holds the run folder's lock; the ledger's own lock orders the lines."""

    def __init__(self, path: str | os.PathLike[str], opening: Fraction = Fraction(0)) -> None:
        """Go on with the log at ``path``, or start it with ``opening``, the dollars spent before there was a log."""
        self.path = os.fspath(path)
        spent, self._next, end = self._read(self.path)
        if spent is None:
            spent = opening
        if os.path.exists(self.path) and os.path.getsize(self.path) != end:
            with open(self.path, "r+b") as fh:  # the process died while writing the last line
                fh.truncate(end)
        if end == 0:
            self._write({"op": "opening", "usd": _dollars(opening)})
        self.prior = spent

    @classmethod
    def spent(cls, path: str | os.PathLike[str]) -> Fraction | None:
        """The dollars on record: the opening amount, every settled cost, and in full every reservation that was never
        settled. None: there is no log yet."""
        return cls._read(os.fspath(path))[0]

    @staticmethod
    def _read(path: str) -> tuple[Fraction | None, int, int]:
        """(dollars or None, the next free call number, bytes of complete lines). A last line that was cut short is
        left out: an unfinished reservation's call was never made, an unfinished cost leaves its reservation open."""
        if not os.path.exists(path):
            return None, 0, 0
        with open(path, "rb") as fh:
            data = fh.read()
        end = data.rfind(b"\n") + 1
        total: Fraction | None = None
        open_calls: dict[int, Fraction] = {}
        n = 0
        for number, raw in enumerate(data[:end].splitlines(), 1):
            try:
                row = json.loads(raw)
                op, usd = row["op"], Fraction(row["usd"])
                if usd < 0 or (op == "opening") != (number == 1):
                    raise ValueError
                if op == "opening":
                    total = usd
                elif op == "reserve" and row["call"] == n:
                    open_calls[n] = usd
                    n += 1
                elif op == "settle":
                    del open_calls[row["call"]]
                    total += usd
                else:
                    raise ValueError
            except (ValueError, KeyError, TypeError, ZeroDivisionError):
                raise SpendLogError(f"{os.path.basename(path)} line {number} is damaged, so the money already spent "
                                    "is not known") from None
        return (None if total is None else total + sum(open_calls.values())), n, end

    def _write(self, row: dict[str, Any]) -> None:
        with open(self.path, "ab", buffering=0) as fh:
            start = fh.seek(0, os.SEEK_END)
            line = json.dumps(row).encode("ascii") + b"\n"
            try:
                if fh.write(line) != len(line):
                    raise OSError(f"could not write all of {os.path.basename(self.path)}")
                os.fsync(fh.fileno())
            except OSError:
                with contextlib.suppress(OSError):
                    fh.truncate(start)  # half a line must not run into the next one
                raise

    def reserve(self, usd: Fraction) -> int:
        call = self._next
        self._write({"op": "reserve", "call": call, "usd": _dollars(usd)})
        self._next += 1
        return call

    def settle(self, call: int, usd: Fraction) -> None:
        self._write({"op": "settle", "call": call, "usd": _dollars(usd)})


class BudgetLedger:
    """The run's hard dollar cap (``protocol.Ledger``). Thread-safe."""

    def __init__(self, cap_usd: float, prices: Prices, *, prior_spent_usd: float = 0.0,
                 log: SpendLog | None = None) -> None:
        """``prior_spent_usd``: what earlier invocations of the same run already spent (resume); it counts against
        the cap. ``log`` records every reservation and cost, and brings its own prior spend instead."""
        if isinstance(cap_usd, bool) or not isinstance(cap_usd, (int, float)) or not math.isfinite(cap_usd) \
                or cap_usd <= 0:
            raise ValueError(f"the budget must be a positive number of dollars, got {cap_usd!r}")
        self.cap = Fraction(str(cap_usd))
        self.prices = prices
        self._lock = threading.Lock()
        if not math.isfinite(prior_spent_usd) or prior_spent_usd < 0:
            raise ValueError(f"prior spend must be a non-negative number, got {prior_spent_usd!r}")
        self._log = log
        self._spent = log.prior if log is not None else Fraction(str(float(prior_spent_usd)))
        self.prior_spent_usd = float(self._spent)
        self._reserved = Fraction(0)
        self._stopped = False
        self._calls = 0
        self._usage: dict[str, Usage] = {}
        # open reservations: the float handed out -> exact amounts, each with its number in the log
        self._open: dict[float, list[tuple[Fraction, int | None]]] = {}

    def reserve(self, model: str, input_tokens: int, max_output_tokens: int) -> float:
        for name, n in (("input_tokens", input_tokens), ("max_output_tokens", max_output_tokens)):
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise ValueError(f"{name} must be a non-negative int, got {n!r}")
        amount = self.prices.get(model).worst_case(input_tokens, max_output_tokens)  # PriceError for a null price
        with self._lock:
            if self._stopped:
                raise BudgetStop("the run's budget is exhausted; no more calls")
            if self._spent + self._reserved + amount > self.cap:
                self._stopped = True
                raise BudgetStop(f"the next call could cost up to ${float(amount):.4f}; spent "
                                 f"${float(self._spent):.4f} + reserved ${float(self._reserved):.4f} of the "
                                 f"${float(self.cap):.2f} budget")
            call = self._log.reserve(amount) if self._log is not None else None  # on disk before the call is made
            self._reserved += amount
            handle = float(amount)
            # The caller gets a float back; settle() looks the exact amount up by it, so nothing is lost to rounding.
            self._open.setdefault(handle, []).append((amount, call))
            return handle

    def settle(self, reserved: float, model: str, usage: Usage) -> float:
        cost = self.prices.get(model).cost(usage)
        with self._lock:
            pending = self._open.get(reserved)
            if not pending:
                raise ValueError(f"settle() of {reserved!r}, which is not an open reservation")
            amount, call = pending.pop()
            if not pending:
                del self._open[reserved]
            self._reserved -= amount
            self._spent += cost
            self._calls += 1
            self._usage[model] = self._usage.get(model, Usage()) + usage
            if self._log is not None:
                self._log.settle(call, cost)
        return float(cost)

    @property
    def stopped(self) -> bool:
        with self._lock:
            return self._stopped

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return float(self._spent)

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return float(self._reserved)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"cap_usd": float(self.cap), "spent_usd": float(self._spent), "prior_spent_usd": self.prior_spent_usd,
                    "reserved_usd": float(self._reserved),
                    "calls": self._calls, "stopped": self._stopped,
                    "usage": {m: u.to_dict() for m, u in sorted(self._usage.items())}}


# -- the dry-run estimate -------------------------------------------------------------------------------------------
CHARS_PER_TOKEN = 3
TOKENS_PER_PREVIOUS_STEP = 1_500
LOW_STEPS = 10
LOW_CACHED_SHARE = Fraction(9, 10)
LOW_OUTPUT_PER_CALL = 500
HIGH_OUTPUT_PER_CALL = 2_000
ASSUMED_SYSTEM_TOOLS_CHARS = 2_000  # used only when the Claude agent module can't tell us
LIMITS_LINE_CHARS = 120  # the limits line the agent adds to the prompt


@dataclass(frozen=True)
class Case:
    """One side of the range (all episodes together)."""

    calls: int
    input_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    output_tokens: int
    usd: float

    def to_dict(self) -> dict[str, Any]:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "cache_write_tokens": self.cache_write_tokens,
                "cache_read_tokens": self.cache_read_tokens, "output_tokens": self.output_tokens,
                "usd": round(self.usd, 4)}


@dataclass(frozen=True)
class Estimate:
    model: str
    episodes: int
    low: Case
    high: Case
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "episodes": self.episodes, "low": self.low.to_dict(),
                "high": self.high.to_dict(), "assumptions": list(self.assumptions)}


def system_tools_chars() -> tuple[int, str]:
    """Characters of the Claude agent's system prompt and tool definitions, read from its module (which never
    imports the SDK at load time), or an assumed figure if the module isn't there."""
    try:
        from statebench.eval import claude_agent  # noqa: PLC0415 - optional, read-only use
    except Exception as exc:  # noqa: BLE001 - any failure means "not available"; the figure is then assumed
        return ASSUMED_SYSTEM_TOOLS_CHARS, f"assumed (the Claude agent module did not load: {type(exc).__name__})"
    try:
        chars = len(claude_agent.SYSTEM) + len(json.dumps(claude_agent.TOOLS))
    except Exception as exc:  # noqa: BLE001
        return ASSUMED_SYSTEM_TOOLS_CHARS, f"assumed (no usable SYSTEM / TOOLS in the Claude agent: {type(exc).__name__})"
    return chars, "measured from the Claude agent's system prompt and tools"


def estimate(model: str, prices: Prices, episodes: list[tuple[int, int]], *, system_tools: int,
             system_tools_note: str = "") -> Estimate:
    """The cost range of ``episodes``: one ``(prompt characters, max_steps)`` pair per episode.

    Context of call ``i`` (0-based): ``ceil((prompt + limits line + system + tools) / 3)`` tokens plus 1,500 tokens per
    previous step. Low: ``min(10, max_steps)`` calls; the first call writes the whole context to the cache, every later
    call reads 90% of its input from the cache and writes the other 10%; 500 output tokens per call. High:
    ``max_steps`` calls, no cache hits (every input token written to the cache), 2,000 output tokens per call (``max_tokens`` itself is never assumed).
    For a tiered model each assumed call is priced on its own tier: exactly in the low case, with ``TIER_MARGIN`` in
    the high case (``ModelPrice.cautious_cost``).
    """
    price = prices.get(model)
    lo = {"calls": 0, "input": 0, "write": 0, "read": 0, "output": 0, "usd": Fraction(0)}
    hi = dict(lo)
    for prompt_chars, max_steps in episodes:
        base = math.ceil((prompt_chars + LIMITS_LINE_CHARS + system_tools) / CHARS_PER_TOKEN)
        # low
        n = min(LOW_STEPS, max_steps)
        for i in range(n):
            ctx = base + TOKENS_PER_PREVIOUS_STEP * i
            if i == 0:
                write, read = ctx, 0
            else:
                read = int(ctx * LOW_CACHED_SHARE)
                write = ctx - read
            u = Usage(calls=1, cache_write_tokens=write, cache_read_tokens=read, output_tokens=LOW_OUTPUT_PER_CALL)
            lo["calls"] += 1
            lo["write"] += write
            lo["read"] += read
            lo["output"] += LOW_OUTPUT_PER_CALL
            lo["usd"] += price.cost(u)
        # high
        for i in range(max_steps):
            ctx = base + TOKENS_PER_PREVIOUS_STEP * i
            # no cache hits, and the agent always asks for caching: every input token is written to the cache
            u = Usage(calls=1, cache_write_tokens=ctx, output_tokens=HIGH_OUTPUT_PER_CALL)
            hi["calls"] += 1
            hi["write"] += ctx
            hi["output"] += HIGH_OUTPUT_PER_CALL
            hi["usd"] += price.cautious_cost(u)  # = cost(u) for a model with no tier

    def case(d: dict[str, Any]) -> Case:
        return Case(d["calls"], d["input"], d["write"], d["read"], d["output"], float(d["usd"]))

    tier_note: tuple[str, ...] = ()
    if price.long_prompt is not None:
        n = price.long_prompt.over_tokens
        early = n * 10 // 13 + 1  # the smallest estimate e with e x 1.3 > n
        tier_note = (f"tiers: each low call is priced on the tier of its own estimated context; a high call is "
                     f"priced at the dearer tier from {early:,} estimated tokens up (the {n:,}-token threshold / "
                     f"{float(TIER_MARGIN):g}, since the model's tokenizer may count that many more tokens)",)
    assumptions = (
        prices.describe(model),
        *tier_note,
        f"context per call: (prompt + {LIMITS_LINE_CHARS}-character limits line + system and tools) / "
        f"{CHARS_PER_TOKEN} characters per token, plus {TOKENS_PER_PREVIOUS_STEP:,} tokens per previous step",
        f"system prompt and tools: {system_tools:,} characters, {system_tools_note or 'given'}",
        f"low: {LOW_STEPS} steps per episode (fewer if max_steps is lower); the first call writes the cache, later "
        f"calls read {int(LOW_CACHED_SHARE * 100)}% of their input from it; {LOW_OUTPUT_PER_CALL} output tokens per "
        f"call",
        f"high: max_steps calls per episode, no cache hits: every input token is written to the cache (1.25 x "
        f"input), {HIGH_OUTPUT_PER_CALL:,} output tokens per call",
        "one model call per step; retries, 'continue' prompts and invalid tool calls are not counted",
    )
    return Estimate(model, len(episodes), case(lo), case(hi), assumptions)
