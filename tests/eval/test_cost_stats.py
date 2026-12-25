"""Prices, the budget ledger, the dry-run estimate and the statistics, against hand-computed values."""

import math
import threading
from fractions import Fraction

import pytest

from statebench.eval import stats
from statebench.eval.cost import BudgetLedger, PriceError, Prices, SpendLog, SpendLogError, estimate
from statebench.eval.protocol import BudgetStop, Usage
from tests.eval._fakes import TEST_MODEL, fake_prices


# -- prices ---------------------------------------------------------------------------------------------------------
def test_the_price_table_holds_the_briefed_prices():
    p = Prices.load()
    assert p.checked == "2026-12-16"
    opus, sonnet = p.get("claude-opus-5-5"), p.get("claude-sonnet-5-5")
    assert (float(opus.input), float(opus.output), float(opus.cache_write), float(opus.cache_read)) == (4, 20, 5, 0.2)
    assert (float(sonnet.input), float(sonnet.output), float(sonnet.cache_write), float(sonnet.cache_read)) == \
        (2, 10, 2.5, 0.1)
    for m in ("claude-opus-5-5", "claude-sonnet-5-5"):  # cache write (5 min) = 1.25 x input
        assert p.get(m).cache_write == p.get(m).input * 5 / 4


def test_an_unknown_model_or_a_null_price_refuses():
    with pytest.raises(PriceError, match="cache_read"):
        fake_prices().get("m-null")  # the shipped table has no null price any more (Haiku is priced)
    p = Prices.load()
    with pytest.raises(PriceError, match="not in the price table"):
        p.get("claude-unknown")


def test_cost_of_usage():
    p = Prices.load()
    u = Usage(calls=2, input_tokens=1_000_000, output_tokens=100_000, cache_write_tokens=200_000,
              cache_read_tokens=500_000)
    # 4 + 20 * 0.1 + 5 * 0.2 + 0.2 * 0.5
    assert p.cost_usd("claude-opus-5-5", u) == pytest.approx(7.1)
    assert p.cost_usd(None, u) == 0.0


# -- the ledger -----------------------------------------------------------------------------------------------------
def _ledger(cap):
    # $1 per million tokens of every kind: reserve(m, n, 0) costs n / 1e6 dollars
    return BudgetLedger(cap, fake_prices())


def test_reserve_refuses_exactly_past_the_cap():
    led = _ledger(1.0)
    assert led.reserve(TEST_MODEL, 750_000, 0) == 0.75
    assert led.reserve(TEST_MODEL, 250_000, 0) == 0.25  # reaching the cap exactly is allowed
    with pytest.raises(BudgetStop):
        led.reserve(TEST_MODEL, 1, 0)  # one millionth of a dollar more is refused
    assert led.stopped


def test_after_a_refusal_every_reserve_refuses():
    led = _ledger(1.0)
    with pytest.raises(BudgetStop):
        led.reserve(TEST_MODEL, 2_000_000, 0)
    with pytest.raises(BudgetStop):
        led.reserve(TEST_MODEL, 1, 0)  # would fit, but the run is stopping


def test_settle_releases_the_reservation_and_records_the_real_cost():
    led = _ledger(1.0)
    r = led.reserve(TEST_MODEL, 1_000_000, 0)
    assert led.reserved_usd == 1.0
    cost = led.settle(r, TEST_MODEL, Usage(calls=1, input_tokens=60_000, output_tokens=40_000))
    assert cost == pytest.approx(0.1) and led.reserved_usd == 0 and led.spent_usd == pytest.approx(0.1)
    assert led.reserve(TEST_MODEL, 900_000, 0) == 0.9  # the released money can be reserved again
    snap = led.snapshot()
    assert snap["calls"] == 1 and snap["usage"][TEST_MODEL]["input_tokens"] == 60_000


def test_the_worst_case_counts_input_at_the_cache_write_price():
    led = BudgetLedger(100.0, Prices.load())
    # opus: 1M input at max(4, 5) = 5 dollars, plus 100k output at 20 = 2 dollars
    assert led.reserve("claude-opus-5-5", 1_000_000, 100_000) == pytest.approx(7.0)


def test_a_null_price_refuses_to_reserve():
    led = BudgetLedger(100.0, fake_prices())
    with pytest.raises(PriceError):
        led.reserve("m-null", 10, 10)


def test_the_ledger_is_thread_safe():
    led = _ledger(10.0)
    ok = []
    stops = []
    barrier = threading.Barrier(40)

    def worker():
        barrier.wait()
        for _ in range(15):
            try:
                ok.append(led.reserve(TEST_MODEL, 25_000, 0))  # $0.025 each: exactly 400 of 600 fit
            except BudgetStop:
                stops.append(1)

    threads = [threading.Thread(target=worker) for _ in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ok) == 400 and len(stops) == 200 and led.reserved_usd == 10.0
    with pytest.raises(BudgetStop):
        led.reserve(TEST_MODEL, 1, 0)


def test_settling_from_many_threads_adds_up_exactly():
    led = _ledger(1000.0)
    barrier = threading.Barrier(32)

    def worker():
        barrier.wait()
        for _ in range(200):
            r = led.reserve(TEST_MODEL, 3, 7)
            led.settle(r, TEST_MODEL, Usage(calls=1, input_tokens=1, output_tokens=2))

    threads = [threading.Thread(target=worker) for _ in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    snap = led.snapshot()
    assert snap["calls"] == 6400 and snap["reserved_usd"] == 0
    assert snap["spent_usd"] == 6400 * 3 / 1_000_000
    assert snap["usage"][TEST_MODEL] == {"calls": 6400, "input_tokens": 6400, "output_tokens": 12800,
                                         "cache_write_tokens": 0, "cache_read_tokens": 0}


def test_a_budget_must_be_positive():
    for bad in (0, -1, float("nan"), True):
        with pytest.raises(ValueError):
            BudgetLedger(bad, fake_prices())


# -- the dry-run estimate -------------------------------------------------------------------------------------------
def test_estimate_on_a_fixed_example():
    p = Prices({"checked": "x", "models": {"m": {"input": 4, "output": 20, "cache_write": 5, "cache_read": 0.2}}})
    # base context: ceil((880 + 120 + 1000) / 3) = 667 tokens; max_steps 12
    est = estimate("m", p, [(880, 12)], system_tools=1000)
    lo, hi = est.low, est.high
    # low: 10 calls; call i has 667 + 1500 i tokens. Call 0 writes 667. Calls 1..9 read floor(0.9 x context):
    # 1950 + 3300 + 4650 + 6000 + 7350 + 8700 + 10050 + 11400 + 12750 = 66150, and write the rest:
    # (9 x 667 + 1500 x 45) - 66150 = 7353.
    assert (lo.calls, lo.input_tokens, lo.cache_read_tokens, lo.cache_write_tokens, lo.output_tokens) == \
        (10, 0, 66150, 667 + 7353, 5000)
    assert lo.usd == pytest.approx(8020 * 5e-6 + 66150 * 0.2e-6 + 5000 * 20e-6)  # 0.15333
    # high: 12 calls, no cache hits: 12 x 667 + 1500 x 66 = 107004 input tokens, all written to the cache at the
    # cache-write price (a true upper bound), 2000 output tokens a call
    assert (hi.calls, hi.input_tokens, hi.cache_read_tokens, hi.cache_write_tokens, hi.output_tokens) == \
        (12, 0, 0, 107004, 24000)
    assert hi.usd == pytest.approx(107004 * 5e-6 + 24000 * 20e-6)  # 1.01502
    assert any("2,000 output tokens" in a for a in est.assumptions)


def test_estimate_scales_with_episodes_and_low_steps_follow_max_steps():
    p = Prices({"checked": "x", "models": {"m": {"input": 1, "output": 1, "cache_write": 1, "cache_read": 1}}})
    one = estimate("m", p, [(300, 5)], system_tools=0)
    three = estimate("m", p, [(300, 5)] * 3, system_tools=0)
    assert one.low.calls == 5 and one.high.calls == 5  # max_steps below 10
    assert three.high.usd == pytest.approx(3 * one.high.usd) and three.episodes == 3


def test_estimate_refuses_a_null_price():
    with pytest.raises(PriceError):
        estimate("m-null", fake_prices(), [(100, 10)], system_tools=0)


# -- statistics -----------------------------------------------------------------------------------------------------
def test_wilson_hand_values():
    z2 = stats.Z95 ** 2
    lo, hi = stats.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx((z2 / 10) / (1 + z2 / 10))  # 0.2775
    assert hi == pytest.approx(0.27753, abs=1e-5)
    lo, hi = stats.wilson(10, 10)
    assert hi == 1.0 and lo == pytest.approx(1 - 0.27753, abs=1e-5)
    lo, hi = stats.wilson(5, 10)
    assert (lo, hi) == (pytest.approx(0.23659, abs=1e-5), pytest.approx(0.76341, abs=1e-5))
    assert stats.wilson(0, 0) is None
    with pytest.raises(ValueError):
        stats.wilson(3, 2)


def test_pass_at_k_and_pass_hat_k_small_cases():
    # n=3, c=1: pass@2 = 1 - C(2,2)/C(3,2) = 2/3; pass^2 = C(1,2)/C(3,2) = 0
    assert stats.pass_at_k(3, 1, 2) == pytest.approx(2 / 3)
    assert stats.pass_hat_k(3, 1, 2) == 0
    # n=3, c=2: pass^2 = C(2,2)/C(3,2) = 1/3; pass@2 = 1 (only one failure, two draws)
    assert stats.pass_hat_k(3, 2, 2) == pytest.approx(1 / 3)
    assert stats.pass_at_k(3, 2, 2) == 1.0
    # n=4, c=2: pass@2 = 1 - 1/6, pass^2 = 1/6; k=1 is the plain rate
    assert stats.pass_at_k(4, 2, 2) == pytest.approx(5 / 6)
    assert stats.pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)
    assert stats.pass_at_k(4, 2, 1) == stats.pass_hat_k(4, 2, 1) == 0.5
    with pytest.raises(ValueError):
        stats.pass_at_k(2, 1, 3)
    # averaged over seeds, skipping seeds with fewer than k attempts
    v, used = stats.averaged([(3, 1), (3, 2), (1, 1)], 2, stats.pass_at_k)
    assert used == 2 and v == pytest.approx((2 / 3 + 1) / 2)


def test_bootstrap_is_reproducible_and_sane():
    rates = [0.0, 1 / 3, 1.0, 2 / 3, 1.0, 0.0, 1.0]
    a = stats.seed_bootstrap(rates)
    assert a == stats.seed_bootstrap(rates)  # fixed rng seed
    mean = sum(rates) / len(rates)
    assert 0 <= a[0] < mean < a[1] <= 1
    assert stats.seed_bootstrap([1.0, 1.0, 1.0]) == (1.0, 1.0)
    assert stats.seed_bootstrap([]) is None


def test_noise_flip_rate_and_spread():
    out = {"a": [True, True, True], "b": [True, False, True], "c": [False, False, None], "d": [None, True, None]}
    n = stats.noise(out)
    assert n["seeds_judged"] == 3 and n["flipped_seeds"] == 1 and n["flip_rate"] == pytest.approx(1 / 3)
    # repeat 0: a, b pass, c fails -> 2/3; repeat 1: a, d pass, b, c fail -> 1/2; repeat 2: a, b -> 1
    assert n["repeat_pass_rates"] == [pytest.approx(2 / 3), 0.5, 1.0]
    assert n["spread"]["range"] == pytest.approx(0.5) and n["spread"]["min"] == 0.5
    assert n["spread"]["stdev"] == pytest.approx(math.sqrt(((2 / 3 - 13 / 18) ** 2 + (0.5 - 13 / 18) ** 2
                                                            + (1 - 13 / 18) ** 2) / 2))
    assert stats.noise({"a": [True, True], "b": [False, False]})["flip_rate"] == 0


def test_summary_counts_only_scored_episodes():
    def ln(seed, attempt, scored, reward, cat):
        return {"task": "t", "seed": seed, "attempt": attempt, "scored": scored, "reward": reward, "category": cat,
                "steps": 2, "env_s": 1.0, "agent_s": 0.5, "usage": {"calls": 1}, "cost_usd": 0.01}

    lines = [ln(0, 0, True, 1.0, "pass"), ln(1, 0, True, 0.0, "check:x"), ln(2, 0, False, None, "harness_error")]
    s = stats.summarize(lines, 1)["overall"]
    assert (s["episodes"], s["scored"], s["unscored"], s["passes"]) == (3, 2, 1, 1)
    assert s["pass_rate"] == 0.5 and s["interval_95"] == list(stats.wilson(1, 2))
    assert s["categories"] == {"check:x": 1, "harness_error": 1, "pass": 1}
    assert s["cost_usd"] == pytest.approx(0.03) and s["usage"] == {"calls": 3}
    # attempts > 1: the mean per-seed rate with a seed bootstrap
    lines = [ln(0, 0, True, 1.0, "pass"), ln(0, 1, True, 0.0, "check:x"), ln(1, 0, True, 1.0, "pass"),
             ln(1, 1, True, 1.0, "pass")]
    s = stats.summarize(lines, 2)["overall"]
    assert s["pass_rate"] == pytest.approx(0.75) and s["interval_95"] == list(stats.seed_bootstrap([0.5, 1.0]))
    assert s["pass_at_k"]["2"]["value"] == 1.0 and s["pass_hat_k"]["2"]["value"] == pytest.approx(0.5)


def test_a_call_that_writes_its_whole_input_to_cache_never_exceeds_its_reservation():
    p = Prices.load()
    for model in ("claude-opus-5-5", "claude-sonnet-5-5"):
        led = BudgetLedger(100.0, p)
        r = led.reserve(model, 123_457, 16_000)
        worst = Usage(calls=1, cache_write_tokens=123_457, output_tokens=16_000)
        assert led.settle(r, model, worst) <= r
        # any split of the same input between kinds costs no more
        for split in (Usage(calls=1, input_tokens=123_457, output_tokens=16_000),
                      Usage(calls=1, input_tokens=3, cache_write_tokens=100_000, cache_read_tokens=23_454,
                            output_tokens=16_000)):
            r = led.reserve(model, 123_457, 16_000)
            assert led.settle(r, model, split) <= r


def test_settle_of_an_unknown_reservation_is_refused():
    led = _ledger(1.0)
    with pytest.raises(ValueError, match="not an open reservation"):
        led.settle(0.5, TEST_MODEL, Usage())


def test_prior_spend_counts_against_the_cap():
    led = BudgetLedger(1.0, fake_prices(), prior_spent_usd=0.75)
    assert led.reserve(TEST_MODEL, 250_000, 0) == 0.25
    with pytest.raises(BudgetStop):
        led.reserve(TEST_MODEL, 1, 0)


# -- the spend log --------------------------------------------------------------------------------------------------
def _spend(tmp_path, cap=1.0, opening=Fraction(0)):
    log = SpendLog(tmp_path / "spend.jsonl", opening)
    return BudgetLedger(cap, fake_prices(), log=log)


def test_the_spend_log_counts_settled_costs_and_open_reservations(tmp_path):
    path = tmp_path / "spend.jsonl"
    assert SpendLog.spent(path) is None
    led = _spend(tmp_path, opening=Fraction("0.05"))
    a = led.reserve(TEST_MODEL, 1000, 100)
    assert SpendLog.spent(path) == Fraction("0.0511")  # on disk before the call is made
    led.reserve(TEST_MODEL, 1000, 100)  # never settled
    led.settle(a, TEST_MODEL, Usage(1, 10, 5))
    assert SpendLog.spent(path) == Fraction("0.05") + Fraction("0.0011") + Fraction("0.000015")
    again = _spend(tmp_path, opening=Fraction(99))  # the log is there: its own record counts, not a new opening
    assert again.spent_usd == pytest.approx(0.051115)
    b = again.reserve(TEST_MODEL, 1000, 100)
    again.settle(b, TEST_MODEL, Usage(1, 1000, 100))
    assert SpendLog.spent(path) == Fraction("0.052215")


def test_a_line_cut_short_by_a_kill_is_safe(tmp_path):
    path = tmp_path / "spend.jsonl"
    led = _spend(tmp_path)
    led.settle(led.reserve(TEST_MODEL, 1000, 100), TEST_MODEL, Usage(1, 10, 5))
    whole = path.read_bytes()
    lines = whole.splitlines(keepends=True)
    for cut in range(1, len(lines[2])):  # the cost was not finished: the full reservation counts
        path.write_bytes(whole[:-cut])
        assert SpendLog.spent(path) == Fraction("0.0011")
    _spend(tmp_path)
    assert path.read_bytes() == b"".join(lines[:2])  # the half line is gone before anything is added
    path.write_bytes(lines[0][:5])  # not even the opening line: as if there were no log
    assert SpendLog.spent(path) is None
    assert _spend(tmp_path, opening=Fraction("0.5")).spent_usd == 0.5


@pytest.mark.parametrize("line", [b"garbage\n", b"\n", b'{"op": "settle", "call": 7, "usd": "0"}\n', b"[]\n",
                                  b'{"op": "opening", "usd": "0"}\n', b'{"op": "reserve", "call": 0, "usd": "-1"}\n',
                                  b'{"op": "other", "usd": "0"}\n'])
def test_a_damaged_spend_log_is_refused(tmp_path, line):
    _spend(tmp_path)
    path = tmp_path / "spend.jsonl"
    path.write_bytes(path.read_bytes() + line)
    with pytest.raises(SpendLogError, match="line 2 is damaged"):
        SpendLog.spent(path)


def test_no_call_without_its_record(tmp_path, monkeypatch):
    led = _spend(tmp_path)
    before = (tmp_path / "spend.jsonl").read_bytes()

    def full(_fd):
        raise OSError("disk full")

    monkeypatch.setattr("statebench.eval.cost.os.fsync", full)
    with pytest.raises(OSError):
        led.reserve(TEST_MODEL, 1000, 100)
    assert led.reserved_usd == 0 and (tmp_path / "spend.jsonl").read_bytes() == before
