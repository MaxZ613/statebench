"""The long-prompt price tier (Haiku 5.5), and Haiku's thinking blocks through the Claude agent (fake client only)."""

from __future__ import annotations

import json
import random
from fractions import Fraction

import pytest

from statebench.core.types import Limits
from statebench.eval.claude_agent import ClaudeAgent
from statebench.eval.cost import TIER_MARGIN, BudgetLedger, PriceError, Prices, estimate
from statebench.eval.protocol import Usage
from tests.eval.fake_anthropic import Block, FakeClient, bash, check_pairing, response, text, thinking, usage

HAIKU = "claude-haiku-5-5"
M = 1_000_000


def F(x: str) -> Fraction:
    return Fraction(x)


def haiku():
    return Prices.load().get(HAIKU)


def one(inp=0, out=0, cw=0, cr=0) -> Usage:
    return Usage(calls=1, input_tokens=inp, output_tokens=out, cache_write_tokens=cw, cache_read_tokens=cr)


# -- the table ------------------------------------------------------------------------------------------------------
def test_haiku_has_both_tiers_as_briefed():
    p = haiku()
    assert (p.input, p.output, p.cache_write, p.cache_read) == (F("0.10"), F("0.50"), F("0.125"), F("0.01"))
    t = p.long_prompt
    assert t.over_tokens == 100_000
    assert (t.rates.input, t.rates.output, t.rates.cache_write, t.rates.cache_read) == \
        (F("0.50"), F("2.50"), F("0.625"), F("0.05"))
    for m in ("claude-opus-5-5", "claude-sonnet-5-5"):
        assert Prices.load().get(m).long_prompt is None  # no tiers: priced exactly as before


# -- cost at the threshold ------------------------------------------------------------------------------------------
def test_cost_at_just_under_and_just_over_the_threshold():
    p = haiku()
    # exactly 100,000 prompt tokens is not over: base rates
    assert p.cost(one(inp=100_000, out=1_000)) == (100_000 * F("0.10") + 1_000 * F("0.50")) / M
    assert p.cost(one(inp=99_999, out=1_000)) == (99_999 * F("0.10") + 1_000 * F("0.50")) / M
    # one more token: every token of the call, output included, at the long rates
    assert p.cost(one(inp=100_001, out=1_000)) == (100_001 * F("0.50") + 1_000 * F("2.50")) / M
    # the prompt length counts input + cache read + cache write; output never counts
    assert p.cost(one(inp=40_000, cw=30_000, cr=30_000, out=50_000)) == \
        (40_000 * F("0.10") + 30_000 * F("0.125") + 30_000 * F("0.01") + 50_000 * F("0.50")) / M
    assert p.cost(one(inp=40_000, cw=30_000, cr=30_001, out=10)) == \
        (40_000 * F("0.50") + 30_000 * F("0.625") + 30_001 * F("0.05") + 10 * F("2.50")) / M


def test_a_prompt_that_is_mostly_cache_reads_is_tiered_by_its_whole_length():
    p = haiku()
    at = one(inp=50, cr=99_949, cw=1, out=800)  # 100,000: base
    over = one(inp=50, cr=99_950, cw=1, out=800)  # 100,001: long
    assert p.cost(at) == (50 * F("0.10") + 99_949 * F("0.01") + 1 * F("0.125") + 800 * F("0.50")) / M
    assert p.cost(over) == (50 * F("0.50") + 99_950 * F("0.05") + 1 * F("0.625") + 800 * F("2.50")) / M
    assert Prices.load().cost_usd(HAIKU, over) == pytest.approx(float(p.cost(over)))


def test_a_usage_of_several_calls_over_the_threshold_is_an_upper_bound():
    p = haiku()
    # under the threshold in total: every call was under it too, so the base price is exact
    small = Usage(calls=3, input_tokens=90_000, output_tokens=3_000)
    assert p.cost(small) == (90_000 * F("0.10") + 3_000 * F("0.50")) / M
    # over it in total: the calls can't be told apart, so every token is priced at the dearer tier (never less)
    big = Usage(calls=3, input_tokens=150_000, output_tokens=3_000)
    assert p.cost(big) == (150_000 * F("0.50") + 3_000 * F("2.50")) / M
    assert p.cost(big) >= 3 * p.cost(Usage(calls=1, input_tokens=50_000, output_tokens=1_000))


# -- worst case -----------------------------------------------------------------------------------------------------
def test_worst_case_switches_to_the_long_tier_early_by_the_margin():
    p = haiku()
    assert TIER_MARGIN == Fraction(13, 10)
    # 76,923 x 1.3 = 99,999.9 (not over); 76,924 x 1.3 = 100,001.2 (over)
    assert p.worst_case(76_923, 1_000) == (76_923 * F("0.125") + 1_000 * F("0.50")) / M
    assert p.worst_case(76_924, 1_000) == (76_924 * F("0.625") + 1_000 * F("2.50")) / M


def test_worst_case_never_under_reserves_property():
    """For random calls near and far from the threshold: the reserve made on any estimate at least the real prompt
    (the agent's byte count is one) covers the settled cost; and on an estimate up to 1.3 x too low, the reserve's
    per-token rates are still at least the call's (the tier choice is right; the amount then depends on the count)."""
    p = haiku()
    rng = random.Random(20261216)
    for _ in range(5_000):
        prompt = rng.choice([rng.randint(0, 300_000), rng.randint(76_000, 101_000), rng.randint(99_990, 100_010)])
        cr = rng.randint(0, prompt)
        cw = rng.randint(0, prompt - cr)
        inp = prompt - cr - cw
        max_out = rng.randint(0, 64_000)
        u = one(inp=inp, cw=cw, cr=cr, out=rng.randint(0, max_out))
        est = prompt + rng.choice([0, 0, rng.randint(0, 5_000)])
        assert p.worst_case(est, max_out) >= p.cost(u), (u, est, max_out)
        # an estimate that counts too few tokens (down to prompt / 1.3): the per-token rates never fall short
        low = -(-prompt * 10 // 13)  # ceil(prompt / 1.3)
        low = rng.randint(low, prompt) if prompt else 0
        r_est, r_real = p.rates_for(low, cautious=True), p.rates_for(prompt)
        assert max(r_est.input, r_est.cache_write) >= max(r_real.input, r_real.cache_write, r_real.cache_read)
        assert r_est.output >= r_real.output


def test_the_ledger_never_settles_above_a_haiku_reservation():
    led = BudgetLedger(100.0, Prices.load())
    for n in (1_000, 76_923, 76_924, 99_999, 100_000, 100_001, 250_000):
        for u in (one(cw=n, out=16_000), one(inp=n, out=16_000), one(cr=n, out=16_000),
                  one(inp=n // 3, cw=n // 3, cr=n - 2 * (n // 3), out=16_000)):
            r = led.reserve(HAIKU, n, 16_000)
            assert led.settle(r, HAIKU, u) <= r
    assert led.reserved_usd == 0


# -- malformed tiers fail at load -----------------------------------------------------------------------------------
GOOD_TIER = {"over_tokens": 1000, "input": 2, "output": 2, "cache_write": 2, "cache_read": 2}


@pytest.mark.parametrize("tier,match", [
    ("cheap", "must be an object"),
    ([1, 2], "must be an object"),
    ({k: v for k, v in GOOD_TIER.items() if k != "cache_read"}, "missing cache_read"),
    ({**GOOD_TIER, "cache_write_1h": 4}, "unknown cache_write_1h"),
    ({**GOOD_TIER, "over_tokens": 0}, "over_tokens must be a positive integer"),
    ({**GOOD_TIER, "over_tokens": -5}, "over_tokens must be a positive integer"),
    ({**GOOD_TIER, "over_tokens": 1e5}, "over_tokens must be a positive integer"),
    ({**GOOD_TIER, "over_tokens": True}, "over_tokens must be a positive integer"),
    ({**GOOD_TIER, "over_tokens": "100000"}, "over_tokens must be a positive integer"),
    ({**GOOD_TIER, "input": None}, "long_prompt.input must be a non-negative number"),
    ({**GOOD_TIER, "output": -1}, "long_prompt.output must be a non-negative number"),
    ({**GOOD_TIER, "cache_read": float("nan")}, "long_prompt.cache_read must be a non-negative number"),
    ({**GOOD_TIER, "cache_write": "0.6"}, "long_prompt.cache_write must be a non-negative number"),
])
def test_a_malformed_tier_is_refused_when_the_table_loads(tier, match):
    data = {"checked": "x", "models": {
        "ok": {"input": 1, "output": 1, "cache_write": 1, "cache_read": 1},
        "bad": {"input": 1, "output": 1, "cache_write": 1, "cache_read": 1, "long_prompt": tier}}}
    with pytest.raises(PriceError, match=match) as exc:
        Prices(data)  # at load: even a run of another model never starts with a broken table
    assert "'bad'" in str(exc.value)


def test_a_null_tier_means_no_tier():
    p = Prices({"checked": "x", "models": {"m": {"input": 1, "output": 1, "cache_write": 1, "cache_read": 1,
                                                 "long_prompt": None}}})
    assert p.get("m").long_prompt is None


# -- the dry-run estimate -------------------------------------------------------------------------------------------
def _tiered(over: int = 1000) -> Prices:
    return Prices({"checked": "x", "models": {"t": {
        "input": 1, "output": 1, "cache_write": 1, "cache_read": 1,
        "long_prompt": {"over_tokens": over, "input": 2, "output": 2, "cache_write": 2, "cache_read": 2}}}})


def test_estimate_prices_each_assumed_call_on_its_own_tier():
    # base context ceil((1380 + 120 + 0) / 3) = 500 tokens; call 1 has 2,000
    est = estimate("t", _tiered(), [(1380, 2)], system_tools=0)
    # low: call 0 writes 500 (base, 1/M) + 500 out; call 1 reads 1,800, writes 200 (long, 2/M) + 500 out
    assert est.low.usd == pytest.approx((500 + 500) * 1e-6 + (1800 + 200 + 500) * 2e-6)
    # high: call 0 writes 500 (500 x 1.3 = 650: base) + 2,000 out; call 1 writes 2,000 (long) + 2,000 out
    assert est.high.usd == pytest.approx((500 + 2000) * 1e-6 + (2000 + 2000) * 2e-6)
    # the high side switches early: a 770-token context (770 x 1.3 = 1,001) is priced long, the low side is not
    est = estimate("t", _tiered(), [(2190, 1)], system_tools=0)  # ceil(2310 / 3) = 770
    assert est.low.usd == pytest.approx((770 + 500) * 1e-6)
    assert est.high.usd == pytest.approx((770 + 2000) * 2e-6)
    # a threshold nothing reaches: the same as the untiered model
    flat = Prices({"checked": "x", "models": {"t": {"input": 1, "output": 1, "cache_write": 1, "cache_read": 1}}})
    a = estimate("t", _tiered(10**9), [(1380, 12)], system_tools=0)
    b = estimate("t", flat, [(1380, 12)], system_tools=0)
    assert (a.low, a.high) == (b.low, b.high)


def test_the_price_line_shows_both_tiers():
    est = estimate(HAIKU, Prices.load(), [(1000, 30)], system_tools=1000)
    line = est.assumptions[0]
    assert "prompts up to 100,000 tokens: input 0.1, output 0.5, cache write 0.125, cache read 0.01" in line
    assert "prompts over 100,000 tokens: input 0.5, output 2.5, cache write 0.625, cache read 0.05" in line
    assert "checked 2026-12-16" in line
    assert any("76,924 estimated tokens" in a for a in est.assumptions)
    # an untiered model keeps the old line, word for word
    opus = estimate("claude-opus-5-5", Prices.load(), [(1000, 30)], system_tools=1000).assumptions
    assert opus[0] == ("prices for claude-opus-5-5 ($ per million tokens, checked 2026-12-16): input 4.0, output "
                       "20.0, cache write 5.0, cache read 0.2")
    assert not any("tiers:" in a for a in opus)


def test_haiku_dry_run_prints_an_estimate(tmp_path, capsys):
    from statebench.eval.__main__ import main as cli_main
    rc = cli_main(["run", "--agent", "claude:claude-haiku-5-5", "--task", "toy_sum", "--seeds", "2", "--budget-usd",
                   "1", "--dry-run", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "Estimated cost for claude-haiku-5-5: $" in out and "prompts over 100,000 tokens" in out


def test_a_null_price_still_refuses_a_dry_run(tmp_path, monkeypatch, capsys):
    """The shipped table has no null price any more; a table with one still refuses the run (formerly tested with
    Haiku)."""
    from statebench.eval import cost
    from statebench.eval.__main__ import main as cli_main
    table = tmp_path / "prices.json"
    table.write_text(json.dumps({"checked": "x", "models": {
        "claude-null-model": {"input": 1, "output": 1, "cache_write": 1, "cache_read": None}}}), encoding="utf-8")
    monkeypatch.setattr(cost, "PRICES_PATH", str(table))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    rc = cli_main(["run", "--agent", "claude:claude-null-model", "--task", "toy_sum", "--seeds", "1", "--budget-usd",
                   "3", "--dry-run", "--out", str(out_dir)])
    err = capsys.readouterr().err
    assert rc == 2 and "eval: error:" in err and "no verified price" in err
    assert list(out_dir.iterdir()) == []


# -- option A: an episode's cost is the sum of its settled calls ----------------------------------------------------
BASE_CALL = one(inp=90_000, out=1_000)  # 90,000-token prompt: base tier
LONG_CALL = one(inp=10, cr=100_000, cw=500, out=2_000)  # 100,510-token prompt: long tier


def _exact(*calls: Usage) -> Fraction:
    return sum((haiku().cost(c) for c in calls), Fraction(0))


def test_the_agent_sums_its_settled_calls_each_on_its_own_tier():
    ledger = BudgetLedger(5.0, Prices.load())
    client = FakeClient([response([bash("t1", "ls")], "tool_use", use=usage(inp=90_000, out=1_000)),
                         response([text("done")], "end_turn", use=usage(inp=10, cr=100_000, cw=500, out=2_000))])
    agent = ClaudeAgent(HAIKU, ledger=ledger, client=client)
    agent.start("Do the task.", Limits(max_steps=5, command_timeout_s=10.0))
    agent.act(None)
    assert agent.act({"exit_code": 0, "stdout": "", "stderr": ""}) is None
    exact = _exact(BASE_CALL, LONG_CALL)
    assert agent.cost_usd() == pytest.approx(float(exact), rel=1e-12) == ledger.spent_usd
    # the summed usage can't be split by tier: priced from it, the episode would cost more than it did
    summed = Prices.load().cost_usd(HAIKU, agent.usage())
    assert summed > agent.cost_usd() * 1.5


def test_an_unreadable_usage_is_still_booked_at_the_worst_case():
    from types import SimpleNamespace
    ledger = BudgetLedger(5.0, Prices.load())
    client = FakeClient([SimpleNamespace(content=[text("done")], stop_reason="end_turn", usage=None,
                                         stop_details=None)])
    agent = ClaudeAgent(HAIKU, ledger=ledger, client=client, max_tokens=16_000)
    agent.start("x" * 120_000, Limits(max_steps=5, command_timeout_s=10.0))  # a prompt past the long tier
    assert agent.act(None) is None
    estimate = agent.usage().cache_write_tokens  # the reserve's input estimate, booked as cache writes
    assert estimate > 120_000 and agent.usage() == one(cw=estimate, out=16_000)
    worst = haiku().cost(one(cw=estimate, out=16_000))
    assert worst == (estimate * F("0.625") + 16_000 * F("2.50")) / M  # the long tier's rates
    assert agent.cost_usd() == float(worst) == ledger.spent_usd
    assert ledger.reserved_usd == 0


def _haiku_run(tmp_path, monkeypatch, **kw):
    from statebench.eval.run import EvalConfig, run_eval
    from tests.eval._fakes import Factory, install_stub
    stub = install_stub(monkeypatch, [{"tool": "bash", "command": "a"}, {"tool": "submit"}])
    monkeypatch.setattr(stub, "USAGES", [BASE_CALL, LONG_CALL])
    base = {"agent": f"claude:{HAIKU}", "tasks": ("toy_sum",), "seeds": 1, "out_dir": str(tmp_path),
            "run_id": "h", "budget_usd": 5.0}
    return run_eval(EvalConfig(**{**base, **kw}), env_factory=Factory(), prices=Prices.load())


def test_a_haiku_episode_records_the_exact_sum_not_the_dearer_tier(tmp_path, monkeypatch):
    res = _haiku_run(tmp_path, monkeypatch)
    (line,) = res.lines
    exact = float(_exact(BASE_CALL, LONG_CALL))
    assert line["usage"]["calls"] == 2
    assert line["cost_usd"] == pytest.approx(exact, abs=1e-6)  # the line rounds to 6 decimals
    assert line["cost_usd"] <Prices.load().cost_usd(HAIKU, BASE_CALL + LONG_CALL) / 1.5  # not the dearer-tier figure
    assert res.summary["budget"]["spent_usd"] == pytest.approx(exact)


def test_resume_counts_the_exact_prior_spend(tmp_path, monkeypatch):
    exact = float(_exact(BASE_CALL, LONG_CALL))  # about $0.0198 an episode; the stub reserves $0.000625 a call
    # $0.02 covers the first episode; the second episode's first reserve would pass it: budget_stop
    res = _haiku_run(tmp_path, monkeypatch, seeds=2, budget_usd=0.02)
    assert [ln["category"] for ln in res.lines] == ["check:answer_correct", "budget_stop"]
    first = res.lines[0]["cost_usd"]
    assert first == pytest.approx(exact, abs=1e-6)
    # resumed with a larger cap: the prior spend is the exact figure the line recorded (dearer-tier pricing of the
    # summed usage would have been about $0.0578, over this $0.05 cap, and refused the resume)
    res2 = _haiku_run(tmp_path, monkeypatch, seeds=2, budget_usd=0.05, resume=res.run_dir)
    assert res2.budget["prior_spent_usd"] == pytest.approx(first, abs=1e-12)
    assert res2.budget["prior_spent_usd"] == pytest.approx(exact, abs=1e-6)
    new = [ln for ln in res2.lines if ln["seed"] == 1 and ln["category"] != "budget_stop"]
    assert len(new) == 1 and new[0]["cost_usd"] == pytest.approx(exact, abs=1e-6)


# -- Haiku's thinking blocks through the agent ----------------------------------------------------------------------
def test_thinking_blocks_go_back_unchanged_and_usage_adds_up():
    """Haiku thinks by default: the response holds thinking blocks before the tool call. The next request carries
    them unchanged (same objects, same order), the transcript stays JSON-safe, and the ledger's cost matches."""
    prices = Prices.load()
    ledger = BudgetLedger(5.0, prices)
    sdk_thinking = Block(type="thinking", thinking="", signature="sig-sdk")
    redacted = {"type": "redacted_thinking", "data": "opaque=="}
    first = [thinking("sig-1"), redacted, bash("t1", "ls")]
    second = [sdk_thinking, Block(type="tool_use", id="t2", name="bash", input={"command": "pwd"})]
    u1, u2, u3 = usage(inp=3_000, out=900, cw=0, cr=0), usage(inp=40, out=1_200, cw=500, cr=3_000), \
        usage(inp=60, out=300, cw=200, cr=4_000)
    client = FakeClient([response(first, "tool_use", use=u1), response(second, "tool_use", use=u2),
                         response([thinking("sig-3"), text("done")], "end_turn", use=u3)])
    agent = ClaudeAgent(HAIKU, ledger=ledger, client=client)
    agent.start("Do the task.", Limits(max_steps=5, command_timeout_s=10.0))
    assert agent.act(None) == {"tool": "bash", "command": "ls"}
    assert agent.act({"exit_code": 0, "stdout": "a\n", "stderr": ""}) == {"tool": "bash", "command": "pwd"}
    assert agent.act({"exit_code": 0, "stdout": "/\n", "stderr": ""}) is None
    check_pairing(client)
    assert all("thinking" not in call for call in client.calls)  # the agent sends no thinking parameter
    # the second request holds the first response's content unchanged, thinking blocks first
    sent = client.calls[1]["messages"]
    assert sent[1] == {"role": "assistant", "content": first}
    assert all(a is b for a, b in zip(agent._messages[1]["content"], first, strict=True))
    # the third request holds both assistant turns, the SDK-style thinking block as the very object returned
    third = client.calls[2]["messages"]
    assert third[1]["content"] == first and len(third[3]["content"]) == 2
    assert agent._messages[3]["content"][0] is sdk_thinking
    # the transcript is JSON-safe and holds the thinking blocks as data
    tr = agent.transcript()
    assert json.loads(json.dumps(tr)) == tr
    assert tr[1]["content"][:2] == [thinking("sig-1"), redacted]
    assert tr[3]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-sdk"}
    assert tr[5]["content"][0] == thinking("sig-3")
    # usage adds up, and the ledger booked exactly the per-call costs
    calls = [Usage(1, 3_000, 900, 0, 0), Usage(1, 40, 1_200, 500, 3_000), Usage(1, 60, 300, 200, 4_000)]
    assert agent.usage() == calls[0] + calls[1] + calls[2] == Usage(3, 3_100, 2_400, 700, 7_000)
    want = sum((prices.get(HAIKU).cost(c) for c in calls), Fraction(0))
    snap = ledger.snapshot()
    assert snap["calls"] == 3 and snap["reserved_usd"] == 0 and snap["spent_usd"] == float(want)
    assert snap["usage"][HAIKU] == agent.usage().to_dict()
