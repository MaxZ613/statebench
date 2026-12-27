"""The Claude agent against a scripted fake client: no SDK, no key, no network."""

from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from statebench.core.types import Limits
from statebench.eval import claude_agent as ca
from statebench.eval.claude_agent import (CONTINUE_TEXT, CUT_TOOL_TEXT, NOT_RUN_TEXT, SYSTEM, TOOL_PROMPT_ALLOWANCE,
                                          TOOLS, ClaudeAgent, SDKMissing)
from statebench.eval.protocol import Agent, AgentError, BudgetStop, Usage
from statebench.eval.run import NONSTREAMING_MAX_TOKENS
from tests.eval.fake_anthropic import APIConnectionError, APIStatusError, APITimeoutError, Block, BodyOnlyStatusError
from tests.eval.fake_anthropic import APIError as FakeAPIError
from tests.eval.fake_anthropic import (FakeClient, bash, check_order, check_pairing, response, text, thinking, tool,
                                       usage)

MODEL = "claude-opus-5-5"
LIMITS = Limits(max_steps=12, command_timeout_s=20.0)
PROMPT = "Fix the repository in /workspace."
SRC = Path(__file__).resolve().parents[2] / "src"


class FakeLedger:
    def __init__(self, stop_at: int | None = None, log: list[str] | None = None) -> None:
        self.events: list[tuple] = []
        self.stop_at = stop_at  # raise BudgetStop on this reserve (0-based)
        self.reserves = 0
        self.log = log if log is not None else []

    def reserve(self, model: str, input_tokens: int, max_output_tokens: int) -> float:
        n = self.reserves
        self.reserves += 1
        if self.stop_at is not None and n >= self.stop_at:
            self.events.append(("stop", model, input_tokens, max_output_tokens))
            self.log.append("stop")
            raise BudgetStop("budget")
        amount = 1.0 + n
        self.events.append(("reserve", model, input_tokens, max_output_tokens, amount))
        self.log.append("reserve")
        return amount

    def settle(self, reserved: float, model: str, usage: Usage) -> float:
        self.events.append(("settle", reserved, model, usage))
        self.log.append("settle")
        return 0.0


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """The waits between tries, which no test sits through."""
    out: list[float] = []
    monkeypatch.setattr(ca, "_sleep", out.append)
    return out


@pytest.fixture(autouse=True)
def _after_each_test():
    """After every test: every request pairs each tool_use with its tool_result, and every call ran
    reserve -> create -> settle (one shared log across the fake ledger and the fake client)."""
    FakeClient.instances.clear()
    yield
    for client in FakeClient.instances:
        check_pairing(client)
        if client.log is not None:
            check_order(client.log)
    FakeClient.instances.clear()


def make(script, **kw):
    log: list[str] = []
    ledger = kw.pop("ledger", None) or FakeLedger()
    ledger.log = log
    client = FakeClient(script, log=log)
    agent = ClaudeAgent(MODEL, ledger=ledger, client=client, **kw)
    agent.start(PROMPT, LIMITS)
    return agent, client, ledger


def obs(stdout="", stderr="", exit_code=0, timed_out=False, truncated=False):
    return {"kind": "bash", "text": "", "exit_code": exit_code, "stdout": stdout, "stderr": stderr,
            "timed_out": timed_out, "truncated": truncated}


def first_message():
    return f"{PROMPT}\n\nLimits: at most 12 commands; each command times out after 20 seconds."


# -- request shape ------------------------------------------------------------------------------------------------

def test_request_kwargs_exact():
    agent, client, _ = make([response([text("done")], "end_turn")], effort="high", max_tokens=9000)
    assert agent.act(None) is None
    kw = client.calls[0]
    assert set(kw) == {"model", "max_tokens", "system", "tools", "messages", "tool_choice", "output_config",
                       "cache_control"}
    assert kw["model"] == MODEL and kw["max_tokens"] == 9000
    assert kw["system"] == SYSTEM
    assert kw["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert kw["output_config"] == {"effort": "high"}
    assert kw["cache_control"] == {"type": "ephemeral"}
    assert kw["messages"] == [{"role": "user", "content": first_message()}]
    for banned in ("thinking", "temperature", "top_p", "top_k", "fallbacks", "betas"):
        assert banned not in kw


def test_defaults_and_tools_are_strict():
    agent, client, _ = make([response([text("ok")], "end_turn")])
    agent.act(None)
    kw = client.calls[0]
    assert kw["output_config"] == {"effort": "medium"} and kw["max_tokens"] == 16000
    by_name = {t["name"]: t for t in kw["tools"]}
    assert set(by_name) == {"bash", "submit"}
    for t in kw["tools"]:
        assert t["strict"] is True
        assert t["input_schema"]["additionalProperties"] is False
        assert t["input_schema"]["type"] == "object"
    assert by_name["bash"]["input_schema"]["required"] == ["command"]
    assert by_name["bash"]["input_schema"]["properties"]["command"]["type"] == "string"
    assert by_name["submit"]["input_schema"]["properties"] == {}
    assert kw["tool_choice"]["type"] == "auto"  # never "any" / "tool"


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_every_effort_level_accepted(effort):
    agent, client, _ = make([response([text("k")], "end_turn")], effort=effort)
    agent.act(None)
    assert client.calls[0]["output_config"] == {"effort": effort}


HAIKU_45 = "claude-haiku-4-5-20251001"


def test_a_model_without_effort_levels_gets_a_thinking_budget_on_every_call():
    client = FakeClient([response([thinking(), bash("b", "ls")], "tool_use"), response([text("ok")], "end_turn")])
    agent = ClaudeAgent(HAIKU_45, ledger=FakeLedger(), client=client, effort="think10000")
    agent.start("Fix it.", LIMITS)
    agent.act(None)
    agent.act({"exit_code": 0, "stdout": "x", "stderr": "", "timed_out": False})
    assert len(client.calls) == 2
    for kw in client.calls:
        assert "output_config" not in kw  # the API refuses an effort for this model
        assert kw["thinking"] == {"type": "enabled", "budget_tokens": 10000}
        assert kw["extra_headers"] == {"anthropic-beta": "interleaved-thinking-2025-05-14"}
    assert client.calls[1]["messages"][1]["content"][0] == thinking()  # sent back unchanged


@pytest.mark.parametrize("model, effort", [
    (HAIKU_45, "medium"), (HAIKU_45, None), (HAIKU_45, "think"), (HAIKU_45, "think1023"), (HAIKU_45, "think-5000"),
    (HAIKU_45, "think05000"), (HAIKU_45, "think16000"), (HAIKU_45, "10000"), (MODEL, "think10000")])
def test_effort_and_thinking_budget_are_never_mixed_up(model, effort):
    with pytest.raises(ValueError):
        ClaudeAgent(model, ledger=FakeLedger(), client=FakeClient([]), effort=effort, max_tokens=16000)


@pytest.mark.parametrize("kw", [{"effort": "meduim"}, {"effort": "HIGH"}, {"effort": None}, {"obs_cap_chars": 255},
                                {"obs_cap_chars": True}, {"max_tokens": 0}, {"max_tokens": 1.5}, {"model": ""}])
def test_constructor_rejects_bad_settings(kw):
    args = {"model": MODEL, "ledger": FakeLedger(), "client": FakeClient([])} | kw
    with pytest.raises(ValueError):
        ClaudeAgent(args.pop("model"), **args)


def test_system_prompt_is_fixed_and_neutral():
    assert "bash" in SYSTEM and "submit" in SYSTEM and "final state" in SYSTEM
    for word in ("2026", "seed", "variant", "grade", "check", "oracle"):
        assert word not in SYSTEM.lower()


# -- stop reasons ---------------------------------------------------------------------------------------------------

def test_tool_call_then_end_turn_stops():
    agent, client, _ = make([
        response([thinking(), text("look"), bash("t1", "ls")], "tool_use"),
        response([text("all done")], "end_turn"),
    ])
    assert agent.act(None) == {"tool": "bash", "command": "ls"}
    assert agent.act(obs("a\nb\n")) is None
    assert agent.act(obs()) is None  # stopped stays stopped, no further call
    assert len(client.calls) == 2
    last = client.calls[1]["messages"][-1]
    assert last["role"] == "user"
    assert last["content"] == [{"type": "tool_result", "tool_use_id": "t1",
                                "content": "exit code: 0\ntimed out: no\nstdout:\na\nb\n\nstderr:\n"}]


def test_submit():
    agent, client, _ = make([response([tool("s1", "submit", {})], "tool_use")])
    assert agent.act(None) == {"tool": "submit"}
    assert len(client.calls) == 1


def test_submit_with_input_is_invalid():
    agent, client, _ = make([response([tool("s1", "submit", {"x": 1})], "tool_use"),
                             response([tool("s2", "submit", {})], "tool_use")])
    assert agent.act(None) == {"tool": "submit"}
    res = client.calls[1]["messages"][-1]["content"][0]
    assert res["is_error"] is True and res["tool_use_id"] == "s1"


def test_invalid_input_three_times_is_bad_response():
    bad = [tool("b1", "bash", {}), tool("b2", "bash", {"command": 5}), tool("b3", "nope", {"command": "ls"})]
    agent, client, ledger = make([response([b], "tool_use") for b in bad])
    with pytest.raises(AgentError) as ei:
        agent.act(None)
    assert ei.value.category == "bad_response"
    assert len(client.calls) == 3  # the first two came back to the model as errors; the third ended it
    for i, call in enumerate(client.calls[1:]):
        res = call["messages"][-1]["content"]
        assert res[0]["type"] == "tool_result" and res[0]["is_error"] is True
        assert res[0]["tool_use_id"] == bad[i]["id"]
    assert agent.usage().calls == 3  # they count as calls
    assert agent.act(None) is None  # no further call after the error
    assert len(client.calls) == 3


def test_invalid_input_streak_resets_after_a_valid_call():
    script = [response([tool("b1", "bash", {})], "tool_use"),
              response([tool("b2", "bash", {})], "tool_use"),
              response([bash("g1", "pwd")], "tool_use"),
              response([tool("b3", "bash", {})], "tool_use"),
              response([tool("b4", "bash", {})], "tool_use"),
              response([text("bye")], "end_turn")]
    agent, client, _ = make(script)
    assert agent.act(None) == {"tool": "bash", "command": "pwd"}
    assert agent.act(obs("/")) is None
    assert len(client.calls) == 6


def test_max_tokens_cut_twice_then_stop():
    agent, client, _ = make([response([text("long...")], "max_tokens") for _ in range(3)])
    assert agent.act(None) is None
    assert len(client.calls) == 3
    assert agent.act(None) is None and len(client.calls) == 3  # stopped: no further call
    for call in client.calls[1:]:
        assert call["messages"][-1] == {"role": "user", "content": [{"type": "text", "text": CONTINUE_TEXT}]}


def test_max_tokens_cut_once_then_tool_call():
    agent, client, _ = make([response([text("long...")], "max_tokens"),
                             response([bash("t1", "ls")], "tool_use")])
    assert agent.act(None) == {"tool": "bash", "command": "ls"}


@pytest.mark.parametrize("cut_call", [bash("t1", "cat > f <<'EOF'\nhalf a fi"), tool("t1", "bash", {})])
def test_max_tokens_tool_call_is_never_run(cut_call):
    """A tool call in a cut reply (even one that validates) is answered "cut off, not run", then "continue"."""
    agent, client, _ = make([response([text("x"), cut_call], "max_tokens"),
                             response([bash("t2", "ls")], "tool_use")])
    assert agent.act(None) == {"tool": "bash", "command": "ls"}
    sent = client.calls[1]["messages"][-1]["content"]
    assert sent == [{"type": "tool_result", "tool_use_id": "t1", "content": CUT_TOOL_TEXT, "is_error": True},
                    {"type": "text", "text": CONTINUE_TEXT}]


@pytest.mark.parametrize("content", [[bash("b", "rm -rf x")], [text("so I")], []])
def test_a_full_context_stops_the_agent_and_never_runs_its_cut_call(content):
    agent, client, _ = make([response(content, "model_context_window_exceeded")])
    assert agent.act(None) is None
    assert len(client.calls) == 1


def test_max_tokens_tool_call_cut_three_times_stops():
    agent, client, _ = make([response([bash(f"t{i}", "echo")], "max_tokens") for i in range(3)])
    assert agent.act(None) is None
    assert len(client.calls) == 3 and agent.act(None) is None and len(client.calls) == 3


@pytest.mark.parametrize("category,detail", [("cyber", "cyber"), (None, "")])
def test_refusal(category, detail):
    agent, client, _ = make([response([text("no")], "refusal", category=category)])
    with pytest.raises(AgentError) as ei:
        agent.act(None)
    assert ei.value.category == "refusal" and ei.value.detail == detail
    assert agent.act(None) is None
    assert len(client.calls) == 1


@pytest.mark.parametrize("stop", ["pause_turn", "max_tokens"])
def test_empty_content_is_bad_response(stop):
    agent, client, _ = make([response([], stop)])
    with pytest.raises(AgentError) as ei:
        agent.act(None)
    assert ei.value.category == "bad_response" and len(client.calls) == 1


def test_max_tokens_with_several_calls_answers_all():
    agent, client, _ = make([response([bash("t1", "ls"), bash("t2", "pwd")], "max_tokens"),
                             response([text("k")], "end_turn")])
    assert agent.act(None) is None  # nothing run; the model then ended its turn
    results = client.calls[1]["messages"][-1]["content"]
    assert [r.get("tool_use_id") for r in results] == ["t1", "t2", None]
    assert all(r["is_error"] is True and r["content"] == CUT_TOOL_TEXT for r in results[:2])


def test_invalid_call_followed_by_another_tool_use():
    agent, client, _ = make([response([tool("b1", "bash", {}), bash("t2", "ls")], "tool_use"),
                             response([bash("t3", "pwd")], "tool_use")])
    assert agent.act(None) == {"tool": "bash", "command": "pwd"}
    results = client.calls[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["b1", "t2"]
    assert results[0]["is_error"] is True and results[0]["content"].startswith("invalid input")
    assert results[1] == {"type": "tool_result", "tool_use_id": "t2", "content": NOT_RUN_TEXT, "is_error": True}


def test_pause_turn_with_client_tool_call_runs_it():
    agent, client, _ = make([response([text("w"), bash("t1", "ls")], "pause_turn"),
                             response([text("k")], "end_turn")])
    assert agent.act(None) == {"tool": "bash", "command": "ls"}
    assert agent.act(obs("f")) is None
    assert client.calls[1]["messages"][-1]["content"][0]["tool_use_id"] == "t1"


def test_resend_paths_reserve_create_settle_in_order():
    """Continue, pause and bad-input re-sends each go through reserve -> create -> settle."""
    agent, client, ledger = make([response([text("cut")], "max_tokens"),
                                  response([text("w")], "pause_turn"),
                                  response([tool("b1", "bash", {})], "tool_use"),
                                  response([bash("t1", "ls")], "tool_use"),
                                  response([text("k")], "end_turn")])
    assert agent.act(None) == {"tool": "bash", "command": "ls"}
    assert agent.act(obs()) is None
    assert client.log == ["reserve", "create", "settle"] * 5
    check_order(client.log)


def test_check_helpers_catch_mistakes():
    """The after-test checks are not vacuous."""
    with pytest.raises(AssertionError):
        check_order(["reserve", "settle", "create"])
    with pytest.raises(AssertionError):
        check_order(["create", "reserve", "settle"])
    bad = FakeClient([])
    bad.calls.append({"messages": [{"role": "user", "content": "p"},
                                   {"role": "assistant", "content": [bash("a", "ls"), bash("b", "pwd")]},
                                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a",
                                                                 "content": "x"}]}]})
    with pytest.raises(AssertionError):
        check_pairing(bad)
    FakeClient.instances.remove(bad)


def test_pause_turn_resends_as_is():
    paused = [thinking("p"), text("working")]
    agent, client, _ = make([response(paused, "pause_turn"), response([bash("t1", "ls")], "tool_use")])
    assert agent.act(None) == {"tool": "bash", "command": "ls"}
    second = client.calls[1]["messages"]
    assert second == [{"role": "user", "content": first_message()}, {"role": "assistant", "content": paused}]


def test_endless_pause_turn_is_bad_response():
    agent, client, _ = make([response([text("w")], "pause_turn") for _ in range(ca.MAX_PAUSES + 1)])
    with pytest.raises(AgentError) as ei:
        agent.act(None)
    assert ei.value.category == "bad_response"
    assert len(client.calls) == ca.MAX_PAUSES + 1


def test_two_tool_calls_run_first_and_refuse_the_rest():
    agent, client, _ = make([response([bash("t1", "ls"), bash("t2", "rm -rf /"), tool("t3", "submit", {})],
                                      "tool_use"),
                             response([text("ok")], "end_turn")])
    assert agent.act(None) == {"tool": "bash", "command": "ls"}
    assert agent.act(obs("x")) is None
    results = client.calls[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2", "t3"]
    assert "is_error" not in results[0]
    for r in results[1:]:
        assert r["is_error"] is True and r["content"] == NOT_RUN_TEXT


def test_no_tool_use_on_other_stop_reason_stops():
    agent, client, _ = make([response([text("x")], "stop_sequence")])
    assert agent.act(None) is None


# -- API errors -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("exc,detail", [
    (APIStatusError(529, "overloaded_error", "secret body text"), "status 529 overloaded_error"),
    (APIConnectionError("secret body text"), "connection: APIConnectionError"),
    (APITimeoutError("secret body text"), "connection: APITimeoutError"),
])
def test_api_error(exc, detail, waits):
    agent, client, ledger = make([exc] * 3)
    with pytest.raises(AgentError) as ei:
        agent.act(None)
    assert ei.value.category == "api_error" and ei.value.detail == detail
    assert "secret" not in str(ei.value) and ei.value.__cause__ is None and ei.value.__suppress_context__
    assert len(client.calls) == ledger.reserves == 3 and len(waits) == 2
    if isinstance(exc, APIStatusError):  # the server refused it: not billed
        booked = Usage()
    else:  # it may have been billed: every try at its reserved worst case
        booked = Usage(calls=1, cache_write_tokens=ledger.events[0][2], output_tokens=16000)
    assert [e for e in ledger.events if e[0] == "settle"] == [("settle", 1.0 + n, MODEL, booked) for n in range(3)]
    assert agent.usage() == booked + booked + booked


def test_a_try_after_a_timeout_goes_on_and_keeps_the_first_ones_cost():
    agent, client, ledger = make([APITimeoutError("x"), response([bash("t1", "ls")], "tool_use")])
    assert agent.act(None) == {"tool": "bash", "command": "ls"}
    assert client.calls[0] == client.calls[1] and ledger.events[0][2] == ledger.events[2][2]
    assert ledger.events[1][3].output_tokens == 16000 and ledger.events[3][3] == Usage(1, 100, 20)


def test_no_budget_for_another_try_is_a_budget_stop():
    agent, client, ledger = make([APITimeoutError("x")], ledger=FakeLedger(stop_at=1))
    with pytest.raises(BudgetStop):
        agent.act(None)
    assert len(client.calls) == 1


@pytest.mark.parametrize("code,headers,tries", [
    (400, {}, 1), (401, {}, 1), (404, {}, 1), (413, {}, 1), (408, {}, 3), (409, {}, 3), (429, {}, 3), (500, {}, 3),
    (529, {"x-should-retry": "false"}, 1), (400, {"x-should-retry": "true"}, 3)])
def test_the_same_errors_are_tried_again_as_by_the_sdk(code, headers, tries):
    agent, client, ledger = make([APIStatusError(code, "api_error", headers=headers)] * 3)
    with pytest.raises(AgentError):
        agent.act(None)
    assert len(client.calls) == ledger.reserves == tries


def test_waits_between_tries(waits):
    errors = [APIStatusError(429, "rate_limit_error", headers=h) for h in
              ({}, {"retry-after": "7"}, {"retry-after-ms": "1500", "retry-after": "7"}, {"retry-after": "0"},
               {"retry-after": "Wed, 21 Oct 2099 07:28:00 GMT"})]
    got = [ca._wait_s(e, 1) for e in errors]
    assert 0.375 <= got[0] <= 0.5 and got[1:3] == [7.0, 1.5] and 0.375 <= got[3] <= 0.5 and got[4] > 1e6
    assert 0.75 <= ca._wait_s(APIConnectionError("x"), 2) <= 1.0 and ca._wait_s(APIConnectionError("x"), 99) <= 8.0


def test_the_retry_rules_match_the_installed_sdk():
    sdk = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx2")
    from anthropic import _constants  # noqa: PLC0415
    assert ca.TRIES == _constants.DEFAULT_MAX_RETRIES + 1
    assert (ca.FIRST_WAIT_S, ca.LONGEST_WAIT_S) == (_constants.INITIAL_RETRY_DELAY, _constants.MAX_RETRY_DELAY)
    client = sdk.Anthropic(api_key="fake", max_retries=0)
    agent, _, _ = make([])
    agent._errors = ca._error_classes(client)
    for code in (400, 401, 403, 404, 408, 409, 413, 422, 429, 500, 502, 503, 529):
        for told in (None, "true", "false"):
            r = httpx.Response(code, headers={} if told is None else {"x-should-retry": told},
                               request=httpx.Request("POST", "http://localhost"))
            assert agent._again(sdk.APIStatusError("x", response=r, body=None)) == client._should_retry(r), (code, told)
    client._calculate_nonstreaming_timeout(NONSTREAMING_MAX_TOKENS, None)
    with pytest.raises(ValueError):
        client._calculate_nonstreaming_timeout(NONSTREAMING_MAX_TOKENS + 1, None)


def test_an_unreadable_answer_is_booked_at_the_worst_case():
    agent, client, ledger = make([json.JSONDecodeError("x", "y", 0)])
    with pytest.raises(ValueError):
        agent.act(None)
    assert len(client.calls) == 1 and ledger.events[-1][3].output_tokens == 16000


def test_other_exception_propagates_after_zero_settle():
    agent, client, ledger = make([ValueError("boom")])
    with pytest.raises(ValueError):
        agent.act(None)
    assert ledger.events[-1] == ("settle", 1.0, MODEL, Usage())
    assert agent.act(None) is None and len(client.calls) == 1  # the episode is over


def test_status_type_from_body_only():
    for body, detail in [({"error": {"type": "rate_limit_error", "message": "secret"}}, "status 429 rate_limit_error"),
                         ({"error": {"type": "Secret Free Text"}}, "status 429"), ("secret", "status 429")]:
        agent, client, _ = make([BodyOnlyStatusError(429, body)] * 3)
        with pytest.raises(AgentError) as ei:
            agent.act(None)
        assert ei.value.detail == detail and "secret" not in str(ei.value).lower()


def test_base_api_error_hides_message():
    agent, client, _ = make([FakeAPIError("secret body text")])
    with pytest.raises(AgentError) as ei:
        agent.act(None)
    assert ei.value.category == "api_error" and ei.value.detail == "APIError"


def test_no_call_after_api_error():
    agent, client, ledger = make([APIStatusError(500, "api_error")] * 3 + [response([text("x")], "end_turn")])
    with pytest.raises(AgentError):
        agent.act(None)
    assert agent.act(None) is None
    assert len(client.calls) == 3 and ledger.reserves == 3  # the failed call's own tries, nothing after them


def test_sdk_module_error_classes(monkeypatch):
    """With the real SDK the client carries no error classes: they come from the lazily imported module."""
    class SdkStatus(Exception):
        def __init__(self):
            super().__init__("secret")
            self.status_code, self.type = 401, "authentication_error"

    class SdkConn(Exception):
        pass

    module = SimpleNamespace(APIStatusError=SdkStatus, APIConnectionError=SdkConn)
    monkeypatch.setitem(sys.modules, "anthropic", module)

    class BareClient:  # what anthropic.Anthropic() looks like here: no error classes on it
        def __init__(self, script, log):
            self.inner = FakeClient(script, log=log)
            self.messages = self.inner.messages

    for exc, detail in [(SdkStatus(), "status 401 authentication_error"), (SdkConn("secret"), "connection: SdkConn")]:
        log: list[str] = []
        ledger = FakeLedger(log=log)
        agent = ClaudeAgent(MODEL, ledger=ledger, client=BareClient([exc] * 3, log))
        agent.start(PROMPT, LIMITS)
        with pytest.raises(AgentError) as ei:
            agent.act(None)
        assert ei.value.detail == detail


def test_usage_read_failure_settles_the_worst_case():
    """The call returned (so it was billed) but its usage can't be read: book the reserved worst case, not zero."""
    bad = SimpleNamespace(input_tokens="not a number", output_tokens=1, cache_creation_input_tokens=0,
                          cache_read_input_tokens=0)
    agent, client, ledger = make([response([text("x")], "end_turn", use=bad)], max_tokens=777)
    with pytest.raises(ValueError):
        agent.act(None)
    estimate = ledger.events[0][2]
    worst = Usage(calls=1, cache_write_tokens=estimate, output_tokens=777)
    assert ledger.events[-1] == ("settle", 1.0, MODEL, worst)
    assert agent.usage() == worst


def test_missing_usage_settles_the_worst_case():
    """A response with no usage at all (review X1): booked at the worst case, never at $0."""
    agent, client, ledger = make([SimpleNamespace(content=[text("x")], stop_reason="end_turn", usage=None,
                                                  stop_details=None)], max_tokens=555)
    assert agent.act(None) is None
    estimate = ledger.events[0][2]
    worst = Usage(calls=1, cache_write_tokens=estimate, output_tokens=555)
    assert ledger.events[-1] == ("settle", 1.0, MODEL, worst)
    assert agent.usage() == worst


def test_partial_usage_settles_the_worst_case():
    """Usage with output but no input count (s5h-d review): booked at the worst case, never as zero input."""
    u = SimpleNamespace(input_tokens=None, output_tokens=7, cache_creation_input_tokens=None,
                        cache_read_input_tokens=None)
    agent, client, ledger = make([SimpleNamespace(content=[text("x")], stop_reason="end_turn", usage=u,
                                                  stop_details=None)], max_tokens=555)
    assert agent.act(None) is None
    estimate = ledger.events[0][2]
    assert ledger.events[-1] == ("settle", 1.0, MODEL, Usage(calls=1, cache_write_tokens=estimate, output_tokens=555))


# -- transcript -----------------------------------------------------------------------------------------------------

def test_content_appended_unchanged_and_transcript_json_safe():
    sdk_blocks = [Block(type="thinking", thinking="", signature="abc"), Block(type="text", text="hi"),
                  Block(type="tool_use", id="t1", name="bash", input={"command": "ls"})]
    dict_blocks = [thinking("z"), bash("t2", "pwd")]
    agent, client, _ = make([response(sdk_blocks, "tool_use"), response(dict_blocks, "tool_use"),
                             response([text("end")], "end_turn")])
    assert agent.act(None) == {"tool": "bash", "command": "ls"}
    assert agent.act(obs("f")) == {"tool": "bash", "command": "pwd"}
    assert agent.act(obs("/")) is None
    sent = agent._messages  # what the API got: the very blocks, in order
    assert sent[1]["role"] == "assistant" and all(a is b for a, b in zip(sent[1]["content"], sdk_blocks))
    assert len(sent[1]["content"]) == 3
    assert len(sent[3]["content"]) == len(dict_blocks)
    assert all(a is b for a, b in zip(sent[3]["content"], dict_blocks))
    tr = agent.transcript()
    json.dumps(tr)
    assert [m["role"] for m in tr] == ["user", "assistant", "user", "assistant", "user", "assistant"]
    assert tr[1]["content"] == [b.to_dict() for b in sdk_blocks]
    assert tr[3]["content"] == dict_blocks
    assert tr[0]["content"] == first_message()
    tr[1]["content"].clear()  # a copy: the caller can't change the agent's record
    assert len(agent.transcript()[1]["content"]) == 3


# -- observations ---------------------------------------------------------------------------------------------------

def test_observation_format_fields():
    t = ca.format_observation(obs("out", "err", exit_code=124, timed_out=True, truncated=True), 8000)
    assert t == "exit code: 124\ntimed out: yes\nnote: the sandbox cut this output\nstdout:\nout\nstderr:\nerr"
    t = ca.format_observation(obs(exit_code=None, stderr="[env: gone]"), 8000)
    assert t.startswith("exit code: none\n")


MARKER = re.compile(r"\n\[\.\.\. (\d+) characters cut \.\.\.\]\n")


def _check_cut(original: str, cut: str, keep: int) -> None:
    """``cut`` fits in ``keep`` (marker included), keeps a head and a tail of ``original``, and its marker names
    exactly the number of characters left out."""
    assert len(cut) <= keep
    m = MARKER.search(cut)
    assert m, cut[:80]
    head, tail = cut[:m.start()], cut[m.end():]
    assert original.startswith(head) and original.endswith(tail)
    assert len(head) + len(tail) + int(m.group(1)) == len(original)


def test_cut_text_marker():
    s = "".join(chr(65 + i % 26) for i in range(100))
    c = ca.cut_text(s, 40)
    assert c == s[:6] + "\n[... 89 characters cut ...]\n" + s[-5:] and len(c) == 40
    assert ca.cut_text(s, 100) == s
    assert ca.cut_text(s, 10) == s[:10]  # no room for a marker: just the head
    for n in (105, 1005, 10005, 100005):  # marker lengths change with the digits of the count
        long = "".join(chr(97 + i % 26) for i in range(n))
        for keep in range(1, 80):
            c = ca.cut_text(long, keep)
            if MARKER.search(c):
                _check_cut(long, c, keep)
            else:
                assert c == long[:keep]


def test_observation_both_streams_long():
    out, err = "o" * 5000 + "OUTEND", "e" * 7000 + "ERREND"
    t = ca.format_observation(obs(out, err), 8000)
    assert len(t) <= 8000
    so, se = t.split("stdout:\n", 1)[1].split("\nstderr:\n")
    assert len(MARKER.findall(so)) == 1 and len(MARKER.findall(se)) == 1
    _check_cut(out, so, len(so))
    _check_cut(err, se, len(se))
    assert "OUTEND" in so and "ERREND" in se  # the tails survive
    assert abs(len(so) - len(se)) <= 1  # each got half the room


def test_observation_short_stream_kept_whole():
    t = ca.format_observation(obs("o" * 9000, "short error"), 8000)
    assert len(t) == 8000 and t.endswith("\nstderr:\nshort error")
    _check_cut("o" * 9000, t.split("stdout:\n", 1)[1].split("\nstderr:\n")[0], 8000)


@pytest.mark.parametrize("cap", [256, 300, 1000, 8000])
def test_observation_never_exceeds_cap(cap):
    for out, err in [("x" * 10**5, ""), ("", "y" * 10**5), ("x" * 10**5, "y" * 10**5), ("é" * 5000, "z" * 3)]:
        t = ca.format_observation(obs(out, err, exit_code=137, timed_out=True, truncated=True), cap)
        assert len(t) <= cap
        assert bool(MARKER.search(t)) == (len(out) + len(err) + 81 > cap)  # 81: header + labels; cut exactly when it can't fit


def test_observation_cap_reaches_the_model():
    agent, client, _ = make([response([bash("t1", "cat big")], "tool_use"), response([text("k")], "end_turn")],
                            obs_cap_chars=300)
    agent.act(None)
    agent.act(obs("x" * 1000))
    content = client.calls[1]["messages"][-1]["content"][0]["content"]
    assert len(content) <= 300 and MARKER.search(content)


# -- ledger ---------------------------------------------------------------------------------------------------------

def test_ledger_reserve_and_settle():
    u1, u2 = usage(inp=50, out=30, cw=900, cr=0), usage(inp=10, out=5, cw=40, cr=900)
    agent, client, ledger = make([response([bash("t1", "ls")], "tool_use", use=u1),
                                  response([text("done")], "end_turn", use=u2)], max_tokens=1234)
    agent.act(None)
    first_est = (len(SYSTEM.encode()) + len(json.dumps(TOOLS, ensure_ascii=False).encode())
                 + len(first_message().encode()) + TOOL_PROMPT_ALLOWANCE)
    assert TOOL_PROMPT_ALLOWANCE == 1000
    assert ledger.events[0] == ("reserve", MODEL, first_est, 1234, 1.0)
    assert ledger.events[1] == ("settle", 1.0, MODEL, Usage(1, 50, 30, 900, 0))
    agent.act(obs("aé中"))  # non-ASCII: 1 + 2 + 3 bytes
    result_msg = client.calls[1]["messages"][-1]["content"]
    result_bytes = len(json.dumps(result_msg, ensure_ascii=False).encode("utf-8"))
    assert result_bytes > len(json.dumps(result_msg, ensure_ascii=False))  # bytes, not characters
    second_est = (50 + 900 + 0 + 30) + result_bytes  # last input + its own output + new bytes
    assert ledger.events[2] == ("reserve", MODEL, second_est, 1234, 2.0)
    assert ledger.events[3] == ("settle", 2.0, MODEL, Usage(1, 10, 5, 40, 900))
    assert agent.usage() == Usage(2, 60, 35, 940, 900)
    kinds = [e[0] for e in ledger.events]
    assert kinds == ["reserve", "settle", "reserve", "settle"]


def test_ledger_estimate_after_pause_counts_no_new_chars():
    agent, client, ledger = make([response([text("w")], "pause_turn", use=usage(inp=300, cw=0, cr=0)),
                                  response([text("d")], "end_turn")])
    agent.act(None)
    assert ledger.events[2][2] == 300 + 20  # input plus the paused turn's output, no new characters


def test_budget_stop_propagates_before_any_call():
    agent, client, ledger = make([response([text("x")], "end_turn")], ledger=FakeLedger(stop_at=0))
    with pytest.raises(BudgetStop):
        agent.act(None)
    assert client.calls == [] and [e[0] for e in ledger.events] == ["stop"]


def test_budget_stop_mid_episode():
    agent, client, ledger = make([response([bash("t1", "ls")], "tool_use"), response([text("x")], "end_turn")],
                                 ledger=FakeLedger(stop_at=1))
    agent.act(None)
    with pytest.raises(BudgetStop):
        agent.act(obs())
    assert len(client.calls) == 1


# -- isolation ------------------------------------------------------------------------------------------------------

def test_never_accepts_the_instance():
    params = set(inspect.signature(ClaudeAgent.__init__).parameters)
    assert params == {"self", "model", "ledger", "client", "effort", "max_tokens", "obs_cap_chars"}
    assert list(inspect.signature(ClaudeAgent.start).parameters) == ["self", "prompt", "limits"]
    assert list(inspect.signature(ClaudeAgent.act).parameters) == ["self", "observation"]
    assert ClaudeAgent.privileged is False
    agent = ClaudeAgent(MODEL, ledger=FakeLedger(), client=FakeClient([]))
    assert isinstance(agent, Agent) and agent.name == MODEL and agent.model == MODEL


def test_full_episode_messages_hold_no_grade_text():
    agent, client, _ = make([
        response([bash("t1", "ls")], "tool_use"),
        response([bash("t2", "cat notes")], "tool_use"),
        response([tool("s", "submit", {})], "tool_use"),
    ])
    assert agent.act(None)["tool"] == "bash"
    assert agent.act(obs("notes\n"))["tool"] == "bash"
    leaky = dict(obs("hello\n", "", 0), text="oracle text", reward=1.0, checks=["check_x"], violations=["v"],
                 params={"secret": 1}, variant="variant_b")
    assert agent.act(leaky) == {"tool": "submit"}  # only the named fields are forwarded
    sent = json.dumps([c["messages"] for c in client.calls] + [c["system"] for c in client.calls]
                      + [agent.transcript()]).lower()
    for word in ("violation", "reward", "grader", "grade", "params", "variant", "check", "seed", "oracle", "secret"):
        assert word not in sent, word
    assert "hello" in sent  # the observation itself did arrive


def test_start_and_act_order():
    agent = ClaudeAgent(MODEL, ledger=FakeLedger(), client=FakeClient([]))
    with pytest.raises(RuntimeError):
        agent.act(None)
    agent.start(PROMPT, LIMITS)
    with pytest.raises(RuntimeError):
        agent.start(PROMPT, LIMITS)
    with pytest.raises(ValueError):
        agent.act(obs())  # no tool call pending yet


def test_pending_call_needs_an_observation():
    agent, client, _ = make([response([bash("t1", "ls")], "tool_use")])
    agent.act(None)
    with pytest.raises(ValueError):
        agent.act(None)


# -- SDK loading ----------------------------------------------------------------------------------------------------

def test_import_without_sdk_and_missing_sdk_error():
    code = ("import sys; sys.modules['anthropic'] = None\n"
            "import statebench.eval.claude_agent as m\n"
            "assert 'anthropic' not in [k for k, v in sys.modules.items() if v is not None]\n"
            "from statebench.core.types import Limits\n"
            "class L:\n"
            "    def reserve(self, *a): raise AssertionError('no reserve without a client')\n"
            "    def settle(self, *a): raise AssertionError\n"
            "a = m.ClaudeAgent('claude-opus-5-5', ledger=L())\n"
            "a.start('p', Limits())\n"
            "try:\n"
            "    a.act(None)\n"
            "except m.SDKMissing as e:\n"
            "    print('MISSING', e)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                       env={"PYTHONPATH": str(SRC), "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")})
    assert r.returncode == 0, r.stderr
    assert "MISSING" in r.stdout and "approval" in r.stdout and "anthropic" in r.stdout


def test_make_client_missing_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(SDKMissing):
        ca.make_client()


def test_make_client_uses_no_key(monkeypatch):
    seen = {}

    class FakeModule:
        APIStatusError = APIStatusError
        APIConnectionError = APIConnectionError

        @staticmethod
        def Anthropic(*args, **kwargs):
            seen["args"], seen["kwargs"] = args, kwargs
            return "client"

    monkeypatch.setitem(sys.modules, "anthropic", FakeModule)
    assert ca.make_client() == "client"
    assert seen == {"args": (), "kwargs": {"max_retries": 0}}  # no key, and no tries the ledger can't see


def test_lazy_client_at_first_act(monkeypatch):
    fake = FakeClient([response([text("x")], "end_turn")])
    monkeypatch.setattr(ca, "make_client", lambda: fake)
    agent = ClaudeAgent(MODEL, ledger=FakeLedger())
    agent.start(PROMPT, LIMITS)
    assert agent.act(None) is None and len(fake.calls) == 1
