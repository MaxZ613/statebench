"""Agents by name: the scripted agents and the privileged rule (no Docker)."""

import pytest

from statebench.core.types import Limits
from statebench.eval import agents
from statebench.eval.cost import BudgetLedger, PriceError, Prices
from statebench.tasks.toy_sum import task as toy
from tests.eval._fakes import TEST_MODEL, fake_prices, install_stub


def _play(agent, limit=100):
    agent.start("prompt", Limits())
    out = []
    obs = None
    for _ in range(limit):
        a = agent.act(obs)
        if a is None:
            break
        out.append(a)
        obs = {"kind": "bash", "exit_code": 0, "stdout": "", "stderr": ""}
    return out


def test_oracle_replays_the_task_oracle_then_submits():
    inst = toy.generate(3)
    a = agents.build("oracle", instance=inst)
    assert a.privileged and a.model is None and a.name == "oracle"
    acts = _play(a)
    assert acts == [{"tool": "bash", "command": c} for c in toy.oracle(inst).commands] + [{"tool": "submit"}]
    assert a.usage().calls == 0 and a.transcript() == []


def test_null_stops_at_once():
    a = agents.build("null", instance=toy.generate(1))
    assert _play(a) == []


def test_random_is_reproducible_read_only_and_bounded():
    inst = toy.generate(2)
    a1 = _play(agents.build("random", instance=inst, attempt=0))
    a2 = _play(agents.build("random", instance=inst, attempt=0))
    a3 = _play(agents.build("random", instance=inst, attempt=1))
    assert a1 == a2 and a1 != a3
    assert 1 <= len(a1) <= min(inst.limits.max_steps, agents.RANDOM_MAX_STEPS)
    for act in a1:
        assert act["tool"] == "bash"
        cmd = act["command"]
        assert ">" not in cmd and "rm " not in cmd and "answer" not in cmd  # never writes anything
    # max_steps below 8 caps it
    from dataclasses import replace
    small = replace(inst, limits=Limits(max_steps=3))
    assert len(_play(agents.build("random", instance=small))) == 3


def test_random_seed_is_sha256_of_task_seed_attempt():
    import hashlib
    want = int.from_bytes(hashlib.sha256(b"toy_sum\x005\x002").digest(), "big")
    assert agents.random_seed("toy_sum", 5, 2) == want


def test_scripted_agents_need_the_instance():
    for name in agents.SCRIPTED:
        with pytest.raises(ValueError, match="needs the TaskInstance"):
            agents.build(name)
        assert agents.is_privileged(name)


def test_a_model_agent_never_receives_the_instance(monkeypatch):
    stub = install_stub(monkeypatch, [])
    led = BudgetLedger(1.0, fake_prices())
    with pytest.raises(ValueError, match="never receives the TaskInstance"):
        agents.build(f"claude:{TEST_MODEL}", instance=toy.generate(1), ledger=led)
    assert stub.BUILT == []
    a = agents.build(f"claude:{TEST_MODEL}", ledger=led, prices=fake_prices(), attempt=3, tasks_dir=None)
    assert not agents.is_privileged(f"claude:{TEST_MODEL}")
    assert stub.BUILT == [{"model": TEST_MODEL, "ledger": led, "effort": "medium"}]  # nothing else
    assert a.model == TEST_MODEL


def test_model_spec_effort_ledger_and_price():
    assert agents.parse_spec("claude:claude-opus-5-5:high") == {"kind": "model", "model": "claude-opus-5-5",
                                                                "effort": "high"}
    assert agents.parse_spec("claude:claude-haiku-4-5-20251001:think10000")["effort"] == "think10000"
    Prices.load().get("claude-haiku-4-5-20251001")  # it has a price, so it can run
    for bad in ("claude:claude-haiku-4-5-20251001", "claude:m:think10000", "claude:", "claude:m:x", "claude:m:high:extra", "gpt", ""):
        with pytest.raises(agents.SpecError):
            agents.parse_spec(bad)
    with pytest.raises(ValueError, match="ledger"):
        agents.build("claude:claude-opus-5-5")
    with pytest.raises(PriceError):
        agents.build("claude:claude-unknown-model", ledger=object(), prices=Prices.load())
    with pytest.raises(PriceError, match="no verified price"):
        agents.build("claude:m-null", ledger=object(), prices=fake_prices())


def test_the_model_agent_module_is_imported_lazily():
    import os
    import subprocess
    import sys
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
    code = ("import sys; import statebench.eval.agents, statebench.eval.run, statebench.eval.__main__; "
            "bad = [m for m in ('statebench.eval.claude_agent', 'anthropic', 'statebench.env') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    res = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": src}, capture_output=True,
                         text=True, timeout=60)
    assert res.returncode == 0, res.stdout + res.stderr
