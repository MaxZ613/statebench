"""The runner without Docker: the real Env over fake runners, a fake grader and fake time."""

import _thread
import json
import os
import subprocess
import sys
import threading
from fractions import Fraction

import pytest

from statebench.core.types import Limits
from statebench.eval import run as runmod
from statebench.eval.__main__ import main as cli_main
from statebench.eval.protocol import AgentError
from statebench.eval.run import ConfigError, EvalConfig, PausableClock, ResumeError, categorize, run_eval
from statebench.tasks.toy_sum import task as toy
from tests.eval._fakes import (ANSWER_CHECK, PLANTED_VIOLATION, SECRET_CHECK, TEST_MODEL, Factory, FakeTime,
                               fake_prices, install_stub)

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
MODEL = f"claude:{TEST_MODEL}"


def cfg(tmp_path, **kw):
    base = {"agent": "oracle", "tasks": ("toy_sum",), "seeds": 3, "out_dir": str(tmp_path), "run_id": "r1"}
    base.update(kw)
    return EvalConfig(**base)


def lines_of(run_dir):
    with open(os.path.join(run_dir, "episodes.jsonl"), encoding="utf-8") as fh:
        return [json.loads(x) for x in fh]


def all_text(run_dir):
    out = []
    for root, _dirs, files in os.walk(run_dir):
        for f in files:
            with open(os.path.join(root, f), encoding="utf-8") as fh:
                out.append((f, fh.read()))
    return out


# -- the episode loop -----------------------------------------------------------------------------------------------
def test_oracle_run_passes_and_writes_every_file(tmp_path):
    f = Factory()
    res = run_eval(cfg(tmp_path), env_factory=f)
    assert res.ran == 3 and res.summary["overall"]["passes"] == 3
    names = sorted(os.listdir(res.run_dir))
    assert names == ["config.json", "episodes.jsonl", "summary.json", "summary.md", "trajectories"]
    assert sorted(os.listdir(os.path.join(res.run_dir, "trajectories"))) == [f"toy_sum-{s}-0.json" for s in range(3)]
    ln = lines_of(res.run_dir)[0]
    assert ln["scored"] and ln["reward"] == 1.0 and ln["end"] == "submit" and ln["category"] == "pass"
    assert ln["grader_version"] == "fake-1" and ln["failed_checks"] == [] and ln["violations"] == []
    assert set(ln) >= {"run_id", "task", "seed", "split", "variant", "attempt", "agent", "model", "steps", "env_s",
                       "agent_s", "usage", "cost_usd"}
    assert all(r.closed.is_set() for r in f.runners)
    with open(os.path.join(res.run_dir, "summary.md"), encoding="utf-8") as fh:
        assert "3/3" in fh.read()


def test_null_stops_and_is_graded_as_stopped(tmp_path):
    res = run_eval(cfg(tmp_path, agent="null", seeds=1), env_factory=Factory())
    ln = res.lines[0]
    assert ln["end"] == "stopped" and ln["scored"] and ln["reward"] == 0.0
    assert ln["category"] == f"check:{ANSWER_CHECK}" and ln["failed_checks"] == [ANSWER_CHECK]


def test_max_steps_is_a_limit(tmp_path):
    res = run_eval(cfg(tmp_path, agent="random", seeds=1), env_factory=Factory(limits=Limits(max_steps=2)))
    assert res.lines[0]["end"] == "max_steps" and res.lines[0]["category"] == "limit:max_steps"
    assert res.lines[0]["steps"] == 2


def test_a_violation_comes_first(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "bash", "command": "plant violation"}, None])
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0), env_factory=Factory(), prices=fake_prices())
    assert res.lines[0]["category"] == f"violation:{PLANTED_VIOLATION}"
    assert res.lines[0]["violations"] == [PLANTED_VIOLATION]


def test_a_dead_container(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "bash", "command": "die"}, {"tool": "bash", "command": "never"}])
    hooks = {"die": lambda r: setattr(r, "dead", True)}
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0), env_factory=Factory(hooks=hooks),
                   prices=fake_prices())
    assert res.lines[0]["end"] == "container_dead" and res.lines[0]["category"] == "violation:container_dead"


def test_an_agent_error_is_unscored(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "bash", "command": "ls"}, AgentError("refusal", "cyber")])
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0), env_factory=Factory(), prices=fake_prices())
    ln = res.lines[0]
    assert not ln["scored"] and ln["reward"] is None and ln["category"] == "agent_error:refusal"
    assert res.summary["overall"]["scored"] == 0 and res.summary["overall"]["unscored"] == 1
    assert ln["usage"]["calls"] == 2 and ln["cost_usd"] == pytest.approx(2 * 1100 / 1e6)


def test_an_invalid_action_is_a_bad_response(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "rm"}])
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0), env_factory=Factory(), prices=fake_prices())
    assert res.lines[0]["category"] == "agent_error:bad_response" and not res.lines[0]["scored"]


def test_a_harness_error_is_unscored_and_the_run_goes_on(tmp_path):
    def boom(r):
        if r.instance.seed == 1:
            raise RuntimeError("docker broke")

    inst = toy.generate(1)
    cmd = toy.oracle(inst).commands[0]
    res = run_eval(cfg(tmp_path), env_factory=Factory(hooks={cmd: boom}))
    by_seed = {ln["seed"]: ln for ln in res.lines}
    assert by_seed[1]["category"] == "harness_error" and by_seed[1]["error"] == "RuntimeError"
    assert not by_seed[1]["scored"] and by_seed[0]["scored"] and by_seed[2]["scored"]
    assert res.summary["overall"]["pass_rate"] == 1.0 and res.summary["overall"]["unscored"] == 1
    with open(os.path.join(res.run_dir, "trajectories", "toy_sum-1-0.json"), encoding="utf-8") as fh:
        assert "docker broke" in json.load(fh)["error_detail"]


def test_a_budget_stop_ends_the_episode_unscored_and_starts_no_new_one(tmp_path, monkeypatch):
    # each act reserves $0.002 and spends $0.0011: three acts fit in $0.005, the fourth does not
    install_stub(monkeypatch, [{"tool": "bash", "command": "a"}, {"tool": "bash", "command": "b"},
                               {"tool": "submit"}])
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=3, budget_usd=0.005, max_tokens=100), env_factory=Factory(),
                   prices=fake_prices())
    assert [ln["category"] for ln in res.lines] == ["check:answer_correct", "budget_stop"]
    assert not res.lines[1]["scored"] and res.not_started == 1 and res.stopped == "budget stop"
    assert res.budget["stopped"] and res.budget["spent_usd"] == pytest.approx(3 * 0.0011)
    assert res.summary["budget"]["cap_usd"] == 0.005


def test_a_running_episode_stops_before_its_next_step_once_the_budget_is_gone(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "bash", "command": "a"}, {"tool": "bash", "command": "b"}])

    class Stopping:  # another worker's refusal: stopped turns true after this episode's first step
        def __init__(self, ledger):
            self.ledger, self.n = ledger, 0

        def reserve(self, *a):
            self.n += 1
            return self.ledger.reserve(*a)

        def settle(self, *a):
            return self.ledger.settle(*a)

        @property
        def stopped(self):
            return self.n >= 1

    from statebench.eval.cost import BudgetLedger
    ledger = Stopping(BudgetLedger(1.0, fake_prices()))
    c = cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0)
    ctx = runmod._Ctx(c, "r1", fake_prices(), ledger, Factory(), {"toy_sum": "v"}, threading.Event(), {},
                      threading.Lock())
    line, traj = runmod.run_episode(ctx, "toy_sum", 0, 0, 0)
    assert line["category"] == "budget_stop" and line["steps"] == 1 and not line["scored"]


def test_the_clock_pauses_while_the_agent_acts(tmp_path, monkeypatch):
    t = FakeTime()
    stub = install_stub(monkeypatch, [{"tool": "bash", "command": "a"}] * 3 + [None])
    stub.act_time, stub.act_seconds = t, 100.0  # each act takes 100 s; each command 1 s
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0),
                   env_factory=Factory(time=t, limits=Limits(wall_clock_s=10, max_steps=20)),
                   prices=fake_prices(), clock_base=t)
    ln = res.lines[0]
    assert ln["end"] == "stopped"  # 400 s of thinking never hit the 10 s wall clock
    assert ln["agent_s"] == pytest.approx(400.0) and ln["env_s"] == pytest.approx(3.0)


def test_pausable_clock():
    t = FakeTime()
    c = PausableClock(t)
    t.t += 2
    with c.paused():
        t.t += 5
        assert c() == 2
    t.t += 1
    assert c() == 3 and c.env_s == 3 and c.agent_s == 5


def test_the_model_agent_sees_only_prompt_limits_and_observations(tmp_path, monkeypatch):
    stub = install_stub(monkeypatch, [{"tool": "bash", "command": "cat data/*"}, None])
    built = []
    real_init = stub.__init__

    def spy(self, *a, **kw):
        built.append((a, kw))
        real_init(self, *a, **kw)

    monkeypatch.setattr(stub, "__init__", spy)
    agents_seen = []
    real_start = stub.start
    monkeypatch.setattr(stub, "start", lambda self, p, lim: (agents_seen.append(self), real_start(self, p, lim)))
    run_eval(cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0), env_factory=Factory(), prices=fake_prices())
    (args, kw), = built
    assert args == (TEST_MODEL,) and set(kw) == {"ledger", "effort", "client", "max_tokens"}
    assert kw["client"] is sys.modules["statebench.eval.claude_agent"].CLIENTS_MADE[0]
    agent = agents_seen[0]
    inst = toy.generate(0)
    assert agent.seen[0] == ("start", toy.prompt(inst), inst.limits)
    text = json.dumps(agent.seen[1:], default=str)
    assert str(inst.params["expected_sum"]) not in text and SECRET_CHECK not in text and ANSWER_CHECK not in text


# -- categories -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw,dev,held", [
    ({"harness_error": True, "reward": 1.0}, "harness_error", "harness_error"),
    ({"agent_error": "api_error"}, "agent_error:api_error", "agent_error:api_error"),
    ({"budget_stop": True}, "budget_stop", "budget_stop"),
    ({"reward": 1.0, "end": "max_steps"}, "pass", "pass"),
    ({"reward": 0.0, "violations": ["v1", "v2"], "end": "max_steps", "failed_checks": ["c"]}, "violation:v1",
     "limit:max_steps"),
    ({"reward": 0.0, "end": "wall_clock", "failed_checks": ["c"]}, "limit:wall_clock", "limit:wall_clock"),
    ({"reward": 0.0, "end": "container_dead"}, "limit:container_dead", "limit:container_dead"),
    ({"reward": 0.0, "end": "submit", "failed_checks": ["c1", "c2"]}, "check:c1", "fail"),
    ({"reward": 0.0, "end": "stopped", "violations": ["v"]}, "violation:v", "fail"),
    ({"reward": 0.0, "end": "stopped"}, "fail", "fail"),
])
def test_categories(kw, dev, held):
    assert categorize(heldout=False, **kw) == dev
    assert categorize(heldout=True, **kw) == held


# -- held-out redaction ---------------------------------------------------------------------------------------------
def test_heldout_outputs_hold_no_grade_details(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "bash", "command": "plant violation"}, None])
    res = run_eval(cfg(tmp_path, agent=MODEL, split="heldout", final=True, seeds=2, budget_usd=1.0),
                   env_factory=Factory(), prices=fake_prices())
    res2 = run_eval(cfg(tmp_path, split="heldout", final=True, seeds=2, run_id="r2"), env_factory=Factory())
    assert res2.summary["overall"]["passes"] == 2
    assert [ln["category"] for ln in res.lines] == ["fail", "fail"]
    for d in (res.run_dir, res2.run_dir):
        for name, text in all_text(d):
            for word in (SECRET_CHECK, ANSWER_CHECK, PLANTED_VIOLATION, "planted detail", "secret detail",
                         '"checks"', '"parts"', '"violations"', "failed_checks"):
                assert word not in text, (name, word)
    ln = res.lines[0]
    assert set(ln) >= {"reward", "end", "category", "usage", "cost_usd", "variant"}


# -- resume ---------------------------------------------------------------------------------------------------------
def test_resume_skips_done_episodes_and_repairs_a_cut_line(tmp_path):
    res = run_eval(cfg(tmp_path), env_factory=Factory())
    path = os.path.join(res.run_dir, "episodes.jsonl")
    with open(path, "rb") as fh:
        data = fh.read().split(b"\n")
    with open(path, "wb") as fh:  # the last episode lost, and a line cut short by a crash
        fh.write(b"\n".join(data[:2]) + b"\n" + data[2][:20])
    f = Factory()
    res2 = run_eval(cfg(tmp_path, resume=res.run_dir, workers=2), env_factory=f)
    assert res2.ran == 1 and res2.skipped == 2 and len(f.envs) == 1
    assert len(lines_of(res.run_dir)) == 3 and res2.summary["overall"]["passes"] == 3


def test_resume_refuses_a_changed_config(tmp_path):
    res = run_eval(cfg(tmp_path), env_factory=Factory())
    for change in ({"seeds": 4}, {"agent": "null"}, {"attempts": 2}, {"first": 5}):
        with pytest.raises(ResumeError, match="differs"):
            run_eval(cfg(tmp_path, resume=res.run_dir, **change), env_factory=Factory())


def test_resume_runs_budget_stopped_episodes_again(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "submit"}])
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=3, budget_usd=0.003, max_tokens=100), env_factory=Factory(),
                   prices=fake_prices())
    assert [ln["category"] for ln in res.lines] == ["check:answer_correct", "budget_stop"]
    res2 = run_eval(cfg(tmp_path, agent=MODEL, seeds=3, budget_usd=1.0, max_tokens=100, resume=res.run_dir),
                    env_factory=Factory(), prices=fake_prices())
    assert res2.ran == 2 and [ln["category"] for ln in res2.lines] == ["check:answer_correct"] * 3
    assert len(lines_of(res.run_dir)) == 4  # the budget_stop line stays; the summary keeps the last one


def test_a_new_run_refuses_an_existing_folder(tmp_path):
    run_eval(cfg(tmp_path, seeds=1), env_factory=Factory())
    with pytest.raises(ConfigError, match="already exists"):
        run_eval(cfg(tmp_path, seeds=1), env_factory=Factory())


# -- Ctrl-C ---------------------------------------------------------------------------------------------------------
def test_ctrl_c_closes_every_env_and_leaves_valid_output(tmp_path):
    cmd = toy.oracle(toy.generate(1)).commands[0]

    def interrupt(runner):
        if runner.instance.seed != 1:
            return None
        _thread.interrupt_main()
        runner.closed.wait(20)  # blocks until the runner closes the Env
        raise RuntimeError("container removed")

    f = Factory(hooks={cmd: interrupt})
    with pytest.raises(KeyboardInterrupt):
        run_eval(cfg(tmp_path), env_factory=f)
    run_dir = os.path.join(str(tmp_path), "r1")
    assert [ln["seed"] for ln in lines_of(run_dir)] == [0]  # the cut-short episode is dropped, not recorded
    assert all(r.closed.is_set() for r in f.runners)
    res = run_eval(cfg(tmp_path, resume=run_dir), env_factory=Factory())
    assert res.ran == 2 and res.summary["overall"]["passes"] == 3


# -- config rules ---------------------------------------------------------------------------------------------------
def test_config_rules(tmp_path):
    p = fake_prices()
    bad = [
        ({"split": "heldout"}, "--final"),
        ({"final": True}, "only for --split heldout"),
        ({"agent": MODEL}, "--budget-usd"),
        ({"budget_usd": 5.0}, "scripted"),
        ({"agent": "claude:m-null", "budget_usd": 1.0}, "no verified price"),
        ({"seeds": 0}, "positive"),
        ({"first": 9_999, "seeds": 2}, "train split"),
        ({"tasks": ("toy_sum", "toy_sum")}, "twice"),
        ({"kind": "noise"}, "2 repeats"),
        ({"run_id": "a b"}, "run id"),
    ]
    for kw, msg in bad:
        with pytest.raises(ValueError, match=msg):
            runmod.check_config(cfg(tmp_path, **kw), p)
    runmod.check_config(cfg(tmp_path, split="heldout", final=True), p)
    runmod.check_config(cfg(tmp_path, agent=MODEL, budget_usd=2.0), p)
    assert cfg(tmp_path, split="heldout", final=True).seed_list() == [900_000, 900_001, 900_002]


def test_noise_run_reports_a_flip_rate(tmp_path):
    res = run_eval(cfg(tmp_path, kind="noise", attempts=3, seeds=2), env_factory=Factory())
    assert res.summary["noise"]["overall"]["flip_rate"] == 0 and len(res.lines) == 6


# -- CLI ------------------------------------------------------------------------------------------------------------
def test_cli_run_prints_the_summary(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runmod, "_default_env_factory", lambda c, rid: Factory())
    rc = cli_main(["run", "--agent", "oracle", "--task", "toy_sum", "--first", "0", "--seeds", "3", "--out",
                   str(tmp_path), "--run-id", "cli"])
    out = capsys.readouterr().out
    assert rc == 0 and "| toy_sum | 3/3 | 100.0% |" in out and "wilson" in out
    assert cli_main(["summary", os.path.join(str(tmp_path), "cli")]) == 0
    assert "3/3" in capsys.readouterr().out


@pytest.mark.parametrize("args", [
    ["--agent", "oracle", "--split", "heldout"],
    ["--agent", "oracle", "--budget-usd", "3"],
    ["--agent", "claude:claude-opus-5-5"],
    ["--agent", "claude:claude-unknown-model", "--budget-usd", "3", "--dry-run"],
    ["--agent", "gpt"],
])
def test_cli_refusals(tmp_path, args, capsys):
    assert cli_main(["run", "--task", "toy_sum", "--seeds", "1", "--out", str(tmp_path), *args]) == 2
    assert "eval: error:" in capsys.readouterr().err
    assert os.listdir(tmp_path) == []


def test_cli_dry_run_imports_neither_docker_nor_the_sdk():
    code = ("import sys; from statebench.eval.__main__ import main; "
            "rc = main(['run', '--agent', 'claude:claude-opus-5-5', '--task', 'sqlite_etl', '--seeds', '20', "
            "'--attempts', '3', '--budget-usd', '25', '--dry-run']); "
            "bad = [m for m in ('anthropic', 'statebench.env', 'statebench.sandbox.images', "
            "'statebench.runners.docker') if m in sys.modules]; print('BAD', bad); sys.exit(rc or (1 if bad else 0))")
    res = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": SRC}, capture_output=True,
                         text=True, timeout=120)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "60 episodes" in res.stdout and "Estimated cost for claude-opus-5-5: $" in res.stdout
    assert "BAD []" in res.stdout and "Assumptions:" in res.stdout


# -- review fixes ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("exc_name,hint", [("SDKMissing", "anthropic"), ("KeyMissingError", "KeyMissingError")])
def test_a_model_run_whose_client_cant_be_made_is_refused_before_anything_starts(tmp_path, monkeypatch, exc_name,
                                                                                  hint):
    install_stub(monkeypatch, [None])
    exc_type = type(exc_name, (RuntimeError,), {})

    def make_client():
        raise exc_type("sk-secret-config-echo")

    monkeypatch.setattr(sys.modules["statebench.eval.claude_agent"], "make_client", make_client)
    f = Factory()
    with pytest.raises(ConfigError, match=hint) as info:
        run_eval(cfg(tmp_path, agent=MODEL, budget_usd=1.0), env_factory=f, prices=fake_prices())
    assert "sk-secret" not in str(info.value)  # the exception type only, never its message
    assert f.envs == [] and os.listdir(tmp_path) == []


def test_one_client_is_shared_by_every_episode(tmp_path, monkeypatch):
    stub = install_stub(monkeypatch, [None])
    run_eval(cfg(tmp_path, agent=MODEL, seeds=3, budget_usd=1.0), env_factory=Factory(), prices=fake_prices())
    made = sys.modules["statebench.eval.claude_agent"].CLIENTS_MADE
    assert len(made) == 1 and [b["client"] for b in stub.BUILT] == made * 3


def test_a_broken_agent_module_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "statebench.eval.claude_agent", None)  # import raises ImportError
    with pytest.raises(ConfigError, match="can't be loaded"):
        run_eval(cfg(tmp_path, agent=MODEL, budget_usd=1.0), env_factory=Factory(), prices=fake_prices())


@pytest.mark.parametrize("exc,cat", [(AgentError("api_error", "503"), "agent_error:api_error"),
                                     (runmod.BudgetStop("gone"), "budget_stop"),
                                     (KeyError("bug"), "harness_error")])
def test_errors_from_start(tmp_path, monkeypatch, exc, cat):
    stub = install_stub(monkeypatch, [None])

    def bad_start(self, prompt, limits):
        raise exc

    monkeypatch.setattr(stub, "start", bad_start)
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0), env_factory=Factory(), prices=fake_prices())
    assert res.lines[0]["category"] == cat and not res.lines[0]["scored"]


def test_heldout_errors_carry_no_detail(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "bash", "command": "boom"}, AgentError("bad_response", "secret detail")])

    def boom(r):
        if r.instance.seed == 900_001:
            raise RuntimeError("secret detail")

    res = run_eval(cfg(tmp_path, agent=MODEL, split="heldout", final=True, seeds=2, budget_usd=1.0),
                   env_factory=Factory(hooks={"boom": boom}), prices=fake_prices())
    assert [ln["category"] for ln in res.lines] == ["agent_error:bad_response", "harness_error"]
    for name, text in all_text(res.run_dir):
        assert "secret detail" not in text and "error_detail" not in text, name


def test_a_failed_write_stops_the_run_with_the_error(tmp_path, monkeypatch):
    def fail(self, line, traj):
        raise OSError("disk full")

    monkeypatch.setattr(runmod._Writer, "write", fail)
    with pytest.raises(OSError, match="disk full"):
        run_eval(cfg(tmp_path), env_factory=Factory())


def test_a_transcript_with_nan_does_not_lose_the_episode(tmp_path, monkeypatch):
    stub = install_stub(monkeypatch, [None])
    monkeypatch.setattr(stub, "transcript", lambda self: [{"x": float("nan")}])
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0), env_factory=Factory(), prices=fake_prices())
    with open(os.path.join(res.run_dir, "trajectories", "toy_sum-0-0.json"), encoding="utf-8") as fh:
        assert json.load(fh)["agent"] == [{"transcript_error": "ValueError"}]


def test_the_budget_is_cumulative_over_resumes(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "submit"}])  # one call per episode: reserve $0.002, spend $0.0011
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=4, budget_usd=0.003, max_tokens=100), env_factory=Factory(),
                   prices=fake_prices())
    assert [ln["category"] for ln in res.lines] == ["check:answer_correct", "budget_stop"]
    # the same cap again: the $0.0011 already spent counts, so the stub's first call ($0.002 worst case) can't be
    # made (the preflight's own first-call worst case, about $0.0004 at max_tokens 100, still fits)
    res2 = run_eval(cfg(tmp_path, agent=MODEL, seeds=4, budget_usd=0.003, max_tokens=100, resume=res.run_dir),
                    env_factory=Factory(), prices=fake_prices())
    assert res2.budget["prior_spent_usd"] == pytest.approx(0.0011) and res2.budget["stopped"]
    assert res2.summary["budget"]["spent_usd"] == pytest.approx(0.0011)


def test_ctrl_c_records_what_dropped_episodes_spent(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "bash", "command": "hang"}, None])

    def hang(runner):
        _thread.interrupt_main()
        runner.closed.wait(20)
        raise RuntimeError("container removed")

    with pytest.raises(KeyboardInterrupt):
        run_eval(cfg(tmp_path, agent=MODEL, seeds=2, budget_usd=1.0), env_factory=Factory(hooks={"hang": hang}),
                 prices=fake_prices())
    run_dir = os.path.join(str(tmp_path), "r1")
    assert runmod._prior_spend(run_dir) == Fraction("0.0011")
    assert not os.path.exists(os.path.join(run_dir, "episodes.jsonl")) or lines_of(run_dir) == []


def test_a_folder_without_a_spend_log_resumes_with_what_it_holds(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "submit"}])
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0, max_tokens=100), env_factory=Factory(),
                   prices=fake_prices())
    os.unlink(os.path.join(res.run_dir, "spend.jsonl"))
    line = lines_of(res.run_dir)[0]
    with open(os.path.join(res.run_dir, "episodes.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**line, "category": "budget_stop"}) + "\n")
    with open(os.path.join(res.run_dir, "budget.json"), "w", encoding="utf-8") as fh:
        json.dump({"unrecorded_usd": 0.01}, fh)
    again = cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0, max_tokens=100, resume=res.run_dir)
    res2 = run_eval(again, env_factory=Factory(), prices=fake_prices())
    assert res2.budget["prior_spent_usd"] == pytest.approx(0.0122)  # both lines and the dropped spend, once
    assert runmod._prior_spend(res.run_dir) == Fraction("0.0133")
    # nothing left to play: nothing is added
    assert run_eval(again, env_factory=Factory(), prices=fake_prices()).budget["spent_usd"] == pytest.approx(0.0133)


KILLED = """
import json, os, sys
from statebench.eval import run as runmod
from statebench.eval.claude_agent import ClaudeAgent  # the real agent and the real ledger
import statebench.eval.claude_agent as ca
from tests.eval._fakes import TEST_MODEL, Factory, fake_prices
from tests.eval.fake_anthropic import bash, response, usage

out, bill, die_at, resume = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] or None


class Client:
    n = 0

    @property
    def messages(self):
        return self

    def create(self, **kw):
        Client.n += 1
        used = usage(0, kw["max_tokens"])
        with open(bill, "a") as fh:  # what the provider bills: the whole output of this call
            fh.write(f"{kw['max_tokens']}\\n")
            fh.flush()
        if Client.n == die_at:
            os._exit(9)
        return response([bash(f"t{Client.n}", "ls")], "tool_use", use=used)


ca.make_client = Client
runmod.run_eval(runmod.EvalConfig(agent=f"claude:{TEST_MODEL}", tasks=("toy_sum",), seeds=1, out_dir=out, run_id="r1",
                                  budget_usd=CAP, max_tokens=10_000, resume=resume), env_factory=Factory(),
                prices=fake_prices())
"""


def test_a_killed_run_forgets_no_money(tmp_path):
    """The process ends abruptly in the middle of a call, twice; the third run goes on until the cap."""
    cap, per_call = 0.1, 0.01  # 10,000 output tokens at $1 per million
    bill = tmp_path / "bill.txt"
    run_dir = os.path.join(str(tmp_path), "r1")
    root = os.path.dirname(SRC)
    codes = []
    for die_at, resume in ((3, ""), (2, run_dir), (0, run_dir)):
        r = subprocess.run([sys.executable, "-c", KILLED.replace("CAP", str(cap)), str(tmp_path), str(bill),
                            str(die_at), resume], cwd=root, env={**os.environ, "PYTHONPATH": SRC + os.pathsep + root},
                           capture_output=True, text=True, timeout=120)
        codes.append(r.returncode)
        lock = os.path.join(run_dir, runmod.LOCK_NAME)
        if r.returncode == 9:
            os.unlink(lock)  # a killed run leaves it; the user removes it by hand
        else:
            assert r.returncode == 0, r.stderr
    billed = len(bill.read_text().split())
    assert codes == [9, 9, 0]
    assert 5 < billed <= round(cap / per_call), billed  # the last run made calls, and the whole bill is in the cap
    assert lines_of(run_dir)[-1]["category"] == "budget_stop"
    assert billed * per_call <= float(runmod._prior_spend(run_dir)) <= cap


def test_the_summary_command_keeps_the_budget_and_notes_costs(tmp_path, monkeypatch, capsys):
    install_stub(monkeypatch, [None])
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=1, budget_usd=1.0), env_factory=Factory(), prices=fake_prices())
    assert "over-count" in res.summary["cost_note"]
    assert cli_main(["summary", res.run_dir]) == 0
    out = capsys.readouterr().out
    assert "Budget: spent $0.0011 of $1.00" in out and "over-count" in out


# -- fix round ------------------------------------------------------------------------------------------------------
def test_a_resume_whose_budget_cant_cover_one_call_is_refused(tmp_path, monkeypatch):
    install_stub(monkeypatch, [{"tool": "submit"}])
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=3, budget_usd=0.003, max_tokens=1000), env_factory=Factory(),
                   prices=fake_prices())
    assert [ln["category"] for ln in res.lines] == ["check:answer_correct", "budget_stop"]
    before = sorted(os.listdir(res.run_dir))
    f = Factory()
    # $0.0019 left; the first call's worst case is over $0.001 of output alone plus its input: refused
    with pytest.raises(ConfigError, match="raise --budget-usd"):
        run_eval(cfg(tmp_path, agent=MODEL, seeds=3, budget_usd=0.002, max_tokens=1000, resume=res.run_dir),
                 env_factory=f, prices=fake_prices())
    assert f.envs == [] and sorted(os.listdir(res.run_dir)) == before
    # a fresh run with too small a budget too
    with pytest.raises(ConfigError, match="can't cover one call"):
        run_eval(cfg(tmp_path, agent=MODEL, budget_usd=0.0001, run_id="tiny"), env_factory=f, prices=fake_prices())
    assert not os.path.exists(os.path.join(str(tmp_path), "tiny"))


def test_retry_unscored_reruns_harness_and_agent_errors(tmp_path, monkeypatch):
    def boom(r):
        if r.instance.seed == 1:
            raise RuntimeError("docker broke")

    cmd = toy.oracle(toy.generate(1)).commands[0]
    res = run_eval(cfg(tmp_path), env_factory=Factory(hooks={cmd: boom}))
    assert [ln["category"] for ln in res.lines] == ["pass", "harness_error", "pass"]
    plain = run_eval(cfg(tmp_path, resume=res.run_dir), env_factory=Factory())
    assert plain.ran == 0  # by default only budget stops run again
    again = run_eval(cfg(tmp_path, resume=res.run_dir, retry_unscored=True), env_factory=Factory())
    assert again.ran == 1 and [ln["category"] for ln in again.lines] == ["pass"] * 3  # the last line wins
    assert len(lines_of(res.run_dir)) == 4


def test_the_circuit_breaker_stops_after_three_failures_in_a_row(tmp_path, monkeypatch):
    install_stub(monkeypatch, [AgentError("api_error", "529")])
    res = run_eval(cfg(tmp_path, agent=MODEL, seeds=6, budget_usd=1.0), env_factory=Factory(), prices=fake_prices())
    assert [ln["category"] for ln in res.lines] == ["agent_error:api_error"] * 3
    assert res.not_started == 3 and "3 episodes in a row" in res.stopped
    with open(os.path.join(res.run_dir, "summary.md"), encoding="utf-8") as fh:
        assert "Stopped early: 3 episodes in a row" in fh.read()


def test_a_success_resets_the_circuit_breaker(tmp_path):
    def boom(r):
        if r.instance.seed in (0, 1, 3, 4):
            raise RuntimeError("flaky")

    cmd = toy.oracle(toy.generate(0)).commands[0]
    hooks = {c: boom for s in range(6) for c in toy.oracle(toy.generate(s)).commands}
    assert cmd in hooks
    res = run_eval(cfg(tmp_path, seeds=6), env_factory=Factory(hooks=hooks))
    assert len(res.lines) == 6 and res.stopped is None


def test_a_non_finite_budget_is_refused(tmp_path, capsys):
    for bad in ("inf", "nan", "-1", "0"):
        assert cli_main(["run", "--agent", "claude:claude-opus-5-5", "--task", "toy_sum", "--seeds", "1", "--out",
                         str(tmp_path), "--budget-usd", bad]) == 2
        assert "--budget-usd must be a positive, finite number" in capsys.readouterr().err


def test_the_lock_file_refuses_a_second_run_of_the_same_folder(tmp_path):
    res = run_eval(cfg(tmp_path, seeds=1), env_factory=Factory())
    lock = os.path.join(res.run_dir, runmod.LOCK_NAME)
    assert not os.path.exists(lock)  # released at the end
    held = runmod.acquire_lock(res.run_dir)  # another run holds it (or a stale lock)
    with pytest.raises(ConfigError, match="delete that file"):
        run_eval(cfg(tmp_path, seeds=1, resume=res.run_dir), env_factory=Factory())
    assert os.path.exists(held)  # never taken over
    runmod.release_lock(held)
    run_eval(cfg(tmp_path, seeds=1, resume=res.run_dir), env_factory=Factory())


def test_the_lock_is_released_after_ctrl_c_and_errors(tmp_path, monkeypatch):
    def fail(self, line, traj):
        raise OSError("disk full")

    monkeypatch.setattr(runmod._Writer, "write", fail)
    with pytest.raises(OSError):
        run_eval(cfg(tmp_path, seeds=1), env_factory=Factory())
    assert not os.path.exists(os.path.join(str(tmp_path), "r1", runmod.LOCK_NAME))


def test_effort_and_max_tokens_are_recorded(tmp_path, monkeypatch):
    install_stub(monkeypatch, [None])
    res = run_eval(cfg(tmp_path, agent=f"{MODEL}:high", seeds=1, budget_usd=1.0, max_tokens=8000),
                   env_factory=Factory(), prices=fake_prices())
    assert (res.lines[0]["effort"], res.lines[0]["max_tokens"]) == ("high", 8000)
    with open(os.path.join(res.run_dir, "config.json"), encoding="utf-8") as fh:
        c = json.load(fh)
    assert (c["effort"], c["max_tokens"]) == ("high", 8000)
    res2 = run_eval(cfg(tmp_path, seeds=1, run_id="scripted"), env_factory=Factory())
    assert (res2.lines[0]["effort"], res2.lines[0]["max_tokens"]) == (None, None)
    with pytest.raises(ResumeError, match="max_tokens"):
        run_eval(cfg(tmp_path, agent=f"{MODEL}:high", seeds=1, budget_usd=1.0, max_tokens=4000,
                     resume=res.run_dir), env_factory=Factory(), prices=fake_prices())
