"""SFT export: every filter, pairing, the thinking flag, determinism and malformed input (``statebench.export.sft``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from statebench.eval.claude_agent import SYSTEM, TOOLS
from statebench.export import sft

RUN_ID = "20261201-000000-claude-test-aaaaaa"


def _bash(i: str, cmd: str) -> dict:
    return {"type": "tool_use", "id": i, "name": "bash", "input": {"command": cmd}, "caller": {"type": "direct"}}


def _result(i: str, text: str) -> dict:
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": text}]}


def good_transcript() -> list:
    return [
        {"role": "user", "content": "Fix the bug. Limits: 60 steps."},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "sig"},
                                           {"type": "text", "text": "Looking."}, _bash("t1", "ls")]},
        _result("t1", "exit code: 0\nstdout:\nREADME"),
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "plan it", "signature": "s2"},
                                           _bash("t2", "echo é")]},
        _result("t2", "exit code: 0\nstdout:\né"),
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t3", "name": "submit", "input": {},
                                           "caller": {"type": "direct"}}]},
    ]


def make_line(task="toy", seed=0, attempt=0, **kw) -> dict:
    line = {"run_id": RUN_ID, "task": task, "seed": seed, "attempt": attempt, "split": "dev", "scored": True,
            "reward": 1.0, "end": "submit", "model": "claude-test", "grader_version": "toy-1", "category": "pass"}
    line.update(kw)
    return line


def make_run(root: Path, name: str, episodes: list, *, write_traj: bool = True) -> Path:
    """``episodes``: list of (line, transcript) pairs."""
    run = root / name
    (run / "trajectories").mkdir(parents=True)
    with open(run / "episodes.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for line, transcript in episodes:
            fh.write(json.dumps(line, sort_keys=True) + "\n")
            if write_traj:
                traj = {"episode": line, "env": None, "agent": transcript}
                fn = f"{line['task']}-{line['seed']}-{line['attempt']}.json"
                (run / "trajectories" / fn).write_text(json.dumps(traj, indent=1), encoding="utf-8", newline="\n")
    return run


def rows(path: Path) -> list:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def run_export(runs, out, *extra) -> int:
    code = sft.main(["--runs", *map(str, runs), "--out", str(out), *extra])
    return code


def test_good_episode_shape(tmp_path):
    run = make_run(tmp_path, "r1", [(make_line(seed=3, attempt=2), good_transcript())])
    out = tmp_path / "o.jsonl"
    assert run_export([run], out) == 0
    (row,) = rows(out)
    assert list(row) == ["messages", "tools", "meta"]
    assert row["meta"] == {"task": "toy", "seed": 3, "attempt": 2, "reward": 1.0, "grader_version": "toy-1",
                           "model": "claude-test", "run_id": RUN_ID}
    m = row["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert m[0]["content"] == SYSTEM
    assert m[1]["content"] == "Fix the bug. Limits: 60 steps."
    call = m[2]["tool_calls"][0]
    assert call == {"id": "t1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    assert json.loads(m[4]["tool_calls"][0]["function"]["arguments"]) == {"command": "echo é"}
    assert m[2]["content"] == "Looking." and m[4]["content"] is None
    assert [t["function"]["name"] for t in row["tools"]] == [t["name"] for t in TOOLS] == ["bash", "submit"]
    assert row["tools"][0]["type"] == "function" and "parameters" in row["tools"][0]["function"]


def test_tool_call_result_pairing(tmp_path):
    run = make_run(tmp_path, "r1", [(make_line(), good_transcript())])
    out = tmp_path / "o.jsonl"
    run_export([run], out)
    (row,) = rows(out)
    msgs = row["messages"]
    answers = {x["tool_call_id"]: x["content"] for x in msgs if x["role"] == "tool"}
    calls = [c["id"] for x in msgs if x["role"] == "assistant" for c in x.get("tool_calls", [])]
    assert calls == ["t1", "t2", "t3"]
    assert answers == {"t1": "exit code: 0\nstdout:\nREADME", "t2": "exit code: 0\nstdout:\né"}
    # Each result follows directly after the assistant message that made the call.
    for i, x in enumerate(msgs):
        if x["role"] == "tool":
            assert x["tool_call_id"] in [c["id"] for c in msgs[i - 1].get("tool_calls", [])]
    assert msgs[-1]["tool_calls"][0]["function"] == {"name": "submit", "arguments": "{}"}  # final call stays unpaired


def test_thinking_dropped_by_default_and_kept_with_flag(tmp_path):
    run = make_run(tmp_path, "r1", [(make_line(), good_transcript())])
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    run_export([run], a)
    run_export([run], b, "--keep-thinking")
    assert "plan it" not in a.read_text(encoding="utf-8")
    assert all("reasoning_content" not in m for m in rows(a)[0]["messages"])
    kept = [m for m in rows(b)[0]["messages"] if "reasoning_content" in m]
    assert [m["reasoning_content"] for m in kept] == ["plan it"]  # the empty thinking block adds nothing


@pytest.mark.parametrize("override,reason", [
    ({"split": "heldout", "seed": 900_001}, "heldout"),
    ({"split": "heldout"}, "heldout"),
    ({"seed": 950_000}, "heldout"),  # line says dev but the seed is held-out: still never exported
    ({"split": "weird"}, "other_split"),
    ({"seed": 10_000}, "other_split"),  # dev line with a train seed: inconsistent, not exported
    ({"scored": False, "reward": None, "category": "harness_error"}, "not_scored"),
    ({"reward": 0.0}, "reward_below_1"),
    ({"reward": 0.5}, "reward_below_1"),
    ({"reward": None}, "reward_below_1"),
    ({"end": "stopped"}, "no_submit"),
    ({"split": "heldout", "reward": 0.0}, "heldout"),  # held-out wins over every other reason
    ({"reward": True}, "reward_below_1"),
])
def test_each_filter(tmp_path, override, reason):
    run = make_run(tmp_path, "r1", [(make_line(attempt=0), good_transcript()),
                                     (make_line(attempt=1, **override), good_transcript())])
    out = tmp_path / "o.jsonl"
    counts = sft.export([run], str(out))
    assert counts["kept"] == 1 and counts[f"skipped_{reason}"] == 1
    assert sum(v for k, v in counts.items() if k.startswith("skipped_")) == 1
    assert [r["meta"]["attempt"] for r in rows(out)] == [0]


def test_train_split_kept(tmp_path):
    run = make_run(tmp_path, "r1", [(make_line(seed=10_005, split="train"), good_transcript())])
    assert sft.export([run], str(tmp_path / "o.jsonl"))["kept"] == 1


def test_heldout_never_exported_even_without_trajectory_check(tmp_path):
    # A held-out line is skipped before its trajectory is even opened (so no held-out text is read).
    run = make_run(tmp_path, "r1", [(make_line(seed=900_000, split="heldout"), good_transcript())], write_traj=False)
    out = tmp_path / "o.jsonl"
    counts = sft.export([run], str(out))
    assert counts["kept"] == 0 and counts["skipped_heldout"] == 1
    assert out.read_text(encoding="utf-8") == ""


def test_summary_printed(tmp_path, capsys):
    run = make_run(tmp_path, "r1", [(make_line(), good_transcript()), (make_line(attempt=1, reward=0.0), [])])
    assert run_export([run], tmp_path / "o.jsonl") == 0
    text = capsys.readouterr().out
    assert "kept 1" in text and "skipped reward_below_1: 1" in text and "skipped heldout: 0" in text


def test_deterministic_and_sorted(tmp_path):
    eps = [(make_line(task="b", seed=1, attempt=0), good_transcript()),
           (make_line(task="a", seed=2, attempt=1), good_transcript()),
           (make_line(task="a", seed=2, attempt=0), good_transcript())]
    run = make_run(tmp_path, "r1", eps)
    run2 = make_run(tmp_path, "r2", [(make_line(task="a", seed=0, attempt=0, run_id="other"), good_transcript())])
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    run_export([run, run2], a)
    run_export([run, run2], b)
    assert a.read_bytes() == b.read_bytes()
    assert [(r["meta"]["task"], r["meta"]["seed"], r["meta"]["attempt"]) for r in rows(a)] == [
        ("a", 2, 0), ("a", 2, 1), ("b", 1, 0), ("a", 0, 0)]  # run order, then task/seed/attempt
    assert b"\r" not in a.read_bytes()


def test_same_run_given_twice_counts_once(tmp_path):
    run = make_run(tmp_path, "r1", [(make_line(), good_transcript())])
    assert sft.export([run, run], str(tmp_path / "o.jsonl"))["kept"] == 1


def test_resumed_episode_uses_last_line(tmp_path):
    first = make_line(reward=None, scored=False, category="budget_stop", end=None)
    run = make_run(tmp_path, "r1", [(first, [])])
    with open(run / "episodes.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(make_line(), sort_keys=True) + "\n")
    (run / "trajectories" / "toy-0-0.json").write_text(
        json.dumps({"episode": make_line(), "env": None, "agent": good_transcript()}), encoding="utf-8")
    counts = sft.export([run], str(tmp_path / "o.jsonl"))
    assert counts["episodes"] == 1 and counts["kept"] == 1


def test_run_without_episodes_file_is_warned_not_fatal(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    run = make_run(tmp_path, "r1", [(make_line(), good_transcript())])
    assert run_export([empty, run], tmp_path / "o.jsonl") == 0
    assert "warning" in capsys.readouterr().err


# -- malformed input: a clear error, exit code 2, and no output file ----------------------------------------------

def _breaks(tmp_path, transcript, needle, *, line=None):
    run = make_run(tmp_path, "r1", [(line or make_line(), transcript)])
    out = tmp_path / "o.jsonl"
    with pytest.raises(sft.ExportError, match=needle):
        sft.export([run], str(out))
    assert not out.exists()
    return run, out


def test_missing_trajectory(tmp_path):
    run = make_run(tmp_path, "r1", [(make_line(), good_transcript())])
    (run / "trajectories" / "toy-0-0.json").unlink()
    with pytest.raises(sft.ExportError, match=r"toy-0-0\.json.*missing"):
        sft.export([run], str(tmp_path / "o.jsonl"))


def test_unreadable_trajectory(tmp_path):
    run = make_run(tmp_path, "r1", [(make_line(), good_transcript())])
    (run / "trajectories" / "toy-0-0.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(sft.ExportError, match="unreadable"):
        sft.export([run], str(tmp_path / "o.jsonl"))


def test_trajectory_for_another_episode(tmp_path):
    run = make_run(tmp_path, "r1", [(make_line(), good_transcript())])
    p = run / "trajectories" / "toy-0-0.json"
    t = json.loads(p.read_text(encoding="utf-8"))
    t["episode"]["seed"] = 1
    p.write_text(json.dumps(t), encoding="utf-8")
    with pytest.raises(sft.ExportError, match="seed"):
        sft.export([run], str(tmp_path / "o.jsonl"))


def test_empty_transcript(tmp_path):
    _breaks(tmp_path, [], "missing or empty")


def test_result_without_call(tmp_path):
    t = good_transcript()
    t[2] = _result("nope", "x")
    _breaks(tmp_path, t, "answers no open tool call")


def test_call_without_result_in_the_middle(tmp_path):
    t = good_transcript()
    del t[2]
    _breaks(tmp_path, t, "got no result")


def test_unpaired_last_call_must_be_submit(tmp_path):
    t = good_transcript()[:-1] + [{"role": "assistant", "content": [_bash("t9", "ls")]}]
    _breaks(tmp_path, t, "got no result")


def test_duplicate_call_id(tmp_path):
    t = good_transcript()
    t[3]["content"][1]["id"] = "t1"
    _breaks(tmp_path, t, "duplicate tool call id")


def test_bad_blocks(tmp_path):
    t = good_transcript()
    t[1]["content"].append({"type": "image"})
    _breaks(tmp_path, t, "unsupported assistant block")


def test_bad_tool_use_block(tmp_path):
    t = good_transcript()
    t[1]["content"][2]["input"] = "ls"
    _breaks(tmp_path, t, "malformed tool_use")


def test_first_message_not_user_text(tmp_path):
    t = good_transcript()[1:]
    _breaks(tmp_path, t, "first message")


def test_bad_episodes_line(tmp_path):
    run = make_run(tmp_path, "r1", [(make_line(), good_transcript())])
    with open(run / "episodes.jsonl", "a", encoding="utf-8") as fh:
        fh.write("not json\n{}\n")
    with pytest.raises(sft.ExportError, match="not valid JSON"):
        sft.export([run], str(tmp_path / "o.jsonl"))


def test_not_a_folder_and_cli_exit_code(tmp_path, capsys):
    assert run_export([tmp_path / "nope"], tmp_path / "o.jsonl") == 2
    assert "error:" in capsys.readouterr().err
    assert not (tmp_path / "o.jsonl").exists()


def test_malformed_fails_whole_export_before_writing(tmp_path):
    good = make_run(tmp_path, "r1", [(make_line(), good_transcript())])
    bad = make_run(tmp_path, "r2", [(make_line(), [])])
    out = tmp_path / "o.jsonl"
    assert run_export([good, bad], out) == 2
    assert not out.exists()


def test_user_text_message_mid_conversation(tmp_path):
    t = good_transcript()
    t.insert(5, {"role": "user", "content": "Your reply was cut off; continue."})
    run = make_run(tmp_path, "r1", [(make_line(), t)])
    out = tmp_path / "o.jsonl"
    sft.export([run], str(out))
    msgs = rows(out)[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "tool", "user", "assistant"]
    assert msgs[6]["content"] == "Your reply was cut off; continue."


def test_submit_with_extra_calls_in_final_turn(tmp_path):
    t = good_transcript()
    t[-1]["content"].append(_bash("t4", "ls"))
    run = make_run(tmp_path, "r1", [(make_line(), t)])
    out = tmp_path / "o.jsonl"
    sft.export([run], str(out))
    assert [c["id"] for c in rows(out)[0]["messages"][-1]["tool_calls"]] == ["t3"]


def test_user_text_while_call_open(tmp_path):
    t = good_transcript()
    t.insert(2, {"role": "user", "content": "hello"})
    _breaks(tmp_path, t, "unanswered")


def test_nan_arguments(tmp_path):
    t = good_transcript()
    t[1]["content"][2]["input"] = {"command": float("nan")}
    _breaks(tmp_path, t, "not valid JSON")


def test_redacted_thinking_never_exported(tmp_path):
    t = good_transcript()
    t[1]["content"].insert(0, {"type": "redacted_thinking", "data": "SECRET"})
    run = make_run(tmp_path, "r1", [(make_line(), t)])
    out = tmp_path / "o.jsonl"
    sft.export([run], str(out), keep_thinking=True)
    assert "SECRET" not in out.read_text(encoding="utf-8")


def test_user_turn_with_result_and_text(tmp_path):
    t = good_transcript()
    t[2]["content"].append({"type": "text", "text": "extra note"})
    run = make_run(tmp_path, "r1", [(make_line(), t)])
    out = tmp_path / "o.jsonl"
    sft.export([run], str(out))
    assert [m["role"] for m in rows(out)[0]["messages"]][3:5] == ["tool", "user"]


def test_same_episode_in_two_runs_kept_twice(tmp_path):
    a = make_run(tmp_path, "r1", [(make_line(), good_transcript())])
    b = make_run(tmp_path, "r2", [(make_line(), good_transcript())])
    assert sft.export([a, b], str(tmp_path / "o.jsonl"))["kept"] == 2


@pytest.mark.parametrize("seed", ["900000", True, None, 1_000_000])
def test_unusable_seed_never_kept(tmp_path, seed):
    assert sft.skip_reason(make_line(seed=seed)) == "other_split"
    run = make_run(tmp_path, "r1", [(make_line(seed=seed), good_transcript())])
    if isinstance(seed, int) and not isinstance(seed, bool):
        assert sft.export([run], str(tmp_path / "o.jsonl"))["kept"] == 0
    else:
        with pytest.raises(sft.ExportError, match="not an integer"):
            sft.export([run], str(tmp_path / "o.jsonl"))
