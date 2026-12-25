"""SFT export: successful eval attempts as chat-format fine-tuning data.

    python -m statebench.export.sft --runs runs/<id> [runs/<id> ...] --out data.jsonl [--keep-thinking]

One JSONL line per kept episode: ``{"messages": [...], "tools": [...], "meta": {...}}``. Host only, stdlib only.

Which episodes are kept (checked in this order; each skip is counted under its reason):

1. ``heldout``: the line says held-out, or its seed falls in the held-out range. Never exported, whatever else is true.
2. ``feedback_arm``: an arm of the feedback experiment (``eval.feedback``: the agent was told something the plain task
   does not say, or submitted twice).
3. ``other_split``: any split other than dev or train.
4. ``not_scored``: the episode was not graded (harness or agent error, budget stop).
5. ``reward_below_1``: scored, but reward is not exactly 1.0.
6. ``no_submit``: reward 1.0 but the agent never called ``submit`` (it stopped by itself); teaching that is unwanted.

An episode that passes these but has a missing, unreadable or inconsistent trajectory is an error (``ExportError``,
exit code 2): nothing is written. The output is deterministic: runs in the order given, episodes sorted by
(task, seed, attempt), keys in a fixed order. A resumed run's repeated episode line counts once (the last line).

Message mapping (the transcript is the Anthropic Messages format the agent saw): the system prompt is the agent's
``SYSTEM``; ``text`` blocks become the assistant ``content`` (``None`` when there is none); ``tool_use`` blocks become
``tool_calls`` with a JSON string ``arguments``; ``tool_result`` blocks become ``role: tool`` messages with
``tool_call_id``. ``thinking`` blocks are dropped unless ``--keep-thinking``, then non-empty ones go to
``reasoning_content`` (the API omits thinking text for most runs, so it is often empty and nothing is added). The
final ``submit`` call ends the episode and has no result, so it stays unpaired; any other call without a result is an
error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from statebench.core.seeds import SeedRangeError, split_for_seed
from statebench.eval import feedback
from statebench.eval.claude_agent import SYSTEM, TOOLS
from statebench.eval.run import ResumeError, latest_lines, read_episodes

KEPT_SPLITS = ("dev", "train")
SKIP_REASONS = ("heldout", "feedback_arm", "other_split", "not_scored", "reward_below_1", "no_submit")


class ExportError(Exception):
    """A run folder or trajectory that cannot be exported (the message names the file)."""


NOT_FOR_TRAINING = "its tasks ask never to be used as training data; nothing was exported"


def tool_schemas() -> list[dict[str, Any]]:
    """The agent's tools (``bash``, ``submit``) as OpenAI-style function schemas."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in TOOLS]


def skip_reason(line: dict[str, Any]) -> str | None:
    """Why an episode line is not exported, or ``None`` to keep it."""
    try:
        seed_split = split_for_seed(line["seed"])
    except (SeedRangeError, KeyError):
        seed_split = None  # an unusable seed fails closed below: never kept
    if line.get("split") == "heldout" or seed_split == "heldout":
        return "heldout"
    if "arm" in line or feedback.SEP in str(line.get("task")):
        return "feedback_arm"
    if line.get("split") not in KEPT_SPLITS or seed_split != line.get("split"):
        return "other_split"
    if line.get("scored") is not True:
        return "not_scored"
    reward = line.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, (int, float)) or reward != 1.0:
        return "reward_below_1"
    if line.get("end") != "submit":
        return "no_submit"
    return None


def _fail(path: str, why: str) -> ExportError:
    return ExportError(f"{path}: {why}")


def convert(transcript: Any, *, keep_thinking: bool, path: str) -> list[dict[str, Any]]:
    """The OpenAI-style messages (system first) for one agent transcript; ``ExportError`` if it is malformed."""
    if not isinstance(transcript, list) or not transcript:
        raise _fail(path, "agent transcript is missing or empty")
    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}]
    pending: dict[str, int] = {}  # tool call id -> index of the assistant message that made it
    seen_ids: set[str] = set()
    for i, m in enumerate(transcript):
        where = f"agent message {i}"
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            raise _fail(path, f"{where} has no valid role")
        content = m.get("content")
        if m["role"] == "user":
            if i == 0 and not isinstance(content, str):
                raise _fail(path, "the first message must be the user prompt (text)")
            if pending and (isinstance(content, str) or not any(
                    isinstance(b, dict) and b.get("type") == "tool_result" for b in content)):
                raise _fail(path, f"{where}: user text arrives while tool calls {sorted(pending)} are unanswered")
            if isinstance(content, str):
                msgs.append({"role": "user", "content": content})
                continue
            if not isinstance(content, list):
                raise _fail(path, f"{where}: content is neither text nor a block list")
            texts = []
            for b in content:
                if not isinstance(b, dict):
                    raise _fail(path, f"{where}: a block is not an object")
                if b.get("type") == "tool_result":
                    tid, body = b.get("tool_use_id"), b.get("content")
                    if tid not in pending:
                        raise _fail(path, f"{where}: tool result {tid!r} answers no open tool call")
                    if not isinstance(body, str):
                        raise _fail(path, f"{where}: tool result {tid!r} content is not text")
                    del pending[tid]
                    msgs.append({"role": "tool", "tool_call_id": tid, "content": body})
                elif b.get("type") == "text" and isinstance(b.get("text"), str):
                    texts.append(b["text"])
                else:
                    raise _fail(path, f"{where}: unsupported user block {b.get('type')!r}")
            if texts:
                msgs.append({"role": "user", "content": "\n".join(texts)})
            continue
        # assistant
        if i == 0:
            raise _fail(path, "the first message must be the user prompt")
        if pending:
            raise _fail(path, f"{where}: tool calls {sorted(pending)} got no result before the next assistant turn")
        if not isinstance(content, list):
            raise _fail(path, f"{where}: assistant content is not a block list")
        texts, thoughts, calls = [], [], []
        for b in content:
            if not isinstance(b, dict):
                raise _fail(path, f"{where}: a block is not an object")
            t = b.get("type")
            if t == "text" and isinstance(b.get("text"), str):
                texts.append(b["text"])
            elif t == "thinking":
                if keep_thinking and isinstance(b.get("thinking"), str) and b["thinking"]:
                    thoughts.append(b["thinking"])
            elif t == "redacted_thinking":
                pass  # opaque; never exported
            elif t == "tool_use":
                tid, name, args = b.get("id"), b.get("name"), b.get("input")
                if not isinstance(tid, str) or not tid or not isinstance(name, str) or not isinstance(args, dict):
                    raise _fail(path, f"{where}: malformed tool_use block")
                if tid in seen_ids:
                    raise _fail(path, f"{where}: duplicate tool call id {tid!r}")
                seen_ids.add(tid)
                try:
                    arguments = json.dumps(args, ensure_ascii=False, sort_keys=True, allow_nan=False)
                except ValueError:
                    raise _fail(path, f"{where}: tool call {tid!r} arguments are not valid JSON") from None
                calls.append({"id": tid, "type": "function", "function": {"name": name, "arguments": arguments}})
            else:
                raise _fail(path, f"{where}: unsupported assistant block {t!r}")
        msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(texts) if texts else None}
        if thoughts:
            msg["reasoning_content"] = "\n".join(thoughts)
        if calls:
            msg["tool_calls"] = calls
            for c in calls:
                pending[c["id"]] = len(msgs)
        msgs.append(msg)
    # What may remain open: the final turn's calls, when it starts with submit (it ends the episode, so it never gets
    # a result; calls after it in the same turn were never run and are dropped).
    if pending:
        last = msgs[-1]
        calls = last.get("tool_calls") or []
        if (transcript[-1]["role"] == "assistant" and calls and calls[0]["function"]["name"] == "submit"
                and set(pending) <= {c["id"] for c in calls}):
            last["tool_calls"] = calls[:1]
        else:
            raise _fail(path, f"tool calls {sorted(pending)} got no result")
    return msgs


def _load_trajectory(run_dir: str, line: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    name = f"{line['task']}-{line['seed']}-{line['attempt']}.json"
    path = os.path.join(run_dir, "trajectories", name)
    if not os.path.isfile(path):
        raise _fail(path, "trajectory file is missing for a kept episode")
    try:
        with open(path, encoding="utf-8") as fh:
            traj = json.load(fh)
    except (OSError, ValueError) as exc:
        raise _fail(path, f"unreadable trajectory ({type(exc).__name__}: {exc})") from None
    if not isinstance(traj, dict) or not isinstance(traj.get("episode"), dict):
        raise _fail(path, "trajectory has no episode block")
    ep = traj["episode"]
    for k in ("task", "seed", "attempt", "reward", "run_id", "split", "end"):
        if ep.get(k) != line.get(k):
            raise _fail(path, f"trajectory episode {k} ({ep.get(k)!r}) differs from episodes.jsonl ({line.get(k)!r})")
    return path, traj


def export_run(run_dir: str, *, keep_thinking: bool, counts: dict[str, int]) -> list[dict[str, Any]]:
    """Export lines for one run folder; ``counts`` gets ``kept``, ``skipped_<reason>`` and ``episodes`` added."""
    if not os.path.isdir(run_dir):
        raise ExportError(f"{run_dir}: not a folder")
    config = os.path.join(run_dir, "config.json")
    if os.path.exists(config):
        try:
            with open(config, encoding="utf-8") as fh:
                refused = bool(json.load(fh).get("not_for_training"))
        except (ValueError, AttributeError):
            raise ExportError(f"{config}: not readable, so whether the run may be used for training is not known"
                              ) from None
        if refused:
            raise ExportError(f"{run_dir}: {NOT_FOR_TRAINING}")
    if not os.path.exists(os.path.join(run_dir, "episodes.jsonl")):
        # A run that died before its first episode has no file: count it, say so, carry on.
        counts["runs_without_episodes"] += 1
        print(f"warning: {run_dir}: no episodes.jsonl, nothing to export", file=sys.stderr)
        return []
    try:
        lines = read_episodes(run_dir)
    except ResumeError as exc:
        raise ExportError(str(exc)) from None
    for ln in lines:
        if not isinstance(ln, dict) or not all(k in ln for k in ("task", "seed", "attempt")):
            raise ExportError(f"{run_dir}: episodes.jsonl has a line without task, seed and attempt")
        if any(isinstance(ln[k], bool) or not isinstance(ln[k], int) for k in ("seed", "attempt")):
            raise ExportError(f"{run_dir}: episodes.jsonl has a line whose seed or attempt is not an integer")
        if ln.get("not_for_training"):  # also when config.json is gone
            raise ExportError(f"{run_dir}: {NOT_FOR_TRAINING}")
    out = []
    for ln in latest_lines(lines):
        counts["episodes"] += 1
        why = skip_reason(ln)
        if why is not None:
            counts[f"skipped_{why}"] += 1
            continue
        path, traj = _load_trajectory(run_dir, ln)
        msgs = convert(traj.get("agent"), keep_thinking=keep_thinking, path=path)
        out.append({"messages": msgs, "tools": tool_schemas(),
                    "meta": {"task": ln["task"], "seed": ln["seed"], "attempt": ln["attempt"],
                             "reward": ln["reward"], "grader_version": ln.get("grader_version"),
                             "model": ln.get("model"), "run_id": ln.get("run_id")}})
        counts["kept"] += 1
    return out


def export(run_dirs: list[str], out_path: str, *, keep_thinking: bool = False) -> dict[str, int]:
    """Write the JSONL file and return the counts. Nothing is written if any episode is malformed."""
    counts = {"runs_without_episodes": 0, "episodes": 0, "kept": 0, **{f"skipped_{r}": 0 for r in SKIP_REASONS}}
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for d in run_dirs:
        real = os.path.realpath(d)
        if real in seen:
            continue
        seen.add(real)
        rows.extend(export_run(d, keep_thinking=keep_thinking, counts=counts))
    text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, out_path)
    return counts


def render_summary(counts: dict[str, int], out_path: str) -> str:
    skipped = sum(v for k, v in counts.items() if k.startswith("skipped_"))
    parts = [f"Read {counts['episodes']} episodes: kept {counts['kept']}, skipped {skipped}."]
    for r in SKIP_REASONS:
        parts.append(f"  skipped {r}: {counts[f'skipped_{r}']}")
    if counts["runs_without_episodes"]:
        parts.append(f"  run folders without episodes.jsonl: {counts['runs_without_episodes']}")
    parts.append(f"Wrote {out_path}")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m statebench.export.sft",
                                 description="Export reward-1.0 dev/train episodes as chat-format SFT JSONL.")
    ap.add_argument("--runs", nargs="+", required=True, metavar="RUN_DIR", help="run folders (runs/<id>)")
    ap.add_argument("--out", required=True, metavar="FILE.jsonl")
    ap.add_argument("--keep-thinking", action="store_true", help="keep thinking text (reasoning_content)")
    args = ap.parse_args(argv)
    try:
        counts = export(args.runs, args.out, keep_thinking=args.keep_thinking)
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(render_summary(counts, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
