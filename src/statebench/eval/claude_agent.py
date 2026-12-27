"""The Claude agent (``docs/architecture.md``, "Evaluation (stage 5)", "The Claude agent"). Host only.

One instance plays one episode through the Messages API with two client tools, ``bash`` and ``submit``. It sees the
prompt, the limits and the observations, nothing else: its constructor and methods never take the task instance, its
params or a grade.

- The ``anthropic`` SDK is imported only by ``make_client()`` (and, to recognise its error classes, when a call
  fails), so importing this module needs neither the SDK nor a key. Credentials come only from the SDK's own lookup.
- Every try of a call is reserved on the run's ``Ledger`` before it is made and settled after with the real usage. The
  SDK's own hidden retries are off; ``_call`` makes the same number of tries, on the same errors, after the same waits.
  A try that timed out or lost its connection may have been billed, so it is settled at its worst case; one the server
  refused (an error status) costs nothing.
  ``cost_usd()`` adds up what each settle returned: the episode's exact dollars, each call on its own price tier.
- Each response's ``content`` is appended back to the conversation unchanged; ``transcript()`` holds JSON-safe copies
  of the messages and nothing else (no key, no headers, no request options).
"""

from __future__ import annotations

import email.utils
import json
import random
import time
from fractions import Fraction
from typing import Any

from statebench.core.types import Limits
from statebench.eval.protocol import AgentError, Ledger, Usage, thinking_budget

SYSTEM = (
    "You are working in a Linux sandbox. Run shell commands with the bash tool, one call at a time; each call returns "
    "the command's exit code, stdout and stderr. When you are done, call the submit tool. Only the final state of the "
    "workspace is judged."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "bash",
        "description": "Run one bash command in the sandbox and return its exit code, stdout and stderr.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The command to run."}},
            "required": ["command"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit",
        "description": "Finish the task. Call it once, when the workspace is in its final state.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
]

CONTINUE_TEXT = "Your reply was cut off; continue."
NOT_RUN_TEXT = "not run: one tool call at a time"
CUT_TOOL_TEXT = "not run: your reply was cut off at the output limit; send a shorter command"
INTERLEAVED = {"anthropic-beta": "interleaved-thinking-2025-05-14"}  # a budget model thinks between tool calls too
MIN_OBS_CAP = 256  # room for the header lines and two cut markers
# The API adds its own tool-use system prompt when `tools` is set: a few hundred tokens, not visible to us. 1,000 is a
# safe ceiling for it with two small tools (the reserve is released on settle, so over-reserving costs only headroom).
TOOL_PROMPT_ALLOWANCE = 1000
MAX_BAD_INPUTS = 3  # invalid tool inputs in a row; the third ends the episode with AgentError("bad_response")
MAX_CUTS = 2  # "continue" answers to max_tokens in a row; the next cut stops the agent
MAX_PAUSES = 5  # pause_turn re-sends in a row before the response counts as bad

TRIES = 3  # of one call: the SDK's own default (2 retries), made here so that each try is reserved
FIRST_WAIT_S, LONGEST_WAIT_S = 0.5, 8.0  # the SDK's waits between tries, when the server does not name one
LONGEST_SLEEP_S = 4_294_967.0  # time.sleep() raises above this on Windows
_sleep = time.sleep

SDK_MISSING = ("the Claude agent needs the 'anthropic' package, which is not installed; installing it needs the "
               "user's approval")


class SDKMissing(RuntimeError):
    """The ``anthropic`` package is not installed."""


def make_client() -> Any:
    """The real Messages API client. Imports the SDK only now; the key comes from the SDK's own lookup."""
    try:
        import anthropic
    except ImportError as exc:
        raise SDKMissing(SDK_MISSING) from exc
    return anthropic.Anthropic(max_retries=0)  # ClaudeAgent._call retries, and reserves every try


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _json_safe(block: Any) -> Any:
    """A JSON-safe copy of one content block (SDK objects through ``to_dict()``, dicts as they are)."""
    if isinstance(block, dict):
        data = block
    elif hasattr(block, "to_dict"):
        data = block.to_dict()
    else:
        raise TypeError(f"content block of type {type(block).__name__} has no to_dict()")
    return json.loads(json.dumps(data, ensure_ascii=False, default=str))  # a non-JSON value becomes its str()


def _bytes(content: Any) -> int:
    """The UTF-8 bytes of one message's content, as sent (a string, or the JSON of its blocks). A token is at least
    one byte, so this is an upper bound on its tokens."""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    return len(content.encode("utf-8", "surrogatepass"))


def _marker(n: int) -> str:
    return f"\n[... {n} characters cut ...]\n"


def cut_text(text: str, keep: int) -> str:
    """``text`` in at most ``keep`` characters, the marker included: head and tail around a marker naming how many
    characters were cut. Below the marker's own length, just the head."""
    if len(text) <= keep:
        return text
    room = keep
    while True:  # the marker's length grows with the count it names; room only shrinks, so this settles
        new = keep - len(_marker(len(text) - room))
        if new == room:
            break
        room = new
    if room < 0:
        return text[:keep]
    head = (room + 1) // 2
    tail = room - head
    return text[:head] + _marker(len(text) - room) + (text[len(text) - tail:] if tail else "")


def format_observation(obs: dict[str, Any], cap: int) -> str:
    """The text the model reads for one bash step: exit code, timed out, stdout, stderr; at most ``cap`` characters
    in all, markers included. When stdout and stderr don't fit, each is cut head and tail with a marker (a stream
    shorter than half the room keeps its full length and the other gets the rest)."""
    exit_code = obs.get("exit_code")
    lines = [f"exit code: {'none' if exit_code is None else exit_code}",
             f"timed out: {'yes' if obs.get('timed_out') else 'no'}"]
    if obs.get("truncated"):
        lines.append("note: the sandbox cut this output")
    head = "\n".join(lines) + "\nstdout:\n"
    mid = "\nstderr:\n"
    room = max(0, cap - len(head) - len(mid))
    out, err = str(obs.get("stdout") or ""), str(obs.get("stderr") or "")
    if len(out) + len(err) > room:
        half = room // 2
        if len(err) <= half:
            out = cut_text(out, room - len(err))
        elif len(out) <= half:
            err = cut_text(err, room - len(out))
        else:
            out, err = cut_text(out, room - half), cut_text(err, half)
    return f"{head}{out}{mid}{err}"


def _check_input(block: Any) -> tuple[dict[str, Any] | None, str]:
    """``(action, "")`` for a valid tool call, else ``(None, why)``."""
    name, data = _get(block, "name"), _get(block, "input")
    if not isinstance(data, dict):
        return None, "invalid input: the tool input must be an object"
    if name == "bash":
        if set(data) != {"command"} or not isinstance(data["command"], str):
            return None, 'invalid input: bash takes {"command": string}'
        return {"tool": "bash", "command": data["command"]}, ""
    if name == "submit":
        if data:
            return None, "invalid input: submit takes {}"
        return {"tool": "submit"}, ""
    return None, f"unknown tool {name!r}: use bash or submit"


def _tool_result(tool_use_id: str, text: str, *, error: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_use_id, "content": text}
    if error:
        result["is_error"] = True
    return result


_ERROR_NAMES = ("APIStatusError", "APIConnectionError", "APIError")


def _error_classes(client: Any) -> tuple[tuple[type, ...], tuple[type, ...], tuple[type, ...]]:
    """(status errors, connection errors, other API errors): the SDK's classes if it is installed, plus any the
    client names (a fake client in tests). ``APIError`` is the SDK's base class, looked up only if it exists."""
    found: list[list[type]] = [[], [], []]
    sources: list[Any] = [client]
    try:
        import anthropic
    except ImportError:
        pass
    else:
        sources.insert(0, anthropic)
    for source in sources:
        for i, attr in enumerate(_ERROR_NAMES):
            cls = getattr(source, attr, None)
            if isinstance(cls, type) and issubclass(cls, BaseException):
                found[i].append(cls)
    return tuple(found[0]), tuple(found[1]), tuple(found[2])


def _error_type(exc: BaseException) -> str:
    """The API error type (``overloaded_error``): ``exc.type``, else ``exc.body["error"]["type"]``; only a short
    ``[a-z_]`` word, never free text."""
    kind = getattr(exc, "type", None)
    if not isinstance(kind, str):
        body = getattr(exc, "body", None)
        err = body.get("error") if isinstance(body, dict) else None
        kind = err.get("type") if isinstance(err, dict) else None
    if isinstance(kind, str) and 0 < len(kind) <= 64 and all(c.isascii() and (c.islower() or c == "_") for c in kind):
        return kind
    return ""


def _wait_s(exc: BaseException, tries: int) -> float:
    """Seconds to wait after ``tries`` failed tries, as the SDK does: what the server asks for, else doubling."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        after = headers.get("retry-after")
        for text, scale in ((headers.get("retry-after-ms"), 0.001), (after, 1.0)):
            try:
                asked = float(text) * scale
            except (TypeError, ValueError):
                continue
            if asked > 0:
                return min(asked, LONGEST_SLEEP_S)
        date = email.utils.parsedate_tz(after) if after else None
        if date is not None and (asked := email.utils.mktime_tz(date) - time.time()) > 0:
            return min(asked, LONGEST_SLEEP_S)
    return min(FIRST_WAIT_S * 2 ** (tries - 1), LONGEST_WAIT_S) * (1 - 0.25 * random.random())


class ClaudeAgent:
    """A model agent for one episode (``protocol.Agent``). Never privileged: it gets no instance."""

    privileged = False

    def __init__(self, model: str, *, ledger: Ledger, client: Any = None, effort: str = "medium",
                 max_tokens: int = 16000, obs_cap_chars: int = 8000) -> None:
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty model id")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if not isinstance(obs_cap_chars, int) or isinstance(obs_cap_chars, bool) or obs_cap_chars < MIN_OBS_CAP:
            raise ValueError(f"obs_cap_chars must be an integer of at least {MIN_OBS_CAP}")
        budget = thinking_budget(model, effort)  # ValueError when the model doesn't take this effort
        if budget is not None and budget >= max_tokens:
            raise ValueError(f"the thinking budget must be below max_tokens ({max_tokens}), got {budget}")
        self.name = model
        self.model = model
        self._ledger = ledger
        self._client = client
        self._thinking: dict[str, Any] = (
            {"output_config": {"effort": effort}} if budget is None
            else {"thinking": {"type": "enabled", "budget_tokens": budget}, "extra_headers": INTERLEAVED})
        self._max_tokens = max_tokens
        self._obs_cap = obs_cap_chars
        self._messages: list[dict[str, Any]] = []  # what the API gets (response content as returned)
        self._transcript: list[dict[str, Any]] = []  # JSON-safe copies of the same messages
        self._usage = Usage()
        self._cost = Fraction(0)  # the sum of every settle's dollars (exact sum of the floats returned)
        self._new_bytes = 0  # UTF-8 bytes appended since the last response (for the next reserve)
        self._last_input: int | None = None  # the last response's total input plus its output tokens
        self._pending: tuple[str, list[str]] | None = None  # (tool_use id run, ids answered "not run")
        self._bad_inputs = 0
        self._done = False
        self._stopped: list[str] | None = None  # set when the agent stopped by itself: tool calls left unanswered
        self._errors: tuple[tuple[type, ...], tuple[type, ...], tuple[type, ...]] | None = None

    # -- protocol.Agent -------------------------------------------------------------------------------------------

    def start(self, prompt: str, limits: Limits) -> None:
        if self._messages:
            raise RuntimeError("start() was already called: one agent instance plays one episode")
        text = (f"{prompt}\n\nLimits: at most {limits.max_steps} commands; each command times out after "
                f"{limits.command_timeout_s:g} seconds.")
        self._append("user", text)

    def act(self, observation: dict[str, Any] | None) -> dict[str, Any] | None:
        if not self._messages:
            raise RuntimeError("act() before start()")
        if self._stopped is not None and observation is not None and observation.get("kind") == "message":
            self._go_on(observation["text"])
        elif self._done:
            return None
        elif self._pending is not None:
            if observation is None:
                raise ValueError("a tool call is pending: act() needs its observation")
            run_id, not_run = self._pending
            self._pending = None
            # a submit that did not end the episode (a feedback arm) is answered with its message alone
            text = (observation["text"] if observation.get("kind") == "submit"
                    else format_observation(observation, self._obs_cap))
            results = [_tool_result(run_id, text)]
            results += [_tool_result(i, NOT_RUN_TEXT, error=True) for i in not_run]
            if observation.get("user_text"):  # the user speaks in the same turn, after every result
                results.append({"type": "text", "text": observation["user_text"]})
            self._append("user", results)
        elif observation is not None:
            raise ValueError("no tool call is pending: the first act() takes None")
        if self._client is None:
            self._client = make_client()
        if self._errors is None:
            self._errors = _error_classes(self._client)
        try:
            return self._loop()
        except BaseException:
            self._done = True  # an error ends the episode: a later act() never re-sends (retries are _call's)
            raise

    def usage(self) -> Usage:
        return self._usage

    def cost_usd(self) -> float:
        """The dollars the ledger settled for this episode's calls (priced per call, so per call's tier)."""
        return float(self._cost)

    def transcript(self) -> list[dict[str, Any]]:
        return json.loads(json.dumps(self._transcript, ensure_ascii=False))

    # -- internals ------------------------------------------------------------------------------------------------

    def _append(self, role: str, content: Any) -> None:
        self._messages.append({"role": role, "content": content})
        if role == "assistant":
            safe = [_json_safe(b) for b in content]
        else:
            safe = json.loads(json.dumps(content, ensure_ascii=False))
            self._new_bytes += _bytes(content)
        self._transcript.append({"role": role, "content": safe})

    def _input_estimate(self) -> int:
        """An upper bound on the next call's input tokens: UTF-8 bytes of the new text (a token is at least one
        byte); on the first call, system + tools + first message plus ``TOOL_PROMPT_ALLOWANCE`` for the tool-use
        system prompt the API adds; later, the last call's whole input plus its output (appended back) plus the new
        messages."""
        if self._last_input is None:
            return _bytes(SYSTEM) + _bytes(TOOLS) + self._new_bytes + TOOL_PROMPT_ALLOWANCE
        return self._last_input + self._new_bytes

    def _call(self) -> Any:
        """One model call, tried up to ``TRIES`` times."""
        tries = 0
        while True:
            try:
                return self._try()
            except BaseException as exc:
                tries += 1
                if tries < TRIES and self._again(exc):
                    wait = _wait_s(exc, tries)
                else:
                    self._raise_api_error(exc)
                    raise
            _sleep(wait)

    def _again(self, exc: BaseException) -> bool:
        """Whether the SDK would try again after ``exc``."""
        status_errors, conn_errors, _base = self._errors
        if status_errors and isinstance(exc, status_errors):
            headers = getattr(getattr(exc, "response", None), "headers", None)
            told = headers.get("x-should-retry") if headers is not None else None
            if told in ("true", "false"):
                return told == "true"
            code = getattr(exc, "status_code", None)
            return isinstance(code, int) and (code in (408, 409, 429) or code >= 500)
        return bool(conn_errors) and isinstance(exc, conn_errors)

    def _unbilled(self, exc: BaseException) -> bool:
        """The server answered with an error, or the SDK refused to build the request. Anything else (a timeout, a lost
        connection, an unreadable answer, an interrupt) may have been billed."""
        if self._errors[0] and isinstance(exc, self._errors[0]):
            return True
        return type(exc) in (TypeError, ValueError)  # not subclasses: a JSON error is about an answer

    def _try(self) -> Any:
        estimate = self._input_estimate()
        reserved = self._ledger.reserve(self.model, estimate, self._max_tokens)  # BudgetStop propagates
        call = Usage()  # zero unless the call was, or may have been, billed
        billed = False
        try:
            try:
                response = self._client.messages.create(
                    model=self.model,
                    max_tokens=self._max_tokens,
                    system=SYSTEM,
                    tools=TOOLS,
                    messages=list(self._messages),
                    tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                    cache_control={"type": "ephemeral"},
                    **self._thinking,
                )
            except BaseException as exc:
                billed = not self._unbilled(exc)
                raise
            billed = True
            u = _get(response, "usage")
            keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            # readable only with both base counts (the cache counts may be absent): a partial usage could hide input
            if u is not None and all(_get(u, k) is not None for k in keys[:2]):
                call = Usage(calls=1,
                             input_tokens=int(_get(u, "input_tokens") or 0),
                             output_tokens=int(_get(u, "output_tokens") or 0),
                             cache_write_tokens=int(_get(u, "cache_creation_input_tokens") or 0),
                             cache_read_tokens=int(_get(u, "cache_read_input_tokens") or 0))
        finally:
            if billed and not call.calls:  # its usage can't be known: book the worst case, not zero
                # every input token at the cache-write price is the dearest case, so book the input as cache writes
                call = Usage(calls=1, cache_write_tokens=estimate, output_tokens=self._max_tokens)
            settled = self._ledger.settle(reserved, self.model, call)
            self._usage = self._usage + call
            self._cost += Fraction(settled)
        # The next call's input holds this call's input plus its own output (appended back as the assistant turn).
        self._last_input = call.input_tokens + call.cache_write_tokens + call.cache_read_tokens + call.output_tokens
        self._new_bytes = 0
        return response

    def _raise_api_error(self, exc: BaseException) -> None:
        """Turn an SDK error into ``AgentError("api_error")`` with the status and type only (never the message)."""
        status_errors, conn_errors, base_errors = self._errors
        if status_errors and isinstance(exc, status_errors):
            kind = _error_type(exc)
            code = getattr(exc, "status_code", None)
            raise AgentError("api_error", f"status {code if isinstance(code, int) else '?'}"
                                          + (f" {kind}" if kind else "")) from None
        if conn_errors and isinstance(exc, conn_errors):
            raise AgentError("api_error", f"connection: {type(exc).__name__}") from None
        if base_errors and isinstance(exc, base_errors):
            raise AgentError("api_error", type(exc).__name__) from None

    def _stop(self, unanswered: list[str] | None = None) -> None:
        self._done = True
        self._stopped = unanswered or []
        return None

    def _go_on(self, text: str) -> None:
        """After the agent stopped by itself: a user message, and the conversation goes on."""
        unanswered, self._stopped, self._done = self._stopped or [], None, False
        if not any(_get(b, "type") == "tool_use" or str(_get(b, "text") or "").strip()
                   for b in self._messages[-1]["content"]):
            self._messages.pop()  # a reply with no text (empty, or thinking only) may be refused when sent back
        if unanswered:
            self._append("user", [_tool_result(i, CUT_TOOL_TEXT, error=True) for i in unanswered]
                         + [{"type": "text", "text": text}])
        else:
            self._append("user", text)

    def _loop(self) -> dict[str, Any] | None:
        cuts = 0
        pauses = 0
        while True:
            response = self._call()
            content = _get(response, "content") or []
            stop = _get(response, "stop_reason")
            self._append("assistant", content)
            if stop == "refusal":
                self._done = True
                category = _get(_get(response, "stop_details"), "category")
                raise AgentError("refusal", category if isinstance(category, str) else "")
            if stop in ("pause_turn", "max_tokens") and not content:
                # re-sending an empty assistant turn would be a 400 dressed up as an api_error
                raise AgentError("bad_response", f"empty content with stop_reason {stop}")
            calls = [b for b in content if _get(b, "type") == "tool_use"]
            if stop == "pause_turn" and not calls:  # a paused turn holding a client tool call is handled as one
                pauses += 1
                if pauses > MAX_PAUSES:
                    self._done = True
                    raise AgentError("bad_response", "pause_turn without end")
                continue
            pauses = 0
            if stop == "model_context_window_exceeded":  # cut like max_tokens, but there is no room left to go on
                return self._stop([_get(b, "id") for b in calls])
            if stop == "max_tokens":  # a tool call in a cut reply is likely cut itself (still valid JSON): never run
                cuts += 1
                if cuts > MAX_CUTS:
                    return self._stop([_get(b, "id") for b in calls])
                answers: list[dict[str, Any]] = [_tool_result(_get(b, "id"), CUT_TOOL_TEXT, error=True)
                                                 for b in calls]
                self._append("user", answers + [{"type": "text", "text": CONTINUE_TEXT}])
                continue
            if not calls:
                return self._stop()
            first, rest = calls[0], [_get(b, "id") for b in calls[1:]]
            action, why = _check_input(first)
            if action is None:
                self._bad_inputs += 1
                if self._bad_inputs >= MAX_BAD_INPUTS:
                    self._done = True
                    raise AgentError("bad_response", f"{self._bad_inputs} invalid tool inputs in a row")
                self._append("user", [_tool_result(_get(first, "id"), why, error=True)]
                             + [_tool_result(i, NOT_RUN_TEXT, error=True) for i in rest])
                continue
            self._bad_inputs = 0
            self._pending = (_get(first, "id"), rest)
            return action
