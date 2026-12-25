"""A scripted stand-in for the ``anthropic`` client (no network, no key). Test helper only.

``FakeClient(script)`` plays ``script`` in order: each item is a response (see ``response``) or an exception to raise.
``client.calls`` holds a deep copy of every ``messages.create`` kwargs dict, taken at call time.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any


class APIError(Exception):
    """The SDK's base error class (its own message must never be reported)."""


class APIStatusError(APIError):
    """Mimics the SDK's status error: ``status_code``, ``type``, ``body`` and a message that must never be reported."""

    def __init__(self, status_code: int, type_: str, message: str = "secret body text",
                 headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.type = type_
        self.response = SimpleNamespace(headers=headers or {})
        self.message = message
        self.body = {"type": "error", "error": {"type": type_, "message": message}}


class BodyOnlyStatusError(APIStatusError):
    """A status error whose type is only in ``body`` (no ``type`` attribute)."""

    def __init__(self, status_code: int, body: object) -> None:  # noqa: deliberately skips APIStatusError.__init__
        APIError.__init__(self, "secret body text")
        self.status_code = status_code
        self.body = body


class APIConnectionError(APIError):
    pass


class APITimeoutError(APIConnectionError):
    pass


class Block:
    """An SDK-like content block object (attribute access plus ``to_dict()``)."""

    def __init__(self, **data: Any) -> None:
        self._data = data
        for k, v in data.items():
            setattr(self, k, v)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)


def usage(inp: int = 100, out: int = 20, cw: int = 0, cr: int = 0) -> SimpleNamespace:
    return SimpleNamespace(input_tokens=inp, output_tokens=out, cache_creation_input_tokens=cw,
                           cache_read_input_tokens=cr)


def response(content: list[Any], stop_reason: str, *, use: SimpleNamespace | None = None,
             category: str | None = None) -> SimpleNamespace:
    details = SimpleNamespace(type="refusal", category=category, explanation="x") if stop_reason == "refusal" else None
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=use or usage(), stop_details=details)


def text(t: str) -> dict[str, Any]:
    return {"type": "text", "text": t}


def thinking(sig: str = "sig") -> dict[str, Any]:
    return {"type": "thinking", "thinking": "", "signature": sig}


def tool(id_: str, name: str, inp: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": id_, "name": name, "input": inp}


def bash(id_: str, command: str) -> dict[str, Any]:
    return tool(id_, "bash", {"command": command})


class _Messages:
    def __init__(self, owner: FakeClient) -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> Any:
        if self._owner.log is not None:
            self._owner.log.append("create")
        self._owner.calls.append(copy.deepcopy(kwargs))
        if not self._owner.script:
            raise AssertionError("the fake client ran out of scripted responses")
        item = self._owner.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    APIStatusError = APIStatusError
    APIConnectionError = APIConnectionError
    APIError = APIError

    instances: list[FakeClient] = []  # every client made in a test, for the after-test checks

    def __init__(self, script: list[Any], log: list[str] | None = None) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.log = log  # shared with the fake ledger: one ordered record of reserve / create / settle
        self.messages = _Messages(self)
        FakeClient.instances.append(self)


def _field(block: Any, key: str) -> Any:
    return block.get(key) if isinstance(block, dict) else getattr(block, key, None)


def check_pairing(client: FakeClient) -> None:
    """In every request: each assistant ``tool_use`` id is answered by exactly one ``tool_result`` at the start of the
    next user message, in order, and that message answers nothing else."""
    for n, call in enumerate(client.calls):
        msgs = call["messages"]
        for i, m in enumerate(msgs):
            content = m["content"] if isinstance(m["content"], list) else []
            if m["role"] == "assistant":
                ids = [_field(b, "id") for b in content if _field(b, "type") == "tool_use"]
                if not ids:
                    continue
                assert i + 1 < len(msgs), f"request {n}: tool_use {ids} sent with no tool_result after it"
                nxt = msgs[i + 1]
                assert nxt["role"] == "user" and isinstance(nxt["content"], list), f"request {n}: no results"
                lead = [_field(b, "tool_use_id") for b in nxt["content"][:len(ids)]
                        if _field(b, "type") == "tool_result"]
                assert lead == ids, f"request {n}: results {lead} for calls {ids}"
                rest = [b for b in nxt["content"][len(ids):] if _field(b, "type") == "tool_result"]
                assert not rest, f"request {n}: extra tool_result blocks"
            elif m["role"] == "user" and any(_field(b, "type") == "tool_result" for b in content):
                assert i > 0 and msgs[i - 1]["role"] == "assistant", f"request {n}: tool_result after no call"


def check_order(log: list[str]) -> None:
    """Every call is reserve -> create -> settle; a refused reserve ("stop") makes no call and ends the log."""
    i = 0
    while i < len(log):
        if log[i] == "stop":
            assert i == len(log) - 1, log
            return
        assert log[i:i + 3] == ["reserve", "create", "settle"], log
        i += 3
