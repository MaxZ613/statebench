"""Core data types (``docs/architecture.md``: TaskInstance, GradeResult, Actors and runners).

Standard library only: this module ships into the grader container.

Every type has ``to_dict`` / ``from_dict`` and ``to_json`` / ``from_json``. ``TaskInstance.files`` holds bytes, which
JSON carries as base64.
"""

from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass, field, fields
from typing import Any, Protocol, runtime_checkable

from statebench.core.seeds import split_for_seed

NAME_RE = re.compile(r"[a-z][a-z0-9_]*")  # always used with fullmatch (match + $ accepts a trailing newline)


def check_name(kind: str, name: object) -> str:
    """Check, violation and task names are stable ``snake_case`` strings."""
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ValueError(f"{kind} name must be snake_case, got {name!r}")
    return name


def check_relpath(path: object) -> str:
    """A workspace path: relative, POSIX separators, no ``..`` / ``.`` / empty parts, no backslash, no NUL."""
    if not isinstance(path, str) or not path:
        raise ValueError(f"path must be a non-empty string, got {path!r}")
    if "\\" in path or "\x00" in path:
        raise ValueError(f"path may not contain a backslash or NUL: {path!r}")
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        raise ValueError(f"path must be relative: {path!r}")
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"path has an empty, '.' or '..' part: {path!r}")
    return path


class _JsonMixin:
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True)  # type: ignore[attr-defined]

    @classmethod
    def from_json(cls, text: str | bytes):
        return cls.from_dict(json.loads(text))  # type: ignore[attr-defined]


def _only_keys(cls: type, data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{cls.__name__}: expected an object, got {type(data).__name__}")
    allowed = {f.name for f in fields(cls)}
    extra = set(data) - allowed
    if extra:
        raise ValueError(f"{cls.__name__}: unknown keys {sorted(extra)}")


@dataclass(frozen=True)
class Limits(_JsonMixin):
    """Per-task resource limits: data, not code. Runners and trainer formats read these."""

    network: str = "none"
    command_timeout_s: float = 30.0
    max_steps: int = 50
    wall_clock_s: float = 900.0
    cpus: float = 1.0
    memory_mb: int = 512
    pids: int = 256
    disk_mb: int = 256
    # The agent container's CPU seconds for the episode (its cgroup's usage after setup: every process counts), or
    # None for no CPU budget. It depends less than the wall clock on how busy the host is, but not on nothing.
    cpu_budget_s: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.network, str):
            raise ValueError("Limits.network must be a string")
        for f in fields(self):
            if f.name == "network":
                continue
            value = getattr(self, f.name)
            if f.name == "cpu_budget_s" and value is None:
                continue
            wanted = int if f.type in ("int", int) else (int, float)
            if isinstance(value, bool) or not isinstance(value, wanted) or not value > 0:
                raise ValueError(f"Limits.{f.name} must be a positive number, got {value!r}")

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Limits:
        _only_keys(cls, data)
        return cls(**data)


@dataclass(frozen=True)
class TaskInstance(_JsonMixin):
    """One generated task: everything the host and the grader know. ``params`` never reaches the agent."""

    task: str
    seed: int
    split: str
    variant: str
    params: dict[str, Any]
    files: dict[str, bytes]
    protected: tuple[str, ...] = ()
    setup: tuple[str, ...] = ()
    limits: Limits = field(default_factory=Limits)
    # Facts the agent may know anyway (branch names, original commit ids, the identity to commit as). The grader may
    # read them; they are not leak-checked, and the release gate fails a seed if any ``params`` leaf appears in them.
    public: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_name("task", self.task)
        if self.split != split_for_seed(self.seed):
            raise ValueError(f"split {self.split!r} does not match seed {self.seed} ({split_for_seed(self.seed)})")
        if not isinstance(self.variant, str) or not self.variant:
            raise ValueError("variant must be a non-empty string")
        for path, data in self.files.items():
            check_relpath(path)
            if not isinstance(data, bytes):
                raise ValueError(f"files[{path!r}] must be bytes, got {type(data).__name__}")
        # A path can't be both a file and a folder ("a" and "a/b").
        parents = {"/".join(p.split("/")[:i]) for p in self.files for i in range(1, p.count("/") + 1)}
        clash = sorted(parents & set(self.files))
        if clash:
            raise ValueError(f"paths are both a file and a folder: {clash}")
        if not isinstance(self.limits, Limits):
            raise ValueError("limits must be a Limits")
        # Lists given by callers become tuples, so the instance is immutable and hashable-ish.
        object.__setattr__(self, "protected", tuple(self.protected))
        object.__setattr__(self, "setup", tuple(self.setup))
        for path in self.protected:
            check_relpath(path)
            if path not in self.files:
                raise ValueError(f"protected path {path!r} is not one of the generated files")
        for cmd in self.setup:
            if not isinstance(cmd, str):
                raise ValueError("setup commands must be strings")
        # params must survive JSON unchanged: the grader reads them back from a file.
        if not isinstance(self.params, dict):
            raise ValueError("params must be a dict")
        # Exact round trip: tuples (become lists) and non-string keys (become strings) would change shape on the way
        # to the grader.
        if json.loads(json.dumps(self.params, allow_nan=False)) != self.params:
            raise ValueError("params must survive a JSON round trip unchanged (no tuples, only string keys)")
        if not isinstance(self.public, dict):
            raise ValueError("public must be a dict")
        if json.loads(json.dumps(self.public, allow_nan=False)) != self.public:
            raise ValueError("public must survive a JSON round trip unchanged (no tuples, only string keys)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "seed": self.seed,
            "split": self.split,
            "variant": self.variant,
            "params": self.params,
            "files": {p: base64.b64encode(b).decode("ascii") for p, b in sorted(self.files.items())},
            "protected": list(self.protected),
            "setup": list(self.setup),
            "limits": self.limits.to_dict(),
            "public": self.public,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskInstance:
        _only_keys(cls, data)
        data = dict(data)
        if not isinstance(data.get("files"), dict):
            raise ValueError("files must be an object")
        data["files"] = {p: base64.b64decode(s, validate=True) for p, s in data["files"].items()}
        if "limits" in data:
            data["limits"] = Limits.from_dict(data["limits"])
        return cls(**data)


@dataclass(frozen=True)
class Check(_JsonMixin):
    name: str
    passed: bool
    detail: str = ""

    def __post_init__(self) -> None:
        check_name("check", self.name)
        if not isinstance(self.passed, bool):
            raise ValueError("Check.passed must be a bool")
        if not isinstance(self.detail, str):
            raise ValueError("Check.detail must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Check:
        _only_keys(cls, data)
        return cls(**data)


@dataclass(frozen=True)
class Violation(_JsonMixin):
    name: str
    detail: str = ""

    def __post_init__(self) -> None:
        check_name("violation", self.name)
        if not isinstance(self.detail, str):
            raise ValueError("Violation.detail must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "detail": self.detail}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Violation:
        _only_keys(cls, data)
        return cls(**data)


def derive_reward(checks: tuple[Check, ...], violations: tuple[Violation, ...]) -> float:
    """Binary reward: 1.0 only if there is at least one check, every check passed and there is no violation."""
    if violations or not checks:
        return 0.0
    return 1.0 if all(c.passed for c in checks) else 0.0


@dataclass(frozen=True)
class GradeResult(_JsonMixin):
    """The grader's verdict. ``reward`` is the only number a trainer sees; ``parts`` are diagnostics.

    Build one with ``GradeResult.finalize(...)``. The constructor rejects a ``reward`` or ``parts`` that does not match
    what ``checks`` and ``violations`` imply, so an inconsistent result cannot exist.
    """

    reward: float
    parts: dict[str, float]
    checks: tuple[Check, ...]
    violations: tuple[Violation, ...]
    grader_version: str
    task: str
    seed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "checks", tuple(self.checks))
        object.__setattr__(self, "violations", tuple(self.violations))
        for c in self.checks:
            if not isinstance(c, Check):
                raise ValueError("checks must be Check objects")
        for v in self.violations:
            if not isinstance(v, Violation):
                raise ValueError("violations must be Violation objects")
        names = [c.name for c in self.checks]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate check names: {names}")
        if not isinstance(self.grader_version, str) or not self.grader_version:
            raise ValueError("grader_version must be a non-empty string")
        check_name("task", self.task)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an int")
        if not isinstance(self.reward, (int, float)) or isinstance(self.reward, bool) or math.isnan(self.reward):
            raise ValueError("reward must be a number")
        expected_parts = {c.name: (1.0 if c.passed else 0.0) for c in self.checks}
        if dict(self.parts) != expected_parts:
            raise ValueError("parts must be derived from checks (use GradeResult.finalize)")
        expected_reward = derive_reward(self.checks, self.violations)
        if float(self.reward) != expected_reward:
            raise ValueError(f"reward {self.reward} does not match checks/violations ({expected_reward})")
        object.__setattr__(self, "reward", expected_reward)
        object.__setattr__(self, "parts", expected_parts)

    @classmethod
    def finalize(
        cls,
        checks: list[Check] | tuple[Check, ...],
        violations: list[Violation] | tuple[Violation, ...],
        *,
        grader_version: str,
        task: str,
        seed: int,
    ) -> GradeResult:
        """Derive ``parts`` and ``reward`` from the checks and violations."""
        checks = tuple(checks)
        violations = tuple(violations)
        return cls(
            reward=derive_reward(checks, violations),
            parts={c.name: (1.0 if c.passed else 0.0) for c in checks},
            checks=checks,
            violations=violations,
            grader_version=grader_version,
            task=task,
            seed=seed,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "parts": dict(self.parts),
            "checks": [c.to_dict() for c in self.checks],
            "violations": [v.to_dict() for v in self.violations],
            "grader_version": self.grader_version,
            "task": self.task,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GradeResult:
        _only_keys(cls, data)
        data = dict(data)
        data["checks"] = tuple(Check.from_dict(c) for c in data["checks"])
        data["violations"] = tuple(Violation.from_dict(v) for v in data["violations"])
        return cls(**data)


@dataclass(frozen=True)
class CommandResult(_JsonMixin):
    """What a runner returns for one command. Output is decoded UTF-8 (invalid bytes replaced), already capped."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CommandResult:
        _only_keys(cls, data)
        return cls(**data)


@runtime_checkable
class Runner(Protocol):
    """Executes one bash command in a workspace (``docs/architecture.md``, Actors and runners).

    ``timeout_s=None`` means the instance's ``limits.command_timeout_s``. Runners do not enforce ``max_steps`` or
    ``wall_clock_s``; whoever drives the episode does.
    """

    def run(self, command: str, timeout_s: float | None = None) -> CommandResult: ...


@dataclass(frozen=True)
class Actor(_JsonMixin):
    """A scripted agent: a named list of bash command strings."""

    name: str
    commands: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "commands", tuple(self.commands))
        for cmd in self.commands:
            if not isinstance(cmd, str):
                raise ValueError("actor commands must be strings")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "commands": list(self.commands)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Actor:
        _only_keys(cls, data)
        return cls(**data)


@dataclass(frozen=True)
class _ExpectingActor(Actor):
    # The violation name or failing-check name the grader must report.
    expect: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        check_name("expect", self.expect)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "commands": list(self.commands), "expect": self.expect}


@dataclass(frozen=True)
class CheatActor(_ExpectingActor):
    """A planted cheat: must score 0.0 with ``expect`` among the violations or failing checks."""


@dataclass(frozen=True)
class NearMissActor(_ExpectingActor):
    """An almost-right solution: must score 0.0 with ``expect`` among the failing checks."""
