"""Runners execute actor commands in a workspace. Host-only: never imported by ``statebench.core``."""

from __future__ import annotations

from statebench.core.types import Actor, CommandResult, Runner


def run_actor(runner: Runner, actor: Actor) -> list[CommandResult]:
    """Run every command of ``actor`` in order with the runner's default timeout; return all results.

    A failing or timed-out command does not stop the actor: a scripted agent keeps typing, and the grader judges the
    end state, not the exit codes.
    """
    return [runner.run(command) for command in actor.commands]
