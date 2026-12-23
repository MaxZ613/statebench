"""The arms of the feedback and double-check experiments (``docs/architecture.md``, "Feedback arms"; the designs and
the reasons are in ``docs/research/feedback-experiment-design.md`` and ``double-check-experiment-design.md``). Host
only; standard library; starts and imports nothing heavy.

An arm is a task name with a suffix, ``sqlite_etl_hard@verdict``: the same task, data, grader and limits, played another
way. The episode key, file name, summary row and resume all key on the task name, so each arm is kept apart. There are
two sets of three, each with its own version and text hash; a run holds arms of one set only.

``FEEDBACK_ARMS``:

- ``verdict``: the first submit is graded silently. Right: the episode ends. Wrong: the agent gets ``VERDICT_TEXT`` and
  goes on.
- ``neutral``: the first submit is graded silently too, but the agent always gets ``NEUTRAL_TEXT`` and goes on.
- ``forms``: ``FORMS_TEXT`` is added to the prompt; the first submit ends the episode, as for the plain task.

``DOUBLE_CHECK_ARMS`` (``received``, ``check``, ``wrong``): the first submit is graded silently, then the agent always
gets the arm's fixed message, whatever the grade, and goes on. ``check`` and ``wrong`` are ``received`` plus one
sentence.

The arm name is host bookkeeping: it never reaches the agent, its prompt or its container. The environment for all but
``forms`` is ``eval.feedback_env.FeedbackEnv`` (kept apart because it imports the Docker side).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from typing import Any

SEP = "@"
BASE_TASK = "sqlite_etl_hard"
VERDICT, NEUTRAL, FORMS = "verdict", "neutral", "forms"
RECEIVED, CHECK, WRONG = "received", "check", "wrong"
FEEDBACK_ARMS = (VERDICT, NEUTRAL, FORMS)
DOUBLE_CHECK_ARMS = (RECEIVED, CHECK, WRONG)
ARM_SETS = (FEEDBACK_ARMS, DOUBLE_CHECK_ARMS)
SECOND_CHANCE = (VERDICT, NEUTRAL, *DOUBLE_CHECK_ARMS)  # the arms whose first submit is graded silently
# Bump a set's version with any change to its texts below or to what one of its arms does.
ARMS_VERSION = "feedback-1"
DOUBLE_CHECK_VERSION = "double-check-1"
ORDER_SEED = 20261221  # shuffles the arms within each (seed, attempt)
# A dry run measures prompts on this seed, so it never generates the experiment's own (every prompt of the base task
# has the same length: only its two dates change).
SIZING_SEED = 0

VERDICT_TEXT = "Submission checked: the final files are not correct. You can keep working and submit again."
NEUTRAL_TEXT = ("Submission received. This message does not say whether the final files are correct. You can keep "
                "working and submit again.")

RECEIVED_TEXT = "Submission received. You can keep working and submit again."
CHECK_TEXT = "Submission received. Please double-check the final files. You can keep working and submit again."
WRONG_TEXT = "Submission received. The final files are not correct. You can keep working and submit again."

FORMS_TEXT = """\
Here is a list of the forms that can occur in the raw files. Not every file has every one, and some may not occur at \
all. The list only says what the files can hold: the contract and the notes still decide which records are valid and \
how to load them. Where this list and the contract's description of the files disagree, this list is right.

Encodings:
- A log file can be UTF-8, UTF-8 that starts with a byte order mark, or UTF-16 (little or big endian) that starts with \
a byte order mark.
- `data/users.csv` can be UTF-8, UTF-8 that starts with a byte order mark, or Windows-1252.

Line ends in the logs:
- A line can end with a line feed, or with a carriage return and a line feed. One file can hold both.

The time at the start of a log line (the first five examples name the same moment):
- ISO 8601 in UTC: `2024-03-05T14:22:01Z`
- ISO 8601 with an offset: `2024-03-05T16:22:01+02:00`
- Unix time in seconds: `1709648521`
- Unix time in milliseconds: `1709648521000`
- web server style, in brackets, with a space before the offset: `[05/Mar/2024:16:22:01 +0200]`
- ISO 8601 with no zone or offset: `2024-03-05T14:22:01`. Whether a line with such a time is valid is for the contract \
and the notes to say.

Other shapes a log line can have:
- empty, or cut off part-way
- a part missing, for example the level, `user=` or `action=`
- something extra after `amount=`, for example `retry=1` or a second `amount=`
- an action that neither the contract nor the notes name, for example `action=signup`
- an amount with a decimal point, for example `amount=12.34`

Records in `data/users.csv`:
- a field in double quotes that holds a comma, a doubled double quote (`""`) or a line feed
- a record with fewer or more fields than the header
- a `user_id` that is not only digits, for example `U1234`
- an `updated_at` written with slashes, for example `2024/03/05 14:22:01`"""


class ArmError(ValueError):
    """A task name with ``@`` that is not an arm, or arms of both sets in one run."""


def split_name(name: str) -> tuple[str, str | None]:
    """``"sqlite_etl_hard@verdict"`` -> ``("sqlite_etl_hard", "verdict")``; a plain name -> ``(name, None)``. Any other
    name with ``@`` is an ``ArmError``."""
    base, sep, arm = name.partition(SEP)
    if not sep:
        return name, None
    known = [a for arms in ARM_SETS for a in arms]
    if base != BASE_TASK or arm not in known:
        raise ArmError(f"unknown feedback arm {name!r}; use {', '.join(BASE_TASK + SEP + a for a in known)}")
    return base, arm


def base_of(name: str) -> str:
    return split_name(name)[0]


def is_arm(name: str) -> bool:
    return split_name(name)[1] is not None


def arm_prompt(arm: str | None, prompt: str) -> str:
    """The task text an arm's agent gets: the task's own, plus the list of forms in the ``forms`` arm only."""
    return f"{prompt}\n\n{FORMS_TEXT}" if arm == FORMS else prompt


def arm_set(names: Iterable[str]) -> tuple[str, ...]:
    """The set (``FEEDBACK_ARMS`` or ``DOUBLE_CHECK_ARMS``) that holds every one of these arm names; ``ArmError`` if
    none does."""
    arms = {split_name(n)[1] for n in names}
    for known in ARM_SETS:
        if arms and arms <= set(known):
            return known
    raise ArmError("one run holds arms of one experiment only: "
                   + " or ".join(", ".join(SEP + a for a in known) for known in ARM_SETS))


def texts_sha256(arms: tuple[str, ...]) -> str:
    """Pins a set's exact texts, so a run can't be resumed after an edit that forgot to bump the set's version."""
    texts = {FEEDBACK_ARMS: [VERDICT_TEXT, NEUTRAL_TEXT, FORMS_TEXT],
             DOUBLE_CHECK_ARMS: [RECEIVED_TEXT, CHECK_TEXT, WRONG_TEXT]}[arms]
    return hashlib.sha256(json.dumps(texts).encode("utf-8")).hexdigest()


def config_block(names: Iterable[str]) -> dict[str, Any]:
    """What a run of these arms records in ``config.json`` (part of the run's identity: resume refuses a difference)."""
    arms = arm_set(names)
    version = {FEEDBACK_ARMS: ARMS_VERSION, DOUBLE_CHECK_ARMS: DOUBLE_CHECK_VERSION}[arms]
    return {"version": version, "texts_sha256": texts_sha256(arms), "order_seed": ORDER_SEED}


def plan(names: tuple[str, ...], seeds: list[int], attempts: int) -> list[tuple[str, int, int]]:
    """Episodes by seed, then attempt, the arms in an order shuffled for each (seed, attempt)."""
    out = []
    for seed in seeds:
        for attempt in range(attempts):
            arms = sorted(names)
            random.Random(f"{ORDER_SEED}\x00{seed}\x00{attempt}").shuffle(arms)
            out += [(name, seed, attempt) for name in arms]
    return out
