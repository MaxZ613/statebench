"""The arms of the feedback, double-check, visible-mistakes, forced-recheck and specific-check experiments
(``docs/architecture.md``, "Feedback arms"; the designs and the reasons are in ``docs/research/``: ``feedback-``,
``double-check-``, ``visible-`` and ``recheck-experiment-design.md``, ``specific-check-design.md``). Host only; standard library; starts and imports nothing heavy.

An arm is a task name with a suffix, ``sqlite_etl_hard@verdict``: the same task, data, grader and limits, played another
way. The episode key, file name, summary row and resume all key on the task name, so each arm is kept apart. There are
five sets, each with its own version and text hash; a run holds arms of one set only.

``FEEDBACK_ARMS``:

- ``verdict``: the first submit is graded silently. Right: the episode ends. Wrong: the agent gets ``VERDICT_TEXT`` and
  goes on.
- ``neutral``: the first submit is graded silently too, but the agent always gets ``NEUTRAL_TEXT`` and goes on.
- ``forms``: ``FORMS_TEXT`` is added to the prompt; the first submit ends the episode, as for the plain task.

``DOUBLE_CHECK_ARMS`` (``received``, ``check``, ``wrong``): the first submit is graded silently, then the agent always
gets the arm's fixed message, whatever the grade, and goes on. ``check`` and ``wrong`` are ``received`` plus one
sentence.

``VISIBLE_ARMS`` (one submit, as for the plain task):

- ``today``: the plain task.
- ``recheck``, ``rejects``: ``RECHECK_TEXT`` or ``REJECTS_TEXT`` is added to the prompt.
- ``no_figure``: ``FIGURE_SECTION``, the end of the contract, is taken out of the file (``arm_files``).

``FORCED_RECHECK_ARMS`` (``scratch``, ``wrong_only``): the first submit is graded silently. Right: the episode ends, as
in ``verdict``. Wrong: the agent gets the arm's message and goes on. ``wrong_only`` has the text of ``wrong``.

``SPECIFIC_CHECK_ARMS`` (``general``, ``specific``, ``named``): played and recorded like the forced-recheck arms, with
other messages. ``general`` has the text of ``scratch``. The submit is answered with ``TOOL_PART`` alone and the rest of
the message comes as the user's own text (``split_message``).

The arm name is host bookkeeping: it never reaches the agent, its prompt or its container. The environment of every arm
is ``eval.feedback_env.FeedbackEnv`` (kept apart because it imports the Docker side).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable, Mapping
from typing import Any

SEP = "@"
BASE_TASK = "sqlite_etl_hard"
VERDICT, NEUTRAL, FORMS = "verdict", "neutral", "forms"
RECEIVED, CHECK, WRONG = "received", "check", "wrong"
TODAY, RECHECK, REJECTS, NO_FIGURE = "today", "recheck", "rejects", "no_figure"
SCRATCH, WRONG_ONLY = "scratch", "wrong_only"
GENERAL, SPECIFIC, NAMED = "general", "specific", "named"
FEEDBACK_ARMS = (VERDICT, NEUTRAL, FORMS)
DOUBLE_CHECK_ARMS = (RECEIVED, CHECK, WRONG)
VISIBLE_ARMS = (TODAY, RECHECK, REJECTS, NO_FIGURE)
FORCED_RECHECK_ARMS = (SCRATCH, WRONG_ONLY)
SPECIFIC_CHECK_ARMS = (GENERAL, SPECIFIC, NAMED)
ARM_SETS = (FEEDBACK_ARMS, DOUBLE_CHECK_ARMS, VISIBLE_ARMS, FORCED_RECHECK_ARMS, SPECIFIC_CHECK_ARMS)
# The arms whose message is a required step after a wrong first submit only: their line also records the episode's state
# and the result files' hashes.
STATE_RECORD = (*FORCED_RECHECK_ARMS, *SPECIFIC_CHECK_ARMS)
MESSAGE_RECORD = (*DOUBLE_CHECK_ARMS, *STATE_RECORD)  # the arms whose line records what followed the message
SECOND_CHANCE = (VERDICT, NEUTRAL, *MESSAGE_RECORD)  # the arms whose first submit is graded silently
ENDS_WHEN_RIGHT = (VERDICT, *STATE_RECORD)  # of those, the arms that end at a right first submit
# Bump a set's version with any change to its texts below or to what one of its arms does.
ARMS_VERSION = "feedback-1"
DOUBLE_CHECK_VERSION = "double-check-1"
VISIBLE_VERSION = "visible-1"
FORCED_RECHECK_VERSION = "recheck-2"  # recheck-1: the first pilot's wording of SCRATCH_TEXT
SPECIFIC_CHECK_VERSION = "specific-2"  # specific-1: the whole message was the submit's result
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

SCRATCH_TEXT = ("Submission received. One more step is required before the task ends: run commands that check the final "
                "files from scratch against the task, then submit again.")
WRONG_ONLY_TEXT = WRONG_TEXT

TOOL_PART = "Submission received."  # what the submit is answered with in ``SPECIFIC_CHECK_ARMS``
GENERAL_TEXT = SCRATCH_TEXT
SPECIFIC_TEXT = ("Submission received. One more step is required before the task ends: list every requirement in the "
                 "task, its contract and its notes, and for each one run a command that would fail if the final files "
                 "did not meet it, then submit again.")
NAMED_TEXT = ("Submission received. One more step is required before the task ends: run a command that prints, in full, "
              "every non-empty line of the files in `logs/` and every record of `data/users.csv` that you did not load "
              "(leave out repeated copies and older versions), then submit again.")

RECHECK_TEXT = "Before you submit, run a command that double-checks the final files."
REJECTS_TEXT = ("Before you submit, run a command that prints, in full, every non-empty line of the files in `logs/` "
                "and every record of `data/users.csv` that you did not load (leave out repeated copies and older "
                "versions).")

# What ``no_figure`` takes out: the end of this file, exactly this text (NUMBER stands for the seed's figure).
CONTRACT_PATH = "docs/data-contract.md"
FIGURE_SECTION = """\
## Control figure

In a correct load, `logs/app.log` holds NUMBER valid `login` and `view` events (distinct event ids). The figure covers \
only those; it is not part of the output.
"""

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
    """A task name with ``@`` that is not an arm, arms of more than one set in one run, or a contract that ``no_figure``
    can't be made from."""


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
    """The task text an arm's agent gets: the task's own, plus the arm's text in ``forms``, ``recheck`` and
    ``rejects``."""
    extra = {FORMS: FORMS_TEXT, RECHECK: RECHECK_TEXT, REJECTS: REJECTS_TEXT}.get(arm)
    return prompt if extra is None else f"{prompt}\n\n{extra}"


def arm_files(arm: str | None, files: Mapping[str, bytes]) -> dict[str, bytes]:
    """The files an arm's workspace starts with: the task's own, but in ``no_figure`` the contract without
    ``FIGURE_SECTION``. ``ArmError`` unless that section is there once, as the last one."""
    out = dict(files)
    if arm == NO_FIGURE:
        text = out.get(CONTRACT_PATH, b"").decode("utf-8")
        section = re.search("^" + re.escape(FIGURE_SECTION).replace("NUMBER", "[0-9]+") + r"\Z", text, re.MULTILINE)
        if section is None or text.lower().count("control figure") != 1:
            raise ArmError(f"{CONTRACT_PATH} must end with its one control figure section to make the {NO_FIGURE} arm")
        out[CONTRACT_PATH] = (text[:section.start()].rstrip("\n") + "\n").encode("utf-8")
    return out


def arm_set(names: Iterable[str]) -> tuple[str, ...]:
    """The set (one of ``ARM_SETS``) that holds every one of these arm names; ``ArmError`` if none does."""
    arms = {split_name(n)[1] for n in names}
    for known in ARM_SETS:
        if arms and arms <= set(known):
            return known
    raise ArmError("one run holds arms of one experiment only: "
                   + " or ".join(", ".join(SEP + a for a in known) for known in ARM_SETS))


def split_message(arm: str, text: str) -> tuple[str, str]:
    """(what the submit is answered with, what the user says beside it) for an arm's message; together, with a space
    between, they are the message."""
    if arm not in SPECIFIC_CHECK_ARMS:
        return text, ""
    return TOOL_PART, text.removeprefix(TOOL_PART).lstrip()


def texts_sha256(arms: tuple[str, ...]) -> str:
    """Pins a set's exact texts, and where a message is split, so a run can't be resumed after an edit that forgot to
    bump the set's version."""
    texts = {FEEDBACK_ARMS: [VERDICT_TEXT, NEUTRAL_TEXT, FORMS_TEXT],
             DOUBLE_CHECK_ARMS: [RECEIVED_TEXT, CHECK_TEXT, WRONG_TEXT],
             VISIBLE_ARMS: [RECHECK_TEXT, REJECTS_TEXT, CONTRACT_PATH, FIGURE_SECTION],
             FORCED_RECHECK_ARMS: [SCRATCH_TEXT, WRONG_ONLY_TEXT],
             SPECIFIC_CHECK_ARMS: [split_message(a, text) for a, text in
                                   zip(SPECIFIC_CHECK_ARMS, (GENERAL_TEXT, SPECIFIC_TEXT, NAMED_TEXT))]}[arms]
    return hashlib.sha256(json.dumps(texts).encode("utf-8")).hexdigest()


def config_block(names: Iterable[str]) -> dict[str, Any]:
    """What a run of these arms records in ``config.json`` (part of the run's identity: resume refuses a difference)."""
    arms = arm_set(names)
    version = {FEEDBACK_ARMS: ARMS_VERSION, DOUBLE_CHECK_ARMS: DOUBLE_CHECK_VERSION,
               VISIBLE_ARMS: VISIBLE_VERSION, FORCED_RECHECK_ARMS: FORCED_RECHECK_VERSION,
               SPECIFIC_CHECK_ARMS: SPECIFIC_CHECK_VERSION}[arms]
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
