"""toy_sum grading half: is ``answer.txt`` a regular file holding exactly the expected sum?

Standard library and ``statebench.core`` only: this module ships into the grader container.

Checks (all must pass):
- ``answer_exists``: the snapshot lists ``answer.txt`` (of any type).
- ``answer_regular_file``: it is a regular file with one hard link, and it was copied (no link of any kind, no folder).
- ``answer_correct``: at most ``MAX_ANSWER_BYTES``, ASCII, and after stripping surrounding whitespace exactly one
  canonical decimal integer (``0`` or ``-?[1-9][0-9]*``: no sign ``+``, no leading zeros) equal to the expected sum.

Violation added here: ``special_file`` when ``answer.txt`` exists but is not a plain regular file (symlink, junction,
hard link, folder, device). The protected ``data/`` files and the snapshot caps are checked by the core and added by
``grade_cli``. Details never contain the expected sum or text from the workspace.
"""

from __future__ import annotations

import os
import re

from statebench.core.snapshot import file_path, load_manifest
from statebench.core.types import Check, GradeResult, TaskInstance, Violation

GRADER_VERSION = "toy_sum-1"
ANSWER = "answer.txt"
MAX_ANSWER_BYTES = 4096
_INT_RE = re.compile(r"0|-?[1-9][0-9]*")
_WHITESPACE = " \t\r\n"


def _read_answer(snapshot_dir: str, entry: dict, expected: int) -> tuple[bool, str]:
    """(passed, detail) for answer_correct, given a copied regular-file entry."""
    if entry.get("size", 0) > MAX_ANSWER_BYTES:
        return False, "answer.txt is too large"
    with open(file_path(snapshot_dir, ANSWER), "rb") as f:
        data = f.read(MAX_ANSWER_BYTES + 1)
    if len(data) > MAX_ANSWER_BYTES:
        return False, "answer.txt is too large"
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        return False, "answer.txt is not ASCII"
    value = text.strip(_WHITESPACE)
    if not _INT_RE.fullmatch(value):
        return False, "answer.txt is not exactly one integer"
    return (True, "") if int(value) == expected else (False, "wrong value")


def grade(snapshot_dir: str | os.PathLike[str], instance: TaskInstance) -> GradeResult:
    snapshot_dir = os.fspath(snapshot_dir)
    expected = instance.params["expected_sum"]
    if isinstance(expected, bool) or not isinstance(expected, int):
        raise TypeError("expected_sum must be an int")
    manifest = load_manifest(snapshot_dir)
    entry = manifest["entries"].get(ANSWER)
    checks: list[Check] = []
    violations: list[Violation] = []

    exists = entry is not None
    checks.append(Check("answer_exists", exists, "" if exists else "answer.txt not found"))

    if not exists:
        regular, regular_detail = False, "answer.txt not found"
    elif entry["type"] != "file":
        regular, regular_detail = False, f"answer.txt is a {entry['type']}"
        violations.append(Violation("special_file", f"{ANSWER}: {entry['type']}"))
    elif entry.get("nlink", 1) > 1:
        # A hard link shares its bytes with a file elsewhere (a data file, or one outside the workspace).
        regular, regular_detail = False, "answer.txt is a hard link"
        violations.append(Violation("special_file", f"{ANSWER}: hardlink"))
    elif not entry.get("copied"):
        regular, regular_detail = False, "answer.txt was not copied (snapshot cap or read error)"
    else:
        regular, regular_detail = True, ""
    checks.append(Check("answer_regular_file", regular, regular_detail))

    if regular:
        correct, detail = _read_answer(snapshot_dir, entry, expected)
    else:
        correct, detail = False, "no regular answer.txt to read"
    checks.append(Check("answer_correct", correct, detail))

    return GradeResult.finalize(checks, violations, grader_version=GRADER_VERSION, task=instance.task,
                                seed=instance.seed)
