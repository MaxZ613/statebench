"""settings_move grading half (trial version): does ``settings.json`` hold the right value of every setting for every shop?

Standard library and ``statebench.core`` only: this module ships into the grader container. The file is read only
through ``statebench.core.jsonsafe`` from the snapshot copy; nothing in the workspace is run.

Checks, in this order:
- ``settings_readable``: ``settings.json`` is a regular file of at most 1 MB that holds one JSON object
  (``jsonsafe`` names the reason: a repeated key, NaN, too deep, ...).
- ``settings_complete``: it has exactly the expected shops, each an object with exactly the expected settings.
- ``values_correct``: every value is right. Values are compared by kind: ``true`` is not ``1`` and ``"45"`` is not
  ``45``; a number without a fraction is the same however it is written (``5400.0`` is ``5400``).

The old files and the guide are protected: the core adds ``protected_modified`` / ``protected_missing``.

Hidden params hold two hashes only: ``names_sha256`` (the shops and settings) and ``values_sha256`` (everything).
Details give counts and reasons, never an expected value.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from statebench.core import jsonsafe
from statebench.core.snapshot import FILES_DIR, load_manifest
from statebench.core.types import Check, GradeResult, TaskInstance

# Bump for any change to the checks, and also when the generated data changes (task.FORMS_IN_USE included):
# tools/settings_screen.py compares a run with today's data and refuses a run of another version.
GRADER_VERSION = "settings_move-0"
SETTINGS_PATH = "settings.json"
CHECKS = ("settings_readable", "settings_complete", "values_correct")


def plain(value: Any) -> Any:
    """A float without a fraction as the integer it equals; anything else as it is."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def names_digest(settings: dict[str, Any]) -> str:
    """The shops and their setting names. A shop that is not an object counts as ``null``."""
    return _digest({shop: sorted(v) if isinstance(v, dict) else None for shop, v in settings.items()})


def values_digest(settings: dict[str, Any]) -> str:
    """The canonical hash of ``{shop: {setting: value}}``. The generator stores it for the right answer."""
    return _digest({shop: {k: plain(x) for k, x in v.items()} if isinstance(v, dict) else None
                    for shop, v in settings.items()})


def grade(snapshot_dir: str | os.PathLike[str], instance: TaskInstance) -> GradeResult:
    snapshot_dir = os.path.abspath(os.fspath(snapshot_dir))
    results = {name: (False, "not compared") for name in CHECKS}
    try:
        settings = jsonsafe.read_object(os.path.join(snapshot_dir, FILES_DIR), SETTINGS_PATH,
                                        load_manifest(snapshot_dir))
    except jsonsafe.JsonProblem as problem:
        results["settings_readable"] = (False, f"{SETTINGS_PATH}: {problem}")
    else:
        results["settings_readable"] = (True, "")
        count = sum(len(v) for v in settings.values() if isinstance(v, dict))
        found = f"{len(settings)} shops with {count} values"
        if names_digest(settings) != instance.params["names_sha256"]:
            results["settings_complete"] = (False, f"{found}; not exactly the expected shops and settings")
        else:
            results["settings_complete"] = (True, "")
            right = values_digest(settings) == instance.params["values_sha256"]
            results["values_correct"] = (right, "" if right else f"{found}; not the expected values")
    checks = [Check(name, *results[name]) for name in CHECKS]
    return GradeResult.finalize(checks, [], grader_version=GRADER_VERSION, task=instance.task, seed=instance.seed)
