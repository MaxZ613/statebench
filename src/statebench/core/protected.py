"""Shared violations every task gets: protected files and snapshot caps (``docs/architecture.md``, GradeResult).

Standard library only: this module ships into the grader container.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

from statebench.core.snapshot import load_manifest
from statebench.core.types import TaskInstance, Violation

PROTECTED_MODIFIED = "protected_modified"
PROTECTED_MISSING = "protected_missing"
SNAPSHOT_CAPS = "snapshot_caps"
SPECIAL_FILE = "special_file"
GRADER_ERROR = "grader_error"


def check_protected(manifest: dict[str, Any], instance: TaskInstance) -> list[Violation]:
    """Compare each protected path's snapshot hash with the hash of the bytes the generator wrote.

    - not in the manifest (deleted, or a parent folder replaced by a link) -> ``protected_missing``
    - present but not a regular file (symlink, junction, folder, device, ...) -> ``special_file``; never followed
    - a regular file with more than one hard link -> ``special_file``
    - a regular file whose hash differs, or that was not copied (cap or read error) -> ``protected_modified``
    """
    entries = manifest["entries"]
    out: list[Violation] = []
    for path in instance.protected:
        expected = hashlib.sha256(instance.files[path]).hexdigest()
        entry = entries.get(path)
        if entry is None:
            out.append(Violation(PROTECTED_MISSING, path))
        elif entry["type"] != "file":
            out.append(Violation(SPECIAL_FILE, f"{path}: {entry['type']}"))
        elif entry.get("nlink", 1) > 1:
            # A hard link shares its bytes with a file elsewhere that could change after grading.
            out.append(Violation(SPECIAL_FILE, f"{path}: hardlink"))
        elif not entry.get("copied") or entry.get("sha256") != expected:
            out.append(Violation(PROTECTED_MODIFIED, path))
    return out


def check_caps(manifest: dict[str, Any]) -> list[Violation]:
    """One ``snapshot_caps`` violation if the extractor left anything out."""
    hits = manifest.get("caps_hit") or []
    if not hits:
        return []
    kinds = sorted({h.get("cap", "?") for h in hits})
    return [Violation(SNAPSHOT_CAPS, f"{len(hits)} cut: {', '.join(kinds)}")]


def shared_violations(snapshot_dir: str | os.PathLike[str], instance: TaskInstance) -> list[Violation]:
    """Protected-file and caps violations for a snapshot folder."""
    manifest = load_manifest(snapshot_dir)
    return check_protected(manifest, instance) + check_caps(manifest)
