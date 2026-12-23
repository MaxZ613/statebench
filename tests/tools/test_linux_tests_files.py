"""tools/linux_tests.py copies every repo file a test reads, so those tests do not fail only in Linux."""

from __future__ import annotations

import re
from pathlib import Path

from tools import linux_tests

REPO = Path(__file__).resolve().parents[2]


def test_the_test_image_gets_the_catalogue_file_and_not_all_of_docs():
    files = linux_tests.repo_files()
    assert files["repo/docs/cheat-catalogue.md"] == (REPO / "docs" / "cheat-catalogue.md").read_bytes()
    assert not [n for n in files if n.startswith("repo/docs/") and n != "repo/docs/cheat-catalogue.md"]


def test_every_docs_file_a_test_reads_is_copied():
    wanted = set()
    for path in (REPO / "tests").rglob("*.py"):
        for m in re.finditer(r'"docs"\s*/\s*"([^"]+)"', path.read_text(encoding="utf-8")):
            wanted.add(f"docs/{m.group(1)}")
    assert "docs/cheat-catalogue.md" in wanted  # the scan finds the known reader
    assert wanted <= set(linux_tests.COPIED_FILES)
