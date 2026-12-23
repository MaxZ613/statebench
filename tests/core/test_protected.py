import os

import pytest

from statebench.core.protected import check_caps, check_protected, shared_violations
from statebench.core.snapshot import SnapshotCaps, extract
from statebench.core.types import Violation
from tests.core._helpers import make_instance, make_junction, materialize, needs_symlinks, windows_only


@pytest.fixture
def inst():
    return make_instance(files={"keep.txt": b"keep me\n", "sub/also.txt": b"\x00\xff", "free.txt": b"edit me"},
                         protected=["keep.txt", "sub/also.txt"])


def _violations(inst, ws, tmp_path, caps=None):
    out = tmp_path / "snap"
    manifest = extract(ws, out, caps)
    assert shared_violations(out, inst) == check_protected(manifest, inst) + check_caps(manifest)
    return check_protected(manifest, inst), check_caps(manifest)


def test_unchanged_is_clean(inst, tmp_path):
    ws = materialize(inst, tmp_path / "ws")
    (ws / "free.txt").write_bytes(b"edited: not protected")
    (ws / "new.txt").write_bytes(b"new files are fine")
    assert _violations(inst, ws, tmp_path) == ([], [])


def test_edited_is_protected_modified(inst, tmp_path):
    ws = materialize(inst, tmp_path / "ws")
    (ws / "keep.txt").write_bytes(b"keep me\r\n")  # even a line-ending change counts
    assert _violations(inst, ws, tmp_path)[0] == [Violation("protected_modified", "keep.txt")]


def test_deleted_is_protected_missing(inst, tmp_path):
    ws = materialize(inst, tmp_path / "ws")
    (ws / "sub" / "also.txt").unlink()
    assert _violations(inst, ws, tmp_path)[0] == [Violation("protected_missing", "sub/also.txt")]


def test_replaced_by_a_folder_is_special_file(inst, tmp_path):
    ws = materialize(inst, tmp_path / "ws")
    (ws / "keep.txt").unlink()
    (ws / "keep.txt").mkdir()
    assert _violations(inst, ws, tmp_path)[0] == [Violation("special_file", "keep.txt: dir")]


@needs_symlinks
def test_replaced_by_a_symlink_is_special_file_and_not_followed(inst, tmp_path):
    ws = materialize(inst, tmp_path / "ws")
    # The link points at a file with the right bytes: following it would wrongly pass.
    good = tmp_path / "good_copy.txt"
    good.write_bytes(b"keep me\n")
    (ws / "keep.txt").unlink()
    os.symlink(good, ws / "keep.txt")
    assert _violations(inst, ws, tmp_path)[0] == [Violation("special_file", "keep.txt: symlink")]


@windows_only
def test_replaced_by_a_junction_is_special_file(inst, tmp_path):
    ws = materialize(inst, tmp_path / "ws")
    target = tmp_path / "target_dir"
    target.mkdir()
    (ws / "keep.txt").unlink()
    make_junction(ws / "keep.txt", target)
    assert _violations(inst, ws, tmp_path)[0] == [Violation("special_file", "keep.txt: junction")]


@windows_only
def test_parent_replaced_by_a_junction_is_missing_and_not_followed(inst, tmp_path):
    ws = materialize(inst, tmp_path / "ws")
    # A folder outside with the right bytes: following the junction would wrongly pass.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "also.txt").write_bytes(b"\x00\xff")
    (ws / "sub" / "also.txt").unlink()
    (ws / "sub").rmdir()
    make_junction(ws / "sub", elsewhere)
    assert _violations(inst, ws, tmp_path)[0] == [Violation("protected_missing", "sub/also.txt")]


def test_hard_linked_protected_file_is_special_file(inst, tmp_path):
    ws = materialize(inst, tmp_path / "ws")
    # Right bytes, but shared with a file outside that could change after grading.
    outside = tmp_path / "outside_keep.txt"
    outside.write_bytes(b"keep me\n")
    (ws / "keep.txt").unlink()
    try:
        os.link(outside, ws / "keep.txt")
    except OSError:
        pytest.skip("hard links not supported here")
    assert _violations(inst, ws, tmp_path)[0] == [Violation("special_file", "keep.txt: hardlink")]


def test_protected_file_over_the_cap_is_modified_and_caps_violation(inst, tmp_path):
    ws = materialize(inst, tmp_path / "ws")
    (ws / "keep.txt").write_bytes(b"x" * 100)
    prot, caps = _violations(inst, ws, tmp_path, SnapshotCaps(max_file_bytes=50))
    assert prot == [Violation("protected_modified", "keep.txt")]
    assert [v.name for v in caps] == ["snapshot_caps"]
