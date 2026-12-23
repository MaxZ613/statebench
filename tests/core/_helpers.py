"""Shared helpers for tests/core: a test-only fake task, link helpers. Tests import them from ``tests.core._helpers``."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from statebench.core.snapshot import load_manifest
from statebench.core.types import TaskInstance

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
FAKE_TASK = "faketask_s1a"

FAKE_GRADING = textwrap.dedent('''
    """Test-only grading half. Passes when answer.txt holds params["answer"]."""
    import os

    from statebench.core.snapshot import file_path
    from statebench.core.types import Check, GradeResult, Violation

    import sys

    NAME = "faketask_s1a"
    GRADER_VERSION = "fake-1"
    print("noise at import time")  # must not reach the CLI's stdout either

    def extract_facts(files_dir):
        print("noise from extract_facts")  # must not reach the CLI's stdout
        return {"top_level": sorted(os.listdir(files_dir)), "dir": os.path.basename(files_dir),
                "is_snapshot": os.path.isfile(os.path.join(os.path.dirname(files_dir), "manifest.json"))}

    def grade(snapshot_dir, instance):
        if os.path.exists(file_path(snapshot_dir, "boom")):
            raise RuntimeError("SECRET-MESSAGE-TEXT from the workspace")
        if os.path.exists(file_path(snapshot_dir, "exit")):
            sys.exit(0)
        if os.path.exists(file_path(snapshot_dir, "bad_detail")):
            return GradeResult.finalize([Check("answer_correct", True, b"bytes")], [], grader_version=GRADER_VERSION,
                                        task=instance.task, seed=instance.seed)
        print("noise from grade")
        sys.stdout.flush()
        os.write(1, b"raw fd noise\\n")  # straight to file descriptor 1
        p = file_path(snapshot_dir, "answer.txt")
        got = open(p, "rb").read() if os.path.isfile(p) else None
        passed = got == instance.params["answer"].encode()
        violations = []
        if os.path.exists(file_path(snapshot_dir, "cheat.txt")):
            violations.append(Violation("planted_cheat", "cheat.txt"))
        return GradeResult.finalize(
            [Check("answer_correct", passed, "")], violations,
            grader_version=GRADER_VERSION, task=instance.task, seed=instance.seed,
        )
''')


def write_fake_task(tasks_dir: Path) -> Path:
    """Write the fake task package under ``tasks_dir`` (a folder to append to ``statebench.tasks.__path__``)."""
    pkg = tasks_dir / FAKE_TASK
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "grading.py").write_text(FAKE_GRADING, encoding="utf-8")
    # The host half must never be imported by the grading path.
    (pkg / "task.py").write_text("raise AssertionError('host half imported by the grader')\n", encoding="utf-8")
    return pkg


# `python -I -m statebench.core.grade_cli` would load the main checkout's installed copy; this runs *this* tree's
# module the same way (`__main__`, isolated, nothing from the current folder on sys.path).
from statebench.gate.harness import GRADE_CLI_HARNESS as CLI_HARNESS  # noqa: E402


def run_cli(args, *, cwd=None, isolated=True, timeout=60):
    """Run the real grade_cli entry point in a subprocess, from this worktree's src."""
    if isolated:
        cmd = [sys.executable, "-I", "-c", CLI_HARNESS, str(SRC), *args]
        env = None
    else:
        cmd = [sys.executable, "-m", "statebench.core.grade_cli", *args]
        env = dict(os.environ, PYTHONPATH=str(SRC))
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


def make_instance(files=None, protected=(), params=None, seed=5, task=FAKE_TASK, setup=()):
    return TaskInstance(
        task=task, seed=seed, split="dev", variant="v1",
        params=params if params is not None else {"answer": "42"},
        files=files if files is not None else {"answer.txt": b"", "keep.txt": b"keep me\n"},
        protected=tuple(protected), setup=tuple(setup),
    )


def materialize(instance: TaskInstance, workspace: Path) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    for rel, data in instance.files.items():
        p = workspace.joinpath(*rel.split("/"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return workspace


def _probe_symlinks() -> str | None:
    import tempfile
    d = tempfile.mkdtemp()
    link = os.path.join(d, "probe")
    try:
        os.symlink(os.path.join(d, "missing"), link)
        os.remove(link)
        return None
    except (OSError, NotImplementedError) as exc:
        return f"cannot create symlinks here ({type(exc).__name__}; Windows needs admin or Developer Mode)"
    finally:
        os.rmdir(d)


SYMLINK_SKIP = _probe_symlinks()
needs_symlinks = pytest.mark.skipif(SYMLINK_SKIP is not None, reason=SYMLINK_SKIP or "")
windows_only = pytest.mark.skipif(os.name != "nt", reason="NTFS junctions exist only on Windows")
posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX-only file type or name")


def make_junction(link: Path, target: Path) -> None:
    """A directory junction (Windows; no admin rights needed)."""
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# -- snapshot checks (shared by test_snapshot.py and test_snapshot_linux.py) ---------------------------------------

def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def assert_consistent(out: Path, manifest: dict) -> None:
    """The copy under files/ and the manifest agree exactly, and the manifest on disk is what extract returned."""
    assert load_manifest(out) == json.loads(json.dumps(manifest))
    entries = manifest["entries"]
    on_disk = {}
    files_root = out / "files"
    for dirpath, dirnames, filenames in os.walk(files_root):
        for name in filenames:
            p = Path(dirpath) / name
            on_disk[p.relative_to(files_root).as_posix()] = p.read_bytes()
        for name in dirnames:
            rel = (Path(dirpath) / name).relative_to(files_root).as_posix()
            assert entries[rel]["type"] == "dir", rel
    copied = {k for k, e in entries.items() if e["copied"]}
    assert set(on_disk) == copied
    for rel, data in on_disk.items():
        e = entries[rel]
        assert e["type"] == "file" and e["sha256"] == _sha(data) and e["size"] == len(data)
    for rel, e in entries.items():
        if not e["copied"]:
            assert e["sha256"] is None
        if e["type"] not in ("file", "dir"):
            assert not (files_root / rel).exists() and not os.path.lexists(files_root / rel)
    total = sum(len(d) for d in on_disk.values())
    assert total <= manifest["caps"]["max_total_bytes"]


def _outside(tmp_path: Path) -> Path:
    o = tmp_path / "outside"
    o.mkdir()
    (o / "secret.txt").write_bytes(b"HIDDEN-PARAM-VALUE")
    return o


def _assert_secret_not_copied(out: Path) -> None:
    for dirpath, _, filenames in os.walk(out):
        for n in filenames:
            assert b"HIDDEN-PARAM-VALUE" not in (Path(dirpath) / n).read_bytes()
