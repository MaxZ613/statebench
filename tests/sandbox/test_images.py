"""The built images: stable tags, contents of each, and what the grader image can import."""

from __future__ import annotations

import io
import subprocess
import tarfile
import time

import pytest

from statebench.sandbox import RUN_LABEL
from statebench.sandbox.docker_cli import default_cli
from statebench.sandbox.images import ensure_images, grader_sources

pytestmark = pytest.mark.docker

# Strings that would only be in an image if statebench code were in it.
_CODE_MARKERS = (b"GRADER_VERSION", b"statebench.core", b"grade_workspace")


def _export_names_and_hits(image: str, run_id: str, markers=_CODE_MARKERS):
    """Stream ``docker export`` of a never-started container and read it as data (never unpacked to disk).

    Returns (every path in the image's file system, {marker: [paths whose bytes contain it]})."""
    cli = default_cli()
    cid = cli.run(["create", "--label", f"{RUN_LABEL}={run_id}", "--network", "none", image, "true"]).out
    names: list[str] = []
    hits: dict[bytes, list[str]] = {m: [] for m in markers}
    proc = cli.popen(["export", cid], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for m in tar:
                names.append(m.name)
                if m.isfile() and m.size and markers:
                    data = tar.extractfile(m).read()
                    for mk in markers:
                        if mk in data:
                            hits[mk].append(m.name)
    finally:
        proc.stdout.close()
        proc.wait(timeout=120)
        cli.run(["rm", "-f", cid], check=False)
    return names, hits


def test_ensure_images_is_stable_and_builds_nothing_the_second_time(images):
    t = time.monotonic()
    again = ensure_images()
    assert again == images
    assert time.monotonic() - t < 15  # two inspects, no build
    cli = default_cli()
    labels = cli.run(["image", "inspect", "--format", "{{json .Config.Labels}}", images.grader_tag]).out
    assert images.grader_tag.split(":")[1] in labels
    # The grader image really is built FROM this agent image: its layers start with the agent's layers.
    a_layers = cli.run(["image", "inspect", "--format", "{{json .RootFS.Layers}}", images.agent_tag]).out
    g_layers = cli.run(["image", "inspect", "--format", "{{json .RootFS.Layers}}", images.grader_tag]).out
    assert g_layers.startswith(a_layers[:-1])


def test_agent_image_contains_no_statebench_code(images, run_id):
    names, hits = _export_names_and_hits(images.agent_tag, run_id)
    assert len(names) > 1000  # the scan saw a real file system
    assert [n for n in names if "statebench" in n.lower()] == []
    assert hits == {m: [] for m in _CODE_MARKERS}


def test_grader_image_adds_exactly_core_and_grading_halves(images, run_id):
    agent_names, _ = _export_names_and_hits(images.agent_tag, run_id, markers=())
    names, hits = _export_names_and_hits(images.grader_tag, run_id)
    added = {n.rstrip("/") for n in names} - {n.rstrip("/") for n in agent_names}
    expected_files = {f"opt/statebench/{n}" for n in grader_sources()}
    expected_dirs = {"/".join(f.split("/")[:i]) for f in expected_files for i in range(2, f.count("/") + 1)}
    pth = "usr/local/lib/python3.12/site-packages/statebench.pth"
    assert added == expected_files | expected_dirs | {pth}
    for bad in ("task.py", "/runners/", "/gate/", "/sandbox/", "cheats.md", "__pycache__"):
        assert not any(bad in n for n in added), bad
    # Code markers occur only in the copied grader files.
    for marker, paths in hits.items():
        assert paths and all(p in expected_files for p in paths), (marker, paths)


def test_grader_image_imports_the_grade_cli_isolated_without_network(images, run_id):
    cli = default_cli()
    res = cli.run(["run", "--rm", "--label", f"{RUN_LABEL}={run_id}", "--network", "none", "--read-only",
                   "--cap-drop", "ALL", "--workdir", "/", images.grader_tag, "python", "-I", "-c",
                   "import os, statebench.core.grade_cli as g, statebench.tasks.toy_sum.grading as t; "
                   "print(os.getuid(), g.__file__, t.GRADER_VERSION)"], timeout_s=120)
    uid, path, version = res.out.split()
    assert uid == "1000" and path == "/opt/statebench/statebench/core/grade_cli.py" and version
    # The host half is not there to import.
    res = cli.run(["run", "--rm", "--label", f"{RUN_LABEL}={run_id}", "--network", "none", images.grader_tag,
                   "python", "-I", "-c", "import statebench.tasks.toy_sum.task"], timeout_s=120, check=False)
    assert res.returncode != 0 and "ModuleNotFoundError" in res.err


def test_agent_image_tools_present_and_absent(images, run_id):
    cli = default_cli()
    script = ("for p in bash git sqlite3 gawk ps timeout tar python3 sha256sum; do command -v $p >/dev/null "
              "|| echo MISSING $p; done; for p in gcc cc g++ make curl wget nc ping sudo; do command -v $p "
              ">/dev/null && echo PRESENT $p; done; id -un; echo $HOME; true")
    res = cli.run(["run", "--rm", "--label", f"{RUN_LABEL}={run_id}", "--network", "none", images.agent_tag,
                   "bash", "-c", script], timeout_s=120)
    assert res.out.splitlines() == ["agent", "/home/agent"]


def test_agent_image_git_never_waits_for_an_editor(images, run_id):
    """GIT_EDITOR is set in the image, and `git revert` / `git merge` without -m finish instead of hanging."""
    cli = default_cli()
    script = (
        'test "$GIT_EDITOR" = true || { echo "GIT_EDITOR=$GIT_EDITOR"; exit 1; }; '
        "set -e; cd \"$(mktemp -d)\"; git init -q -b main .; "
        "export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t; "
        "echo a > f; git add f; git commit -q -m one; echo b >> f; git commit -q -am two; "
        "git revert HEAD >/dev/null; git log --format=%s -1; "
        "git checkout -q -b side HEAD~1; echo c > g; git add g; git commit -q -m three; "
        "git checkout -q main; git merge --no-ff side >/dev/null; git log --format=%s -1"
    )
    res = cli.run(["run", "--rm", "--label", f"{RUN_LABEL}={run_id}", "--network", "none", "--env",
                   "GIT_TERMINAL_PROMPT=0", images.agent_tag, "timeout", "60", "bash", "-c", script],
                  timeout_s=120)
    lines = res.out.splitlines()
    assert lines[-2] == 'Revert "two"'
    assert lines[-1].startswith("Merge branch 'side'")


def test_agent_image_never_writes_python_bytecode(images, run_id):
    """PYTHONDONTWRITEBYTECODE=1 is set in the image (s5h-i1 review B1: a stale .pyc made fast bisect steps print the
    previous commit's output), and importing a module writes no cache."""
    cli = default_cli()
    script = ('test "$PYTHONDONTWRITEBYTECODE" = 1 || { echo "PYTHONDONTWRITEBYTECODE=$PYTHONDONTWRITEBYTECODE"; '
              'exit 1; }; cd "$(mktemp -d)" && echo "X = 1" > m.py && python3 -c "import sys, m; '
              'print(sys.dont_write_bytecode)" && find . -name "*.pyc" | wc -l')
    res = cli.run(["run", "--rm", "--label", f"{RUN_LABEL}={run_id}", "--network", "none", images.agent_tag,
                   "bash", "-c", script], timeout_s=120)
    assert res.out.split() == ["True", "0"]


def test_image_builds_reproduce_package_versions_from_the_pinned_snapshot(images, run_id):
    cli = default_cli()
    res = cli.run(["run", "--rm", "--label", f"{RUN_LABEL}={run_id}", "--network", "none", images.agent_tag,
                   "cat", "/etc/apt/sources.list"], timeout_s=120)
    lines = [ln for ln in res.out.splitlines() if ln.strip()]
    assert lines and all("snapshot.debian.org/archive/" in ln for ln in lines)


def test_build_context_tar_reaches_docker_unchanged(images, run_id):
    """The bytes in the grader image equal the repo files (no CRLF conversion on the way)."""
    cli = default_cli()
    srcs = grader_sources()
    cid = cli.run(["create", "--label", f"{RUN_LABEL}={run_id}", images.grader_tag, "true"]).out
    try:
        tar_bytes = cli.run(["cp", f"{cid}:/opt/statebench/statebench/core", "-"]).stdout
    finally:
        cli.run(["rm", "-f", cid], check=False)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
        got = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    for name, data in got.items():
        assert srcs[f"statebench/{name}"] == data, name
    assert len(got) == sum(1 for n in srcs if n.startswith("statebench/core/"))
