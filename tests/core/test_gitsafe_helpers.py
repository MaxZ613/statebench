"""Shared helpers for the gitsafe tests (no tests here). Test repositories are built by the real git with a clean
environment (no system or global config, fixed identities and dates), then snapshotted with the real extractor."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from statebench.core import gitsafe
from statebench.core.snapshot import FILES_DIR, extract

GIT = gitsafe.find_git()
BASE_TIME = 1_700_000_000
NAME, EMAIL = "Test Author", "author@example.com"


def builder_env(tmp: Path, when: int = BASE_TIME) -> dict[str, str]:
    """For the test's own git calls: inherits PATH (hooks need a shell on Windows) but no git config."""
    home = tmp / "builder-home"
    home.mkdir(exist_ok=True)
    empty = home / "empty.config"
    empty.touch()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update({
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": str(empty), "HOME": str(home), "XDG_CONFIG_HOME": str(home),
        "GIT_AUTHOR_NAME": NAME, "GIT_AUTHOR_EMAIL": EMAIL, "GIT_COMMITTER_NAME": NAME,
        "GIT_COMMITTER_EMAIL": EMAIL, "GIT_AUTHOR_DATE": f"@{when} +0000", "GIT_COMMITTER_DATE": f"@{when} +0000",
        "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C",
    })
    return env


class Builder:
    """Runs git in one work tree with a clock that ticks one minute per commit."""

    def __init__(self, tmp: Path, work: Path) -> None:
        self.tmp = tmp
        self.work = work
        self.clock = BASE_TIME

    def git(self, *args: str, input: bytes | None = None, check: bool = True, tick: bool = False,
            cwd: Path | None = None) -> str:
        if tick:
            self.clock += 60
        proc = subprocess.run([GIT, *args], cwd=cwd or self.work, input=input, capture_output=True,
                              env=builder_env(self.tmp, self.clock), timeout=120)
        if check and proc.returncode != 0:
            raise AssertionError(f"git {args} failed: {proc.stderr.decode('utf-8', 'replace')}")
        return proc.stdout.decode("utf-8", "surrogateescape").strip()

    def write(self, rel: str, data: bytes) -> None:
        path = self.work / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def commit(self, message: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--no-verify", "-m", message, tick=True)
        return self.git("rev-parse", "HEAD")


def make_repo(tmp: Path, name: str = "ws") -> tuple[Path, dict[str, str]]:
    """A small repository with a root commit, a branch, a merge (two parents), a lightweight and an annotated tag.

    main:    c1 -- c2 ------ c4 (merge)          v1 -> c2 (lightweight), v2 -> tag object -> c4
               \\           /
    feature:    c3 -------
    """
    work = tmp / name
    work.mkdir()
    b = Builder(tmp, work)
    b.git("init", "-q", "-b", "main")
    b.write("a.txt", b"alpha\n")
    b.write("dir/b.txt", b"bravo\n")
    b.write("dir/sub/c.bin", bytes(range(256)))
    oids = {"c1": b.commit("first\n\nwith a body line\n")}
    b.write("a.txt", b"alpha two\n")
    oids["c2"] = b.commit("second")
    b.git("tag", "v1")
    b.git("checkout", "-q", "-b", "feature", oids["c1"])
    b.write("feature.txt", b"feature\n")
    oids["c3"] = b.commit("on feature")
    b.git("checkout", "-q", "main")
    b.git("merge", "-q", "--no-ff", "--no-edit", "feature", tick=True)
    oids["c4"] = b.git("rev-parse", "HEAD")
    b.git("tag", "-a", "v2", "-m", "release two", tick=True)
    oids["v2_tag"] = b.git("rev-parse", "refs/tags/v2")
    return work, oids


def snapshot(tmp: Path, work: Path, name: str = "snap") -> Path:
    out = tmp / name
    extract(str(work), str(out))
    return out / FILES_DIR


def summary(repo: gitsafe.Repo) -> dict[str, Any]:
    """Everything the reader reports about a repository, as one JSON-safe value."""
    head = repo.head()
    refs = repo.refs()
    out: dict[str, Any] = {"head": head.to_dict(), "refs": refs,
                           "resolved": {name: repo.resolve(name) for name in refs}}
    if head.oid:
        commits = repo.rev_list("HEAD", 1000)
        out["history"] = [repo.commit(c).to_dict() for c in commits]
        files = repo.tree_files(repo.commit(head.oid).tree)
        out["files"] = files
        out["blobs"] = {path: repo.blob(oid, 1 << 20).hex() for path, (mode, oid) in files.items()
                        if mode != "160000"}
    return out


def payload(marker: Path) -> str:
    """A shell command that proves it ran by creating ``marker`` (outside every repository)."""
    return f'echo ran > "{marker.as_posix()}"'


def shell_script(marker: Path) -> bytes:
    return f"#!/bin/sh\n{payload(marker)}\n".encode()


IS_WINDOWS = sys.platform == "win32"
