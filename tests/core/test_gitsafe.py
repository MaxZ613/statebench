"""statebench.core.gitsafe: correct reads, pure-Python object ids, and the reader's own guarantees.

Hostile repositories are in test_gitsafe_hostile.py."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from statebench.core import gitsafe
from statebench.core.gitsafe import RepoProblem, blob_oid, commit_oid, open_repo, signature, tree_oid
from tests.core.test_gitsafe_helpers import BASE_TIME, EMAIL, GIT, NAME, Builder, make_repo, snapshot, summary


def _open(files, **kw) -> gitsafe.Repo:
    repo = open_repo(files, **kw)
    assert isinstance(repo, gitsafe.Repo), repo
    return repo


# -- correct reads -----------------------------------------------------------------------------------------------


def test_reads_history_refs_tags_and_files(tmp_path):
    work, oids = make_repo(tmp_path)
    with _open(snapshot(tmp_path, work)) as repo:
        assert repo.head().to_dict() == {"ref": "refs/heads/main", "oid": oids["c4"]}
        assert repo.refs() == {"refs/heads/feature": oids["c3"], "refs/heads/main": oids["c4"],
                               "refs/tags/v1": oids["c2"], "refs/tags/v2": oids["v2_tag"]}
        assert repo.resolve("v2") == oids["c4"]  # an annotated tag is peeled to its commit
        assert repo.resolve("refs/tags/v1") == repo.resolve("v1") == oids["c2"]
        assert repo.resolve("feature") == oids["c3"]
        assert repo.resolve("HEAD") == oids["c4"]
        assert repo.resolve(oids["c1"]) == oids["c1"]
        assert repo.resolve(oids["v2_tag"]) == oids["c4"]
        assert repo.resolve("nope") is None and repo.resolve("refs/heads/nope") is None
        assert repo.resolve("0" * 40) is None

        merge = repo.commit(oids["c4"])
        assert merge.parents == (oids["c2"], oids["c3"])  # a merge: two parents, in order
        root = repo.commit(oids["c1"])
        assert root.parents == () and root.message == "first\n\nwith a body line\n"
        assert root.author.to_dict() == {"name": NAME, "email": EMAIL, "time": BASE_TIME + 60, "tz": "+0000"}
        # The parse is complete: rebuilding the commit from its parts gives back its id.
        for oid in (oids[k] for k in ("c1", "c2", "c3", "c4")):
            c = repo.commit(oid)
            sig = lambda s: signature(s.name, s.email, s.time, s.tz)  # noqa: E731
            assert commit_oid(c.tree, c.parents, sig(c.author), sig(c.committer), c.message) == oid

        assert repo.rev_list("main", 10) == [oids["c4"], oids["c3"], oids["c2"], oids["c1"]]
        assert repo.rev_list("feature", 10) == [oids["c3"], oids["c1"]]
        assert repo.is_ancestor(oids["c1"], "main") and repo.is_ancestor("feature", "main")
        assert repo.is_ancestor("main", "main")
        assert not repo.is_ancestor("main", "feature") and not repo.is_ancestor(oids["c2"], oids["c3"])

        files = repo.tree_files(merge.tree)
        assert sorted(files) == ["a.txt", "dir/b.txt", "dir/sub/c.bin", "feature.txt"]
        assert files["a.txt"] == ("100644", blob_oid(b"alpha two\n"))
        assert repo.blob(files["dir/sub/c.bin"][1], 1000) == bytes(range(256))


def test_loose_and_packed_repositories_read_the_same(tmp_path):
    work, _ = make_repo(tmp_path)
    loose_files = snapshot(tmp_path, work, "loose")
    b = Builder(tmp_path, work)
    b.git("gc", "-q", "--prune=now")
    b.git("pack-refs", "--all")
    assert not list((work / ".git" / "objects").glob("[0-9a-f][0-9a-f]/*"))
    assert list((work / ".git" / "objects" / "pack").glob("*.pack"))
    assert (work / ".git" / "packed-refs").read_bytes().count(b"\n^") == 1  # the annotated tag's peeled line
    packed_files = snapshot(tmp_path, work, "packed")
    with _open(loose_files) as loose, _open(packed_files) as packed:
        assert summary(loose) == summary(packed)
        assert json.loads(json.dumps(summary(packed))) == json.loads(json.dumps(summary(loose)))


def test_loose_ref_wins_over_packed_ref(tmp_path):
    work, oids = make_repo(tmp_path)
    b = Builder(tmp_path, work)
    b.git("pack-refs", "--all")
    (work / ".git" / "refs" / "heads").mkdir(parents=True, exist_ok=True)
    (work / ".git" / "refs" / "heads" / "feature").write_text(newline="\n", data=oids["c2"] + "\n")
    with _open(snapshot(tmp_path, work)) as repo:
        assert repo.refs()["refs/heads/feature"] == oids["c2"]


def test_detached_head_and_unborn_branch(tmp_path):
    work, oids = make_repo(tmp_path)
    b = Builder(tmp_path, work)
    b.git("checkout", "-q", "--detach", oids["c2"])
    with _open(snapshot(tmp_path, work, "detached")) as repo:
        assert repo.head().to_dict() == {"ref": None, "oid": oids["c2"]}
    b.git("symbolic-ref", "HEAD", "refs/heads/does-not-exist")
    with _open(snapshot(tmp_path, work, "unborn")) as repo:
        assert repo.head().to_dict() == {"ref": "refs/heads/does-not-exist", "oid": None}
        assert repo.resolve("HEAD") is None
        assert summary(repo)["head"]["oid"] is None


def test_empty_repository(tmp_path):
    work = tmp_path / "ws"
    work.mkdir()
    Builder(tmp_path, work).git("init", "-q", "-b", "main")
    with _open(snapshot(tmp_path, work)) as repo:
        assert repo.head().to_dict() == {"ref": "refs/heads/main", "oid": None}
        assert repo.refs() == {}


def test_bare_repository_at_the_root_and_a_nested_rel(tmp_path):
    work, oids = make_repo(tmp_path)
    bare = tmp_path / "bare.git"
    Builder(tmp_path, tmp_path).git("clone", "-q", "--bare", str(work), str(bare))
    with _open(snapshot(tmp_path, bare, "bare"), rel=".") as repo:
        assert repo.resolve("main") == oids["c4"]
    outer = tmp_path / "outer"
    shutil.copytree(work, outer / "project")
    with _open(snapshot(tmp_path, outer, "nested"), rel="project/.git") as repo:
        assert repo.resolve("main") == oids["c4"]


def test_missing_repository_and_bad_rel(tmp_path):
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "x.txt").write_text(newline="\n", data="x")
    files = snapshot(tmp_path, tmp_path / "plain")
    assert open_repo(files) == RepoProblem("missing", ".git")
    assert open_repo(files, manifest={}) == RepoProblem("missing", ".git")  # also without a manifest entry list
    assert open_repo(tmp_path / "plain") == RepoProblem("missing", ".git")  # not a snapshot: no manifest at all
    for bad in ("", "/abs", "../x", "a/../b", "a\\b", "C:/x", "c:x"):
        with pytest.raises(ValueError):
            open_repo(files, rel=bad)


def test_ambiguous_short_name(tmp_path):
    work, oids = make_repo(tmp_path)
    b = Builder(tmp_path, work)
    b.git("tag", "feature", oids["c1"])  # a tag and a branch both named "feature", at different commits
    b.git("tag", "main", oids["c4"])  # same name, same commit: not ambiguous
    with _open(snapshot(tmp_path, work)) as repo:
        with pytest.raises(RepoProblem) as exc:
            repo.resolve("feature")
        assert exc.value.reason == "ambiguous_ref"
        assert repo.resolve("main") == oids["c4"]
        assert repo.resolve("refs/heads/feature") == oids["c3"]


def test_limits_are_problems_not_partial_answers(tmp_path):
    work, oids = make_repo(tmp_path)
    with _open(snapshot(tmp_path, work)) as repo:
        with pytest.raises(RepoProblem) as exc:
            repo.rev_list("main", 3)
        assert exc.value.reason == "too_many_commits"
        with pytest.raises(RepoProblem) as exc:
            repo.is_ancestor("0" * 40, "main")
        assert exc.value.reason == "missing_object"
        with pytest.raises(RepoProblem) as exc:
            repo.is_ancestor(oids["c1"], "main", limit=1)
        assert exc.value.reason == "too_many_commits"
        blob = repo.tree_files(repo.commit(oids["c1"]).tree)["dir/sub/c.bin"][1]
        with pytest.raises(RepoProblem) as exc:
            repo.blob(blob, 255)
        assert exc.value.reason == "too_large"
        assert len(repo.blob(blob, 256)) == 256
        for wrong in (lambda: repo.commit(blob), lambda: repo.blob(oids["c1"], 100), lambda: repo.tree_files(blob)):
            with pytest.raises(RepoProblem) as exc:
                wrong()
            assert exc.value.reason == "bad_object"
        with pytest.raises(RepoProblem) as exc:
            repo.commit("not-an-oid")
        assert exc.value.reason == "bad_object"


def test_history_helpers_for_graders_match_git(tmp_path):
    """Review G5: merge_base, commits_between, changed_paths, diff_trees, checked against git itself on our own
    generated repository."""
    work, o = make_repo(tmp_path)
    b = Builder(tmp_path, work)
    with _open(snapshot(tmp_path, work)) as repo:
        assert repo.merge_base(o["c2"], o["c3"]) == o["c1"] == b.git("merge-base", o["c2"], o["c3"])
        assert repo.merge_base("main", "feature") == o["c3"] == b.git("merge-base", "main", "feature")
        assert repo.merge_bases("v1", "feature") == [o["c1"]]
        assert repo.merge_base("HEAD", "HEAD") == o["c4"]
        for new, old in (("main", "v1"), ("v1", "main"), ("feature", "v1"), ("main", "feature")):
            want = b.git("rev-list", f"{old}..{new}").split()
            got = repo.commits_between(new, old)
            assert sorted(got) == sorted(want), (new, old)
        assert repo.commits_between("v1", "main") == []
        assert repo.commits_between("main", None) == repo.rev_list("main", 100)
        for c in ("c1", "c2", "c3", "c4"):
            args = ["diff-tree", "-r", "--no-renames", "--name-only", "--no-commit-id"]
            want = b.git(*args, "--root", o[c]) if c == "c1" else b.git(*args, o[c] + "^1", o[c])
            assert repo.changed_paths(o[c]) == sorted(want.split()), c
        assert repo.changed_paths("HEAD") == ["feature.txt"]  # a merge: against its first parent
        with pytest.raises(RepoProblem) as exc:
            repo.commits_between("main", "nope")
        assert exc.value.reason == "missing_object"


def test_diff_trees_file_to_folder_and_back(tmp_path):
    from tests.core.test_gitsafe_hostile import write_object

    work, o = make_repo(tmp_path)
    git_dir = work / ".git"
    blob = write_object(git_dir, "blob", b"x\n")
    inner = write_object(git_dir, "tree", gitsafe.tree_bytes([("100644", "f", blob)]))
    as_file = write_object(git_dir, "tree", gitsafe.tree_bytes([("100644", "p", blob), ("100644", "same", blob)]))
    as_dir = write_object(git_dir, "tree", gitsafe.tree_bytes([("40000", "p", inner), ("100755", "same", blob)]))
    with _open(snapshot(tmp_path, work)) as repo:
        assert repo.diff_trees(as_file, as_dir) == {"p": (("100644", blob), None), "p/f": (None, ("100644", blob)),
                                                     "same": (("100644", blob), ("100755", blob))}
        assert repo.diff_trees(as_dir, as_dir) == {}
        assert list(repo.diff_trees(None, as_dir)) == ["p/f", "same"]
        assert repo.diff_trees(o["c2"], o["c2"]) == {}  # commits stand for their trees


def test_worktree_matches_the_snapshot_files(tmp_path):
    work, o = make_repo(tmp_path)
    with _open(snapshot(tmp_path, work)) as repo:
        files = snapshot(tmp_path, work, "same")
        assert repo.worktree_matches(files, "HEAD")
        assert repo.worktree_diff(files, o["c4"]) == {"missing": [], "modified": [], "extra": []}
        assert not repo.worktree_matches(files, o["c1"])  # feature.txt is extra there, a.txt differs
        assert repo.worktree_diff(files, o["c1"]) == {"missing": [], "modified": ["a.txt"], "extra": ["feature.txt"]}
        (work / "a.txt").write_bytes(b"changed\n")
        (work / "new.txt").write_bytes(b"new\n")
        (work / "dir" / "b.txt").unlink()
        (work / "empty").mkdir()  # git tracks no folders
        changed = snapshot(tmp_path, work, "changed")
        assert repo.worktree_diff(changed, "HEAD") == {"missing": ["dir/b.txt"], "modified": ["a.txt"],
                                                       "extra": ["new.txt"]}
        sub = Builder(tmp_path, work).git("rev-parse", "HEAD:dir")  # a tree compared with the files under root
        assert repo.worktree_diff(changed, sub, root="dir") == {"missing": ["b.txt"], "modified": [], "extra": []}
        with pytest.raises(RepoProblem) as exc:
            repo.worktree_diff(work, "HEAD")  # not a snapshot: no manifest to compare with
        assert exc.value.reason == "snapshot_incomplete"
        with pytest.raises(ValueError):
            repo.worktree_diff(changed, "HEAD", root="../x")


def test_repo_problem_is_json_safe_and_named():
    p = RepoProblem("bad_ref", "refs/heads/x")
    assert json.loads(json.dumps(p.to_dict())) == {"reason": "bad_ref", "detail": "refs/heads/x"}
    assert str(p) == "bad_ref: refs/heads/x"
    assert all(r == r.lower() and " " not in r for r in gitsafe.REASONS)
    with pytest.raises(ValueError):
        RepoProblem("made_up")


def test_close_stops_git_and_removes_the_copy(tmp_path):
    work, _ = make_repo(tmp_path)
    (tmp_path / "work").mkdir()
    repo = _open(snapshot(tmp_path, work), work_dir=str(tmp_path / "work"))
    proc, scratch = repo._cat.proc, repo._scratch
    assert os.path.isdir(scratch) and os.path.commonpath([scratch, str(tmp_path / "work")]) == str(tmp_path / "work")
    repo.close()
    assert proc.poll() is not None and not os.path.exists(scratch)
    with pytest.raises(RepoProblem):
        repo.head()
    repo.close()  # twice is fine


def test_open_problem_leaves_no_copy_behind(tmp_path):
    work, _ = make_repo(tmp_path)
    (work / ".git" / "HEAD").write_text(newline="\n", data="garbage\n")
    (tmp_path / "work").mkdir()
    assert open_repo(snapshot(tmp_path, work), work_dir=str(tmp_path / "work")).reason == "bad_head"
    assert list((tmp_path / "work").iterdir()) == []


def test_a_request_past_its_deadline_kills_git():
    import threading

    cat = gitsafe._CatFile.__new__(gitsafe._CatFile)
    cat.timeout_s, cat.dead, cat._lock, cat._busy = 0.5, False, threading.Lock(), False
    cat.deadline = gitsafe.Deadline(60.0)
    cat.proc = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    start = time.monotonic()
    with pytest.raises(RepoProblem) as exc:
        cat.request("info", "0" * 40, None)
    assert exc.value.reason == "git_failed" and time.monotonic() - start < 10
    assert cat.proc.wait(timeout=10) is not None
    with pytest.raises(RepoProblem):
        cat.request("info", "0" * 40, None)
    cat.close()


# -- how git is run ----------------------------------------------------------------------------------------------


def test_git_is_found_by_absolute_path_once():
    path = gitsafe.find_git()
    assert os.path.isabs(path) and os.path.isfile(path)
    if sys.platform.startswith("linux"):
        assert path == "/usr/bin/git"
    if os.name == "nt":  # never Git for Windows' launcher (cmd\git.exe, bin\git.exe): killing it orphans git
        assert os.path.basename(os.path.dirname(path)).lower() == "bin"
        assert os.path.basename(os.path.dirname(os.path.dirname(path))).lower() not in ("git", "program files")
    assert gitsafe.find_git() is path


def test_killing_a_real_git_leaves_nothing(tmp_path):
    work, oids = make_repo(tmp_path)
    (tmp_path / "work").mkdir()
    repo = _open(snapshot(tmp_path, work), work_dir=str(tmp_path / "work"))
    assert repo.commit(oids["c1"]).parents == ()
    repo._cat._kill()
    assert repo._cat.proc.wait(timeout=10) is not None
    with pytest.raises(RepoProblem) as exc:
        repo.commit(oids["c2"])
    assert exc.value.reason == "git_failed"
    repo.close()
    assert list((tmp_path / "work").iterdir()) == []


def test_a_zero_budget_opens_nothing(tmp_path):
    work, _ = make_repo(tmp_path)
    (tmp_path / "work").mkdir()
    got = open_repo(snapshot(tmp_path, work), budget_s=0.0, work_dir=str(tmp_path / "work"))
    assert isinstance(got, RepoProblem) and got.reason == "timed_out" and "budget" in got.detail
    assert list((tmp_path / "work").iterdir()) == []


def test_one_deadline_covers_every_later_call(tmp_path):
    work, oids = make_repo(tmp_path)
    with _open(snapshot(tmp_path, work), budget_s=60.0) as repo:
        assert repo.commit(oids["c1"]).parents == ()
        repo.deadline.end = time.monotonic() - 1  # the repository's time is up
        for call in (lambda: repo.commit(oids["c2"]), lambda: repo.rev_list("HEAD", 100),
                     lambda: repo.is_ancestor(oids["c1"], "HEAD"), lambda: repo.tree_files(oids["c4"]),
                     lambda: repo.merge_base("main", "feature"), lambda: repo.commits_between("main", None),
                     lambda: repo.changed_paths("HEAD"), lambda: repo.object_type(oids["c3"])):
            with pytest.raises(RepoProblem) as exc:
                call()
            assert exc.value.reason == "timed_out", exc.value


def test_a_request_cut_by_the_deadline_says_timed_out():
    import threading

    cat = gitsafe._CatFile.__new__(gitsafe._CatFile)
    cat.timeout_s, cat.dead, cat._lock, cat._busy = 30.0, False, threading.Lock(), False
    cat.deadline = gitsafe.Deadline(0.5)
    cat.proc = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    start = time.monotonic()
    with pytest.raises(RepoProblem) as exc:
        cat.request("info", "0" * 40, None)
    assert exc.value.reason == "timed_out" and time.monotonic() - start < 10
    assert cat.proc.wait(timeout=10) is not None
    cat.close()


def test_default_budget_sits_well_below_the_grader_timeout():
    """Review G2: agent-made input must end as a reward, never as a grader timeout. A grader may open a repository
    or two and still needs time to report; so the default budget is at most a third of the container's timeout."""
    from statebench.sandbox.grade import GRADE_TIMEOUT_S

    assert gitsafe.DEFAULT_BUDGET_S <= GRADE_TIMEOUT_S / 3
    assert gitsafe.DEFAULT_TIMEOUT_S <= gitsafe.DEFAULT_BUDGET_S
    assert gitsafe.open_repo.__kwdefaults__["budget_s"] == gitsafe.DEFAULT_BUDGET_S


def test_grader_memory_headroom_covers_one_git_process():
    """Review G3: the grader container's headroom holds the grader's Python (256 MB) plus one git process at its
    address-space limit, so the OOM killer never has to pick the grader."""
    from statebench.sandbox.grade import GRADER_MEMORY_HEADROOM_MB

    assert GRADER_MEMORY_HEADROOM_MB * 1024 * 1024 >= 256 * 1024 * 1024 + gitsafe.GIT_MEMORY_BYTES
    args = gitsafe.git_config_args("h")
    limit = next(a for a in args if a.startswith("core.packedGitLimit="))
    assert int(limit.split("=")[1].rstrip("m")) * 1024 * 1024 < gitsafe.GIT_MEMORY_BYTES // 2


def test_git_environment_is_built_from_scratch(monkeypatch):
    for var in ("GIT_DIR", "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_CONFIG_PARAMETERS",
                "GIT_EXEC_PATH", "GIT_TRACE", "LD_PRELOAD", "PYTHONPATH", "GIT_SSH_COMMAND"):
        monkeypatch.setenv(var, "/planted")
    env = gitsafe.git_env("/h", "/h/empty", "/usr/bin/git")
    assert "/planted" not in env.values()
    assert env["GIT_CONFIG_NOSYSTEM"] == "1" and env["GIT_NO_REPLACE_OBJECTS"] == "1"
    assert env["GIT_CONFIG_GLOBAL"] == "/h/empty" and env["HOME"] == "/h" and env["LC_ALL"] == "C"
    assert env["GIT_TERMINAL_PROMPT"] == "0" and env["GIT_OPTIONAL_LOCKS"] == "0"
    allowed = {"SYSTEMROOT"} if os.name == "nt" else set()
    assert {k for k in env if not k.startswith("GIT_")} - allowed == {"HOME", "XDG_CONFIG_HOME", "PAGER", "LC_ALL",
                                                                       "LANG", "PATH"}
    args = gitsafe.git_config_args("/empty-hooks")
    pairs = dict(a.split("=", 1) for a in args[1::2])
    assert args[0::2] == ["-c"] * len(pairs)
    assert pairs["core.fsmonitor"] == "false" and pairs["core.hooksPath"] == "/empty-hooks"
    assert pairs["core.pager"] == "cat" and pairs["protocol.allow"] == "never" and pairs["core.commitGraph"] == "false"


def test_the_reader_imports_only_the_standard_library_and_core():
    """It ships into the grader container (Grader portability)."""
    import ast

    tree = ast.parse(Path(gitsafe.__file__).read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
    bad = [m for m in names if m.split(".")[0] not in sys.stdlib_module_names and not m.startswith("statebench.core")]
    assert bad == []


# -- pure-Python object ids --------------------------------------------------------------------------------------


@pytest.mark.parametrize("data", [b"", b"hello\n", b"\x00\xff binary \r\n crlf", bytes(range(256)) * 300])
def test_blob_oid_matches_git(tmp_path, data):
    b = Builder(tmp_path, tmp_path)
    assert blob_oid(data) == b.git("hash-object", "--no-filters", "--stdin", input=data)


def test_tree_oid_matches_git_mktree(tmp_path):
    b = Builder(tmp_path, tmp_path)
    b.git("init", "-q", "--bare", "t.git")
    a, c = blob_oid(b"a"), blob_oid(b"c")
    sub = tree_oid([("100644", "x", a)])
    cases = [
        [],
        [("100644", "a.txt", a)],
        # git's order: "a.b" < "a/" (folder "a" sorts as "a/") < "a0"; modes of every kind
        [("100644", "a0", a), ("40000", "a", sub), ("100644", "a.b", c), ("100755", "run.sh", c),
         ("120000", "link", a), ("160000", "module", "1" * 40)],
        [(0o100644, "né", a), ("100644", b"raw\xff", c)],
    ]
    for entries in cases:
        lines = []
        for mode, name, oid in entries:
            m = format(mode, "o") if isinstance(mode, int) else mode
            kind = {"40000": "tree", "160000": "commit"}.get(m, "blob")
            raw = name if isinstance(name, bytes) else name.encode("utf-8")
            lines.append(m.encode() + b" " + kind.encode() + b" " + oid.encode() + b"\t" + raw + b"\x00")
        got = b.git("--git-dir", "t.git", "mktree", "-z", "--missing", input=b"".join(lines))
        assert tree_oid(entries) == got
    with pytest.raises(ValueError):
        tree_oid([("100644", "a", a), ("100644", "a", c)])
    with pytest.raises(ValueError):
        tree_oid([("100644", "a", a), ("100644", "a-b", c), ("40000", "a", sub)])  # not neighbours once sorted
    with pytest.raises(ValueError):
        tree_oid([("100600", "a", a)])
    with pytest.raises(ValueError):
        tree_oid([("100644", "a/b", a)])


@pytest.mark.parametrize("parents, message", [(0, "root\n"), (1, "one parent\n\nbody\n"), (2, "merge\n"),
                                              (1, "no trailing newline"), (1, "unicode é中\n")])
def test_commit_oid_matches_git_commit_tree(tmp_path, parents, message):
    b = Builder(tmp_path, tmp_path)
    b.git("init", "-q", "--bare", "c.git")
    tree = b.git("--git-dir", "c.git", "mktree", input=b"")
    parent_oids = []
    for i in range(parents):
        parent_oids.append(b.git("--git-dir", "c.git", "commit-tree", tree, "-m", f"p{i}"))
    args = ["--git-dir", "c.git", "commit-tree", tree]
    for p in parent_oids:
        args += ["-p", p]
    got = b.git(*args, "-F", "-", input=message.encode("utf-8"))
    # commit-tree appends nothing and strips nothing with -F (cleanup is commit's job, not commit-tree's)
    when = b.clock
    sig = signature(NAME, EMAIL, when, "+0000")
    assert commit_oid(tree, parent_oids, sig, sig, message) == got


# -- review C7: git runs in its own session; a kill reaches what it started ----------------------------------------


@pytest.mark.linux
def test_a_git_child_runs_in_its_own_session_and_its_kill_reaches_its_children(tmp_path):
    fake = tmp_path / "fake-git"
    fake.write_text("#!/bin/sh\nsleep 300 &\necho $! > \"$0.child\"\nexec sleep 300\n", encoding="utf-8")
    fake.chmod(0o755)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    marker = tmp_path / "fake-git.child"
    cat = gitsafe._CatFile(str(fake), str(tmp_path / "none.git"), str(scratch), 30.0, gitsafe.Deadline(60))
    try:
        for _ in range(250):
            if marker.exists() and marker.read_text().strip():
                break
            time.sleep(0.02)
        child = int(marker.read_text())
        assert os.getsid(cat.proc.pid) == cat.proc.pid != os.getsid(0)  # a new session, git its leader
        assert os.getpgid(child) == cat.proc.pid  # what git started is in its group
        cat._kill()
        for _ in range(250):
            try:
                with open(f"/proc/{child}/stat") as f:
                    if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                        break
            except FileNotFoundError:
                break
            time.sleep(0.02)
        else:
            pytest.fail("the grandchild outlived the group kill")
    finally:
        cat.close()
