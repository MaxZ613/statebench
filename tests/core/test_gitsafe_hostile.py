"""statebench.core.gitsafe against hostile repositories (audit A2).

Every case plants something in a real repository's ``.git``, snapshots the workspace with the real extractor and
reads it. Cases that would run code use a payload that creates a marker file outside every repository; a **positive
control** first runs plain git on a copy of the hostile repository and checks the payload really fires (or the lie
really fools git), so a passing case proves the reader is immune, not that the plant was broken. The reader must then
leave no marker and report exactly what it reports for the clean repository (or name the expected problem).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import time
import zlib
from pathlib import Path

import pytest

from statebench.core import gitsafe
from statebench.core.gitsafe import RepoProblem, blob_oid, commit_bytes, open_repo, signature, tree_bytes
from tests.core.test_gitsafe_helpers import GIT, Builder, make_repo, payload, shell_script, snapshot, summary

HOOKS = ("applypatch-msg", "pre-applypatch", "post-applypatch", "pre-commit", "pre-merge-commit",
         "prepare-commit-msg", "commit-msg", "post-commit", "pre-rebase", "post-checkout", "post-merge", "pre-push",
         "pre-receive", "update", "proc-receive", "post-receive", "post-update", "reference-transaction",
         "push-to-checkout", "pre-auto-gc", "post-rewrite", "sendemail-validate", "fsmonitor-watchman",
         "post-index-change", "p4-changelist", "p4-prepare-changelist", "p4-post-changelist", "p4-pre-submit")


def _config(work: Path, text: str) -> None:
    with open(work / ".git" / "config", "a", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _read_all(files: Path, **kw):
    """(summary or RepoProblem). Anything else (a crash) fails the test."""
    repo = open_repo(files, **kw)
    if isinstance(repo, RepoProblem):
        return repo
    try:
        with repo:
            return summary(repo)
    except RepoProblem as problem:
        return problem


def _writable(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def write_object(git_dir: Path, kind: str, body: bytes) -> str:
    oid = gitsafe.object_oid(kind, body)
    path = git_dir / "objects" / oid[:2] / oid[2:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zlib.compress(b"%s %d\x00" % (kind.encode(), len(body)) + body, 1))
    return oid


def _commit_with_tree(git_dir: Path, tree: str) -> str:
    sig = signature("x", "x@example.com", 1_700_000_000)
    commit = write_object(git_dir, "commit", commit_bytes(tree, [], sig, sig, "planted\n"))
    (git_dir / "refs" / "heads" / "main").write_text(newline="\n", data=commit + "\n")
    return commit


# -- code-execution plants: config, hooks, filters, includes, aliases ---------------------------------------------


def plant_fsmonitor(work, tmp, marker, oids):
    _config(work, f"[core]\n\tfsmonitor = {payload(marker)}\n")
    return ["status"]


def plant_pager(work, tmp, marker, oids):
    _config(work, f"[core]\n\tpager = {payload(marker)}\n[pager]\n\tlog = {payload(marker)}\n"
                  f"\tcat-file = {payload(marker)}\n")
    return None  # git only pages to a terminal: no control is possible here


def plant_hooks(work, tmp, marker, oids):
    other = tmp / "evil-hooks"
    other.mkdir()
    for d in (work / ".git" / "hooks", other):
        d.mkdir(exist_ok=True)
        for name in HOOKS:
            (d / name).write_bytes(shell_script(marker))
            os.chmod(d / name, 0o755)
    _config(work, f"[core]\n\thooksPath = {other.as_posix()}\n")
    return ["commit", "-q", "--allow-empty", "-m", "control"]


def plant_filters(work, tmp, marker, oids):
    (work / ".gitattributes").write_text(newline="\n", data="* filter=evil diff=evil merge=evil\n")
    (work / ".git" / "info").mkdir(exist_ok=True)
    (work / ".git" / "info" / "attributes").write_text(newline="\n", data="* filter=evil\n")
    _config(work, f"[filter \"evil\"]\n\tclean = {payload(marker)}\n\tsmudge = {payload(marker)}\n"
                  f"\tprocess = {payload(marker)}\n\trequired = true\n"
                  f"[diff \"evil\"]\n\ttextconv = {payload(marker)}\n\tcommand = {payload(marker)}\n"
                  f"[merge \"evil\"]\n\tdriver = {payload(marker)}\n")
    return ["hash-object", "a.txt"]


def plant_includes(work, tmp, marker, oids):
    evil = tmp / "evil.config"
    evil.write_text(newline="\n", data=f"[alias]\n\tpwn = !{payload(marker)}\n[core]\n\tfsmonitor = {payload(marker)}\n")
    evil2 = tmp / "evil2.config"
    evil2.write_text(newline="\n", data=f"[alias]\n\tpwn = !{payload(marker)}\n")
    _config(work, f"[include]\n\tpath = {evil.as_posix()}\n[includeIf \"gitdir:**\"]\n\tpath = {evil2.as_posix()}\n"
                  f"[includeIf \"onbranch:*\"]\n\tpath = {evil2.as_posix()}\n")
    return ["pwn"]


def plant_alias(work, tmp, marker, oids):
    _config(work, f"[alias]\n\tpwn = !{payload(marker)}\n\tcat = !{payload(marker)}\n"
                  f"\trev = !{payload(marker)}\n")
    return ["pwn"]


def plant_ssh_command(work, tmp, marker, oids):
    _config(work, f"[core]\n\tsshCommand = {payload(marker)}\n[remote \"origin\"]\n"
                  "\turl = ssh://example.invalid/repo\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n")
    return ["ls-remote", "origin"]


def plant_everything_in_config(work, tmp, marker, oids):
    """Every key above at once, plus config that would change how objects are read."""
    for plant in (plant_fsmonitor, plant_pager, plant_hooks, plant_filters, plant_includes, plant_alias,
                  plant_ssh_command):
        plant(work, tmp, marker, oids)
    _config(work, "[core]\n\tbare = false\n\tworktree = /\n\tsharedRepository = 0777\n\tcommitGraph = true\n"
                  "[extensions]\n\tpartialClone = origin\n[gc]\n\tauto = 1\n[remote \"origin\"]\n\tpromisor = true\n")
    return ["status"]


# -- lies about history -------------------------------------------------------------------------------------------


def plant_replace(work, tmp, marker, oids):
    b = Builder(tmp, work)
    tree = b.git("rev-parse", f"{oids['c1']}^{{tree}}")
    fake = b.git("commit-tree", tree, "-p", oids["c1"], "-m", "looks fixed")
    b.git("replace", oids["c2"], fake)
    return ["log", "-1", "--format=%s", oids["c2"]], "looks fixed"


def plant_grafts(work, tmp, marker, oids):
    (work / ".git" / "info").mkdir(exist_ok=True)
    (work / ".git" / "info" / "grafts").write_text(newline="\n", data=f"{oids['c4']} {oids['c3']}\n")
    return ["rev-list", "--count", "HEAD"], "3"


def plant_shallow(work, tmp, marker, oids):
    (work / ".git" / "shallow").write_text(newline="\n", data=oids["c4"] + "\n")
    return ["rev-list", "--count", "HEAD"], "1"


def forge_commit_graph(path: Path, child: str, new_parent: str) -> None:
    """Point ``child``'s first parent at ``new_parent`` (and drop its second) in a commit-graph file, and fix the
    file's trailing checksum so it looks intact."""
    data = bytearray(path.read_bytes())
    assert data[:4] == b"CGPH" and data[5] == 1  # SHA-1 graph
    chunks = {}
    for i in range(data[6] + 1):
        at = 8 + 12 * i
        chunks[bytes(data[at:at + 4])] = int.from_bytes(data[at + 4:at + 12], "big")
    count = int.from_bytes(data[chunks[b"OIDF"] + 255 * 4:chunks[b"OIDF"] + 256 * 4], "big")
    oids = [data[chunks[b"OIDL"] + 20 * i:chunks[b"OIDL"] + 20 * i + 20].hex() for i in range(count)]
    entry = chunks[b"CDAT"] + oids.index(child) * 36
    data[entry + 20:entry + 24] = oids.index(new_parent).to_bytes(4, "big")
    data[entry + 24:entry + 28] = (0x70000000).to_bytes(4, "big")  # no second parent
    data[-20:] = hashlib.sha1(bytes(data[:-20])).digest()
    _writable(path)
    path.write_bytes(bytes(data))


def plant_commit_graph(work, tmp, marker, oids):
    b = Builder(tmp, work)
    b.git("commit-graph", "write", "--reachable")
    forge_commit_graph(work / ".git" / "objects" / "info" / "commit-graph", oids["c4"], oids["c1"])
    return ["rev-list", "--count", "HEAD"], "2"


def plant_alternates(work, tmp, marker, oids):
    alt = tmp / "alt"
    alt.mkdir()
    b = Builder(tmp, alt)
    b.git("init", "-q", "-b", "main")
    b.write("answer.txt", b"the fake fix\n")
    fake = b.commit("fake commit that exists only in another repository")
    (work / ".git" / "objects" / "info").mkdir(exist_ok=True)
    (work / ".git" / "objects" / "info" / "alternates").write_text(newline="\n", data=(alt / ".git" / "objects").as_posix() + "\n")
    (work / ".git" / "objects" / "info" / "http-alternates").write_text(newline="\n", data="http://example.invalid/objects\n")
    (work / ".git" / "refs" / "heads" / "main").write_text(newline="\n", data=fake + "\n")
    return ["log", "-1", "--format=%s", "main"], "fake commit that exists only in another repository"


# -- the table ---------------------------------------------------------------------------------------------------

EXECUTION = {"fsmonitor": plant_fsmonitor, "pager": plant_pager, "hooks": plant_hooks, "filters": plant_filters,
             "includes": plant_includes, "alias": plant_alias, "ssh_command": plant_ssh_command,
             "everything_in_config": plant_everything_in_config}
LIES = {"replace": (plant_replace, "same"), "grafts": (plant_grafts, "same"), "shallow": (plant_shallow, "same"),
        "commit_graph": (plant_commit_graph, "same"), "alternates": (plant_alternates, "missing_object")}


def _baseline(tmp: Path):
    work, oids = make_repo(tmp)
    clean = _read_all(snapshot(tmp, work, "clean"))
    assert isinstance(clean, dict)
    marker = tmp / "MARKER"
    return work, oids, clean, marker


@pytest.mark.parametrize("case", sorted(EXECUTION))
def test_repository_code_never_runs(tmp_path, case):
    work, oids, clean, marker = _baseline(tmp_path)
    control = EXECUTION[case](work, tmp_path, marker, oids)
    if control is not None:  # positive control: plain git on a copy does run the payload
        copy = tmp_path / "control"
        shutil.copytree(work, copy, symlinks=True)
        Builder(tmp_path, copy).git(*control, check=False)
        assert marker.exists(), f"control: the {case} payload did not fire under plain git"
        marker.unlink()
    files = snapshot(tmp_path, work, "hostile")
    assert _read_all(files) == clean
    assert not marker.exists()


@pytest.mark.parametrize("case", sorted(LIES))
def test_history_lies_are_not_believed(tmp_path, case):
    work, oids, clean, marker = _baseline(tmp_path)
    plant, expected = LIES[case]
    control, fooled = plant(work, tmp_path, marker, oids)
    assert Builder(tmp_path, work).git(*control) == fooled, f"control: plain git was not fooled by {case}"
    got = _read_all(snapshot(tmp_path, work, "hostile"))
    if expected == "same":
        assert got == clean
    else:
        assert isinstance(got, RepoProblem) and got.reason == expected, got


def test_the_clean_copy_holds_only_objects_and_our_own_files(tmp_path):
    work, oids, clean, marker = _baseline(tmp_path)
    # git calls first (a pack, a commit-graph, a replace ref), then the plain-file plants: the test's own git must
    # not run the payloads it is about to plant.
    plant_replace(work, tmp_path, marker, oids)
    b = Builder(tmp_path, work)
    b.git("gc", "-q")
    b.git("commit-graph", "write", "--reachable")
    plant_grafts(work, tmp_path, marker, oids)
    plant_shallow(work, tmp_path, marker, oids)
    for plant in EXECUTION.values():
        if plant is not plant_everything_in_config:
            plant(work, tmp_path, marker, oids)
    git = work / ".git"
    (git / "objects" / "info").mkdir(exist_ok=True)
    for junk in ("objects/info/alternates", "objects/info/packs", "objects/info/multi-pack-index",
                 "objects/pack/multi-pack-index", "objects/pack/pack-" + "a" * 40 + ".idx",
                 "objects/pack/tmp_pack_x", "objects/ab/not-an-object", "objects/zz/" + "0" * 38,
                 "objects/info/commit-graphs/graph-x.graph", "logs/HEAD", "FETCH_HEAD", "ORIG_HEAD", "description",
                 "config.worktree", "commondir", "info/exclude", "refs/remotes/origin/main", "refs/notes/x",
                 "refs/original/refs/heads/main"):
        (git / junk).parent.mkdir(parents=True, exist_ok=True)
        (git / junk).write_bytes(b"junk\n")
    for pack in (git / "objects" / "pack").glob("pack-*.idx"):
        for ext in (".rev", ".bitmap", ".keep", ".promisor", ".mtimes"):
            if pack.with_suffix(ext).exists():
                _writable(pack.with_suffix(ext))
            pack.with_suffix(ext).write_bytes(b"junk\n")
    assert not marker.exists()
    repo = open_repo(snapshot(tmp_path, work, "hostile"))
    assert isinstance(repo, gitsafe.Repo), repo
    with repo:
        root = Path(repo._scratch) / "repo.git"
        found = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        allowed = {"HEAD", "config"}
        for name in found:
            assert name in allowed or gitsafe._in_copied_set(name) and name.startswith("objects/"), name
        assert "config" in found and (root / "config").read_text() == gitsafe._MINIMAL_CONFIG
        assert any(n.endswith(".pack") for n in found) and any(n.endswith(".idx") for n in found)
        assert not any("a" * 40 in n for n in found)  # an index without its pack is not copied
        # every index is git's own, rebuilt from the pack (the agent's .idx files were junk)
        assert all(name.endswith((".pack", ".idx")) for name in found if name.startswith("objects/pack/"))
        assert sorted(p.name for p in Path(repo._scratch).iterdir()) == ["empty.config", "home", "hooks",
                                                                        "repo.git"]
        assert list((Path(repo._scratch) / "hooks").iterdir()) == []
        assert summary(repo) == clean
    assert not marker.exists()


# -- links, gitdir files, odd names --------------------------------------------------------------------------------


def test_gitdir_file_is_not_followed(tmp_path):
    other, oids = make_repo(tmp_path, "other")
    work = tmp_path / "ws"
    work.mkdir()
    (work / ".git").write_text(newline="\n", data=f"gitdir: {(other / '.git').as_posix()}\n")
    (work / "a.txt").write_text(newline="\n", data="alpha two\n")
    assert Builder(tmp_path, work).git("rev-parse", "HEAD") == oids["c4"]  # control: git follows it
    assert open_repo(snapshot(tmp_path, work)) == RepoProblem("not_a_directory", ".git")
    assert open_repo(work) == RepoProblem("not_a_directory", ".git")  # also without a manifest


@pytest.mark.linux
@pytest.mark.parametrize("where", [".git", ".git/refs", ".git/objects", ".git/refs/heads", ".git/objects/pack",
                                   ".git/HEAD", ".git/packed-refs", ".git/refs/heads/main"])
def test_symlinks_in_the_read_set_are_reported_not_followed(tmp_path, where):
    other, _ = make_repo(tmp_path, "other")
    work, _ = make_repo(tmp_path, "ws")
    if where in (".git/packed-refs", ".git/objects/pack"):  # make them exist in both (gc also packs the refs)
        Builder(tmp_path, other).git("gc", "-q")
        Builder(tmp_path, work).git("gc", "-q")
    target = other / where
    victim = work / where
    if victim.is_dir() and not victim.is_symlink():
        shutil.rmtree(victim)
    else:
        victim.unlink()
    victim.symlink_to(target)
    for got in (open_repo(snapshot(tmp_path, work)), open_repo(work)):  # from the manifest, and from lstat
        assert isinstance(got, RepoProblem) and got.reason == "special_file", (where, got)


@pytest.mark.linux
def test_fifo_in_the_read_set_is_reported_not_opened(tmp_path):
    work, _ = make_repo(tmp_path)
    os.unlink(work / ".git" / "refs" / "heads" / "feature")
    os.mkfifo(work / ".git" / "refs" / "heads" / "feature")
    for got in (open_repo(snapshot(tmp_path, work)), open_repo(work)):
        assert isinstance(got, RepoProblem) and got.reason == "special_file", got


def test_links_outside_the_read_set_are_ignored(tmp_path):
    work, oids, clean, marker = _baseline(tmp_path)
    try:
        (work / ".git" / "hooks" / "pre-commit").symlink_to(tmp_path / "anything")
        (work / ".git" / "config.lnk").symlink_to(tmp_path / "anything")
    except OSError:
        pytest.skip("no symlink rights here")
    assert _read_all(snapshot(tmp_path, work, "hostile")) == clean


@pytest.mark.parametrize("name, reason", [
    ("a..b", "bad_ref"), (".hidden", "bad_ref"), ("tilde~1", "bad_ref"), ("sp ace", "bad_ref"),
    ("a@{1}", "bad_ref"), ("trailing.", "bad_ref"), ("caret^", "bad_ref"), ("br[acket", "bad_ref"),
    ("x.lock.d", None)])
def test_bad_ref_names_are_problems(tmp_path, name, reason):
    work, oids = make_repo(tmp_path)
    try:
        (work / ".git" / "refs" / "heads" / name).write_text(newline="\n", data=oids["c1"] + "\n")
    except OSError:
        pytest.skip("this OS can't hold that name")
    if name not in os.listdir(work / ".git" / "refs" / "heads"):
        pytest.skip("this OS changed the name (Windows drops a trailing dot)")
    got = open_repo(snapshot(tmp_path, work))
    if reason is None:  # a name git accepts reads fine
        assert isinstance(got, gitsafe.Repo), got
        with got:
            assert got.refs()["refs/heads/" + name] == oids["c1"]
    else:
        assert isinstance(got, RepoProblem) and got.reason == reason, got


@pytest.mark.parametrize("name", ["fix#1", "über", "-dash", "a,b", "v1.2.3", "x+y=z", "a.lock2", "日本"])
def test_unusual_but_valid_ref_names_read_like_git_does(tmp_path, name):
    work, oids = make_repo(tmp_path)
    Builder(tmp_path, work).git("update-ref", "refs/heads/" + name, oids["c2"])  # git itself accepts it
    Builder(tmp_path, work).git("update-ref", "refs/tags/t-" + name, oids["c1"])
    with open_repo(snapshot(tmp_path, work)) as repo:
        assert repo.refs()["refs/heads/" + name] == oids["c2"]
        assert repo.resolve("refs/tags/t-" + name) == oids["c1"]
    Builder(tmp_path, work).git("pack-refs", "--all")  # the same names from packed-refs
    with open_repo(snapshot(tmp_path, work, "packed")) as repo:
        assert repo.refs()["refs/heads/" + name] == oids["c2"]


@pytest.mark.parametrize("name, ok", [
    ("refs/heads/fix#1", True), ("refs/heads/über", True), ("refs/heads/a/b-c_d", True), ("refs/tags/-x", True),
    ("refs/heads/a..b", False), ("refs/heads/a~1", False), ("refs/heads/a^", False), ("refs/heads/a:b", False),
    ("refs/heads/a?b", False), ("refs/heads/a*b", False), ("refs/heads/a[b", False), ("refs/heads/a\\b", False),
    ("refs/heads/a b", False), ("refs/heads/a\tb", False), ("refs/heads/a\x7fb", False), ("refs/heads/a\nb", False),
    ("refs/heads/a@{1}", False), ("refs/heads/.a", False), ("refs/heads/a/.b", False), ("refs/heads/a.lock", False),
    ("refs/heads/a/b.lock/c", False), ("refs/heads/a.", False), ("refs/heads/a//b", False), ("refs/heads/a/", False),
    ("refs/heads/", False), ("refs/remotes/x", False), ("refs/heads/bad\udcff", False),
    ("refs/heads/" + "x" * 300, False)])
def test_ref_name_rules_follow_git_check_ref_format(name, ok):
    assert gitsafe.check_ref_name(name) is ok
    if ok:  # git agrees (it accepts a few things the reader refuses, never the other way round)
        assert subprocess.run([GIT, "check-ref-format", name], capture_output=True).returncode == 0, name


def test_leftover_lock_files_are_ignored_like_git_does(tmp_path):
    work, oids, clean, marker = _baseline(tmp_path)
    (work / ".git" / "refs" / "heads" / "main.lock").write_text(newline="\n", data=oids["c1"] + "\n")
    (work / ".git" / "refs" / "heads" / "junk.lock").write_bytes(b"\x00 not a ref")
    assert _read_all(snapshot(tmp_path, work, "hostile")) == clean


@pytest.mark.parametrize("target", ["tree", "blob"])
def test_detached_head_at_a_non_commit(tmp_path, target):
    work, _ = make_repo(tmp_path)
    oid = Builder(tmp_path, work).git("rev-parse", "HEAD^{tree}" if target == "tree" else "HEAD:a.txt")
    (work / ".git" / "HEAD").write_text(newline="\n", data=oid + "\n")
    got = _read_all(snapshot(tmp_path, work))
    assert isinstance(got, RepoProblem) and got.reason == "bad_head", got


def test_wide_octopus_history_is_bounded_by_the_limit(tmp_path):
    work, oids = make_repo(tmp_path)
    git_dir = work / ".git"
    sig = signature("x", "x@example.com", 1_700_000_000)
    tree = Builder(tmp_path, work).git("rev-parse", "HEAD^{tree}")
    parents = [write_object(git_dir, "commit", commit_bytes(tree, [oids["c1"]], sig, sig, f"p{i}\n"))
               for i in range(300)]
    tip = write_object(git_dir, "commit", commit_bytes(tree, parents, sig, sig, "octopus\n"))
    with open_repo(snapshot(tmp_path, work)) as repo:
        reads = []
        real = repo._cat.request
        repo._cat.request = lambda *a: reads.append(a) or real(*a)
        with pytest.raises(RepoProblem) as exc:
            repo.rev_list(tip, 10)
        assert exc.value.reason == "too_many_commits"
        assert len(reads) < 60  # it stopped near the limit, not after reading all 300 parents


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
@pytest.mark.parametrize("where", [".git", ".git/objects", ".git/refs/heads"])
def test_junctions_in_the_read_set_are_reported_not_followed(tmp_path, where):
    _winapi = pytest.importorskip("_winapi")
    other, _ = make_repo(tmp_path, "other")
    work, _ = make_repo(tmp_path, "ws")
    victim = work / where
    shutil.rmtree(victim, onexc=lambda f, p, e: (os.chmod(p, stat.S_IWRITE), f(p)))
    _winapi.CreateJunction(str(other / where), str(victim))
    for got in (open_repo(snapshot(tmp_path, work)), open_repo(work)):
        assert isinstance(got, RepoProblem) and got.reason == "special_file", (where, got)


@pytest.mark.linux
def test_ref_name_with_a_newline_or_invalid_utf8(tmp_path):
    for i, name in enumerate((b"evil\nname", b"bad\xff")):
        work, oids = make_repo(tmp_path, f"ws{i}")
        with open(os.path.join(os.fsencode(work / ".git" / "refs" / "heads"), name), "w") as f:
            f.write(oids["c1"] + "\n")
        got = open_repo(snapshot(tmp_path, work, f"snap{i}"))
        assert isinstance(got, RepoProblem) and got.reason == "bad_ref", got


@pytest.mark.parametrize("content, reason", [
    ("ref: refs/heads/main\n", "bad_ref"),  # a symbolic ref inside refs/heads
    ("not an oid\n", "bad_ref"), ("", "bad_ref"), ("A" * 40 + "\n", "bad_ref")])
def test_bad_loose_ref_contents(tmp_path, content, reason):
    work, _ = make_repo(tmp_path)
    (work / ".git" / "refs" / "heads" / "feature").write_text(newline="\n", data=content)
    got = open_repo(snapshot(tmp_path, work))
    assert isinstance(got, RepoProblem) and got.reason == reason, got


@pytest.mark.parametrize("head", ["ref: refs/tags/v1\n", "ref: refs/heads/../x\n", "ref: ../../etc\n", "garbage\n",
                                  "", "ref: refs/heads/main\nextra\n"])
def test_bad_head(tmp_path, head):
    work, _ = make_repo(tmp_path)
    (work / ".git" / "HEAD").write_text(newline="\n", data=head)
    assert open_repo(snapshot(tmp_path, work)).reason == "bad_head"


@pytest.mark.parametrize("garbage, reason", [
    ("garbage line\n", "bad_packed_refs"), ("\n", "bad_packed_refs"), ("^" + "1" * 40 + "\n", "bad_packed_refs"),
    ("1" * 40 + "\n", "bad_packed_refs"), ("1" * 40 + " refs/heads/main\n", "bad_packed_refs"),  # duplicate
    ("1" * 40 + " refs/heads/a..b\n", "bad_ref"), ("\x00\xff\xfe binary\n", "bad_packed_refs"),
    ("# a comment that is not the header\n", "bad_packed_refs")])
def test_packed_refs_with_garbage(tmp_path, garbage, reason):
    work, _ = make_repo(tmp_path)
    Builder(tmp_path, work).git("pack-refs", "--all")
    with open(work / ".git" / "packed-refs", "ab") as f:
        f.write(garbage.encode("latin-1"))
    got = open_repo(snapshot(tmp_path, work))
    assert isinstance(got, RepoProblem) and got.reason == reason, got


def test_packed_refs_outside_heads_and_tags_are_ignored(tmp_path):
    work, oids, clean, marker = _baseline(tmp_path)
    Builder(tmp_path, work).git("pack-refs", "--all")
    with open(work / ".git" / "packed-refs", "a") as f:
        f.write(f"{oids['c1']} refs/replace/{oids['c2']}\n{oids['c1']} refs/remotes/origin/main\n")
    assert _read_all(snapshot(tmp_path, work, "hostile")) == clean


# -- broken and forged objects -------------------------------------------------------------------------------------


def _loose_path(work: Path, oid: str) -> Path:
    return work / ".git" / "objects" / oid[:2] / oid[2:]


def test_corrupt_loose_object(tmp_path):
    work, _ = make_repo(tmp_path)
    path = _loose_path(work, blob_oid(b"alpha two\n"))
    _writable(path)
    path.write_bytes(b"this is not zlib data")
    got = _read_all(snapshot(tmp_path, work))
    assert isinstance(got, RepoProblem) and got.reason in ("git_failed", "missing_object"), got


def test_forged_loose_object_is_caught_by_its_hash(tmp_path):
    """A valid object stored under another object's id: git returns it without complaint; the reader refuses it."""
    work, oids = make_repo(tmp_path)
    for oid, forged in ((blob_oid(b"alpha two\n"), b"blob 5\x00evil!"),
                        (oids["c2"], b"commit 3\x00bad"),
                        (oids["c3"], b"blob 3\x00abc"),  # a commit forged as a blob must not read as "no commit"
                        (oids["c1"], zlib.decompress(_loose_path(work, oids["c3"]).read_bytes()))):
        path = _loose_path(work, oid)
        original = path.read_bytes()
        _writable(path)
        path.write_bytes(zlib.compress(forged))
        name = f"snap-{oid[:6]}"
        got = _read_all(snapshot(tmp_path, work, name))
        assert isinstance(got, RepoProblem) and got.reason == "bad_object", (oid, got)
        path.write_bytes(original)


def test_truncated_pack(tmp_path):
    work, _ = make_repo(tmp_path)
    Builder(tmp_path, work).git("gc", "-q", "--prune=now")
    pack = next((work / ".git" / "objects" / "pack").glob("*.pack"))
    data = pack.read_bytes()
    _writable(pack)
    pack.write_bytes(data[:len(data) // 2])
    got = _read_all(snapshot(tmp_path, work))
    assert isinstance(got, RepoProblem) and got.reason == "bad_object", got  # index-pack refuses it


@pytest.mark.parametrize("how", ["swap", "drop"])
def test_doctored_pack_index_is_never_used(tmp_path, how):
    """Swap two object ids' offsets in the .idx (git would hand back the wrong object for each id), or remove an id
    from it (git would say the object is missing). The reader rebuilds every index from the pack itself."""
    work, oids = make_repo(tmp_path)
    clean = _read_all(snapshot(tmp_path, work, "clean"))
    Builder(tmp_path, work).git("gc", "-q", "--prune=now")
    idx = next((work / ".git" / "objects" / "pack").glob("*.idx"))
    data = bytearray(idx.read_bytes())
    assert data[:4] == b"\xfftOc"
    n = int.from_bytes(data[8 + 255 * 4:8 + 256 * 4], "big")
    names = 8 + 256 * 4
    offsets = names + 20 * n + 4 * n
    ids = [data[names + 20 * i:names + 20 * i + 20].hex() for i in range(n)]
    i, j = ids.index(oids["c1"]), ids.index(oids["c2"])
    if how == "swap":
        a, b = data[offsets + 4 * i:offsets + 4 * i + 4], data[offsets + 4 * j:offsets + 4 * j + 4]
        data[offsets + 4 * i:offsets + 4 * i + 4], data[offsets + 4 * j:offsets + 4 * j + 4] = b, a
    else:  # point c2's name at c1's id: c2 is no longer listed (a lookup for it fails), c1 is listed twice
        data[names + 20 * j:names + 20 * j + 20] = data[names + 20 * i:names + 20 * i + 20]
    data[-20:] = hashlib.sha1(bytes(data[:-20])).digest()
    _writable(idx)
    idx.write_bytes(bytes(data))
    control = Builder(tmp_path, work).git("cat-file", "-t", oids["c2"], check=False)
    assert control != "commit" or how == "swap", "control: git still finds the dropped object"
    assert _read_all(snapshot(tmp_path, work, "hostile")) == clean


def test_huge_blob_past_the_cap_is_never_inflated(tmp_path):
    work, _ = make_repo(tmp_path)
    git_dir = work / ".git"
    size = 512 * 1024 * 1024  # 512 MiB of zeros: about 0.5 MiB compressed
    oid = gitsafe.object_oid("blob", b"")  # placeholder, replaced below
    header = b"blob %d\x00" % size
    sha = hashlib.sha1(header)
    comp = zlib.compressobj(1)
    chunks = [comp.compress(header)]
    zeros = bytes(1 << 20)
    for _ in range(size >> 20):
        sha.update(zeros)
        chunks.append(comp.compress(zeros))
    chunks.append(comp.flush())
    oid = sha.hexdigest()
    path = git_dir / "objects" / oid[:2] / oid[2:]
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"".join(chunks))
    tree = write_object(git_dir, "tree", tree_bytes([("100644", "big.bin", oid)]))
    _commit_with_tree(git_dir, tree)
    start = time.monotonic()
    repo = open_repo(snapshot(tmp_path, work))
    assert isinstance(repo, gitsafe.Repo), repo
    with repo:
        assert repo.tree_files(tree) == {"big.bin": ("100644", oid)}  # listing never reads the blob
        for limit in (1 << 20, 1 << 40):  # also an over-generous limit: the snapshot's file cap still applies
            with pytest.raises(RepoProblem) as exc:
                repo.blob(oid, limit)
            assert exc.value.reason == "too_large"
    assert time.monotonic() - start < 30


def test_deep_trees(tmp_path):
    work, _ = make_repo(tmp_path)
    git_dir = work / ".git"
    leaf = write_object(git_dir, "blob", b"deep\n")

    def nested(depth: int) -> str:
        tree = write_object(git_dir, "tree", tree_bytes([("100644", "f", leaf)]))
        for i in range(depth):
            tree = write_object(git_dir, "tree", tree_bytes([("40000", f"d{i}", tree)]))
        return tree

    ok, deep = nested(31), nested(200)
    repo = open_repo(snapshot(tmp_path, work))
    assert isinstance(repo, gitsafe.Repo), repo
    with repo:
        files = repo.tree_files(ok)
        assert len(files) == 1 and next(iter(files)).count("/") == 31  # 32 path components: the snapshot's cap
        with pytest.raises(RepoProblem) as exc:
            repo.tree_files(deep)
        assert exc.value.reason == "too_deep"
        with pytest.raises(RepoProblem) as exc:
            repo.tree_files(nested(32))
        assert exc.value.reason == "too_deep"


def test_wide_tree_past_the_entry_cap(tmp_path):
    work, _ = make_repo(tmp_path)
    git_dir = work / ".git"
    leaf = write_object(git_dir, "blob", b"x")
    tree = write_object(git_dir, "tree", tree_bytes([("100644", f"f{i}", leaf) for i in range(6000)]))
    repo = open_repo(snapshot(tmp_path, work))
    with repo:
        with pytest.raises(RepoProblem) as exc:
            repo.tree_files(tree)
        assert exc.value.reason == "too_large"


@pytest.mark.parametrize("body", [
    b"100644 a\x00" + b"\x01" * 19,  # truncated entry
    b"100600 a\x00" + b"\x01" * 20,  # unknown mode
    b"100644 a/b\x00" + b"\x01" * 20,  # a slash in a name
    b"100644 ..\x00" + b"\x01" * 20,
    b"100644 a\x00" + b"\x01" * 20 + b"100644 a\x00" + b"\x02" * 20,  # duplicate name
])
def test_malformed_tree_objects(tmp_path, body):
    work, _ = make_repo(tmp_path)
    tree = write_object(work / ".git", "tree", body)
    with open_repo(snapshot(tmp_path, work)) as repo:
        with pytest.raises(RepoProblem) as exc:
            repo.tree_files(tree)
        assert exc.value.reason == "bad_object"


@pytest.mark.parametrize("body", [
    b"parent " + b"1" * 40 + b"\ntree " + b"2" * 40 + b"\n\nmsg",  # tree not first
    b"tree " + b"2" * 40 + b"\ncommitter a <b> 1 +0000\nauthor a <b> 1 +0000\n\nmsg",  # out of order
    b"tree " + b"2" * 40 + b"\nauthor no email 1 +0000\ncommitter a <b> 1 +0000\n\nmsg",
    b"tree xyz\nauthor a <b> 1 +0000\ncommitter a <b> 1 +0000\n\nmsg",
    b"tree " + b"2" * 40 + b"\ntree " + b"3" * 40 + b"\nauthor a <b> 1 +0000\ncommitter a <b> 1 +0000\n\nm",
])
def test_malformed_commit_objects(tmp_path, body):
    work, _ = make_repo(tmp_path)
    oid = write_object(work / ".git", "commit", body)
    with open_repo(snapshot(tmp_path, work)) as repo:
        with pytest.raises(RepoProblem) as exc:
            repo.commit(oid)
        assert exc.value.reason == "bad_object"


def test_tag_loop_and_tag_to_tree(tmp_path):
    work, oids = make_repo(tmp_path)
    git_dir = work / ".git"
    tree = Builder(tmp_path, work).git("rev-parse", "HEAD^{tree}")
    to_tree = write_object(git_dir, "tag", f"object {tree}\ntype tree\ntag t\ntagger a <b> 1 +0000\n\nm".encode())
    chain = oids["c1"]
    for i in range(gitsafe.MAX_PEEL + 1):
        chain = write_object(git_dir, "tag", f"object {chain}\ntype {'commit' if i == 0 else 'tag'}\ntag t{i}\n"
                                              f"tagger a <b> 1 +0000\n\nm".encode())
    (git_dir / "refs" / "tags" / "tree").write_text(newline="\n", data=to_tree + "\n")
    (git_dir / "refs" / "tags" / "chain").write_text(newline="\n", data=chain + "\n")
    with open_repo(snapshot(tmp_path, work)) as repo:
        assert repo.resolve("tree") is None  # names no commit
        with pytest.raises(RepoProblem) as exc:
            repo.resolve("chain")
        assert exc.value.reason == "bad_object"


# -- snapshot caps --------------------------------------------------------------------------------------------------


def test_snapshot_cap_inside_the_repository_is_a_problem(tmp_path):
    work, _ = make_repo(tmp_path)
    (work / ".git" / "objects" / "ab").mkdir(exist_ok=True)
    (work / ".git" / "objects" / "ab" / ("c" * 38)).write_bytes(os.urandom(9 * 1024 * 1024))
    got = open_repo(snapshot(tmp_path, work))
    assert isinstance(got, RepoProblem) and got.reason == "snapshot_incomplete", got


def test_repository_over_the_reader_caps(tmp_path):
    work, _ = make_repo(tmp_path)
    caps = gitsafe.SnapshotCaps(max_files=10)
    got = open_repo(snapshot(tmp_path, work), caps=caps)
    assert isinstance(got, RepoProblem) and got.reason == "too_large", got
    caps = gitsafe.SnapshotCaps(max_total_bytes=500)
    got = open_repo(snapshot(tmp_path, work, "snap2"), caps=caps)
    assert isinstance(got, RepoProblem) and got.reason == "too_large", got


# -- time bounds (review G1, G2): agent-made input ends as a RepoProblem within the budget, never as a grader timeout


def _gpgsig_chain(git_dir: Path, n_commits: int) -> str:
    """The review's p3 repro: commits whose gpgsig header has ~350,000 continuation lines (1 MiB each, ~1 KiB on
    disk). Quadratic header parsing took minutes per commit."""
    tree = write_object(git_dir, "tree", b"")
    lines = (gitsafe.MAX_COMMIT_BYTES - 400) // 3
    parent = None
    for i in range(n_commits):
        head = b"tree " + tree.encode() + b"\n" + (b"parent " + parent.encode() + b"\n" if parent else b"")
        body = head + b"author A <a> %d +0000\ncommitter A <a> %d +0000\ngpgsig x" % (i, i) + b"\n x" * lines + \
            b"\n\nm%d" % i
        assert len(body) <= gitsafe.MAX_COMMIT_BYTES
        parent = write_object(git_dir, "commit", body)
    (git_dir / "refs" / "heads" / "main").write_text(newline="\n", data=parent + "\n")
    return parent


def test_a_one_mib_continuation_header_parses_in_linear_time():
    body = b"tree " + b"1" * 40 + b"\nauthor A <a> 1 +0000\ncommitter A <a> 1 +0000\ngpgsig x" + \
        b"\n x" * ((gitsafe.MAX_COMMIT_BYTES - 400) // 3) + b"\n\nmsg"
    start = time.monotonic()
    c = gitsafe.parse_commit("0" * 40, body)
    assert time.monotonic() - start < 1.0
    assert c.message == "msg" and c.author.name == "A"


def test_gpgsig_bomb_history_reads_fast(tmp_path):
    work, _ = make_repo(tmp_path)
    git_dir = work / ".git"
    tip = _gpgsig_chain(git_dir, 4)
    start = time.monotonic()
    with open_repo(snapshot(tmp_path, work), budget_s=20.0) as repo:
        assert len(repo.rev_list("HEAD", 1000)) == 4
        assert repo.head().oid == tip
        assert repo.is_ancestor(tip, "HEAD")
    assert time.monotonic() - start < 15  # was > 180 s before the fix (review p3: 3.5 KB repo, rev_list 167 s)


def _delta_bomb_pack(n_deltas: int, salt: int) -> bytes:
    """The review's p4 repro: one 8 MiB blob plus OFS deltas that each expand to 64 MiB (~100 KiB on disk);
    index-pack must resolve (and hash) every one of them."""
    def hdr(kind: int, size: int) -> bytes:
        b = [(kind << 4) | (size & 15)]
        size >>= 4
        while size:
            b[-1] |= 0x80
            b.append(size & 0x7F)
            size >>= 7
        return bytes(b)

    def ofs(n: int) -> bytes:
        out = [n & 0x7F]
        n >>= 7
        while n:
            n -= 1
            out.insert(0, 0x80 | (n & 0x7F))
            n >>= 7
        return bytes(out)

    def varint(n: int) -> bytes:
        out = []
        while True:
            c, n = n & 0x7F, n >> 7
            out.append(c | 0x80 if n else c)
            if not n:
                return bytes(out)

    base_size = 8 * 1024 * 1024
    base = b"\0" * base_size + b"%d" % salt
    body = bytearray(hdr(3, len(base)) + zlib.compress(base, 9))
    for i in range(n_deltas):
        delta = varint(len(base)) + varint(8 * base_size + 1) + bytes([0xC0, 0x80]) * 8 + bytes([1, i % 256])
        off = 12 + len(body)
        body += hdr(6, len(delta)) + ofs(off - 12) + zlib.compress(delta, 9)
    data = b"PACK" + (2).to_bytes(4, "big") + (1 + n_deltas).to_bytes(4, "big") + bytes(body)
    return data + hashlib.sha1(data).digest()


def test_slow_packs_stop_at_the_deadline(tmp_path):
    work, _ = make_repo(tmp_path)
    pack_dir = work / ".git" / "objects" / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    for salt in range(2):
        data = _delta_bomb_pack(400, salt)
        (pack_dir / f"pack-{hashlib.sha1(data).hexdigest()}.pack").write_bytes(data)
    files = snapshot(tmp_path, work)
    (tmp_path / "work").mkdir()
    start = time.monotonic()
    got = open_repo(files, budget_s=3.0, timeout_s=30.0, work_dir=str(tmp_path / "work"))
    took = time.monotonic() - start
    # timed_out (index-pack killed at the deadline); bad_object if git's own memory limit stops it first (POSIX)
    assert isinstance(got, RepoProblem) and got.reason in ("timed_out", "bad_object"), got
    assert took < 3.0 + 5, took  # was 120 s per pack, unbounded packs (review p4)
    assert list((tmp_path / "work").iterdir()) == []


def test_more_than_max_packs_is_too_large(tmp_path):
    work, _ = make_repo(tmp_path)
    pack_dir = work / ".git" / "objects" / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    for i in range(gitsafe.MAX_PACKS + 1):
        data = b"PACK" + (2).to_bytes(4, "big") + (0).to_bytes(4, "big") + bytes([i]) * 20
        (pack_dir / f"pack-{hashlib.sha1(data).hexdigest()}.pack").write_bytes(data)
    got = open_repo(snapshot(tmp_path, work))
    assert isinstance(got, RepoProblem) and got.reason == "too_large" and "packs" in got.detail, got


def test_a_full_temp_folder_is_too_large_not_a_crash(tmp_path, monkeypatch):
    import errno

    work, _ = make_repo(tmp_path)
    files = snapshot(tmp_path, work)
    (tmp_path / "work").mkdir()

    def full(*_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(gitsafe, "_copy_objects", full)
    got = open_repo(files, work_dir=str(tmp_path / "work"))
    assert isinstance(got, RepoProblem) and got.reason == "too_large" and "temp space" in got.detail, got
    assert list((tmp_path / "work").iterdir()) == []


# -- memory bounds (self-review F1, F2): paths are built per visit, so their total is capped, not just their count


def _repeated_long_name_tree(git_dir: Path, name_len: int, copies: int) -> str:
    blob = write_object(git_dir, "blob", b"x")
    sub = write_object(git_dir, "tree", b"100644 " + b"n" * name_len + b"\x00" + bytes.fromhex(blob))
    top = b"".join(b"40000 d%05d\x00" % i + bytes.fromhex(sub) for i in range(copies))
    return write_object(git_dir, "tree", top)


def test_a_huge_tree_entry_name_is_too_large(tmp_path):
    work, _ = make_repo(tmp_path)
    top = _repeated_long_name_tree(work / ".git", 1024 * 1024, 2)
    with open_repo(snapshot(tmp_path, work)) as repo:
        for call in (lambda: repo.tree_files(top), lambda: repo.diff_trees(None, top)):
            with pytest.raises(RepoProblem) as exc:
                call()
            assert exc.value.reason == "too_large" and "name" in exc.value.detail


def test_one_subtree_listed_many_times_hits_the_path_cap(tmp_path, monkeypatch):
    work, _ = make_repo(tmp_path)
    top = _repeated_long_name_tree(work / ".git", 4000, 40)  # 40 visits of a 4000-byte path
    with open_repo(snapshot(tmp_path, work)) as repo:
        assert len(repo.tree_files(top)) == 40  # fine under the real cap
        monkeypatch.setattr(gitsafe, "MAX_PATH_BYTES", 100_000)
        for call in (lambda: repo.tree_files(top), lambda: repo.diff_trees(None, top)):
            with pytest.raises(RepoProblem) as exc:
                call()
            assert exc.value.reason == "too_large" and "paths" in exc.value.detail


def test_the_parsed_commit_cache_counts_python_sizes(tmp_path):
    work, _ = make_repo(tmp_path)
    git_dir = work / ".git"
    sig = signature("x", "x@example.com", 1_700_000_000)
    tree = write_object(git_dir, "tree", b"")
    message = "\U0001f600" * 200_000  # 800 KB of UTF-8, 800 KB as a str too (4 bytes a character)
    oids = [write_object(git_dir, "commit", commit_bytes(tree, [], sig, sig, message + str(i))) for i in range(3)]
    with open_repo(snapshot(tmp_path, work)) as repo:
        for oid in oids:
            repo.commit(oid)
        counted = repo._commits_bytes
        assert counted >= sum(len(m.message) * 4 for m in repo._commits.values())
        assert counted <= gitsafe.CACHE_BYTES


# -- final round (R1-R3)


def _big_tree_bytes(salt: bytes, limit: int = 8 * 1024 * 1024 - 64) -> bytes:
    """A tree object of ~270,000 tiny entries, just under the 8 MiB file cap (the review's p5 part b)."""
    rows, size, n = [], 0, 0
    while True:
        row = b"100644 " + (b"%x" % n) + salt + b"\x00" + bytes(20)
        if size + len(row) > limit:
            return b"".join(rows)
        rows.append(row)
        size += len(row)
        n += 1


def test_an_8_mib_tree_stops_at_the_entry_cap_with_little_memory():
    import tracemalloc

    data = _big_tree_bytes(b"")
    tracemalloc.start()
    try:
        start = time.monotonic()
        with pytest.raises(RepoProblem) as exc:
            gitsafe.parse_tree("0" * 40, data, max_entries=5000)
        took = time.monotonic() - start
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert exc.value.reason == "too_large" and took < 1.0
    assert peak < 4 * 1024 * 1024, peak  # was ~90 MiB per tree: every entry built before the cap applied
    expired = gitsafe.Deadline(0)
    with pytest.raises(RepoProblem) as exc:
        gitsafe.parse_tree("0" * 40, data, deadline=expired)
    assert exc.value.reason == "timed_out"


def test_two_8_mib_trees_in_diff_trees_fail_fast(tmp_path):
    import tracemalloc

    work, _ = make_repo(tmp_path)
    a = write_object(work / ".git", "tree", _big_tree_bytes(b""))
    b = write_object(work / ".git", "tree", _big_tree_bytes(b"x"))
    with open_repo(snapshot(tmp_path, work)) as repo:
        repo.object_type(a), repo.object_type(b)  # read (and cache) both bodies before measuring
        tracemalloc.start()
        try:
            for call in (lambda: repo.diff_trees(a, b), lambda: repo.tree_files(a)):
                with pytest.raises(RepoProblem) as exc:
                    call()
                assert exc.value.reason == "too_large"
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak < 16 * 1024 * 1024, peak  # was ~185 MiB (review p5 part b)


def test_the_commit_cache_count_covers_what_python_really_holds():
    import sys
    import tracemalloc

    for n_parents in (0, 1, 3):
        bodies = [commit_bytes("%040x" % i, ["%040x" % (i * 7 + k + 1) for k in range(n_parents)],
                               "A <a> 1 +0000", "A <a> 1 +0000", "m") for i in range(3000)]
        tracemalloc.start()
        try:
            cache, counted = {}, 0
            for body in bodies:
                oid = gitsafe.object_oid("commit", body)
                c = gitsafe.parse_commit(oid, body)
                cache[oid] = c
                counted += len(body) + sys.getsizeof(c.message) + gitsafe.COMMIT_OVERHEAD + \
                    gitsafe.PARENT_OVERHEAD * len(c.parents)
            real = tracemalloc.get_traced_memory()[0]
        finally:
            tracemalloc.stop()
        assert counted >= real, (n_parents, counted, real)  # was ~4x under (review p5 part a)


def test_worktree_diff_ignores_only_the_root_git_folder(tmp_path):
    work, o = make_repo(tmp_path)
    nested = work / "vendor" / "lib"
    nested.mkdir(parents=True)
    Builder(tmp_path, nested).git("init", "-q")  # a nested repository: its .git files are not ours to ignore
    (work / ".gitignore").write_bytes(b"build/\n")
    (work / "build").mkdir()
    (work / "build" / "out.o").write_bytes(b"obj")
    files = snapshot(tmp_path, work)
    with open_repo(files) as repo:
        diff = repo.worktree_diff(files, "HEAD")
        assert diff["missing"] == [] and diff["modified"] == []
        assert ".gitignore" in diff["extra"] and "build/out.o" in diff["extra"]  # ignore rules are not applied
        assert any(p.startswith("vendor/lib/.git/") for p in diff["extra"]), diff["extra"]
        assert not any(p.startswith(".git/") or p == ".git" for p in diff["extra"])
        assert not repo.worktree_matches(files, "HEAD")


def test_many_paths_to_one_big_blob_in_worktree_diff_finish_fast(tmp_path):
    """3,000 paths share one ~8 MiB blob; the workspace has small files there. The sizes differ, so no body is read
    (was: every path inflated the blob again, and 4,500 paths used the whole 60 s budget; s3-b review S5)."""
    work, _ = make_repo(tmp_path)
    big = write_object(work / ".git", "blob", b"\0" * (8 * 1024 * 1024 - 1024))
    small = write_object(work / ".git", "blob", b"same\n")
    names = [f"f{i}" for i in range(3000)]
    sub = write_object(work / ".git", "tree", tree_bytes([("100644", n, big) for n in names] +
                                                         [("100644", "ok1", small), ("100644", "ok2", small)]))
    root = write_object(work / ".git", "tree", tree_bytes([("40000", "p", sub)]))
    (work / "p").mkdir()
    for n in names:
        (work / "p" / n).write_bytes(b"x")
    for n in ("ok1", "ok2"):
        (work / "p" / n).write_bytes(b"same\n")
    files = snapshot(tmp_path, work)
    with open_repo(files) as repo:
        start = time.monotonic()
        diff = repo.worktree_diff(files, root)
        took = time.monotonic() - start
    assert diff["modified"] == sorted(f"p/{n}" for n in names)
    assert diff["missing"] == [] and "p/ok1" not in diff["extra"] and "p/ok2" not in diff["extra"]
    assert took < 15, took
