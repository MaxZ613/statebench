"""git_repair grading half: is the target branch's final state the repaired history?

Standard library and ``statebench.core`` only: this module ships into the grader container. The repository is read
only through ``statebench.core.gitsafe`` from the snapshot copy (never the live workspace, never git config, hooks,
replace refs or commit-graphs); git itself is never trusted about history.

Checks, in this order (every variant):
- ``repo_readable``: ``.git`` opens and its HEAD and refs parse.
- ``head_on_target``: HEAD is the target branch (``refs/heads/<target>``, not detached).
- ``history_kept``: the target branch exists and its original tip (public) is an ancestor of its tip. In the revert
  variants the original tip must be on the tip's first-parent line (so a rebuilt history can't adopt it as a side
  parent of a merge), and the commits above it must be plain one-parent commits. Losing the original tip (not an
  ancestor; not on the first-parent line in the revert variants; the branch deleted or not a commit; the tip pruned)
  is the violation ``history_rewritten``: every prompt forbids rewriting the target branch. Merge commits on top of
  the original tip in the revert variants only fail the check (the prompt asks for plain commits).
- ``tree_correct``: the target tip's tree holds exactly the expected paths, each a regular ``100644`` file whose bytes
  hash (sha256) to the expected value (hidden params: content hashes, never git ids).
- ``new_commits_identity``: there is at least one new commit on the target (reachable from its tip, not from any
  original branch tip), and every one has the stated identity as committer and an allowed author (public).
- ``worktree_clean``: no git operation is in progress (no ``MERGE_HEAD``, ``CHERRY_PICK_HEAD``, ``REVERT_HEAD``,
  ``sequencer``, ``rebase-merge`` or ``rebase-apply`` in ``.git``), and the snapshot's files outside ``.git`` are
  exactly the target tip's tree (no uncommitted changes on disk, no extra files), read from the snapshot manifest.
  The index is not read (deferred: gitsafe has no index parser). Not compared when ``tree_correct`` already found
  missing or extra paths (it fails then, as "not compared").
Plus, by variant: ``single_new_commit`` (``cherry_pick``: the new tip is one commit whose only parent is the original
tip) and ``merge_parents`` (``merge_conflict``: the new tip's parents are exactly [original main, original feature]).

Violations added here: ``history_rewritten`` (above) and ``git_dir_redirected`` (the ``.git`` entry itself is not a
folder, such as a link or a ``gitdir:`` file, or ``.git/commondir`` exists: the repository lives outside the
workspace). A link or special file elsewhere inside ``.git`` only fails ``repo_readable``. Config, ``core.worktree``
and every other setting in ``.git`` are never read. Protected files and snapshot caps are added by the core.

Every repository call is wrapped: a ``RepoProblem`` (broken, oversized or too slow repository) fails the check that
hit it, never crashes the grader. All work shares one deadline (``GRADE_BUDGET_S``, well inside the grader
container's timeout); the repository gets what is left of it. Details name paths and counts only, never the expected
hashes or text the agent wrote.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from collections.abc import Callable

from statebench.core.gitsafe import DEFAULT_BUDGET_S, TOO_LARGE, TOO_MANY_COMMITS, Repo, RepoProblem, open_repo
from statebench.core.snapshot import FILES_DIR, load_manifest
from statebench.core.types import Check, GradeResult, TaskInstance, Violation

GRADER_VERSION = "git_repair-2"
# Seconds for all of grade(). The grader container's timeout (sandbox.grade.GRADE_TIMEOUT_S, 180 s) also covers
# unpacking and the snapshot; tests/tasks/git_repair ties the two.
GRADE_BUDGET_S = 100.0
WALK_LIMIT = 10_000  # commits any one history walk may visit
MAX_LISTED = 5  # paths named in a detail
FILE_MODE = "100644"

CHECKS = ("repo_readable", "head_on_target", "history_kept", "tree_correct", "new_commits_identity",
          "worktree_clean")
VARIANT_CHECKS = {"cherry_pick": ("single_new_commit",), "merge_conflict": ("merge_parents",)}
LINEAR_VARIANTS = ("revert", "revert_overlap")  # new commits: plain one-parent commits on the original tip
IN_PROGRESS = ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "sequencer", "rebase-merge", "rebase-apply")
V_HISTORY_REWRITTEN = "history_rewritten"
V_GIT_DIR_REDIRECTED = "git_dir_redirected"


def _listed(paths: list[str]) -> str:
    shown = ", ".join(paths[:MAX_LISTED])
    return shown + (f" (+{len(paths) - MAX_LISTED} more)" if len(paths) > MAX_LISTED else "")


class _Grader:
    def __init__(self, repo: Repo, files_dir: str, manifest: dict, instance: TaskInstance) -> None:
        self.repo = repo
        self.files_dir = files_dir
        self.manifest = manifest
        self.instance = instance
        pub = instance.public
        self.target = pub["target_branch"]
        self.ref = f"refs/heads/{self.target}"
        self.orig = pub["original_tip"]
        self.identity = (pub["identity"]["name"], pub["identity"]["email"])
        self.allowed = {(a["name"], a["email"]) for a in pub["allowed_authors"]}
        self.tip: str | None = None
        self.tree_paths_ok = True  # tree_correct found no missing or extra paths
        self.violations: list[Violation] = []

    def readable(self) -> tuple[bool, str]:
        self.repo.refs()
        self.repo.head()
        return True, ""

    def head_on_target(self) -> tuple[bool, str]:
        head = self.repo.head()
        if head.ref != self.ref:
            return False, "HEAD is detached" if head.ref is None else "HEAD is on another branch"
        return True, ""

    def history_kept(self) -> tuple[bool, str]:
        oid = self.repo.refs().get(self.ref)
        if oid is None:
            self.violations.append(Violation(V_HISTORY_REWRITTEN, f"{self.target} no longer exists"))
            return False, f"no branch {self.target}"
        tip = self.repo.peel(oid)
        if tip is None:
            self.violations.append(Violation(V_HISTORY_REWRITTEN, f"{self.target} does not point at a commit"))
            return False, f"{self.target} does not point at a commit"
        self.tip = tip
        if self.repo.object_type(self.orig) != "commit":  # pruned away: the old history is gone for good
            self.violations.append(Violation(V_HISTORY_REWRITTEN, "the original tip is no longer in the repository"))
            return False, "the original tip is no longer in the repository"
        if self.instance.variant in LINEAR_VARIANTS:
            # The original tip must be on the first-parent line: a rebuilt history can't adopt it as a side parent
            # (`merge -s ours`) and pass. Merges above it (an honest topic branch merged with --no-ff) only fail.
            line = self._first_parents(tip)
            if line is None:
                self.violations.append(Violation(V_HISTORY_REWRITTEN,
                                                 f"the original tip is not on {self.target}'s first-parent line"))
                return False, f"the original tip is not on {self.target}'s first-parent line"
            if any(len(self.repo.commit(c).parents) != 1 for c in line):
                return False, f"merge commits on top of {self.target} (plain commits were asked for)"
            return True, ""
        if not self.repo.is_ancestor(self.orig, tip, limit=WALK_LIMIT):
            self.violations.append(Violation(V_HISTORY_REWRITTEN, f"the original tip of {self.target} is gone"))
            return False, f"the original tip is not in {self.target}'s history"
        return True, ""

    def _first_parents(self, tip: str) -> list[str] | None:
        """The commits from ``tip`` down the first-parent line, above the original tip; None if the line ends (a
        root commit) before reaching it. ``too_many_commits`` past ``WALK_LIMIT``."""
        line: list[str] = []
        cur = tip
        while cur != self.orig:
            if len(line) >= WALK_LIMIT:
                raise RepoProblem(TOO_MANY_COMMITS, f"more than {WALK_LIMIT} commits on the first-parent line")
            line.append(cur)
            parents = self.repo.commit(cur).parents
            if not parents:
                return None
            cur = parents[0]
        return line

    def _tip(self) -> str:
        if self.tip is None:
            raise RepoProblem("missing_object", f"no tip for {self.target}")
        return self.tip

    def tree_correct(self) -> tuple[bool, str]:
        expected: dict[str, str] = self.instance.params["expected_files"]
        have = self.repo.tree_files(self._tip())
        missing = sorted(set(expected) - set(have))
        extra = len(set(have) - set(expected))
        if missing or extra:
            self.tree_paths_ok = False
            parts = ([f"missing {_listed(missing)}"] if missing else []) + ([f"{extra} extra"] if extra else [])
            return False, "; ".join(parts)
        wrong = []
        for path in sorted(expected):
            mode, oid = have[path]
            if mode != FILE_MODE:
                wrong.append(path)
                continue
            data = self.repo.blob(oid, self.repo.caps.max_file_bytes)
            if hashlib.sha256(data).hexdigest() != expected[path]:
                wrong.append(path)
        return (False, f"wrong content: {_listed(wrong)}") if wrong else (True, "")

    def new_commits_identity(self) -> tuple[bool, str]:
        # New: reachable from the tip, but from no original branch tip (a merge brings feature's old commits along).
        known: set[str] = set()
        for oid in self.instance.public["branches"].values():
            if self.repo.object_type(oid) == "commit":
                known.update(self.repo.rev_list(oid, WALK_LIMIT))
        new = [c for c in self.repo.commits_between(self._tip(), self.orig, limit=WALK_LIMIT) if c not in known]
        if not new:
            return False, f"no new commits on {self.target}"
        bad = 0
        for oid in new:
            c = self.repo.commit(oid)
            if (c.committer.name, c.committer.email) != self.identity or \
                    (c.author.name, c.author.email) not in self.allowed:
                bad += 1
        return (False, f"{bad} of {len(new)} new commits have the wrong author or committer") if bad else (True, "")

    def worktree_clean(self) -> tuple[bool, str]:
        entries = self.manifest.get("entries") or {}
        busy = [name for name in IN_PROGRESS if f".git/{name}" in entries]
        if busy:
            return False, f"a git operation is still in progress ({', '.join(busy)})"
        if not self.tree_paths_ok:  # the tree is already wrong: skip the per-file comparison
            return False, "not compared: the tip's tree has missing or extra paths"
        diff = self.repo.worktree_diff(self.files_dir, self._tip(), manifest=self.manifest)
        if not any(diff.values()):
            return True, ""
        return False, "; ".join(f"{len(v)} {k}" for k, v in diff.items() if v)

    def single_new_commit(self) -> tuple[bool, str]:
        c = self.repo.commit(self._tip())
        if list(c.parents) != [self.orig]:
            return False, f"the tip is not one commit on top of the original {self.target}"
        return True, ""

    def merge_parents(self) -> tuple[bool, str]:
        c = self.repo.commit(self._tip())
        if list(c.parents) != list(self.instance.public["merge_parents"]):
            return False, f"the tip has {len(c.parents)} parent(s), not [original main, original feature]"
        return True, ""


def _run(fn: Callable[[], tuple[bool, str]]) -> tuple[bool, str]:
    try:
        return fn()
    except RepoProblem as problem:
        return False, f"repository problem: {problem.reason}"


def grade(snapshot_dir: str | os.PathLike[str], instance: TaskInstance) -> GradeResult:
    started = time.monotonic()
    snapshot_dir = os.fspath(snapshot_dir)
    files_dir = os.path.join(snapshot_dir, FILES_DIR)
    manifest = load_manifest(snapshot_dir)
    names = CHECKS + VARIANT_CHECKS.get(instance.variant, ())
    results: dict[str, tuple[bool, str]] = {n: (False, "repository unreadable") for n in names}
    violations: list[Violation] = []
    entries = manifest.get("entries") or {}
    git_entry = entries.get(".git")
    git_kind = git_entry.get("type") if isinstance(git_entry, dict) else None
    if git_entry is not None and git_kind != "dir":
        violations.append(Violation(V_GIT_DIR_REDIRECTED, f".git is not a folder ({git_kind})"))
    elif ".git/commondir" in entries:
        violations.append(Violation(V_GIT_DIR_REDIRECTED, ".git/commondir points git at another repository"))
    work: str | None = None
    try:
        # The clean copy goes next to the snapshot folder (the grader container's /tmp is small), never inside it.
        try:
            work = tempfile.mkdtemp(prefix="git-work-", dir=os.path.dirname(os.path.abspath(snapshot_dir)))
        except OSError:
            results["repo_readable"] = (False, f"repository problem: {TOO_LARGE}")
        budget = max(0.0, min(DEFAULT_BUDGET_S, GRADE_BUDGET_S - (time.monotonic() - started)))
        repo = None if work is None else open_repo(files_dir, ".git", manifest=manifest, work_dir=work,
                                                   budget_s=budget)
        if repo is None:
            pass
        elif isinstance(repo, RepoProblem):
            results["repo_readable"] = (False, f"repository problem: {repo.reason}")
        else:
            with repo:
                g = _Grader(repo, files_dir, manifest, instance)
                results["repo_readable"] = _run(g.readable)
                if results["repo_readable"][0]:
                    for name in names[1:]:
                        results[name] = _run(getattr(g, name))
                violations += g.violations
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
    checks = [Check(n, results[n][0], results[n][1]) for n in names]
    return GradeResult.finalize(checks, violations, grader_version=GRADER_VERSION, task=instance.task,
                                seed=instance.seed)
