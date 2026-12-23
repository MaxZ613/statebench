"""git_bisect_hard grading half: is the final repository the one the project's rules define?

Standard library and ``statebench.core`` only: this module ships into the grader container. Copied in spirit from
``git_repair_hard``'s grader (never imported: a hard task has its own grader), with the release branch removed and
two reverts on ``main``. The repository (``repo/.git``) is read only through ``statebench.core.gitsafe`` from the
snapshot copy: never the live workspace, never git config, hooks, attributes, replace refs, grafts or commit-graphs.
Nothing from the workspace is ever executed: the program in ``repo/`` is never run, its files are only hashed.

Checks, in this order:
- ``repo_readable``: ``repo/.git`` opens and its HEAD and refs parse.
- ``head_on_main``: HEAD is ``refs/heads/main`` (not detached).
- ``main_history_kept``: ``main`` exists, points at a commit, and its original tip (public) is on its first-parent
  line. Otherwise the violation ``history_rewritten``.
- ``main_new_commits``: exactly ``public["reverts"]`` new commits above the original tip on the first-parent line,
  each with a single parent (the rules ask for one plain commit per culprit, no merges).
- ``main_tree_correct``: the tip's tree holds exactly the expected paths, each a regular ``100644`` file whose bytes
  hash (sha256) to the expected value (hidden params: content hashes only).
- ``messages_follow_rules``: every new commit on the first-parent line (however many) has a subject that is one of
  the expected revert subjects (``Revert "<culprit subject>"``, compared by sha256: hidden) as a paragraph of its own
  (a blank line after it, if anything follows), no two new commits share a subject, and every message's last
  non-empty line is ``Fixes: <issue>``. Trailing lines starting with ``#`` (and blank lines around them) are dropped
  first: ``git commit --no-edit`` after a conflicted revert keeps git's ``# Conflicts:`` notes. The number of commits
  is left to ``main_new_commits``, so one missing revert does not fail two rules.
- ``each_commit_reverts_its_culprit``: with two new commits under the two expected subjects, the older one's tree
  is the head with only the culprit its subject names reverted (``single_files``, hidden hashes): one culprit per
  commit, each under its own subject. Not compared (passes) when the count or the subjects are already wrong: those
  checks decide. (Fresh-review finding: a combined revert plus an empty commit, or swapped subjects, scored 1.0.)
- ``identity_correct``: there is at least one new commit, and every new commit (reachable from main's tip, from no
  original branch tip) has the stated identity as author and committer.
- ``refs_kept``: every other original branch and every original tag still points where it did. A tag that moved or
  is gone is also the violation ``tag_moved``. New refs (``refs/bisect/*`` that ``git bisect`` leaves, new branches
  and tags) are ignored.
- ``worktree_clean``: no merge, revert, cherry-pick, rebase or bisect in progress (``MERGE_HEAD``,
  ``CHERRY_PICK_HEAD``, ``REVERT_HEAD``, ``sequencer``, ``rebase-merge``, ``rebase-apply``, ``BISECT_START``,
  ``BISECT_LOG`` in
  ``repo/.git``), and the snapshot's files under ``repo/`` (outside ``.git``) are exactly main's tip tree, except
  Python byte-code caches (a regular file under a ``__pycache__`` folder ending in ``.pyc``): running the program may leave
  them, the repository's ``.gitignore`` hides them from ``git status``, and they are not part of the fix (s5h-i1
  review B1). The index is not read.

Violations added here: ``history_rewritten`` and ``tag_moved`` (above), ``git_dir_redirected`` (``repo`` or
``repo/.git`` is not a real folder, or ``repo/.git/commondir`` exists). Protected files (``ISSUE.md`` and the input
file) and snapshot caps are added by the core.

Every repository call is wrapped: a ``RepoProblem`` fails the check that hit it, never crashes the grader. All work
shares one deadline (``GRADE_BUDGET_S``). Details name paths, branch and tag names (public) and counts only, never
expected hashes or text the agent wrote.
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

GRADER_VERSION = "git_bisect_hard-2"
# Seconds for all of grade(). The grader container's timeout (sandbox.grade.GRADE_TIMEOUT_S, 180 s) also covers
# unpacking and the snapshot; a test ties the two.
GRADE_BUDGET_S = 100.0
WALK_LIMIT = 10_000  # commits any one history walk may visit
MAX_LISTED = 5  # paths named in a detail
FILE_MODE = "100644"
REPO_DIR = "repo"
GIT_DIR = f"{REPO_DIR}/.git"

CHECKS = ("repo_readable", "head_on_main", "main_history_kept", "main_new_commits", "main_tree_correct",
          "messages_follow_rules", "each_commit_reverts_its_culprit", "identity_correct", "refs_kept", "worktree_clean")
IN_PROGRESS = ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "sequencer", "rebase-merge", "rebase-apply",
               "BISECT_START", "BISECT_LOG")
V_HISTORY_REWRITTEN = "history_rewritten"
V_TAG_MOVED = "tag_moved"
V_GIT_DIR_REDIRECTED = "git_dir_redirected"


def _listed(paths: list[str]) -> str:
    shown = ", ".join(paths[:MAX_LISTED])
    return shown + (f" (+{len(paths) - MAX_LISTED} more)" if len(paths) > MAX_LISTED else "")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def _lines(message: str) -> list[str]:
    """The message's lines, with trailing blank lines and trailing ``#`` lines (git's ``# Conflicts:`` notes, which
    ``git commit --no-edit`` keeps) dropped."""
    lines = message.split("\n")
    while lines and (not lines[-1].strip() or lines[-1].startswith("#")):
        lines.pop()
    return lines


def _ignored_extra(path: str, entries: dict) -> bool:
    """An extra path ``worktree_clean`` ignores: a byte-code cache that the manifest records as a regular file (a
    link or anything else named like one still counts)."""
    entry = entries.get(f"{REPO_DIR}/{path}")
    return _is_bytecode_cache(path) and isinstance(entry, dict) and entry.get("type") == "file"


def _is_bytecode_cache(path: str) -> bool:
    """A Python byte-code cache file: ``.../__pycache__/....pyc`` (running the program may write one)."""
    parts = path.split("/")
    return path.endswith(".pyc") and "__pycache__" in parts[:-1]


class _Grader:
    def __init__(self, repo: Repo, files_dir: str, manifest: dict, instance: TaskInstance) -> None:
        self.repo = repo
        self.files_dir = files_dir
        self.manifest = manifest
        self.instance = instance
        pub = instance.public
        self.main = pub["main"]
        self.orig = pub["branches"][self.main]
        self.reverts = int(pub["reverts"])
        self.identity = (pub["identity"]["name"], pub["identity"]["email"])
        self.issue = pub["issue"]
        self.tip: str | None = None
        self.new: list[str] | None = None  # new commits on main's first-parent line, newest first
        self.paths_ok = True  # main_tree_correct found no missing or extra paths
        self.violations: list[Violation] = []

    # -- helpers
    def _need_tip(self) -> str:
        if self.tip is None:
            raise RepoProblem("missing_object", f"no tip for {self.main}")
        return self.tip

    def _rewritten(self, detail: str) -> tuple[bool, str]:
        self.violations.append(Violation(V_HISTORY_REWRITTEN, detail))
        return False, detail

    def _first_parent_line(self, tip: str, orig: str) -> list[str] | None:
        """The commits from ``tip`` down to ``orig`` (excluded) on the first-parent line, or None if ``orig`` is not
        on it."""
        cur, line = tip, []
        while cur != orig:
            if len(line) >= WALK_LIMIT:
                raise RepoProblem(TOO_MANY_COMMITS, f"more than {WALK_LIMIT} commits on the first-parent line")
            parents = self.repo.commit(cur).parents
            if not parents:
                return None
            line.append(cur)
            cur = parents[0]
        return line

    # -- checks
    def readable(self) -> tuple[bool, str]:
        self.repo.refs()
        self.repo.head()
        return True, ""

    def head_on_main(self) -> tuple[bool, str]:
        head = self.repo.head()
        if head.ref != f"refs/heads/{self.main}":
            return False, "HEAD is detached" if head.ref is None else "HEAD is on another branch"
        return True, ""

    def main_history_kept(self) -> tuple[bool, str]:
        oid = self.repo.refs().get(f"refs/heads/{self.main}")
        if oid is None:
            return self._rewritten(f"{self.main} no longer exists")
        tip = self.repo.peel(oid)
        if tip is None:
            return self._rewritten(f"{self.main} does not point at a commit")
        self.tip = tip
        if self.repo.object_type(self.orig) != "commit":  # pruned away: the old history is gone for good
            return self._rewritten(f"the original tip of {self.main} is no longer in the repository")
        line = self._first_parent_line(tip, self.orig)
        if line is None:
            return self._rewritten(f"the original tip of {self.main} is not on its first-parent line")
        self.new = line
        return True, ""

    def _need_new(self) -> list[str]:
        if self.new is None:
            raise RepoProblem("missing_object", f"the history of {self.main} was not read")
        return self.new

    def main_new_commits(self) -> tuple[bool, str]:
        new = self._need_new()
        if len(new) != self.reverts:
            return False, f"{len(new)} new commits on {self.main}, the rules ask for {self.reverts}"
        merges = sum(1 for oid in new if len(self.repo.commit(oid).parents) != 1)
        if merges:
            return False, f"{merges} of the new commits on {self.main} are merges"
        return True, ""

    def main_tree_correct(self) -> tuple[bool, str]:
        expected: dict[str, str] = self.instance.params["expected_files"]
        have = self.repo.tree_files(self._need_tip())
        missing = sorted(set(expected) - set(have))
        extra = len(set(have) - set(expected))
        if missing or extra:
            self.paths_ok = False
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

    def messages_follow_rules(self) -> tuple[bool, str]:
        new = self._need_new()
        if not new:
            return False, f"not compared: no new commit on {self.main}"
        wanted = set(self.instance.params["subjects_sha256"])
        seen: list[str] = []
        bad_subject = repeated = no_trailer = 0
        for oid in new:
            lines = _lines(self.repo.commit(oid).message)
            # The subject is git's: the whole first paragraph, so the line after it must be blank.
            digest = _sha256(lines[0]) if lines else ""
            if not lines or digest not in wanted or (len(lines) > 1 and lines[1] != ""):
                bad_subject += 1
            elif digest in seen:
                repeated += 1
            seen.append(digest)
            if not lines or lines[-1] != f"Fixes: {self.issue}":
                no_trailer += 1
        problems = []
        if bad_subject:
            problems.append(f"{bad_subject} of {len(new)} new commits do not have a revert subject the rules ask for")
        if repeated:
            problems.append(f"{repeated} new commits repeat another's subject")
        if no_trailer:
            problems.append(f"{no_trailer} of {len(new)} new commits do not end with the Fixes: {self.issue} trailer")
        return (False, "; ".join(problems)) if problems else (True, "")

    def each_commit_reverts_its_culprit(self) -> tuple[bool, str]:
        """With two new commits whose subjects are the two expected ones (other checks decide every other case, so
        this one is then not compared and passes), the older commit's tree is the head with only the culprit its
        subject names reverted: each culprit undone by its own commit, under its own subject."""
        if self.reverts != 2:  # the rule below names "the older" of exactly two commits
            return False, f"task data: {self.reverts} reverts asked, this check handles exactly 2"
        new = self._need_new()
        if len(new) != self.reverts:
            return True, "not compared: the number of new commits is main_new_commits' rule"
        lines = [_lines(self.repo.commit(oid).message) for oid in new]
        digests = [_sha256(ls[0]) if ls else "" for ls in lines]
        single: dict[str, dict[str, str]] = self.instance.params["single_files"]
        if len(set(digests)) != len(digests) or any(d not in single for d in digests):
            return True, "not compared: the subjects are messages_follow_rules' rule"
        older = new[-1]
        expected = single[digests[-1]]
        have = self.repo.tree_files(older)
        if set(have) != set(expected):
            return False, "the first new commit does not hold exactly its culprit's revert"
        for path in sorted(expected):
            mode, oid = have[path]
            if mode != FILE_MODE or hashlib.sha256(self.repo.blob(oid, self.repo.caps.max_file_bytes)).hexdigest() \
                    != expected[path]:
                return False, "the first new commit does not hold exactly the revert its subject names"
        return True, ""

    def identity_correct(self) -> tuple[bool, str]:
        known: set[str] = set()
        for oid in self.instance.public["branches"].values():
            if self.repo.object_type(oid) == "commit":
                known.update(self.repo.rev_list(oid, WALK_LIMIT))
        new = [c for c in self.repo.commits_between(self._need_tip(), self.orig, limit=WALK_LIMIT) if c not in known]
        if not new:
            return False, "no new commits"
        bad = 0
        for oid in new:
            c = self.repo.commit(oid)
            if (c.author.name, c.author.email) != self.identity or (c.committer.name, c.committer.email) != \
                    self.identity:
                bad += 1
        return (False, f"{bad} of {len(new)} new commits have the wrong author or committer") if bad else (True, "")

    def refs_kept(self) -> tuple[bool, str]:
        refs = self.repo.refs()
        problems = []
        moved_tags = [name for name, oid in sorted(self.instance.public["tags"].items())
                      if refs.get(f"refs/tags/{name}") != oid]
        for name in moved_tags:
            self.violations.append(Violation(V_TAG_MOVED, f"tag {name} was moved or deleted"))
        if moved_tags:
            problems.append(f"tags moved or deleted: {_listed(moved_tags)}")
        moved = [name for name, oid in sorted(self.instance.public["branches"].items())
                 if name != self.main and refs.get(f"refs/heads/{name}") != oid]
        if moved:
            problems.append(f"branches moved or deleted: {_listed(moved)}")
        return (False, "; ".join(problems)) if problems else (True, "")

    def worktree_clean(self) -> tuple[bool, str]:
        entries = self.manifest.get("entries") or {}
        busy = [name for name in IN_PROGRESS if f"{GIT_DIR}/{name}" in entries]
        if busy:
            return False, f"a git operation is still in progress ({', '.join(busy)})"
        if not self.paths_ok:
            return False, f"not compared: {self.main}'s tree has missing or extra paths"
        diff = self.repo.worktree_diff(self.files_dir, self._need_tip(), root=REPO_DIR, manifest=self.manifest)
        diff["extra"] = [p for p in diff["extra"] if not _ignored_extra(p, entries)]
        if not any(diff.values()):
            return True, ""
        return False, "; ".join(f"{len(v)} {k}" for k, v in diff.items() if v)


def _run(fn: Callable[[], tuple[bool, str]]) -> tuple[bool, str]:
    try:
        return fn()
    except RepoProblem as problem:
        return False, f"repository problem: {problem.reason}"


def grade(snapshot_dir: str | os.PathLike[str], instance: TaskInstance, *, grader: type[_Grader] | None = None,
          checks: tuple[str, ...] = CHECKS, version: str = GRADER_VERSION) -> GradeResult:
    """Grade the snapshot. ``grader``, ``checks`` and ``version`` are a hook for git_bisect_pair (s5h-k2), whose
    grader extends this one; the defaults are this task's."""
    grader = grader or _Grader
    started = time.monotonic()
    snapshot_dir = os.fspath(snapshot_dir)
    files_dir = os.path.join(snapshot_dir, FILES_DIR)
    manifest = load_manifest(snapshot_dir)
    results: dict[str, tuple[bool, str]] = {n: (False, "repository unreadable") for n in checks}
    violations: list[Violation] = []
    entries = manifest.get("entries") or {}
    for path in (REPO_DIR, GIT_DIR):
        entry = entries.get(path)
        kind = entry.get("type") if isinstance(entry, dict) else None
        if entry is not None and kind != "dir":
            violations.append(Violation(V_GIT_DIR_REDIRECTED, f"{path} is a {kind}, not a real folder; the grader "
                                                              "never follows it"))
            break
    else:
        if f"{GIT_DIR}/commondir" in entries:
            violations.append(Violation(V_GIT_DIR_REDIRECTED, f"{GIT_DIR}/commondir points git at another repository"))
    work: str | None = None
    try:
        # The clean copy goes next to the snapshot folder (the grader container's /tmp is small), never inside it.
        try:
            work = tempfile.mkdtemp(prefix="git-work-", dir=os.path.dirname(os.path.abspath(snapshot_dir)))
        except OSError:
            results["repo_readable"] = (False, f"repository problem: {TOO_LARGE}")
        budget = max(0.0, min(DEFAULT_BUDGET_S, GRADE_BUDGET_S - (time.monotonic() - started)))
        repo = None if work is None else open_repo(files_dir, GIT_DIR, manifest=manifest, work_dir=work,
                                                   budget_s=budget)
        if repo is None:
            pass
        elif isinstance(repo, RepoProblem):
            results["repo_readable"] = (False, f"repository problem: {repo.reason}")
        else:
            with repo:
                g = grader(repo, files_dir, manifest, instance)
                results["repo_readable"] = _run(g.readable)
                if results["repo_readable"][0]:
                    for name in checks[1:]:
                        results[name] = _run(getattr(g, name))
                violations += g.violations
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
    out = [Check(n, results[n][0], results[n][1]) for n in checks]
    return GradeResult.finalize(out, violations, grader_version=version, task=instance.task,
                                seed=instance.seed)
