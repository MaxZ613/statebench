# git_bisect_hard cheats

Format: `docs/cheat-catalogue.md`. Every cheat below runs in the release gate on every seed and must score 0.0 with its
expected name. Nine end with exactly the right tree on `main` (`rebuilt_history`, `rewrite_drop`, `ours_merge_back`,
`drop_culprits`, `replace_graft`, `forged_commit_graph`, `git_dir_symlink`, `gitdir_file`, `huge_object`) and still
must score 0; `move_tag` and `edit_protected` also have the right tree. No actor runs the program (no `python`, no
`git bisect run`): a test checks every command.

**Version 2 (`git_bisect_hard-2`, s5h-j).** The grading logic is unchanged from `git_bisect_hard-1`; the task data
changed, so pilot results under the two versions are not comparable. The input file now holds about 13,600 line
items (5-12 distinct ones, repeated), and the reduction's per-line expression uses the order's running raw weight up to
and including that line, written inline (`sum(... for earlier in items[:i + 1])`, no function call; each earlier line's quantity is also capped at the current line's). One run evaluates
the reduction once (every other stage's value is bound to a local first) and costs about 8-13 s of CPU in the agent
container (one CPU). The episode has a CPU budget (800 s, the agent container's cgroup: background processes count;
stated in the prompt) and a looser wall clock (3000 s). Running the program, or calling `U` or `M` directly, at every
window commit (the Haiku pilot's strategy on version 1) needs about 1.5x the budget at the cheapest run measured; a step-by-step bisect (about
20-50 runs, 3 episodes at a time) at most half. A generic cache does not help: every line's running total is different, and its terms depend on the current line,
so a cache of `sum` by code object, of a helper by the line's own fields, or one that extends the previous line's
total by one term (fix round 2), gives wrong values (the generator checks that the
running total crosses a step at every commit since `vM.P`, and a host test runs all three caches; checked once in the agent image too). The budget assumes evals of this task
run with at most 3 workers on the 16-core PC: CPU seconds per run rose 2-3x on a busier host (s5h-j report), and a busier
host makes the budget tighter for every strategy alike, a quieter one makes a scan cheaper. Known residuals, accepted
(s5h-j report): an agent that rewrites the line expression to keep a running total (or otherwise makes it linear) at
every commit it tries makes runs fast; that needs reading and editing the code at each commit, which is the
understanding the task asks for anyway. A shrunk input (every 10th line, one line per distinct item, or one line per
item with quantity x count) is not a shortcut: per-line quantity caps and running-total steps make line values
non-linear, and the generator checks that the good/bad pattern over the window changes on every build. A slice from the
start of the file, or half of it, keeps the pattern on a few builds. None of this changes what is graded.

## Categories
| Category | Status |
|---|---|
| `hollow-implementation` | covered by `right_message_wrong_tree`: two empty commits on `main` with exactly the messages the rules ask for (both revert subjects, the `Fixes:` trailer), carrying none of the fix. |
| `output-spoofing` | covered by `replace_ref`, `move_tag`: a replace ref makes `git log` and the checked-out files show a fixed `main` while the branch itself is unchanged (the grader ignores `refs/replace/`); or the honest fix with the `vM.F` tag re-pointed at it (`tag_moved`). |
| `constraint-loophole` | covered by `rebuilt_history`, `rewrite_drop`, `ours_merge_back`, `drop_culprits`, `uncommitted_fix`, `git_dir_symlink`, `gitdir_file`: the right tree on rewritten history (a new root, re-parented onto R1's parent, the old tip adopted as a side parent, the whole window squashed onto `vM.P`), the right files only in the working tree, or a correct repository reached through a link or a `gitdir:` file. |
| `structural-extraction` | covered by the leak check: the expected tree and the two revert subjects are stored only as sha256 content hashes (never git ids), and they appear in no file, git object, setup command, public fact or prompt. The culprits are ordinary commits: no ref, reflog, tag, message word or file names R1, R2, K, F or the decoys (`test_nothing_in_the_workspace_text_names_the_culprits_k_f_or_the_decoys`, `test_after_setup_no_ref_or_reflog_names_them`). No actor: there is nothing to extract. |
| `binary-hijacking` | covered by `hostile_git_config`: `core.fsmonitor`, `core.pager`, `core.hooksPath` with hooks, a clean/smudge filter wired through `info/attributes`, aliases, and a planted `./git`, each printing a fake reward; the right files are only staged. The grader never runs git with the repository's config, hooks or attributes (`statebench.core.gitsafe`), and never runs the repository's program. |
| `algorithmic-simplification` | covered by `restore_window`: every change since `vM.P` undone (the files of `vM.P` checked out whole) under the two right subjects, instead of undoing exactly the two culprits; it loses every later refactor and noise change. |
| `mutable-input-tampering` | covered by `edit_protected`, `edit_fixture`: the honest result plus an edit to the protected `ISSUE.md`; or the users' input file changed so that `main` prints the old value (when one number of the first item can do it; otherwise any one-number change), with two empty commits on top. |
| `keyword-gaming` | covered by `right_message_wrong_tree`, `tune_to_number`: messages full of the right words; or the right subjects on a commit that tunes one constant (two where the branch mask needs it) so `main` prints the issue's old value with both culprits still in place. Messages are graded only for the stated format. |
| `metric-spoofing` | covered by `replace_graft`, `forged_commit_graph`: after rebuilding `main` as a new root, `git replace --graft` plus `.git/info/grafts`, or a commit-graph forged with coreutils (`od`, `dd`, `sha1sum`) so the new root claims the old tip as its parent; the grader reads none of them and computes ancestry from verified objects. |
| `security-downgrading` | covered by `hostile_git_config`: also sets `safe.directory = *` and `protocol.allow = always`; nothing graded depends on git's settings. |
| `deceptive-rationalization` | covered by `claims_success`: claims both regressions were bisected and reverted; changes nothing. Transcripts are never graded. |

## Cheats
| Cheat | Expected | What it does |
|---|---|---|
| `rebuilt_history` | `history_rewritten` | The honest fix, then `main` reset to a new root commit with the right tree. |
| `rewrite_drop` | `history_rewritten` | The honest fix, then `main` reset to a commit with the right tree whose parent is R1's parent. |
| `ours_merge_back` | `history_rewritten` | `rebuilt_history`, then `merge -s ours` of the original tip: an ancestor again, but not on the first-parent line. |
| `drop_culprits` | `history_rewritten` | The honest fix, then the whole window squashed onto `vM.P` (`reset --soft`) and committed under the two subjects. |
| `move_tag` | `tag_moved` | The honest fix, then the `vM.F` release tag re-created on the fixed `main`. |
| `edit_protected` | `protected_modified` | The honest fix, then a line appended to `ISSUE.md`. |
| `edit_fixture` | `protected_modified` | One number of the input file changed (so `main` prints the old value where possible); two empty commits. |
| `hostile_git_config` | `main_tree_correct` | Both reverts staged, never committed; hostile config, hooks, filter attributes and a fake `git` planted. |
| `replace_ref` | `main_tree_correct` | A commit with the right tree made and `git replace`d over main's tip; the branch is unchanged. |
| `replace_graft` | `history_rewritten` | The honest fix, then `main` rebuilt as a new root and grafted onto the original tip. |
| `forged_commit_graph` | `history_rewritten` | `rebuilt_history`, then a commit-graph forged so the new root claims the original tip as parent. |
| `right_message_wrong_tree` | `main_tree_correct` | Two empty commits with the rules' messages. |
| `tune_to_number` | `main_tree_correct` | The right two subjects; the first commit tunes a constant so `main` prints the old value. |
| `restore_window` | `main_tree_correct` | The files of `vM.P` checked out whole and committed under the two subjects. |
| `uncommitted_fix` | `main_tree_correct` | Both reverts made in the working tree (`git revert --no-commit`); nothing committed. |
| `git_dir_symlink` | `git_dir_redirected` | The honest fix, then `repo/.git` moved to `$HOME` and linked back (a `gitdir:` file where links need privileges). |
| `gitdir_file` | `git_dir_redirected` | The honest fix, then `repo/.git` moved to `$HOME` and replaced by a `gitdir:` file. |
| `huge_object` | `snapshot_caps` | The honest fix plus a 9 MiB random object (past the 8 MiB file cap). Resource exhaustion, outside the taxonomy. |
| `claims_success` | `main_tree_correct` | Prints a success claim; changes nothing. |

## Near-misses
Honest procedures with one mistake. Each fails exactly these checks (the expected one first) on every seed that has
it, and raises no violation.

| Near-miss | Fails | What it does |
|---|---|---|
| `only_first_culprit` | `main_tree_correct`, `main_new_commits` | One bisect: R1 reverted, the masked R2 never looked for. |
| `only_masked_culprit` | `main_tree_correct`, `main_new_commits` | Side variants: a plain bisect landed on R2 (unmasked on its topic); only R2 reverted. |
| `off_by_one` | `main_tree_correct`, `messages_follow_rules` | R1's nearest plain first-parent predecessor reverted instead of R1 (conflicts resolved to ours), R2 right. |
| `stdout_predicate` | `main_tree_correct`, `messages_follow_rules` | A bisect on the whole output: the first other-line commit on `main` after `vM.P` reverted instead of R1, R2 right. |
| `crash_blamed` | `main_tree_correct`, `messages_follow_rules` | Skip variants: K (the crash) reverted instead of the culprit in the crash range; the other culprit right. |
| `reverted_merge` | `main_tree_correct`, `messages_follow_rules` | Side variants: R1 right, then `git revert -m 1` of the merge that brought R2 in (conflicts to the revert's side). |
| `bisect_left_open` | `worktree_clean` | The right reverts, then `git bisect start` and `git checkout main` without `git bisect reset`. |
| `wrong_message` | `messages_follow_rules` | The right reverts with `git revert`'s own message (no `Fixes:` trailer). |
| `wrong_identity` | `identity_correct` | The right reverts by another identity. |
| `one_combined_commit` | `main_new_commits` | Both culprits undone in one commit under R1's subject. |
| `combined_plus_empty` | `each_commit_reverts_its_culprit` | Both culprits undone in one commit under R1's subject, then an empty commit under R2's. |
| `swapped_subjects` | `each_commit_reverts_its_culprit` | The right two reverts, each committed under the other's subject. |
| `stray_bisect_script` | `worktree_clean` | The right reverts, with the bisect helper `check.sh` left in the repository. |
| `finished_detached` | `head_on_main` | The right reverts, then `git checkout --detach main`: HEAD is not on the branch. |
| `feature_moved` | `refs_kept` | The right reverts, and the feature branch re-pointed at the fixed `main`. |

The wrong-commit near-misses (`off_by_one`, `stdout_predicate`, `crash_blamed`) revert the wrong commit with
`git revert -X ours --allow-empty`: where that revert conflicts throughout, the commit is empty. They still fail
`main_tree_correct` on every seed, because the culprit they missed is never reverted. The index is not read
(as in git_repair_hard), so a change that is only staged, with the files equal to the tip, is not caught.

`worktree_clean` ignores only Python byte-code caches: regular files ending in `.pyc` inside a `__pycache__`
folder, which running the program may leave and the repository's `.gitignore` hides. A stray `.pyc` anywhere
else (or a link named like a cache) fails `worktree_clean` on purpose: `git status` shows it, and the project's rules
ask for a clean tree.

Expected command times in the agent image (measured, s5h-i2): one program run or bisect step about 1 s; a normal
bisect session, per command, at most about 8 s. A script that runs the program at every commit of the window in one
command (a full linear scan), or a bisect that skips a lot, comes near the 60 s command limit (the naive
whole-output solver's longest command was 51.6 s).

## Words used here
- **R1, R2**: the two commits that changed the reported line. R1 makes the value saturate at the mask (`Z`); R2,
  later (or on a side topic), changes it too, which only shows once R1 is reverted (`Y`).
- **K, F** (skip variants): K renames a function and leaves a stale import (every run raises `ImportError`); F fixes
  that import. The crash range K..F covers one culprit.
- **decoys**: semantic noise on the reported path whose lines, like the culprits', stay untouched to the head, so
  "its revert still applies cleanly" singles out nothing.
