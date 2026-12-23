# 03: Generalisation: seeds, held-out variants and distribution shift

Stage 3 built the first real task: `git_repair`. An agent gets a small git repository with something wrong in its
history and has to fix it without rewriting history. There are three kinds of repair you can train on: undo a bad
commit (`revert`), copy one fix onto another branch (`cherry_pick`), and merge two branches with a stated conflict rule
(`merge_conflict`). A fourth kind is kept back for evaluation only: undo two bad commits where one undo conflicts
(`revert_overlap`). This note is about why the task is built that way: how to tell an agent that learned the skill
from one that memorised the training set.

## Overfitting to an environment
In supervised learning, **overfitting** means doing well on the training examples and badly on new ones. RL has the
same problem, and it's worse, because the agent sees the same environment over and over. A policy trained on one
fixed repository can learn "type these five commands" and score 1.0 every time without understanding git at all.

The fix is to make every episode a little different, so the only thing that works on all of them is the actual skill.
statebench does that at two levels.

## Seeds vary the surface
Each episode starts from a **seed**, a number. The generator turns it into a repository with different file names,
keys, values, commit messages, commit ids and history lengths. Same seed, same bytes (note 02); different seed, a
different repository.

Seeds are split into ranges that never mix:

| Split | Seeds | Used for |
|---|---|---|
| dev | 0–9,999 | building and debugging tasks, graders and prompts |
| train | 10,000–899,999 | training runs |
| heldout | 900,000–999,999 | final evaluation only |

Different seeds give different **surface** details. But a policy can still pick up a shortcut that happens to work on
most surfaces. The builder found one: "copy the old file contents back" looks like a correct undo when nothing else
touched those files later. So the generator now forces a later change to the same file on *every* seed. The
shortcut fails on every seed, so the agent has no reason to learn it.

## Variants vary the structure
A **variant** is a different kind of problem, not just different names. Which variant a seed gets comes from a hash of
the task name and the seed, so it's stable and can't be chosen.

The held-out variant, `revert_overlap`, only appears on held-out seeds. It combines two skills that are trained
separately: undoing (from `revert`) and resolving a conflict by a stated rule (from `merge_conflict`). An agent that
memorised "run `git revert <id>`" fails it: it either undoes only one commit (the `one_revert_only` near-miss) or
resolves the conflict the wrong way (`took_theirs`). So a held-out score measures **generalisation**: can the agent put
known skills together in a new way?

## Distribution shift
**Distribution shift** means the problems at test time come from a different mix than the training ones. Real use is
always shifted: users bring repositories nobody generated. A held-out variant is a small, controlled shift. If the
held-out score is close to the dev and train scores, the policy learned something that carries over. A big gap means
it learned the training mix.

Two rules keep that measurement honest:
- **Held-out seeds and the held-out variant are never used to build or tune** tasks, prompts or graders. If you
  tweaked the prompt until held-out scores looked good, the held-out set would become just more training data, and the
  number would mean nothing. This is the RL version of "don't test on your training set".
- The release gate reports held-out results as **totals only**, so nobody is tempted to fix one held-out seed.

One grey area came up this stage. To ship a held-out variant you have to check that its grader works: that the
correct solution scores 1.0 and every cheat scores 0. The builder did that by forcing *dev* seeds into the held-out
variant. That is a pass/fail check on the grader, not tuning on agent results, so the plan allows it. You have the
final say on this one.

## Generalisation of cheats, too
Generalisation cuts both ways. A trained agent doesn't only find the intended skill; it also finds any shortcut that
works across seeds. This stage had a clear example. Every planted cheat scored 0 and the gate was green. Then the
builder's own reviewer found a new combination: throw the history away, rebuild it with the right files, then merge
the old tip back in with git's "keep my side" strategy. The old commits were still "in the history", so the
"history kept" check passed, and it scored 1.0. That's exactly what an RL policy would stumble into after enough
attempts.

The lessons:
- **More seeds of the same cheats prove less than one new cheat.** The validation matrix is only as good as its
  attack list. That's why each stage gets fresh adversarial reviewers, and why every hole found becomes a planted
  cheat (`ours_merge_back` is now one).
- **Grade what really happened, not what a tool reports.** Two cheats (`replace_ref`, `forged_commit_graph`) make
  plain `git log` show a fake history. The grader never asks git about history. It recomputes history from objects it
  verified itself, so a fake view earns nothing.
- **Don't punish honest variety.** The second review found the opposite problem: an honest agent that undid the
  commit on a side branch and merged it in got the *cheat* label. A grader that's too narrow teaches the agent "never
  do that legitimate thing" and adds noise to the reward. Now that path fails one ordinary check, the prompt says
  plainly what is wanted, and the cheat label is kept for real history rewrites.

## Binary reward pushes toward exactness
Near-misses are attempts that are almost right: wrong author name, one stray file, merge parents in the wrong order.
They all score 0. With binary reward, "almost" is worth nothing. That's harsh, but it tells the agent to read the
instructions exactly. The cost is a sparse signal: early in training most episodes score 0, so little is learned. Note
06 (GRPO) shows how comparing several attempts at the same task gets some signal out of that anyway.

## Things to try
- Count which variant each dev seed gets: `python -m statebench.gate --task git_repair --runner docker --first 16
  --seeds 4` draws all three dev variants. Seeds 0–11 never draw `revert`, which is why the gate docs say to pick a
  range with `--first`.
- Read `src/statebench/tasks/git_repair/cheats.md`: 14 cheats, each with the reason it scores 0 (eight of
  them end with exactly the right files on disk). Pick one and ask
  yourself which check would miss it if you deleted one line of the grader.
- Question for Stage 4 (SQLite log ETL): a database task has no history to protect, only a final state. What would a
  shortcut look like there, and how would you make sure a held-out variant can't be passed by memorising the dev ones?
