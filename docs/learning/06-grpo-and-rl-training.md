# 06: GRPO and training on our tasks: advantages, headroom, KL, masking, and the simpler SFT route

Stage 6 turns the tasks into something a trainer can use. Three tools came out of it: a Harbor export of the tasks
(`python -m statebench.export harbor`), an SFT export of successful attempts (`python -m statebench.export sft`) and a
read-only analysis that shows what GRPO would learn from our real runs (`python -m statebench.analysis advantages`).
This note explains the training idea behind them, and what our own numbers say about it. Every number below comes from
the six run folders in `runs/` that have scored attempts (dev seeds 0-9 and 3 attempts per seed, except Sonnet's easy-task run: 5 seeds, 1 attempt; Haiku 5.5 and Sonnet 5.5).
We ran no training: this note is about what a training run would see.

## The problem GRPO solves
Note 04 said that outcome reward is simple but noisy: one 0 or 1 arrives at the end of 30 commands. Policy-gradient
methods use that number to make the actions of good episodes more likely and the actions of bad ones less likely. The
old question is: how good is "good"? A reward of 1 is only good news if the agent usually gets 0.

The classic answer (PPO) trains a second network, a **value network** (or critic), to predict the expected reward from
each situation. The advantage of an action is then "what happened, minus what the critic expected". That costs a second
large model in memory and a lot of tuning, and the critic has to be good before it helps.

**GRPO** (group relative policy optimisation) drops the critic. For each prompt it samples a **group** of G attempts,
scores each one, and uses the group itself as the baseline:

    advantage_i = (r_i - mean(r)) / (std(r) + eps)

where `r_1 ... r_G` are the group's rewards, `mean` and `std` are over the group, and `eps` is a tiny number (our tool
uses 1e-6) so a group with no spread doesn't divide by zero. The std is the plain (population) one. Each attempt is
judged against its siblings on the same task: "better than the others I just tried" gets a positive advantage, "worse"
a negative one. All tokens of an attempt share its advantage. The group average is the critic.

## A worked example from our runs
Seed 5 of `git_repair_hard` (grader `git_repair_hard-2`, Haiku) gave rewards `[1, 0, 1]`:
mean 0.667, std 0.471. The advantages are `+0.71, -1.41, +0.71`: the two passes are pushed up a little, the one failure
is pushed down hard. They always sum to zero over a group. Seed 6 of `git_bisect_hard` (Haiku) has the same shape.

With 3 attempts and a binary reward there are only two mixed shapes:

| passes of 3 | advantage of a pass | advantage of a fail |
|---|---|---|
| 1 | +1.41 | -0.71 |
| 2 | +0.71 | -1.41 |

So the rarer outcome in a group gets the louder push. The std division is what makes it so; the "centered" variant that
our tool also prints (just `r - mean`) has the same signs with smaller sizes (+0.67 / -0.33 for one pass of three).
Real recipes use bigger groups (often 8 or more) because the mean and std of 3 samples are rough.

## Why all-pass and all-fail groups teach nothing
Take a group `[1, 1, 1]`: mean 1, std 0. Every attempt is exactly as good as the group average, so every advantage is
0, and the update from this prompt is nothing. The same holds for `[0, 0, 0]`. Our tool prints one of each:
`git_bisect_hard` seed 0 (all three passed) and `sqlite_etl_hard` seed 6 on grader `-2` (all three failed). The compute
for those 6 episodes was spent, and no learning came out of it. (A single attempt per prompt is the same: nothing to
compare with. Our single-attempt runs give no signal by construction.)

This is why a training benchmark needs **headroom**: tasks the current model solves sometimes, not always and not
never. Rough rule: a pass rate between about 25% and 75% gives mixed groups most of the time. The chance that a group
of G independent attempts is mixed, when each passes with chance p, is `1 - p^G - (1-p)^G`:

| pass rate p | G = 3 | G = 8 |
|---|---|---|
| 25% | 56% | 90% |
| 50% | 75% | 99% |
| 90% | 27% | 57% |
| 97% | 9% | 22% |

(One p for the whole task is a simplification: seeds differ in difficulty, so real numbers scatter around these.)
A task at 97% needs far bigger groups to give any signal at all, and then the signal is mostly "learn from the one
rare failure". Bigger groups cost proportionally more.

## What our data says
This is the real table (`python -m statebench.analysis advantages --runs runs`). "With signal" means the group's
rewards are not all equal. "Single" is a one-attempt group. The `mean reward` column is the pass rate, pooled over
Haiku and Sonnet runs for the same grader version.

| task | grader | groups | with signal | all-pass | all-fail | single | mean reward |
|---|---|---|---|---|---|---|---|
| git_bisect_hard | -1 | 10 | 1 (10%) | 9 | 0 | 0 | 96.7% |
| git_repair | -2 | 15 | 0 | 10 | 0 | 5 | 100.0% |
| git_repair_hard | -2 | 20 | 2 (10%) | 18 | 0 | 0 | 96.7% |
| git_repair_hard | -3 | 10 | 1 (10%) | 9 | 0 | 0 | 96.7% |
| sqlite_etl | -1 | 15 | 1 (6.7%) | 9 | 0 | 5 | 97.1% |
| sqlite_etl_hard | -1 | 20 | 1 (5%) | 19 | 0 | 0 | 98.3% |
| sqlite_etl_hard | -2 | 10 | 6 (60%) | 3 | 1 | 0 | 56.7% |
| sqlite_etl_hard | -3 | 10 | 8 (80%) | 2 | 0 | 0 | 63.3% |
| toy_sum | -1 | 15 | 0 | 10 | 0 | 5 | 100.0% |
| all | | 125 | 20 (16%) | 89 | 1 | 15 | |

Reading it:
- **Only 20 of 125 groups (16%) would produce any gradient.** 89 are all-pass, 15 are single attempts, one is
  all-fail. About five in six of the episodes we paid for would be wasted in a GRPO step.
- **The signal sits in one task**: `sqlite_etl_hard`, versions -2 and -3, where Haiku passes 57% and 63%. Everything
  else is at 96.7-100%. Sonnet passed every attempt it was given (note: on `sqlite_etl_hard-1`, `git_repair_hard-2` and the
  easy tasks; it has not been run on -2 or -3, so we don't know its pass rate there).
- **Grader versions are not comparable** (decisions, 2026-12-16): `-2` and `-3` differ because a rule in the task
  text was ambiguous, so a model reading it could fail through no fault of its own. Rewards from different versions
  must never share a group, and the tool keeps them apart. `-3` is the latest version.
- What the failures are matters. In `sqlite_etl_hard-3` all 11 failures fail `events_rows_correct` (10 also fail `answer_correct`, which follows from it): the
  agent's table is 4-9 rows short by an amount that fits one timestamp-format slip (the Apache stamp). That is a real, learnable skill, which is
  what a training signal should be made of: the failures share one cause.

For the examples of the zero-gradient and mixed shapes, `--examples 3` prints them with their advantages; `--json`
gives every group.

## The KL penalty
A policy-gradient update with only advantages has no reason to stay close to the model it started from. Pushed by a
reward the model can partly game, it can drift into odd text that scores well on the training tasks and is worse at
everything else (the drift in note 01, now inside the policy rather than the environment).

The usual guard is a **KL penalty**: add to the loss a term `beta * KL(policy || reference)`. The **reference policy** is
a frozen copy of the model before training. KL divergence measures how different the two models' token probabilities
are on the text the policy now produces: 0 if identical, growing as they split apart. Rough intuition for `beta`:
- Too small (or zero): the policy moves freely, learns fast, and may collapse into a narrow trick or forget general
  skills. Several recent recipes use none when the reward is a clean verifier, as ours is.
- Too large: the policy can't move, and training learns nothing, however good the advantages.
- Typical published values are small (the order of 0.001 to 0.05). It is tuned by watching the KL itself: it should
  grow slowly, not jump.

The penalty is a leash, not a goal. It does not replace a reward that can't be gamed (that's what the graders are for).
Most GRPO implementations also clip each update the way PPO does (the ratio of new to old probability of each token is
kept within a small band) so a single batch can't move the model far.

## Masking observation tokens
An episode transcript is a mix: the system prompt, the task text, the model's own turns (its commands), and the
tool outputs (the shell's stdout and stderr). Only the model's own turns are things the model *chose*. A loss over the
whole transcript would also train the model to predict `ls` output and error messages: that teaches nothing about
acting and spends capacity on text it will never control.

So training uses a **loss mask**: tokens the model generated count (commands, its text, the final `submit`), and the
prompt and every tool result are fed in as context but excluded from the loss. The same mask applies in SFT. Note what
this needs from the data: for GRPO, the trainer needs the model's own sampled tokens (and their probabilities)
from its own rollouts; it can't reuse our run folders for that. Those hold text transcripts (messages, tool calls,
results), not token ids, and the SFT export writes the same text with roles: `assistant` turns are the trainable ones,
`tool` turns are the ones to mask.

## The simpler route: rejection sampling and SFT
You can use the same data without a GRPO loop. **Rejection sampling** (also called best-of-n or filtered behaviour
cloning): run the model on many tasks, keep only the episodes that passed, and fine-tune on those by ordinary
supervised learning. It is "GRPO with advantage 1 for passes and nothing for failures", done in one offline step:
- no online rollouts, no reference model, no KL term, no group statistics;
- it only pulls the model toward what it already did when it succeeded, never away from what failed;
- it can be repeated (sample, filter, train, sample again), which is **expert iteration**.

`python -m statebench.export sft --runs <run folders> --out data.jsonl` does the filtering. It keeps an episode only if
it was graded (not a harness error or budget stop), has reward exactly 1.0, is in the dev or train split (held-out is
never exported, checked from both the split label and the seed number), and the agent called `submit` (reward 1.0 but
stopping without `submit` is behaviour we don't want to teach). Each kept episode is one chat-format line with the tool
calls and results paired and the tool definitions attached. (It takes run folders, not a folder of runs.)

Over all our runs: 355 episodes read, 285 kept. Skipped: 10 not graded, 30 below reward 1.0, 30 that passed but
never called `submit`, 0 held-out. Look at what the 285 are, though. 35 of them (17 + 18) come from `sqlite_etl_hard-2`
and `-3`, the only tasks where the model is still learning anything. The other 250 are episodes of tasks it already
solves, so fine-tuning on this set mostly teaches what the model already does. A good rejection-sampling set needs the
same headroom as GRPO, for the same reason: on a task the model always solves, "keep the passes" keeps everything.

## How a trainer would consume the tasks (Harbor)
`python -m statebench.export harbor --task T --seeds N --out DIR` writes one Harbor task folder per seed: the task
text, a settings file, the agent's starting machine, the reference solution, and a **separate** grading machine that
holds the hidden answer. A trainer sees each folder as a task: it runs the policy as the agent in the agent machine; at
the end, a small hook stops every process there and seals `/workspace` into one file; the grading machine checks the
seal, then grades the file with exactly our grader code and writes the reward (1 only for a full pass, else 0).
That 0/1 is what GRPO or rejection sampling would consume. Rules to keep (from `docs/architecture.md`):
- Run on Linux (or WSL2 with files on the Linux side); never `--ek auto_mounting=true`; no extra mounts under `/logs`;
  no agent machine kept alive during grading. With these the agent can't forge its reward.
- Unless the Harbor environment adds them, Harbor does not give the agent machine our step limit, per-command timeout, process cap or read-only system. A
  trainer should enforce its own step cap, or a policy can burn the whole wall-clock budget on endless commands.
- Train on **train** seeds (10,000 and up). Dev seeds are for building the tasks; we have already read their
  failures and tuned tasks on them. Held-out seeds (900,000 and up) are refused without `--final` and belong to
  evaluation only, since training on them ends their use as a measure (note 03).
- Reward from different grader versions mustn't be pooled: after any change to grading, the version in the folder's
  metadata changes, and a trainer should group on it.
- Group size matters: a trainer needs 4 or more attempts per task instance (we used 3) to get a useful chance of a
  mixed group at moderate pass rates.

## What this says about training a Haiku-sized model today
- **Would teach something:** `sqlite_etl_hard-3` (63%, 8 of 10 seeds mixed). Real headroom; the failure is a concrete
  slip with a single check. With groups of 8 it would give a signal on nearly every seed. Ten seeds is small, but the
  train range has far more.
- **Saturated, for this model:** `toy_sum`, `git_repair`, `sqlite_etl` (97-100%, plus single-attempt groups);
  `git_repair_hard-2/-3` (96.7%); `sqlite_etl_hard-1` (98.3%); `git_bisect_hard-1` (96.7%, which Haiku solves mostly
  by scanning every commit instead of bisecting). These would burn compute: the pass rate is high enough that most
  groups are all-pass.
- A stronger model would be even more saturated: Sonnet passed all 75 of its graded attempts across two runs. For a
  Sonnet-sized trainee, headroom needs harder tasks, not more of these.
- **The honest caveat:** this is one model family, mostly 3 attempts and 10 dev seeds per task. Pass rates in the 90s have wide
  intervals (note 05), so "saturated" means "no evidence of headroom", not "proved easy". A real decision to train
  would first measure the pass rate on train seeds with 8 attempts per task.

## Things to try
- Run `python -m statebench.analysis advantages --runs runs --examples 3` and find the all-fail example. Work out by
  hand why its advantages are all 0.
- By hand, give a group of 4 with one pass its advantages, using the population std. Check they sum to 0.
- Use the table above to guess the share of mixed groups for a 75% task with G = 4, then compare it with
  `1 - p^G - (1-p)^G`.
- Run `python -m statebench.export sft --runs runs/<one run> --out out.jsonl` and open the file. Which messages would
  you mask?
