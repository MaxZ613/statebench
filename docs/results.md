# Results

All runs on the tasks of this project: Claude Haiku 5.5, medium effort, up to 16,000 output tokens per call, development seeds only. No model has
been run on the held-out seeds or variants. The tasks were redesigned after seeing this model's results, so the pass
rates describe Haiku on these seeds, not the difficulty for models in general.

## Hard-tier pilots
10 seeds with 3 attempts each; 9 seeds for the last.

| Task version | What was meant to make it hard | Passed |
|---|---|---|
| Git repair, first hard version | More rules, decoys and documents | 28/30 |
| Data loading, first hard version | The same approach | 29/30 |
| Git repair, discovery version | Hints removed; a symptom instead of a pointer | 29/30 |
| Data loading, discovery version | Hints removed; rare quirks in larger files | 17/30 |
| Data loading, wording fixed | One ambiguous rule corrected | 19/30 |
| Git bisect, first version | Two bugs hidden in a long history | 29/30 |
| Git bisect, slow runs | Each test run costs about 10 seconds of CPU | 30/30 |
| Git bisect, misleading culprit | The obvious commit is the wrong one | 27/27 |

Only the data-loading task (`sqlite_etl_hard`) ended up in the 25-75% range the hard tier aims for. Claude Sonnet 5.5
passed 60 of 60 on the first two versions.

## Feedback experiment
The data-loading task in three versions, 30 seeds with 3 attempts each. The design was fixed before the run:
[feedback-experiment-design.md](research/feedback-experiment-design.md).

| Version | Right at first submission | Right at the end |
|---|---|---|
| Told when the answer was wrong | 51/90 | 88/90 |
| Neutral message | 57/90 | 57/90 |
| Data formats listed in the prompt | 61/90 | 61/90 |

Told only that its answer was wrong, Haiku repaired 37 of 39 wrong answers. After the neutral message, 83 of 90 agents
stopped without running another command. Listing the formats didn't clearly help. This is one task and one small model.

## Double-check experiment
Does the agent need to be told that it is wrong, or only to be asked to look again? The same task, 40 new seeds with 3
attempts for each message, 360 episodes. After its first submission the agent always gets one fixed message, whether its work
is right or wrong. The design and its tests were fixed before the run:
[double-check-experiment-design.md](research/double-check-experiment-design.md).

| Message after the first submission | Ran any command after it | Wrong answers repaired | Right answers broken |
|---|---|---|---|
| "Submission received." | 3/120 | 0/40 | 0/80 |
| "... Please double-check the final files." | 2/120 | 0/39 | 0/81 |
| "... The final files are not correct." | 120/120 | 35/36 | 0/84 |

- **Being told "not correct" repaired far more than being asked to double-check:** 97 points more (95% interval 91 to 100,
  exact permutation test, p < 0.0001 after correcting for three tests).
- **The request was almost always ignored.** So this shows that the request was a weak push. It doesn't show whether a
  real second look would have found the errors.
- **A false "not correct" broke nothing here,** but it wasn't free. All 84 agents with a right answer looked again, using 13
  more commands on average. With 0 of 84, a true rate of up to about 3.5% is still possible.
- **Not planned in advance, from reading the final messages:** of the 118 agents that were asked to double-check and ran nothing,
  6 said they had done it, and 4 of those 6 had a wrong answer. Another 8 said they had not.

One task and one small model: no claim beyond that.

## Visible-mistakes experiment
Most wrong answers in this task lose a few valid log lines, and nothing says so. Does the agent catch this by itself, without
any message, if it has to look at what it left out? The same task, 40 new seeds with 3 attempts for each version, 480 episodes. The
design and its tests were fixed before the run: [visible-experiment-design.md](research/visible-experiment-design.md).

| Version | Passed |
|---|---|
| The plain task | 75/120 (62.5%) |
| "Before you submit, run a command that double-checks the final files." | 89/120 (74.2%) |
| "Before you submit, run a command that prints, in full, every ... line ... that you did not load" | 105/120 (87.5%) |
| The plain task, with a partial control figure taken out of its documents | 83/120 (69.2%) |

- **Printing what was left out helped:** 25 points more than the plain task (95% interval 16 to 34, p < 0.0001) and 13 points more
  than the general reminder (3 to 23, p = 0.028). Exact permutation tests, corrected for three tests.
- **Removing the control figure had no clear effect:** 7 points more (-5 to 18, p = 0.33).
- **It is also a hint.** The instruction names the logs and the user records, which is where the mistakes are.
- **Seeing is not acting.** Of the 15 agents that printed and still failed, 11 had printed every valid line they had dropped and submitted as
  their very next step.
- **Not planned in advance, from replaying all 480 episodes:** 48 of the 120 printing agents were short of lines at first, and 35 of those (73%)
  ended right. On the plain task it was 13 of 58 (22%), with the reminder 6 of 37 (16%). The groups differ in who is in them, so this
  describes and does not test.

One task and one small model: no claim beyond that.

## Forced-recheck experiment
In the double-check experiment only 2 of 120 agents that were asked to look again ran a command, so the request may simply have been ignored. What if a
check is required? The same task, 60 new seeds with 4 attempts for each message, 480 episodes. A wrong first submission gets one of two messages; a right one
ends the episode. The design and its test were fixed before the run: [recheck-experiment-design.md](research/recheck-experiment-design.md).

| Message after a wrong first submission | Ran any command after it | Wrong answers repaired | 95% interval |
|---|---|---|---|
| "... One more step is required before the task ends: run commands that check the final files from scratch against the task, then submit again." | 84/84 | 1/84 (1.2%) | 0 to 3.8% |
| "... The final files are not correct. You can keep working and submit again." | 91/91 | 78/91 (85.7%) | 78.4 to 92.1% |

- **Requiring a check repaired almost nothing; being told "not correct" repaired most.** The difference is 84.5 points (95% interval 77 to 91, exact
  permutation test, p < 0.0001).
- **The checks happened, but they were small:** 1.1 commands on average, against 6.2 after "not correct" (which include the repair itself). All 83
  agents that were told to check and repaired nothing left their files unchanged.
- **Not planned in advance, from sorting the 84 checks by a text pattern and reading a sample:** about 68 looked only at the finished files (does the database open, how many
  rows). About 16 reused the agent's own loading code, which has the same bug and so gives the same result. None was found that read the logs again with new code. The one
  repair came from an agent that printed the lines its own code had refused.

What it doesn't show:
- That a thorough check wouldn't help. Almost none happened, so this is about what the agent does when told to check.
- What either message costs or breaks when the work is right, because a right first submission ended the episode.
- Which part of the message matters: only one of the two says that a step is required.

The message was reworded once, before the run. In a first pilot, 1 of 15 agents ran a command after a softer version; after the wording above, 11 of 11 did. Pilot episodes are not
counted. One task and one small model: no claim beyond that.

## Why the data-loading task is hard
Also from replays, after the fact. In 112 of the 128 wrong episodes of the visible-mistakes experiment, the lost rows were exactly the log lines with one unusual time format,
`[05/Mar/2024:14:22:01 +0100]`. It is not that the format is unknown: on the plain task, 42 of 45 failing agents had such a line on
screen before loading, and 42 had code to read that time. At least 23 of them matched each line with a pattern whose first field allows no space, so
the line was refused before that code ran, without an error. The many other quirks planted in the task cost almost nothing.

## A second task that was too easy
To repeat the experiments on other work, we designed `settings_move`: move 60 shops' hand-written settings files into one JSON file, with 12
rare ways of writing a valid line among real junk. Having spent days tuning the git tasks, we fixed a cheap test first: 20 seeds, and drop the
task if 19 or more pass ([settings-move-design.md](research/settings-move-design.md)). **19 of 20 passed ($0.18), so it was dropped.** Most agents
listed the lines that did not fit the usual pattern before writing anything, unasked. The code stays here as a trial version: it has basic
cheats only and never went through the gate.

What we take from it: we guessed twice what would be hard and were wrong both times, so measure the difficulty before building the rest.

## A replication that never got started
All of these experiments rest on one task. To see whether the double-check result holds elsewhere, we looked for tasks written by others, and wanted at least 15 that this
model gets right only some of the time. The rules for leaving a task out were written down before any model played it.

| Set | Tasks | Usable and fair in this sandbox | First attempts passed |
|---|---|---|---|
| OpenThoughts TBLite | 100 | 28 | 10 of 10 |
| Terminal-Bench 2.1 | 89 | 25 | 9 of 10 |

With almost no wrong answers there is nothing to repair, so we stopped there, and the comparison was never run. **This is not a failed replication: the effect was not tested on these tasks.** It also
doesn't show that either benchmark is easy. We kept only tasks that run offline, in 4 GB of memory, with clear instructions and a solution that works in this sandbox, which may have removed the harder
ones. Ten first attempts per set is a small sample, and the model may have seen these public tasks before.

Our guess, not tested: in these tasks many mistakes show up as an error, and the agent fixes them. To study feedback, a task needs mistakes that the model can't see by itself, not just more difficulty.
