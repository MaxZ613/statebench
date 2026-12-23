# Results

All runs: Claude Haiku 5.5, medium effort, up to 16,000 output tokens per call, development seeds only. No model has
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
