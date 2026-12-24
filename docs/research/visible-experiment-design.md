# Visible-mistakes experiment: design

Status: **frozen on 2026-12-23, after a fresh audit and before the build and any run.** After the paid run starts nothing here changes
except this line. Run on 2026-12-23; results in `docs/results.md`. A change before it gets its own commit and a dated line at the end.

## Question
In the data-loading task most wrong answers lose a few valid log lines, and nothing says so. Does Haiku catch this by itself if it
must look at the lines it left out? Is that better than a general request to double-check? And does a check that wrongly looks
fine (the contract's control figure) make things worse?

## Arms
Same data, grader and limits everywhere. One submit, no message. C's and R's sentence is added after the task text (the harness's
line about limits still follows it, as in every arm).

| Arm | Name | Change |
|---|---|---|
| A | `@today` | none |
| C | `@recheck` | "Before you submit, run a command that double-checks the final files." |
| R | `@rejects` | "Before you submit, run a command that prints, in full, every non-empty line of the files in `logs/` and every record of `data/users.csv` that you did not load (leave out repeated copies and older versions)." |
| Z | `@no_figure` | the contract's "Control figure" section is removed; the prompt is A's |

- C and R both ask for a command before submitting. R also says what to look at. Neither says that anything is wrong.
- C is mostly a reminder: in 112 of 120 earlier episodes (`@received`, approximate) the last command before the submit already read the
  final files. So R minus C compares R with an ordinary check, not with no check.
- R isn't the first sight of such lines either: 84 of those 120 agents had printed all three kinds named under "Ran it" at some point, mostly before loading.
- The control figure counts only lines that no quirk touches, so it can also match a wrong load. Z's contract is swapped before the
  protected files are hashed, and the validation matrix is run again on it.
- A correct load leaves out 9-19 log lines, 703-1,401 characters, and 4 user records (seeds 0-19), far below the 8,000-character output limit.

## Run
Claude Haiku 5.5, medium effort, 16,000 output tokens per call, development seeds **1100-1139** x 3 attempts x 4 arms = 480
episodes, 3 workers, cap $8, arms shuffled within each (seed, attempt). First a smoke run on seed 1000, every arm once.

## Definitions
- **Pass:** reward 1.0 for the final state, also when the agent stopped or hit a limit without submitting.
- **Kept seeds:** only seeds with all 12 episodes scored; others are listed with the reason. An unscored episode is retried once, never
  because of its result.

## Primary tests
Pass rates: 1. R minus A. 2. R minus C. 3. Z minus A.

Each permutes the two arms' labels within a seed, with an **exact** two-sided p (each seed's count is hypergeometric; the seeds are convolved; whole
numbers or fractions, no random numbers). Holm over the three at 5%. Each test has one of three results: **higher** (significant, first arm higher), **lower**
(significant, first arm lower), or **not** (not significant).

## Estimates
Pass rate per arm and the three differences, plus C minus A, with 95% percentile bootstrap intervals over seeds (10,000 resamples, fixed random
seed). A rate of 0% or 100% gets a one-sided 95% bound that treats episodes as independent, and says so.

## Secondary (described, not tested)
- C minus A.
- **Ran it**, per arm: one command, at or after the first that names `events.db`, whose output as the model saw it holds all three:
  an action that is never valid (`action=signup`, `payout` or `transfer`), a decimal amount, and extra text after the amount. The left-out lines
  hold all three on seeds 0-19. Base rate: 13 of 120 `@received` episodes. A rough sign, not proof that the list was complete.
- **Final look**, per arm: the last command before the end names `events.db` or `answer.tsv`.
- Failed checks among failures, per arm. Commands and cost per episode, per arm.
- After the run, by replaying the recorded commands (as `feedback-experiment-replay.py` did) and outside the fixed script: how many
  R agents that ended wrong had printed a valid line they were missing. That separates "not shown" from "shown and not acted on".

## Decision rules
Every row that applies is reported.

| Result | What we say |
|---|---|
| 1 higher, 2 higher | On this task, having to look at what was left out helped, and more than this general reminder |
| 1 higher, 2 not | The instruction helped; whether it beats a general reminder is unresolved |
| 1 not, 2 higher | R beat the reminder but not clearly today's prompt: unresolved, give C minus A |
| 1 not, 2 not | No clear gain from having to look; give the intervals |
| 1 lower or 2 lower | No rule covers this: report it as it is |
| 3 higher | Removing the control figure raised the pass rate; why is not tested |
| 3 lower | Removing the control figure lowered the pass rate; why is not tested |
| 3 not | No clear effect of the figure; give the interval |
| a test that is "not", with the upper end of its interval below +15 points | Name the test: a gain of 15 points or more is not supported by these data |

The intervals are not adjusted for three tests, so one can leave out 0 while its test is "not". The text says so when it happens.

One task, one small model: no claim beyond that. R names log lines and user records, which is where the errors are, so it is also a
hint about where to look; a win for R is about this instruction, not about visibility in general.

**Power** (`visible-experiment-power.py`; from a base of 67%, close to the 245 of 360 first submits that were right in experiment 1), as Holm's strictest
to loosest level: to 75%, 13-23%; to 80%, 40-58%; to 85%, 78-89%; to 90%, 97-99%. The first row needs two tests at once: with C equal to A, about
24-36% for R at 80% and 64-75% at 85%; with C at 75%, 31-42% for R at 85% (a second simulation). Seeds differ a little (intraclass
correlation about 0.065), which barely changes this. Only large differences can be settled.

## Why these arms (changes from the plan of 2026-12-22)
- **Totals arm dropped.** Correct row counts nearly give the answer away, so a win was expected and taught little.
- **R's wording names its files.** "Every user record" could also have meant the backup export, whose 9-25 KB would push the log lines
  out of view (found by the audit).
- **`@recheck` added.** After experiment 1 (118 of 120 agents ran nothing after a request to double-check), R needs a comparison
  that asks for a check without saying what to look at. Otherwise a win for R could just be the effect of asking.

## Related work read for this design
Chen and Arifuzzaman, "Dual-Axis Benchmark and Preventive Scaffold" (DiscRun-Bench, ICMLA 2026,
[PDF](https://arifuzzaman.faculty.unlv.edu/paper/icmla26-llm.pdf); read on screen, all pages but a few lines): on ten data-preparation task families, a
plan-run-verify-resolve loop around Claude Haiku 4.5 raised its mean score from 0.71 to 0.90 and the share of hazards it reported from 0.74 to 0.90 (3 seeds per
cell). The authors credit the planning step and more tolerant submission handling; the check-and-retry step gave about 6% of the
gain. Their check reads the answer and its format; they name checks run on the produced data as future work. R is a small version of that, as one
sentence instead of a loop. So "asking helps" is not new; the comparison of R with C and the misleading figure are what this adds, as far as a
short search shows.
