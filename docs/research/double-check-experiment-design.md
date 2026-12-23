# Double-check experiment: design

Status: **frozen on 2026-12-23, before the build and before any run.** Run the same day; results in `docs/results.md`.
After the paid run starts nothing here changes. A change before it gets its own commit and a dated line at the end.

## Question
On `sqlite_etl_hard-3`, when Haiku has submitted wrong work, does "the final files are not correct" repair more than
"please double-check"? Does either beat a neutral line? How often does a false "not correct" break right work?

## Arms
Same prompt, data, grader and limits everywhere. The first submit is graded silently. The message is then **always** sent,
whatever the grade, and the second submit always ends the episode. Requests are identical up to the message.

| Arm | Name | Message |
|---|---|---|
| N | `@received` | "Submission received. You can keep working and submit again." |
| K | `@check` | "Submission received. Please double-check the final files. You can keep working and submit again." |
| F | `@wrong` | "Submission received. The final files are not correct. You can keep working and submit again." |

F's results on wrong work (a true message) and right work (a false one) are always reported apart.

## Run
Claude Haiku 5.5, medium effort, 16,000 output tokens per call, development seeds **1050-1089** x 3 attempts x 3 arms =
360 episodes, 3 workers, cap $7, arms shuffled within each (seed, attempt). First a smoke run on seed 1000, every arm once.

## Definitions
- **Right:** reward 1.0. **Repair:** wrong at the first submit, right at the end. **Break:** right at the first, not at the end.
- The final state is graded even without a second submit. A stop without the tool counts as a first submit.
- **Kept seeds:** only seeds with all 9 episodes scored; others are listed with the reason. An unscored episode is retried
  once, never because of its result.
- **No message:** an episode that ended before the message was sent (a limit before or at the first submit, a dead
  container) is left out of every rate and test, and counted per arm. Its seed stays.
- A limit after the message counts as the final state, right or wrong as graded.

## Primary tests
1. Repair rate among wrong first submits, F minus K. 2. The same, K minus N. 3. Break rate among right first submits, F minus N.

Each compares two arms by permuting their labels among the episodes of the same seed **and** the same first result. Group sizes may differ.
- Statistic: the first arm's event count minus its expected count under the permutation (the sum over seeds of its group
  size times the seed's event rate over both arms). Two-sided: as far from 0 or further. A seed with only one of the two
  arms in that group adds nothing to the test but still counts in the rates.
- The p-value is **exact** (each seed's count is hypergeometric; the seeds are convolved), in whole numbers or fractions, so ties
  count exactly. No random numbers.
- With no seed that can add anything, p = 1 and the text says so.
- Holm over the three at 5%. **"Significant"** below also needs the expected direction (above 0), in both the
  statistic and the plain difference of rates. Significant in the other direction, or with the two signs disagreeing,
  is reported as "no rule covers this".

## Estimates
Rates and their differences are pooled over episodes, with 95% percentile bootstrap intervals over seeds (10,000 resamples, fixed
random seed, resamples with a 0 denominator left out and counted). A rate of 0% or 100% gets a one-sided 95% bound instead,
treating episodes as independent, and says so (for 0 of n: 1 - 0.05^(1/n)).

## Always beside test 1
The share of each arm that ran any command after the message, for wrong and right first submits apart.

## Secondary (described, not tested)
- Break rate of K, and K minus N. Repair rate of F minus N.
- Right first submits after the message, per arm: no command; commands but files untouched; files touched. "Untouched" means the
  exported archive has the same hash at both grades. A different hash only means something was touched.
- Repair rate among those that ran a command (who looks again isn't random).
- Commands and cost added after the message. First-submit pass rate per arm (should agree).
- Tests 1-3 once more with the model's own errors after a first submit counted as wrong at the end: an episode's first such
  recorded error counts, even if a retry was scored later. The text gives how many there were per arm.

## Decision rules
Every row that applies is reported.

| Result | What we say |
|---|---|
| 1 significant | Being told it is wrong repaired more than this request to double-check. If most K agents (over half, wrong first submits) ran nothing, the request was a weaker push; it does not show that information was needed |
| 2 significant | A request to check helps by itself |
| 2 significant, 1 not, interval of F minus K inside +/-20 points | The two are close: mostly a push to look again |
| 2 significant, 1 not, interval wider | A push helps; whether being told adds more is unresolved |
| 1 and 2 not significant | Unresolved |
| 2 not significant | Whether a request to check helps by itself is unresolved |
| 3 significant | On this strictly graded task, agents told "not correct" about right work broke it in X% of cases, against Y% after the neutral line (difference with its interval) |
| 3 not significant | No damage shown; give the interval, never "safe" |
| a test significant in the other direction | No rule covers this: report it as it is |

One task, one small model: no claim beyond that. Power is low except for large differences (test 1, 95% against 70%: 61%; test 2,
20% against 0: 63%; test 3, 10% against 0: 45%).

## Changes since the freeze
2026-12-23, after the code review and before any run or data:
- Test 3's sentence credited every break to the false message. It now gives both rates and the difference.
- Added the row for test 2 not significant, a likely outcome that no row covered when test 1 is significant.
- The model-error check now also counts errors whose retry was scored; otherwise the planned retry would empty it.
