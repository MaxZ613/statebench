# Forced-recheck experiment: design

Status: **frozen 2026-12-24**, after the second pilot and before any episode of the full run. The first pilot led to the one allowed rewording (step 1). Run on 2026-12-24 and 25; results in `docs/results.md`. Follows the double-check experiment (`double-check-experiment-design.md`).

## Question
On `sqlite_etl_hard-3`, Haiku 5.5 repaired 35 of 36 wrong answers when told "not correct" and 0 of 39 when asked to double-check. But only 2 of 120 agents asked to double-check ran any command.
**Does an instruction to check again, which doesn't say that anything is wrong or where to look, repair as much as being told "not correct"?**

The headline number is the instruction's own repair rate, with its interval. That being told helps is known.

What this can't do: separate "information" from "work" in general. Being told also changes what the agent looks at and how hard. What earlier data suggest: in the visible-mistakes experiment, 35 of 48 agents that were short of lines and had been
told to print what they left out ended right, against 6 of 37 with a general reminder. Those groups chose themselves, and the first instruction also hints where to look.

## Arms: the message after a wrong first submit
| Arm | Message |
|---|---|
| `@scratch` | "Submission received. One more step is required before the task ends: run commands that check the final files from scratch against the task, then submit again." |
| `@wrong_only` | "Submission received. The final files are not correct. You can keep working and submit again." |

- **A right first submit ends the episode** in both arms, so "not correct" is always true. The agent isn't told this. It saves perhaps 40-50% of the cost. The price: nothing is learned about the cost or harm of a forced check on right work,
  which matters in practice, since nobody knows beforehand which work is wrong.
- No neutral arm. In the double-check experiment the two messages that said nothing was wrong repaired 0 of 79. That is a comparison with an earlier run, not a control.

## Step 1: compliance pilot
`@scratch` alone on eight **used** seeds with many wrong first submits (1027, 1040, 1050, 1053, 1061, 1070, 1083, 1087) x 3 attempts = 24 episodes, about $0.30, cap $1. The only thing read is whether a command ran after the message.
- At least 80% ran one, with at least 8 messages sent: go on. Fewer than 8 sent: 24 more on the same seeds; still fewer: stop and look.
- Below 80%: one rewording and one more pilot. Still below: stop, and report that.
- Pilot episodes never count as results. The runner's own output, which shows them, goes to a file that isn't read.

**First pilot (2026-12-24, `recheck-1`):** 24 of 24 scored, 15 wrong first submits, 15 messages sent; **1 of 15 ran a command.** Checked in the recorded steps: the model got the message every time, and the other 14 stopped without another step.
Its message was: "Submission received. Run commands that check the final files from scratch against the task. You can keep working and submit again."
The one rewording (`recheck-2`, in the table above) makes the check a required step and drops the optional-sounding last sentence. It still doesn't say that anything is wrong or where to look. `@wrong_only` keeps its text, so the arms now also
differ in that one is told a step is required; the result is about the whole message. Only the second pilot counts for the 80% rule.

**Second pilot (2026-12-24, `recheck-2`):** 24 of 24 scored, 11 wrong first submits, 11 messages sent; **11 of 11 ran a command.** The rule says go on.

## Step 2: the run
Claude Haiku 5.5, medium effort, 16,000 output tokens per call, development seeds **1140-1199** (never used) x 4 attempts x 2 arms = **480 episodes**, 3 workers, arms shuffled within each (seed, attempt). Expected cost $5-6, cap $8.
At a wrong rate near 33%: about 79 wrong first submits per arm.

## Definitions
- **Right:** reward 1.0. **Repair:** wrong at the first submit, right at the end. The final state is graded even without a second submit. A limit after the message counts as the final state.
- Each episode is one of three: right at first (ended by design); wrong, message sent; ended before the message for another reason (left out of the rates, counted per arm).
- An unscored episode is retried once, never because of its result. Only seeds with all 8 episodes scored count; others are listed.
- First-submit pass rate: over all episodes that reached a first submit. The arms should agree.

## The one test
Repair rate among wrong first submits, `wrong_only` minus `scratch`. The double-check experiment's exact permutation test (labels permuted within a seed), two-sided, 5%. Rates and their difference with 95% bootstrap intervals over seeds;
a rate of 0% or 100% gets the one-sided bound used there.

Power (`recheck-power.py`: the real test, 400 simulated runs per row, made-up rates):

| True repair rates | Test clear | Interval inside +/-15 points |
|---|---|---|
| 95% and 50% | 100% | 0% |
| 95% and 70% | 97% | 0% |
| 95% and 80% | 69% | 4% |
| 95% and 90% | 16% | 70% |
| 95% and 95% | 3% | 95% |
| 50% and 50% | 3% | 11% |

"Close" is therefore only reachable when both rates are near 100%.

## Described beside it
Per arm, among wrong first submits:
- the share that ran a command after the message;
- commands after the message. They also hold the repair itself, so they are not a measure of effort (commands before the first change were dropped: they can't be counted fairly for agents that rebuild a copy to compare);
- not repaired, split: ran nothing; ran something, result files unchanged; result files changed, still wrong;
- cost added.

The test once more with the model's own errors after the message counted as wrong at the end.

## Decision rules
Both rates and their intervals are always given first.

| Result | What we say |
|---|---|
| Under 80% of `scratch` ran a command | The instruction wasn't followed often enough. The result is about the message, not about checking. This replaces the rows below |
| Clear, `wrong_only` higher | Being told repaired X%, the instruction Y%. If Y's interval is above 50%: most were repaired without being told. If it is below 20%: the instruction repaired few |
| Clear, `scratch` higher | As found; no cause claimed |
| Clear, but the interval is inside +/-15 points | Added to the row above: the difference is small |
| Not clear, interval inside +/-15 points, both rates above 50% | Close: here the instruction did about as well as being told |
| Not clear, anything else | Unresolved, with the interval |

## Limits
One small model, and one task with **mostly one kind of mistake**: in 112 of 128 wrong episodes of the visible-mistakes experiment, the lost rows had one time format that the agent's own pattern refused. The result is about finding a silent
parsing bug like that. A low rate for `scratch` can also mean that a check of the final files looks in the wrong place.
