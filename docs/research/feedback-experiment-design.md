# Feedback experiment: design (version 2, after two audits, 2026-12-21)

Status: run on 2026-12-21/22; results in `docs/results.md`. Everything here is fixed once the paid run starts; the messages, quirks text, seeds and
analysis script are committed first.

## Questions
1. On this task, when a submission is wrong, does one bit saying so lead Haiku to fix it, more than a neutral
   invitation to continue?
2. Separately, does telling the agent which forms can occur in the data remove most failures?

Not asked: whether feedback helps agents in general (known), how much of the difficulty each cause "explains" (the
effects don't add up and the doses differ), or whether this explains the gap between the git and data-loading tasks.

## Arms (`sqlite_etl_hard-3`; same data, grader and limits everywhere)
| Arm | Prompt | At the first submit | Episodes |
|---|---|---|---|
| B, verdict | today's | graded silently. Correct: the episode ends. Wrong: the verdict message, and the agent goes on | 30 x 3 |
| C, neutral | today's | graded silently. Always the neutral message, and the agent goes on | 30 x 3 |
| D, forms listed | today's + the list of forms | the episode ends, as today | 30 x 3 |
| A, baseline | today's | read from the first submits of B and C, which are identical up to then | none extra |

- **Verdict message (B):** "Submission checked: the final files are not correct. You can keep working and submit again."
- **Neutral message (C):** "Submission received. This message does not say whether the final files are correct. You can
  keep working and submit again."
- The second submit always ends the episode. An agent that stops without submitting counts as submitting. An episode
  that hits a limit before its first submit has one state, used as both first and final.
- System text, tools and tool descriptions are today's in every arm. Nothing announces the second chance.
- "Correct" is reward 1.0, violations included. A failure of our grader makes the episode unscored; the agent sees nothing.
- **List of forms (D):** in the prompt, never in `docs/`. Conditional wording, true on every seed: "can occur, not every
  file has every one". The contract and notes still decide which records are valid.

## Runs
- Claude Haiku 5.5, medium effort, 16,000 output tokens per call, as in the pilots.
- Development seeds **1020-1049** (variants 8/8/7/7). No model has seen them. 3 attempts per arm: 270 episodes.
- Order: by seed, then attempt, with the arm order shuffled by a fixed random seed.
- About $3 and 1.5 hours at 3 workers (estimates); cap $6. First, a smoke run of 1 seed outside the set, all arms.

## Primary tests
Two-sided permutation of arm labels within each seed, 10,000 permutations, Holm-corrected over the two at 5%.
1. **Verdict against neutral:** change from first to final result, B minus C.
2. **Forms listed against baseline:** pass rate of D minus the pooled first submits of B and C.

## Secondary, with 95% intervals (bootstrap over seeds)
- Repair rate: of wrong first submits, the share right at the end, B and C.
- Share of right first submits that C then breaks.
- First-submit pass rate of B against C. They should agree; a large gap means bad luck or a bug.
- Repair rate, B minus C. Test 1 also counts right work that only C can break, so this decides what test 1 may be
  called (see the rules).
- C's change from first to final. No claim that C "equals" the baseline: 90 episodes per arm can't support it.

## Expected in advance
- B above C is likely: told it is wrong, an independent redo alone would repair about 46-73% of failures (from the
  pilots' pass@2). So the size matters, and a **low** repair rate is the informative surprise.
- D near the ceiling is likely: the list names the timestamp form behind 9 of the 11 failures in the last pilot, which the
  agent had usually already printed. D tests being told explicitly, not discovery.

## Decision rules
| Result | What the writeup says |
|---|---|
| Test 1 significant, but the interval of the repair-rate difference reaches 0 | Not shown: the effect may be work that C broke |
| Otherwise, test 1 significant, B repairs at least 50% | Told it was wrong, it usually fixed it. The explanation is supported on this task |
| Otherwise, test 1 significant, B repairs under 50% | Feedback helps, but "keeps going until it is right" is too strong. Reword it |
| Test 1 not significant, interval excludes +15 points | The feedback explanation fails here. Say so in the lead |
| Test 1 not significant, interval includes +15 points | Inconclusive |
| C's own change has an interval above 0 | A second look helps by itself. Report it beside B |
| D significant and at least 85% | Listing the forms removes most failures too. Not ranked against B |
| D not significant | The "method isn't spelled out" explanation is unsupported |

Any other pattern is reported as it is, without a new rule. One task and one small model: no claim beyond that.

## Power (audit's simulation, about +/- 4 points)
B repairs 60%: 96-98%. 40%: 68-69%. 30%: 41%. D at 90% against 62%: 99%; at 80%: 77-87%.

## Procedure
- An unscored episode is retried once, never because of its result. If the budget stops the run, only seeds complete in
  every arm are analysed. Limit endings count as failures when the state is wrong.
- **Sensitivity line:** B and C episodes play a second leg, so they have more chances to end in a model error (invalid
  tool calls, a refusal). Those stay unscored in the primary test; the script also prints test 1 with them counted as
  wrong, and the unscored count per arm. If the two versions disagree, the writeup says so.
- No looking at results to decide on more seeds.
- Failures: replay the recorded commands in a fresh container and compare the tables with the generator, used only where
  the replay reproduces the recorded grade; otherwise read the agent's code. Arm hidden while reading. Descriptive only.

## What the audits changed
Five arms became three; the `check` tool became the first submit (agents could ignore a tool, and its description
changed behaviour before any feedback); the "files exist" placebo went (false reassurance); the interaction arm went (no
room under the ceiling); the git part went (its script also holds evidence the task needs); the forms text became
conditional (a flat list would be false on some seeds).
