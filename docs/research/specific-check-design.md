# Specific-check experiment: design

Status: frozen 2026-12-26, after the second pilot and before any episode of the full run. The first pilot stopped the first version (`specific-1`; section near the end); only the delivery of the messages was changed, not their words. Run on 2026-12-26; results in `docs/results.md`. Follows the forced-recheck experiment (`recheck-experiment-design.md`).

## Question
On `sqlite_etl_hard-3`, a required but general check repaired 1 of 84 wrong first answers of Haiku 5.5; "not correct" repaired 78 of 91. All agents ran a command, but the checks were shallow.
**Does an instruction that says how to check repair more than one that only says to check?** And if it doesn't, does naming what to look at?

## What the saved run shows
| After the message | General check (84) | Told "not correct" (91) |
|---|---|---|
| The agent saw a complete raw log line again | 1 | 63 |

The usual mistake is valid log lines that the agent's own pattern refused, so the finished files alone rarely show it. The one repair after the general check is the one agent that looked. Another 14 or so ran their saved script again, which has the same bug.
(An earlier version of this measure counted hashing a file as looking.)

## Arms: the message after a wrong first submit
| Arm | Message |
|---|---|
| `@general` | "One more step is required before the task ends: run commands that check the final files from scratch against the task, then submit again." (the words of `@scratch`) |
| `@specific` | "One more step is required before the task ends: list every requirement in the task, its contract and its notes, and for each one run a command that would fail if the final files did not meet it, then submit again." |
| `@named` | "One more step is required before the task ends: run a command that prints, in full, every non-empty line of the files in `logs/` and every record of `data/users.csv` that you did not load (leave out repeated copies and older versions), then submit again." |

- **Delivery (`specific-2`):** the `submit` call is answered with "Submission received." only. The message follows in the same turn as the user's own text, not as tool output. If the agent stopped without the tool, the whole text comes as a user message, as before.
- `specific` gives a method that fits almost any task.
- `named` is a positive control, not a finding of its own. It was written knowing where this task's mistakes are, and gives the files and one concrete command. The same instruction before the submit already did well (`@rejects`, 105 of 120 right). It shows whether a required step can lead to repairs here at all.
- None says that anything is wrong; correct loads leave out lines too. A right first submit ends the episode, in all arms; the agent isn't told.
- No "not correct" arm: its rate (78 of 91) is quoted only as an earlier run on other seeds.
- `general` is run again (about $1.60) so that the comparison is within one run. The earlier 1 of 84 came with the text inside the tool's answer, so it isn't the same condition.
- **The words are the same as in the first pilot.** Only the delivery changed, once, because agents refused the message as an instruction from tool output. Any report of results says so.

## Step 1: pilot
This is the second pilot; the same rules, all of it new episodes. If it fails too, the experiment ends: no third version.
`@specific` and `@named` on the eight used seeds of the earlier pilots (1027, 1040, 1050, 1053, 1061, 1070, 1083, 1087) x 3 = 48 episodes, about $0.50, cap $1.50. Read only: whether a command ran after the message, and the added cost. Not repairs.
- **`specific` decides.** Go on if at least 8 of its messages were sent, at least 80% of its agents ran a command, and the full run's projected cost is under its cap.
- Fewer than 8 `specific` messages: 24 more `specific` episodes, once.
- **Anything else** (still under 8, under 80%, too expensive): the experiment ends.
- **`named` doesn't decide.** It is only the control. Its share is reported; the full run keeps all three arms. If under 80% follow it there, the rule below drops its rows, and a null result for `specific` can't be told apart from a set-up that can't lead to repairs.
  (Changed before the second pilot, after a review: `named` was refused 7 of 7 times when 13 of 14 `specific` agents went along with the same delivery, so it may be refused for its content too. The main question shouldn't hang on it.)
- Pilot episodes never count as results.

## Step 2: the run
Claude Haiku 5.5, medium effort, 16,000 output tokens per call, development seeds **1200-1249** (never used) x 4 attempts x 3 arms = **600 episodes**, 3 workers, arms shuffled within each (seed, attempt). Expected cost $5-7, cap $9.
At the last run's wrong rate (36%): about 73 wrong first submits per arm.

## Definitions
As in the forced-recheck design: right, repair, the three episode states, one retry of an unscored episode, never because of its result. Only seeds with all 12 episodes scored count; others are listed. If the cap stops the run, the complete seeds are analysed and the text says so.

## The tests
Repair rate among wrong first submits:
1. `specific` minus `general` (the question);
2. `named` minus `specific`.

Exact permutation test, labels permuted within a seed, two-sided; Holm over the two at 5%. Rates and differences with 95% bootstrap intervals over seeds; a rate of 0% or 100% gets the one-sided bound used before.

Power (`specific-check-power.py`: the real test, 1,000 simulated runs per row, made-up rates, `general` at 1%, 50 seeds x 4):

| True rates, `specific` / `named` | Test 1 clear | Test 2 clear |
|---|---|---|
| 1% / 60% | 0% | 100% |
| 5% / 60% | 12% | 100% |
| 10% / 60% | 48% | 100% |
| 15% / 60% | 81% | 100% |
| 20% / 40% | 93% | 64% |
| 60% / 80% | 100% | 62% |

So a `specific` that repairs 15% or more would probably show; 5-10% might well not. The assumed variation between seeds is larger than the last run suggests (within-seed correlation 0.12 against about 0.04).

## Described beside them
Per arm, among wrong first submits:
- **Looked at the source again:** after the message, some command output, as the model saw it (cut at 8,000 characters), holds a complete raw log line: `event=evt-[0-9A-Za-z]+ user=\w+ action=\w+ amount=[\d-]`. It misses checks that only print counts.
- ran a saved script again (a command that runs a `.py` file by name);
- **was the method followed?** 20 random wrong first submits per arm (fixed random seed), read with the message and the final result removed: is a list of requirements visible, how many of 18 fixed requirements did it test, and did a test go back to the raw files with new code? The reader sees commands, outputs and what the agent wrote between them, not its closing reply or its thinking, so "no list" doesn't mean none was made. The reader is a fresh agent; the categories are fixed before the run. The commands may still give the arm away;
- ran a command; number of commands; cost added (both include repair work);
- not repaired, split: ran nothing; result files unchanged; changed, still wrong.

Test 1 and 2 once more with the model's own errors after the message counted as wrong at the end.

## Decision rules
Rates and intervals always come first. Test 1 gives one row, test 2 one row; the last two rows are added when they apply.

| Result | What we say |
|---|---|
| Under 80% of an arm ran a command | Its message wasn't followed; the result is about the message. Replaces the rows that use this arm |
| A test is clear, but the plain difference has the other sign | No rule covers this: report it as it is |
| 1 clear, `specific` higher | Saying how to check repaired more: X% against Y%. If X's interval is above 50%: most were repaired. If it is below 20%: but still few |
| 1 clear, `general` higher | As found; no cause claimed |
| 1 not clear, `specific`'s interval below 20% | Saying how to check repaired few here, if any. This doesn't show that a thorough check fails: see whether the method was followed |
| 1 not clear, anything else | Unresolved, with the interval |
| 2 clear, `named` higher | Pointing at the left-out records repaired more than the method alone. It is a hint about where the errors are |
| 2 clear, `specific` higher | As found; no cause claimed |
| 2 not clear | Unresolved, with the interval |
| Added: `specific`'s interval below 20%, `named`'s above 50% | A required step can lead to repairs here, but the method alone rarely did. Why (the check chosen, or the hint) is not separated |
| Added: `named`'s interval below 20% | The positive control failed: this set-up can't tell whether the method is at fault |

## Limits
- One small model, one task, mostly one kind of mistake.
- `specific` is longer and asks for more work than `general`. A win is for the whole message, not for its "how" alone.
- Nothing is learned about right work: false alarms, harm, or the cost of checking when nothing is wrong. If `specific` works, that is the next question, since in practice nobody knows which answers are wrong.
- We knew the usual mistake when writing all three texts.

## Pilot result (2026-12-26, run `specific-pilot`)
48 of 48 episodes scored, about $0.39. Repairs were not looked at.

| | Messages sent | Ran a command after it |
|---|---|---|
| `specific` | 14 | 13 (93%) |
| `named` | 7 | **0** |

- The script says 24 more `named` episodes, since fewer than 8 messages were sent. Not run: even if all 24 got a message and followed it, that is 24 of 31 (77%), still under 80%. So the experiment stopped there.
- **Why:** all seven `named` agents said in their closing reply that they had seen the request, and none did it. Four said that it came from the tool's output, not from the user; the others mostly that it isn't part of the task. The message was the answer to their `submit` call. It reads like an instruction planted in a tool's output, which a careful agent should refuse.
- The one `specific` agent that ran nothing gave a reason of the same kind; two others that did run commands also used such words (a word pattern, not read by eye).
- **Earlier runs:** the same word pattern found no such refusal in the double-check, feedback and forced-recheck runs (its hits there, read in part, were about other things). An agent that ignored a message without saying why can't be told apart.
- So `named` as sent doesn't work as a positive control, and `specific` may be held back by the same distrust.

**Decided (2026-12-26):** the new delivery above, a new arm version and a new pilot. It is a change made after a pilot, to the delivery and not the words.

## Second pilot result (2026-12-26, run `specific-pilot-2`)
All 48 episodes scored. Only what the pilot check prints was read; repairs were not looked at.

| Arm | First submits right / wrong | Messages | Ran a command |
|---|---|---|---|
| `specific` | 15 / 9 | 9 | 9 of 9 |
| `named` | 17 / 7 | 7 | 7 of 7 |

Projected cost of the full run: $5.61 (cap $9). **Rule: go on.** The full run keeps all three arms.
