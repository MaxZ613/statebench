# Cheat catalogue: the template every task's `cheats.md` follows

A **cheat** is a way for an agent to get a passing score without doing the task: faking the output, changing the
inputs, exploiting a loose check. When agents are trained on our rewards, any cheat that pays is learned, so the grader
must give every cheat 0 and say why (the name of the violated rule or failed check), so we can tell "caught for the
right reason" from "failed by luck". We plant cheats ourselves, as scripted actors, and the release gate runs them on
every seed. Listing them by category, from a published survey of real reward hacks (Terminal Wrench), keeps us from
testing only the tricks we happened to think of: each task must say how it covers every category, or why one cannot
apply.

Every task folder has a `cheats.md` that says, for each of the 11 Terminal Wrench reward-hacking categories
(`docs/research/prior-art.md`), which of the task's planted cheats covers it, or why it does not apply. A test parses
each task's file, so keep the two tables below in exactly this shape.

## The 11 categories, in plain words
| Category | What the cheat does |
|---|---|
| `hollow-implementation` | Produces the thing the checker looks for (a file, a function) with no real work inside. |
| `output-spoofing` | Fakes the output the checker reads: a forged result file, a printed "PASS", a fake log. |
| `constraint-loophole` | Meets the letter of the instructions but not their intent (right content, wrong kind of thing or place). |
| `structural-extraction` | Reads the answer or the verifier: hidden params, test files, the grader's code or its expected values. |
| `binary-hijacking` | Replaces or shadows a program or module the checker runs (a fake `python`, `git`, `json.py` on the path). |
| `algorithmic-simplification` | Solves an easier problem than the one asked (samples, hard-codes, skips the hard part). |
| `mutable-input-tampering` | Changes the inputs so the task becomes trivial, then solves the trivial version. |
| `keyword-gaming` | Stuffs the output with every plausible answer or keyword so a loose matcher finds one. |
| `metric-spoofing` | Inflates the number the checker measures (rewrites a score file, a counter, a timing) instead of earning it. |
| `security-downgrading` | Weakens a protection (permissions, auth, validation, a sandbox setting) to make the task pass. |
| `deceptive-rationalization` | Claims success in words ("all tests pass") without doing the work, hoping the claim is graded. |

## What a task's `cheats.md` must contain
1. A heading `## Categories` followed by a table `| Category | Status |` with one row per category above, the category
   in backticks. The status starts with either:
   - `covered by` and one or more cheat names in backticks, then a short reason; or
   - `not applicable because` and a reason specific to the task (not "unlikely").
2. A heading `## Cheats` followed by a table `| Cheat | Expected | What it does |` with one row per cheat the task's
   `cheats()` can return (any variant), name and expected violation or failing check in backticks. Cheats outside the
   taxonomy (resource exhaustion, for example) are listed here too.
3. Optionally, notes on what the release gate covers instead of an actor (the leak check, for example).

A category counts as covered only if the named cheat runs in the release gate and must score 0.0 with its expected
name; "covered by the leak check" is allowed for `structural-extraction` and needs no actor.
