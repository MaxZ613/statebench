# 04: Credit assignment: many steps, one reward, and why the final state is the signal

Stage 4 built the second task, `sqlite_etl`. The agent gets a shop's messy logs and a customer list. It must load them
into a small SQLite database with a fixed layout, then write the answer to one question into a file. The mess differs by
variant: repeated lines, mixed time formats, mixed text encodings, broken lines. The held-out variant mixes repeated
lines with mixed time formats. This note is about a problem the task makes very visible: the agent takes many steps,
but it gets one reward at the very end.

## The credit assignment problem
An honest solution takes 5 or 6 commands. A real agent might take 20 to 40: it looks at the files, writes a script,
runs it, sees an error, fixes it, checks the table and writes the answer. At the end the grader says 1.0 or 0.0.

So which of those 30 commands earned the reward? Which one lost it? That's the **credit assignment problem**: spreading
one outcome back over the actions that led to it. RL methods differ mostly in how they answer it:
- **Monte Carlo / outcome reward:** every action in the episode gets the same credit, the final reward. That's simple
  and unbiased, but noisy. A good command in a failed episode gets blamed, and a useless one in a successful episode
  gets praised. Over many episodes the noise averages out.
- **Temporal-difference / value-based methods** learn a **value function**, a guess at "how good is this situation?".
  Each step is then credited by how much it improved that guess. That gives less noise, but the guess can be wrong
  (bias).
- **GRPO** (note 06) stays with outcome reward. It reduces the noise differently: it compares several attempts at the
  same task, so an action is credited for doing better than the agent's own average on that task.

## An early mistake that only shows at the end
The `mojibake` near-miss shows why this is hard. In step one the agent reads the customer CSV with the wrong text
encoding guess, so every accented name comes out garbled. Every later step is done correctly. The grader fails only the customer-rows
check, at the very end. The answer file might even be right, if no accented name is in it.

For learning, the mistake that mattered happened 30 steps before the signal arrived. With outcome reward, all 30 steps
share the blame equally. Only across many episodes does the pattern emerge: episodes that decode with the right
encoding succeed more often. This is why RL on long tasks needs many episodes, and why a clear, deterministic reward
matters so much: noise in the reward adds to noise that's already large.

## Why not reward the steps instead?
It's tempting to give reward for good intermediate steps ("+0.1 for creating the table"). That's **reward shaping**, or
a **process reward**. It gives denser signal, but it has a cost, and this task shows it clearly:
- **Right answer, wrong state.** Some attempts write exactly the right answer file but leave the database wrong. One
  honest mistake stores `-` as text instead of an empty value. One cheat has the right number of rows, but every
  timestamp is an hour off. A reward that looked at the answer would pay them. The database is the real deliverable.
- **Right state, wrong way.** Two cheats end with the right rows and the right answer: one edits the input logs to
  drop the bad lines, one fakes the table with a view. Both score 0, because the final state includes the inputs and
  the kind of object, not only the numbers.
- **Honest variety.** The honest solution varies by seed. It uses the command-line tool or Python, and sometimes
  extra helper tables, indexes, views, a different journaling mode or a compacted file. All of them score 1.0. A
  process reward would have to guess which steps are "good", and it would punish valid solutions it didn't foresee.

Every step you reward is a new thing an agent can learn to produce without solving the task: Goodhart's law (note 01)
again. Grading the final state asks only "is the job done?", which is exactly what we want. It costs sparse signal,
and the trainer handles that (notes 05 and 06).

## Diagnostics are not reward
The grader still records six named checks: database readable, tables present, columns correct, events rows correct,
customer rows correct, answer correct. Each says which stage went wrong (load, normalise, answer). That's very useful
for analysis: an eval report can say "70% of failures are in normalisation". But the checks are never added up into a
partial reward. Note 01 explained why: partial credit can be farmed.

## The reader had to be safe too
This stage spent as much effort on the grader's safety as on the task. A database is a file the agent controls, and
opening one can run its saved queries (views and triggers). A crafted file could also exploit a bug in SQLite itself.

So the grader checks the file's header first and reads it in a locked-down helper process. That process can't open
files, start programs, signal anyone or see the hidden answers.

The reviewers then found a deeper hole, present since Stage 2: a hijacked helper (git, in their demo) could have
faked the result line. That's now closed, and a test runs the attack for real.

The lesson for RL: **an agent can be very good at finding whatever gets the reward**. Your reward is only as honest as
the code that computes it, so that code is part of the environment's attack surface.

## Things to try
- Run the gate and read the rows: `.venv/Scripts/python.exe tools/gate.py --task sqlite_etl --runner docker --first
  0 --seeds 6 --jobs 6`. Compare `mojibake` (one check fails at the end) with `answer_only` (nearly everything fails).
- Read `src/statebench/tasks/sqlite_etl/cheats.md` and pick a near-miss. In how many steps of a typical episode could
  the mistake have happened? That's how far back the credit has to travel.
- Question for Stage 5: if an agent scores 1.0 on 7 out of 10 seeds, how sure are you that its true rate is 70%? What
  would you need to run to tell 70% from 60%?
