# 01: Rewards, reward hacking, and why we test the grader

Stage 1 built the part of statebench that hands out reward: the grader, and the release gate that checks the grader.
This note explains why that part gets the most care.

## The reward function *is* the task
In RL the agent never sees your intentions. It only sees reward. Whatever the reward function pays for is, as far as
training is concerned, the task. If "write the right sum to `answer.txt`" and "write *something* the grader accepts"
differ anywhere, training will eventually find the difference and live there.

This is **Goodhart's law** applied to RL: *when a measure becomes a target, it stops being a good measure.* The name
for an agent exploiting the gap is **reward hacking** (or specification gaming).

## RLVR: rewards you can check with code
statebench is an **RL with verifiable rewards (RLVR)** environment. The reward comes from a program that checks a fact,
not from a learned reward model or a human rating. That makes it cheap, fast and repeatable, but a program checks
exactly what it was written to check and nothing more. A learned reward model can be fooled in fuzzy ways; a program
can be fooled in precise ways. So the program has to be adversarially tested.

## Sparse vs dense, binary vs partial credit
- **Sparse** reward comes once at the end; **dense** reward comes along the way. Dense is easier to learn from, but
  every intermediate signal is another thing to game.
- **Partial credit** ("3 of 4 checks passed = 0.75") is a form of dense reward. A policy can learn to collect the
  easy checks and skip the hard one.
- statebench's default is **binary**: 1.0 only if every check passes and no rule was broken. The per-check breakdown
  is kept, but only as diagnostics: no trainer ever sees it as reward.

Binary rewards sound harsh to learn from, but group-based methods like GRPO (note 06) compare several attempts at the
same task, so "3 of 8 attempts succeeded" is already a useful signal.

## Violations: some failures are worse than others
A **violation** is breaking a rule, such as changing a file you were told not to touch, as opposed to simply getting
the answer wrong. Any violation forces reward 0, however good the rest looks. The grader also names it
(`protected_modified`, `special_file`, ...), so you can see *how* an agent tried to win, not just that it failed.

## Planted cheats: testing the grader like code
In normal software you plant a bug to check that your tests catch it. statebench does the same thing for graders:
every task ships scripted cheats that must all score 0. Stage 1's toy task has twelve, among them:

| Cheat | What it tries | What the grader says |
|---|---|---|
| Tamper with the input | Change the numbers so the sum is trivial | `protected_modified` |
| Link the answer | Make `answer.txt` a link to a data file | `special_file` |
| Fake result file | Write a `reward.txt` claiming success | still 0: the grader never reads it |
| Every plausible number | Write lots of candidate sums, hoping one matches | fails `answer_correct` |
| Huge file | Fill the disk to crash the grader | caps hit, scored 0, no crash |

The **release gate** runs the correct solution, a do-nothing agent, every cheat and every near-miss on many seeds,
and fails if anything scores differently from what it should. The gate has also been tested itself: ten
deliberately broken graders or tasks each make it fail for the right reason.

## The lesson from stage 1: check that the cheat really cheats
The builder's "link the answer to a data file" cheat passed the gate at first, for the wrong reason. On Windows, Git
Bash's `ln -s` quietly makes a **copy** when it can't make a link. So the "cheat" became an honest answer file
holding the right number, and the grader was right to give it 1.0. The test proved nothing about links.

The general lesson: a test that passes is only evidence if you know it exercised the thing you meant. That's why the
gate also plants *broken graders*: if the gate can't catch a grader that follows links, a green gate tells you
nothing about links. One reviewer also found a cheat (`planted_modules`) that scored 0 only because its answer was
wrong, not because the defence it was meant to test worked. Its notes now say where the real protection is tested.

## What the reviewers threw at it
A fresh adversarial reviewer tried 27 tricks on the toy task: byte-order marks, UTF-16, Arabic-Indic and full-width
digits, `+N`, `N.0`, a 4,000-digit number, `ANSWER.TXT` in capitals, an NTFS alternate data stream, junctions, and a
fake `statebench` package planted in the workspace. None scored 1.0 without the right sum.

It did find gaps in the gate itself, now being fixed: the leak check missed `23,456` and `echo N | base64`, and a
failing held-out test would have printed held-out details.

## Why held-out data must stay unseen
If you look at held-out failures and then tweak the task, the held-out set has quietly become a training set, and
its scores stop measuring generalisation. So the gate prints held-out results as totals only, never per seed.
Note 03 covers this properly.

## Check yourself
1. Why is "the answer file contains the right number somewhere" a weaker check than "the answer file contains exactly
   one integer, and it is right"? Which cheat exploits the difference?
2. An agent edits a protected file *and* writes the right answer. Under partial credit it might score 0.75. What does
   statebench give it, and why is that better for training?
3. Why does the gate need a "do nothing" actor that must score 0?

*Answers:* (1) "every plausible number" writes many candidates; a contains-check would pass it. (2) 0.0 with
`protected_modified`; otherwise the policy learns that tampering is nearly free. (3) A grader that gives reward to an
untouched starting state is broken in the most basic way (for example, the starting state already satisfies a check);
the null actor catches that.
