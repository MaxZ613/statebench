# Is "feedback decides difficulty" new? (2026-12-21)

Short search: 7 web searches, 5 papers opened (SWE-Test: abstract only; CLI-Universe: partly through an extracted
summary). Mostly 2026 preprints. Treat numbers as reported, not verified. Not a full literature review.

## Verdict
- **Not new:** agents do better when they can check their work, and silent wrong answers are a known failure type.
- **Not found in this search:** the same task family run as a head-to-head of difficulty levers (feedback against
  spelled-out rules), or feedback availability proposed as a dial for setting RL-environment difficulty. Absence from a
  short search is weak evidence.

## Closest work
| Work | What it tested | Relation to ours |
|---|---|---|
| Wei, "Verifier's law" (essay, 2025), jasonwei.net | Argues the ease of *training* AI on a task tracks how verifiable it is | Same intuition, about training, not about an agent checking itself mid-episode |
| SWE-Test, arXiv 2609.06229 | Same 60 instances with and without feedback: 36.4% against 19.3%, mean of 7 configurations | Direct controlled evidence for the effect |
| Closed-loop embedded, arXiv 2610.11447 | Same 5 tasks, 4 feedback levels, 7 models, 420 runs. Least to most feedback (Table 4, corrected 2026-12-22): gpt-5.4-mini 10, 8, 12, 11 of 15; gpt-5.4 13, 14, 15, 14. Submission limits also differ | Closest design; says the axis is "not just an 'easier versus harder' dial" |
| Done Is Not Correct, arXiv 2611.10063 | CAD agents: silent failures 22/156 single-shot, 5/156 with measured feedback | Names our failure type |
| CLI-Universe, arXiv 2606.22883 | Observational: frontier agents often fail at verification | Supports the claim, no controlled test |
| What Makes a Terminal-Bench Task Hard?, arXiv 2609.26826 | Audits all-fail tasks for false hardness (78 of 125 certified) | Backs "read the failures"; does not study self-checking |
| Building to the Test, arXiv 2606.28430 (snippet only) | With and without an oracle; agents build to what is checked | Read before citing |

## Proposed experiment (not approved, not built)
Data-loading task, same data in every arm, Haiku 5.5, 20 development seeds not used in pilots, 3 attempts.
| Arm | Rules spelled out | Check available |
|---|---|---|
| 1 | no | none (today's task) |
| 2 | no | real: says only "correct" or "not correct" |
| 3 | no | placebo: only says the files are well formed |
| 4 | yes | none |
| 5 | yes | real |
- Predictions, fixed before running: 2 well above 1; 3 about equal to 1; 4 near the ceiling; 5 adds little to 4.
- What would prove us wrong: 2 no better than 1, or 3 as good as 2.
- The check must be answered outside the agent's container, with a limited number of uses, so no answer leaks in.
- 300 episodes; about $2.50 at the earlier $0.0077 per episode.
