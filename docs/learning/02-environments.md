# 02: Environments: episodes, endings, what the agent sees, and keeping the reward honest

Stage 2 built the place where the agent actually acts: a Docker container per episode, a `reset` / `step` / `grade`
interface around it, and a second container that does the grading. This note covers the RL ideas behind those
choices, and what the reviewers' attacks taught us.

## The environment interface
Almost every RL library uses the same shape, made popular by OpenAI Gym (now Gymnasium):

- `reset(seed)` starts a new **episode** and returns the first **observation**. Here, that means a fresh container,
  the task's files, and the prompt.
- `step(action)` applies one **action** and returns the next observation. Here, an action is one shell command (or
  `submit`), and the observation is the exit code plus the (cut-down) output.
- At the end, a **reward**. Here, `grade()` gives 1.0 or 0.0.

Our env gives reward only at the end, so `step` returns no reward. That's the **sparse** reward from note 01: the
agent learns which whole trajectories worked, not which single commands.

## Termination vs truncation
Gymnasium splits "the episode is over" into two flags, and the difference matters for learning:

- **Terminated:** the episode ended for a reason inside the task. Here, the agent submitted.
- **Truncated:** the episode was cut off from outside. Here, it ran out of steps or wall-clock time.

When an episode is truncated, the agent didn't necessarily fail. It just ran out of time. Value-based methods
treat the two differently: a terminated state has no future, but a truncated one did. statebench records the reason
(`info["end"]` is `submit`, `max_steps`, `wall_clock`, `cpu_budget`, `container_dead` or `stopped`), so a trainer can tell them
apart.

For outcome-reward methods like GRPO (note 06) it matters less, because only the final state is graded. But there's
a design rule hiding here. **Grading must never depend on `submit` having happened.** Many harnesses end an episode
when the agent simply stops talking. If not submitting changed the score, agents would learn something about
submitting rather than about the task.

## Partial observability
The agent never sees the true **state** of the environment, only observations. In RL terms that's a **POMDP**
(partially observable MDP, from note 00). Here:

- the **state** is everything in the container: every file, process and hidden setting, plus the task's hidden
  parameters, which live only on the grading side;
- the **observation** is what a command prints, cut to a fixed size with a visible "[truncated N bytes]" marker.

Partial observability is the point of a computer-use task. The agent has to *find things out* with commands (`ls`,
`git log`, `cat`) rather than being handed the state. That's also why **hidden parameters must never leak into the
container**: a leaked answer turns an investigation task into a copy task. The release gate searches the whole
container for the answer after setup (environment, process lists, temp folders, shared memory, file attributes). If
there's a place it can't read, it fails the seed rather than assume the place is clean.

## Reproducibility: same seed, same episode
RL experiments are noisy (note 05 goes into how noisy), so you want every other source of variation pinned down:

- **Seeds:** the same task and seed always give the same files, prompt and hidden answer.
- **Pinned images:** the container images are built from a base image fixed by its exact digest (a fingerprint of
  its contents) and packages from a fixed snapshot date. Each episode records the image ids it ran on.
- **A fresh container every episode:** nothing from one episode can leak into the next. That covers files, leftover
  processes and shared memory.
- **Stable grading:** grading the same workspace twice gives byte-identical output (the gate checks this).

Without these, a change in reward could come from the model getting better *or* from the environment drifting, and
you couldn't tell which.

## Reward integrity: the agent can attack the environment too
Note 01 was about agents gaming the *grader's logic*. Stage 2 showed that an agent can also attack the *machinery
around* the grader. A policy optimised hard enough will try anything that raises its expected reward, including
breaking the environment. The reviewers found three real cases:

| Attack | What it would have done | Fix |
|---|---|---|
| A process that keeps forking and exiting, so its id keeps changing | Slipped past the per-process cleanup and kept writing to the workspace after its command "ended" | One `kill(-1)` from a separate cleanup process the agent can't touch; the host trusts a result only if the cleanup proves it ran |
| Reading the cleanup's secret proof code from another process's command line | Could have let the agent forge "cleanup done" | The code never appears anywhere the agent can read |
| Creating ~350,000 empty files | The container ran out of memory while copying the workspace out, so grading *crashed* instead of scoring 0 | A cap on file count (the agent gets "disk full"); an out-of-memory crash the agent caused is scored 0 |

The third one is the most RL-specific. Suppose a training pipeline drops episodes whose grading errored, which is a
common and reasonable-looking choice. Then an agent that can't solve a task learns that crashing the grader is better
than failing: a crash removes the 0 from its batch. In expectation, that is a reward hack. So the rule is:

> **Failures the agent causes score 0 with a named reason. Failures of the infrastructure raise an error.**

A trainer can then drop infrastructure errors safely, because none of them can be caused on purpose. When it isn't
clear which side caused a failure (for example, Docker itself stopping a container), statebench chooses 0 and names
it, so it's safe by default and filterable if needed.

## Trust boundaries in one picture
- **Agent container:** controlled by the agent. No network, no special rights, capped memory, disk, files and
  processes. No statebench code, so the agent can't read the grader.
- **Grader container:** fresh for every grading. It gets an archive of the agent's files and treats it as hostile:
  links are never followed, nothing is written through a link, sizes and depth are capped. The hidden parameters go
  only here.
- **Host:** starts both containers and never unpacks or runs anything from a workspace.

Each layer assumes the one before it is broken. On Linux, the snapshot step walks folders through open handles, so
even if cleanup somehow failed and the agent swapped in a link mid-copy, the grader still couldn't be tricked into
reading outside the workspace. That's called **defence in depth**. It's the reason a single bug isn't automatically
a reward hack.

## Things to try
- Run the Docker gate and read its rows: `.venv/Scripts/python.exe -m statebench.gate --task toy_sum --runner docker
  --jobs 6`. Each cheat row names the violation the grader found.
- Question to think about for Stage 3: in a git repair task, git keeps old objects (reflog, unreachable commits).
  Is "the right files are there" the same as "the history was repaired"? What would an agent that only optimises the
  final file contents do?
