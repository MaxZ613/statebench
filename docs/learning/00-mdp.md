# 00: The basic RL vocabulary, using one statebench episode

RL describes learning by trial and error as a loop between an **agent** and an **environment**. The formal name for
that loop is a **Markov decision process (MDP)**. Here is each piece, matched to what statebench will actually do.

## The pieces

| RL term | Meaning | In statebench |
|---|---|---|
| **Environment** | The world the agent acts in | A Linux container in a broken state, plus the rules for what happens when commands run |
| **State** (s) | Everything true about the world right now | Every file, git object and database row in the container. The agent never sees all of it |
| **Observation** (o) | The part of the state the agent actually sees | The task prompt, then each command's exit code and (truncated) output |
| **Action** (a) | What the agent chooses to do | One tool call: run a bash command, or submit |
| **Transition** | How an action changes the state | Running the command in the container |
| **Episode** | One full attempt, start to finish | `reset(seed)` → commands → submit or step limit → grade |
| **Reward** (r) | A number saying how well it went | The grader's verdict on the final state: 1.0 or 0.0 |
| **Policy** (π) | The agent's way of picking actions from what it has seen | The LLM, given the conversation so far, choosing its next command |
| **Trajectory** | The record of one episode | The full list of observations and actions, plus the final reward |

## Why "partially observable"
In a textbook MDP the agent sees the whole state. Here it doesn't: it sees only command output, and has to *explore*
(`ls`, `git log`, `cat`) to learn what's wrong. That makes it a **partially observable MDP (POMDP)**. Every
computer-use environment is one, and it's why good agents spend early steps looking around before acting.

## Why the reward only comes at the end
statebench gives reward once, when the episode ends. This is a **sparse reward**. The alternative, **dense reward**,
would give points along the way (for example, for each correct row loaded). Dense reward is easier to learn from but
much easier to game: the agent learns to collect the points rather than finish the task. Sparse, outcome-only reward
is harder to learn from but honest. Stage 1's note covers this trade-off and reward hacking.

## Why seeds matter
`reset(seed)` builds a slightly different broken world each time: other file names, other rows, a different kind of
damage. If every episode were identical, a policy could memorise one command sequence and score perfectly without
any real skill. That is **overfitting to the environment**, covered in stage 3's note.

## What RL training would do with this (not in scope, but the point of it all)
A trainer runs many episodes, looks at which trajectories earned reward, and nudges the policy so that the actions in
good trajectories become more likely next time. statebench's job is to make sure that "earned reward" always means
"actually did the task". If a cheat can earn reward, training will find the cheat. That is the whole reason for the
planted-cheat tests.

## Check yourself
1. In a git-repair episode, is "the output of `git log`" a state or an observation?
2. Why is "the agent ran `pytest` and it printed PASSED" a bad reward signal?
3. If all 8 attempts on a seed score 1.0, what has a trainer learned from that group? (Answer in note 06.)

*Answers to 1 and 2:* (1) an observation: it is what the agent sees, produced from part of the state. (2) The agent
controls what runs inside its container, so it could make pytest print PASSED without fixing anything. The grader has
to check the real state from outside.
