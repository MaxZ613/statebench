# Learning RL through this project

One short note per stage, tying what was just built to the RL idea behind it. Plain words first, a formula only where
it helps. Notes are written when their stage finishes.

| Stage | Note | RL ideas |
|---|---|---|
| 0 | [00-mdp.md](00-mdp.md) | Agent, environment, state, action, observation, episode, policy, reward |
| 1 | [01-rewards.md](01-rewards.md) | Reward functions, sparse vs. dense reward, reward hacking, Goodhart's law, RLVR |
| 2 | [02-environments.md](02-environments.md) | Termination, truncation, partial observability, reproducibility |
| 3 | [03-generalisation.md](03-generalisation.md) | Overfitting to an environment, seeds, held-out variants, distribution shift |
| 4 | [04-credit-assignment.md](04-credit-assignment.md) | Outcome reward over a long trajectory, why the final state is the signal |
| 5 | [05-measuring-agents.md](05-measuring-agents.md) | pass@k and pass^k, variance, confidence intervals, the noise floor, unscored episodes |
| 6 | [06-grpo-and-rl-training.md](06-grpo-and-rl-training.md) | Policy gradients, group-relative advantage, KL penalty, masking observation tokens, rejection sampling and SFT |

## The one-paragraph version, to start
An **agent** (here, an LLM) acts in an **environment** (here, a container). At each step it sees an **observation**
(command output) and picks an **action** (a command). An **episode** runs until it submits or runs out of steps. A
**reward** at the end says how well it did. A **policy** is the agent's way of choosing actions; RL changes the policy
so that actions leading to high reward become more likely. If the reward can be earned without doing the real task,
the policy will find that shortcut: that is **reward hacking**, and preventing it is what this project is about.
