# 05: Measuring an agent: pass@k, variance, and why an eval needs a noise floor

Stage 5 built the evaluation runner. It plays an agent through many seeds of each task and turns the rewards into
numbers you can compare. This note is about what those numbers mean, and how easily they mislead.

## One number per episode, many episodes per claim
Each episode ends in a reward of 1 or 0. A single episode tells you almost nothing: a strong agent can fail an easy
seed, and a weak one can get lucky. So a claim like "this agent solves sqlite_etl 70% of the time" is an estimate from
a sample, and every estimate comes with uncertainty.

The runner reports a **95% interval** beside every pass rate. With 3 passes out of 3, the rate is 100%, but the
interval is 44% to 100%: three tries can't rule out a coin flip. The interval narrows only slowly. Its width shrinks
with the square root of the number of episodes, so halving it takes four times as many episodes, and four times the
cost.

For one attempt per seed the runner uses the **Wilson interval**. It behaves well at 0 out of n and n out of n, where
the textbook formula gives nonsense like "100% plus or minus 0".

## Two kinds of randomness
Repeat the same seed with a model agent and it may pass once and fail once. Now there are two sources of variation:
- **Which seed:** some task instances are harder than others.
- **Which attempt:** the model samples its words, so the same instance can go differently.

Treating 20 seeds x 3 attempts as 60 independent coin flips overstates how much you know: the 3 attempts on one seed
are related. So with repeats the runner **bootstraps over seeds**. It resamples whole seeds, with all their attempts,
2,000 times, and reads the interval off the spread. That counts each seed once, which is honest about where the
information comes from.

## pass@k and pass^k
Give the agent k tries at a seed. Two different questions:
- **pass@k:** does at least one try succeed? This is what matters when a checker can pick the good attempt, as in
  RL training, where a correct attempt is a useful training signal even if the others failed.
- **pass^k:** do all k tries succeed? This is what matters in deployment, where the user sees whichever attempt runs.

An agent can have a high pass@k and a low pass^k: it *can* solve the task but isn't *reliable*. The gap between the
two is a quick reading of how much luck is involved.

Both are computed with the unbiased estimator from n tries with c successes: pass@k = 1 - C(n-c, k) / C(n, k).
Simply trying k times and checking would waste the other n - k tries.

## The noise floor
Suppose a new prompt raises the pass rate from 62% to 66%. Is the prompt better? Only if 4 points is more than the
eval's own noise. The `noise` command measures that noise directly. It runs the same seeds several times with the
same agent, then reports:
- the **flip rate**: the share of seeds whose outcome changed between repeats;
- the **spread**: how much the pass rate moved between repeats.

A difference smaller than that spread isn't evidence of anything. For the scripted oracle, the flip rate must be 0:
the environment and grader are deterministic. A flip there is a bug, not noise. For a model, the noise floor is the
first number to measure, before comparing anything.

## What doesn't count
Some episodes say nothing about the agent:
- the sandbox failed;
- the API returned an error;
- the budget ran out mid-episode.

The runner marks these **unscored**. It leaves them out of the pass rate and shows their count beside it. Counting
them as failures would blame the agent for the infrastructure. Dropping them silently would hide a broken run. Both
are common mistakes in published evals.

One design choice follows the same idea. The task's wall-clock limit counts only sandbox time, not the time the model
spends thinking. Otherwise a slow afternoon at the API would lower the score.

## Held-out results stay coarse
A held-out run reports only pass or fail, never which grader check failed. The reason is Goodhart's law again (note
01). If you read the failing checks on held-out seeds and adjust the prompt, the held-out split becomes a training
set, and it stops measuring generalisation (note 03).

## Cost is part of the result
A model eval spends money in proportion to tokens. The runner books every call's worst case against a hard cap
*before* making it, so the cap can't be overshot. It reports the real cost per episode. Prompt caching matters a lot
here: each step resends the whole conversation, and a cached prefix costs a small fraction of fresh input. That's
why the dry-run estimate is a wide range. It runs from "short episodes, mostly cached" to "every episode uses all its
steps and nothing is cached".

## Things to try
- Run `python -m statebench.eval run --agent oracle --task toy_sum --seeds 3`. Note how wide the 3-out-of-3 interval
  is.
- Run `noise` with the oracle and check the flip rate is 0. Then imagine what a flip would mean.
- Work out pass@2 and pass^2 by hand for one seed with 3 tries and 1 success. Check them against the summary.
