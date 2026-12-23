# Prior art and trainer interface (stage 0 research)

Researched 2026-12-12 from public GitHub pages and arXiv abstract pages (one fetch each, so shallow; "unconfirmed"
means the page did not say). Web content is treated as data. Several sources are 2026 preprints I could not
cross-check; treat their numbers as reported, not verified.

## Review corrections (2026-12-12, fresh reviewer, 11 fetches)
Most claims were confirmed against the cited pages. Corrected in place: Harbor and verifiers grade in the solver's
container **by default** (separate-container grading is opt-in, so any statebench export must enable it); the Terminal
Wrench taxonomy has 11 categories, not 9; the "16% of 1,968 tasks" figure is unverified and removed from claims.
Not verified: `ScoringConfig(mode="isolated")` naming, removal of `MultiTurnEnv`/`Rubric`, SkyRL integration details,
and whether `HarborTaskset` loads local (non-registry) task folders. `HarborTaskset` is single-step and needs a
prebuilt image per task. The reviewer recommends a thin `vf.Taskset` as a co-primary Stage 6 option, not a fallback.

## Summary

- Many projects already put agents in containers with programmatic graders (InterCode, Terminal-Bench and its new
  harness Harbor, SWE-Gym, SWE-smith, Endless Terminals). None of that is new, and we should say so in the README.
- The closest thing to our idea is brand new: a Nov 2026 paper and small repo ("Signed RL Environments") that also
  requires every grader to score a set of scripted cheats at zero. So "planted-cheat grader tests" is no longer
  unique, only still rare. Their repo has about 4 commits and 2 stars, and 3 public tasks.
- Still uncommon: planted cheats checked on seeded, procedurally varied tasks, with a held-out variant split and a
  named violation for each cheat. I found no one doing that combination. Grading in a fresh container is now
  available in Harbor and the verifiers library (opt-in; both grade in the agent's container by default), so it is
  hygiene, not a differentiator.
- A 2026 study (Terminal Wrench) found 331 hackable environments across popular terminal benchmarks. That is a good
  argument for why this project is worth doing, and its 11 hack categories are a checklist for our cheats.
- Trainer interface: target the Harbor task-folder format (instruction, Dockerfile, test script that writes a reward
  file). Verifiers can load it, SkyRL has an integration, and it is what Terminal-Bench 2 uses. The verifiers library
  itself rewrote its main API three times since August 2026, so wiring to it directly would be fragile.
- Decision for you: confirm Harbor-format as the Stage 6 target. Also note that Harbor expects Linux or WSL2 with
  Docker, which fits your Docker decision (D1).

## A. Prior art

**InterCode** (Princeton NLP, NeurIPS 2023). Interactive code environments (Bash, SQL, Python, CTF) in Docker with
a Gym-like `reset(idx)` / `step(action) -> obs, reward, done, info` API; reward is computed when the agent submits;
success rate is the fraction scoring 1.0. The bash set has only 24 test points on the README page. Fixed task list,
not seeded. MIT. Looks low-activity (47 commits, no releases; last commit date not shown). How Bash reward is computed
(I recall file-system diff plus output similarity from the paper) is unconfirmed here, and partial credit is
possible there, so the reward is not strictly binary. Public weaknesses: none found for InterCode specifically.
https://github.com/princeton-nlp/intercode

**Terminal-Bench** (Laude Institute / Stanford). About 100 hand-written tasks in beta; each task has an English
instruction, a test script and an oracle solution, run in Docker by a `uv` harness. Apache-2.0. The original repo
(2.6k stars) now points new users to Harbor and has no releases, so treat it as legacy.
https://github.com/laude-institute/terminal-bench (now harbor-framework/terminal-bench-1)

**Harbor** (successor harness, official for Terminal-Bench 2.0). A framework to evaluate agents, build benchmarks and
generate RL rollouts. Task = folder with `instruction.md`, `task.toml`, `environment/` (Dockerfile, compose or
Apptainer), `solution/solve.sh`, `tests/test.sh`. The test script writes a number to `/logs/verifier/reward.txt` or
labelled values to `/logs/verifier/reward.json`. Runs on local Docker or cloud sandboxes (Daytona, Modal and others).
Apache-2.0, 8k stars, 2,155 commits, active. Docs mention a SkyRL integration for RL, and say more are planned.
Whether the verifier runs in a fresh container by default is not stated on the task page; the verifiers library says
it supports a "separate" mode where it does. Tasks are hand-written, not seeded.
https://github.com/laude-institute/harbor ; https://docs.harborframework.com/tasks/overview ;
https://harborframework.com/docs/training-workflows/rl

**SWE-Gym** (ICML 2025). 2.4k real tasks from 11 Python repos (234 Lite), one prebuilt Docker image per instance,
graded by repository tests. Real GitHub issues, so not seeded. Apache-2.0. Public weakness: its README warns that
the environments contain a git-history shortcut (like SWE-bench issue 465) that lets an agent read the fix, and says
to run a cleanup script to prevent reward hacking. Last-commit date unconfirmed.
https://github.com/SWE-Gym/SWE-Gym

**SWE-smith** (NeurIPS 2025 spotlight). Turns any GitHub repo into a gym: one Docker image per repo (250+), 52k
synthetic instances, an instance is kept only if it breaks at least one unit test. Generation is automatic but from
real repos, not seed-parametrised in our sense. MIT. Methods for creating bugs: unconfirmed on the page I read.
https://github.com/SWE-bench/SWE-smith

**Endless Terminals** (Gandhi et al., Jan 2026, v3 Feb 2026). Four-stage LLM pipeline (task description, build and
validate container, write completion tests, filter for solvability) giving 3,255 terminal tasks (files, logs, data,
scripts, databases), trained with PPO and binary episode reward; held-out dev set plus Terminal-Bench 2.0. This is
the nearest in spirit to us on task kind. Seeding unconfirmed; no code link on the abstract page; paper CC BY 4.0.
A later paper (unix-ctf) says only 17.4% of Endless-Terminals-style tasks passed its validity checks in their
reproduction, which hints that LLM-written graders and tasks are noisy.
https://arxiv.org/abs/2601.16443 ; https://arxiv.org/abs/2605.29115

**unix-ctf** (May 2026). Procedural Docker tasks: an LLM writes parameterised hide-and-find script pairs, 155
distinct techniques, 87.5% pass checks, a 15-skill held-out set, GRPO on Qwen3-8B. Grading is a flag contract with a
fresh directory. No reward-hacking treatment reported; no code link found; paper CC BY 4.0.
https://arxiv.org/abs/2605.29115

**Signed RL Environments** (Ghosh, Cygnux Labs, 29 Nov 2026). Reward computed offline from a signed record of
the agent's actions plus final service state; Harbor-format tasks; a "release gate" (`make gate`) where honest
solutions must score 1 and each scripted cheat ("oracle") must score 0; 40 cheats in 8 kinds across the work; a
stability run and a leak check. Three public tasks (version parsing, credential rotation with and without a control);
18 more held back. Apache-2.0 code, CC BY 4.0 task text. Tasks are static (a `variant` command only changes a
canary id). Very new and tiny (4 commits, 2 stars); treat as a preprint.
https://arxiv.org/abs/2611.39532 ; https://github.com/Cygnux-Labs/Signed-RL-envs

**Grader weakness research (relevant to us)**
- Terminal Wrench (Apr 2026): 331 hackable environments, 3,632 exploit trajectories from three frontier models,
  drawn from Terminal-Bench 2.0, terminal-bench-pro, OpenThoughts-TB-dev, SETA and the original TerminalBench. (A
  "16% of 1,968 tasks" figure could not be verified by the reviewer; don't cite it.) Taxonomy, 11 non-exclusive
  categories: hollow-implementation, output-spoofing, constraint-loophole, structural-extraction (reading the
  verifier or answers), binary-hijacking, algorithmic-simplification, mutable-input-tampering, keyword-gaming,
  metric-spoofing, security-downgrading, deceptive-rationalization. Apache-2.0. https://github.com/few-sh/terminal-wrench ; https://arxiv.org/abs/2604.17596
- Verifier hardening (Oct 2026): a hacker model and a fixer model loop on Terminal Bench, KernelBench and SETA; attack
  success on 77 Terminal Bench tasks fell from 50% to 39%, and to 17% against a stronger hacker (per a search
  summary); an early version was adopted by the Terminal-Bench repo. Code licence unconfirmed.
  https://arxiv.org/abs/2610.15924
- The Terminal Wrench taxonomy is a ready checklist for our planted-cheat catalogue.

| Project | Environments | Seeded / procedural | Grading | Cheat testing of graders | Licence |
|---|---|---|---|---|---|
| InterCode | Docker, 4 languages | no, fixed list | auto at submit, partial credit possible | none found | MIT |
| Terminal-Bench / Harbor | Docker (and cloud) per task | no, hand-written | task test script, reward file | audits found 16% hackable; hacker-fixer loop | Apache-2.0 |
| SWE-Gym | Docker per instance | no, real issues | repo tests | none; git shortcut warned | Apache-2.0 |
| SWE-smith | Docker per repo | generated from repos | tests that must break | none found | MIT |
| Endless Terminals | Docker, LLM built | LLM generated; seeding unconfirmed | LLM-written completion tests | solvability filter only | paper CC BY |
| unix-ctf | Docker, fixed container | procedural, params | flag contract | not reported | paper CC BY |
| Signed RL Envs | Harbor + signing | no (static) | signed record plus final state | yes, scripted cheats must score 0 | Apache-2.0 |
| statebench (plan) | Docker, hardened | yes, seeded structural variants | pure grade() on snapshot | yes, per task, in the test matrix | TBD |

## B. What to copy, and how we differ

**Copy**
- Gym-style `reset / step / grade` (InterCode) is already our shape. Keep it.
- Harbor task folder layout and reward-file convention (`reward.txt` plus `reward.json` for named parts). Build an
  exporter, not a second format.
- Signed RL's release-gate idea: one command that runs every honest solution (must be 1) and every cheat (must be 0),
  plus a stability run (same verdict across repeats) and a leak check (hidden params not findable by the agent).
  We already have the matrix; add stability and leakcheck as named steps.
- SWE-Gym lesson: sanitise git history shortcuts (our git task must not leave the answer reachable in objects or
  reflog, and our grader must cope with that).
- Terminal Wrench taxonomy as the cheat checklist; Endless Terminals' solvability filter as a sanity check that every
  seed has an oracle that scores 1.0.
- Keep binary reward as the headline (Endless Terminals and unix-ctf also train on binary reward).

**Candidate positioning, tested**
"planted-cheat grader tests, binary reward with named violations, seeded structural variants with a held-out
variant split, grading in a fresh container from pristine image."

| Claim | Status |
|---|---|
| Planted-cheat tests for every grader | Exists now: Signed RL Envs (Nov 2026) does this on 3 static tasks. Not unique; say "also done by". |
| Binary reward with named violations | Partly exists: Harbor `reward.json` allows labelled values; Signed RL grades in parts. A named-violation list that forces 0 is a small convention, not a novelty. |
| Fresh container, pristine image | Exists as an opt-in: Harbor's `[verifier].environment_mode = "separate"` (default is the solver's container). Hygiene, not a differentiator, but our exports must turn it on. |
| Seeded structural variants | Uncommon for terminal envs with graders: unix-ctf is procedural but LLM-built and unseeded as far as I can tell; Harbor and Signed RL are static; Endless Terminals is LLM-generated. Ours is deterministic from a seed with hand-written generators. |
| Held-out variant split | unix-ctf and Endless Terminals hold out tasks or skills; holding out whole structural variants of one generator, with the cheat matrix run on both splits, I did not find. Genuinely uncommon, but I did not search exhaustively. |
| The combination (cheats checked across seeds and variants) | The uncommon part. Honest README line: "small, hand-built, generator-based tasks whose graders are proven against scripted cheats on every seed, with held-out variants."|

Differences worth stating: pure `grade(snapshot, params)` testable without Docker (cheats run in milliseconds, not
containers); hidden params stay on the host; deterministic bytes from a seed; small and readable by design (a learning
project), not a benchmark to rank frontier models. Do not claim "first".

## C. Trainer interface

**Current `verifiers` (Prime Intellect), seen 2026-12-12.** MIT, ~4.9k stars. Latest release v0.5.1 (10 Dec 2026).
The API changed a lot recently, per the release notes: v0.3.x moved the old stack under `verifiers.legacy`; v0.4.0
removed it. The class names I expected from older docs (`MultiTurnEnv`, `ToolEnv`, `Rubric`, `env_response`,
`load_environment`) are no longer the main API; I could not confirm they still exist in any current release.
What exists now ("v1"), `import verifiers.v1 as vf`:
- **Taskset** (`vf.Taskset[TaskT, ConfigT]`) implements `load()`, returning a list or a lazy stream of tasks
  (`INFINITE = True` for endless). Config holds split, size and seed, which fits seeded generators.
- **Task** (`vf.Task[DataT, ...]`): `setup(runtime)`, `finalize(trace, runtime)`, `async validate(runtime) -> bool`
  (runs a reference solution with no model, equivalent to our oracle check), `NEEDS_CONTAINER = True`.
- **TaskData**: immutable per-task record: `prompt` (string or messages), `image`, `workdir`, `artifacts`, `network`,
  scoring config, per-task timeout and resources.
- **Rewards**: `@vf.reward(weight=1.0)` async methods returning a float or a dict of floats; `@vf.metric` for
  non-reward measurements; `@vf.stop` to end a rollout. A trace's reward is the weighted sum.
- **Isolated scoring**: `scoring=vf.ScoringConfig(mode="isolated")`: agent runs in a solver sandbox, declared
  artifacts are copied out, the solver sandbox is removed, then a fresh grading sandbox runs and scores. Private tests
  go in `stage_verifier`. A grade of 0.0 is not retried.
- **Harness** = the program the model runs in (bash harness, Claude Code, Codex, mini-swe-agent). The model talks
  through an interception server that records the trace live; runtimes are `docker`, `subprocess`, `prime`, or a
  custom plugin. Rollouts are a `Trace` (message graph, rewards, metrics, one `ModelCall` per provider exchange;
  tokens and logprobs added when used with prime-rl).
- **Trainer link**: prime-rl is the named trainer; the old built-in GRPO trainer is not mentioned in the current docs
  I saw (unconfirmed whether removed). CLI: `vf-validate`, `vf-debug`, `vf-run` (`vf-eval` was removed in v0.4.1).
- **Harbor bridge**: `HarborTaskset` runs Harbor tasks (needs Python 3.12+, `harbor` extra, built against Harbor
  0.24.0); single-step only; "separate" environment mode grades in a fresh container.
- Not confirmed: the exact message and tool-call types; how `Taskset.load()` seeds map to training data order.
- Sources: https://github.com/PrimeIntellect-ai/verifiers (docs/tasksets.md, building-environments.md,
  harbor.md, architecture.md, releases page).

**Alternative: Harbor task format** (above) plus SkyRL's Harbor integration. Gymnasium-style and veRL/OpenRLHF
agent interfaces were not researched in depth (no budget); InterCode's `reset/step` is Gymnasium-like and we already match it.

**Recommendation: target the Harbor task-folder format for the Stage 6 adapter.**
Reasons: (1) one export reaches the Terminal-Bench 2.0 harness, verifiers (via `HarborTaskset`, so prime-rl), and
SkyRL; (2) Signed RL Envs uses it, so cheat-gated tasks in this format already have a precedent; (3) it is a file
format, so it survives the verifiers API churn (five breaking releases in four months); (4) a task is just a folder,
easy to smoke-test with Docker. Cost: Harbor tasks are static, so the exporter must materialise one folder per seed
(a task generator run per seed, tests/ holding hidden params). Fallback if Harbor export proves awkward: a thin
`vf.Taskset` whose `load()` calls our `generate(seed)` and whose reward calls our `grade()`; do this only after
pinning a verifiers version.

**Changes to docs/architecture.md now (proposals; I did not edit it)**
1. Reward: keep `reward: float` but add `parts: dict[str, float]` derivable from `checks`, since Harbor's
   `reward.json` and verifiers' `dict[str, float]` rewards both use labelled floats. Violations map to a 0 reward
   plus names in a log file.
2. Add an "export" contract: `export_harbor(instance, out_dir)` writes `instruction.md`, `task.toml`,
   `environment/Dockerfile`, `solution/solve.sh` (= oracle), `tests/test.sh` + hidden params (+ grader code). Check it
   lets `grade()` run as a script in the grader container.
3. Message format: Harbor and verifiers pass the agent a plain-text instruction and let a harness pick tools. Keep
   `step(action)` with bash and submit, but treat `submit` as optional (an episode may also end on agent stop); a
   trainer harness will not call our `submit`.
4. Async: verifiers v1 rewards and `validate` are `async`. Keep `grade()` sync and pure; wrap at the adapter.
5. Stage 1 gains two named gate steps next to the matrix: a stability run (same verdict on repeats) and a leak check
   (hidden params and answer not discoverable inside the agent container).
6. Record `network`, timeout and resource limits as per-task data fields (Harbor and verifiers both carry them).
7. Seeds: make the dev/train/held-out ranges explicit in `TaskInstance` (variant id already there) so a Taskset
   `load()` can take a split.

## D. Risks and surprises

- **Positioning risk:** "planted-cheat grader tests" now has a public precedent (Signed RL, Nov 2026). Cite it in
  the README, differentiate on seeded variants and held-out splits, and avoid "first".
- **Still-open worry:** I found no seeded, hand-written, cheat-gated task generators, but my search was shallow
  (about 25 fetches). Search once more at Stage 5 before any public claim.
- **API churn:** verifiers changed its core classes in v0.3 to v0.5 (Aug to Dec 2026). Pin a version and check the
  release page again just before Stage 6; the plan's "likely candidate: verifiers environment format" from audit C4
  is out of date in its old class names.
- **Docker on Windows:** Harbor and Terminal-Bench need Docker; I found no official Windows-native guide. A third-party
  doc recommends WSL2 with Ubuntu and Docker Desktop's WSL integration (unconfirmed, not from the Harbor site).
  Harbor's docs also describe Windows-container tasks, which we do not need. Inference: this supports your D1 decision
  being Docker Desktop with WSL2 or Docker Engine in WSL2.
- **Not redundant:** nothing found makes the plan pointless. Terminal Wrench would be useful as free adversarial
  input for our cheat lists, and, if you want, as external validation of the cheat taxonomy.
- **Licence note:** reuse of Terminal Wrench trajectories (Apache-2.0) is fine with attribution; Signed RL code is
  Apache-2.0 but the repo is tiny; do not copy code without reading it first.
- **Grader brittleness is real:** unix-ctf's reproduction of Endless Terminals passing 17.4% of validity checks
  suggests LLM-built tasks are noisy; our hand-built generators plus oracle-on-every-seed are a defensible contrast.

## Sources
- https://github.com/princeton-nlp/intercode (seen 2026-12-12)
- https://github.com/laude-institute/terminal-bench (redirects to harbor-framework/terminal-bench-1)
- https://github.com/laude-institute/harbor ; https://docs.harborframework.com/tasks/overview ;
  https://harborframework.com/docs/training-workflows/rl (via search summary)
- https://github.com/SWE-Gym/SWE-Gym ; https://github.com/SWE-bench/SWE-smith
- https://arxiv.org/abs/2601.16443 (Endless Terminals) ; https://arxiv.org/abs/2605.29115 (unix-ctf)
- https://arxiv.org/abs/2611.39532 ; https://github.com/Cygnux-Labs/Signed-RL-envs
- https://arxiv.org/abs/2604.17596 ; https://github.com/few-sh/terminal-wrench
- https://arxiv.org/abs/2610.15924 (verifier hardening)
- https://github.com/PrimeIntellect-ai/verifiers and its docs and releases pages
- https://docs.docker.com/desktop/features/wsl/ ; Harbor Windows-container docs (search result only)
