# statebench

A small gym for computer-use agents: seeded, broken Linux environments; an agent fixes them with shell commands; a
grader the agent cannot influence checks the final state. Every grader is proven with scripted cheats that must score
zero.

**Status:** built: the core, a hardened Docker sandbox, three task families with a hard tier, an
evaluation runner, Harbor and SFT exports, and a GRPO advantage demo. No model is trained here (note 6 explains what
training would add). This is a personal learning project.
The codebase was generated and iterated on with Claude Code.

## What it is
- **Task:** a seeded generator builds a broken workspace (a git repository with a bad history, raw logs to load into
  SQLite, ...) and a prompt. The same seed always gives the same workspace.
- **Episode:** the agent works in its own container with shell commands until it submits or hits a limit.
- **Grade:** pass (1.0) or fail (0.0), decided only from the final state, in a separate grader container. Nothing
  from the agent's container is ever run to grade it, and the hidden answers never reach it.
- **Proof:** a grader is trusted only when its validation matrix passes on many seeds:

| Word | Meaning |
|---|---|
| oracle | a scripted perfect solver: must score 1.0 |
| null | does nothing: must score 0.0 |
| planted cheat | a deliberate shortcut (editing the tests, faking the output, ...): must score 0.0 with the right named violation |
| near-miss | an almost-right fix: must score 0.0 on the right failing check |
| variant | a structurally different version of a task; some variants are held out |
| held-out | seeds 900000-999999 and held-out variants: used for final reports only, never to build or tune anything |

## Prior art
None of the building blocks is new. Agents in containers with programmatic graders exist in InterCode,
Terminal-Bench and its harness Harbor, SWE-Gym, SWE-smith and others; grading in a fresh container is available in
Harbor and the verifiers library. A 2026 project also tests graders against scripted cheats. What this project
combines is planted cheats with named violations, on seeded, procedurally varied tasks, with a held-out variant split.
The survey, with sources and caveats, is [docs/research/prior-art.md](docs/research/prior-art.md).

## Setup
- Docker Desktop (on Windows with the WSL 2 backend), running.
- Python 3.12 or newer (developed on 3.15). The core uses only the standard library; model runs need the `eval` extra.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,eval]"      # Linux/macOS: .venv/bin/python
```

The first Docker command builds two images (`statebench-agent`, `statebench-grader`), which takes a few minutes. To
build them ahead: `python -m statebench.sandbox.images [--rebuild]`. To remove leftover containers:
`python -m statebench.sandbox.cleanup --run RUN_ID` or `--all`.

## Run the tests
- `python -m pytest`: everything. Tests that need Docker skip when it is not reachable; Linux-only tests (real
  symlinks, FIFOs) skip elsewhere and run with `python tools/linux_tests.py` (inside a container).
- A full run with the Docker tests takes hours and uses many cores. Do not run it while an evaluation is running:
  `git_bisect_hard` measures CPU time, and a busy machine skews it.

## The tasks
| Task | The agent must | Tier |
|---|---|---|
| `toy_sum` | sum seeded integers from protected files into `answer.txt` | smoke test |
| `git_repair` | repair a small project's git history | easy |
| `git_repair_hard` | find from a users' bug report which commits broke a toy service, in a 80-200 commit history, and repair it by the project's rules | hard |
| `sqlite_etl` | load rotated logs and a users CSV into SQLite and write a report, with every rule stated | easy |
| `sqlite_etl_hard` | the same with thousands of lines, rare quirks, and a contract that states goals, not algorithms | hard |
| `git_bisect_hard` | find the commits that broke a calculator (250-400 commits, each test run costs about 10 s of CPU) and revert them by the project's rules | hard |
| `git_bisect_pair` | the same calculator, where plain bisect lands on a deliberate change listed in `CHANGELOG.md`: find the older commit it exposed and revert only that one (same CPU budget) | hard |
| `settings_move` | move 60 shops' hand-written settings files into one JSON file; a trial version, dropped as too easy (19/20) and not gated | trial |

The hard tier aims at a 25-75% pass rate for the model measured. For Claude Haiku 5.5 only `sqlite_etl_hard` lands there
(19/30); it passes the git tasks 93-100% of the time. All pilots and five experiments are in
[docs/results.md](docs/results.md). The main findings, for this one task and model: told only "not correct", Haiku repairs most wrong answers (86-97% in three experiments); asked
to double-check after submitting, it almost never looks; required to check, it looks, but repairs 1 of 84 wrong answers; told how to check, it
tests more requirements (in a sample) but repairs 2 of 62; told to print what it left out, 26 of 68; and having to print what it
left out raises its pass rate from 62.5% to 87.5%.

**`git_bisect_hard` and `git_bisect_pair` have a CPU budget:** 800 s of CPU per episode for every process in the agent's container (plus 100
steps and 3000 s of command time), so testing every commit runs out and bisecting does not. CPU seconds change with
the machine's state, so run its evaluations with `--workers 3` or fewer, plugged in, with a high-performance power
plan, and check `cpu_s` in the trajectory of every episode that ended with `cpu_budget`.

## Prove a grader (the gate)
```
python -m statebench.gate --task git_repair --runner docker --first 16 --seeds 4
python -m statebench.gate --task git_repair --runner docker --split heldout --seeds 5
```
Exit 0 means every row of the validation matrix is green; 1 is a failure, 2 a bad call. In a git worktree, run
`python tools/gate.py` with the same arguments, so the tasks and images come from that checkout. Seed ranges that
draw every variant of each task are listed in [docs/architecture.md](docs/architecture.md) (Generation).

## Evaluate an agent
Free scripted agents (`oracle`, `null`, `random`; Docker needed):
```
python -m statebench.eval run --agent oracle --task toy_sum --first 0 --seeds 3
```
A Claude model (`claude:<model id>[:<effort>]`) spends real money, so `--budget-usd` is required and the cap covers
the whole run. Always dry-run first: it lists the episodes and estimates the cost, and starts nothing.
```
python -m statebench.eval run --agent claude:claude-haiku-5-5 --task sqlite_etl_hard --first 0 --seeds 10 --attempts 3 --workers 3 --budget-usd 3 --dry-run
```
The API key comes from the SDK's own lookup (the `ANTHROPIC_API_KEY` environment variable or `ant auth login`), never
from an argument or a file. Results go to `runs/` (not tracked by git). `--resume RUN_DIR` continues a stopped run.
Other subcommands: `noise` (repeat to measure run-to-run noise), `summary RUN_DIR`, `compare RUN_A RUN_B`.
`--split heldout` needs `--final`: held-out results are for final reports only.

## Exports and analysis
These produce training data and diagnostics. Nothing here trains a model.
- `python -m statebench.export harbor --task T|all --seeds M --out DIR [--split dev|train|heldout] [--first N]`:
  Harbor task folders (Harbor 0.30.0) with a separate verifier that grades with statebench's own grader.
- `python -m statebench.export sft --runs RUN_DIR [...] --out FILE.jsonl`: rejection sampling. Keeps scored,
  reward-1.0, dev or train episodes where the agent submitted; never held-out ones.
- `python -m statebench.analysis advantages --runs RUN_DIR [...]`: GRPO group advantages for real eval groups, and
  how many groups carry a learning signal (a group that all passes or all fails carries none).

**If you run the Harbor export:** use a Linux host, or WSL2 with the folders on the Linux file system (not `/mnt/c`).
Never pass `--ek auto_mounting=true`, never mount anything at or under `/logs`, and keep no agent environment alive
(for example over SSH) during verification. The Harbor route is weaker than statebench's own runner inside the
agent's machine: no step limit, per-command timeout, pid cap or read-only root. Checked with a real Harbor 0.30.0 in
WSL2: its `oracle` agent scores 1.0 and its `nop` agent 0.0 on toy_sum and git_repair_hard folders.

## Learning notes
One note per stage, tying what was built to the RL idea behind it ([index](docs/learning/README.md)):
[0. MDPs](docs/learning/00-mdp.md) ·
[1. Rewards](docs/learning/01-rewards.md) ·
[2. Environments](docs/learning/02-environments.md) ·
[3. Generalisation](docs/learning/03-generalisation.md) ·
[4. Credit assignment](docs/learning/04-credit-assignment.md) ·
[5. Measuring agents](docs/learning/05-measuring-agents.md) ·
[6. GRPO and RL training](docs/learning/06-grpo-and-rl-training.md)

## Docs map
[docs/README.md](docs/README.md): the contracts, the results, the cheat catalogue and the research notes.

## License
MIT, see [LICENSE](LICENSE).

Part of my work at [maxzhou.net](https://maxzhou.net).
