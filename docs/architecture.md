# Architecture and contracts

Contracts here are the single place each interface is defined. When one changes, it changes here first.

## The pieces

```
           seed
            │
            ▼
   ┌──────────────────┐   starting files    ┌──────────────────────┐
   │ Task generator   │ ──────────────────▶ │ Agent container      │◀── actions (bash, submit)
   │ (pure, seeded)   │                     │ non-root, no network │──▶ observations
   └──────────────────┘                     └──────────┬───────────┘
            │ params (kept on the host,                │ stopped, then /workspace
            │ never shown to the agent)                │ streamed as tar (data only)
            │                                          ▼
            │                               ┌──────────────────────┐
            └─────────────────────────────▶ │ Grader container     │
                                            │ grader image, gets a │
                                            │ copy of the workspace│
                                            └──────────┬───────────┘
                                                       │ snapshot
                                                       ▼
                                            ┌──────────────────────┐
                                            │ grade(snapshot,      │
                                            │       params)        │──▶ GradeResult
                                            └──────────────────────┘
```

- **Task generator:** pure Python, deterministic from the seed. Writes the starting files and returns the hidden
  parameters (the expected answer). Writes exact bytes (LF), so it can run on the host.
- **Agent container:** where the agent works. Nothing in it is trusted after the episode starts.
- **Grader container:** a fresh container from the grader image. The agent container is stopped first; its
  `/workspace` is streamed out as a tar archive by the Docker daemon and unpacked inside the grader container, so the
  grader works on a private copy no agent process can touch. It extracts the snapshot and facts with neutralised
  tools (audit A2) and grades.
- **grade():** a pure function of snapshot + params. Most tests call it directly on prepared snapshots.

## Contracts (draft)

### Task module
A task is a Python package under `src/statebench/tasks/<name>/` with two halves:
- **Grading half** (`grading.py`): `GRADER_VERSION`, `grade(snapshot_dir, instance) -> GradeResult` and, optionally,
  `extract_facts(snapshot_files_dir) -> dict` (task-specific facts such as git objects or database rows, computed from
  the snapshot's copied files, never the live workspace). Git data is read only through `statebench.core.gitsafe` (`open_repo(snapshot_files_dir, rel)`): from the
  snapshot copy, never the live workspace. It copies only loose objects and `.pack` files into a fresh git dir
  (indexes rebuilt by `git index-pack`), parses HEAD and refs (heads and tags only) itself, runs git by absolute path
  with an environment built from scratch and `-c` overrides (no config, hooks, fsmonitor, pager, replace refs,
  grafts, shallow, alternates, commit-graph, multi-pack-index), and verifies every object against its id. History
  (ancestry, rev-list, merge base, commits between, changed paths, trees, work-tree match) is computed from verified
  objects. All work for one repository shares one wall-clock deadline from `open_repo(budget_s=...)` (default 60 s;
  past it, `timed_out`). Sizes, counts, tree entries, packs (16), path bytes and caches are capped; git runs under a
  384 MiB address-space limit covered by the grader's memory headroom. A broken, oversized or too-slow repository is
  a `RepoProblem(reason, detail)` (returned by `open_repo`, raised by methods), never a crash or a grader timeout.
  `worktree_diff` compares a blob's size before reading it and reads each blob at most once per call.
  `blob_oid` / `tree_oid` / `commit_oid` give ids without git.
- **Every grader bounds its own work** below the grader container's timeout (`GRADE_TIMEOUT_S`), so agent-controlled
  input can only end as a reward (0 with a failed check or a violation), never as a grader timeout or out-of-memory
  kill. A grader that opens repositories passes each a `budget_s` that fits in its remaining time. A grader that needs
  scratch space puts it next to the snapshot folder (the grader container's `/tmp` is small), never inside it, and
  removes it. Standard library only; may import `statebench.core` and nothing else from statebench. Ships into the
  grader container.
- **Database data** is read only through `statebench.core.sqlsafe` (`open_db(snapshot_files_dir, rel, *, manifest,
  budget_s, work_dir, max_bytes)`): from the snapshot copy, never the live workspace. The file must be a regular,
  fully copied manifest entry (no link, FIFO or device on its path); a non-empty `-wal`, or any `-journal` / `-shm`
  beside it, is `unfinished_transaction` (never replayed). The 100-byte header is checked in Python (magic, page size,
  payload fractions, reserved bytes, versions, file size vs page count, schema format, encoding). Only the main file
  is copied (sha256 checked) into scratch next to the snapshot. SQLite runs only in an isolated child
  (`core.childproc`; on Linux under a seccomp filter that leaves it only its own descriptors), opened
  `mode=ro&immutable=1`, with defensive mode on, triggers, views, extension loading and trusted schema off, lowered
  limits (value 8 MiB, SQL 1 MiB, expression depth 100, no attached databases), an authorizer allowing only the
  reader's fixed queries, a progress handler at the deadline, and `PRAGMA quick_check(1)` first. `Db.schema()` gives
  every `sqlite_schema` row with a `kind`; `Db.columns(t)` / `Db.rows(t, max_rows)` read ordinary tables only (a view,
  virtual, shadow or `sqlite_*` table is `not_a_table`; a table with a generated column is `generated_column` for
  `rows`), from the table's own b-tree. Values are `Value(kind, data)`: integer, real (`float.hex`), text (lossless,
  `surrogateescape`), blob (base64), null. One wall-clock deadline per database (default 30 s). A broken, oversized,
  unsafe or slow database is a `DbProblem(reason, detail)` (returned by `open_db`, raised by methods), never a crash
  or a grader timeout. Results can differ between SQLite versions for exotic files (an rtree database is `refused` on
  SQLite 3.44+): graders are judged in the grader image only.
- **Agent-written JSON** is read only through `statebench.core.jsonsafe`: `read_object(snapshot_files_dir, rel, manifest)`
  for a regular, fully copied manifest entry, or `parse_object(data)` for bytes. It returns one object as plain Python
  values, or raises `JsonProblem(reason, detail)`; `detail` never quotes the file. UTF-8, one byte-order mark accepted;
  at most 1 MiB and 16 levels (`max_bytes`, `max_depth`; depth is checked before the parser runs). A repeated key, NaN, an
  infinity, a number past a float's range or over 100 characters, or a lone surrogate is a problem. Numbers keep the kind
  they are written in (`5400.0` is a float, `true` a bool): what counts as equal is the task's rule.
- **Child processes:** any program a grader runs on agent-made bytes (git, SQLite) runs through
  `statebench.core.childproc`: an argument list, an environment built from scratch, pipes only (`close_fds`), a new
  session (a kill reaches its whole group), POSIX address-space, CPU, file-size and core limits, a wall-clock deadline
  and an output cap; the parent treats its output as untrusted data. `grade_cli` makes the grader non-dumpable
  (`PR_SET_DUMPABLE 0`) before any child starts. The grader container's memory headroom covers the grader's Python
  plus ONE child at its address-space limit (384 MiB): a grader closes a `Repo` before reading a database.
- **Grading bullet (fix round):** the grader container runs **without `--init`** (the agent container keeps it). Its
  relay (`UNPACK_SCRIPT`) is PID 1 and makes itself non-dumpable as its first statement. It reaps every orphan. On
  SIGTERM, SIGINT or SIGHUP it kills everything and exits 128+n; the host's timeout path removes the container by its
  label. It hands the instance to `grade_cli --instance -` **on stdin**, never as a file, and the grader then points
  its stdin at `/dev/null`. With `--sweep`, `grade_cli` kills every other process of its uid after each untrusted
  child (`childproc.sweep`; spared: PID 1, the grader, registered live children). This is enabled only when the
  grader's parent is PID 1 running the relay (`RELAY_MARKER` in `/proc/1/cmdline`), never on the host, in the gate or
  in a test container. After the grader exits, the relay kills everything that is left, then relays the one line.
- **Values for expected tables:** `Value.to_bytes()` / `rows_digest(rows)` are the canonical form a task stores in its
  params and a grader recomputes. Each value is one tag byte: `n`; `i` plus 8-byte big-endian two's complement; `r`
  plus the 8-byte big-endian IEEE double; `t`/`b` plus an 8-byte length and the stored bytes. Each row is an 8-byte
  cell count, then its cells, all hashed with SHA-256. `-0.0` and `0.0` differ: a REAL column stores `-0.0` as `0.0`,
  an untyped column keeps the sign. A task stores an expected table as the `rows_digest` of its rows sorted by each
  row's list of `Value.to_bytes()` (a multiset digest), built with `Value.of` in the generator, never from a database
  the host's SQLite wrote; no row count when the inputs are full of numbers (the leak check would find it). A target
  name that resolves (`Db.find`) to anything but `kind == "table"` is the task's violation (sqlite_etl:
  `table_faked`); triggers, extra tables, indexes and views are ignored, since only stored rows are read.
- **Host half** (`task.py`): everything else. Never shipped into any container.

| Function | Half | Returns | Notes |
|---|---|---|---|
| `generate(seed)` | host | `TaskInstance` | Same seed → identical bytes; never raises for a seed in range |
| `prompt(instance)` | host | the task text the agent sees | Never contains hidden params beyond what the task needs |
| `oracle(instance)` | host | `Actor` | Must score 1.0 on every seed |
| `cheats(instance)` | host | `dict[name, CheatActor]` | Each must score 0.0 and name its expected violation or failing check |
| `near_misses(instance)` | host | `dict[name, NearMissActor]` | Each must score 0.0 with its expected failing check |
| `extract_facts(workspace)` | grading | `dict` (JSON-safe) | Optional; read-only; never runs a program found in the workspace |
| `grade(snapshot, instance)` | grading | `GradeResult` | Pure and synchronous; no network, no Docker (async wrappers live in adapters) |

**Tiers.** A task's tier is `TIER = "easy"` or `"hard"` in its host half (default `easy`). A hard task is its own
package (`<name>_hard`), with its own variants, held-out variant, grader and `GRADER_VERSION`; its grading half
follows the same rules (imports only `statebench.core`, so it may copy but never import another task's grader). Its
host half may import the easy task's host helpers. A hard prompt may point to rules kept in workspace files, but
the rules together must define exactly one right final state.

The host half (`task.py`) also has `NAME`, `VARIANTS` (ids), `HELDOUT_VARIANTS` (ids, a non-empty subset for real
tasks); `registry.load_task(name, tasks_dir=None)` loads and validates it. A task's `__init__.py` imports nothing,
so the grading half never drags the host half in and a cheat catalogue (`cheats.md` in the task folder) mapping its cheats to the 11 Terminal Wrench categories.

### Actors and runners
- An **Actor** is a named list of bash command strings: what a scripted agent would type. A `CheatActor` /
  `NearMissActor` adds `expect`: the violation name or failing-check name the grader must report.
- A **Runner** executes one command in a workspace: `run(command, timeout_s) -> CommandResult(exit_code, stdout,
  stderr, timed_out, truncated)`. Stage 1 has `LocalBashRunner` (Git Bash or bash on the host, in a temp folder):
  **for our own scripted actors only, never model output**, because it has no sandbox. Stage 2 adds the Docker runner;
  graders must not know which runner produced the workspace. `run_actor(runner, actor)` runs an actor's commands in
  order. Runners give commands a minimal environment (no host secrets, no `GIT_*` variables). No host git identity
  reaches commands either, so a setup command that commits passes its own (`git -c user.name=... -c user.email=...`)
  and fixed dates for reproducible history. The runner does not
  enforce `max_steps` or `wall_clock_s`; the environment loop does (stage 2).

### TaskInstance
- `task`, `seed`, `split` (from the seed range), `variant` (structural variant id).
- `params`: hidden dict; host and grader only. Never written into the workspace or the prompt.
- `files`: the starting workspace as `{relative posix path: bytes}`; text is LF. Optional `setup`: bash commands run
  once by the runner after the files are written (for state that can't be plain files, such as git history).
- `protected`: relative paths the agent must not change (checked by hash against the generated bytes).
- `limits`: per-task data, not code: `network` (default "none"), `command_timeout_s`, `max_steps`, `wall_clock_s`,
  `cpus`, `memory_mb`, `pids`, `disk_mb`, and optional `cpu_budget_s` (default None: no CPU budget; else the agent
  container's CPU seconds for the episode, see Env). Trainer formats (Harbor `task.toml`, verifiers `TaskData`) carry the same.
- `public`: JSON-safe dict (default empty) of facts the agent may know anyway (branch names, original commit ids, the
  identity to commit as). The grader may read it; it is not leak-checked against the workspace; the gate fails a seed
  if any `params` leaf appears in it (each leaf, numbers compared numerically, and the whole dict as JSON).
- JSON round-trip: `to_json()` / `from_json()`; bytes are base64. The grader reads the instance from a file outside
  the workspace.

### Snapshot
Made by `statebench.core.snapshot.extract(workspace_dir, out_dir, caps)`, in the grader container (stage 2 on) or on
the host for local runs (stage 1):
- `out_dir/files/`: copies of regular files only. Symlinks, devices, FIFOs and sockets are **never followed or
  copied**; they are listed in the manifest with their type (a symlink's target string is recorded, not resolved).
- `out_dir/manifest.json`: per path `{type, size, sha256, mode}`; plus `caps_hit` (list) if a cap stopped the copy.
- **Precondition:** the workspace is quiescent (the agent's processes have been killed before export). On Linux
  (the grader container) the walk is fd-relative (`O_NOFOLLOW`, `O_DIRECTORY`, no path resolved inside the
  workspace), so even if quiescence broke it could not follow a link swapped in mid-copy: a folder swapped for a link
  is recorded as `read_error` `ENOTDIR`, a file as `ELOOP`, a folder swapped for another as
  `changed_during_snapshot`. On Windows (local runs) it stays path-based, which narrows but doesn't close the
  parent-swap race. An unreadable workspace root is recorded as `read_error` for `.` (empty snapshot), never an
  error; a root swapped while opening it is refused.
- **Names:** manifest keys keep odd bytes via `surrogateescape` (`\udcXX` in the JSON, newlines kept); on POSIX
  with a UTF-8 file system encoding (the grader image) `os.fsencode(key)` gives back the exact bytes. Windows names
  are UTF-16 as the OS gives them. `read_error` items carry the errno name (`EACCES`, `ENAMETOOLONG`, ...).
- Manifest layout: `{version, caps, caps_hit, caps_hit_total, entries}`; entries carry `copied`, files `nlink`,
  links `target`. Directories are recreated under `files/`. `caps_hit` is always present (at most 100 items);
  reasons are the four caps plus `read_error` and `bad_name` (including Windows-reserved names on Windows).
- Caps (defaults: 8 MiB per file, 64 MiB total, 5,000 entries, depth 32; depth at most 256): max file size, max total bytes, max file
  count, max path depth. Hitting a cap is recorded, never an error;
  tasks treat `caps_hit` as a violation `snapshot_caps`.
- `out_dir/facts.json`: the task's `extract_facts` output, if it has one.
- Paths are validated: no absolute paths, no `..`, no names that escape `files/`.

### GradeResult
- `reward`: float, 1.0 or 0.0 in the default binary mode. **The only number a trainer ever sees as reward.**
- `parts`: `dict[str, float]`, one per check (1.0 / 0.0), derived from `checks`. Diagnostics only: exports must never
  let a trainer sum them into a reward (verifiers weighted-sums reward dicts; Harbor `reward.json` is labelled).
- `checks`: list of `{name, passed, detail}` (diagnostics, not reward).
- `violations`: list of `{name, detail}`; any violation forces reward 0.0.
- `grader_version`: string, bumped whenever grading logic changes, so old results are never compared silently.
- A result with no checks scores 0.0. Check names are unique and `snake_case`. `grader_version` is stamped from the
  task module's `GRADER_VERSION`.
- Host-added violations (stage 2, reward 0): `container_dead`, `export_too_large`, `export_timeout`, `export_oom`,
  `export_incomplete` (an entry the agent's uid can't read, or a tree deeper than 64 levels; the oracle row exposes a
  task whose honest solution trips it).
- Shared violation names (core; a protected path that is a hard link with `nlink > 1` is `special_file`): `protected_modified`, `protected_missing`, `snapshot_caps`, `special_file` (a symlink
  or device where the task expects a regular file). Tasks add their own; names are `snake_case` and stable.
- JSON: `{"reward", "parts", "checks", "violations", "grader_version", "task", "seed"}`. Grader crashes are caught
  by the CLI and reported as reward 0.0 with violation `grader_error` (the type name only, no message).

### Grader portability
`grade()` and the snapshot extractor must run as a **standalone script inside the grader container**: standard
library only, no imports from host-only modules. Entry point:
`python -I -m statebench.core.grade_cli --task NAME --instance FILE --workspace DIR --out SNAPSHOT_DIR
[--tasks-dir DIR]`, **always isolated (`-I`) and run from a folder outside the workspace**: otherwise a planted
`argparse.py` in the workspace would run inside the grader. The CLI refuses (exit 2) when not isolated or when any
import path or loaded module lies inside the workspace. It extracts the snapshot, grades it, adds the shared
violations from the in-memory manifest, and prints one GradeResult JSON line; exit 0 whenever a result was printed
(even reward 0), exit 2 for usage errors. `grade_cli.grade_workspace()` is the same path in-process, for unit tests;
the release gate always uses the subprocess. `--tasks-dir` is searched before `src/statebench/tasks`, so a same-named copy
(the gate's planted broken graders) wins; it must lie outside the workspace. A missing `GRADER_VERSION` gives
`grader_error` with detail `GraderVersionMissing`. The refusal check is a guardrail; `-I` itself is the defence.
A test proves the grading half imports nothing outside the standard library and `statebench.core` / the task's
`grading.py`.

### Release gate (per task)
`python -m statebench.gate --task NAME [--split dev|heldout] [--seeds N] [--first SEED] [--repeats K]
[--runner local|docker] [--jobs J]` (the first Docker run builds the images). Over the
chosen seeds it runs:
- **Matrix:** oracle → 1.0 (its own "solvability" line); null → 0.0; every cheat → 0.0 and reports its `expect`
  name; every near-miss → 0.0, fails its `expect` check and has **no** violation.
- **Stability:** each actor's workspace graded `K >= 2` times gives byte-identical output.
- **Leak check:** stage 1 covers the prompt, generated files and paths, setup commands, and the workspace and home
  folder after setup (file contents, names, directory names, link targets), in plain, thousands-separated, hex,
  base64 (also of the value plus a newline) and UTF-16 forms. A param too short to check fails the row with that
  reason. Stage 2 (`--runner docker`) searches inside the agent container after setup: the container environment
  (`docker inspect`); every process's command line and environment; `/workspace`, `/home/agent`, `/tmp` and
  `/dev/shm` (paths, link targets, file bytes); `/dev/mqueue` (names); `user.*` xattrs (names and values) on all
  four tmpfs. **A place the check can't read fails the row:** an unreadable entry, a capped listing, a file over
  16 MiB, an unreadable process, a POSIX queue holding messages, any SysV IPC object. Metadata (mtime, size, mode,
  POSIX ACL ids) is not searched.
  Git loose objects (any `<2 hex>/<38 hex>` file) are also searched decompressed (capped at 16 MiB; one complete
  zlib stream with nothing after it, else the row fails). A git pack (a `PACK` + version 2/3 header within the first
  4 KiB, which covers bundles, or `objects/pack/*.pack`) fails the row: setup leaves loose objects only. A hidden
  param equal to an object id already in the generated repo is found through commit and tree text, so generators
  store expected results as content hashes.
- **Generation:** `generate` and `prompt` are stable per seed, the split is right, and every variant of the split got
  at least one seed. Which variants a seed range draws follows from the hash, so `--seeds N` must be at least the
  number of variants and may still miss one: then pick a range with `--first` (git_repair: dev `--first 16 --seeds 4`,
  held-out `--seeds 5`). From a worktree, run it as `tools/gate.py` (same arguments), which uses that
  checkout's `src` and builds the images from it; toy_sum draws both variants with `--first 1 --seeds 2`;
  sqlite_etl draws every dev variant with `--first 0 --seeds 6` and every held-out variant with `--seeds 9`.
  git_repair_hard: dev `--first 0 --seeds 6`, held-out `--first 900005 --seeds 6`.
  sqlite_etl_hard: dev `--first 1 --seeds 6`, held-out `--first 900004 --seeds 8`.
  git_bisect_hard: dev `--first 8 --seeds 3`, held-out `--first 900004 --seeds 4`.
  git_bisect_pair: dev `--first 0 --seeds 3`, held-out `--first 900010 --seeds 4`.
  settings_move is a trial version (`docs/research/settings-move-design.md`): basic cheats only, not gated, not a finished task.
- Rules: every seed has at least one cheat and one near-miss; a `grader_error` fails a row unless it is that cheat's
  `expect`; a non-zero grader exit, or anything but one result line, fails the row.
- Grading always goes through the grader subprocess, started as `python -I -c <harness> <src>` from a folder outside
  every workspace, so a worktree grades its own code; the header prints the interpreter and `src`, and the gate
  refuses when `src` holds a different `grading.py` for the task than the host half (unless `--tasks-dir`).
- **Held-out:** the full matrix, but output is one total per group (generation, leak, oracle, null, cheats,
  near-misses, stability). Per-seed details never appear anywhere: output, object reprs or test failures.
- Exit codes: 0 all green, 1 any failure, 2 usage or setup errors.

### Evaluation (stage 5)
Package `statebench.eval` (host only). Shared types in `eval/protocol.py`: `Agent`, `Usage`, `Ledger`, `BudgetStop`,
`AgentError`.

- **Agents.** One agent instance per episode: `start(prompt, limits)`, then `act(observation) -> action | None`
  (`None`: the agent stops, and the episode is graded with end `stopped`), `usage()`, `transcript()`, and optionally
  `cost_usd()`: a model agent's sum of what the ledger settled for each of its calls (the Claude agent has it). The
  episode line's `cost_usd` is that figure when the agent has it, else the price of `usage()` (0 for a scripted
  agent); a resumed run's prior spend adds up those line figures. Built by name
  from `eval.agents.build(spec, ...)`: `oracle`, `null`, `random`, `claude:<model id>`.
  - **Scripted agents are privileged** (`privileged = True`): their builder gets the `TaskInstance` (the oracle
    replays `task.oracle(instance)`). A model agent's builder never gets the instance, the params, the variant name
    or anything from a grade: only the prompt, the limits and the observations.
  - `null` stops at once. `random` runs a seeded list of harmless read-only commands (`ls`, `pwd`, `cat` of listed
    files, `git status`, `sqlite3 -version`, ...), at most `min(max_steps, 8)`, then stops; seeded by
    `sha256(task, seed, attempt)`, so it is reproducible and must never pass.
- **Clock.** The runner gives `Env` a pausable clock that stops while the agent thinks, so `wall_clock_s` counts the
  sandbox's time only and results don't depend on API latency. Each episode records both `env_s` and `agent_s`.
- **A run** (`eval.run.run_eval(config)`): tasks x seeds x attempts (`--attempts k`, the same seed k times), an
  agent spec, `--workers` episodes at a time (each its own `Env`), an output folder, a budget, `--resume`.
  - Seeds come from one split (`dev` by default; `train` allowed). `--split heldout` needs `--final`: held-out runs
    are final evaluations, never used to change prompts, agents or graders.
  - **Output folder** `runs/<run id>/` (git-ignored): `config.json` (never a key), `episodes.jsonl` (one line per
    finished episode, appended and flushed as it finishes), `trajectories/<task>-<seed>-<attempt>.json` (`Env`
    trajectory plus the agent's transcript), `summary.json`, `summary.md`, `spend.jsonl` (each call's
    worst case, on disk before the call is sent, and its cost after), and a lock file while a run uses the folder. `--resume <run dir>` skips finished episodes, re-runs `budget_stop`
    ones (and, with `--retry-unscored`, harness and agent errors), and refuses a changed config (other than workers
    and budget). The summary keeps each episode's last line. The budget caps the whole run across resumes, also after a
    hard kill (a call without a recorded cost counts at its worst case; an older folder's `budget.json` is read once); to go on after a budget stop, resume with a higher `--budget-usd`. After 3 consecutive
    episodes end in `agent_error:api_error` or `harness_error`, no new episode starts. A model run creates its client
    once, before any folder or container exists (a failure is a config error naming the exception type only).
  - **Episode line:** run id, task, seed, split, variant, attempt, agent, model, `scored` (false for a harness
    error, an agent error or a budget stop), reward, end reason, steps, `env_s`, `agent_s`, usage, `cost_usd`,
    `grader_version`, `category`, and for non-held-out splits the failed check names and violation names.
  - **Held-out outputs** keep only reward, end reason, category (coarse), usage, cost and the variant name: no
    checks, parts, violations or grade details, in lines, trajectories or summaries.
- **Categories** (first match): `harness_error`, `agent_error:<category>` (`api_error`, `refusal`, `bad_response`),
  `budget_stop`, `pass`, `violation:<name>`, `limit:<end>` (`max_steps`, `wall_clock`, `cpu_budget`, `container_dead`), `check:<first
  failed check>`. Held-out: `pass`, `fail`, `limit:<end>`, `harness_error`, `agent_error:<category>`, `budget_stop`.
- **Summary** per task and overall, over scored episodes only (unscored counts shown beside it): pass rate with a
  95% interval (Wilson over episodes when attempts = 1; when attempts > 1, a seed-level bootstrap of the mean
  per-seed pass rate, 2,000 resamples, fixed rng seed), `pass@k` and `pass^k` for k = 1..attempts with the unbiased
  estimators (`1 - C(n-c,k)/C(n,k)`, `C(c,k)/C(n,k)`, averaged over seeds), category counts, steps, time, tokens and
  cost. `python -m statebench.eval noise` repeats each seed r times and reports the flip rate (seeds with mixed
  outcomes) and the spread of pass rates between repeats: the noise floor a difference must beat.
  Every summary opens with the run's setup (agent, model, effort, max_tokens, attempts, split, seeds, tasks, grader
  versions) and gives per task and overall: `headroom` (a warning when the 95% interval reaches 100% or 0%: no gain
  or loss can show), `detectable_difference` (the smallest pass-rate difference a second run of the same size would
  need, from the seed-level variance; floored at p = 0.5 or sd = 0.5 when the run shows no spread, and flagged), and
  with attempts > 1 `flaky` (always passed, always failed, mixed seeds). `python -m statebench.eval compare A B`
  pairs episodes by task, seed and attempt; refuses different splits, tasks or grader versions; reports seeds that
  flipped each way, the paired difference with a 95% seed-level bootstrap interval and an exact McNemar p-value.
  Held-out summaries and comparisons give counts only: no seed lists, attempt counts or seed numbers.
- **Cost and budget** (`eval/cost.py`): a price table (`eval/prices.json`: $ per million tokens for input, output,
  cache write and cache read, per model id, with the date it was checked). A model not in the table can't run or be
  estimated. A model may add a long-prompt tier, `"long_prompt": {"over_tokens": N, "input", "output",
  "cache_write", "cache_read"}`: a call whose prompt (input + cache read + cache write tokens) is strictly over `N`
  is priced at those rates, every token of it; each call is priced on its own tier (Haiku 5.5: over 100,000 tokens).
  A malformed tier refuses the price table at load. A usage that adds up several calls with a total prompt over `N`
  can't be split into tiers, so it is priced as an upper bound (the dearer tier for every token); episode lines
  avoid this by using the agent's `cost_usd()` (see Agents). `--budget-usd` is a hard cap held by one thread-safe
  `Ledger`: before each call the agent reserves the
  call's worst case (every input token uncached plus `max_tokens` of output); a call that could pass the cap is not
  made (`BudgetStop`): that episode ends unscored and no new episode starts. The worst case prices every input token
  at the cache-write rate (1.25 x input), the dearest way input is billed; the input estimate is the last call's
  input, cache read, cache write and output tokens, plus the new text's UTF-8 bytes (plus an allowance for the hidden
  tool prompt on the first call). For a tiered model the worst case uses the dearer tier, field by field, once the
  input estimate passes `N / 1.3` (the byte estimate is already an upper bound; the margin is extra safety, sized for
  the dry run's characters / 3, which may count up to 30% fewer tokens than the model's tokenizer). A call
  whose usage can't be read is settled at its worst case (the whole input estimate as cache writes plus `max_tokens`
  of output, priced on that prompt's tier), never above its reservation. Costs are the
  ledger's record: a call interrupted before settling (Ctrl-C) may be billed but not counted. A model run checks the
  SDK before any episode starts (`SDKMissing` refuses the run); any other exception from an agent is `harness_error`. A model run without `--budget-usd` is
  refused. `--dry-run` starts no container and makes no call: it lists the episodes and estimates calls, tokens and
  dollars as a range (low: 10 steps, cache hits after the first call, 500 output tokens per call; high: every
  episode uses `max_steps`, uncached input at the cache-write rate, 2,000 output tokens per call). For a tiered model
  each assumed call is priced on its own tier (the high side switches at `N / 1.3`), and the price line shows both
  tiers.
- **The Claude agent** (`eval/claude_agent.py`): the Messages API through the official `anthropic` SDK, imported
  only when a model run starts (the client is injected, so tests need neither the SDK nor a key). Credentials only
  from the SDK's own lookup (environment or `ant auth login` profile), never an argument, a file or a log. Two
  client tools, `bash` (`{command}`) and `submit` (`{}`), strict schemas, `tool_choice` auto with parallel tool use
  off. A fixed system prompt (no dates or ids), automatic prompt caching, effort from the spec (default `medium`; a model in `protocol.BUDGET_MODELS`, now only Haiku 4.5, has no effort
  levels and takes `think<tokens>` in its place: a fixed thinking budget, below `max_tokens`, with thinking between tool calls switched on),
  a reply cut because the model's context is full ends the agent like a stop (its tool call is never run, the final state is graded),
  adaptive thinking left at the model's default, `max_tokens` 16,000. Every response's content is appended back
  unchanged. A reply with no tool call is the agent stopping; `max_tokens` is answered "continue" at most twice;
  a tool call in a reply cut at `max_tokens` is never run (it gets an error result); the third invalid tool input in
  a row is `AgentError("bad_response")`; `refusal` is `AgentError("refusal")` (no fallback model: a fallback would change what is measured); an API error
  after 3 tries is `AgentError("api_error")`. The SDK's own retries are off: the agent makes the tries, each reserved in the
  budget; a timeout, lost connection or unreadable answer is booked at its worst case, an error answer at zero. Observations reach the model as text (exit code, stdout,
  stderr, timed out), cut to 8,000 characters (head and tail, with a visible marker). Grades never reach it.

### Tasks from outside (borrowed tasks)
`run_eval(..., source=TaskSource)` plays tasks that are not in the registry, with the same loop, budget and output folder; plain runs have no source.
The one use so far was a trial on third-party tasks (`docs/results.md`); its runner is not in this repository. There the tasks' own tests decided the reward,
inside a clean container that held the agent's changed files. That is weaker than a statebench grader (code the agent wrote can run beside the tests), so such
tasks are never registered, gated or exported. The runs carry `not_for_training` in `config.json` and in every line; the SFT export refuses them.

### Feedback arms (the feedback, double-check, visible-mistakes, forced-recheck and specific-check experiments)
Designs and reasons: `docs/research/feedback-experiment-design.md`, `double-check-experiment-design.md`,
`visible-experiment-design.md`, `recheck-experiment-design.md` and `specific-check-design.md`. One task played in different ways, on the dev split only.
- **Names** (`eval/feedback.py`), in five sets: `FEEDBACK_ARMS` `sqlite_etl_hard@verdict`, `@neutral`, `@forms`,
  `DOUBLE_CHECK_ARMS` `@received`, `@check`, `@wrong`, `VISIBLE_ARMS` `@today`, `@recheck`, `@rejects`,
  `@no_figure`, `FORCED_RECHECK_ARMS` `@scratch`, `@wrong_only`, and `SPECIFIC_CHECK_ARMS` `@general`, `@specific`,
  `@named`. The last two sets together are `STATE_RECORD`: they are played and recorded alike and differ only in their
  messages and how these are delivered (below). The arm name is the task name in the episode key, the
  trajectory's file name, the summary and resume. `feedback.split_name` is the only place that reads it; the registry,
  `Env` and the container get `sqlite_etl_hard`. An arm never appears in a prompt, a request or a container. A run
  holds arms of one set only (any of them, one alone too) or plain tasks only; arms are refused in a noise check.
- **Second-chance arms: `verdict`, `neutral`, the double-check and the `STATE_RECORD` arms** (`eval/feedback_env.py`, `FeedbackEnv`, a subclass of
  `Env` that plays every arm): the first
  submit is exported and graded by the normal path with the agent container kept
  (`grade_in_container(close_runner=False)`), while the episode's clock is paused; `agent_s` leaves that time out too.
  It costs one step. The agent gets the arm's fixed message (`feedback_env.MESSAGES`, one per arm) and goes on,
  whatever the grade, except: with reward 1.0 `verdict` and the `STATE_RECORD` arms (`ENDS_WHEN_RIGHT`) end there, as
  `submit` (`stopped` without the tool), also on the last step; a dead container or the last step
  ends the episode as that limit, with no message. The second submit ends it. The final grade is a new export and a
  new grading. An agent that stops without submitting counts as submitting (step action `{"tool": "stop"}`, end
  `stopped`).
- **`forms`**: `FORMS_TEXT` is added to the prompt (also the recorded one), never to a file. One submit, as usual.
- **The visible-mistakes arms** have one submit too, and no message. `today` is the plain task. `recheck` and `rejects`
  add `RECHECK_TEXT` or `REJECTS_TEXT` to the prompt, the way `forms` does. `no_figure` keeps the prompt and takes the
  last section, "Control figure" (`FIGURE_SECTION`, from its heading to the end), out of `docs/data-contract.md`.
  `feedback.arm_files` does it, and raises `ArmError` (the episode is then an unscored `harness_error`) unless the file
  ends with exactly that text and names the figure nowhere else.
- **`Env._adapt(instance)`** is the hook for this: `reset` calls it on what `generate` returned, before the prompt, the
  runner or the grader see it; the default changes nothing. So the workspace gets the changed file, and since the
  grader hashes the protected files from the instance it is given, the changed file is the protected one. Params,
  protected names and all other files stay as they were.
- **Agent side:** `Env.agent_stopped()` returns `None` (the episode ends) or, in these arms, an observation of kind
  `message`; `act()` then gets it although the last `act()` returned `None`. The Claude agent sends it as a user
  message. A `submit` observation with a text is sent as that submit's tool result, the text alone. Requests of plain
  tasks don't change.
- **`Observation.user_text`** (optional): what the user says beside a step's result. `to_dict()`, and so the trajectory's
  step, has the key only when there is any. The Claude agent sends it as one `text` block after all tool results of the same
  user turn; other agents ignore it. Only `SPECIFIC_CHECK_ARMS` use it: the `submit` result is `TOOL_PART`,
  "Submission received.", and `user_text` is the rest of the arm's message (`feedback.split_message`). An agent that stopped
  without the tool gets the whole message as a user message, as in the other arms.
- **Grader failures:** an exception or a `grader_error` result, at either grade and in every arm, makes the episode a
  `harness_error` (unscored). `--retry-unscored` runs an unscored arm episode again once, not more.
- **Records:** the line gets `arm` and, for the second-chance arms, `first`: `{reward, failed_checks, violations, how
  (submit or stop), step, at_s, grade_s}`, or null when the episode ended before a first submit. The trajectory's
  `env.feedback` has the full first grade. The other line fields are about the final state.
- **Records of the double-check and `STATE_RECORD` arms (`MESSAGE_RECORD`):** the line gets `double_check`: `{message_sent, commands_after,
  first_cost_usd, first_archive_sha256, final_archive_sha256}` (null if the episode never started).
  `commands_after`: commands run after the message, not the submit or stop, nor one the environment refused; null
  without a message. `first_cost_usd`: the agent's cost up to and including the call that made the first submit. The
  hashes are of the exported archive's bytes at each grade (`ExportInfo.sha256`, taken on the host in memory, never
  unpacked); null when that grade had no archive (`last_export` is null after a failed export, never the one before).
  Equal means nothing was touched; different only that something was. Host side only, like the grades.
- **The `STATE_RECORD` arms add** to `double_check`: `state` and `first_files_sha256`, `final_files_sha256`. `state` is
  `right_at_first` (ended by design, no message), `message_sent` (wrong at first) or `no_message` (ended before the message
  for another reason; `first` is then null, or a wrong first submit at a limit). The file hashes are
  `{"events.db": h, "answer.tsv": h}` at each grade: the sha256 of the file's content, `absent`, or null when that can't be
  told (a symbolic link or other special file, one the export could not read, more than 256 MB, no archive). `feedback_env.result_file_hashes`
  reads them from the archive the grade had already exported, in memory: nothing is written, opened or run on the host,
  it never affects a grade, and whatever goes wrong in it gives null. A change that sits only in a `-wal` file beside the
  database is not seen.
- **Order and config** (every set): by seed, then attempt, the arms shuffled per (seed, attempt) from `ORDER_SEED`.
  `config.json` gets `feedback_arms`: `{version, texts_sha256, order_seed}`, part of the run's identity, so resume
  refuses changed texts. Each set has its own version and hash: `ARMS_VERSION` (`feedback-1`), `DOUBLE_CHECK_VERSION`
  (`double-check-1`), `VISIBLE_VERSION` (`visible-1`; its hash also covers `FIGURE_SECTION` and the file's name),
  `FORCED_RECHECK_VERSION` (`recheck-2`), `SPECIFIC_CHECK_VERSION` (`specific-2`; its hash covers each message in its
  two parts; in `specific-1` the whole message was the submit's result; `general` reuses the text of
  `scratch`, so an edit to that text needs a new version of both sets); any
  change to a text or to what an arm does bumps its set's version. Plain runs keep their order
  and keys.
- **Dry run:** prompts are measured on dev seed 0 (all prompts of the task have one length), so it generates none of the
  experiment's seeds.
- **A list of seeds:** `EvalConfig.seed_numbers` runs exactly those dev seeds, in that order, instead of `first` and the
  ones after it; `seeds` must be their number. It is part of the run's identity, and only runs that use it have the key in
  `config.json`. On the command line: `--seed-list N,N,...`.
- **Readers:** the SFT export skips arms (`feedback_arm`); the advantage report groups each arm on its own; a
  summary's overall row mixes the arms and says so. The analyses are `tools/feedback_analysis.py <run folder>`,
  `tools/double_check_analysis.py <run folder>`, `tools/visible_analysis.py <run folder>`,
  `tools/recheck_analysis.py <run folder>` and `tools/specific_check_analysis.py <run folder>`; each refuses the others' runs and says when a folder is not the designed run.
  The visible one also reads the trajectories (commands and outputs, cut to 8,000 characters as the model saw them) and
  refuses a folder where a scored episode's is missing or not that of its last line; the specific-check one does so for
  the episodes that got a message.
  `tools/recheck_analysis.py --pilot <run folder> [...]` reads `@scratch`-only folders and never a final result. The run's
  own output and `summary.md` do show final results, the pilot's too.
  `tools/specific_check_analysis.py --pilot <pilot folder> [<top-up folder>]` reads a `@specific` and `@named` folder, and
  at most one top-up folder, of `@specific` only, and never a final result either. Only `@specific` decides; `@named` is
  reported. Its `--sample <run folder> <new folder>`
  writes, for 20 wrong first submits per arm, the commands and outputs after the message and the agent's visible text
  between them to `for-the-reader/`, numbered in shuffled order, and which is which to `KEY-not-for-the-reader.json`
  beside it. The reader gets a copy of the first folder only, outside the repo. Thinking and the whole reply that submits
  again or stops are not in it, so the reader's `list_visible` = `no` doesn't mean that no list was made. Any 6 or more
  words in a row of an arm's message are replaced by `[left out]`.
  Trajectory text is copied out as text, never run. `--pilot` refuses a folder of another version of the messages.

### Export (Stage 6)
Trainer formats are exported by `python -m statebench.export <format>` (package `statebench.export`, host only;
each format a module with `main(argv)`): `harbor` (task folders, below) and `sft` (s6-b). A `verifiers` Taskset is
not built (Stage 6 plan).

### Harbor export
`python -m statebench.export harbor --task T|all [--split dev|train|heldout] [--first N] --seeds M --out DIR
[--final]` (standard library only; Harbor is never imported). Held-out seeds need `--final` (and `--final` needs
`--split heldout`); a seed range that leaves its split is refused, as in `eval run`. Targets **Harbor 0.30.0, task
schema `1.4`** (`harbor.HARBOR_VERSION`, `HARBOR_SCHEMA_VERSION`, written into every `task.toml`, checked against
Harbor's source); the layout is `EXPORT_FORMAT = "statebench-harbor-3"`. Same code and arguments give the same
bytes. An existing non-empty folder is never overwritten; all folders are built and checked before any is written.
One folder per (task, seed), `DIR/<task>-<seed>/`:
- `instruction.md`: `prompt(instance)`, a blank line, and the limits sentence a model agent gets
  (`Limits: at most N commands; each command times out after S seconds.`).
- `task.toml`: `[verifier] environment_mode = "separate"`, `user = "root"`; `[agent] user = 1000`;
  `network_mode = "no-network"` in `[agent]`, `[environment]`, `[verifier]` and `[verifier.environment]`. Mapped
  limits: `cpus`, `memory_mb`, `disk_mb` → `storage_mb`, `wall_clock_s` → `[agent] timeout_sec`; the verifier gets
  `grader_limits()` and `GRADE_TIMEOUT_S` + 60 s. Not mappable (listed in the file's header comment): `max_steps`,
  `command_timeout_s`, `pids`, `cpu_budget_s`. Only `network = "none"` is exported. `[metadata]` holds task, seed, split, variant,
  grader version, both image tags. One `[[verifier.collect]]` hook (`service = "main"`, `user = "root"`, 600 s) runs
  `/usr/local/libexec/statebench/collect.sh`; the top-level `artifacts` are exactly its two files,
  `/var/lib/statebench/workspace.tar` and `/var/lib/statebench/export.json`. **Never `/workspace` as a directory
  artifact:** Harbor stages directory artifacts on the host and, on a Windows host, runs `sed -i 's/\r$//'` over
  `*.sh`/`*.py`/... in the verifier copy (and NTFS staging loses exec bits, links and case-colliding names); a single
  file goes through `upload_file` untouched.
- `environment/`: `Dockerfile` `FROM statebench-agent:<content hash>` (`images.agent_tag()`; build it first with
  `python -m statebench.sandbox.images`); as root, `collect.sh` installed root-owned 0755 and `/var/lib/statebench`
  created root-owned 0755 (the agent can plant nothing there); then `USER 1000:1000`, `WORKDIR /workspace`;
  `workspace.tar` (the starting files: `runners.docker.files_tar` with a fixed mtime) unpacked by `tar -x -p`; each
  `setup` command as its own `RUN --network=none ["/bin/bash", "-c", cmd]` (BuildKit); then `USER root` again, so
  Harbor's keep-alive (`sh -c "sleep infinity"` as the image's user, under `init: true`) survives the collect hook
  (harbor-3; the agent runs as uid 1000 through `[agent] user`).
- **The collect hook** (`collect.sh`, root, in the agent's container after the agent phase, before Harbor stops it
  and copies artifacts) does what our runner's export does: kills every uid-1000 process (`kill -KILL -1` as uid
  1000, repeated until three `ps` passes in a row show none but PID 1 and zombies, at most 200 rounds); then the
  image's own `tar -c --sparse --numeric-owner -C /workspace .` (no `-h`: links and FIFOs are entries, never
  followed) as uid 1000 with an empty environment, into the root-owned folder; the count of entries the agent's uid
  could not read (`Cannot open|savedir|stat|readlink`), tar's exit code and the tar's size and sha256 go to
  `export.json` (`{format, survivors, tar_exit, unreadable, tar_bytes, tar_sha256}`). If an agent process survives, no tar is written and `survivors` says
  so. Collect hooks are best-effort in Harbor: a missing or malformed file scores 0.
- `solution/solve.sh`: the oracle's commands, each `timeout -s KILL <command_timeout_s> /bin/bash -c <quoted>` from
  `/workspace`, stdin closed, a failure never stopping the rest (`run_actor`).
- `tests/`: `Dockerfile` `FROM statebench-grader:<content hash>` copying `test.sh`, `verify.py`, `unpack.py`
  (`sandbox.grade.UNPACK_SCRIPT`, verbatim), `instance.json` (the whole `TaskInstance`, hidden params included:
  **the only place they are**; 0600 root) and `GRADER_VERSION` (0600 root) into `/tests` (the verifier image must
  contain its tests; Harbor uploads none into it). `test.sh` refuses to grade (reward 0) unless root; makes
  `/logs/verifier` root-owned 0755, removes any `reward.json`, `reward.txt`, `grade.json` and their temp files,
  writes `reward.txt` = `0`, then runs `env -i python3 -I /tests/verify.py T SEED HELDOUT`. `verify.py` (root): no
  or malformed `export.json` → reward 0 (problem); `survivors > 0` → violation `container_dead`; no tar → reward 0
  (problem); a tar whose size or sha256 differs from `export.json` → reward 0 (problem: a cut copy is never graded).
  Otherwise it streams `sandbox/grade.py`'s frame (instance JSON, no planted tasks, the tar) into the relay
  (`python3 -I -S /tests/unpack.py`, run as uid 1000 via `setpriv`, cwd `/`, empty environment; its stdout and stderr
  go to a root-only temp folder): the relay unpacks the hostile tar under `safe_member` into `/workspace/<random>/ws`
  and runs `grade_cli` (the relay is not PID 1 here, so no `--sweep` during grading). After it exits (or at
  `GRADE_TIMEOUT_S`) every uid-1000 process is killed. Then, like `grade_archive_raw`: exactly one GradeResult line,
  exit 0, the relay's unpack note present, `grader_version` = `GRADER_VERSION`, task and seed matching, else reward 0
  with a problem; `export_incomplete` is added for `unreadable` (or 1 if tar failed without naming entries) plus the
  relay's skipped entries, with the host's wording. `reward.txt` = `1` only for reward 1.0 with no problem, written
  last (`O_EXCL | O_NOFOLLOW`, then renamed). **Never `reward.json`** (Harbor prefers it to `reward.txt`; `parts` must
  never become a reward). `grade.json`: `{reward, problem, result, note, grader_stderr_tail}`; for held-out seeds
  only `{reward, task, grader_version, problem}` (problem `grading_failed` or null).
- **Running it (rules):** a Linux host (or WSL2 with the trial folder on the Linux file system); never
  `--ek auto_mounting=true`; no user mounts at or under `/logs`; no agent environment kept alive (e.g. over SSH)
  during verification. With those, **the reward cannot be forged from the agent's side**: Harbor 0.30.0 stops the
  agent container before the verifier runs, `auto_mounting` is off by default, and the reward is read from the
  verifier container only.
- **What the Harbor route still guarantees less than our own runner:** the agent's container is Harbor's: no
  read-only root, no tmpfs disk and inode caps, no per-command timeout, no step limit and no pid cap unless the
  Harbor environment adds them; setup runs at image build time. The verifier has no PID-1 relay, so no `--sweep`
  *during* grading (a process a hijacked grader child leaves behind lives until the kill after grading). Everything else (the kill before the copy, the
  copy itself, the hostile-tar unpack, the snapshot, graders, shared and export violations) is the same code as our
  runner's. The smoke test (`tests/export/test_harbor_docker.py`) runs the full matrix of toy_sum and
  git_repair_hard through this path.

### Sandbox (stage 2)
- **Two images, both pinned:** `statebench-agent` (a pinned-digest Debian/Python base plus bash, coreutils, git,
  sqlite3, gawk, python3; a non-root user `agent` with uid 1000; **no statebench code**, so the agent can't read the
  grader) and `statebench-grader` (`FROM statebench-agent`, plus the core and every task's grading half under
  `/opt/statebench`, nothing else). Images are tagged with a content hash; episodes record the image ids.
- **Agent container:** `--network none`, `--cap-drop ALL` plus only KILL, SETUID, SETGID and SETPCAP (used by the
  root wrapper, never by agent processes), `--security-opt no-new-privileges`, `--read-only` root, `--pids-limit`,
  `--memory` (no swap), `--cpus`, `--cgroupns private`, `--ulimit core=0`, `--log-driver none`, labelled `statebench.run=<id>`
  (`[A-Za-z0-9._-]+`). Started by image id with `--pull never`. PID 1 is `sleep infinity` running as `nobody`.
- **Disk and memory:** `/workspace` is a tmpfs of `disk_mb`; `/home/agent`, `/tmp` and `/dev/shm` are tmpfs of
  `max(4, disk_mb // 8)` MB each (`/dev/shm` as a tmpfs, not `--shm-size`). Each has `nr_inodes` = 128 per MB, at
  least 1,024. Tmpfs pages and inodes count against `--memory`: limits are refused unless the tmpfs bytes plus 1,536
  bytes per inode leave 64 MB for processes, so too many files is ENOSPC, never an OOM kill. (Extended attributes
  round up past the per-inode budget; the 64 MB headroom covers that today.) SysV IPC objects are removed after every
  command and before every export.
- **`hardened_run_args(...)`** gives these flags to any container (the grader reuses them), with keyword options
  `user` (`uid:gid`), `workdir` (absolute), `attached` (`-i --rm` instead of `--detach`) and `wrapper_caps`.
- **Commands:** each runs via `docker exec` as root into a small wrapper (`bash --norc --noprofile`, cwd `/`, absolute
  paths) that reads the command and a random per-command token on stdin (never on any command line or anywhere an
  agent process can read), waits for room under the pid cap (exit 125 with a `[sandbox: ...]` note if none), runs the
  command as `agent` (uid 1000, no capabilities, empty bounding set) and enforces the timeout (a SIGKILL at the
  deadline is reported as exit 124). It then `exec`s into a **sweeper** from the image (`python3 -I -S`, real and
  saved uid 999, effective uid 1000), which agent processes can't signal, trace or read: one `kill(-1)` (atomic
  against processes that keep forking), `/proc` checks until three passes in a row are clean, `ipcrm --all`, and a
  last stderr line `[sandbox: swept <token> rc=N]`. **The host trusts a command's result only if that trailer, with
  the right token, ends stderr; otherwise it kills the container and marks the runner dead.** Nothing a command
  starts outlives it. A host-side timeout is the backstop.
- **Starting files** go in as a tar stream on stdin (no Windows file system in between, so modes and LF bytes are
  exact), unpacked as `agent`. `setup` runs as `agent` before the first step.
- **Export:** `export_tar(path)` streams `/workspace`, `/home/agent` or `/tmp` out as a tar archive, after the kill
  step, using the image's own `/usr/bin/tar -c --sparse --numeric-owner` (read-only root, absolute path, empty
  environment, effective uid `agent`, no `-h`) after the sweeper found no agent process left, so links and FIFOs are
  archived as entries, never followed or read. Entries it couldn't archive (unreadable files or folders, sockets) are
  listed in `last_export`; a size bound or timeout raises instead of returning a partial archive. Whoever reads the
  archive must treat it as hostile: `tarfile` with `filter="data"`, no link following, a per-file read cap (a 1 TiB
  sparse file fits in a 10 KB stream). (`docker cp` can't read tmpfs mounts.) Probes for the leak check use
  `exec_root` (read-only commands, no sweep).
- **Export errors:** `export_tar` raises `ContainerDead` (the daemon says the container stopped, or an agent process
  survived the kill), `ExportTooLarge`, `ExportTimeout`, `ExportOOM` (this container's own memory cap fired during
  this export, by its memcg-local counters) or `ExportFailed(exit_code)`; Docker errors propagate. **Agent-caused
  failures score 0, Docker-side failures raise:** grading maps exactly the first four to reward 0.0 with violation
  `container_dead`, `export_too_large`, `export_timeout` or `export_oom`; anything else raises. (A daemon that stops
  the container itself also reads as `container_dead`: the safe direction, and named so a trainer can filter it.)
- **Grading:** end the episode → `export_tar("/workspace")` → a fresh grader container per grading (`docker run -i
  --rm`, uid 1000, cwd `/`, the agent's hardening minus the wrapper capabilities, no network). Stdin: three
  big-endian u64 lengths, then the instance JSON, the tasks tar and the workspace archive. The unpacker
  (`sandbox/grade.py`, `safe_member`) writes under random folders in `/workspace/`: links kept verbatim and never
  followed, nothing written through a link or over an entry, FIFOs made, devices skipped, at most 64 levels, modes
  kept minus setuid/setgid/sticky; a member that fails to extract is skipped and can't be a hard-link target. Then
  `python -I -m statebench.core.grade_cli` from `/` (the fd-safe snapshot reads the unpacked copy) → one GradeResult
  line. The host never unpacks a workspace. The agent container is removed after the export.
- **Cleanup:** every container and tmpfs is removed on close, on error and on Ctrl-C; a sweep removes leftovers by
  label (never by name or image).
- Docker is found on `PATH`, else at Docker Desktop's per-user location
  (`%LOCALAPPDATA%/Programs/DockerDesktop/resources/bin/docker.exe`).

### Environment
- `Env(task, runner="docker")`; `reset(seed) -> Observation`: generates the instance, starts a fresh agent
  container, writes files, runs setup, returns the prompt as the first observation.
- `step(action) -> (Observation, done, info)`: one tool call.
  - Actions: `{"tool": "bash", "command": str}` or `{"tool": "submit"}`. `submit` is optional: outside harnesses
    end an episode when the agent stops, so grading must never depend on a submit having happened.
  - Observation: exit code, stdout and stderr, each cut to a fixed limit with a visible "[truncated N bytes]" marker;
    `timed_out` when the per-command timeout hit.
  - Limits: `max_steps`, `wall_clock_s` and (if set) `cpu_budget_s` from `instance.limits`, enforced here. Hitting
    one ends the episode (`info["end"]` is `submit`, `max_steps`, `wall_clock`, `cpu_budget`, `container_dead` or
    `stopped`). The CPU budget counts the agent container's cgroup v2 `cpu.stat` `usage_usec` since `reset` (setup
    excluded; every process, background ones too), read by the runner as root after each command (`info["cpu_s"]`,
    each step's `cpu_s` and the trajectory's `cpu_s`, so a `limit:cpu_budget` ending can be audited). A command's
    timeout is at most the CPU time left / `cpus`; the episode ends with less than `CPU_FLOOR_S` (0.5 s) left. A
    read that still fails after `ROOM_WAIT_S` of retries ends the episode as `cpu_budget` (fail closed; the
    trajectory's `cpu_unread` is true). CPU seconds still depend on host load (about 2-3x measured, s5h-j): a task's
    budget assumes its stated eval load. A runner without `cpu_usage_s()` can't run a task with a CPU budget
    (`reset` refuses). A command the time limit
    refuses is recorded as a step with exit 126.
  - A step after the episode ended is an error.
- `grade() -> GradeResult`: runs once per episode, after it ends (it ends the episode if still running). A second
  call returns the cached result (also after `close()`) or raises its cached error; a grading interrupted by Ctrl-C
  is not cached. A Docker-side error during a step propagates and leaves the episode open (no step recorded).
- `close()`: destroys containers; also runs on errors; `Env` is a context manager.
- The trajectory (actions, observations, timings, image ids, end reason) is available as JSON-safe data for stage 5,
  also after `close()`. It never holds params. Its `grade` carries check details: stage 5 keeps those out of
  anything the model sees and out of held-out outputs.

### Seed ranges
| Split | Seeds | Variants | Use |
|---|---|---|---|
| dev | 0 – 9,999 | all except held-out | building and gating tasks |
| train | 10,000 – 899,999 | all except held-out | SFT or RL data |
| heldout | 900,000 – 999,999 | all, including held-out | final eval only; never used to tune anything |

`variant = VARIANTS_FOR_SPLIT[hash(task, seed) % n]`, with a stable hash (`sha256`), never Python's `hash()`.
A seed outside 0 – 999,999 is an error.

## Trust boundaries
1. The agent controls everything inside its container, including programs and config.
2. The grader never runs a program from the agent's container and never follows symlinks out of the workspace. The
   agent image contains no grader code. git itself is never trusted about history: it only decompresses objects,
   which are hash-checked.
3. Hidden params never enter the agent container.
4. The host never executes anything from the workspace.
