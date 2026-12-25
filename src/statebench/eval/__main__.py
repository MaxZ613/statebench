"""``python -m statebench.eval run|noise|summary|compare ...`` (``docs/architecture.md``, "Evaluation (stage 5)").

    python -m statebench.eval run --agent oracle --task toy_sum --first 0 --seeds 3
    python -m statebench.eval run --agent claude:claude-opus-5-5 --task sqlite_etl --seeds 20 --attempts 3 \\
        --budget-usd 25 --dry-run
    python -m statebench.eval noise --agent oracle --task toy_sum --seeds 5 --repeats 3
    python -m statebench.eval summary runs/<run id>
    python -m statebench.eval compare runs/<run A> runs/<run B> [--out DIR]

``--split heldout`` needs ``--final``. A model agent (``claude:<model id>[:<effort>]``) needs ``--budget-usd``; a
scripted one refuses it. ``--resume <run dir>`` continues a run (same arguments; ``--workers`` and ``--budget-usd``
may change; the budget caps the whole run, so earlier spend counts against it: raise it to continue after a budget
stop). Exit codes: 0 done, 1 the run stopped on a runner
error, 2 usage or config errors, 130 Ctrl-C.

From a git worktree, put that checkout's ``src`` first (``PYTHONPATH=src``): the venv's installed package points at
the main checkout, and the Docker images are built from the imported package's files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from statebench.core.registry import TaskDefinitionError, UnknownTaskError
from statebench.eval.agents import SpecError
from statebench.eval.compare import render_compare, run_compare
from statebench.eval.cost import PriceError
from statebench.eval.run import (
    DEFAULT_MAX_TOKENS,
    ConfigError,
    EvalConfig,
    dry_run_report,
    latest_lines,
    read_episodes,
    render_dry_run,
    render_summary,
    run_eval,
    write_summary,
)


def _tasks(values: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    for v in values:
        out += [t.strip() for t in v.split(",") if t.strip()]
    return tuple(out)


def _seed_list(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(","))


def _common(p: argparse.ArgumentParser, *, repeats: bool) -> None:
    p.add_argument("--agent", required=True, help="oracle, null, random or claude:<model id>[:<effort>]")
    p.add_argument("--task", action="append", required=True, help="a task (repeat or comma-separate for several)")
    p.add_argument("--split", default="dev", choices=("dev", "train", "heldout"))
    p.add_argument("--first", type=int, default=None, help="first seed (default: the split's first)")
    p.add_argument("--seeds", type=int, required=True, help="number of seeds")
    p.add_argument("--seed-list", type=_seed_list, default=None, metavar="N,N,...",
                   help="exactly these seeds instead of --first (as many as --seeds says)")
    if repeats:
        p.add_argument("--repeats", type=int, default=3, help="times each seed runs (default 3)")
    else:
        p.add_argument("--attempts", type=int, default=1, help="times each seed runs (pass@k up to this)")
    p.add_argument("--workers", type=int, default=1, help="episodes at a time (default 1)")
    p.add_argument("--budget-usd", type=float, default=None, help="hard dollar cap (model agents only, required)")
    p.add_argument("--final", action="store_true", help="a final evaluation on held-out seeds")
    p.add_argument("--out", default="runs", help="folder for run folders (default runs/)")
    p.add_argument("--run-id", default=None)
    p.add_argument("--resume", default=None, metavar="RUN_DIR", help="continue this run folder")
    p.add_argument("--dry-run", action="store_true", help="list episodes and estimate cost; start nothing")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                   help=f"model agents: max output tokens per call (default {DEFAULT_MAX_TOKENS:,})")
    p.add_argument("--retry-unscored", action="store_true",
                   help="with --resume: also re-run harness_error and agent_error episodes (budget stops always are)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m statebench.eval", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    _common(sub.add_parser("run", help="run an agent on tasks and seeds"), repeats=False)
    _common(sub.add_parser("noise", help="repeat each seed and report the flip rate"), repeats=True)
    sp = sub.add_parser("summary", help="rebuild and print a run's summary")
    sp.add_argument("run_dir")
    cp = sub.add_parser("compare", help="paired comparison of two runs (B minus A)")
    cp.add_argument("run_a")
    cp.add_argument("run_b")
    cp.add_argument("--out", default=None, help="folder for compare.md / compare.json (default: next to run B, "
                                                "compare-<A>-<B>)")
    args = parser.parse_args(argv)

    if args.cmd == "summary":
        return _summary(args.run_dir)
    if args.cmd == "compare":
        return _compare(args.run_a, args.run_b, args.out)
    noise = args.cmd == "noise"
    try:
        cfg = EvalConfig(agent=args.agent, tasks=_tasks(args.task), seeds=args.seeds, first=args.first,
                         split=args.split, attempts=args.repeats if noise else args.attempts, workers=args.workers,
                         budget_usd=args.budget_usd, final=args.final, kind="noise" if noise else "run",
                         out_dir=args.out, run_id=args.run_id, resume=args.resume, dry_run=args.dry_run,
                         max_tokens=args.max_tokens, retry_unscored=args.retry_unscored,
                         seed_numbers=args.seed_list)
        if cfg.retry_unscored and not cfg.resume:
            raise ConfigError("--retry-unscored only applies with --resume")
        if cfg.dry_run:
            sys.stdout.write(render_dry_run(dry_run_report(cfg)))
            return 0
        result = run_eval(cfg, progress=lambda m: print(m, file=sys.stderr, flush=True))
    except (ConfigError, SpecError, PriceError, UnknownTaskError, TaskDefinitionError) as exc:
        print(f"eval: error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("eval: interrupted; finished episodes are in episodes.jsonl (continue with --resume)", file=sys.stderr)
        return 130
    sys.stdout.write(render_summary(result.summary))
    extra = []
    if result.skipped:
        extra.append(f"{result.skipped} episodes were already done (resume)")
    if result.not_started:
        extra.append(f"{result.not_started} episodes not started ({result.stopped or 'stopped early'})")
    if extra:
        print("; ".join(extra))
    print(f"Run folder: {result.run_dir}")
    return 0


def _compare(run_a: str, run_b: str, out: str | None) -> int:
    try:
        c, out_dir = run_compare(run_a, run_b, out)
    except ConfigError as exc:  # CompareError is one
        print(f"eval: error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(render_compare(c))
    print(f"Written to: {out_dir}")
    return 0


def _summary(run_dir: str) -> int:
    path = os.path.join(run_dir, "config.json")
    if not os.path.exists(path):
        print(f"eval: error: no config.json in {run_dir}", file=sys.stderr)
        return 2
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    try:
        lines = latest_lines(read_episodes(run_dir))
    except ConfigError as exc:
        print(f"eval: error: {exc}", file=sys.stderr)
        return 2
    old_budget = None
    old_path = os.path.join(run_dir, "summary.json")
    if os.path.exists(old_path):
        with open(old_path, encoding="utf-8") as fh:
            old_budget = json.load(fh).get("budget")
    summary = write_summary(run_dir, cfg, cfg["run_id"], lines, budget=old_budget)
    sys.stdout.write(render_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
