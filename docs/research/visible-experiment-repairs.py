"""Replay every episode of a visible-mistakes run and count the event rows after each command: was the first load short,
and was it put right before the submit? Not planned before the run; described, not a test.

    .venv/Scripts/python.exe docs/research/visible-experiment-repairs.py runs/visible-full out.jsonl
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from statebench.env import Env
from statebench.sandbox.images import ensure_images
from statebench.tasks.sqlite_etl_hard import task as etl

COUNT = '''cd /tmp && python3 -c "
import sqlite3
try: print('N', sqlite3.connect('file:/workspace/events.db?mode=ro', uri=True).execute('select count(*) from events').fetchone()[0])
except Exception: print('N -1')"'''


def one(job):
    images, e, path = job
    steps = json.loads(path.read_text("utf-8"))["env"]["steps"]
    env, counts, asked = Env("sqlite_etl_hard", images=images), [], 0
    try:
        env.reset(e["seed"])
        for s in steps:
            if s["action"]["tool"] != "bash":
                continue
            env.step(s["action"])
            asked += 1
            n = -1
            if asked * 2 < 58:  # the environment stops at 60 commands
                out = env.step({"tool": "bash", "command": COUNT})[0].stdout or ""
                n = int(out.split()[1]) if out.startswith("N ") else -1
            counts.append(n)
        reward = env.grade().reward
    finally:
        env.close()
    return {"task": e["task"], "seed": e["seed"], "attempt": e["attempt"], "reward": e["reward"],
            "same_reward": reward == e["reward"], "want": len(etl._build(e["seed"]).events), "counts": counts}


def main(run, out):
    images = ensure_images()
    eps = [json.loads(ln) for ln in (Path(run) / "episodes.jsonl").read_text("utf-8").splitlines()]
    jobs = [(images, e, Path(run) / "trajectories" / f"{e['task']}-{e['seed']}-{e['attempt']}.json") for e in eps]
    with ThreadPoolExecutor(6) as pool, open(out, "w", encoding="utf-8") as f:
        for n, r in enumerate(pool.map(one, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 40 == 0:
                print(n, "of", len(jobs), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
