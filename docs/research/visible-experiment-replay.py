"""Replay the wrong episodes of a visible-mistakes run in fresh containers and say which event rows were wrong, and
whether the agent had printed them (from its first command that names events.db on). Described, not a test.

    .venv/Scripts/python.exe docs/research/visible-experiment-replay.py runs/visible-full out.jsonl
"""
import base64
import gzip
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from statebench.env import Env
from statebench.sandbox.images import ensure_images
from statebench.tasks.sqlite_etl_hard import task as etl

DUMP = '''python3 - <<'PYEOF'
import sqlite3,hashlib,base64
h=lambda s:hashlib.sha256(s.encode("utf-8","surrogatepass")).digest()
c=sqlite3.connect("/workspace/events.db"); c.execute("pragma query_only=1")
b=b"".join(h(str(r[0]))[:5]+h(repr(tuple(r)))[:4] for r in c.execute("select * from events order by rowid"))
s=base64.b64encode(b).decode(); print("LEN",len(s)); print(s[%d:%d])
PYEOF'''
PART = 7000


def digest(s):
    return hashlib.sha256(s.encode("utf-8", "surrogatepass")).digest()


def lines_with(files, eid):
    out = []
    for name, data in files.items():
        if "logs/" not in name:
            continue
        raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
        text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", "replace")
        out += [f"{name}: {ln.strip()}" for ln in text.splitlines() if eid in ln]
    return out


def one(job):
    images, e, path = job
    steps = json.loads(path.read_text("utf-8"))["env"]["steps"]
    env = Env("sqlite_etl_hard", images=images)
    try:
        env.reset(e["seed"])
        for s in steps:
            if s["action"]["tool"] == "bash":
                env.step(s["action"])
        text, size, at = "", None, 0
        while size is None or at < size:
            o = env.step({"tool": "bash", "command": DUMP % (at, at + PART)})[0]
            head, body = o.stdout.split("\n", 1)
            size, at, text = int(head.split()[1]), at + PART, text + body.strip()
        blob = base64.b64decode(text)
        reward = env.grade().reward
    finally:
        env.close()
    got = {}
    for i in range(0, len(blob), 9):
        got.setdefault(blob[i:i + 5], []).append(blob[i + 5:i + 9])
    spec = etl._build(e["seed"])
    want = {r[0]: digest(repr(tuple(r)))[:4] for r in spec.events}
    keys = {digest(k)[:5]: k for k in want}
    missing = [k for k in want if digest(k)[:5] not in got]
    differ = [k for k in want if digest(k)[:5] in got and got[digest(k)[:5]] != [want[k]]]
    first = next((i for i, s in enumerate(steps) if "events.db" in s["action"].get("command", "")), len(steps))
    seen = "\n".join((s["observation"].get("stdout") or "") for s in steps[first:])
    return {"task": e["task"], "seed": e["seed"], "attempt": e["attempt"], "same_reward": reward == e["reward"],
            "variant": spec.variant, "missing": len(missing), "differ": len(differ),
            "extra": sum(k not in keys for k in got), "missing_shown": sum(k in seen for k in missing),
            "differ_shown": sum(k in seen for k in differ),
            "examples": [lines_with(spec.files, k) for k in (missing + differ)[:4]]}


def main(run, out):
    images = ensure_images()
    eps = [json.loads(ln) for ln in (Path(run) / "episodes.jsonl").read_text("utf-8").splitlines()]
    jobs = [(images, e, Path(run) / "trajectories" / f"{e['task']}-{e['seed']}-{e['attempt']}.json")
            for e in eps if e["reward"] == 0]
    with ThreadPoolExecutor(4) as pool, open(out, "w", encoding="utf-8") as f:
        for n, r in enumerate(pool.map(one, jobs), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(n, "of", len(jobs), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
