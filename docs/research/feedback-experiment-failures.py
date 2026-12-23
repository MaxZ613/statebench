# Sort the wrong end states of a feedback run: replay the recorded commands in a fresh sandbox container (never on the
# host), grade, dump the two tables as JSON from inside the container, and compare them with the generated data.
# usage: feedback-experiment-failures.py <run folder> <part> <of parts> <out.jsonl>
import csv, io, json, pathlib, re, sys
from statebench.env import Env
from statebench.sandbox.docker_cli import default_cli
from statebench.sandbox.grade import grade_in_container
from statebench.sandbox.images import ensure_images
from statebench.tasks.sqlite_etl_hard import task as T

DUMP = """import sqlite3,json,sys
c=sqlite3.connect('file:/workspace/events.db?mode=ro',uri=True)
o={}
for t in ('events','users'):
    try: o[t]=c.execute('select * from '+t).fetchall()
    except Exception as e: o[t]=repr(e)
try: o['answer']=open('/workspace/answer.tsv',encoding='utf-8',errors='replace').read()[:20000]
except Exception as e: o['answer']=repr(e)
print(json.dumps(o,default=repr))"""
FORMS = (("bracketed", r"\["), ("unix_ms", r"\d{13} "), ("unix", r"\d{9,10} "), ("iso_offset", r"\S+T\S+[+-]\d\d:\d\d "),
         ("iso_z", r"\S+T\S+Z "), ("no_zone", r"\S+T\d\d:\d\d:\d\d "))

def form(line): return next((n for n, p in FORMS if re.match(p, line)), "other")

def compare(spec, got):
    lines = {}
    for name in spec.log_names:
        text = spec.files[f"logs/{name}"].decode({"utf-16-le": "utf-16", "utf-16-be": "utf-16"}.get(
            spec.encodings[f"logs/{name}"], spec.encodings[f"logs/{name}"]))
        for ln in text.split("\n"):
            m = re.search(r"event=(\S+)", ln)
            if m: lines.setdefault(m[1], []).append((form(ln), ln.endswith("\r"), spec.encodings[f"logs/{name}"], ln.strip()))
    out = {"answer_ok": got["answer"].encode() == spec.answer}
    for t, want in (("events", spec.events), ("users", [r.row() for r in spec.users])):
        if isinstance(got[t], str): out[t] = got[t]; continue
        w = {r[0]: tuple(r) for r in want}; g = {r[0]: tuple(r) for r in got[t]}
        kinds = {"missing": [k for k in w if k not in g], "extra": [k for k in g if k not in w],
                 "changed": [k for k in w if k in g and g[k] != w[k]]}
        out[t] = {"want": len(w), "got": len(got[t])}
        for kind, ks in kinds.items():
            if t == "events":
                tally = {}
                for k in ks:
                    f = lines.get(k, [("absent", False, "", "")])
                    key = "+".join(sorted({x[0] for x in f})) + (" CRLF" if any(x[1] for x in f) else "")
                    tally[key] = tally.get(key, 0) + 1
                out[t][kind] = {"n": len(ks), "forms": tally, "examples": [(lines.get(k, [("", 0, "", "")])[-1][3], g.get(k), w.get(k)) for k in ks[:4]]}
            else: out[t][kind] = {"n": len(ks), "examples": [(g.get(k), w.get(k)) for k in ks[:3]]}
    return out

run, part, parts, dest = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
jobs = []
for f in sorted((run / "trajectories").glob("*.json")):
    t = json.loads(f.read_text(encoding="utf-8")); e = t["episode"]
    if e.get("first") and e["first"]["reward"] == 0: jobs.append((f.stem, t, "first"))
    if e["reward"] == 0 and e.get("arm") != "neutral": jobs.append((f.stem, t, "final"))
images = ensure_images(); cli = default_cli()
with open(dest, "w", encoding="utf-8") as out:
    for name, t, which in jobs[part::parts]:
        e = t["episode"]; env = Env("sqlite_etl_hard", images=images); env.reset(e["seed"])
        try:
            for s in t["env"]["steps"]:
                if s["action"]["tool"] == "bash": env.step(s["action"])
                elif which == "first": break
            r = env._ep.runner
            p = cli.run(["exec", "-u", "1000", "-w", "/", r.container_id, "python3", "-I", "-S", "-c", DUMP], timeout_s=60)
            got = json.loads(p.out)
            reward = grade_in_container(r, env.instance, close_runner=False)
            fails = [c.name for c in reward.checks if not c.passed]
            rec = (e["first"] if which == "first" else e)["failed_checks"]
            row = {"id": name, "which": which, "seed": e["seed"], "variant": e["variant"], "reproduced": fails == rec, "failed": fails, **compare(T._build(e["seed"]), got)}
        except Exception as x: row = {"id": name, "which": which, "error": repr(x)[:300]}
        finally: env.close()
        out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
        print(name, which, row.get("reproduced"), row.get("error", ""), flush=True)
