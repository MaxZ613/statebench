# replay recorded commands inside a fresh sandbox container (never on the host) and grade
import json,sys
from statebench.env import Env
from statebench.sandbox.images import ensure_images
images=ensure_images()
for f in sys.argv[1:]:
    t=json.load(open(f,encoding="utf-8")); e=t["episode"]
    from statebench.sandbox.grade import grade_in_container
    env=Env("sqlite_etl_hard",images=images); env.reset(e["seed"]); first=None; same=0; n=0
    try:
        for s in t["env"]["steps"]:
            a=s["action"]
            if a["tool"]=="bash":
                o,_,_=env.step(a); n+=1; same+= (o.to_dict().get("stdout")==s["observation"].get("stdout"))
            elif first is None and e.get("first"):
                first=grade_in_container(env._ep.runner,env.instance,close_runner=False).reward
        print(e["task"],"replayed first",first,"final",env.grade().reward,"| recorded first",(e.get("first") or {}).get("reward"),"final",e["reward"],"| same stdout",same,"of",n,flush=True)
    finally: env.close()
