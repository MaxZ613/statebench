# paired-by-seed sign-flip test on per-seed pass-rate differences; seed logit random effect shared by the arms
import random,math,sys
rnd=random.Random(1)
def inv(x): return 1/(1+math.exp(-x))
def base(p,sd):  # intercept giving mean p
    zs=[rnd.gauss(0,sd) for _ in range(1500)]; lo,hi=-8,8
    for _ in range(30):
        m=(lo+hi)/2
        if sum(inv(m+z) for z in zs)/1500<p: lo=m
        else: hi=m
    return lo
def pval(d,n=300):
    o=abs(sum(d)); return (1+sum(abs(sum(x if rnd.random()<.5 else -x for x in d))>=o-1e-9 for _ in range(n)))/(n+1)
for sd in (0.7,1.3):
  for p1,p2 in ((.62,.80),(.62,.85),(.62,.92),(.62,.62)):
    a,b=base(p1,sd),base(p2,sd)
    out=[]
    for S,K in ((20,3),(30,3),(40,3),(30,2)):
        hit=0;N=250
        for _ in range(N):
            d=[]
            for _ in range(S):
                z=rnd.gauss(0,sd); d.append(sum(rnd.random()<inv(b+z) for _ in range(K))-sum(rnd.random()<inv(a+z) for _ in range(K)))
            hit+=pval(d)<.025
        out.append(f"{S}x{K}:{hit/N:.2f}")
    print(f"seed sd {sd}  {p1:.2f} vs {p2:.2f}  power at alpha .025:"," ".join(out),flush=True)
