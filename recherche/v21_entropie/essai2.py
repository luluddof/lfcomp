import mix2 as X, time, sys
from outil import *
D = {(i, l): charge(i, l) for i in DEV for l in LAMS}
F = (1 << 14) - 1
V = {"defaut": {}, "sans sse": dict(wsse=0), "sans histo": dict(act=63), "sans local": dict(act=F & ~24), "lr.0005": dict(lr=.0005), "lr.005": dict(lr=.005), "lim1000": dict(lim=1000.), "lim60": dict(lim=60.), "c0=2": dict(c0=2.), "c0=30": dict(c0=30.)}
for q in range(7): V[f"sans h{q}"] = dict(act=F & ~(1 << (6 + q)))
for nom, kw in V.items():
    t = time.time(); r = np.array([[X.gain(D[i, l], X.lance(D[i, l], **kw)) for l in LAMS] for i in DEV])
    print(f"{nom:12s}", " ".join(f"{v:+.2f}" for v in r.mean(0)), f"moy {r.mean():+.3f}  ({(time.time()-t)/12:.1f}s)", flush=True)
