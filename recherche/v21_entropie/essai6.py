import mix2 as X
from outil import *
D = {(i, l): charge(i, l) for i in DEV for l in LAMS}
V = {"base": {}, "ech apprise 3e-4": dict(mode=4, ker=3e-4), "ech apprise 1e-3": dict(mode=4, ker=1e-3), "ech apprise 3e-3": dict(mode=4, ker=3e-3), "idem 1e-3 + 2e couche": dict(mode=5, ker=1e-3)}
for nom, kw in V.items():
    r = np.array([[X.gain(D[i, l], X.lance(D[i, l], wsse=0, **kw)) for l in LAMS] for i in DEV])
    print(f"{nom:20s}", " ".join(f"{v:+.2f}" for v in r.mean(0)), f"moy {r.mean():+.3f}", flush=True)
