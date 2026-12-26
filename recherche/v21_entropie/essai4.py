import mix2 as X
from outil import *
D = {(i, l): charge(i, l) for i in DEV for l in LAMS}
V = {"base": {}, "mu+.15 biais local": dict(mode=1, ker=.15), "mu+.4 biais local": dict(mode=1, ker=.4), "b*3": dict(mode=2, ker=3.), "b/2.5": dict(mode=2, ker=.4), "gauss 1.2": dict(mode=3, ker=1.2), "gauss 1.6": dict(mode=3, ker=1.6),
     "exl .2": dict(exl=.2), "exl .5": dict(exl=.5), "exl .7": dict(exl=.7)}
for nom, kw in V.items():
    r = np.array([[X.gain(D[i, l], X.lance(D[i, l], wsse=0, **kw)) for l in LAMS] for i in DEV])
    print(f"{nom:20s}", " ".join(f"{v:+.2f}" for v in r.mean(0)), f"moy {r.mean():+.3f}", flush=True)
