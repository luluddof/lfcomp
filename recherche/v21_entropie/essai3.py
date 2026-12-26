"""Depart appris : on enchaine les fichiers des 2 autres photos, puis on code la 3e (debit ideal)."""
import mix2 as X, time, sys
from outil import *
D = {(i, l): charge(i, l) for i in DEV for l in LAMS}
E0 = {}
def etat(t, tours, lr, wsse):
    k = (t, tours, lr, wsse)
    if k not in E0:
        e = X.neuf(); ks = [k for k in D if k[0] != t]; r = np.random.default_rng(0)
        for a in range(tours):
            for j in r.permutation(len(ks)): X.lance(D[ks[j]], e, lr=lr * (1 if a < tours - 1 else .4), lim=1000., wsse=wsse)
        E0[k] = e
    return E0[k]
def essai(nom, tours=2, lrt=.002, capC=60., garde="WHS", **kw):
    r = []
    for i in DEV:
        e = etat(i, tours, lrt, .4)
        for l in LAMS:
            f = X.neuf()
            if "W" in garde: f["W"] = e["W"].copy()
            if "H" in garde: f["H"], f["C"] = e["H"].copy(), np.minimum(e["C"], capC)
            if "S" in garde: f["S"] = e["S"].copy()
            r.append(X.gain(D[i, l], X.lance(D[i, l], f, **kw)))
    r = np.array(r).reshape(3, 4); print(f"{nom:26s}", " ".join(f"{v:+.2f}" for v in r.mean(0)), f"moy {r.mean():+.3f}", flush=True)
essai("W", garde="W", wsse=0); essai("WH", garde="WH", wsse=0); essai("WHS", garde="WHS"); essai("WS", garde="WS")
essai("WHS lr.0005", lr=.0005); essai("WHS lr.005", lr=.005); essai("WHS lr.001 wsse.6", lr=.001, wsse=.6)
essai("WHS capC 15", capC=15.); essai("WHS capC 255", capC=255.); essai("WHS cap255 lim1000", capC=255., lim=1000.); essai("WHS rsse.005", rsse=.005)
essai("WHS 5 tours", tours=5); essai("WHS 5 tours lr.0005", tours=5, lrt=.0005, lr=.0005)
