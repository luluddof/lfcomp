"""1. Marge restante, debit ideal, en % du fichier total. Lois : Laplace d'echelle corrigee, puis familles."""
from outil import *
from scipy.special import gammainc
def F(kind, d, b, a=1.):
    d, b = np.broadcast_arrays(d, b); x = np.abs(d) / b
    if kind == "lap": t = .5 * np.exp(-x)
    elif kind == "log": t = 1 / (1 + np.exp(np.minimum(x / a, 700)))           # logistique
    elif kind == "gg": t = .5 * (1 - gammainc(1 / a, x ** a))
    return np.where(d < 0, t, 1 - t)
def P(kind, d, k, b, a=1.):
    n, m = np.abs(d["n"] - d["mu"] / 32), 0     # symetrie : precision en queue
    return F(kind, .5 - n, b, a) - F(kind, -.5 - n, b, a)
def bits(p): return -np.log2(p * (1 - 1e-5) + 2.**-22)
if __name__ == "__main__":
    D = {(i, l): charge(i, l) for i in DEV + VAL for l in LAMS}
    sh = np.arange(-12, 13, 2)
    TAB = {}
    for key, d in D.items():
        b = 2. ** (d["si"] / 8 - 5); d["b"] = b
        d["lev"] = np.concatenate([np.full(h * w, k) for k, c, h, w in d["g"]]); d["comp"] = np.concatenate([np.full(h * w, c) for k, c, h, w in d["g"]])
        d["L"] = np.stack([bits(P("lap", d, 0, b * 2 ** (s / 8))) for s in sh]) / 8
        d["b0"] = d["L"][6].sum(); d["cl"] = np.minimum(d["si"] // 4, 24)
        d["cl2"] = d["cl"] + 25 * (np.minimum(d["lev"], 4) * 3 + d["comp"])
    def table(keys, c, nc, A="L"):
        T = 0
        for k in keys: T = T + np.stack([np.bincount(D[k][c], w, nc) for w in D[k][A]])
        return T
    print("gains en % du fichier total, debit ideal")
    print(f"{'':12s} {'ctrl':>7s} {'ech/glob':>8s} {'ech/clas':>8s} {'ech/niv+c':>9s} {'dev->clas':>9s} {'dev->n+c':>8s}")
    Tc = {l: table([(i, l) for i in DEV], "cl", 25).argmin(0) for l in LAMS}
    T2 = {l: table([(i, l) for i in DEV], "cl2", 400).argmin(0) for l in LAMS}
    for key, d in D.items():
        T = d["total"]; g = lambda v: 100 * (v - d["b0"]) / T
        a, a2 = table([key], "cl", 25), table([key], "cl2", 400)
        N = len(d["n"]); ix = np.arange(N)
        print(f"{key[0]} {key[1]:7s} {100*(d['b0']-d['bits'].sum()/8)/T:+7.3f} {g(d['L'].sum(1).min()):+8.2f} {g(a.min(0).sum()):+8.2f} {g(a2.min(0).sum()):+9.2f} {g(d['L'][Tc[key[1]][d['cl']], ix].sum()):+9.2f} {g(d['L'][T2[key[1]][d['cl2']], ix].sum()):+8.2f}", flush=True)
    print("\nrepartition des octets par classe d'echelle (b), tous fichiers ; decalage optimal en octaves")
    A = table(list(D), "cl", 25); tot = A[6].sum(); best = A.argmin(0)
    for c in range(25):
        if A[6, c] > 0: print(f"b=2^{c/2-5:+.1f} part {100*A[6,c]/tot:5.1f} %  decal {sh[best[c]]/8:+.2f}  gain {100*(A[best[c],c]-A[6,c])/tot:+.3f} %")
    # familles de lois : choix global sur DEV puis VAL
    print("\nfamilles : gain par lambda (moyenne des % par image), DEV | VAL")
    fams = {"gg a=.8": ("gg", .8, .75), "gg a=.9": ("gg", .9, .88), "gg a=1.1": ("gg", 1.1, 1.1), "gg a=1.25": ("gg", 1.25, 1.25), "logist": ("log", .75, 1.)}
    for nom, (kind, a, r) in fams.items():
        G = {}
        for key, d in D.items():
            d["L"] = np.stack([bits(P(kind, d, 0, d["b"] * r * 2 ** (s / 8), a)) for s in (-1, 0, 1)]) / 8
        for key, d in D.items():
            t = table([(i, key[1]) for i in DEV], "cl", 25).argmin(0)
            G[key] = 100 * (d["L"][t[d["cl"]], np.arange(len(d["n"]))].sum() - d["b0"]) / d["total"]
        print(f"{nom:10s}", " ".join(f"{np.mean([G[i,l] for i in DEV]):+.2f}|{np.mean([G[i,l] for i in VAL]):+.2f}" for l in LAMS), flush=True)
    # melanges de deux Laplace : b*r1 (poids 1-w), b*r2 (poids w)
    for r1, r2, w in ((.75, 1.5, .3), (.8, 2., .15), (.9, 2.5, .07), (.95, 4., .02), (.6, 1.4, .5)):
        for key, d in D.items():
            q = [P("lap", d, 0, d["b"] * r) for r in (r1, r2)]
            d["L"] = np.stack([d["bits"] / 8, bits((1 - w) * q[0] + w * q[1]) / 8])
        G = {}
        for key, d in D.items():
            t = table([(i, key[1]) for i in DEV], "cl", 25).argmin(0)
            G[key] = 100 * (d["L"][t[d["cl"]], np.arange(len(d["n"]))].sum() - d["b0"]) / d["total"]
        print(f"2 Laplace {r1}/{r2} w{w}", " ".join(f"{np.mean([G[i,l] for i in DEV]):+.2f}|{np.mean([G[i,l] for i in VAL]):+.2f}" for l in LAMS), flush=True)
