"""2e. Depart appris sur les AUTRES images (livre avec le decodeur) : melange et reseau. argv : test  sources"""
from commun import *
import melange as MX, reseau_enligne as RN, time
def colle(ds): 
    r = dict(ds[-1])
    for k in ("n", "mu", "ls", "g", "lev", "comp", "w"): r[k] = np.concatenate([d[k] for d in ds])
    return r
def gain(d, b): return 100 * (b[-len(d["base"]):].sum() - d["base"].sum()) / 8 / d["total"]
if __name__ == "__main__":
    test, src = sys.argv[1], sys.argv[2].split(","); par = (.001, 4095, 255, .4, .001)
    ds = [charge(i) for i in src + [test]]; d = ds[-1]
    print(f"test kodim{test}, depart appris sur {src}")
    print(f"melange+SSE, depart neutre      {gain(d, MX.lance(d, par)[0]):+.2f} %")
    print(f"melange+SSE, depart appris      {gain(d, MX.lance(colle(ds), par)[0]):+.2f} %", flush=True)
    X = [RN.traits(q) for q in ds]
    f = RN.Net(X[0].shape[1]); b, m, l = RN.passe(d, X[-1], f, 1e-3, 128); print(f"reseau en ligne, depart neutre  {gain(d, b):+.2f} %", flush=True)
    net = RN.Net(X[0].shape[1])
    for ep in range(3):
        for q, x in zip(ds[:-1], X[:-1]): RN.passe(q, x, net, (1e-3, 5e-4, 2e-4)[ep], 128)
    b0, *_ = RN.passe(d, X[-1], net, 0., 4096); print(f"reseau livre, SANS adaptation   {gain(d, b0):+.2f} %")
    b, m, l = RN.passe(d, X[-1], net, 3e-4, 128); print(f"reseau livre + adaptation       {gain(d, b):+.2f} %", flush=True)
    d2 = dict(d); d2["mu"] = m / 2. ** d["lev"]; d2["ls"] = l - d["lev"]
    for nom, p in (("melange, SSE", par), ("melange sans SSE", par[:3] + (0, .001))): print(f"reseau livre+adapt+{nom}  {gain(d, MX.lance(d2, p)[0]):+.2f} %", flush=True)
