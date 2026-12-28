"""quantize : original contre incremental. Memes plans ? Memes J ? Memes octets ? Temps."""
from rapide import *
import quant
def egal(p, q): return list(p) == list(q) and all(p[k][:2] == q[k][:2] and (p[k][2] == q[k][2]).all() for k in p)
if __name__ != "__main__": sys.argv = ["", "", ""]
g = Garde()
for n, li in [(a, b) for a in sys.argv[1].split(",") if a for b in map(int, sys.argv[2].split(","))]:
    tr = Rapide(photo(n), M.lam_of(li), tune=True, garde=g); tr.fit(200)
    with torch.no_grad(): quant.Etat(tr, {**tr.base, **tr.th})           # chauffe
    r = []
    for f in (C.Trainer.quantize, quant.quantize, C.Trainer.quantize, quant.quantize):
        g(2.); t = sync(); c, p = f(tr); r.append((c, p, sync() - t))
    with torch.no_grad(): e = quant.Etat(tr, r[0][0]).J; o = tr.loss(tr.y, r[0][0])[0].item()
    print(n, li, "plans egaux", egal(r[0][1], r[1][1]), egal(r[0][1], r[2][1]), "J egal", e == o, "poids egaux", all(torch.equal(r[0][0][k], r[1][0][k]) for k in r[0][0]), "NaN", any(bool(v.isnan().any()) for v in tr.th.values()), "groupes", len(r[0][1]),
          "temps", *["%.2f" % a[2] for a in r], "fit 200 it %.1f s" % tr.t_fit, f"{g.temp}C max {g.maxi}", flush=True)
