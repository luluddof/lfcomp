"""Juge des reseaux sur t00-t07 (hors apprentissage), avec reglage par image et vrais octets.
juge.py nom point_de_reprise|pid iterations [hp]  -> data/runs/v21/juge.csv ; un lambda par photo, tous les lambdas couverts."""
from outil import *
import csv
nom, src, it = sys.argv[1], sys.argv[2], int(sys.argv[3]); hp = eval("dict(%s)" % (sys.argv[4] if len(sys.argv) > 4 else ""))
F = "data/runs/v21/juge.csv"
PL = [(f"t{i:02d}", l) for i, l in enumerate([1e-3, 3e-3, 3e-4, 1e-2, 1e-3, 3e-3, 3e-4, 1e-2])]
if not src.isdigit():                       # reseau provisoire : numero 90, jamais livre
    from lfcomp.analysis import Analysis
    c = torch.load(src, map_location="cpu", weights_only=False); cfg = M.Config(**c["cfg"]); names = list(cfg.shapes())
    p = "data/runs/v21/prov.npz"; C.save_prior(p, cfg, dict(zip(names, c["ema"])))
    C._CACHE[os.path.join(C.HERE, "priors", "d90.npz")] = C.load_prior(p)
    net = Analysis(cfg).cuda()
    with torch.no_grad():
        for a, b in zip(net.parameters(), c["ema"][len(names):]): a.copy_(b)
    C._CACHE["ana", 90, "cuda"] = net.requires_grad_(False); src = 90
old = {}
if os.path.exists(F):
    for r in csv.reader(open(F)): old.setdefault((r[0], int(r[1])), {})[r[2]] = float(r[4])
L = old.get((nom, it), {}); t0 = time.time()
for n, lam in PL:
    if n in L: continue
    tr = C.Trainer(image(n), lam, int(src), **hp).fit(it); lj, o, ps = cout(tr); L[n] = lj
    csv.writer(open(F, "a", newline="")).writerow([nom, it, n, lam, f"{lj:.5f}", o, f"{ps:.3f}"])
print(nom, it, "lnJ moyen %.4f" % np.mean(list(L.values())), "%.0fs" % (time.time() - t0))
for (m, k), v in old.items():
    if k == it and m != nom and len(v) == 8:
        d = [L[n] - v[n] for n in sorted(L)]
        print("  contre %-12s %+.4f" % (m, np.mean(d)), np.round(d, 3))
