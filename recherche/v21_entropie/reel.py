"""Octets réels. « code » écrit cache/*.lf21 ; « lit » (autre processus) décode et compare à la v2."""
import sys, time
from codec21 import *
torch.set_num_threads(2)
f21 = lambda i, l: os.path.join(ICI, "cache", f"{i}_{l}.lf21"); f2 = lambda i, l: os.path.join(DOS, f"{i}_{l}.lfc")
lit = lambda p: open(p, "rb").read()
ims = sys.argv[2].split(",")
if sys.argv[1] == "code":
    for i in ims:
        for l in LAMS: open(f21(i, l), "wb").write(recode(lit(f2(i, l))))
else:
    decode(lit(f21(ims[0], LAMS[0]))); C.parse(lit(f2(ims[0], LAMS[0]))); G = []
    for i in ims:
        for l in LAMS:
            a, b = lit(f2(i, l)), lit(f21(i, l))
            t0 = time.time(); r2 = C.parse(a); t1 = time.time(); r = parse(b); t2 = time.time(); im = image(r); t3 = time.time()
            eg = all(torch.equal(u, v) for q in (2, 3, 4) for u, v in zip(r[q], r2[q])) and all(torch.equal(r[1][k], r2[1][k]) for k in r[1])
            G.append(100 * (len(b) - len(a)) / len(a))
            print(f"{i} {l:7s} v2 {len(a):6d} o -> {len(b):6d} o  {G[-1]:+.2f} %  latents et poids {'EXACTS' if eg else 'FAUX'}, image {'IDENTIQUE' if (im == image(r2)).all() else 'DIFFERENTE'} ; lecture v2 {t1-t0:.1f}s, v2.1 {t2-t1:.1f}s, synthese {t3-t2:.1f}s", flush=True)
    G = np.array(G).reshape(-1, 4); print("moyenne par lambda", " ".join(f"{v:+.2f}" for v in G.mean(0)), f"; globale {G.mean():+.2f} %")
