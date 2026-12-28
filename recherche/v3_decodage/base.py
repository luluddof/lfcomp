"""Decodeur d'origine : temps par etape (mediane) et references. base.py [repetitions]"""
import outil, sys, os, time
import numpy as np
t0 = time.perf_counter()
import torch
t1 = time.perf_counter()
from lfcomp import codec as C, model as M, mixing as X
t2 = time.perf_counter()
print(f"import torch {t1-t0:.2f} s, lfcomp {t2-t1:.2f} s, fils torch {torch.get_num_threads()}")
torch.set_num_threads(6)
T = {}
def chrono(obj, nom):
    f = getattr(obj, nom)
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); T[nom] = T.get(nom, 0) + time.perf_counter() - t
        return r
    setattr(obj, nom, g)
CTX = []
c0 = M.split_context
def garde(*a):
    r = c0(*a); CTX.append(r); return r
M.split_context = garde
for o, n in ((M, "context"), (M, "base_h1"), (M, "cross"), (M, "synth"), (X.Modele, "decode"), (C, "parse")):
    chrono(o, n)
os.makedirs(outil.TMP, exist_ok=True)
rep = int(sys.argv[1]) if len(sys.argv) > 1 else 3
C.decode(outil.lire(outil.FICH[0]))
for f in outil.FICH:
    d = outil.lire(f); L = []
    for _ in range(rep):
        T.clear(); CTX.clear(); t = time.perf_counter(); im = C.decode(d); T["total"] = time.perf_counter() - t; L.append(dict(T))
    cfg, th, ys, mus, lss, li = C.parse(d)
    np.savez(os.path.join(outil.TMP, f + ".npz"), im=im, **{f"{n}{k}": v[k][0].numpy() for n, v in (("y", ys), ("m", mus), ("s", lss)) for k in range(7)})
    amax = int.from_bytes(d[7:9], "little")
    print(f, len(d), "o mix" if d[0] == 0xC7 else "o v2", "amax", amax, "zeros", f"{np.mean(ys[0].numpy()==0):.2f}",
          {k: round(float(np.median([l[k] for l in L])) * 1e3) for k in L[0]}, flush=True)
