"""Commande « lfcomp encode » complete, ancien contre nouveau, chacun dans un processus neuf, en alternant.
duel.py photos tours lambda. Les pauses contre la chaleur sont comptees a part. Resultats dans duel.json."""
import json, math, os, re, subprocess, sys, tempfile
import numpy as np
from PIL import Image
ICI = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(ICI)); PY = sys.executable
ENFANT = """
import sys, time; t0 = time.perf_counter(); sys.path.insert(0, r'%s')
from outils import Garde
from lfcomp import codec, __main__ as m
import torch
codec.Trainer.__init__ = __import__('outils')._init          # vrai comportement par defaut
g = Garde(); g.lit()
fin = time.time() + 240
while g.temp > 74 and time.time() < fin: time.sleep(5); g.lit()     # temperature de depart proche
t0 = time.perf_counter(); codec.Trainer.pause = g; f = codec.Trainer.fit; T = {}
def fit(self, *a, **k):
    t, p = time.perf_counter(), g.pause; r = f(self, *a, **k); torch.cuda.synchronize(); T['reglage'] = time.perf_counter() - t - g.pause + p; return r
codec.Trainer.fit = fit
m.main(); print('TEMPS', time.perf_counter() - t0 - g.pause, T['reglage'], g.pause, g.maxi)
""" % ICI
sys.path.insert(0, R)
def vrai(png, lfc, lam):
    """lnJ avec les vrais octets et l'image decodee en 8 bits."""
    from lfcomp import fonction
    d = open(lfc, "rb").read(); a = np.array(Image.open(png).convert("RGB")) / 255.; m = ((fonction.decode(d) / 255. - a) ** 2).mean()
    li = 2. ** (round(4 * math.log2(lam / 1e-3)) / 4) * 1e-3
    return math.log(1e4 * (m + li * 8 * len(d) / a[..., 0].size)), -10 * math.log10(m)
if __name__ == "__main__":
    F = os.path.join(ICI, "duel.json"); D = json.load(open(F)) if os.path.exists(F) else []
    tmp = tempfile.mkdtemp()
    for tour in range(int(sys.argv[2])):
        for n in sys.argv[1].split(","):
            assert n[0] == "t"
            for nom in (("ancien", "nouveau") if tour % 2 == 0 else ("nouveau", "ancien")):
                out = os.path.join(tmp, f"{n}_{nom}.lfc")
                c = [PY, "-c", ENFANT, "encode", f"{R}/data/clic_dev/{n}.png", out, "--lam", sys.argv[3]] + (["--lent"] if nom == "ancien" else [])
                p = subprocess.run(c, cwd=R, capture_output=True, text=True)
                if p.returncode: print(p.stderr[-1500:]); sys.exit(1)
                a = [float(v) for v in re.search("TEMPS (.*)", p.stdout)[1].split()]
                lj, ps = vrai(f"{R}/data/clic_dev/{n}.png", out, float(sys.argv[3]))
                d = dict(tour=tour, photo=n, nom=nom, lam=sys.argv[3], total=a[0], reglage=a[1], pause=a[2], maxi=a[3], octets=os.path.getsize(out), lnJ=lj, psnr=ps)
                D.append(d); json.dump(D, open(F, "w"), indent=0); print(d, flush=True)
