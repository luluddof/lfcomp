"""Ecart de +0,0021 : 1000 iterations, 3 graines, lambda 0,01. Original hors graphe contre rapide."""
from banc import *
_l = C.Trainer.loss
class Lent(C.Trainer):
    """Trainer d'origine, avec la garde toutes les 5 passes."""
    c, tp = 0, 0.
    def __init__(self, *a, garde=None, **k): super().__init__(*a, **k)
    def loss(self, *a, **k):
        self.c += 1
        if self.c % 5 == 0: torch.cuda.synchronize(); g(min(1., time.time() - self.tp)); self.tp = time.time()
        return _l(self, *a, **k)
for gr in (0, 1, 2):
    for n in sys.argv[1].split(","):
        essai("ec_rapide", n, 13, 1000, gr)
        cle = f"ec_original|{n}|13|1000|{gr}"
        if cle not in lire():
            tr = Lent(photo(n), M.lam_of(13), seed=gr); t, p = sync(), g.pause; tr.fit(1000); tr.t_net = sync() - t - g.pause + p
            r = bilan(tr); R = lire(); R[cle] = r; json.dump(R, open(FB, "w"), indent=0); print(cle, r["lnJ"], r["t"], f"{g.temp}C max {g.maxi}", flush=True)
