"""Sans carte graphique : la BOUCLE seule (bruit, pas, temperatures, Adam, phase finale, meilleur tour).
Le modele est remplace par un cout simple et lisse, donc les deux versions doivent suivre la meme trajectoire sur 1000 iterations."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = ""
from rapide import *
from verif_bruit import Bruit
torch.set_num_threads(2); vrai, vrai_l, sr0, step0 = torch.randn, torch.randn_like, M.soft_round, torch.optim.Adam.step
x = photo("t05")[200:264, 300:396]; it = 1000
def cout(self, ys, th=None):
    th = th or self.th
    if not hasattr(self, "c"):
        g = torch.Generator().manual_seed(1); self.c = [vrai(y.shape, generator=g) * 3 for y in ys]; self.d = {k: self.base[k] + .02 * vrai(self.base[k].shape, generator=g) for k in self.tun}
    L = sum(((y - c).square() + .3 * (y.abs() + .1).log()).sum() for y, c in zip(ys, self.c)) / 1e4 + 3
    L = L + sum((th[k] - self.d[k]).square().sum() for k in self.tun) * (1 + .1 * torch.tanh(ys[3]).mean())
    return L, L.detach(), L.detach()
for tune in (False, True):
    J = {}
    for nom, cl, kw in (("original", C.Trainer, {}), ("rapide", Rapide, dict(moteur="origine", graphe=False))):
        C.Trainer.loss = C_LOSS = globals().get("C_LOSS", C.Trainer.loss)
        tr = cl(x, 1e-3, device="cpu", tune=tune, **kw); b = Bruit(vrai); C.Trainer.loss = cout; journal = []
        torch.randn_like = lambda a: b(a.numel()).view(a.shape); torch.randn = lambda n, device=None: b(n)
        def sr(y, T): journal.append(T); return sr0(y, T)
        def st(self, *a, **k): journal.append([p["lr"] for p in self.param_groups]); return step0(self, *a, **k)
        M.soft_round, torch.optim.Adam.step = sr, st
        t = time.time(); tr.fit(it); torch.randn, torch.randn_like, M.soft_round, torch.optim.Adam.step, C.Trainer.loss = vrai, vrai_l, sr0, step0, C_LOSS
        J[nom] = torch.cat([a.detach().flatten() for a in tr.z]), torch.cat([tr.th[k].detach().flatten() for k in tr.tun]), torch.cat([a.flatten() for a in tr.y]), b.tot
        w0 = torch.cat([tr.base[k].flatten() for k in tr.tun])
    a, c = J["original"], J["rapide"]
    print(f"ecarts de poids {tune} : bruit tire {a[3]} / {c[3]} ; latents : ecart moyen {(a[0]-c[0]).abs().mean():.1e} max {(a[0]-c[0]).abs().max():.1e}, symboles differents {(a[2]!=c[2]).sum().item()}/{a[2].numel()} ;"
          f" poids : ecart {(a[1]-c[1]).norm():.1e} pour un deplacement de {(a[1]-w0).norm():.1e}", flush=True)
