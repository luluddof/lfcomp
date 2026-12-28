"""Sans carte graphique : Trainer.fit d'origine contre Rapide.fit, meme suite de bruit imposee, petit morceau de photo.
Un pas d'apprentissage, une temperature, un etat d'Adam ou un choix different donnerait un ecart net."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = ""
from rapide import *
torch.set_num_threads(2); vrai, vrai_l = torch.randn, torch.randn_like
from verif_bruit import Bruit
x = photo("t05")[200:264, 300:396]; it = int(sys.argv[1])
for li in (0, 13):
    ref = None
    for nom, cl, kw in (("original", C.Trainer, {}), ("origine", Rapide, dict(moteur="origine", graphe=False)),
                        ("rapide f32", Rapide, dict(graphe=False, f32=True)), ("rapide bf16", Rapide, dict(graphe=False))):
        tr = cl(x, M.lam_of(li), device="cpu", **kw); b = Bruit(vrai)
        torch.randn_like = lambda a: b(a.numel()).view(a.shape); torch.randn = lambda n, device=None: b(n)
        tr.fit(it); torch.randn, torch.randn_like = vrai, vrai_l
        z = torch.cat([a.detach().flatten() for a in tr.z]); w = torch.cat([tr.th[k].detach().flatten() for k in tr.tun]); y = torch.cat([a.flatten() for a in tr.y])
        w0 = torch.cat([tr.base[k].flatten() for k in tr.tun]); J = lnJ(tr, tr.y)[0]
        if ref is None: ref = z, w, y
        print(f"lambda {li} {nom:12s} bruit tire {b.tot} lnJ {J:.5f} | latents ecart max {(z - ref[0]).abs().max():.1e}, symboles differents {(y != ref[2]).sum().item()}/{y.numel()}"
              f" | poids : ecart {(w - ref[1]).norm():.1e} pour un deplacement de {(ref[1] - w0).norm():.1e}", flush=True)
