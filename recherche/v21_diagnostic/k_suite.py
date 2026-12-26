"""NON TERMINE (trop lent sur CPU), aucun resultat. Convergence : on repart des latents du fichier (morceau 256x256) et on optimise encore, poids figes. J baisse-t-il plus sur les morceaux perdus ?"""
from outils import *
import math, time, torch
torch.set_num_threads(2)
from lfcomp import codec as C, model as M
IT = int(sys.argv[1])
for im, r, c in (("v11", 1, 2), ("v12", 1, 1), ("v09", 1, 1), ("v13", 1, 1)):
    lam = "0.001"; t = time.time()
    d = open(os.path.join(RAC, "bench/results/lfc/lfcomp2_1000", f"{im}_{lam}.lfc"), "rb").read(); _, th, *_ = C.parse(d); z = v2(im, lam)
    tr = C.Trainer(orig(im)[r * 256:r * 256 + 256, c * 256:c * 256 + 256], 1e-3, device="cpu", tune=False, lr_lat=0.02, T0=0.12, T1=0.08, s0=0.15, s1=0.12)
    tr.th = th
    Y = [torch.from_numpy(z[f"y{k}"][:, r * 256 >> k:(r * 256 + 256) >> k, c * 256 >> k:(c * 256 + 256) >> k].astype(np.float32))[None] for k in range(7)]
    f = lambda ys: (lambda J, m, b: (math.log(J.item()), -10 * math.log10(m.item()), b.item() / 65536))(*tr.loss(ys))
    with torch.no_grad(): a = f(Y)
    tr.z = [(y / tr.hp["lev"] ** k).requires_grad_() for k, y in enumerate(Y)]
    tr.fit(IT)
    with torch.no_grad(): b = f(tr.y)
    eq = math.exp(a[0]) * (math.exp(b[0] - a[0]) - 1) / 1e-3 / a[2] * 100
    print(im, r, c, "avant psnr %.3f bpp %.4f" % a[1:], "| apres %.3f %.4f" % b[1:], "| dlnJ %+.4f = %+.2f %% de debit" % (b[0] - a[0], eq), "| %d it %.0fs" % (IT, time.time() - t), flush=True)
