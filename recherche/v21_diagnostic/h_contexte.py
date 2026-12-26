"""Le contexte causal de la v2 (3 cases) est-il trop court ? Correction apprise par image sur les latents reels, niveaux 0 et 1, luma.
mu' = mu + A*y(voisins causaux jusqu'a R) ; log2 b' = ls + c0 + c1*ls + B*|y|(voisins). Bits = loi de Laplace de la v2. Poids comptes 10 bits.
Appris sur les lignes paires de blocs de 32 lignes, mesure sur les autres (puis l'inverse) : pas de surapprentissage cache."""
from outils import *
import torch, torch.nn.functional as F
torch.set_num_threads(2)
from lfcomp import model as M
def essai(y, mu, ls, R, it=150):
    h, w = y.shape; g = 2.0; tot = 0
    Y = torch.from_numpy(y).float()[None, None]; mu, ls = torch.from_numpy(mu), torch.from_numpy(ls)
    m = torch.zeros(R + 1, 2 * R + 1); m[:R] = 1; m[R, :R] = 1
    P = F.pad(Y, (R, R, R, 0)); X = torch.cat([P, P.abs()], 1)
    rows = (torch.arange(h) // 32) % 2; out = []
    for pli in (0, 1):
        A = torch.zeros(2, 2, R + 1, 2 * R + 1, requires_grad=True); c = torch.zeros(2, requires_grad=True)
        opt = torch.optim.Adam([{"params": [A], "lr": 2e-3}, {"params": [c], "lr": 1e-2}])
        for i in range(it + 1):
            for gr in opt.param_groups: gr["lr"] = gr["lr"] * (0.1 if i == int(it * .7) else 1)
            o = F.conv2d(X, A * m)[0]; s = torch.exp2(ls.clamp(-5, 10))
            b = M.laplace_bits(Y[0, 0], mu + o[0] * s.clamp(max=1), ls + c[0] + c[1] * ls / 4 + o[1])
            if i == it: break
            opt.zero_grad(); b[rows == pli].mean().backward(); opt.step()
        out.append(b[rows != pli].sum().item())
    return sum(out) / 8
for lam in ("0.001", "0.0003"):
    for im in IMS:
        z = v2(im, lam); n = int(z["n"]); s = []
        for k in (0, 1):
            y, mu, ls = z[f"y{k}"][0].astype(np.float32), z[f"m{k}"][0], z[f"s{k}"][0]
            b0 = z[f"b{k}"][0].sum() / 8
            r = [essai(y, mu, ls, R) for R in (3, 8)]
            s.append(f"niveau {k} : {b0:.0f} o, contexte 3 {100*(r[0]-b0)/n:+.2f}%, contexte 8 {100*(r[1]-b0)/n:+.2f}% du fichier")
        print(lam, im, " | ".join(s), flush=True)
