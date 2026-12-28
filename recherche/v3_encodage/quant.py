"""quantize incremental : seules les parties touchees par le groupe sont recalculees.
Les operations restantes sont exactement celles de model.py, donc les couts J sont egaux bit a bit."""
from outils import *
import torch.nn.functional as F

class Etat:
    """Valeurs intermediaires de la passe avant, pour des latents fixes."""
    def __init__(self, tr, th):
        self.tr, self.cfg, self.ys, self.l, self.dev = tr, tr.cfg, tr.y, tr.l, tr.dev
        cfg = self.cfg; L = cfg.levels
        self.j0, j = [0] * L, len(cfg.grids)
        for k in range(L - 1, -1, -1): j -= cfg.nc(k); self.j0[k] = j
        self.c = {}                                   # valeurs valides ; les essais ecrivent dans une copie
        with torch.autocast(self.dev, torch.bfloat16):
            G = P = None
            for k in range(L - 1, -1, -1):            # tout ce qui ne depend d'aucun poids reglable
                y, n, p = self.ys[k], cfg.nc(k), f"ar{cfg.s(k)}."; B, _, H, Wd = y.shape
                self.c["P", k] = P
                if n > 1:
                    self.c["X", k] = torch.cat([torch.zeros(B, cfg.nh, H, Wd, device=self.dev)] +
                                               [M.cross(th, cfg, y, k, c) for c in range(1, n)], 1)
                v = F.pad(M.norm_lat(y, k), (3, 3, 3, 0))
                v = torch.stack([v, v.abs()], 2).view(B, 2 * n, H + 3, Wd + 6)
                W = th[p + "W1"]
                K = W.new_zeros(W.shape[0], 2, 28).index_copy(2, M._CIDX.to(W.device), W).view(-1, 2, 4, 7)
                if n > 1:
                    Kd = K.new_zeros(n * cfg.nh, 2 * n, 4, 7)
                    for c in range(n): Kd[c * cfg.nh:(c + 1) * cfg.nh, 2 * c:2 * c + 2] = K[c * cfg.nh:(c + 1) * cfg.nh]
                    K = Kd
                self.c["V", k] = M._FastConv.apply(v, K)
                if k: G, P = M.split_context(cfg, M.context(th, cfg, self.ys, self.l, k, G), k - 1, *self.ys[k - 1].shape[-2:])
        self.J = self.essai(th, None, self.c)

    def essai(self, th, nom, c=None):
        """Cout J si seul le groupe `nom` a change. c : ou ecrire les valeurs (self.c = accepter)."""
        cfg, tr = self.cfg, self.tr; d = c if c is not None else {}
        g = lambda *a: d[a] if a in d else self.c[a]
        L = cfg.levels; depuis = -1                   # depuis : niveau ou la synthese doit reprendre
        with torch.autocast(self.dev, torch.bfloat16):
            if nom is None or nom.startswith("ar"):
                s = None if nom in (None, "ar.o") else int(nom[2])
                e = 0 if nom is None else {"b1": 0, "b2": 1, "W3": 2, "o": 3}[nom.split(".")[1]]
                for k in range(L - 1, -1, -1):
                    if s is not None and cfg.s(k) != s: continue
                    depuis = max(depuis, k); n, p, j = cfg.nc(k), f"ar{cfg.s(k)}.", self.j0[k]
                    if e < 1:
                        h = M.base_h1(th, cfg, self.ys[k], self.l, k, self.c["P", k])
                        if n > 1: h = h + self.c["X", k]
                        d["A", k] = M._gmul(F.hardswish(h + self.c["V", k]), th[p + "W2"], n)
                    if e < 2: d["H", k] = F.hardswish(g("A", k) + th[p + "b2"].view(1, -1, 1, 1))
                    if e < 3: d["O", k] = M._gmul(g("H", k), th[p + "W3"], n).float()
                    o = g("O", k) + th["ar.o"][j:j + n].reshape(1, -1, 1, 1)
                    d["mu", k], d["ls", k] = o[:, 0::2] * 2.0 ** k, o[:, 1::2] + k
                    d["b", k] = M.laplace_bits(self.ys[k], d["mu", k], d["ls", k]).flatten(1).sum(1)
                bits = sum(g("b", k) for k in range(L)); d[("bits",)] = bits
            else: bits = self.c[("bits",)]
            if nom is None: depuis = L - 1
            if nom and nom.startswith("syn.inb"): depuis = max(k for k in range(L) if cfg.s(k) == int(nom[-1]))
            st = (torch.exp2(self.l.to(self.ys[0].dtype) / 8) * M.step(M.LAM0)).view(-1, 1, 1, 1)
            if nom in (None, "syn.lin", "up"):
                lin = None
                for k in range(L - 1, -1, -1):
                    y, j, n = self.ys[k], self.j0[k], cfg.nc(k)
                    if nom == "up": x3 = self.c["x3", k]
                    else:
                        with torch.autocast(self.dev, enabled=False):
                            x3 = torch.einsum("dc,bchw->bdhw", th["syn.lin"][:, j:j + n], (y * (st * 2.0 ** -k)).float())
                        d["x3", k] = x3
                    lin = x3 if lin is None else x3 + M.up2(lin, th["up"][k], *y.shape[-2:])
                d[("lin",)] = lin
            for k in range(depuis, -1, -1):
                s, y = cfg.s(k), self.ys[k]; a = st * 2.0 ** -k
                f = y.new_zeros(y.shape[0], cfg.sc[s], *y.shape[-2:]) if k == L - 1 else g("f", k)
                q = g("ls", k).clamp(-5, 6)
                x = torch.cat([f, y * a * M.AMP, (g("mu", k) * a) * M.AMP, (q - k) / 4, M._lmap(self.l, y, False)], 1)
                x = F.conv2d(x, th[f"syn.in{s}"], th[f"syn.inb{s}"], padding=1)
                for i in range(cfg.sd):
                    z = F.conv2d(F.hardswish(x), th[f"syn.r{i}a{s}"], th[f"syn.rb{i}a{s}"], padding=1)
                    x = x + F.conv2d(F.hardswish(z), th[f"syn.r{i}b{s}"], th[f"syn.rb{i}b{s}"], padding=1)
                if k: d["f", k - 1] = M._shuffle(F.conv2d(F.hardswish(x), th[f"syn.up{s}{cfg.s(k - 1)}"]), *self.ys[k - 1].shape[-2:])
                else: d[("x",)] = F.hardswish(x)
            if depuis >= 0 or nom == "syn.out": d[("out",)] = F.conv2d(g("x"), th["syn.out"], padding=1).float() / M.AMP
            im = g("lin") + th["syn.b"].view(1, 3, 1, 1) + g("out")
        mse = (im.float() - tr.x).square().mean()
        self.der = d
        return (mse + tr.lam * bits.sum() / tr.npx).item()

@torch.no_grad()
def quantize(self):
    """Memes choix que Trainer.quantize."""
    cur, plan = dict(self.base), {}
    if not self.hp["tune"]: return cur, plan
    cur.update({k: self.th[k].detach().clone() for k in self.tun})
    et = Etat(self, cur)
    for k in self.tun:
        d = (self.th[k] - self.base[k]).double()
        cur[k] = self.base[k]
        best = (et.essai(cur, k), None, self.base[k], et.der); bad = 0
        for q in range(4, 13):
            v = torch.round(d * 2 ** q); vi = v.cpu().numpy().astype(np.int64).ravel()
            if not vi.any(): continue
            if np.abs(vi).max() > C.NET_AMAX: break
            si, bits = E.best_scale(vi, None, C.NET_AMAX)
            cur[k] = (self.base[k].double() + v / 2 ** q).float()
            J = et.essai(cur, k) + self.lam * (bits + 11) / self.npx
            if J < best[0]: best, bad = (J, (q, si, vi), cur[k], et.der), 0
            else:
                bad += 1
                if bad >= 4: break
        cur[k] = best[2]; et.c.update(best[3])
        if best[1]: plan[k] = best[1]
    return cur, plan
