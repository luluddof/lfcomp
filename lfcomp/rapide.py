"""Encodeur plus rapide. Memes calculs que codec.Trainer, organises autrement ; le format ne change pas.

- regle    : un pas complet (avant, arriere, Adam) est capture dans un graphe CUDA, puis rejoue. Python ne ralentit
             plus la carte. Canaux en dernier, noyaux regroupes, poids fixes deja en bfloat16.
- quantize : pour chaque groupe de poids, seules les parties touchees sont recalculees. Memes couts, bit a bit.
- grille   : entropy.model_grid, une tache par ligne (l'encodeur connait deja tous les latents). Memes entiers.
"""
import math
import time

import numba as nb
import numpy as np
import torch
import torch.nn.functional as F

from . import entropy as E
from . import model as M

BF, CL = torch.bfloat16, torch.channels_last
B1, B2, EPS = 0.8, 0.95, 1e-12          # Adam, comme dans Trainer.fit
MIN_ITERS = 20                          # en dessous, la capture ne rapporte rien


# --- modele pour le reglage : seuls les latents et les poids reglables ont un gradient ----

class _ConvFixe(torch.autograd.Function):
    """conv2d a noyau fixe ; le gradient de l'entree est une convolution directe."""

    @staticmethod
    def forward(ctx, x, k, pad):
        ctx.k, ctx.pad = k, pad
        return F.conv2d(x, k, padding=pad)

    @staticmethod
    def backward(ctx, g):
        k, p = ctx.k, ctx.pad
        t = getattr(k, "_transpose", None)
        if t is None:
            t = k._transpose = k.transpose(0, 1).flip(2, 3).contiguous(memory_format=CL)
        return F.conv2d(g, t, padding=(k.shape[2] - 1 - p, k.shape[3] - 1 - p)), None, None


def _conv(x, k, b=None, pad=1):
    y = _ConvFixe.apply(x, k, pad)
    return y if b is None else y + b.view(1, -1, 1, 1)


class _Modele:
    """Comme model.forward pour une seule image, a la precision de bfloat16 pres."""

    def __init__(self, cfg, base, tun, li, dev):
        self.cfg, self.li, nh = cfg, li / 4, cfg.nh
        self.w = {k: v.to(BF).contiguous(memory_format=CL) if v.dim() == 4 else v.to(BF)
                  for k, v in base.items() if k not in tun}
        self.K, self.W2, self.masque, self.l1 = {}, {}, {}, {}
        for s in range(cfg.nsets):      # voisins causaux (W1) et composantes deja lues (X) : un seul noyau
            n, p = cfg.nc(s), f"ar{s}."
            K = torch.zeros(n * nh, 2 * n, 4 if n == 1 else 5, 7, device=dev)
            for c in range(n):
                r = slice(c * nh, (c + 1) * nh)
                w = torch.zeros(nh, 2, 28, device=dev)
                w[:, :, M._CIDX.to(dev)] = base[p + "W1"][r]
                K[r, 2 * c:2 * c + 2, :4] = w.view(nh, 2, 4, 7)
                for d in range(c):
                    X = base[p + f"X{c}"]
                    K[r, 2 * d, 2:5, 2:5] += X[:, d]
                    K[r, 2 * d + 1, 2:5, 2:5] += X[:, c + d]
            self.K[s] = K.to(BF).contiguous(memory_format=CL)
            self.W2[s] = torch.block_diag(*base[p + "W2"].view(n, nh, nh)).t().contiguous().to(BF)
            self.masque[s] = torch.block_diag(*[torch.ones(2, nh, device=dev)] * n)
            self.l1[s] = base[p + "l1"] * self.li

    def _contexte(self, y, k, G):
        w, s, t = self.w, self.cfg.s(k), self.cfg.s(k - 1)
        y = (y * 2.0 ** -k).to(BF)
        if G is None:
            G = y.new_zeros(1, self.cfg.gc, *y.shape[-2:])
        x = torch.cat([G, y, y.abs(), y.new_full((1, 1, *y.shape[-2:]), self.li)], 1).contiguous(memory_format=CL)
        x = _conv(x, w[f"ent.in{s}"], w[f"ent.inb{s}"])
        for i in range(self.cfg.fd):
            x = x + _conv(F.hardswish(x), w[f"ent.m{i}{s}"], w[f"ent.mb{i}{s}"])
        return _conv(F.hardswish(x), w[f"ent.out{s}{t}"], w[f"ent.outb{s}{t}"], 0)

    def entropie(self, th, ys):
        cfg, j = self.cfg, len(self.cfg.grids)
        mus, lss = [None] * cfg.levels, [None] * cfg.levels
        G = P = None
        for k in range(cfg.levels - 1, -1, -1):
            y, s = ys[k], cfg.s(k)
            _, n, H, Wd = y.shape
            p = f"ar{s}."
            j -= n
            v = y * 2.0 ** -k
            v = torch.stack([v, v.abs()], 2).view(1, 2 * n, H, Wd).to(BF).contiguous(memory_format=CL)
            h = _ConvFixe.apply(F.pad(v, (3, 3, 3, 0 if n == 1 else 1)), self.K[s], 0)
            h = h + (th[p + "b1"] + self.l1[s]).to(BF).view(1, -1, 1, 1)
            if P is not None:
                h = h + P
            h = F.hardswish(h).permute(0, 2, 3, 1).reshape(H * Wd, n * cfg.nh)
            h = F.hardswish(torch.addmm(th[p + "b2"].to(BF), h, self.W2[s]))
            W3 = th[p + "W3"] if n == 1 else th[p + "W3"].repeat(1, n) * self.masque[s]
            o = (h @ W3.to(BF).t()).float() + th["ar.o"][j:j + n].reshape(1, -1)
            o = o.t().reshape(1, 2 * n, H, Wd)
            mus[k], lss[k] = o[:, 0::2] * 2.0 ** k, o[:, 1::2] + k
            if k:
                G, P = M.split_context(cfg, self._contexte(y, k, G), k - 1, *ys[k - 1].shape[-2:])
        return mus, lss

    def synthese(self, th, ys, mus, lss):
        cfg, w, j = self.cfg, self.w, len(self.cfg.grids)
        st = 2.0 ** (self.li / 2) * M.step(M.LAM0)
        f = lin = None
        for k in range(cfg.levels - 1, -1, -1):
            s, y, a = cfg.s(k), ys[k], st * 2.0 ** -k
            n, H, Wd = y.shape[1:]
            j -= n
            r = y * a
            x3 = F.conv2d(r, th["syn.lin"][:, j:j + n, None, None])
            lin = x3 if lin is None else x3 + M.up2(lin, th["up"][k], H, Wd)
            if f is None:
                f = y.new_zeros(1, cfg.sc[s], H, Wd, dtype=BF)
            x = [r * M.AMP, mus[k] * (a * M.AMP), (lss[k].clamp(-5, 6) - k) / 4]
            x = torch.cat([f] + [t.to(BF) for t in x] + [f.new_full((1, 1, H, Wd), self.li)], 1)
            x = _conv(x.contiguous(memory_format=CL), w[f"syn.in{s}"], th[f"syn.inb{s}"].to(BF))
            for i in range(cfg.sd):
                z = _conv(F.hardswish(x), w[f"syn.r{i}a{s}"], w[f"syn.rb{i}a{s}"])
                x = x + _conv(F.hardswish(z), w[f"syn.r{i}b{s}"], w[f"syn.rb{i}b{s}"])
            if k:
                f = M._shuffle(_conv(F.hardswish(x), w[f"syn.up{s}{cfg.s(k - 1)}"], None, 0), *ys[k - 1].shape[-2:])
        o = F.conv2d(F.hardswish(x), th["syn.out"].to(BF), padding=1)
        return lin + th["syn.b"].view(1, 3, 1, 1) + o.float() / M.AMP

    def __call__(self, th, ys):
        mus, lss = self.entropie(th, ys)
        bits = sum(M.laplace_bits(y, m, s).sum() for y, m, s in zip(ys, mus, lss))
        return self.synthese(th, ys, mus, lss), bits


# --- reglage dans un graphe CUDA -----------------------------------------------------------

class _Pas:
    """Un pas de reglage, capture une fois puis rejoue. Le graphe lit et ecrit des ADRESSES fixes :
    tous ses tenseurs restent donc attaches a cet objet, tant que le graphe existe."""

    def __init__(self, tr, modele, latents, poids, etat=None):
        dev = tr.dev
        self.tr, self.modele, self.latents, self.poids = tr, modele, latents, poids
        blocs = (list(tr.z) if latents else []) + ([tr.th[k] for k in tr.tun] if poids else [])
        self.formes = [b.shape for b in blocs]
        self.nz = sum(z.numel() for z in tr.z) if latents else 0
        self.x = torch.cat([b.detach().float().flatten() for b in blocs])
        self.lev = torch.cat([torch.full((z.numel(),), tr.hp["lev"] ** k, device=dev) for k, z in enumerate(tr.z)])
        self.base = torch.cat([tr.base[k].flatten() for k in tr.tun])
        self.T, self.sg, self.t = (torch.zeros((), device=dev) for _ in range(3))
        self.lr = torch.zeros(2, device=dev)                    # latents, poids
        self.m, self.v = torch.zeros_like(self.x), torch.zeros_like(self.x)
        self.bJ, self.bx = torch.full((), math.inf, device=dev), self.x.clone()     # meilleur tour (latents fixes)
        depart = self.x.clone()
        self.T.fill_(0.25)
        self.sg.fill_(0.2)
        for _ in range(2):                                      # pas a vide : choix des noyaux, memoire
            self._calcul()
        torch.cuda.synchronize()
        self.g = torch.cuda.CUDAGraph()
        flux = torch.cuda.current_stream()
        try:
            with torch.cuda.graph(self.g):
                self._calcul()
        finally:                                                # si la capture est refusee, torch laisse son flux actif
            torch.cuda.set_stream(flux)
        for a, b in zip((self.x, self.bx, self.m, self.v, self.t), (depart, depart) + (etat or (0.0, 0.0, 0.0))):
            a.copy_(b) if torch.is_tensor(b) else a.fill_(b)
        self.bJ.fill_(math.inf)

    def vues(self, x):
        out, i = [], 0
        for s in self.formes:
            n = math.prod(s)
            out.append(x[i:i + n].view(s))
            i += n
        n = len(self.tr.z) if self.latents else 0
        return out[:n], dict(zip(self.tr.tun, out[n:]))

    def _calcul(self):
        tr, hp, nz = self.tr, self.tr.hp, self.nz
        x = self.x.detach().requires_grad_()                    # neuf a chaque pas : exige par la capture
        z, w = self.vues(x)
        ys = tr.y if not self.latents else []
        if self.latents:
            c = 1 / (2 * torch.tanh(0.5 / self.T))

            def doux(u):
                f = torch.floor(u.detach()) + 0.5
                return f + torch.tanh((u - f) / self.T) * c
            y, i = doux(doux(x[:nz] * self.lev) + torch.randn(nz, device=x.device) * self.sg), 0
            for a in z:
                ys.append(y[i:i + a.numel()].view(a.shape))
                i += a.numel()
        im, bits = self.modele({**tr.base, **w}, ys)
        L = (im - tr.x).square().mean() + tr.lam * bits / tr.npx
        if self.poids:
            L = L + hp["pen"] * tr.lam / tr.npx * torch.log2(1 + (x[nz:] - self.base).abs() * 512).sum()
        g, = torch.autograd.grad(torch.log(L), x)
        with torch.no_grad():
            if not self.latents:
                self.bx.copy_(torch.where(L < self.bJ, self.x, self.bx))
                self.bJ.copy_(torch.minimum(self.bJ, L))
            self.t.add_(1)
            self.m.lerp_(g, 1 - B1)
            self.v.mul_(B2).addcmul_(g, g, value=1 - B2)
            u = self.m / ((self.v / (1 - B2 ** self.t)).sqrt_().add_(EPS)) / (1 - B1 ** self.t)
            if nz:
                self.x[:nz].sub_(u[:nz] * self.lr[0])
            if self.poids:
                self.x[nz:].sub_(u[nz:] * self.lr[1])

    def __call__(self, lr_z, lr_w, T=None, sg=None):
        self.lr.copy_(torch.tensor([lr_z, lr_w]))
        if T is not None:
            self.T.fill_(T)
            self.sg.fill_(sg)
        self.g.replay()

    def etat_poids(self):
        return self.m[self.nz:].clone(), self.v[self.nz:].clone(), self.t.clone()


def regle(tr, iters, log=0):
    """Meme calendrier que Trainer.fit (pas, temperatures, bruit, fin en arrondi dur)."""
    from .codec import _cos
    hp, t0 = tr.hp, time.time()
    if log:
        tr.report("analyse", tr.ys(), t0)
    n2 = int(iters * hp["hard"]) if hp["tune"] else 0
    n1, tune = iters - n2, bool(hp["tune"])
    modele = _Modele(tr.cfg, tr.base, tr.tun, tr.li, tr.dev)
    pas = _Pas(tr, modele, True, tune)
    z, w = pas.vues(pas.x)                  # tr.z et tr.th suivent le reglage en direct
    tr.z = z
    tr.th.update(w)
    for i in range(n1):
        t = i / n1
        c = _cos(1.0, hp["lr_end"], t)
        pas(hp["lr_lat"] * c, hp["lr_net"] * c, hp["T0"] + (hp["T1"] - hp["T0"]) * t,
            hp["s0"] + (hp["s1"] - hp["s0"]) * t)
        tr.souffle(i)
        if log and (i + 1) % log == 0:
            tr.report(f"{i + 1:6d} ", tr.ys(), t0)
    tr.z = [a.clone() for a in z]
    tr.th.update({k: v.clone() for k, v in w.items()})
    tr.y = [torch.round(y) for y in tr.ys()]
    if tune:                                # fin : latents arrondis, seuls les poids bougent encore
        etat = pas.etat_poids()
        del pas, z, w
        if n2:
            pas = _Pas(tr, modele, False, True, etat)
            for i in range(n2 + 1):         # le dernier tour ne sert qu'a mesurer
                pas(0.0, hp["lr_net"] * _cos(0.3, 0.01, i / n2) if i < n2 else 0.0)
                tr.souffle(i)
            tr.th.update({k: v.clone() for k, v in pas.vues(pas.bx)[1].items()})
    if log:
        tr.report("final  ", tr.y, t0)
    return tr


# --- quantification des poids : passe avant partielle ----------------------------------------

class _Etat:
    """Valeurs intermediaires de model.forward pour des latents fixes. Les operations gardees sont EXACTEMENT
    celles de model.py, dans le meme ordre : toute difference changerait les choix de quantize."""

    def __init__(self, tr, th):
        self.tr, self.cfg, self.ys, self.l, self.c = tr, tr.cfg, tr.y, tr.l, {}
        cfg, L = self.cfg, self.cfg.levels
        self.j0, j = [0] * L, len(cfg.grids)
        for k in range(L - 1, -1, -1):
            j -= cfg.nc(k)
            self.j0[k] = j
        with torch.autocast(tr.dev, BF):
            G = P = None
            for k in range(L - 1, -1, -1):              # ce qui ne depend d'aucun poids reglable
                y, n, p = self.ys[k], cfg.nc(k), f"ar{cfg.s(k)}."
                B, _, H, Wd = y.shape
                self.c["P", k] = P
                if n > 1:
                    self.c["X", k] = torch.cat([torch.zeros(B, cfg.nh, H, Wd, device=tr.dev)] +
                                               [M.cross(th, cfg, y, k, c) for c in range(1, n)], 1)
                v = F.pad(M.norm_lat(y, k), (3, 3, 3, 0))
                v = torch.stack([v, v.abs()], 2).view(B, 2 * n, H + 3, Wd + 6)
                W = th[p + "W1"]
                K = W.new_zeros(W.shape[0], 2, 28).index_copy(2, M._CIDX.to(W.device), W).view(-1, 2, 4, 7)
                if n > 1:
                    Kd = K.new_zeros(n * cfg.nh, 2 * n, 4, 7)
                    for c in range(n):
                        r = slice(c * cfg.nh, (c + 1) * cfg.nh)
                        Kd[r, 2 * c:2 * c + 2] = K[r]
                    K = Kd
                self.c["V", k] = F.conv2d(v, K)
                if k:
                    G, P = M.split_context(cfg, M.context(th, cfg, self.ys, self.l, k, G), k - 1,
                                           *self.ys[k - 1].shape[-2:])
        self.J = self.essai(th, None)
        self.accepte(self.der)

    def accepte(self, d):
        self.c.update(d)

    def essai(self, th, nom):
        """Cout si seul le groupe nom a change depuis le dernier etat accepte (None : tout calculer).
        self.der : les valeurs recalculees, a donner a accepte."""
        cfg, tr, L, l = self.cfg, self.tr, self.cfg.levels, self.l
        d, depuis = {}, L - 1 if nom is None else -1    # depuis : niveau ou reprendre la synthese

        def lit(*a):
            return d[a] if a in d else self.c[a]
        with torch.autocast(tr.dev, BF):
            if nom is None or nom.startswith("ar"):
                s = None if nom in (None, "ar.o") else int(nom[2])
                e = 0 if nom is None else {"b1": 0, "b2": 1, "W3": 2, "o": 3}[nom.split(".")[1]]
                for k in range(L - 1, -1, -1):
                    if s is not None and cfg.s(k) != s:
                        continue
                    depuis = max(depuis, k)
                    n, p, j = cfg.nc(k), f"ar{cfg.s(k)}.", self.j0[k]
                    if e < 1:
                        h = M.base_h1(th, cfg, self.ys[k], l, k, self.c["P", k])
                        if n > 1:
                            h = h + self.c["X", k]
                        d["A", k] = M._gmul(F.hardswish(h + self.c["V", k]), th[p + "W2"], n)
                    if e < 2:
                        d["H", k] = F.hardswish(lit("A", k) + th[p + "b2"].view(1, -1, 1, 1))
                    if e < 3:
                        d["O", k] = M._gmul(lit("H", k), th[p + "W3"], n).float()
                    o = lit("O", k) + th["ar.o"][j:j + n].reshape(1, -1, 1, 1)
                    d["mu", k], d["ls", k] = o[:, 0::2] * 2.0 ** k, o[:, 1::2] + k
                    d["b", k] = M.laplace_bits(self.ys[k], d["mu", k], d["ls", k]).flatten(1).sum(1)
                d[("bits",)] = sum(lit("b", k) for k in range(L))
            elif nom.startswith("syn.inb"):
                depuis = max(k for k in range(L) if cfg.s(k) == int(nom[-1]))
            st = (torch.exp2(l.to(self.ys[0].dtype) / 8) * M.step(M.LAM0)).view(-1, 1, 1, 1)
            if nom in (None, "syn.lin", "up"):
                lin = None
                for k in range(L - 1, -1, -1):
                    y, j, n = self.ys[k], self.j0[k], cfg.nc(k)
                    if nom != "up":
                        with torch.autocast(tr.dev, enabled=False):
                            d["x3", k] = torch.einsum("dc,bchw->bdhw", th["syn.lin"][:, j:j + n],
                                                      (y * (st * 2.0 ** -k)).float())
                    x3 = lit("x3", k)
                    lin = x3 if lin is None else x3 + M.up2(lin, th["up"][k], *y.shape[-2:])
                d[("lin",)] = lin
            for k in range(depuis, -1, -1):
                s, y = cfg.s(k), self.ys[k]
                a = st * 2.0 ** -k
                f = y.new_zeros(y.shape[0], cfg.sc[s], *y.shape[-2:]) if k == L - 1 else lit("f", k)
                q = lit("ls", k).clamp(-5, 6)
                x = torch.cat([f, y * a * M.AMP, (lit("mu", k) * a) * M.AMP, (q - k) / 4, M._lmap(l, y, False)], 1)
                x = F.conv2d(x, th[f"syn.in{s}"], th[f"syn.inb{s}"], padding=1)
                for i in range(cfg.sd):
                    z = F.conv2d(F.hardswish(x), th[f"syn.r{i}a{s}"], th[f"syn.rb{i}a{s}"], padding=1)
                    x = x + F.conv2d(F.hardswish(z), th[f"syn.r{i}b{s}"], th[f"syn.rb{i}b{s}"], padding=1)
                x = F.hardswish(x)
                if k:
                    d["f", k - 1] = M._shuffle(F.conv2d(x, th[f"syn.up{s}{cfg.s(k - 1)}"]),
                                               *self.ys[k - 1].shape[-2:])
                else:
                    d[("x",)] = x
            if depuis >= 0 or nom == "syn.out":
                d[("out",)] = F.conv2d(lit("x"), th["syn.out"], padding=1).float() / M.AMP
            im = lit("lin") + th["syn.b"].view(1, 3, 1, 1) + lit("out")
        self.der = d
        return ((im.float() - tr.x).square().mean() + tr.lam * lit("bits").sum() / tr.npx).item()


@torch.no_grad()
def quantize(tr):
    """Memes choix que l'ancien Trainer.quantize."""
    from .codec import NET_AMAX
    cur, plan = dict(tr.base), {}
    if not tr.hp["tune"]:
        return cur, plan
    cur.update({k: tr.th[k].detach().clone() for k in tr.tun})
    etat = _Etat(tr, cur)
    for k in tr.tun:
        d = (tr.th[k] - tr.base[k]).double()
        cur[k] = tr.base[k]
        best, bad = (etat.essai(cur, k), None, tr.base[k], etat.der), 0
        for q in range(4, 13):
            v = torch.round(d * 2 ** q)
            vi = v.cpu().numpy().astype(np.int64).ravel()
            if not vi.any():
                continue
            if np.abs(vi).max() > NET_AMAX:
                break
            si, bits = E.best_scale(vi, None, NET_AMAX)
            cur[k] = (tr.base[k].double() + v / 2 ** q).float()
            J = etat.essai(cur, k) + tr.lam * (bits + 11) / tr.npx
            if J < best[0]:
                best, bad = (J, (q, si, vi), cur[k], etat.der), 0
            else:
                bad += 1
                if bad >= 4:
                    break
        cur[k] = best[2]
        etat.accepte(best[3])
        if best[1]:
            plan[k] = best[1]
    return cur, plan


# --- lois des latents, une tache par ligne ------------------------------------------------------

@nb.njit(cache=True, parallel=True)
def grille(lat, base, causal, W1, W2, b2, W3, o, lev, amax, inv_scale, expneg):
    """Meme resultat que entropy.model_grid."""
    h, w = lat.shape
    unit, lim = E.F1 / (1 << lev), (amax + 1) * E.MU_Q
    buf = np.zeros((h + E.PAD, w + 2 * E.PAD))
    buf[E.PAD:, E.PAD:E.PAD + w] = lat * unit
    st, fr = np.empty((h, w), np.int64), np.empty((h, w), np.int64)
    mus, sis = np.empty((h, w), np.int64), np.empty((h, w), np.int64)
    for y in nb.prange(h):
        h1, h2 = np.empty(W2.shape[0]), np.empty(W2.shape[0])
        for x in range(w):
            mu, si = E._params(buf, base, y, x, causal, W1, W2, b2, W3, o, h1, h2, lev)
            mu = max(-lim, min(lim, mu))
            mus[y, x], sis[y, x] = mu, si
            lo = E._cdf(lat[y, x], mu, inv_scale[si], amax, expneg)
            st[y, x] = lo
            fr[y, x] = E._cdf(lat[y, x] + 1, mu, inv_scale[si], amax, expneg) - lo
    return st, fr, mus, sis
