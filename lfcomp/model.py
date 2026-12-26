"""Modele LFComp v2 : latents multi-echelles -> image, et loi de probabilite des latents.

Les reseaux sont GRANDS, mais ils sont livres avec le decodeur : ils ne coutent rien
dans le fichier. Le fichier contient les latents et, si cela rapporte, de petits
ecarts sur quelques poids (TUNE).

Tout est fonctionnel : `th` est un dictionnaire de tenseurs. Le modele d'entropie
existe en deux modes avec le meme code :
  - flottant (entrainement, GPU) ;
  - entier exact (codage) : des entiers ranges dans des float64. Toutes les sommes
    restent sous 2^53, donc le resultat est le meme sur toutes les machines.
"""
import math

import torch
import torch.nn.functional as F

from . import entropy as E

ONE = float(E.ONE)
ILIM = 2.0 ** 30                            # borne des entiers : garantit des sommes sous 2^53
BICUBIC = (0.87890625, 0.26171875, -0.10546875, -0.03515625)
# Axes de couleur orthogonaux : luminance, rouge-vert, jaune-bleu (norme racine de 3)
DIRS = torch.tensor([[1., 1., 1.], [1.2247, -1.2247, 0.], [0.7071, 0.7071, -1.4142]])
LAM0 = 1e-3
AMP = 10.0                                  # les valeurs de l'image entrent x10 dans la synthese


class Config:
    def __init__(self, nh=48, fc=48, fd=2, gc=12, sc=(16, 32, 48, 48), sd=2, levels=7, kc=1):
        self.nh, self.fc, self.fd, self.gc = nh, fc, fd, gc     # entropie
        self.sc, self.sd = tuple(sc), sd                        # synthese
        self.levels, self.kc = levels, kc
        self.grids = E.grids(levels, kc)
        self.nsets = len(self.sc)

    def dict(self):
        return dict(nh=self.nh, fc=self.fc, fd=self.fd, gc=self.gc, sc=self.sc, sd=self.sd,
                    levels=self.levels, kc=self.kc)

    def s(self, k):
        """Les niveaux grossiers partagent leurs poids."""
        return min(k, self.nsets - 1)

    def nc(self, k):
        return 3 if k >= self.kc else 1

    def shapes(self):
        z, nh, fc, gc = {}, self.nh, self.fc, self.gc
        S = self.nsets
        for s in range(1, S):                    # contexte calcule au niveau s, pour s-1
            z[f"ent.in{s}"] = (fc, gc + 2 * self.nc(s) + 1, 3, 3)
            z[f"ent.inb{s}"] = (fc,)
            for i in range(self.fd):
                z[f"ent.m{i}{s}"] = (fc, fc, 3, 3)
                z[f"ent.mb{i}{s}"] = (fc,)
            for t in {self.s(k - 1) for k in range(1, self.levels) if self.s(k) == s}:
                n = 4 * (gc + nh * (3 if t >= self.kc else 1))
                z[f"ent.out{s}{t}"] = (n, fc, 1, 1)
                z[f"ent.outb{s}{t}"] = (n,)
        for s in range(S):                       # une ligne de blocs par composante
            n, p = self.nc(s), f"ar{s}."
            z[p + "W1"] = (n * nh, 2, len(E.CAUSAL))
            z[p + "b1"] = (n * nh,)
            z[p + "l1"] = (n * nh,)
            for c in range(1, n):
                z[p + f"X{c}"] = (nh, 2 * c, 3, 3)
            z[p + "W2"] = (n * nh, nh)
            z[p + "b2"] = (n * nh,)
            z[p + "W3"] = (2 * n, nh)
        z["ar.o"] = (len(self.grids), 2)
        for s in range(S - 1, -1, -1):
            up = self.sc[s]
            z[f"syn.in{s}"] = (self.sc[s], up + 3 * self.nc(s) + 1, 3, 3)
            z[f"syn.inb{s}"] = (self.sc[s],)
            for i in range(self.sd):
                for x in "ab":
                    z[f"syn.r{i}{x}{s}"] = (self.sc[s], self.sc[s], 3, 3)
                    z[f"syn.rb{i}{x}{s}"] = (self.sc[s],)
            for t in {self.s(k - 1) for k in range(1, self.levels) if self.s(k) == s}:
                z[f"syn.up{s}{t}"] = (4 * self.sc[t], self.sc[s], 1, 1)
        z["syn.out"] = (3, self.sc[0], 3, 3)
        z["syn.lin"] = (3, len(self.grids))
        z["syn.b"] = (3,)
        z["up"] = (self.levels - 1, 4)
        return z


# Seuls poids que le fichier peut corriger image par image.
def tunable(cfg):
    out = ["ar.o", "syn.b", "syn.lin", "syn.out", "up"]
    for s in range(cfg.nsets):
        out += [f"ar{s}.b1", f"ar{s}.b2", f"ar{s}.W3"]
        out += [f"syn.inb{s}"]
    return [k for k in cfg.shapes() if k in out]


def step(lam):
    """Pas de quantification theorique d'un pixel."""
    return math.sqrt(8.66 * lam)


def lcode(lam):
    """Lambda en 1/4 d'octave : un octet signe dans le fichier."""
    return max(-40, min(40, round(4 * math.log2(lam / LAM0))))


def lam_of(li):
    return LAM0 * 2.0 ** (li / 4)


def init_theta(cfg, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    t = {}
    for k, sh in cfg.shapes().items():
        if len(sh) > 1 and k not in ("up", "syn.lin", "ar.o"):
            fan = math.prod(sh[1:])
            t[k] = torch.randn(sh, generator=g) / math.sqrt(fan)
            if ".m" in k or ".r" in k and k[-2] == "b" or k.endswith("W3") or k == "syn.out":
                t[k] *= 0.1
            if k.endswith("W1"):
                t[k] *= 0.5
            if k.endswith("W2"):
                t[k] *= 1.4
        else:
            t[k] = torch.zeros(sh)
    t["up"] = torch.tensor(BICUBIC).repeat(cfg.levels - 1, 1)
    t["syn.b"] += 0.5
    t["syn.lin"] = DIRS[[c for _, c in cfg.grids]].t().clone()
    return {k: v.to(device) for k, v in t.items()}


def level_shapes(h, w, n=7):
    return [((h + (1 << k) - 1) >> k, (w + (1 << k) - 1) >> k) for k in range(n)]


def _up2(x, half, h, w):
    """Agrandissement x2 separable et symetrique, 8 coefficients. x : (C,1,h,w)."""
    k = torch.cat([half.flip(0), half])
    x = F.pad(x, (2, 2, 2, 2), mode="replicate")
    x = F.conv_transpose2d(x, k.view(1, 1, 8, 1), stride=(2, 1))
    x = F.conv_transpose2d(x, k.view(1, 1, 1, 8), stride=(1, 2))
    return x[:, :, 7:7 + h, 7:7 + w]


def up2(x, half, h, w):
    """En float32 : en bfloat16, l'erreur atteint 1/512 et coute 0,3 dB."""
    b, c = x.shape[:2]
    with torch.autocast(x.device.type, enabled=False):
        return _up2(x.float().reshape(b * c, 1, *x.shape[2:]), half.float(), h, w).view(b, c, h, w)


def pyramid(x, cfg):
    """Pyramide laplacienne de l'image (B,3,H,W), en unites de l'image. Un tenseur par niveau."""
    d = DIRS.to(x.device)
    half = torch.tensor(BICUBIC, device=x.device)
    n = cfg.levels
    with torch.autocast(x.device.type, enabled=False):
        p = [torch.einsum("cd,bdhw->bchw", d, x.float() - 0.5) / 3]
    for _ in range(1, n):
        a = p[-1]
        a = F.pad(a, (0, a.shape[3] % 2, 0, a.shape[2] % 2), mode="replicate")
        p.append(F.avg_pool2d(a, 2))
    out, rec = [None] * n, None
    for k in range(n - 1, -1, -1):
        r = p[k] if rec is None else p[k] - up2(rec, half, *p[k].shape[-2:])
        m = cfg.nc(k)
        out[k] = r[:, :m]
        rec = p[k] if m == 3 else torch.cat([p[k][:, :m], p[k][:, m:] - r[:, m:]], 1)
    return out


# --- operations communes aux deux modes -----------------------------------------

def _act(x, I):
    if not I:
        return F.hardswish(x)
    m = torch.floor(x * (x + 3 * ONE) / (6 * ONE))
    return torch.where(x <= -3 * ONE, torch.zeros_like(x), torch.where(x >= 3 * ONE, x, m))


def _conv(x, W, b, I):
    p = W.shape[-1] // 2
    if not I:
        return F.conv2d(x, W, b, padding=p)
    y = F.conv2d(x, W, None, padding=p)
    if b is not None:
        y = y + b.view(1, -1, 1, 1) * ONE
    return torch.floor(y / ONE).clamp(-ILIM, ILIM)


def _shuffle(x, h, w):
    return F.pixel_shuffle(x, 2)[:, :, :h, :w]


def _lmap(l, x, I):
    """Carte constante : lambda en octaves. l : (B,)."""
    v = l.to(x.dtype).view(-1, 1, 1, 1)
    return (v * (ONE / 4) if I else v / 4).expand(x.shape[0], 1, *x.shape[-2:])


def norm_lat(y, k, I=False):
    """Latent du niveau k divise par 2^k."""
    return y * (ONE if I else 1.0) * 2.0 ** -k


def context(th, cfg, ys, l, k, G, I=False):
    """Au niveau k (deja decode) : calcule le contexte du niveau k-1 (voir split_context)."""
    s, t = cfg.s(k), cfg.s(k - 1)
    y = norm_lat(ys[k], k, I)
    if G is None:
        G = y.new_zeros(y.shape[0], cfg.gc, *y.shape[-2:])
    x = torch.cat([G, y, y.abs(), _lmap(l, y, I)], 1)
    x = _conv(x, th[f"ent.in{s}"], th[f"ent.inb{s}"], I)
    for i in range(cfg.fd):
        x = x + _conv(_act(x, I), th[f"ent.m{i}{s}"], th[f"ent.mb{i}{s}"], I)
    return _conv(_act(x, I), th[f"ent.out{s}{t}"], th[f"ent.outb{s}{t}"], I)


def split_context(cfg, x, k, h, w):
    """Sortie de `context` agrandie au niveau k : (G, base par composante)."""
    x = _shuffle(x, h, w)
    return x[:, :cfg.gc], x[:, cfg.gc:]


class _FastConv(torch.autograd.Function):
    """conv2d sans marge ; gradient de l'entree par convolution directe (plus rapide ici)."""

    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x, k)
        return F.conv2d(x, k)

    @staticmethod
    def backward(ctx, g):
        x, k = ctx.saved_tensors
        gx, gk = _FastConv.grads(ctx, x.to(g.dtype), k.to(g.dtype), g)
        return None if gx is None else gx.to(x.dtype), None if gk is None else gk.to(k.dtype)

    @staticmethod
    def grads(ctx, x, k, g):
        kh, kw = k.shape[-2:]
        gx = F.conv2d(g, k.transpose(0, 1).flip(2, 3), padding=(kh - 1, kw - 1)) \
            if ctx.needs_input_grad[0] else None
        gk = torch.nn.grad.conv2d_weight(x, k.shape, g) if ctx.needs_input_grad[1] else None
        return gx, gk


_CIDX = torch.tensor([(dy + 3) * 7 + dx + 3 for dy, dx in E.CAUSAL.tolist()])


def base_h1(th, cfg, y, l, k, P, I=False):
    """Partie non causale de la 1re couche cachee, pour toutes les composantes du niveau k :
    lambda et contexte grossier. Il manque les autres composantes (voir cross)."""
    p = f"ar{cfg.s(k)}."
    b = th[p + "b1"].view(1, -1, 1, 1)
    li = l.to(b.dtype).view(-1, 1, 1, 1) / 4
    d = th[p + "l1"].view(1, -1, 1, 1) * li
    b = b + (torch.floor(d) if I else d)
    if P is not None:
        return b + P
    return b.expand(y.shape[0], -1, *y.shape[-2:])


def cross(th, cfg, y, k, c, I=False):
    """Apport des composantes deja decodees du meme niveau a la composante c >= 1."""
    v = norm_lat(y[:, :c], k, I)
    return _conv(torch.cat([v, v.abs()], 1), th[f"ar{cfg.s(k)}.X{c}"], None, I)


def _gmul(h, W, n):
    """Produit matriciel par composante : h (B, n*a, H, W), W (n*b, a) -> (B, n*b, H, W)."""
    B, _, H, Wd = h.shape
    a = W.shape[1]
    x = h.view(B, n, a, H * Wd).transpose(0, 1).transpose(2, 3).reshape(n, B * H * Wd, a)
    y = torch.bmm(x, W.view(n, -1, a).transpose(1, 2))
    return y.view(n, B, H * Wd, -1).permute(1, 0, 3, 2).reshape(B, -1, H, Wd)


def entropy_params(th, cfg, ys, l):
    """Loi de chaque latent (flottant). Rend deux listes par niveau : mu et log2(echelle)."""
    mus, lss = [None] * cfg.levels, [None] * cfg.levels
    G = P = None
    j = len(cfg.grids)
    for k in range(cfg.levels - 1, -1, -1):
        y, p, n = ys[k], f"ar{cfg.s(k)}.", ys[k].shape[1]
        B, _, H, Wd = y.shape
        j -= n
        h = base_h1(th, cfg, y, l, k, P)
        if n > 1:
            h = h + torch.cat([h.new_zeros(B, cfg.nh, H, Wd)] +
                              [cross(th, cfg, y, k, c) for c in range(1, n)], 1)
        v = F.pad(norm_lat(y, k), (3, 3, 3, 0))
        v = torch.stack([v, v.abs()], 2).view(B, 2 * n, H + 3, Wd + 6)
        W = th[p + "W1"]
        K = W.new_zeros(W.shape[0], 2, 28).index_copy(2, _CIDX.to(W.device), W).view(-1, 2, 4, 7)
        if n == 1:
            h = h + _FastConv.apply(v, K)
        else:                                    # une image par composante, canaux masques
            Kd = K.new_zeros(n * cfg.nh, 2 * n, 4, 7)
            for c in range(n):
                Kd[c * cfg.nh:(c + 1) * cfg.nh, 2 * c:2 * c + 2] = K[c * cfg.nh:(c + 1) * cfg.nh]
            h = h + _FastConv.apply(v, Kd)
        h = F.hardswish(_gmul(F.hardswish(h), th[p + "W2"], n) + th[p + "b2"].view(1, -1, 1, 1))
        o = _gmul(h, th[p + "W3"], n).float() + th["ar.o"][j:j + n].reshape(1, -1, 1, 1)
        mus[k], lss[k] = o[:, 0::2] * 2.0 ** k, o[:, 1::2] + k
        if k:
            G, P = split_context(cfg, context(th, cfg, ys, l, k, G), k - 1, *ys[k - 1].shape[-2:])
    return mus, lss


def laplace_bits(y, mu, ls):
    """Bits de chaque symbole : Laplace integree sur [y-0.5, y+0.5]."""
    ib = torch.exp2(-ls.clamp(E.LOG2_SCALE_MIN, 10.8))
    d = (y - mu).abs()
    e1 = torch.exp(-(d - 0.5).abs() * ib)
    e2 = torch.exp(-(d + 0.5) * ib)
    p = torch.where(d < 0.5, 1 - 0.5 * (e1 + e2), 0.5 * (e1 - e2))
    return -torch.log2(p.clamp_min(0) + 2.0 ** -22)


def synth(th, cfg, ys, mus, lss, l):
    """Latents (B,c,h,w) par niveau, plus leur loi -> image (B,3,H,W)."""
    st = (torch.exp2(l.to(ys[0].dtype) / 8) * step(LAM0)).view(-1, 1, 1, 1)
    f = lin = None
    j = len(cfg.grids)
    for k in range(cfg.levels - 1, -1, -1):
        s, y = cfg.s(k), ys[k]
        a = st * 2.0 ** -k
        n = y.shape[1]
        j -= n
        r = y * a
        with torch.autocast(y.device.type, enabled=False):
            x3 = torch.einsum("dc,bchw->bdhw", th["syn.lin"][:, j:j + n], r.float())
        lin = x3 if lin is None else x3 + up2(lin, th["up"][k], *y.shape[-2:])
        if f is None:
            f = y.new_zeros(y.shape[0], cfg.sc[s], *y.shape[-2:])
        q = lss[k].clamp(-5, 6)
        x = torch.cat([f, r * AMP, (mus[k] * a) * AMP, (q - k) / 4, _lmap(l, y, False)], 1)
        x = F.conv2d(x, th[f"syn.in{s}"], th[f"syn.inb{s}"], padding=1)
        for i in range(cfg.sd):
            z = F.conv2d(F.hardswish(x), th[f"syn.r{i}a{s}"], th[f"syn.rb{i}a{s}"], padding=1)
            x = x + F.conv2d(F.hardswish(z), th[f"syn.r{i}b{s}"], th[f"syn.rb{i}b{s}"], padding=1)
        if k:
            t = cfg.s(k - 1)
            f = _shuffle(F.conv2d(F.hardswish(x), th[f"syn.up{s}{t}"]), *ys[k - 1].shape[-2:])
    return lin + th["syn.b"].view(1, 3, 1, 1) + \
        F.conv2d(F.hardswish(x), th["syn.out"], padding=1).float() / AMP


def forward(th, cfg, yr, yb, l):
    """yr : latents vus par les reseaux ; yb : latents dont on compte les bits.
    Rend (image, bits par image du lot)."""
    mus, lss = entropy_params(th, cfg, yr, l)
    bits = sum(laplace_bits(b, m, s).flatten(1).sum(1) for b, m, s in zip(yb, mus, lss))
    return synth(th, cfg, yr, mus, lss, l), bits


# --- quantification -------------------------------------------------------------

def soft_round(x, T):
    f = torch.floor(x)
    return f + 0.5 + torch.tanh((x - f - 0.5) / T) / (2 * math.tanh(0.5 / T))


def ste_round(x):
    return x + (torch.round(x) - x).detach()
