"""Modele differentiable : latents multi-echelles -> image, et estimation du debit.

Tout est fonctionnel : `theta` est un dictionnaire de tenseurs. Le meme code
sert a l'entrainement (GPU) et a la synthese du decodeur (CPU).
"""
import math

import torch
import torch.nn.functional as F

from . import entropy as E

N_LEVELS = 7


class Config:
    """Architecture. Le decodeur doit utiliser la meme."""

    def __init__(self, arm=20, syn=48, res=6, use_abs=True, levels=N_LEVELS, kc=2):
        self.arm, self.syn, self.res, self.use_abs, self.levels = arm, syn, res, use_abs, levels
        self.kc = kc                        # premier niveau qui a des chrominances
        self.grids = E.grids(levels, kc)

    def shapes(self):
        a, s, r, n = self.arm, self.syn, self.res, self.levels
        g = len(self.grids)
        nin = E.N_CTX * (2 if self.use_abs else 1)
        return {
            "arm.W1": (nin, a), "arm.b1": (3, a),
            "arm.W2": (a, a), "arm.b2": (a,),
            "arm.W3": (a, 2), "arm.b3": (g, 2),
            "up": (n - 1, 4),
            "syn.lin": (3, g),
            "syn.W1": (s, g), "syn.b1": (s,),
            "syn.W2": (3, s), "syn.b2": (3,),
            "syn.R1": (r, 3, 3, 3), "syn.c1": (r,),
            "syn.R2": (3, r, 3, 3), "syn.c2": (3,),
        }


BICUBIC = (0.87890625, 0.26171875, -0.10546875, -0.03515625)


# Axes de couleur orthogonaux : luminance, rouge-vert, jaune-bleu (norme racine de 3)
DIRS = torch.tensor([[1., 1., 1.], [1.2247, -1.2247, 0.], [0.7071, 0.7071, -1.4142]])


def pyramid_init(x, cfg, lam):
    """Latents de depart : pyramide laplacienne de l'image, divisee par le pas
    theorique. Avec les poids de init_theta, la synthese rend presque l'image."""
    n = cfg.levels
    d = DIRS.to(x.device)
    half = torch.tensor(BICUBIC, device=x.device)
    p = [torch.einsum("cd,nchw->dnhw", d.t(), x - 0.5) / 3]
    for k in range(1, n):
        a = p[-1]
        a = F.pad(a, (0, a.shape[3] % 2, 0, a.shape[2] % 2), mode="replicate")
        p.append(F.avg_pool2d(a, 2))
    out = {}
    for c in range(3):
        rec = None
        for k in range(n - 1, -1, -1):
            t = p[k][c:c + 1]
            r = t if rec is None else t - _up2(rec, half, *t.shape[-2:])
            step = math.sqrt(8.66 * lam) * 2.0 ** -k
            if (k, c) in cfg.grids:
                out[k, c] = r[0, 0] / step
                rec = t
            else:
                rec = t - r
    return [out[g] for g in cfg.grids]


def init_theta(cfg, seed=0, device="cpu", lam=1e-3):
    """Depart aleatoire. Le pas de quantification du niveau k suit la theorie :
    a haut debit, pas = sqrt(8,66 lam) pour un pixel, et 2^-k car un latent du
    niveau k couvre 4^k pixels."""
    g = torch.Generator().manual_seed(seed)
    t = {}
    for k, sh in cfg.shapes().items():
        if k in ("arm.W1", "arm.W2", "syn.W1", "syn.R1"):
            fan = {"arm.W1": sh[0], "arm.W2": sh[0], "syn.W1": sh[1], "syn.R1": 27}[k]
            t[k] = torch.randn(sh, generator=g) / math.sqrt(fan)
        else:
            t[k] = torch.zeros(sh)
    t["arm.W1"] *= 0.5
    t["syn.b1"] = torch.rand(cfg.syn, generator=g) - 0.5
    t["up"] = torch.tensor(BICUBIC).repeat(cfg.levels - 1, 1)
    t["syn.b2"] += 0.5
    # La synthese divise deja les latents du niveau k par 2^k (voir synth).
    t["syn.lin"] = DIRS[[c for _, c in cfg.grids]].t() * math.sqrt(8.66 * lam)
    return {k: v.to(device) for k, v in t.items()}


def level_shapes(h, w, n=N_LEVELS):
    return [((h + (1 << k) - 1) >> k, (w + (1 << k) - 1) >> k) for k in range(n)]


def act(x):
    """Meme fonction que entropy._act, en flottant."""
    return F.hardswish(x)


# --- synthese ---------------------------------------------------------------

def _up2(x, half, h, w):
    """Agrandissement x2 separable et symetrique, 8 coefficients. x : (C,1,h,w)."""
    k = torch.cat([half.flip(0), half])
    x = F.pad(x, (2, 2, 2, 2), mode="replicate")
    x = F.conv_transpose2d(x, k.view(1, 1, 8, 1), stride=(2, 1))
    x = F.conv_transpose2d(x, k.view(1, 1, 1, 8), stride=(1, 2))
    return x[:, :, 7:7 + h, 7:7 + w]


def upsample_all(theta, lats):
    """lats : un tenseur (c,1,h,w) par niveau (c = 1 ou 3 composantes)."""
    x = lats[-1]
    for k in range(len(lats) - 2, -1, -1):
        h, w = lats[k].shape[-2:]
        x = torch.cat([lats[k], _up2(x, theta["up"][k], h, w)], 0)
    return x                                   # (grilles, 1, H, W), ordre de E.grids


def synth(theta, lats):
    """lats : voir upsample_all. Rend une image (1,3,H,W)."""
    x = upsample_all(theta, [l * 2.0 ** -k for k, l in enumerate(lats)]).transpose(0, 1)
    y = F.conv2d(x, theta["syn.W1"][:, :, None, None], theta["syn.b1"])
    y = F.conv2d(act(y), theta["syn.W2"][:, :, None, None], theta["syn.b2"])
    y = y + F.conv2d(x, theta["syn.lin"][:, :, None, None])
    r = F.conv2d(F.pad(y - 0.5, (1, 1, 1, 1), mode="replicate"), theta["syn.R1"], theta["syn.c1"])
    r = F.conv2d(F.pad(act(r), (1, 1, 1, 1), mode="replicate"), theta["syn.R2"], theta["syn.c2"])
    return y + r


# --- modele d'entropie ------------------------------------------------------

class _FastConv(torch.autograd.Function):
    """conv2d sans marge. Le gradient de l'entree est calcule par une convolution
    directe a noyau retourne : 4 fois plus rapide ici que l'operation de cuDNN."""

    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x, k)
        return F.conv2d(x, k)

    @staticmethod
    def backward(ctx, g):
        x, k = ctx.saved_tensors
        kh, kw = k.shape[-2:]
        gx = F.conv2d(g, k.transpose(0, 1).flip(2, 3), padding=(kh - 1, kw - 1))
        gk = torch.nn.grad.conv2d_weight(x, k.shape, g)
        return gx, gk


def _kernel_index():
    """Place de chaque entree de l'ARM dans le noyau (canal, ligne, colonne)."""
    one = [(0, dy + 3, dx + 3) for dy, dx in E.CAUSAL.tolist()] \
        + [(1, dy + 2, dx + 3) for dy, dx in E.CROSS1.tolist()] + [(2, 3, 3)]
    one += [(3, 3, 3), (4, 3, 3)]
    both = one + [(c + 5, y, x) for c, y, x in one]
    return torch.tensor([c * 28 + y * 7 + x for c, y, x in both])


_KIDX = _kernel_index()


class Atlas:
    """Range toutes les grilles dans une seule image, pour calculer l'ARM en un appel.

    Colonne 0 : luminance niveau 0. Colonne 1 : luminance niveaux 1 et plus.
    Colonnes suivantes : chrominances. Trois cases vides separent les grilles.
    """

    def __init__(self, h, w, cfg, device):
        n, G = cfg.levels, E.PAD
        gr = self.grids = cfg.grids
        sh = level_shapes(h, w, n)
        self.n = n
        pos, x, H = {(0, 0): (0, 0)}, w + G, h
        self.x0 = x0 = x
        cols = [[(k, 0) for k in range(1, n)]]
        c1, c2 = ([(k, c) for k in range(max(cfg.kc, 1), n)] for c in (1, 2))
        cols += [c1, c2] if cfg.kc <= 1 else [c1 + c2]
        if cfg.kc == 0:
            cols = [[(0, 1)], [(0, 2)]] + cols
        for col in cols:
            y = 0
            for k, c in col:
                pos[k, c] = (y, x)
                y += sh[k][0] + G
            H = max(H, y)
            x += sh[col[0][0]][1] + G if col else 0
        self.H, self.W = H, W = H, x
        self.pos = [pos[g] for g in gr]
        self.shapes = [sh[k] for k, _ in gr]
        lev = torch.full((H, W), -1, dtype=torch.long)
        gi = torch.zeros((H, W), dtype=torch.long)
        ws = W - x0
        i1 = torch.full((H, W), 4 * H * ws, dtype=torch.long)      # derniere case = 0
        ip = torch.full((3, H, W), H * W, dtype=torch.long)
        for g, (k, c) in enumerate(gr):
            (hh, ww), (py, px) = sh[k], pos[k, c]
            r = (slice(py, py + hh), slice(px, px + ww))
            lev[r], gi[r] = k, g
            yy, xx = torch.arange(hh)[:, None], torch.arange(ww)[None]
            if (k + 1, c) in pos:
                qy, qx = pos[k + 1, c]
                i1[r] = (2 * qy + yy) * 2 * ws + 2 * (qx - x0) + xx
            if (k + 2, c) in pos:
                qy, qx = pos[k + 2, c]
                ip[(0,) + r] = (qy + yy // 4) * W + qx + xx // 4
            for i in range(c):
                qy, qx = pos[k, i]
                ip[(1 + i,) + r] = (qy + yy) * W + qx + xx
        self.mask = (lev >= 0).float().to(device)
        self.norm = torch.exp2(-lev.clamp_min(0).float()).to(device)
        self.lev = lev.clamp_min(0).flatten().to(device)
        self.gi = gi.flatten().to(device)
        comp = torch.tensor([c for _, c in gr])[gi]
        self.comp = torch.stack([(comp == c).float() for c in range(3)])[None].to(device)
        self.i1, self.ip = i1.flatten().to(device), ip.flatten().to(device)

    def split_grids(self, a):
        return [a[:, :, y:y + h, x:x + w] for (h, w), (y, x) in zip(self.shapes, self.pos)]

    def split(self, a):
        """Un tenseur (composantes,1,h,w) par niveau, pour la synthese."""
        g = self.split_grids(a)
        return [torch.cat([g[i] for i, (k, _) in enumerate(self.grids) if k == l], 0)
                for l in range(self.n)]

    def pack(self, lat):
        a = torch.zeros(1, 1, self.H, self.W, device=self.mask.device)
        for l, (h, w), (y, x) in zip(lat, self.shapes, self.pos):
            a[:, :, y:y + h, x:x + w] = l
        return a


def group_levels(lat, gr):
    """Liste de grilles (h,w) -> un tenseur (composantes,1,h,w) par niveau."""
    n = 1 + max(k for k, _ in gr)
    return [torch.stack([lat[i] for i, (k, _) in enumerate(gr) if k == l])[:, None]
            for l in range(n)]


def arm_params(theta, a, at, use_abs):
    """a : atlas des latents (1,1,H,W). Rend (mu, log2 echelle), forme H*W."""
    zero = a.new_zeros(1)
    a = a * at.norm
    up = F.interpolate(F.pad(a[:, :, :, at.x0:], (1, 1, 1, 1)), scale_factor=2,
                       mode="bilinear", align_corners=False)[:, :, 2:-2, 2:-2]
    u1 = torch.cat([up.flatten(), zero]).index_select(0, at.i1).view(1, 1, at.H, at.W)
    pt = torch.cat([a.flatten(), zero]).index_select(0, at.ip).view(1, 3, at.H, at.W)
    # Une seule convolution 4x7 masquee : canaux a, u1 (decale d'une ligne), pt.
    x = torch.cat([F.pad(a, (3, 3, 3, 0)), F.pad(u1, (3, 3, 2, 1)), F.pad(pt, (3, 3, 3, 0))], 1)
    nc = 5
    if use_abs:
        x = torch.cat([x, x.abs()], 1)
        nc = 10
    W1 = theta["arm.W1"]
    k = W1.new_zeros(nc * 28, W1.shape[1]).index_copy(0, _KIDX[:W1.shape[0]].to(W1.device), W1)
    x = _FastConv.apply(x, k.t().reshape(-1, nc, 4, 7))
    x = x.flatten(2)[0].t() + at.comp.flatten(2)[0].t() @ theta["arm.b1"]
    x = act(x) @ theta["arm.W2"] + theta["arm.b2"]
    o = act(x) @ theta["arm.W3"] + theta["arm.b3"].index_select(0, at.gi)
    return o[:, 0] / at.norm.flatten(), o[:, 1] + at.lev


def laplace_bits(y, mu, ls):
    """Bits de chaque symbole : Laplace integree sur [y-0.5, y+0.5]."""
    ib = torch.exp2(-ls.clamp(E.LOG2_SCALE_MIN, 10.8))
    d = (y - mu).abs()
    e1 = torch.exp(-(d - 0.5).abs() * ib)
    e2 = torch.exp(-(d + 0.5) * ib)
    p = torch.where(d < 0.5, 1 - 0.5 * (e1 + e2), 0.5 * (e1 - e2))
    return -torch.log2(p.clamp_min(0) + 2.0 ** -22)


def rate_bits(theta, a, at, use_abs):
    """Bits par case de l'atlas (0 hors des niveaux)."""
    mu, ls = arm_params(theta, a, at, use_abs)
    return laplace_bits(a.flatten(), mu, ls) * at.mask.flatten()


# --- quantification ----------------------------------------------------------

def soft_round(x, T):
    f = torch.floor(x)
    return f + 0.5 + torch.tanh((x - f - 0.5) / T) / (2 * math.tanh(0.5 / T))


def hard_round(x, T):
    """Arrondi exact, avec le gradient d'un arrondi doux."""
    s = soft_round(x, T)
    return s + (torch.round(x) - s).detach()
