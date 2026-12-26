"""Vrai format : mêmes latents et mêmes poids qu'un .lfc v2, codés avec le mélange (octet magique 0xC7).
recode(data v2) -> data v2.1 ; parse(data v2.1) -> comme lfcomp.codec.parse ; decode(data v2.1) -> image."""
from outil import *
import struct, numba as nb, torch
from lfcomp import codec as C, entropy as E, model as M
import entropie21 as Z
MAGIC = 0xC7

@nb.njit(cache=True)
def decode_grille(words, io, h, w, base, causal, W1, W2, b2, W3, o, gi, lev, comp, amax, etat, voisin, tab):
    """Comme entropy.decode_grid, mais chaque latent est lu par symbole()."""
    lat, mus, sis = np.empty((h, w), np.int64), np.empty((h, w), np.int64), np.empty((h, w), np.int64)
    buf = np.zeros((h + E.PAD, w + 2 * E.PAD)); h1, h2 = np.empty(W2.shape[0]), np.empty(W2.shape[0])
    unit = E.F1 / (1 << lev); lim = (amax + 1) * E.MU_Q
    xs, ctx, vide = np.zeros(Z.NE, np.int64), np.zeros(Z.NC, np.int64), np.zeros(1, np.int64)
    for y in range(h):
        for x in range(w):
            mu, si = E._params(buf, base, y, x, causal, W1, W2, b2, W3, o, h1, h2, lev)
            mu = max(-lim, min(lim, mu)); mus[y, x], sis[y, x] = mu, si
            n = Z.symbole(False, 0, mu, si, y, x, gi, lev, comp, amax, etat, voisin, tab, xs, ctx, words, io, vide, vide)
            lat[y, x] = n; buf[y + E.PAD, x + E.PAD] = n * unit
    return lat, mus, sis

class Modele:
    """État du mélange, commun à l'encodeur et au décodeur. Appeler grille(k) avant chaque grille."""
    def __init__(self):
        self.etat, self.tab, self.gi, self.k = Z.neuf(), Z.tables(), -1, None
        self.same = np.zeros((1, 1), np.int64)
    def grille(self, k, h, w):
        self.gi += 1
        if k != self.k: self.prev, self.same, self.k = self.same, np.zeros((h, w), np.int64), k
        return self.etat, Z.voisins(h, w, self.prev, self.same), self.tab

def entete(data, magic):
    n = struct.calcsize(C.HEAD); m, pid, li, w, h, amax = struct.unpack(C.HEAD, data[:n])
    if m != magic: raise ValueError("mauvais format")
    cfg, base = C.load_prior(pid); br = C.BitReader(data[n:]); th = dict(base)
    specs = [(k, br.get(4), br.get(7)) for k in M.tunable(cfg) if br.get(1)]
    a = n + (br.p + 7) // 8; sd = E.StreamDecoder(data[a:]); groupes = []
    for k, q, si in specs:
        v = sd.ints(th[k].numel(), si, None, C.NET_AMAX); groupes.append((v, si, None))
        th[k] = (th[k].double() + torch.from_numpy(v).view(th[k].shape).double() / 2 ** q).float()
    return cfg, th, li, w, h, amax, data[:a], groupes, sd

def recode(data):
    cfg, _, _, w, h, amax, tete, groupes, _ = entete(data, C.MAGIC)
    _, _, ys, mus, lss, _ = C.parse(data); mod, S, F = Modele(), [], []
    for k in range(cfg.levels - 1, -1, -1):
        ent = lambda t, a, b: np.round(t[k][0].double().numpy() * a + b).astype(np.int64)
        n, mu, si = ent(ys, 1, 0), ent(mus, E.MU_Q, 0), ent(lss, 8, 40)
        for c in range(cfg.nc(k)):
            e, v, t = mod.grille(k, *n[c].shape)
            s, f = Z.code_grille(n[c], mu[c], si[c], mod.gi, k, c, amax, e, v, t); S.append(s); F.append(f)
    return bytes([MAGIC]) + tete[1:] + E.encode_stream(groupes, C.NET_AMAX, np.concatenate(S), np.concatenate(F))

def parse(data):
    cfg, th, li, w, h, amax, _, _, sd = entete(data, MAGIC)
    mod, io, sh = Modele(), np.array([sd.state, sd.wp, 0], np.uint64), M.level_shapes(h, w, cfg.levels)
    def coder(k, c, base, net):
        e, v, t = mod.grille(k, *sh[k])
        return decode_grille(sd.words, io, *sh[k], base, E.CAUSAL, *net, mod.gi, k, c, amax, e, v, t)
    ys, mus, lss = C.walk(th, cfg, h, w, li, coder)
    return cfg, th, ys, mus, lss, li

def image(r):
    cfg, th, ys, mus, lss, li = r
    with torch.no_grad(): y = M.synth(th, cfg, ys, mus, lss, torch.tensor([li]))
    return (y[0].permute(1, 2, 0) * 255).round().clamp(0, 255).byte().numpy()
def decode(data): return image(parse(data))
