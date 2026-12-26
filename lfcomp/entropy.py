"""Partie exacte du codec : tables de Laplace, rANS et ARM en nombres entiers.

L'encodeur et le decodeur appellent les MEMES fonctions entieres. Le decodage
ne depend donc pas de la carte graphique ni des arrondis flottants.

Unites entieres :
  - poids et activations : 12 bits de fraction (FP) ;
  - moyenne mu : pas de 1/MU_Q ;
  - echelle : indice dans une table geometrique de N_SCALE valeurs.
"""
import math

import numba as nb
import numpy as np

FP = 12
ONE = 1 << FP
PROB_BITS = 22
MU_Q = 32
N_SCALE = 128
SCALE_PER_LOG2 = 8          # 8 indices par doublement de l'echelle
LOG2_SCALE_MIN = -5.0       # echelle minimale b = 2^-5
TAB_HALF = 40               # au-dela de 40 b, la queue est nulle a 22 bits

# --- voisins causaux du meme niveau (dy, dx) : tout ce qui est deja decode a 3 cases
CAUSAL = np.array([(0, -1), (0, -2), (0, -3)] +
                  [(dy, dx) for dy in (-1, -2, -3) for dx in range(-3, 4)], dtype=np.int64)
PAD = 3


def grids(levels, kc):
    """Liste (niveau, composante) : 0 = luminance, 1 et 2 = chrominances (niveaux >= kc)."""
    return [(k, c) for k in range(levels) for c in ((0, 1, 2) if k >= kc else (0,))]


def scale_from_index(i):
    return 2.0 ** (LOG2_SCALE_MIN + np.asarray(i, dtype=np.float64) / SCALE_PER_LOG2)


def _build_expneg():
    """exp(-d/b) en virgule fixe, pour d = j/(2*MU_Q)."""
    # d est un multiple de 1/(2*MU_Q) car on evalue la CDF en n +- 0.5 - mu.
    # On stocke, par echelle, un pas en unites de table commune exp(-t/64).
    t = np.arange(64 * TAB_HALF + 2, dtype=np.float64) / 64.0
    return np.round(np.exp(-t) * (1 << 30)).astype(np.int64)


EXPNEG = _build_expneg()
# d/b * 64, avec 16 bits de fraction, pour d = 1/MU_Q/2
INV_SCALE = np.round(
    64.0 / (scale_from_index(np.arange(N_SCALE)) * 2 * MU_Q) * (1 << 16)
).astype(np.int64)


@nb.njit(cache=True, inline="always")
def _tail(d, inv, expneg):
    """0.5*exp(-d/b) sur 30 bits ; d entier >= 0 en unites 1/(2*MU_Q)."""
    p = d * inv
    i = p >> 16
    if i >= 64 * TAB_HALF:
        return 0
    f = p & 0xFFFF
    a = expneg[i]
    b = expneg[i + 1]
    return (a - (((a - b) * f) >> 16)) >> 1


@nb.njit(cache=True, inline="always")
def _cdf(n, mu, inv, amax, expneg):
    """CDF entiere au bord bas du symbole n (dans [-amax, amax+1])."""
    if n <= -amax:
        return 0
    total = 1 << PROB_BITS
    if n > amax:
        return total
    d = (2 * n - 1) * MU_Q - 2 * mu      # (n - 0.5 - mu) en unites 1/(2 MU_Q)
    if d < 0:
        c = _tail(-d, inv, expneg)
    else:
        c = (1 << 30) - _tail(d, inv, expneg)
    span = total - (2 * amax + 1)
    return ((c * span) >> 30) + (n + amax)


# --- reseau autoregressif : entiers exacts ranges dans des float64 ----------------
F1 = float(ONE)


@nb.njit(cache=True, inline="always")
def _act(v):
    """hardswish entier."""
    if v <= -3 * F1:
        return 0.0
    if v >= 3 * F1:
        return v
    return np.floor(v * (v + 3 * F1) / (6 * F1))


@nb.njit(cache=True, inline="always")
def _params(buf, base, y, x, causal, W1, W2, b2, W3, o, h1, h2, lev):
    """(mu en 1/MU_Q, indice d'echelle) a la position (y, x)."""
    nh = W2.shape[0]
    for j in range(nh):
        h1[j] = 0.0
    for i in range(causal.shape[0]):
        v = buf[y + PAD + causal[i, 0], x + PAD + causal[i, 1]]
        if v != 0:
            va = abs(v)
            for j in range(nh):
                h1[j] += W1[i, 0, j] * v + W1[i, 1, j] * va
    for j in range(nh):
        h2[j] = 0.0
    for i in range(nh):
        a = _act(base[y, x, i] + np.floor(h1[i] / F1))
        if a != 0:
            for j in range(nh):
                h2[j] += W2[i, j] * a
    m = o[0] * F1
    s = o[1] * F1
    for j in range(nh):
        a = _act(np.floor(h2[j] / F1) + b2[j])
        m += W3[0, j] * a
        s += W3[1, j] * a
    lim = 1e9
    mu = np.int64(np.floor(min(lim, max(-lim, m * MU_Q * (1 << lev) / (F1 * F1) + 0.5))))
    si = np.int64(np.floor(min(lim, max(-lim, s * SCALE_PER_LOG2 / (F1 * F1) + 0.5))))
    si += int(-LOG2_SCALE_MIN) * SCALE_PER_LOG2 + lev * SCALE_PER_LOG2
    return mu, min(max(si, 0), N_SCALE - 1)


@nb.njit(cache=True)
def model_grid(lat, base, causal, W1, W2, b2, W3, o, lev, amax, inv_scale, expneg):
    """Encodeur : (start, freq, mu, indice d'echelle) de chaque latent de la grille."""
    h, w = lat.shape
    buf = np.zeros((h + PAD, w + 2 * PAD))
    h1, h2 = np.empty(W2.shape[0]), np.empty(W2.shape[0])
    st, fr = np.empty((h, w), np.int64), np.empty((h, w), np.int64)
    mus, sis = np.empty((h, w), np.int64), np.empty((h, w), np.int64)
    unit = F1 / (1 << lev)
    lim = (amax + 1) * MU_Q
    for y in range(h):
        for x in range(w):
            mu, si = _params(buf, base, y, x, causal, W1, W2, b2, W3, o, h1, h2, lev)
            mu = max(-lim, min(lim, mu))
            mus[y, x], sis[y, x] = mu, si
            n = lat[y, x]
            lo = _cdf(n, mu, inv_scale[si], amax, expneg)
            st[y, x] = lo
            fr[y, x] = _cdf(n + 1, mu, inv_scale[si], amax, expneg) - lo
            buf[y + PAD, x + PAD] = n * unit
    return st, fr, mus, sis


@nb.njit(cache=True)
def rans_encode(starts, freqs):
    """rANS 64 bits, mots de 32 bits. Code a l'envers."""
    n = starts.shape[0]
    out = np.empty(n + 4, np.uint32)
    k = 0
    x = np.uint64(1 << 31)
    for i in range(n - 1, -1, -1):
        f = np.uint64(freqs[i])
        s = np.uint64(starts[i])
        xmax = (np.uint64(1 << (31 - PROB_BITS)) << np.uint64(32)) * f
        if x >= xmax:
            out[k] = np.uint32(x & np.uint64(0xFFFFFFFF))
            k += 1
            x = x >> np.uint64(32)
        x = ((x // f) << np.uint64(PROB_BITS)) + (x % f) + s
    out[k] = np.uint32(x & np.uint64(0xFFFFFFFF))
    out[k + 1] = np.uint32(x >> np.uint64(32))
    return out[: k + 2][::-1].copy()


@nb.njit(cache=True)
def decode_grid(words, state, wp, h, w, base, causal, W1, W2, b2, W3, o, lev, amax, inv_scale, expneg):
    lat = np.empty((h, w), np.int64)
    mus, sis = np.empty((h, w), np.int64), np.empty((h, w), np.int64)
    buf = np.zeros((h + PAD, w + 2 * PAD))
    h1, h2 = np.empty(W2.shape[0]), np.empty(W2.shape[0])
    mask = np.uint64((1 << PROB_BITS) - 1)
    unit = F1 / (1 << lev)
    lim = (amax + 1) * MU_Q
    for y in range(h):
        for x in range(w):
            mu, si = _params(buf, base, y, x, causal, W1, W2, b2, W3, o, h1, h2, lev)
            mu = max(-lim, min(lim, mu))
            mus[y, x], sis[y, x] = mu, si
            inv = inv_scale[si]
            t = np.int64(state & mask)
            # recherche autour de mu, par pas doubles puis dichotomie
            n = (mu + MU_Q // 2) // MU_Q
            n = max(-amax, min(amax, n))
            step = 1
            if _cdf(n, mu, inv, amax, expneg) <= t:
                lo = n
                hi = n + 1
                while _cdf(hi, mu, inv, amax, expneg) <= t:
                    lo = hi
                    hi = min(hi + step, amax + 1)
                    step *= 2
            else:
                hi = n
                lo = n - 1
                while _cdf(lo, mu, inv, amax, expneg) > t:
                    hi = lo
                    lo = max(lo - step, -amax)
                    step *= 2
            while hi - lo > 1:
                mid = (lo + hi) >> 1
                if _cdf(mid, mu, inv, amax, expneg) <= t:
                    lo = mid
                else:
                    hi = mid
            n = lo
            a = _cdf(n, mu, inv, amax, expneg)
            f = _cdf(n + 1, mu, inv, amax, expneg) - a
            state = np.uint64(f) * (state >> np.uint64(PROB_BITS)) + np.uint64(t - a)
            if state < np.uint64(1 << 31):
                if wp >= words.shape[0]:
                    raise ValueError("fichier .lfc tronque ou abime")
                state = (state << np.uint64(32)) | np.uint64(words[wp])
                wp += 1
            lat[y, x] = n
            buf[y + PAD, x + PAD] = n * unit
    return lat, state, wp, mus, sis


# --- codage simple d'entiers (poids des reseaux) ---------------------------

def _laplace_freqs(v, si, off, amax):
    """off : decalage d'echelle par poids (fourni par l'a priori), ou None."""
    s = np.full(len(v), si) if off is None else np.clip(si + off, 0, N_SCALE - 1)
    return _freqs_many(np.asarray(v, np.int64), INV_SCALE[s], amax, EXPNEG)


@nb.njit(cache=True)
def _freqs_many(v, inv, amax, expneg):
    lo = np.empty(v.shape[0], np.int64)
    fr = np.empty(v.shape[0], np.int64)
    for i in range(v.shape[0]):
        lo[i] = _cdf(v[i], 0, inv[i], amax, expneg)
        fr[i] = _cdf(v[i] + 1, 0, inv[i], amax, expneg) - lo[i]
    return lo, fr


def laplace_bits(v, si, off, amax):
    return float((PROB_BITS - np.log2(_laplace_freqs(v, si, off, amax)[1])).sum())


def best_scale(v, off, amax):
    """Indice d'echelle (0..127) qui minimise le debit du groupe v."""
    r = np.abs(v) if off is None else np.abs(v) * 2.0 ** (-off / SCALE_PER_LOG2)
    b = max(r.mean(), 2.0 ** LOG2_SCALE_MIN) if len(v) else 1.0
    c = int(round((math.log2(b) - LOG2_SCALE_MIN) * SCALE_PER_LOG2))
    cand = [i for i in range(c - 16, c + 17, 2) if 0 <= i < N_SCALE]
    costs = [laplace_bits(v, i, off, amax) for i in cand]
    j = int(np.argmin(costs))
    return cand[j], costs[j]


def encode_stream(groups, net_amax, starts, freqs):
    """Un seul flux rANS : d'abord les poids, puis les latents.

    groups : liste de (valeurs, indice d'echelle, decalages ou None).
    """
    s, f = [], []
    for v, si, off in groups:
        if len(v):
            a, b = _laplace_freqs(v, si, off, net_amax)
            s.append(a)
            f.append(b)
    s.append(starts)
    f.append(freqs)
    return rans_encode(np.concatenate(s), np.concatenate(f)).astype("<u4").tobytes()


class StreamDecoder:
    def __init__(self, data):
        self.words = np.frombuffer(data, "<u4").astype(np.uint32)
        self.state = (int(self.words[0]) << 32) | int(self.words[1])
        self.wp = 2
        self.mix = None                 # mixing.Modele si le fichier utilise le melange

    def ints(self, n, si, off, amax):
        s = np.full(n, si) if off is None else np.clip(si + off, 0, N_SCALE - 1)
        v = np.empty(n, np.int64)
        for i in range(n):
            inv = int(INV_SCALE[s[i]])
            t = self.state & ((1 << PROB_BITS) - 1)
            lo, hi = -amax, amax + 1
            while hi - lo > 1:
                m = (lo + hi) >> 1
                if _cdf(m, 0, inv, amax, EXPNEG) <= t:
                    lo = m
                else:
                    hi = m
            a = int(_cdf(lo, 0, inv, amax, EXPNEG))
            f = int(_cdf(lo + 1, 0, inv, amax, EXPNEG)) - a
            self.state = f * (self.state >> PROB_BITS) + t - a
            if self.state < (1 << 31):
                if self.wp >= len(self.words):
                    raise ValueError("fichier .lfc tronque ou abime")
                self.state = (self.state << 32) | int(self.words[self.wp])
                self.wp += 1
            v[i] = lo
        return v

    def grid(self, h, w, base, net, lev, comp, amax):
        if self.mix:
            return self.mix.decode(self, h, w, base, net, lev, comp, amax)
        lat, state, self.wp, mu, si = decode_grid(self.words, np.uint64(self.state), self.wp, h, w, base,
                                                  CAUSAL, *net, lev, amax, INV_SCALE, EXPNEG)
        self.state = int(state)
        return lat, mu, si
