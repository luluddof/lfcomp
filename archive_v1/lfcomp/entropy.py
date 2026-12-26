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

# --- voisins causaux du meme niveau (dy, dx) ------------------------------
CAUSAL = np.array(
    [(0, -1), (0, -2), (0, -3),
     (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
     (-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2),
     (-3, 0)], dtype=np.int64)
# --- voisins dans le niveau grossier agrandi (deja decode, donc non causal)
CROSS1 = np.array(
    [(0, 0), (0, 1), (1, 0), (1, 1), (-1, 0), (0, -1)], dtype=np.int64)
CROSS2 = np.array([(0, 0)], dtype=np.int64)
PAD = 3
# Une image naturelle a un spectre en 1/f : les latents du niveau k sont environ
# 2^k fois plus grands. L'ARM voit donc les valeurs divisees par 2^k (decalage exact).
NORM = 10
# Puis : meme position dans la luminance, puis dans la 1re chrominance (deja decodees).
N_CTX = len(CAUSAL) + len(CROSS1) + len(CROSS2) + 2


def grids(levels, kc):
    """Liste (niveau, composante) : 0 = luminance, 1 et 2 = chrominances (niveaux >= kc)."""
    return [(k, c) for k in range(levels) for c in ((0, 1, 2) if k >= kc else (0,))]


def decode_order(gr):
    """Du niveau grossier au niveau fin ; dans un niveau, la luminance d'abord."""
    return sorted(range(len(gr)), key=lambda g: (-gr[g][0], gr[g][1]))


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


@nb.njit(cache=True, inline="always")
def _act(v):
    """hardswish : 0 si v<-3, v si v>3, v(v+3)/6 entre les deux."""
    if v <= -3 * ONE:
        return 0
    if v >= 3 * ONE:
        return v
    return (v * (v + 3 * ONE)) // (6 * ONE)


@nb.njit(cache=True)
def upsample_int(c, h, w):
    """Agrandit x2 (bilineaire 9/3/3/1, zero hors du niveau). Sortie en 1/16."""
    ch, cw = c.shape
    p = np.zeros((ch + 2, cw + 2), np.int64)
    p[1:-1, 1:-1] = c
    out = np.empty((h, w), np.int64)
    for y in range(h):
        y0 = (y >> 1) + 1
        y1 = y0 + 1 if (y & 1) else y0 - 1
        for x in range(w):
            x0 = (x >> 1) + 1
            x1 = x0 + 1 if (x & 1) else x0 - 1
            out[y, x] = 9 * p[y0, x0] + 3 * p[y0, x1] + 3 * p[y1, x0] + p[y1, x1]
    return out


@nb.njit(cache=True)
def _params(buf, u1, pt, y, x, causal, cross1, W1, b1, W2, b2, W3, b3, h1, h2, lev, gi,
            comp, use_abs):
    """Calcule (mu, indice d'echelle) pour la position (y, x)."""
    nh1 = b1.shape[1]
    nh2 = b2.shape[0]
    nc = causal.shape[0]
    n1 = cross1.shape[0]
    half = nc + n1 + pt.shape[0]
    for j in range(nh1):
        h1[j] = b1[comp, j] << NORM               # FP + NORM bits
    for i in range(nc):
        v = buf[y + PAD + causal[i, 0], x + PAD + causal[i, 1]] << (NORM - lev)
        if v != 0:
            for j in range(nh1):
                h1[j] += W1[i, j] * v
            if use_abs:
                va = abs(v)
                for j in range(nh1):
                    h1[j] += W1[half + i, j] * va
    for i in range(n1):
        v = u1[y + 1 + cross1[i, 0], x + 1 + cross1[i, 1]]
        if v != 0:
            for j in range(nh1):
                h1[j] += W1[nc + i, j] * v
            if use_abs:
                va = abs(v)
                for j in range(nh1):
                    h1[j] += W1[half + nc + i, j] * va
    for i in range(pt.shape[0]):
        v = pt[i, y, x]
        if v != 0:
            for j in range(nh1):
                h1[j] += W1[nc + n1 + i, j] * v
            if use_abs:
                va = abs(v)
                for j in range(nh1):
                    h1[j] += W1[half + nc + n1 + i, j] * va
    for k in range(nh2):
        h2[k] = b2[k] << FP
    for j in range(nh1):
        a = _act(h1[j] >> NORM)
        if a != 0:
            for k in range(nh2):
                h2[k] += W2[j, k] * a
    m = b3[gi, 0] << FP
    s = b3[gi, 1] << FP
    for k in range(nh2):
        a = _act(h2[k] >> FP)
        m += W3[k, 0] * a
        s += W3[k, 1] * a
    # mu : 24 bits de fraction -> 1/MU_Q ; s = log2(echelle) -> indice
    mu = (((m * MU_Q) << lev) + (1 << (2 * FP - 1))) >> (2 * FP)
    off = int(-LOG2_SCALE_MIN * SCALE_PER_LOG2)
    si = ((s * SCALE_PER_LOG2 + (1 << (2 * FP - 1))) >> (2 * FP)) + off + lev * SCALE_PER_LOG2
    if si < 0:
        si = 0
    elif si >= N_SCALE:
        si = N_SCALE - 1
    return mu, si


@nb.njit(cache=True)
def _padded(u):
    h, w = u.shape
    p = np.zeros((h + 2, w + 2), np.int64)
    p[1:-1, 1:-1] = u
    return p


@nb.njit(cache=True)
def model_level(lat, u1, pt, causal, cross1, W1, b1, W2, b2, W3, b3, lev, gi, comp, use_abs,
                amax, inv_scale, expneg, starts, freqs, pos):
    """Encodeur : remplit (start, freq) de chaque symbole du niveau."""
    h, w = lat.shape
    buf = np.zeros((h + PAD, w + 2 * PAD), np.int64)
    p1 = _padded(u1)
    h1 = np.empty(b1.shape[1], np.int64)
    h2 = np.empty(b2.shape[0], np.int64)
    for y in range(h):
        for x in range(w):
            mu, si = _params(buf, p1, pt, y, x, causal, cross1, W1, b1, W2, b2, W3, b3,
                             h1, h2, lev, gi, comp, use_abs)
            lim = (amax + 1) * MU_Q
            mu = max(-lim, min(lim, mu))
            n = lat[y, x]
            lo = _cdf(n, mu, inv_scale[si], amax, expneg)
            hi = _cdf(n + 1, mu, inv_scale[si], amax, expneg)
            starts[pos] = lo
            freqs[pos] = hi - lo
            pos += 1
            buf[y + PAD, x + PAD] = n
    return pos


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
def decode_level(words, state, wp, h, w, u1, pt, causal, cross1, W1, b1, W2, b2, W3, b3,
                 lev, gi, comp, use_abs, amax, inv_scale, expneg):
    lat = np.empty((h, w), np.int64)
    buf = np.zeros((h + PAD, w + 2 * PAD), np.int64)
    p1 = _padded(u1)
    h1 = np.empty(b1.shape[1], np.int64)
    h2 = np.empty(b2.shape[0], np.int64)
    mask = np.uint64((1 << PROB_BITS) - 1)
    for y in range(h):
        for x in range(w):
            mu, si = _params(buf, p1, pt, y, x, causal, cross1, W1, b1, W2, b2, W3, b3,
                             h1, h2, lev, gi, comp, use_abs)
            lim = (amax + 1) * MU_Q
            mu = max(-lim, min(lim, mu))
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
            buf[y + PAD, x + PAD] = n
    return lat, state, wp


# --- interface Python ------------------------------------------------------

def _contexts(lat, gr, g, h, w):
    """Contextes normalises par 2^-(niveau), en 1/2^NORM.

    Rend u1 (niveau k+1 agrandi) et pt (3,h,w) : niveau k+2, luminance, chrominance 1.
    """
    k, c = gr[g]
    idx = {kc: i for i, kc in enumerate(gr)}
    pt = np.zeros((3, h, w), np.int64)
    if (k + 1, c) in idx:
        u1 = upsample_int(lat[idx[k + 1, c]], h, w) << (NORM - 4 - (k + 1))
    else:
        u1 = np.zeros((h, w), np.int64)
    if (k + 2, c) in idx:
        q = lat[idx[k + 2, c]]
        pt[0] = q[np.arange(h) >> 2][:, np.arange(w) >> 2] << (NORM - (k + 2))
    for i in range(c):
        pt[1 + i] = lat[idx[k, i]] << (NORM - k)
    return u1, pt


def _net(arm):
    return (arm["W1"], arm["b1"], arm["W2"], arm["b2"], arm["W3"], arm["b3"])


def model_latents(lat, gr, arm, amax, use_abs):
    """(start, freq) de tous les latents, dans l'ordre de decodage.

    lat : liste de tableaux entiers, dans l'ordre de `gr` (voir grids).
    """
    lat = [np.ascontiguousarray(l, dtype=np.int64) for l in lat]
    n = sum(l.size for l in lat)
    starts = np.empty(n, np.int64)
    freqs = np.empty(n, np.int64)
    pos = 0
    per = [0.0] * len(gr)
    for g in decode_order(gr):
        h, w = lat[g].shape
        u1, pt = _contexts(lat, gr, g, h, w)
        p0 = pos
        pos = model_level(lat[g], u1, pt, CAUSAL, CROSS1, *_net(arm), gr[g][0], g, gr[g][1],
                          use_abs, amax, INV_SCALE, EXPNEG, starts, freqs, pos)
        per[g] = float((PROB_BITS - np.log2(freqs[p0:pos].astype(np.float64))).sum())
    return starts, freqs, per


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

    def latents(self, shapes, gr, arm, amax, use_abs):
        """shapes : taille de chaque niveau."""
        state = np.uint64(self.state)
        wp = self.wp
        lat = [None] * len(gr)
        for g in decode_order(gr):
            h, w = shapes[gr[g][0]]
            u1, pt = _contexts(lat, gr, g, h, w)
            lat[g], state, wp = decode_level(
                self.words, state, wp, h, w, u1, pt, CAUSAL, CROSS1, *_net(arm), gr[g][0], g,
                gr[g][1], use_abs, amax, INV_SCALE, EXPNEG)
            state = np.uint64(state)
        self.state, self.wp = int(state), wp
        return lat
