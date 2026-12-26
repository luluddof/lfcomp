"""Mélange adaptatif en calcul entier : la loi de Laplace du réseau devient un expert parmi 13.

Chaque latent n devient des bits : (n==c ?), (n>c ?), puis unaire sur |n-c|, avec c = arrondi(mu).
Chaque bit est codé par le MÊME rANS que la v2 (22 bits). Aucun bit n'est envoyé pour le modèle :
l'encodeur et le décodeur font les mêmes mises à jour, en int64. Les tables sont livrées (priors/mix1.npz).
Unités : logit 2^-16 ; poids 2^-24 ; probabilité 2^-30 ; énergie 1/32.
"""
import math, os
import numba as nb, numpy as np
from . import entropy as E
PB = 22
KB, NC, NE = 5, 7, 13
OFF = 24                                   # décalage des indices d'échelle dans les tables
ICI = os.path.dirname(os.path.abspath(__file__))

def fabrique_tables():
    """Trace de la fabrication de mix1.npz. Ne pas appeler au décodage : exp et log dépendent de la machine."""
    st = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6)) - np.log(np.clip(1 - p, 1e-6, 1 - 1e-6))
    b = np.maximum(2. ** ((np.arange(192) - OFF) / 8 - 5), .03)[:, None]; e = np.arange(-16, 17) / 32
    u, v = .5 * np.exp(-(.5 - e) / b), .5 * np.exp(-(.5 + e) / b)
    T = np.stack([st(1 - u - v), np.clip(2 * e / b, -13.8, 13.8), np.repeat(st(1 - np.exp(-1 / b)), 33, 1)])
    x = (np.arange(1794) - 896) / 64
    return dict(T=np.round(T * 65536).astype(np.int64), SQ=np.round(2**30 / (1 + np.exp(-x))).astype(np.int64),
                LG=np.round(65536 * np.log2(1 + np.arange(4096) / 4096)).astype(np.int64),
                LB=np.round(256 * np.log2(2. ** (np.arange(128) / 8 - 5) + .02)).astype(np.int64),
                RE=np.round(65536 / np.maximum(1, np.arange(1025))).astype(np.int64))
def tables():
    z = np.load(os.path.join(ICI, "priors", "mix1.npz"))
    return tuple(z[k] for k in ("T", "SQ", "LG", "LB", "RE"))

def neuf(depart=None):
    """État du modèle : (poids, histogrammes, comptes, énergie de ligne et divers)."""
    W = np.zeros((4, KB, 40, NE), np.int64)
    W[..., 0] = round(.4 * 2**24); W[..., 1:5] = round(.1 * 2**24); W[..., 6:] = round(.3 / NC * 2**24)
    if depart is not None: W[:] = depart
    return W, np.zeros((NC, KB, 4096), np.int64), np.zeros((NC, KB, 4096), np.int64)

@nb.njit(cache=True, inline="always")
def lg(v, LG):
    """log2(v) * 65536, v entier de 1 a 2^40."""
    n = 0; u = v
    if u >= 1 << 32: u >>= 32; n += 32
    if u >= 1 << 16: u >>= 16; n += 16
    if u >= 1 << 8: u >>= 8; n += 8
    if u >= 1 << 4: u >>= 4; n += 4
    if u >= 1 << 2: u >>= 2; n += 2
    if u >= 2: n += 1
    m = (v >> (n - 12)) if n >= 12 else (v << (12 - n))
    return (n << 16) + LG[m - 4096]

@nb.njit(cache=True, inline="always")
def sq(t, SQ):
    t = min(max(t, -904397), 904397) + (14 << 16); i = t >> 10
    return SQ[i] + (((SQ[i + 1] - SQ[i]) * (t & 1023)) >> 10)

@nb.njit(cache=True)
def symbole(enc, nn, mu, s, y, xx, gi, lev, comp, amax, etat, voisin, tab, x, ctx, words, io, st, fr):
    """Code (enc) ou décode un latent. io = [état rANS, position mots, nombre de bits codés]."""
    W, H, C = etat; A, M, col, line, prev, same = voisin; T, SQ, LG, LB, RE = tab
    w = col.shape[0]; Y, X = y + 2, xx + 2
    c = (mu + 16) >> 5; e = mu - (c << 5)
    sn = 10 * (A[Y, X-1] + A[Y-1, X]) + 7 * (A[Y-1, X-1] + A[Y-1, X+1]) + 5 * (A[Y, X-2] + A[Y-2, X])    # /44/32
    if 3 < xx < w - 4: lw = 32 * (col[xx-4] + col[xx-2] + col[xx+2] + col[xx+4]) + 77 * col[xx] + 51 * line[0]
    else: lw = 179 * col[xx] + 77 * line[0]                                                             # /2^21
    ln, ll = (lg(sn + 28, LG) >> 8) - 2679, (lg(lw + 41943, LG) >> 8) - 5376
    s1 = min(151, max(-1, (s * 32 + ((90 * (ln - LB[s])) >> 8) + 16) >> 5))
    s2 = min(151, max(-1, (s * 32 + ((90 * (ll - LB[s])) >> 8) + 16) >> 5))
    cn = 0 if sn < 28 else max(1, min(15, (2 * ((lg(sn, LG) >> 8) - 2679) + 3200) >> 8))
    cl = 0 if lw < 41943 else max(1, min(19, (2 * ((lg(lw, LG) >> 8) - 5376) + 3200) >> 8))
    cs = min(s >> 2, 24); ee = min(abs(e) >> 2, 3); gk = min(lev, 4) * 3 + comp
    pa = min(3, prev[min(y >> 1, prev.shape[0] - 1), min(xx >> 1, prev.shape[1] - 1)]); sa = min(3, same[y, xx])
    ctx[0] = gk * 256 + min(63, s >> 1) * 4 + ee
    ctx[1] = gk * 256 + cn * 16 + min(cl, 15)
    ctx[2] = cl * 32 + cs
    ctx[3] = cn * 32 + cs
    ctx[4] = (min(3, M[Y, X-1]) * 64 + min(3, M[Y-1, X]) * 16 + min(3, M[Y-1, X+1]) * 4 + min(3, M[Y-1, X-1])) * 16 + min(cs, 15)
    ctx[5] = (pa * 4 + sa) * 128 + min(cs, 15) * 8 + min(comp, 1) * 4 + ee
    ctx[6] = s * 32 + e + 16
    k = 0; sg = 1; v = c; a3 = min(39, s >> 1)
    while True:
        kb = min(k, KB - 1); t = min(k, 2); f = e + 16
        x[0] = T[t, s + OFF, f]; x[1] = T[t, s + OFF + 5, f]; x[2] = T[t, s + OFF - 5, f]
        x[3] = T[t, s1 + OFF, f]; x[4] = T[t, s2 + OFF, f]; x[5] = 19661
        for q in range(NC):
            j = ctx[q]
            if C[q, kb, j] == 0: H[q, kb, j] = sq(x[0], SQ); C[q, kb, j] = 8
            p = min(max(H[q, kb, j], 1074), (1 << 30) - 1074)
            x[6 + q] = ((lg(p, LG) - lg((1 << 30) - p, LG)) * 45426) >> 16
        t0 = t1 = t2 = t3 = 0
        w0, w1, w2, w3 = W[0, kb, gi], W[1, kb, a3], W[2, kb, cn], W[3, kb, cl]
        for q in range(NE):
            t0 += w0[q] * x[q]; t1 += w1[q] * x[q]; t2 += w2[q] * x[q]; t3 += w3[q] * x[q]
        t0 >>= 24; t1 >>= 24; t2 >>= 24; t3 >>= 24
        p = min(max(sq((t0 + t1 + t2 + t3) >> 2, SQ) >> (30 - PB), 4), (1 << PB) - 4)    # P(bit = 1), 22 bits
        if enc:
            if k == 0: bit = nn == c
            elif k == 1: bit = nn > c
            else: bit = abs(nn - c) == k - 1
            i = io[2]; io[2] = i + np.uint64(1)
            st[i] = 0 if bit else p; fr[i] = p if bit else (1 << PB) - p
        else:
            z = io[0]; u = np.int64(z & np.uint64((1 << PB) - 1)); bit = u < p
            a, f = (0, p) if bit else (p, (1 << PB) - p)
            z = np.uint64(f) * (z >> np.uint64(PB)) + np.uint64(u - a)
            if z < np.uint64(1 << 31):
                if io[1] >= words.shape[0]: raise ValueError("fichier .lfc tronque ou abime")
                z = (z << np.uint64(32)) | np.uint64(words[io[1]]); io[1] += np.uint64(1)
            io[0] = z
        g = (1 << 30) if bit else 0
        e0, e1, e2, e3 = g - sq(t0, SQ), g - sq(t1, SQ), g - sq(t2, SQ), g - sq(t3, SQ)
        for q in range(NE):
            w0[q] += (e0 * x[q]) >> 31; w1[q] += (e1 * x[q]) >> 31; w2[q] += (e2 * x[q]) >> 31; w3[q] += (e3 * x[q]) >> 31
            for ww in (w0, w1, w2, w3): ww[q] = min(max(ww[q], -(1 << 28)), 1 << 28)
        for q in range(NC):
            j = ctx[q]; n = min(1000, C[q, kb, j] + 1); C[q, kb, j] = n
            H[q, kb, j] += ((g - H[q, kb, j]) * RE[n]) >> 16
        if k == 0:
            if bit: break
        elif k == 1: sg = 1 if bit else -1
        elif bit: v = c + sg * (k - 1); break
        k += 1
        if k > 4 * amax + 8: raise ValueError("fichier .lfc abime")
    a = abs(32 * v - mu); A[Y, X] = a; M[Y, X] = abs(v)
    col[xx] += ((a << 8) - col[xx]) * 51 >> 8; line[0] += ((a << 8) - line[0]) * 26 >> 8
    same[y, xx] = max(same[y, xx], abs(v))
    return v

def voisins(h, w, prev, same):
    return (np.zeros((h + 2, w + 4), np.int64), np.zeros((h + 2, w + 4), np.int64), np.zeros(w, np.int64), np.zeros(1, np.int64), prev, same)

@nb.njit(cache=True)
def code_grille(lat, mu, si, gi, lev, comp, amax, etat, voisin, tab):
    """Encodeur : (starts, freqs) des bits de la grille, pour rans_encode."""
    h, w = lat.shape; n = 0
    for y in range(h):
        for x in range(w): n += abs(lat[y, x] - ((mu[y, x] + 16) >> 5)) + 2
    st, fr = np.empty(n, np.int64), np.empty(n, np.int64)
    io = np.zeros(3, np.uint64); xs, ctx = np.zeros(NE, np.int64), np.zeros(NC, np.int64); wo = np.zeros(1, np.uint32)
    for y in range(h):
        for x in range(w): symbole(True, lat[y, x], mu[y, x], si[y, x], y, x, gi, lev, comp, amax, etat, voisin, tab, xs, ctx, wo, io, st, fr)
    return st[:io[2]], fr[:io[2]]

@nb.njit(cache=True)
def decode_grille(words, io, h, w, base, causal, W1, W2, b2, W3, o, gi, lev, comp, amax, etat, voisin, tab):
    """Comme entropy.decode_grid, mais chaque latent est lu par symbole()."""
    lat, mus, sis = np.empty((h, w), np.int64), np.empty((h, w), np.int64), np.empty((h, w), np.int64)
    buf = np.zeros((h + E.PAD, w + 2 * E.PAD)); h1, h2 = np.empty(W2.shape[0]), np.empty(W2.shape[0])
    unit = E.F1 / (1 << lev); lim = (amax + 1) * E.MU_Q
    xs, ctx, vide = np.zeros(NE, np.int64), np.zeros(NC, np.int64), np.zeros(1, np.int64)
    for y in range(h):
        for x in range(w):
            mu, si = E._params(buf, base, y, x, causal, W1, W2, b2, W3, o, h1, h2, lev)
            mu = max(-lim, min(lim, mu)); mus[y, x], sis[y, x] = mu, si
            n = symbole(False, 0, mu, si, y, x, gi, lev, comp, amax, etat, voisin, tab, xs, ctx, words, io, vide, vide)
            lat[y, x] = n; buf[y + E.PAD, x + E.PAD] = n * unit
    return lat, mus, sis

class Modele:
    """État du mélange, commun à l'encodeur et au décodeur. Appeler grille(k) avant chaque grille."""
    def __init__(self):
        self.etat, self.tab, self.gi, self.k = neuf(), tables(), -1, None
        self.same = np.zeros((1, 1), np.int64)
    def grille(self, k, h, w):
        self.gi += 1
        if k != self.k: self.prev, self.same, self.k = self.same, np.zeros((h, w), np.int64), k
        return self.etat, voisins(h, w, self.prev, self.same), self.tab

    def encode(self, lat, mu, si, k, c, amax):
        """(starts, freqs) des bits de la grille."""
        e, v, t = self.grille(k, *lat.shape)
        return code_grille(lat, mu, si, self.gi, k, c, amax, e, v, t)

    def decode(self, sd, h, w, base, net, k, c, amax):
        """Lit une grille dans le flux sd (entropy.StreamDecoder)."""
        e, v, t = self.grille(k, h, w)
        io = np.array([sd.state, sd.wp, 0], np.uint64)
        r = decode_grille(sd.words, io, h, w, base, E.CAUSAL, *net, self.gi, k, c, amax, e, v, t)
        sd.state, sd.wp = int(io[0]), int(io[1])
        return r
