"""Melangeur 2 (prototype flottant) : experts Laplace + histogrammes, 3 jeux de poids, SSE.
L'etat (poids, histogrammes, SSE) peut partir de zero ou d'un depart appris sur d'autres fichiers."""
from outil import *
import numba as nb, math
KB, NE, NC = 5, 14, 7      # classes de bit ; experts ; contextes d'histogramme
NCTX = 4096
@nb.njit(cache=True, inline="always")
def st(p):
    p = min(max(p, 1e-6), 1 - 1e-6); return math.log(p / (1 - p))
@nb.njit(cache=True, inline="always")
def sq(x):
    x = min(max(x, -13.8), 13.8); return 1 / (1 + math.exp(-x))
@nb.njit(cache=True, inline="always")
def T(d, b): return .5 * math.exp(-d / b)
@nb.njit(cache=True, inline="always")
def pl(k, sg, e, b):
    """Laplace ; e = mu - c, dans [-.5, .5]. k=0 : n==c ; k=1 : n>c ; k>=2 : arret."""
    if k == 0: return 1 - T(.5 - e, b) - T(.5 + e, b)
    if k == 1:
        u, v = T(.5 - e, b), T(.5 + e, b); return (u + 1e-30) / (u + v + 2e-30)
    return 1 - math.exp(-1 / b)
@nb.njit(cache=True, inline="always")
def qe(v, n):
    """energie -> classe, 2 par octave, 0 a part"""
    return 0 if v < .02 else max(1, min(n - 1, int(2 * math.log2(v) + 12.5)))
@nb.njit(cache=True)
def gau(k, sg, e, s):
    Q = lambda z: .5 * math.erfc(z / s * .7071067811865476)
    if k == 0: return 1 - Q(.5 - e) - Q(.5 + e)
    if k == 1:
        u, v = Q(.5 - e), Q(.5 + e); return (u + 1e-30) / (u + v + 2e-30)
    a, z = Q(k - 1.5 - sg * e), Q(k - .5 - sg * e)
    return min(.98, (a - z + 1e-12) / (a + 1.5e-12))
def neuf(ng=19):
    W = np.zeros((4, KB, 40, NE)); W[..., 0] = .4; W[..., 1:5] = .1; W[..., 6:6 + NC] = .3 / NC
    return dict(W=W, H=np.zeros((NC, KB, NCTX)), C=np.zeros((NC, KB, NCTX)), S=np.full((2, KB, 640, 33), np.nan))
@nb.njit(cache=True)
def passe(n, mu, si, g, W, H, C, S, par, act):
    lr, lim, wsse, c0, rsse, mode, exl, ker = par[0], par[1], par[2], par[3], par[4], int(par[5]), par[6], par[7]
    for a in range(33):
        for u in range(2):
            for k in range(KB):
                for c in range(640):
                    if S[u, k, c, a] != S[u, k, c, a]: S[u, k, c, a] = sq((a - 16) * .75)
    R = np.zeros((19, 5)); R[:, 1] = .15; R[:, 2] = .15; ft = np.zeros(5); V2 = np.full((KB, 25, 4), .25)
    bits = np.zeros(n.size); x = np.zeros(NE); ctx = np.zeros(NC, np.int64); i0 = 0
    mxw = 0
    for j in range(g.shape[0]): mxw = max(mxw, g[j, 3])
    prev = np.zeros((1, 1)); pk = -1                 # |n| du niveau precedent (max des composantes), et meme niveau
    same = np.zeros((1, 1))
    for gi in range(g.shape[0]):
        lev, comp, h, w = g[gi]
        if lev != pk:
            prev = same; same = np.zeros((h, w)); pk = lev
        B = np.zeros((h + 2, w + 4)); A = np.zeros((h + 2, w + 4)); M = np.zeros((h + 2, w + 4))   # |n-mu|, |n|
        col = np.zeros(w); line = 0.; gk = min(lev, 4) * 3 + comp
        for y in range(h):
            for xx in range(w):
                i = i0 + y * w + xx; m = mu[i] / 32.; s = si[i]; b = 2. ** (s / 8. - 5)
                c = math.floor(m + .5); e = m - c; Y, X = y + 2, xx + 2
                sn = (A[Y, X-1] + A[Y-1, X] + .7 * (A[Y-1, X-1] + A[Y-1, X+1]) + .5 * (A[Y, X-2] + A[Y-2, X])) / 4.4
                lw = .7 * col[xx] + .3 * line
                if xx > 3 and xx < w - 4: lw = .25 * (col[xx-4] + col[xx-2] + col[xx+2] + col[xx+4]) * .5 + .3 * col[xx] + .2 * line
                pa = prev[min(y >> 1, prev.shape[0] - 1), min(xx >> 1, prev.shape[1] - 1)] if gi > 0 else 0.
                sa = same[y, xx]; bs = (B[Y, X-1] + B[Y-1, X] + .7 * (B[Y-1, X-1] + B[Y-1, X+1])) / 3.4
                b1 = min(max(b * math.exp(exl * math.log((sn + .02) / (b + .02))), .03), 2000.)
                b2 = min(max(b * math.exp(exl * math.log((lw + .02) / (b + .02))), .03), 2000.)
                cs = min(s >> 2, 24); cn = qe(sn, 16); cl = qe(lw, 20); ee = int(abs(e) * 8)
                ei = int((e + .5) * 32) ; ei = min(ei, 31)
                ctx[0] = gk * 256 + min(63, s >> 1) * 4 + min(ee, 3)
                ctx[1] = 4 * 0 + gk * 256 + cn * 16 + min(cl, 15)
                ctx[2] = cl * 32 + cs
                ctx[3] = cn * 32 + cs
                ctx[4] = (int(min(3., M[Y, X-1])) * 64 + int(min(3., M[Y-1, X])) * 16 + int(min(3., M[Y-1, X+1])) * 4 + int(min(3., M[Y-1, X-1]))) * 16 + min(cs, 15)
                ctx[5] = (int(min(3., pa)) * 4 + int(min(3., sa))) * 128 + min(cs, 15) * 8 + min(comp, 1) * 4 + min(ee, 3)
                ctx[6] = min(127, s) * 32 + ei
                k = 0; sg = 1; v = 0; nn = n[i]
                ft[0] = .3; ft[1] = math.log((sn + .02) / (b + .02)); ft[2] = math.log((lw + .02) / (b + .02)); ft[3] = min(3., pa) * .3; ft[4] = min(3., sa) * .3
                lb = 0.
                for q in range(5): lb += R[gk, q] * ft[q]
                b3 = min(max(b * math.exp(min(2., max(-2., lb))), .03), 2000.)
                while True:
                    kb = min(k, KB - 1); p0 = pl(k, sg, e, b)
                    x[0] = st(p0); x[1] = st(pl(k, sg, e, b * 1.5)); x[2] = st(pl(k, sg, e, b / 1.5))
                    x[3] = st(pl(k, sg, e, b1)); x[4] = st(pl(k, sg, e, b2)); x[5] = .3
                    for q in range(NC):
                        cc = ctx[q]
                        if C[q, kb, cc] == 0.: H[q, kb, cc] = p0; C[q, kb, cc] = c0
                        x[6 + q] = st(H[q, kb, cc])
                    x[13] = 0.
                    if mode == 1:
                        e3_ = min(.5, max(-.5, e + ker * bs)); x[13] = st(pl(k, sg, e3_, b))
                    elif mode >= 4: x[13] = st(pl(k, sg, e, b3))
                    elif mode == 2: x[13] = st(pl(k, sg, e, b * ker))
                    elif mode == 3: x[13] = st(gau(k, sg, e, b * ker))
                    s0, s1, s2, s3 = gi, min(39, s >> 1), cn, cl
                    t0 = t1 = t2 = t3 = 0.
                    for q in range(NE):
                        if not (act >> q) & 1: x[q] = 0.
                        t0 += W[0, kb, s0, q] * x[q]; t1 += W[1, kb, s1, q] * x[q]; t2 += W[2, kb, s2, q] * x[q]; t3 += W[3, kb, s3, q] * x[q]
                    t = .25 * (t0 + t1 + t2 + t3)
                    if mode == 5: t = V2[kb, cs, 0] * t0 + V2[kb, cs, 1] * t1 + V2[kb, cs, 2] * t2 + V2[kb, cs, 3] * t3
                    pm = sq(t); pf = pm
                    if mode == 5:
                        ev = .0005 * ((1 if (nn == c if k == 0 else (nn > c if k == 1 else abs(nn - c) == k - 1)) else 0) - pm)
                    u = min(max(t / .75, -15.99), 15.99) + 16; j = int(u); fr = u - j
                    a0, a1 = cs * 16 + cn, gk * 20 + cl
                    if wsse > 0:
                        pf = (1 - wsse) * pm + .5 * wsse * ((1 - fr) * (S[0, kb, a0, j] + S[1, kb, a1, j]) + fr * (S[0, kb, a0, j+1] + S[1, kb, a1, j+1]))
                    pf = min(max(pf, 1e-6), 1 - 1e-6)
                    if k == 0: bit = 1 if nn == c else 0
                    elif k == 1: bit = 1 if nn > c else 0
                    else: bit = 1 if abs(nn - c) == k - 1 else 0
                    bits[i] -= math.log2(pf if bit else 1 - pf)
                    if mode == 5:
                        V2[kb, cs, 0] += ev * t0; V2[kb, cs, 1] += ev * t1; V2[kb, cs, 2] += ev * t2; V2[kb, cs, 3] += ev * t3
                    e0, e1, e2, e3 = lr * (bit - sq(t0)), lr * (bit - sq(t1)), lr * (bit - sq(t2)), lr * (bit - sq(t3))
                    for q in range(NE):
                        W[0, kb, s0, q] += e0 * x[q]; W[1, kb, s1, q] += e1 * x[q]; W[2, kb, s2, q] += e2 * x[q]; W[3, kb, s3, q] += e3 * x[q]
                    if wsse > 0:
                        for (r, a) in ((0, a0), (1, a1)):
                            S[r, kb, a, j] += rsse * (1 - fr) * (bit - S[r, kb, a, j]); S[r, kb, a, j+1] += rsse * fr * (bit - S[r, kb, a, j+1])
                    for q in range(NC):
                        cc = ctx[q]; C[q, kb, cc] = min(lim, C[q, kb, cc] + 1); H[q, kb, cc] += (bit - H[q, kb, cc]) / C[q, kb, cc]
                    if k == 0:
                        if bit: break
                    elif k == 1: sg = 1 if bit else -1
                    elif bit: break
                    k += 1
                a = abs(nn - m)
                if mode >= 4:                       # gradient de -ln P(n) selon ln(b3)
                    hh_, ll_ = a + .5, a - .5
                    Eh = .5 * math.exp(-hh_ / b3); El = .5 * math.exp(-abs(ll_) / b3)
                    pp = (El - Eh if ll_ >= 0 else 1 - El - Eh) + 1e-9
                    gr = (Eh * hh_ - El * ll_) / b3 / pp
                    gr = min(3., max(-3., gr))
                    for q in range(5): R[gk, q] -= ker * gr * ft[q]
                A[Y, X] = a; M[Y, X] = abs(nn); B[Y, X] = nn - m; col[xx] += .2 * (a - col[xx]); line += .1 * (a - line)
                if abs(nn) > sa: same[y, xx] = abs(nn)
        i0 += h * w
    return bits
PAR = dict(lr=.002, lim=255., wsse=.4, c0=8., rsse=.02, mode=0., exl=.35, ker=1.)
def lance(d, etat=None, act=(1 << NE) - 1, **kw):
    p = dict(PAR, **kw); e = etat if etat is not None else neuf()
    return passe(d["n"], d["mu"], d["si"], d["g"], e["W"], e["H"], e["C"], e["S"], np.array([p[k] for k in PAR]), act)
def gain(d, b): return 100 * (float(b.sum()) - float(d["bits"].sum())) / 8 / d["total"]
