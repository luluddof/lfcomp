"""2c. Melange logistique d'experts, bit par bit (type PAQ), avec vrai codage/decodage arithmetique.

Symbole n -> bits : (n==c ?) (n>c ?) puis unaire sur |n-c|, avec c = arrondi(mu).
Une seule fonction `passe` sert au cout, au codeur (mode 1) et au decodeur (mode 2).
"""
from commun import *
import math, time
from enligne import F

NEXP = 12   # 0 ARM | 1 ARM echelle locale etroite | 2 idem large | 3 logistique | 4 gaussienne | 5 histogramme voisins
            # 6 histogramme echelle ARM | 7 histogramme large | 8 biais | 9 histo inter-grille | 10 b x1.5 | 11 b/1.5
NOMS = "arm loc1 loc2 logist gauss h_vois h_arm h_large biais h_inter b*1.5 b/1.5".split()

@nb.njit(cache=True, inline="always")
def st(p):
    p = min(max(p, 1e-6), 1 - 1e-6); return math.log(p / (1 - p))

@nb.njit(cache=True, inline="always")
def sq(x):
    x = min(max(x, -13.8), 13.8); return 1 / (1 + math.exp(-x))

@nb.njit(cache=True)
def cdf(kind, d, b):
    if kind == 0: return F(d, b)
    if kind == 1: return 1 / (1 + math.exp(-max(-40., min(40., d / (.78 * b)))))
    return .5 * math.erfc(-d / (1.6 * b * 1.4142135623730951))   # sigma entre 1.41 b et le pic

@nb.njit(cache=True)
def pbit(kind, k, sg, c, m, b):
    """Probabilite du bit k. k=0 : n==c. k=1 : n>c sachant n!=c. k>=2 : |n-c|==k-1 sachant >=k-1."""
    if k == 0: return cdf(kind, c + .5 - m, b) - cdf(kind, c - .5 - m, b)
    if k == 1:
        u = 1 - cdf(kind, c + .5 - m, b); v = cdf(kind, c - .5 - m, b)
        return (u + 1e-12) / (u + v + 2e-12)
    if kind == 0: return min(.98, 1 - math.exp(-1 / b))      # plafond : valeurs rares moins cheres
    j = k - 1
    if sg > 0:
        a = 1 - cdf(kind, c + j - .5 - m, b); z = 1 - cdf(kind, c + j + .5 - m, b)
    else:
        a = cdf(kind, c - j + .5 - m, b); z = cdf(kind, c - j - .5 - m, b)
    return min(.98, (a - z + 1e-9) / (a + 1.5e-9))

@nb.njit(cache=True, inline="always")
def qlog(v, lo, step, n):
    return max(0, min(n - 1, int((math.log2(v + 1e-9) - lo) / step)))

@nb.njit(cache=True)
def passe(mode, n, mu, ls, g, lev, comp, wd, ng, par, code):
    """par = (lr, wd, lim histogramme, lr SSE, wdecay) ; code : octets. Rend (bits par symbole, octets ecrits)."""
    lr, act_mask, lim, sse_w, lrmin = par[0], int(par[1]), par[2], par[3], par[4]
    N = n.size; bits = np.zeros(N)
    KB = 6                                     # classes de bit : 0,1,2,3,4,5+
    NS = 24                                    # classes d'echelle
    Wt = np.zeros((ng, KB, 3, NEXP)); 
    nact = 0
    for e in range(NEXP): nact += (act_mask >> e) & 1
    for e in range(NEXP):
        if (act_mask >> e) & 1: Wt[:, :, :, e] = (.6 if e == 0 and nact > 1 else (.4 / max(1, nact - 1) if nact > 1 else 1.))
    Hn = 16
    h5 = np.full((ng, KB, Hn, Hn), .5); c5 = np.zeros((ng, KB, Hn, Hn))
    h6 = np.full((ng, KB, 48, 5), .5); c6 = np.zeros((ng, KB, 48, 5))
    h7 = np.full((ng, KB, Hn, NS), .5); c7 = np.zeros((ng, KB, Hn, NS))
    h9 = np.full((ng, KB, Hn, NS), .5); c9 = np.zeros((ng, KB, Hn, NS))
    sse = np.zeros((KB, NS, 33)); 
    for j in range(33): sse[:, :, j] = sq((j - 16) / 2.)
    x = np.zeros(NEXP); P = np.zeros(NEXP)
    E1 = 0.; E2 = 0.
    lo, hi = np.uint64(0), np.uint64(0xFFFFFFFF); pos = 0; val = np.uint64(0)
    if mode == 2:
        for _ in range(4): val = (val << np.uint64(8)) | np.uint64(code[pos]); pos += 1
    i0 = 0
    while i0 < N:
        # une grille
        gi = g[i0]; w = wd[i0]; q = 2. ** lev[i0]; i1 = i0
        while i1 < N and g[i1] == gi: i1 += 1
        h = (i1 - i0) // w
        ER = np.zeros((h + 1, w + 1))          # |n-mu|/b deja vus
        AB = np.zeros((h, w))                  # |n-c0| avec c0 = biais de la grille
        cs = np.zeros(w + 1); 
        colE = np.zeros(w)                     # energie recente par colonne (fenetre large)
        lineE = 0.
        cb = 0.
        rs = np.ones(NS); 
        for y in range(h):
            lineE = 0.
            for xx in range(w):
                i = i0 + y * w + xx
                m = mu[i] * q; b = 2. ** max(-5., min(10.8, ls[i] + lev[i]))
                # rapport d'erreur local : etroit (W, N, NE, NW, WW, NN) et large
                s1 = 0.; k1 = 0.
                for dy, dx, ww in ((0, -1, 1.), (-1, 0, 1.), (-1, 1, .7), (-1, -1, .7), (0, -2, .6), (-2, 0, .6), (-1, 2, .4), (-1, -2, .4)):
                    yy, zz = y + dy, xx + dx
                    if yy >= 0 and 0 <= zz < w: s1 += ww * AB[yy, zz]; k1 += ww
                sn = s1 / k1 if k1 > 0 else b
                lw = 0.; kw = 0.
                for zz in range(max(0, xx - 8), min(w, xx + 9)): lw += colE[zz]; kw += 1.
                lw = .7 * lw / kw + .3 * lineE
                cq = qlog(sn, -5., .55, Hn); cw = qlog(lw, -6., .5, Hn)
                lsn = ls[i] + lev[i]
                cs_ = max(0, min(NS - 1, int((lsn + 5.) * 2.4)))
                r1 = math.exp(.35 * (math.log(sn + .02) - math.log(b + .02)))
                r2 = math.exp(.35 * (math.log(lw + .02) - math.log(b + .02)))
                b1 = min(max(b * r1, .03), 2000.); b2 = min(max(b * r2, .03), 2000.)
                c = int(math.floor(m + .5))
                off = max(0, min(4, int((m - c + .5) * 5)))
                sc = 0 if lsn < -3 else (1 if lsn < -1 else 2)
                k = 0; sg = 0
                while True:
                    kb = min(k, KB - 1)
                    for e in range(NEXP):
                        if not (act_mask >> e) & 1: x[e] = 0.; continue
                        if e == 0: p = pbit(0, k, sg, c, m, b)
                        elif e == 1: p = pbit(0, k, sg, c, m, b1)
                        elif e == 2: p = pbit(0, k, sg, c, m, b2)
                        elif e == 3: p = pbit(1, k, sg, c, m, b)
                        elif e == 4: p = pbit(2, k, sg, c, m, b)
                        elif e == 5: p = h5[gi, kb, cq, cw]
                        elif e == 6: p = h6[gi, kb, min(47, max(0, int((lsn + 5.) * 5))), off]
                        elif e == 7: p = h7[gi, kb, cw, cs_]
                        elif e == 9: p = h9[gi, kb, cq, cs_]
                        elif e == 8: p = .7310585786300049
                        elif e == 10: p = pbit(0, k, sg, c, m, b * 1.5)
                        else: p = pbit(0, k, sg, c, m, b / 1.5)
                        x[e] = st(p)
                    WW = Wt[gi, kb, sc]
                    t = 0.
                    for e in range(NEXP): t += WW[e] * x[e]
                    pm = sq(t)
                    pf = pm
                    if sse_w > 0:
                        u = min(max(t, -7.99), 7.99) * 2 + 16; j = int(u); fr = u - j
                        pf = (1 - sse_w) * pm + sse_w * ((1 - fr) * sse[kb, cs_, j] + fr * sse[kb, cs_, j + 1])
                    p32 = min(max(int(pf * 65536 * 64), 32), 65536 * 64 - 32)     # 22 bits
                    if mode == 2:
                        mid = lo + (((hi - lo) * np.uint64(p32)) >> np.uint64(22))
                        bit = 1 if val <= mid else 0
                    else:
                        d = n[i] - c
                        if k == 0: bit = 1 if d == 0 else 0
                        elif k == 1: bit = 1 if d > 0 else 0
                        else: bit = 1 if abs(d) == k - 1 else 0
                        mid = lo + (((hi - lo) * np.uint64(p32)) >> np.uint64(22))
                    bits[i] -= math.log2((p32 if bit else 4194304 - p32) / 4194304)
                    if mode:
                        if bit: hi = mid
                        else: lo = mid + np.uint64(1)
                        while (lo ^ hi) & np.uint64(0xFF000000) == np.uint64(0):
                            if mode == 1: code[pos] = np.uint8(hi >> np.uint64(24)); pos += 1
                            lo = (lo << np.uint64(8)) & np.uint64(0xFFFFFFFF)
                            hi = ((hi << np.uint64(8)) & np.uint64(0xFFFFFFFF)) | np.uint64(255)
                            if mode == 2:
                                val = ((val << np.uint64(8)) & np.uint64(0xFFFFFFFF)) | np.uint64(code[pos]); pos += 1
                    # --- mise a jour, APRES le codage du bit
                    err = bit - pm
                    for e in range(NEXP):
                        if x[e] != 0.: WW[e] += lr * err * x[e]
                    if sse_w > 0:
                        sse[kb, cs_, j] += .01 * (1 - fr) * (bit - sse[kb, cs_, j]); sse[kb, cs_, j + 1] += .01 * fr * (bit - sse[kb, cs_, j + 1])
                    for A, Cn, u_, v_ in ((h5, c5, cq, cw), (h6, c6, min(47, max(0, int((lsn + 5.) * 5))), off), (h7, c7, cw, cs_), (h9, c9, cq, cs_)):
                        Cn[gi, kb, u_, v_] = min(Cn[gi, kb, u_, v_] + 1, lim)
                        A[gi, kb, u_, v_] += (bit - A[gi, kb, u_, v_]) / (Cn[gi, kb, u_, v_] + .6)
                    if k == 0:
                        if bit: v = c; break
                    elif k == 1: sg = 1 if bit else -1
                    elif bit: v = c + sg * (k - 1); break
                    k += 1
                if mode == 2: n[i] = v
                cb += (v - cb) * .002 if y * w + xx > 500 else (v - cb) / (y * w + xx + 1)
                a = abs(v - m)
                AB[y, xx] = a
                lineE += .1 * (a - lineE)
                colE[xx] += .15 * (a - colE[xx])
        i0 = i1
        lr = max(lrmin, lr * .999)
    if mode == 1:
        for s in (24, 16, 8, 0): code[pos] = np.uint8((hi >> np.uint64(s)) & np.uint64(255)); pos += 1
    return bits, pos

def masque(*e): return float(sum(1 << i for i in e))
def lance(d, par, mode=0, n=None, code=None):
    return passe(mode, d["n"].copy() if n is None else n, d["mu"], d["ls"], d["g"], d["lev"], d["comp"], d["w"], len(d["gr"]), np.array(par, float),
                 np.zeros(1, np.uint8) if code is None else code)

if __name__ == "__main__":
    d = charge(sys.argv[1]); T = d["total"]; b0 = d["base"].sum() / 8
    pct = lambda b: 100 * (b.sum() / 8 - b0) / T
    R = lambda nom, *p: print(f"{nom:34s} {pct(lance(d, p)[0]):+.2f} %", flush=True)
    R("controle : ARM seul, poids fixe", 0, masque(0), 255, 0, 0)
    L = .002
    R("ARM seul, poids appris", L, masque(0), 255, 0, L)
    R("+ biais", L, masque(0, 8), 255, 0, L)
    R("+ b*1.5 et b/1.5", L, masque(0, 8, 10, 11), 255, 0, L)
    R("+ logistique, gauss", L, masque(0, 3, 4, 8), 255, 0, L)
    R("+ echelle locale etroite", L, masque(0, 1, 8), 255, 0, L)
    R("+ echelle locale etroite+large", L, masque(0, 1, 2, 8), 255, 0, L)
    R("+ 4 histogrammes", L, masque(0, 5, 6, 7, 8, 9), 255, 0, L)
    R("tout", L, 4095, 255, 0, L)
    R("tout + SSE", L, 4095, 255, .4, L)
    for l in (.0005, .001, .005): R(f"tout lr {l}", l, 4095, 255, 0, l)
    R("tout lr .02->.001", .02, 4095, 255, 0, .001)
    R("tout lim 1000", L, 4095, 1000, 0, L)
