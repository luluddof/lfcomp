"""2a/2b. Une seule Laplace, corrigee en ligne (aucun bit envoye). Cout calcule AVANT la mise a jour."""
from commun import *
import math, itertools

@nb.njit(cache=True)
def F(d, b):
    return 0.5 * math.exp(d / b) if d < 0 else 1 - 0.5 * math.exp(-d / b)

@nb.njit(cache=True)
def cout_grad(n, m, b):
    """bits, d/dm (nats), d/dlog2(b) (nats) de -ln P(n) pour la Laplace integree."""
    l, h = n - .5 - m, n + .5 - m
    el, eh = math.exp(-abs(l) / b), math.exp(-abs(h) / b)
    if h <= 0: p = .5 * (eh - el)
    elif l >= 0: p = .5 * (el - eh)
    else: p = 1 - .5 * (el + eh)
    p += 2.4e-7
    fl, fh = el / (2 * b), eh / (2 * b)
    return -math.log2(p), (fh - fl) / p, 0.6931471805599453 * (h * fh - l * fl) / p

@nb.njit(cache=True)
def enligne(n, H, g, lev, W3, b3, lrW, lrb, lrm, dec, clip):
    """Descente de gradient normalisee (Adagrad oublieux) sur la derniere couche de l'ARM."""
    W = W3.copy(); B = b3.copy(); K = W.shape[0]
    vW = np.full((K, 2), 1e-3); vB = np.full(B.shape, 1e-3)
    bits = np.empty(n.size); mu = np.empty(n.size); ls = np.empty(n.size)
    for i in range(n.size):
        gi = g[i]; m = B[gi, 0]; s = B[gi, 1]
        for k in range(K):
            m += W[k, 0] * H[i, k]; s += W[k, 1] * H[i, k]
        q = 2. ** lev[i]
        mu[i] = m * q; ls[i] = max(-5., min(10.8, s + lev[i]))
        c, gm, gs = cout_grad(n[i], mu[i], 2. ** ls[i])
        bits[i] = c
        gm = max(-clip, min(clip, gm * q)); gs = max(-clip, min(clip, gs))
        for j, gr, lr in ((0, gm, lrm), (1, gs, 1.)):
            if gr == 0.: continue
            vB[gi, j] += (1 - dec) * (gr * gr - vB[gi, j])
            B[gi, j] -= lrb * lr * gr / math.sqrt(vB[gi, j] + 1e-3)
            for k in range(K):
                a = H[i, k]
                if a != 0.:
                    d = gr * a
                    vW[k, j] += (1 - dec) * (d * d - vW[k, j])
                    W[k, j] -= lrW * lr * d / math.sqrt(vW[k, j] + 1e-3)
    return bits, mu, ls

if __name__ == "__main__":
    d = charge(sys.argv[1]); T = d["total"]; b0 = d["base"].sum() / 8
    pct = lambda b: 100 * (b.sum() / 8 - b0) / T
    a = (d["n"], d["H"], d["g"], d["lev"], d["W3"], d["b3"])
    print("aucune adaptation, (mu,b) sans arrondi : %+.2f %%" % pct(enligne(*a, 0., 0., 0., .999, 4.)[0]))
    for lb in (1e-4, 1e-3, 3e-3): print("biais+echelle seuls", lb, "%+.2f %%" % pct(enligne(*a, 0., lb, 1., .999, 4.)[0]))
    for lw, lm in itertools.product((3e-5, 1e-4, 3e-4, 1e-3), (.1, .5)):
        print("derniere couche", lw, lm, "%+.2f %%" % pct(enligne(*a, lw, lw, lm, .999, 4.)[0]))
