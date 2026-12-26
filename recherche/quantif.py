"""4. Marge du quantificateur scalaire a codage entropique (ECSQ) contre la borne debit-distorsion de Laplace.

Tous les latents travaillent a la meme pente dD/dR. A haut debit avec un pas 1 : pente s = 2 ln2 / 12.
Pour chaque echelle de source, on compare J = D + s R : meilleur ECSQ (pas, zone morte, centres) contre Blahut-Arimoto.
Ecart / s = bits par symbole perdus. On relie source et symbole reel par le meme debit.
"""
from commun import *
S = 2 * np.log(2) / 12
def ecsq(b):
    x = np.linspace(-14 * b, 14 * b, 8001); p = np.exp(-np.abs(x) / b); p /= p.sum(); best = (np.inf, 0, 0)
    for st in np.linspace(.6, 1.6, 21):
        for dz in np.linspace(.0, .4, 9):          # arrondi (|x|/pas + .5 - dz)
            k = np.floor(np.abs(x) / st + .5 - dz).clip(0) * np.sign(x); k -= k.min(); k = k.astype(int)
            P = np.bincount(k, p); c = np.bincount(k, p * x) / np.maximum(P, 1e-300); z = P > 1e-15
            R = -(P[z] * np.log2(P[z])).sum(); D = (p * (x - c[k]) ** 2).sum()
            if D + S * R < best[0]: best = (D + S * R, R, D)
    return best
def ba(b, it=1500):
    L = 14 * b; n = 700; x = np.linspace(-L, L, n); p = np.exp(-np.abs(x) / b); p /= p.sum()
    A = np.exp(-(x[:, None] - x[None]) ** 2 * np.log(2) / S); q = p.copy()
    for _ in range(it): q *= A.T @ (p / (A @ q))
    return -S * (p * np.log2(A @ q)).sum()
if __name__ == "__main__":
    bs = np.array([.05, .1, .15, .2, .25, .3, .4, .5, .7, 1., 1.5, 2., 3., 5.]); R = []; G = []
    print("source b   debit ECSQ   marge max (bit/symb)   marge/debit")
    for b in bs:
        j, r, D = ecsq(b); g = max(0, (j - ba(b)) / S); R.append(r); G.append(g); print(f"{b:7.2f} {r:11.3f} {g:15.3f} {100*g/max(r,1e-9):18.1f} %")
    R, G = np.array(R), np.array(G)
    if len(sys.argv) > 1:
        for img in sys.argv[1].split(","):
            d = charge(img); T = d["total"]; B = 2. ** np.clip(d["ls"] + d["lev"], -5, 10.8)
            # entropie de la Laplace entiere predite (mu = 0) -> marge
            tb = 2. ** np.linspace(-5, 8, 400); k = np.arange(-3000, 3001); H = []
            for b in tb:
                a = np.abs(k); e = np.where(a < .5, 1 - np.exp(-.5 / b), .5 * (np.exp(-np.abs(a - .5) / b) - np.exp(-(a + .5) / b))); H.append(-(e * np.log2(np.maximum(e, 1e-300))).sum())
            h = np.interp(B, tb, H); g = np.interp(h, R, G); tot = g.sum() / 8
            print(f"kodim{img} : marge totale {100*tot/T:.1f} % du fichier. Part des octets selon l'echelle predite : " + ", ".join(f"b<{hi}: {100*d['base'][(B>=lo)&(B<hi)].sum()/8/T:.0f} % (marge {100*g[(B>=lo)&(B<hi)].sum()/8/T:.1f})" for lo, hi in ((0, .15), (.15, .3), (.3, .6), (.6, 1.2), (1.2, 1e9))))
