"""3. Forme de la loi : gaussienne generalisee et melange de deux Laplace, parametres par grille ENVOYES (2 octets/grille)."""
from commun import *
from scipy.special import gammainc, gammaln
FL = 2. ** -22
def ggd(d, b, beta):
    # meme E|x| = b que la Laplace d'echelle b
    a = b * np.exp(gammaln(1 / beta) - gammaln(2 / beta))
    G = lambda x: .5 * np.sign(x) * gammainc(1 / beta, (np.abs(x) / a) ** beta)
    return G(d + .5) - G(d - .5) + FL
def lap(d, b):
    a = np.abs(d); e1 = np.exp(-np.abs(a - .5) / b); e2 = np.exp(-(a + .5) / b)
    return np.where(a < .5, 1 - .5 * (e1 + e2), .5 * (e1 - e2)) + FL
def meilleurs(D, B, cle, bits0, cout=2.):
    """Pour chaque classe, meilleur (forme, facteur d'echelle). Rend les octets gagnes, cout des parametres retire."""
    rg = rm = 0.; formes = {}
    for g in np.unique(cle):
        m = cle == g; d, b = D[m], B[m]; w = None
        # regroupe (d,b) identiques a 1/32 pres : beaucoup plus rapide
        key = np.stack([np.round(np.abs(d) * 32), np.round(np.log2(b) * 8)], 1); u, ct = np.unique(key, axis=0, return_counts=True)
        dd, bb = u[:, 0] / 32, 2. ** (u[:, 1] / 8); ref = -(ct * np.log2(lap(dd, bb))).sum()
        J = [(-(ct * np.log2(ggd(dd, np.maximum(bb * f, .02), be))).sum(), be, f) for be in (.5, .6, .7, .8, .9, 1., 1.15, 1.3, 1.5, 1.75, 2.) for f in (.7, .8, .9, 1., 1.1, 1.25, 1.4, 1.6)]
        bj = min(J); rg += max(0, (ref - bj[0]) / 8 - cout); formes[int(g)] = bj[1:]
        J = [-(ct * np.log2(w * lap(dd, bb * r1) + (1 - w) * lap(dd, bb * r2))).sum() for w in (.5, .7, .8, .9, .95) for r1 in (.6, .75, .9, 1.) for r2 in (1.25, 1.6, 2., 3., 5.)]
        rm += max(0, (ref - min(J)) / 8 - cout)
    return rg, rm, formes
if __name__ == "__main__":
    for img in sys.argv[1].split(","):
        d = charge(img); T = d["total"]; q = 2. ** d["lev"]; D = d["n"] - d["mu"] * q; ls = np.clip(d["ls"] + d["lev"], -5, 10.8); B = 2. ** ls
        a = meilleurs(D, B, d["g"], None); b = meilleurs(D, B, d["g"] * 100 + np.floor(ls + 5).astype(int), None)
        print(f"kodim{img} par grille : GGD {-100*a[0]/T:+.2f} %, 2 Laplace {-100*a[1]/T:+.2f} % | par grille x echelle : GGD {-100*b[0]/T:+.2f} %, 2 Laplace {-100*b[1]/T:+.2f} %", flush=True)
        print("   (forme, facteur) par grille :", {("n%dc%d" % d["gr"][g]): v for g, v in a[2].items()})
