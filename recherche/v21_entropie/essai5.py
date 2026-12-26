"""Version entière, débit idéal (bits du modèle). arg : photos ; depart : poids moyens des autres photos."""
import sys, time
from outil import *
import entropie21 as Z
TAB = Z.tables()
def bits(d, etat):
    b = 0; i = 0; pk = -1; same = np.zeros((1, 1), np.int64)
    for gi, (k, c, h, w) in enumerate(d["g"]):
        if k != pk: prev, same, pk = same, np.zeros((h, w), np.int64), k
        s = slice(i, i + h * w); i += h * w; r = lambda v: d[v][s].reshape(h, w)
        b += (22 - np.log2(Z.code_grille(r("n"), r("mu"), r("si"), gi, k, c, int(d["amax"]), etat, Z.voisins(h, w, prev, same), TAB)[1])).sum()
    return b
if __name__ == "__main__":
    ims = sys.argv[1].split(","); D = {(i, l): charge(i, l) for i in dict.fromkeys(DEV + tuple(ims)) for l in LAMS}
    for i in ims:
        t = time.time(); W = []
        etat = Z.neuf(); ks = [k for k in D if k[0] in DEV and k[0] != i]
        for a in range(2):
            for j in np.random.default_rng(a).permutation(len(ks)): bits(D[ks[j]], etat); W.append(etat[0].copy())
        dep = np.round(np.mean(W[-len(ks):], 0)).astype(np.int64)
        for l in LAMS:
            d = D[i, l]; t = time.time(); f = bits(d, Z.neuf()); t = time.time() - t; c = bits(d, Z.neuf(dep))
            print(f"{i} {l:7s} depart fixe {100*(f-d['bits'].sum())/8/d['total']:+.2f}  poids appris {100*(c-d['bits'].sum())/8/d['total']:+.2f}  ({t:.2f}s)", flush=True)
