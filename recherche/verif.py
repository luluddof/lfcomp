"""Verifie : (a) codage puis decodage arithmetique reel du melange ; (b) causalite de l'ARM + entrees + reseau en ligne."""
from commun import *
import melange as MX, reseau_enligne as RN, time
par = (.001, 4095, 255, .4, .001)
img = sys.argv[1]; d = charge(img); MX.lance(d, par)
code = np.zeros(200000, np.uint8); t = time.time(); b, nb_ = MX.lance(d, par, 1, None, code); t1 = time.time() - t
n = np.full(d["n"].size, -999); t = time.time(); MX.lance(d, par, 2, n, np.concatenate([code[:nb_], np.zeros(8, np.uint8)])); t2 = time.time() - t
print(f"kodim{img} : ideal {b.sum()/8:.1f} o, reel {nb_} o, ancien {d['base'].sum()/8:.1f} o ; decodage exact : {np.array_equal(n, d['n'])} ; code {t1:.1f} s, decode {t2:.1f} s", flush=True)
# (b) on change des symboles au milieu du niveau fin, puis on recalcule TOUT : le passe ne doit pas bouger
gr = d["gr"]; H, W = d["lat"][0].shape; y0, x0 = H // 2, W // 3; cut = d["n"].size - H * W + y0 * W + x0
lat2 = [l.copy() for l in d["lat"]]; r = np.random.default_rng(0); f = lat2[0].ravel(); f[y0 * W + x0:] = r.integers(-3, 4, f.size - (y0 * W + x0)); lat2[0] = f.reshape(H, W)
arm = C.int_arm(d["theta"]); d2 = dict(d); d2["lat"] = lat2; u1, pt = E._contexts(lat2, gr, 0, H, W)
Hh = np.empty((H * W, 20)); mu = np.empty(H * W); ls = np.empty(H * W); fine(lat2[0], u1, pt, *E._net(arm), 0, 0, 0, C._cfg().use_abs, Hh, mu, ls)
k = d["n"].size - H * W
for nom, v in (("n", lat2[0].ravel()), ("mu", mu), ("ls", ls), ("H", Hh)): d2[nom] = np.concatenate([d[nom][:k], v])
X1, X2 = RN.traits(d), RN.traits(d2); cut_b = cut // 128 * 128
print("entrees identiques avant la coupure, coupure comprise :", np.array_equal(X1[:cut + 1], X2[:cut + 1]), "| differentes apres :", not np.array_equal(X1[cut + 1:], X2[cut + 1:]))
m1 = RN.passe(d, X1, RN.Net(X1.shape[1]), 1e-3, 128)[1]; m2 = RN.passe(d2, X2, RN.Net(X1.shape[1]), 1e-3, 128)[1]
print("mu predits identiques avant la coupure :", np.array_equal(m1[:cut_b], m2[:cut_b]))
