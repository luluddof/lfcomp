"""Combinaison finale, en OCTETS REELS (codage + decodage verifies). Reglages choisis sur kodim19."""
from commun import *
import melange as MX, reseau_enligne as RN, time
par = (.001, 4095, 255, .4, .001)
def reel(d):
    code = np.zeros(400000, np.uint8); b, k = MX.lance(d, par, 1, None, code); n = np.full(d["n"].size, -999)
    t = time.time(); MX.lance(d, par, 2, n, np.concatenate([code[:k], np.zeros(8, np.uint8)])); t = time.time() - t
    assert np.array_equal(n, d["n"]); return b.sum() / 8, k, t
for img in sys.argv[1].split(","):
    d = charge(img); T = d["total"]; b0 = d["base"].sum() / 8; MX.lance(d, par)
    i, k, t = reel(d); print(f"kodim{img} melange+SSE            : ideal {i:.0f} o, reel {k} o, {100*(k-b0)/T:+.2f} % du fichier, decodage exact, {t:.1f} s", flush=True)
    X = RN.traits(d); t0 = time.time(); b, m, l = RN.passe(d, X, RN.Net(X.shape[1]), 1e-3, 128); t0 = time.time() - t0
    d2 = dict(d); d2["mu"] = m / 2. ** d["lev"]; d2["ls"] = l - d["lev"]
    i, k, t = reel(d2); print(f"kodim{img} reseau en ligne+melange : ideal {i:.0f} o, reel {k} o, {100*(k-b0)/T:+.2f} % du fichier, decodage exact, {t:.1f} s + reseau {t0:.0f} s", flush=True)
