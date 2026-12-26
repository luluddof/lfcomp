"""Liens par morceau : ecart v2/AVIF (i.log) contre (a) perte d'AVIF sans outils, (b) compacite d'une transformee allongee face a la pyramide."""
from outils import *
import torch
from scipy.fft import dctn
from scipy.stats import spearmanr
from lfcomp import model as M
torch.set_num_threads(1)
E = {}
for l in open(os.path.join(ICI, "i.log")):
    p = l.split()
    if len(p) > 8 and p[0] in IMS and p[6] == "|": E[p[0], int(p[1]), int(p[2])] = [float(v) for v in p[3:6]] + [float(p[7])]
K = sorted(E); D = {}
for l in open(os.path.join(ICI, "morceaux_outils.csv")): c, i, r, q, n, p = l.strip().split(","); D[c, i, int(r), int(q)] = (np.log(max(int(n), 1)), float(p))
X = {}
for cas in dict.fromkeys(k[0] for k in D):
    if cas.startswith("base") or any((cas, *k) not in D for k in K): continue
    v = []
    for k in K:
        a, b, t = D[("base", *k)], D[("base+3", *k)], D[(cas, *k)]; s = max((a[0] - b[0]) / max(a[1] - b[1], .05), .05); v.append(100 * (np.exp(t[0] - a[0] - s * (t[1] - a[1])) - 1))
    X["AVIF " + cas] = v
L = 1e-3; st = np.sqrt(8.66 * L); S = {k: [] for k in ("8x8", "32x32", "64x8 ou 8x64", "4x4")}
B = lambda a, h, w: dctn(a.reshape(256 // h, h, 256 // w, w).transpose(0, 2, 1, 3), axes=(2, 3), norm="ortho")
co = lambda c: np.log2(1 + (c / (np.sqrt(3) * st * 255)) ** 2) / 2             # bits par coefficient, approximation haut debit
for im, r, c in K:
    x = orig(im)[r * 256:r * 256 + 256, c * 256:c * 256 + 256].astype(float); l = (x @ AX.T)[..., 0]
    py = sum(float(torch.log2(1 + (p[0, 0] / (st * 2. ** -k)) ** 2).sum()) / 2 for k, p in enumerate(M.pyramid(torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255, M.Config())))
    S["4x4"].append(co(B(l, 4, 4)).sum() / py); S["8x8"].append(co(B(l, 8, 8)).sum() / py); S["32x32"].append(co(B(l, 32, 32)).sum() / py)
    u, v = [co(B(l, *f)).sum((2, 3)) for f in ((64, 8), (8, 64))]; u = u.reshape(4, 4, 8).sum(2) if u.shape == (4, 32) else u; v = v.reshape(4, 8, 4).sum(1)
    S["64x8 ou 8x64"].append(np.minimum(u, v).sum() / py)
for k, v in S.items(): X["log transf " + k + " / pyramide"] = np.log(v)
X["log orientee / carree 8x8"] = np.log(np.array(S["64x8 ou 8x64"]) / S["8x8"])
G = np.array([E[k] for k in K]); im = np.array([k[0] for k in K]); lb = np.log(G[:, 3])
def res(a, b): b = np.stack([b, np.ones_like(b)], 1); return a - b @ np.linalg.lstsq(b, a, rcond=None)[0]
for n, v in X.items():
    v = np.array(v); o = []
    for j in range(3):
        ok = np.isfinite(G[:, j]); s = ok & (im != "v12")
        rk = lambda t: np.argsort(np.argsort(t)).astype(float)
        o.append("%+.2f / sans v12 %+.2f / a debit fixe %+.2f" % (spearmanr(v[ok], G[ok, j])[0], spearmanr(v[s], G[s, j])[0], np.corrcoef(res(rk(v[ok]), rk(lb[ok])), res(rk(G[ok, j]), rk(lb[ok])))[0, 1]))
    print("%-38s" % n, " | ".join(o), "| v11(1,2) %.2f, mediane %.2f, v12 %.2f" % (v[K.index(("v11", 1, 2))], np.median(v), np.median(v[im == "v12"])))
