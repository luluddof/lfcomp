"""Essai d'un vrai format a 2 flux (magique 0xC8) : niveaux 1 et 0, lignes paires dans le flux 1, impaires dans le flux 2.
Transforme des fichiers 0xC7, les relit avec lfc_deux.dll, compare tout, puis alterne les temps."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import outil, natif, sys, time, struct
import numpy as np, numba as nb
from lfcomp import mixing as X, entropy as E, codec as C, model as M
@nb.njit(cache=True)
def grille(lat, mu, si, gi, lev, comp, amax, W, H, Cc, A, Mm, col, lines, prev, same, tab, N, st, fr, io):
    h, w = lat.shape; xs, ctx = np.zeros(13, np.int64), np.zeros(7, np.int64); wo = np.zeros(1, np.uint32)
    for y in range(h):
        i = y % N; e = (W[i], H[i], Cc[i]); v = (A, Mm, col, lines[i], prev, same)
        for x in range(w): X.symbole(True, lat[y, x], mu[y, x], si[y, x], y, x, gi, lev, comp, amax, e, v, tab, xs, ctx, wo, io[i], st[i], fr[i])
def transforme(d):
    w, h, am = struct.unpack("<HHH", d[3:9]); _, y, m, s, _ = natif.decode(d, 6, trace=True)
    *_, tete, groupes = C._header(d); S, F = [], []
    for v, si, off in groupes: a, b = E._laplace_freqs(v, si, off, C.NET_AMAX); S.append(a); F.append(b)
    n = y.size * 6 + 100000; st, fr = np.empty((2, n), np.int64), np.empty((2, n), np.int64); io = np.zeros((2, 3), np.uint64)
    W, H, Cc = [a[None].copy() for a in X.neuf()]; tab = X.tables(); gi = 0; same = np.zeros((1, 1), np.int64); N = 1
    sh = M.level_shapes(h, w, 7); deb = np.cumsum([0] + [(3 if k else 1) * a * b for k, (a, b) in enumerate(sh)])
    for k in range(6, -1, -1):
        if k == 1: W, H, Cc = [np.repeat(a, 2, 0) for a in (W, H, Cc)]; N = 2
        gh, gw = sh[k]; prev, same = same, np.zeros((gh, gw), np.int64)
        for c in range(3 if k else 1):
            q = slice(deb[k] + c * gh * gw, deb[k] + (c + 1) * gh * gw); g = [a[q].reshape(gh, gw).astype(np.int64) for a in (y, m, s)]
            grille(*g, gi, k, c, am, W, H, Cc, np.zeros((gh + 2, gw + 4), np.int64), np.zeros((gh + 2, gw + 4), np.int64), np.zeros(gw, np.int64), np.zeros((N, 1), np.int64), prev, same, tab, N, st, fr, io); gi += 1
    a, b = int(io[0, 2]), int(io[1, 2]); assert max(a, b) < n
    f1 = E.rans_encode(np.concatenate(S + [st[0, :a]]), np.concatenate(F + [fr[0, :a]])).astype("<u4").tobytes(); f2 = E.rans_encode(st[1, :b], fr[1, :b]).astype("<u4").tobytes()
    return bytes([0xC8]) + tete[1:] + struct.pack("<I", len(f1)) + f1 + f2
P = []
for f in outil.FICH:
    d = outil.lire(f)
    if d[0] != 0xC7: continue
    q = transforme(d); a = natif.decode(d, 6, trace=True); ok = 0
    for n in (2, 4, 6, 6, 6):
        b = natif.decode(q, n, "lfc_deux", trace=True); ok += all((u == v).all() for u, v in zip(a[:4], b[:4]))
    P.append((f, d, q)); print(f"{f:16s} {len(d)} -> {len(q)} o ({(len(q)/len(d)-1)*100:+.2f} %) decodages identiques {ok}/5", flush=True)
print("moyenne %+.2f %%" % (100 * np.mean([len(q) / len(d) - 1 for _, d, q in P])))
for n in (4, 6):
    G = []
    for f, d, q in P:
        T = ([], [])
        for i in range(9):
            for j in ((0, 1), (1, 0))[i & 1]:
                t = time.perf_counter(); natif.decode((d, q)[j], n, ("lfc_vnni", "lfc_deux")[j]); T[j].append(time.perf_counter() - t)
        G.append(np.median(np.array(T[0]) / T[1])); print(f"{n} fils {f:16s} 1 flux {np.median(T[0])*1e3:4.0f} [{min(T[0])*1e3:4.0f}-{max(T[0])*1e3:4.0f}]  2 flux {np.median(T[1])*1e3:4.0f} [{min(T[1])*1e3:4.0f}-{max(T[1])*1e3:4.0f}] ms  gain x{G[-1]:.2f}", flush=True)
    print(n, "fils, gain median x%.2f" % np.median(G))
print("FINI")
