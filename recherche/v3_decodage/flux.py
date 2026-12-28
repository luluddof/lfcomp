"""Cout en octets de N flux paralleles (front d'onde : ligne y -> flux y mod N), modele de melange copie au niveau NF.
Les latents, mu et echelles sont ceux des fichiers : seul le melange adaptatif change."""
import outil, os, sys
import numpy as np, numba as nb
from lfcomp import mixing as X

@nb.njit(cache=True)
def grille(lat, mu, si, gi, lev, comp, amax, W, H, C, A, M, col, lines, prev, same, tab, N, bits):
    h, w = lat.shape; xs, ctx = np.zeros(13, np.int64), np.zeros(7, np.int64); wo = np.zeros(1, np.uint32)
    st, fr = np.empty(4 * amax + 16, np.int64), np.empty(4 * amax + 16, np.int64); io = np.zeros(3, np.uint64)
    for y in range(h):
        i = y % N; e = (W[i], H[i], C[i]); v = (A, M, col, lines[i], prev, same); b = 0.
        for x in range(w):
            io[2] = 0
            X.symbole(True, lat[y, x], mu[y, x], si[y, x], y, x, gi, lev, comp, amax, e, v, tab, xs, ctx, wo, io, st, fr)
            for j in range(int(io[2])): b += 22 - np.log2(fr[j])
        bits[i] += b

def cout(z, amax, N, nf):
    """nf : premier niveau (en descendant) code en N flux."""
    W, H, C = [a[None].copy() for a in X.neuf()]; tab = X.tables(); gi = 0; n = 1; same = np.zeros((1, 1), np.int64); tot = 0.; bits = np.zeros(N)
    for k in range(6, -1, -1):
        if k == nf and N > 1: W, H, C = [np.repeat(a, N, 0) for a in (W, H, C)]; n = N; bits0 = bits[0]
        y = z[f"y{k}"].astype(np.int64); m = np.round(z[f"m{k}"].astype(np.float64) * 32).astype(np.int64); s = np.round((z[f"s{k}"].astype(np.float64) + 5) * 8).astype(np.int64)
        prev, same = same, np.zeros(y.shape[1:], np.int64)
        for c in range(y.shape[0]):
            h, w = y[c].shape; A, M = np.zeros((h + 2, w + 4), np.int64), np.zeros((h + 2, w + 4), np.int64)
            grille(y[c], m[c], s[c], gi, k, c, amax, W, H, C, A, M, np.zeros(w, np.int64), np.zeros((n, 1), np.int64), prev, same, tab, n, bits); gi += 1
    return bits.sum() / 8 + (N - 1) * 11          # 8 octets d'etat rANS et 3 de longueur par flux de plus

if __name__ == "__main__":
    cas = [(1, 0), (2, 0), (4, 0), (2, 1), (4, 1), (6, 1)]; S = {c: [] for c in cas}
    for f in outil.FICH:
        q = os.path.join(outil.TMP, f + ".npz")
        if not os.path.exists(q): continue
        z = np.load(q); z = {k: z[k] for k in z.files if k != "im"}; d = outil.lire(f); am = int.from_bytes(d[7:9], "little")
        r = [cout(z, am, *c) for c in cas]
        for c, v in zip(cas, r): S[c].append(v / r[0] - 1 if c != (1, 0) else 0)
        print(f, len(d), "o ; 1 flux", round(r[0]), "|", "  ".join(f"N={c[0]} niv<={c[1]}: {(v-r[0])/len(d)*100:+.2f}%" for c, v in zip(cas[1:], r[1:])), flush=True)
    print("moyenne", {c: f"{np.mean(v)*100:+.2f}%" for c, v in S.items()})
