"""4b. Vrai quantificateur en treillis (4 etats, comme VVC) sur une source de Laplace, meme pente que quantif.py.
Codage entropique ideal par etat (l'etat est connu du decodeur). Centres de reconstruction optimises."""
from commun import *
from quantif import S, ecsq, ba
NX = np.array([[0, 2], [2, 0], [1, 3], [3, 1]]); K = 40
@nb.njit(cache=True)
def viterbi(x, st, L, C, nx):
    N = x.size; J = np.full(4, 1e18); J[0] = 0; bp = np.zeros((N, 4), np.int8); bk = np.zeros((N, 4), np.int16)
    for i in range(N):
        J2 = np.full(4, 1e18)
        for s in range(4):
            if J[s] > 1e17: continue
            Q = s >> 1; c0 = int(np.round(x[i] / (2 * st)))
            for k in (c0 - 1, c0, c0 + 1, 0):
                if abs(k) >= K: continue
                j = J[s] + (x[i] - C[Q, k + K]) ** 2 + S * L[s, k + K]; t = nx[s, k & 1]
                if j < J2[t]: J2[t] = j; bp[i, t] = s; bk[i, t] = k
        J = J2
    s = int(np.argmin(J)); ks = np.empty(N, np.int64); ss = np.empty(N, np.int64)
    for i in range(N - 1, -1, -1):
        ks[i] = bk[i, s]; s = bp[i, s]; ss[i] = s
    return ks, ss
def tcq(b, rng):
    x = rng.laplace(0, b, 60000); best = (np.inf,) * 3
    for st in (.55, .65, .75, .85, 1.0):
        k = np.arange(-K, K + 1); C = np.stack([2 * k * st, (2 * k - np.sign(k)) * st]).astype(float)
        p = np.exp(-np.abs(C) / b) + 1e-6; p /= p.sum(1, keepdims=True); L = -np.log2(p[[0, 0, 1, 1]])
        for it in range(12):
            ks, ss = viterbi(x, st, L, C, NX); L = np.full((4, 2 * K + 1), 25.)
            for s in range(4):
                c = np.bincount(ks[ss == s] + K, minlength=2 * K + 1) + .02; L[s] = -np.log2(c / c.sum())
            for Q in (0, 1):
                m = (ss >> 1) == Q; c = np.bincount(ks[m] + K, minlength=2 * K + 1); t = np.bincount(ks[m] + K, x[m], minlength=2 * K + 1); C[Q] = np.where(c > 50, t / np.maximum(c, 1), C[Q])
        R = L[ss, ks + K].mean(); D = ((x - C[ss >> 1, ks + K]) ** 2).mean() * (2 * b * b / (x ** 2).mean()); best = min(best, (D + S * R, R, D))
    return best
if __name__ == "__main__":
    rng = np.random.default_rng(0); bs = [.2, .25, .3, .4, .5, .7, 1., 2., 4.]; H = []; G = []
    print("b     ECSQ bits   gain treillis bit/symb   part de la marge")
    for b in bs:
        j, r, _ = ecsq(b); t = tcq(b, rng)[0]; g = (j - t) / S; m = (j - ba(b, 800)) / S; H.append(r); G.append(max(0, g)); print(f"{b:4.2f} {r:8.3f} {g:14.3f} {100*g/m:18.0f} %", flush=True)
    for img in sys.argv[1].split(","):
        d = charge(img); B = 2. ** np.clip(d["ls"] + d["lev"], -5, 10.8); tb = 2. ** np.linspace(-5, 8, 300); a = np.abs(np.arange(-2000, 2001)); h = []
        for b in tb:
            e = np.where(a < .5, 1 - np.exp(-.5 / b), .5 * (np.exp(-np.abs(a - .5) / b) - np.exp(-(a + .5) / b))); h.append(-(e * np.log2(np.maximum(e, 1e-300))).sum())
        g = np.interp(np.interp(B, tb, h), [0] + H, [0] + G); print(f"kodim{img} : gain treillis estime {100*g.sum()/8/d['total']:.1f} % du fichier")
