"""Q4 : post-filtre lineaire par image sur l'image decodee. Moindres carres, poids quantifies.
Cout : bits reels d'un code adaptatif simple par poids (exp-Golomb, meilleur k) + entete. Gain net : par la pente debit/PSNR de la v2."""
from outils import *
from scipy.ndimage import gaussian_filter

def pente(im, lam):
    """d ln(debit) / d PSNR autour du point, courbe v2."""
    i = LAMS.index(lam); a, b = max(i - 1, 0), min(i + 1, 3); x = orig(im); u, v = v2(im, LAMS[a]), v2(im, LAMS[b])
    return np.log(int(u["n"]) / int(v["n"])) / (psnr(x, u["rec"]) - psnr(x, v["rec"]))

def golomb(v):
    v = np.abs(v).ravel(); return min(sum(2 * int(np.log2((a >> k) + 1)) + 1 + k + (a > 0) for a in v.tolist()) for k in range(12))

def filtre(x, r, R, sym, croise, classes):
    """residu = sum poids * (voisin - centre) + biais ; classes : carte d'entiers."""
    h, w = x.shape[:2]; p = np.pad(r, ((R, R), (R, R), (0, 0)), mode="edge"); out = r.copy(); bits = 0; nb = 0
    off = [(a, b) for a in range(-R, R + 1) for b in range(-R, R + 1) if (a, b) != (0, 0) and (not sym or (a, b) > (0, 0))]
    N = []
    for a, b in off:
        d = p[R + a:R + a + h, R + b:R + b + w] - r
        if sym: d = d + p[R - a:R - a + h, R - b:R - b + w] - r
        N.append(d)
    N = np.stack(N, -1).astype(np.float32)       # h,w,3,n
    for c in range(3):
        A = N[:, :, c]
        if croise: A = np.concatenate([A] + [N[:, :, o] for o in range(3) if o != c], -1)
        A = np.concatenate([A, np.ones((h, w, 1), np.float32)], -1); y = (x - r)[..., c]
        for q in range(classes.max() + 1):
            s = classes == q; As, ys = A[s].astype(np.float64), y[s]
            W = np.linalg.solve(As.T @ As + 1e-3 * np.eye(As.shape[1]) * len(ys), As.T @ ys)
            Wq = np.round(W * 512); g = (ys ** 2).sum() - ((ys - As @ (Wq / 512)) ** 2).sum()
            b = golomb(Wq.astype(int)) + 4
            out[..., c][s] += As @ (Wq / 512); bits += b; nb += W.size
    return out, bits / 8, nb

def classe(r, n):
    """Classes par activite de l'image decodee : le decodeur les refait seul, 0 octet."""
    l = r.mean(-1); v = np.sqrt(np.maximum(gaussian_filter(l * l, 2) - gaussian_filter(l, 2) ** 2, 0))
    return np.digitize(v, np.quantile(v, np.linspace(0, 1, n + 1)[1:-1]))

if __name__ == "__main__":
    CFG = [("3x3 sym", 1, 1, 0, 1), ("5x5 sym", 2, 1, 0, 1), ("7x7 sym", 3, 1, 0, 1), ("5x5 sym croise", 2, 1, 1, 1), ("5x5 plein croise", 2, 0, 1, 1), ("5x5 sym 4 classes", 2, 1, 0, 4), ("3x3 sym 4 classes", 1, 1, 0, 4)]
    M = {}
    for lam in ["0.0003", "0.001", "0.003", "0.01"]:
        for im in IMS:
            x = orig(im).astype(float); z = v2(im, lam); r = z["rec"].astype(float); p0, s, n = psnr(x, r), pente(im, lam), int(z["n"]); o = []
            for nom, *a, k in CFG:
                y, by, nb = filtre(x, r, *a, classe(r, k)); g = psnr(x, np.clip(np.round(y), 0, 255)) - p0
                br, net = 100 * (np.exp(-g * s) - 1), 100 * ((1 + by / n) * np.exp(-g * s) - 1)
                M.setdefault((lam, nom), []).append((g, br, net)); o.append(f"{g:+.3f}dB {by:.0f}o net {net:+.2f}%")
            print(lam, im, " | ".join(o), flush=True)
    for (lam, nom), v in M.items(): print(lam, nom, "moyenne : %+.3f dB, brut %+.2f %%, net %+.2f %%" % tuple(np.mean(v, 0)))
