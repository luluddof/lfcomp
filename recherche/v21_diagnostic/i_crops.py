"""Ecart de debit LOCAL v2/AVIF sur 36 morceaux 256x256, et liens avec le contenu.
AVIF : morceau code seul, moins 280 o de conteneur, corrige du surcout du decoupage mesure par image et par CRF. v2 : bits reels des latents du morceau."""
from outils import *
from scipy.fft import rfft2, irfft2
from scipy.ndimage import uniform_filter
from scipy.stats import spearmanr
from c_erreur import blocs, traits, dct
A = {}
for l in open(os.path.join(ICI, "crops_avif.csv")):
    im, r, c, q, n, *e = l.strip().split(","); A.setdefault((im, int(r), int(c)), {})[int(q)] = (int(n) - 280, sum(map(float, e)))
CR = sorted({q for v in A.values() for q in v if all(q in w for w in A.values()) and len(A) == 36})

def copie(l):
    """Par bloc 16x16 : part de l'energie AC expliquee par la meilleure copie causale (rho^2), et energie AC."""
    h, w = l.shape; l = l - l.mean(); F = rfft2(l); mu = uniform_filter(l, 16, origin=-8, mode="wrap"); va = np.maximum(uniform_filter(l * l, 16, origin=-8, mode="wrap") - mu ** 2, 1e-3)
    o, en = np.zeros((h // 16, w // 16)), np.zeros((h // 16, w // 16)); yy, xx = np.mgrid[:h, :w]
    for a in range(1, h // 16):
        for b in range(w // 16):
            t = l[a * 16:a * 16 + 16, b * 16:b * 16 + 16]; t = t - t.mean(); en[a, b] = (t * t).mean(); Z = np.zeros((h, w)); Z[:16, :16] = t
            cc = irfft2(F * np.conj(rfft2(Z)), (h, w)) / 256; ok = (yy <= a * 16 - 16) & (xx <= w - 16)
            o[a, b] = (np.maximum(cc, 0) ** 2 / va / (en[a, b] + 1e-3))[ok].max()
    return o, en

L = []
for im in IMS:
    x = orig(im); f = os.path.join(CACHE, f"cop_{im}.npy")
    if not os.path.exists(f): np.save(f, np.stack(copie(x.mean(-1))))
    cop, en = np.load(f); act, coh, ch = traits(x.astype(float))
    R = ref(im); sur = {q: np.log(sum(A[im, r, c][q][0] for r in range(2) for c in range(3)) / (np.exp(np.interp(q, [a[0] for a in R], np.log([a[1] for a in R]))) - 280)) for q in CR}
    print(im, "surcout du decoupage AVIF par CRF :", {q: "%.1f%%" % (100 * (np.exp(v) - 1)) for q, v in sur.items()})
    from scipy.ndimage import sobel
    g = x.mean(-1); gx, gy = sobel(g, 1), sobel(g, 0)
    for r in range(2):
        for c in range(3):
            s = np.s_[r * 256:r * 256 + 256, c * 256:c * 256 + 256]; b = np.s_[r * 8:r * 8 + 8, c * 8:c * 8 + 8]; d = np.s_[r * 16:r * 16 + 16, c * 16:c * 16 + 16]
            pts = sorted((-10 * np.log10(e / 65025), np.log(n) - sur[q]) for q, (n, e) in A[im, r, c].items() if q in CR); P, Q = zip(*pts)
            gap = {}
            for lam in LAMS[:3]:
                z = v2(im, lam); by = sum(z[f"b{k}"][:, r * 256 >> k:(r * 256 + 256) >> k, c * 256 >> k:(c * 256 + 256) >> k].sum() for k in range(7)) / 8
                p = psnr(x[s], z["rec"][s]); gap[lam] = 100 * (by / np.exp(np.interp(p, P, Q)) - 1) if P[0] - .3 <= p <= P[-1] + .3 else np.nan
                if lam == "0.001": bpp = by * 8 / 65536
            Jx, Jy, Jo = (gx[s] ** 2).mean(), (gy[s] ** 2).mean(), (gx[s] * gy[s]).mean()
            z = v2(im, "0.001"); o = x[s].astype(float) @ AX.T; B = np.maximum.outer(np.arange(16), np.arange(16)) >= 8
            hf = sum(dct(o[..., a])[..., B].sum(-1).mean() for a in (1, 2)) / 256 / 3
            L.append((im, r, c, *[gap[l] for l in LAMS[:3]], bpp, np.sqrt((Jx - Jy) ** 2 + 4 * Jo ** 2) / (Jx + Jy), (coh[b] * act[b] ** 2).sum() / (act[b] ** 2).sum(), (cop[d] * en[d]).sum() / en[d].sum(), (act[b] < 4).mean(), hf, act[b].mean()))
N = ["bpp", "aniso_morceau", "coherence_locale", "copie_rho2", "part_lisse", "chroma_HF", "activite"]
print("morceau  ecart% a lambda 3e-4 / 1e-3 / 3e-3 |", N)
for l in sorted(L, key=lambda t: t[4]): print(*l[:3], "%6.1f %6.1f %6.1f |" % l[3:6], " ".join("%.2f" % v for v in l[6:]))
T = np.array([l[3:] for l in L], float); idi = np.array([l[0] for l in L])
for j, lam in enumerate(LAMS[:3]):
    ok = np.isfinite(T[:, j]); print("lambda", lam, "moyenne %.1f, n=%d ; Spearman :" % (T[ok, j].mean(), ok.sum()), " ".join(f"{n} {spearmanr(T[ok, j], T[ok, 3 + i])[0]:+.2f}" for i, n in enumerate(N)))
    s = ok & (idi != "v12"); print("   sans v12 :", " ".join(f"{n} {spearmanr(T[s, j], T[s, 3 + i])[0]:+.2f}" for i, n in enumerate(N)))
