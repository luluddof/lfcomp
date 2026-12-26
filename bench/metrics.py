"""Mesures de qualité et comparaison de codecs (numpy/scipy seulement)."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import correlate1d

POIDS_MS = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])


def psnr_rgb(a, b):
    """PSNR en dB. a et b : uint8 HxWx3. MSE moyenne sur les 3 canaux."""
    assert a.shape == b.shape and a.dtype == b.dtype == np.uint8
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = np.mean(d * d)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def _gauss(x, noyau):
    """Filtre gaussien séparable. Garde seulement la zone valide."""
    r = len(noyau) // 2
    x = correlate1d(x, noyau, axis=0, mode="constant")
    x = correlate1d(x, noyau, axis=1, mode="constant")
    return x[r:-r, r:-r]


def _ssim_cs(a, b, noyau):
    """SSIM moyen et terme contraste-structure moyen, pour chaque canal."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = _gauss(a, noyau), _gauss(b, noyau)
    va = _gauss(a * a, noyau) - ma * ma
    vb = _gauss(b * b, noyau) - mb * mb
    cab = _gauss(a * b, noyau) - ma * mb
    cs = (2 * cab + c2) / (va + vb + c2)
    ss = (2 * ma * mb + c1) / (ma * ma + mb * mb + c1) * cs
    return ss.mean(axis=(0, 1)), cs.mean(axis=(0, 1))


def ms_ssim_rgb(a, b):
    """MS-SSIM : 5 échelles, fenêtre gaussienne 11x11 (sigma 1,5).

    Calcul sur chaque canal R, G, B, puis moyenne des canaux
    (même convention que pytorch_msssim).
    """
    assert a.shape == b.shape and min(a.shape[:2]) >= 11 * 16
    t = np.arange(11) - 5
    noyau = np.exp(-(t ** 2) / (2 * 1.5 ** 2))
    noyau /= noyau.sum()
    a, b = a.astype(np.float64), b.astype(np.float64)
    res = np.ones(a.shape[2])
    for i, p in enumerate(POIDS_MS):
        ss, cs = _ssim_cs(a, b, noyau)
        terme = ss if i == len(POIDS_MS) - 1 else cs
        res *= np.maximum(terme, 0) ** p
        # Réduction par 2 : moyenne de blocs 2x2.
        h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
        a, b = [(x[:h:2, :w:2] + x[1:h:2, :w:2] + x[:h:2, 1:w:2] + x[1:h:2, 1:w:2]) / 4
                for x in (a, b)]
    return float(res.mean())


def courbe_propre(debit, qualite):
    """Trie par débit. Garde seulement les points où la qualité monte.

    PCHIP demande un axe strictement croissant. Un point plus gros et
    moins bon n'est jamais utile : on l'enlève.
    """
    r, q = [], []
    for x, y in sorted(zip(debit, qualite)):
        if np.isfinite(y) and (not q or y > q[-1]):
            r.append(float(x))
            q.append(float(y))
    return np.array(r), np.array(q)


def bd_rate(rate_ref, psnr_ref, rate_test, psnr_test):
    """BD-rate en %, avec l'intervalle de qualité commun.

    Rend (bd, (q_min, q_max)). Négatif = le codec testé est plus petit.
    Rend (None, None) si l'intervalle commun est vide.
    """
    r1, q1 = courbe_propre(rate_ref, psnr_ref)
    r2, q2 = courbe_propre(rate_test, psnr_test)
    if len(q1) < 2 or len(q2) < 2:
        return None, None
    lo, hi = max(q1[0], q2[0]), min(q1[-1], q2[-1])
    if hi <= lo:
        return None, None
    i1 = PchipInterpolator(q1, np.log(r1)).integrate(lo, hi)
    i2 = PchipInterpolator(q2, np.log(r2)).integrate(lo, hi)
    return float((np.exp((i2 - i1) / (hi - lo)) - 1) * 100), (float(lo), float(hi))


def _test():
    r = np.array([0.1, 0.2, 0.4, 0.8, 1.6])
    q = np.array([28, 30.5, 33.2, 36.4, 40.0])
    bd, inter = bd_rate(r, q, 0.9 * r, q)
    assert abs(bd + 10) < 1e-9 and inter == (28, 40)
    # Aller et retour : (1+x)(1+y) = 1.
    q2 = q + np.array([.5, .4, .1, -.2, .3])
    x, y = bd_rate(r, q, r, q2)[0], bd_rate(r, q2, r, q)[0]
    assert abs((1 + x / 100) * (1 + y / 100) - 1) < 1e-9
    assert bd_rate(r, q, r, q + 50) == (None, None)
    g = np.random.default_rng(0)
    a = g.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    assert psnr_rgb(a, a) == float("inf") and abs(ms_ssim_rgb(a, a) - 1) < 1e-12
    z = np.full((256, 256, 3), 100, np.uint8)
    assert abs(psnr_rgb(z, z + 1) - 48.1308) < 1e-3
    print("metrics : tous les tests passent")


if __name__ == "__main__":
    _test()
