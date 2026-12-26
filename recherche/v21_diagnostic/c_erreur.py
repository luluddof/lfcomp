"""Q1 et Q3 : ou est l'erreur, a PSNR egal. Bits v2 par niveau et par axe de couleur."""
from outils import *
import re
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter, sobel
P = {(a[1], a[2]): (int(a[3]), int(a[4])) for a in (l.split() for l in open(os.path.join(ICI, "b_avif.log")) if l.startswith("PAIRE"))}

def paire(im, lam):
    x = orig(im).astype(float); z = v2(im, lam); e = z["rec"] - x
    a, b = [np.load(os.path.join(CACHE, f"av_{im}_{q}.npz")) for q in P[im, lam]]
    ea, eb = a["rec"] - x, b["rec"] - x
    D, Da, Db = [(t ** 2).mean() for t in (e, ea, eb)]
    w = (Db - D) / (Db - Da)                       # poids de a : meme MSE globale
    R = np.exp(w * np.log(int(a["n"])) + (1 - w) * np.log(int(b["n"])))
    return x, z, e, ea, eb, w, R

def blocs(m, n):
    h, w = m.shape[0] // n, m.shape[1] // n
    return m[:h * n, :w * n].reshape(h, n, w, n, *m.shape[2:]).mean((1, 3))

def traits(x, n=32):
    """Activite, coherence des contours, autosimilarite causale de la luminance, par bloc."""
    l = x.mean(-1)
    gx, gy = sobel(l, 1) / 8, sobel(l, 0) / 8
    xx, yy, xy = blocs(gx * gx, n), blocs(gy * gy, n), blocs(gx * gy, n)
    coh = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 1e-3)
    act = np.sqrt(np.maximum(blocs(l * l, n) - blocs(l, n) ** 2, 0))
    ch = np.sqrt(sum(np.maximum(blocs(c * c, n) - blocs(c, n) ** 2, 0) for c in ((x @ AX.T)[..., i] for i in (1, 2))))
    return act, coh, ch

def dct(e, n=16):
    h, w = e.shape[0] // n, e.shape[1] // n
    b = e[:h * n, :w * n].reshape(h, n, w, n).transpose(0, 2, 1, 3)
    return dctn(b, axes=(2, 3), norm="ortho") ** 2

i = np.arange(16); m = np.maximum.outer(i, i)
BAND = [m == 0, m == 1, (m >= 2) & (m < 4), (m >= 4) & (m < 8), (m >= 8) & (m < 12), m >= 12]
if __name__ == "__main__":
    Q = {}
    for lam in ["0.0003", "0.001", "0.003"]:
        if any((im, lam) not in P for im in IMS): continue
        print("\n=== lambda", lam)
        T1, T2, T3 = [], [], []
        for im in IMS:
            x, z, e, ea, eb, w, R = paire(im, lam)
            f = lambda g: (g(e), w * g(ea) + (1 - w) * g(eb))
            c = lambda t: ((t @ AX.T) ** 2).mean((0, 1)) / 3
            v, a = f(c)
            npx = x.shape[0] * x.shape[1]
            by = sum(z[f"b{k}"][0].sum() for k in range(7)) / 8; bc = sum(z[f"b{k}"][1:].sum() for k in range(1, 7)) / 8
            print(f"{im} octets v2 {int(z['n'])} avif {R:.0f} ecart {100*(int(z['n'])/R-1):+.1f}% | MSE {v.sum():.2f} luma v2 {v[0]:.2f} avif {a[0]:.2f} | chroma v2 {v[1]+v[2]:.2f} avif {a[1]+a[2]:.2f}"
                  f" | bits chroma v2 {100*bc/(by+bc):.0f}% | niveaux luma " + " ".join("%.0f" % (100 * z[f"b{k}"][0].sum() / 8 / (by + bc)) for k in range(7)) + " chroma " + " ".join("%.0f" % (100 * z[f"b{k}"][1:].sum() / 8 / (by + bc)) for k in range(1, 7)))
            o = x @ AX.T
            for ax, nom in ((0, "luma"), (1, "chr1"), (2, "chr2")):
                g = lambda t: np.array([dct((t @ AX.T)[..., ax]).mean((0, 1))[B].sum() / 256 / 3 for B in BAND])
                v, a = f(g); s = g(x - 128.)
                print("   ", nom, "erreur par bande (0,1,2-3,4-7,8-11,12-15) v2/avif:", " ".join(f"{p:.2f}/{q:.2f}" for p, q in zip(v, a)), "| signal:", " ".join("%.1f" % t for t in s))
            act, coh, ch = traits(x)
            bl = lambda t: blocs((t ** 2).mean(-1), 32)
            v, a = f(bl)
            for l, fe in ((T1, act), (T2, coh), (T3, ch)):
                l.append((fe, v, a))
        for nom, T in (("activite", T1), ("coherence", T2), ("chroma", T3)):
            fe, v, a = [np.concatenate([t[j].ravel() for t in T]) for j in range(3)]
            q = np.quantile(fe, np.linspace(0, 1, 7))
            print(nom, "sextiles :", " | ".join(f"[{q[j]:.2f};{q[j+1]:.2f}] v2 {v[s].mean():.1f} avif {a[s].mean():.1f} r {v[s].mean()/a[s].mean():.2f}"
                  for j in range(6) for s in [(fe >= q[j]) & (fe <= q[j + 1])]))
