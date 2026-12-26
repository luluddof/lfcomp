"""Verification du morceau v11 (1,2) et cout J = D + lambda*R de tous les morceaux, dans l'unite 'octets du fichier'."""
from outils import *
from c_erreur import dct, BAND
A = {}
for l in open(os.path.join(ICI, "crops_avif.csv")):
    im, r, c, q, n, *e = l.strip().split(","); A.setdefault((im, int(r), int(c)), []).append((int(q), int(n) - 280, sum(map(float, e))))
def v2c(im, lam, r, c):
    z = v2(im, lam); x = orig(im); s = np.s_[r * 256:r * 256 + 256, c * 256:c * 256 + 256]
    b = [[float(v.sum() / 8) for v in z[f"b{k}"][:, r * 256 >> k:(r * 256 + 256) >> k, c * 256 >> k:(c * 256 + 256) >> k]] for k in range(7)]
    return x[s].astype(float), z["rec"][s].astype(float), b
if __name__ == "__main__":
    print("v11 (1,2) AVIF seul :", [(q, n, round(10 * np.log10(65025 / e), 2)) for q, n, e in sorted(A["v11", 1, 2])])
    for lam in LAMS:
        x, r, b = v2c("v11", lam, 1, 2); print("v2", lam, "octets %.0f psnr %.2f" % (sum(map(sum, b)), psnr(x, r)), "par niveau", [[round(t) for t in u] for u in b])
    x, r, _ = v2c("v11", "0.001", 1, 2); av = np.load(os.path.join(CACHE, "av_v11_36.npz"))["rec"][256:512, 512:768].astype(float); print("AVIF image entiere CRF 36, meme zone : psnr %.2f" % psnr(x, av))
    for nom, t in (("photo", x - x.mean()), ("err v2", x - r), ("err AVIF", x - av)): print(nom, "luma par bande", [round(dct((t @ AX.T)[..., 0]).mean((0, 1))[B].sum() / 768, 2) for B in BAND])
    f = lambda t: np.clip((t[60:188, 60:188] - x.mean((0, 1))) * 2.5 + 128, 0, 255).astype(np.uint8)
    Image.fromarray(np.hstack([f(x), f(r), f(av)])).resize((1152, 384), 0).save("zoom_v11.png")
    print("morceaux : dJ/lambda entre v2 et meilleur AVIF au meme lambda, en octets et en % du fichier v2 (AVIF non corrige du surcout de decoupage)")
    for lam in LAMS[:3]:
        L = 1e-3 * 2 ** (int(v2("v08", lam)["li"]) / 4)
        for im in IMS:
            o = []
            for r in range(2):
                for c in range(3):
                    x, y, b = v2c(im, lam, r, c); J = ((x - y) ** 2).mean() / 65025 * 65536 / L / 8 + sum(map(sum, b))
                    Ja = min(e / 65025 * 65536 / L / 8 + n for q, n, e in A[im, r, c]); o.append(J - Ja)
            print(lam, im, " ".join("%+6.0f o (%+.1f%%)" % (t, 100 * t / int(v2(im, lam)["n"])) for t in o))
