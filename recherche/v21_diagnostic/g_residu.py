"""Test direct : que reste-t-il a coder dans le residu (photo - v2) ? On ajoute une couche DCT 8x8 par axe de couleur.
Bits = entropie adaptative (classes : bande x activite de l'image DECODEE, chaque classe a sa table ; tables comptees 12 bits/symbole utile).
Gain = -dJ/lambda, en % des octets du fichier. Temoin : la luminance, deja a pleine resolution dans la v2."""
from outils import *
from scipy.fft import dctn
from c_erreur import blocs
u = np.arange(8); fr = np.maximum.outer(u, u)
def couche(res, dec, lam, bmin):
    h, w = res.shape; f = lambda a: dctn(a.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3), axes=(2, 3), norm="ortho")
    C = f(res); act = np.log2(np.abs(f(dec)[:, :, fr >= 3]).mean(-1) + .1)          # activite haute frequence decodee
    # contexte causal : energie du residu quantifie des blocs gauche et haut, calcule en 2 passes
    best = (0, 0, 0, 0)
    for st in np.sqrt(3 * 8.66 * lam) * 255 * np.array([0.8, 1.0, 1.3, 1.7]):
        for dz in (0.6, 0.75, 0.9, 1.1):                                               # seuil de mise a zero (en pas)
            a = np.abs(C) / st; q = np.sign(C) * np.where(a < dz, 0, np.floor(a + .4).clip(1)); q[:, :, fr < bmin] = 0
            nz = np.minimum((q != 0).sum((2, 3)), 7); vo = np.zeros_like(nz); vo[1:] += nz[:-1]; vo[:, 1:] += nz[:, :-1]
            cv = np.digitize(vo, [1, 3, 7]); ca = np.digitize(act, np.quantile(act, [.25, .5, .75, .9]))
            bits = 0; dD = ((C - q * st) ** 2).sum() - (C ** 2).sum()
            for b in range(bmin, 8):
                for i in range(4):
                    for j in range(5):
                        s = q[(cv == i) & (ca == j)][:, fr == b].ravel()
                        if s.size and s.any():
                            v, n = np.unique(s, return_counts=True); bits += -(n * np.log2(n / s.size)).sum() + 12 * (len(v) - 1)
            J = dD / 3 / 255 ** 2 + lam * bits                                    # dD par axe, J en unites du codec x pixels
            if J < best[0]: best = (J, dD, bits, st)
    return best
for lam in LAMS:
    for im in IMS:
        x = orig(im).astype(float); z = v2(im, lam); r = z["rec"].astype(float); L = 1e-3 * 2 ** (int(z["li"]) / 4); o = []
        for ax in range(3):
            for bmin in (0, 4):
                J, dD, b, st = couche(((x - r) @ AX.T)[..., ax], (r @ AX.T)[..., ax], L, bmin)
                o.append(f"{100 * J / L / 8 / int(z['n']):+.2f}% (MSE {dD/3/x.shape[0]/x.shape[1]:+.2f}, {b/8:.0f}o)")
        print(lam, im, "luma", o[0], "| chr1", o[2], "HF seules", o[3], "| chr2", o[4], "HF seules", o[5], flush=True)
print("CONTROLE : residu du fichier v2 au lambda superieur, code au lambda vise. La v2 paie (octets fins - octets grossiers).")
for a, b in ((0, 1), (1, 2)):
    for im in IMS:
        x = orig(im).astype(float); f, g = v2(im, LAMS[a]), v2(im, LAMS[b]); L = 1e-3 * 2 ** (int(f["li"]) / 4); r = g["rec"].astype(float); D = by = 0
        for ax in range(3):
            J, dD, bits, st = couche(((x - r) @ AX.T)[..., ax], (r @ AX.T)[..., ax], L, 0); D += dD / 3 / 393216; by += bits / 8
        m0, m1 = ((r - x) ** 2).mean(), ((f["rec"] - x) ** 2).mean(); n = int(f["n"]) - int(g["n"])
        print(im, LAMS[b], "->", LAMS[a], f"couche DCT : MSE {D:+.1f} pour {by:.0f} o ; v2 : MSE {m1 - m0:+.1f} pour {n} o ; dJ couche / dJ v2 = {(D/65025+L*by*8/393216)/((m1-m0)/65025+L*n*8/393216):.2f}", flush=True)
