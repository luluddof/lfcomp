"""Compare le decodeur natif aux references d'origine : latents, mu, echelles, image, pour 1, 2, 4 et 6 fils et les deux DLL."""
import outil, natif, os, zlib, glob
import numpy as np
r16 = np.arange(-32768, 32768, dtype=np.int16); o = np.empty_like(r16); v = r16.astype(np.int64)
att = np.where(v <= -12288, 0, np.where(v >= 12288, v, v * (v + 12288) // 24576))
orig = np.where(v <= -12288, 0, np.where(v >= 12288, v, np.floor(v.astype(float) * (v + 12288.) / 24576.)))      # formule d'origine, float64
for nom in ("lfc_vnni", "lfc_avx2"):
    for i in range(0, 65536, 16): natif.dll(nom).essai_act(r16[i:].ctypes.data_as(natif.C.c_void_p), o[i:].ctypes.data_as(natif.C.c_void_p))
    print(nom, "hardswish : ecarts sur 65536 valeurs", int((o != att).sum()), "| formule float64", int((o != orig).sum()))
faux = 0; pasmax = 0
for q in sorted(glob.glob(os.path.join(outil.TMP, "*.npz"))):
    f = os.path.basename(q)[:-4]; z = np.load(q); d = outil.lire(f) if not os.path.exists(q[:-4] + ".lfc") else open(q[:-4] + ".lfc", "rb").read()
    r = [np.concatenate([z[f"{n}{k}"].astype(np.float64).ravel() for k in range(7)]) for n in "yms"]
    S = set(); E = []
    for nom in ("lfc_vnni", "lfc_avx2"):
        for lent, fils in ((0, 1), (0, 2), (0, 4), (0, 6), (1, 6)):
            natif.dll(nom).essai_lent(lent); im, y, m, s, t = natif.decode(d, fils, nom, True)
            E.append(sum(int((a != b).sum()) for a, b in zip((y, m / 32, s / 8 - 5), r))); S.add(zlib.crc32(im.tobytes()))
            assert not lent or t[3] == y.size
            if not lent and t[6]: pasmax = max(pasmax, t[6] / (64 * y.size + 256 * len(d)))
        natif.dll(nom).essai_lent(0)
    di = np.abs(im.astype(int) - z["im"].astype(int)); faux += sum(E) + len(S) - 1
    print(f"{f:16s} {im.shape} ecarts entiers sur {len(E)} essais : {sum(E)} | images natives distinctes : {len(S)} | contre torch 6 fils : {int((di > 0).sum())} valeurs, max {di.max()}", flush=True)
print("BILAN", "tout egal" if not faux else f"{faux} ECARTS", "| part maximale du budget de pas :", round(pasmax, 4))
