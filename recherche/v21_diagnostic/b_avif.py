"""AVIF 10 bits (reglage de reference) : les 2 CRF qui encadrent le PSNR de chaque fichier v2."""
from outils import *
import time
from ref_codecs import avif10
for lam in ["0.001", "0.0003", "0.003"]:
    for im in IMS:
        x = orig(im); p = psnr(x, v2(im, lam)["rec"])
        r = ref(im); c = np.interp(p, [a[2] for a in r][::-1], [a[0] for a in r][::-1])
        lo = int(np.floor(c)); fait = {}
        def go(q):
            f = os.path.join(CACHE, f"av_{im}_{q}.npz")
            if not os.path.exists(f):
                t = time.time(); d, rec = avif10(x, q); np.savez_compressed(f, rec=rec, n=len(d))
                print(im, q, len(d), "%.3f" % psnr(x, rec), "%.1fs" % (time.time() - t), flush=True)
            fait[q] = psnr(x, np.load(f)["rec"])
        go(lo); go(lo + 1)
        while fait[lo] < p: lo -= 1; go(lo)
        while fait[lo + 1] > p: lo += 1; go(lo + 1)
        print("PAIRE", im, lam, lo, lo + 1, "v2 %.3f avif %.3f %.3f" % (p, fait[lo], fait[lo + 1]), flush=True)
