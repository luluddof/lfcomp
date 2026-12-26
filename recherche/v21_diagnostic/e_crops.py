"""Q2 et Q3 : 6 morceaux 256x256 par photo, codes seuls par AVIF, a 5 CRF."""
from outils import *
import time
from ref_codecs import avif10
F = os.path.join(ICI, "crops_avif.csv")
fait = set(tuple(l.split(",")[:4]) for l in open(F)) if os.path.exists(F) else set()
for q in (36, 30, 42, 24, 48):
    for im in IMS:
        x = orig(im); t = time.time()
        for r in range(2):
            for c in range(3):
                if (im, str(r), str(c), str(q)) in fait: continue
                y = x[r * 256:r * 256 + 256, c * 256:c * 256 + 256].copy()
                d, rec = avif10(y, q)
                e = ((rec.astype(float) - y) @ AX.T) ** 2
                open(F, "a").write(f"{im},{r},{c},{q},{len(d)}," + ",".join("%.4f" % (v / 3) for v in e.mean((0, 1))) + "\n")
        print(q, im, "%.0fs" % (time.time() - t), flush=True)
