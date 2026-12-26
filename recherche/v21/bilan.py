"""BD-rate sur v14-v19 : v2, v2 + melange (recodage), v2.1 sans melange, v2.1, contre AVIF 10 bits ; et v2.1 contre v2."""
import csv, sys, os; sys.path[:0] = [".", "bench"]
import numpy as np
from metrics import bd_rate
F = ["bench/results/ref_clicdev.csv", "bench/results/v21_clicdev.csv"]; R = {}
for f in F:
    for r in csv.DictReader(open(f)):
        R.setdefault((r["codec"], r["image"]), []).append((float(r["bpp"]), float(r["psnr"]), -10 * np.log10(1 - float(r["msssim"])), float(r["setting"]), int(r["bytes"])))
IM = [f"v{i}" for i in range(14, 20)]
def bd(ref, c, i, m):
    a, b = (np.array(sorted(R[x, i])) for x in (ref, c)); return float(bd_rate(a[:, 0], a[:, m], b[:, 0], b[:, m])[0])
cod = [c for c in ("lfcomp2_1000", "lfcomp2_1000_melange", "lfcomp21_1000_sansmelange", "lfcomp21_1000") if (c, IM[0]) in R]
for m, nm in ((1, "PSNR"), (2, "MS-SSIM")):
    for ref in ("avif444_10b", "lfcomp2_1000"):
        print(f"== {nm}, contre {ref}")
        for c in cod:
            if c == ref: continue
            im = [i for i in IM if len(R.get((c, i), [])) == 4]
            v = [bd(ref, c, i, m) for i in IM if len(R.get((c, i), [])) == 4 and len(R.get((ref, i), [])) >= 4]
            print(f"{c:28s} moyenne {np.mean(v):+.1f} %  ", " ".join(f"{x:+.1f}" for x in v))
