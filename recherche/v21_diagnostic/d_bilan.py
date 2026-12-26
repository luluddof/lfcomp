"""Perte de debit a PSNR egal quand on coupe un outil d'AVIF (pente locale : base et base+3 CRF)."""
from outils import *
D = {}
for l in open(os.path.join(ICI, "outils_avif.csv")): i, c, n, p = l.strip().split(","); D[c, i] = (np.log(int(n)), float(p))
ga = dict(v08=-17.2, v09=-6.2, v10=-2.7, v11=-2.1, v12=6.1, v13=-4.6)
print("%-18s" % "ecart v2/AVIF", " ".join("%6.1f" % ga[i] for i in IMS))
for c in dict.fromkeys(k[0] for k in D):
    if c in ("base", "base+3") or any((c, i) not in D for i in IMS): continue
    v = []
    for i in IMS:
        a, b, t = D["base", i], D["base+3", i], D[c, i]; s = (a[0] - b[0]) / (a[1] - b[1]); v.append(100 * (np.exp(t[0] - a[0] - s * (t[1] - a[1])) - 1))
    print("%-18s" % c, " ".join("%+6.1f" % x for x in v), "| moyenne %+.1f | correlation %.2f" % (np.mean(v), np.corrcoef(v, [ga[i] for i in IMS])[0, 1]))
F = os.path.join(ICI, "chroma_avif.csv")
if os.path.exists(F):
    D = {}
    for l in open(F): i, n, q, b, p = l.strip().split(","); D[i, n, int(q)] = (np.log(int(b)), float(p))
    for q in (27, 36, 44):
        o = []
        for i in IMS:
            if (i, "demi", q + 3) not in D: continue
            a, b, t = D[i, "plein", q], D[i, "plein", q + 3], D[i, "demi", q]; s = (a[0] - b[0]) / (a[1] - b[1]); o.append("%s %+.1f%% (%.0f o, %+.2f dB)" % (i, 100 * (np.exp(t[0] - a[0] - s * (t[1] - a[1])) - 1), np.exp(t[0]) - np.exp(a[0]), t[1] - a[1]))
        print("chroma demi-resolution dans AVIF, CRF", q, ":", " | ".join(o))
