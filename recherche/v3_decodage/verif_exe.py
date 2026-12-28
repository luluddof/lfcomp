import outil, natif, os, subprocess, glob
import numpy as np
print("choix", natif.choix()); so = os.path.join(outil.TMP, "x.ppm"); n = e = 0
for q in sorted(glob.glob(os.path.join(outil.TMP, "*.lfc"))) + [os.path.join(outil.LFC, f + ".lfc") for f in outil.FICH]:
    d = open(q, "rb").read(); r = subprocess.run([natif.ICI + "\\lfcdec.exe", q, so, "4"]).returncode
    if d[1] != 2: e += r != 5; n += 1; continue
    im = natif.decode(d); b = open(so, "rb").read(); n += 1; e += r != 0 or b != b"P6\n%d %d\n255\n" % (im.shape[1], im.shape[0]) + im.tobytes()
r = np.random.default_rng(77); import abime; B = abime.base(); K = {}
for i in range(1200):
    g, d = abime.cas(B, r); f = os.path.join(outil.TMP, "a.bin"); open(f, "wb").write(d); c = subprocess.run([natif.ICI + "\\lfcdec.exe", f, so, "2"], timeout=30).returncode; K[c] = K.get(c, 0) + 1
os.remove(f); print("programme seul :", n, "fichiers, ecarts", e, "| 1200 fichiers abimes, codes :", K)
