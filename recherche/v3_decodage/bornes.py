"""Bornes des sommes entieres du contexte et de l'ARM.
1) preuve universelle : pour tout fichier, avec les poids livres, les sommes float64 d'origine restent < 2^53.
2) mesures : maxima reels par couche, et borne sure  B = max_o somme_c L1(W[o,c]) * max|x_c|."""
import outil, sys, math
import numpy as np, torch
torch.set_num_threads(6)
from lfcomp import codec as C, model as M, entropy as E
z = np.load(outil.RAC + r"\lfcomp\priors\d2.npz")
L2 = lambda v: math.log2(max(float(v), 1))
I = 2 ** 30
print("--- L1 max par sortie (log2), et borne universelle (log2) de la somme avec |x| <= 3*2^30")
pire = 0
for k in z.files:
    if k.startswith("ent.") and z[k].ndim == 4:
        l1 = np.abs(z[k].astype(np.int64)).reshape(z[k].shape[0], -1).sum(1).max()
        pire = max(pire, l1); print(k, l1, f"{L2(l1):.1f} -> {L2(l1*3*I + 32768*4096):.1f}")
for s in range(4):
    for n in ("W1", "W2", "X1", "X2"):
        if f"ar{s}.{n}" in z.files:
            w = np.abs(z[f"ar{s}.{n}"].astype(np.int64)); l1 = w.reshape(w.shape[0], -1).sum(1).max(); print(f"ar{s}.{n}", l1, f"{L2(l1):.1f}")
print("pire L1 ent", pire, L2(pire))
S = {}
def conv(x, W, b, Int):
    if Int:
        mx = x.abs().amax((0, 2, 3)); l1 = W.abs().sum((2, 3)); B = float((l1 * mx).sum(1).max())
        y = torch.nn.functional.conv2d(x, W, None, padding=W.shape[-1] // 2)
        key = (tuple(W.shape), )
        s = S.setdefault(key, [0, 0, 0, 0]); 
        s[0] = max(s[0], float(mx.max())); s[1] = max(s[1], B); s[2] = max(s[2], float(y.abs().max())); s[3] += 1
        TOUT.append((tuple(W.shape), tuple(x.shape[2:]), L2(mx.max()), L2(B), L2(y.abs().max())))
    return conv0(x, W, b, Int)
conv0 = M._conv; M._conv = conv
for f in outil.FICH[:int(sys.argv[1])]:
    TOUT = []
    C.parse(outil.lire(f)); print(f)
    for t in TOUT:
        if t[1][0] > 100: print("  ", t[0], t[1], "log2 max|x| %.1f  borne somme %.1f  somme reelle %.1f" % t[2:])
