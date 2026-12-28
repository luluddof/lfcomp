"""La synthese native est-elle fixe ? 1) memes octets sur gros et petits coeurs, 1 a 6 fils, 2 DLL, modes flottants differents ;
2) egale a une reference ecrite en numpy sans FMA (FMA simulee exactement par arrondi impair en float64)."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import outil, natif, glob, zlib, ctypes, sys
import numpy as np
K = ctypes.windll.kernel32
def coeurs(m): K.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(m))
F = np.float32
def fma(a, b, c):
    p = a.astype(np.float64) * b; c = c.astype(np.float64); s = p + c                    # p est exact
    v = s - p; e = (p - (s - v)) + (c - v)                                              # erreur exacte (TwoSum)
    i = s.view(np.int64) if s.ndim else np.asarray(s).view(np.int64)
    pair = (e != 0) & ((i & 1) == 0)
    i = np.where(pair, np.where((e > 0) == (s > 0), i + 1, i - 1), i)                   # arrondi impair, puis float32
    return i.view(np.float64).astype(F)
def conv(x, W, b, p):
    """x (C,H,W) ; ordre : cases du haut a gauche vers le bas a droite, puis canaux."""
    C, H, L = x.shape; x = np.pad(x, ((0, 0), (p, p), (p, p))); W = W.astype(F); n = 2 * p + 1
    a = np.repeat((np.zeros(W.shape[0], F) if b is None else b.astype(F))[:, None], H * L, 1).reshape(-1, H, L)
    for t in range(n * n):
        dy, dx = divmod(t, n)
        for c in range(C): a = fma(np.broadcast_to(x[c, dy:dy + H, dx:dx + L], a.shape), W[:, c, dy, dx][:, None, None], a)
    return a
hsw = lambda x: np.minimum(np.maximum(x + F(3), F(0)), F(6)) * x * F(1 / 6)
def up(p, hf, h, w):
    C = [[hf[3], hf[1], hf[0], hf[2]], [hf[2], hf[0], hf[1], hf[3]]]
    def axe(q, n):                                              # premier axe
        o = np.empty((n,) + q.shape[1:], F)
        for i in range(n):
            j = [min(max((i + 1) // 2 - 2 + e, 0), len(q) - 1) for e in range(4)]; c = C[i & 1]
            o[i] = q[j[0]] * c[0] + q[j[1]] * c[1] + q[j[2]] * c[2] + q[j[3]] * c[3]
        return o
    return np.stack([axe(axe(q, h).T, w).T for q in p])
def reference(th, li, L, st):
    f = lin = None; j = 19
    for k in range(6, -1, -1):
        y, m, s = [a[k].astype(F) for a in L]; n, h, w = y.shape; j -= n; q = min(k, 3); a = st * F(2. ** -k)
        g = lambda x: th[x].numpy()
        r = y * a; l = np.zeros((3, h, w), F) if lin is None else up(lin, g("up")[k], h, w)
        for c in range(n): l = l + g("syn.lin")[:, j + c][:, None, None] * r[c]
        lin = l
        if f is None: f = np.zeros((g(f"syn.in{q}").shape[0], h, w), F)
        x = np.concatenate([f, r * F(10), m * a * F(10), (np.clip(s, -5, 6).astype(F) - F(k)) / F(4), np.full((1, h, w), F(li) / F(4))])
        x = conv(x, g(f"syn.in{q}"), g(f"syn.inb{q}"), 1)
        for i in "01":
            z = conv(hsw(x), g(f"syn.r{i}a{q}"), g(f"syn.rb{i}a{q}"), 1); x = conv(hsw(z), g(f"syn.r{i}b{q}"), g(f"syn.rb{i}b{q}"), 1) + x
        if k:
            u = conv(hsw(x), g(f"syn.up{q}{min(k - 1, 3)}"), None, 0); hh, ww = L[0][k - 1].shape[1:]; f = np.empty((u.shape[0] // 4, 2 * h, 2 * w), F)
            for r2 in range(4): f[:, r2 // 2::2, r2 % 2::2] = u[r2::4]
            f = f[:, :hh, :ww]
    o = (lin + g("syn.b")[:, None, None] + conv(hsw(x), g("syn.out"), None, 1) / F(10)) * F(255)
    return np.clip(np.rint(o), 0, 255).astype(np.uint8).transpose(1, 2, 0)
FF = [(q, open(q, "rb").read()) for q in sorted(glob.glob(os.path.join(outil.TMP, "*.lfc")))]
FF += [(f, outil.lire(f)) for f in ("kodim05_0.0003", "kodim20_0.01")]
mal = n = 0
for q, d in FF:
    S = set()
    for m, fils, nom, csr in ((0xFFF, 6, "lfc_vnni", 0x1F80), (0xF000, 4, "lfc_vnni", 0x1F80), (0xF000, 1, "lfc_avx2", 0x1F80), (0xFFFF, 6, "lfc_avx2", 0x9FC0), (0xFFFF, 3, "lfc_vnni", 0x7F80)):
        coeurs(m); a = natif.dll(nom).essai_csr(csr)            # 9FC0 : denormaux a zero ; 7F80 : arrondi vers zero
        z = natif.decode(d, fils, nom); natif.dll(nom).essai_csr(0x1F80); S.add(zlib.crc32(z.tobytes())); n += 1
    mal += len(S) - 1
coeurs(0xFFFF); print("coeurs, fils, DLL, modes flottants :", n, "decodages de", len(FF), "fichiers ; images differentes :", mal, flush=True)
import torch; torch.set_num_threads(6)
from lfcomp import codec as C, model as M
G = [x for x in FF if "p2_" in x[0] or "v2_tests" in x[0] or "p1_33" in x[0] or "x_" in x[0]]
tot = pix = 0
for q, d in G:
    cfg, th, ys, mus, lss, li = C.parse(d); st = (torch.exp2(torch.tensor([li]).float() / 8) * M.step(M.LAM0)).numpy()[0]
    R = reference(th, li, [[t[0].numpy() for t in v] for v in (ys, mus, lss)], st); N = natif.decode(d); tot += int((R != N).sum()); pix += R.size
print("reference numpy sans FMA :", len(G), "fichiers,", pix, "valeurs, ecarts", tot, flush=True)
D = [torch.utils.data] and []
for f in ("kodim05_0.0003", "kodim19_0.001", "kodim01_0.01"):
    d = outil.lire(f); I = {}
    for n in (1, 2, 4, 6): torch.set_num_threads(n); I[n] = C.decode(d).astype(int)
    N = natif.decode(d).astype(int)
    print(f, "torch entre fils :", {f"1-{n}": int((I[1] != I[n]).sum()) for n in (2, 4, 6)}, "| natif contre torch :", {n: int((N != I[n]).sum()) for n in I}, flush=True)
print("FINI")
