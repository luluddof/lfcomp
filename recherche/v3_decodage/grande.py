"""Images plus grandes. grande.py w h code : image fabriquee, codee par le codeur d'origine sans reglage, puis comparee.
grande.py w h hasard : corps au hasard (format v2), natif seul a 6, 3 et 1 fils."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import outil, natif, sys, struct, time, zlib, ctypes, contextlib, numpy as np
class M(ctypes.Structure): _fields_ = [("l", ctypes.c_ulong), ("p", ctypes.c_ulong)] + [(c, ctypes.c_ulonglong) for c in "abcdefg"]
def libre(): m = M(l=64); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.b >> 20
w, h, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
bes = natif.dll().lfc_memoire(struct.pack("<BBbHHH", 0xC7, 2, 0, w, h, 60) + b"\0" * 8, 17, 6) >> 20
print(w, h, "memoire libre", libre(), "Mo ; besoin natif au plus", bes, "Mo", flush=True)
if libre() < (w * h * 2000 >> 20 if mode == "code" else bes) + 400: sys.exit("trop peu de memoire : essai non fait")
def natifs(d, tr):
    S = {}
    for f in (6, 3, 1):
        t = time.perf_counter(); r, q = natif.decode(d, f, trace=tr, brut=True); t = time.perf_counter() - t
        assert r in (0, 2), (r, natif.ERR.get(r)); S[f] = (zlib.crc32((q[0] if tr else q).tobytes()), round(t, 2))
    print("code", r, "image et secondes par fils", S, "IDENTIQUES" if len({v[0] for v in S.values()}) == 1 else "DIFFERENTES", flush=True); return q
if mode == "hasard":
    natifs(struct.pack("<BBbHHH", 0xC6, 2, 0, w, h, 60) + b"\0\0\0" + b"\xff\xff\xff\x7f" + np.random.default_rng(5).bytes(w * h // 4 * 4), False)
else:
    import torch; from lfcomp import codec as C; torch.set_num_threads(6); torch.autocast = lambda *a, **k: contextlib.nullcontext()
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); r = np.random.default_rng(2)
    a = np.stack([128 + 90 * np.sin(x / 40 + y / 90), 90 + 60 * np.cos(x * y / 9000), 128 + 70 * np.sin(x / 5 + y / 9)], -1) + r.normal(0, 6, (h, w, 3)) * (x[..., None] > w / 2)
    T = C.Trainer(a.clip(0, 255).astype(np.uint8), 1e-3, 2, device="cpu"); del a, x, y; T.y = [torch.round(q).detach() for q in T.ys()]; T.hp["tune"] = False
    d = T.encode(True); del T; print("fichier", len(d), hex(d[0]), "memoire libre", libre(), flush=True)
    q = natifs(d, True); t = time.perf_counter(); _, th, ys, mus, lss, li = C.parse(d); t = time.perf_counter() - t
    e = [int((a.astype(np.float64) != np.concatenate([v[k][0].numpy().ravel() for k in range(7)])).sum()) for a, v in zip((q[1], q[2] / 32, q[3] / 8 - 5), (ys, mus, lss))]
    print("ecarts latents, mu, echelles contre l'original :", e, "sur", q[1].size, "| parse d'origine", round(t, 1), "s", flush=True)
print("FINI")
