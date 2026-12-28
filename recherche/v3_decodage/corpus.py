"""Fabrique des fichiers d'essai avec le codeur d'origine sur processeur : tres petites images, cotes impairs, d1/d2, avec et sans melange,
lambda extremes, bruit. Ajoute de vrais fichiers v2. Garde aussi les resultats du decodeur d'origine (torch, 6 fils)."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import outil, sys, glob, contextlib, time, shutil
import numpy as np, torch
from lfcomp import codec as C
torch.set_num_threads(6); torch.autocast = lambda *a, **k: contextlib.nullcontext()
os.makedirs(outil.TMP, exist_ok=True)
def ref(nom, d):
    q = os.path.join(outil.TMP, nom)
    cfg, th, ys, mus, lss, li = C.parse(d)
    np.savez(q + ".npz", im=C.decode(d), **{f"{n}{k}": v[k][0].numpy() for n, v in (("y", ys), ("m", mus), ("s", lss)) for k in range(7)})
    with open(q + ".lfc", "wb") as f: f.write(d)
r = np.random.default_rng(1)
def img(h, w, bruit):
    y, x = np.mgrid[0:h, 0:w].astype(float)
    a = np.stack([90 + x * .9, 60 + y, 128 + 70 * np.sin(x / 5 + y / 9)], -1) + r.normal(0, 3, (h, w, 3))
    return (r.integers(0, 256, (h, w, 3)) if bruit else a.clip(0, 255)).astype(np.uint8)
cas = [(1, 1, 1e-3), (1, 9, 1e-3), (9, 1, 1e-3), (7, 5, 1e-3), (2, 2, 1e-2), (3, 200, 1e-3), (200, 3, 3e-4), (33, 65, 1e-3), (65, 33, 1e-2), (127, 129, 3e-4), (64, 64, 1e-3)]
t0 = time.time()
for h, w, lam in cas:
    for pid in (2, 1):
        T = C.Trainer(img(h, w, False), lam, pid, device="cpu").fit(4)
        for mix in (True, False):
            d = T.encode(mix)
            # garder les deux formats, meme si l'encodeur choisit le plus petit
            nom = f"p{pid}_{h}x{w}_{'mel' if d[0] == 0xC7 else 'lap'}"
            if mix and d[0] == 0xC6: d = C.recode(d); nom = f"p{pid}_{h}x{w}_mel"
            ref(nom, d)
    print(h, w, len(d), f"{time.time()-t0:.0f} s", flush=True)
for nom, h, w, lam, b in (("bruit_fin", 61, 67, 1e-6, True), ("bruit_moyen", 61, 67, 1e-4, True), ("fin", 61, 67, 1e-6, False), ("grossier", 61, 67, 1.0, False)):
    d = C.Trainer(img(h, w, b), lam, 2, device="cpu").fit(4).encode(True); ref("x_" + nom, d if d[0] == 0xC7 else C.recode(d)); ref("x_" + nom + "_lap", d) if d[0] == 0xC6 else 0
    print(nom, len(d), "amax", int.from_bytes(d[7:9], "little"), hex(d[0]), flush=True)
ref("v2_tests", open(os.path.join(outil.RAC, "tests", "data", "v2.lfc"), "rb").read())
n = 0
for q in sorted(glob.glob(os.path.join(outil.RAC, "bench", "results", "lfc", "lfcomp2_1000", "*.lfc")))[::13]:
    d = open(q, "rb").read(); n += 1
    if n < 5: ref("v2r_" + os.path.basename(q)[:-4], d); print(q[-20:], hex(d[0]), "d", d[1], flush=True)
print("FINI", time.time() - t0)
