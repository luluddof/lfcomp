"""Fabrique tests/data (fichier v2 et image attendue) avec l'ANCIEN code d'archive_v2, sur CPU.

A lancer depuis la racine : python tests/make_v2_sample.py
L'image est calculee par le programme : aucune photo.
"""
import contextlib
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "archive_v2"))
from lfcomp import codec as C  # noqa: E402

assert "archive_v2" in C.__file__ and C.MAGIC == 0xC6 and not hasattr(C, "MAGIC_MIX")
r = np.random.default_rng(0)
y, x = np.mgrid[0:75, 0:101].astype(float)
a = np.stack([90 + x * .7, 60 + y, 128 + 70 * np.sin(x / 9 + y / 23)], -1)     # degrade et ondes
a[15:45, 10:40] = (200, 60, 50)                                                 # bords nets
a[(x - 72) ** 2 + (y - 32) ** 2 < 300] = (40, 90, 190)
a[52:] += 45 * np.sin((x + 2 * y)[52:, :, None] / 2.2)                          # texture orientee
im = (a + r.normal(0, 3, a.shape)).clip(0, 255).astype(np.uint8)
torch.set_num_threads(4)
torch.autocast = lambda *a, **k: contextlib.nullcontext()       # float32 : bfloat16 est tres lent sur CPU
tr = C.Trainer(im, 1e-3, device="cpu").fit(40)
data = tr.encode()
d = os.path.join(ROOT, "tests", "data")
os.makedirs(d, exist_ok=True)
with open(os.path.join(d, "v2.lfc"), "wb") as fh:
    fh.write(data)
out = C.decode(data)
Image.fromarray(out).save(os.path.join(d, "v2.png"))
print(tr.info["groupes"], "groupes de poids,", len(data), "octets, erreur", round(float(((out.astype(float) - im) ** 2).mean() ** .5), 2), C.__file__)
