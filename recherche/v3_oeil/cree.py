"""Mode oeil : cree les fichiers .lfc de l'essai. Reprise possible. Le jugement est fait a part, par juge.py.

python recherche/v3_oeil/cree.py --photos t00 t02 --betas 0 0.01
"""
import argparse
import os
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lfcomp import codec                    # noqa: E402
from lfcomp.train_prior import Guard        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--photos", nargs="+", required=True)
ap.add_argument("--betas", type=float, nargs="+", default=[0, 0.003, 0.01, 0.03])
ap.add_argument("--lams", type=float, nargs="+", default=[1e-3, 1e-2, 3e-3, 3e-4])
ap.add_argument("--iters", type=int, default=1000)
a = ap.parse_args()
codec.Trainer.pause = Guard()
for p in a.photos:
    im = np.array(Image.open(f"{ROOT}/data/clic_dev/{p}.png").convert("RGB"))
    for lam in a.lams:
        for b in a.betas:
            f = f"{ROOT}/data/runs/v3_oeil/{p}_{lam:g}_{b:g}.lfc"
            if os.path.exists(f):
                continue
            t = time.time()
            tr = codec.Trainer(im, lam, oeil=b).fit(a.iters)
            d = tr.encode()
            with open(f + ".tmp", "wb") as fh:
                fh.write(d)
            os.replace(f + ".tmp", f)
            print(p, f"lam {lam:g} beta {b:g} {len(d)} octets c {tr.cout.c if tr.cout else 1:.3f} "
                  f"{time.time() - t:.0f}s", flush=True)
