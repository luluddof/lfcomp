"""Mesure LFComp v2.1 : vrais fichiers, decodage dans un autre processus. Reprise possible.

Exemple :
  python bench/run_lfcomp.py --images 1-24 --lams 3e-4 1e-3 3e-3 1e-2 --iters 1000
Autre dossier : --dir data/clic_dev --names v08,v09 --out bench/results/v21_clicdev.csv
Version 2 (anciens reseaux, sans melange) : --pid 1 --no-mix --name lfcomp2_1000 --out ...
Avec le melange, une 2e ligne "_sansmelange" donne la taille des memes latents sans lui.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
import metrics                       # noqa: E402
from lfcomp import codec             # noqa: E402
from lfcomp.train_prior import Guard  # noqa: E402


def protect():
    """Pauses quand la carte graphique chauffe ou quand le PC est sur batterie. Ne change pas les fichiers."""
    guard, loss, last = Guard(), codec.Trainer.loss, [time.monotonic()]

    def f(self, *a, **k):
        guard(min(0.5, time.monotonic() - last[0]))
        last[0] = time.monotonic()
        return loss(self, *a, **k)
    codec.Trainer.loss = f


def parse_images(s):
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="1-24")
    ap.add_argument("--lams", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3, 1e-2])
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--pid", type=int, default=2, help="numero des reseaux livres")
    ap.add_argument("--no-mix", action="store_true", help="sans melange adaptatif (format version 2)")
    ap.add_argument("--dir", default="data/kodak")
    ap.add_argument("--names", help="noms des images, au lieu de --images")
    ap.add_argument("--name", help="nom du codec dans le CSV")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results", "lfcomp21_kodak.csv"))
    a = ap.parse_args()
    torch.set_num_threads(4)
    protect()
    name = a.name or f"lfcomp21_{a.iters}"
    files = os.path.join(ROOT, "bench", "results", "lfc", name)
    os.makedirs(files, exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out, newline="") as fh:
            done = {(r["image"], r["codec"], float(r["setting"])) for r in csv.DictReader(fh)}
    else:
        with open(a.out, "w", newline="") as fh:
            fh.write("image,codec,setting,bytes,bpp,psnr,msssim\n")
    names = a.names.split(",") if a.names else [f"kodim{n:02d}" for n in parse_images(a.images)]
    for img in names:
        src = np.array(Image.open(os.path.join(ROOT, a.dir, img + ".png")).convert("RGB"))
        assert img + ".png" not in {os.path.basename(p) for p in codec.prior_images(a.pid)}
        for lam in a.lams:
            if (img, name, lam) in done:
                continue
            t = time.time()
            tr = codec.Trainer(src, lam, a.pid).fit(a.iters)
            data = tr.encode(mix=not a.no_mix)
            te = time.time() - t
            base = os.path.join(files, f"{img}_{lam:g}")
            with open(base + ".lfc", "wb") as fh:
                fh.write(data)
            t = time.time()
            subprocess.run([sys.executable, "-m", "lfcomp", "decode", base + ".lfc", base + ".png"],
                           cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            td = time.time() - t
            dec = np.array(Image.open(base + ".png"))
            os.remove(base + ".png")
            size = os.path.getsize(base + ".lfc")
            p, m = metrics.psnr_rgb(src, dec), metrics.ms_ssim_rgb(src, dec)
            bpp = size * 8 / src.shape[0] / src.shape[1]
            with open(a.out, "a", newline="") as fh:
                rows = [(name, size)] + ([] if a.no_mix else [(name + "_sansmelange", tr.info["sans_melange"])])
                for nm, sz in rows:
                    csv.writer(fh).writerow([img, nm, f"{lam:g}", sz, f"{sz * 8 / src.shape[0] / src.shape[1]:.6f}",
                                             f"{p:.4f}", f"{m:.6f}"])
            print(f"{img} lam {lam:g} {size} octets {bpp:.4f} bpp {p:.2f} dB "
                  f"codage {te:.0f}s decodage {td:.1f}s (processus complet)", flush=True)


if __name__ == "__main__":
    main()
