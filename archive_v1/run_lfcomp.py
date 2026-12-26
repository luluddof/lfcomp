"""Mesure lfcomp : vrais fichiers, decodage dans un autre processus. Reprise possible.

Exemple :
  python bench/run_lfcomp.py --images 1-24 --lams 3e-4 1e-3 3e-3 1e-2 --iters 5000 --prior cv
--prior : none = sans a priori ; cv = validation croisee (l'image n'a jamais servi
a apprendre l'a priori qui la code).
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
    ap.add_argument("--prior", choices=["none", "cv"], default="cv")
    ap.add_argument("--name", help="nom du codec dans le CSV")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results", "lfcomp_kodak.csv"))
    a = ap.parse_args()
    torch.set_num_threads(4)
    name = a.name or f"lfcomp_{a.prior}_{a.iters}"
    files = os.path.join(ROOT, "bench", "results", "lfc", name)
    os.makedirs(files, exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out, newline="") as fh:
            done = {(r["image"], r["codec"], float(r["setting"])) for r in csv.DictReader(fh)}
    else:
        with open(a.out, "w", newline="") as fh:
            fh.write("image,codec,setting,bytes,bpp,psnr,msssim\n")
    for n in parse_images(a.images):
        img = f"kodim{n:02d}"
        src = np.array(Image.open(os.path.join(ROOT, "data", "kodak", img + ".png")).convert("RGB"))
        for lam in a.lams:
            if (img, name, lam) in done:
                continue
            pid = codec.nearest_prior(lam, exclude=img + ".png") if a.prior == "cv" else 0
            if a.prior == "cv":
                assert img + ".png" not in codec.prior_images(pid)
            t = time.time()
            data = codec.encode(src, lam, a.iters, pid)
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
                csv.writer(fh).writerow([img, name, f"{lam:g}", size, f"{bpp:.6f}", f"{p:.4f}", f"{m:.6f}"])
            print(f"{img} lam {lam:g} prior {pid} {size} octets {bpp:.4f} bpp {p:.2f} dB "
                  f"codage {te:.0f}s decodage {td:.1f}s (processus complet)", flush=True)


if __name__ == "__main__":
    main()
