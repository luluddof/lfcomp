"""Mode oeil : juge les fichiers de cree.py avec les 4 mesures de bench/oeil.py, puis calcule les BD-rate.

Negatif = plus petit a qualite egale. MS-SSIM sert de cout : elle ne juge pas le mode oeil, elle est seulement donnee.
"""
import csv
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, ROOT + "/bench"]
import metrics                      # noqa: E402
import oeil                         # noqa: E402
from lfcomp import fonction         # noqa: E402

CLES = ("psnr", "msssim", "vmafneg", "xpsnr")
SORTIE = ROOT + "/recherche/v3_oeil/oeil.csv"


def juge(f):
    p, lam, b = os.path.basename(f)[:-4].split("_")
    with open(f, "rb") as fh:
        d = fh.read()
    src = np.array(Image.open(f"{ROOT}/data/clic_dev/{p}.png").convert("RGB"))
    m = oeil.mesures(src, fonction.decode(d))
    return [p, float(lam), float(b), len(d), len(d) * 8 / src.shape[0] / src.shape[1]] + [m[k] for k in CLES]


def bd(ref, test, k):
    f = (lambda v: -10 * np.log10(1 - v)) if k == "msssim" else (lambda v: v)
    return metrics.bd_rate([r["bpp"] for r in ref], [f(r[k]) for r in ref],
                           [r["bpp"] for r in test], [f(r[k]) for r in test])[0]


def main():
    lignes = {}
    if os.path.exists(SORTIE):
        with open(SORTIE, newline="") as fh:
            lignes = {(r["photo"], float(r["lam"]), float(r["beta"])): r for r in csv.DictReader(fh)}
    nom = ["photo", "lam", "beta", "bytes", "bpp"] + list(CLES)
    neufs = []
    for f in glob.glob(ROOT + "/data/runs/v3_oeil/*.lfc"):
        p, lam, b = os.path.basename(f)[:-4].split("_")
        r = lignes.get((p, float(lam), float(b)))
        if r is None or int(r["bytes"]) != os.path.getsize(f):
            neufs.append(f)
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(juge, neufs):
            lignes[r[0], r[1], r[2]] = dict(zip(nom, r))
    R = [{k: (v if k == "photo" else float(v)) for k, v in r.items()} for _, r in sorted(lignes.items())]
    with open(SORTIE, "w", newline="") as fh:
        w = csv.DictWriter(fh, nom)
        w.writeheader()
        w.writerows({**r, "bytes": int(r["bytes"])} for r in R)
    refs = {}
    with open(ROOT + "/bench/results/oeil_ref_clicdev.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            refs.setdefault((r["codec"], r["image"]), []).append({k: float(r[k]) for k in ("bpp",) + CLES})
    photos, betas = sorted({r["photo"] for r in R}), sorted({r["beta"] for r in R})
    C = {(p, b): [r for r in R if r["photo"] == p and r["beta"] == b] for p in photos for b in betas}
    n = max(len(c) for c in C.values())
    bons = [p for p in photos if all(len(C[p, b]) in (0, n) for b in betas) and len(C[p, 0.0]) == n]
    print(len(R), "fichiers ; photos completes :", bons)
    for nom_ref in ["beta 0"] + sorted({c for c, _ in refs}):
        print(f"\nBD-rate contre {nom_ref} (moyenne, erreur type, photos gagnees)")
        for b in betas:
            t = f"  beta {b:<6g}"
            for k in CLES:
                v = [bd(C[p, 0.0] if nom_ref == "beta 0" else refs[nom_ref, p], C[p, b], k) for p in bons if C[p, b]]
                v = np.array([x for x in v if x is not None])
                if len(v) > 1:
                    t += f"  {k} {v.mean():+6.1f} ({v.std(ddof=1) / len(v) ** .5:.1f}) {(v < 0).sum()}/{len(v)}"
            print(t)
    print("\nA lambda egal, contre beta 0 : taille %, PSNR dB, VMAF-neg, XPSNR dB")
    for b in betas[1:]:
        for lam in sorted({r["lam"] for r in R}):
            v = []
            for p in bons:
                x, y = [[r for r in C[p, q] if r["lam"] == lam] for q in (0.0, b)]
                if x and y:
                    x, y = x[0], y[0]
                    v.append([100 * (y["bpp"] / x["bpp"] - 1)] + [y[k] - x[k] for k in ("psnr", "vmafneg", "xpsnr")])
            if v:
                print(f"  beta {b:<6g} lam {lam:<7g} " + " ".join(f"{q:+7.2f}" for q in np.mean(v, 0)))


if __name__ == "__main__":
    main()
