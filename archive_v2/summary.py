"""Résumé des résultats : BD-rate moyen et PSNR moyen à débit fixe.

Usage : python bench/summary.py [--ref avif444] [--metric psnr|msssim] [--par-image CODEC]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).parent))
from metrics import bd_rate, courbe_propre  # noqa: E402

RESULTATS = Path(__file__).parent / "results"
DEBITS = [0.1, 0.2, 0.4, 0.8]


def lire(metric):
    """codec -> image -> (débits, qualités)."""
    d = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for f in sorted(f for f in RESULTATS.glob("*.csv") if "clicdev" not in f.name):  # Kodak seulement
        with open(f, newline="", encoding="utf-8") as h:
            lecteur = csv.DictReader(h)
            if not {"image", "codec", "bpp", "psnr"} <= set(lecteur.fieldnames or ()):
                continue  # autre format
            for l in lecteur:
                q = float(l[metric] or "nan")
                if metric == "msssim":
                    q = -10 * np.log10(max(1 - q, 1e-10))  # MS-SSIM en dB
                x, y = d[l["codec"]][Path(l["image"]).stem]
                x.append(float(l["bpp"]))
                y.append(q)
    return d


def psnr_a(points, debit):
    """Qualité interpolée à un débit (axe log). NaN hors de la courbe : pas d'extrapolation."""
    r, q = courbe_propre(*points)
    if len(r) < 2 or not r[0] <= debit <= r[-1]:
        return float("nan")
    return float(PchipInterpolator(np.log(r), q)(np.log(debit)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ref", default="avif444")
    a.add_argument("--metric", choices=["psnr", "msssim"], default="psnr")
    a.add_argument("--par-image", metavar="CODEC")
    o = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    d = lire(o.metric)
    if o.ref not in d:
        sys.exit(f"Référence inconnue : {o.ref}. Choix : {', '.join(sorted(d))}")
    ref = d[o.ref]
    lignes = []
    for codec, im in d.items():
        bd = [bd_rate(*ref[i], *im[i]) for i in sorted(im) if i in ref]
        ok = [(b, z) for b, z in bd if b is not None]
        m = np.mean([b for b, _ in ok]) if ok else float("nan")
        lo, hi = np.mean([z for _, z in ok], axis=0) if ok else (float("nan"),) * 2
        qs = []
        for r in DEBITS:
            v = np.array([psnr_a(p, r) for p in im.values()])
            v = v[np.isfinite(v)]
            qs.append((v.mean() if len(v) else float("nan"), len(v)))
        lignes.append((m, codec, len(ok), len(im), lo, hi, qs))
    lignes.sort(key=lambda l: (np.isnan(l[0]), l[0]))
    print(f"Mesure : {o.metric}{' (en dB)' if o.metric == 'msssim' else ''}. Référence : {o.ref}. "
          "BD-rate négatif = plus petit que la référence.")
    print("n = images avec un intervalle commun. (k) = images dont la courbe couvre ce débit,\n"
          "montré seulement si k est plus petit que le nombre d'images : la moyenne n'est alors pas comparable.\n")
    print(f"{'codec':16s}{'BD-rate':>10s}{'n':>7s}{'intervalle moyen':>19s}" +
          "".join(f"{f'{r} bpp':>14s}" for r in DEBITS))
    for m, c, n, t, lo, hi, qs in lignes:
        print(f"{c:16s}{m:+9.2f}%{f'{n}/{t}':>7s}{f'{lo:.1f} - {hi:.1f}':>19s}" +
              "".join(f"{q:8.2f}{f' ({k})' if k < t else '':6s}" for q, k in qs))
    if o.par_image:
        print(f"\nBD-rate par image de {o.par_image} contre {o.ref} :")
        for i in sorted(d[o.par_image]):
            b, z = bd_rate(*ref[i], *d[o.par_image][i]) if i in ref else (None, None)
            print(f"  {i} : " + ("pas d'intervalle commun" if b is None else f"{b:+7.2f} %  ({z[0]:.1f} - {z[1]:.1f})"))


if __name__ == "__main__":
    main()
