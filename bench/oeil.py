"""Mesures plus proches de l'oeil (VMAF-neg, XPSNR) et références AVIF tune=iq et tune=psnr.

    from oeil import mesures
    mesures(src, dec)   # uint8 HxWx3 -> {"psnr", "msssim", "vmafneg", "xpsnr"}

    python bench/oeil.py refs  [--jobs 6] [--images t00,t01] [--codecs avif444_10b_iq]
    python bench/oeil.py bilan           # BD-rate de tune=iq contre tune=psnr

`refs` reprend où il s'est arrêté. Ne pas lancer deux `refs` en même temps.
Il faut un ffmpeg récent (essai fait avec 9.1) dans le PATH, ou son chemin dans LFCOMP_FFMPEG.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from metrics import bd_rate, ms_ssim_rgb, psnr_rgb  # noqa: E402
from ref_codecs import BPP_MAX, rgb_vers_yuv, yuv_vers_rgb  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
PHOTOS = RACINE / "data" / "clic_dev"
SORTIE = RACINE / "bench" / "results" / "oeil_ref_clicdev.csv"
MESURES = ["psnr", "msssim", "vmafneg", "xpsnr"]
CHAMPS = ["image", "codec", "setting", "bytes", "bpp", *MESURES]


# --- ffmpeg -------------------------------------------------------------------
def programme():
    return os.environ.get("LFCOMP_FFMPEG") or shutil.which("ffmpeg")


def lance(args, dossier=None):
    """Lance ffmpeg et rend son journal. Tout passe par des fichiers : les tubes se bloquaient."""
    exe = programme()
    if not exe:
        raise RuntimeError("ffmpeg absent : le mettre dans le PATH ou dans LFCOMP_FFMPEG")
    with tempfile.TemporaryFile() as j:
        r = subprocess.run([exe, "-hide_banner", "-nostdin", "-nostats", *args], cwd=dossier,
                           stdin=subprocess.DEVNULL, stdout=j, stderr=subprocess.STDOUT, timeout=900)
        j.seek(0)
        t = j.read().decode(errors="replace")
    if r.returncode:
        raise RuntimeError(t[-800:])
    return t


@lru_cache(None)
def disponible():
    """Vrai si ffmpeg est là, avec les filtres libvmaf et xpsnr."""
    try:
        return {"libvmaf", "xpsnr"} <= set(re.findall(r"^\s*\S+\s+(\w+)\s", lance(["-filters"]), re.M))
    except (RuntimeError, OSError):
        return False


# --- Mesures ------------------------------------------------------------------
def mesures(src, dec):
    """Quatre notes : plus haut = meilleur. src : image d'origine. dec : image testée.

    psnr et msssim : calcul du projet, en RGB. msssim est entre 0 et 1.
    vmafneg : de 0 à 97,4 environ (deux images identiques ne donnent pas 100).
    xpsnr : (6Y + U + V) / 8 en dB ; inf si une des trois composantes est identique.
    ffmpeg reçoit du YUV 4:4:4 8 bits, BT.601, plage réduite (16-235). Nous faisons la
    conversion nous-mêmes, la même pour les deux images : ffmpeg ne change pas les couleurs.
    """
    if not (src.shape == dec.shape and src.ndim == 3 and src.shape[2] == 3
            and src.dtype == dec.dtype == np.uint8):
        raise ValueError("il faut deux images uint8 HxWx3 de même taille")
    h, w = src.shape[:2]
    with tempfile.TemporaryDirectory() as d:
        entrees = []
        # Ordre imposé par ffmpeg : image testée en 0, référence en 1.
        for nom, im in (("test", dec), ("ref", src)):
            f = Path(d, nom + ".yuv")
            f.write_bytes(b"".join(p.tobytes() for p in rgb_vers_yuv(im, "bt601", 8, False)))
            entrees += ["-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", f"{w}x{h}", "-i", str(f)]
        # Les notes vont dans deux fichiers. Dans le journal, d'autres messages peuvent s'y mêler.
        # Noms relatifs : le « : » d'un chemin Windows gêne la syntaxe des filtres.
        lance([*entrees, "-filter_complex_threads", "1", "-filter_complex",
               "[0]split[t1][t2];[1]split[r1][r2];"
               "[t1][r1]libvmaf=model=version=vmaf_v0.6.1neg:n_threads=1:log_fmt=json:log_path=vmaf.json[a];"
               "[t2][r2]xpsnr=stats_file=xpsnr.txt[b]",
               "-map", "[a]", "-f", "null", "-", "-map", "[b]", "-f", "null", "-"], d)
        v = json.loads(Path(d, "vmaf.json").read_text())["pooled_metrics"]["vmaf"]["mean"]
        t = Path(d, "xpsnr.txt").read_text()
    x = re.search(r"XPSNR y: *(\S+) +XPSNR u: *(\S+) +XPSNR v: *(\S+)", t)
    if not x:
        raise RuntimeError("note XPSNR illisible : " + t[:300])
    y, u, z = map(float, x.groups())
    return dict(psnr=psnr_rgb(src, dec), msssim=ms_ssim_rgb(src, dec),
                vmafneg=float(v), xpsnr=(6 * y + u + z) / 8)


# --- Références AVIF ----------------------------------------------------------
def avif(rgb, crf, tune, usage="allintra", speed=0):
    """AVIF 4:4:4 10 bits avec libaom de ffmpeg. Rend (octets du fichier entier, image décodée)."""
    h, w = rgb.shape[:2]
    brut = ["-f", "rawvideo", "-pix_fmt", "yuv444p10le"]
    # Mêmes étiquettes en entrée et en sortie : sinon ffmpeg convertit la matrice en silence.
    tags = ["-color_range", "pc", "-colorspace", "smpte170m",
            "-color_primaries", "bt709", "-color_trc", "iec61966-2-1"]
    with tempfile.TemporaryDirectory() as d:
        yi, f, yo = (Path(d, n) for n in ("i.yuv", "x.avif", "o.yuv"))
        yi.write_bytes(b"".join(p.tobytes() for p in rgb_vers_yuv(rgb, "bt601", 10, True)))
        lance(["-loglevel", "error", *brut, *tags, "-s", f"{w}x{h}", "-i", str(yi), "-frames:v", "1",
               "-c:v", "libaom-av1", "-still-picture", "1", "-usage", usage, "-cpu-used", str(speed),
               "-crf", str(crf), "-b:v", "0", "-threads", "1", "-row-mt", "0", *tags,
               "-aom-params", f"tune={tune}:sb-size=64", "-f", "avif", str(f)])
        lance(["-loglevel", "error", "-threads", "1", "-i", str(f), *brut, str(yo)])
        plans = np.fromfile(yo, np.uint16).reshape(3, h, w)
        return f.read_bytes(), yuv_vers_rgb(plans, "bt601", 10, True)


# Mêmes qualités que ref_clicdev.csv, avec 6 et 3 en plus pour atteindre 2 bpp.
QUALITES = [62, 58, 52, 46, 40, 34, 28, 22, 16, 10, 6, 3]
# Chaque réglage a son mode : "good" donne des fichiers 2 à 5 % plus petits que "allintra"
# à PSNR égal avec tune=psnr (mesuré sur t00, t03, t05). "allintra" est le mode prévu pour tune=iq.
CODECS = {
    "avif444_10b_psnr": dict(tune="psnr", usage="good"),
    "avif444_10b_iq": dict(tune="iq", usage="allintra"),
}


def lire(fichier=SORTIE):
    """(image, codec, réglage) -> ligne du CSV. Une ligne incomplète est ignorée, donc refaite."""
    if not Path(fichier).exists():
        return {}
    with open(fichier, newline="", encoding="utf-8") as f:
        return {(l["image"], l["codec"], int(l["setting"])): l for l in csv.DictReader(f)
                if all(l.get(c) for c in CHAMPS)}


def ecrire(lignes, fichier=SORTIE):
    """Réécrit tout le fichier, trié, en une fois : un arrêt brutal ne l'abîme pas."""
    prov = Path(str(fichier) + ".tmp")
    with open(prov, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, CHAMPS, lineterminator="\n")
        w.writeheader()
        w.writerows(lignes[k] for k in sorted(lignes, key=lambda k: (k[0], k[1], -k[2])))
    os.replace(prov, fichier)


def ligne(image, codec, q):
    """Une ligne du CSV, calculée à partir de la photo."""
    rgb = np.asarray(Image.open(PHOTOS / f"{image}.png").convert("RGB"))
    data, dec = avif(rgb, q, **CODECS[codec])
    m = mesures(rgb, dec)
    return dict(image=image, codec=codec, setting=q, bytes=len(data),
                bpp=f"{len(data) * 8 / (rgb.shape[0] * rgb.shape[1]):.6f}",
                psnr=f"{m['psnr']:.4f}", msssim=f"{m['msssim']:.6f}",
                vmafneg=f"{m['vmafneg']:.4f}", xpsnr=f"{m['xpsnr']:.4f}")


def references(images, codecs, jobs):
    faits = lire()
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    t0, erreurs = time.time(), 0

    def courbe(im, c):
        """Du plus petit au plus gros débit. S'arrête après le premier point au-dessus de BPP_MAX."""
        for q in QUALITES:
            l = faits.get((im, c, q)) or ligne(im, c, q)
            yield (im, c, q), l
            if float(l["bpp"]) > BPP_MAX:
                return

    # Un fil par courbe : le calcul lourd est dans ffmpeg, qui utilise un seul fil.
    with ThreadPoolExecutor(jobs) as ex:
        gen = {(im, c): courbe(im, c) for im in images for c in codecs}
        fut = {ex.submit(next, g, None): k for k, g in gen.items()}
        while fut:
            f = next(as_completed(fut))
            k = fut.pop(f)
            try:
                r = f.result()
            except Exception as e:
                erreurs += 1
                print("ERREUR", k, repr(e)[-400:], flush=True)
                continue
            if r is None:
                print(f"{k[0]} {k[1]} : courbe finie, {time.time() - t0:.0f} s", flush=True)
                continue
            if r[0] not in faits:
                faits[r[0]] = r[1]
                ecrire(faits)
            fut[ex.submit(next, gen[k], None)] = k
    print(f"Fini. {len(faits)} lignes, {erreurs} erreur(s).")
    return erreurs


def bilan(ref="avif444_10b_psnr", test="avif444_10b_iq"):
    """BD-rate par mesure et par image. Négatif = le codec testé est plus petit. MS-SSIM en dB."""
    d = {}
    for (im, c, _), l in lire().items():
        for k in MESURES:
            v = float(l[k])
            x, y = d.setdefault((im, c, k), ([], []))
            x.append(float(l["bpp"]))
            y.append(-10 * np.log10(max(1 - v, 1e-10)) if k == "msssim" else v)
    images = sorted({k[0] for k in d if k[1] == test} & {k[0] for k in d if k[1] == ref})
    print(f"BD-rate de {test} contre {ref}")
    print("image " + "".join(f"{k:>10s}" for k in MESURES))
    bd = np.array([[np.nan if (b := bd_rate(*d[im, ref, k], *d[im, test, k])[0]) is None else b
                    for k in MESURES] for im in images])
    for im, b in zip(images, bd):
        print(f"{im:6s}" + "".join(f"{x:+9.2f}%" for x in b))
    print("moy.  " + "".join(f"{x:+9.2f}%" for x in bd.mean(0)))
    print("err.  " + "".join(f"{x:9.2f} " for x in bd.std(0, ddof=1) / len(bd) ** 0.5))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("action", choices=["refs", "bilan"])
    a.add_argument("--jobs", type=int, default=6)
    a.add_argument("--images", default=",".join(f"t{i:02d}" for i in range(8)))
    a.add_argument("--codecs", default=",".join(CODECS))
    o = a.parse_args()
    if o.action == "bilan":
        return bilan()
    if not disponible():
        sys.exit("Il faut un ffmpeg avec les filtres libvmaf et xpsnr.")
    return 1 if references(o.images.split(","), o.codecs.split(","), o.jobs) else 0


if __name__ == "__main__":
    sys.exit(main())
