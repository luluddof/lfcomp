"""Mesure des codecs image actuels sur Kodak.

Taille = octets réels du fichier complet. Qualité = après vrai décodage en RGB 8 bits.
Usage : python bench/ref_codecs.py [--jobs 14] [--codecs avif444,hevc444] [--images 1,2]
Le script reprend où il s'est arrêté : il ne refait pas les lignes déjà présentes.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # sinon chaque processus réserve trop de mémoire
import argparse
import csv
import io
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from metrics import ms_ssim_rgb, psnr_rgb  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
KODAK = RACINE / "data" / "kodak"
SORTIE = RACINE / "bench" / "results" / "ref_kodak.csv"
CHAMPS = ["image", "codec", "setting", "bytes", "bpp", "psnr", "msssim"]

# --- Couleur : même matrice et même plage dans les deux sens -----------------
COEF = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722)}


def rgb_vers_yuv(rgb, matrice="bt601", bits=10, plein=True):
    """RGB uint8 -> plans Y, U, V entiers, 4:4:4. Calcul en flottant."""
    kr, kb = COEF[matrice]
    r, g, b = [rgb[..., i].astype(np.float64) / 255 for i in range(3)]
    y = kr * r + (1 - kr - kb) * g + kb * b
    u, v = (b - y) / (2 * (1 - kb)), (r - y) / (2 * (1 - kr))
    m, e = 2 ** bits - 1, 2 ** (bits - 8)
    if plein:
        p = [y * m, u * m + 128 * e, v * m + 128 * e]
    else:
        p = [(16 + 219 * y) * e, (128 + 224 * u) * e, (128 + 224 * v) * e]
    return [np.clip(np.rint(x), 0, m).astype(np.uint16 if bits > 8 else np.uint8) for x in p]


def yuv_vers_rgb(plans, matrice="bt601", bits=10, plein=True):
    kr, kb = COEF[matrice]
    y, u, v = [x.astype(np.float64) for x in plans]
    m, e = 2 ** bits - 1, 2 ** (bits - 8)
    if plein:
        y, u, v = y / m, (u - 128 * e) / m, (v - 128 * e) / m
    else:
        y, u, v = (y / e - 16) / 219, (u / e - 128) / 224, (v / e - 128) / 224
    r, b = y + 2 * (1 - kr) * v, y + 2 * (1 - kb) * u
    g = (y - kr * r - kb * b) / (1 - kr - kb)
    return np.clip(np.rint(np.stack([r, g, b], -1) * 255), 0, 255).astype(np.uint8)


# --- Outils ------------------------------------------------------------------
_FF = None


def ffmpeg(args, entree):
    global _FF
    if _FF is None:
        import imageio_ffmpeg
        _FF = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.run([_FF, "-hide_banner", "-loglevel", "error", *args],
                       input=entree, capture_output=True)
    if p.returncode or not p.stdout:
        raise RuntimeError(p.stderr.decode(errors="replace")[-800:])
    return p.stdout


def par_pillow(rgb, fmt, **opts):
    """Encode avec Pillow, puis décode les octets obtenus."""
    if fmt == "AVIF":
        import pillow_avif  # noqa: F401
    if fmt == "JXL":
        import pillow_jxl  # noqa: F401
    f = io.BytesIO()
    Image.fromarray(rgb).save(f, fmt, **opts)
    data = f.getvalue()
    with Image.open(io.BytesIO(data)) as im:
        return data, np.asarray(im.convert("RGB"))


# --- Codecs : chaque fonction rend (octets du fichier, image décodée) ---------
def jpeg(rgb, q, ss):
    return par_pillow(rgb, "JPEG", quality=q, subsampling=ss, optimize=True, progressive=True)


def jpeg_plat(rgb, q, ss, mel=1.0):
    """JPEG avec tables de quantification presque plates (meilleures en PSNR)."""
    pas = 5000 / q if q < 50 else 200 - 2 * q
    r = np.add.outer(np.arange(8), np.arange(8)).ravel() / 14
    t = [int(np.clip(round(pas / 100 * 32 * (1 + mel * x)), 1, 255)) for x in r]
    return par_pillow(rgb, "JPEG", qtables=[t, t], subsampling=ss, optimize=True, progressive=True)


def webp(rgb, q):
    return par_pillow(rgb, "WEBP", quality=q, method=6)


def webp_ff(rgb, q, preset="text", yuv=False):
    """libwebp de ffmpeg : donne accès aux préréglages (sns, filtre)."""
    h, w = rgb.shape[:2]
    if yuv:
        # Moyenne 2x2 linéaire de la chroma ; WebP impose bt601 plage réduite.
        y, u, v = rgb_vers_yuv(rgb, "bt601", 8, False)
        u, v = [np.rint(c.reshape(h // 2, 2, w // 2, 2).mean((1, 3))).astype(np.uint8) for c in (u, v)]
        brut, pix = b"".join(x.tobytes() for x in (y, u, v)), "yuv420p"
    else:
        brut, pix = np.dstack([rgb[..., ::-1], np.full((h, w), 255, np.uint8)]).tobytes(), "bgra"
    data = ffmpeg(["-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-i", "-",
                   "-c:v", "libwebp", "-preset", preset, "-quality", str(q),
                   "-compression_level", "6", "-f", "webp", "pipe:1"], brut)
    with Image.open(io.BytesIO(data)) as im:
        return data, np.asarray(im.convert("RGB"))


def webp_dll(rgb, q, **opts):
    """libwebp en direct : tous les réglages. Décodage par Pillow."""
    import webp_dll as W
    data = W.encode(rgb, q, **opts)
    with Image.open(io.BytesIO(data)) as im:
        return data, np.asarray(im.convert("RGB"))


def avif(rgb, q, ss, speed=0, adv=(("tune", "psnr"), ("sb-size", "64")), **k):
    return par_pillow(rgb, "AVIF", quality=q, subsampling=ss, speed=speed, codec="aom",
                      max_threads=1, autotiling=False, advanced=dict(adv), **k)


def jxl(rgb, q, effort=9, **k):
    return par_pillow(rgb, "JXL", quality=q, effort=effort, use_container=False,
                      num_threads=0, **k)


def hevc(rgb, qp, preset="placebo", bits=10, matrice="bt601", plein=True, cb=0, cr=0, plus=""):
    """Une image intra, flux brut .hevc. Pas de SEI. Pas de WPP (il coûte des octets)."""
    h, w = rgb.shape[:2]
    pix = "yuv444p10le" if bits == 10 else "yuv444p"
    brut = b"".join(p.tobytes() for p in rgb_vers_yuv(rgb, matrice, bits, plein))
    par = f"qp={qp}:keyint=1:info=0:wpp=0:pools=none:frame-threads=1:cbqpoffs={cb}:crqpoffs={cr}:log-level=none"
    data = ffmpeg(["-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-i", "-", "-frames:v", "1",
                   "-c:v", "libx265", "-preset", preset, "-tune", "psnr",
                   "-x265-params", par + (":" + plus if plus else ""), "-f", "hevc", "pipe:1"], brut)
    # -threads 1 : une seule image, pas besoin de plus.
    out = ffmpeg(["-threads", "1", "-f", "hevc", "-i", "-", "-f", "rawvideo", "-pix_fmt", pix, "pipe:1"], data)
    pl = np.frombuffer(out, np.uint16 if bits == 10 else np.uint8).reshape(3, h, w)
    return data, yuv_vers_rgb(pl, matrice, bits, plein)


def avif10(rgb, crf, matrice="bt601", speed=0, plus="tune=psnr:sb-size=64"):
    """AVIF 4:4:4 10 bits avec libaom de ffmpeg (Pillow ne donne que 8 bits)."""
    h, w = rgb.shape[:2]
    import tempfile
    brut = b"".join(p.tobytes() for p in rgb_vers_yuv(rgb, matrice, 10, True))
    mat = {"bt601": "smpte170m", "bt709": "bt709"}[matrice]
    # Mêmes étiquettes en entrée et en sortie : sinon ffmpeg convertit la matrice en silence.
    tags = ["-color_range", "pc", "-colorspace", mat, "-color_primaries", "bt709", "-color_trc", "iec61966-2-1"]
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "x.avif")  # le format avif demande un vrai fichier
        cmd = ["-y", "-f", "rawvideo", "-pix_fmt", "yuv444p10le", *tags, "-s", f"{w}x{h}",
               "-i", "-", "-frames:v", "1", "-c:v", "libaom-av1", "-still-picture", "1",
               "-cpu-used", str(speed), "-crf", str(crf), "-b:v", "0", "-threads", "1", "-row-mt", "0",
               *tags,
               "-aom-params", plus, "-f", "avif", f]
        import imageio_ffmpeg
        p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", *cmd],
                           input=brut, capture_output=True)
        if p.returncode:
            raise RuntimeError(p.stderr.decode(errors="replace")[-800:])
        data = Path(f).read_bytes()
        out = ffmpeg(["-threads", "1", "-c:v", "libaom-av1", "-i", f, "-f", "rawvideo",
                      "-pix_fmt", "yuv444p10le", "pipe:1"], b"")
    pl = np.frombuffer(out, np.uint16).reshape(3, h, w)
    return data, yuv_vers_rgb(pl, matrice, 10, True)


def mesure(rgb, fn, args, kw):
    data, dec = fn(rgb, *args, **kw)
    n = len(data)
    return n, n * 8 / (rgb.shape[0] * rgb.shape[1]), psnr_rgb(rgb, dec), dec


# --- Réglages retenus ---------------------------------------------------------
# Chaque codec : (fonction, qualités du plus petit au plus gros débit, options).
W_PSNR = dict(sns_strength=0, pass_=10, autofilter=1, use_sharp_yuv=1)
Q_JPEG = [1, 5, 8, 12, 17, 23, 30, 40, 50, 60, 70, 78, 84, 89, 93, 96]
Q_WEBP = [0, 1, 3, 6, 10, 16, 24, 34, 45, 56, 67, 77, 83, 88, 92, 95, 97]
Q_JXL = [0, 5, 10, 18, 26, 35, 45, 55, 65, 74, 81, 86, 90, 93, 95, 97]
Q_HEVC = [51, 48, 45, 42, 39, 36, 33, 30, 27, 24, 21, 18, 15, 12]
Q_AVIF = [3, 12, 22, 33, 45, 56, 66, 75, 83, 89, 94]
Q_AV10 = [62, 57, 51, 45, 38, 31, 24, 18, 12, 7, 3]
CODECS = {
    "jpeg420": (jpeg, Q_JPEG, dict(ss="4:2:0")),
    "jpeg444": (jpeg, Q_JPEG, dict(ss="4:4:4")),
    "jpeg420_plat": (jpeg_plat, Q_JPEG, dict(ss="4:2:0")),
    "jpeg444_plat": (jpeg_plat, Q_JPEG, dict(ss="4:4:4")),
    "webp_pillow": (webp, Q_WEBP, {}),
    "webp": (webp_dll, Q_WEBP, W_PSNR),
    "jxl": (jxl, Q_JXL, {}),
    "hevc444": (hevc, Q_HEVC, {}),
    # 8 bits : speed 1 (speed 0 gagne seulement 0,8 % et prend 2,5 fois plus de temps).
    "avif420": (avif, Q_AVIF, dict(ss="4:2:0", speed=1)),
    "avif444": (avif, Q_AVIF, dict(ss="4:4:4", speed=1)),
    # Le plus fort des AVIF : 10 bits, speed 0. C'est la référence conseillée.
    "avif444_10b": (avif10, Q_AV10, {}),
}
BPP_MAX = 2.0  # on garde le premier point au-dessus, puis on arrête


def tache(image, codec, faits):
    """Une courbe complète : une image, un codec. Rend les lignes nouvelles."""
    rgb = np.asarray(Image.open(KODAK / f"{image}.png").convert("RGB"))
    fn, qs, kw = CODECS[codec]
    lignes = []
    for q in qs:
        if str(q) in faits:
            if faits[str(q)] > BPP_MAX:
                break
            continue
        n, bpp, p, dec = mesure(rgb, fn, (q,), kw)
        lignes.append(dict(image=image, codec=codec, setting=q, bytes=n, bpp=f"{bpp:.6f}",
                           psnr=f"{p:.4f}", msssim=f"{ms_ssim_rgb(rgb, dec):.6f}"))
        if bpp > BPP_MAX:
            break
    return lignes


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=6)  # environ 300 Mo de mémoire par processus
    a.add_argument("--codecs", default=",".join(CODECS))
    a.add_argument("--images", default=",".join(str(i) for i in range(1, 25)))
    o = a.parse_args()
    faits = {}
    if SORTIE.exists():
        with open(SORTIE, newline="") as f:
            for l in csv.DictReader(f):
                faits.setdefault((l["image"], l["codec"]), {})[l["setting"]] = float(l["bpp"])
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    neuf = not SORTIE.exists()
    t0, erreurs = time.time(), 0
    with open(SORTIE, "a", newline="") as f, ProcessPoolExecutor(o.jobs) as ex:
        w = csv.DictWriter(f, CHAMPS)
        if neuf:
            w.writeheader()
        fut = {}
        for c in o.codecs.split(","):
            for i in o.images.split(","):
                im = f"kodim{int(i):02d}"
                fut[ex.submit(tache, im, c, faits.get((im, c), {}))] = (im, c)
        for k, x in enumerate(as_completed(fut), 1):
            try:
                w.writerows(x.result())
                f.flush()
            except Exception as e:
                erreurs += 1
                print("ERREUR", fut[x], repr(e)[-400:], flush=True)
            if k % 24 == 0 or k == len(fut):
                print(f"{k}/{len(fut)} courbes, {time.time() - t0:.0f} s", flush=True)
    print(f"Fini. {erreurs} erreur(s).")
    return erreurs


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
