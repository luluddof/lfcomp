"""Outils communs du diagnostic v2 contre AVIF. CPU, 3 fils, rien n'est ecrit hors de ce dossier."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "2"
sys.dont_write_bytecode = True
import ctypes
_k = ctypes.windll.kernel32; _k.GetCurrentProcess.restype = ctypes.c_void_p
_k.SetPriorityClass(ctypes.c_void_p(_k.GetCurrentProcess()), 0x4000)   # BelowNormal ; ffmpeg en herite
ICI = os.path.dirname(os.path.abspath(__file__))
RAC = os.path.dirname(os.path.dirname(ICI))
os.environ["NUMBA_CACHE_DIR"] = os.path.join(ICI, "numba")
sys.path[:0] = [os.path.join(RAC, "archive_v2"), os.path.join(RAC, "bench")]
import csv
import numpy as np
from PIL import Image

IMS = [f"v{i:02d}" for i in range(8, 14)]
LAMS = ["0.0003", "0.001", "0.003", "0.01"]
CACHE = os.path.join(ICI, "cache")
# axes de couleur orthonormes : l'erreur RVB = somme des erreurs sur les 3 axes
AX = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]]) / np.sqrt([[3], [2], [6]])


def orig(im):
    assert im in IMS
    return np.asarray(Image.open(os.path.join(RAC, "data", "clic_dev", im + ".png")).convert("RGB"))


def v2(im, lam):
    return np.load(os.path.join(CACHE, f"v2_{im}_{lam}.npz"))


def ref(im):
    with open(os.path.join(RAC, "bench/results/ref_clicdev.csv")) as f:
        r = [(int(l["setting"]), int(l["bytes"]), float(l["psnr"])) for l in csv.DictReader(f)
             if l["image"] == im and l["codec"] == "avif444_10b"]
    return sorted(r)


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / np.mean((a.astype(float) - b) ** 2))
