"""Commun : import de la copie figee archive_v2 (sans rien y ecrire), CPU, 2 fils, priorité basse."""
import os, sys
ICI = os.path.dirname(os.path.abspath(__file__)); RAC = os.path.dirname(os.path.dirname(ICI))
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", NUMBA_NUM_THREADS="2",
                  NUMBA_CACHE_DIR=os.path.join(ICI, "cache", "nb"))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(RAC, "archive_v2"))
import numpy as np
DOS = os.path.join(RAC, "bench", "results", "lfc", "lfcomp2_1000")
DEV, VAL = ("v08", "v09", "v10"), ("v11", "v12", "v13")
LAMS = ("0.0003", "0.001", "0.003", "0.01")
def charge(img, lam):
    z = np.load(os.path.join(ICI, "cache", f"{img}_{lam}.npz")); return {k: z[k] for k in z.files}
if os.name == "nt":                        # PC partagé : BelowNormal
    import ctypes
    _k = ctypes.windll.kernel32; _k.GetCurrentProcess.restype = ctypes.c_void_p
    _k.SetPriorityClass(ctypes.c_void_p(_k.GetCurrentProcess()), 0x4000)
