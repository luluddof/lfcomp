"""Commun : priorite basse, 6 fils, fichiers d'essai, references du decodeur d'origine."""
import os, sys, ctypes, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "6")
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)      # BELOW_NORMAL
class _Qos(ctypes.Structure): _fields_ = [("v", ctypes.c_ulong), ("masque", ctypes.c_ulong), ("etat", ctypes.c_ulong)]
_q = _Qos(1, 1, 0)      # pas de mode economie : sinon Windows peut ne donner que les 4 petits coeurs, et le processus attend sans fin
ctypes.windll.kernel32.SetProcessInformation(ctypes.c_void_p(-1), 4, ctypes.byref(_q), ctypes.sizeof(_q))
os.environ.setdefault("KMP_BLOCKTIME", "0"); os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.environ["TEMP"], "lfcomp_nbc"))
RAC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, RAC)
LFC = os.path.join(RAC, "bench", "results", "lfc", "lfcomp21_1000")
TMP = os.environ.get("LFC_REF") or os.path.join(os.environ["TEMP"], "lfcomp_ref")      # references faites par base.py
FICH = ["kodim05_0.0003", "kodim05_0.001", "kodim13_0.0003", "kodim19_0.001", "kodim03_0.003", "kodim08_0.003",
        "kodim20_0.01", "kodim01_0.01", "kodim09_0.0003", "kodim04_0.01"]


def lire(n):
    with open(os.path.join(LFC, n + ".lfc"), "rb") as f:
        return f.read()
