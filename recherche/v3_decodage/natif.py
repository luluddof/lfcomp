"""Decodeur natif appele depuis Python, sans torch ni numba. natif.decode(octets) -> image uint8."""
import ctypes as C, os
import numpy as np
ICI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "natif")
_D, _P = {}, {}
def dll(nom="lfc_vnni"):
    if nom not in _D:
        d = _D[nom] = C.CDLL(os.path.join(ICI, nom + ".dll"))
        d.lfc_poids.restype = C.c_void_p; d.lfc_poids.argtypes = [C.c_char_p, C.c_size_t]
        d.lfc_decode.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_void_p, C.c_size_t, C.c_uint64] + [C.c_void_p] * 4
        d.lfc_memoire.restype = C.c_uint64; d.lfc_memoire.argtypes = [C.c_char_p, C.c_size_t, C.c_size_t]
    return _D[nom]
def choix():
    """Nom de la DLL pour ce processeur, ou None (alors : decodeur d'origine)."""
    if not C.windll.kernel32.IsProcessorFeaturePresent(40): return None
    return (None, "lfc_avx2", "lfc_vnni")[dll("lfc_avx2").lfc_cpu()]
def poids(pid, nom):
    if (pid, nom) not in _P:
        with open(os.path.join(ICI, f"poids{pid}.bin"), "rb") as f: b = f.read()
        _P[pid, nom] = dll(nom).lfc_poids(b, len(b)); assert _P[pid, nom], "poids illisibles"
    return _P[pid, nom]
ERR = {1: "fichier .lfc abime", 2: "fin de flux fausse : fichier modifie ou abime", 3: "hors des bornes prouvees : utiliser le decodeur d'origine",
       4: "memoire refusee : image trop grande", 5: "reseaux inconnus"}
def decode(d, fils=6, nom="lfc_vnni", trace=False, image=True, lim=4 << 30, brut=False):
    """brut : rend (code, resultat) au lieu de lever ValueError."""
    D = dll(nom); m = D.lfc_memoire(d, len(d), 1); r = 1 if not m else 4 if m > lim else 5 if d[1] not in (1, 2) else 0
    q = None
    if not r:
        w, h = int.from_bytes(d[3:5], "little"), int.from_bytes(d[5:7], "little")
        im = np.empty((h, w, 3), np.uint8); t = np.zeros(8)
        n = sum((3 if k else 1) * (-(-h >> k)) * (-(-w >> k)) for k in range(7)) if trace else 0
        L = [np.zeros(n, np.int32) for _ in range(3)]
        p = lambda a: a.ctypes.data if trace else None
        r = D.lfc_decode(poids(d[1], nom), d, len(d), im.ctypes.data if image else None, fils, lim, p(L[0]), p(L[1]), p(L[2]), t.ctypes.data)
        q = (im, *L, t) if trace else im
    if brut: return r, q
    if r: raise ValueError(ERR.get(r, r))
    return q
