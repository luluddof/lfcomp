"""Decodeur rapide (Rust), sans torch ni numba. Windows, processeur x86-64 avec AVX2 et FMA.

decode(octets) -> image uint8 (H,W,3). L'image est la meme quel que soit le nombre de fils.
Si `pret()` est faux, `codec.decode` utilise le decodeur Python.
"""
import ctypes as C
import os

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
MEMOIRE = 4 << 30               # limite par defaut : un fichier abime ne doit pas remplir la memoire
_D, _P = {}, {}
ERREURS = {
    1: "ce n'est pas un fichier .lfc valable",
    2: "fichier .lfc modifie ou abime",
    3: "valeurs hors des bornes du decodeur rapide ; si la source est sure, utilisez decode(donnees, rapide=False)",
    4: "image trop grande pour la memoire permise",
    5: "reseaux inconnus : ce fichier vient d'une version plus recente",
}


def dll(nom):
    if nom not in _D:
        d = C.CDLL(os.path.join(ICI, nom + ".dll"))
        d.lfc_poids.restype = C.c_void_p
        d.lfc_poids.argtypes = [C.c_char_p, C.c_size_t]
        d.lfc_decode.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_void_p, C.c_size_t, C.c_uint64] + [C.c_void_p] * 4
        d.lfc_memoire.restype = C.c_uint64
        d.lfc_memoire.argtypes = [C.c_char_p, C.c_size_t, C.c_size_t]
        _D[nom] = d
    return _D[nom]


def pret():
    """Nom de la DLL pour ce processeur, ou None."""
    if "nom" not in _P:
        nom = None
        if os.name == "nt" and C.sizeof(C.c_void_p) == 8:
            try:
                if C.windll.kernel32.IsProcessorFeaturePresent(40):         # AVX2
                    nom = (None, "lfc_avx2", "lfc_vnni")[dll("lfc_avx2").lfc_cpu()]
            except (OSError, AttributeError):
                pass
        _P["nom"] = nom
    return _P["nom"]


def _poids(pid, nom):
    if (pid, nom) not in _P:
        with open(os.path.join(ICI, f"poids{pid}.bin"), "rb") as f:
            b = f.read()
        p = dll(nom).lfc_poids(b, len(b))
        if not p:
            raise RuntimeError(f"poids{pid}.bin illisible")
        _P[pid, nom] = p
    return _P[pid, nom]


def decode(data, fils=None, memoire=MEMOIRE, nom=None, trace=False):
    """trace=True (essais) : rend (image, latents, mu * 32, (log2 echelle + 5) * 8), tous niveaux a la suite."""
    nom, data = nom or pret(), bytes(data)
    fils = fils or min(6, os.cpu_count() or 1)
    d = dll(nom)
    besoin = d.lfc_memoire(data, len(data), fils)
    code = 1 if not besoin else 4 if besoin > memoire else 5 if data[1] not in (1, 2) else 0
    if not code:
        w, h = int.from_bytes(data[3:5], "little"), int.from_bytes(data[5:7], "little")
        im = np.empty((h, w, 3), np.uint8)
        n = sum((3 if k else 1) * (-(-h >> k)) * (-(-w >> k)) for k in range(7)) if trace else 0
        z = [np.zeros(n, np.int32) for _ in range(3)]
        t = np.zeros(8)
        code = d.lfc_decode(_poids(data[1], nom), data, len(data), im.ctypes.data, fils, memoire,
                            *[a.ctypes.data if trace else None for a in z], t.ctypes.data)
    if code:
        raise ValueError(ERREURS.get(code, f"erreur {code}"))
    return (im, *z) if trace else im
