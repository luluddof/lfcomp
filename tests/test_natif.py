"""Decodeur rapide (lfcomp/natif) contre le decodeur Python d'origine."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from lfcomp import codec as C
from lfcomp import natif

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(not natif.pret(), reason="decodeur rapide indisponible sur ce PC")
V2 = open(os.path.join(ROOT, "tests", "data", "v2.lfc"), "rb").read()


def _fichier(h, w, lam=1e-3, mix=True, graine=0):
    r = np.random.default_rng(graine)
    y, x = np.mgrid[0:h, 0:w]
    im = np.stack([x * 5 % 256, y * 7 % 256, (x + y) * 3 % 256], -1) + r.integers(-20, 20, (h, w, 3))
    return C.Trainer(im.clip(0, 255).astype(np.uint8), lam, device="cpu").fit(0).encode(mix)


@pytest.fixture(scope="module")
def fichiers():
    return [V2, C.recode(V2), _fichier(1, 1), _fichier(7, 5, 1e-2), _fichier(65, 33), _fichier(33, 129, 3e-4, False)]


def test_memes_donnees_et_meme_image(fichiers):
    """Latents, mu et echelles exacts ; image fixe selon les fils ; +-1 au plus contre torch."""
    noms = ["lfc_avx2"] + (["lfc_vnni"] if natif.pret() == "lfc_vnni" else [])
    for d in fichiers:
        _, _, ys, mus, lss, _ = C.parse(d)
        ref = [np.concatenate([np.asarray(a, np.float64).ravel() for a in v]) for v in (ys, mus, lss)]
        ims = []
        for nom in noms:
            for fils in (1, 2, 4):
                im, y, m, s = natif.decode(d, fils, nom=nom, trace=True)
                assert (y == ref[0]).all() and (m / 32 == ref[1]).all() and (s / 8 - 5 == ref[2]).all()
                ims.append(im)
        assert all((i == ims[0]).all() for i in ims)
        assert (C.decode(d) == ims[0]).all()
        assert np.abs(C.decode(d, rapide=False).astype(int) - ims[0]).max() <= 1


def test_fichiers_abimes(fichiers):
    """Jamais d'arret brutal : une image, ou une erreur propre. Un autre processus fait l'essai."""
    code = """
import sys, numpy as np
from lfcomp import natif
B = [bytes.fromhex(l) for l in sys.stdin.read().split()]
n = 0
for i in range(600):
    r = np.random.default_rng(i); d = bytearray(B[i % len(B)])
    if i % 3 == 0: d = d[:r.integers(0, len(d) + 1)]
    elif i % 3 == 1:
        for _ in range(r.integers(1, 6)): d[r.integers(len(d))] = r.integers(256)
    else: d[r.integers(3, 9)] = r.integers(256)
    try: natif.decode(d, 1 + i % 3, memoire=256 << 20)
    except ValueError: n += 1
print("fini", n)
"""
    p = subprocess.run([sys.executable, "-c", code], input="\n".join(d.hex() for d in fichiers), cwd=ROOT,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and p.stdout.startswith("fini"), p.stderr[-500:]
    assert int(p.stdout.split()[1]) > 100


def test_image_enorme_refusee():
    d = bytearray(V2)
    d[3:7] = b"\xff" * 4
    with pytest.raises(ValueError, match="trop grande"):
        natif.decode(d)


@pytest.mark.parametrize("pid", [1, 2])
def test_poids_a_jour(pid, tmp_path):
    """poids{pid}.bin correspond bien aux reseaux livres."""
    from lfcomp.natif import exporte
    exporte.exporte(pid, tmp_path / "p.bin")
    assert (tmp_path / "p.bin").read_bytes() == open(os.path.join(natif.ICI, f"poids{pid}.bin"), "rb").read()


def test_ouvrir_sans_torch(tmp_path):
    """Ouvrir un fichier ne charge ni torch ni numba."""
    code = "import sys; from lfcomp import fonction as f; g = f.load('tests/data/v2.lfc'); g(3, 4); " \
           "import json; print(json.dumps([m in sys.modules for m in ('torch', 'numba')]))"
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(p.stdout) == [False, False]
