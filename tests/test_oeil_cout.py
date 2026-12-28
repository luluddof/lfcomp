"""Mode oeil de l'encodeur (lfcomp/oeil.py)."""
import math
import os
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "bench"))
import metrics                          # noqa: E402
from lfcomp import codec as C           # noqa: E402
from lfcomp import oeil                 # noqa: E402

CUDA = torch.cuda.is_available()
DEV = "cuda" if CUDA else "cpu"


def _image(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(float)
    a = np.stack([x * 2 % 256, y * 3 % 256, 128 + 100 * np.sin(x / 7) * np.cos(y / 5)], -1)
    return (a + np.random.default_rng(0).normal(0, 9, a.shape)).clip(0, 255).astype(np.uint8)


def _t(a):
    return torch.from_numpy(a).to(DEV).float().permute(2, 0, 1)[None] / 255


@pytest.mark.parametrize("bruit", [1, 8, 40])
def test_msssim_comme_la_mesure(bruit):
    """Meme valeur que bench/metrics.py, meme dans un bloc a precision reduite."""
    a = _image(200, 261)
    b = (a + np.random.default_rng(1).normal(0, bruit, a.shape)).clip(0, 255).round().astype(np.uint8)
    with torch.autocast(DEV, torch.bfloat16):
        v = oeil.Cout(_t(a), 1.0).msssim(_t(b)).item()
    assert abs(v - metrics.ms_ssim_rgb(a, b)) < 2e-5


def test_gradient_fini():
    """Image identique, image unie, image inversee : jamais de valeur infinie."""
    a = _t(_image(176, 180))
    for b in (a, torch.full_like(a, 0.5), 1 - a):
        b = b.clone().requires_grad_()
        oeil.Cout(a, 0.01)(b).backward()
        assert b.grad.isfinite().all()


def test_equilibre():
    """Au depart, le cout vaut la MSE : le debit reste proche pour un meme lambda."""
    tr = C.Trainer(_image(200, 200), 1e-3, oeil=0.01)
    J, mse, bits = tr.loss([torch.round(y) for y in tr.ys()])
    assert 0 < tr.cout.c < 1
    assert math.isclose(J.item(), (mse + tr.lam * bits / tr.npx).item(), rel_tol=2e-3)


def test_petite_image():
    """Trop petite pour 5 echelles : avertissement, puis mode normal."""
    with pytest.warns(UserWarning, match="mode oeil ignore"):
        tr = C.Trainer(_image(40, 300), 1e-3, oeil=0.01)
    assert tr.cout is None


@pytest.mark.skipif(not CUDA, reason="carte CUDA absente")
def test_mieux_pour_msssim():
    """Le fichier se lit comme les autres, et MS-SSIM monte plus que le debit ne l'explique."""
    a, r = _image(192, 256), []
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # aucun repli vers l'ancien calcul
        for b in (0.0, 0.03):
            d = C.encode(a, 3e-3, 150, oeil=b)
            r.append((len(d), metrics.ms_ssim_rgb(a, C.decode(d))))
    assert r[1][1] > r[0][1] and r[1][0] < 1.1 * r[0][0]
