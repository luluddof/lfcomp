"""Aller-retour complet : encodage, fichier, decodage dans un autre processus."""
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from lfcomp import codec as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _image():
    """Petite image de synthese, cotes impairs."""
    y, x = np.mgrid[0:75, 0:101].astype(float)
    a = np.stack([x * 2, y * 3, 128 + 100 * np.sin(x / 7) * np.cos(y / 5)], -1)
    a[20:40, 30:60] = (250, 20, 60)
    return a.clip(0, 255).astype(np.uint8)


@pytest.mark.parametrize("prior,lam", [(0, 1e-3), (1, 1e-3), (2, 1e-2)])
def test_roundtrip_other_process(tmp_path, prior, lam):
    im = _image()
    tr = C.Trainer(im, lam, prior=C.load_prior(C.prior_name(prior))).fit(60)
    data = tr.encode(prior)
    f, png = tmp_path / "a.lfc", tmp_path / "a.png"
    f.write_bytes(data)
    subprocess.run([sys.executable, "-m", "lfcomp", "decode", str(f), str(png)], cwd=ROOT, check=True)
    out = np.array(Image.open(png))
    assert out.shape == im.shape
    _, lev, _ = C.parse(data)
    for a, b in zip(lev, tr.at.split_grids(tr.final_y)):
        assert (a == b[0, 0].cpu().numpy()).all()
    psnr = 10 * np.log10(65025 / ((out.astype(float) - im) ** 2).mean())
    assert psnr > 20
    fn = C.load(str(f))
    assert np.allclose(fn(10, 20), out[20, 10], atol=1)
    assert fn(np.array([1.5, 2]), np.array([3, 4.5])).shape == (2, 3)


def test_prior_never_saw_the_image():
    seen = set()
    for n in range(1, 25):
        img = f"kodim{n:02d}.png"
        pid = C.nearest_prior(1e-3, exclude=img)
        assert pid and img not in C.prior_images(pid)
        assert len(C.prior_images(pid)) == 12
        seen.add(pid)
    assert seen == {1, 2}


def test_damaged_file():
    data = C.encode(_image(), 1e-2, 20)
    with pytest.raises(ValueError):
        C.decode(b"x" + data[1:])
    with pytest.raises(ValueError):
        C.decode(data[:len(data) // 2 // 4 * 4 + len(data) % 4])
