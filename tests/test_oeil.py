"""Mesures de l'oeil : sens des notes, ordre des entrees, couleurs. Ignore si ffmpeg n'a pas libvmaf."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import oeil  # noqa: E402

pytestmark = pytest.mark.skipif(not oeil.disponible(), reason="ffmpeg absent, ou sans libvmaf ou xpsnr")


@pytest.fixture(scope="module")
def image():
    """Image de synthese : degrades, bords, texture. Cotes differents pour voir une inversion."""
    y, x = np.mgrid[0:192, 0:256].astype(float)
    a = np.stack([x, y * 1.3, 128 + 90 * np.sin(x / 9) * np.cos(y / 6)], -1)
    a[60:120, 80:170] = (220, 40, 60)
    a += np.random.default_rng(0).normal(0, 6, a.shape[:2])[..., None]
    return a.clip(0, 255).astype(np.uint8)


def flou(im, s):
    return np.rint(gaussian_filter(im.astype(float), (s, s, 0))).clip(0, 255).astype(np.uint8)


def test_image_identique(image):
    m = oeil.mesures(image, image)
    assert list(m) == ["psnr", "msssim", "vmafneg", "xpsnr"]
    assert m["psnr"] == m["xpsnr"] == float("inf") and m["msssim"] == pytest.approx(1)
    assert 97 < m["vmafneg"] < 98


def test_les_notes_baissent(image):
    notes = [list(oeil.mesures(image, flou(image, s)).values()) for s in (0.4, 0.8, 1.6, 3.2)]
    assert (np.diff(notes, axis=0) < 0).all(), notes


def test_ordre_des_entrees(image):
    """Perdre des details (flou teste) doit couter bien plus que d'en avoir en trop."""
    f = flou(image, 1.2)
    assert oeil.mesures(image, f)["vmafneg"] < oeil.mesures(f, image)["vmafneg"] - 10


def test_tailles_differentes(image):
    with pytest.raises(ValueError):
        oeil.mesures(image, image[:-2])
