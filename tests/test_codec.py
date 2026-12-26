"""Aller-retour complet : encodage, fichier, decodage dans un autre processus."""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from lfcomp import codec as C
from lfcomp import entropy as E
from lfcomp import model as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _image():
    """Petite image de synthese, cotes impairs."""
    y, x = np.mgrid[0:75, 0:101].astype(float)
    a = np.stack([x * 2, y * 3, 128 + 100 * np.sin(x / 7) * np.cos(y / 5)], -1)
    a[20:40, 30:60] = (250, 20, 60)
    return a.clip(0, 255).astype(np.uint8)


@pytest.mark.parametrize("lam", [3e-4, 1e-2])
def test_roundtrip_other_process(tmp_path, lam):
    im = _image()
    tr = C.Trainer(im, lam).fit(40)
    data = tr.encode()
    f, png = tmp_path / "a.lfc", tmp_path / "a.png"
    f.write_bytes(data)
    subprocess.run([sys.executable, "-m", "lfcomp", "decode", str(f), str(png)], cwd=ROOT, check=True)
    out = np.array(Image.open(png))
    assert out.shape == im.shape
    ys = C.parse(data)[2]
    for a, b in zip(ys, tr.y):
        assert torch.equal(a, b.cpu())
    assert 10 * np.log10(65025 / ((out.astype(float) - im) ** 2).mean()) > 20
    fn = C.load(str(f))
    assert np.allclose(fn(10, 20), out[20, 10], atol=1)
    assert fn(np.array([1.5, 2]), np.array([3, 4.5])).shape == (2, 3)


def test_integers_stay_exact():
    """Le nombre de fils ne change pas les entiers, et rien ne depasse 2^53."""
    cfg, th = C.load_prior(C.PID)
    r = np.random.default_rng(0)
    lat = [np.round(r.laplace(0, 3 * 2 ** k, (cfg.nc(k), *s))).astype(np.int64)
           for k, s in enumerate(M.level_shapes(61, 90, cfg.levels))]
    res = []
    for n in (1, 4):
        torch.set_num_threads(n)
        out = []

        def coder(k, c, base, net):
            assert np.abs(base).max() < 2 ** 32 and (base == np.floor(base)).all()
            s, f, m, si = E.model_grid(lat[k][c], base, E.CAUSAL, *net, k, 5000, E.INV_SCALE, E.EXPNEG)
            out.append((s, f))
            return lat[k][c], m, si
        C.walk(th, cfg, 61, 90, 5, coder)
        res.append(out)
    for a, b in zip(*res):
        assert (a[0] == b[0]).all() and (a[1] == b[1]).all()


@pytest.mark.parametrize("pid", [1, 2])
def test_integer_sums_stay_below_2_53(pid):
    """Pire cas : entrees de convolution <= (1 + fd) * ILIM, somme des |poids| par sortie."""
    cfg, th = C.load_prior(pid)
    for k, v in C._int(th).items():
        if v.dim() > 1:
            assert v.abs().flatten(1).sum(1).max() * (1 + cfg.fd) * M.ILIM < 2 ** 53, k
    for s in range(cfg.nsets):               # W2 : somme sur les entrees, base <= 4 * ILIM
        assert C._int(th)[f"ar{s}.W2"].abs().sum(1).max() * 5 * M.ILIM < 2 ** 53


@pytest.mark.parametrize("pid", [1, 2])
def test_no_kodak_in_training(pid):
    im = C.prior_images(pid)
    assert len(im) > 100 and not any("kodim" in p for p in im)


def test_damaged_file():
    data = C.encode(_image(), 1e-2, 10)
    with pytest.raises(ValueError):
        C.decode(b"x" + data[1:])
    with pytest.raises(ValueError):
        C.decode(data[:len(data) // 2 // 4 * 4 + len(data) % 4])


def test_reads_version_2_files():
    """Un fichier code avec les reseaux 1 (v2) reste lisible. L'image de reference vient du code
    archive_v2 (voir make_v2_sample.py)."""
    d = os.path.join(ROOT, "tests", "data")
    with open(os.path.join(d, "v2.lfc"), "rb") as fh:
        data = fh.read()
    assert data[1] == 1
    ref = np.array(Image.open(os.path.join(d, "v2.png"))).astype(int)
    assert np.abs(C.decode(data).astype(int) - ref).max() <= 1     # synthese en flottants


def test_recode_with_mixing(tmp_path):
    """v2 -> v2.1 : memes latents et meme image dans un autre processus."""
    d = os.path.join(ROOT, "tests", "data")
    with open(os.path.join(d, "v2.lfc"), "rb") as fh:
        old = fh.read()
    new = C.recode(old)
    assert new[0] == C.MAGIC_MIX
    f, png = tmp_path / "b.lfc", tmp_path / "b.png"
    f.write_bytes(new)
    subprocess.run([sys.executable, "-m", "lfcomp", "decode", str(f), str(png)], cwd=ROOT, check=True)
    for a, b in zip(C.parse(old)[2:5], C.parse(new)[2:5]):      # latents, mu, echelles : exacts
        assert all(torch.equal(x, y) for x, y in zip(a, b))
    # la synthese est en flottants : +-1 possible selon le nombre de fils
    assert np.abs(np.array(Image.open(png)).astype(int) - C.decode(old)).max() <= 1


def test_pause_si_l_horloge_recule():
    """L'horloge de Windows peut reculer : la pause thermique ne doit pas echouer."""
    import time
    from lfcomp.train_prior import Guard
    g = Guard()
    g.t, g.delay = time.monotonic(), 1.0
    g(-1.0)
