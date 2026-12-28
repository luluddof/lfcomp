"""Encodeur rapide (lfcomp/rapide.py) contre l'ancien calcul."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from lfcomp import codec as C
from lfcomp import entropy as E
from lfcomp import natif, rapide

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="carte CUDA absente")
TAILLES = [(75, 101), (130, 67), (7, 5), (1, 1)]


def _image(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(float)
    a = np.stack([x * 2 % 256, y * 3 % 256, 128 + 100 * np.sin(x / 7) * np.cos(y / 5)], -1)
    a[h // 4:h // 2, w // 3:w // 2] = (250, 20, 60)
    return (a + np.random.default_rng(0).normal(0, 4, a.shape)).clip(0, 255).astype(np.uint8)


def _trainer(h, w, lam=1e-3, **k):
    """Latents de depart. Les poids communs sont deranges : coder des ecarts devient utile."""
    tr = C.Trainer(_image(h, w), lam, **k).fit(0)
    g = torch.Generator().manual_seed(0)
    tr.base = {k: v + 0.05 * torch.randn(v.shape, generator=g).to(v.device) if k in tr.tun else v
               for k, v in tr.base.items()}
    return tr


def _deux(tr, f):
    """f avec l'ancien calcul, puis avec le nouveau."""
    r = []
    for tr.rapide in False, True:           # l'attribut choisit le calcul
        r.append(f(tr))
    return r


def _meme_plan(a, b):
    (ca, pa), (cb, pb) = a, b
    return list(pa) == list(pb) and all(torch.equal(ca[k], cb[k]) for k in ca) and \
        all(pa[k][:2] == pb[k][:2] and (pa[k][2] == pb[k][2]).all() for k in pa)


@pytest.mark.parametrize("h,w", TAILLES)
def test_quantize_identique(h, w):
    a, b = _deux(_trainer(h, w), C.Trainer.quantize)
    assert _meme_plan(a, b)
    if h > 10:
        assert len(a[1]) >= 5               # sinon l'essai ne prouve rien


def test_cout_partiel_exact():
    """Changer un groupe et ne recalculer que sa suite donne le cout complet, bit a bit."""
    tr = _trainer(75, 101)
    cur = {**tr.base, **{k: tr.th[k].detach() for k in tr.tun}}
    with torch.no_grad():
        e = rapide._Etat(tr, cur)
        assert e.J == tr.loss(tr.y, cur)[0].item()
        for k in tr.tun:
            cur[k] = tr.base[k]
            assert e.essai(cur, k) == tr.loss(tr.y, cur)[0].item(), k
            e.accepte(e.der)


@pytest.mark.parametrize("mix", [True, False])
@pytest.mark.parametrize("h,w", TAILLES)
def test_memes_octets(h, w, mix):
    a, b = _deux(_trainer(h, w), lambda tr: tr.encode(mix))
    assert a == b


def test_grille_identique():
    """Grands symboles, tous les niveaux."""
    cfg, th = C.load_prior(C.PID)
    r = np.random.default_rng(1)

    def coder(k, c, base, net):
        lat = np.round(r.laplace(0, 3 * 2 ** k, base.shape[:2])).astype(np.int64)
        a, b = (f(lat, base, E.CAUSAL, *net, k, 5000, E.INV_SCALE, E.EXPNEG) for f in (E.model_grid, rapide.grille))
        assert all((x == y).all() for x, y in zip(a, b))
        return lat, a[2], a[3]
    C.walk(th, cfg, 61, 90, 5, coder)


def _verifie(tr, data, im):
    assert all(torch.equal(a, b.cpu()) for a, b in zip(C.parse(data)[2], tr.y))
    out = C.decode(data, rapide=False).astype(int)
    assert out.shape == im.shape
    if natif.pret():
        assert np.abs(C.decode(data).astype(int) - out).max() <= 1
    return 10 * math.log10(65025 / max(1e-9, ((out - im.astype(float)) ** 2).mean()))


@cuda
@pytest.mark.parametrize("h,w,lam", [(75, 101, 1e-3), (75, 101, 1e-2), (7, 5, 1e-3), (1, 1, 1e-3)])
def test_aller_retour(h, w, lam, recwarn):
    im = _image(h, w)
    tr = C.Trainer(im, lam).fit(40)
    assert not [x for x in recwarn if "ancien calcul" in str(x.message)]
    ref = C.Trainer(im, lam, rapide=False).fit(40)
    assert _verifie(tr, tr.encode(), im) > _verifie(ref, ref.encode(), im) - (1 if h > 1 else 4)    # 1x1 : tres variable


@cuda
@pytest.mark.parametrize("lam", [1e-3, 1e-2])
def test_reglage_aussi_bon(lam):
    """Meme cout final que l'ancien calcul, au hasard du bruit pres."""
    J = []
    for r in (False, True):
        tr = C.Trainer(_image(75, 101), lam, rapide=r).fit(100)
        with torch.no_grad():
            J.append(math.log(tr.loss(tr.y, tr.quantize()[0])[0].item()))
        assert not any(v.isnan().any() for v in tr.th.values())
    assert abs(J[0] - J[1]) < 0.03


@cuda
@pytest.mark.parametrize("appel", [1, 3])
def test_repli_automatique(monkeypatch, appel):
    """Memoire pleine au 1er calcul (avant la capture) ou au 3e (pendant). Cette image passe par l'ancien calcul ;
    la suivante utilise de nouveau le graphe."""
    ancien, n = rapide._Modele.__call__, []

    def plein(self, th, ys):
        n.append(1)
        if len(n) == appel:
            raise torch.cuda.OutOfMemoryError("memoire pleine")
        return ancien(self, th, ys)
    im = _image(75, 101)
    monkeypatch.setattr(rapide._Modele, "__call__", plein)
    with pytest.warns(UserWarning, match="ancien calcul : memoire pleine"):
        tr = C.Trainer(im, 1e-3).fit(40)
    assert len(n) == appel and _verifie(tr, tr.encode(), im) > 20
    monkeypatch.setattr(C.Trainer, "_fit", None)
    C.Trainer(im, 1e-3).fit(40)


@cuda
def test_capture_invalidee():
    """Une copie processeur -> carte est interdite dans un graphe, et torch ne s'en remet pas : message clair.
    Processus a part, car la carte y devient inutilisable."""
    code = """
import sys; sys.path[:0] = ['.', 'tests']
import torch, test_encodage as t
from lfcomp import codec as C, rapide
ancien = rapide._Modele.__call__
def faute(self, th, ys):
    torch.ones(3).cuda()
    return ancien(self, th, ys)
rapide._Modele.__call__ = faute
try: C.Trainer(t._image(75, 101), 1e-3).fit(40)
except RuntimeError as e: print(e)
"""
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "--lent" in p.stdout, p.stdout + p.stderr[-1500:]


def test_repli_sans_cuda(monkeypatch):
    """Sans carte : l'option rapide ne change pas un octet."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(rapide, "regle", None)
    im, fils = _image(21, 35), torch.get_num_threads()
    C.Trainer(im, 1e-3)                     # le premier chargement de l'analyse change la suite du hasard
    torch.set_num_threads(1)                # avec plusieurs fils, l'ancien calcul n'est pas reproductible
    try:
        a, b = (C.encode(im, 1e-3, 20, rapide=r) for r in (False, True))
    finally:
        torch.set_num_threads(fils)
    assert a == b and np.abs(C.decode(a).astype(int) - C.decode(b, rapide=False)).max() <= 1


def test_pause_appelee():
    n = []
    C.Trainer(_image(7, 5), 1e-2, pause=n.append, device="cuda" if CUDA else "cpu").fit(20)
    assert len(n) == 4 and min(n) >= 0
