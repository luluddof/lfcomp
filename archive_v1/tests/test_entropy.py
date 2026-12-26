import numpy as np
import torch

from lfcomp import entropy as E
from lfcomp import model as M


def rand_arm(cfg, rng):
    t = M.init_theta(cfg, 1)
    t["arm.W3"] = torch.tensor(rng.normal(0, .3, (cfg.arm, 2)), dtype=torch.float32)
    ti = {k[4:]: np.round(v.numpy().astype(np.float64) * E.ONE).astype(np.int64)
          for k, v in t.items() if k.startswith("arm.")}
    return ti, {k: (torch.round(v * E.ONE) / E.ONE if k.startswith("arm.") else v) for k, v in t.items()}


def make(h, w, gr, rng):
    sh = M.level_shapes(h, w)
    return [np.round(rng.laplace(0, 0.4 * 2 ** k, sh[k])).astype(np.int64) for k, _ in gr]


def test_roundtrip_and_float_match():
    rng = np.random.default_rng(0)
    for (h, w) in ((64, 96), (37, 53)):
        for use_abs, kc in ((False, 1), (True, 0), (True, 1), (True, 2)):
            cfg = M.Config(use_abs=use_abs, kc=kc)
            ti, tf = rand_arm(cfg, rng)
            lv = make(h, w, cfg.grids, rng)
            amax = max(abs(l).max() for l in lv)
            s, f, per = E.model_latents(lv, cfg.grids, ti, int(amax), use_abs)
            assert (f > 0).all()
            nets = [(np.array([3, -2, 0, 0, 7]), 40, None), (np.arange(-9, 9), 60, np.arange(18) - 9)]
            data = E.encode_stream(nets, 31, s, f)
            d = E.StreamDecoder(data)
            for v, si, off in nets:
                assert (d.ints(len(v), si, off, 31) == v).all()
            out = d.latents(M.level_shapes(h, w), cfg.grids, ti, int(amax), use_abs)
            for a, b in zip(lv, out):
                assert (a == b).all()
            assert d.wp == len(d.words)
            lt = [torch.tensor(l, dtype=torch.float32)[None, None] for l in lv]
            at = M.Atlas(h, w, cfg, 'cpu')
            est = M.rate_bits(tf, at.pack(lt), at, use_abs).sum().item()
            assert abs(est / sum(per) - 1) < 0.01, (est, sum(per))
            assert len(data) * 8 - sum(per) < 400
