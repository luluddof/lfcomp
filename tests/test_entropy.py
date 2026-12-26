import numpy as np
import torch

from lfcomp import codec as C
from lfcomp import entropy as E
from lfcomp import model as M


def test_roundtrip_and_float_match():
    """Codage puis decodage exacts ; le debit estime en flottant est juste."""
    rng = np.random.default_rng(0)
    for (h, w), kc, li in (((64, 96), 1, 0), ((37, 53), 0, -9), ((37, 53), 2, 14)):
        cfg = M.Config(nh=12, fc=8, gc=4, sc=(4, 4, 4), kc=kc)
        th = {k: torch.round(v * E.ONE) / E.ONE for k, v in M.init_theta(cfg, 1).items()}
        sh = M.level_shapes(h, w)
        lat = [np.round(rng.laplace(0, .4 * 2 ** k, (cfg.nc(k), *sh[k]))).astype(np.int64) for k in range(7)]
        amax = max(int(np.abs(a).max()) for a in lat)
        S, F = [], []

        def enc(k, c, base, net):
            s, f, m, si = E.model_grid(lat[k][c], base, E.CAUSAL, *net, k, amax, E.INV_SCALE, E.EXPNEG)
            S.append(s.ravel())
            F.append(f.ravel())
            return lat[k][c], m, si

        a = C.walk(th, cfg, h, w, li, enc)
        f = np.concatenate(F)
        assert (f > 0).all()
        nets = [(np.array([3, -2, 0, 0, 7]), 40, None), (np.arange(-9, 9), 60, np.arange(18) - 9)]
        data = E.encode_stream(nets, 31, np.concatenate(S), f)
        d = E.StreamDecoder(data)
        for v, si, off in nets:
            assert (d.ints(len(v), si, off, 31) == v).all()
        b = C.walk(th, cfg, h, w, li, lambda k, c, base, net: d.grid(*sh[k], base, net, k, c, amax))
        for x, y in zip(a, b):
            for u, v in zip(x, y):
                assert torch.equal(u, v)
        assert d.wp == len(d.words)
        real = float((E.PROB_BITS - np.log2(f)).sum())
        ys = [torch.tensor(q, dtype=torch.float32)[None] for q in lat]
        est = M.forward(th, cfg, ys, ys, torch.tensor([li]))[1].item()
        assert abs(est / real - 1) < 0.01, (est, real)
        assert len(data) * 8 - real < 400
