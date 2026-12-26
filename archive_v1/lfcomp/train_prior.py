"""Apprend un a priori partage : des reseaux communs a plusieurs images.

Chaque image garde ses propres latents ; les reseaux sont communs. Les images
d'apprentissage sont notees dans le fichier .npz (champ _images). Il ne faut
jamais mesurer le codec sur une de ces images avec cet a priori.
"""
import argparse
import math
import os
import time

import numpy as np
import torch
from PIL import Image

from . import codec as C
from . import model as M
from .soap import Soap


def train(paths, lam, steps_per_image, cfg=None, seed=0, init=None, log=600, spread=60):
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    trs = [C.Trainer(np.array(Image.open(p).convert("RGB")), lam, cfg=cfg) for p in paths]
    dev, hp = trs[0].dev, trs[0].hp
    th = init or M.init_theta(trs[0].cfg, seed, dev, lam)
    theta = {k: v.detach().to(dev).clone().requires_grad_() for k, v in th.items()}
    opts = []
    for t in trs:
        t.theta = theta
        opts.append(torch.optim.Adam([t.z], lr=1e-3, betas=(0.8, 0.95), eps=hp["eps"],
                                     fused=dev == "cuda"))
    so = Soap(theta.values(), betas=(0.95, 0.97))
    n = len(trs) * steps_per_image
    n1 = min(300, n // 8)
    ema = {k: v.detach().clone() for k, v in theta.items()}
    order, t0 = [], time.time()
    for i in range(-n1, n):
        if not order:
            order = list(rng.permutation(len(trs)))
        j = order.pop()
        tr = trs[j]
        if i < 0:                                   # reseaux seuls
            tr._step(torch.round(tr.y).detach(), so, 0.02 * min(1, (i + n1 + 1) / 30))
        else:
            t = i / n
            c = C._cos(1.0, 0.02, t)
            yq = tr.relax(tr.y, hp["T0"] + (hp["T1"] - hp["T0"]) * t,
                          hp["s0"] + (hp["s1"] - hp["s0"]) * t)
            tr._step(yq, so, hp["lr_net"] * c, opts[j], hp["lr_lat"] * c)
        with torch.no_grad():
            for k in ema:
                ema[k].lerp_(theta[k], 0.02)
        if log and (i % log == log - 1 or i == n - 1):
            with torch.no_grad():
                r = [tr.loss(torch.round(tr.y), ema) for tr in trs]
            J = np.mean([math.log(1e4 * x[0].item()) for x in r])
            print(f"lam {lam:g} pas {i + 1} moyenne lnJ {J:.4f} "
                  f"psnr {np.mean([-10 * math.log10(x[1].item()) for x in r]):.2f} "
                  f"bpp {np.mean([x[2].item() / trs[0].npx for x in r]):.4f} {time.time() - t0:.0f}s",
                  flush=True)
    # Dispersion de chaque poids d'une image a l'autre : reglage court image par image.
    dev2 = {k: torch.zeros_like(v) for k, v in ema.items()}
    for tr in trs if spread else []:
        with torch.no_grad():
            for k in theta:
                theta[k].copy_(ema[k])
        so = Soap(theta.values())
        y = torch.round(tr.y).detach()
        for i in range(spread):
            tr._step(y, so, 0.003 * C._cos(1, 0.05, i / spread) * min(1, (i + 1) / 20))
        with torch.no_grad():
            for k in theta:
                dev2[k] += (theta[k] - ema[k]) ** 2 / len(trs)
    return {k: v.cpu() for k, v in ema.items()}, {k: v.sqrt().cpu() for k, v in dev2.items()}


def spread_fields(sp):
    """Dispersion -> decalages entiers (1/8 d'octave) autour de la moyenne du groupe."""
    out = {}
    for k, v in sp.items():
        v = v.numpy().astype(np.float64)
        c = max(np.exp(np.log(v + 1e-9).mean()), 1e-5)
        out["_o_" + k] = np.clip(np.round(8 * np.log2(v / c + 1e-9)), -24, 24).astype(np.int64)
        out["_c_" + k] = c / math.sqrt(2)           # echelle de Laplace du groupe
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--steps", type=int, default=400, help="pas par image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--init", help="fichier .npz de depart")
    a = ap.parse_args()
    init = None
    if a.init:
        d = np.load(a.init)
        init = {k: torch.from_numpy(d[k]) for k in d.files if not k.startswith("_")}
        seen = set(d["_images"].tolist()) - {os.path.basename(p) for p in a.images}
        if seen:
            raise SystemExit(f"fuite possible : le point de depart a vu {sorted(seen)}")
    th, sp = train(a.images, a.lam, a.steps, M.Config(**eval(a.cfg)), init=init)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, _images=np.array([os.path.basename(p) for p in a.images]),
                        _lam=a.lam, **{k: v.numpy() for k, v in th.items()},
                        **spread_fields(sp))


if __name__ == "__main__":
    main()
