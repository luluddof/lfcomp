"""Etape 2 de l'apprentissage : affine les reseaux du decodeur sur des latents REGLES.

L'etape 1 (train_prior) voit les latents du reseau d'analyse. Le codec, lui, regle les
latents de chaque image : leur loi est differente. Ici, chaque recadrage garde ses
latents, que l'on regle en meme temps que les reseaux communs.
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from . import model as M
from .analysis import Analysis
from .train_prior import Crops, Guard, loss_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="point de reprise de train_prior")
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", type=int, default=160)
    ap.add_argument("--visits", type=int, default=80)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--lr", type=float, default=2e-4)
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    c = torch.load(a.init, map_location=dev, weights_only=False)
    cfg = M.Config(**c["cfg"])
    names = list(cfg.shapes())
    th = {k: v.clone().requires_grad_() for k, v in zip(names, c["ema"])}
    net = Analysis(cfg).to(dev)
    with torch.no_grad():
        for p, q in zip(net.parameters(), c["ema"][len(names):]):
            p.copy_(q)
    P = list(th.values())
    opt = torch.optim.Adam(P, lr=a.lr, betas=(0.9, 0.99), eps=1e-9, fused=True)
    ema = [p.detach().clone() for p in P]
    data, guard = Crops(99), Guard()
    B, n = a.batch, a.items // a.batch
    X = [torch.from_numpy(data(B, a.size)) for _ in range(n)]
    Ls = [torch.randint(-10, 18, (B,)) for _ in range(n)]
    Z, O, i0 = [], [], 0
    gain = [1.5 ** k for k in range(cfg.levels)]
    for x, l in zip(X, Ls):
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
            ys = net(x.to(dev).permute(0, 3, 1, 2).float() / 255, l.to(dev))
        Z.append([(y.float() / g).detach().requires_grad_() for y, g in zip(ys, gain)])
        O.append(torch.optim.Adam(Z[-1], lr=1e-3, betas=(0.8, 0.95), eps=1e-12, fused=True))
    if os.path.exists(a.out + ".ck2"):
        r = torch.load(a.out + ".ck2", map_location=dev, weights_only=False)
        i0, ema = r["i"], r["e2"]
        opt.load_state_dict(r["opt"])
        with torch.no_grad():
            for p, q in zip(P, r["p"]):
                p.copy_(q)
            for zs, qs in zip(Z, r["z"]):
                for z, q in zip(zs, qs):
                    z.copy_(q)
        print("reprise a", i0, flush=True)
    steps = n * a.visits
    rng = np.random.default_rng(5)
    order = np.concatenate([rng.permutation(n) for _ in range(a.visits)])
    t0 = tck = time.time()

    def score():
        s = []
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
            t2 = dict(zip(names, ema))
            for j in range(0, n, max(1, n // 24)):
                x, l = X[j].to(dev).permute(0, 3, 1, 2).float() / 255, Ls[j].to(dev)
                y = [torch.round(z * g) for z, g in zip(Z[j], gain)]
                im, bits = M.forward(t2, cfg, y, y, l)
                s.append(torch.log(loss_of(x, im.float(), bits, l)[0] * 1e4 + .3).mean().item())
        return np.mean(s)

    print("depart", f"{score():.4f}", flush=True)
    for i in range(i0, steps):
        t1, t, j = time.time(), i / steps, order[i]
        cs = .02 + .98 * .5 * (1 + math.cos(math.pi * t))
        opt.param_groups[0]["lr"] = a.lr * cs * min(1, (i + 1) / 100)
        O[j].param_groups[0]["lr"] = .05 * cs
        T, sg = .25 - .17 * t, .22 - .07 * t
        x, l = X[j].to(dev).permute(0, 3, 1, 2).float() / 255, Ls[j].to(dev)
        yq = []
        for z, g in zip(Z[j], gain):
            y = M.soft_round(z * g, T)
            yq.append(M.soft_round(y + torch.randn_like(y) * sg, T))
        with torch.autocast(dev, torch.bfloat16):
            im, bits = M.forward(th, cfg, yq, yq, l)
        J = loss_of(x, im.float(), bits, l)[0]
        (J / (J.detach() + 3e-5)).mean().backward()
        torch.nn.utils.clip_grad_norm_(P, 2.0)
        opt.step()
        O[j].step()
        opt.zero_grad(set_to_none=True)
        O[j].zero_grad(set_to_none=True)
        torch._foreach_lerp_(ema, [p.detach() for p in P], .005)
        guard(time.time() - t1)
        if (i + 1) % (n * 5) == 0:
            print(i + 1, f"lnJ {score():.4f} {time.time() - t0:.0f}s {guard.temp}C", flush=True)
        if time.time() - tck > 300 or i + 1 == steps:
            tck = time.time()
            torch.save(dict(i=i + 1, e2=ema, p=[p.detach() for p in P], opt=opt.state_dict(),
                            z=[[z.detach() for z in zs] for zs in Z], cfg=cfg.dict(),
                            ema=ema + c["ema"][len(names):]), a.out + ".tmp")
            os.replace(a.out + ".tmp", a.out + ".ck2")


if __name__ == "__main__":
    main()
