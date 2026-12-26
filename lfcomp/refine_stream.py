"""Etape 3 de l'apprentissage : comme refine_prior, mais avec un flux de recadrages.

Chaque recadrage garde ses latents et les regle pendant `visits` visites, puis il est
remplace par un nouveau. Les reseaux ne voient donc jamais longtemps la meme photo.
Reprise automatique. Le PC doit etre sur secteur.
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from . import model as M
from .analysis import Analysis
from .soap import Soap
from .train_prior import Crops, Guard, loss_of

GAIN = 1.5


def cosine(t, end=.02):
    return end + (1 - end) * .5 * (1 + math.cos(math.pi * min(1, t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="point de reprise (ema = decodeur puis analyse)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--pool", type=int, default=32, help="nombre de lots actifs")
    ap.add_argument("--visits", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--skip", type=int, default=15, help="visites sans apprentissage des reseaux")
    ap.add_argument("--hard", type=int, default=0,
                    help="dernieres visites avec des latents figes et vraiment arrondis")
    ap.add_argument("--opt", choices=("adam", "soap"), default="adam")
    ap.add_argument("--minutes", type=float, default=0, help="arret apres ce temps ; la decroissance suit le temps")
    ap.add_argument("--seed", type=int, default=1000)
    a = ap.parse_args()
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x20)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    c = torch.load(a.init, map_location=dev, weights_only=False)
    cfg = M.Config(**c["cfg"])
    names = list(cfg.shapes())
    ana = c["ema"][len(names):]
    th = {k: v.clone().requires_grad_() for k, v in zip(names, c["ema"])}
    net = Analysis(cfg).to(dev).requires_grad_(False)
    for p, q in zip(net.parameters(), ana):
        p.copy_(q)
    P = list(th.values())
    opt = Soap(P, lr=a.lr) if a.opt == "soap" else \
        torch.optim.Adam(P, lr=a.lr, betas=(0.9, 0.99), eps=1e-9, fused=True)
    ema, i0 = [p.detach().clone() for p in P], 0
    if os.path.exists(a.out + ".ck"):
        r = torch.load(a.out + ".ck", map_location=dev, weights_only=False)
        i0, ema = r["i"], r["ema"][:len(names)]
        opt.load_state_dict(r["opt"])
        with torch.no_grad():
            for p, q in zip(P, r["p"]):
                p.copy_(q)
        print("reprise a", i0, flush=True)
    data, guard = Crops(a.seed + i0), Guard()
    rng = np.random.default_rng(a.seed + i0)
    gain = [GAIN ** k for k in range(cfg.levels)]

    def new(age=0):
        x = torch.from_numpy(data(a.batch, a.size)).to(dev)
        l = torch.randint(-10, 18, (a.batch,), device=dev)
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
            ys = net(x.permute(0, 3, 1, 2).float() / 255, l)
        z = [(y.float() / g).detach().requires_grad_() for y, g in zip(ys, gain)]
        return dict(x=x, l=l, z=z, n=age, o=torch.optim.Adam(z, lr=1e-3, betas=(0.8, 0.95), eps=1e-12, fused=True))

    # ages de depart etales : les remplacements sont reguliers
    pool = [new(int(j * a.visits * .8 / a.pool)) for j in range(a.pool)]
    t0 = tck = time.time()
    acc, spent, sec = [], (r["sec"] if i0 else 0.0), a.minutes * 60
    for i in range(i0, a.steps):
        t1 = time.time()
        j = int(rng.integers(a.pool))
        it = pool[j]
        t = min(1, it["n"] / (a.visits - a.hard))
        run = (spent + t1 - t0) / sec if sec else i / a.steps
        last = run >= 1 or i + 1 == a.steps
        opt.param_groups[0]["lr"] = a.lr * cosine(run) * min(1, (i - i0 + 1) / 200)
        it["o"].param_groups[0]["lr"] = .05 * cosine(t)
        T, sg = .25 - .17 * t, .22 - .07 * t
        x, l = it["x"].permute(0, 3, 1, 2).float() / 255, it["l"]
        yq = []
        for z, g in zip(it["z"], gain):
            if t >= 1:
                yq.append(torch.round(z.detach() * g))
                continue
            y = M.soft_round(z * g, T)
            yq.append(M.soft_round(y + torch.randn_like(y) * sg, T))
        with torch.autocast(dev, torch.bfloat16):
            im, bits = M.forward(th, cfg, yq, yq, l)
        J = loss_of(x, im.float(), bits, l)[0]
        (J / (J.detach() + 3e-5)).mean().backward()
        if it["n"] >= a.skip:
            gn = torch.nn.utils.clip_grad_norm_(P, 2.0)
            if torch.isfinite(gn):
                opt.step()
            torch._foreach_lerp_(ema, [p.detach() for p in P], .002 if i > 2000 else .005)
        opt.zero_grad(set_to_none=True)
        if t < 1:
            it["o"].step()
        it["o"].zero_grad(set_to_none=True)
        it["n"] += 1
        if it["n"] >= a.visits:                 # cout final, latents vraiment arrondis
            with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
                y = [torch.round(z * g) for z, g in zip(it["z"], gain)]
                im, bits = M.forward(dict(zip(names, ema)), cfg, y, y, l)
                acc.append(torch.log(loss_of(x, im.float(), bits, l)[0] * 1e4 + .3).mean().item())
            pool[j] = new()
        guard(time.time() - t1)
        if (i + 1) % 1000 == 0:
            print(i + 1, f"lnJ {np.mean(acc or [0]):.4f} ({len(acc)}) {time.time() - t0:.0f}s {guard.temp}C "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f} Go", flush=True)
            acc = []
        if time.time() - tck > 300 or last:
            tck = time.time()
            torch.save(dict(i=i + 1, ema=ema + ana, p=[p.detach() for p in P], opt=opt.state_dict(),
                            cfg=cfg.dict(), sec=spent + time.time() - t0), a.out + ".tmp")
            os.replace(a.out + ".tmp", a.out + ".ck")
        if last:
            print("fin", i + 1, f"{time.time() - t0:.0f}s", flush=True)
            break


if __name__ == "__main__":
    main()
