"""Apprend les reseaux communs du codec (et le reseau d'analyse de l'encodeur).

Reprise automatique apres une coupure. Le PC doit etre sur secteur, et le calcul
ralentit quand la carte graphique chauffe.
"""
import argparse
import json
import math
import os
import subprocess
import time

import numpy as np
import torch
from PIL import Image

from . import model as M
from .analysis import Analysis

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Guard:
    """Temperature et alimentation. Rend le temps de pause a ajouter a chaque pas."""

    def __init__(self, limit=81):
        self.limit, self.t, self.delay, self.temp = limit, 0, 0.0, 0

    def __call__(self, dt):
        if time.time() - self.t > 4:
            self.t = time.time()
            self.temp = int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                                            "--format=csv,noheader"], capture_output=True, text=True).stdout or 0)
            while self.temp > 87 or not on_ac():
                time.sleep(4)
                self.temp = int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                                                "--format=csv,noheader"], capture_output=True, text=True).stdout or 0)
            self.delay = min(2.0, max(0.0, 0.15 * (self.temp - self.limit)))
        if self.delay:
            time.sleep(self.delay * dt)


def on_ac():
    if os.name != "nt":
        return True
    import ctypes

    class S(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("f", ctypes.c_ubyte * 3), ("t", ctypes.c_ulong * 2)]
    s = S()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
    return s.ac != 0


class Crops:
    def __init__(self, seed):
        self.idx = json.load(open(ROOT + "/data/train.json"))
        self.d = np.memmap(ROOT + "/data/train.u8", np.uint8, "r")
        self.r = np.random.default_rng(seed)

    def __call__(self, b, s):
        out = np.empty((b, s, s, 3), np.uint8)
        for i in range(b):
            o, h, w = self.idx[self.r.integers(len(self.idx))]
            while min(h, w) < s:                # photo trop petite : une autre
                o, h, w = self.idx[self.r.integers(len(self.idx))]
            y, x = self.r.integers(h - s + 1), self.r.integers(w - s + 1)
            a = self.d[o:o + h * w * 3].reshape(h, w, 3)[y:y + s, x:x + s]
            if self.r.random() < .5:
                a = a[:, ::-1]
            if self.r.random() < .25:
                a = a.transpose(1, 0, 2)
            out[i] = a
        return out


def loss_of(x, y, bits, l):
    npx = x.shape[-1] * x.shape[-2]
    mse = (x - y).square().flatten(1).mean(1)
    lam = M.LAM0 * torch.exp2(l.float() / 4)
    return mse + lam * bits / npx, mse, bits / npx


def evaluate(th, net, cfg, ims, lcs=(-7, 0, 6, 13)):
    """lnJ moyen (x1e4) par lambda, latents arrondis, sans reglage par image."""
    r = np.zeros((len(ims), len(lcs)))
    with torch.no_grad():
        for i, x in enumerate(ims):
            for j, lc in enumerate(lcs):
                l = torch.tensor([lc], device=x.device)
                with torch.autocast("cuda", torch.bfloat16):
                    ys = [torch.round(y) for y in net(x, l)]
                    im, bits = M.forward(th, cfg, ys, ys, l)
                r[i, j] = math.log(1e4 * loss_of(x, im.float().clamp(0, 1), bits, l)[0].item())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--init", help="point de reprise d'une etape precedente")
    ap.add_argument("--relax", action="store_true",
                    help="arrondi doux + bruit, le meme pour l'image et pour le debit")
    ap.add_argument("--every", type=int, default=2500, help="pas entre deux evaluations")
    ap.add_argument("--stop", type=int, default=0, help="arret avant la fin (essai)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    cfg = M.Config(**eval(a.cfg))
    th = {k: v.requires_grad_() for k, v in M.init_theta(cfg, 0, dev).items()}
    net = Analysis(cfg).to(dev)
    P = list(th.values()) + list(net.parameters())
    opt = torch.optim.Adam(P, lr=a.lr, betas=(0.9, 0.99), eps=1e-9, fused=True)
    ema = [p.detach().clone() for p in P]
    i0 = 0
    if a.init and not os.path.exists(a.out + ".ck"):
        c = torch.load(a.init, map_location=dev, weights_only=False)
        ema = c["ema"]
        with torch.no_grad():
            for p, q in zip(P, ema):
                p.copy_(q)
        ema = [e.clone() for e in ema]
    if os.path.exists(a.out + ".ck"):
        c = torch.load(a.out + ".ck", map_location=dev, weights_only=False)
        for p, q in zip(P, c["p"]):
            p.data.copy_(q)
        ema, i0 = c["ema"], c["i"]
        opt.load_state_dict(c["opt"])
        print("reprise a", i0, flush=True)
    print("poids du decodeur", sum(v.numel() for v in th.values()), "analyse",
          sum(p.numel() for p in net.parameters()), flush=True)
    data, guard = Crops(1 + i0), Guard()
    dev_ims = [torch.from_numpy(np.array(Image.open(f"{ROOT}/data/clic_dev/t{i:02d}.png"))).to(dev)
               .permute(2, 0, 1)[None].float() / 255 for i in range(8)]
    t0 = tck = time.time()
    acc, end = [], a.stop or a.steps

    def save(i):
        torch.save(dict(p=[p.detach() for p in P], ema=ema, i=i, opt=opt.state_dict(), cfg=cfg.dict()), a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out + ".ck")

    def ev(i):
        old = [p.detach().clone() for p in P]
        with torch.no_grad():
            for p, e in zip(P, ema):
                p.copy_(e)
            r = evaluate(th, net, cfg, dev_ims)
            for p, e in zip(P, old):
                p.copy_(e)
        print(f"== {i} lnJ {r.mean():.4f} {np.round(r.mean(0), 3)} {time.time() - t0:.0f}s "
              f"{guard.temp}C pause {guard.delay:.2f}", flush=True)

    for i in range(i0, end):
        t1 = time.time()
        w = min(1, (i + 1) / 500)
        t = i / a.steps
        for g in opt.param_groups:
            g["lr"] = a.lr * w * (1 if t < .4 and not a.relax else 0.5 * (1 + math.cos(math.pi * (t if a.relax else (t - .4) / .6))) * .99 + .01)
        x = torch.from_numpy(data(a.batch, a.size)).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
        l = torch.randint(-10, 18, (a.batch,), device=dev)
        with torch.autocast("cuda", torch.bfloat16):
            ys = net(x, l)
            if a.relax:
                T, sg = .25 - .13 * t, .22 - .05 * t
                yr = yb = [M.soft_round(M.soft_round(y, T) + torch.randn_like(y) * sg, T) for y in ys]
            else:       # attention : a la longue, l'analyse exploite l'ecart entre yr et yb
                yr = [M.ste_round(y) for y in ys]
                yb = [y + torch.rand_like(y) - .5 for y in ys]
            im, bits = M.forward(th, cfg, yr, yb, l)
        J, mse, bpp = loss_of(x, im.float(), bits, l)
        L = (J / (J.detach() + 3e-5)).mean()
        L.backward()
        gn = torch.nn.utils.clip_grad_norm_(P, 2.0)
        if torch.isfinite(gn):
            opt.step()
        opt.zero_grad(set_to_none=True)
        torch._foreach_lerp_(ema, [p.detach() for p in P], min(.001, 1) if i > 2000 else .01)
        if i % 20 == 0:
            acc.append(torch.log(J.detach() * 1e4 + .3).mean().item())
        guard(time.time() - t1)
        if (i + 1) % 250 == 0:
            print(i + 1, f"lnJ {np.mean(acc):.4f} grad {gn.item():.2f} {time.time() - t0:.0f}s", flush=True)
            acc = []
        if (i + 1) % a.every == 0 or i + 1 == end:
            ev(i + 1)
        if time.time() - tck > 300 or i + 1 == end:
            save(i + 1)
            tck = time.time()


if __name__ == "__main__":
    main()
