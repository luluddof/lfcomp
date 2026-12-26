"""Reseau d'analyse : image -> latents de depart. Seul l'encodeur l'utilise."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import model as M


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        nn.init.zeros_(self.b.bias)
        self.b.weight.data *= 0.1

    def forward(self, x):
        return x + self.b(F.hardswish(self.a(F.hardswish(x))))


class Analysis(nn.Module):
    def __init__(self, cfg, width=(16, 32, 64, 96, 96, 96, 96), depth=(1, 1, 2, 2, 2, 1, 1)):
        super().__init__()
        self.cfg = cfg
        n = cfg.levels
        self.inp = nn.ModuleList(
            nn.Conv2d((width[k - 1] if k else 3) + cfg.nc(k) + 1, width[k], 3, padding=1)
            for k in range(n))
        self.down = nn.ModuleList(nn.Sequential(*[Res(width[k]) for _ in range(depth[k])]) for k in range(n))
        self.top = nn.ModuleList(nn.Conv2d(width[k + 1], 4 * width[k], 1) for k in range(n - 1))
        self.up = nn.ModuleList(nn.Sequential(*[Res(width[k]) for _ in range(depth[k])]) for k in range(n))
        self.out = nn.ModuleList(nn.Conv2d(width[k], cfg.nc(k), 3, padding=1) for k in range(n))
        for o in self.out:
            nn.init.zeros_(o.weight)
            nn.init.zeros_(o.bias)

    def forward(self, x, l):
        pyr = M.pyramid(x, self.cfg)
        st = (torch.exp2(l.float() / 8) * M.step(M.LAM0)).view(-1, 1, 1, 1)
        e, f = [], (x - 0.5) * 2
        for k, p in enumerate(pyr):
            if k:
                f = F.pad(f, (0, f.shape[3] % 2, 0, f.shape[2] % 2), mode="replicate")
                f = F.avg_pool2d(f, 2)
            f = self.down[k](self.inp[k](torch.cat([f, p * M.AMP, M._lmap(l, p, False)], 1)))
            e.append(f)
        ys = [None] * len(pyr)
        for k in range(len(pyr) - 1, -1, -1):
            f = e[k] if k == len(pyr) - 1 else \
                e[k] + M._shuffle(self.top[k](F.hardswish(f)), *e[k].shape[-2:])
            f = self.up[k](f)
            ys[k] = (pyr[k] + (self.out[k](F.hardswish(f)).float() / M.AMP).clamp(-.5, .5)) / (st * 2.0 ** -k)
        return ys
