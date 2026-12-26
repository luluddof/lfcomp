"""Activite des neurones du reseau d'analyse : part des hardswish bloques a 0 (entree < -3)."""
from outil import *
import torch.nn.functional as F
import lfcomp.analysis as A
cfg, th = C.load_prior(1); net = C.load_analysis(1, cfg, "cpu")
x = torch.from_numpy(image("t00")).permute(2, 0, 1)[None].float() / 255; S = {}
def hook(name):
    def f(m, i, o):
        a = i[0]; S[name] = (float((a.abs().amax((0, 2, 3)) == 0).float().mean()), float(a.std()), float(o.std()), float(o.min()), float(o.max()), float((o.amax((0, 2, 3)) < -3).float().mean()))
    return f
for n, m in net.named_modules():
    if isinstance(m, torch.nn.Conv2d): m.register_forward_hook(hook(n))
net(x, torch.tensor([0]))
print("couche : canaux d'entree toujours nuls | ecart type entree | sortie | min | max | canaux de sortie toujours < -3")
for k, v in S.items(): print(f"{k:12s} {100*v[0]:4.0f} %  {v[1]:.2e}  {v[2]:.2e}  {v[3]:9.2f} {v[4]:9.2f}  {100*v[5]:4.0f} %")
