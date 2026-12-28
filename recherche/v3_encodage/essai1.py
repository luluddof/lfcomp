"""Controle : memes valeurs et gradients que l'original ; temps par pas."""
from rapide import *
x = photo("t00")
tr = Rapide(x, 1e-3); torch.manual_seed(1)
ys = [torch.round(y + .3 * torch.randn_like(y)).detach().requires_grad_() for y in tr.ys()]
P = [tr.th[k].requires_grad_() for k in tr.tun]
a = tr.loss(ys)[0]; ga = torch.autograd.grad(a, ys + P)
b = tr.perte(ys); gb = torch.autograd.grad(b, ys + P)
print("lnJ", math.log(a.item() * 1e4), math.log(b.item() * 1e4))
for n, u, v in zip([f"y{k}" for k in range(7)] + tr.tun, ga, gb): print(n, "ecart grad %.4f" % ((u - v).norm() / u.norm()).item(), end="; ")
print(); [p.requires_grad_(False) for p in P]
for gr in (False, True):
    for poids in (True, False):
        tr.graphe = gr; go, lr, T, sg, Jv, sort, flat, nz = tr.prepare(poids, True)
        for n in (30, 80):
            t = sync(); [go() for _ in range(n)]; d = (sync() - t) / n * 1e3
        print("graphe", gr, "poids", poids, "%.1f ms/pas" % d, "Go", torch.cuda.max_memory_allocated() / 1e9, flush=True)
