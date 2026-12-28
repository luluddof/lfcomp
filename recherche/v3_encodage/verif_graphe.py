"""Controles du graphe rejoue : bruit neuf a chaque pas, pas et temperatures, etat d'Adam, trajectoire a bruit impose."""
from rapide import *
g = Garde(); x = photo("t00"); lam = M.lam_of(13); N = 1000
# 1. bruit
tr = Rapide(x, lam, moteur="origine"); tr.temoin = torch.zeros(200000, device="cuda")
go, lr, T, sg, Jv, sort, flat, nz = tr.prepare(False, True); B = []
for _ in range(12): go(); B.append(tr.temoin.clone())
B = torch.stack(B); c = torch.corrcoef(B) - torch.eye(12, device="cuda")
print("bruit : correlation max entre pas %.4f (attendu ~0.01), moyenne %.4f, ecart type %.4f, max %.2f" % (c.abs().max(), B.mean(), B.std(), B.abs().max()))
# 2 et 3. trajectoire : bruit impose, boucle ecrite comme Trainer.fit contre graphe
def boucle_origine(tr, bruits, pas_max):
    z = [a.detach().clone().requires_grad_() for a in tr.z]; hp = tr.hp
    o = torch.optim.Adam([{"params": z}], lr=1e-3, betas=(.8, .95), eps=1e-12, fused=True); H = []
    for i in range(pas_max):
        if i % 5 == 4: torch.cuda.synchronize(); g(.9)
        t = i / N; o.param_groups[0]["lr"] = hp["lr_lat"] * C._cos(1., hp["lr_end"], t)
        Tt, s = hp["T0"] + (hp["T1"] - hp["T0"]) * t, hp["s0"] + (hp["s1"] - hp["s0"]) * t; q = []; j = 0
        for k, a in enumerate(z):
            y = M.soft_round(a * hp["lev"] ** k, Tt); b = bruits(i)[j:j + a.numel()].view(a.shape); j += a.numel()
            q.append(M.soft_round(y + b * s, Tt))
        L = tr.loss(q)[0]; torch.log(L).backward(); o.step(); o.zero_grad(set_to_none=True)
        if i + 1 in JAL: H.append((torch.cat([a.detach().flatten() for a in z]), *[torch.cat([o.state[a][n].flatten() for a in z]) for n in ("exp_avg", "exp_avg_sq")], L.item()))
    return H
JAL = (1, 2, 5, 20, 100); nz = sum(a.numel() for a in tr.z)
def bruits(i): return torch.randn(nz, device="cuda", generator=torch.Generator("cuda").manual_seed(1000 + i))
ref = boucle_origine(C.Trainer(x, lam), bruits, 100); ref2 = boucle_origine(C.Trainer(x, lam), bruits, 100)
def ecart(H, nom):
    for n, a, b in zip(JAL, ref, H):
        print(nom, "pas", n, "ecart latents moyen %.2e max %.2e | m rel %.2e | v rel %.2e | J %.7f %.7f" % ((a[0] - b[0]).abs().mean(), (a[0] - b[0]).abs().max(),
              (a[1] - b[1]).norm() / a[1].norm(), (a[2] - b[2]).norm() / a[2].norm(), a[3], b[3]), flush=True)
ecart(ref2, "original refait")
for mot, f32 in (("origine", False), ("rapide", False), ("rapide", True)):
    tr = Rapide(x, lam, moteur=mot, f32=f32); tr.bruit = torch.zeros(nz, device="cuda"); hp = tr.hp
    go, lr, T, sg, Jv, sort, flat, nz = tr.prepare(False, True); H = []
    for i in range(100):
        if i % 10 == 9: torch.cuda.synchronize(); g(.5)
        t = i / N; c = C._cos(1., hp["lr_end"], t); lr.copy_(torch.tensor([hp["lr_lat"] * c, hp["lr_net"] * c]))
        T.fill_(hp["T0"] + (hp["T1"] - hp["T0"]) * t); sg.fill_(hp["s0"] + (hp["s1"] - hp["s0"]) * t)
        tr.bruit.copy_(bruits(i)); go()
        if i + 1 in JAL: H.append((flat.clone(), tr._adam[0].clone(), tr._adam[1].clone(), Jv.item()))
    ecart(H, f"graphe {mot} f32={f32}")
