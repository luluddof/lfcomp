"""Juge rapide des reseaux : t00-t07 par lots de 4, reglage des latents seuls, debit calcule (pas de fichier).
juge2.py iterations nom=point_de_reprise ... ; resultats dans data/runs/v21/juge2.json"""
from outil import *
import json
F = "data/runs/v21/juge2.json"; R = json.load(open(F)) if os.path.exists(F) else {}
it = int(sys.argv[1]); g = Guard(); dev = "cuda"
LC = [0, 6, -7, 13, 6, 0, 13, -7]           # un lambda par photo, 2 photos par lambda
def juge(ck, j):
    c = torch.load(ck, map_location=dev, weights_only=False); cfg = M.Config(**c["cfg"]); names = list(cfg.shapes())
    th = dict(zip(names, c["ema"][:len(names)])); torch.manual_seed(0)
    x = torch.from_numpy(np.stack([image(f"t{i:02d}") for i in j])).to(dev).permute(0, 3, 1, 2).float() / 255
    l = torch.tensor([LC[i] for i in j], device=dev); lam = 1e-3 * 2. ** (l / 4); st = torch.sqrt(8.66 * lam).view(-1, 1, 1, 1)
    z = [(p / (st * 2. ** -k) / 1.5 ** k).detach().requires_grad_() for k, p in enumerate(M.pyramid(x, cfg))]
    o = torch.optim.Adam(z, betas=(.8, .95), eps=1e-12, fused=True)
    def J(ys):
        with torch.autocast(dev, torch.bfloat16): im, b = M.forward(th, cfg, ys, ys, l)
        return (im.float() - x).square().flatten(1).mean(1) + lam * b / x[0, 0].numel()
    for i in range(it):
        t0 = time.time(); t = i / it; o.param_groups[0]["lr"] = .05 * C._cos(1., .02, t); T, s = .25 - .17 * t, .22 - .07 * t
        q = []
        for k, a in enumerate(z):
            y = M.soft_round(a * 1.5 ** k, T); q.append(M.soft_round(y + torch.randn_like(y) * s, T))
        torch.log(J(q)).sum().backward(); o.step(); o.zero_grad(set_to_none=True); g(time.time() - t0)
    with torch.no_grad(): return torch.log(1e4 * J([torch.round(a * 1.5 ** k) for k, a in enumerate(z)])).tolist()
for a in sys.argv[2:]:
    nom, ck = a.split("="); key = f"{nom}@{it}"; t = time.time()
    if key not in R:
        R[key] = juge(ck, range(4)) + juge(ck, range(4, 8)); json.dump(R, open(F, "w"))
    ref = R.get(f"v2@{it}", R[key]); d = np.array(R[key]) - ref
    print(f"JUGE {key} lnJ {np.mean(R[key]):.4f} contre v2 {d.mean():+.4f} {np.round(d, 3)} {torch.cuda.max_memory_allocated()/1e9:.1f} Go {time.time()-t:.0f}s", flush=True)
