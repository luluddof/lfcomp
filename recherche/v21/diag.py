"""Enjeu du point de depart : meme reglage (1000 it.) depuis 3 departs, puis regle long."""
from outil import *
import json
F = "data/runs/v21/diag.jsonl"
done = {(r["im"], r["cas"]) for r in map(json.loads, open(F))} if os.path.exists(F) else set()
def go(n, cas, it, z=None, **hp):
    t = time.time(); tr = C.Trainer(image(n), 1e-3, **hp)
    if z is not None: tr.z = [(y / tr.hp["lev"] ** k).clone().requires_grad_() for k, y in enumerate(z)]
    y0 = [y.detach().clone() for y in tr.ys()]
    with torch.no_grad(): j0 = math.log(1e4 * tr.loss([torch.round(y) for y in y0])[0].item())
    tr.fit(it); lj, o, p = cout(tr)
    r = dict(im=n, cas=cas, it=it, j0=round(j0, 4), lnJ=round(lj, 4), octets=o, psnr=round(p, 3), s=round(time.time() - t),
             ecart=[round(float((a - b).abs().mean()), 3) for a, b in zip(y0, tr.y)], rms=[round(float(b.square().mean().sqrt()), 2) for b in tr.y])
    print(json.dumps(r), flush=True); open(F, "a").write(json.dumps(r) + "\n")
    return tr
for n in sys.argv[1].split(","):
    if (n, "analyse") not in done: go(n, "analyse", 1000)
    if (n, "pyramide") not in done:
        x = torch.from_numpy(image(n)).cuda().permute(2, 0, 1)[None].float() / 255; cfg = C.load_prior(1)[0]
        go(n, "pyramide", 1000, [p / (M.step(1e-3) * 2. ** -k) for k, p in enumerate(M.pyramid(x, cfg))])
    # long sans reglage des poids : ses latents sont les meilleurs possibles pour les reseaux communs
    if (n, "longSP->1000") not in done:
        tr = go(n, "longSP", 2000, tune=False); go(n, "longSP->1000", 1000, tr.y)
