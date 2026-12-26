"""Temps de decodage CPU : reseau v2 contre reseau elargi (latents simples de la photo t00)."""
from outil import *
import lfcomp.codec as C
for nom, ck in (("v2", "data/runs/m4.ck2"), ("elargi", "data/runs/v21/large4.ck")):
    c = torch.load(ck, map_location="cpu", weights_only=False); cfg = M.Config(**c["cfg"]); p = f"data/runs/v21/{nom}.npz"
    C.save_prior(p, cfg, dict(zip(cfg.shapes(), c["ema"]))); cfg, th = C.load_prior(p); C._CACHE[os.path.join(C.HERE, "priors", "d90.npz")] = cfg, th
    x = torch.from_numpy(image("t00")).permute(2, 0, 1)[None].float() / 255
    lat = [torch.round(q / (M.step(1e-3) * 2. ** -k))[0].numpy().astype(np.int64) for k, q in enumerate(M.pyramid(x, cfg))]
    t = time.time(); r = C.walk(th, cfg, 512, 768, 0, lambda k, c_, b, n: (lat[k][c_],) + C.E.model_grid(lat[k][c_], b, C.E.CAUSAL, *n, k, 999, C.E.INV_SCALE, C.E.EXPNEG)[2:]); t1 = time.time()
    r = C.walk(th, cfg, 512, 768, 0, lambda k, c_, b, n: (lat[k][c_],) + C.E.model_grid(lat[k][c_], b, C.E.CAUSAL, *n, k, 999, C.E.INV_SCALE, C.E.EXPNEG)[2:]); t2 = time.time()
    with torch.no_grad(): M.synth(th, cfg, *r, torch.tensor([0]))
    print(nom, os.path.getsize(p), "octets ; entropie %.1f s, synthese %.1f s" % (t2 - t1, time.time() - t2))
