"""Decode les 24 fichiers v2 : image, et bits par latent."""
from outils import *
import time, torch
torch.set_num_threads(2)
from lfcomp import codec, model as M
for im in IMS:
    x = orig(im)
    for lam in LAMS:
        f = os.path.join(CACHE, f"v2_{im}_{lam}.npz")
        if os.path.exists(f): continue
        t = time.time()
        d = open(os.path.join(RAC, "bench/results/lfc/lfcomp2_1000", f"{im}_{lam}.lfc"), "rb").read()
        cfg, th, ys, mus, lss, li = codec.parse(d)
        with torch.no_grad():
            y = M.synth(th, cfg, ys, mus, lss, torch.tensor([li]))
        rec = (y[0].permute(1, 2, 0) * 255).round().clamp(0, 255).byte().numpy()
        o = dict(rec=rec, n=len(d), li=li)
        tot = 0
        for k in range(cfg.levels):
            b = M.laplace_bits(ys[k], mus[k], lss[k])[0].numpy()
            o[f"y{k}"], o[f"b{k}"] = ys[k][0].numpy().astype(np.int16), b.astype(np.float32)
            o[f"m{k}"], o[f"s{k}"] = mus[k][0].numpy().astype(np.float32), lss[k][0].numpy().astype(np.float32)
            tot += b.sum() / 8
        np.savez_compressed(f, **o)
        print(im, lam, "octets", len(d), "latents %.0f" % tot, "psnr %.3f" % psnr(x, rec), "%.1fs" % (time.time() - t), flush=True)
