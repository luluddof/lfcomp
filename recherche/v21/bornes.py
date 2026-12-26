"""Plus grand entier de contexte sur de vraies photos (latents simples, sans reglage)."""
from outil import *
from lfcomp import entropy as E
for pid in (1, 2):
    cfg, th = C.load_prior(pid)
    for i in range(8):
        x = torch.from_numpy(image(f"t{i:02d}")).permute(2, 0, 1)[None].float() / 255; mx = 0
        for li in (-7, 13):
            la = [torch.round(q / (M.step(M.lam_of(li)) * 2. ** -k))[0].numpy().astype(np.int64) for k, q in enumerate(M.pyramid(x, cfg))]
            def cd(k, c, b, n):
                global mx; mx = max(mx, np.abs(b).max()); return (la[k][c],) + E.model_grid(la[k][c], b, E.CAUSAL, *n, k, 999, E.INV_SCALE, E.EXPNEG)[2:]
            C.walk(th, cfg, 512, 768, li, cd)
        print(pid, i, "max / 2^30 = %.2g" % (mx / 2**30))
