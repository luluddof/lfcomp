"""Temps par pas et memoire : lots, tailles, optimiseurs, reseau elargi. Et controle de SOAP."""
from outil import *
from lfcomp.soap import Soap
x0 = torch.randn(64, 24, 9).cuda(); s = Soap([torch.nn.Parameter(torch.zeros(64, 24, 3, 3).cuda())])
Q = [torch.linalg.qr(torch.randn(n, n).cuda())[0] for n in x0.shape]
print("aller-retour rotation", float((s._rot(s._rot(x0, Q), Q, True) - x0).abs().max()))
for ck in ("data/runs/m4.ck2", "data/runs/v21/large0.ck"):
    c = torch.load(ck, map_location="cuda", weights_only=False); cfg = M.Config(**c["cfg"])
    for b, sz in ((2, 448), (4, 448), (4, 512)):
        for on in ("adam", "soap") if (b, sz) == (4, 448) else ("adam",):
            th = {k: v.clone().requires_grad_() for k, v in zip(cfg.shapes(), c["ema"])}; P = list(th.values())
            opt = Soap(P, 0.) if on == "soap" else torch.optim.Adam(P, lr=0., fused=True)
            x = torch.rand(b, 3, sz, sz).cuda(); l = torch.zeros(b, dtype=torch.long).cuda()
            y = [(p / (M.step(1e-3) * 2. ** -k)).requires_grad_() for k, p in enumerate(M.pyramid(x, cfg))]
            torch.cuda.reset_peak_memory_stats()
            for i in range(26):
                if i == 5: torch.cuda.synchronize(); t = time.time()
                with torch.autocast("cuda", torch.bfloat16): im, bits = M.forward(th, cfg, y, y, l)
                ((im.float() - x).square().mean() + 1e-3 * bits.sum() / sz / sz).backward(); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); dt = (time.time() - t) / 21
            print(ck[-10:], b, sz, on, "%.0f ms/pas  %.1f Mpx/s  %.1f Go" % (dt * 1e3, b * sz * sz / dt / 1e6, torch.cuda.max_memory_allocated() / 1e9), flush=True)
