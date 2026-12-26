"""5. Moins de bits pour les poids de l'ARM, si le melange adapte ?"""
from commun import *
import melange as MX
par = (.001, 4095, 255, .4, .001)
def cout_poids(q, th):
    tot = 0; new = {}
    for k in ("arm.W1", "arm.b1", "arm.W2", "arm.b2", "arm.W3", "arm.b3"):
        v = np.round(th[k].double().numpy() * 2. ** q[k]); vi = v.astype(np.int64).ravel()
        tot += (E.best_scale(vi, C.NET_AMAX)[1] + 11) / 8; new[k] = v / 2. ** q[k]
    return tot, new
for img in sys.argv[1].split(","):
    d = charge(img); T = d["total"]; th = d["theta"]; q0 = {}
    for k in ("arm.W1", "arm.b1", "arm.W2", "arm.b2", "arm.W3", "arm.b3"):
        v = th[k].double().numpy(); q0[k] = next(q for q in range(13) if np.allclose(v * 2 ** q, np.round(v * 2 ** q), atol=1e-6))
    ref = None
    for dq in (0, -1, -2):
        q = {k: max(0, q0[k] + (dq if k in ("arm.W1", "arm.W2") else 0)) for k in q0}; o, new = cout_poids(q, th)
        a = {k[4:]: np.round(v * 4096).astype(np.int64) for k, v in new.items()}; net = E._net(a); gr = d["gr"]
        s, f, _ = E.model_latents(d["lat"], gr, a, d["amax"], C._cfg().use_abs); b0 = (22 - np.log2(f)).sum() / 8
        d2 = dict(d); hs = []; ms = []; lss = []
        for g in E.decode_order(gr):
            l = np.ascontiguousarray(d["lat"][g], np.int64); hh, ww = l.shape; u1, pt = E._contexts(d["lat"], gr, g, hh, ww)
            H = np.empty((l.size, 20)); mu = np.empty(l.size); ls = np.empty(l.size); fine(l, u1, pt, *net, gr[g][0], g, gr[g][1], C._cfg().use_abs, H, mu, ls); ms.append(mu); lss.append(ls)
        d2["mu"], d2["ls"] = np.concatenate(ms), np.concatenate(lss); b1 = MX.lance(d2, par)[0].sum() / 8
        if ref is None: ref = (o + b0); print(f"kodim{img} : pas d'origine {q0}")
        print(f"  W1,W2 : {dq:+d} bit : ARM {o:.0f} o ; total ARM+latents sans melange {100*(o+b0-ref)/T:+.2f} %, avec melange {100*(o+b1-ref)/T:+.2f} %", flush=True)
