"""Lecture des .lfc avec la copie figee du code, et sorties de l'ARM par symbole."""
import os, sys
os.environ.setdefault("NUMBA_NUM_THREADS", "4"); os.environ.setdefault("OMP_NUM_THREADS", "4")
SNAP = os.environ.get("LFCOMP_V1", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "archive_v1"))
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
sys.path.insert(0, SNAP)
import numba as nb, numpy as np, torch
if os.name == "nt":                                  # PC partage : priorite basse
    import ctypes
    _k = ctypes.windll.kernel32; _k.GetCurrentProcess.restype = ctypes.c_void_p
    _k.SetPriorityClass(ctypes.c_void_p(_k.GetCurrentProcess()), 0x4000)
torch.set_num_threads(4)
from lfcomp import codec as C, entropy as E, model as M

@nb.njit(cache=True)
def fine(lat, u1, pt, W1, b1, W2, b2, W3, b3, lev, gi, comp, use_abs, H2, mu, ls):
    """Comme E.model_level, mais garde les 20 activations et (mu, log2 b) sans arrondi."""
    h, w = lat.shape
    buf = np.zeros((h + E.PAD, w + 2 * E.PAD), np.int64)
    p1 = E._padded(u1)
    h1 = np.empty(b1.shape[1], np.int64); h2 = np.empty(b2.shape[0], np.int64)
    i = 0
    for y in range(h):
        for x in range(w):
            E._params(buf, p1, pt, y, x, E.CAUSAL, E.CROSS1, W1, b1, W2, b2, W3, b3, h1, h2, lev, gi, comp, use_abs)
            m = b3[gi, 0] / 4096.; s = b3[gi, 1] / 4096.
            for k in range(h2.shape[0]):
                a = E._act(h2[k] >> E.FP) / 4096.
                H2[i, k] = a
                m += W3[k, 0] / 4096. * a; s += W3[k, 1] / 4096. * a
            mu[i] = m; ls[i] = s
            buf[y + E.PAD, x + E.PAD] = lat[y, x]
            i += 1

def charge(img, lam="0.001"):
    """dict : tableaux par symbole, dans l'ordre de decodage. mu et ls sont NORMALISES (avant 2^lev)."""
    data = open(os.path.join(SNAP, f"kodim{img}_{lam}.lfc"), "rb").read()
    theta, lev, (h, w) = C.parse(data)
    cfg = C._cfg(); gr = cfg.grids; arm = C.int_arm(theta); net = E._net(arm)
    amax = int.from_bytes(data[6:8], "little")
    out = dict(n=[], mu=[], ls=[], H=[], g=[], lev=[], comp=[], x=[], w=[])
    for g in E.decode_order(gr):
        l = np.ascontiguousarray(lev[g], np.int64); hh, ww = l.shape; N = l.size
        u1, pt = E._contexts(lev, gr, g, hh, ww)
        H = np.empty((N, cfg.arm)); mu = np.empty(N); ls = np.empty(N)
        fine(l, u1, pt, *net, gr[g][0], g, gr[g][1], cfg.use_abs, H, mu, ls)
        out["n"].append(l.ravel()); out["mu"].append(mu); out["ls"].append(ls); out["H"].append(H)
        for k, v in (("g", g), ("lev", gr[g][0]), ("comp", gr[g][1]), ("w", ww)): out[k].append(np.full(N, v))
        out["x"].append(np.tile(np.arange(ww), hh))
    r = {k: np.concatenate(v) for k, v in out.items()}
    s, f, per = E.model_latents(lev, gr, arm, amax, cfg.use_abs)
    r.update(base=E.PROB_BITS - np.log2(f), total=len(data), per=np.array(per) / 8, gr=gr, amax=amax,
             theta=theta, lat=lev, W3=theta["arm.W3"].numpy().astype(float), b3=theta["arm.b3"].numpy().astype(float), px=h * w)
    return r
