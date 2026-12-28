"""encode plus rapide. L'encodeur connait deja tous les latents : le contexte se calcule sur la carte
(entiers exacts en float64) et les lignes de chaque grille se calculent en parallele. Memes entiers, memes octets."""
from outils import *
import numba as nb, struct
import quant
from lfcomp.entropy import _params, _cdf, PAD, F1, MU_Q
MU1 = 0

@nb.njit(cache=True, parallel=True)
def grille_par(lat, base, causal, W1, W2, b2, W3, o, lev, amax, inv_scale, expneg):
    """Comme entropy.model_grid, une tache par ligne."""
    h, w = lat.shape; unit = F1 / (1 << lev); lim = (amax + 1) * MU_Q
    buf = np.zeros((h + PAD, w + 2 * PAD))
    for y in range(h):
        for x in range(w): buf[y + PAD, x + PAD] = lat[y, x] * unit
    st, fr = np.empty((h, w), np.int64), np.empty((h, w), np.int64)
    mus, sis = np.empty((h, w), np.int64), np.empty((h, w), np.int64)
    for y in nb.prange(h):
        h1, h2 = np.empty(W2.shape[0]), np.empty(W2.shape[0])
        for x in range(w):
            mu, si = _params(buf, base, y, x, causal, W1, W2, b2, W3, o, h1, h2, lev)
            mu = max(-lim, min(lim, mu)); mus[y, x], sis[y, x] = mu, si
            n = lat[y, x]; lo = _cdf(n, mu, inv_scale[si], amax, expneg)
            st[y, x] = lo; fr[y, x] = _cdf(n + 1, mu, inv_scale[si], amax, expneg) - lo
    return st, fr, mus, sis

T = {}
def top(n, t): T[n] = T.get(n, 0) + time.perf_counter() - t

@torch.no_grad()
def lois(cur, cfg, h, w, li, lat, amax, dev):
    """Rend, dans l'ordre de decodage, (k, c, st, fr, mu, si)."""
    ti0 = C._int(cur); ti = {k: v.to(dev) for k, v in ti0.items()}; l = torch.tensor([li], device=dev)
    ys = [torch.from_numpy(a)[None].double().to(dev) for a in lat]; sh = M.level_shapes(h, w, cfg.levels)
    G = P = None; j = len(cfg.grids)
    for k in range(cfg.levels - 1, -1, -1):
        t = time.perf_counter()
        B0 = M.base_h1(ti, cfg, ys[k], l, k, P, True); p, nh = f"ar{cfg.s(k)}.", cfg.nh; j -= cfg.nc(k); bases = []
        for c in range(cfg.nc(k)):
            b = B0[:, c * nh:(c + 1) * nh] + (M.cross(ti, cfg, ys[k], k, c, True) if c else 0)
            bases.append(b[0].permute(1, 2, 0).contiguous().cpu().numpy())
        if k: G, P = M.split_context(cfg, M.context(ti, cfg, ys, l, k, G, True), k - 1, *sh[k - 1])
        top("contexte", t); t = time.perf_counter()
        for c in range(cfg.nc(k)):
            r = slice(c * nh, (c + 1) * nh)
            net = tuple(np.ascontiguousarray(v.numpy()) for v in (ti0[p + "W1"][r].permute(2, 1, 0), ti0[p + "W2"][r].t(),
                        ti0[p + "b2"][r], ti0[p + "W3"][2 * c:2 * c + 2], ti0["ar.o"][j + c]))
            yield (k, c) + grille_par(lat[k][c], bases[c], E.CAUSAL, *net, k, amax, E.INV_SCALE, E.EXPNEG)
        top("lois", t)

def encode(self, dev_ctx=None):
    t = time.perf_counter(); cur, plan = quant.quantize(self); top("quantize", t)
    lat = [y[0].cpu().numpy().astype(np.int64) for y in self.y]; amax = max(1, max(int(np.abs(a).max()) for a in lat))
    S, F, S2, F2, mod = [], [], [], [], mixing.Modele()
    for k, c, st, fr, mu, si in lois(cur, self.cfg, self.h, self.w, self.li, lat, amax, dev_ctx or self.dev):
        S.append(st.ravel()); F.append(fr.ravel()); t = time.perf_counter()
        a, b = mod.encode(lat[k][c], mu, si, k, c, amax); S2.append(a); F2.append(b); top("melange", t)
    bw, groups = C.BitWriter(), []
    for k in self.tun:
        bw.put(k in plan, 1)
        if k in plan:
            q, si, vi = plan[k]; bw.put(q, 4); bw.put(si, 7); groups.append((vi, si, None))
    head = struct.pack(C.HEAD, C.MAGIC, self.pid, self.li, self.w, self.h, amax) + bw.bytes(); t = time.perf_counter()
    d1 = head + E.encode_stream(groups, C.NET_AMAX, np.concatenate(S), np.concatenate(F))
    d2 = bytes([C.MAGIC_MIX]) + head[1:] + E.encode_stream(groups, C.NET_AMAX, np.concatenate(S2), np.concatenate(F2)); top("rans", t)
    return min(d1, d2, key=len)
