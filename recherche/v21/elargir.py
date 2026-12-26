"""Elargit les reseaux du decodeur SANS changer leur fonction : les nouveaux canaux ont des sorties nulles.
elargir.py depart.ck sortie.ck "nh=64,fc=64,gc=16,sc=(24,48,64,64)" """
import sys; sys.path.insert(0, ".")
import torch
from lfcomp import model as M

def seg(pairs, shuffle=1):
    """Indices anciens pour chaque nouvel indice (-1 = nouveau). pairs : (ancien, nouveau) par bloc."""
    out, o = [], 0
    for a, b in pairs:
        out += [o + i if i < a else -1 for i in range(b)]; o += a
    return [x if x < 0 else x for x in out] if shuffle == 1 else [(-1 if x < 0 else x * shuffle + r) for x in out for r in range(shuffle)]

def axes(k, a, b):
    """(lignes, colonnes) : correspondance pour le tenseur k, de la config a vers b."""
    if k == "up": return None, None
    p, d = k.split(".", 1); same = lambda n: seg([(n, n)])
    s = int(p[2]) if p.startswith("ar") and p != "ar" else int(k[-1]) if k[-1].isdigit() else 0
    F, G = (a.fc, b.fc), (a.gc, b.gc); H = (a.nh, b.nh)
    if p == "ent":
        if d.startswith("in") : return seg([F]), seg([G, (2 * a.nc(s) + 1,) * 2])
        if d.startswith("m"): return seg([F]), seg([F])
        t = int(k[-1]); n = 3 if t >= a.kc else 1
        return seg([G] + [H] * n, 4), seg([F])
    if p.startswith("ar") and p != "ar":
        n = a.nc(s)
        if d[0] == "X": return seg([H]), None
        if d == "W3": return same(2 * n), seg([H])
        return seg([H] * n), seg([H]) if d == "W2" else None
    if p == "syn" and d not in ("lin", "b"):
        if d == "out": return same(3), seg([(a.sc[0], b.sc[0])])
        S = (a.sc[s], b.sc[s])
        if d.startswith("inb"): return seg([S]), None
        if d.startswith("in"): return seg([S]), seg([S, (3 * a.nc(s) + 1,) * 2])
        if d.startswith("r"): return seg([S]), seg([S])
        if d.startswith("up"):
            u, t = int(k[-2]), int(k[-1]); return seg([(a.sc[t], b.sc[t])], 4), seg([(a.sc[u], b.sc[u])])
    return None, None

def widen(th, a, b, seed=1):
    new = M.init_theta(b, seed); out = {}
    for k, sh in b.shapes().items():
        r, c = axes(k, a, b); w = new[k].clone()
        assert tuple(w.shape) == tuple(sh)
        r = torch.tensor(r if r is not None else range(sh[0])); ro = r >= 0
        assert len(r) == sh[0] and int(r.max()) + 1 == th[k].shape[0], (k, sh, th[k].shape)
        if w.dim() == 1 or c is None: w[ro] = th[k][r[ro]]
        else:
            c = torch.tensor(c); co = c >= 0
            assert len(c) == sh[1] and int(c.max()) + 1 == th[k].shape[1], (k, sh, th[k].shape)
            x = w[ro]; x[:, ~co] = 0; x[:, co] = th[k][r[ro]][:, c[co]]; w[ro] = x
        out[k] = w
    return out

if __name__ == "__main__":
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    a = M.Config(**ck["cfg"]); b = M.Config(**{**ck["cfg"], **eval("dict(%s)" % sys.argv[3])})
    names = list(a.shapes()); th = {k: v.cpu() for k, v in zip(names, ck["ema"])}; tb = widen(th, a, b)
    x = torch.rand(1, 3, 128, 192); l = torch.tensor([2])
    ys = [torch.round(p / (M.step(1e-3) * 2. ** -k)) for k, p in enumerate(M.pyramid(x, a))]
    with torch.no_grad(): A, B = M.forward(th, a, ys, ys, l), M.forward(tb, b, ys, ys, l)
    print("ecart image %.1e, bits %.1e sur %.0f" % (float((A[0] - B[0]).abs().max()), float(A[1] - B[1]), float(A[1])), "poids", sum(v.numel() for v in th.values()), "->", sum(v.numel() for v in tb.values()))
    torch.save(dict(ema=[tb[k] for k in b.shapes()] + [v.cpu() for v in ck["ema"][len(names):]], cfg=b.dict(), i=0), sys.argv[2])
