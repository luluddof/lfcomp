"""2d. Second reseau, appris EN LIGNE par le decodeur sur les symboles deja lus (0 octet envoye).

Il corrige (mu, log2 b) de l'ARM a partir d'un voisinage plus large. Causalite : les symboles sont pris
par lots de B dans l'ordre de decodage ; les poids du lot ne dependent que des lots precedents, et les
entrees d'un symbole ne contiennent que des symboles deja decodes.
"""
from commun import *
import time
import torch.nn.functional as TF
R = 5
VOIS = [(dy, dx) for dy in range(-R, 1) for dx in range(-R, R + 1) if (dy < 0 or dx < 0) and dy * dy + dx * dx <= 27]

def comp(v): return np.sign(v) * np.log2(1 + 4 * np.abs(v)) / 2

def traits(d):
    """Entrees du reseau, ligne = symbole."""
    gr = d["gr"]; idx = {kc: i for i, kc in enumerate(gr)}; out = []
    for g in E.decode_order(gr):
        k, c = gr[g]; l = d["lat"][g].astype(float); h, w = l.shape
        med = 0.
        p = np.pad(l, R); f = []
        for dy, dx in VOIS: f.append(np.abs(comp(p[R + dy:R + dy + h, R + dx:R + dx + w])))
        near = [comp(p[R + dy:R + dy + h, R + dx:R + dx + w]) for dy, dx in ((0, -1), (-1, 0), (-1, -1), (-1, 1))]
        f += near
        def autre(kk, cc, r):                       # grille deja decodee, voisinage non causal permis
            if (kk, cc) not in idx: return [np.zeros((h, w))] * ((2 * r + 1) ** 2)
            q = np.pad(d["lat"][idx[kk, cc]].astype(float) * 2. ** -(kk - k), r); s = kk - k
            yy = (np.arange(h) >> s)[:, None] + r; xx = (np.arange(w) >> s)[None] + r
            return [np.abs(comp(q[yy + a, xx + b])) for a in range(-r, r + 1) for b in range(-r, r + 1)]
        f += autre(k + 1, c, 2) + autre(k + 2, c, 1) + autre(k + 3, c, 0)
        for cc in (0, 1): f += autre(k, cc, 1) if cc < c else [np.zeros((h, w))] * 9
        for cc in (1, 2): f += autre(k + 1, cc, 0) if c == 0 else [np.zeros((h, w))]
        # position dans la case mere
        f += [np.broadcast_to((np.arange(h) & 1)[:, None], (h, w)), np.broadcast_to((np.arange(w) & 1)[None], (h, w))]
        out.append(np.stack(f, -1).reshape(h * w, -1).astype(np.float32))
    X = np.concatenate(out)
    lev = d["lev"]
    one = np.zeros((len(X), 10), np.float32); one[np.arange(len(X)), lev] = 1; one[np.arange(len(X)), 7 + d["comp"]] = 1
    s = np.stack([d["ls"] + lev, d["mu"], np.abs(d["mu"])], -1).clip(-8, 12).astype(np.float32) / 3
    return np.concatenate([X, one, s, d["H"].astype(np.float32)], 1)

def bits_t(n, m, ls):
    b = torch.exp2(-ls.clamp(-5, 10.8)); a = (n - m).abs()
    e1 = torch.exp(-(a - .5).abs() * b); e2 = torch.exp(-(a + .5) * b)
    return -torch.log2(torch.where(a < .5, 1 - .5 * (e1 + e2), .5 * (e1 - e2)).clamp_min(0) + 2 ** -22)

class Net:
    def __init__(self, nin, hid=32, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.p = [torch.randn(nin, hid, generator=g) / nin ** .5, torch.zeros(hid), torch.randn(hid, hid, generator=g) / hid ** .5,
                  torch.zeros(hid), torch.zeros(hid, 2), torch.zeros(nin, 2)]
        for q in self.p: q.requires_grad_()
    def __call__(self, x):
        p = self.p; h = TF.leaky_relu(x @ p[0] + p[1], .1); h = TF.leaky_relu(h @ p[2] + p[3], .1)
        return h @ p[4] + x @ p[5]

def passe(d, X, net, lr, B=256, replay=0, seed=1):
    """Rend (bits, mu, ls) predits AVANT chaque mise a jour."""
    n = torch.from_numpy(d["n"]).float(); q = torch.from_numpy(2. ** d["lev"]).float()
    m0 = torch.from_numpy(d["mu"]).float() * q; l0 = torch.from_numpy(d["ls"] + d["lev"]).float().clamp(-5, 10.8)
    X = torch.from_numpy(X); N = len(n)
    opt = torch.optim.Adam(net.p, lr=lr, betas=(.9, .999)); gen = torch.Generator().manual_seed(seed)
    out = [torch.empty(N) for _ in range(3)]
    def f(ix):
        o = net(X[ix]); l = (l0[ix] + o[:, 1]).clamp(-5, 10.8)
        m = m0[ix] + o[:, 0] * torch.exp2(l0[ix].clamp_min(-2)) * .3
        return bits_t(n[ix], m, l), m, l
    for a in range(0, N, B):
        ix = slice(a, min(N, a + B)); b, m, l = f(ix)
        for o, v in zip(out, (b, m, l)): o[ix] = v.detach()
        L = b.mean()
        if replay and a > 4 * B: L = L + f(torch.randint(0, a, (replay * B,), generator=gen))[0].mean() * replay
        opt.zero_grad(); L.backward(); opt.step()
    return [o.numpy().astype(float) for o in out]

if __name__ == "__main__":
    d = charge(sys.argv[1]); T = d["total"]; b0 = d["base"].sum() / 8; X = traits(d)
    print("entrees", X.shape)
    for lr, hid, B, rp in ((1e-3, 32, 256, 0), (3e-3, 32, 256, 0), (3e-4, 32, 256, 0), (1e-3, 32, 128, 0), (1e-3, 32, 256, 2)):
        t = time.time(); b, m, l = passe(d, X, Net(X.shape[1], hid), lr, B, rp)
        fin = d["g"] == 0
        print(f"lr {lr} h {hid} B {B} relecture {rp} : {100*(b.sum()/8-b0)/T:+.2f} %  (niveau 0 : {100*(b[fin].sum()-d['base'][fin].sum())/8/T:+.2f}) {time.time()-t:.0f}s", flush=True)
