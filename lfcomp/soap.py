"""SOAP (Adam dans la base propre du preconditionneur de Shampoo), pour les reseaux communs.

Un preconditionneur par dimension : sorties, entrees, noyau (hauteur x largeur).
Les vecteurs (biais) utilisent Adam simple. Reference : arXiv 2409.11321.
"""
import torch


def _shape(p):
    return (p.shape[0], p.shape[1], p[0, 0].numel()) if p.dim() > 1 else (p.numel(),)


class Soap:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), eps=1e-9, every=10):
        self.p = list(params)
        self.param_groups = [dict(lr=lr)]       # meme interface que torch.optim
        self.b1, self.b2, self.eps, self.every = *betas, eps, every
        self.t, self.s = 0, []

    def _rot(self, x, Q, back=False):
        for d, q in enumerate(Q):
            if q is not None:
                x = torch.tensordot(x, q.t() if back else q, dims=([0], [0]))
            else:
                x = x.movedim(0, -1)
        return x

    def _cov(self, g):
        out = []
        for d, n in enumerate(g.shape):
            m = g.movedim(d, 0).reshape(n, -1)
            out.append(m @ m.t() if g.dim() > 1 and n > 1 else None)
        return out

    def _bases(self):
        """Vecteurs propres, par lots de matrices de meme taille."""
        by = {}
        for i, s in enumerate(self.s):
            for d, c in enumerate(s["C"]):
                if c is not None:
                    by.setdefault(c.shape[0], []).append((i, d))
        for n, ids in by.items():
            m = torch.stack([self.s[i]["C"][d] for i, d in ids]).double()
            m = m / m.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-30)[:, None, None]
            m = m + 1e-9 * torch.eye(n, device=m.device, dtype=m.dtype)
            q = torch.linalg.eigh(m)[1].flip(2).float()
            for (i, d), x in zip(ids, q):
                self.s[i]["Q"][d] = x

    @torch.no_grad()
    def step(self):
        lr = self.param_groups[0]["lr"]
        G = [p.grad.float().reshape(_shape(p)) for p in self.p]
        if not self.s:                          # premier pas : seulement les covariances
            self.s = [dict(C=self._cov(g), Q=[None] * g.dim(), m=torch.zeros_like(g), v=torch.zeros_like(g))
                      for g in G]
            self._bases()
            return
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, s in zip(self.p, G, self.s):
            r = self._rot(g, s["Q"])            # m et v vivent dans la base propre
            s["m"].lerp_(r, 1 - self.b1)
            s["v"].lerp_(r * r, 1 - self.b2)
            u = s["m"] / c1 / ((s["v"] / c2).sqrt() + self.eps)
            p.sub_(self._rot(u, s["Q"], True).reshape(p.shape), alpha=lr)
            for c, n in zip(s["C"], self._cov(g)):
                if c is not None:
                    c.lerp_(n, 1 - self.b2)
        if self.t % self.every == 0:
            old = [list(s["Q"]) for s in self.s]
            self._bases()
            for o, s in zip(old, self.s):       # m et v passent dans la nouvelle base
                R = [None if a is None else a.t() @ b for a, b in zip(o, s["Q"])]
                s["m"] = self._rot(s["m"], R)
                s["v"] = self._rot(s["v"], [None if r is None else r * r for r in R])

    def zero_grad(self, set_to_none=True):
        for p in self.p:
            p.grad = None

    def state_dict(self):
        return dict(t=self.t, s=self.s)

    def load_state_dict(self, d):
        self.t, self.s = d["t"], d["s"]
