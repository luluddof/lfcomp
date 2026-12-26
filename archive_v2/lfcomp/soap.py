"""Optimiseur du second ordre (idee de SOAP) pour les petits reseaux du codec.

Adam travaille coordonnee par coordonnee. Ici, on tourne d'abord le gradient
dans la base propre de ses covariances (lignes et colonnes), puis on applique Adam.
"""
import torch


def _mat(p):
    return p.reshape(p.shape[0], -1) if p.dim() > 1 else p.reshape(1, -1)


class Soap:
    def __init__(self, params, betas=(0.9, 0.95), eps=1e-3, every=10):
        self.p = list(params)
        self.b1, self.b2 = betas
        self.eps, self.every, self.t = eps, every, 0
        self.s = None

    def _bases(self):
        """Vecteurs propres, calcules sur le processeur (matrices < 60x60)."""
        a = [x for s in self.s for x in (s["L"], s["R"])]
        flat = torch.cat([x.flatten() for x in a]).cpu().double()
        q, i = [], 0
        for x in a:
            n = x.shape[0]
            m = flat[i:i + n * n].view(n, n)
            i += n * n
            m = m / m.diagonal().mean().clamp_min(1e-30)
            q.append(torch.linalg.eigh(m + 1e-9 * torch.eye(n, dtype=m.dtype))[1].flatten())
        out = torch.cat(q).float().to(a[0].device)
        i = 0
        for s in self.s:
            for k, x in (("QL", s["L"]), ("QR", s["R"])):
                n = x.shape[0]
                s[k] = out[i:i + n * n].view(n, n)
                i += n * n

    @torch.no_grad()
    def step(self, lr):
        g = [_mat(p.grad) for p in self.p]
        first = self.s is None
        if first:
            self.s = [dict(L=x @ x.t(), R=x.t() @ x, m=torch.zeros_like(x), v=torch.zeros_like(x))
                      for x in g]
            self._bases()
            return
        self.t += 1
        b1, b2 = self.b1, self.b2
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, x, s in zip(self.p, g, self.s):
            s["m"].lerp_(x, 1 - b1)
            r = s["QL"].t() @ x @ s["QR"]
            s["v"].lerp_(r * r, 1 - b2)
            u = (s["QL"].t() @ s["m"] @ s["QR"]) / c1 / ((s["v"] / c2).sqrt() + self.eps)
            p.sub_((s["QL"] @ u @ s["QR"].t()).view_as(p), alpha=lr)
            s["L"].lerp_(x @ x.t(), 1 - b2)
            s["R"].lerp_(x.t() @ x, 1 - b2)
        if self.t % self.every == 0:
            old = [(s["QL"], s["QR"]) for s in self.s]
            self._bases()
            for (ql, qr), s in zip(old, self.s):
                # v est reporte dans la nouvelle base (poids = carres des cosinus)
                a, b = (s["QL"].t() @ ql) ** 2, (qr.t() @ s["QR"]) ** 2
                s["v"] = a @ s["v"] @ b
