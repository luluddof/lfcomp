"""Trainer plus rapide : memes calculs, autre rangement (NHWC), moins d'operations, graphe CUDA rejoue.
Seul le reglage change. quantize et encode restent ceux du codec."""
from outils import *
import torch.nn.functional as F
BF = torch.bfloat16
if torch.cuda.is_available(): M._CIDX = M._CIDX.cuda()                 # sinon une copie CPU -> carte, interdite pendant la capture

class ConvFixe(torch.autograd.Function):
    """conv2d a noyau fixe ; gradient de l'entree par une convolution directe."""
    @staticmethod
    def forward(ctx, x, k, pad):
        ctx.k, ctx.pad, ctx.sh = k, pad, x.shape
        return F.conv2d(x, k, padding=pad)
    @staticmethod
    def backward(ctx, g):
        kh, kw = ctx.k.shape[-2:]; p, q = ctx.pad
        kt = getattr(ctx.k, "_t", None)
        if kt is None:
            kt = ctx.k.transpose(0, 1).flip(2, 3).contiguous(memory_format=torch.channels_last); ctx.k._t = kt
        return F.conv2d(g, kt, padding=(kh - 1 - p, kw - 1 - q)), None, None

def conv(x, k, b=None, pad=1):
    y = ConvFixe.apply(x, k, (pad, pad))
    return y if b is None else y + b.view(1, -1, 1, 1)

class Modele:
    """Poids fixes en bfloat16, prets pour le calcul ; th : poids reglables en float32."""
    def __init__(self, cfg, base, tun, li, dev="cuda", f32=False):
        self.f32 = f32
        self.cfg, self.li, n1 = cfg, torch.tensor(float(li), device=dev), cfg.nh    # li : tenseur, il peut varier pendant le reglage
        cl = lambda v: v.to(BF).contiguous(memory_format=torch.channels_last) if v.dim() == 4 else v.to(BF)
        self.w = {k: cl(v) for k, v in base.items() if k not in tun}
        self.K, self.W2, self.masque = {}, {}, {}
        for s in range(cfg.nsets):                 # voisins du meme niveau et composantes deja lues : un seul noyau
            n, p = cfg.nc(s), f"ar{s}."
            K = torch.zeros(n * n1, 2 * n, 4 if n == 1 else 5, 7, device=dev)
            for c in range(n):
                r = slice(c * n1, (c + 1) * n1)
                w = torch.zeros(n1, 2, 28, device=dev); w[:, :, M._CIDX.to(dev)] = base[p + "W1"][r]
                K[r, 2 * c:2 * c + 2, :4] = w.view(n1, 2, 4, 7)
                if c:                              # X : [v0..vc-1, |v0|..|vc-1|], noyau 3x3 centre en ligne 3
                    X = base[p + f"X{c}"]
                    for d in range(c):
                        K[r, 2 * d, 2:5, 2:5] += X[:, d]; K[r, 2 * d + 1, 2:5, 2:5] += X[:, c + d]
            self.K[s] = cl(K)
            self.W2[s] = torch.block_diag(*base[p + "W2"].view(n, n1, n1)).to(BF)
            self.masque[s] = torch.block_diag(*[torch.ones(2, n1, device=dev)] * n)
            self.w[p + "l1"] = base[p + "l1"].float() / 4

    def entropie(self, th, ys):
        cfg, w, j = self.cfg, self.w, len(self.cfg.grids); mus, lss = [None] * cfg.levels, [None] * cfg.levels
        G = P = None
        for k in range(cfg.levels - 1, -1, -1):
            y = ys[k]; _, n, H, Wd = y.shape; s = cfg.s(k); p = f"ar{s}."; j -= n
            v = y * 2. ** -k; v = torch.stack([v, v.abs()], 2).view(1, 2 * n, H, Wd).to(BF).contiguous(memory_format=torch.channels_last)
            v = F.pad(v, (3, 3, 3, 0 if n == 1 else 1))
            h = ConvFixe.apply(v, self.K[s], (0, 0))
            b = th[p + "b1"] + w[p + "l1"] * self.li
            if self.f32: h = h.float()               # somme de la 1re couche en float32, comme l'original
            h = h + b.to(h.dtype).view(1, -1, 1, 1)
            if P is not None: h = h + P
            h = F.hardswish(h).to(BF).permute(0, 2, 3, 1).reshape(H * Wd, n * cfg.nh)
            h = F.hardswish(torch.addmm(th[p + "b2"].to(BF), h, self.W2[s].t()))
            W3 = th[p + "W3"]
            if n > 1: W3 = W3.repeat(1, n) * self.masque[s]
            o = (h @ W3.to(BF).t()).float() + th["ar.o"][j:j + n].reshape(1, -1)
            o = o.t().reshape(1, 2 * n, H, Wd)
            mus[k], lss[k] = o[:, 0::2] * 2. ** k, o[:, 1::2] + k
            if k: G, P = M.split_context(cfg, self.contexte(y, k, G), k - 1, *ys[k - 1].shape[-2:])
        return mus, lss

    def contexte(self, y, k, G):
        cfg, w = self.cfg, self.w; s, t = cfg.s(k), cfg.s(k - 1)
        y = (y * 2. ** -k).to(BF)
        if G is None: G = y.new_zeros(1, cfg.gc, *y.shape[-2:])
        x = torch.cat([G, y, y.abs(), (self.li / 4).to(BF).expand(1, 1, *y.shape[-2:])], 1).contiguous(memory_format=torch.channels_last)
        x = conv(x, w[f"ent.in{s}"], w[f"ent.inb{s}"])
        for i in range(cfg.fd): x = x + conv(F.hardswish(x), w[f"ent.m{i}{s}"], w[f"ent.mb{i}{s}"])
        return conv(F.hardswish(x), w[f"ent.out{s}{t}"], w[f"ent.outb{s}{t}"], 0)

    def synthese(self, th, ys, mus, lss):
        cfg, w, j = self.cfg, self.w, len(self.cfg.grids); st = 2. ** (self.li / 8) * M.step(M.LAM0); f = lin = None
        for k in range(cfg.levels - 1, -1, -1):
            s, y = cfg.s(k), ys[k]; a = st * 2. ** -k; n = y.shape[1]; j -= n; H, Wd = y.shape[-2:]
            r = y * a
            x3 = F.conv2d(r, th["syn.lin"][:, j:j + n, None, None])
            lin = x3 if lin is None else x3 + M.up2(lin, th["up"][k], H, Wd)
            if f is None: f = y.new_zeros(1, cfg.sc[s], H, Wd, dtype=BF)
            q = lss[k].clamp(-5, 6)
            x = torch.cat([f] + [t.to(BF) for t in (r * M.AMP, mus[k] * (a * M.AMP), (q - k) / 4)] + [(self.li / 4).to(BF).expand(1, 1, H, Wd)], 1)
            x = conv(x.contiguous(memory_format=torch.channels_last), w[f"syn.in{s}"], th[f"syn.inb{s}"].to(BF))
            for i in range(cfg.sd):
                z = conv(F.hardswish(x), w[f"syn.r{i}a{s}"], w[f"syn.rb{i}a{s}"])
                x = x + conv(F.hardswish(z), w[f"syn.r{i}b{s}"], w[f"syn.rb{i}b{s}"])
            if k:
                t = cfg.s(k - 1)
                f = M._shuffle(conv(F.hardswish(x), w[f"syn.up{s}{t}"], None, 0), *ys[k - 1].shape[-2:])
        o = F.hardswish(x)
        W = th["syn.out"]
        o = F.conv2d(o, W.to(BF), padding=1) if W.requires_grad else conv(o, W.to(BF))
        return lin + th["syn.b"].view(1, 3, 1, 1) + o.float() / M.AMP

    def __call__(self, th, ys):
        mus, lss = self.entropie(th, ys)
        bits = sum(M.laplace_bits(y, m, s).sum() for y, m, s in zip(ys, mus, lss))
        return self.synthese(th, ys, mus, lss), bits

class Rapide(C.Trainer):
    """hp en plus : quand='tout'|'fin' (ecarts de poids), graphe=True, b1, b2 (Adam), garde=Guard()."""
    def __init__(self, *a, quand="tout", graphe=True, b1=.8, b2=.95, garde=None, fin_exp=1., rampe=None, f32=False, moteur="rapide", **k):
        super().__init__(*a, **k)
        self.quand, self.graphe, self.b1, self.b2, self.garde, self.fin_exp = quand, graphe, b1, b2, garde, fin_exp
        self.rampe = rampe                    # rampe(t) : code de lambda au temps t (0 a 1)
        self.moteur, self.bruit, self.temoin = moteur, None, None
        self.m = Modele(self.cfg, self.base, self.tun, self.li, self.dev, f32=f32)
    def perte(self, ys):
        if self.moteur == "origine": return self.loss(ys)[0]      # calcul d'origine, mais dans le graphe
        im, bits = self.m(self.th, ys)
        return (im - self.x).square().mean() + self.lamT() * bits / self.npx
    def lamT(self): return M.LAM0 * torch.exp2(self.m.li / 4)
    def prepare(self, poids, doux, etat=None):
        """Un pas complet dans un graphe CUDA. Tout vit dans des tenseurs fixes.
        etat : (m, v, pas) d'Adam a reprendre pour les poids (phase finale)."""
        dev = self.dev; self.plat = None
        lev = [self.hp["lev"] ** k for k in range(len(self.z))]
        X = [z for z in self.z] if doux else []
        P = [self.th[k] for k in self.tun] if poids else []
        gr = X + P; flat = torch.cat([p.detach().float().flatten() for p in gr])
        nz = sum(p.numel() for p in X)
        lr = torch.zeros(2, device=dev); T = torch.zeros((), device=dev); sg = torch.zeros((), device=dev); pas = torch.zeros((), device=dev)
        m, v = torch.zeros_like(flat), torch.zeros_like(flat); Jv = torch.zeros((), device=dev)
        mJ, mf = torch.full((), math.inf, device=dev), flat.clone()      # meilleur cout vu et ses valeurs (phase finale)
        base = torch.cat([self.base[k].flatten() for k in self.tun]); b1, b2 = self.b1, self.b2
        def vue(flat=flat):
            i, out = 0, []
            for p in gr: out.append(flat[i:i + p.numel()].view(p.shape)); i += p.numel()
            return out
        def un():
            f_ = flat.detach().requires_grad_(); q = vue(f_); z = q[:len(X)]
            if poids: self.th.update(zip(self.tun, q[len(X):]))
            if doux:
                yq = []; nb_ = torch.randn(nz, device=dev) if self.bruit is None else self.bruit   # bruit impose : controle seulement
                if self.temoin is not None: self.temoin.copy_(nb_[:self.temoin.numel()])
                bruit = nb_ * sg; i = 0
                f1 = 1 / (2 * torch.tanh(.5 / T))
                def sr(x):
                    f = torch.floor(x.detach()) + .5
                    return f + torch.tanh((x - f) / T) * f1
                ytot = f_[:nz] * self._lev; ytot = sr(sr(ytot) + bruit)
                for a in z: yq.append(ytot[i:i + a.numel()].view(a.shape)); i += a.numel()
            else: yq = self.y
            L = self.perte(yq)
            if poids:
                d = f_[nz:] - base
                L = L + self.hp["pen"] * self.lamT() / self.npx * torch.log2(1 + d.abs() * 512).sum()
            g, = torch.autograd.grad(torch.log(L), f_)
            with torch.no_grad():
                Jv.copy_(L)
                if not doux: mf.copy_(torch.where(L < mJ, flat, mf)); mJ.copy_(torch.minimum(mJ, L))
                pas.add_(1)
                m.lerp_(g, 1 - b1); v.mul_(b2).addcmul_(g, g, value=1 - b2)
                u = m / ((v / (1 - b2 ** pas)).sqrt_().add_(1e-12)) / (1 - b1 ** pas)
                if nz: flat[:nz].sub_(u[:nz] * lr[0])
                if poids: flat[nz:].sub_(u[nz:] * lr[1])
        self._lev = torch.cat([torch.full((z.numel(),), l, device=dev) for z, l in zip(self.z, lev)])
        svf = flat.detach().clone()
        def raz():
            with torch.no_grad(): 
                flat.copy_(svf); mf.copy_(svf); mJ.fill_(math.inf); m.zero_(); v.zero_(); pas.zero_()
                if etat: m.copy_(etat[0]); v.copy_(etat[1]); pas.copy_(etat[2])
        lr.fill_(0.); T.fill_(.25); sg.fill_(.2)
        if self.graphe:
            for _ in range(2): un()
            torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): un()
            def go(garde_memoire=un): g.replay()      # le graphe lit des adresses : un (donc m, v, base) doit rester vivant
        else: go = un
        self._adam = (m, v, pas)
        raz(); self._g = locals().get("g")
        def change(li2):                          # nouveau lambda : le pas change, donc les latents et l'etat d'Adam aussi
            with torch.no_grad():
                a = 2. ** ((self.m.li.item() - li2) / 8); self.m.li.fill_(li2)
                flat[:nz].mul_(a); m[:nz].div_(a); v[:nz].div_(a * a)
        self._change = change
        def sort():
            with torch.no_grad():
                q = [a.detach().clone() for a in vue(flat if doux else mf)]
            if doux: self.z = q[:len(X)]
            if poids: self.th.update(zip(self.tun, q[len(X):]))
        return go, lr, T, sg, Jv, sort, flat, nz
    def fit(self, iters, log=0, suivi=None):
        hp = self.hp; t0 = sync(); n2 = int(iters * hp["hard"]) if hp["tune"] else 0; n1 = iters - n2
        for z in self.z: z.requires_grad_(False)
        tout = bool(hp["tune"]) and self.quand == "tout"
        go, lr, T, sg, Jv, sort, flat, nz = self.prepare(tout, True)
        self.t_prep = sync() - t0; tp = time.time()
        for i in range(n1):
            t = i / n1
            if self.rampe: self._change(self.rampe(t))
            c = C._cos(1., hp["lr_end"], t ** self.fin_exp)
            lr.copy_(torch.tensor([hp["lr_lat"] * c, hp["lr_net"] * c]))
            T.fill_(hp["T0"] + (hp["T1"] - hp["T0"]) * t); sg.fill_(hp["s0"] + (hp["s1"] - hp["s0"]) * t)
            go()
            if self.garde and i % 5 == 4: sync(); self.garde(time.time() - tp); tp = time.time()
            if suivi: suivi(i, self, flat, nz)
        sort(); self._g = None; m, v, pas = self._adam; etat = (m[nz:].clone(), v[nz:].clone(), pas.clone()); self.t_doux = sync() - t0
        self.y = [torch.round(y).detach() for y in self.ys()]
        if n2:
            go, lr, T, sg, Jv, sort, flat, nz = self.prepare(True, False, etat if tout else None)
            a = .3 if tout else 1.
            for i in range(n2 + 1):                  # le dernier tour ne sert qu'a mesurer, comme dans Trainer.fit
                lr.fill_(hp["lr_net"] * C._cos(a, .01, i / n2) if i < n2 else 0.); go()
                if self.garde and i % 10 == 9: sync(); self.garde(.5)
            sort(); self._g = None                   # rend les poids du meilleur tour
        self.t_fit = sync() - t0
        return self
