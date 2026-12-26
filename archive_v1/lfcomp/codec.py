"""Encodeur (surajustement d'une image) et decodeur du format .lfc."""
import math
import os
import struct
import time

import numpy as np
import torch

from . import entropy as E
from . import model as M
from .soap import Soap

HERE = os.path.dirname(__file__)
MAGIC = 0xC5
NET_AMAX = 4095
HEAD = struct.calcsize("<BBbHHH")
# Precision fixe des poids de l'ARM : 12 bits de fraction (voir entropy.FP)
Q_MAX = {"arm": E.FP, "syn": 15, "up": 15}


def _cfg():
    return M.Config()


def load_prior(name):
    """Poids de depart livres avec le decodeur. None = pas d'a priori."""
    if not name:
        return None
    d = np.load(os.path.join(HERE, "priors", name + ".npz"))
    return read_prior(d)


def read_prior(d):
    """npz -> {poids} plus {"_o_" + poids} : decalages entiers d'echelle par poids."""
    return {k: torch.from_numpy(d[k].copy()) for k in d.files
            if not k.startswith("_") or k[:3] in ("_o_", "_c_") or k == "_lam"}


def _offset(prior, k):
    return None if prior is None or "_o_" + k not in prior else prior["_o_" + k].numpy().ravel()


def step_index(prior, lam):
    """Decalage du pas de quantification entre le lambda de l'a priori et celui voulu,
    en 1/8 d'octave (un octet signe du fichier). Le pas suit sqrt(lambda)."""
    if prior is None:
        return 0
    return max(-127, min(127, round(4 * math.log2(lam / float(prior["_lam"])))))


def _base(cfg, prior, si=0):
    """Point de reference des poids : a priori (pas ajuste), sinon constantes connues."""
    if prior is not None:
        out = {}
        for k in cfg.shapes():
            v = prior[k].double() * (2.0 ** (si / 8) if k in ("syn.lin", "syn.W1") else 1.0)
            out[k] = torch.round(v * 4096).float() / 4096   # multiples exacts de 2^-12
        return out
    b = {k: torch.zeros(s) for k, s in cfg.shapes().items()}
    b["up"] = torch.round(torch.tensor(M.BICUBIC) * 4096).repeat(cfg.levels - 1, 1) / 4096
    b["syn.b2"] += 0.5
    return b


# --- entrainement -------------------------------------------------------------

def _cos(a, b, t):
    return b + (a - b) * 0.5 * (1 + math.cos(math.pi * t))


class Trainer:
    def __init__(self, img, lam, cfg=None, prior=None, seed=0, device=None, **hp):
        torch.backends.cudnn.benchmark = True
        self.cfg = cfg or _cfg()
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hp = dict(lr_lat=0.05, lr_net=0.01, lr_end=0.02, T0=0.25, T1=0.08, s0=0.22, s1=0.15,
                       lr_pre=0.01, pre=0.1, hard=0.1, net_rate=0.5, so_eps=1e-6, eps=1e-12, lev_lr=1.5,
                       rw=2.0)
        self.hp.update(hp)
        x = torch.from_numpy(np.array(img, copy=True)).to(self.dev).float() / 255
        self.x = x.permute(2, 0, 1)[None]
        self.h, self.w = x.shape[:2]
        self.npx = self.h * self.w
        self.lam = lam
        self.has_prior = prior is not None
        self.prior = prior
        self.si = step_index(prior, lam)
        lam0 = float(prior["_lam"]) * 2 ** (self.si / 4) if prior is not None else lam
        self.base = {k: v.to(self.dev) for k, v in _base(self.cfg, prior, self.si).items()}
        th = {k: v.clone() for k, v in self.base.items()} if prior is not None else \
            M.init_theta(self.cfg, seed, self.dev, lam)
        self.theta = {k: v.requires_grad_() for k, v in th.items()}
        self.pen = {k: torch.exp2(-prior["_o_" + k].float() / E.SCALE_PER_LOG2).to(self.dev)
                    * 1.4427 / float(prior["_c_" + k]) for k in self.theta} \
            if prior is not None and "_c_syn.lin" in prior else {}
        self.at = M.Atlas(self.h, self.w, self.cfg, self.dev)
        # Adam avance d'un pas egal partout ; on stocke z = y / gain pour que les
        # niveaux grossiers avancent plus vite.
        g = torch.tensor([self.hp["lev_lr"] ** k for k in range(self.cfg.levels)], device=self.dev)
        self.gain = g[self.at.lev].view(1, 1, self.at.H, self.at.W)
        self.z = torch.zeros(1, 1, self.at.H, self.at.W, device=self.dev, requires_grad=True)
        with torch.no_grad():
            y = self.at.pack(M.pyramid_init(self.x, self.cfg, lam0))
            self.z.copy_(y / self.gain)

    @property
    def y(self):
        return self.z * self.gain

    def split(self, y):
        return self.at.split(y)

    def relax(self, y, T, sg):
        """Arrondi doux + bruit gaussien + arrondi doux, a la place de l'arrondi."""
        z = M.soft_round(y, T)
        return M.soft_round(z + torch.randn_like(z) * sg, T)

    def loss(self, yq, theta=None, rw=1.0):
        th = theta or self.theta
        yd = yq
        if isinstance(yq, tuple):
            yd, yq = yq
        yq, yd = yq * self.at.mask, yd * self.at.mask
        mse = (M.synth(th, self.split(yd)) - self.x).square().mean()
        bits = M.rate_bits(th, yq, self.at, self.cfg.use_abs).sum()
        return mse + rw * self.lam * bits / self.npx, mse.detach(), bits.detach()

    def _report(self, name, i, t0, y=None):
        with torch.no_grad():
            _, m, b = self.loss(torch.round(self.y) if y is None else y)
        J = 1e4 * (m.item() + self.lam * b.item() / self.npx)
        print(f"{name} {i:6d} psnr {-10 * math.log10(m.item()):.3f} bpp {b.item() / self.npx:.4f} "
              f"lnJ {math.log(J):.4f} {time.time() - t0:.0f}s", flush=True)

    def _step(self, yq, so, lr_net, ol=None, lr_lat=0.0, rw=1.0):
        L = self.loss(yq, rw=rw)[0]
        if self.hp["net_rate"] and self.pen:
            L = L + self.hp["net_rate"] * self.lam / self.npx * self.net_penalty()
        # log : la taille du gradient ne depend plus de lambda ni de l'image
        torch.log(L).backward()
        if ol is not None:
            ol.param_groups[0]["lr"] = lr_lat
            ol.step()
            ol.zero_grad(set_to_none=True)
        if so is not None:
            so.step(lr_net)
        for p in self.theta.values():
            p.grad = None
        self.z.grad = None

    def fit(self, iters, log=0):
        """1) reseaux seuls sur les latents de depart ; 2) tout, arrondi doux ;
        3) reseaux seuls, arrondi exact."""
        hp, t0 = self.hp, time.time()
        n1, n4 = int(iters * hp["pre"]), int(iters * hp["hard"])
        n1 = min(n1, 300)
        n2 = iters - n1 - n4
        nets = list(self.theta.values())
        so = Soap(nets, eps=hp["so_eps"])
        y = torch.round(self.y).detach()
        for i in range(n1):
            self._step(y, so, _cos(hp["lr_pre"], hp["lr_net"], i / n1) * min(1, (i + 1) / 20))
        if log:
            self._report("depart ", n1, t0)
        ol = torch.optim.Adam([self.z], lr=1e-3, betas=(0.8, 0.95), eps=hp["eps"],
                              fused=self.dev == "cuda")
        for i in range(n2):
            t = i / n2
            c = _cos(1.0, hp["lr_end"], t)
            yq = self.relax(self.y, hp["T0"] + (hp["T1"] - hp["T0"]) * t,
                            hp["s0"] + (hp["s1"] - hp["s0"]) * t)
            self._step(yq, so, hp["lr_net"] * c, ol, hp["lr_lat"] * c,
                       1 + (hp["rw"] - 1) * max(0.0, 1 - 1.5 * t))
            if log and i % log == log - 1:
                self._report("commun ", i + 1, t0)
        y = torch.round(self.y).detach()
        self.final_y = y
        # Perte exacte (sans bruit) : on garde les meilleurs poids rencontres.
        best = (float("inf"), None)
        for i in range(n4 + 1):
            if i % 5 == 0 or i == n4:
                with torch.no_grad():
                    v = self.loss(y)[0].item()
                if v < best[0]:
                    best = (v, [p.detach().clone() for p in nets])
            if i < n4:
                self._step(y, so, hp["lr_net"] * _cos(hp["lr_end"], 0.001, i / n4))
        with torch.no_grad():
            for p, b in zip(nets, best[1]):
                p.copy_(b)
        if log:
            self._report("final  ", n4, t0, y)
        return self

    def net_penalty(self):
        """Cout approche (bits) des ecarts a l'a priori : -log2 d'une loi de Laplace dont
        l'echelle est la dispersion habituelle de chaque poids."""
        return sum(((self.theta[k] - self.base[k]).abs() * w).sum() for k, w in self.pen.items())

    # --- quantification des reseaux -------------------------------------------
    @torch.no_grad()
    def quantize_nets(self):
        """Choisit le pas 2^-q de chaque groupe par debit-distorsion."""
        yq = self.final_y * self.at.mask
        lats = self.split(yq)
        cur = {k: v.detach().clone() for k, v in self.theta.items()}
        plan = {}

        def cost(k):
            if k.startswith("arm."):
                return self.lam * M.rate_bits(cur, yq, self.at, self.cfg.use_abs).sum().item() / self.npx
            return (M.synth(cur, lats) - self.x).square().mean().item()

        order = ["syn.R1", "syn.R2", "syn.c1", "syn.c2", "syn.W1", "syn.b1", "syn.W2",
                 "syn.b2", "syn.lin", "up", "arm.W1", "arm.b1", "arm.W2", "arm.b2",
                 "arm.W3", "arm.b3"]
        for sweep in range(2):
            for k in order:
                d = (self.theta[k].detach() - self.base[k]).double()
                best = None
                for q in range(0, Q_MAX[k.split(".")[0]] + 1):
                    v = torch.round(d * 2 ** q) if q else d * 0
                    if v.abs().max() > NET_AMAX:
                        break
                    if q and not v.any():
                        continue
                    vi = v.cpu().numpy().astype(np.int64).ravel()
                    if q:
                        si, bits = E.best_scale(vi, _offset(self.prior, k), NET_AMAX)
                        bits += 11
                    else:
                        si, bits = 0, 4
                    cur[k] = (self.base[k].double() + v / 2 ** q).float()
                    J = cost(k) + self.lam * bits / self.npx
                    if best is None or J < best[0]:
                        best = (J, q, si, vi, cur[k], bits)
                    elif best[1] and q > best[1] + 4:
                        break
                cur[k] = best[4]
                plan[k] = best[1:4] + (best[5],)
        return cur, plan

    def encode(self, prior_id=0):
        cur, plan = self.quantize_nets()
        lev = [l[0, 0].cpu().numpy().astype(np.int64)
               for l in self.at.split_grids(self.final_y)]
        amax = max(1, max(int(np.abs(l).max()) for l in lev))
        s, f, per = E.model_latents(lev, self.cfg.grids, int_arm(cur), amax, self.cfg.use_abs)
        bw = BitWriter()
        groups = []
        for k in self.cfg.shapes():
            q, si, vi, _ = plan[k]
            bw.put(q, 4)
            if q:
                bw.put(si, 7)
                groups.append((vi, si, _offset(self.prior, k)))
        head = struct.pack("<BBbHHH", MAGIC, prior_id, self.si, self.w, self.h, amax) + bw.bytes()
        data = head + E.encode_stream(groups, NET_AMAX, s, f)
        self.info = dict(bytes=len(data), net_bytes=sum(plan[k][3] for k in plan) / 8,
                         latent_bytes=sum(per) / 8, per_level=[p / 8 for p in per],
                         plan={k: (plan[k][0], round(plan[k][3] / 8, 1)) for k in plan})
        with torch.no_grad():
            self.info["est_latent_bytes"] = \
                M.rate_bits(cur, self.final_y * self.at.mask, self.at, self.cfg.use_abs).sum().item() / 8
        return data


def int_arm(theta):
    """Poids de l'ARM en entiers (12 bits de fraction). Exact par construction."""
    return {k[4:]: np.round(v.detach().cpu().double().numpy() * E.ONE).astype(np.int64).copy()
            for k, v in theta.items() if k.startswith("arm.")}


class BitWriter:
    def __init__(self):
        self.v, self.n = 0, 0

    def put(self, x, n):
        self.v = (self.v << n) | int(x)
        self.n += n

    def bytes(self):
        p = -self.n % 8
        return (self.v << p).to_bytes((self.n + p) // 8, "big")


class BitReader:
    def __init__(self, b):
        self.b, self.p = b, 0

    def get(self, n):
        v = 0
        for _ in range(n):
            v = v * 2 + (self.b[self.p >> 3] >> (7 - (self.p & 7)) & 1)
            self.p += 1
        return v


def prior_name(i):
    return f"p{i}" if i else None


def _prior_table():
    d = os.path.join(HERE, "priors")
    out = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.startswith("p") and f.endswith(".npz"):
            z = np.load(os.path.join(d, f))
            out[int(f[1:-4])] = (float(z["_lam"]), set(z["_images"].tolist()))
    return out


def prior_images(i):
    """Images qui ont servi a apprendre l'a priori i."""
    return _prior_table()[i][1] if i else set()


def nearest_prior(lam, exclude=None):
    """A priori au lambda le plus proche, qui n'a jamais vu l'image `exclude`."""
    c = [(abs(math.log(lam / l)), i) for i, (l, im) in _prior_table().items() if exclude not in im]
    if not c:
        if exclude:
            raise ValueError(f"aucun a priori sans {exclude}")
        return 0
    return min(c)[1]


# --- interface publique ---------------------------------------------------------

def encode(img, lam=1e-3, iters=10000, prior_id=0, log=0, **hp):
    """Image uint8 (H,W,3) -> octets du fichier .lfc."""
    tr = Trainer(img, lam, prior=load_prior(prior_name(prior_id)), **hp).fit(iters, log=log)
    return tr.encode(prior_id)


def parse(data, prior=None):
    """Octets -> (theta, latents). Tout est lu dans le fichier."""
    magic, pid, si, w, h, amax = struct.unpack("<BBbHHH", data[:HEAD])
    if magic != MAGIC:
        raise ValueError("ce n'est pas un fichier .lfc")
    cfg = _cfg()
    prior = prior or load_prior(prior_name(pid))
    base = _base(cfg, prior, si)
    br = BitReader(data[HEAD:])
    specs = {}
    for k in cfg.shapes():
        q = br.get(4)
        specs[k] = (q, br.get(7) if q else 0)
    sd = E.StreamDecoder(data[HEAD + (br.p + 7) // 8:])
    theta = {}
    for k, sh in cfg.shapes().items():
        q, si = specs[k]
        d = 0
        if q:
            v = sd.ints(int(np.prod(sh)), si, _offset(prior, k), NET_AMAX)
            d = torch.from_numpy(v.reshape(sh)).double() / 2 ** q
        theta[k] = (base[k].double() + d).float()
    lev = sd.latents(M.level_shapes(h, w, cfg.levels), cfg.grids, int_arm(theta), amax, cfg.use_abs)
    return theta, lev, (h, w)


def decode(data, prior=None):
    """Octets du fichier .lfc -> image uint8 (H,W,3). CPU seulement."""
    theta, lev, _ = parse(data, prior)
    with torch.no_grad():
        y = M.synth(theta, M.group_levels([torch.from_numpy(l).float() for l in lev], _cfg().grids))
    return (y[0].permute(1, 2, 0) * 255).round().clamp(0, 255).byte().numpy()


class ImageFunction:
    """Le fichier vu comme une fonction : f(x, y) -> (r, v, b), pixels ou fractions."""

    def __init__(self, data):
        self.image = decode(data)
        self.height, self.width = self.image.shape[:2]
        self._f = self.image.astype(np.float32)

    def __call__(self, x, y):
        """x et y en pixels, nombres ou tableaux. Interpolation bilineaire."""
        x = np.clip(np.asarray(x, np.float32), 0, self.width - 1)
        y = np.clip(np.asarray(y, np.float32), 0, self.height - 1)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        x1, y1 = np.minimum(x0 + 1, self.width - 1), np.minimum(y0 + 1, self.height - 1)
        fx, fy = (x - x0)[..., None], (y - y0)[..., None]
        f = self._f
        return (f[y0, x0] * (1 - fx) + f[y0, x1] * fx) * (1 - fy) + \
               (f[y1, x0] * (1 - fx) + f[y1, x1] * fx) * fy


def load(path):
    with open(path, "rb") as fh:
        return ImageFunction(fh.read())
