"""Encodeur (reglage des latents pour une image) et decodeur du format .lfc, versions 2 et 2.1."""
import json
import math
import os
import struct
import time
import warnings

import numpy as np
import torch

from . import entropy as E
from . import mixing
from . import model as M
from . import oeil
from . import rapide as R
from .fonction import ImageFunction, decode, load  # noqa: F401  (interface publique)

HERE = os.path.dirname(__file__)
MAGIC = 0xC6                    # version 2 : loi de Laplace seule
MAGIC_MIX = 0xC7                # version 2.1 : melange adaptatif (mixing.py)
NET_AMAX = 4095
HEAD = "<BBbHHH"
_CACHE = {}
PID = 2                         # reseaux utilises par defaut a l'encodage


# --- reseaux livres avec le codec ---------------------------------------------------

def save_prior(path, cfg, th, images=()):
    """Decodeur : poids d'entropie en entiers (2^-12), synthese en float16."""
    d = {}
    for k, v in th.items():
        v = v.detach().cpu().double()
        if k.startswith("syn") or k == "up":
            d[k] = v.numpy().astype(np.float32 if v.numel() < 4000 else np.float16)
        else:
            d[k] = np.clip(np.round(v.numpy() * E.ONE), -32767, 32767).astype(np.int16)
    np.savez_compressed(path, _cfg=json.dumps(cfg.dict()), _images=np.array(list(images)), **d)


def load_prior(pid):
    """(Config, poids flottants) du decodeur numero pid."""
    path = pid if isinstance(pid, str) else os.path.join(HERE, "priors", f"d{pid}.npz")
    if path not in _CACHE:
        z = np.load(path)
        cfg = M.Config(**json.loads(str(z["_cfg"])))
        th = {}
        for k in cfg.shapes():
            v = torch.from_numpy(z[k].astype(np.float64))
            th[k] = (v / E.ONE if z[k].dtype == np.int16 else v).float()
        _CACHE[path] = cfg, th
    return _CACHE[path]


def prior_images(pid):
    """Photos qui ont servi a apprendre les reseaux."""
    return set(np.load(os.path.join(HERE, "priors", f"d{pid}.npz"))["_images"].tolist())


# --- parcours commun a l'encodeur et au decodeur (entiers exacts) --------------------

def _int(th):
    return {k: torch.round(v.detach().cpu().double() * E.ONE) for k, v in th.items()
            if k.startswith(("ent", "ar"))}


def walk(th, cfg, h, w, li, coder):
    """Parcourt les grilles dans l'ordre de decodage. coder(k, c, base, net) rend
    (latents, mu, indice d'echelle). Rend les listes par niveau, en flottant."""
    ti = _int(th)
    l = torch.tensor([li])
    sh = M.level_shapes(h, w, cfg.levels)
    ys, mus, lss = ([None] * cfg.levels for _ in range(3))
    G = P = None
    j = len(cfg.grids)
    with torch.no_grad():
        for k in range(cfg.levels - 1, -1, -1):
            y = torch.zeros(1, cfg.nc(k), *sh[k], dtype=torch.float64)
            mu, ls = torch.zeros_like(y), torch.zeros_like(y)
            B0 = M.base_h1(ti, cfg, y, l, k, P, True)
            p, nh = f"ar{cfg.s(k)}.", cfg.nh
            j -= cfg.nc(k)
            for c in range(cfg.nc(k)):
                r = slice(c * nh, (c + 1) * nh)
                base = B0[:, r] + (M.cross(ti, cfg, y, k, c, True) if c else 0)
                base = base[0].permute(1, 2, 0).contiguous().numpy()
                net = tuple(np.ascontiguousarray(v.numpy()) for v in (
                    ti[p + "W1"][r].permute(2, 1, 0), ti[p + "W2"][r].t(), ti[p + "b2"][r],
                    ti[p + "W3"][2 * c:2 * c + 2], ti["ar.o"][j + c]))
                a, m, s = coder(k, c, base, net)
                y[0, c] = torch.from_numpy(a)
                mu[0, c] = torch.from_numpy(m / E.MU_Q)
                ls[0, c] = torch.from_numpy(s / E.SCALE_PER_LOG2 + E.LOG2_SCALE_MIN)
            ys[k], mus[k], lss[k] = y, mu, ls
            if k:
                G, P = M.split_context(cfg, M.context(ti, cfg, ys, l, k, G, True), k - 1, *sh[k - 1])
    return [[t.float() for t in v] for v in (ys, mus, lss)]


# --- encodeur ------------------------------------------------------------------------

def _cos(a, b, t):
    return b + (a - b) * 0.5 * (1 + math.cos(math.pi * t))


class Trainer:
    pause = None                # appelee toutes les 5 iterations avec leur duree : protection contre la chaleur

    def __init__(self, img, lam, pid=PID, net=None, device=None, seed=0, rapide=True, pause=None, **hp):
        """net : reseau d'analyse (sinon celui livre avec l'encodeur). rapide=False : ancien calcul."""
        self.cout = None            # mode oeil : voir oeil.py
        self.rapide, self.pause = rapide, pause or self.pause
        torch.backends.cudnn.benchmark = True
        torch.manual_seed(seed)
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hp = dict(lr_lat=0.05, lr_net=5e-4, lr_end=0.02, T0=0.25, T1=0.08, s0=0.22, s1=0.15,
                       lev=1.5, hard=0.1, tune=None, pen=1.0, oeil=0.0)
        self.hp.update(hp)
        self.pid = pid
        self.cfg, th = load_prior(pid)
        self.li = M.lcode(lam)
        self.lam = M.lam_of(self.li)
        if self.hp["tune"] is None:     # a bas debit, les ecarts de poids coutent plus qu'ils ne rapportent
            self.hp["tune"] = self.lam < 5e-3 or pid == 1
        x = torch.from_numpy(np.array(img, copy=True)).to(self.dev).float() / 255
        self.x = x.permute(2, 0, 1)[None]
        self.h, self.w = x.shape[:2]
        self.npx = self.h * self.w
        self.base = {k: v.to(self.dev) for k, v in th.items()}
        self.th = {k: v.clone() for k, v in self.base.items()}
        self.tun = M.tunable(self.cfg)
        self.l = torch.tensor([self.li], device=self.dev)
        net = net or load_analysis(pid, self.cfg, self.dev)
        with torch.no_grad(), torch.autocast(self.dev, torch.bfloat16):
            y0 = net(self.x, self.l)
            # Image tres differente des photos apprises : la pyramide simple est parfois meilleure.
            y1 = [p / (M.step(self.lam) * 2.0 ** -k) for k, p in enumerate(M.pyramid(self.x, self.cfg))]
            if self.loss([torch.round(y) for y in y1])[0] < self.loss([torch.round(y) for y in y0])[0]:
                y0 = y1
            if self.hp["oeil"]:
                if min(self.h, self.w) < oeil.COTE_MIN:
                    warnings.warn(f"mode oeil ignore : un cote fait moins de {oeil.COTE_MIN} points")
                else:
                    self.cout = oeil.Cout(self.x, self.hp["oeil"])
                    self.cout.equilibre(M.forward(self.th, self.cfg, *[[torch.round(y) for y in y0]] * 2, self.l)[0])
        self.z = [(y.float() / self.hp["lev"] ** k).detach().requires_grad_() for k, y in enumerate(y0)]

    def ys(self):
        return [z * self.hp["lev"] ** k for k, z in enumerate(self.z)]

    def distorsion(self, im):
        im = im.float()
        return self.cout(im) if self.cout else (im - self.x).square().mean()

    def loss(self, ys, th=None):
        with torch.autocast(self.dev, torch.bfloat16):
            im, bits = M.forward(th or self.th, self.cfg, ys, ys, self.l)
        mse = (im.float() - self.x).square().mean()
        return (self.distorsion(im) if self.cout else mse) + self.lam * bits.sum() / self.npx, \
            mse.detach(), bits.detach().sum()

    def net_penalty(self):
        """Cout approche (bits) des ecarts aux poids communs."""
        d = torch.cat([(self.th[k] - self.base[k]).flatten() for k in self.tun])
        return self.hp["pen"] * self.lam / self.npx * torch.log2(1 + d.abs() * 512).sum()

    def report(self, name, ys, t0):
        with torch.no_grad():
            J, m, b = self.loss([torch.round(y) for y in ys])
        print(f"{name} psnr {-10 * math.log10(m.item()):.3f} bpp {b.item() / self.npx:.4f} "
              f"lnJ {math.log(1e4 * J.item()):.4f} {time.time() - t0:.0f}s", flush=True)

    def souffle(self, i):
        if self.pause and i % 5 == 4:
            if self.dev == "cuda":
                torch.cuda.synchronize()
            self.pause(max(0.0, time.monotonic() - self.debut))      # l'horloge de Windows peut reculer
            self.debut = time.monotonic()

    def fit(self, iters, log=0):
        """Regle les latents (et les ecarts de poids). Avec CUDA, le calcul passe par rapide.regle."""
        self.debut = time.monotonic()
        if self.rapide and self.dev == "cuda" and iters >= R.MIN_ITERS:
            z, alea = self.z, (torch.get_rng_state(), torch.cuda.get_rng_state())
            try:
                return R.regle(self, iters, log)
            except RuntimeError as e:       # memoire trop petite, graphe refuse : ancien calcul
                erreur = str(e).split("\n")[0]
            try:
                torch.zeros(1, device="cuda").add_(1).item()
                torch.cuda.empty_cache()
            except RuntimeError:            # rare : torch ne sort pas d'une capture invalidee par CUDA
                raise RuntimeError("carte inutilisable apres une capture ratee : relancer avec rapide=False "
                                   f"(option --lent) dans un nouveau processus. Cause : {erreur}") from None
            warnings.warn(f"reglage rapide impossible, ancien calcul : {erreur}")
            self.z, self.th = z, {k: v.clone() for k, v in self.base.items()}
            torch.set_rng_state(alea[0])
            torch.cuda.set_rng_state(alea[1])
        return self._fit(iters, log)

    def _fit(self, iters, log=0):
        """Ancien calcul : sans graphe CUDA, sur toute machine."""
        hp, t0 = self.hp, time.time()
        if log:
            self.report("analyse", self.ys(), t0)
        n2 = int(iters * hp["hard"]) if hp["tune"] else 0
        n1 = iters - n2
        P = [self.th[k].requires_grad_() for k in self.tun] if hp["tune"] else []
        opt = torch.optim.Adam([{"params": self.z}] + ([{"params": P}] if P else []), lr=1e-3,
                               betas=(0.8, 0.95), eps=1e-12, fused=self.dev == "cuda")
        for i in range(n1):
            t = i / n1
            c = _cos(1.0, hp["lr_end"], t)
            opt.param_groups[0]["lr"] = hp["lr_lat"] * c
            if P:
                opt.param_groups[1]["lr"] = hp["lr_net"] * c
            T, sg = hp["T0"] + (hp["T1"] - hp["T0"]) * t, hp["s0"] + (hp["s1"] - hp["s0"]) * t
            yq = []
            for y in self.ys():
                y = M.soft_round(y, T)
                yq.append(M.soft_round(y + torch.randn_like(y) * sg, T))
            L = self.loss(yq)[0]
            torch.log(L + self.net_penalty() if P else L).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            self.souffle(i)
            if log and (i + 1) % log == 0:
                self.report(f"{i + 1:6d} ", self.ys(), t0)
        self.y = [torch.round(y).detach() for y in self.ys()]
        for z in self.z:
            z.requires_grad_(False)
        best = (float("inf"), None)
        for i in range(n2 + 1 if P else 0):
            L = self.loss(self.y)[0] + self.net_penalty()
            if L.item() < best[0]:
                best = (L.item(), [p.detach().clone() for p in P])
            if i < n2:
                torch.log(L).backward()
                opt.param_groups[1]["lr"] = hp["lr_net"] * _cos(0.3, 0.01, i / n2)
                opt.step()
                opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, b in zip(P, best[1] or []):
                p.copy_(b)
        if log:
            self.report("final  ", self.y, t0)
        return self

    @torch.no_grad()
    def quantize(self):
        """Pour chaque groupe reglable : garder le poids commun, ou coder un ecart au pas 2^-q."""
        if self.rapide:
            return R.quantize(self)
        cur, plan = dict(self.base), {}
        if self.hp["tune"]:
            cur.update({k: self.th[k].detach().clone() for k in self.tun})
        for k in self.tun if self.hp["tune"] else []:
            d = (self.th[k] - self.base[k]).double()
            cur[k] = self.base[k]
            best = (self.loss(self.y, cur)[0].item(), None, self.base[k])
            bad = 0
            for q in range(4, 13):
                v = torch.round(d * 2 ** q)
                if not v.any():
                    continue
                vi = v.cpu().numpy().astype(np.int64).ravel()
                if np.abs(vi).max() > NET_AMAX:
                    break
                si, bits = E.best_scale(vi, None, NET_AMAX)
                cur[k] = (self.base[k].double() + v / 2 ** q).float()
                J = self.loss(self.y, cur)[0].item() + self.lam * (bits + 11) / self.npx
                if J < best[0]:
                    best, bad = (J, (q, si, vi), cur[k]), 0
                else:
                    bad += 1
                    if bad >= 4:
                        break
            cur[k] = best[2]
            if best[1]:
                plan[k] = best[1]
        return cur, plan

    def encode(self, mix=True):
        """mix=False : codage de la version 2, sans melange adaptatif."""
        cur, plan = self.quantize()
        lat = [y[0].cpu().numpy().astype(np.int64) for y in self.y]
        amax = max(1, max(int(np.abs(a).max()) for a in lat))
        S, F, per = [], [], {}
        S2, F2, mod = [], [], mixing.Modele() if mix else None
        grille = R.grille if self.rapide else E.model_grid

        def coder(k, c, base, net):
            s, f, m, si = grille(lat[k][c], base, E.CAUSAL, *net, k, amax, E.INV_SCALE, E.EXPNEG)
            S.append(s.ravel())
            F.append(f.ravel())
            per[k, c] = float((E.PROB_BITS - np.log2(F[-1])).sum() / 8)
            if mix:
                a, b = mod.encode(lat[k][c], m, si, k, c, amax)
                S2.append(a)
                F2.append(b)
            return lat[k][c], m, si

        walk(cur, self.cfg, self.h, self.w, self.li, coder)
        bw, groups = BitWriter(), []
        for k in self.tun:
            bw.put(k in plan, 1)
            if k in plan:
                q, si, vi = plan[k]
                bw.put(q, 4)
                bw.put(si, 7)
                groups.append((vi, si, None))
        head = struct.pack(HEAD, MAGIC, self.pid, self.li, self.w, self.h, amax) + bw.bytes()
        data = head + E.encode_stream(groups, NET_AMAX, np.concatenate(S), np.concatenate(F))
        plain = len(data)
        if mix:
            d2 = bytes([MAGIC_MIX]) + head[1:] + \
                E.encode_stream(groups, NET_AMAX, np.concatenate(S2), np.concatenate(F2))
            data = min(data, d2, key=len)       # le plus petit des deux formats
        with torch.no_grad():
            est = self.loss(self.y, cur)[2].item() / 8
        self.info = dict(bytes=len(data), sans_melange=plain, latents=sum(per.values()), estime=est, per=per,
                         groupes=len(plan))
        return data


def load_analysis(pid, cfg, dev):
    from .analysis import Analysis
    key = ("ana", pid, dev)
    if key not in _CACHE:
        net = Analysis(cfg).to(dev)
        sd = torch.load(os.path.join(HERE, "priors", f"e{pid}.pt"), map_location=dev, weights_only=True)
        net.load_state_dict({k: v.float() for k, v in sd.items()})
        _CACHE[key] = net.requires_grad_(False)
    return _CACHE[key]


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


# --- interface publique ------------------------------------------------------------------

def encode(img, lam=1e-3, iters=1000, pid=PID, log=0, mix=True, **hp):
    """Image uint8 (H,W,3) -> octets du fichier .lfc. rapide=False : ancien encodeur, plus lent."""
    return Trainer(img, lam, pid, **hp).fit(iters, log=log).encode(mix)


def _header(data):
    """(cfg, poids, code de lambda, w, h, amax, flux, tete, groupes de poids)."""
    n = struct.calcsize(HEAD)
    if len(data) < n + 8 or data[0] not in (MAGIC, MAGIC_MIX):
        raise ValueError("ce n'est pas un fichier .lfc version 2")
    _, pid, li, w, h, amax = struct.unpack(HEAD, data[:n])
    cfg, base = load_prior(pid)
    th = dict(base)
    br = BitReader(data[n:])
    specs = [(k, br.get(4), br.get(7)) for k in M.tunable(cfg) if br.get(1)]
    a = n + (br.p + 7) // 8
    sd, groups = E.StreamDecoder(data[a:]), []
    for k, q, si in specs:
        v = sd.ints(th[k].numel(), si, None, NET_AMAX)
        groups.append((v, si, None))
        th[k] = (th[k].double() + torch.from_numpy(v).view(th[k].shape).double() / 2 ** q).float()
    if data[0] == MAGIC_MIX:
        sd.mix = mixing.Modele()
    return cfg, th, li, w, h, amax, sd, data[:a], groups


def parse(data):
    """Octets -> (cfg, poids, latents, mu, log-echelles, code de lambda)."""
    cfg, th, li, w, h, amax, sd, _, _ = _header(data)
    sh = M.level_shapes(h, w, cfg.levels)
    ys, mus, lss = walk(th, cfg, h, w, li, lambda k, c, base, net: sd.grid(*sh[k], base, net, k, c, amax))
    return cfg, th, ys, mus, lss, li


def recode(data):
    """Fichier v2 -> fichier v2.1 avec melange. L'image decodee est la meme."""
    cfg, th, li, w, h, amax, sd, head, groups = _header(data)
    if data[0] != MAGIC:
        raise ValueError("ce fichier utilise deja le melange")
    sh, mod, S, F = M.level_shapes(h, w, cfg.levels), mixing.Modele(), [], []

    def coder(k, c, base, net):
        lat, mu, si = sd.grid(*sh[k], base, net, k, c, amax)
        s, f = mod.encode(lat, mu, si, k, c, amax)
        S.append(s)
        F.append(f)
        return lat, mu, si
    walk(th, cfg, h, w, li, coder)
    return bytes([MAGIC_MIX]) + head[1:] + E.encode_stream(groups, NET_AMAX, np.concatenate(S), np.concatenate(F))


def decode_python(data):
    """Decodeur d'origine (torch, numba, CPU). Il n'est pas protege contre les fichiers pieges."""
    cfg, th, ys, mus, lss, li = parse(data)
    with torch.no_grad():
        y = M.synth(th, cfg, ys, mus, lss, torch.tensor([li]))
    return (y[0].permute(1, 2, 0) * 255).round().clamp(0, 255).byte().numpy()
