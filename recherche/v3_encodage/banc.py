"""Banc commun : reglage rapide, puis quantize ; lnJ avec le vrai cout approche des ecarts de poids.
Resultats dans banc.json (cle = essai|photo|li|iterations|graine). Un essai deja fait n'est pas refait."""
from rapide import *
import quant
g = Garde(); FB = ICI + "banc.json"
def lire(): return json.load(open(FB)) if os.path.exists(FB) else {}
def bilan(tr):
    """lnJ apres quantize ; le debit compte les ecarts de poids codes."""
    cur, plan = quant.quantize(tr)
    with torch.no_grad(): J, m, b = tr.loss(tr.y, cur)
    bits = b.item() + sum(E.laplace_bits(v, si, None, C.NET_AMAX) + 11 for q, si, v in plan.values())
    return dict(lnJ=math.log(1e4 * (m.item() + tr.lam * bits / tr.npx)), psnr=-10 * math.log10(m.item()), bpp=bits / tr.npx,
                groupes=len(plan), t=getattr(tr, "t_net", 0.))
REF = {}
def depart(nom, n, li):
    """Latents de depart (unites de y)."""
    x = photo(n); tr = C.Trainer(x, M.lam_of(li))
    if nom == "actuel": return None
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        if nom == "analyse": return [y.float() for y in C.load_analysis(tr.pid, tr.cfg, "cuda")(tr.x, tr.l)]
        if nom == "pyramide": return [(p / (M.step(tr.lam) * 2.0 ** -k)).float() for k, p in enumerate(M.pyramid(tr.x, tr.cfg))]
    if nom == "regle":                        # 1000 iterations, autre graine : borne optimiste
        if (n, li) not in REF:
            t = Rapide(x, M.lam_of(li), garde=g, seed=77); t.fit(1000); REF[n, li] = [y.clone() for y in t.ys()]
        return REF[n, li]
def essai(nom, n, li, it, graine=0, dep=None, **hp):
    R = lire(); cle = f"{nom}|{n}|{li}|{it}|{graine}"
    if cle in R: return R[cle]
    y0 = dep if isinstance(dep, list) else depart(dep or "actuel", n, li)
    tr = Rapide(photo(n), M.lam_of(li), garde=g, seed=graine, **hp)
    if y0 is not None: tr.z = [(y / tr.hp["lev"] ** k).detach().clone() for k, y in enumerate(y0)]
    r0 = lnJ(tr, tr.ys())[0]; t, p = sync(), g.pause; tr.fit(it); tr.t_net = sync() - t - g.pause + p
    r = bilan(tr); r["depart"] = r0; r["prep"] = tr.t_prep
    R = lire(); R[cle] = r; json.dump(R, open(FB, "w"), indent=0)
    print(cle, " ".join(f"{a} {b:.4f}" for a, b in r.items()), f"{g.temp}C max {g.maxi} pause {g.pause:.0f}s", flush=True); return r
