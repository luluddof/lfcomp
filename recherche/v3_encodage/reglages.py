"""Etape 3b : reglages d'optimiseur pour peu d'iterations. reglages.py iterations photos lis variante ..."""
from banc import *
V = dict(
    base={}, lat10=dict(lr_lat=.1), lat03=dict(lr_lat=.03), net10=dict(lr_net=1e-3), net20=dict(lr_net=2e-3), T15=dict(T0=.15, s0=.18),
    T35=dict(T0=.35), b9=dict(b1=.9, b2=.95), b99=dict(b1=.9, b2=.99), fin05=dict(hard=.05), fin0=dict(lr_end=.1),
    exp07=dict(fin_exp=.7), exp15=dict(fin_exp=1.5), lev1=dict(lev=1.), lev2=dict(lev=2.), fin=dict(quand="fin", hard=.2),
    lat07=dict(lr_lat=.07), lat10net10=dict(lr_lat=.1, lr_net=1e-3), lat10net20=dict(lr_lat=.1, lr_net=2e-3),
    lat07net10=dict(lr_lat=.07, lr_net=1e-3), lat15=dict(lr_lat=.15))
if __name__ == "__main__":
    it = int(sys.argv[1]); cas = [(n, int(l)) for n in sys.argv[2].split(",") for l in sys.argv[3].split(",")]
    ref = [lire().get(f"dep_analyse|{n}|{l}|{it}|0", None) or essai("base", n, l, it) for n, l in cas]; ref = [r["lnJ"] for r in ref]      # dep_analyse = memes reglages
    for v in sys.argv[4:]:
        h = {}
        for p in v.split("+"): h.update(V[p])
        d = np.array([essai(v, n, l, it, **h)["lnJ"] for n, l in cas]) - ref
        print(f"== {it} it {v}: moyenne {d.mean():+.4f} erreur type {d.std(ddof=1) / len(d) ** .5:.4f}", np.round(d, 4), flush=True)
