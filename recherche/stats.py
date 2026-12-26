"""1. Ou vont les octets ?"""
import sys; from commun import *
for img in sys.argv[1].split(","):
    d = charge(img); T = d["total"]; L = d["base"].sum() / 8
    print(f"== kodim{img} : {T} o, latents {L:.0f} ({100*L/T:.1f} %), reseaux+entete {T-L:.0f} ({100-100*L/T:.1f} %), amax {d['amax']}")
    print("grille   symboles   octets  %fichier  %zeros  bit/symb  b median")
    for g, (k, c) in enumerate(d["gr"]):
        m = d["g"] == g; n = d["n"][m]
        print(f" n{k}c{c} {m.sum():9d} {d['base'][m].sum()/8:8.0f} {100*d['base'][m].sum()/8/T:8.1f} {100*(n==0).mean():7.1f} {d['base'][m].mean():8.3f} {2**np.median(d['ls'][m]+k):8.3f}")
    z = d["n"] == 0
    print(f" zeros : {100*z.mean():.1f} % des symboles, {100*d['base'][z].sum()/8/T:.1f} % des octets")
