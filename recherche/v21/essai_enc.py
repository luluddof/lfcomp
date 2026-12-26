"""Options de l'encodeur, reseaux livres 2, vrais octets : RDO, ecarts de poids, 3000 iterations.
essai_enc.py photo lambda iterations nom=hp ..."""
from outil import *
n, lam, it = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
for a in sys.argv[4:]:
    nom, hp = a.split("=", 1); t = time.time()
    tr = C.Trainer(image(n), lam, 2, **eval("dict(%s)" % hp)).fit(it); lj, o, p = cout(tr); i = tr.info
    print(f"{n} {lam:g} {it} it. {nom:10s} lnJ {lj:.4f} {o} o (sans melange {i['sans_melange']}) {p:.3f} dB, poids {i['groupes']} groupes, latents {i['latents']:.0f} o"
          + (f", rdo {tr.rdo_gain:+.4f} {tr.rdo_log}" if tr.hp["rdo"] else "") + f" {time.time()-t:.0f}s", flush=True)
