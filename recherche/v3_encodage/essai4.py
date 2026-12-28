"""Fichier complet : encode d'origine contre encode rapide, octet par octet, et temps. essai4.py photos lis iterations"""
from rapide import *
import encodage, hashlib
g = Garde(); prem = True
for n in sys.argv[1].split(","):
    for li in map(int, sys.argv[2].split(",")):
        tr = Rapide(photo(n), M.lam_of(li), garde=g); tr.fit(int(sys.argv[3]))
        if prem: tr.encode(); encodage.encode(tr); prem = False           # chauffe et compilation
        g(2.); t = sync(); a = tr.encode(); ta = sync() - t
        g(2.); t = sync(); C.Trainer.quantize(tr); tq = sync() - t
        g(2.); encodage.T.clear(); t = sync(); b = encodage.encode(tr); tb = sync() - t
        print(n, li, "groupes", tr.info["groupes"], "octets", len(a), len(b), "identiques", a == b, "| origine %.2f s (quantize %.2f) | rapide %.2f s" % (ta, tq, tb),
              {k: round(v, 2) for k, v in encodage.T.items()}, f'{g.temp}C max {g.maxi}', flush=True)
