"""Version livree dans lfcomp/ : memes latents, ancienne et nouvelle ecriture, photos entieres."""
from outils import *
import outils; C.Trainer.__init__ = outils._init
g = Garde()
for n, li in (("t00", 0), ("t05", 0), ("t00", 13), ("t05", 13)):
    tr = C.Trainer(photo(n), M.lam_of(li), pause=g).fit(200); r = {}
    for tour in range(2):
        for tr.rapide in (False, True): g(2.); t = sync(); d = tr.encode(); r[tr.rapide] = d, sync() - t
    print(n, li, "groupes", tr.info["groupes"], "octets", len(r[False][0]), len(r[True][0]), "identiques", r[False][0] == r[True][0], "temps %.2f %.2f s" % (r[False][1], r[True][1]), "max", g.maxi, flush=True)
