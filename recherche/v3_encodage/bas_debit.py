"""Essai demande : lambda 0,01 (code 13), photos texturees. (a) actuel 1000 ; (b) lambda 0,003 (code 6) puis croissant ;
(b2) 500 iterations completes a 0,003, latents remis a l'echelle, puis 500 a 0,01 ; (c) actuel 4000."""
from banc import *
rampe = lambda t: 6. if t < .4 else 13. if t >= .7 else 6. + 7. * (t - .4) / .3
for n in sys.argv[1].split(","):
    essai("bas_a", n, 13, 1000)
    d6 = Rapide(photo(n), M.lam_of(6), garde=g)              # depart actuel a 0,003
    essai("bas_b", n, 13, 1000, dep=[y * 2. ** (-7 / 8) for y in d6.ys()], rampe=rampe)
    cle = f"bas_b2|{n}|13|500|0"
    if cle not in lire():
        t = Rapide(photo(n), M.lam_of(6), garde=g, tune=False); t.fit(500)
        essai("bas_b2", n, 13, 500, dep=[y * 2. ** (-7 / 8) for y in t.ys()])
    essai("bas_c", n, 13, 4000)
