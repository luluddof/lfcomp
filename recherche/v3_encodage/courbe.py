"""Etape 2 : lnJ selon les iterations et le depart. « regle » = latents de 1000 iterations, autre graine (borne optimiste)."""
from banc import *
IT = dict(analyse=(100, 200, 300, 500, 1000), pyramide=(300,), regle=(100, 300, 500), doux=(100, 300))
if __name__ == "__main__":
    for li in map(int, sys.argv[2].split(",")):
        for n in sys.argv[1].split(","):
            for d, its in IT.items():
                for it in its:
                    if d == "doux": essai("dep_regle_doux", n, li, it, dep="regle", lr_lat=.02, T0=.15, s0=.17)
                    else: essai("dep_" + d, n, li, it, dep=d)
