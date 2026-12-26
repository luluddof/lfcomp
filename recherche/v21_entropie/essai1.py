"""2. Le melangeur de la v1, tel quel, sur les fichiers v2 (debit ideal, % du fichier)."""
import melange1 as MX, time, sys
from outil import *
def adapte(d):
    lev = np.concatenate([np.full(h * w, k) for k, c, h, w in d["g"]]); q = 2. ** lev
    return dict(n=d["n"].copy(), mu=d["mu"] / 32 / q, ls=d["si"] / 8 - 5. - lev, lev=lev, comp=lev,
        g=np.concatenate([np.full(h * w, i) for i, (k, c, h, w) in enumerate(d["g"])]), w=np.concatenate([np.full(h * w, w) for k, c, h, w in d["g"]]), gr=d["g"])
m = MX.masque
V = {"arm+biais": (.002, m(0, 8), 255, 0, .002), "+echelles": (.002, m(0, 8, 10, 11), 255, 0, .002), "+locales": (.002, m(0, 1, 2, 8), 255, 0, .002),
     "+histos": (.002, m(0, 5, 6, 7, 8, 9), 255, 0, .002), "tout": (.002, 4095, 255, 0, .002), "tout+SSE": (.001, 4095, 255, .4, .001)}
for im in (DEV if len(sys.argv) < 2 else sys.argv[1].split(",")):
    for l in LAMS:
        d = charge(im, l); a = adapte(d); s = f"{im} {l:7s}"
        for nom, p in V.items():
            t = time.time(); b = MX.lance(a, p)[0].sum(); s += f" {nom} {100*(b-d['bits'].sum())/8/d['total']:+.2f}"
        print(s, f"({time.time()-t:.1f}s)", flush=True)
