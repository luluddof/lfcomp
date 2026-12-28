"""Pourquoi le gain de temps varie-t-il ? ms par iteration, ancien et nouveau, selon trois causes possibles :
attente de la carte toutes les 5 iterations (sync), pauses de la garde (pause), processeur occupe par d'autres (charge)."""
from outils import *
import subprocess as sp, ctypes
import outils; C.Trainer.__init__ = outils._init
def cpu():
    v = [ctypes.c_ulonglong() for _ in range(3)]; ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, v)); return [a.value for a in v]
def horloge(): return int(sp.run(["nvidia-smi", "--query-gpu=clocks.gr", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout)
g = Garde(); x = photo("t00"); N = 60; R = {}
def mesure(rapide, mode, li):
    while True:
        g.lit()
        if g.temp <= 77 and not jeu(): break
        time.sleep(3)
    s = [0.]
    def dort(dt): t = time.perf_counter(); time.sleep(.4); s[0] += time.perf_counter() - t
    tr = C.Trainer(x, M.lam_of(li), rapide=rapide, pause={"rien": None, "sync": lambda dt: None, "pause": dort}[mode])
    c0, t = cpu(), sync(); tr.fit(N); d = sync() - t - s[0]; c1 = cpu(); i, k, u = (b - a for a, b in zip(c0, c1))
    return d / N * 1e3, 100 * (1 - i / (k + u)), horloge()
[C.Trainer(x, 1e-3, rapide=r).fit(30) for r in (False, True)]
for charge in (0, 1):
    P = [sp.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(12)] if charge else []
    try:
        for tour in range(3 if not charge else 2):
            for li in (0, 13):
                for mode in ("rien", "sync", "pause") if not charge else ("rien",):
                    for r in (False, True) if tour % 2 == 0 else (True, False): R.setdefault((charge, li, mode, r), []).append(mesure(r, mode, li))
    finally: [p.kill() for p in P]
for (c, li, m, _), a in R.items():
    if not _:
        b = R[c, li, m, True]; f = lambda v, i: np.mean([q[i] for q in v])
        print(f"charge {c} lambda {li:2d} {m:5s} | ancien {f(a,0):6.1f} ms ({min(q[0] for q in a):.0f}-{max(q[0] for q in a):.0f}) processeur {f(a,1):.0f} % carte {f(a,2):.0f} MHz"
              f" | nouveau {f(b,0):5.1f} ms ({min(q[0] for q in b):.0f}-{max(q[0] for q in b):.0f}) processeur {f(b,1):.0f} % carte {f(b,2):.0f} MHz | rapport {f(a,0)/f(b,0):.2f}", flush=True)
print("max", g.maxi, "C")
