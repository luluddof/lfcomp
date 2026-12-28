"""Original contre rapide, memes iterations : lnJ, groupes, temps. essai3.py photos lis iterations"""
from rapide import *
import quant
g = Garde(); _l = C.Trainer.loss
def bilan(nom, tr, dt, extra=""):
    cur, plan = quant.quantize(tr); a = lnJ(tr, tr.y, cur); b = lnJ(tr, tr.y, tr.base)
    dep = float(torch.cat([(tr.th[k] - tr.base[k]).flatten() for k in tr.tun]).abs().max())
    R = dict(nom=nom, lnJ=a[0], psnr=a[1], bpp=a[2], base=b[0], groupes=len(plan), t=dt, dep=dep)
    print(nom, "lnJ %.4f psnr %.3f bpp %.4f sans ecarts %.4f groupes %d temps %.1f depl %.4f" % (*a, b[0], len(plan), dt, dep), extra, flush=True); return R
if __name__ == "__main__":
    F_ = ICI + "essai3.json"; R = json.load(open(F_)) if os.path.exists(F_) else []
    it = int(sys.argv[3])
    for n in sys.argv[1].split(","):
        for li in map(int, sys.argv[2].split(",")):
            for quoi in ("original", "rapide"):
                cl = C.Trainer if quoi == "original" else Rapide
                tr = cl(photo(n), M.lam_of(li), **({} if quoi == "original" else dict(garde=g)))
                if quoi == "original":
                    c = [0, time.time()]
                    def f(self, *a, **k):
                        c[0] += 1
                        if c[0] % 10 == 0: g(time.time() - c[1]); c[1] = time.time()
                        return _l(self, *a, **k)
                    C.Trainer.loss = f
                t, p0 = sync(), g.pause; tr.fit(it); dt = sync() - t - g.pause + p0; C.Trainer.loss = _l
                R.append(bilan(f"{n} {li} {it} {quoi}", tr, dt)); json.dump(R, open(F_, "w"))
