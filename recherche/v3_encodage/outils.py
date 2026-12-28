"""Outils communs aux essais de vitesse. Photos t00-t07 seulement."""
import sys, os, time, math, json, warnings, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings("ignore")
import numpy as np, torch
from PIL import Image
from lfcomp import codec as C, model as M, entropy as E, mixing
from lfcomp.train_prior import Guard, ROOT, on_ac
_init = C.Trainer.__init__
def _ancien(self, *a, **k):
    """Depuis l'integration dans lfcomp/, Trainer est rapide par defaut. Ces essais comparent a l'ancien calcul."""
    k.setdefault("rapide", False); _init(self, *a, **k)
C.Trainer.__init__ = _ancien
ICI = os.path.dirname(os.path.abspath(__file__)) + "/"
def photo(n):
    assert n[0] == "t", "seulement les photos t"
    return np.array(Image.open(f"{ROOT}/data/clic_dev/{n}.png").convert("RGB"))
def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()
    return time.perf_counter()
def lnJ(tr, ys, th=None):
    with torch.no_grad(): J, m, b = tr.loss([torch.round(y) for y in ys], th)
    return math.log(1e4 * J.item()), -10 * math.log10(m.item()), b.item() / tr.npx
def jeu():
    return "Geoplanetical" in subprocess.run(["tasklist", "/FI", "IMAGENAME eq Geoplanetical.exe"], capture_output=True, text=True, errors="ignore").stdout
class Garde(Guard):
    """Guard plus prudent : ralentit au-dessus de 74 C (temps double vers 77 C), pause complete au-dessus de 82 C jusqu'a moins de 76 C.
    Compte ses pauses, pour les retirer des temps mesures."""
    pause, maxi, tj = 0., 0, 0.
    def __init__(self, limit=74, haut=82, bas=76): super().__init__(limit); self.haut, self.bas = haut, bas
    def lit(self):
        o = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout
        self.temp = int(o or 99); self.maxi = max(self.maxi, self.temp)      # lecture ratee = prudence
    def __call__(self, dt):
        t = time.perf_counter()
        if time.monotonic() - self.t > 1.5:
            av = self.temp or 99; self.lit()
            if time.monotonic() - self.tj > 20:          # l'utilisateur joue : on lui laisse la carte
                while jeu(): time.sleep(20)
                self.tj = time.monotonic()
            if self.temp > self.haut or not on_ac():
                while self.temp >= self.bas or not on_ac(): time.sleep(3); self.lit()
            self.delay = min(4., .3 * max(0., self.temp - self.limit) + (.15 * max(0, self.temp - av) + .7 if self.temp > 66 else 0.)); self.t = time.monotonic()   # la hausse compte aussi
        if self.delay: time.sleep(self.delay * min(2., max(0., dt)))
        self.pause += time.perf_counter() - t
