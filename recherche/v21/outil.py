"""Outils communs v2.1 : priorite normale, Guard, reglage par image, cout reel (octets du fichier)."""
import os, sys, time, math, ctypes
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [R, R + "/bench"]; os.chdir(R)
import numpy as np, torch
from PIL import Image
from lfcomp import codec as C, model as M
from lfcomp.train_prior import Guard
if os.name == "nt":
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x20)      # normale
torch.set_num_threads(4)
_g, _loss, _last = Guard(), C.Trainer.loss, [time.time()]
def _f(self, *a, **k):
    _g(min(.5, time.time() - _last[0])); _last[0] = time.time()
    return _loss(self, *a, **k)
C.Trainer.loss = _f
def image(n): return np.array(Image.open(f"data/clic_dev/{n}.png").convert("RGB"))
def cout(tr):
    """lnJ avec les vrais octets et la distorsion de l'encodeur (flottants, sans arrondi 8 bits)."""
    d = tr.encode()
    with torch.no_grad(): m = tr.loss(tr.y, tr.quantize()[0])[1].item()
    return math.log(1e4 * (m + tr.lam * len(d) * 8 / tr.npx)), len(d), -10 * math.log10(m)
