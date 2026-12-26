"""Valeur de la chroma fine, mesuree DANS AVIF : meme codeur, mais la chroma de la photo est d'abord limitee a la demi-resolution (celle de la v2)."""
from outils import *
import torch
from ref_codecs import avif10
from lfcomp import model as M
torch.set_num_threads(1)
half = torch.tensor(M.BICUBIC)
def demi(x):
    """Projection (moindres carres iteratifs) de la chroma sur l'espace 'grille x0,5 puis agrandissement x2 de la v2'."""
    o = x.astype(np.float32) @ AX.T.astype(np.float32); c = torch.from_numpy(o[..., 1:].transpose(2, 0, 1))[None]; rec = torch.zeros_like(c); g = 0
    for _ in range(30):
        g = g + 1.2 * torch.nn.functional.avg_pool2d(c - rec, 2); rec = M.up2(g, half, *c.shape[-2:])
    o[..., 1:] = rec[0].numpy().transpose(1, 2, 0); return np.clip(np.rint(o @ AX), 0, 255).astype(np.uint8)
F = os.path.join(ICI, "chroma_avif.csv"); fait = set(tuple(l.split(",")[:3]) for l in open(F)) if os.path.exists(F) else set()
for q in (27, 36, 44):
    for im in IMS:
        x = orig(im)
        for nom, y in (("plein", x), ("demi", demi(x))):
            for d in (0, 3):
                if (im, nom, str(q + d)) in fait: continue
                b, rec = avif10(y, q + d, speed=2); open(F, "a").write(f"{im},{nom},{q+d},{len(b)},{psnr(x, rec):.4f}\n")
        print(q, im, "limite demi : PSNR %.2f" % psnr(x, demi(x)), flush=True)
