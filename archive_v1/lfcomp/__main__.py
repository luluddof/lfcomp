"""Ligne de commande : python -m lfcomp encode|decode|at ..."""
import argparse
import time

import numpy as np
from PIL import Image

from . import codec


def main():
    ap = argparse.ArgumentParser(prog="lfcomp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode", help="image -> fonction .lfc")
    e.add_argument("image")
    e.add_argument("sortie")
    e.add_argument("--lam", type=float, default=1e-3, help="petit = belle image, grand = petit fichier")
    e.add_argument("--iters", type=int, default=10000)
    e.add_argument("--prior", default="auto", help="numero d'a priori, 0 = aucun, auto = selon lam")
    d = sub.add_parser("decode", help="fonction .lfc -> image")
    d.add_argument("fichier")
    d.add_argument("image")
    f = sub.add_parser("at", help="valeur de la fonction au point (x, y)")
    f.add_argument("fichier")
    f.add_argument("x", type=float)
    f.add_argument("y", type=float)
    a = ap.parse_args()
    t = time.time()
    if a.cmd == "encode":
        im = np.array(Image.open(a.image).convert("RGB"))
        pid = codec.nearest_prior(a.lam) if a.prior == "auto" else int(a.prior)
        data = codec.encode(im, a.lam, a.iters, pid, log=max(1, a.iters // 10))
        with open(a.sortie, "wb") as fh:
            fh.write(data)
        print(f"{len(data)} octets, {len(data) * 8 / im.shape[0] / im.shape[1]:.4f} bpp, {time.time() - t:.0f} s")
    elif a.cmd == "decode":
        with open(a.fichier, "rb") as fh:
            Image.fromarray(codec.decode(fh.read())).save(a.image)
        print(f"{time.time() - t:.1f} s")
    else:
        print([round(float(v), 1) for v in codec.load(a.fichier)(a.x, a.y)])


if __name__ == "__main__":
    main()
