"""Ligne de commande : python -m lfcomp encode|decode|at ..."""
import argparse
import time

import numpy as np
from PIL import Image

from . import fonction

OEIL = 0.003        # force conseillee du mode oeil : voir recherche/v3_oeil/RAPPORT.md


def main():
    ap = argparse.ArgumentParser(prog="lfcomp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode", help="image -> fonction .lfc")
    e.add_argument("image")
    e.add_argument("sortie")
    e.add_argument("--lam", type=float, default=1e-3, help="petit = belle image, grand = petit fichier")
    e.add_argument("--iters", type=int, default=1000)
    e.add_argument("--lent", action="store_true", help="ancien encodeur, sans graphe CUDA")
    e.add_argument("--oeil", type=float, nargs="?", const=OEIL, default=0.0, metavar="FORCE",
                   help=f"mode oeil : garde mieux ce que l'oeil voit (force {OEIL:g} si vous ne la donnez pas)")
    d = sub.add_parser("decode", help="fonction .lfc -> image")
    d.add_argument("fichier")
    d.add_argument("image")
    d.add_argument("--python", action="store_true", help="decodeur d'origine, plus lent ; fichiers surs seulement")
    f = sub.add_parser("at", help="valeur de la fonction au point (x, y)")
    f.add_argument("fichier")
    f.add_argument("x", type=float)
    f.add_argument("y", type=float)
    a = ap.parse_args()
    t = time.time()
    if a.cmd == "encode":
        from . import codec             # torch : seulement pour creer un fichier
        im = np.array(Image.open(a.image).convert("RGB"))
        data = codec.encode(im, a.lam, a.iters, log=max(1, a.iters // 10), rapide=not a.lent,
                            oeil=a.oeil)
        with open(a.sortie, "wb") as fh:
            fh.write(data)
        print(f"{len(data)} octets, {len(data) * 8 / im.shape[0] / im.shape[1]:.4f} bpp, {time.time() - t:.0f} s")
    elif a.cmd == "decode":
        with open(a.fichier, "rb") as fh:
            Image.fromarray(fonction.decode(fh.read(), not a.python)).save(a.image)
        print(f"{time.time() - t:.1f} s")
    else:
        print([round(float(v), 1) for v in fonction.load(a.fichier)(a.x, a.y)])


if __name__ == "__main__":
    main()
