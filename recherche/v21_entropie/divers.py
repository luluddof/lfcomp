"""Décodage dans un processus neuf ; fichiers abîmés ; temps ajouté au codage."""
import time; t = time.time()
import sys
from codec21 import *
torch.set_num_threads(2)
p = os.path.join(ICI, "cache", sys.argv[1]); b = open(p, "rb").read(); decode(b); print(f"{sys.argv[1]} : processus neuf, imports compris {time.time()-t:.1f}s")
if len(sys.argv) > 2:
    for nom, x in (("tronque", b[:len(b) // 2]), ("abime", b[:len(b) // 2] + bytes([b[len(b) // 2] ^ 255]) + b[len(b) // 2 + 1:])):
        t = time.time()
        try: parse(x); r = "lu sans erreur (latents faux)"
        except ValueError as e: r = f"ValueError : {e}"
        print(nom, r, f"{time.time()-t:.1f}s")
    a = open(os.path.join(DOS, sys.argv[1].replace("lf21", "lfc")), "rb").read(); recode(a); t = time.time(); C.parse(a); u = time.time(); recode(a); print(f"codage du melange : +{time.time()-u-(u-t):.1f}s")
