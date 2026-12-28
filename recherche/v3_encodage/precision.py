"""L'ecart rapide - original vient-il de la precision ou du hasard ? Trois graines, meme nombre d'iterations."""
from banc import *
it = int(sys.argv[3])
for n in sys.argv[1].split(","):
    for li in map(int, sys.argv[2].split(",")):
        for gr in (0, 1, 2):
            essai("prec_bf16", n, li, it, gr); essai("prec_f32", n, li, it, gr, f32=True); essai("prec_origine", n, li, it, gr, moteur="origine")
