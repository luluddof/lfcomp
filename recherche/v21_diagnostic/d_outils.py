"""Q3 : que vaut chaque outil d'AVIF sur ces photos ? On le coupe, on mesure octets et PSNR.
Ecart de debit a PSNR egal : pente locale de la courbe du meme fichier (2 CRF)."""
from outils import *
import time
from ref_codecs import avif10
B = "tune=psnr:sb-size=64"
CAS = {"base": "", "base+3": "", "sans_directionnel": ":enable-directional-intra=0", "sans_cfl": ":enable-cfl-intra=0",
       "sans_filtres": ":enable-cdef=0:enable-restoration=0", "sans_wiener": ":enable-restoration=0",
       "sans_palette_ibc": ":enable-palette=0:enable-intrabc=0", "ecran_force": ":tune-content=screen",
       "blocs_16max": ":max-partition-size=16", "dct_seule": ":use-intra-dct-only=1", "sans_treillis": ":disable-trellis-quant=1",
       "carre_seul": ":enable-rect-partitions=0:enable-ab-partitions=0:enable-1to4-partitions=0:enable-rect-tx=0",
       "isotrope": ":enable-rect-partitions=0:enable-ab-partitions=0:enable-1to4-partitions=0:enable-rect-tx=0:enable-directional-intra=0:use-intra-dct-only=1"}
CRF = dict(v08=34, v09=36, v10=34, v11=36, v12=36, v13=36)
F = os.path.join(ICI, "outils_avif.csv")
fait = set(tuple(l.split(",")[:2]) for l in open(F)) if os.path.exists(F) else set()
for cas in CAS:
    for im in IMS:
        if (im, cas) in fait: continue
        x = orig(im); t = time.time()
        try:
            d, rec = avif10(x, CRF[im] + 3 * (cas == "base+3"), speed=2, plus=B + CAS[cas])
        except RuntimeError as e:
            print(cas, "REFUSE", str(e)[-150:], flush=True); break
        open(F, "a").write(f"{im},{cas},{len(d)},{psnr(x, rec):.4f}\n")
        print(im, cas, len(d), "%.3f" % psnr(x, rec), "%.1fs" % (time.time() - t), flush=True)
