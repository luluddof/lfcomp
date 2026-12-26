"""Pour chaque morceau : perte d'AVIF sans ses outils orientes. Puis lien avec l'ecart v2/AVIF."""
from outils import *
from ref_codecs import avif10
R1 = ":enable-rect-partitions=0:enable-ab-partitions=0:enable-1to4-partitions=0:enable-rect-tx=0"
CAS = {"base": "", "base+3": "", "isotrope": R1 + ":enable-directional-intra=0:use-intra-dct-only=1", "blocs_16max": ":max-partition-size=16",
       "sans_dir": ":enable-directional-intra=0", "carre": R1, "dct_seule": ":use-intra-dct-only=1", "sans_cfl": ":enable-cfl-intra=0"}
F = os.path.join(ICI, "morceaux_outils.csv"); fait = set(tuple(l.split(",")[:4]) for l in open(F)) if os.path.exists(F) else set()
for cas in CAS:
    for im in IMS:
        x = orig(im)
        for r in range(2):
            for c in range(3):
                if (cas, im, str(r), str(c)) in fait: continue
                y = x[r * 256:r * 256 + 256, c * 256:c * 256 + 256].copy(); d, rec = avif10(y, 36 + 3 * (cas == "base+3"), speed=2, plus="tune=psnr:sb-size=64" + CAS[cas])
                open(F, "a").write(f"{cas},{im},{r},{c},{len(d) - 280},{psnr(y, rec):.4f}\n")
    print(cas, flush=True)
