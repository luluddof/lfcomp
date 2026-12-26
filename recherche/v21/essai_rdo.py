"""RDO des symboles : meme reglage, 1000 it., avec et sans. Reference : diag.jsonl (cas analyse)."""
from outil import *
import json
ref = {r["im"]: r for r in map(json.loads, open("data/runs/v21/diag.jsonl")) if r["cas"] == "analyse"}
hp = eval("dict(%s)" % sys.argv[2])
for n in sys.argv[1].split(","):
    t = time.time(); tr = C.Trainer(image(n), LAM, **hp).fit(1000); lj, o, p = cout(tr); r = ref[n]
    print(f"{n} sans {r['lnJ']:.4f} {r['octets']} o {r['psnr']:.3f} dB | avec {lj:.4f} {o} o {p:.3f} dB | rdo seul {tr.rdo_gain:+.4f} essais/gardes {tr.rdo_log} {time.time()-t:.0f}s", flush=True)
