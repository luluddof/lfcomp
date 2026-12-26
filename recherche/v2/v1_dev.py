"""v1 (archive) sur les recadrages de reglage, en vrais octets. a priori p1."""
import csv, os, sys, time
import numpy as np, torch
from PIL import Image
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [R + "/archive_v1", R + "/bench"]
from lfcomp import codec as C
import metrics
torch.set_num_threads(4)
out = R + "/bench/results/v1_clicdev.csv"
names = sys.argv[1].split(","); it = int(sys.argv[2])
new = not os.path.exists(out)
done = set() if new else {(r["image"], r["codec"], r["setting"]) for r in csv.DictReader(open(out))}
with open(out, "a", newline="") as fh:
    w = csv.writer(fh)
    if new: w.writerow("image,codec,setting,bytes,bpp,psnr,msssim".split(","))
    for n in names:
        im = np.array(Image.open(f"{R}/data/clic_dev/{n}.png").convert("RGB"))
        for lam in (3e-4, 1e-3, 3e-3, 1e-2):
            if (n, f"lfcomp1_{it}", f"{lam:g}") in done: continue
            t = time.time(); d = C.encode(im, lam, it, 1); te = time.time() - t
            x = C.decode(d)
            w.writerow([n, f"lfcomp1_{it}", f"{lam:g}", len(d), f"{len(d)*8/393216:.6f}", f"{metrics.psnr_rgb(im, x):.4f}", f"{metrics.ms_ssim_rgb(im, x):.6f}"]); fh.flush()
            print(n, lam, len(d), f"{metrics.psnr_rgb(im, x):.2f} {te:.0f}s", flush=True)
