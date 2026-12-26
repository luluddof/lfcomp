"""Recadrages CLIC valid (reduits par 2, 768x512) et leur reference AVIF 10 bits."""
import csv, glob, os, sys
import numpy as np
from PIL import Image
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [R, R + "/bench"]
D = R + "/data/clic_dev"

def make():
    os.makedirs(D, exist_ok=True)
    fs = [f for f in sorted(glob.glob(R + "/data/clic_valid/*.png")) if min(Image.open(f).size) >= 1024 and max(Image.open(f).size) >= 1536]
    np.random.default_rng(0).shuffle(fs)
    for i, f in enumerate(fs[:24]):
        im = Image.open(f).convert("RGB")
        if im.size[1] > im.size[0]: im = im.transpose(Image.ROTATE_90)
        im = im.resize((im.size[0] // 2, im.size[1] // 2), Image.LANCZOS)
        x, y = (im.size[0] - 768) // 2, (im.size[1] - 512) // 2
        im.crop((x, y, x + 768, y + 512)).save(f"{D}/{'t' if i < 8 else 'v'}{i:02d}.png")
        print(i, os.path.basename(f), im.size)

def one(n):
    import ref_codecs as rc, metrics
    rgb = np.asarray(Image.open(f"{D}/{n}.png").convert("RGB"))
    out = []
    for crf in (10, 16, 22, 28, 34, 40, 46, 52, 58, 62):
        r = rc.avif10(rgb, crf)
        b, d = r[0], r[1]
        b = b if isinstance(b, int) else len(b)
        out.append([n, "avif444_10b", crf, b, f"{b*8/393216:.6f}", f"{metrics.psnr_rgb(rgb, d):.4f}", f"{metrics.ms_ssim_rgb(rgb, d):.6f}"])
    return out

if __name__ == "__main__":
    make()
    from concurrent.futures import ProcessPoolExecutor as P
    ns = [f[:-4] for f in sorted(os.listdir(D)) if f.endswith("png")]
    with P(4) as p, open(R + "/bench/results/ref_clicdev.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("image,codec,setting,bytes,bpp,psnr,msssim".split(","))
        for rows in p.map(one, ns): w.writerows(rows); fh.flush()
    print("fini")
