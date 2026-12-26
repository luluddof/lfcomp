"""CLIC train -> un seul fichier uint8 : photos reduites (cote long d'environ 1000 px, comme Kodak x1,3)."""
import glob, os, sys, json
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor as P
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
fs = sorted(glob.glob(R + "/data/clic_train/**/*.png", recursive=True))
def f(a):
    i, p = a
    im = Image.open(p).convert("RGB"); w, h = im.size
    s = (0.5, 0.5, 0.65, 0.4)[i % 4]
    if min(w, h) * s < 300: s = min(1, 320 / min(w, h))
    return np.asarray(im.resize((round(w * s), round(h * s)), Image.LANCZOS)), im.resize((16, 16), Image.BOX)
idx, off, th = [], 0, []
with P(4) as ex, open(R + "/data/train.u8", "wb") as out:
    for j in range(0, len(fs), 32):
        for a, t in ex.map(f, list(enumerate(fs))[j:j + 32]):
            out.write(a.tobytes()); idx.append([off, *a.shape[:2]]); off += a.size; th.append(np.asarray(t, np.float32))
json.dump(idx, open(R + "/data/train.json", "w"))
print(len(fs), "photos", off / 1e9, "Go")
# doublons avec Kodak ou CLIC valid ?
T = np.stack(th).reshape(len(th), -1); T = (T - T.mean(1, keepdims=True)) / T.std(1, keepdims=True)
for d in ("kodak", "clic_valid"):
    best = []
    for p in sorted(glob.glob(f"{R}/data/{d}/*.png")):
        q = np.asarray(Image.open(p).convert("RGB").resize((16, 16), Image.BOX), np.float32).ravel(); q = (q - q.mean()) / q.std()
        c = T @ q / len(q); best.append((float(c.max()), os.path.basename(p), os.path.basename(fs[int(c.argmax())])))
    print(d, "ressemblances max :", sorted(best)[-3:])
