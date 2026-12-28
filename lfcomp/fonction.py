"""Le fichier .lfc vu comme une fonction f(x, y) -> (r, v, b). Sans torch quand le decodeur rapide est pret."""
import numpy as np

from . import natif


def decode(data, rapide=True):
    """Octets du fichier .lfc -> image uint8 (H,W,3). rapide=False : decodeur Python d'origine.

    Les deux decodeurs lisent exactement les memes donnees. Leurs images peuvent differer de 1
    sur quelques valeurs, car la synthese utilise des nombres flottants.
    """
    if rapide and natif.pret():
        return natif.decode(data)
    from . import codec
    return codec.decode_python(data)


class ImageFunction:
    """f(x, y) -> (r, v, b), x et y en pixels."""

    def __init__(self, data):
        self.image = decode(data)
        self.height, self.width = self.image.shape[:2]
        self._f = self.image.astype(np.float32)

    def __call__(self, x, y):
        """x et y en pixels, nombres ou tableaux. Interpolation bilineaire."""
        x = np.clip(np.asarray(x, np.float32), 0, self.width - 1)
        y = np.clip(np.asarray(y, np.float32), 0, self.height - 1)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        x1, y1 = np.minimum(x0 + 1, self.width - 1), np.minimum(y0 + 1, self.height - 1)
        fx, fy = (x - x0)[..., None], (y - y0)[..., None]
        f = self._f
        return (f[y0, x0] * (1 - fx) + f[y0, x1] * fx) * (1 - fy) + \
               (f[y1, x0] * (1 - fx) + f[y1, x1] * fx) * fy


def load(path):
    with open(path, "rb") as fh:
        return ImageFunction(fh.read())
