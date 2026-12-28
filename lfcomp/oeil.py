"""Mode oeil de l'encodeur : une partie du cout suit MS-SSIM. Le format et le decodeur ne changent pas.

Cout : D = c * (MSE + beta * (1 - MS-SSIM)). Le facteur c garde a peu pres le meme debit pour un meme lambda :
le decodeur commun attend un certain pas pour chaque lambda.
"""
import torch
import torch.nn.functional as F

POIDS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
COTE_MIN = 11 * 16                      # en dessous, les 5 echelles n'existent pas


class Cout:
    """Distorsion par rapport a l'image x (1, 3, H, W), valeurs de 0 a 1. Constantes creees une seule fois :
    le graphe CUDA de rapide.py lit des adresses fixes."""

    def __init__(self, x, beta):
        self.x, self.beta, self.c = x, beta, 1.0
        t = torch.arange(11, device=x.device, dtype=torch.float32) - 5
        g = torch.exp(-t * t / (2 * 1.5 ** 2))
        g = (g / g.sum()).expand(3, 1, 11)
        self.gy, self.gx = g[..., None].contiguous(), g[..., None, :].contiguous()
        self.ref = []                   # image d'origine a chaque echelle : valeurs, moyenne, variance
        for i in range(5):
            m = self._flou(x)
            self.ref.append((x, m, self._flou(x * x) - m * m))
            x = F.avg_pool2d(x, 2)

    def _flou(self, x):
        with torch.autocast(x.device.type, enabled=False):      # les variances demandent float32
            return F.conv2d(F.conv2d(x, self.gy, groups=3), self.gx, groups=3)

    def msssim(self, y):
        """Comme bench/metrics.ms_ssim_rgb : produit des echelles par canal, puis moyenne des canaux."""
        c1, c2, p = 0.01 ** 2, 0.03 ** 2, 1.0
        for i, (x, mx, vx) in enumerate(self.ref):
            my = self._flou(y)
            vy, cxy = self._flou(y * y) - my * my, self._flou(x * y) - mx * my
            cs = (2 * cxy + c2) / (vx + vy + c2)
            if i == 4:
                cs = cs * (2 * mx * my + c1) / (mx * mx + my * my + c1)
            else:
                y = F.avg_pool2d(y, 2)
            p = p * cs.mean((2, 3)).clamp(min=1e-3) ** POIDS[i]
        return p.mean()

    def __call__(self, im):
        im = im.float()
        return self.c * ((im - self.x).square().mean() + self.beta * (1 - self.msssim(im)))

    @torch.no_grad()
    def equilibre(self, im):
        """Choisit c : au depart du reglage, D vaut la MSE."""
        self.c = 1.0
        self.c = ((im.float() - self.x).square().mean() / self(im)).item()
