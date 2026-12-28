"""Suite de bruit imposee, commune aux controles."""
import torch
class Bruit:
    """Rend les memes nombres, dans le meme ordre, quelle que soit la facon de les demander."""
    def __init__(self, vrai): self.vrai = vrai; self.g = torch.Generator().manual_seed(5); self.r = torch.zeros(0); self.tot = 0
    def __call__(self, n):
        while self.r.numel() < n: self.r = torch.cat([self.r, self.vrai(200000, generator=self.g)])
        a, self.r = self.r[:n], self.r[n:]; self.tot += n; return a
