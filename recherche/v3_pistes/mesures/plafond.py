"""Plafond de PSNR : chroma sans latent au niveau 0. CPU seulement."""
import sys, glob, math, numpy as np, torch
sys.path.insert(0, r"../../..")
from PIL import Image
from lfcomp import model as M
torch.set_num_threads(4)
half=torch.tensor(M.BICUBIC); d=M.DIRS
for f in sorted(glob.glob(r"../../../data/kodak/*.png")):
    x=torch.from_numpy(np.array(Image.open(f).convert("RGB"))).float().permute(2,0,1)[None]/255
    h,w=x.shape[-2:]
    c=torch.einsum("cd,bdhw->bchw",d,x-.5)[:,1:]/3       # 2 chromas
    z=torch.nn.functional.avg_pool2d(c,2).clone().requires_grad_()
    o=torch.optim.LBFGS([z],max_iter=40,line_search_fn="strong_wolfe")
    def L():
        o.zero_grad(); l=(M.up2(z,half,h,w)-c).square().sum(); l.backward(); return l
    e0=((M.up2(z,half,h,w)-c).square().sum()*3/(3*h*w)).item()   # energie RGB = 3 * coef^2
    o.step(L)
    r=M.up2(z,half,h,w)-c
    # verification directe en RGB
    rgb=torch.einsum("cd,bchw->bdhw",d[1:],r); e=rgb.square().mean().item()
    print(f[-11:-4],"plafond PSNR %.2f dB (moyenne 2x2 : %.2f)"%(-10*math.log10(e),-10*math.log10(e0)),flush=True)
