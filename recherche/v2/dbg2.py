import sys;sys.path[:0]=['.','tests']
import torch,numpy as np,torch.nn.functional as F
from test_codec import _image
from lfcomp import codec as C, model as M
cfg,th=C.load_prior(1);im=torch.from_numpy(_image()).permute(2,0,1)[None].float()/255
for dev in ('cpu','cuda'):
    p=M.pyramid(im.to(dev),cfg);print(dev,[(tuple(q.shape),float(q.abs().max())) for q in p])
    net=C.load_analysis(1,cfg,dev);l=torch.tensor([0],device=dev)
    for amp in (False,True):
        with torch.no_grad(),torch.autocast(dev,torch.bfloat16,enabled=amp): print(amp,[round(float(y.abs().max()),1) for y in net(im.to(dev),l)])
a=torch.rand(1,96,3,4,device='cuda')
print(float(F.avg_pool2d(F.pad(a,(0,0,0,1),mode='replicate'),2).max()), F.pad(a,(0,0,0,1),mode='replicate')[0,0])
