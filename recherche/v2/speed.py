import sys,time;sys.path.insert(0,'.')
import torch,numpy as np
from lfcomp import model as M, train_prior as T
from lfcomp.analysis import Analysis
torch.backends.cudnn.benchmark=True
for cfgd,b in ((dict(),8),(dict(),16),(dict(nh=64,fc=64,sc=(24,48,64,64)),16)):
    cfg=M.Config(**cfgd);th={k:v.requires_grad_() for k,v in M.init_theta(cfg,0,'cuda').items()};net=Analysis(cfg).cuda()
    D=T.Crops(0);x=torch.from_numpy(D(b,256)).cuda().permute(0,3,1,2).float()/255;l=torch.randint(-10,18,(b,),device='cuda')
    def f(part):
        torch.cuda.synchronize();t=time.time()
        for _ in range(10):
            with torch.autocast('cuda',torch.bfloat16):
                ys=net(x,l)
                if part>0: yr=[M.ste_round(y) for y in ys];mu,ls=M.entropy_params(th,cfg,yr,l);L=sum(M.laplace_bits(y,m,s).mean() for y,m,s in zip(ys,mu,ls))
                else: L=sum(y.square().mean() for y in ys)
                if part>1: L=L+M.synth(th,cfg,yr,mu,ls,l).square().mean()
            L.backward()
        torch.cuda.synchronize();return (time.time()-t)/10*1e3
    f(2);print(cfgd,sum(v.numel() for v in th.values()),'ms analyse %.0f +entropie %.0f +synthese %.0f'%(f(0),f(1),f(2)),torch.cuda.max_memory_allocated()/1e9,flush=True)
