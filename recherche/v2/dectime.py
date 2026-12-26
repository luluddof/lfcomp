import sys,time;sys.path.insert(0,'.')
import numpy as np,torch
from lfcomp import model as M,codec as C,entropy as E
torch.set_num_threads(4);r=np.random.default_rng(0)
for d in (dict(),dict(nh=64,fc=64,sc=(24,48,64,64))):
    cfg=M.Config(**d);th=M.init_theta(cfg);lat=[np.round(r.laplace(0,.2*2**k,(cfg.nc(k),*s))).astype(np.int64) for k,s in enumerate(M.level_shapes(512,768))]
    tm=[0]
    def enc(k,c,b,net):
        t=time.time();s,f,m,si=E.model_grid(lat[k][c],b,E.CAUSAL,*net,k,99,E.INV_SCALE,E.EXPNEG);tm[0]+=time.time()-t;return lat[k][c],m,si
    C.walk(th,cfg,64,64,0,lambda k,c,b,n:(np.zeros(b.shape[:2],np.int64),)*3)
    enc_=enc;enc(0,0,np.zeros((8,8,cfg.nh)),(np.zeros((24,2,cfg.nh)),np.zeros((cfg.nh,cfg.nh)),np.zeros(cfg.nh),np.zeros((2,cfg.nh)),np.zeros(2))) if False else None
    t=time.time();a=C.walk(th,cfg,512,768,0,enc);t1=time.time()-t;w=tm[0]
    t=time.time()
    with torch.no_grad(): M.synth(th,cfg,*a,torch.tensor([0]))
    print(d,'parcours %.1fs dont autoregressif %.1fs ; synthese %.1fs'%(t1,w,time.time()-t),flush=True)
